// Copyright (C) 2015  Davis E. King (davis@dlib.net)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_DNN_CPU_cPP_
#define DLIB_DNN_CPU_cPP_

// This file contains CPU implementations of the GPU based functions in cuda_dlib.h

#include "cpu_dlib.h"
#include "tensor_tools.h"
#include "../image_transforms/interpolation.h"
#include "../threads.h"
#include "../simd.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace dlib
{
    namespace cpu 
    {

    // -----------------------------------------------------------------------------------

        void divide_by_sqrt(
            tensor& dest,
            const tensor& num,
            const tensor& sqnorm,
            const double eps
        )
        {
            DLIB_CASSERT(dest.size() == num.size() && dest.size() == sqnorm.size());
            const float e = static_cast<float>(eps);
            const auto d = dest.host();
            const auto n = num.host();
            const auto s = sqnorm.host();
            for (size_t i = 0; i < dest.size(); ++i)
            {
                const float v = (s[i] > e) ? s[i] : e;
                d[i] = n[i] / std::sqrt(v);
            }
        }

    // -----------------------------------------------------------------------------------

        void multiply(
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

            if (dest.size() == 0)
                return;

            const size_t max_size = std::max(std::max(dest.size(),src1.size()),src2.size());
            const auto d = dest.host();
            const auto s1 = src1.host();
            const auto s2 = src2.host();
            if (dest.size() == src1.size() && src1.size() == src2.size())
            {
                if (add_to)
                {
                    for (size_t i = 0; i < src1.size(); ++i)
                        d[i] += s1[i]*s2[i];
                }
                else
                {
                    for (size_t i = 0; i < src1.size(); ++i)
                        d[i] = s1[i]*s2[i];
                }
            }
            else if (dest.num_samples() == 1)
            {
                if (!add_to)
                {
                    for (size_t i = 0; i < dest.size(); ++i)
                        d[i] = 0;
                }
                for (size_t i = 0; i < max_size; ++i)
                    d[i%dest.size()] += s1[i%src1.size()]*s2[i%src2.size()];
            }
            else
            {
                if (add_to)
                {
                    for (size_t i = 0; i < max_size; ++i)
                        d[i] += s1[i%src1.size()]*s2[i%src2.size()];
                }
                else
                {
                    for (size_t i = 0; i < max_size; ++i)
                        d[i] = s1[i%src1.size()]*s2[i%src2.size()];
                }
            }
        }

    // ------------------------------------------------------------------------------------

        void multiply_conv(
            bool add_to,
            tensor& dest,
            const tensor& src1,
            const tensor& src2
        )
        {
            auto d = dest.host();
            auto s1 = src1.host();
            auto s2 = src2.host();
            if (have_same_dimensions(dest,src1))
            {
                DLIB_CASSERT(src2.num_samples() == 1 && src2.nr() == 1 && src2.nc() == 1 && src2.k() == src1.k());

                if (add_to)
                {
                    for (long n = 0; n < dest.num_samples(); ++n)
                    {
                        for (long k = 0; k < dest.k(); ++k)
                        {
                            for (long r = 0; r < dest.nr(); ++r)
                            {
                                for (long c = 0; c < dest.nc(); ++c)
                                {
                                    *d++ += (*s1++)*s2[k];
                                }
                            }
                        }
                    }
                }
                else
                {
                    for (long n = 0; n < dest.num_samples(); ++n)
                    {
                        for (long k = 0; k < dest.k(); ++k)
                        {
                            for (long r = 0; r < dest.nr(); ++r)
                            {
                                for (long c = 0; c < dest.nc(); ++c)
                                {
                                    *d++ = (*s1++)*s2[k];
                                }
                            }
                        }
                    }
                }
            }
            else
            {
                DLIB_CASSERT(have_same_dimensions(src1,src2));
                DLIB_CASSERT(dest.num_samples() == 1 && dest.nr() == 1 && dest.nc() == 1 && dest.k() == src1.k());

                if (!add_to)
                {
                    for (long k = 0; k < src1.k(); ++k)
                        d[k] = 0;
                }

                for (long n = 0; n < src1.num_samples(); ++n)
                {
                    for (long k = 0; k < src1.k(); ++k)
                    {
                        for (long r = 0; r < src1.nr(); ++r)
                        {
                            for (long c = 0; c < src1.nc(); ++c)
                            {
                                d[k] += (*s1++)*(*s2++);
                            }
                        }
                    }
                }
            }
        }

    // ------------------------------------------------------------------------------------

        void scale_channels(
            bool add_to,
            tensor& dest,
            const tensor& src,
            const tensor& scales
        )
        {
            DLIB_CASSERT(have_same_dimensions(dest,src) && 
                         scales.num_samples() == src.num_samples() &&
                         scales.k()           == src.k() &&
                         scales.nr()          == 1 &&
                         scales.nc()          == 1 );

            if (dest.size() == 0)
                return;

            if (add_to)
            {
                auto d = dest.host();
                auto s = src.host();
                auto scal = scales.host();

                for (long n = 0; n < src.num_samples(); ++n)
                {
                    for (long k = 0; k < src.k(); ++k)
                    {
                        const auto scale = scal[n*scales.k() + k];
                        for (long r = 0; r < src.nr(); ++r)
                        {
                            for (long c = 0; c < src.nc(); ++c)
                            {
                                *d++ += (*s++) * scale;
                            }
                        }
                    }
                }


            }
            else
            {
                auto d = dest.host_write_only();
                auto s = src.host();
                auto scal = scales.host();

                for (long n = 0; n < src.num_samples(); ++n)
                {
                    for (long k = 0; k < src.k(); ++k)
                    {
                        const auto scale = scal[n*scales.k() + k];
                        for (long r = 0; r < src.nr(); ++r)
                        {
                            for (long c = 0; c < src.nc(); ++c)
                            {
                                *d++ = (*s++) * scale;
                            }
                        }
                    }
                }
            }
        }

    // ------------------------------------------------------------------------------------

        void add(
            float beta,
            tensor& dest,
            float alpha,
            const tensor& src
        )
        {
            DLIB_CASSERT(
                  (have_same_dimensions(src, dest) ||
                  (src.num_samples()==1 && src.k()==dest.k() && src.nr()==1 && src.nc()==1) ||
                  (src.num_samples()==1 && src.k()==dest.k() && src.nr()==dest.nr() && src.nc()==dest.nc()) ||
                  (src.num_samples()==1 && src.k()==1 && src.nr()==dest.nr() && src.nc()==dest.nc()) ||
                  (src.num_samples()==dest.num_samples() && src.k()==1 && src.nr()==1 && src.nc()==1)) &&
                  is_same_object(src,dest) == false , 
                    "\n\t dest.num_samples(): " << dest.num_samples()
                    <<"\n\t dest.k():           " << dest.k()
                    <<"\n\t dest.nr():          " << dest.nr()
                    <<"\n\t dest.nc():          " << dest.nc()
                    <<"\n\t src.num_samples():  " << src.num_samples()
                    <<"\n\t src.k():            " << src.k()
                    <<"\n\t src.nr():           " << src.nr()
                    <<"\n\t src.nc():           " << src.nc()
                    );


            if (beta == 0 && alpha == 0)
            {
                dest = 0;
                return;
            }

            auto d = dest.host();
            auto s = src.host();
            for (long n = 0; n < dest.num_samples(); ++n)
            {
                const auto sn = src.num_samples()==1 ? 0:n;
                for (long k = 0; k < dest.k(); ++k)
                {
                    const auto sk = src.k()==1 ? 0:k;
                    for (long r = 0; r < dest.nr(); ++r)
                    {
                        const auto sr = src.nr()==1 ? 0:r;
                        for (long c = 0; c < dest.nc(); ++c)
                        {
                            const auto sc = src.nc()==1 ? 0:c;

                            const auto s_idx = ((sn*src.k() + sk)*src.nr() + sr)*src.nc() + sc;
                            *d = beta*(*d) + alpha*s[s_idx];
                            ++d;
                        }
                    }
                }
            }
        }

    // ----------------------------------------------------------------------------------------

        void add(
            tensor& dest,
            const tensor& src1,
            const tensor& src2
        )
        {
            auto d = dest.host();
            auto s1 = src1.host();
            auto s2 = src2.host();

            // Do the simple and fast version if everything has the same dimensions
            if (have_same_dimensions(dest, src1) &&
                have_same_dimensions(dest, src2))
            {
                for (size_t i = 0; i < dest.size(); ++i)
                    d[i] = s1[i] + s2[i];
                return;
            }

            // Otherwise, do the more complex version with bounds checking.
            for (long n = 0; n < dest.num_samples(); ++n)
            {
                for (long k = 0; k < dest.k(); ++k)
                {
                    for (long r = 0; r < dest.nr(); ++r)
                    {
                        for (long c = 0; c < dest.nc(); ++c)
                        {
                            float v1 = 0;
                            float v2 = 0;

                            // if this index is inside src1
                            if (n < src1.num_samples() && 
                                k < src1.k() && 
                                r < src1.nr() && 
                                c < src1.nc() )
                            {
                                const auto s_idx = ((n*src1.k() + k)*src1.nr() + r)*src1.nc() + c;
                                v1 = s1[s_idx];
                            }

                            // if this index is inside src2
                            if (n < src2.num_samples() && 
                                k < src2.k() && 
                                r < src2.nr() && 
                                c < src2.nc() )
                            {
                                const auto s_idx = ((n*src2.k() + k)*src2.nr() + r)*src2.nc() + c;
                                v2 = s2[s_idx];
                            }

                            *d = v1 + v2;
                            ++d;
                        }
                    }
                }
            }
        }

    // ----------------------------------------------------------------------------------------

        void multiply_zero_padded(
            bool add_to,
            tensor& dest,
            const tensor& src1,
            const tensor& src2
        )
        {
            auto d = dest.host();
            auto s1 = src1.host();
            auto s2 = src2.host();

            // Do the simple and fast version if everything has the same dimensions
            if (have_same_dimensions(dest, src1) &&
                have_same_dimensions(dest, src2))
            {
                if (add_to)
                {
                    for (size_t i = 0; i < dest.size(); ++i)
                        d[i] += s1[i] * s2[i];
                }
                else
                {
                    for (size_t i = 0; i < dest.size(); ++i)
                        d[i] = s1[i] * s2[i];
                }
                return;
            }

            // Otherwise, do the more complex version with bounds checking.
            for (long n = 0; n < dest.num_samples(); ++n)
            {
                for (long k = 0; k < dest.k(); ++k)
                {
                    for (long r = 0; r < dest.nr(); ++r)
                    {
                        for (long c = 0; c < dest.nc(); ++c)
                        {
                            float v1 = 0;
                            float v2 = 0;

                            // if this index is inside src1
                            if (n < src1.num_samples() && 
                                k < src1.k() && 
                                r < src1.nr() && 
                                c < src1.nc() )
                            {
                                const auto s_idx = ((n*src1.k() + k)*src1.nr() + r)*src1.nc() + c;
                                v1 = s1[s_idx];
                            }

                            // if this index is inside src2
                            if (n < src2.num_samples() && 
                                k < src2.k() && 
                                r < src2.nr() && 
                                c < src2.nc() )
                            {
                                const auto s_idx = ((n*src2.k() + k)*src2.nr() + r)*src2.nc() + c;
                                v2 = s2[s_idx];
                            }

                            if (add_to)
                                *d += v1 * v2;
                            else
                                *d = v1 * v2;
                            ++d;
                        }
                    }
                }
            }
        }

    // ----------------------------------------------------------------------------------------

        void assign_bias_gradient (
            tensor& grad,
            const tensor& gradient_input
        )
        {
            DLIB_CASSERT(
                  grad.num_samples() == 1 &&
                  gradient_input.k() == grad.k() &&
                  gradient_input.nr() == grad.nr() &&
                  gradient_input.nc() == grad.nc() &&
                  gradient_input.size() > 0);

            auto out = grad.host();
            auto in = gradient_input.host();

            for (size_t i = 0; i < grad.size(); ++i)
                out[i] = *in++;

            for (long j = 1; j < gradient_input.num_samples(); ++j)
            {
                for (size_t i = 0; i < grad.size(); ++i)
                    out[i] += *in++;
            }
        }

    // ------------------------------------------------------------------------------------

        void assign_conv_bias_gradient (
            tensor& grad,
            const tensor& gradient_input
        )
        {
            DLIB_CASSERT(
                  grad.num_samples() == 1 &&
                  grad.k()  >= 1 &&
                  grad.nr() == 1 &&
                  grad.nc() == 1 &&
                  gradient_input.k() == grad.k() &&
                  gradient_input.size() > 0 && 
                  is_same_object(grad,gradient_input) == false
                  );

            auto g = grad.host();
            auto gi = gradient_input.host();

            for (long k = 0; k < gradient_input.k(); ++k)
                g[k] = 0;

            for (long n = 0; n < gradient_input.num_samples(); ++n)
            {
                for (long k = 0; k < gradient_input.k(); ++k)
                {
                    for (long r = 0; r < gradient_input.nr(); ++r)
                    {
                        for (long c = 0; c < gradient_input.nc(); ++c)
                        {
                            g[k] += (*gi++);
                        }
                    }
                }
            }
        }

    // -----------------------------------------------------------------------------------

        void affine_transform(
            tensor& dest,
            const tensor& src,
            const float A,
            const float B
        )
        {
            DLIB_CASSERT(dest.size()==src.size());
            const auto d = dest.host();
            const auto s = src.host();
            for (size_t i = 0; i < src.size(); ++i)
                d[i] = A*s[i] + B;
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
            DLIB_CASSERT(dest.size()==src1.size());
            DLIB_CASSERT(dest.size()==src2.size());
            const auto d = dest.host();
            const auto s1 = src1.host();
            const auto s2 = src2.host();
            for (size_t i = 0; i < src1.size(); ++i)
                d[i] = A*s1[i] + B*s2[i] + C;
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
            DLIB_CASSERT(dest.size()==src1.size());
            DLIB_CASSERT(dest.size()==src2.size());
            DLIB_CASSERT(dest.size()==src3.size());
            const auto d = dest.host();
            const auto s1 = src1.host();
            const auto s2 = src2.host();
            const auto s3 = src3.host();
            for (size_t i = 0; i < src1.size(); ++i)
                d[i] = A*s1[i] + B*s2[i] + C*s3[i] + D;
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
            DLIB_CASSERT(dest.size()==src1.size());
            DLIB_CASSERT(dest.size()==src2.size());
            DLIB_CASSERT(dest.size()==src3.size());
            DLIB_CASSERT(begin <= end && end <= dest.size());
            const auto d = dest.host();
            const auto s1 = src1.host();
            const auto s2 = src2.host();
            const auto s3 = src3.host();
            for (size_t i = begin; i < end; ++i)
                d[i] = A*s1[i] + B*s2[i] + C*s3[i];
        }

    // -----------------------------------------------------------------------------------

        void affine_transform(
            tensor& dest,
            const tensor& src,
            const tensor& A,
            const tensor& B
        )
        {
            DLIB_CASSERT(have_same_dimensions(dest,src));
            DLIB_CASSERT(
                  ((A.num_samples()==1 && B.num_samples()==1) ||
                  (A.num_samples()==src.num_samples() && B.num_samples()==src.num_samples())) &&
                  A.nr()==B.nr() && B.nr()==src.nr() &&
                  A.nc()==B.nc() && B.nc()==src.nc() &&
                  A.k() ==B.k()  && B.k()==src.k());

            auto d = dest.host();
            auto s = src.host();
            const auto a = A.host();
            const auto b = B.host();
            if (A.num_samples() == 1)
            {
                const long num = src.size()/src.num_samples();
                for (long i = 0; i < src.num_samples(); ++i)
                {
                    for (long j = 0; j < num; ++j)
                    {
                        *d = a[j]*(*s) + b[j];
                        d++;
                        s++;
                    }
                }
            }
            else
            {
                for (size_t i = 0; i < src.size(); ++i)
                    d[i] = a[i]*s[i] + b[i];
            }
        }

    // -----------------------------------------------------------------------------------

        void affine_transform_conv(
            tensor& dest,
            const tensor& src,
            const tensor& A,
            const tensor& B
        )
        {
            DLIB_CASSERT(have_same_dimensions(dest,src));
            DLIB_CASSERT(have_same_dimensions(A,B));
            DLIB_CASSERT(A.num_samples() == 1 &&
                         A.nr() == 1 &&
                         A.nc() == 1 &&
                         A.k() == src.k());

            auto d = dest.host();
            auto s = src.host();
            const auto a = A.host();
            const auto b = B.host();
            for (long n = 0; n < dest.num_samples(); ++n)
            {
                for (long k = 0; k < dest.k(); ++k)
                {
                    for (long r = 0; r < dest.nr(); ++r)
                    {
                        for (long c = 0; c < dest.nc(); ++c)
                        {
                            *d++ = a[k]*(*s++) + b[k];
                        }
                    }
                }
            }
        }

    // ----------------------------------------------------------------------------------------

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
            DLIB_CASSERT(dest.size() == src1.size());
            DLIB_CASSERT(dest.size() == src2.size());
            DLIB_CASSERT(dest.size() == src3.size());
            DLIB_CASSERT(dest.num_samples() == src1.num_samples());
            DLIB_CASSERT(dest.num_samples() == src2.num_samples());
            DLIB_CASSERT(dest.num_samples() == src3.num_samples());
            DLIB_CASSERT(rectangle(0,0, dest.size()/dest.num_samples()-1, dest.num_samples()-1).contains(rect));


            auto d = dest.host();
            auto s1 = src1.host();
            auto s2 = src2.host();
            auto s3 = src3.host();

            const auto nc = dest.size()/dest.num_samples();

            for (long r = rect.top(); r <= rect.bottom(); ++r)
            {
                for (long c = rect.left(); c <= rect.right(); ++c)
                {
                    auto idx = r*nc + c;
                    d[idx] = s1[idx]*A + s2[idx]*B + s3[idx]*C;
                }
            }

        }

    // -----------------------------------------------------------------------------------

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
            DLIB_CASSERT(s.size() == m.size() &&
                         s.size() == v.size() &&
                         s.size() == params.size() &&
                         s.size() == params_grad.size());
            DLIB_CASSERT(begin <= end && end <= params.size());
            const float eps = 1e-8;
            const float alpha = learning_rate*std::sqrt(1-std::pow(momentum2,t))/(1-std::pow(momentum1, t));

            // The loop is equivalent to doing this:
            //   m = momentum1*m + (1-momentum1)    *   (weight_decay*params + params_grad);
            //   v = momentum2*v + (1-momentum2)*squared(weight_decay*params + params_grad);
            //   s = -alpha*m/(sqrt(v) + eps);
            auto pm = m.host();
            auto pv = v.host();
            auto ps = s.host_write_only();
            auto pparams = params.host();
            auto ppgrad = params_grad.host();
            for (size_t i = begin; i < end; ++i)
            {
                float g = weight_decay*pparams[i] + ppgrad[i];
                pm[i] = momentum1*pm[i] + (1-momentum1)*g;
                pv[i] = momentum2*pv[i] + (1-momentum2)*g*g;
                ps[i] = -alpha*pm[i]/(std::sqrt(pv[i]) + eps);
            }
        }

    // -----------------------------------------------------------------------------------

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
            DLIB_CASSERT(s.size() == m.size() &&
                         s.size() == v.size() &&
                         s.size() == params.size() &&
                         s.size() == params_grad.size());
            DLIB_CASSERT(begin <= end && end <= params.size());

            // The bias corrections are taken in double: 1 - momentum^t loses most of its
            // digits in single precision once momentum^t is close to one, early in a run.
            const double bias1 = 1 - std::pow((double)momentum1, (double)t);
            const double bias2 = 1 - std::pow((double)momentum2, (double)t);
            const float step = static_cast<float>(learning_rate/bias1);
            const float inv_sqrt_bias2 = static_cast<float>(1/std::sqrt(bias2));
            const float decay = learning_rate*weight_decay;

            auto pm = m.host();
            auto pv = v.host();
            auto ps = s.host_write_only();
            auto pparams = params.host();
            auto ppgrad = params_grad.host();
            for (size_t i = begin; i < end; ++i)
            {
                const float g = ppgrad[i];
                pm[i] = momentum1*pm[i] + (1-momentum1)*g;
                pv[i] = momentum2*pv[i] + (1-momentum2)*g*g;
                ps[i] = -decay*pparams[i] - step*std::atan2(pm[i], std::sqrt(pv[i])*inv_sqrt_bias2);
            }
        }

    // -----------------------------------------------------------------------------------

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
            DLIB_CASSERT(
                gamma.num_samples() == 1 && 
                gamma.nr() == src.nr() &&
                gamma.nc() == src.nc() &&
                gamma.k()  == src.k() &&
                have_same_dimensions(gamma, beta) &&
                have_same_dimensions(gamma, running_means) &&
                have_same_dimensions(gamma, running_variances) && 
                eps > 0, 
                "\ngamma.num_samples(): " << gamma.num_samples() << 
                "\ngamma.k():  " << gamma.k() << 
                "\ngamma.nr(): " << gamma.nr() << 
                "\ngamma.nc(): " << gamma.nc() << 
                "\nbeta.num_samples(): " << beta.num_samples() << 
                "\nbeta.k():   " << beta.k() << 
                "\nbeta.nr():  " << beta.nr() << 
                "\nbeta.nc():  " << beta.nc() << 
                "\nrunning_means.num_samples(): " << running_means.num_samples() << 
                "\nrunning_means.k():   " << running_means.k() << 
                "\nrunning_means.nr():  " << running_means.nr() << 
                "\nrunning_means.nc():  " << running_means.nc() << 
                "\nrunning_variances.num_samples(): " << running_variances.num_samples() << 
                "\nrunning_variances.k():   " << running_variances.k() << 
                "\nrunning_variances.nr():  " << running_variances.nr() << 
                "\nrunning_variances.nc():  " << running_variances.nc() << 
                "\nsrc.k():   " << src.k() << 
                "\nsrc.nr():  " << src.nr() << 
                "\nsrc.nc():  " << src.nc() <<
                "\neps:  " << eps 
            );
            dest.copy_size(src);

            auto d = dest.host();
            auto s = src.host();
            auto g = gamma.host();
            auto b = beta.host();
            auto m = running_means.host();
            auto v = running_variances.host();

            const long num = src.k()*src.nr()*src.nc();
            for (long n = 0; n < src.num_samples(); ++n)
            {
                for (long k = 0; k < num; ++k)
                {
                    *d = g[k]*(*s - m[k])/std::sqrt(v[k]+eps) + b[k];
                    ++d;
                    ++s;
                }
            }
        }

        void batch_normalize (
            const double eps,
            resizable_tensor& dest,
            resizable_tensor& means,
            resizable_tensor& invstds,
            const double averaging_factor,
            resizable_tensor& running_means,
            resizable_tensor& running_variances,
            const tensor& src,
            const tensor& gamma, 
            const tensor& beta 
        )
        {
            DLIB_CASSERT(0 <= averaging_factor && averaging_factor <= 1, "averaging_factor: " << averaging_factor);
            DLIB_CASSERT(averaging_factor==1 || have_same_dimensions(running_means,means));
            DLIB_CASSERT(averaging_factor==1 || have_same_dimensions(running_variances,invstds));
            DLIB_CASSERT(
                src.num_samples() > 1 &&
                gamma.num_samples() == 1 && 
                beta.num_samples() == 1 && 
                gamma.nr() == beta.nr() && beta.nr() == src.nr() &&
                gamma.nc() == beta.nc() && beta.nc() == src.nc() &&
                gamma.k()  == beta.k()  && beta.k() == src.k() &&
                eps > 0, 
                "\ngamma.num_samples(): " << gamma.num_samples() << 
                "\ngamma.k():  " << gamma.k() << 
                "\ngamma.nr(): " << gamma.nr() << 
                "\ngamma.nc(): " << gamma.nc() << 
                "\nbeta.num_samples(): " << beta.num_samples() << 
                "\nbeta.k():   " << beta.k() << 
                "\nbeta.nr():  " << beta.nr() << 
                "\nbeta.nc():  " << beta.nc() << 
                "\nsrc.k():   " << src.k() << 
                "\nsrc.nr():  " << src.nr() << 
                "\nsrc.nc():  " << src.nc() <<
                "\neps:  " << eps 
            );

            dest.copy_size(src);
            means.set_size(1, src.k(), src.nr(), src.nc());
            invstds.set_size(1, src.k(), src.nr(), src.nc());
            running_means.set_size(1, src.k(), src.nr(), src.nc());
            running_variances.set_size(1, src.k(), src.nr(), src.nc());

            // first compute means and invstds
            const auto p_invstds = invstds.host();
            const auto p_means = means.host();
            auto p_src = src.host();
            const auto rvar = running_variances.host();
            const long num = src.k()*src.nr()*src.nc();

            // This scale makes the running variances unbiased.
            const double scale = (src.num_samples())/(src.num_samples()-1.0);

            // Apply Welford's algorithm to improve numerical stability
            for (long i = 0; i < num; ++i)
            {
                double mean = 0.0;
                double M2 = 0.0;

                for (long n = 0; n < src.num_samples(); ++n)
                {
                    float val = p_src[n*num+i];
                    const double delta1 = val - mean;
                    mean += delta1 / (n + 1);
                    const double delta2 = val - mean;
                    M2 += delta1 * delta2;
                }

                p_means[i] = mean;

                const auto actual_var = (src.num_samples() > 1) ? (M2 / src.num_samples()) : 0.0;

                if (averaging_factor == 1)
                    rvar[i] = scale*actual_var;
                else
                    rvar[i] = (1-averaging_factor)*rvar[i] + scale*averaging_factor*actual_var;

                p_invstds[i] = 1.0f/std::sqrt(actual_var + eps);
            }

            auto p_dest = dest.host();
            const auto p_gamma = gamma.host();   
            const auto p_beta = beta.host();   
            for (long n = 0; n < src.num_samples(); ++n)
            {
                for (long i = 0; i < num; ++i)
                {
                    *p_dest = (*p_src - p_means[i])*p_invstds[i];
                    *p_dest = (*p_dest)*p_gamma[i] + p_beta[i];
                    ++p_src;
                    ++p_dest;
                }
            }

            // now keep track of the running means 
            if (averaging_factor != 1)
                running_means = (1-averaging_factor)*mat(running_means) + averaging_factor*mat(means);
            else
                running_means = means;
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

            const long num = src.k()*src.nr()*src.nc();
            DLIB_CASSERT(src.num_samples() > 1);
            DLIB_CASSERT(num == (long)means.size());
            DLIB_CASSERT(num == (long)invstds.size());
            DLIB_CASSERT(num == (long)gamma.size());
            DLIB_CASSERT(num == (long)gamma_grad.size());
            DLIB_CASSERT(num == (long)beta_grad.size());
            DLIB_CASSERT(have_same_dimensions(gradient_input, src));
            DLIB_CASSERT(have_same_dimensions(gradient_input, src_grad));
            DLIB_CASSERT(eps > 0);

            beta_grad = 0;
            gamma_grad = 0;
            auto p_grad = gradient_input.host();
            auto p_src = src.host();
            const auto p_gamma = gamma.host();   
            const auto p_gamma_grad = gamma_grad.host();   
            const auto p_beta_grad = beta_grad.host();   
            const auto p_invstds = invstds.host();
            const auto p_means = means.host();

            resizable_tensor dvars, dmeans;
            dvars.copy_size(invstds);
            dmeans.copy_size(means);
            dvars = 0;
            dmeans = 0;
            const auto p_dvars = dvars.host();
            const auto p_dmeans = dmeans.host();

            for (long n = 0; n < src.num_samples(); ++n)
            {
                for (long i = 0; i < num; ++i)
                {
                    const float x_hat = (*p_src - p_means[i])*p_invstds[i];
                    p_beta_grad[i] += *p_grad;
                    p_gamma_grad[i] += (*p_grad)*x_hat;

                    const float dx = *p_grad * p_gamma[i];

                    p_dvars[i] += dx*(*p_src - p_means[i])*-0.5*std::pow(p_invstds[i], 3.0f);

                    ++p_grad;
                    ++p_src;
                }
            }

            const float invnum = 1.0f/src.num_samples();
            p_grad = gradient_input.host();
            p_src = src.host();
            for (long n = 0; n < src.num_samples(); ++n)
            {
                for (long i = 0; i < num; ++i)
                {
                    const float dx = *p_grad * p_gamma[i];

                    p_dmeans[i] += dx*-p_invstds[i] + p_dvars[i] * -2*(*p_src - p_means[i])*invnum;

                    ++p_grad;
                    ++p_src;
                }
            }
            p_grad = gradient_input.host();
            p_src = src.host();
            auto p_src_grad = src_grad.host();
            for (long n = 0; n < src.num_samples(); ++n)
            {
                for (long i = 0; i < num; ++i)
                {
                    const float dx = *p_grad * p_gamma[i];

                    *p_src_grad += dx*p_invstds[i] + 
                        p_dvars[i] *2*(*p_src - p_means[i])*invnum + 
                        p_dmeans[i]*invnum;


                    ++p_grad;
                    ++p_src;
                    ++p_src_grad;
                }
            }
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
            DLIB_CASSERT(
                gamma.num_samples() == 1 && 
                gamma.nr() == 1 &&
                gamma.nc() == 1 &&
                gamma.k()  == src.k() &&
                have_same_dimensions(gamma, beta) &&
                have_same_dimensions(gamma, running_means) &&
                have_same_dimensions(gamma, running_variances) &&
                eps > 0, 
                "\ngamma.num_samples(): " << gamma.num_samples() << 
                "\ngamma.k():  " << gamma.k() << 
                "\ngamma.nr(): " << gamma.nr() << 
                "\ngamma.nc(): " << gamma.nc() << 
                "\nbeta.num_samples(): " << beta.num_samples() << 
                "\nbeta.k():   " << beta.k() << 
                "\nbeta.nr():  " << beta.nr() << 
                "\nbeta.nc():  " << beta.nc() << 
                "\nrunning_means.num_samples(): " << running_means.num_samples() << 
                "\nrunning_means.k():   " << running_means.k() << 
                "\nrunning_means.nr():  " << running_means.nr() << 
                "\nrunning_means.nc():  " << running_means.nc() << 
                "\nrunning_variances.num_samples(): " << running_variances.num_samples() << 
                "\nrunning_variances.k():   " << running_variances.k() << 
                "\nrunning_variances.nr():  " << running_variances.nr() << 
                "\nrunning_variances.nc():  " << running_variances.nc() << 
                "\nsrc.k():   " << src.k() << 
                "\nsrc.nr():  " << src.nr() << 
                "\nsrc.nc():  " << src.nc() <<
                "\neps:  " << eps 
            );
            dest.copy_size(src);

            auto d = dest.host();
            auto s = src.host();
            auto g = gamma.host();
            auto b = beta.host();
            auto m = running_means.host();
            auto v = running_variances.host();

            const long num = src.nr()*src.nc();
            for (long n = 0; n < src.num_samples(); ++n)
            {
                for (long k = 0; k < src.k(); ++k)
                {
                    const float invstd = 1.0f/std::sqrt(v[k] + eps);
                    for (long j = 0; j < num; ++j)
                    {
                        *d = g[k]*(*s - m[k])*invstd + b[k];
                        ++d;
                        ++s;
                    }
                }
            }
        }

        void batch_normalize_conv (
            const double eps,
            resizable_tensor& dest,
            resizable_tensor& means,
            resizable_tensor& invstds,
            const double averaging_factor,
            resizable_tensor& running_means,
            resizable_tensor& running_variances,
            const tensor& src,
            const tensor& gamma, 
            const tensor& beta 
        )
        {
            DLIB_CASSERT(0 <= averaging_factor && averaging_factor <= 1, "averaging_factor: " << averaging_factor);
            DLIB_CASSERT(averaging_factor==1 || have_same_dimensions(running_means,means));
            DLIB_CASSERT(averaging_factor==1 || have_same_dimensions(running_variances,invstds));
            DLIB_CASSERT(
                src.num_samples() > 1 &&
                gamma.num_samples() == 1 && 
                beta.num_samples() == 1 && 
                gamma.nr() == 1 && 
                beta.nr() == 1 && 
                gamma.nc() == 1 && 
                beta.nc() == 1 && 
                gamma.k()  == beta.k()  && beta.k() == src.k() &&
                eps > 0, 
                "\ngamma.num_samples(): " << gamma.num_samples() << 
                "\ngamma.k():  " << gamma.k() << 
                "\ngamma.nr(): " << gamma.nr() << 
                "\ngamma.nc(): " << gamma.nc() << 
                "\nbeta.num_samples(): " << beta.num_samples() << 
                "\nbeta.k():   " << beta.k() << 
                "\nbeta.nr():  " << beta.nr() << 
                "\nbeta.nc():  " << beta.nc() << 
                "\nsrc.k():   " << src.k() << 
                "\nsrc.nr():  " << src.nr() << 
                "\nsrc.nc():  " << src.nc()  <<
                "\neps:  " << eps 
            );

            dest.copy_size(src);
            means.set_size(1, src.k());
            invstds.set_size(1, src.k());
            running_means.set_size(1, src.k());
            running_variances.set_size(1, src.k());

            // first compute means and invstds
            const auto p_invstds = invstds.host();
            const auto p_means = means.host();
            const auto p_gamma = gamma.host();   
            const auto p_beta = beta.host();   
            auto p_src = src.host();
            auto rvar = running_variances.host();
            const long num = src.nr()*src.nc();

            // This scale makes the running variances unbiased.
            const double scale = (src.num_samples()*num)/(src.num_samples()*num-1.0);

            // Apply Welford's algorithm to improve numerical stability
            for (long k = 0; k < src.k(); ++k)
            {
                double mean = 0.0;
                double M2 = 0.0;
                long count = 0;

                for (long n = 0; n < src.num_samples(); ++n)
                {
                    long start_index = tensor_index(src, n, k, 0, 0);
                    auto p = p_src + start_index;

                    for (long i = 0; i < num; ++i)
                    {
                        const float val = *p;
                        const double delta1 = val - mean;
                        mean += delta1 / (count + 1);
                        const double delta2 = val - mean;
                        M2 += delta1 * delta2;
                        ++count;
                        ++p;
                    }
                }

                const auto actual_var = (count > 1) ? (M2 / count) : 0.0;

                if (averaging_factor == 1)
                    rvar[k] = scale*actual_var;
                else
                    rvar[k] = (1-averaging_factor)*rvar[k] + scale*averaging_factor*actual_var;

                p_means[k] = mean;
                p_invstds[k] = 1.0f/std::sqrt(actual_var + eps);
            }

            auto p_dest = dest.host();
            for (long n = 0; n < src.num_samples(); ++n)
            {
                for (long k = 0; k < src.k(); ++k)
                {
                    for (long i = 0; i < num; ++i)
                    {
                        *p_dest = (*p_src - p_means[k])*p_invstds[k];
                        *p_dest = (*p_dest)*p_gamma[k] + p_beta[k];
                        ++p_src;
                        ++p_dest;
                    }
                }
            }

            // now keep track of the running means 
            if (averaging_factor != 1)
                running_means = (1-averaging_factor)*mat(running_means) + averaging_factor*mat(means);
            else
                running_means = means;
        }

        void batch_normalize_conv_gradient(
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

            const long num = src.nr()*src.nc();
            DLIB_CASSERT(src.num_samples() > 1);
            DLIB_CASSERT(src.k() == (long)means.size());
            DLIB_CASSERT(src.k() == (long)invstds.size());
            DLIB_CASSERT(src.k() == (long)gamma.size());
            DLIB_CASSERT(src.k() == (long)gamma_grad.size());
            DLIB_CASSERT(src.k() == (long)beta_grad.size());
            DLIB_CASSERT(have_same_dimensions(gradient_input, src));
            DLIB_CASSERT(have_same_dimensions(gradient_input, src_grad));
            DLIB_CASSERT(eps > 0);

            beta_grad = 0;
            gamma_grad = 0;

            auto p_grad = gradient_input.host();
            auto p_src = src.host();
            const auto p_gamma = gamma.host();   
            const auto p_gamma_grad = gamma_grad.host();   
            const auto p_beta_grad = beta_grad.host();   
            const auto p_invstds = invstds.host();
            const auto p_means = means.host();

            resizable_tensor dvars, dmeans;
            dvars.copy_size(invstds);
            dmeans.copy_size(means);
            dvars = 0;
            dmeans = 0;
            const auto p_dvars = dvars.host();
            const auto p_dmeans = dmeans.host();

            for (long n = 0; n < src.num_samples(); ++n)
            {
                for (long k = 0; k < src.k(); ++k)
                {
                    const float invstd_pow = -0.5*std::pow(p_invstds[k], 3.0f);
                    for (long i = 0; i < num; ++i)
                    {
                        const float x_hat = (*p_src - p_means[k])*p_invstds[k];
                        p_beta_grad[k] += *p_grad;
                        p_gamma_grad[k] += (*p_grad)*x_hat;

                        const float dx = *p_grad * p_gamma[k];

                        p_dvars[k] += dx*(*p_src - p_means[k])*invstd_pow;

                        ++p_grad;
                        ++p_src;
                    }
                }
            }

            p_grad = gradient_input.host();
            p_src = src.host();
            const float invnum = 1.0f/(src.num_samples()*num);
            for (long n = 0; n < src.num_samples(); ++n)
            {
                for (long k = 0; k < src.k(); ++k)
                {
                    for (long i = 0; i < num; ++i)
                    {
                        const float dx = *p_grad * p_gamma[k];

                        p_dmeans[k] += -dx*p_invstds[k] + p_dvars[k] * -2*(*p_src - p_means[k])*invnum;

                        ++p_grad;
                        ++p_src;
                    }
                }
            }
            p_grad = gradient_input.host();
            p_src = src.host();
            auto p_src_grad = src_grad.host();
            for (long n = 0; n < src.num_samples(); ++n)
            {
                for (long k = 0; k < src.k(); ++k)
                {
                    for (long i = 0; i < num; ++i)
                    {
                        const float dx = *p_grad * p_gamma[k];

                        *p_src_grad += dx*p_invstds[k] + 
                            p_dvars[k]*2*(*p_src - p_means[k])*invnum + 
                            p_dmeans[k]*invnum;


                        ++p_grad;
                        ++p_src;
                        ++p_src_grad;
                    }
                }
            }
        }

    // -----------------------------------------------------------------------------------

        void layer_normalize (
            const double eps,
            resizable_tensor& dest,
            resizable_tensor& means,
            resizable_tensor& invstds,
            const tensor& src,
            const tensor& gamma,
            const tensor& beta
        )
        {
            DLIB_CASSERT(
                have_same_dimensions(gamma, beta) &&
                gamma.k() == src.k() &&
                gamma.nr() == 1 &&
                gamma.nc() == 1 &&
                eps > 0,
                "\nsrc.k():    " << src.k() <<
                "\ngamma.k():  " << gamma.k() <<
                "\ngamma.nr(): " << gamma.nr() <<
                "\ngamma.nc(): " << gamma.nc() <<
                "\nbeta.k():   " << beta.k() <<
                "\nbeta.nr():  " << beta.nr() <<
                "\nbeta.nc():  " << beta.nc() <<
                "\neps:  " << eps
            );

            dest.copy_size(src);
            means.set_size(src.num_samples());
            invstds.set_size(src.num_samples());

            // first compute means and invstds
            means = 0;
            invstds = 0;
            const float* p_src = src.host();
            float* p_invstds = invstds.host();
            float* p_means = means.host();
            const long num = src.nr() * src.nc();
            // compute means, and sum of squares
            for (long n = 0; n < src.num_samples(); ++n)
            {
                for (long k = 0; k < src.k(); ++k)
                {
                    for (long i = 0; i < num; ++i)
                    {
                        p_means[n] += *p_src;
                        p_invstds[n] += (*p_src) * (*p_src);
                        ++p_src;
                    }
                }
            }
            means /= src.k() * num;
            invstds /= src.k () * num;
            // copy data back to host
            invstds.host();
            means.host();

            // compute variances
            for (long n = 0; n < src.num_samples(); ++n)
            {
                p_invstds[n] = 1.0f / std::sqrt(p_invstds[n] - p_means[n] * p_means[n] + eps);
            }

            p_src = src.host();
            float* p_dest = dest.host();
            const float* p_gamma = gamma.host();
            const float* p_beta = beta.host();
            for (long n = 0; n < src.num_samples(); ++n)
            {
                for (long k = 0; k < src.k(); ++k)
                {
                    for (long i = 0; i < num; ++i)
                    {
                        *p_dest = (*p_src - p_means[n]) * p_invstds[n];
                        *p_dest = (*p_dest) * p_gamma[k] + p_beta[k];
                        ++p_src;
                        ++p_dest;
                    }
                }
            }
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
            const long num = src.nr() * src.nc();
            DLIB_CASSERT(src.num_samples() == means.size());
            DLIB_CASSERT(src.num_samples() == invstds.size());
            DLIB_CASSERT(have_same_dimensions(gamma, gamma_grad));
            DLIB_CASSERT(have_same_dimensions(gamma_grad, beta_grad));
            DLIB_CASSERT(gamma.k() == src.k());
            DLIB_CASSERT(gamma.nr() == 1);
            DLIB_CASSERT(gamma.nc() == 1);
            DLIB_CASSERT(have_same_dimensions(gradient_input, src));
            DLIB_CASSERT(have_same_dimensions(gradient_input, src_grad));
            DLIB_CASSERT(eps > 0);

            beta_grad = 0;
            gamma_grad = 0;

            auto p_grad = gradient_input.host();
            auto p_src = src.host();
            const auto p_gamma = gamma.host();
            const auto p_gamma_grad = gamma_grad.host();
            const auto p_beta_grad = beta_grad.host();
            const auto p_invstds = invstds.host();
            const auto p_means = means.host();

            dvars.copy_size(invstds);
            dmeans.copy_size(means);
            dvars = 0;
            dmeans = 0;
            const auto p_dvars = dvars.host();
            const auto p_dmeans = dmeans.host();

            for (long n = 0; n < src.num_samples(); ++n)
            {
                const float invstd_pow = -0.5 * std::pow(p_invstds[n], 3.0f);
                for (long k = 0; k < src.k(); ++k)
                {
                    for (long i = 0; i < num; ++i)
                    {
                        const float x_hat = (*p_src - p_means[n]) * p_invstds[n];
                        p_beta_grad[k] += *p_grad;
                        p_gamma_grad[k] += (*p_grad) * x_hat;

                        const float dx = *p_grad * p_gamma[k];

                        p_dvars[n] += dx * (*p_src - p_means[n]) * invstd_pow;

                        ++p_grad;
                        ++p_src;
                    }
                }
            }

            p_grad = gradient_input.host();
            p_src = src.host();
            const float invnum = 1.0f / (src.k() * num);
            for (long n = 0; n < src.num_samples(); ++n)
            {
                for (long k = 0; k < src.k(); ++k)
                {
                    for (long i = 0; i < num; ++i)
                    {
                        const float dx = *p_grad * p_gamma[k];

                        p_dmeans[n] += -dx * p_invstds[n] + p_dvars[n] * -2 * (*p_src - p_means[n]) * invnum;

                        ++p_grad;
                        ++p_src;
                    }
                }
            }
            p_grad = gradient_input.host();
            p_src = src.host();
            auto p_src_grad = src_grad.host();
            for (long n = 0; n < src.num_samples(); ++n)
            {
                for (long k = 0; k < src.k(); ++k)
                {
                    for (long i = 0; i < num; ++i)
                    {
                        const float dx = *p_grad * p_gamma[k];

                        *p_src_grad += dx * p_invstds[n] +
                            p_dvars[n] * 2 * (*p_src - p_means[n]) * invnum +
                            p_dmeans[n] * invnum;

                        ++p_grad;
                        ++p_src;
                        ++p_src_grad;
                    }
                }
            }
        }

    // -----------------------------------------------------------------------------------

        void rms_normalize(
            const double eps,
            resizable_tensor& dest,
            resizable_tensor& scale,
            const tensor& src,
            const tensor& gamma,
            bool axis_is_nc
        )
        {
            const long ns = src.num_samples();
            const long ks = src.k();
            const long nrs = src.nr();
            const long ncs = src.nc();

            if (axis_is_nc)
            {
                DLIB_CASSERT(gamma.num_samples() == 1 && gamma.k() == 1
                    && gamma.nr() == 1 && gamma.nc() == ncs && eps > 0);

                dest.copy_size(src);
                // One scale per (sample, channel, row), normalize over nc
                scale.set_size(ns, ks, nrs, 1);

                const float* p_src = src.host();
                const float* p_gamma = gamma.host();
                float* p_dest = dest.host();
                float* p_scale = scale.host();

                for (long n = 0; n < ns; ++n)
                    for (long k = 0; k < ks; ++k)
                        for (long i = 0; i < nrs; ++i)
                        {
                            const long row = (n * ks + k) * nrs + i;
                            const float* row_src = p_src + row * ncs;

                            float sum_sq = 0.0f;
                            for (long j = 0; j < ncs; ++j)
                                sum_sq += row_src[j] * row_src[j];
                            const float inv_rms = 1.0f / std::sqrt(sum_sq / ncs + (float)eps);
                            p_scale[row] = inv_rms;

                            float* row_dst = p_dest + row * ncs;
                            for (long j = 0; j < ncs; ++j)
                                row_dst[j] = row_src[j] * inv_rms * p_gamma[j];
                        }
            }
            else
            {
                // Normalize over k. gamma has size ks
                DLIB_CASSERT(gamma.num_samples() == 1 && gamma.k() == 1
                    && gamma.nr() == 1 && gamma.nc() == ks && eps > 0);

                dest.copy_size(src);
                // One scale per (sample, row, col); normalize over k
                scale.set_size(ns, 1, nrs, ncs);

                const float* p_src = src.host();
                const float* p_gamma = gamma.host();
                float* p_dest = dest.host();
                float* p_scale = scale.host();

                // For fc-style with k as embedding dim, the layout is [B, K, NR, NC]
                // where typically nr=1, nc=1. We sum src[n,k,i,j]^2 over k for fixed
                // (n, i, j) and apply scale[n, 0, i, j] elementwise.
                for (long n = 0; n < ns; ++n)
                    for (long i = 0; i < nrs; ++i)
                        for (long j = 0; j < ncs; ++j)
                        {
                            float sum_sq = 0.0f;
                            for (long k = 0; k < ks; ++k)
                            {
                                const long off = ((n * ks + k) * nrs + i) * ncs + j;
                                sum_sq += p_src[off] * p_src[off];
                            }
                            const float inv_rms = 1.0f / std::sqrt(sum_sq / ks + (float)eps);
                            const long sc_idx = (n * nrs + i) * ncs + j;
                            p_scale[sc_idx] = inv_rms;

                            for (long k = 0; k < ks; ++k)
                            {
                                const long off = ((n * ks + k) * nrs + i) * ncs + j;
                                p_dest[off] = p_src[off] * inv_rms * p_gamma[k];
                            }
                        }
            }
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
            const long ns = src.num_samples();
            const long ks = src.k();
            const long nrs = src.nr();
            const long ncs = src.nc();

            gamma_grad = 0;
            dscale.copy_size(scale);
            dscale = 0;

            const float* p_src = src.host();
            const float* p_grad = gradient_input.host();
            const float* p_gamma = gamma.host();
            const float* p_scale = scale.host();
            float* p_gamma_grad = gamma_grad.host();
            float* p_dscale = dscale.host();
            float* p_src_grad = src_grad.host();

            if (axis_is_nc)
            {
                // Pass 1: gamma_grad (per-j accumulation across all rows) and dscale (per-row)
                for (long n = 0; n < ns; ++n)
                    for (long k = 0; k < ks; ++k)
                        for (long i = 0; i < nrs; ++i)
                        {
                            const long row = (n * ks + k) * nrs + i;
                            const float inv_rms = p_scale[row];
                            const float scale_pow = -0.5f * inv_rms * inv_rms * inv_rms;

                            const float* row_src = p_src + row * ncs;
                            const float* row_grad = p_grad + row * ncs;

                            float ds = 0.0f;
                            for (long j = 0; j < ncs; ++j)
                            {
                                const float x_hat = row_src[j] * inv_rms;
                                p_gamma_grad[j] += row_grad[j] * x_hat;
                                const float dx = row_grad[j] * p_gamma[j];
                                ds += dx * row_src[j];
                            }
                            p_dscale[row] = ds * scale_pow;
                        }

                // Pass 2: src_grad combining direct path and path through inv_rms
                const float inv_nc = 1.0f / (float)ncs;
                for (long n = 0; n < ns; ++n)
                    for (long k = 0; k < ks; ++k)
                        for (long i = 0; i < nrs; ++i)
                        {
                            const long row = (n * ks + k) * nrs + i;
                            const float inv_rms = p_scale[row];
                            const float ds = p_dscale[row];
                            const float* row_src = p_src + row * ncs;
                            const float* row_grad = p_grad + row * ncs;
                            float* row_src_grad = p_src_grad + row * ncs;
                            for (long j = 0; j < ncs; ++j)
                            {
                                const float dx = row_grad[j] * p_gamma[j];
                                row_src_grad[j] += dx * inv_rms + ds * 2.0f * row_src[j] * inv_nc;
                            }
                        }
            }
            else
            {
                // Axis = k
                // Pass 1: gamma_grad[k] accumulates over (n,i,j); dscale[n,0,i,j] per (n,i,j)
                for (long n = 0; n < ns; ++n)
                    for (long i = 0; i < nrs; ++i)
                        for (long j = 0; j < ncs; ++j)
                        {
                            const long sc_idx = (n * nrs + i) * ncs + j;
                            const float inv_rms = p_scale[sc_idx];
                            const float scale_pow = -0.5f * inv_rms * inv_rms * inv_rms;

                            float ds = 0.0f;
                            for (long k = 0; k < ks; ++k)
                            {
                                const long off = ((n * ks + k) * nrs + i) * ncs + j;
                                const float x_hat = p_src[off] * inv_rms;
                                p_gamma_grad[k] += p_grad[off] * x_hat;
                                const float dx = p_grad[off] * p_gamma[k];
                                ds += dx * p_src[off];
                            }
                            p_dscale[sc_idx] = ds * scale_pow;
                        }

                // Pass 2
                const float inv_k = 1.0f / (float)ks;
                for (long n = 0; n < ns; ++n)
                    for (long i = 0; i < nrs; ++i)
                        for (long j = 0; j < ncs; ++j)
                        {
                            const long sc_idx = (n * nrs + i) * ncs + j;
                            const float inv_rms = p_scale[sc_idx];
                            const float ds = p_dscale[sc_idx];
                            for (long k = 0; k < ks; ++k)
                            {
                                const long off = ((n * ks + k) * nrs + i) * ncs + j;
                                const float dx = p_grad[off] * p_gamma[k];
                                p_src_grad[off] += dx * inv_rms + ds * 2.0f * p_src[off] * inv_k;
                            }
                        }
            }
        }

    // -----------------------------------------------------------------------------------

        void threshold (
            tensor& data,
            float thresh
        )
        {
            const auto d = data.host();
            for (size_t i = 0; i < data.size(); ++i)
                d[i] = d[i]>thresh ? 1:0;
        }

        void dot (
            const tensor& a,
            const tensor& b,
            tensor& result,
            size_t idx
        )
        {
            DLIB_CASSERT(a.size() == b.size());
            DLIB_CASSERT(idx < result.size());

            const auto aa = a.host();
            const auto bb = b.host();
            auto r = result.host();
            for (size_t i = 0; i < a.size(); ++i)
                r[idx] += aa[i]*bb[i];
        }

    // -----------------------------------------------------------------------------------

        namespace ttimpl
        {
            void softmax(
                const long num_locations,
                const long num_channels,
                tensor& dest,
                const tensor& src,
                operation_mode mode = operation_mode::CHANNEL_WISE
            )
            {
                DLIB_ASSERT(num_channels * num_locations == src.nr() * src.nc() * src.k());
                DLIB_CASSERT(have_same_dimensions(dest, src));
                const auto d = dest.host();
                const auto s = src.host();

                for (long n = 0; n < src.num_samples(); ++n)
                {
                    auto ss = s + num_locations * num_channels * n;
                    auto dd = d + num_locations * num_channels * n;

                    if (mode == operation_mode::CHANNEL_WISE)
                    {
                        for (long i = 0; i < num_locations; ++i)
                        {
                            float max_val = -std::numeric_limits<float>::infinity();
                            for (long k = 0; k < num_channels; ++k)
                                max_val = std::max(max_val, ss[k * num_locations]);

                            float sum = 0.0f;
                            for (long k = 0; k < num_channels; ++k)
                            {
                                dd[k * num_locations] = std::exp(ss[k * num_locations] - max_val);
                                sum += dd[k * num_locations];
                            }
                            for (long k = 0; k < num_channels; ++k)
                                dd[k * num_locations] /= sum;

                            ++ss;
                            ++dd;
                        }
                    }
                    else if (mode == operation_mode::PLANE_WISE)
                    {
                        for (long k = 0; k < num_channels; ++k)
                        {
                            auto s_channel = ss + k * num_locations;
                            auto d_channel = dd + k * num_locations;
                            for (long r = 0; r < src.nr(); ++r)
                            {
                                float max_val = -std::numeric_limits<float>::infinity();
                                for (long c = 0, idx = r * src.nc(); c < src.nc(); ++c, ++idx)
                                    max_val = std::max(max_val, s_channel[idx]);

                                if (max_val == -std::numeric_limits<float>::infinity())
                                {
                                    for (long c = 0, idx = r * src.nc(); c < src.nc(); ++c, ++idx)
                                        d_channel[idx] = 0.0f;
                                }
                                else
                                {
                                    float sum = 0.0f;
                                    for (long c = 0, idx = r * src.nc(); c < src.nc(); ++c, ++idx)
                                    {
                                        d_channel[idx] = std::exp(s_channel[idx] - max_val);
                                        sum += d_channel[idx];
                                    }
                                    for (long c = 0, idx = r * src.nc(); c < src.nc(); ++c, ++idx)
                                        d_channel[idx] /= sum;
                                }
                            }
                        }
                    }
                }
            }

            void softmax_gradient(
                const long num_locations,
                const long num_channels,
                tensor& grad,
                const tensor& dest,
                const tensor& gradient_input,
                operation_mode mode = operation_mode::CHANNEL_WISE
            )
            {
                DLIB_ASSERT(num_channels * num_locations == grad.nr() * grad.nc() * grad.k());
                DLIB_CASSERT(have_same_dimensions(grad, dest));
                DLIB_CASSERT(have_same_dimensions(grad, gradient_input));

                const auto d = dest.host();
                const auto g = grad.host();
                const auto in = gradient_input.host();
                for (long n = 0; n < grad.num_samples(); ++n)
                {
                    const auto d2 = d + num_locations * num_channels * n;
                    const auto g2 = g + num_locations * num_channels * n;
                    const auto in2 = in + num_locations * num_channels * n;

                    if (mode == operation_mode::CHANNEL_WISE)
                    {
                        for (long i = 0; i < num_locations; ++i)
                        {
                            const auto d3 = d2 + i;
                            const auto g3 = g2 + i;
                            const auto in3 = in2 + i;
                            float sum = 0.0f;
                            for (long k = 0; k < num_channels; ++k)
                                sum += -d3[k * num_locations] * in3[k * num_locations];
                            if (is_same_object(gradient_input, grad))
                            {
                                for (long k = 0; k < num_channels; ++k)
                                    g3[k * num_locations] = d3[k * num_locations] * (sum + in3[k * num_locations]);
                            }
                            else
                            {
                                for (long k = 0; k < num_channels; ++k)
                                    g3[k * num_locations] += d3[k * num_locations] * (sum + in3[k * num_locations]);
                            }
                        }
                    }
                    else if (mode == operation_mode::PLANE_WISE)
                    {
                        for (long k = 0; k < num_channels; ++k)
                        {
                            const auto d_channel = d2 + k * num_locations;
                            const auto g_channel = g2 + k * num_locations;
                            const auto in_channel = in2 + k * num_locations;
                            for (long r = 0; r < grad.nr(); ++r)
                            {
                                float sum = 0.0f;
                                for (long c = 0, idx = r * grad.nc(); c < grad.nc(); ++c, ++idx)
                                    sum += -d_channel[idx] * in_channel[idx];
                                if (is_same_object(gradient_input, grad))
                                {
                                    for (long c = 0, idx = r * grad.nc(); c < grad.nc(); ++c, ++idx)
                                        g_channel[idx] = d_channel[idx] * (sum + in_channel[idx]);
                                }
                                else
                                {
                                    for (long c = 0, idx = r * grad.nc(); c < grad.nc(); ++c, ++idx)
                                        g_channel[idx] += d_channel[idx] * (sum + in_channel[idx]);
                                }
                            }
                        }
                    }
                }
            }
        }

    // ----------------------------------------------------------------------------------------

        void softmax(
            tensor& dest,
            const tensor& src,
            operation_mode mode
        )
        {
            DLIB_CASSERT(have_same_dimensions(dest, src));
            DLIB_CASSERT(mode == operation_mode::CHANNEL_WISE || mode == operation_mode::PLANE_WISE, "Invalid softmax mode");
            ttimpl::softmax(src.nr() * src.nc(), src.k(), dest, src, mode);
        }

        void softmax_gradient(
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input,
            operation_mode mode
        )
        {
            DLIB_CASSERT(have_same_dimensions(grad, dest));
            DLIB_CASSERT(have_same_dimensions(grad, gradient_input));
            ttimpl::softmax_gradient(grad.nr() * grad.nc(), grad.k(), grad, dest, gradient_input, mode);
        }

    // ------------------------------------------------------------------------------------

        void softmax_all (
            tensor& dest,
            const tensor& src
        )
        {
            DLIB_CASSERT(have_same_dimensions(dest,src));
            ttimpl::softmax(1, src.nr()*src.nc()*src.k(), dest, src);
        }

        void softmax_all_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input
        )
        {
            DLIB_CASSERT(have_same_dimensions(grad,dest));
            DLIB_CASSERT(have_same_dimensions(grad,gradient_input));
            ttimpl::softmax_gradient(1, grad.nr()*grad.nc()*grad.k(), grad, dest, gradient_input);
        }

    // ------------------------------------------------------------------------------------

        void sigmoid (
            tensor& dest,
            const tensor& src
        )
        {
            const auto d = dest.host();
            const auto s = src.host();
            for (size_t i = 0; i < src.size(); ++i)
                d[i] = 1/(1+std::exp(-s[i]));
        }

        void sigmoid_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input
        )
        {
            const auto g = grad.host();
            const auto d = dest.host();
            const auto in = gradient_input.host();
            if (is_same_object(gradient_input, grad))
            {
                for (size_t i = 0; i < dest.size(); ++i)
                    g[i] = in[i]*d[i]*(1-d[i]);
            }
            else
            {
                for (size_t i = 0; i < dest.size(); ++i)
                    g[i] += in[i]*d[i]*(1-d[i]);
            }
        }

    // ------------------------------------------------------------------------------------

        void mish (
            tensor& dest,
            const tensor& src
        )
        {
            const auto d = dest.host_write_only();
            const auto s = src.host();
            for (size_t i = 0; i < src.size(); ++i)
            {
                const auto e = std::exp(s[i]);
                const auto delta = 2*e + e*e + 2;
                d[i] = s[i] - 2*s[i]/delta;
            }
        }

        void mish_gradient(
            tensor& grad,
            const tensor& src,
            const tensor& gradient_input
        )
        {
            const auto g = grad.host();
            const auto s = src.host();
            const auto in = gradient_input.host();

            const auto calculate_gradient = [](float x)
            {
                if (x >= 8)
                    return 1.f;
                if (x <= -8)
                    return 0.f;

                const auto e = std::exp(x);
                const auto delta = 2*e + e*e + 2;
                const auto omega = 4*(x + 1) + 4*e*e + e*e*e + e*(4*x + 6);
                return e*omega/(delta*delta);
            };

            if (is_same_object(gradient_input, grad))
            {
                for (size_t i = 0; i < src.size(); ++i)
                    g[i] = in[i]*calculate_gradient(s[i]);
            }
            else
            {
                for (size_t i = 0; i < src.size(); ++i)
                    g[i] += in[i]*calculate_gradient(s[i]);
            }
        }

    // ------------------------------------------------------------------------------------

        void relu (
            tensor& dest,
            const tensor& src
        )
        {
            dest = lowerbound(mat(src), 0);
        }

        void relu_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input
        )
        {
            const float* gi = gradient_input.host();
            const float* in = dest.host();
            float* out = grad.host();
            if (is_same_object(grad, gradient_input))
            {
                for (size_t i = 0; i < dest.size(); ++i)
                {
                    if (in[i] > 0)
                        out[i] = gi[i];
                    else
                        out[i] = 0;
                }
            }
            else
            {
                for (size_t i = 0; i < dest.size(); ++i)
                {
                    if (in[i] > 0)
                        out[i] += gi[i];
                }
            }
        }

    // ----------------------------------------------------------------------------------------

        void prelu (
            tensor& dest,
            const tensor& src,
            const tensor& param
        )
        {
            const float p = param.host()[0];
            const float* s = src.host();
            float* d = dest.host();
            for (size_t i = 0; i < dest.size(); ++i)
            {
                if (s[i] > 0)
                    d[i] = s[i];
                else
                    d[i] = p*s[i];
            }
        }

        void prelu_gradient (
            tensor& grad,
            const tensor& src,
            const tensor& gradient_input,
            const tensor& param,
            tensor& params_grad 
        )
        {
            DLIB_CASSERT(is_same_object(grad, gradient_input) == false);
            const float p = param.host()[0];
            const float* gi = gradient_input.host();
            const float* s = src.host();
            float* out = grad.host();
            float pgrad = 0;
            for (size_t i = 0; i < src.size(); ++i)
            {
                if (s[i] > 0)
                {
                    out[i] += gi[i];
                }
                else
                {
                    out[i] += p*gi[i];
                    pgrad += gi[i]*s[i];
                }
            }
            params_grad.host()[0] = pgrad;
        }

    // ------------------------------------------------------------------------------------

        void leaky_relu (
            tensor& dest,
            const tensor& src,
            const float alpha
        )
        {
            const float* s = src.host();
            float* d = dest.host();
            for (size_t i = 0; i < dest.size(); ++i)
            {
                if (s[i] > 0)
                    d[i] = s[i];
                else
                    d[i] = alpha * s[i];
            }
        }

        void leaky_relu_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input,
            const float alpha
        )
        {
            const float* gi = gradient_input.host();
            const float* in = dest.host();
            float* out = grad.host();
            if (is_same_object(grad, gradient_input))
            {
                for (size_t i = 0; i < dest.size(); ++i)
                {
                    if (in[i] > 0)
                        out[i] = gi[i];
                    else
                        out[i] = alpha * gi[i];
                }
            }
            else
            {
                for (size_t i = 0; i < dest.size(); ++i)
                {
                    if (in[i] > 0)
                        out[i] += gi[i];
                    else
                        out[i] += alpha * gi[i];
                }
            }
        }

    // ------------------------------------------------------------------------------------

        void tanh (
            tensor& dest,
            const tensor& src
        )
        {
            const auto d = dest.host();
            const auto s = src.host();
            for (size_t i = 0; i < src.size(); ++i)
                d[i] = std::tanh(s[i]);
        }

        void tanh_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input
        )
        {
            const auto g = grad.host();
            const auto d = dest.host();
            const auto in = gradient_input.host();
            if (is_same_object(grad, gradient_input))
            {
                for (size_t i = 0; i < dest.size(); ++i)
                    g[i] = in[i]*(1-d[i]*d[i]);
            }
            else
            {
                for (size_t i = 0; i < dest.size(); ++i)
                    g[i] += in[i]*(1-d[i]*d[i]);
            }
        }

    // ----------------------------------------------------------------------------------------

        void clipped_relu (
            tensor& dest,
            const tensor& src,
            const float ceiling
        )
        {
            dest = upperbound(lowerbound(mat(src), 0), ceiling);
        }

        void clipped_relu_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input,
            const float ceiling
        )
        {
            const auto out = grad.host();
            const auto in = dest.host();
            const auto gi = gradient_input.host();
            if (is_same_object(grad, gradient_input))
            {
                for (size_t i = 0; i < dest.size(); ++i)
                {
                    if (in[i] > 0 && in[i] < ceiling)
                        out[i] = gi[i];
                    else
                        out[i] = 0;
                }
            }
            else
            {
                for (size_t i = 0; i < dest.size(); ++i)
                {
                    if (in[i] > 0 && in[i] < ceiling)
                        out[i] += gi[i];
                }
            }
        }

    // ----------------------------------------------------------------------------------------

        void elu (
            tensor& dest,
            const tensor& src,
            const float alpha
        )
        {
            const auto d = dest.host();
            const auto s = src.host();
            for (size_t i = 0; i < src.size(); ++i)
            {
                if (s[i] > 0)
                    d[i] = s[i];
                else
                    d[i] = alpha * (std::exp(s[i]) - 1.0f);
            }
        }

        void elu_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input,
            const float alpha
        )
        {
            const auto out = grad.host();
            const auto in = dest.host();
            const auto gi = gradient_input.host();
            if (is_same_object(grad, gradient_input))
            {
                for (size_t i = 0; i < dest.size(); ++i)
                {
                    if (in[i] > 0)
                        out[i] = gi[i];
                    else
                        out[i] = (alpha + in[i]) * gi[i];
                }
            }
            else
            {
                for (size_t i = 0; i < dest.size(); ++i)
                {
                    if (in[i] > 0)
                        out[i] += gi[i];
                    else
                        out[i] += (alpha + in[i]) * gi[i];
                }
            }
        }

    // ----------------------------------------------------------------------------------------

        void gelu (
            tensor& dest,
            const tensor& src
        )
        {
            const auto d = dest.host();
            const auto s = src.host();
            for (size_t i = 0; i < src.size(); ++i)
                d[i] = 0.5f*s[i]*(1.0f + std::erf(s[i]/sqrt_2));
        }

        void gelu_gradient (
            tensor& grad,
            const tensor& src,
            const tensor& gradient_input
        )
        {
            const float beta = 1.0f / std::sqrt(2.0f * pi);
            const auto compute_gradient = [beta](float x)
            {
                const float cdf = 0.5f*(1.0f + std::erf(x/sqrt_2));
                const float pdf = beta*std::exp(-0.5f*x*x);
                return cdf + x * pdf;
            };
            const auto g = grad.host();
            const auto s = src.host();
            const auto in = gradient_input.host();
            if (is_same_object(grad, gradient_input))
            {
                for (size_t i = 0; i < src.size(); ++i)
                    g[i] = in[i]*compute_gradient(s[i]);
            }
            else
            {
                for (size_t i = 0; i < src.size(); ++i)
                    g[i] += in[i]*compute_gradient(s[i]);
            }
        }

    // ----------------------------------------------------------------------------------------

        void smelu (
            tensor& dest,
            const tensor& src,
            const float beta
        )
        {
            const float* s = src.host();
            float* d = dest.host();
            for (size_t i = 0; i < dest.size(); ++i)
            {
                if (s[i] >= beta)
                    d[i] = s[i];
                else if (s[i] <= -beta)
                    d[i] = 0;
                else
                    d[i] = (s[i] + beta) * (s[i] + beta) / (4 * beta);
            }
        }

        void smelu_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input,
            const float beta
        )
        {
            const float* gi = gradient_input.host();
            const float* in = dest.host();
            float* out = grad.host();
            if (is_same_object(grad, gradient_input))
            {
                for (size_t i = 0; i < dest.size(); ++i)
                {
                    if (in[i] >= beta)
                        out[i] = gi[i];
                    else if (in[i] == 0)
                        out[i] = 0;
                    else
                        out[i] = std::sqrt(beta * in[i]) / beta * gi[i];
                }
            }
            else
            {
                for (size_t i = 0; i < dest.size(); ++i)
                {
                    if (in[i] >= beta)
                        out[i] += gi[i];
                    else if (in[i] == 0)
                        continue;
                    else
                        out[i] += std::sqrt(beta * in[i]) / beta * gi[i];
                }
            }
        }

    // ----------------------------------------------------------------------------------------

        void silu (
            tensor& dest,
            const tensor& src
        )
        {
            const auto d = dest.host();
            const auto s = src.host();
            for (size_t i = 0; i < src.size(); ++i)
                d[i] = s[i] * impl::sigmoid(s[i]);
        }

        void silu_gradient (
            tensor& grad,
            const tensor& src,
            const tensor& gradient_input
        )
        {
            const auto g = grad.host();
            const auto s = src.host();
            const auto in = gradient_input.host();
            if (is_same_object(grad, gradient_input))
            {
                for (size_t i = 0; i < src.size(); ++i)
                {
                    const auto sig_s = impl::sigmoid(s[i]);
                    g[i] = in[i] * (sig_s * (1.0f + s[i] * (1.0f - sig_s)));
                }
            }
            else
            {
                for (size_t i = 0; i < src.size(); ++i)
                {
                    const auto sig_s = impl::sigmoid(s[i]);
                    g[i] += in[i] * (sig_s * (1.0f + s[i] * (1.0f - sig_s)));
                }
            }
        }

    // ----------------------------------------------------------------------------------------

        void resize_bilinear (
            tensor& dest,
            long long dest_row_stride,
            long long dest_channel_stride,
            const tensor& src,
            long long src_row_stride,
            long long src_channel_stride
        )
        {
            DLIB_CASSERT(is_same_object(dest, src)==false);
            DLIB_CASSERT(dest.num_samples() == src.num_samples());
            DLIB_CASSERT(dest.k() == src.k());

            if (dest.size() == 0 || src.size() == 0)
                return;

            const float* s = src.host();
            float* d = dest.host();

            parallel_for(0, dest.k()*dest.num_samples(), [&](long i)
            {
                auto simg = sub_image(s+i*src_channel_stride, src.nr(), src.nc(), src_row_stride);
                auto dimg = sub_image(d+i*dest_channel_stride, dest.nr(), dest.nc(), dest_row_stride);

                resize_image(simg, dimg);
            });
        }

        void resize_bilinear_gradient (
            tensor& grad,
            long long grad_row_stride,
            long long grad_channel_stride,
            const tensor& gradient_input,
            long long gradient_input_row_stride,
            long long gradient_input_channel_stride
        )
        {
            DLIB_CASSERT(is_same_object(grad, gradient_input)==false);
            DLIB_CASSERT(gradient_input.num_samples() == grad.num_samples());
            DLIB_CASSERT(gradient_input.k() == grad.k());

            if (gradient_input.size() == 0 || grad.size() == 0)
                return;

            const float* gi = gradient_input.host();
            float* g = grad.host();
            const float x_scale = (grad.nc()-1)/(float)std::max<long>((gradient_input.nc()-1),1);
            const float y_scale = (grad.nr()-1)/(float)std::max<long>((gradient_input.nr()-1),1);
            for (long long samp = 0; samp < gradient_input.num_samples(); ++samp)
            {
                for (long long k = 0; k < gradient_input.k(); ++k)
                {
                    for (long long r = 0; r < gradient_input.nr(); ++r)
                    {
                        const float y = r*y_scale;
                        const long long top    = static_cast<long long>(std::floor(y));
                        const long long bottom = std::min(top+1, grad.nr()-1);
                        const float tb_frac = y - top;
                        for (long long c = 0; c < gradient_input.nc(); ++c)
                        {
                            const float x = c*x_scale;
                            const long long left   = static_cast<long long>(std::floor(x));
                            const long long right  = std::min(left+1, grad.nc()-1);
                            const float lr_frac = x - left;

                            const float tmp = gi[r*gradient_input_row_stride+c];

                            g[top*grad_row_stride+left]     += tmp*(1-tb_frac)*(1-lr_frac);
                            g[top*grad_row_stride+right]    += tmp*(1-tb_frac)*(lr_frac);
                            g[bottom*grad_row_stride+left]  += tmp*(tb_frac)*(1-lr_frac);
                            g[bottom*grad_row_stride+right] += tmp*(tb_frac)*(lr_frac);
                        }
                    }

                    g += grad_channel_stride;
                    gi += gradient_input_channel_stride;
                }
            }
        }

    // ----------------------------------------------------------------------------------------

        void reorg(
            bool add_to,
            tensor& dest,
            const int row_stride,
            const int col_stride,
            const tensor& src
        )
        {
            DLIB_CASSERT(!is_same_object(dest, src), "Destination and source must be distinct objects.");
            DLIB_CASSERT(src.nr() % row_stride == 0, "The number of rows in src must be divisible by row_stride.");
            DLIB_CASSERT(src.nc() % col_stride == 0, "The number of columns in src must be divisible by col_stride.");
            DLIB_CASSERT(dest.num_samples() == src.num_samples(), "The number of samples must match.");
            DLIB_CASSERT(dest.k() == src.k() * row_stride * col_stride, "The number of channels must match.");
            DLIB_CASSERT(dest.nr() == src.nr() / row_stride, "The number of rows must match.");
            DLIB_CASSERT(dest.nc() == src.nc() / col_stride, "The number of columns must match.");

            const float* s = src.host();
            float* d = dest.host();

            const size_t sk = src.k(), snr = src.nr(), snc = src.nc();
            const size_t dk = dest.k(), dnr = dest.nr(), dnc = dest.nc(), dsize = dest.size();

            dlib::parallel_for(0, dsize, [&](long i)
            {
                const size_t out_plane_size = dnr * dnc;
                const size_t out_sample_size = dk * out_plane_size;

                const size_t n = i / out_sample_size;
                const size_t out_idx = i % out_sample_size;
                const size_t out_k = out_idx / out_plane_size;
                const size_t out_rc = out_idx % out_plane_size;
                const size_t out_r = out_rc / dnc;
                const size_t out_c = out_rc % dnc;

                const size_t in_k = out_k % sk;
                const size_t in_r = out_r * row_stride + (out_k / sk) / col_stride;
                const size_t in_c = out_c * col_stride + (out_k / sk) % col_stride;

                const size_t in_idx = ((n * sk + in_k) * snr + in_r) * snc + in_c;

                if (add_to) d[i] += s[in_idx];
                else d[i] = s[in_idx];
            });
        }

        void reorg_gradient(
            bool add_to,
            tensor& grad,
            const int row_stride,
            const int col_stride,
            const tensor& gradient_input
        )
        {
            DLIB_CASSERT(!is_same_object(grad, gradient_input), "Grad and gradient_input must be distinct objects.");
            DLIB_CASSERT(grad.nr() % row_stride == 0, "The number of rows in grad must be divisible by row_stride.");
            DLIB_CASSERT(grad.nc() % col_stride == 0, "The number of columns in grad must be divisible by col_stride.");
            DLIB_CASSERT(grad.num_samples() == gradient_input.num_samples(), "The number of samples in grad and gradient_input must match.");
            DLIB_CASSERT(grad.k() == gradient_input.k() / row_stride / col_stride, "The number of channels in grad must be gradient_input.k() divided by row_stride and col_stride.");
            DLIB_CASSERT(grad.nr() == gradient_input.nr() * row_stride, "The number of rows in grad must be gradient_input.nr() multiplied by row_stride.");
            DLIB_CASSERT(grad.nc() == gradient_input.nc() * col_stride, "The number of columns in grad must be gradient_input.nc() multiplied by col_stride.");

            const float* gi = gradient_input.host();
            float* g = grad.host();

            parallel_for(0, gradient_input.num_samples(), [&](long n)
            {
                for (long k = 0; k < gradient_input.k(); ++k)
                {
                    for (long r = 0; r < gradient_input.nr(); ++r)
                    {
                        for (long c = 0; c < gradient_input.nc(); ++c)
                        {
                                const auto in_idx = tensor_index(gradient_input, n, k, r, c);
                                const auto out_idx = tensor_index(grad,
                                    n,
                                    k % grad.k(),
                                    r * row_stride + (k / grad.k()) / col_stride,
                                    c * col_stride + (k / grad.k()) % col_stride);
                                
                                if (add_to) g[out_idx] += gi[in_idx];
                                else g[out_idx] = gi[in_idx];
                        }
                    }
                }
            });
        }

    // ------------------------------------------------------------------------------------

        void embeddings(
            resizable_tensor& dest,
            const tensor& src,
            const tensor& embs
        )
        {
            DLIB_CASSERT(
                src.nr() > 0 &&
                embs.num_samples() > 0 &&
                embs.k() > 0 &&
                embs.nr() == 1 &&
                embs.nc() == 1,
                "\nsrc.num_samples(): " << src.num_samples() <<
                "\nsrc.k(): " << src.k() <<
                "\nsrc.nr(): " << src.nr() <<
                "\nsrc.nc(): " << src.nc() <<
                "\nembs.num_samples(): " << embs.num_samples() <<
                "\nembs.k(): " << embs.k() <<
                "\nembs.nr(): " << embs.nr() <<
                "\nembs.nc(): " << embs.nc()
            );

            long ns = dest.num_samples(), nk = dest.k(), nr = dest.nr(), nc = dest.nc();
            const float* src_data = src.host();
            float* dest_data = dest.host();
            const float* embs_data = embs.host();
            for (long s = 0; s < ns; ++s)
            {
                for (long k = 0; k < nk; ++k)
                {
                    for (long r = 0; r < nr; ++r)
                    {
                        const unsigned long token_idx = static_cast<unsigned long>(src_data[tensor_index(src, s, k, r, 0)]);
                        if (token_idx < embs.num_samples())
                        {
                            for (long c = 0; c < nc; ++c)
                                dest_data[tensor_index(dest, s, k, r, c)] = embs_data[tensor_index(embs, token_idx, c, 0, 0)];
                        }
                        else
                        {
                            for (long c = 0; c < nc; ++c)
                                dest_data[tensor_index(dest, s, k, r, c)] = 0;
                        }
                    }
                }
            }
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
            DLIB_CASSERT(
                prev.nr() > 0 &&
                gradient_input.num_samples() == prev.num_samples() &&
                gradient_input.k() == prev.k() &&
                gradient_input.nr() == prev.nr() &&
                gradient_input.nc() == grads.k() &&
                grads.num_samples() > 0 &&
                grads.k() > 0 &&
                grads.nr() == 1 &&
                grads.nc() == 1,
                "\ngradient_input.num_samples(): " << gradient_input.num_samples() <<
                "\ngradient_input.k(): " << gradient_input.k() <<
                "\ngradient_input.nr(): " << gradient_input.nr() <<
                "\ngradient_input.nc(): " << gradient_input.nc() <<
                "\nprev.num_samples(): " << prev.num_samples() <<
                "\nprev.k(): " << prev.k() <<
                "\nprev.nr(): " << prev.nr() <<
                "\nprev.nc(): " << prev.nc() <<
                "\ngrads.num_samples(): " << grads.num_samples() <<
                "\ngrads.k(): " << grads.k() <<
                "\ngrads.nr(): " << grads.nr() <<
                "\ngrads.nc(): " << grads.nc()
            );

            const float* prev_data = prev.host();
            const float* gradient_input_data = gradient_input.host();
            const float* freqs_data = freqs.host();
            float* grads_data = grads.host();
            long ns = gradient_input.num_samples(), nk = gradient_input.k();
            long nr = gradient_input.nr(), nc = gradient_input.nc();

            std::vector<dlib::mutex> embedding_mutexes(grads.num_samples());
            parallel_for(0, ns * nk, [&](long i)
                {
                    long s = i / nk;
                    long k = i % nk;

                    for (long r = 0; r < nr; ++r)
                    {
                        const unsigned long token_idx = static_cast<unsigned long>(prev_data[tensor_index(prev, s, k, r, 0)]);
                        if (token_idx < grads.num_samples())
                        {
                            const float freg_token = freqs_data[token_idx];
                            float freq_scale = 1.0f;

                            if (scale && freg_token != 0.0f) freq_scale = std::min(0.15f, std::max(1.0f / freg_token, 1.0f));
                            auto_mutex locker(embedding_mutexes[token_idx]);
                            for (long c = 0; c < nc; ++c)
                            {
                                const float gradient = gradient_input_data[tensor_index(gradient_input, s, k, r, c)];
                                grads_data[tensor_index(grads, token_idx, c, 0, 0)] -= (gradient * learning_rate * freq_scale);
                            }
                        }
                    }
                });
        }

    // ------------------------------------------------------------------------------------

        void puzzle_embeddings(
            resizable_tensor& dest,
            const tensor& tokens,
            const tensor& token_table,
            const tensor& puzzle_table,
            float scale
        )
        {
            DLIB_CASSERT(tokens.nc() == 1 && token_table.num_samples() > 0 &&
                         token_table.nr() == 1 && token_table.nc() == 1);
            DLIB_CASSERT(puzzle_table.size() == 0 || (puzzle_table.k() == token_table.k() &&
                         puzzle_table.nr() == 1 && puzzle_table.nc() == 1));
            DLIB_CASSERT(dest.num_samples() == tokens.num_samples() && dest.k() == tokens.k() &&
                         dest.nr() == tokens.nr() && dest.nc() == token_table.k());

            const long vocab = token_table.num_samples();
            const long puzzles = puzzle_table.size() != 0 ? puzzle_table.num_samples() : 0;
            const long dim = token_table.k();
            const long positions = (long)tokens.size();

            const float* t = tokens.host();
            const float* w = token_table.host();
            const float* q = puzzles > 0 ? puzzle_table.host() : nullptr;
            float* d = dest.host_write_only();

            for (long p = 0; p < positions; ++p)
            {
                const long tok = (long)t[p];
                const float* row = nullptr;
                if (tok >= 0 && tok < vocab)
                    row = w + tok * dim;
                else if (tok >= vocab && tok - vocab < puzzles)
                    row = q + (tok - vocab) * dim;

                float* out = d + p * dim;
                for (long c = 0; c < dim; ++c)
                    out[c] = row ? scale * row[c] : 0.0f;
            }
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
            DLIB_CASSERT(tokens.nc() == 1 && gradient_input.num_samples() == tokens.num_samples() &&
                         gradient_input.k() == tokens.k() && gradient_input.nr() == tokens.nr() &&
                         gradient_input.nc() == token_grad.k());
            DLIB_CASSERT(token_grad.num_samples() > 0 && token_grad.nr() == 1 && token_grad.nc() == 1);
            DLIB_CASSERT(puzzle_table.size() == 0 || puzzle_table.k() == token_grad.k());
            DLIB_CASSERT(puzzle_rate >= 0 && puzzle_decay >= 0);

            const long vocab = token_grad.num_samples();
            const long puzzles = puzzle_table.size() != 0 ? puzzle_table.num_samples() : 0;
            const long dim = token_grad.k();
            const long positions = (long)tokens.size();

            const float* t = tokens.host();
            const float* g = gradient_input.host();
            float* tg = token_grad.host_write_only();
            std::fill(tg, tg + token_grad.size(), 0.0f);

            // The positions naming a puzzle, as (row, position) pairs to group by row.
            std::vector<std::pair<long, long>> named;
            for (long p = 0; p < positions; ++p)
            {
                const long tok = (long)t[p];
                if (tok >= 0 && tok < vocab)
                {
                    float* row = tg + tok * dim;
                    const float* grad = g + p * dim;
                    for (long c = 0; c < dim; ++c)
                        row[c] += scale * grad[c];
                }
                else if (tok >= vocab && tok - vocab < puzzles)
                {
                    named.emplace_back(tok - vocab, p);
                }
            }

            if (named.empty() || puzzle_rate == 0)
                return;

            std::sort(named.begin(), named.end());
            float* q = puzzle_table.host();
            const float keep = 1 - puzzle_rate * puzzle_decay;
            std::vector<float> sum((size_t)dim);
            for (size_t first = 0; first < named.size(); )
            {
                size_t last = first;
                std::fill(sum.begin(), sum.end(), 0.0f);
                while (last < named.size() && named[last].first == named[first].first)
                {
                    const float* grad = g + named[last].second * dim;
                    for (long c = 0; c < dim; ++c)
                        sum[(size_t)c] += grad[c];
                    ++last;
                }

                float* row = q + named[first].first * dim;
                for (long c = 0; c < dim; ++c)
                {
                    const float s = sum[(size_t)c];
                    const float sign = (s > 0) ? 1.0f : (s < 0 ? -1.0f : 0.0f);
                    row[c] = row[c] * keep - puzzle_rate * sign;
                }
                first = last;
            }
        }

    // ------------------------------------------------------------------------------------

        void repeat_channels(
            tensor& dest,
            const tensor& src,
            long repeat_factor
        )
        {
            const long batch_size = src.num_samples();
            const long src_k = src.k();
            const long plane_size = src.nr() * src.nc();
            const long src_sample_stride = src_k * plane_size;
            const long dest_sample_stride = src_k * repeat_factor * plane_size;

            const float* s = src.host();
            float* d = dest.host();

            for (long n = 0; n < batch_size; ++n)
            {
                const float* sample_src = s + n * src_sample_stride;
                float* sample_dst = d + n * dest_sample_stride;

                for (long c = 0; c < src_k; ++c)
                {
                    const float* channel_src = sample_src + c * plane_size;
                    for (long r = 0; r < repeat_factor; ++r)
                    {
                        float* channel_dst = sample_dst + (c * repeat_factor + r) * plane_size;
                        std::memcpy(channel_dst, channel_src, plane_size * sizeof(float));
                    }
                }
            }
        }

        void accumulate_repeated_channels(
            tensor& dest,
            const tensor& src,
            long repeat_factor
        )
        {
            const long batch_size = src.num_samples();
            const long dest_k = dest.k();
            const long plane_size = src.nr() * src.nc();
            const long src_sample_stride = dest_k * repeat_factor * plane_size;
            const long dest_sample_stride = dest_k * plane_size;

            const float* s = src.host();
            float* d = dest.host();

            for (long n = 0; n < batch_size; ++n)
            {
                const float* sample_src = s + n * src_sample_stride;
                float* sample_dst = d + n * dest_sample_stride;

                for (long c = 0; c < dest_k; ++c)
                {
                    float* channel_dst = sample_dst + c * plane_size;
                    for (long r = 0; r < repeat_factor; ++r)
                    {
                        const float* channel_src = sample_src + (c * repeat_factor + r) * plane_size;
                        for (long i = 0; i < plane_size; ++i)
                            channel_dst[i] += channel_src[i];
                    }
                }
            }
        }

    // ------------------------------------------------------------------------------------

        pooling::pooling (
        ) : window_height(0),window_width(0),stride_y(0),stride_x(0),padding_y(0),padding_x(0),do_max_pooling(true)
        {
        }

        void pooling::
        clear(
        )
        {
            window_height = 0;
            window_width = 0;
            stride_y = 0;
            stride_x = 0;
            padding_y = 0;
            padding_x = 0;
        }

        void pooling::
        setup_max_pooling(
            int window_height_,
            int window_width_,
            int stride_y_,
            int stride_x_,
            int padding_y_,
            int padding_x_
        )
        {
            DLIB_CASSERT(window_width_ > 0);
            DLIB_CASSERT(window_height_ > 0);
            DLIB_CASSERT(stride_y_ > 0);
            DLIB_CASSERT(stride_x_ > 0);
            DLIB_CASSERT(0 <= padding_y_ && padding_y_ < window_height_);
            DLIB_CASSERT(0 <= padding_x_ && padding_x_ < window_width_);

            window_height = window_height_;
            window_width = window_width_;
            stride_y = stride_y_;
            stride_x = stride_x_;
            padding_y = padding_y_;
            padding_x = padding_x_;
            do_max_pooling = true;
        }

        void pooling::
        setup_avg_pooling(
            int window_height_,
            int window_width_,
            int stride_y_,
            int stride_x_,
            int padding_y_,
            int padding_x_
        )
        {
            DLIB_CASSERT(window_width_ > 0);
            DLIB_CASSERT(window_height_ > 0);
            DLIB_CASSERT(stride_y_ > 0);
            DLIB_CASSERT(stride_x_ > 0);
            DLIB_CASSERT(0 <= padding_y_ && padding_y_ < window_height_);
            DLIB_CASSERT(0 <= padding_x_ && padding_x_ < window_width_);

            window_height = window_height_;
            window_width = window_width_;
            stride_y = stride_y_;
            stride_x = stride_x_;
            padding_y = padding_y_;
            padding_x = padding_x_;
            do_max_pooling = false;
        }

        void pooling::
        operator() (
            resizable_tensor& dest,
            const tensor& src
        )
        {
            DLIB_CASSERT(window_width > 0);
            DLIB_CASSERT(window_height > 0);
            DLIB_CASSERT(stride_y > 0);
            DLIB_CASSERT(stride_x > 0);
            DLIB_CASSERT(0 <= padding_y && padding_y < window_height);
            DLIB_CASSERT(0 <= padding_x && padding_x < window_width);
            DLIB_CASSERT(window_width  <= src.nc() + 2*padding_x,
                "Pooling windows must be small enough to fit into the padded image.");
            DLIB_CASSERT(window_height <= src.nr() + 2*padding_y,
                "Pooling windows must be small enough to fit into the padded image.");

            dest.set_size(
                 src.num_samples(),
                 src.k(),
                 1+(src.nr()+2*padding_y-window_height)/stride_y,
                 1+(src.nc()+2*padding_x-window_width)/stride_x
                );

            if (src.size() == 0)
            {
                dest = 0;
                return;
            }


            auto d = dest.host();
            const long x_offset = window_width/2 - padding_x;
            const long y_offset = window_height/2 - padding_y;
            if (does_max_pooling())
            {
                for (long n = 0; n < dest.num_samples(); ++n)
                {
                    for (long k = 0; k < dest.k(); ++k)
                    {
                        auto simg = image_plane(src,n,k);
                        auto dimg = d + (n*dest.k() + k)*dest.nr()*dest.nc();

                        for (long r = 0; r < dest.nr(); ++r)
                        {
                            for (long c = 0; c < dest.nc(); ++c)
                            {
                                auto win = centered_rect(c*stride_x+x_offset,
                                    r*stride_y+y_offset,
                                    window_width,
                                    window_height);
                                dimg[r*dest.nc() + c] = max(subm_clipped(simg,win));
                            }
                        }
                    }
                }
            }
            else
            {
                for (long n = 0; n < dest.num_samples(); ++n)
                {
                    for (long k = 0; k < dest.k(); ++k)
                    {
                        auto simg = image_plane(src,n,k);
                        auto dimg = d + (n*dest.k() + k)*dest.nr()*dest.nc();

                        for (long r = 0; r < dest.nr(); ++r)
                        {
                            for (long c = 0; c < dest.nc(); ++c)
                            {
                                auto win = centered_rect(c*stride_x+x_offset,
                                    r*stride_y+y_offset,
                                    window_width,
                                    window_height);
                                dimg[r*dest.nc() + c] = mean(subm_clipped(simg,win));
                            }
                        }
                    }
                }
            }

        }

        void pooling::get_gradient(
            const tensor& gradient_input, 
            const tensor& dest,
            const tensor& src,
            tensor& grad 
        )
        {
            DLIB_CASSERT(have_same_dimensions(gradient_input,dest));
            DLIB_CASSERT(have_same_dimensions(src,grad));


            if (src.size() == 0)
            {
                return;
            }


            auto gi = gradient_input.host();
            auto g = grad.host();
            const long x_offset = window_width/2 - padding_x;
            const long y_offset = window_height/2 - padding_y;
            if (does_max_pooling())
            {
                for (long n = 0; n < dest.num_samples(); ++n)
                {
                    for (long k = 0; k < dest.k(); ++k)
                    {
                        auto simg = image_plane(src,n,k);
                        auto gimg = g + (n*grad.k() + k)*grad.nr()*grad.nc();
                        auto giimg = gi + (n*dest.k() + k)*dest.nr()*dest.nc();
                        auto imgbox = get_rect(simg);

                        for (long r = 0; r < dest.nr(); ++r)
                        {
                            for (long c = 0; c < dest.nc(); ++c)
                            {
                                auto win = centered_rect(c*stride_x+x_offset,
                                    r*stride_y+y_offset,
                                    window_width,
                                    window_height).intersect(imgbox);
                                auto p = max_point(subm(simg,win))+win.tl_corner();
                                gimg[p.y()*grad.nc()+p.x()] += giimg[r*dest.nc()+c];
                            }
                        }
                    }
                }
            }
            else
            {
                for (long n = 0; n < dest.num_samples(); ++n)
                {
                    for (long k = 0; k < dest.k(); ++k)
                    {
                        auto simg = image_plane(src,n,k);
                        auto gimg = g + (n*grad.k() + k)*grad.nr()*grad.nc();
                        auto giimg = gi + (n*dest.k() + k)*dest.nr()*dest.nc();
                        auto imgbox = get_rect(simg);

                        for (long r = 0; r < dest.nr(); ++r)
                        {
                            for (long c = 0; c < dest.nc(); ++c)
                            {
                                auto win = centered_rect(c*stride_x+x_offset,
                                    r*stride_y+y_offset,
                                    window_width,
                                    window_height).intersect(imgbox);
                                // A window outside the image has no pixel to update.
                                if (win.is_empty())
                                    continue;
                                const float delta = giimg[r*dest.nc()+c]/win.area();
                                for (long y = win.top(); y <= win.bottom(); ++y)
                                {
                                    for (long x = win.left(); x <= win.right(); ++x)
                                    {
                                        gimg[y*grad.nc()+x] += delta;
                                    }
                                }
                            }
                        }
                    }
                }
            }

        }

    // ------------------------------------------------------------------------------------

        void img2col(
            matrix<float>& output,
            const tensor& data,
            long n,
            long filter_nr,
            long filter_nc,
            long stride_y,
            long stride_x,
            long padding_y,
            long padding_x
        )
        {
            const auto d = data.host() + data.k()*data.nr()*data.nc()*n;
            const rectangle boundary = get_rect(data);

            const long out_nr = 1+(data.nr()+2*padding_y-filter_nr)/stride_y;
            const long out_nc = 1+(data.nc()+2*padding_x-filter_nc)/stride_x;

            output.set_size(out_nr*out_nc, 
                            data.k()*filter_nr*filter_nc);
            DLIB_CASSERT(output.size() != 0);
            float* t = &output(0,0);

            // now fill in the Toeplitz output matrix for the n-th sample in data.  
            long cnt = 0;
            const long max_r = data.nr() + padding_y-(filter_nr-1);
            const long max_c = data.nc() + padding_x-(filter_nc-1);
            for (long r = -padding_y; r < max_r; r+=stride_y)
            {
                for (long c = -padding_x; c < max_c; c+=stride_x)
                {
                    for (long k = 0; k < data.k(); ++k)
                    {
                        for (long y = 0; y < filter_nr; ++y)
                        {
                            for (long x = 0; x < filter_nc; ++x)
                            {
                                DLIB_ASSERT(cnt < output.size());
                                long xx = c+x;
                                long yy = r+y;
                                if (boundary.contains(xx,yy))
                                    *t = d[(k*data.nr() + yy)*data.nc() + xx];
                                else
                                    *t = 0;
                                ++t;
                                ++cnt;
                            }
                        }
                    }
                }
            }
        }

        void col2img(
            const matrix<float>& output,
            tensor& data,
            long n,
            long filter_nr,
            long filter_nc,
            long stride_y,
            long stride_x,
            long padding_y,
            long padding_x
        )
        {
            const auto d = data.host() + data.k()*data.nr()*data.nc()*n;
            const rectangle boundary = get_rect(data);

            DLIB_CASSERT(output.size() != 0);
            const float* t = &output(0,0);

            // now fill in the Toeplitz output matrix for the n-th sample in data.  
            const long max_r = data.nr() + padding_y-(filter_nr-1);
            const long max_c = data.nc() + padding_x-(filter_nc-1);
            for (long r = -padding_y; r < max_r; r+=stride_y)
            {
                for (long c = -padding_x; c < max_c; c+=stride_x)
                {
                    for (long k = 0; k < data.k(); ++k)
                    {
                        for (long y = 0; y < filter_nr; ++y)
                        {
                            for (long x = 0; x < filter_nc; ++x)
                            {
                                long xx = c+x;
                                long yy = r+y;
                                if (boundary.contains(xx,yy))
                                    d[(k*data.nr() + yy)*data.nc() + xx] += *t;
                                ++t;
                            }
                        }
                    }
                }
            }
        }

        void tensor_conv::operator() (
            const bool add_to_output,
            resizable_tensor& output,
            const tensor& data,
            const tensor& filters
        )
        {
            DLIB_CASSERT(last_stride_y > 0 && last_stride_x > 0, "You must call setup() before calling this function.");
            output.set_size(data.num_samples(),
                            filters.num_samples(),
                            1+(data.nr()+2*last_padding_y-filters.nr())/last_stride_y,
                            1+(data.nc()+2*last_padding_x-filters.nc())/last_stride_x);
            (*this)(add_to_output, static_cast<tensor&>(output),data,filters);
        }

        void tensor_conv::operator() (
            const bool add_to_output,
            tensor& output,
            const tensor& data,
            const tensor& filters
        )
        {
            DLIB_CASSERT(is_same_object(output,data) == false);
            DLIB_CASSERT(is_same_object(output,filters) == false);
            DLIB_CASSERT(filters.k() == data.k());
            DLIB_CASSERT(last_stride_y > 0 && last_stride_x > 0, "You must call setup() before calling this function.");
            DLIB_CASSERT(filters.nr() <= data.nr() + 2*last_padding_y,
                "Filter windows must be small enough to fit into the padded image.");
            DLIB_CASSERT(filters.nc() <= data.nc() + 2*last_padding_x,
                "Filter windows must be small enough to fit into the padded image.");

            DLIB_CASSERT(output.num_samples() == data.num_samples());
            DLIB_CASSERT(output.k() == filters.num_samples());
            DLIB_CASSERT(output.nr() == 1+(data.nr()+2*last_padding_y-filters.nr())/last_stride_y);
            DLIB_CASSERT(output.nc() == 1+(data.nc()+2*last_padding_x-filters.nc())/last_stride_x);


            matrix<float> temp;
            for (long n = 0; n < data.num_samples(); ++n)
            {
                img2col(temp, data, n, filters.nr(), filters.nc(), last_stride_y, last_stride_x, last_padding_y, last_padding_x);

                if (add_to_output)
                    output.add_to_sample(n, mat(filters)*trans(temp));
                else 
                    output.set_sample(n, mat(filters)*trans(temp));
            }
        }

        void tensor_conv::operator() (
            const bool add_to_output,
            resizable_tensor& output,
            const tensor& data,
            const tensor& filters,
            const tensor& biases,
            bool use_relu
        )
        {
            DLIB_CASSERT(filters.num_samples() == biases.k());
            (*this)(add_to_output, output,data,filters);
            tt::add(1, output, 1, biases);
            if (use_relu) tt::relu(output, output);
        }

        void tensor_conv::operator() (
            const bool add_to_output,
            tensor& output,
            const tensor& data,
            const tensor& filters,
            const tensor& biases,
            bool use_relu
        )
        {
            DLIB_CASSERT(filters.num_samples() == biases.k());
            (*this)(add_to_output, output, data, filters);
            tt::add(1, output, 1, biases);
            if (use_relu) tt::relu(output, output);
        }


    // ------------------------------------------------------------------------------------

        void tensor_conv::
        get_gradient_for_data (
            const bool add_to_output,
            const tensor& gradient_input, 
            const tensor& filters,
            tensor& data_gradient
        )
        {
            matrix<float> temp;
            if (!add_to_output)
                data_gradient = 0;
            for (long n = 0; n < gradient_input.num_samples(); ++n)
            {
                auto gi = mat(gradient_input.host()+gradient_input.k()*gradient_input.nr()*gradient_input.nc()*n,
                              gradient_input.k(),
                              gradient_input.nr()*gradient_input.nc());
                                    

                temp = trans(gi)*mat(filters);
                col2img(temp, data_gradient, n, filters.nr(), filters.nc(), last_stride_y, last_stride_x, last_padding_y, last_padding_x);
            }
        }

    // ------------------------------------------------------------------------------------

        void tensor_conv::
        get_gradient_for_filters (
            const bool add_to_output,
            const tensor& gradient_input, 
            const tensor& data,
            tensor& filters_gradient
        )
        {
            matrix<float> temp;
            for (long n = 0; n < gradient_input.num_samples(); ++n)
            {
                auto gi = mat(gradient_input.host()+gradient_input.k()*gradient_input.nr()*gradient_input.nc()*n,
                              gradient_input.k(),
                              gradient_input.nr()*gradient_input.nc());


                img2col(temp, data, n, filters_gradient.nr(), filters_gradient.nc(), last_stride_y, last_stride_x, last_padding_y, last_padding_x);
                if (n == 0)
                {
                    if (add_to_output)
                        filters_gradient += gi*temp;
                    else
                        filters_gradient = gi*temp;
                }
                else
                {
                    filters_gradient += gi*temp;
                }
            }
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
            const size_t dest_sample_size = static_cast<size_t>(dest.nc() * dest.nr() * dest.k());
            const size_t src_sample_size = static_cast<size_t>(src.nc() * src.nr() * src.k());

            const size_t block_size = count_k * dest.nc() * dest.nr();

            DLIB_CASSERT(dest.num_samples() == src.num_samples() &&
                dest.nc() == src.nc() && dest.nr() == src.nr(), "All sources should fit into dest tensor size");
            DLIB_CASSERT(dest.k() - dest_k_offset >= count_k, "Not enough space in dest tensor");
            DLIB_CASSERT(src.k() - src_k_offset >= count_k, "Not enough space in src tensor");

            float* dest_p = dest.host() + dest_k_offset * dest.nc() * dest.nr();
            const float* src_p = src.host() + src_k_offset * src.nc() * src.nr();

            for (long i = 0; i < src.num_samples(); ++i)
            {
                if (add_to)
                {
                    for (size_t j = 0; j < block_size; ++j)
                        dest_p[j] += src_p[j];
                }
                else
                {
                    ::memcpy(dest_p, src_p, block_size * sizeof(float));
                }

                dest_p += dest_sample_size;
                src_p  += src_sample_size;
            }
        }

    // ------------------------------------------------------------------------------------

        void copy_tensor(
            bool add_to,
            tensor& dest,
            size_t dk, size_t dnr, size_t dnc,
            const tensor& src,
            size_t sk, size_t snr, size_t snc,
            size_t k, size_t nr, size_t nc
        )
        {
            size_t dest_stride_sample = static_cast<size_t>(dest.nc() * dest.nr() * dest.k());
            size_t dest_stride_k      = static_cast<size_t>(dest.nc() * dest.nr());
            size_t dest_stride_nr     = static_cast<size_t>(dest.nc());

            size_t src_stride_sample = static_cast<size_t>(src.nc() * src.nr() * src.k());
            size_t src_stride_k      = static_cast<size_t>(src.nc() * src.nr());
            size_t src_stride_nr     = static_cast<size_t>(src.nc());

            DLIB_CASSERT(dest.num_samples() == src.num_samples(), "All sources should fit into dest tensor size");
            DLIB_CASSERT(dest.k() - dk >= k &&
                dest.nr() - dnr >= nr &&
                dest.nc() - dnc >= nc, "Not enough space in dest tensor");
            DLIB_CASSERT(src.k() - sk >= k &&
                src.nr() - snr >= nr &&
                src.nc() - snc >= nc, "Not enough space in src tensor");

            float* dest_p = dest.host() + dk * dest_stride_k \
                                        + dnr * dest_stride_nr \
                                        + dnc;

            const float* src_p = src.host() + sk * src_stride_k \
                                            + snr * src_stride_nr \
                                            + snc;

            for (long i = 0; i < src.num_samples(); ++i)
            {
                float* dest_channel_p = dest_p;
                const float* src_channel_p = src_p;

                for (long j = 0; j < k; ++j)
                {
                    float* dest_row_p = dest_channel_p;
                    const float* src_row_p = src_channel_p;

                    for (long r = 0; r < nr; ++r)
                    {
                        if (add_to)
                        {
                            for (size_t c = 0; c < nc; ++c)
                                dest_row_p[c] += src_row_p[c];
                        }
                        else
                        {
                            ::memcpy(dest_row_p, src_row_p, nc * sizeof(float));
                        }

                        dest_row_p += dest_stride_nr;
                        src_row_p += src_stride_nr;
                    }

                    dest_channel_p += dest_stride_k;
                    src_channel_p += src_stride_k;
                }

                dest_p += dest_stride_sample;
                src_p  += src_stride_sample;
            }
        }

    // ------------------------------------------------------------------------------------

        void transpose(
            bool add,
            tensor& dest,
            const tensor& src            
        )
        {
            DLIB_CASSERT(dest.num_samples() == src.num_samples() &&
                dest.k() == src.k() &&
                dest.nr() == src.nc() &&
                dest.nc() == src.nr(),
                "Incompatible tensor dimensions.");

            const float* src_data = src.host();
            float* dest_data = dest.host();

            const long num_samples = src.num_samples();
            const long k_dim = src.k();
            const long src_nr = src.nr();
            const long src_nc = src.nc();
            const long dest_nr = dest.nr();
            const long dest_nc = dest.nc();

            parallel_for(0, num_samples * k_dim, [&](long i) {
                const long n = i / k_dim;
                const long k = i % k_dim;
                const long src_nk_offset = (n * src.k() + k) * src_nr;
                const long dest_nk_offset = (n * dest.k() + k) * dest_nr;

                for (long r = 0; r < src_nr; ++r) {
                    for (long c = 0; c < src_nc; ++c) {
                        const long src_idx = (src_nk_offset + r) * src_nc + c;
                        const long dest_idx = (dest_nk_offset + c) * dest_nc + r;

                        if (add) dest_data[dest_idx] += src_data[src_idx];
                        else dest_data[dest_idx] = src_data[src_idx];
                    }
                }
            });
        }

    // ------------------------------------------------------------------------------------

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
            DLIB_CASSERT(state.num_samples() == batch_size);
            DLIB_CASSERT(state.k() == num_channels);
            DLIB_CASSERT(state.nr() == seq_len);
            DLIB_CASSERT(state.nc() == feature_dim);
            DLIB_CASSERT(halt_params.size() == feature_dim + 1);
            DLIB_CASSERT(logits.size() == batch_size * seq_len);
            DLIB_CASSERT(halt_probs.size() == batch_size * seq_len);
            DLIB_CASSERT(active_mask.size() == batch_size * seq_len);

            const float* state_ptr = state.host();
            const float* W_halt = halt_params.host();
            const float b_halt = halt_params.host()[feature_dim];
            const float* mask_ptr = active_mask.host();
            float* logit_ptr = logits.host();
            float* halt_ptr = halt_probs.host();

            const float inv_channels = 1.0f / static_cast<float>(num_channels);

            for (long b = 0; b < batch_size; ++b)
            {
                for (long s = 0; s < seq_len; ++s)
                {
                    const long pos = b * seq_len + s;

                    // Inactive positions: set to zero for deterministic state
                    if (mask_ptr[pos] < 0.5f) {
                        logit_ptr[pos] = 0.0f;
                        halt_ptr[pos] = 0.0f;
                        continue;
                    }

                    // Compute halting logit: z = W_halt^T * state + b_halt
                    float logit = b_halt;
                    for (long c = 0; c < num_channels; ++c)
                    {
                        for (long f = 0; f < feature_dim; ++f)
                        {
                            const long idx = ((b * num_channels + c) * seq_len + s) * feature_dim + f;
                            logit += W_halt[f] * state_ptr[idx] * inv_channels;
                        }
                    }
                    logit_ptr[pos] = logit;

                    // Halting probability: h = sigmoid(z)
                    halt_ptr[pos] = 1.0f / (1.0f + std::exp(-logit));
                }
            }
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
            DLIB_CASSERT(grad_params.size() == feature_dim + 1);
            DLIB_CASSERT(grad_state.size() == state.size());
            DLIB_CASSERT(gradient_input.size() == state.size());
            DLIB_CASSERT(state.num_samples() == batch_size);
            DLIB_CASSERT(state.k() == num_channels);
            DLIB_CASSERT(state.nr() == seq_len);
            DLIB_CASSERT(state.nc() == feature_dim);
            DLIB_CASSERT(halt_probs.size() == batch_size * seq_len);
            DLIB_CASSERT(halt_params.size() == feature_dim + 1);
            DLIB_CASSERT(active_mask.size() == batch_size * seq_len);
            DLIB_CASSERT(n_steps.size() == batch_size * seq_len);
            DLIB_CASSERT(final_state.size() == state.size());

            float* grad_W_halt = grad_params.host();
            float* grad_b_halt = grad_params.host() + feature_dim;
            float* grad_state_ptr = grad_state.host();

            const float* grad_in = gradient_input.host();
            const float* state_ptr = state.host();
            const float* halt_ptr = halt_probs.host();
            const float* W_halt = halt_params.host();
            const float* mask_ptr = active_mask.host();
            const float* n_steps_ptr = n_steps.host();
            const float* final_state_ptr = final_state.host();

            const float inv_channels = 1.0f / static_cast<float>(num_channels);

            for (long b = 0; b < batch_size; ++b)
            {
                for (long s = 0; s < seq_len; ++s)
                {
                    const long pos = b * seq_len + s;

                    // Skip inactive positions
                    if (mask_ptr[pos] < 0.5f) continue;

                    const long N_t = static_cast<long>(n_steps_ptr[pos]);

                    // Skip if current step is beyond this position's computation
                    if (current_step >= N_t) continue;

                    // Skip final step (no halt gradient needed)
                    const bool is_final_step = (current_step == N_t - 1);
                    if (is_final_step) continue;

                    const float h = halt_ptr[pos];

                    // Compute diff_term = sum over features of grad_in * (state - final_state)
                    float diff_term = 0.0f;
                    for (long c = 0; c < num_channels; ++c)
                    {
                        for (long f = 0; f < feature_dim; ++f)
                        {
                            const long idx = ((b * num_channels + c) * seq_len + s) * feature_dim + f;
                            diff_term += grad_in[idx] * (state_ptr[idx] - final_state_ptr[idx]);
                        }
                    }

                    // Apply ponder penalty only in training mode
                    float grad_h = diff_term;
                    if (!gradient_check_mode) grad_h -= ponder_penalty;

                    // Skip if gradient is negligible (only in training mode)
                    if (!gradient_check_mode && std::abs(grad_h) <= 1e-10f) continue;

                    // Sigmoid gradient: d_sigmoid/d_logit = h * (1 - h)
                    const float sig_grad = h * (1.0f - h);
                    const float grad_logit = grad_h * sig_grad;

                    // Accumulate gradients
                    for (long c = 0; c < num_channels; ++c)
                    {
                        for (long f = 0; f < feature_dim; ++f)
                        {
                            const long idx = ((b * num_channels + c) * seq_len + s) * feature_dim + f;
                            grad_W_halt[f] += grad_logit * state_ptr[idx] * inv_channels;
                            grad_state_ptr[idx] += grad_logit * W_halt[f] * inv_channels;
                        }
                    }
                    *grad_b_halt += grad_logit;
                }
            }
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
            DLIB_CASSERT(output.size() == state.size());
            DLIB_CASSERT(output.size() == batch_size * num_channels * seq_len * feature_dim);
            DLIB_CASSERT(weights.size() == batch_size * seq_len);
            DLIB_CASSERT(active_mask.size() == batch_size * seq_len);

            float* out_ptr = output.host();
            const float* state_ptr = state.host();
            const float* weight_ptr = weights.host();
            const float* mask_ptr = active_mask.host();

            for (long b = 0; b < batch_size; ++b)
            {
                for (long s = 0; s < seq_len; ++s)
                {
                    const long pos = b * seq_len + s;

                    if (mask_ptr[pos] < 0.5f) continue;

                    const float w = weight_ptr[pos];

                    for (long c = 0; c < num_channels; ++c)
                    {
                        for (long f = 0; f < feature_dim; ++f)
                        {
                            const long idx = ((b * num_channels + c) * seq_len + s) * feature_dim + f;
                            out_ptr[idx] += w * state_ptr[idx];
                        }
                    }
                }
            }
        }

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
            DLIB_CASSERT(gradients.size() == batch_size * num_channels * seq_len * feature_dim);
            DLIB_CASSERT(n_steps.size() == batch_size * seq_len);

            const float* steps_ptr = n_steps.host();
            float* grad_ptr = gradients.host();
            const float inv_max_steps = 1.0f / static_cast<float>(max_steps);

            for (long b = 0; b < batch_size; ++b)
            {
                for (long s = 0; s < seq_len; ++s)
                {
                    const long pos = b * seq_len + s;
                    const float depth = steps_ptr[pos];
                    const float scale = 1.0f / (1.0f + 0.1f * depth * inv_max_steps);

                    for (long c = 0; c < num_channels; ++c)
                    {
                        for (long f = 0; f < feature_dim; ++f)
                        {
                            const long idx = ((b * num_channels + c) * seq_len + s) * feature_dim + f;
                            grad_ptr[idx] *= scale;
                        }
                    }
                }
            }
        }

    // ------------------------------------------------------------------------------------
    
// -----------------------------------------------------------------------------------

        void broadcast_row (
            tensor& dest,
            const tensor& row
        )
        {
            DLIB_CASSERT(row.size() == (size_t)dest.nc());
            if (dest.size() == 0) return;

            const float* r = row.host();
            float* d = dest.host_write_only();
            const long nc = dest.nc();
            const long rows = (long)(dest.size() / (size_t)nc);
            for (long i = 0; i < rows; ++i)
                std::memcpy(d + i*nc, r, (size_t)nc*sizeof(float));
        }

    // -----------------------------------------------------------------------------------

        void act_mark_active(
            tensor& active_mask,
            tensor& active_count,
            const tensor& cumulative_halting,
            float halt_threshold
        )
        {
            const long total_positions = cumulative_halting.size();
            float* mask = active_mask.host_write_only();
            const float* cum = cumulative_halting.host();

            long active = 0;
            for (long pos = 0; pos < total_positions; ++pos)
            {
                const bool still_running = cum[pos] < halt_threshold;
                mask[pos] = still_running ? 1.0f : 0.0f;
                if (still_running) ++active;
            }
            active_count.host_write_only()[0] = static_cast<float>(active);
        }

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
            const long total_positions = cumulative_halting.size();

            float* cum = cumulative_halting.host();
            float* rem = remainders.host();
            float* steps = n_steps.host();
            float* weights = step_weights.host();
            const float* probs = halt_probs.host();
            const float* mask = active_mask.host();

            for (long pos = 0; pos < total_positions; ++pos)
            {
                if (mask[pos] < 0.5f) continue;

                const float h = probs[pos];
                const float new_cum = cum[pos] + h;

                if (new_cum >= halt_threshold || step == max_steps - 1)
                {
                    weights[pos] = rem[pos];
                    steps[pos] = static_cast<float>(step + 1);
                    cum[pos] = halt_threshold;
                }
                else
                {
                    weights[pos] = h;
                    cum[pos] = new_cum;
                    rem[pos] -= h;
                }
            }
        }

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
            float* dst = final_state.host();
            const float* src = step_state.host();
            const float* steps = n_steps.host();

            for (long b = 0; b < batch_size; ++b)
            {
                for (long s = 0; s < seq_len; ++s)
                {
                    const long pos = b * seq_len + s;
                    if (static_cast<long>(steps[pos]) != step + 1) continue;

                    for (long c = 0; c < num_channels; ++c)
                    {
                        for (long f = 0; f < feature_dim; ++f)
                        {
                            const long idx = ((b * num_channels + c) * seq_len + s) * feature_dim + f;
                            dst[idx] = src[idx];
                        }
                    }
                }
            }
        }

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
            float* grad = grad_state.host();
            const float* g_in = gradient_input.host();
            const float* weights = step_weights.host();
            const float* mask = active_mask.host();
            const float* steps = n_steps.host();

            for (long b = 0; b < batch_size; ++b)
            {
                for (long s = 0; s < seq_len; ++s)
                {
                    const long pos = b * seq_len + s;
                    if (mask[pos] < 0.5f) continue;
                    if (step >= static_cast<long>(steps[pos])) continue;

                    const float p_n = weights[pos];
                    for (long c = 0; c < num_channels; ++c)
                    {
                        for (long f = 0; f < feature_dim; ++f)
                        {
                            const long idx = ((b * num_channels + c) * seq_len + s) * feature_dim + f;
                            grad[idx] += p_n * g_in[idx];
                        }
                    }
                }
            }
        }

        void apply_rotary_positional_embedding(
            bool is_backward,
            resizable_tensor& data,
            const resizable_tensor& cos_cache,
            const resizable_tensor& sin_cache)
        {
            const long batch_size = data.num_samples();
            const long num_heads = data.k();
            const long seq_len = data.nr();
            const long d_head = data.nc();
            const long half_d = d_head / 2;

            DLIB_CASSERT(cos_cache.nr() == seq_len, "cos_cache rows must match seq_len");
            DLIB_CASSERT(cos_cache.nc() == half_d, "cos_cache cols must be d_head/2");
            DLIB_CASSERT(sin_cache.nr() == seq_len, "sin_cache rows must match seq_len");
            DLIB_CASSERT(sin_cache.nc() == half_d, "sin_cache cols must be d_head/2");

            const bool is_odd = (d_head % 2 != 0);
            const long rot_dim = is_odd ? d_head - 1 : d_head;

            float* data_ptr = data.host();
            const float* cos_ptr = cos_cache.host();
            const float* sin_ptr = sin_cache.host();

            const size_t total_elements = batch_size * num_heads * seq_len * half_d;

            parallel_for(0, total_elements, [&](long idx)
                {
                    const long pair_idx = idx % half_d;
                    const long pos = (idx / half_d) % seq_len;
                    const long head = (idx / (half_d * seq_len)) % num_heads;
                    const long batch = idx / (half_d * seq_len * num_heads);

                    const long dim_i = pair_idx * 2;
                    if (dim_i >= rot_dim) return;

                    const long data_offset = ((batch * num_heads + head) * seq_len + pos) * d_head + dim_i;
                    const long trig_offset = pos * half_d + pair_idx;

                    const float c = cos_ptr[trig_offset];
                    const float s = sin_ptr[trig_offset];
                    const float x0 = data_ptr[data_offset];
                    const float x1 = data_ptr[data_offset + 1];

                    if (!is_backward)
                    {
                        // Forward: [cos -sin] [x0]
                        //          [sin  cos] [x1]
                        data_ptr[data_offset] = x0 * c - x1 * s;
                        data_ptr[data_offset + 1] = x0 * s + x1 * c;
                    }
                    else
                    {
                        // Backward (inverse rotation): [cos  sin] [x0]
                        //                              [-sin cos] [x1]
                        data_ptr[data_offset] = x0 * c + x1 * s;
                        data_ptr[data_offset + 1] = -x0 * s + x1 * c;
                    }
                });
        }

    // ------------------------------------------------------------------------------------

        void split_heads(
            bool add_to,
            tensor& dst,
            const tensor& src
        )
        {
            DLIB_CASSERT(src.k() == 1);
            DLIB_CASSERT(dst.num_samples() == src.num_samples());
            DLIB_CASSERT(dst.nr() == src.nr());
            DLIB_CASSERT(src.nc() == dst.k() * dst.nc());
            DLIB_CASSERT(!is_same_object(dst, src));

            const long B = dst.num_samples();
            const long NHEADS = dst.k();
            const long N = dst.nr();
            const long HDIM = dst.nc();

            const float* s = src.host();
            float* d = dst.host();

            // src layout: [B, 1, N, NHEADS*HDIM], offset = ((b*1 + 0)*N + n)*NHEADS*HDIM + h*HDIM + j
            // dst layout: [B, NHEADS, N, HDIM],   offset = ((b*NHEADS + h)*N + n)*HDIM + j
            for (long b = 0; b < B; ++b)
            {
                for (long h = 0; h < NHEADS; ++h)
                {
                    for (long n = 0; n < N; ++n)
                    {
                        const float* s_row = s + (b * N + n) * NHEADS * HDIM + h * HDIM;
                        float* d_row = d + ((b * NHEADS + h) * N + n) * HDIM;
                        if (add_to)
                        {
                            for (long j = 0; j < HDIM; ++j) d_row[j] += s_row[j];
                        }
                        else
                        {
                            std::memcpy(d_row, s_row, HDIM * sizeof(float));
                        }
                    }
                }
            }
        }

        void merge_heads(
            bool add_to,
            tensor& dst,
            const tensor& src
        )
        {
            DLIB_CASSERT(dst.k() == 1);
            DLIB_CASSERT(dst.num_samples() == src.num_samples());
            DLIB_CASSERT(dst.nr() == src.nr());
            DLIB_CASSERT(dst.nc() == src.k() * src.nc());
            DLIB_CASSERT(!is_same_object(dst, src));

            const long B = src.num_samples();
            const long NHEADS = src.k();
            const long N = src.nr();
            const long HDIM = src.nc();

            const float* s = src.host();
            float* d = dst.host();

            // src layout: [B, NHEADS, N, HDIM],   offset = ((b*NHEADS + h)*N + n)*HDIM + j
            // dst layout: [B, 1, N, NHEADS*HDIM], offset = ((b*1 + 0)*N + n)*NHEADS*HDIM + h*HDIM + j
            for (long b = 0; b < B; ++b)
            {
                for (long h = 0; h < NHEADS; ++h)
                {
                    for (long n = 0; n < N; ++n)
                    {
                        const float* s_row = s + ((b * NHEADS + h) * N + n) * HDIM;
                        float* d_row = d + (b * N + n) * NHEADS * HDIM + h * HDIM;
                        if (add_to)
                        {
                            for (long j = 0; j < HDIM; ++j) d_row[j] += s_row[j];
                        }
                        else
                        {
                            std::memcpy(d_row, s_row, HDIM * sizeof(float));
                        }
                    }
                }
            }
        }

    // ------------------------------------------------------------------------------------

        void geodesic_update(
            tensor& x,
            const tensor& g,
            float scale,
            float bias,
            long depth
        )
        {
            DLIB_CASSERT(have_same_dimensions(x, g));
            DLIB_CASSERT(depth > 0);
            DLIB_CASSERT(!is_same_object(x, g));
            if (x.size() == 0) return;
            const long nc = x.nc();
            const long rows = static_cast<long>(x.size()) / nc;
            const double quarter = 0.78539816339744830962;
            float* xp = x.host();
            const float* gp = g.host();
            // The sums run in double precision: the outputs of some mixers reach 1e14.
            for (long r = 0; r < rows; ++r)
            {
                float* xr = xp + r * nc;
                const float* gr = gp + r * nc;
                double xx = 0, xg = 0;
                for (long i = 0; i < nc; ++i)
                {
                    xx += static_cast<double>(xr[i]) * xr[i];
                    xg += static_cast<double>(xr[i]) * gr[i];
                }
                const double along = xg / std::max(xx, 1e-12);
                double tt = 0;
                for (long i = 0; i < nc; ++i)
                {
                    const double v = gr[i] - along * xr[i];
                    tt += v * v;
                }
                const double norm = std::max(std::sqrt(tt), 1e-8);
                const double radius = std::max(std::sqrt(xx), 1e-6);
                double theta = std::min(norm / radius, quarter);
                theta = std::min((theta * scale + bias) / static_cast<double>(depth), quarter);
                const double c = std::cos(theta), s = std::sin(theta) * radius / norm;
                for (long i = 0; i < nc; ++i)
                    xr[i] = static_cast<float>(xr[i] * c + (gr[i] - along * xr[i]) * s);
            }
        }

    // ------------------------------------------------------------------------------------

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
            float eps
        )
        {
            const long N = static_cast<long>(norms.size()) / 2;
            const long H = static_cast<long>(misc.size()) / 2;
            DLIB_CASSERT(N >= 2 && N % 2 == 0 && H > 0);
            const long R = static_cast<long>(bias.size()) / (2 * N * H);
            DLIB_CASSERT(R > 0);
            const long P = static_cast<long>(mo.size()) / (H * R);
            DLIB_CASSERT(P > 0);
            const long T = static_cast<long>(in.size()) / (H * (2 * P + 3));
            DLIB_CASSERT(T > 0 && static_cast<long>(dyn.size()) % T == 0);
            const long S = static_cast<long>(dyn.size()) / T - 2 * R * N;
            DLIB_CASSERT(S >= 0 && S <= N / 2);
            DLIB_CASSERT(static_cast<long>(bias.size()) == 2 * H * R * N && static_cast<long>(mo.size()) == H * R * P);
            DLIB_CASSERT(static_cast<long>(mxz.size()) == 2 * H * R * P);
            DLIB_CASSERT(static_cast<long>(in.size()) == T * H * (2 * P + 3));
            DLIB_CASSERT(static_cast<long>(out.size()) == T * H * P);
            DLIB_CASSERT(static_cast<long>(state.size()) == H * S + H * P * N + H * R * N + H * P);

            const double pi = 3.14159265358979323846;
            const float* inp = in.host();
            const float* dy = dyn.host();
            const float* gam = norms.host();
            const float* bs = bias.host();
            const float* ms = misc.host();
            const float* mxzp = mxz.host();
            const float* mop = mo.host();
            float* st = state.host();
            float* op = out.host_write_only();
            auto softplus = [](double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); };

            /* The inputs and the outputs of the states of each token, normalized, and the turn
               of each of its angles for a step of one: the heads share them. */
            const long row_values = 2 * R * N;
            std::vector<float> normed(static_cast<size_t>(T * row_values));
            std::vector<double> turn(static_cast<size_t>(T * S));
            for (long t = 0; t < T; ++t)
            {
                const float* token = dy + t * (row_values + S);
                for (long j = 0; j < 2 * R; ++j)
                {
                    const float* row = token + j * N;
                    const float* g = gam + (j < R ? 0 : N);
                    float ss = 0;
                    for (long n = 0; n < N; ++n) ss += row[n] * row[n];
                    const float scale = 1.0f / std::sqrt(ss / N + eps);
                    float* to = normed.data() + t * row_values + j * N;
                    for (long n = 0; n < N; ++n) to[n] = row[n] * scale * g[n];
                }
                for (long i = 0; i < S; ++i)
                    turn[static_cast<size_t>(t * S + i)] = std::tanh(static_cast<double>(token[row_values + i])) * pi;
            }

            // The heads are independent of one another; each takes the tokens in their order.
            parallel_for(0, H, [&](long h)
            {
                float* angle = st + h * S;
                float* channels = st + H * S + h * P * N;
                float* k_before = st + H * S + H * P * N + h * R * N;
                float* x_before = st + H * S + H * P * N + H * R * N + h * P;
                const float* bias_k = bs + h * 2 * R * N;
                const float* bias_q = bias_k + R * N;
                const float* mx = mxzp + h * 2 * R * P;
                const float* mz = mx + R * P;
                const float* mout = mop + h * R * P;
                const float skip = ms[H + h];
                std::vector<float> k(static_cast<size_t>(R * N)), q(static_cast<size_t>(R * N));
                std::vector<float> cs(static_cast<size_t>(S)), sn(static_cast<size_t>(S));
                std::vector<float> now(static_cast<size_t>(R)), before(static_cast<size_t>(R));
                std::vector<float> y(static_cast<size_t>(R));
                for (long t = 0; t < T; ++t)
                {
                    const float* head = inp + (t * H + h) * (2 * P + 3);
                    const float* z = head;
                    const float* x = head + P;
                    const double step = softplus(static_cast<double>(head[2 * P]) + ms[h]);
                    const double decay = std::min(-softplus(static_cast<double>(head[2 * P + 1])), -1e-4);
                    const double trapezoid = 1.0 / (1.0 + std::exp(-static_cast<double>(head[2 * P + 2])));
                    const double kept = std::exp(decay * step);
                    const float alpha = static_cast<float>(kept);
                    const float beta = static_cast<float>((1.0 - trapezoid) * step * kept);
                    const float gamma = static_cast<float>(trapezoid * step);

                    // The angles of the head, kept within one turn; the rotations read them as the state holds them.
                    for (long i = 0; i < S; ++i)
                    {
                        double sum = angle[i] + turn[static_cast<size_t>(t * S + i)] * step;
                        sum -= 2 * pi * std::floor((sum + pi) / (2 * pi));
                        angle[i] = static_cast<float>(sum);
                        cs[static_cast<size_t>(i)] = std::cos(angle[i]);
                        sn[static_cast<size_t>(i)] = std::sin(angle[i]);
                    }
                    // The inputs and the outputs of the states of the head: their biases, then the rotation.
                    const float* rows = normed.data() + t * row_values;
                    for (long r = 0; r < R; ++r)
                    {
                        float* kr = k.data() + r * N;
                        float* qr = q.data() + r * N;
                        for (long n = 0; n < N; ++n)
                        {
                            kr[n] = rows[r * N + n] + bias_k[r * N + n];
                            qr[n] = rows[(R + r) * N + n] + bias_q[r * N + n];
                        }
                        for (long i = 0; i < S; ++i)
                        {
                            const float c = cs[static_cast<size_t>(i)], s = sn[static_cast<size_t>(i)];
                            const float a = kr[i], b = kr[i + N / 2];
                            kr[i] = a * c - b * s;
                            kr[i + N / 2] = a * s + b * c;
                            const float u = qr[i], v = qr[i + N / 2];
                            qr[i] = u * c - v * s;
                            qr[i + N / 2] = u * s + v * c;
                        }
                    }
                    for (long p = 0; p < P; ++p)
                    {
                        for (long r = 0; r < R; ++r)
                        {
                            now[static_cast<size_t>(r)] = gamma * x[p] * mx[r * P + p];
                            before[static_cast<size_t>(r)] = beta * x_before[p] * mx[r * P + p];
                            y[static_cast<size_t>(r)] = 0;
                        }
                        // The state of the channel takes its inputs by the trapezoid rule and gives its outputs.
                        float* s = channels + p * N;
                        for (long n = 0; n < N; ++n)
                        {
                            float v = alpha * s[n];
                            for (long r = 0; r < R; ++r)
                                v += before[static_cast<size_t>(r)] * k_before[r * N + n]
                                    + now[static_cast<size_t>(r)] * k[static_cast<size_t>(r * N + n)];
                            s[n] = v;
                            for (long r = 0; r < R; ++r)
                                y[static_cast<size_t>(r)] += v * q[static_cast<size_t>(r * N + n)];
                        }
                        float sum = 0;
                        for (long r = 0; r < R; ++r)
                        {
                            const float gate = z[p] * mz[r * P + p];
                            const float o = y[static_cast<size_t>(r)] + skip * x[p] * mx[r * P + p];
                            sum += gate / (1.0f + std::exp(-gate)) * o * mout[r * P + p];
                        }
                        op[(t * H + h) * P + p] = sum;
                    }
                    // What the next token reads of this one.
                    std::memcpy(k_before, k.data(), sizeof(float) * static_cast<size_t>(R * N));
                    std::memcpy(x_before, x, sizeof(float) * static_cast<size_t>(P));
                }
            });
        }

    // ------------------------------------------------------------------------------------

        namespace
        {
            // The sizes of a short convolution: B sequences of T steps of C channels, K taps D steps
            // apart, the H steps of history before each sequence.
            struct conv1d_sizes
            {
                long B, T, C, K, D, H;
            };

            conv1d_sizes check_conv1d(const tensor& x, const tensor& w, long dilation, const tensor& history)
            {
                DLIB_CASSERT(x.k() == 1 && x.nr() > 0 && x.nc() > 0);
                DLIB_CASSERT(dilation >= 1);
                DLIB_CASSERT(w.size() > 0 && w.size() % static_cast<size_t>(x.nc()) == 0);
                conv1d_sizes s;
                s.B = x.num_samples();
                s.T = x.nr();
                s.C = x.nc();
                s.K = static_cast<long>(w.size()) / s.C;
                s.D = dilation;
                s.H = (s.K - 1) * dilation;
                DLIB_CASSERT(history.size() == 0 || (history.num_samples() == s.B && history.k() == 1
                    && history.nr() == s.H && history.nc() == s.C));
                return s;
            }

            // The row of channels of step s of sequence b, from x or from the history; nullptr before both.
            inline const float* conv1d_row(const conv1d_sizes& s, const float* x, const float* history, long b,
                long step)
            {
                if (step >= 0) return x + (b * s.T + step) * s.C;
                if (history && step >= -s.H) return history + (b * s.H + s.H + step) * s.C;
                return nullptr;
            }
        }

        void causal_conv1d(
            resizable_tensor& out,
            const tensor& x,
            const tensor& w,
            long dilation,
            bool apply_silu,
            const tensor& history
        )
        {
            const conv1d_sizes s = check_conv1d(x, w, dilation, history);
            DLIB_CASSERT(!is_same_object(out, x) && !is_same_object(out, w) && !is_same_object(out, history));
            out.copy_size(x);
            const float* xp = x.host();
            const float* wp = w.host();
            const float* hp = history.size() != 0 ? history.host() : nullptr;
            float* op = out.host();
            parallel_for(0, s.B * s.T, [&](long bt)
            {
                const long b = bt / s.T, t = bt % s.T;
                float* row = op + bt * s.C;
                for (long c = 0; c < s.C; ++c) row[c] = 0;
                for (long j = 0; j < s.K; ++j)
                {
                    const float* in = conv1d_row(s, xp, hp, b, t - (s.K - 1 - j) * s.D);
                    if (!in) continue;
                    for (long c = 0; c < s.C; ++c) row[c] += wp[c * s.K + j] * in[c];
                }
                if (apply_silu)
                    for (long c = 0; c < s.C; ++c) row[c] = row[c] / (1.0f + std::exp(-row[c]));
            });
        }

        void causal_conv1d_gradient(
            tensor& x_grad,
            tensor& w_grad,
            const tensor& gradient_input,
            const tensor& x,
            const tensor& w,
            long dilation,
            bool apply_silu,
            const tensor& history
        )
        {
            const conv1d_sizes s = check_conv1d(x, w, dilation, history);
            DLIB_CASSERT(have_same_dimensions(gradient_input, x) && have_same_dimensions(x_grad, x));
            DLIB_CASSERT(w_grad.size() == w.size());
            // The gradient at the sums of the convolution, behind the activation.
            resizable_tensor dv;
            if (apply_silu)
            {
                causal_conv1d(dv, x, w, dilation, false, history);
                float* d = dv.host();
                const float* gi = gradient_input.host();
                for (size_t i = 0; i < dv.size(); ++i)
                {
                    const float sig = 1.0f / (1.0f + std::exp(-d[i]));
                    d[i] = gi[i] * sig * (1.0f + d[i] * (1.0f - sig));
                }
            }
            else
            {
                dv = gradient_input;
            }
            const float* dp = dv.host();
            const float* xp = x.host();
            const float* wp = w.host();
            const float* hp = history.size() != 0 ? history.host() : nullptr;
            float* xg = x_grad.host();
            // Each step receives the gradients of the later steps its taps reach.
            parallel_for(0, s.B * s.T, [&](long bt)
            {
                const long b = bt / s.T, step = bt % s.T;
                float* row = xg + bt * s.C;
                for (long j = 0; j < s.K; ++j)
                {
                    const long t = step + (s.K - 1 - j) * s.D;
                    if (t >= s.T) continue;
                    const float* d = dp + (b * s.T + t) * s.C;
                    for (long c = 0; c < s.C; ++c) row[c] += wp[c * s.K + j] * d[c];
                }
            });
            // The taps, by blocks of channels that read consecutive values of each row.
            const long block = 64;
            float* wg = w_grad.host();
            parallel_for(0, (s.C + block - 1) / block, [&](long cb)
            {
                const long c0 = cb * block, c1 = std::min(s.C, c0 + block);
                std::vector<double> sums(static_cast<size_t>((c1 - c0) * s.K), 0.0);
                for (long b = 0; b < s.B; ++b)
                {
                    for (long t = 0; t < s.T; ++t)
                    {
                        const float* d = dp + (b * s.T + t) * s.C;
                        for (long j = 0; j < s.K; ++j)
                        {
                            const float* in = conv1d_row(s, xp, hp, b, t - (s.K - 1 - j) * s.D);
                            if (!in) continue;
                            for (long c = c0; c < c1; ++c)
                                sums[static_cast<size_t>((c - c0) * s.K + j)] += static_cast<double>(d[c]) * in[c];
                        }
                    }
                }
                for (long c = c0; c < c1; ++c)
                    for (long j = 0; j < s.K; ++j)
                        wg[c * s.K + j] = static_cast<float>(sums[static_cast<size_t>((c - c0) * s.K + j)]);
            });
        }

    // ------------------------------------------------------------------------------------

        namespace
        {
            /* The sizes of a gated delta network: B sequences of T tokens, Hk key heads of Dk
               values, Hv value heads of Dv values, G value heads for each key head, and the width
               W of the rows of qkv. */
            struct delta_sizes
            {
                long B, T, Hk, Dk, Hv, Dv, G, W;
            };

            delta_sizes check_delta(const tensor& qkv, const tensor& gates, long key_heads, long key_dim,
                long value_heads)
            {
                DLIB_CASSERT(qkv.k() == 1 && qkv.nr() > 0);
                DLIB_CASSERT(key_heads > 0 && key_dim > 0 && value_heads > 0 && value_heads % key_heads == 0);
                delta_sizes s;
                s.B = qkv.num_samples();
                s.T = qkv.nr();
                s.Hk = key_heads;
                s.Dk = key_dim;
                s.Hv = value_heads;
                s.G = value_heads / key_heads;
                s.W = qkv.nc();
                const long values = s.W - 2 * key_heads * key_dim;
                DLIB_CASSERT(values > 0 && values % value_heads == 0,
                    "qkv.nc() must hold the queries and keys of the key heads and the values of the value heads");
                s.Dv = values / value_heads;
                DLIB_CASSERT(gates.num_samples() == s.B && gates.k() == 1 && gates.nr() == s.T
                    && gates.nc() == 2 * value_heads);
                return s;
            }

            // The query and the key of a key head for a token, normalized and scaled as gated_delta_rule() says.
            inline void delta_query_key(const delta_sizes& s, const float* row, long hk, float query_scale,
                bool normalize_qk, float* q, float* k)
            {
                const float* qr = row + hk * s.Dk;
                const float* kr = row + s.Hk * s.Dk + hk * s.Dk;
                float qs = query_scale, ks = 1;
                if (normalize_qk)
                {
                    double qq = 0, kk = 0;
                    for (long i = 0; i < s.Dk; ++i)
                    {
                        qq += static_cast<double>(qr[i]) * qr[i];
                        kk += static_cast<double>(kr[i]) * kr[i];
                    }
                    qs = static_cast<float>(query_scale / std::sqrt(qq + 1e-6));
                    ks = static_cast<float>(1.0 / std::sqrt(kk + 1e-6));
                }
                for (long i = 0; i < s.Dk; ++i)
                {
                    q[i] = qr[i] * qs;
                    k[i] = kr[i] * ks;
                }
            }

            /* One token through the state S of a head: S = a*S, u = trans(S)*k, delta = beta*(v - u),
               S = S + k*trans(delta).  u and delta receive their Dv values. */
            inline void delta_step(const delta_sizes& s, float* S, const float* k, const float* v, float a,
                float beta, float* u, float* delta)
            {
                for (long j = 0; j < s.Dv; ++j) u[j] = 0;
                for (long i = 0; i < s.Dk; ++i)
                {
                    const float* Si = S + i * s.Dv;
                    const float ki = k[i];
                    for (long j = 0; j < s.Dv; ++j) u[j] += Si[j] * ki;
                }
                for (long j = 0; j < s.Dv; ++j)
                {
                    u[j] *= a;
                    delta[j] = beta * (v[j] - u[j]);
                }
                for (long i = 0; i < s.Dk; ++i)
                {
                    float* Si = S + i * s.Dv;
                    const float ki = k[i];
                    for (long j = 0; j < s.Dv; ++j) Si[j] = a * Si[j] + ki * delta[j];
                }
            }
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
            long chunk
        )
        {
            const delta_sizes s = check_delta(qkv, gates, key_heads, key_dim, value_heads);
            DLIB_CASSERT(state.size() == 0 || (state.num_samples() == s.B && state.k() == s.Hv
                && state.nr() == s.Dk && state.nc() == s.Dv));
            DLIB_CASSERT(chunk >= 0);
            DLIB_CASSERT(!is_same_object(out, qkv) && !is_same_object(out, gates) && !is_same_object(out, state));
            out.set_size(s.B, 1, s.T, s.Hv * s.Dv);
            const long chunks = chunk > 0 ? (s.T + chunk - 1) / chunk : 0;
            if (chunk > 0) checkpoints.set_size(s.B, s.Hv, chunks, s.Dk * s.Dv);
            const float* in = qkv.host();
            const float* gp = gates.host();
            float* op = out.host();
            float* sp = state.size() != 0 ? state.host() : nullptr;
            float* cp = chunk > 0 ? checkpoints.host() : nullptr;
            const long cells = s.Dk * s.Dv;
            parallel_for(0, s.B * s.Hv, [&](long bh)
            {
                const long b = bh / s.Hv, h = bh % s.Hv, hk = h / s.G;
                std::vector<float> S(static_cast<size_t>(cells), 0.0f), q(static_cast<size_t>(s.Dk)),
                    k(static_cast<size_t>(s.Dk)), u(static_cast<size_t>(s.Dv)), delta(static_cast<size_t>(s.Dv));
                if (sp) std::memcpy(S.data(), sp + bh * cells, sizeof(float) * static_cast<size_t>(cells));
                for (long t = 0; t < s.T; ++t)
                {
                    if (cp && t % chunk == 0)
                        std::memcpy(cp + (bh * chunks + t / chunk) * cells, S.data(),
                            sizeof(float) * static_cast<size_t>(cells));
                    const float* row = in + (b * s.T + t) * s.W;
                    const float* g = gp + (b * s.T + t) * 2 * s.Hv;
                    delta_query_key(s, row, hk, query_scale, normalize_qk, q.data(), k.data());
                    delta_step(s, S.data(), k.data(), row + 2 * s.Hk * s.Dk + h * s.Dv, std::exp(g[h]),
                        g[s.Hv + h], u.data(), delta.data());
                    float* o = op + (b * s.T + t) * s.Hv * s.Dv + h * s.Dv;
                    for (long j = 0; j < s.Dv; ++j) o[j] = 0;
                    for (long i = 0; i < s.Dk; ++i)
                    {
                        const float* Si = S.data() + i * s.Dv;
                        const float qi = q[static_cast<size_t>(i)];
                        for (long j = 0; j < s.Dv; ++j) o[j] += Si[j] * qi;
                    }
                }
                if (sp) std::memcpy(sp + bh * cells, S.data(), sizeof(float) * static_cast<size_t>(cells));
            });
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
            long chunk
        )
        {
            const delta_sizes s = check_delta(qkv, gates, key_heads, key_dim, value_heads);
            DLIB_CASSERT(chunk > 0);
            const long chunks = (s.T + chunk - 1) / chunk;
            const long cells = s.Dk * s.Dv;
            DLIB_CASSERT(checkpoints.num_samples() == s.B && checkpoints.k() == s.Hv && checkpoints.nr() == chunks
                && checkpoints.nc() == cells);
            DLIB_CASSERT(gradient_input.num_samples() == s.B && gradient_input.k() == 1 && gradient_input.nr() == s.T
                && gradient_input.nc() == s.Hv * s.Dv);
            DLIB_CASSERT(have_same_dimensions(qkv_grad, qkv) && have_same_dimensions(gates_grad, gates));
            const float* in = qkv.host();
            const float* gp = gates.host();
            const float* cp = checkpoints.host();
            const float* gi = gradient_input.host();
            float* dqkv = qkv_grad.host();
            float* dgates = gates_grad.host();
            /* One task per key head of a sequence: its value heads run one after the other and add
               the gradients of their queries and keys, which then cross the normalization. */
            parallel_for(0, s.B * s.Hk, [&](long bk)
            {
                const long b = bk / s.Hk, hk = bk % s.Hk;
                const size_t dk = static_cast<size_t>(s.Dk), dv = static_cast<size_t>(s.Dv);
                std::vector<float> dqn(static_cast<size_t>(s.T) * dk, 0.0f), dkn(static_cast<size_t>(s.T) * dk, 0.0f);
                std::vector<float> before(static_cast<size_t>(chunk * cells)), S(static_cast<size_t>(cells)),
                    dS(static_cast<size_t>(cells)), q(dk), k(dk), u(dv), delta(dv), ddelta(dv), du(dv);
                for (long h = hk * s.G; h < (hk + 1) * s.G; ++h)
                {
                    std::fill(dS.begin(), dS.end(), 0.0f);
                    for (long c = chunks - 1; c >= 0; --c)
                    {
                        const long t0 = c * chunk, t1 = std::min(s.T, t0 + chunk);
                        // The states before each token of the run, from its checkpoint.
                        std::memcpy(S.data(), cp + ((b * s.Hv + h) * chunks + c) * cells,
                            sizeof(float) * static_cast<size_t>(cells));
                        for (long t = t0; t < t1; ++t)
                        {
                            std::memcpy(before.data() + (t - t0) * cells, S.data(),
                                sizeof(float) * static_cast<size_t>(cells));
                            const float* row = in + (b * s.T + t) * s.W;
                            const float* g = gp + (b * s.T + t) * 2 * s.Hv;
                            delta_query_key(s, row, hk, query_scale, normalize_qk, q.data(), k.data());
                            delta_step(s, S.data(), k.data(), row + 2 * s.Hk * s.Dk + h * s.Dv, std::exp(g[h]),
                                g[s.Hv + h], u.data(), delta.data());
                        }
                        // Then the tokens of the run backward.
                        for (long t = t1 - 1; t >= t0; --t)
                        {
                            const float* row = in + (b * s.T + t) * s.W;
                            const float* v = row + 2 * s.Hk * s.Dk + h * s.Dv;
                            const float* g = gp + (b * s.T + t) * 2 * s.Hv;
                            const float a = std::exp(g[h]), beta = g[s.Hv + h];
                            delta_query_key(s, row, hk, query_scale, normalize_qk, q.data(), k.data());
                            const float* prev = before.data() + (t - t0) * cells;
                            // u = a*trans(prev)*k and delta = beta*(v - u)
                            std::fill(u.begin(), u.end(), 0.0f);
                            for (long i = 0; i < s.Dk; ++i)
                                for (long j = 0; j < s.Dv; ++j) u[j] += prev[i * s.Dv + j] * k[i];
                            for (long j = 0; j < s.Dv; ++j)
                            {
                                u[j] *= a;
                                delta[j] = beta * (v[j] - u[j]);
                            }
                            const float* go = gi + (b * s.T + t) * s.Hv * s.Dv + h * s.Dv;
                            float* dqt = dqn.data() + t * s.Dk;
                            float* dkt = dkn.data() + t * s.Dk;
                            // The outputs trans(S)*q with S = a*prev + k*trans(delta).
                            for (long i = 0; i < s.Dk; ++i)
                            {
                                double sum = 0;
                                for (long j = 0; j < s.Dv; ++j)
                                {
                                    const float st = a * prev[i * s.Dv + j] + k[i] * delta[j];
                                    sum += static_cast<double>(st) * go[j];
                                    dS[i * s.Dv + j] += q[i] * go[j];
                                }
                                dqt[i] += static_cast<float>(sum);
                            }
                            // S = S' + k*trans(delta)
                            std::fill(ddelta.begin(), ddelta.end(), 0.0f);
                            for (long i = 0; i < s.Dk; ++i)
                            {
                                double sum = 0;
                                for (long j = 0; j < s.Dv; ++j)
                                {
                                    sum += static_cast<double>(dS[i * s.Dv + j]) * delta[j];
                                    ddelta[j] += dS[i * s.Dv + j] * k[i];
                                }
                                dkt[i] += static_cast<float>(sum);
                            }
                            // delta = beta*(v - u)
                            float* dvt = dqkv + (b * s.T + t) * s.W + 2 * s.Hk * s.Dk + h * s.Dv;
                            double dbeta = 0;
                            for (long j = 0; j < s.Dv; ++j)
                            {
                                dvt[j] = beta * ddelta[j];
                                du[j] = -beta * ddelta[j];
                                dbeta += static_cast<double>(ddelta[j]) * (v[j] - u[j]);
                            }
                            // u = trans(S')*k with S' = a*prev, then S' = a*prev.
                            double dg = 0;
                            for (long i = 0; i < s.Dk; ++i)
                            {
                                double sum = 0;
                                for (long j = 0; j < s.Dv; ++j)
                                {
                                    const float sp = a * prev[i * s.Dv + j];
                                    const float d = dS[i * s.Dv + j] + k[i] * du[j];
                                    sum += static_cast<double>(sp) * du[j];
                                    dg += static_cast<double>(d) * sp;
                                    dS[i * s.Dv + j] = a * d;
                                }
                                dkt[i] += static_cast<float>(sum);
                            }
                            float* dgt = dgates + (b * s.T + t) * 2 * s.Hv;
                            dgt[h] = static_cast<float>(dg);
                            dgt[s.Hv + h] = static_cast<float>(dbeta);
                        }
                    }
                }
                // The queries and keys before their normalization and their scale.
                for (long t = 0; t < s.T; ++t)
                {
                    const float* row = in + (b * s.T + t) * s.W;
                    const float* qr = row + hk * s.Dk;
                    const float* kr = row + s.Hk * s.Dk + hk * s.Dk;
                    float* dq = dqkv + (b * s.T + t) * s.W + hk * s.Dk;
                    float* dkk = dqkv + (b * s.T + t) * s.W + s.Hk * s.Dk + hk * s.Dk;
                    const float* dqt = dqn.data() + t * s.Dk;
                    const float* dkt = dkn.data() + t * s.Dk;
                    if (!normalize_qk)
                    {
                        for (long i = 0; i < s.Dk; ++i)
                        {
                            dq[i] = query_scale * dqt[i];
                            dkk[i] = dkt[i];
                        }
                        continue;
                    }
                    double qq = 0, kk = 0, qd = 0, kd = 0;
                    for (long i = 0; i < s.Dk; ++i)
                    {
                        qq += static_cast<double>(qr[i]) * qr[i];
                        kk += static_cast<double>(kr[i]) * kr[i];
                    }
                    const double qi = 1.0 / std::sqrt(qq + 1e-6), ki = 1.0 / std::sqrt(kk + 1e-6);
                    for (long i = 0; i < s.Dk; ++i)
                    {
                        qd += qr[i] * qi * query_scale * dqt[i];
                        kd += kr[i] * ki * dkt[i];
                    }
                    for (long i = 0; i < s.Dk; ++i)
                    {
                        dq[i] = static_cast<float>(qi * (query_scale * dqt[i] - qr[i] * qi * qd));
                        dkk[i] = static_cast<float>(ki * (dkt[i] - kr[i] * ki * kd));
                    }
                }
            });
        }

    // ------------------------------------------------------------------------------------

        namespace
        {
            inline float delta_softplus(float x)
            {
                return x > 20.0f ? x : std::log1p(std::exp(x));
            }
        }

        void delta_rule_gates(
            tensor& gates,
            const tensor& raw,
            const tensor& decay,
            const tensor& bias
        )
        {
            const long H = static_cast<long>(decay.size());
            DLIB_CASSERT(H > 0 && static_cast<long>(bias.size()) == H && raw.nc() == 2 * H);
            DLIB_CASSERT(have_same_dimensions(gates, raw));
            const long rows = static_cast<long>(raw.size()) / raw.nc();
            const float* rp = raw.host();
            const float* A = decay.host();
            const float* dt = bias.host();
            float* gp = gates.host();
            for (long r = 0; r < rows; ++r)
            {
                const float* in = rp + r * 2 * H;
                float* g = gp + r * 2 * H;
                for (long h = 0; h < H; ++h)
                {
                    const float a = in[h], b = in[H + h];
                    g[h] = -std::exp(A[h]) * delta_softplus(a + dt[h]);
                    g[H + h] = 1.0f / (1.0f + std::exp(-b));
                }
            }
        }

        void delta_rule_gates_gradient(
            tensor& raw_grad,
            tensor& decay_grad,
            tensor& bias_grad,
            const tensor& gradient_input,
            const tensor& raw,
            const tensor& decay,
            const tensor& bias
        )
        {
            const long H = static_cast<long>(decay.size());
            DLIB_CASSERT(H > 0 && static_cast<long>(bias.size()) == H && raw.nc() == 2 * H);
            DLIB_CASSERT(have_same_dimensions(gradient_input, raw) && have_same_dimensions(raw_grad, raw));
            DLIB_CASSERT(decay_grad.size() == decay.size() && bias_grad.size() == bias.size());
            const long rows = static_cast<long>(raw.size()) / raw.nc();
            const float* rp = raw.host();
            const float* gi = gradient_input.host();
            const float* A = decay.host();
            const float* dt = bias.host();
            float* rg = raw_grad.host();
            std::vector<double> dA(static_cast<size_t>(H), 0.0), dB(static_cast<size_t>(H), 0.0);
            for (long r = 0; r < rows; ++r)
            {
                const float* in = rp + r * 2 * H;
                const float* d = gi + r * 2 * H;
                float* out = rg + r * 2 * H;
                for (long h = 0; h < H; ++h)
                {
                    const float z = in[h] + dt[h];
                    const float e = std::exp(A[h]);
                    // d softplus(z)/dz == sigmoid(z)
                    const float dz = -d[h] * e / (1.0f + std::exp(-z));
                    out[h] = dz;
                    dB[static_cast<size_t>(h)] += dz;
                    dA[static_cast<size_t>(h)] += -static_cast<double>(d[h]) * e * delta_softplus(z);
                    const float beta = 1.0f / (1.0f + std::exp(-in[H + h]));
                    out[H + h] = d[H + h] * beta * (1.0f - beta);
                }
            }
            float* ag = decay_grad.host();
            float* bg = bias_grad.host();
            for (long h = 0; h < H; ++h)
            {
                ag[h] = static_cast<float>(dA[static_cast<size_t>(h)]);
                bg[h] = static_cast<float>(dB[static_cast<size_t>(h)]);
            }
        }

    // ------------------------------------------------------------------------------------

        void hyper_mix(
            tensor& out,
            const tensor& x,
            const tensor& weights,
            long streams
        )
        {
            DLIB_CASSERT(streams > 0 && have_same_dimensions(x, weights));
            DLIB_CASSERT(x.nc() == streams * out.nc() && x.size() == static_cast<size_t>(streams) * out.size());
            const long D = out.nc();
            const long rows = static_cast<long>(out.size()) / D;
            const float* xp = x.host();
            const float* wp = weights.host();
            float* op = out.host();
            const float scale = 1.0f / static_cast<float>(streams);
            parallel_for(0, rows, [&](long r)
            {
                float* o = op + r * D;
                for (long d = 0; d < D; ++d) o[d] = 0;
                for (long st = 0; st < streams; ++st)
                {
                    const float* xs = xp + (r * streams + st) * D;
                    const float* ws = wp + (r * streams + st) * D;
                    for (long d = 0; d < D; ++d) o[d] += ws[d] * xs[d];
                }
                for (long d = 0; d < D; ++d) o[d] *= scale;
            });
        }

        void hyper_mix_gradient(
            tensor& x_grad,
            tensor& weights_grad,
            const tensor& gradient_input,
            const tensor& x,
            const tensor& weights,
            long streams
        )
        {
            DLIB_CASSERT(streams > 0 && have_same_dimensions(x, weights));
            DLIB_CASSERT(x.nc() == streams * gradient_input.nc()
                && x.size() == static_cast<size_t>(streams) * gradient_input.size());
            DLIB_CASSERT(have_same_dimensions(x_grad, x) && have_same_dimensions(weights_grad, x));
            const long D = gradient_input.nc();
            const long rows = static_cast<long>(gradient_input.size()) / D;
            const float* xp = x.host();
            const float* wp = weights.host();
            const float* gp = gradient_input.host();
            float* xg = x_grad.host();
            float* wg = weights_grad.host();
            const float scale = 1.0f / static_cast<float>(streams);
            parallel_for(0, rows, [&](long r)
            {
                const float* g = gp + r * D;
                for (long st = 0; st < streams; ++st)
                {
                    const size_t at = static_cast<size_t>((r * streams + st) * D);
                    for (long d = 0; d < D; ++d)
                    {
                        xg[at + d] = scale * wp[at + d] * g[d];
                        wg[at + d] = scale * xp[at + d] * g[d];
                    }
                }
            });
        }

        void hyper_inject(
            tensor& out,
            const tensor& x,
            const tensor& y,
            const tensor& inject
        )
        {
            DLIB_CASSERT(have_same_dimensions(out, x));
            const long S = inject.nc();
            const long D = y.nc();
            DLIB_CASSERT(S > 0 && x.nc() == S * D && x.size() == static_cast<size_t>(S) * y.size());
            const long rows = static_cast<long>(y.size()) / D;
            DLIB_CASSERT(inject.size() == static_cast<size_t>(S * rows));
            const float* xp = x.host();
            const float* yp = y.host();
            const float* ip = inject.host();
            float* op = out.host();
            parallel_for(0, rows, [&](long r)
            {
                const float* yr = yp + r * D;
                for (long st = 0; st < S; ++st)
                {
                    const float w = ip[r * S + st];
                    const size_t at = static_cast<size_t>((r * S + st) * D);
                    for (long d = 0; d < D; ++d) op[at + d] = xp[at + d] + w * yr[d];
                }
            });
        }

        void hyper_inject_gradient(
            tensor& y_grad,
            tensor& inject_grad,
            const tensor& gradient_input,
            const tensor& y,
            const tensor& inject
        )
        {
            DLIB_CASSERT(have_same_dimensions(y_grad, y) && have_same_dimensions(inject_grad, inject));
            const long S = inject.nc();
            const long D = y.nc();
            DLIB_CASSERT(S > 0 && gradient_input.nc() == S * D
                && gradient_input.size() == static_cast<size_t>(S) * y.size());
            const long rows = static_cast<long>(y.size()) / D;
            DLIB_CASSERT(inject.size() == static_cast<size_t>(S * rows));
            const float* gp = gradient_input.host();
            const float* yp = y.host();
            const float* ip = inject.host();
            float* yg = y_grad.host();
            float* ig = inject_grad.host();
            parallel_for(0, rows, [&](long r)
            {
                const float* yr = yp + r * D;
                float* ygr = yg + r * D;
                for (long st = 0; st < S; ++st)
                {
                    const float w = ip[r * S + st];
                    const float* g = gp + (r * S + st) * D;
                    double sum = 0;
                    for (long d = 0; d < D; ++d)
                    {
                        ygr[d] += w * g[d];
                        sum += static_cast<double>(g[d]) * yr[d];
                    }
                    ig[r * S + st] = static_cast<float>(sum);
                }
            });
        }

    // ------------------------------------------------------------------------------------

    } 
}



namespace dlib
{
    namespace impl
    {

    // ------------------------------------------------------------------------------------

        void trimmed_weighted_sums (
            const float* vals,
            const float* facs,
            const float* sent,
            const float* weights,
            size_t m,
            size_t stride,
            size_t len,
            double fraction,
            size_t trim,
            float* num,
            float* den,
            float* mag
        )
        {
            // Up to this trim the lowest and the highest values are taken out one pair at a time,
            // in passes over whole groups that take no branch depending on the values; above it
            // two partial selections per coordinate cost less.
            const size_t passes_up_to = 16;
            // The coordinates are treated eight at a time, one lane of a vector each. Within a group a
            // value set aside, or a value its contribution does not carry, reads +infinity in the copy
            // searched for the lowest and -infinity in the copy searched for the highest, so that
            // neither search picks it.
            const size_t lanes = 8;
            const float inf = std::numeric_limits<float>::infinity();
            std::vector<float> lows(m * lanes), highs(m * lanes), column(m);
            std::vector<size_t> order(m);
            // The lanes of the last group past the range read the padding of the rows, whose values
            // are finite, and their results are dropped.
            for (size_t i0 = 0; i0 < len; i0 += lanes)
            {
                const size_t n = std::min(lanes, len - i0);
                // The values each coordinate carries, and as many set aside at each end as the fraction
                // of their count gives, within trim, more than two of them left.
                size_t carried[lanes] = {}, cut[lanes] = {};
                size_t most = 0;
                for (size_t u = 0; u < m; ++u)
                {
                    simd8f x;
                    x.load(vals + u * stride + i0);
                    x.store(lows.data() + u * lanes);
                    x.store(highs.data() + u * lanes);
                    for (size_t j = 0; j < lanes; ++j)
                    {
                        if (sent && !(sent[u * stride + i0 + j] > 0))
                        {
                            lows[u * lanes + j] = inf;
                            highs[u * lanes + j] = -inf;
                        }
                        else
                        {
                            ++carried[j];
                        }
                    }
                }
                for (size_t j = 0; j < lanes; ++j)
                {
                    const size_t k = carried[j];
                    cut[j] = k == 0 ? 0 : std::min(std::min(trim, (k - 1) / 2), static_cast<size_t>(
                        std::floor(fraction * static_cast<double>(k) + 1e-9)));
                    if (j < n)
                        most = std::max(most, cut[j]);
                }
                // A value ranks below another when it is smaller or, equal, comes from an earlier
                // contribution. The lowest and the highest of each lane are set aside, cut of each.
                if (most <= passes_up_to)
                {
                    // The lowest is searched upward with a strict comparison and the highest
                    // downward, so that among equal values the lowest comes from the earliest
                    // contribution and the highest from the latest. The values are finite and more
                    // than two remain in each lane that sets one aside at each pass.
                    float low_at[lanes], high_at[lanes];
                    for (size_t r = 0; r < most; ++r)
                    {
                        simd8f low(inf), low_index(0.0f), high(-inf), high_index(0.0f), v;
                        for (size_t c = 0; c < m; ++c)
                        {
                            v.load(lows.data() + c * lanes);
                            const simd8f_bool lower = v < low;
                            low = select(lower, v, low);
                            low_index = select(lower, simd8f(static_cast<float>(c)), low_index);
                        }
                        for (size_t c = m; c-- > 0;)
                        {
                            v.load(highs.data() + c * lanes);
                            const simd8f_bool higher = v > high;
                            high = select(higher, v, high);
                            high_index = select(higher, simd8f(static_cast<float>(c)), high_index);
                        }
                        low_index.store(low_at);
                        high_index.store(high_at);
                        for (size_t j = 0; j < lanes; ++j)
                        {
                            if (r >= cut[j])
                                continue;
                            const size_t a = static_cast<size_t>(low_at[j]) * lanes + j;
                            const size_t z = static_cast<size_t>(high_at[j]) * lanes + j;
                            lows[a] = inf;
                            highs[a] = -inf;
                            lows[z] = inf;
                            highs[z] = -inf;
                        }
                    }
                }
                else
                {
                    const auto less = [&column](size_t a, size_t c) {
                        return column[a] < column[c] || (column[a] == column[c] && a < c);
                    };
                    for (size_t j = 0; j < n; ++j)
                    {
                        const size_t t = cut[j];
                        if (t == 0)
                            continue;
                        size_t k = 0;
                        for (size_t u = 0; u < m; ++u)
                        {
                            column[u] = vals[u * stride + i0 + j];
                            if (!sent || sent[u * stride + i0 + j] > 0)
                                order[k++] = u;
                        }
                        std::nth_element(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(t),
                            order.begin() + static_cast<std::ptrdiff_t>(k), less);
                        std::nth_element(order.begin() + static_cast<std::ptrdiff_t>(t),
                            order.begin() + static_cast<std::ptrdiff_t>(k - t),
                            order.begin() + static_cast<std::ptrdiff_t>(k), less);
                        for (size_t r = 0; r < t; ++r)
                        {
                            lows[order[r] * lanes + j] = inf;
                            lows[order[k - 1 - r] * lanes + j] = inf;
                        }
                    }
                }
                // A value is kept when its copy searched for the lowest is still finite; a value its
                // contribution does not carry, zero, counts in the weights.
                float tn[lanes], td[lanes], tm[lanes];
                for (size_t j = 0; j < lanes; ++j)
                {
                    tn[j] = j < n ? num[i0 + j] : 0.0f;
                    td[j] = j < n ? den[i0 + j] : 0.0f;
                    tm[j] = j < n && mag ? mag[i0 + j] : 0.0f;
                }
                simd8f sn, sd, sm, x, f, k, c;
                sn.load(tn);
                sd.load(td);
                sm.load(tm);
                const simd8f zero(0.0f), one(1.0f);
                for (size_t u = 0; u < m; ++u)
                {
                    k.load(lows.data() + u * lanes);
                    x.load(vals + u * stride + i0);
                    f.load(facs + u * stride + i0);
                    const simd8f g = simd8f(weights[u]) * f;
                    simd8f kept = select(k < simd8f(inf), one, zero);
                    if (sent)
                    {
                        c.load(sent + u * stride + i0);
                        const simd8f carries = select(c > zero, one, zero);
                        kept = max(kept, one - carries);
                        x = carries * x;
                    }
                    sn += kept * g * x;
                    sd += kept * g;
                    sm += kept * g * max(x, zero - x);
                }
                sn.store(tn);
                sd.store(td);
                sm.store(tm);
                for (size_t j = 0; j < n; ++j)
                {
                    num[i0 + j] = tn[j];
                    den[i0 + j] = td[j];
                    if (mag)
                        mag[i0 + j] = tm[j];
                }
            }
        }

    // ------------------------------------------------------------------------------------

    }
}

#endif // DLIB_DNN_CPU_cPP_
