// Copyright (C) 2015  Davis E. King (davis@dlib.net)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "cuda_utils.h"
#include "cuda_dlib.h"
#include "cudnn_dlibapi.h"
#include <math_constants.h>
#include <algorithm>
#include <limits>
#include <utility>
#include <vector>


namespace dlib 
{ 
    namespace cuda 
    {

    // -----------------------------------------------------------------------------------

        void set_device (
            int dev
        )
        {
            CHECK_CUDA(cudaSetDevice(dev));
        }

        int get_device (
        )
        {
            int dev = 0;
            CHECK_CUDA(cudaGetDevice(&dev));
            return dev;
        }

        std::string get_device_name (
            int device
        )
        {
            cudaDeviceProp props;
            CHECK_CUDA(cudaGetDeviceProperties(&props, device));
            return props.name;
        }

        void set_current_device_blocking_sync(
        )
        {
            CHECK_CUDA(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
        }

        int get_num_devices (
        )
        {
            int num_devices;
            CHECK_CUDA(cudaGetDeviceCount(&num_devices));
            return num_devices;
        }

        bool can_access_peer (int device_id, int peer_device_id)
        {
            int can_access;
            CHECK_CUDA(cudaDeviceCanAccessPeer(&can_access, device_id, peer_device_id));
            return can_access != 0;
        }
        bool can_access_peer (const tensor& device, const tensor& peer_device)
        {
            return can_access_peer(device.device_id(), peer_device.device_id());
        }

        void device_synchronize (int dev) 
        { 
            raii_set_device set_dev(dev);
            CHECK_CUDA(cudaDeviceSynchronize());
        }
        void device_synchronize (const tensor& dev) { device_synchronize(dev.device_id()); }

        enable_peer_access::
        enable_peer_access(
            int device_id,
            int peer_device_id
        ) : call_disable(false), device_id(device_id), peer_device_id(peer_device_id)
        {
            raii_set_device set_dev(device_id);

            auto err = cudaDeviceEnablePeerAccess(peer_device_id, 0);
            if (err == cudaSuccess)
            {
                call_disable = true;
            }
            else if (err == cudaErrorPeerAccessAlreadyEnabled)
            {
                // call cudaGetLastError() to dispose of this error since we don't
                // care.
                auto err2 = cudaGetLastError();
                if (err2 != cudaErrorPeerAccessAlreadyEnabled)
                    CHECK_CUDA(err2);
            }
            else
            {
                CHECK_CUDA(err);
            }
        }


        enable_peer_access::
        ~enable_peer_access() noexcept(false)
        {
            if (call_disable)
            {
                raii_set_device set_dev(device_id);
                CHECK_CUDA(cudaDeviceDisablePeerAccess(peer_device_id));
            }
        }

    // -----------------------------------------------------------------------------------

        __global__ void _cuda_inverse_norms_accumulate(
            float* invnorms,
            const float* data,
            size_t nr,
            size_t nc
        )
        {
            for (auto i : grid_stride_range_y(0, nr))
            {
                auto p = data + i * nc;
                float temp = 0;
                for (auto j : grid_stride_range(0, nc))
                    temp += p[j] * p[j];

                warp_reduce_atomic_add(invnorms[i], temp);
            }
        }

        __global__ void _cuda_inverse_norms_invert(
            float* invnorms,
            size_t nr
        )
        {
            for (auto i : grid_stride_range_y(0, nr))
            {
                if (threadIdx.x == 0)
                    invnorms[i] = 1.0f / std::sqrt(invnorms[i]);
            }
        }

        void inverse_norms(
            resizable_tensor& invnorms,
            const tensor& data,
            const double eps
        )
        {
            const auto nr = data.num_samples();
            const auto nc = data.size() / data.num_samples();

            invnorms.set_size(nr);
            invnorms = eps;

            launch_kernel(_cuda_inverse_norms_accumulate, max_jobs(nc, nr),
                invnorms.device(), data.device(), nr, nc);

            launch_kernel(_cuda_inverse_norms_invert, max_jobs(1, nr),
                invnorms.device(), nr);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_dot_prods(float* out, const float* lhs, const float* rhs, size_t nr, size_t nc)
        {
            for (auto i : grid_stride_range_y(0, nr))
            {
                auto l = lhs + i * nc;
                auto r = rhs + i * nc;
                float temp = 0;
                for (auto j : grid_stride_range(0, nc))
                    temp += l[j] * r[j];

                warp_reduce_atomic_add(out[i], temp);
            }
        }

        __global__ void _cuda_dot_prods_add_to(float* out, const float* lhs, const float* rhs, size_t nr, size_t nc)
        {
            for (auto i : grid_stride_range_y(0, nr))
            {
                auto l = lhs + i * nc;
                auto r = rhs + i * nc;
                float temp = 0;
                for (auto j : grid_stride_range(0, nc))
                    temp += l[j] * r[j];

                warp_reduce_atomic_add(out[i], temp);
            }
        }

        void dot_prods(
            resizable_tensor& out,
            const tensor& lhs,
            const tensor& rhs
        )
        {
            DLIB_CASSERT(have_same_dimensions(lhs, rhs));

            out.set_size(lhs.num_samples());
            if (out.size() == 0)
                return;

            const auto nr = lhs.num_samples();
            const auto nc = lhs.size() / lhs.num_samples();

            out = 0;
            launch_kernel(_cuda_dot_prods, max_jobs(nc, nr),
                out.device(), lhs.device(), rhs.device(), nr, nc);
        }

        void dot_prods(
            bool add_to,
            tensor& out,
            const tensor& lhs,
            const tensor& rhs
        )
        {
            DLIB_CASSERT(have_same_dimensions(lhs, rhs));
            DLIB_CASSERT(out.k() == 1 && out.nr() == 1 && out.nc() == 1);
            DLIB_CASSERT(out.num_samples() == lhs.num_samples());

            const auto nr = lhs.num_samples();
            const auto nc = lhs.size() / lhs.num_samples();

            if (add_to)
            {
                launch_kernel(_cuda_dot_prods_add_to, max_jobs(nc, nr),
                    out.device(), lhs.device(), rhs.device(), nr, nc);
            }
            else
            {
                out = 0;
                launch_kernel(_cuda_dot_prods, max_jobs(nc, nr),
                    out.device(), lhs.device(), rhs.device(), nr, nc);
            }
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_scale_columns(float* out, const float* m, const float* v, size_t nr, size_t nc)
        {
            for (auto j : grid_stride_range(0, nr*nc))
            {
                out[j] = m[j]*v[j%nc];
            }
        }

        void scale_columns (
            tensor& out,
            const tensor& m,
            const tensor& v
        )
        {
            launch_kernel(_cuda_scale_columns, max_jobs(m.size()), out.device(), m.device(), v.device(), m.num_samples(), m.size()/m.num_samples());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_scale_rows(float* out, const float* m, const float* v, size_t nr, size_t nc)
        {
            for (auto j : grid_stride_range(0, nr*nc))
            {
                out[j] = m[j]*v[j/nc];
            }
        }

        void scale_rows (
            tensor& out,
            const tensor& m,
            const tensor& v
        )
        {
            launch_kernel(_cuda_scale_rows, max_jobs(m.size()), out.device(), m.device(), v.device(), m.num_samples(), m.size()/m.num_samples());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_scale_rows2(float* out, const float* m1, const float* m2, const float* v1, const float* v2, size_t nr, size_t nc)
        {
            for (auto j : grid_stride_range(0, nr*nc))
            {
                out[j] = (m1[j] - m2[j]*v1[j/nc]) * v2[j/nc];
            }
        }

        __global__ void _cuda_scale_rows2_beta(const float beta, float* out, const float* m1, const float* m2, const float* v1, const float* v2, size_t nr, size_t nc)
        {
            for (auto j : grid_stride_range(0, nr*nc))
            {
                out[j] = beta*out[j] + (m1[j] - m2[j]*v1[j/nc]) * v2[j/nc];
            }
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
            if (beta == 0)
            {
                launch_kernel(_cuda_scale_rows2, max_jobs(m1.size()), out.device(),
                    m1.device(), m2.device(), v1.device(), v2.device(), m1.num_samples(),
                    m1.size()/m1.num_samples());
            }
            else
            {
                launch_kernel(_cuda_scale_rows2_beta, max_jobs(m1.size()), beta,
                    out.device(), m1.device(), m2.device(), v1.device(), v2.device(),
                    m1.num_samples(), m1.size()/m1.num_samples());
            }
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_exp(float* dest, const float* src, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
                dest[i] = ::exp(src[i]);
        }

        void exp (
            tensor& dest,
            const tensor& src
        )
        {
            DLIB_ASSERT(dest.size() == src.size());
            launch_kernel(_cuda_exp, max_jobs(src.size()), dest.device(), src.device(), src.size());
        }

    // ----------------------------------------------------------------------------------------
 
        __global__ void _cuda_inverse_sqrt(float* dest, const float* src, float eps, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
                dest[i] = ::rsqrtf(src[i] + eps);
        }
 
        void inverse_sqrt (
            tensor& dest,
            const tensor& src,
            const double eps
        )
        {
            DLIB_ASSERT(dest.size() == src.size());
            launch_kernel(_cuda_inverse_sqrt, max_jobs(src.size()),
                dest.device(), src.device(), static_cast<float>(eps), src.size());
        }

    // ----------------------------------------------------------------------------------------
 
        __global__ void _cuda_divide_by_sqrt(float* dest, const float* num,
            const float* sqnorm, float eps, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
                dest[i] = num[i] / ::sqrtf(::fmaxf(sqnorm[i], eps));
        }
 
        void divide_by_sqrt (
            tensor& dest,
            const tensor& num,
            const tensor& sqnorm,
            const double eps
        )
        {
            DLIB_ASSERT(dest.size() == num.size() && dest.size() == sqnorm.size());
            launch_kernel(_cuda_divide_by_sqrt, max_jobs(dest.size()),
                dest.device(), num.device(), sqnorm.device(),
                static_cast<float>(eps), dest.size());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_log(float* dest, const float* src, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
                dest[i] = ::log(src[i]);
        }

        void log (
            tensor& dest,
            const tensor& src
        )
        {
            DLIB_ASSERT(dest.size() == src.size());
            launch_kernel(_cuda_log, max_jobs(src.size()), dest.device(), src.device(), src.size());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_log10(float* dest, const float* src, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
                dest[i] = ::log10(src[i]);
        }

        void log10 (
            tensor& dest,
            const tensor& src
        )
        {
            DLIB_ASSERT(dest.size() == src.size());
            launch_kernel(_cuda_log10, max_jobs(src.size()), dest.device(), src.device(), src.size());
        }

    // -----------------------------------------------------------------------------------

        __global__ void _cuda_multiply1(float* d, const float* s1, const float* s2, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] = s1[i]*s2[i];
            }
        }
        __global__ void _cuda_multiply2(float* d, const float* s1, const float* s2, 
                                       size_t n, size_t s1_n, size_t s2_n, size_t max_size)
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] = 0;
                for (size_t j = i; j < max_size; j += n)
                    d[i] += s1[j%s1_n]*s2[j%s2_n];
            }
        }

        __global__ void _cuda_multiply3(float* d, const float* s1, const float* s2, 
                                       size_t n, size_t s1_n, size_t s2_n)
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] = s1[i%s1_n]*s2[i%s2_n];
            }
        }

        __global__ void _cuda_multiply1_add_to(float* d, const float* s1, const float* s2, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] += s1[i]*s2[i];
            }
        }
        __global__ void _cuda_multiply2_add_to(float* d, const float* s1, const float* s2, 
                                       size_t n, size_t s1_n, size_t s2_n, size_t max_size)
        {
            for (auto i : grid_stride_range(0, n))
            {
                for (size_t j = i; j < max_size; j += n)
                    d[i] += s1[j%s1_n]*s2[j%s2_n];
            }
        }

        __global__ void _cuda_multiply3_add_to(float* d, const float* s1, const float* s2, 
                                       size_t n, size_t s1_n, size_t s2_n)
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] += s1[i%s1_n]*s2[i%s2_n];
            }
        }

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

            if (dest.size() == 0)
                return;

            const size_t max_size = std::max(std::max(dest.size(),src1.size()),src2.size());
            /* The three host() calls that stood here were left over from the CPU version of
               this function and their results were never read. They were not free: host() on
               dest is the non-const overload, so it pulled the block back over the bus and
               then marked the device copy stale, and the device() calls below pushed the
               same bytes straight back. Every call to this function therefore moved dest
               down and up again, and src1 and src2 down, for nothing. */
            if (dest.size() == src1.size() && src1.size() == src2.size())
            {
                if (add_to)
                    launch_kernel(_cuda_multiply1_add_to,max_jobs(dest.size()),dest.device(), src1.device(), src2.device(), src1.size());
                else
                    launch_kernel(_cuda_multiply1,max_jobs(dest.size()),dest.device(), src1.device(), src2.device(), src1.size());
            }
            else if (dest.num_samples() == 1)
            {
                if (add_to)
                    launch_kernel(_cuda_multiply2_add_to,max_jobs(dest.size()),dest.device(), src1.device(), src2.device(), 
                                                dest.size(), src1.size(), src2.size(), max_size);
                else
                    launch_kernel(_cuda_multiply2,max_jobs(dest.size()),dest.device(), src1.device(), src2.device(), 
                                                dest.size(), src1.size(), src2.size(), max_size);
            }
            else
            {
                if (add_to)
                    launch_kernel(_cuda_multiply3_add_to,max_jobs(dest.size()),dest.device(), src1.device(), src2.device(), 
                                                dest.size(), src1.size(), src2.size());
                else
                    launch_kernel(_cuda_multiply3,max_jobs(dest.size()),dest.device(), src1.device(), src2.device(), 
                                                dest.size(), src1.size(), src2.size());
            }
        }

    // ------------------------------------------------------------------------------------

        __global__ void _cuda_multiply_conv(float* d, const float* s1, size_t n, const float* s2, size_t bs, size_t ks)
        {
            for (auto i : grid_stride_range(0, n))
            {
                auto k = (i / bs) % ks;
                d[i] = s1[i] * s2[k];
            }
        }

        __global__ void _cuda_multiply_conv2(float* d, const float* s1, size_t n, const float* s2, size_t bs, size_t ks)
        {
            // loop over all the image planes
            for (auto i : grid_stride_range_y(0, n))
            {
                // sum all the elements in the i-th image plane
                float temp = 0;
                for (auto j : grid_stride_range(i* bs, (i + 1)* bs))
                    temp += s1[j] * s2[j];
                auto k = i % ks;
                // and store the sum into d[k]
                warp_reduce_atomic_add(d[k], temp);
            }
        }

        __global__ void _cuda_multiply_conv_add_to(float* d, const float* s1, size_t n, const float* s2, size_t bs, size_t ks)
        {
            for (auto i : grid_stride_range(0, n))
            {
                auto k = (i / bs) % ks;
                d[i] += s1[i] * s2[k];
            }
        }

        __global__ void _cuda_multiply_conv2_add_to(float* d, const float* s1, size_t n, const float* s2, size_t bs, size_t ks)
        {
            // loop over all the image planes
            for (auto i : grid_stride_range_y(0, n))
            {
                // sum all the elements in the i-th image plane
                float temp = 0;
                for (auto j : grid_stride_range(i* bs, (i + 1)* bs))
                    temp += s1[j] * s2[j];
                auto k = i % ks;
                // and store the sum into d[k]
                warp_reduce_atomic_add(d[k], temp);
            }
        }

        void multiply_conv(
            bool add_to,
            tensor& dest,
            const tensor& src1,
            const tensor& src2
        )
        {
            if (have_same_dimensions(dest, src1))
            {
                DLIB_CASSERT(src2.num_samples() == 1 && src2.nr() == 1 && src2.nc() == 1 && src2.k() == src1.k());
                if (add_to)
                {
                    launch_kernel(_cuda_multiply_conv_add_to, max_jobs(dest.size()),
                        dest.device(), src1.device(), src1.size(), src2.device(), src1.nr() * src1.nc(), src1.k());
                }
                else
                {
                    launch_kernel(_cuda_multiply_conv, max_jobs(dest.size()),
                        dest.device(), src1.device(), src1.size(), src2.device(), src1.nr() * src1.nc(), src1.k());
                }
            }
            else
            {
                DLIB_CASSERT(src1.num_samples() == src2.num_samples() && src1.k() == src2.k() &&
                    src1.nr() == src2.nr() && src1.nc() == src2.nc());
                DLIB_CASSERT(dest.num_samples() == 1 && dest.nr() == 1 && dest.nc() == 1 && dest.k() == src1.k());

                const auto bs = src1.nr() * src1.nc();
                const auto n = src1.num_samples() * src1.k();

                if (add_to)
                {
                    launch_kernel(_cuda_multiply_conv2_add_to, max_jobs(bs, n),
                        dest.device(), src1.device(), n, src2.device(), bs, src1.k());
                }
                else
                {
                    dest = 0;
                    launch_kernel(_cuda_multiply_conv2, max_jobs(bs, n),
                        dest.device(), src1.device(), n, src2.device(), bs, src1.k());
                }
            }
        }

    // ------------------------------------------------------------------------------------

        __global__ void _cuda_scale_channels_add_to(float* d, const float* src, size_t n, const float* scales, size_t bs)
        {
            for (auto i : grid_stride_range(0, n))
            {
                auto k = i/bs;
                d[i] += src[i]*scales[k];
            }
        }

        __global__ void _cuda_scale_channels(float* d, const float* src, size_t n, const float* scales, size_t bs)
        {
            for (auto i : grid_stride_range(0, n))
            {
                auto k = i/bs;
                d[i] = src[i]*scales[k];
            }
        }

        void scale_channels (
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
                launch_kernel(_cuda_scale_channels_add_to,max_jobs(dest.size()),
                    dest.device(), src.device(), src.size(), scales.device(), src.nr()*src.nc());
            else
                launch_kernel(_cuda_scale_channels,max_jobs(dest.size()),
                    dest.device_write_only(), src.device(), src.size(), scales.device(), src.nr()*src.nc());
        }

    // ------------------------------------------------------------------------------------

        __global__ void _cuda_mult1(float* d, const float* s1, const float* s2, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] = s1[i]*s2[i];
            }
        }

        __global__ void _cuda_mult1_add_to(float* d, const float* s1, const float* s2, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] += s1[i]*s2[i];
            }
        }

        __global__ void _cuda_mult2(float* d, const float* s1, const float* s2, 
                                   size_t dn, size_t dk, size_t dr, size_t dc,
                                   size_t s1n, size_t s1k, size_t s1r, size_t s1c,
                                   size_t s2n, size_t s2k, size_t s2r, size_t s2c)
        {
            for (auto i : grid_stride_range(0, dn*dk*dr*dc))
            {
                size_t n,k,r,c;
                unpack_idx(i, dk,dr,dc, n,k,r,c);

                float v1 = 0;
                float v2 = 0;

                if (n < s1n &&
                    k < s1k &&
                    r < s1r &&
                    c < s1c )
                {
                    v1 = s1[pack_idx(s1k,s1r,s1c, n,k,r,c)];
                }

                if (n < s2n &&
                    k < s2k &&
                    r < s2r &&
                    c < s2c )
                {
                    v2 = s2[pack_idx(s2k,s2r,s2c, n,k,r,c)];
                }

                d[i] = v1*v2;
            }
        }

        __global__ void _cuda_mult2_add_to(float* d, const float* s1, const float* s2, 
                                   size_t dn, size_t dk, size_t dr, size_t dc,
                                   size_t s1n, size_t s1k, size_t s1r, size_t s1c,
                                   size_t s2n, size_t s2k, size_t s2r, size_t s2c)
        {
            for (auto i : grid_stride_range(0, dn*dk*dr*dc))
            {
                size_t n,k,r,c;
                unpack_idx(i, dk,dr,dc, n,k,r,c);

                float v1 = 0;
                float v2 = 0;

                if (n < s1n &&
                    k < s1k &&
                    r < s1r &&
                    c < s1c )
                {
                    v1 = s1[pack_idx(s1k,s1r,s1c, n,k,r,c)];
                }

                if (n < s2n &&
                    k < s2k &&
                    r < s2r &&
                    c < s2c )
                {
                    v2 = s2[pack_idx(s2k,s2r,s2c, n,k,r,c)];
                }

                d[i] += v1*v2;
            }
        }

        void multiply_zero_padded (
            bool add_to,
            tensor& dest,
            const tensor& src1,
            const tensor& src2
        )
        {
            if (dest.size() == 0)
                return;

            // Do the simple and fast version if everything has the same dimensions
            if (have_same_dimensions(dest, src1) &&
                have_same_dimensions(dest, src2))
            {
                if (add_to)
                    launch_kernel(_cuda_mult1_add_to,max_jobs(dest.size()), dest.device(), src1.device(), src2.device(), dest.size());
                else
                    launch_kernel(_cuda_mult1,max_jobs(dest.size()), dest.device(), src1.device(), src2.device(), dest.size());
            }
            else
            {
                if (add_to)
                {
                    // Otherwise, do the more complex version with bounds checking.
                    launch_kernel(_cuda_mult2_add_to,max_jobs(dest.size()),
                                dest.device(), src1.device(), src2.device(), 
                                dest.num_samples(), dest.k(), dest.nr(), dest.nc(),
                                src1.num_samples(), src1.k(), src1.nr(), src1.nc(),
                                src2.num_samples(), src2.k(), src2.nr(), src2.nc()
                                );
                }
                else
                {
                    // Otherwise, do the more complex version with bounds checking.
                    launch_kernel(_cuda_mult2,max_jobs(dest.size()),
                                dest.device(), src1.device(), src2.device(), 
                                dest.num_samples(), dest.k(), dest.nr(), dest.nc(),
                                src1.num_samples(), src1.k(), src1.nr(), src1.nc(),
                                src2.num_samples(), src2.k(), src2.nr(), src2.nc()
                                );
                }
            }
        }

    // ------------------------------------------------------------------------------------

        __global__ void _cuda_add1(float* d, const float* s1, const float* s2, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] = s1[i]+s2[i];
            }
        }

        __global__ void _cuda_add2(float* d, const float* s1, const float* s2, 
                                   size_t dn, size_t dk, size_t dr, size_t dc,
                                   size_t s1n, size_t s1k, size_t s1r, size_t s1c,
                                   size_t s2n, size_t s2k, size_t s2r, size_t s2c)
        {
            for (auto i : grid_stride_range(0, dn*dk*dr*dc))
            {
                size_t n,k,r,c;
                unpack_idx(i, dk,dr,dc, n,k,r,c);

                float v1 = 0;
                float v2 = 0;

                if (n < s1n &&
                    k < s1k &&
                    r < s1r &&
                    c < s1c )
                {
                    v1 = s1[pack_idx(s1k,s1r,s1c, n,k,r,c)];
                }

                if (n < s2n &&
                    k < s2k &&
                    r < s2r &&
                    c < s2c )
                {
                    v2 = s2[pack_idx(s2k,s2r,s2c, n,k,r,c)];
                }

                d[i] = v1+v2;
            }
        }

        void add (
            tensor& dest,
            const tensor& src1,
            const tensor& src2
        )
        {
            if (dest.size() == 0)
                return;

            // Do the simple and fast version if everything has the same dimensions
            if (have_same_dimensions(dest, src1) &&
                have_same_dimensions(dest, src2))
            {
                launch_kernel(_cuda_add1,max_jobs(dest.size()), dest.device(), src1.device(), src2.device(), dest.size());
            }
            else
            {
                // Otherwise, do the more complex version with bounds checking.
                launch_kernel(_cuda_add2,max_jobs(dest.size()),
                            dest.device(), src1.device(), src2.device(), 
                            dest.num_samples(), dest.k(), dest.nr(), dest.nc(),
                            src1.num_samples(), src1.k(), src1.nr(), src1.nc(),
                            src2.num_samples(), src2.k(), src2.nr(), src2.nc()
                            );
            }

        }

    // ------------------------------------------------------------------------------------

        __global__ void _cuda_affine_transform1(float* d, const float* s, size_t n, float A, float B)
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] = A*s[i] + B;
            }
        }

        __global__ void _cuda_affine_transform1_0(float* d, const float* s, size_t n, float A)
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] = A*s[i];
            }
        }

        void affine_transform(
            tensor& dest,
            const tensor& src,
            const float A,
            const float B
        )
        {
            DLIB_CASSERT(dest.size()==src.size());
            if (B != 0)
                launch_kernel(_cuda_affine_transform1,max_jobs(dest.size()),dest.device(), src.device(), src.size(), A, B);
            else
                launch_kernel(_cuda_affine_transform1_0,max_jobs(dest.size()),dest.device(), src.device(), src.size(), A);
        }

        void affine_transform(
            tensor& dest,
            const tensor& src,
            const float A
        )
        {
            DLIB_CASSERT(dest.size()==src.size());
            launch_kernel(_cuda_affine_transform1_0,max_jobs(dest.size()),dest.device(), src.device(), src.size(), A);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_affine_transform_rect(
            float* d, 
            const float* s1, 
            const float* s2, 
            const float* s3, 
            float A, 
            float B,
            float C,
            size_t start_idx,
            size_t n, 
            size_t rect_nc,
            size_t total_nc
        )
        {
            for (auto i : grid_stride_range(0, n))
            {
                size_t r = i/rect_nc;
                size_t c = i%rect_nc;
                size_t idx = r*total_nc + c + start_idx;
                d[idx] = A*s1[idx] + B*s2[idx] + C*s3[idx];
            }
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
            DLIB_CASSERT(dest.size() == src1.size());
            DLIB_CASSERT(dest.size() == src2.size());
            DLIB_CASSERT(dest.size() == src3.size());
            DLIB_CASSERT(dest.num_samples() == src1.num_samples());
            DLIB_CASSERT(dest.num_samples() == src2.num_samples());
            DLIB_CASSERT(dest.num_samples() == src3.num_samples());
            DLIB_CASSERT(rectangle(0,0, dest.size()/dest.num_samples()-1, dest.num_samples()-1).contains(rect));
            launch_kernel(_cuda_affine_transform_rect,max_jobs(rect.area()),
                dest.device(), src1.device(), src2.device(), src3.device(), A, B, C,
                rect.left() + rect.top()*(dest.size()/dest.num_samples()),
                rect.area(),
                rect.width(),
                dest.size()/dest.num_samples());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_affine_transform4(float* d, const float* s1, const float* s2, size_t n, float A, float B, float C)
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] = A*s1[i] + B*s2[i] + C;
            }
        }

        __global__ void _cuda_affine_transform4_0(float* d, const float* s1, const float* s2, size_t n, float A, float B)
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] = A*s1[i] + B*s2[i];
            }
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
            if (C != 0)
                launch_kernel(_cuda_affine_transform4,max_jobs(dest.size()),dest.device(), src1.device(), src2.device(), dest.size(), A, B, C);
            else
                launch_kernel(_cuda_affine_transform4_0,max_jobs(dest.size()),dest.device(), src1.device(), src2.device(), dest.size(), A, B);
        }

        void affine_transform(
            tensor& dest,
            const tensor& src1,
            const tensor& src2,
            const float A,
            const float B
        )
        {
            DLIB_CASSERT(dest.size()==src1.size());
            DLIB_CASSERT(dest.size()==src2.size());
            launch_kernel(_cuda_affine_transform4_0,max_jobs(dest.size()),dest.device(), src1.device(), src2.device(), dest.size(), A, B);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_add_scaled(float* d, const float* s, size_t n, float scale)
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] += scale*s[i]; 
            }
        }

        void add_scaled(
            tensor& dest,
            const float scale,
            const tensor& src
        )
        {
            DLIB_CASSERT(dest.size()==src.size());
            launch_kernel(_cuda_add_scaled,max_jobs(dest.size()),dest.device(), src.device(), dest.size(), scale);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_add_cv_to_all_columns(float beta, float* dest, float alpha, const float* src, size_t size, size_t stride)
        {
            for (auto i : grid_stride_range(0, size))
            {
                dest[i] = beta*dest[i] + alpha*src[i/stride];
            }
        }

        __global__ void _cuda_add_cv_to_all_columns_no_beta(float* dest, float alpha, const float* src, size_t size, size_t stride)
        {
            for (auto i : grid_stride_range(0, size))
            {
                dest[i] = alpha*src[i/stride];
            }
        }

        void add_cv_to_all_columns(
            float beta, 
            tensor& dest, 
            float alpha, 
            const tensor& src
        )
        {
            DLIB_CASSERT(dest.num_samples() == src.num_samples() && src.num_samples() == src.size());
            if (beta == 0)
                launch_kernel(_cuda_add_cv_to_all_columns_no_beta, max_jobs(dest.size()), dest.device(), alpha, src.device(), dest.size(), dest.size()/dest.num_samples());
            else
                launch_kernel(_cuda_add_cv_to_all_columns, max_jobs(dest.size()), beta, dest.device(), alpha, src.device(), dest.size(), dest.size()/dest.num_samples());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_add_to_all_samples(
            float beta, float* dest, float alpha, const float* src, size_t samples, size_t sample
        )
        {
            for (auto n : grid_stride_range_y(0, samples))
            {
                float* d = dest + n*sample;
                for (auto i : grid_stride_range(0, sample))
                    d[i] = beta*d[i] + alpha*src[i];
            }
        }

        __global__ void _cuda_add_to_all_samples_no_beta(
            float* dest, float alpha, const float* src, size_t samples, size_t sample
        )
        {
            for (auto n : grid_stride_range_y(0, samples))
            {
                float* d = dest + n*sample;
                for (auto i : grid_stride_range(0, sample))
                    d[i] = alpha*src[i];
            }
        }

        void add_to_all_samples(
            float beta,
            tensor& dest,
            float alpha,
            const tensor& src
        )
        {
            DLIB_CASSERT(src.num_samples() == 1 && src.k() == dest.k() && src.nr() == dest.nr()
                && src.nc() == dest.nc());
            if (dest.size() == 0)
                return;
            const size_t samples = dest.num_samples();
            if (beta == 0)
                launch_kernel(_cuda_add_to_all_samples_no_beta, max_jobs(src.size(), samples), dest.device(), alpha,
                    src.device(), samples, src.size());
            else
                launch_kernel(_cuda_add_to_all_samples, max_jobs(src.size(), samples), beta, dest.device(), alpha,
                    src.device(), samples, src.size());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_affine_transform5(
            float* d, const float* s1, const float* s2, const float* s3, size_t n, float A, float B, float C, float D
        )
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] = A*s1[i] + B*s2[i] + C*s3[i] + D;
            }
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
            launch_kernel(_cuda_affine_transform5,max_jobs(dest.size()),dest.device(), src1.device(),
                src2.device(), src3.device(), dest.size(), A, B, C, D);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_affine_transform_range(
            float* d, const float* s1, const float* s2, const float* s3, size_t begin, size_t end, float A, float B, float C
        )
        {
            for (auto i : grid_stride_range(begin, end))
            {
                d[i] = A*s1[i] + B*s2[i] + C*s3[i];
            }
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
            launch_kernel(_cuda_affine_transform_range,max_jobs(end-begin),
                dest.device(), src1.device(),
                src2.device(), src3.device(), begin, end, A, B, C);
        }

    // -----------------------------------------------------------------------------------

        __global__ void _cuda_affine_transform2(float* d, const float* s, size_t n, const float* A, const float* B)
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] = A[i]*s[i] + B[i];
            }
        }
        __global__ void _cuda_affine_transform3(float* d, const float* s, size_t n, const float* A, const float* B, size_t bs)
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] = A[i%bs]*s[i] + B[i%bs];
            }
        }

        void affine_transform(
            tensor& dest,
            const tensor& src,
            const tensor& A,
            const tensor& B
        )
        {
            DLIB_CASSERT(have_same_dimensions(dest, src));
            DLIB_CASSERT(
                  ((A.num_samples()==1 && B.num_samples()==1) ||
                  (A.num_samples()==src.num_samples() && B.num_samples()==src.num_samples())));
            DLIB_CASSERT(
                  A.nr()==B.nr() && B.nr()==src.nr() &&
                  A.nc()==B.nc() && B.nc()==src.nc() &&
                  A.k() ==B.k()  && B.k()==src.k(),
                  "\nA.nr(): " << A.nr() << "\nB.nr(): " << B.nr() << "\nsrc.nr(): " << src.nr()
                  <<"\nA.nc(): " << A.nc() << "\nB.nc(): " << B.nc() << "\nsrc.nc(): " << src.nc()
                  <<"\nA.k(): " << A.k() << "\nB.k(): " << B.k() << "\nsrc.k(): " << src.k()
                  );

            if (A.num_samples() == 1)
            {
                launch_kernel(_cuda_affine_transform3,max_jobs(dest.size()),dest.device(), src.device(), src.size(), A.device(), B.device(), A.size());
            }
            else
            {
                launch_kernel(_cuda_affine_transform2,max_jobs(dest.size()),dest.device(), src.device(), src.size(), A.device(), B.device());
            }
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_compute_adam_update(
            size_t begin,
            size_t end,
            float* s,
            float* m,
            float* v,
            const float alpha,
            const float weight_decay,
            const float momentum1,
            const float momentum2,
            const float* params,
            const float* params_grad
        )
        {
            const float eps = 1e-8;
            // The loop is equivalent to doing this:
            //   m = momentum1*m + (1-momentum1)    *   (weight_decay*params + params_grad);
            //   v = momentum2*v + (1-momentum2)*squared(weight_decay*params + params_grad);
            //   s = -alpha*m/(sqrt(v) + eps);
            for (auto i : grid_stride_range(begin, end))
            {
                float g = (weight_decay*params[i] + params_grad[i]);
                m[i] = momentum1*m[i] + (1-momentum1)*g;
                v[i] = momentum2*v[i] + (1-momentum2)*g*g;
                s[i] = -alpha*m[i]/(std::sqrt(v[i]) + eps);
            }
        }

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
            const float alpha = learning_rate*std::sqrt(1-std::pow(momentum2,t))/(1-std::pow(momentum1, t));

            launch_kernel(_cuda_compute_adam_update,max_jobs(end-begin),
                    begin, end, s.device(), m.device(), v.device(), alpha, weight_decay,
                    momentum1, momentum2, params.device(), params_grad.device());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_compute_adam_atan2_update(
            size_t begin,
            size_t end,
            float* s,
            float* m,
            float* v,
            const float step,
            const float inv_sqrt_bias2,
            const float decay,
            const float momentum1,
            const float momentum2,
            const float* params,
            const float* params_grad
        )
        {
            for (auto i : grid_stride_range(begin, end))
            {
                const float g = params_grad[i];
                m[i] = momentum1*m[i] + (1-momentum1)*g;
                v[i] = momentum2*v[i] + (1-momentum2)*g*g;
                s[i] = -decay*params[i] - step*::atan2f(m[i], ::sqrtf(v[i])*inv_sqrt_bias2);
            }
        }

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
            if (begin == end)
                return;

            // In double, as on the host: 1 - momentum^t loses its digits in single
            // precision while momentum^t is close to one.
            const double bias1 = 1 - std::pow((double)momentum1, (double)t);
            const double bias2 = 1 - std::pow((double)momentum2, (double)t);
            const float step = static_cast<float>(learning_rate/bias1);
            const float inv_sqrt_bias2 = static_cast<float>(1/std::sqrt(bias2));
            const float decay = learning_rate*weight_decay;

            launch_kernel(_cuda_compute_adam_atan2_update, max_jobs(end-begin),
                    begin, end, s.device(), m.device(), v.device(), step, inv_sqrt_bias2,
                    decay, momentum1, momentum2, params.device(), params_grad.device());
        }

    // -----------------------------------------------------------------------------------

        __global__ void _cuda_affine_transform_conv(float* d, const float* s, size_t n, const float* A, const float* B, size_t bs, size_t ks)
        {
            for (auto i : grid_stride_range(0, n))
            {
                auto k = (i/bs)%ks;
                d[i] = A[k]*s[i] + B[k];
            }
        }

        void affine_transform_conv(
            tensor& dest,
            const tensor& src,
            const tensor& A,
            const tensor& B
        )
        {
            DLIB_CASSERT(have_same_dimensions(dest, src));
            DLIB_CASSERT(have_same_dimensions(A, B));
            DLIB_CASSERT(A.num_samples() == 1 && A.nr() == 1 && A.nc() == 1 && A.k() == src.k());

            launch_kernel(_cuda_affine_transform_conv,max_jobs(dest.size()),
                    dest.device(), src.device(), src.size(), A.device(), B.device(), src.nr()*src.nc(), src.k());
        }

    // -----------------------------------------------------------------------------------

        __global__ void _add_bias_gradient(float* out, const float* in, size_t n, size_t total_n)
        {
            for (auto i : grid_stride_range(0, n))
            {
                out[i] = in[i];
                for (size_t j = i+n; j < total_n; j+=n)
                    out[i] += in[j];
            }
        }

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

            launch_kernel(_add_bias_gradient,max_jobs(grad.size()),grad.device(), gradient_input.device(), grad.size(), gradient_input.size());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _set_tensor(float* out, size_t n, const float val)
        {
            for (auto i : grid_stride_range(0, n))
                out[i] = val;
        }

        void set_tensor (
            tensor& t,
            float value
        )
        {
            launch_kernel(_set_tensor, max_jobs(t.size()), t.device(), t.size(), value);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _scale_tensor(float* out, size_t n, const float val)
        {
            for (auto i : grid_stride_range(0, n))
                out[i] *= val;
        }

        void scale_tensor (
            tensor& t,
            float value
        )
        {
            launch_kernel(_scale_tensor, max_jobs(t.size()), t.device(), t.size(), value);
        }

    // -----------------------------------------------------------------------------------
    // -----------------------------------------------------------------------------------

        __global__ void _cuda_threshold(float* d, size_t n, float thresh)
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] = d[i]>thresh ? 1:0;
            }
        }

        void threshold (
            tensor& data,
            float thresh
        )
        {
            launch_kernel(_cuda_threshold,max_jobs(data.size()),data.device(), data.size(), thresh);
        }

    // ------------------------------------------------------------------------------------

        __global__ void _cuda_dot(const float* a, const float* b, size_t n, float* result)
        {
            // Parallel sum everything into local temp variables.
            float temp = 0;
            for(auto i : grid_stride_range(0, n))
                temp += a[i]*b[i];

            // Then do the warp reduce add thing to merge into one output value.
            warp_reduce_atomic_add(*result, temp);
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

            launch_kernel(_cuda_dot, max_jobs(a.size()), a.device(), b.device(), a.size(), result.device()+idx);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_prelu(const float* s, float* d, size_t n, const float* pp)
        {
            const float p = *pp;
            for (auto i : grid_stride_range(0, n))
            {
                if (s[i] > 0)
                    d[i] = s[i];
                else
                    d[i] = p*s[i];
            }
        }

        void prelu (
            tensor& dest,
            const tensor& src,
            const tensor& param
        )
        {
            launch_kernel(_cuda_prelu, max_jobs(dest.size()), 
                src.device(), dest.device(), src.size(), param.device());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_prelu_gradient(float* out, const float* s, const float* gi, size_t n, const float* pp, float* ppgrad)
        {
            const float p = *pp;
            float pgrad = 0;
            for(auto i : grid_stride_range(0, n))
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

            // Then do the warp reduce add thing to merge into one output value.
            warp_reduce_atomic_add(*ppgrad, pgrad);
        }

        void prelu_gradient (
            tensor& grad,
            const tensor& src,
            const tensor& gradient_input,
            const tensor& param,
            tensor& params_grad 
        )
        {
            params_grad = 0;
            launch_kernel(_cuda_prelu_gradient, max_jobs(grad.size()), 
                grad.device(), src.device(), gradient_input.device(), grad.size(),
                param.device(), params_grad.device());
        }
    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_leaky_relu(const float* s, float* d, size_t n, const float alpha)
        {
            for (auto i : grid_stride_range(0, n))
            {
                if (s[i] > 0)
                    d[i] = s[i];
                else
                    d[i] = alpha * s[i];
            }
        }

        void leaky_relu(
            tensor& dest,
            const tensor& src,
            const float alpha
        )
        {
            launch_kernel(_cuda_leaky_relu, max_jobs(dest.size()),
                src.device(), dest.device(), src.size(), alpha);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_leaky_relu_gradient_inplace(float* out, const float* s, const float* gi, size_t n, const float alpha)
        {
            for (auto i : grid_stride_range(0, n))
            {
                if (s[i] > 0)
                    out[i] = gi[i];
                else
                    out[i] = alpha * gi[i];
            }
        }

        __global__ void _cuda_leaky_relu_gradient(float* out, const float* s, const float* gi, size_t n, const float alpha)
        {
            for (auto i : grid_stride_range(0, n))
            {
                if (s[i] > 0)
                    out[i] += gi[i];
                else
                    out[i] += alpha * gi[i];
            }
        }

        void leaky_relu_gradient (
            tensor& grad,
            const tensor& src,
            const tensor& gradient_input,
            const float alpha
        )
        {
            float* out = grad.device();
            const float* gi = gradient_input.device();
            if (out == gi)
            {
                launch_kernel(_cuda_leaky_relu_gradient_inplace, max_jobs(grad.size()),
                    out, src.device(), gi, grad.size(), alpha);
            }
            else
            {
                launch_kernel(_cuda_leaky_relu_gradient, max_jobs(grad.size()),
                    out, src.device(), gi, grad.size(), alpha);
            }
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_mish(const float* s, float* d, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
            {
                const auto e = std::exp(s[i]);
                const auto delta = 2*e + e*e + 2;
                d[i] = s[i] - 2*s[i]/delta;
            }
        }

        void mish (
            tensor& dest,
            const tensor& src
        )
        {
            launch_kernel(_cuda_mish, max_jobs(dest.size()), src.device(), dest.device(), src.size());
        }

    // ----------------------------------------------------------------------------------------

        __device__ float mish_compute_gradient(float x)
        {
            if (x >= 8)
                return 1.f;
            if (x <= -8)
                return 0.f;

            const auto e = std::exp(x);
            const auto delta = 2*e + e*e + 2;
            const auto omega = 4*(x + 1) + 4*e*e + e*e*e + e*(4*x + 6);
            return e*omega/(delta*delta);
        }

        __global__ void _cuda_mish_gradient_inplace(float* out, const float* s, const float* gi, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
                out[i] = gi[i]*mish_compute_gradient(s[i]);
        }

        __global__ void _cuda_mish_gradient(float* out, const float* s, const float* gi, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
                out[i] += gi[i]*mish_compute_gradient(s[i]);
        }

        void mish_gradient (
            tensor& grad,
            const tensor& src,
            const tensor& gradient_input
        )
        {
            float* out = grad.device();
            const float* gi = gradient_input.device();
            if (out == gi)
                launch_kernel(_cuda_mish_gradient_inplace, max_jobs(grad.size()), out, src.device(), gi, grad.size());
            else
                launch_kernel(_cuda_mish_gradient, max_jobs(grad.size()), out, src.device(), gi, grad.size());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_clipped_relu(const float* s, float* d, size_t n, const float alpha)
        {
            for (auto i : grid_stride_range(0, n))
            {
                if (s[i] < 0)
                    d[i] = 0;
                else if (s[i] > alpha)
                    d[i] = alpha;
                else
                    d[i] = s[i];
            }
        }

        void clipped_relu (
            tensor& dest,
            const tensor &src,
            const float alpha
        )
        {
            launch_kernel(_cuda_clipped_relu, max_jobs(dest.size()),
                src.device(), dest.device(), src.size(), alpha);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_clipped_relu_gradient_inplace(float* out, const float* s, const float* gi, size_t n, const float alpha)
        {
            for (auto i : grid_stride_range(0, n))
            {
                if (s[i] > 0 && s[i] < alpha)
                    out[i] = gi[i];
                else
                    out[i] = 0.f;
            }
        }

        __global__ void _cuda_clipped_relu_gradient(float* out, const float* s, const float* gi, size_t n, const float alpha)
        {
            for (auto i : grid_stride_range(0, n))
            {
                if (s[i] > 0 && s[i] < alpha)
                    out[i] += gi[i];
            }
        }

        void clipped_relu_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input,
            const float alpha
        )
        {
            float* out = grad.device();
            const float* gi = gradient_input.device();
            if (out == gi)
                launch_kernel(_cuda_clipped_relu_gradient_inplace, max_jobs(grad.size()), out, dest.device(), gi, grad.size(), alpha);
            else
                launch_kernel(_cuda_clipped_relu_gradient, max_jobs(grad.size()), out, dest.device(), gi, grad.size(), alpha);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_elu(const float* s, float* d, size_t n, const float alpha)
        {
            for (auto i : grid_stride_range(0, n))
            {
                if (s[i] > 0)
                    d[i] = s[i];
                else
                    d[i] = alpha * (std::exp(s[i]) - 1.0f);
            }
        }

        void elu (
            tensor& dest,
            const tensor &src,
            const float alpha
        )
        {
            launch_kernel(_cuda_elu, max_jobs(dest.size()), src.device(), dest.device(), src.size(), alpha);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_elu_gradient_inplace(float* out, const float* s, const float* gi, size_t n, const float alpha)
        {
            for (auto i : grid_stride_range(0, n))
            {
                if (s[i] > 0)
                    out[i] = gi[i];
                else
                    out[i] = (alpha + s[i]) * gi[i];
            }
        }

        __global__ void _cuda_elu_gradient(float* out, const float* s, const float* gi, size_t n, const float alpha)
        {
            for (auto i : grid_stride_range(0, n))
            {
                if (s[i] > 0)
                    out[i] += gi[i];
                else
                    out[i] += (alpha + s[i]) * gi[i];
            }
        }

        void elu_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input,
            const float alpha
        )
        {
            float* out = grad.device();
            const float* gi = gradient_input.device();
            if (out == gi)
                launch_kernel(_cuda_elu_gradient_inplace, max_jobs(grad.size()), out, dest.device(), gi, grad.size(), alpha);
            else
                launch_kernel(_cuda_elu_gradient, max_jobs(grad.size()), out, dest.device(), gi, grad.size(), alpha);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_gelu(const float* s, float* d, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] = s[i] * normcdf(s[i]);
            }
        }

        void gelu (
            tensor& dest,
            const tensor& src
        )
        {
            launch_kernel(_cuda_gelu, max_jobs(dest.size()), src.device(), dest.device(), src.size());
        }

    // ----------------------------------------------------------------------------------------

        __device__ float gelu_compute_gradient(float x)
        {
                const float beta = 1.0f / CUDART_SQRT_2PI;
                const float cdf = normcdf(x);
                const float pdf = beta*std::exp(-0.5f*x*x);
                return cdf + x * pdf;
        }

        __global__ void _cuda_gelu_gradient_inplace(float* out, const float* s, const float* gi, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
                out[i] = gi[i]*gelu_compute_gradient(s[i]);
        }

        __global__ void _cuda_gelu_gradient(float* out, const float* s, const float* gi, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
                out[i] += gi[i]*gelu_compute_gradient(s[i]);
        }

        void gelu_gradient (
            tensor& grad,
            const tensor& src,
            const tensor& gradient_input
        )
        {
            float* out = grad.device();
            const float* gi = gradient_input.device();
            if (out == gi)
                launch_kernel(_cuda_gelu_gradient_inplace, max_jobs(grad.size()), out, src.device(), gi, grad.size());
            else
                launch_kernel(_cuda_gelu_gradient, max_jobs(grad.size()), out, src.device(), gi, grad.size());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_smelu (const float* s, float* d, size_t n, const float beta)
        {
            for (auto i : grid_stride_range(0, n))
            {
                if (s[i] >= beta)
                    d[i] = s[i];
                else if (s[i] <= -beta)
                    d[i] = 0;
                else
                    d[i] = (s[i] + beta) * (s[i] + beta) / (4 * beta);
            }
        }

        void smelu (
            tensor& dest,
            const tensor& src,
            const float beta
        )
        {
            launch_kernel(_cuda_smelu, max_jobs(dest.size()), src.device(), dest.device(), src.size(), beta);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_smelu_gradient_inplace(float* out, const float* s, const float* gi, size_t n, const float beta)
        {
            for (auto i : grid_stride_range(0, n))
            {
                if (s[i] >= beta)
                    out[i] = gi[i];
                else if (s[i] == 0)
                    out[i] = 0;
                else
                    out[i] = std::sqrt(beta * s[i]) / beta * gi[i];
            }
        }

        __global__ void _cuda_smelu_gradient(float* out, const float* s, const float* gi, size_t n, const float beta)
        {
            for (auto i : grid_stride_range(0, n))
            {
                if (s[i] >= beta)
                    out[i] += gi[i];
                else if (s[i] == 0)
                    continue;
                else
                    out[i] += std::sqrt(beta * s[i]) / beta * gi[i];
            }
        }

        void smelu_gradient (
            tensor& grad,
            const tensor& src,
            const tensor& gradient_input,
            const float beta
        )
        {
            float* out = grad.device();
            const float* gi = gradient_input.device();
            if (out == gi)
            {
                launch_kernel(_cuda_smelu_gradient_inplace, max_jobs(grad.size()),
                    out, src.device(), gi, grad.size(), beta);
            }
            else
            {
                launch_kernel(_cuda_smelu_gradient, max_jobs(grad.size()),
                    out, src.device(), gi, grad.size(), beta);
            }
        }
    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_silu(const float* s, float* d, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
            {
                d[i] = s[i] / (1.0f + std::exp(-s[i]));
            }
        }

        void silu (
            tensor& dest,
            const tensor& src
        )
        {
            launch_kernel(_cuda_silu, max_jobs(dest.size()), src.device(), dest.device(), src.size());
        }


    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_silu_gradient_inplace(float* out, const float* s, const float* gi, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
            {
                const auto sig_s = 1.0f / (1.0f + std::exp(-s[i]));
                out[i] = gi[i] * (sig_s * (1.0f + s[i] * (1.0f - sig_s)));
            }
        }

        __global__ void _cuda_silu_gradient(float* out, const float* s, const float* gi, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
            {
                const auto sig_s = 1.0f / (1.0f + std::exp(-s[i]));
                out[i] += gi[i] * (sig_s * (1.0f + s[i] * (1.0f - sig_s)));
            }
        }

        void silu_gradient (
            tensor& grad,
            const tensor& src,
            const tensor& gradient_input
        )
        {
            float* out = grad.device();
            const float* gi = gradient_input.device();
            if (out == gi)
                launch_kernel(_cuda_silu_gradient_inplace, max_jobs(grad.size()), out, src.device(), gi, grad.size());
            else
                launch_kernel(_cuda_silu_gradient, max_jobs(grad.size()), out, src.device(), gi, grad.size());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_resize_bilinear(size_t dsize, size_t dchan_size, size_t dnc, float* d, 
                                              size_t schan_size, int snr, int snc, const float* s, 
                                              const float x_scale, const float y_scale)
        {
            for(auto i : grid_stride_range(0, dsize)) 
            {
                const int idx = i%dchan_size;
                const int channel = i/dchan_size;
                const int sidx = channel*schan_size;
                const int r = idx/dnc;
                const int c = idx%dnc;

                const float y = r*y_scale;
                const int top    = static_cast<int>(::floorf(y));
                const int bottom = ::min(top+1, snr-1);
                const float tb_frac = y - top;

                const float x = c*x_scale;
                const int left   = static_cast<int>(::floorf(x));
                const int right  = ::min(left+1, snc-1);
                const float lr_frac = x - left;

                float tl = s[sidx+top*snc+left];
                float tr = s[sidx+top*snc+right];
                float bl = s[sidx+bottom*snc+left];
                float br = s[sidx+bottom*snc+right];

                float temp = (1-tb_frac)*((1-lr_frac)*tl + lr_frac*tr) + 
                    tb_frac*((1-lr_frac)*bl + lr_frac*br);

                d[i] = temp;
            }
        }

        __global__ void _cuda_resize_bilinear_strided(size_t dsize, size_t dchan_size, size_t dnc, float* d, 
                                              size_t schan_size, int snr, int snc, const float* s, 
                                              const float x_scale, const float y_scale, 
                                              size_t dest_row_stride, size_t src_row_stride, size_t dest_chan_size_strided
                                              )
        {
            for(auto i : grid_stride_range(0, dsize)) 
            {
                const int idx = i%dchan_size;
                const int channel = i/dchan_size;
                const int sidx = channel*schan_size;
                const int r = idx/dnc;
                const int c = idx%dnc;
                const int didx = channel*dest_chan_size_strided + r*dest_row_stride+c;

                const float y = r*y_scale;
                const int top    = static_cast<int>(::floorf(y));
                const int bottom = ::min(top+1, snr-1);
                const float tb_frac = y - top;

                const float x = c*x_scale;
                const int left   = static_cast<int>(::floorf(x));
                const int right  = ::min(left+1, snc-1);
                const float lr_frac = x - left;

                float tl = s[sidx+top*src_row_stride+left];
                float tr = s[sidx+top*src_row_stride+right];
                float bl = s[sidx+bottom*src_row_stride+left];
                float br = s[sidx+bottom*src_row_stride+right];

                float temp = (1-tb_frac)*((1-lr_frac)*tl + lr_frac*tr) + 
                    tb_frac*((1-lr_frac)*bl + lr_frac*br);

                d[didx] = temp;
            }
        }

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

            const float x_scale = (src.nc()-1)/(float)std::max<long>((dest.nc()-1),1);
            const float y_scale = (src.nr()-1)/(float)std::max<long>((dest.nr()-1),1);

            if (dest.nc() == dest_row_stride && dest.nr()*dest.nc()==dest_channel_stride &&
                src.nc()  == src_row_stride  && src.nr()*src.nc()==src_channel_stride)
            {
                launch_kernel(_cuda_resize_bilinear, 
                        dest.size(), dest.nr()*dest.nc(), dest.nc(), dest.device(),
                        src.nr()*src.nc(), src.nr(), src.nc(), src.device(),
                        x_scale, y_scale);
            }
            else
            {
                launch_kernel(_cuda_resize_bilinear_strided, 
                        dest.size(), dest.nr()*dest.nc(), dest.nc(), dest.device(),
                        src_channel_stride, src.nr(), src.nc(), src.device(),
                        x_scale, y_scale, dest_row_stride, src_row_stride, dest_channel_stride);
            }
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_resize_bilinear_gradient(size_t dsize, size_t dchan_size, size_t dnc, const float* d, 
                                              size_t schan_size, int snr, int snc, float* s, 
                                              const float x_scale, const float y_scale)
        {
            for(auto i : grid_stride_range(0, dsize)) 
            {
                const float tmp = d[i];

                const int idx = i%dchan_size;
                const int channel = i/dchan_size;
                const int sidx = channel*schan_size;
                const int r = idx/dnc;
                const int c = idx%dnc;

                const float y = r*y_scale;
                const int top    = static_cast<int>(::floorf(y));
                const int bottom = ::min(top+1, snr-1);
                const float tb_frac = y - top;

                const float x = c*x_scale;
                const int left   = static_cast<int>(::floorf(x));
                const int right  = ::min(left+1, snc-1);
                const float lr_frac = x - left;


                atomicAdd(s+sidx+top*snc+left,     tmp*(1-tb_frac)*(1-lr_frac));
                atomicAdd(s+sidx+top*snc+right,    tmp*(1-tb_frac)*(lr_frac));
                atomicAdd(s+sidx+bottom*snc+left,  tmp*(tb_frac)*(1-lr_frac));
                atomicAdd(s+sidx+bottom*snc+right, tmp*(tb_frac)*(lr_frac));
            }
        }

        __global__ void _cuda_resize_bilinear_gradient_strided(size_t dsize, size_t dchan_size, size_t dnc, const float* d, 
                                              size_t schan_size, int snr, int snc, float* s, 
                                              const float x_scale, const float y_scale,
                                              size_t dest_row_stride, size_t src_row_stride, size_t dest_chan_size_strided
                                              )
        {
            for(auto i : grid_stride_range(0, dsize)) 
            {

                const int idx = i%dchan_size;
                const int channel = i/dchan_size;
                const int didx = channel*dest_chan_size_strided;
                const int sidx = channel*schan_size;
                const int r = idx/dnc;
                const int c = idx%dnc;

                const float tmp = d[didx + r*dest_row_stride+c];

                const float y = r*y_scale;
                const int top    = static_cast<int>(::floorf(y));
                const int bottom = ::min(top+1, snr-1);
                const float tb_frac = y - top;

                const float x = c*x_scale;
                const int left   = static_cast<int>(::floorf(x));
                const int right  = ::min(left+1, snc-1);
                const float lr_frac = x - left;


                atomicAdd(s+sidx+top*src_row_stride+left,     tmp*(1-tb_frac)*(1-lr_frac));
                atomicAdd(s+sidx+top*src_row_stride+right,    tmp*(1-tb_frac)*(lr_frac));
                atomicAdd(s+sidx+bottom*src_row_stride+left,  tmp*(tb_frac)*(1-lr_frac));
                atomicAdd(s+sidx+bottom*src_row_stride+right, tmp*(tb_frac)*(lr_frac));
            }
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

            if (grad.size() == 0 || gradient_input.size() == 0)
                return;

            const float x_scale = (grad.nc()-1)/(float)std::max<long>((gradient_input.nc()-1),1);
            const float y_scale = (grad.nr()-1)/(float)std::max<long>((gradient_input.nr()-1),1);

            if (grad.nc() == grad_row_stride && grad.nr()*grad.nc()==grad_channel_stride &&
                gradient_input.nc() == gradient_input_row_stride && gradient_input.nr()*gradient_input.nc()==gradient_input_channel_stride)
            {
                launch_kernel(_cuda_resize_bilinear_gradient, 
                        gradient_input.size(), gradient_input.nr()*gradient_input.nc(), gradient_input.nc(), gradient_input.device(),
                        grad.nr()*grad.nc(), grad.nr(), grad.nc(), grad.device(),
                        x_scale, y_scale);
            }
            else
            {
                launch_kernel(_cuda_resize_bilinear_gradient_strided, 
                        gradient_input.size(), gradient_input.nr()*gradient_input.nc(), gradient_input.nc(), gradient_input.device(),
                        grad_channel_stride, grad.nr(), grad.nc(), grad.device(),
                        x_scale, y_scale, gradient_input_row_stride, grad_row_stride, gradient_input_channel_stride);
            }
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_reorg(size_t dsize, size_t dk, size_t dnr, size_t dnc, float* d,
                                    size_t sk, size_t snr, int snc, const float* s,
                                    const size_t row_stride, const size_t col_stride, const bool add_to)
        {
            const auto out_plane_size = dnr * dnc;
            const auto out_sample_size = dk * out_plane_size;
            for (auto i : grid_stride_range(0, dsize))
            {
                const auto n = i / out_sample_size;
                const auto out_idx = i % out_sample_size;
                const auto out_k = out_idx / out_plane_size;
                const auto out_rc = out_idx % out_plane_size;
                const auto out_r = out_rc / dnc;
                const auto out_c = out_rc % dnc;

                const auto in_k = out_k % sk;
                const auto in_r = out_r * row_stride + (out_k / sk) / col_stride;
                const auto in_c = out_c * col_stride + (out_k / sk) % col_stride;

                const auto in_idx = ((n * sk + in_k) * snr + in_r) * snc + in_c;
                if (add_to) d[i] += s[in_idx];
                else d[i] = s[in_idx];
            }
        }

        __global__ void _cuda_reorg_gradient(size_t ssize, size_t dk, size_t dnr, size_t dnc, float* d,
                                            size_t sk, size_t snr, int snc, const float* s, const size_t row_stride,
                                            const size_t col_stride, const bool add_to
        )
        {
            for(auto i : grid_stride_range(0, ssize))
            {
                const auto n = i / (sk * snr * snc);
                const auto sample_idx = i % (sk * snr * snc);
                const auto in_k = (sample_idx / (snr * snc)) % sk;
                const auto in_r = (sample_idx / snc) % snr;
                const auto in_c = sample_idx % snc;

                const auto out_k = in_k % dk;
                const auto out_r = in_r * row_stride + (in_k / dk) / col_stride;
                const auto out_c = in_c * col_stride + (in_k / dk) % col_stride;
                const auto out_idx = ((n * dk + out_k) * dnr + out_r) * dnc + out_c;

                if (add_to) d[out_idx] += s[i];
                else d[out_idx] = s[i];
            }
        }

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

            launch_kernel(_cuda_reorg, dest.size(), dest.k(), dest.nr(), dest.nc(), dest.device(),
                src.k(), src.nr(), src.nc(), src.device(), row_stride, col_stride, add_to);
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

            launch_kernel(_cuda_reorg_gradient, gradient_input.size(), grad.k(), grad.nr(), grad.nc(), grad.device(),
                gradient_input.k(), gradient_input.nr(), gradient_input.nc(), gradient_input.device(),
                row_stride, col_stride, add_to);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_embeddings(size_t dsize, size_t dk, size_t dr, size_t dc,
            float* d, const float* s, const float* e, size_t es
        )
        {
            for (auto i : grid_stride_range(0, dsize))
            {
                const auto n = i / (dk * dr * dc);
                const auto s_idx = i % (dk * dr * dc);
                const auto k = (s_idx / (dr * dc)) % dk;
                const auto r = (s_idx / dc) % dr;
                const auto c = s_idx % dc;

                const unsigned long t_idx = static_cast<unsigned long>(s[(n * dk + k) * dr + r]);

                if (t_idx < es)
                    d[i] = e[t_idx * dc + c];
                else
                    d[i] = 0.0f;
            }
        }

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

            const long dk = dest.k();
            const long dr = dest.nr();
            const long dc = dest.nc();

            launch_kernel(_cuda_embeddings, dest.size(), dk, dr, dc,
                dest.device(), src.device(), embs.device(), embs.num_samples());
        }

        __global__ void _cuda_embeddings_gradient(size_t ssize, size_t sk, size_t sr, size_t sc,
            const float* o, const float* gi, float* g, const float* f, float lr, bool sl, size_t es
        )
        {
            for (auto i : grid_stride_range(0, ssize))
            {
                const auto n = i / (sk * sr * sc);
                const auto s_idx = i % (sk * sr * sc);
                const auto k = (s_idx / (sr * sc)) % sk;
                const auto r = (s_idx / sc) % sr;
                const auto c = s_idx % sc;

                const unsigned long t_idx = static_cast<unsigned long>(o[(n * sk + k) * sr + r]);
                if (t_idx < es)
                {
                    const float f_t = f[t_idx];
                    float f_s = 1.0f;                    

                    if (sl && f_t != 0.0f) f_s = fminf(0.15f, fmaxf(1.0f / f_t, 1.0f));
                    if (f_t > 1) atomicAdd(&g[t_idx * sc + c], -gi[i] * lr * f_s);
                    else g[t_idx * sc + c] -= gi[i] * lr * f_s;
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
            
            const long sk = gradient_input.k();
            const long sr = gradient_input.nr();
            const long sc = gradient_input.nc();

            launch_kernel(_cuda_embeddings_gradient, gradient_input.size(), sk, sr, sc,
                prev.device(), gradient_input.device(), grads.device(), freqs.device(),
                learning_rate, scale, grads.num_samples());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_puzzle_embeddings(
            float* dest,
            const float* tokens,
            const float* token_table,
            const float* puzzle_table,
            size_t positions,
            long dim,
            long vocab,
            long puzzles,
            float scale
        )
        {
            for (auto i : grid_stride_range(0, positions * dim))
            {
                const size_t p = i / dim;
                const long c = (long)(i % dim);
                const long tok = (long)tokens[p];
                float v = 0.0f;
                if (tok >= 0 && tok < vocab)
                    v = token_table[tok * dim + c];
                else if (tok >= vocab && tok - vocab < puzzles)
                    v = puzzle_table[(tok - vocab) * dim + c];
                dest[i] = scale * v;
            }
        }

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

            const long puzzles = puzzle_table.size() != 0 ? puzzle_table.num_samples() : 0;
            launch_kernel(_cuda_puzzle_embeddings, max_jobs(dest.size()),
                dest.device_write_only(), tokens.device(), token_table.device(),
                puzzles > 0 ? puzzle_table.device() : nullptr,
                tokens.size(), token_table.k(), token_table.num_samples(), puzzles, scale);
        }

        /*
            One thread per entry of the token table, each summing the gradient of the
            positions holding its token. The table is a few rows wide and the batch a few
            thousand positions long, so the sum runs over the positions inside the thread,
            where an atomic per position would put every one of them on the same few rows.
        */
        __global__ void _cuda_puzzle_embeddings_token_gradient(
            float* token_grad,
            const float* tokens,
            const float* gradient_input,
            size_t positions,
            long dim,
            long vocab,
            float scale
        )
        {
            for (auto i : grid_stride_range(0, vocab * dim))
            {
                const long r = (long)(i / dim);
                const long c = (long)(i % dim);
                float sum = 0.0f;
                for (size_t p = 0; p < positions; ++p)
                {
                    if ((long)tokens[p] == r)
                        sum += gradient_input[p * dim + c];
                }
                token_grad[i] = scale * sum;
            }
        }

        /*
            One thread per entry of each puzzle row the batch names. rows lists the rows,
            and the positions naming rows[u] are positions[offsets[u]] to
            positions[offsets[u+1]-1].
        */
        __global__ void _cuda_puzzle_embeddings_sign_update(
            float* puzzle_table,
            const float* gradient_input,
            const int* rows,
            const int* offsets,
            const int* positions,
            long num_rows,
            long dim,
            float rate,
            float keep
        )
        {
            for (auto i : grid_stride_range(0, num_rows * dim))
            {
                const long u = (long)(i / dim);
                const long c = (long)(i % dim);
                float sum = 0.0f;
                for (int k = offsets[u]; k < offsets[u + 1]; ++k)
                    sum += gradient_input[(size_t)positions[k] * dim + c];
                const float sign = (sum > 0) ? 1.0f : (sum < 0 ? -1.0f : 0.0f);
                float& w = puzzle_table[(size_t)rows[u] * dim + c];
                w = w * keep - rate * sign;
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
            const size_t positions = tokens.size();

            launch_kernel(_cuda_puzzle_embeddings_token_gradient, max_jobs(token_grad.size()),
                token_grad.device_write_only(), tokens.device(), gradient_input.device(),
                positions, dim, vocab, scale);

            if (puzzles == 0 || puzzle_rate == 0)
                return;

            /* The rows a batch names are found on the host, where the tokens were written,
               and grouped so that several positions naming one row take a single step on
               their summed gradient. */
            const float* t = tokens.host();
            std::vector<std::pair<int, int>> named;
            for (size_t p = 0; p < positions; ++p)
            {
                const long tok = (long)t[p];
                if (tok >= vocab && tok - vocab < puzzles)
                    named.emplace_back((int)(tok - vocab), (int)p);
            }
            if (named.empty())
                return;
            std::sort(named.begin(), named.end());

            std::vector<int> index;
            std::vector<int> rows, offsets;
            for (size_t k = 0; k < named.size(); ++k)
            {
                if (k == 0 || named[k].first != named[k - 1].first)
                {
                    rows.push_back(named[k].first);
                    offsets.push_back((int)k);
                }
            }
            offsets.push_back((int)named.size());
            index.reserve(rows.size() + offsets.size() + named.size());
            index.insert(index.end(), rows.begin(), rows.end());
            index.insert(index.end(), offsets.begin(), offsets.end());
            for (const auto& n : named)
                index.push_back(n.second);

            cuda_data_void_ptr buf = device_global_buffer(index.size() * sizeof(int));
            memcpy(buf, index.data(), index.size() * sizeof(int));
            const size_t rows_off = 0;
            const size_t offsets_off = rows_off + rows.size() * sizeof(int);
            const size_t positions_off = offsets_off + offsets.size() * sizeof(int);
            auto rows_dev = static_pointer_cast<int>(buf + rows_off, rows.size());
            auto offsets_dev = static_pointer_cast<int>(buf + offsets_off, offsets.size());
            auto positions_dev = static_pointer_cast<int>(buf + positions_off, named.size());

            launch_kernel(_cuda_puzzle_embeddings_sign_update, max_jobs(rows.size() * dim),
                puzzle_table.device(), gradient_input.device(),
                rows_dev.data(), offsets_dev.data(), positions_dev.data(),
                (long)rows.size(), dim, puzzle_rate, 1 - puzzle_rate * puzzle_decay);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_repeat_channels(
            float* dest,
            const float* src,
            long batch_size,
            long src_k,
            long repeat_factor,
            long plane_size
        )
        {
            const long total = batch_size * src_k * repeat_factor * plane_size;
            for (long idx = blockIdx.x * blockDim.x + threadIdx.x;
                idx < total;
                idx += blockDim.x * gridDim.x)
            {
                const long dest_k = src_k * repeat_factor;
                const long i = idx % plane_size;
                const long dk = (idx / plane_size) % dest_k;
                const long n = idx / (dest_k * plane_size);
                const long sk = dk / repeat_factor;
                const long src_idx = (n * src_k + sk) * plane_size + i;
                dest[idx] = src[src_idx];
            }
        }

        __global__ void _cuda_accumulate_repeated_channels(
            float* dest,
            const float* src,
            long batch_size,
            long dest_k,
            long repeat_factor,
            long plane_size
        )
        {
            const long total = batch_size * dest_k * plane_size;
            for (long idx = blockIdx.x * blockDim.x + threadIdx.x;
                idx < total;
                idx += blockDim.x * gridDim.x)
            {
                const long i = idx % plane_size;
                const long c = (idx / plane_size) % dest_k;
                const long n = idx / (dest_k * plane_size);
                const long src_k = dest_k * repeat_factor;

                float sum = 0.0f;
                for (long r = 0; r < repeat_factor; ++r)
                {
                    const long src_idx = (n * src_k + c * repeat_factor + r) * plane_size + i;
                    sum += src[src_idx];
                }
                dest[idx] += sum;
            }
        }

        void repeat_channels(
            tensor& dest,
            const tensor& src,
            long repeat_factor
        )
        {
            const long batch_size = src.num_samples();
            const long src_k = src.k();
            const long plane_size = src.nr() * src.nc();
            const long total = batch_size * src_k * repeat_factor * plane_size;

            launch_kernel(_cuda_repeat_channels,
                max_jobs(total),
                dest.device(),
                src.device(),
                batch_size, src_k, repeat_factor, plane_size);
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
            const long total = batch_size * dest_k * plane_size;

            launch_kernel(_cuda_accumulate_repeated_channels,
                max_jobs(total),
                dest.device(),
                src.device(),
                batch_size, dest_k, repeat_factor, plane_size);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_layer_normalize_accumulate(
            float* m,
            float* v,
            const float* s,
            size_t ns,
            size_t k,
            size_t num
        )
        {
            for (auto n : grid_stride_range_y(0, ns))
            {
                const auto ps = s + n * k * num;
                float means = 0;
                float invstds = 0;
                for (auto i : grid_stride_range(0, k* num))
                {
                    means += ps[i];
                    invstds += ps[i] * ps[i];
                }
                warp_reduce_atomic_add(m[n], means / (k * num));
                warp_reduce_atomic_add(v[n], invstds / (k * num));
            }
        }

        __global__ void _cuda_layer_normalize_invert(
            float* m,
            float* v,
            float eps,
            size_t ns
        )
        {
            for (auto n : grid_stride_range_y(0, ns))
            {
                if (threadIdx.x == 0)
                    v[n] = 1.0f / std::sqrt(v[n] - m[n] * m[n] + eps);
            }
        }

        __global__ void _cuda_layer_normalize_apply(
            float* out,
            const float* s,
            const float* m,
            const float* v,
            const float* g,
            const float* b,
            size_t ns,
            size_t k,
            size_t num
        )
        {
            for (auto n : grid_stride_range_y(0, ns))
            {
                const auto ps = s + n * k * num;
                const auto pout = out + n * k * num;
                for (auto i : grid_stride_range(0, k* num))
                {
                    pout[i] = (ps[i] - m[n]) * v[n];
                    pout[i] = pout[i] * g[i / num] + b[i / num];
                }
            }
        }

        void layer_normalize(
            const double eps,
            resizable_tensor& dest,
            resizable_tensor& means,
            resizable_tensor& invstds,
            const tensor& src,
            const tensor& gamma,
            const tensor& beta
        )
        {
            const long num = src.nr() * src.nc();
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

            const long ns = src.num_samples();
            const long ks = src.k();

            dest.copy_size(src);
            means.set_size(ns);
            invstds.set_size(ns);
            means = 0;
            invstds = 0;

            launch_kernel(_cuda_layer_normalize_accumulate, max_jobs(ks * num, ns),
                means.device(), invstds.device(), src.device(), ns, ks, num);

            launch_kernel(_cuda_layer_normalize_invert, max_jobs(1, ns),
                means.device(), invstds.device(), eps, ns);

            launch_kernel(_cuda_layer_normalize_apply, max_jobs(ks * num, ns),
                dest.device(), src.device(), means.device(), invstds.device(),
                gamma.device(), beta.device(), ns, ks, num);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_layer_normalize_gradient_accumulate(
            float* bg,
            float* gg,
            float* dv,
            const float* s,
            const float* gi,
            const float* m,
            const float* v,
            const float* g,
            size_t ns,
            size_t ks,
            size_t num
        )
        {
            for (auto nk : grid_stride_range_y(0, ns* ks))
            {
                const auto n = nk / ks;
                const auto k = nk % ks;
                const auto ps = s + (n * ks + k) * num;
                const auto pgi = gi + (n * ks + k) * num;
                const float invstd_pow = -0.5f * std::pow(v[n], 3.0f);
                float temp_bg = 0;
                float temp_gg = 0;
                float temp_dv = 0;
                for (auto i : grid_stride_range(0, num))
                {
                    const float x_hat = (ps[i] - m[n]) * v[n];
                    const float dx = pgi[i] * g[k];
                    temp_bg += pgi[i];
                    temp_gg += pgi[i] * x_hat;
                    temp_dv += dx * (ps[i] - m[n]) * invstd_pow;
                }
                warp_reduce_atomic_add(bg[k], temp_bg);
                warp_reduce_atomic_add(gg[k], temp_gg);
                warp_reduce_atomic_add(dv[n], temp_dv);
            }
        }

        __global__ void _cuda_layer_normalize_gradient_compute_dm(
            float* dm,
            const float* dv,
            const float* s,
            const float* gi,
            const float* m,
            const float* v,
            const float* g,
            size_t ns,
            size_t ks,
            size_t num
        )
        {
            const float invnum = 1.0f / (ks * num);
            for (auto n : grid_stride_range_y(0, ns))
            {
                const auto ps = s + n * ks * num;
                const auto pgi = gi + n * ks * num;
                float temp_dm = 0;
                for (auto i : grid_stride_range(0, ks* num))
                {
                    const float dx = pgi[i] * g[i / num];
                    temp_dm += -dx * v[n] + dv[n] * -2 * (ps[i] - m[n]) * invnum;
                }
                warp_reduce_atomic_add(dm[n], temp_dm);
            }
        }

        __global__ void _cuda_layer_normalize_gradient_apply(
            float* out,
            const float* dm,
            const float* dv,
            const float* s,
            const float* gi,
            const float* m,
            const float* v,
            const float* g,
            size_t ns,
            size_t ks,
            size_t num
        )
        {
            const float invnum = 1.0f / (ks * num);
            for (auto n : grid_stride_range_y(0, ns))
            {
                const auto ps = s + n * ks * num;
                const auto pgi = gi + n * ks * num;
                const auto pout = out + n * ks * num;
                for (auto i : grid_stride_range(0, ks* num))
                {
                    const float dx = pgi[i] * g[i / num];
                    pout[i] += dx * v[n] + dv[n] * 2 * (ps[i] - m[n]) * invnum + dm[n] * invnum;
                }
            }
        }

        void layer_normalize_gradient(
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

            const long ns = src.num_samples();
            const long ks = src.k();

            beta_grad = 0;
            gamma_grad = 0;
            dvars.copy_size(invstds);
            dmeans.copy_size(means);
            dvars = 0;
            dmeans = 0;

            launch_kernel(_cuda_layer_normalize_gradient_accumulate, max_jobs(ks * num, ns * ks),
                beta_grad.device(), gamma_grad.device(), dvars.device(),
                src.device(), gradient_input.device(), means.device(), invstds.device(),
                gamma.device(), ns, ks, num);

            launch_kernel(_cuda_layer_normalize_gradient_compute_dm, max_jobs(ks * num, ns),
                dmeans.device(), dvars.device(),
                src.device(), gradient_input.device(), means.device(), invstds.device(),
                gamma.device(), ns, ks, num);

            launch_kernel(_cuda_layer_normalize_gradient_apply, max_jobs(ks * num, ns),
                src_grad.device(), dmeans.device(), dvars.device(),
                src.device(), gradient_input.device(), means.device(), invstds.device(),
                gamma.device(), ns, ks, num);
        }

   // ----------------------------------------------------------------------------------------

        // FORWARD — axis = nc (embedding dimension on nc())
        __global__ void _cuda_rms_normalize_accumulate_nc(
            float* scale,
            const float* src,
            size_t total_rows,
            size_t ncs)
        {
            for (auto row : grid_stride_range_y(0, total_rows))
            {
                const float* p = src + row * ncs;
                float sum_squares = 0.0f;
                for (auto j : grid_stride_range(0, ncs))
                    sum_squares += p[j] * p[j];
                warp_reduce_atomic_add(scale[row], sum_squares / static_cast<float>(ncs));
            }
        }

        __global__ void _cuda_rms_normalize_invert_nc(
            float* scale,
            float eps,
            size_t total_rows)
        {
            for (auto row : grid_stride_range_y(0, total_rows))
            {
                if (threadIdx.x == 0)
                    scale[row] = 1.0f / std::sqrt(scale[row] + eps);
            }
        }

        __global__ void _cuda_rms_normalize_apply_nc(
            float* dest,
            const float* scale,
            const float* src,
            const float* gamma,
            size_t total_rows,
            size_t ncs)
        {
            for (auto row : grid_stride_range_y(0, total_rows))
            {
                const float inv_rms = scale[row];
                const float* p_src = src + row * ncs;
                float* p_dest = dest + row * ncs;
                for (auto j : grid_stride_range(0, ncs))
                    p_dest[j] = p_src[j] * inv_rms * gamma[j];
            }
        }

        // FORWARD — axis = k (embedding dimension on k())

        // Layout: src[n, k, i, j] at offset ((n * ks + k) * nrs + i) * ncs + j.
        // We accumulate squares over k for each (n, i, j) into scale[n, 0, i, j],
        // then invert, then apply.
        //
        // total_groups = ns * nrs * ncs (one accumulator per (n, i, j)).
        __global__ void _cuda_rms_normalize_accumulate_k(
            float* scale,
            const float* src,
            size_t ns,
            size_t ks,
            size_t nrs,
            size_t ncs)
        {
            const size_t total_groups = ns * nrs * ncs;
            for (auto g : grid_stride_range_y(0, total_groups))
            {
                // Decompose g into (n, i, j)
                const size_t j = g % ncs;
                const size_t i = (g / ncs) % nrs;
                const size_t n = g / (ncs * nrs);

                float sum_squares = 0.0f;
                for (auto k : grid_stride_range(0, ks))
                {
                    const size_t off = ((n * ks + k) * nrs + i) * ncs + j;
                    sum_squares += src[off] * src[off];
                }
                warp_reduce_atomic_add(scale[g], sum_squares / static_cast<float>(ks));
            }
        }

        __global__ void _cuda_rms_normalize_invert_k(
            float* scale,
            float eps,
            size_t total_groups)
        {
            for (auto g : grid_stride_range_y(0, total_groups))
            {
                if (threadIdx.x == 0)
                    scale[g] = 1.0f / std::sqrt(scale[g] + eps);
            }
        }

        __global__ void _cuda_rms_normalize_apply_k(
            float* dest,
            const float* scale,
            const float* src,
            const float* gamma,
            size_t ns,
            size_t ks,
            size_t nrs,
            size_t ncs)
        {
            const size_t total_groups = ns * nrs * ncs;
            for (auto g : grid_stride_range_y(0, total_groups))
            {
                const size_t j = g % ncs;
                const size_t i = (g / ncs) % nrs;
                const size_t n = g / (ncs * nrs);

                const float inv_rms = scale[g];
                for (auto k : grid_stride_range(0, ks))
                {
                    const size_t off = ((n * ks + k) * nrs + i) * ncs + j;
                    dest[off] = src[off] * inv_rms * gamma[k];
                }
            }
        }

        void rms_normalize(
            const double eps,
            resizable_tensor& dest,
            resizable_tensor& scale,
            const tensor& src,
            const tensor& gamma,
            bool axis_is_nc)
        {
            const size_t ns = src.num_samples();
            const size_t ks = src.k();
            const size_t nrs = src.nr();
            const size_t ncs = src.nc();

            dest.copy_size(src);

            if (axis_is_nc)
            {
                DLIB_CASSERT(gamma.num_samples() == 1 && gamma.k() == 1
                    && gamma.nr() == 1 && gamma.nc() == src.nc() && eps > 0);

                const size_t total_rows = ns * ks * nrs;
                scale.set_size(ns, ks, nrs, 1);
                scale = 0;

                launch_kernel(_cuda_rms_normalize_accumulate_nc, max_jobs(ncs, total_rows),
                    scale.device(), src.device(), total_rows, ncs);

                launch_kernel(_cuda_rms_normalize_invert_nc, max_jobs(1, total_rows),
                    scale.device(), static_cast<float>(eps), total_rows);

                launch_kernel(_cuda_rms_normalize_apply_nc, max_jobs(ncs, total_rows),
                    dest.device(), scale.device(), src.device(), gamma.device(),
                    total_rows, ncs);
            }
            else
            {
                DLIB_CASSERT(gamma.num_samples() == 1 && gamma.k() == 1
                    && gamma.nr() == 1 && gamma.nc() == src.k() && eps > 0);

                const size_t total_groups = ns * nrs * ncs;
                scale.set_size(ns, 1, nrs, ncs);
                scale = 0;

                launch_kernel(_cuda_rms_normalize_accumulate_k, max_jobs(ks, total_groups),
                    scale.device(), src.device(), ns, ks, nrs, ncs);

                launch_kernel(_cuda_rms_normalize_invert_k, max_jobs(1, total_groups),
                    scale.device(), static_cast<float>(eps), total_groups);

                launch_kernel(_cuda_rms_normalize_apply_k, max_jobs(ks, total_groups),
                    dest.device(), scale.device(), src.device(), gamma.device(),
                    ns, ks, nrs, ncs);
            }
        }

    // ----------------------------------------------------------------------------------------

        // BACKWARD — axis = nc
        __global__ void _cuda_rms_normalize_gradient_accumulate_dscale_nc(
            float* dscale,
            const float* src,
            const float* gradient_input,
            const float* scale,
            const float* gamma,
            size_t total_rows,
            size_t ncs)
        {
            for (auto row : grid_stride_range_y(0, total_rows))
            {
                const float inv_rms = scale[row];
                const float scale_pow = -0.5f * inv_rms * inv_rms * inv_rms;

                const float* p_src = src + row * ncs;
                const float* p_grad = gradient_input + row * ncs;

                float temp_ds = 0.0f;
                for (auto j : grid_stride_range(0, ncs))
                {
                    const float dx = p_grad[j] * gamma[j];
                    temp_ds += dx * p_src[j];
                }
                warp_reduce_atomic_add(dscale[row], temp_ds * scale_pow);
            }
        }

        __global__ void _cuda_rms_normalize_gradient_accumulate_gamma_nc(
            float* gamma_grad,
            const float* src,
            const float* gradient_input,
            const float* scale,
            size_t total_rows,
            size_t ncs)
        {
            for (auto j : grid_stride_range_y(0, ncs))
            {
                float temp_gg = 0.0f;
                for (auto row : grid_stride_range(0, total_rows))
                {
                    const float x = src[row * ncs + j];
                    const float gi = gradient_input[row * ncs + j];
                    const float inv_rms = scale[row];
                    temp_gg += gi * x * inv_rms;
                }
                warp_reduce_atomic_add(gamma_grad[j], temp_gg);
            }
        }

        __global__ void _cuda_rms_normalize_gradient_apply_nc(
            float* src_grad,
            const float* dscale,
            const float* src,
            const float* gradient_input,
            const float* scale,
            const float* gamma,
            size_t total_rows,
            size_t ncs)
        {
            const float inv_nc = 1.0f / static_cast<float>(ncs);
            for (auto row : grid_stride_range_y(0, total_rows))
            {
                const float inv_rms = scale[row];
                const float ds = dscale[row];

                const float* p_src = src + row * ncs;
                const float* p_grad = gradient_input + row * ncs;
                float* p_src_grad = src_grad + row * ncs;

                for (auto j : grid_stride_range(0, ncs))
                {
                    const float dx = p_grad[j] * gamma[j];
                    p_src_grad[j] += dx * inv_rms + ds * 2.0f * p_src[j] * inv_nc;
                }
            }
        }

        // BACKWARD — axis = k

        // total_groups = ns * nrs * ncs. For each group (n, i, j) we accumulate
        // dscale over k. For gamma_grad we iterate over k externally and accumulate
        // over groups.
        __global__ void _cuda_rms_normalize_gradient_accumulate_dscale_k(
            float* dscale,
            const float* src,
            const float* gradient_input,
            const float* scale,
            const float* gamma,
            size_t ns,
            size_t ks,
            size_t nrs,
            size_t ncs)
        {
            const size_t total_groups = ns * nrs * ncs;
            for (auto g : grid_stride_range_y(0, total_groups))
            {
                const size_t j = g % ncs;
                const size_t i = (g / ncs) % nrs;
                const size_t n = g / (ncs * nrs);

                const float inv_rms = scale[g];
                const float scale_pow = -0.5f * inv_rms * inv_rms * inv_rms;

                float temp_ds = 0.0f;
                for (auto k : grid_stride_range(0, ks))
                {
                    const size_t off = ((n * ks + k) * nrs + i) * ncs + j;
                    const float dx = gradient_input[off] * gamma[k];
                    temp_ds += dx * src[off];
                }
                warp_reduce_atomic_add(dscale[g], temp_ds * scale_pow);
            }
        }

        __global__ void _cuda_rms_normalize_gradient_accumulate_gamma_k(
            float* gamma_grad,
            const float* src,
            const float* gradient_input,
            const float* scale,
            size_t ns,
            size_t ks,
            size_t nrs,
            size_t ncs)
        {
            const size_t total_groups = ns * nrs * ncs;
            for (auto k : grid_stride_range_y(0, ks))
            {
                float temp_gg = 0.0f;
                for (auto g : grid_stride_range(0, total_groups))
                {
                    const size_t j = g % ncs;
                    const size_t i = (g / ncs) % nrs;
                    const size_t n = g / (ncs * nrs);
                    const size_t off = ((n * ks + k) * nrs + i) * ncs + j;

                    const float inv_rms = scale[g];
                    temp_gg += gradient_input[off] * src[off] * inv_rms;
                }
                warp_reduce_atomic_add(gamma_grad[k], temp_gg);
            }
        }

        __global__ void _cuda_rms_normalize_gradient_apply_k(
            float* src_grad,
            const float* dscale,
            const float* src,
            const float* gradient_input,
            const float* scale,
            const float* gamma,
            size_t ns,
            size_t ks,
            size_t nrs,
            size_t ncs)
        {
            const float inv_k = 1.0f / static_cast<float>(ks);
            const size_t total_groups = ns * nrs * ncs;
            for (auto g : grid_stride_range_y(0, total_groups))
            {
                const size_t j = g % ncs;
                const size_t i = (g / ncs) % nrs;
                const size_t n = g / (ncs * nrs);

                const float inv_rms = scale[g];
                const float ds = dscale[g];

                for (auto k : grid_stride_range(0, ks))
                {
                    const size_t off = ((n * ks + k) * nrs + i) * ncs + j;
                    const float dx = gradient_input[off] * gamma[k];
                    src_grad[off] += dx * inv_rms + ds * 2.0f * src[off] * inv_k;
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
            bool axis_is_nc)
        {
            DLIB_CASSERT(have_same_dimensions(gamma, gamma_grad));
            DLIB_CASSERT(gamma.num_samples() == 1);
            DLIB_CASSERT(gamma.k() == 1);
            DLIB_CASSERT(gamma.nr() == 1);
            DLIB_CASSERT(have_same_dimensions(gradient_input, src));
            DLIB_CASSERT(have_same_dimensions(gradient_input, src_grad));

            const size_t ns = src.num_samples();
            const size_t ks = src.k();
            const size_t nrs = src.nr();
            const size_t ncs = src.nc();

            gamma_grad = 0;
            dscale.copy_size(scale);
            dscale = 0;

            if (axis_is_nc)
            {
                DLIB_CASSERT(gamma.nc() == src.nc());
                DLIB_CASSERT(scale.num_samples() == ns && scale.k() == ks
                    && scale.nr() == nrs && scale.nc() == 1);

                const size_t total_rows = ns * ks * nrs;

                launch_kernel(_cuda_rms_normalize_gradient_accumulate_dscale_nc,
                    max_jobs(ncs, total_rows),
                    dscale.device(),
                    src.device(), gradient_input.device(),
                    scale.device(), gamma.device(),
                    total_rows, ncs);

                launch_kernel(_cuda_rms_normalize_gradient_accumulate_gamma_nc,
                    max_jobs(total_rows, ncs),
                    gamma_grad.device(),
                    src.device(), gradient_input.device(),
                    scale.device(),
                    total_rows, ncs);

                launch_kernel(_cuda_rms_normalize_gradient_apply_nc, max_jobs(ncs, total_rows),
                    src_grad.device(),
                    dscale.device(), src.device(), gradient_input.device(),
                    scale.device(), gamma.device(),
                    total_rows, ncs);
            }
            else
            {
                DLIB_CASSERT(gamma.nc() == src.k());
                DLIB_CASSERT(scale.num_samples() == ns && scale.k() == 1
                    && scale.nr() == nrs && scale.nc() == ncs);

                const size_t total_groups = ns * nrs * ncs;

                launch_kernel(_cuda_rms_normalize_gradient_accumulate_dscale_k,
                    max_jobs(ks, total_groups),
                    dscale.device(),
                    src.device(), gradient_input.device(),
                    scale.device(), gamma.device(),
                    ns, ks, nrs, ncs);

                launch_kernel(_cuda_rms_normalize_gradient_accumulate_gamma_k,
                    max_jobs(total_groups, ks),
                    gamma_grad.device(),
                    src.device(), gradient_input.device(),
                    scale.device(),
                    ns, ks, nrs, ncs);

                launch_kernel(_cuda_rms_normalize_gradient_apply_k, max_jobs(ks, total_groups),
                    src_grad.device(),
                    dscale.device(), src.device(), gradient_input.device(),
                    scale.device(), gamma.device(),
                    ns, ks, nrs, ncs);
            }
        }
    
    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_copy_tensor_add_to (float* dest, size_t size,  const float* src,  size_t dest_stride, size_t src_stride, size_t block_size)
        {
            for(auto i : grid_stride_range(0, size)) 
            {
                size_t blk = i/block_size;
                size_t j = i%block_size;
                dest[blk*dest_stride + j] += src[blk*src_stride + j];
            }
        }

        __global__ void _cuda_copy_tensor (float* dest, size_t size,  const float* src,  size_t dest_stride, size_t src_stride, size_t block_size)
        {
            for(auto i : grid_stride_range(0, size)) 
            {
                size_t blk = i/block_size;
                size_t j = i%block_size;
                dest[blk*dest_stride + j] = src[blk*src_stride + j];
            }
        }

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

            float* dest_p = dest.device() + dest_k_offset * dest.nc() * dest.nr();
            const float* src_p = src.device() + src_k_offset * src.nc() * src.nr();;

            if (add_to)
            {
                launch_kernel(_cuda_copy_tensor_add_to, max_jobs(dest.size()), 
                              dest_p, block_size*dest.num_samples(),
                              src_p, dest_sample_size, src_sample_size, block_size);
            }
            else
            {
                launch_kernel(_cuda_copy_tensor, max_jobs(dest.size()), 
                              dest_p, block_size*dest.num_samples(),
                              src_p, dest_sample_size, src_sample_size, block_size);
            }
        }

        __global__ void _cuda_copy_strided_tensor_add_to (float* dest, const float* src, 
                                                        size_t ns, size_t nk, size_t nr, size_t nc,
                                                        size_t dk, size_t dr, size_t dc,
                                                        size_t sk, size_t sr, size_t sc)
        {
            for(auto i : grid_stride_range(0, ns*nk*nr*nc)) 
            {
                size_t n,k,r,c;
                unpack_idx(i, nk,nr,nc, n,k,r,c);
                dest[pack_idx(dk,dr,dc, n,k,r,c)] += src[pack_idx(sk,sr,sc, n,k,r,c)];
            }
        }

        __global__ void _cuda_copy_strided_tensor (float* dest, const float* src,
                                                   size_t ns, size_t nk, size_t nr, size_t nc,
                                                   size_t dk, size_t dr, size_t dc,
                                                   size_t sk, size_t sr, size_t sc)
        {
            for(auto i : grid_stride_range(0, ns*nk*nr*nc)) 
            {
                size_t n,k,r,c;
                unpack_idx(i, nk,nr,nc, n,k,r,c);
                dest[pack_idx(dk,dr,dc, n,k,r,c)] = src[pack_idx(sk,sr,sc, n,k,r,c)];
            }
        }

       void copy_tensor(
            bool add_to,
            tensor& dest,
            size_t dk, size_t dnr, size_t dnc,
            const tensor& src,
            size_t sk, size_t snr, size_t snc,
            size_t k, size_t nr, size_t nc
        )
        {

            DLIB_CASSERT(dest.num_samples() == src.num_samples(), "All sources should fit into dest tensor size");
            DLIB_CASSERT(dest.k() - dk >= k &&
                dest.nr() - dnr >= nr &&
                dest.nc() - dnc >= nc, "Not enough space in dest tensor");
            DLIB_CASSERT(src.k() - sk >= k &&
                src.nr() - snr >= nr &&
                src.nc() - snc >= nc, "Not enough space in src tensor");

            float* dest_p = dest.device() + dk * static_cast<size_t>(dest.nc() * dest.nr()) \
                                          + dnr * static_cast<size_t>(dest.nc()) \
                                          + dnc;

            const float* src_p = src.device() + sk * static_cast<size_t>(src.nc() * src.nr()) \
                                              + snr * static_cast<size_t>(src.nc()) \
                                              + snc;

            if (add_to)
            {
                launch_kernel(_cuda_copy_strided_tensor_add_to, max_jobs(dest.size()), 
                              dest_p, src_p, dest.num_samples(),
                              k, nr, nc,
                              dest.k(), dest.nr(), dest.nc(),
                              src.k(), src.nr(), src.nc());
            }
            else
            {
                launch_kernel(_cuda_copy_strided_tensor, max_jobs(dest.size()), 
                              dest_p, src_p, dest.num_samples(),
                              k, nr, nc,
                              dest.k(), dest.nr(), dest.nc(),
                              src.k(), src.nr(), src.nc());
            }
        }


    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_transpose(size_t dsize, size_t dk, size_t dnr, size_t dnc, float* d,
            size_t sk, size_t snr, int snc, const float* s, const bool add_to)
        {
            const auto plane_size = dnr * dnc;
            const auto sample_size = dk * plane_size;
            for (auto i : grid_stride_range(0, dsize))
            {
                const auto n = i / sample_size;
                const auto idx = i % plane_size;
                const auto in_k = (i / plane_size) % dk;
                const auto in_r = idx % dnc;
                const auto in_c = idx / dnc;

                const auto in_idx = ((n * sk + in_k) * snr + in_r) * snc + in_c;
                if (add_to) d[i] += s[in_idx];
                else d[i] = s[in_idx];
            }
        }

        void transpose(
            bool add_to,
            tensor& dest,
            const tensor& src            
        )
        {
            DLIB_CASSERT(is_same_object(dest, src) == false);
            DLIB_CASSERT(dest.num_samples() == src.num_samples() &&
                dest.k() == src.k() &&
                dest.nr() == src.nc() &&
                dest.nc() == src.nr(),
                "Incompatible tensor dimensions.");

            launch_kernel(_cuda_transpose, max_jobs(dest.size()), dest.size(),
                dest.k(), dest.nr(), dest.nc(), dest.device(),
                src.k(), src.nr(), src.nc(), src.device(), add_to);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_compute_halt_logits_kernel(
            float* logits,
            float* halt_probs,
            const float* state,
            const float* halt_params,
            const float* active_mask,
            float inv_channels,
            size_t batch_size,
            size_t seq_len,
            size_t num_channels,
            size_t feature_dim
        )
        {
            const size_t total_positions = batch_size * seq_len;

            const float b_halt = halt_params[feature_dim];
            const float* W_halt = halt_params;

            for (auto pos : grid_stride_range(0, total_positions))
            {
                if (active_mask[pos] < 0.5f)
                {
                    logits[pos] = 0.0f;
                    halt_probs[pos] = 0.0f;
                    continue;
                }

                const size_t b = pos / seq_len;
                const size_t s = pos % seq_len;

                float logit = b_halt;
                for (size_t c = 0; c < num_channels; ++c)
                {
                    for (size_t f = 0; f < feature_dim; ++f)
                    {
                        const size_t idx = ((b * num_channels + c) * seq_len + s) * feature_dim + f;
                        logit += W_halt[f] * state[idx] * inv_channels;
                    }
                }

                logits[pos] = logit;
                halt_probs[pos] = 1.0f / (1.0f + expf(-logit));
            }
        }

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
            const long total_positions = batch_size * seq_len;
            const float inv_channels = 1.0f / static_cast<float>(num_channels);

            launch_kernel(_cuda_compute_halt_logits_kernel,
                max_jobs(total_positions),
                logits.device(),
                halt_probs.device(),
                state.device(),
                halt_params.device(),
                active_mask.device(),
                inv_channels,
                batch_size,
                seq_len,
                num_channels,
                feature_dim);
        }

        __global__ void _cuda_compute_halt_gradient_diff_term(
            float* diff_terms,
            const float* gradient_input,
            const float* state,
            const float* final_state,
            const float* active_mask,
            const float* n_steps,
            long current_step,
            size_t batch_size,
            size_t seq_len,
            size_t num_channels,
            size_t feature_dim
        )
        {
            const size_t total_positions = batch_size * seq_len;
            const size_t features_per_pos = num_channels * feature_dim;

            for (auto pos : grid_stride_range_y(0, total_positions))
            {
                if (active_mask[pos] < 0.5f)
                {
                    if (threadIdx.x == 0) diff_terms[pos] = 0.0f;
                    continue;
                }

                const long N_t = static_cast<long>(n_steps[pos]);
                if (current_step >= N_t || current_step == N_t - 1)
                {
                    if (threadIdx.x == 0) diff_terms[pos] = 0.0f;
                    continue;
                }

                const size_t b = pos / seq_len;
                const size_t s = pos % seq_len;

                float temp = 0.0f;
                for (auto feat_idx : grid_stride_range(0, features_per_pos))
                {
                    const size_t c = feat_idx / feature_dim;
                    const size_t f = feat_idx % feature_dim;
                    const size_t idx = ((b * num_channels + c) * seq_len + s) * feature_dim + f;
                    temp += gradient_input[idx] * (state[idx] - final_state[idx]);
                }

                warp_reduce_atomic_add(diff_terms[pos], temp);
            }
        }

        __global__ void _cuda_compute_halt_gradient_params(
            float* grad_W_halt,
            float* grad_b_halt,
            float* grad_state,
            const float* diff_terms,
            const float* state,
            const float* halt_probs,
            const float* W_halt,
            const float* active_mask,
            const float* n_steps,
            long current_step,
            size_t batch_size,
            size_t seq_len,
            size_t num_channels,
            size_t feature_dim,
            float inv_channels,
            float ponder_penalty,
            bool gradient_check_mode
        )
        {
            const size_t total_positions = batch_size * seq_len;
            const size_t features_per_pos = num_channels * feature_dim;

            for (auto pos : grid_stride_range_y(0, total_positions))
            {
                if (active_mask[pos] < 0.5f) continue;

                const long N_t = static_cast<long>(n_steps[pos]);
                if (current_step >= N_t || current_step == N_t - 1) continue;

                const float h = halt_probs[pos];
                float grad_h = diff_terms[pos];

                if (!gradient_check_mode)
                    grad_h -= ponder_penalty;

                if (!gradient_check_mode && fabsf(grad_h) <= 1e-10f) continue;

                const float sig_grad = h * (1.0f - h);
                const float grad_logit = grad_h * sig_grad;

                const size_t b = pos / seq_len;
                const size_t s = pos % seq_len;

                for (auto feat_idx : grid_stride_range(0, features_per_pos))
                {
                    const size_t c = feat_idx / feature_dim;
                    const size_t f = feat_idx % feature_dim;
                    const size_t idx = ((b * num_channels + c) * seq_len + s) * feature_dim + f;

                    const float state_val = state[idx];
                    atomicAdd(&grad_W_halt[f], grad_logit * state_val * inv_channels);
                    atomicAdd(&grad_state[idx], grad_logit * W_halt[f] * inv_channels);
                }

                if (threadIdx.x == 0) atomicAdd(grad_b_halt, grad_logit);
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
            const long total_positions = batch_size * seq_len;
            const long features_per_pos = num_channels * feature_dim;
            const float inv_channels = 1.0f / static_cast<float>(num_channels);

            // Temporary buffer for diff_terms
            resizable_tensor diff_terms;
            diff_terms.set_size(total_positions, 1, 1, 1);
            diff_terms = 0;

            // Phase 1: compute diff_term for each position
            launch_kernel(_cuda_compute_halt_gradient_diff_term,
                max_jobs(features_per_pos, total_positions),
                diff_terms.device(),
                gradient_input.device(),
                state.device(),
                final_state.device(),
                active_mask.device(),
                n_steps.device(),
                current_step,
                batch_size,
                seq_len,
                num_channels,
                feature_dim);

            // Phase 2: compute parameter and state gradients
            launch_kernel(_cuda_compute_halt_gradient_params,
                max_jobs(features_per_pos, total_positions),
                grad_params.device(),
                grad_params.device() + feature_dim,
                grad_state.device(),
                diff_terms.device(),
                state.device(),
                halt_probs.device(),
                halt_params.device(),
                active_mask.device(),
                n_steps.device(),
                current_step,
                batch_size,
                seq_len,
                num_channels,
                feature_dim,
                inv_channels,
                ponder_penalty,
                gradient_check_mode);
        }

        __global__ void _cuda_accumulate_weighted_state(
            float* output,
            const float* state,
            const float* weights,
            const float* active_mask,
            size_t batch_size,
            size_t seq_len,
            size_t num_channels,
            size_t feature_dim
        )
        {
            const size_t total_positions = batch_size * seq_len;
            const size_t features_per_pos = num_channels * feature_dim;

            for (auto pos : grid_stride_range_y(0, total_positions))
            {
                if (active_mask[pos] < 0.5f) continue;

                const size_t b = pos / seq_len;
                const size_t s = pos % seq_len;
                const float w = weights[pos];

                for (auto feat_idx : grid_stride_range(0, features_per_pos))
                {
                    const size_t c = feat_idx / feature_dim;
                    const size_t f = feat_idx % feature_dim;
                    const size_t idx = ((b * num_channels + c) * seq_len + s) * feature_dim + f;
                    atomicAdd(&output[idx], w * state[idx]);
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
            const long total_positions = batch_size * seq_len;
            const long features_per_pos = num_channels * feature_dim;

            launch_kernel(_cuda_accumulate_weighted_state,
                max_jobs(features_per_pos, total_positions),
                output.device(),
                state.device(),
                weights.device(),
                active_mask.device(),
                batch_size,
                seq_len,
                num_channels,
                feature_dim);
        }

        __global__ void _cuda_apply_act_depth_scaling(
            float* gradients,
            const float* n_steps,
            size_t batch_size,
            size_t seq_len,
            size_t num_channels,
            size_t feature_dim,
            float inv_max_steps
        )
        {
            const size_t total_positions = batch_size * seq_len;
            const size_t features_per_pos = num_channels * feature_dim;

            for (auto pos : grid_stride_range_y(0, total_positions))
            {
                const size_t b = pos / seq_len;
                const size_t s = pos % seq_len;
                const float depth = n_steps[pos];
                const float scale = 1.0f / (1.0f + 0.1f * depth * inv_max_steps);

                for (auto feat_idx : grid_stride_range(0, features_per_pos))
                {
                    const size_t c = feat_idx / feature_dim;
                    const size_t f = feat_idx % feature_dim;
                    const size_t idx = ((b * num_channels + c) * seq_len + s) * feature_dim + f;
                    gradients[idx] *= scale;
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
            const long total_positions = batch_size * seq_len;
            const long features_per_pos = num_channels * feature_dim;
            const float inv_max_steps = 1.0f / static_cast<float>(max_steps);

            launch_kernel(_cuda_apply_act_depth_scaling,
                max_jobs(features_per_pos, total_positions),
                gradients.device(),
                n_steps.device(),
                batch_size,
                seq_len,
                num_channels,
                feature_dim,
                inv_max_steps);
        }

    // ----------------------------------------------------------------------------------------

        __global__ void apply_rope_kernel(
            float* __restrict__ data,
            const float* __restrict__ cos_cache,
            const float* __restrict__ sin_cache,
            const size_t total_pairs,
            const long num_heads,
            const long seq_len,
            const long d_head,
            const long half_d,
            const long rot_dim,
            const bool is_backward)
        {
            for (auto pair_id : grid_stride_range(0, total_pairs))
            {
                const long pair_idx = pair_id % half_d;
                const long pos = (pair_id / half_d) % seq_len;
                const long head = (pair_id / (half_d * seq_len)) % num_heads;
                const long batch = pair_id / (half_d * seq_len * num_heads);

                const long dim_i = pair_idx * 2;
                if (dim_i >= rot_dim) continue;

                const long base_offset = ((batch * num_heads + head) * seq_len + pos) * d_head;
                const long data_offset = base_offset + dim_i;
                const long trig_offset = pos * half_d + pair_idx;

                const float c = cos_cache[trig_offset];
                const float s = sin_cache[trig_offset];
                const float x0 = data[data_offset];
                const float x1 = data[data_offset + 1];

                if (!is_backward)
                {
                    // Forward: rotation standard
                    data[data_offset] = x0 * c - x1 * s;
                    data[data_offset + 1] = x0 * s + x1 * c;
                }
                else
                {
                    // Backward: rotation inverse
                    data[data_offset] = x0 * c + x1 * s;
                    data[data_offset + 1] = -x0 * s + x1 * c;
                }
            }
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_act_mark_active(
            float* active_mask,
            float* active_count,
            const float* cumulative_halting,
            float halt_threshold,
            size_t total_positions
        )
        {
            for (auto pos : grid_stride_range(0, total_positions))
            {
                const bool still_running = cumulative_halting[pos] < halt_threshold;
                active_mask[pos] = still_running ? 1.0f : 0.0f;
                if (still_running) atomicAdd(active_count, 1.0f);
            }
        }

        __global__ void _cuda_broadcast_row(
            float* dest, const float* row, size_t n, long nc)
        {
            for (auto i : dlib::cuda::grid_stride_range(0, n))
                dest[i] = row[i % nc];
        }

        void broadcast_row (
            tensor& dest,
            const tensor& row
        )
        {
            DLIB_CASSERT(row.size() == (size_t)dest.nc());
            if (dest.size() == 0) return;

            launch_kernel(_cuda_broadcast_row, max_jobs(dest.size()),
                          dest.device_write_only(), row.device(), dest.size(), dest.nc());
        }

    // -----------------------------------------------------------------------------------

        void act_mark_active(
            tensor& active_mask,
            tensor& active_count,
            const tensor& cumulative_halting,
            float halt_threshold
        )
        {
            const size_t total_positions = cumulative_halting.size();
            float* counter = active_count.device_write_only();
            CHECK_CUDA(cudaMemsetAsync(counter, 0, sizeof(float)));

            launch_kernel(_cuda_act_mark_active,
                max_jobs(total_positions),
                active_mask.device_write_only(),
                counter,
                cumulative_halting.device(),
                halt_threshold,
                total_positions);
        }

        __global__ void _cuda_act_update_halting(
            float* cumulative_halting,
            float* remainders,
            float* n_steps,
            float* step_weights,
            const float* halt_probs,
            const float* active_mask,
            long step,
            long max_steps,
            float halt_threshold,
            size_t total_positions
        )
        {
            for (auto pos : grid_stride_range(0, total_positions))
            {
                if (active_mask[pos] < 0.5f) continue;

                const float h = halt_probs[pos];
                const float new_cum = cumulative_halting[pos] + h;

                if (new_cum >= halt_threshold || step == max_steps - 1)
                {
                    step_weights[pos] = remainders[pos];
                    n_steps[pos] = static_cast<float>(step + 1);
                    cumulative_halting[pos] = halt_threshold;
                }
                else
                {
                    step_weights[pos] = h;
                    cumulative_halting[pos] = new_cum;
                    remainders[pos] = remainders[pos] - h;
                }
            }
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
            const size_t total_positions = cumulative_halting.size();

            launch_kernel(_cuda_act_update_halting,
                max_jobs(total_positions),
                cumulative_halting.device(),
                remainders.device(),
                n_steps.device(),
                step_weights.device(),
                halt_probs.device(),
                active_mask.device(),
                step,
                max_steps,
                halt_threshold,
                total_positions);
        }

        __global__ void _cuda_act_gather_final_state(
            float* final_state,
            const float* step_state,
            const float* n_steps,
            long step,
            size_t seq_len,
            size_t num_channels,
            size_t feature_dim,
            size_t total_elements
        )
        {
            for (auto idx : grid_stride_range(0, total_elements))
            {
                const size_t f = idx % feature_dim;
                const size_t rest = idx / feature_dim;
                const size_t s = rest % seq_len;
                const size_t b = (rest / seq_len) / num_channels;
                const size_t pos = b * seq_len + s;
                (void)f;

                if (static_cast<long>(n_steps[pos]) == step + 1)
                    final_state[idx] = step_state[idx];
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
            const size_t total_elements = (size_t)batch_size * num_channels * seq_len * feature_dim;

            launch_kernel(_cuda_act_gather_final_state,
                max_jobs(total_elements),
                final_state.device(),
                step_state.device(),
                n_steps.device(),
                step,
                seq_len,
                num_channels,
                feature_dim,
                total_elements);
        }

        __global__ void _cuda_act_accumulate_output_grad(
            float* grad_state,
            const float* gradient_input,
            const float* step_weights,
            const float* active_mask,
            const float* n_steps,
            long step,
            size_t seq_len,
            size_t num_channels,
            size_t feature_dim,
            size_t total_elements
        )
        {
            for (auto idx : grid_stride_range(0, total_elements))
            {
                const size_t rest = idx / feature_dim;
                const size_t s = rest % seq_len;
                const size_t b = (rest / seq_len) / num_channels;
                const size_t pos = b * seq_len + s;

                if (active_mask[pos] < 0.5f) continue;
                if (step >= static_cast<long>(n_steps[pos])) continue;

                grad_state[idx] += step_weights[pos] * gradient_input[idx];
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
            const size_t total_elements = (size_t)batch_size * num_channels * seq_len * feature_dim;

            launch_kernel(_cuda_act_accumulate_output_grad,
                max_jobs(total_elements),
                grad_state.device(),
                gradient_input.device(),
                step_weights.device(),
                active_mask.device(),
                n_steps.device(),
                step,
                seq_len,
                num_channels,
                feature_dim,
                total_elements);
        }

        void apply_rotary_positional_embedding(
            bool is_backward,
            tensor& data,
            const tensor& cos_cache,
            const tensor& sin_cache)
        {
            const long batch_size = data.num_samples();
            const long num_heads = data.k();
            const long seq_len = data.nr();
            const long d_head = data.nc();
            const long half_d = d_head / 2;

            DLIB_CASSERT(cos_cache.nr() == seq_len, "cos_cache.nr() must match seq_len");
            DLIB_CASSERT(cos_cache.nc() == half_d, "cos_cache.nc() must be d_head/2");
            DLIB_CASSERT(sin_cache.nr() == seq_len, "sin_cache.nr() must match seq_len");
            DLIB_CASSERT(sin_cache.nc() == half_d, "sin_cache.nc() must be d_head/2");

            const bool is_odd = (d_head % 2 != 0);
            const long rot_dim = is_odd ? d_head - 1 : d_head;

            const size_t total_elements = batch_size * num_heads * seq_len * half_d;
            if (total_elements == 0) return;

            launch_kernel(apply_rope_kernel, max_jobs(total_elements),
                data.device(),
                cos_cache.device(),
                sin_cache.device(),
                total_elements,
                num_heads,
                seq_len,
                d_head,
                half_d,
                rot_dim,
                is_backward
            );
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_split_heads(
            int add_to,
            float* dst, const float* src,
            long B, long NHEADS, long N, long HDIM)
        {
            const long total = B * NHEADS * N * HDIM;
            for (auto idx : grid_stride_range(0, total))
            {
                const long d = idx % HDIM;
                const long n = (idx / HDIM) % N;
                const long h = (idx / (HDIM * N)) % NHEADS;
                const long b = idx / (HDIM * N * NHEADS);

                // src is [B, 1, N, NHEADS*HDIM]
                const long src_idx = (b * N + n) * (NHEADS * HDIM) + h * HDIM + d;

                if (add_to) dst[idx] += src[src_idx];
                else        dst[idx] = src[src_idx];
            }
        }

        __global__ void _cuda_merge_heads(
            int add_to,
            float* dst, const float* src,
            long B, long NHEADS, long N, long HDIM)
        {
            const long total = B * NHEADS * N * HDIM;
            for (auto idx : grid_stride_range(0, total))
            {
                const long d = idx % HDIM;
                const long n = (idx / HDIM) % N;
                const long h = (idx / (HDIM * N)) % NHEADS;
                const long b = idx / (HDIM * N * NHEADS);

                // dst is [B, 1, N, NHEADS*HDIM]
                const long dst_idx = (b * N + n) * (NHEADS * HDIM) + h * HDIM + d;

                if (add_to) dst[dst_idx] += src[idx];
                else        dst[dst_idx] = src[idx];
            }
        }

        void split_heads(bool add_to, tensor& dst, const tensor& src)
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
            const long total = B * NHEADS * N * HDIM;

            launch_kernel(_cuda_split_heads, max_jobs(total),
                add_to ? 1 : 0, dst.device(), src.device(),
                B, NHEADS, N, HDIM);
        }

        void merge_heads(bool add_to, tensor& dst, const tensor& src)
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
            const long total = B * NHEADS * N * HDIM;

            launch_kernel(_cuda_merge_heads, max_jobs(total),
                add_to ? 1 : 0, dst.device(), src.device(),
                B, NHEADS, N, HDIM);
        }

    // ----------------------------------------------------------------------------------------

        // The threads of a block of _cuda_geodesic_update(), a power of two: its sums halve their terms.
        const int geodesic_threads = 256;

        __global__ void _cuda_geodesic_update(
            float* x, const float* g, long nc, float scale, float bias, float depth, const float* sb)
        {
            // The scale and the bias of a trained layer are read on the device.
            if (sb)
            {
                scale = sb[0];
                bias = sb[1];
            }
            /* One block per row.  Each thread adds its share of the sums of the row, in double
               precision, the block adds the shares in an order that never changes, and each
               thread then writes its values of the row. */
            __shared__ double sum_a[geodesic_threads];
            __shared__ double sum_b[geodesic_threads];
            // The square of the length of the row, its part along g, then the cosine and the scaled sine of its turn.
            __shared__ double turn[4];
            const size_t first = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(nc);
            float* xr = x + first;
            const float* gr = g + first;
            const int t = threadIdx.x;
            double xx = 0, xg = 0;
            for (long i = t; i < nc; i += geodesic_threads)
            {
                xx += (double)xr[i] * xr[i];
                xg += (double)xr[i] * gr[i];
            }
            sum_a[t] = xx;
            sum_b[t] = xg;
            __syncthreads();
            for (int width = geodesic_threads / 2; width > 0; width /= 2)
            {
                if (t < width)
                {
                    sum_a[t] += sum_a[t + width];
                    sum_b[t] += sum_b[t + width];
                }
                __syncthreads();
            }
            if (t == 0)
            {
                turn[0] = sum_a[0];
                turn[1] = sum_b[0] / (sum_a[0] > 1e-12 ? sum_a[0] : 1e-12);
            }
            __syncthreads();
            const double along = turn[1];
            double tt = 0;
            for (long i = t; i < nc; i += geodesic_threads)
            {
                const double v = gr[i] - along * xr[i];
                tt += v * v;
            }
            sum_a[t] = tt;
            __syncthreads();
            for (int width = geodesic_threads / 2; width > 0; width /= 2)
            {
                if (t < width) sum_a[t] += sum_a[t + width];
                __syncthreads();
            }
            if (t == 0)
            {
                double norm = ::sqrt(sum_a[0]);
                if (norm < 1e-8) norm = 1e-8;
                double radius = ::sqrt(turn[0]);
                if (radius < 1e-6) radius = 1e-6;
                const double quarter = 0.78539816339744830962;
                double theta = norm / radius;
                if (theta > quarter) theta = quarter;
                theta = (theta * scale + bias) / depth;
                if (theta > quarter) theta = quarter;
                turn[2] = ::cos(theta);
                turn[3] = ::sin(theta) * radius / norm;
            }
            __syncthreads();
            const double c = turn[2];
            const double s = turn[3];
            for (long i = t; i < nc; i += geodesic_threads)
                xr[i] = (float)(xr[i] * c + (gr[i] - along * xr[i]) * s);
        }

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
            const size_t rows = x.size() / static_cast<size_t>(x.nc());
            _cuda_geodesic_update<<<static_cast<unsigned int>(rows), geodesic_threads>>>(
                x.device(), g.device(), x.nc(), scale, bias, static_cast<float>(depth), nullptr);
            CHECK_CUDA(cudaGetLastError());
        }

        void geodesic_update(
            tensor& x,
            const tensor& g,
            const tensor& params,
            long depth
        )
        {
            DLIB_CASSERT(have_same_dimensions(x, g));
            DLIB_CASSERT(params.size() == 2 && depth > 0);
            DLIB_CASSERT(!is_same_object(x, g) && !is_same_object(x, params));
            if (x.size() == 0) return;
            const size_t rows = x.size() / static_cast<size_t>(x.nc());
            _cuda_geodesic_update<<<static_cast<unsigned int>(rows), geodesic_threads>>>(
                x.device(), g.device(), x.nc(), 1.0f, 0.0f, static_cast<float>(depth), params.device());
            CHECK_CUDA(cudaGetLastError());
        }

    // ----------------------------------------------------------------------------------------

        /* The backward pass of _cuda_geodesic_update(): one block per row, its sums in double
           precision added in an order that never changes, then each thread writes its values of the
           gradients.  The gradients of scale and bias of each row are added to dparams. */
        __global__ void _cuda_geodesic_update_gradient(
            float* dx, float* dg, float* dparams, const float* gi, const float* x, const float* g, long nc,
            const float* sb, float depth)
        {
            const float scale = sb[0];
            const float bias = sb[1];
            __shared__ double sum_a[geodesic_threads];
            __shared__ double sum_b[geodesic_threads];
            __shared__ double sum_c[geodesic_threads];
            __shared__ double sum_d[geodesic_threads];
            // along, cos, the factor of the output on t, the factor of t in its gradient, and those of x and g.
            __shared__ double k[8];
            const size_t first = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(nc);
            const float* xr = x + first;
            const float* gr = g + first;
            const float* go = gi + first;
            float* dxr = dx + first;
            float* dgr = dg + first;
            const int t = threadIdx.x;
            double xx = 0, xg = 0;
            for (long i = t; i < nc; i += geodesic_threads)
            {
                xx += (double)xr[i] * xr[i];
                xg += (double)xr[i] * gr[i];
            }
            sum_a[t] = xx;
            sum_b[t] = xg;
            __syncthreads();
            for (int width = geodesic_threads / 2; width > 0; width /= 2)
            {
                if (t < width)
                {
                    sum_a[t] += sum_a[t + width];
                    sum_b[t] += sum_b[t + width];
                }
                __syncthreads();
            }
            const double all_xx = sum_a[0];
            const double all_xg = sum_b[0];
            const double den = all_xx > 1e-12 ? all_xx : 1e-12;
            const double along = all_xg / den;
            __syncthreads();
            double tt = 0, tx = 0, ox = 0, ot = 0;
            for (long i = t; i < nc; i += geodesic_threads)
            {
                const double v = gr[i] - along * xr[i];
                tt += v * v;
                tx += v * xr[i];
                ox += (double)go[i] * xr[i];
                ot += (double)go[i] * v;
            }
            sum_a[t] = tt;
            sum_b[t] = tx;
            sum_c[t] = ox;
            sum_d[t] = ot;
            __syncthreads();
            for (int width = geodesic_threads / 2; width > 0; width /= 2)
            {
                if (t < width)
                {
                    sum_a[t] += sum_a[t + width];
                    sum_b[t] += sum_b[t + width];
                    sum_c[t] += sum_c[t + width];
                    sum_d[t] += sum_d[t + width];
                }
                __syncthreads();
            }
            if (t == 0)
            {
                const double quarter = 0.78539816339744830962;
                const double tlen = ::sqrt(sum_a[0]);
                const double norm = tlen > 1e-8 ? tlen : 1e-8;
                const double xlen = ::sqrt(all_xx);
                const double radius = xlen > 1e-6 ? xlen : 1e-6;
                double theta0 = norm / radius;
                if (theta0 > quarter) theta0 = quarter;
                const double theta1 = (theta0 * scale + bias) / depth;
                const double theta = theta1 < quarter ? theta1 : quarter;
                const double c = ::cos(theta), s = ::sin(theta);
                const double o_x = sum_c[0], o_t = sum_d[0];
                const double d_theta = -s * o_x + c * radius / norm * o_t;
                double d_radius = s / norm * o_t;
                double d_norm = -radius * s / (norm * norm) * o_t;
                double d_scale = 0, d_bias = 0;
                if (theta1 < quarter)
                {
                    d_scale = d_theta * theta0 / depth;
                    d_bias = d_theta / depth;
                    const double d_theta0 = d_theta * scale / depth;
                    if (norm / radius < quarter)
                    {
                        d_norm += d_theta0 / radius;
                        d_radius -= d_theta0 * norm / (radius * radius);
                    }
                }
                const double k_t = radius * s / norm;
                const double k_len = tlen > 1e-8 ? d_norm / tlen : 0.0;
                const double d_along = -(k_t * o_x + k_len * sum_b[0]);
                k[0] = along;
                k[1] = c;
                k[2] = k_t;
                k[3] = k_len;
                k[4] = d_along / den;
                k[5] = all_xx > 1e-12 ? -d_along * all_xg / (den * den) : 0.0;
                k[6] = xlen > 1e-6 ? d_radius / xlen : 0.0;
                atomicAdd(dparams, (float)d_scale);
                atomicAdd(dparams + 1, (float)d_bias);
            }
            __syncthreads();
            const double a = k[0], c = k[1], k_t = k[2], k_len = k[3], d_xg = k[4], d_xx = k[5], k_x = k[6];
            for (long i = t; i < nc; i += geodesic_threads)
            {
                const double v = gr[i] - a * xr[i];
                const double dt = go[i] * k_t + v * k_len;
                dxr[i] += (float)(go[i] * c - a * dt + d_xg * gr[i] + 2 * d_xx * xr[i] + k_x * xr[i]);
                dgr[i] += (float)(dt + d_xg * xr[i]);
            }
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
            DLIB_CASSERT(have_same_dimensions(x, g) && have_same_dimensions(x, gradient_input));
            DLIB_CASSERT(have_same_dimensions(x, x_grad) && have_same_dimensions(x, g_grad));
            DLIB_CASSERT(params.size() == 2 && params_grad.size() == 2 && depth > 0);
            DLIB_CASSERT(!is_same_object(x_grad, g_grad) && !is_same_object(x_grad, params_grad)
                && !is_same_object(g_grad, params_grad));
            params_grad = 0;
            if (x.size() == 0) return;
            const size_t rows = x.size() / static_cast<size_t>(x.nc());
            _cuda_geodesic_update_gradient<<<static_cast<unsigned int>(rows), geodesic_threads>>>(
                x_grad.device(), g_grad.device(), params_grad.device(), gradient_input.device(), x.device(),
                g.device(), x.nc(), params.device(), static_cast<float>(depth));
            CHECK_CUDA(cudaGetLastError());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_tensor_products(float* out, const float* a, const float* b, long heads, long rank,
            long w, float scale, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
            {
                const size_t e = i % w;
                const size_t h = (i / w) % heads;
                const size_t r = i / (w * heads);
                const float* ar = a + (r * heads + h) * rank;
                const float* br = b + r * rank * w + e;
                float sum = 0;
                for (long j = 0; j < rank; ++j) sum += ar[j] * br[j * w];
                out[i] = scale * sum;
            }
        }

        __global__ void _cuda_tensor_products_grad_a(float* da, const float* gi, const float* b, long heads,
            long rank, long w, float scale, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
            {
                const size_t j = i % rank;
                const size_t h = (i / rank) % heads;
                const size_t r = i / (rank * heads);
                const float* gr = gi + (r * heads + h) * w;
                const float* br = b + (r * rank + j) * w;
                float sum = 0;
                for (long e = 0; e < w; ++e) sum += gr[e] * br[e];
                da[i] = scale * sum;
            }
        }

        __global__ void _cuda_tensor_products_grad_b(float* db, const float* gi, const float* a, long heads,
            long rank, long w, float scale, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
            {
                const size_t e = i % w;
                const size_t j = (i / w) % rank;
                const size_t r = i / (w * rank);
                float sum = 0;
                for (long h = 0; h < heads; ++h) sum += a[(r * heads + h) * rank + j] * gi[(r * heads + h) * w + e];
                db[i] = scale * sum;
            }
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
            DLIB_CASSERT(heads > 0 && rank > 0 && a.size() % static_cast<size_t>(heads * rank) == 0);
            const long n = static_cast<long>(a.size()) / (heads * rank);
            DLIB_CASSERT(n > 0 && b.size() % static_cast<size_t>(n * rank) == 0);
            const long w = static_cast<long>(b.size()) / (n * rank);
            DLIB_CASSERT(out.size() == static_cast<size_t>(n * heads * w));
            DLIB_CASSERT(!is_same_object(out, a) && !is_same_object(out, b));
            launch_kernel(_cuda_tensor_products, max_jobs(out.size()), out.device_write_only(), a.device(),
                b.device(), heads, rank, w, scale, out.size());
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
            DLIB_CASSERT(heads > 0 && rank > 0 && a.size() % static_cast<size_t>(heads * rank) == 0);
            const long n = static_cast<long>(a.size()) / (heads * rank);
            DLIB_CASSERT(n > 0 && b.size() % static_cast<size_t>(n * rank) == 0);
            const long w = static_cast<long>(b.size()) / (n * rank);
            DLIB_CASSERT(gradient_input.size() == static_cast<size_t>(n * heads * w));
            DLIB_CASSERT(have_same_dimensions(a_grad, a) && have_same_dimensions(b_grad, b));
            DLIB_CASSERT(!is_same_object(a_grad, b_grad));
            launch_kernel(_cuda_tensor_products_grad_a, max_jobs(a.size()), a_grad.device_write_only(),
                gradient_input.device(), b.device(), heads, rank, w, scale, a.size());
            launch_kernel(_cuda_tensor_products_grad_b, max_jobs(b.size()), b_grad.device_write_only(),
                gradient_input.device(), a.device(), heads, rank, w, scale, b.size());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_token_shift(float* out, const float* raw, const float* alpha, const float* starts,
            long T, long C, long G, size_t n)
        {
            const long w = C / G;
            for (auto i : grid_stride_range(0, n))
            {
                const size_t c = i % C;
                const size_t t = (i / C) % T;
                const size_t b = i / (C * T);
                const long first = __float2int_rn(starts[b]);
                if (static_cast<long>(t) <= first)
                {
                    out[i] = raw[i];
                }
                else
                {
                    const float al = alpha[(b * T + t) * G + c / w];
                    out[i] = al * raw[i - C] + (1 - al) * raw[i];
                }
            }
        }

        __global__ void _cuda_token_shift_grad_raw(float* dr, const float* gi, const float* alpha,
            const float* starts, long T, long C, long G, size_t n)
        {
            const long w = C / G;
            for (auto i : grid_stride_range(0, n))
            {
                const size_t c = i % C;
                const size_t t = (i / C) % T;
                const size_t b = i / (C * T);
                const long first = __float2int_rn(starts[b]);
                const size_t h = c / w;
                float v = static_cast<long>(t) > first ? (1 - alpha[(b * T + t) * G + h]) * gi[i] : gi[i];
                if (static_cast<long>(t) + 1 < T && static_cast<long>(t) + 1 > first)
                    v += alpha[(b * T + t + 1) * G + h] * gi[i + C];
                dr[i] = v;
            }
        }

        __global__ void _cuda_token_shift_grad_alpha(float* da, const float* gi, const float* raw,
            const float* starts, long T, long C, long G, size_t n)
        {
            const long w = C / G;
            for (auto i : grid_stride_range(0, n))
            {
                const size_t h = i % G;
                const size_t t = (i / G) % T;
                const size_t b = i / (G * T);
                const long first = __float2int_rn(starts[b]);
                float sum = 0;
                if (static_cast<long>(t) > first)
                {
                    const float* now = raw + (b * T + t) * C + h * w;
                    const float* go = gi + (b * T + t) * C + h * w;
                    for (long e = 0; e < w; ++e) sum += go[e] * (now[e - C] - now[e]);
                }
                da[i] = sum;
            }
        }

        namespace
        {
            // The starts of a token shift, checked on the host, where the layers write them.
            void check_shift_starts(const tensor& starts, long T)
            {
                const float* s = starts.host();
                for (size_t b = 0; b < starts.size(); ++b)
                {
                    const long v = static_cast<long>(std::lround(s[b]));
                    DLIB_CASSERT(v >= 0 && v <= T, "a start of a token shift lies outside its sequence");
                }
            }
        }

        void token_shift(
            tensor& out,
            const tensor& raw,
            const tensor& alpha,
            const tensor& starts
        )
        {
            const long B = raw.num_samples(), T = raw.nr(), C = raw.nc(), G = alpha.nc();
            DLIB_CASSERT(raw.k() == 1 && alpha.num_samples() == B && alpha.k() == 1 && alpha.nr() == T);
            DLIB_CASSERT(G > 0 && C % G == 0 && starts.size() == static_cast<size_t>(B));
            DLIB_CASSERT(have_same_dimensions(out, raw) && !is_same_object(out, raw)
                && !is_same_object(out, alpha) && !is_same_object(out, starts));
            if (raw.size() == 0) return;
            check_shift_starts(starts, T);
            launch_kernel(_cuda_token_shift, max_jobs(raw.size()), out.device_write_only(), raw.device(),
                alpha.device(), starts.device(), T, C, G, raw.size());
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
            const long B = raw.num_samples(), T = raw.nr(), C = raw.nc(), G = alpha.nc();
            DLIB_CASSERT(raw.k() == 1 && alpha.num_samples() == B && alpha.k() == 1 && alpha.nr() == T);
            DLIB_CASSERT(G > 0 && C % G == 0 && starts.size() == static_cast<size_t>(B));
            DLIB_CASSERT(gradient_input.size() == raw.size());
            DLIB_CASSERT(have_same_dimensions(raw_grad, raw) && have_same_dimensions(alpha_grad, alpha));
            DLIB_CASSERT(!is_same_object(raw_grad, alpha_grad));
            if (raw.size() == 0) return;
            check_shift_starts(starts, T);
            launch_kernel(_cuda_token_shift_grad_raw, max_jobs(raw.size()), raw_grad.device_write_only(),
                gradient_input.device(), alpha.device(), starts.device(), T, C, G, raw.size());
            launch_kernel(_cuda_token_shift_grad_alpha, max_jobs(alpha.size()), alpha_grad.device_write_only(),
                gradient_input.device(), raw.device(), starts.device(), T, C, G, alpha.size());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_scale_head_rows(float* d, const float* s, const float* hs, const float* rs, long H,
            long T, long w, size_t n)
        {
            for (auto i : grid_stride_range(0, n))
            {
                const size_t t = (i / w) % T;
                const size_t h = (i / (w * T)) % H;
                const size_t b = i / (w * T * H);
                d[i] = s[i] * hs[h] * rs[b * T + t];
            }
        }

        // The threads of a block of _cuda_scale_head_rows_grad_heads(), a power of two.
        const int head_scale_threads = 256;

        // One block per head: the gradient of its factor, summed over its rows.
        __global__ void _cuda_scale_head_rows_grad_heads(float* dh, const float* gi, const float* s,
            const float* rs, long B, long H, long T, long w)
        {
            __shared__ float part[head_scale_threads];
            const size_t h = blockIdx.x;
            const size_t per_head = static_cast<size_t>(T) * static_cast<size_t>(w);
            float sum = 0;
            for (size_t k = threadIdx.x; k < static_cast<size_t>(B) * per_head; k += head_scale_threads)
            {
                const size_t b = k / per_head;
                const size_t rest = k - b * per_head;
                const size_t at = (b * H + h) * per_head + rest;
                sum += gi[at] * s[at] * rs[b * T + rest / w];
            }
            part[threadIdx.x] = sum;
            __syncthreads();
            for (int width = head_scale_threads / 2; width > 0; width /= 2)
            {
                if (static_cast<int>(threadIdx.x) < width) part[threadIdx.x] += part[threadIdx.x + width];
                __syncthreads();
            }
            if (threadIdx.x == 0) dh[h] = part[0];
        }

        void scale_head_rows(
            tensor& dest,
            const tensor& src,
            const tensor& head_scale,
            const tensor& row_scale
        )
        {
            const long B = src.num_samples(), H = src.k(), T = src.nr(), w = src.nc();
            DLIB_CASSERT(have_same_dimensions(dest, src));
            DLIB_CASSERT(head_scale.size() == static_cast<size_t>(H) && row_scale.size() == static_cast<size_t>(B * T));
            if (src.size() == 0) return;
            float* d = is_same_object(dest, src) ? dest.device() : dest.device_write_only();
            launch_kernel(_cuda_scale_head_rows, max_jobs(src.size()), d, src.device(), head_scale.device(),
                row_scale.device(), H, T, w, src.size());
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
            const long B = src.num_samples(), H = src.k(), T = src.nr(), w = src.nc();
            DLIB_CASSERT(head_scale.size() == static_cast<size_t>(H) && row_scale.size() == static_cast<size_t>(B * T));
            DLIB_CASSERT(gradient_input.size() == src.size());
            DLIB_CASSERT(have_same_dimensions(src_grad, src) && have_same_dimensions(head_scale_grad, head_scale));
            DLIB_CASSERT(!is_same_object(src_grad, head_scale_grad));
            if (src.size() == 0)
            {
                head_scale_grad = 0;
                return;
            }
            launch_kernel(_cuda_scale_head_rows, max_jobs(src.size()), src_grad.device_write_only(),
                gradient_input.device(), head_scale.device(), row_scale.device(), H, T, w, src.size());
            _cuda_scale_head_rows_grad_heads<<<static_cast<unsigned int>(H), head_scale_threads>>>(
                head_scale_grad.device_write_only(), gradient_input.device(), src.device(), row_scale.device(),
                B, H, T, w);
            CHECK_CUDA(cudaGetLastError());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_differential_heads(float* d, const float* heads, const float* lambda, long G,
            long group, long T, long w, size_t n)
        {
            const long S = group - 1;
            for (auto i : grid_stride_range(0, n))
            {
                const size_t e = i % w;
                const size_t t = (i / w) % T;
                const size_t k = (i / (w * T)) % (G * S);
                const size_t b = i / (w * T * G * S);
                const size_t g = k / S, s = k % S;
                const float l = lambda[(b * T + t) * G + g];
                const size_t sig = ((b * G * group + g * group + s) * T + t) * w + e;
                const size_t noise = ((b * G * group + g * group + S) * T + t) * w + e;
                d[i] = heads[sig] - l * heads[noise];
            }
        }

        __global__ void _cuda_differential_heads_grad_heads(float* dh, const float* gi, const float* lambda,
            long G, long group, long T, long w, size_t n)
        {
            const long S = group - 1;
            for (auto i : grid_stride_range(0, n))
            {
                const size_t e = i % w;
                const size_t t = (i / w) % T;
                const size_t k = (i / (w * T)) % (G * group);
                const size_t b = i / (w * T * G * group);
                const size_t g = k / group, s = k % group;
                if (static_cast<long>(s) < S)
                {
                    dh[i] = gi[((b * G * S + g * S + s) * T + t) * w + e];
                }
                else
                {
                    float sum = 0;
                    for (long j = 0; j < S; ++j) sum += gi[((b * G * S + g * S + j) * T + t) * w + e];
                    dh[i] = -lambda[(b * T + t) * G + g] * sum;
                }
            }
        }

        __global__ void _cuda_differential_heads_grad_lambda(float* dl, const float* gi, const float* heads,
            long G, long group, long T, long w, size_t n)
        {
            const long S = group - 1;
            for (auto i : grid_stride_range(0, n))
            {
                const size_t g = i % G;
                const size_t t = (i / G) % T;
                const size_t b = i / (G * T);
                const float* noise = heads + ((b * G * group + g * group + S) * T + t) * w;
                float sum = 0;
                for (long j = 0; j < S; ++j)
                {
                    const float* go = gi + ((b * G * S + g * S + j) * T + t) * w;
                    for (long e = 0; e < w; ++e) sum += go[e] * noise[e];
                }
                dl[i] = -sum;
            }
        }

        void differential_heads(
            tensor& dest,
            const tensor& heads,
            const tensor& lambda,
            long group
        )
        {
            const long B = heads.num_samples(), T = heads.nr(), w = heads.nc();
            DLIB_CASSERT(group >= 2 && heads.k() % group == 0);
            const long G = heads.k() / group, S = group - 1;
            DLIB_CASSERT(lambda.num_samples() == B && lambda.k() == 1 && lambda.nr() == T && lambda.nc() == G);
            DLIB_CASSERT(dest.num_samples() == B && dest.k() == G * S && dest.nr() == T && dest.nc() == w);
            DLIB_CASSERT(!is_same_object(dest, heads) && !is_same_object(dest, lambda));
            if (dest.size() == 0) return;
            launch_kernel(_cuda_differential_heads, max_jobs(dest.size()), dest.device_write_only(), heads.device(),
                lambda.device(), G, group, T, w, dest.size());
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
            const long B = heads.num_samples(), T = heads.nr(), w = heads.nc();
            DLIB_CASSERT(group >= 2 && heads.k() % group == 0);
            const long G = heads.k() / group, S = group - 1;
            DLIB_CASSERT(lambda.num_samples() == B && lambda.k() == 1 && lambda.nr() == T && lambda.nc() == G);
            DLIB_CASSERT(gradient_input.size() == static_cast<size_t>(B * G * S * T * w));
            DLIB_CASSERT(have_same_dimensions(heads_grad, heads) && have_same_dimensions(lambda_grad, lambda));
            DLIB_CASSERT(!is_same_object(heads_grad, lambda_grad));
            if (heads.size() == 0) return;
            launch_kernel(_cuda_differential_heads_grad_heads, max_jobs(heads.size()), heads_grad.device_write_only(),
                gradient_input.device(), lambda.device(), G, group, T, w, heads.size());
            launch_kernel(_cuda_differential_heads_grad_lambda, max_jobs(lambda.size()),
                lambda_grad.device_write_only(), gradient_input.device(), heads.device(), G, group, T, w,
                lambda.size());
        }

    // ----------------------------------------------------------------------------------------

        /* What the kernels of the Mamba-3 layers hold: the inputs and outputs of a state, the
           rotated pairs of a row, the channels of a head, and the values of the shared memory
           of a block (45 KB of the 48 KB a block has without asking for more). */
        const long mamba3_max_rank = 8;
        const long mamba3_max_angles = 256;
        const long mamba3_max_channels = 1024;
        const long mamba3_max_shared = 11264;
        // The threads of a block, at least: the rows of a head with few channels still have threads to share.
        const long mamba3_min_threads = 64;

        __device__ inline double cuda_mamba3_softplus(double x)
        {
            return x > 20.0 ? x : ::log1p(::exp(x));
        }

        __device__ inline double cuda_mamba3_sigmoid(double x)
        {
            return 1.0 / (1.0 + ::exp(-x));
        }

        /* The tokens of B sequences through a Mamba-3 layer, in one launch: one block per head
           and sequence, one thread per channel, the tokens one after the other.  For each token
           the block computes the scales of the rows of dyn and the angles of its head, then the
           input and output rows of its states, then its channels.  The rows stay in the shared
           memory of the block: the input rows of a token are those the next token reads as the
           previous ones, the two tables changing places at each token, and the state takes them
           back once, after the last token.  With chunk > 0, the state of the head goes to
           checkpoints at the start of every run of chunk tokens; each thread copies the values
           it wrote itself, so that the copy needs no barrier. */
        __global__ void _cuda_mamba3_steps(
            float* out, float* state, float* checkpoints, const float* in, const float* dyn, const float* norms,
            const float* bias, const float* misc, const float* mxz, const float* mo,
            long T, long H, long P, long N, long R, long S, long chunk, float eps)
        {
            extern __shared__ float shared[];
            float* scale = shared;
            float* cs = scale + 2 * R;
            float* sn = cs + S;
            float* q = sn + S;
            float* k = q + R * N;
            float* k_before = k + R * N;

            const long h = blockIdx.x;
            const long b = blockIdx.y;
            const long tid = threadIdx.x;
            const long threads = blockDim.x;
            const long half = N / 2;
            const long Z = H * S + H * P * N + H * R * N + H * P;
            const long C = chunk > 0 ? (T + chunk - 1) / chunk : 0;
            const double pi = 3.14159265358979323846;
            out += b * T * H * P;
            state += b * Z;
            in += b * T * H * (2 * P + 3);
            dyn += b * T * (2 * R * N + S);
            float* angle = state + h * S;
            float* channels = state + H * S + h * P * N;
            float* kept_rows = state + H * S + H * P * N + h * R * N;
            float* kept_inputs = state + H * S + H * P * N + H * R * N + h * P;
            const float* bias_k = bias + h * 2 * R * N;
            const float* bias_q = bias_k + R * N;
            const float* mx = mxz + h * 2 * R * P;
            const float* mz = mx + R * P;
            const float* mout = mo + h * R * P;
            const float skip = misc[H + h];

            for (long i = tid; i < R * N; i += threads) k_before[i] = kept_rows[i];
            float x_before = tid < P ? kept_inputs[tid] : 0.0f;

            for (long t = 0; t < T; ++t)
            {
                if (chunk > 0 && t % chunk == 0)
                {
                    float* cp = checkpoints + (b * C + t / chunk) * Z;
                    for (long a = tid; a < S; a += threads) cp[h * S + a] = angle[a];
                    for (long i = tid; i < R * N; i += threads) cp[H * S + H * P * N + h * R * N + i] = k_before[i];
                    if (tid < P)
                    {
                        for (long n = 0; n < N; ++n) cp[H * S + h * P * N + tid * N + n] = channels[tid * N + n];
                        cp[H * S + H * P * N + H * R * N + h * P + tid] = x_before;
                    }
                }
                const float* head = in + (t * H + h) * (2 * P + 3);
                const float* d = dyn + t * (2 * R * N + S);
                const double step = cuda_mamba3_softplus((double)head[2 * P] + misc[h]);

                // The scales of the rows of dyn, 1/sqrt(mean of the squares + eps), and the angles of the head.
                for (long j = tid; j < 2 * R; j += threads)
                {
                    const float* row = d + j * N;
                    float ss = 0;
                    for (long n = 0; n < N; ++n) ss += row[n] * row[n];
                    scale[j] = 1.0f / std::sqrt(ss / N + eps);
                }
                for (long a = tid; a < S; a += threads)
                {
                    double sum = angle[a] + ::tanh((double)d[2 * R * N + a]) * pi * step;
                    sum -= 2 * pi * ::floor((sum + pi) / (2 * pi));
                    const float turned = (float)sum;
                    angle[a] = turned;
                    cs[a] = ::cosf(turned);
                    sn[a] = ::sinf(turned);
                }
                // The previous token has left the table that k names, which this token writes.
                __syncthreads();

                /* The input and output rows of the states of the head: each row of dyn
                   normalized, its bias added, its pairs (i, i + N/2), i < S, turned by the
                   angles of the head. */
                for (long i = tid; i < R * N; i += threads)
                {
                    const long r = i / N;
                    const long n = i % N;
                    const float* row_k = d + r * N;
                    const float* row_q = d + (R + r) * N;
                    const float* bk = bias_k + r * N;
                    const float* bq = bias_q + r * N;
                    const float scale_k = scale[r];
                    const float scale_q = scale[R + r];
                    const long a = n < S ? n : (n >= half && n < half + S ? n - half : -1);
                    if (a < 0)
                    {
                        k[i] = row_k[n] * scale_k * norms[n] + bk[n];
                        q[i] = row_q[n] * scale_q * norms[N + n] + bq[n];
                    }
                    else
                    {
                        const long o = a + half;
                        const float ku = row_k[a] * scale_k * norms[a] + bk[a];
                        const float kv = row_k[o] * scale_k * norms[o] + bk[o];
                        const float qu = row_q[a] * scale_q * norms[N + a] + bq[a];
                        const float qv = row_q[o] * scale_q * norms[N + o] + bq[o];
                        k[i] = n < half ? ku * cs[a] - kv * sn[a] : ku * sn[a] + kv * cs[a];
                        q[i] = n < half ? qu * cs[a] - qv * sn[a] : qu * sn[a] + qv * cs[a];
                    }
                }
                __syncthreads();

                // The channel of the thread: its state takes its inputs by the trapezoid rule and gives its outputs.
                if (tid < P)
                {
                    const long p = tid;
                    const float z = head[p];
                    const float x = head[P + p];
                    double decay = -cuda_mamba3_softplus((double)head[2 * P + 1]);
                    if (decay > -1e-4) decay = -1e-4;
                    const double trapezoid = cuda_mamba3_sigmoid((double)head[2 * P + 2]);
                    const double kept = ::exp(decay * step);
                    const float alpha = (float)kept;
                    const float beta = (float)((1.0 - trapezoid) * step * kept);
                    const float gamma = (float)(trapezoid * step);
                    float now[mamba3_max_rank], before[mamba3_max_rank], y[mamba3_max_rank];
                    for (long r = 0; r < R; ++r)
                    {
                        now[r] = gamma * x * mx[r * P + p];
                        before[r] = beta * x_before * mx[r * P + p];
                        y[r] = 0;
                    }
                    float* s = channels + p * N;
                    for (long n = 0; n < N; ++n)
                    {
                        float v = alpha * s[n];
                        for (long r = 0; r < R; ++r) v += before[r] * k_before[r * N + n] + now[r] * k[r * N + n];
                        s[n] = v;
                        for (long r = 0; r < R; ++r) y[r] += v * q[r * N + n];
                    }
                    float sum = 0;
                    for (long r = 0; r < R; ++r)
                    {
                        const float gate = z * mz[r * P + p];
                        const float o = y[r] + skip * x * mx[r * P + p];
                        sum += gate / (1.0f + std::exp(-gate)) * o * mout[r * P + p];
                    }
                    out[(t * H + h) * P + p] = sum;
                    x_before = x;
                }
                float* rows = k;
                k = k_before;
                k_before = rows;
            }

            // What the next token of the sequence reads of the last one.
            for (long i = tid; i < R * N; i += threads) kept_rows[i] = k_before[i];
            if (tid < P) kept_inputs[tid] = x_before;
        }

        /* The gradient of the above, one block per head and sequence, one thread per channel.
           The runs of chunk tokens are taken from the last: each is computed again from its
           checkpoint, its states and what each of its tokens read kept in the scratch of the
           block, then gone through back in time.  Per token the threads of the channels give the
           gradient of the outputs and of the state update, then threads over the rows sum what the
           channels send to the input and output rows, then the rotations, the biases, the weights
           of the normalization and the rows of dyn take theirs.  The rows of dyn and their turns
           are shared by the heads: their gradient is added atomically, as are the gradients of the
           constants at the end. */
        __global__ void _cuda_mamba3_steps_gradient(
            float* in_grad, float* dyn_grad, float* norms_grad, float* bias_grad, float* misc_grad, float* mxz_grad,
            float* mo_grad, float* scratch, const float* gradient_input, const float* checkpoints, const float* in,
            const float* dyn, const float* norms, const float* bias, const float* misc, const float* mxz,
            const float* mo, long T, long H, long P, long N, long R, long S, long chunk, float eps)
        {
            extern __shared__ float shared[];
            const long RN = R * N;
            float* scale = shared;                // 2R
            float* cs = scale + 2 * R;            // S
            float* sn = cs + S;                   // S
            float* ang = sn + S;                  // S, the angles of the run computed again
            float* dangle = ang + S;              // S
            float* k_tab = dangle + S;            // RN
            float* kb_tab = k_tab + RN;           // RN
            float* q_tab = kb_tab + RN;           // RN
            float* unit = q_tab + RN;             // 2RN, the rows of dyn over their root mean square
            float* dunit = unit + 2 * RN;         // 2RN
            float* dk = dunit + 2 * RN;           // RN
            float* dq = dk + RN;                  // RN
            float* dk_carry = dq + RN;            // RN
            float* acc_bias = dk_carry + RN;      // 2RN
            float* acc_norms = acc_bias + 2 * RN; // 2N
            float* d_o = acc_norms + 2 * N;       // P R
            float* a_now = d_o + P * R;           // P R
            float* a_before = a_now + P * R;      // P R
            float* rowdot = a_before + P * R;     // 2R
            float* red = rowdot + 2 * R;          // 4: d_alpha, d_beta, d_gamma, d_step from the angles

            const long h = blockIdx.x;
            const long b = blockIdx.y;
            const long tid = threadIdx.x;
            const long threads = blockDim.x;
            const long half = N / 2;
            const long Z = H * S + H * P * N + H * R * N + H * P;
            const long C = (T + chunk - 1) / chunk;
            const long KEPT = 6 + S + 2 * RN;
            const long head_inputs = 2 * P + 3;
            const long dyn_row = 2 * RN + S;
            const double pi = 3.14159265358979323846;

            float* states = scratch + (b * H + h) * ((chunk + 1) * P * N + chunk * KEPT + P * N + RN);
            float* kept = states + (chunk + 1) * P * N;
            float* ds = kept + chunk * KEPT;
            float* kb0 = ds + P * N;

            in += b * T * H * head_inputs;
            in_grad += b * T * H * head_inputs;
            dyn += b * T * dyn_row;
            dyn_grad += b * T * dyn_row;
            gradient_input += b * T * H * P;
            const float* bias_k = bias + h * 2 * RN;
            const float* bias_q = bias_k + RN;
            const float* mx = mxz + h * 2 * R * P;
            const float* mz = mx + R * P;
            const float* mout = mo + h * R * P;
            const float skip = misc[H + h];

            for (long i = tid; i < RN; i += threads) { dk_carry[i] = 0; }
            for (long i = tid; i < 2 * RN; i += threads) acc_bias[i] = 0;
            for (long i = tid; i < 2 * N; i += threads) acc_norms[i] = 0;
            for (long a = tid; a < S; a += threads) dangle[a] = 0;
            if (tid < P)
                for (long n = 0; n < N; ++n) ds[tid * N + n] = 0;
            float dx_carry = 0, g_skip = 0, g_step_bias = 0;
            float g_mx[mamba3_max_rank], g_mz[mamba3_max_rank], g_mo[mamba3_max_rank];
            for (long r = 0; r < R; ++r) { g_mx[r] = 0; g_mz[r] = 0; g_mo[r] = 0; }

            for (long c = C - 1; c >= 0; --c)
            {
                const long t0 = c * chunk;
                const long t1 = t0 + chunk < T ? t0 + chunk : T;
                // The run again, from its checkpoint: states[i] holds s after token t0 + i - 1.
                const float* cp = checkpoints + (b * C + c) * Z;
                for (long a = tid; a < S; a += threads) ang[a] = cp[h * S + a];
                for (long i = tid; i < RN; i += threads)
                {
                    kb_tab[i] = cp[H * S + H * P * N + h * RN + i];
                    kb0[i] = kb_tab[i];
                }
                float x_run = 0, xb0 = 0;
                if (tid < P)
                {
                    for (long n = 0; n < N; ++n) states[tid * N + n] = cp[H * S + h * P * N + tid * N + n];
                    xb0 = cp[H * S + H * P * N + H * R * N + h * P + tid];
                    x_run = xb0;
                }
                for (long t = t0; t < t1; ++t)
                {
                    const long i_t = t - t0;
                    const float* head = in + (t * H + h) * head_inputs;
                    const float* d = dyn + t * dyn_row;
                    const double step = cuda_mamba3_softplus((double)head[2 * P] + misc[h]);
                    for (long j = tid; j < 2 * R; j += threads)
                    {
                        const float* row = d + j * N;
                        float ss = 0;
                        for (long n = 0; n < N; ++n) ss += row[n] * row[n];
                        scale[j] = 1.0f / std::sqrt(ss / N + eps);
                    }
                    for (long a = tid; a < S; a += threads)
                    {
                        double sum = ang[a] + ::tanh((double)d[2 * RN + a]) * pi * step;
                        sum -= 2 * pi * ::floor((sum + pi) / (2 * pi));
                        const float turned = (float)sum;
                        ang[a] = turned;
                        cs[a] = ::cosf(turned);
                        sn[a] = ::sinf(turned);
                        kept[i_t * KEPT + 6 + a] = turned;
                    }
                    __syncthreads();
                    for (long i = tid; i < RN; i += threads)
                    {
                        const long r = i / N;
                        const long n = i % N;
                        const float* row_k = d + r * N;
                        const float* row_q = d + (R + r) * N;
                        const long a = n < S ? n : (n >= half && n < half + S ? n - half : -1);
                        float kv, qv;
                        if (a < 0)
                        {
                            kv = row_k[n] * scale[r] * norms[n] + bias_k[r * N + n];
                            qv = row_q[n] * scale[R + r] * norms[N + n] + bias_q[r * N + n];
                        }
                        else
                        {
                            const long o = a + half;
                            const float ku = row_k[a] * scale[r] * norms[a] + bias_k[r * N + a];
                            const float kw = row_k[o] * scale[r] * norms[o] + bias_k[r * N + o];
                            const float qu = row_q[a] * scale[R + r] * norms[N + a] + bias_q[r * N + a];
                            const float qw = row_q[o] * scale[R + r] * norms[N + o] + bias_q[r * N + o];
                            kv = n < half ? ku * cs[a] - kw * sn[a] : ku * sn[a] + kw * cs[a];
                            qv = n < half ? qu * cs[a] - qw * sn[a] : qu * sn[a] + qw * cs[a];
                        }
                        k_tab[i] = kv;
                        q_tab[i] = qv;
                        kept[i_t * KEPT + 6 + S + i] = kv;
                        kept[i_t * KEPT + 6 + S + RN + i] = qv;
                    }
                    __syncthreads();
                    if (tid < P)
                    {
                        const long p = tid;
                        const float x = head[P + p];
                        double decay = -cuda_mamba3_softplus((double)head[2 * P + 1]);
                        if (decay > -1e-4) decay = -1e-4;
                        const double w = cuda_mamba3_sigmoid((double)head[2 * P + 2]);
                        const double kp = ::exp(decay * step);
                        const float alpha = (float)kp;
                        const float beta = (float)((1.0 - w) * step * kp);
                        const float gamma = (float)(w * step);
                        if (p == 0)
                        {
                            float* kt = kept + i_t * KEPT;
                            kt[0] = (float)step;
                            kt[1] = (float)decay;
                            kt[2] = (float)w;
                            kt[3] = alpha;
                            kt[4] = beta;
                            kt[5] = gamma;
                        }
                        const float* s0 = states + i_t * P * N + p * N;
                        float* s1 = states + (i_t + 1) * P * N + p * N;
                        for (long n = 0; n < N; ++n)
                        {
                            float v = alpha * s0[n];
                            for (long r = 0; r < R; ++r)
                                v += beta * x_run * mx[r * P + p] * kb_tab[r * N + n] + gamma * x * mx[r * P + p] * k_tab[r * N + n];
                            s1[n] = v;
                        }
                        x_run = x;
                    }
                    __syncthreads();
                    for (long i = tid; i < RN; i += threads) kb_tab[i] = k_tab[i];
                    __syncthreads();
                }

                for (long t = t1 - 1; t >= t0; --t)
                {
                    const long i_t = t - t0;
                    const float* kt = kept + i_t * KEPT;
                    const float* head = in + (t * H + h) * head_inputs;
                    const float* d = dyn + t * dyn_row;
                    float* gin = in_grad + (t * H + h) * head_inputs;
                    const float step = kt[0], decay = kt[1], w = kt[2], alpha = kt[3], beta = kt[4], gamma = kt[5];

                    // What this token read: its rows, those of the token before, its angles and its rows of dyn.
                    if (tid < 4) red[tid] = 0;
                    for (long i = tid; i < RN; i += threads)
                    {
                        k_tab[i] = kt[6 + S + i];
                        q_tab[i] = kt[6 + S + RN + i];
                        kb_tab[i] = t > t0 ? kt[6 + S + i - KEPT] : kb0[i];
                        dk[i] = dk_carry[i];
                        dq[i] = 0;
                    }
                    for (long a = tid; a < S; a += threads)
                    {
                        cs[a] = ::cosf(kt[6 + a]);
                        sn[a] = ::sinf(kt[6 + a]);
                    }
                    for (long j = tid; j < 2 * R; j += threads)
                    {
                        const float* row = d + j * N;
                        float ss = 0;
                        for (long n = 0; n < N; ++n) ss += row[n] * row[n];
                        scale[j] = 1.0f / std::sqrt(ss / N + eps);
                    }
                    __syncthreads();
                    for (long i = tid; i < 2 * RN; i += threads) unit[i] = d[i] * scale[i / N];

                    // The channels: the gradient of the output and of the state update.
                    if (tid < P)
                    {
                        const long p = tid;
                        const float zg = head[p];
                        const float x = head[P + p];
                        const float xb = t > t0 ? in[((t - 1) * H + h) * head_inputs + P + p] : xb0;
                        const float g_out = gradient_input[(t * H + h) * P + p];
                        const float* s_now = states + (i_t + 1) * P * N + p * N;
                        const float* s_before = states + i_t * P * N + p * N;
                        float* dsp = ds + p * N;
                        float gz = 0, gx = dx_carry;
                        for (long r = 0; r < R; ++r)
                        {
                            float yr = 0;
                            for (long n = 0; n < N; ++n) yr += s_now[n] * q_tab[r * N + n];
                            const float m_x = mx[r * P + p];
                            const float g = zg * mz[r * P + p];
                            const float sg = 1.0f / (1.0f + ::expf(-g));
                            const float silu = g * sg;
                            const float o = yr + skip * x * m_x;
                            const float dor = g_out * silu * mout[r * P + p];
                            g_mo[r] += g_out * silu * o;
                            const float d_gate = g_out * o * mout[r * P + p] * sg * (1.0f + g * (1.0f - sg));
                            gz += d_gate * mz[r * P + p];
                            g_mz[r] += d_gate * zg;
                            g_skip += dor * x * m_x;
                            gx += dor * skip * m_x;
                            g_mx[r] += dor * skip * x;
                            d_o[p * R + r] = dor;
                            for (long n = 0; n < N; ++n) dsp[n] += dor * q_tab[r * N + n];
                        }
                        float dot_state = 0;
                        for (long n = 0; n < N; ++n) dot_state += dsp[n] * s_before[n];
                        float part_beta = 0, part_gamma = 0, carry = 0;
                        for (long r = 0; r < R; ++r)
                        {
                            float dot_now = 0, dot_before = 0;
                            for (long n = 0; n < N; ++n)
                            {
                                dot_now += dsp[n] * k_tab[r * N + n];
                                dot_before += dsp[n] * kb_tab[r * N + n];
                            }
                            const float m_x = mx[r * P + p];
                            part_gamma += x * m_x * dot_now;
                            part_beta += xb * m_x * dot_before;
                            gx += gamma * m_x * dot_now;
                            carry += beta * m_x * dot_before;
                            g_mx[r] += gamma * x * dot_now + beta * xb * dot_before;
                            a_now[p * R + r] = gamma * x * m_x;
                            a_before[p * R + r] = beta * xb * m_x;
                        }
                        atomicAdd(&red[0], dot_state);
                        atomicAdd(&red[1], part_beta);
                        atomicAdd(&red[2], part_gamma);
                        gin[p] = gz;
                        gin[P + p] = gx;
                        // The first token of a sequence reads the state it started from, a constant.
                        dx_carry = t > 0 ? carry : 0.0f;
                    }
                    __syncthreads();

                    // What the channels send to the input and output rows of the token, and of the token before.
                    for (long i = tid; i < RN; i += threads)
                    {
                        const long r = i / N;
                        const long n = i % N;
                        float sq = 0, sk = 0, sc = 0;
                        for (long p = 0; p < P; ++p)
                        {
                            const float dsv = ds[p * N + n];
                            sq += d_o[p * R + r] * states[(i_t + 1) * P * N + p * N + n];
                            sk += a_now[p * R + r] * dsv;
                            sc += a_before[p * R + r] * dsv;
                        }
                        dq[i] = sq;
                        dk[i] += sk;
                        dk_carry[i] = t > 0 ? sc : 0.0f;
                    }
                    __syncthreads();

                    // What s_{t-1} receives, and the rotations: back to the rows before them, and to the angles.
                    if (tid < P)
                        for (long n = 0; n < N; ++n) ds[tid * N + n] *= alpha;
                    for (long a = tid; a < S; a += threads)
                    {
                        float d_phi = dangle[a];
                        for (long r = 0; r < R; ++r)
                        {
                            const long ia = r * N + a, ib = r * N + a + half;
                            const float ka = dk[ia], kb = dk[ib];
                            d_phi += -ka * k_tab[ib] + kb * k_tab[ia];
                            dk[ia] = ka * cs[a] + kb * sn[a];
                            dk[ib] = -ka * sn[a] + kb * cs[a];
                            const float qa = dq[ia], qb = dq[ib];
                            d_phi += -qa * q_tab[ib] + qb * q_tab[ia];
                            dq[ia] = qa * cs[a] + qb * sn[a];
                            dq[ib] = -qa * sn[a] + qb * cs[a];
                        }
                        const double th = ::tanh((double)d[2 * RN + a]);
                        atomicAdd(&dyn_grad[t * dyn_row + 2 * RN + a], (float)(step * d_phi * pi * (1.0 - th * th)));
                        atomicAdd(&red[3], (float)(th * pi * d_phi));
                        dangle[a] = d_phi;
                    }
                    __syncthreads();

                    // The biases of the head, the weights of the normalization, and the rows of unit.
                    for (long i = tid; i < RN; i += threads)
                    {
                        const long n = i % N;
                        acc_bias[i] += dk[i];
                        acc_bias[RN + i] += dq[i];
                        dunit[i] = dk[i] * norms[n];
                        dunit[RN + i] = dq[i] * norms[N + n];
                    }
                    for (long n = tid; n < N; n += threads)
                    {
                        float gk = 0, gq = 0;
                        for (long r = 0; r < R; ++r)
                        {
                            gk += dk[r * N + n] * unit[r * N + n];
                            gq += dq[r * N + n] * unit[(R + r) * N + n];
                        }
                        acc_norms[n] += gk;
                        acc_norms[N + n] += gq;
                    }
                    if (tid == 0)
                    {
                        // alpha = exp(A dt), beta = (1 - w) dt alpha, gamma = w dt.
                        double d_alpha = red[0];
                        const double d_beta = red[1], d_gamma = red[2];
                        const double d_w = -(double)step * alpha * d_beta + (double)step * d_gamma;
                        double d_step = (1 - (double)w) * alpha * d_beta + (double)w * d_gamma;
                        d_alpha += (1 - (double)w) * step * d_beta;
                        const double d_decay = (double)alpha * step * d_alpha;
                        d_step += (double)alpha * decay * d_alpha;
                        // dt = softplus(raw + bias), A = min(-softplus(raw), -1e-4), w = sigmoid(raw).
                        const double raw_step = (double)head[2 * P] + misc[h];
                        const double d_raw_step = (d_step + red[3]) * cuda_mamba3_sigmoid(raw_step);
                        gin[2 * P] = (float)d_raw_step;
                        g_step_bias += (float)d_raw_step;
                        const double raw_decay = head[2 * P + 1];
                        gin[2 * P + 1] = -cuda_mamba3_softplus(raw_decay) < -1e-4 ?
                            (float)(-d_decay * cuda_mamba3_sigmoid(raw_decay)) : 0.0f;
                        gin[2 * P + 2] = (float)(d_w * w * (1 - w));
                    }
                    __syncthreads();
                    for (long j = tid; j < 2 * R; j += threads)
                    {
                        float dot = 0;
                        for (long n = 0; n < N; ++n) dot += dunit[j * N + n] * unit[j * N + n];
                        rowdot[j] = dot;
                    }
                    __syncthreads();
                    for (long i = tid; i < 2 * RN; i += threads)
                    {
                        const long j = i / N;
                        atomicAdd(&dyn_grad[t * dyn_row + i], scale[j] * (dunit[i] - unit[i] * rowdot[j] / N));
                    }
                    __syncthreads();
                }
            }

            // The constants: the sums of the block join those of the other blocks.
            for (long i = tid; i < 2 * RN; i += threads) atomicAdd(&bias_grad[h * 2 * RN + i], acc_bias[i]);
            for (long i = tid; i < 2 * N; i += threads) atomicAdd(&norms_grad[i], acc_norms[i]);
            if (tid < P)
            {
                for (long r = 0; r < R; ++r)
                {
                    atomicAdd(&mxz_grad[h * 2 * R * P + r * P + tid], g_mx[r]);
                    atomicAdd(&mxz_grad[h * 2 * R * P + R * P + r * P + tid], g_mz[r]);
                    atomicAdd(&mo_grad[h * R * P + r * P + tid], g_mo[r]);
                }
                atomicAdd(&misc_grad[H + h], g_skip);
            }
            if (tid == 0) atomicAdd(&misc_grad[h], g_step_bias);
        }

        namespace
        {
            struct mamba3_sizes
            {
                long B, T, H, P, N, R, S, Z;
            };

            // B is the number of sequences when given, otherwise the number of states state_values holds.
            mamba3_sizes mamba3_geometry(
                const tensor& in, const tensor& dyn, const tensor& norms, const tensor& bias, const tensor& misc,
                const tensor& mxz, const tensor& mo, long state_values, long sequences)
            {
                mamba3_sizes z;
                z.N = static_cast<long>(norms.size()) / 2;
                z.H = static_cast<long>(misc.size()) / 2;
                DLIB_CASSERT(z.N >= 2 && z.N % 2 == 0 && z.H > 0);
                z.R = static_cast<long>(bias.size()) / (2 * z.N * z.H);
                DLIB_CASSERT(z.R > 0 && z.R <= mamba3_max_rank);
                z.P = static_cast<long>(mo.size()) / (z.H * z.R);
                DLIB_CASSERT(z.P > 0 && z.P <= mamba3_max_channels);
                DLIB_CASSERT(static_cast<long>(bias.size()) == 2 * z.H * z.R * z.N);
                DLIB_CASSERT(static_cast<long>(mo.size()) == z.H * z.R * z.P);
                DLIB_CASSERT(static_cast<long>(mxz.size()) == 2 * z.H * z.R * z.P);
                const long head_inputs = 2 * z.P + 3;
                const long tokens = static_cast<long>(in.size()) / (z.H * head_inputs);
                DLIB_CASSERT(tokens > 0 && static_cast<long>(in.size()) == tokens * z.H * head_inputs);
                DLIB_CASSERT(static_cast<long>(dyn.size()) % tokens == 0);
                z.S = static_cast<long>(dyn.size()) / tokens - 2 * z.R * z.N;
                DLIB_CASSERT(z.S >= 0 && z.S <= z.N / 2 && z.S <= mamba3_max_angles);
                z.Z = z.H * z.S + z.H * z.P * z.N + z.H * z.R * z.N + z.H * z.P;
                z.B = sequences > 0 ? sequences : state_values / z.Z;
                DLIB_CASSERT(z.B > 0 && (sequences > 0 || state_values == z.B * z.Z),
                    "the state holds the states of whole sequences");
                DLIB_CASSERT(tokens % z.B == 0);
                z.T = tokens / z.B;
                return z;
            }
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
            float eps
        )
        {
            DLIB_CASSERT(chunk >= 0);
            const mamba3_sizes z = mamba3_geometry(in, dyn, norms, bias, misc, mxz, mo,
                static_cast<long>(state.size()), 0);
            DLIB_CASSERT(static_cast<long>(out.size()) == z.B * z.T * z.H * z.P);
            const long values = 2 * z.R + 2 * z.S + 3 * z.R * z.N;
            DLIB_CASSERT(values <= mamba3_max_shared);
            if (chunk > 0) checkpoints.set_size(z.B, (z.T + chunk - 1) / chunk, 1, z.Z);

            const long threads = z.P < mamba3_min_threads ? mamba3_min_threads : z.P;
            const dim3 blocks(static_cast<unsigned int>(z.H), static_cast<unsigned int>(z.B));
            _cuda_mamba3_steps<<<blocks, static_cast<unsigned int>(threads), static_cast<size_t>(values) * sizeof(float)>>>(
                out.device(), state.device(), chunk > 0 ? checkpoints.device() : nullptr, in.device(), dyn.device(),
                norms.device(), bias.device(), misc.device(), mxz.device(), mo.device(), z.T, z.H, z.P, z.N, z.R, z.S,
                chunk, eps);
            CHECK_CUDA(cudaGetLastError());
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
            float eps
        )
        {
            resizable_tensor unused;
            mamba3_step(out, state, unused, 0, in, dyn, norms, bias, misc, mxz, mo, eps);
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
            float eps
        )
        {
            DLIB_CASSERT(chunk > 0);
            const mamba3_sizes z = mamba3_geometry(in, dyn, norms, bias, misc, mxz, mo, 0,
                checkpoints.num_samples());
            const long C = (z.T + chunk - 1) / chunk;
            DLIB_CASSERT(checkpoints.k() == C && checkpoints.nr() == 1 && checkpoints.nc() == z.Z);
            DLIB_CASSERT(static_cast<long>(gradient_input.size()) == z.B * z.T * z.H * z.P);
            DLIB_CASSERT(in_grad.size() == in.size() && dyn_grad.size() == dyn.size());
            DLIB_CASSERT(norms_grad.size() == norms.size() && bias_grad.size() == bias.size());
            DLIB_CASSERT(misc_grad.size() == misc.size() && mxz_grad.size() == mxz.size() && mo_grad.size() == mo.size());
            const long RN = z.R * z.N;
            const long values = 12 * RN + 3 * z.P * z.R + 4 * z.S + 2 * z.N + 4 * z.R + 4;
            DLIB_CASSERT(values <= mamba3_max_shared);

            const long KEPT = 6 + z.S + 2 * RN;
            const long per_block = (chunk + 1) * z.P * z.N + chunk * KEPT + z.P * z.N + RN;
            resizable_tensor scratch;
            scratch.set_size(z.B * z.H, per_block);
            dyn_grad = 0;
            norms_grad = 0;
            bias_grad = 0;
            misc_grad = 0;
            mxz_grad = 0;
            mo_grad = 0;

            const long threads = z.P < mamba3_min_threads ? mamba3_min_threads : z.P;
            const dim3 blocks(static_cast<unsigned int>(z.H), static_cast<unsigned int>(z.B));
            _cuda_mamba3_steps_gradient<<<blocks, static_cast<unsigned int>(threads),
                static_cast<size_t>(values) * sizeof(float)>>>(
                in_grad.device(), dyn_grad.device(), norms_grad.device(), bias_grad.device(), misc_grad.device(),
                mxz_grad.device(), mo_grad.device(), scratch.device(), gradient_input.device(), checkpoints.device(),
                in.device(), dyn.device(), norms.device(), bias.device(), misc.device(), mxz.device(), mo.device(),
                z.T, z.H, z.P, z.N, z.R, z.S, chunk, eps);
            CHECK_CUDA(cudaGetLastError());
        }

    // ----------------------------------------------------------------------------------------

        /* The value of channel c at step s of sequence b, before the sequence from history when it is
           given; 0 before both.  H steps of history, T steps of x, C channels. */
        __device__ inline float cuda_conv1d_input(const float* x, const float* history, size_t b, long s, size_t c,
            long T, long H, size_t C)
        {
            if (s >= 0) return x[(b * T + static_cast<size_t>(s)) * C + c];
            if (history && s >= -H) return history[(b * H + static_cast<size_t>(H + s)) * C + c];
            return 0.0f;
        }

        // The sum of the taps of channel c at step t of sequence b.
        __device__ inline float cuda_conv1d_sum(const float* x, const float* w, const float* history, size_t b, long t,
            size_t c, long T, long C, long K, long D, long H)
        {
            float v = 0;
            for (long j = 0; j < K; ++j)
                v += w[c * K + j] * cuda_conv1d_input(x, history, b, t - (K - 1 - j) * D, c, T, H, C);
            return v;
        }

        __global__ void _cuda_causal_conv1d(float* out, const float* x, const float* w, const float* history,
            long B, long T, long C, long K, long D, long H, bool apply_silu)
        {
            for (auto i : grid_stride_range(0, static_cast<size_t>(B) * T * C))
            {
                const size_t c = i % static_cast<size_t>(C);
                const size_t bt = i / static_cast<size_t>(C);
                const long t = static_cast<long>(bt % static_cast<size_t>(T));
                const size_t b = bt / static_cast<size_t>(T);
                float v = cuda_conv1d_sum(x, w, history, b, t, c, T, C, K, D, H);
                if (apply_silu) v = v / (1.0f + ::expf(-v));
                out[i] = v;
            }
        }

        // The gradient at the sums of the convolution, behind the activation.
        __global__ void _cuda_causal_conv1d_sums_gradient(float* dv, const float* gi, const float* x, const float* w,
            const float* history, long B, long T, long C, long K, long D, long H, bool apply_silu)
        {
            for (auto i : grid_stride_range(0, static_cast<size_t>(B) * T * C))
            {
                if (!apply_silu)
                {
                    dv[i] = gi[i];
                    continue;
                }
                const size_t c = i % static_cast<size_t>(C);
                const size_t bt = i / static_cast<size_t>(C);
                const long t = static_cast<long>(bt % static_cast<size_t>(T));
                const size_t b = bt / static_cast<size_t>(T);
                const float v = cuda_conv1d_sum(x, w, history, b, t, c, T, C, K, D, H);
                const float sig = 1.0f / (1.0f + ::expf(-v));
                dv[i] = gi[i] * sig * (1.0f + v * (1.0f - sig));
            }
        }

        // Each step receives the gradients of the later steps its taps reach.
        __global__ void _cuda_causal_conv1d_input_gradient(float* x_grad, const float* dv, const float* w, long B,
            long T, long C, long K, long D)
        {
            for (auto i : grid_stride_range(0, static_cast<size_t>(B) * T * C))
            {
                const size_t c = i % static_cast<size_t>(C);
                const size_t bt = i / static_cast<size_t>(C);
                const long s = static_cast<long>(bt % static_cast<size_t>(T));
                const size_t b = bt / static_cast<size_t>(T);
                float sum = 0;
                for (long j = 0; j < K; ++j)
                {
                    const long t = s + (K - 1 - j) * D;
                    if (t < T) sum += w[c * K + j] * dv[(b * T + static_cast<size_t>(t)) * C + c];
                }
                x_grad[i] += sum;
            }
        }

        // One thread per tap, its channel next to the channels of the threads beside it.
        __global__ void _cuda_causal_conv1d_taps_gradient(float* w_grad, const float* dv, const float* x,
            const float* history, long B, long T, long C, long K, long D, long H)
        {
            for (auto i : grid_stride_range(0, static_cast<size_t>(C) * K))
            {
                const size_t c = i % static_cast<size_t>(C);
                const long j = static_cast<long>(i / static_cast<size_t>(C));
                double sum = 0;
                for (size_t b = 0; b < static_cast<size_t>(B); ++b)
                    for (long t = 0; t < T; ++t)
                        sum += static_cast<double>(dv[(b * T + static_cast<size_t>(t)) * C + c])
                            * cuda_conv1d_input(x, history, b, t - (K - 1 - j) * D, c, T, H, C);
                w_grad[c * K + j] = static_cast<float>(sum);
            }
        }

        namespace
        {
            // The sizes of a short convolution, checked against the requirements of causal_conv1d().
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
                s.K = static_cast<long>(w.size() / static_cast<size_t>(s.C));
                s.D = dilation;
                s.H = (s.K - 1) * dilation;
                DLIB_CASSERT(history.size() == 0 || (history.num_samples() == s.B && history.k() == 1
                    && history.nr() == s.H && history.nc() == s.C));
                return s;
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
            const float* hp = history.size() != 0 ? history.device() : nullptr;
            launch_kernel(_cuda_causal_conv1d, max_jobs(static_cast<int>(std::min<size_t>(x.size(), 1u << 30))),
                out.device(), x.device(), w.device(), hp, s.B, s.T, s.C, s.K, s.D, s.H, apply_silu);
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
            const float* hp = history.size() != 0 ? history.device() : nullptr;
            const int jobs = static_cast<int>(std::min<size_t>(x.size(), 1u << 30));
            resizable_tensor dv;
            dv.copy_size(x);
            launch_kernel(_cuda_causal_conv1d_sums_gradient, max_jobs(jobs), dv.device(), gradient_input.device(),
                x.device(), w.device(), hp, s.B, s.T, s.C, s.K, s.D, s.H, apply_silu);
            launch_kernel(_cuda_causal_conv1d_input_gradient, max_jobs(jobs), x_grad.device(), dv.device(),
                w.device(), s.B, s.T, s.C, s.K, s.D);
            launch_kernel(_cuda_causal_conv1d_taps_gradient, max_jobs(static_cast<int>(w.size())), w_grad.device(),
                dv.device(), x.device(), hp, s.B, s.T, s.C, s.K, s.D, s.H);
        }

    // ----------------------------------------------------------------------------------------

        /* The kernels of the gated delta networks: one block per value head of a sequence and run of 32
           columns of its state, the 8 warps of the block sharing the rows of the state, each thread the
           rows y, y + 8, y + 16... of its column, y being its warp, in its registers.  The key dimension
           is at most 8 times delta_rows_per_thread. */
        const int delta_rows_per_thread = 32;
        const int delta_warps = 8;

        // What the threads of a block share for a token: its normalized query and key, and the sums of the warps.
        struct delta_shared
        {
            float q[delta_warps * delta_rows_per_thread];
            float k[delta_warps * delta_rows_per_thread];
            float norms[2][delta_warps];
            float sums[2][delta_warps][32];
        };

        /* The query and the key of the token whose row is row, for key head hk, normalized and scaled
           in shared memory; every thread of the block takes part, and they are ready when it returns. */
        __device__ __forceinline__ void cuda_delta_query_key(delta_shared& sh, const float* row, long Hk, long Dk,
            long hk, float query_scale, bool normalize_qk)
        {
            const int tid = threadIdx.y * 32 + threadIdx.x;
            float qv = 0, kv = 0;
            if (tid < Dk)
            {
                qv = row[hk * Dk + tid];
                kv = row[Hk * Dk + hk * Dk + tid];
            }
            float qs = query_scale, ks = 1;
            if (normalize_qk)
            {
                const float qq = warp_reduce_sum(qv * qv);
                const float kk = warp_reduce_sum(kv * kv);
                if (threadIdx.x == 0)
                {
                    sh.norms[0][threadIdx.y] = qq;
                    sh.norms[1][threadIdx.y] = kk;
                }
                __syncthreads();
                float tq = 0, tk = 0;
                for (int y = 0; y < delta_warps; ++y)
                {
                    tq += sh.norms[0][y];
                    tk += sh.norms[1][y];
                }
                qs = query_scale / ::sqrtf(tq + 1e-6f);
                ks = 1.0f / ::sqrtf(tk + 1e-6f);
            }
            if (tid < Dk)
            {
                sh.q[tid] = qv * qs;
                sh.k[tid] = kv * ks;
            }
            __syncthreads();
        }

        /* u = a*trans(S)*k for the column of the thread, from the rows its warp holds: the warps add their
           shares through sums[0]. */
        __device__ __forceinline__ float cuda_delta_project(delta_shared& sh, const float (&S)[delta_rows_per_thread],
            long Dk, float a)
        {
            float part = 0;
#pragma unroll
            for (int r = 0; r < delta_rows_per_thread; ++r)
            {
                const long i = threadIdx.y + delta_warps * r;
                if (i < Dk) part += S[r] * sh.k[i];
            }
            sh.sums[0][threadIdx.y][threadIdx.x] = part;
            __syncthreads();
            float u = 0;
            for (int y = 0; y < delta_warps; ++y) u += sh.sums[0][y][threadIdx.x];
            return a * u;
        }

        __global__ void _cuda_gated_delta_rule(
            float* out, float* state, float* checkpoints, const float* qkv, const float* gates,
            long T, long Hk, long Dk, long Hv, long Dv, long W, float query_scale, bool normalize_qk,
            long chunk, long chunks)
        {
            __shared__ delta_shared sh;
            const size_t bh = blockIdx.x;
            const size_t b = bh / static_cast<size_t>(Hv);
            const long h = static_cast<long>(bh % static_cast<size_t>(Hv));
            const long hk = h / (Hv / Hk);
            const long j = static_cast<long>(blockIdx.y) * 32 + threadIdx.x;
            const bool column = j < Dv;
            const size_t cells = static_cast<size_t>(Dk) * Dv;
            float S[delta_rows_per_thread];
#pragma unroll
            for (int r = 0; r < delta_rows_per_thread; ++r)
            {
                const long i = threadIdx.y + delta_warps * r;
                S[r] = state && column && i < Dk ? state[bh * cells + i * Dv + j] : 0.0f;
            }
            for (long t = 0; t < T; ++t)
            {
                if (checkpoints && t % chunk == 0 && column)
                {
                    float* kept = checkpoints + (bh * chunks + static_cast<size_t>(t / chunk)) * cells;
#pragma unroll
                    for (int r = 0; r < delta_rows_per_thread; ++r)
                    {
                        const long i = threadIdx.y + delta_warps * r;
                        if (i < Dk) kept[i * Dv + j] = S[r];
                    }
                }
                const float* row = qkv + (b * T + t) * W;
                const float* g = gates + (b * T + t) * 2 * Hv;
                __syncthreads();
                cuda_delta_query_key(sh, row, Hk, Dk, hk, query_scale, normalize_qk);
                const float a = ::expf(g[h]);
                const float beta = g[Hv + h];
                const float v = column ? row[2 * Hk * Dk + h * Dv + j] : 0.0f;
                const float delta = beta * (v - cuda_delta_project(sh, S, Dk, a));
                float part = 0;
#pragma unroll
                for (int r = 0; r < delta_rows_per_thread; ++r)
                {
                    const long i = threadIdx.y + delta_warps * r;
                    if (i < Dk)
                    {
                        S[r] = a * S[r] + sh.k[i] * delta;
                        part += S[r] * sh.q[i];
                    }
                }
                sh.sums[1][threadIdx.y][threadIdx.x] = part;
                __syncthreads();
                if (threadIdx.y == 0 && column)
                {
                    float o = 0;
                    for (int y = 0; y < delta_warps; ++y) o += sh.sums[1][y][threadIdx.x];
                    out[(b * T + t) * Hv * Dv + h * Dv + j] = o;
                }
            }
            if (state && column)
            {
#pragma unroll
                for (int r = 0; r < delta_rows_per_thread; ++r)
                {
                    const long i = threadIdx.y + delta_warps * r;
                    if (i < Dk) state[bh * cells + i * Dv + j] = S[r];
                }
            }
        }

        /* The gradient: the same blocks walk the runs of tokens from the last, each run computed again from
           its checkpoint with its states kept in before, then backward.  The gradients of the queries and
           keys of each token, normalized, and those of the gates go to their sums through atomicAdd, the
           blocks of the columns of a head and the value heads of a key head adding to the same values. */
        __global__ void _cuda_gated_delta_rule_gradient(
            float* dqkv, float* dgates, float* dqn, float* dkn, float* before, const float* gradient_input,
            const float* qkv, const float* gates, const float* checkpoints,
            long T, long Hk, long Dk, long Hv, long Dv, long W, float query_scale, bool normalize_qk,
            long chunk, long chunks)
        {
            __shared__ delta_shared sh;
            const size_t bh = blockIdx.x;
            const size_t b = bh / static_cast<size_t>(Hv);
            const long h = static_cast<long>(bh % static_cast<size_t>(Hv));
            const long hk = h / (Hv / Hk);
            const long j = static_cast<long>(blockIdx.y) * 32 + threadIdx.x;
            const bool column = j < Dv;
            const size_t cells = static_cast<size_t>(Dk) * Dv;
            // The states of a run, which is shorter than chunk when the sequence is.
            const long run = chunk < T ? chunk : T;
            float* kept = before + bh * static_cast<size_t>(run) * cells;
            float S[delta_rows_per_thread], dS[delta_rows_per_thread];
#pragma unroll
            for (int r = 0; r < delta_rows_per_thread; ++r) dS[r] = 0;
            for (long c = chunks - 1; c >= 0; --c)
            {
                const long t0 = c * chunk;
                const long t1 = t0 + chunk < T ? t0 + chunk : T;
                const float* start = checkpoints + (bh * chunks + static_cast<size_t>(c)) * cells;
#pragma unroll
                for (int r = 0; r < delta_rows_per_thread; ++r)
                {
                    const long i = threadIdx.y + delta_warps * r;
                    S[r] = column && i < Dk ? start[i * Dv + j] : 0.0f;
                }
                // The run forward, the state before each token kept.
                for (long t = t0; t < t1; ++t)
                {
                    float* at = kept + static_cast<size_t>(t - t0) * cells;
                    if (column)
                    {
#pragma unroll
                        for (int r = 0; r < delta_rows_per_thread; ++r)
                        {
                            const long i = threadIdx.y + delta_warps * r;
                            if (i < Dk) at[i * Dv + j] = S[r];
                        }
                    }
                    const float* row = qkv + (b * T + t) * W;
                    const float* g = gates + (b * T + t) * 2 * Hv;
                    __syncthreads();
                    cuda_delta_query_key(sh, row, Hk, Dk, hk, query_scale, normalize_qk);
                    const float a = ::expf(g[h]);
                    const float beta = g[Hv + h];
                    const float v = column ? row[2 * Hk * Dk + h * Dv + j] : 0.0f;
                    const float delta = beta * (v - cuda_delta_project(sh, S, Dk, a));
#pragma unroll
                    for (int r = 0; r < delta_rows_per_thread; ++r)
                    {
                        const long i = threadIdx.y + delta_warps * r;
                        if (i < Dk) S[r] = a * S[r] + sh.k[i] * delta;
                    }
                }
                // Then backward, S holding the state before the token.
                for (long t = t1 - 1; t >= t0; --t)
                {
                    const float* at = kept + static_cast<size_t>(t - t0) * cells;
#pragma unroll
                    for (int r = 0; r < delta_rows_per_thread; ++r)
                    {
                        const long i = threadIdx.y + delta_warps * r;
                        S[r] = column && i < Dk ? at[i * Dv + j] : 0.0f;
                    }
                    const size_t token = b * T + t;
                    const float* row = qkv + token * W;
                    const float* g = gates + token * 2 * Hv;
                    __syncthreads();
                    cuda_delta_query_key(sh, row, Hk, Dk, hk, query_scale, normalize_qk);
                    const float a = ::expf(g[h]);
                    const float beta = g[Hv + h];
                    const float v = column ? row[2 * Hk * Dk + h * Dv + j] : 0.0f;
                    const float go = column ? gradient_input[token * Hv * Dv + h * Dv + j] : 0.0f;
                    const float u = cuda_delta_project(sh, S, Dk, a);
                    const float delta = beta * (v - u);
                    float* dq = dqn + (token * Hk + hk) * Dk;
                    float* dk = dkn + (token * Hk + hk) * Dk;
                    // The outputs trans(S')*q with S' = a*S + k*trans(delta), and the gradient of delta.
                    float part = 0;
#pragma unroll
                    for (int r = 0; r < delta_rows_per_thread; ++r)
                    {
                        const long i = threadIdx.y + delta_warps * r;
                        if (i < Dk)
                        {
                            const float sum = warp_reduce_sum((a * S[r] + sh.k[i] * delta) * go);
                            if (threadIdx.x == 0) atomicAdd(dq + i, sum);
                            dS[r] += sh.q[i] * go;
                            part += dS[r] * sh.k[i];
                        }
                    }
                    sh.sums[1][threadIdx.y][threadIdx.x] = part;
                    __syncthreads();
                    float ddelta = 0;
                    for (int y = 0; y < delta_warps; ++y) ddelta += sh.sums[1][y][threadIdx.x];
                    const float du = -beta * ddelta;
                    if (threadIdx.y == 0)
                    {
                        if (column) dqkv[token * W + 2 * Hk * Dk + h * Dv + j] = beta * ddelta;
                        const float dbeta = warp_reduce_sum(column ? ddelta * (v - u) : 0.0f);
                        if (threadIdx.x == 0) atomicAdd(dgates + token * 2 * Hv + Hv + h, dbeta);
                    }
                    // u = trans(a*S)*k, then the decay a*S.
                    float dg = 0;
#pragma unroll
                    for (int r = 0; r < delta_rows_per_thread; ++r)
                    {
                        const long i = threadIdx.y + delta_warps * r;
                        if (i < Dk)
                        {
                            const float decayed = a * S[r];
                            const float sum = warp_reduce_sum(dS[r] * delta + decayed * du);
                            if (threadIdx.x == 0) atomicAdd(dk + i, sum);
                            const float d = dS[r] + sh.k[i] * du;
                            dg += d * decayed;
                            dS[r] = a * d;
                        }
                    }
                    dg = warp_reduce_sum(dg);
                    if (threadIdx.x == 0) atomicAdd(dgates + token * 2 * Hv + h, dg);
                }
            }
        }

        /* The gradients of the queries and keys before their normalization and scale: one block per key head of
           a token. */
        __global__ void _cuda_delta_rule_query_key_gradient(float* dqkv, const float* qkv, const float* dqn,
            const float* dkn, long Hk, long Dk, long W, float query_scale, bool normalize_qk)
        {
            __shared__ float sums[4][delta_warps];
            const size_t token = blockIdx.x / static_cast<size_t>(Hk);
            const long hk = static_cast<long>(blockIdx.x % static_cast<size_t>(Hk));
            const int tid = threadIdx.x;
            const float* row = qkv + token * W;
            const float* dq = dqn + (token * Hk + hk) * Dk;
            const float* dk = dkn + (token * Hk + hk) * Dk;
            float* out_q = dqkv + token * W + hk * Dk;
            float* out_k = dqkv + token * W + Hk * Dk + hk * Dk;
            float qv = 0, kv = 0, dqv = 0, dkv = 0;
            if (tid < Dk)
            {
                qv = row[hk * Dk + tid];
                kv = row[Hk * Dk + hk * Dk + tid];
                dqv = dq[tid];
                dkv = dk[tid];
            }
            if (!normalize_qk)
            {
                if (tid < Dk)
                {
                    out_q[tid] = query_scale * dqv;
                    out_k[tid] = dkv;
                }
                return;
            }
            const float qq = warp_reduce_sum(qv * qv), kk = warp_reduce_sum(kv * kv);
            const float qd = warp_reduce_sum(qv * dqv), kd = warp_reduce_sum(kv * dkv);
            const int warp = tid / 32;
            if (tid % 32 == 0)
            {
                sums[0][warp] = qq;
                sums[1][warp] = kk;
                sums[2][warp] = qd;
                sums[3][warp] = kd;
            }
            __syncthreads();
            float tq = 0, tk = 0, tqd = 0, tkd = 0;
            for (int y = 0; y < delta_warps; ++y)
            {
                tq += sums[0][y];
                tk += sums[1][y];
                tqd += sums[2][y];
                tkd += sums[3][y];
            }
            const float qi = 1.0f / ::sqrtf(tq + 1e-6f), ki = 1.0f / ::sqrtf(tk + 1e-6f);
            if (tid < Dk)
            {
                out_q[tid] = qi * (query_scale * dqv - qv * qi * (qi * query_scale * tqd));
                out_k[tid] = ki * (dkv - kv * ki * (ki * tkd));
            }
        }

        namespace
        {
            // The sizes of a gated delta network, checked against the requirements of gated_delta_rule().
            struct delta_sizes
            {
                long B, T, Hk, Dk, Hv, Dv, W;
            };

            delta_sizes check_delta(const tensor& qkv, const tensor& gates, long key_heads, long key_dim,
                long value_heads)
            {
                DLIB_CASSERT(qkv.k() == 1 && qkv.nr() > 0);
                DLIB_CASSERT(key_heads > 0 && key_dim > 0 && value_heads > 0 && value_heads % key_heads == 0);
                DLIB_CASSERT(key_dim <= delta_warps * delta_rows_per_thread,
                    "With CUDA, the key heads of a gated delta network hold at most 256 values");
                delta_sizes s;
                s.B = qkv.num_samples();
                s.T = qkv.nr();
                s.Hk = key_heads;
                s.Dk = key_dim;
                s.Hv = value_heads;
                s.W = qkv.nc();
                const long values = s.W - 2 * key_heads * key_dim;
                DLIB_CASSERT(values > 0 && values % value_heads == 0,
                    "qkv.nc() must hold the queries and keys of the key heads and the values of the value heads");
                s.Dv = values / value_heads;
                DLIB_CASSERT(s.Dv <= 1024,
                    "With CUDA, the value heads of a gated delta network hold at most 1024 values");
                DLIB_CASSERT(gates.num_samples() == s.B && gates.k() == 1 && gates.nr() == s.T
                    && gates.nc() == 2 * value_heads);
                return s;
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
            const dim3 blocks(static_cast<unsigned int>(s.B * s.Hv), static_cast<unsigned int>((s.Dv + 31) / 32));
            const dim3 threads(32, delta_warps);
            _cuda_gated_delta_rule<<<blocks, threads>>>(out.device(), state.size() != 0 ? state.device() : nullptr,
                chunk > 0 ? checkpoints.device() : nullptr, qkv.device(), gates.device(), s.T, s.Hk, s.Dk, s.Hv, s.Dv,
                s.W, query_scale, normalize_qk, chunk, chunks);
            CHECK_CUDA(cudaGetLastError());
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
            DLIB_CASSERT(checkpoints.num_samples() == s.B && checkpoints.k() == s.Hv && checkpoints.nr() == chunks
                && checkpoints.nc() == s.Dk * s.Dv);
            DLIB_CASSERT(gradient_input.num_samples() == s.B && gradient_input.k() == 1 && gradient_input.nr() == s.T
                && gradient_input.nc() == s.Hv * s.Dv);
            DLIB_CASSERT(have_same_dimensions(qkv_grad, qkv) && have_same_dimensions(gates_grad, gates));
            // The states of a run of each head, and the sums of the gradients of the queries and keys normalized.
            resizable_tensor before, dqn, dkn;
            before.set_size(s.B * s.Hv, std::min(chunk, s.T), s.Dk, s.Dv);
            dqn.set_size(s.B * s.T, s.Hk, 1, s.Dk);
            dkn.copy_size(dqn);
            dqn = 0;
            dkn = 0;
            gates_grad = 0;
            const dim3 blocks(static_cast<unsigned int>(s.B * s.Hv), static_cast<unsigned int>((s.Dv + 31) / 32));
            const dim3 threads(32, delta_warps);
            _cuda_gated_delta_rule_gradient<<<blocks, threads>>>(qkv_grad.device(), gates_grad.device(), dqn.device(),
                dkn.device(), before.device(), gradient_input.device(), qkv.device(), gates.device(),
                checkpoints.device(), s.T, s.Hk, s.Dk, s.Hv, s.Dv, s.W, query_scale, normalize_qk, chunk, chunks);
            CHECK_CUDA(cudaGetLastError());
            _cuda_delta_rule_query_key_gradient<<<static_cast<unsigned int>(s.B * s.T * s.Hk),
                delta_warps * 32>>>(qkv_grad.device(), qkv.device(), dqn.device(), dkn.device(), s.Hk, s.Dk, s.W,
                query_scale, normalize_qk);
            CHECK_CUDA(cudaGetLastError());
        }

    // ----------------------------------------------------------------------------------------

        __device__ inline float cuda_delta_softplus(float x)
        {
            return x > 20.0f ? x : ::log1pf(::expf(x));
        }

        __global__ void _cuda_delta_rule_gates(float* gates, const float* raw, const float* decay, const float* bias,
            size_t rows, long H)
        {
            for (auto i : grid_stride_range(0, rows * static_cast<size_t>(H)))
            {
                const size_t r = i / static_cast<size_t>(H);
                const long h = static_cast<long>(i % static_cast<size_t>(H));
                const float a = raw[r * 2 * H + h], b = raw[r * 2 * H + H + h];
                gates[r * 2 * H + h] = -::expf(decay[h]) * cuda_delta_softplus(a + bias[h]);
                gates[r * 2 * H + H + h] = 1.0f / (1.0f + ::expf(-b));
            }
        }

        __global__ void _cuda_delta_rule_gates_rows_gradient(float* raw_grad, const float* gi, const float* raw,
            const float* decay, const float* bias, size_t rows, long H)
        {
            for (auto i : grid_stride_range(0, rows * static_cast<size_t>(H)))
            {
                const size_t r = i / static_cast<size_t>(H);
                const long h = static_cast<long>(i % static_cast<size_t>(H));
                const float z = raw[r * 2 * H + h] + bias[h];
                raw_grad[r * 2 * H + h] = -gi[r * 2 * H + h] * ::expf(decay[h]) / (1.0f + ::expf(-z));
                const float beta = 1.0f / (1.0f + ::expf(-raw[r * 2 * H + H + h]));
                raw_grad[r * 2 * H + H + h] = gi[r * 2 * H + H + h] * beta * (1.0f - beta);
            }
        }

        // The constants of each head: one block per head, the threads sharing the rows.
        __global__ void _cuda_delta_rule_gates_heads_gradient(float* decay_grad, float* bias_grad, const float* gi,
            const float* raw, const float* decay, const float* bias, size_t rows, long H)
        {
            __shared__ double sums[2][256];
            const long h = blockIdx.x;
            const float e = ::expf(decay[h]);
            double da = 0, db = 0;
            for (size_t r = threadIdx.x; r < rows; r += blockDim.x)
            {
                const float d = gi[r * 2 * H + h];
                const float z = raw[r * 2 * H + h] + bias[h];
                da += -static_cast<double>(d) * e * cuda_delta_softplus(z);
                db += -static_cast<double>(d) * e / (1.0f + ::expf(-z));
            }
            sums[0][threadIdx.x] = da;
            sums[1][threadIdx.x] = db;
            __syncthreads();
            for (unsigned int width = blockDim.x / 2; width > 0; width /= 2)
            {
                if (threadIdx.x < width)
                {
                    sums[0][threadIdx.x] += sums[0][threadIdx.x + width];
                    sums[1][threadIdx.x] += sums[1][threadIdx.x + width];
                }
                __syncthreads();
            }
            if (threadIdx.x == 0)
            {
                decay_grad[h] = static_cast<float>(sums[0][0]);
                bias_grad[h] = static_cast<float>(sums[1][0]);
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
            const size_t rows = raw.size() / static_cast<size_t>(raw.nc());
            if (rows == 0) return;
            launch_kernel(_cuda_delta_rule_gates, max_jobs(static_cast<int>(std::min<size_t>(rows * H, 1u << 30))),
                gates.device(), raw.device(), decay.device(), bias.device(), rows, H);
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
            const size_t rows = raw.size() / static_cast<size_t>(raw.nc());
            if (rows == 0)
            {
                decay_grad = 0;
                bias_grad = 0;
                return;
            }
            launch_kernel(_cuda_delta_rule_gates_rows_gradient,
                max_jobs(static_cast<int>(std::min<size_t>(rows * H, 1u << 30))), raw_grad.device(),
                gradient_input.device(), raw.device(), decay.device(), bias.device(), rows, H);
            _cuda_delta_rule_gates_heads_gradient<<<static_cast<unsigned int>(H), 256>>>(decay_grad.device(),
                bias_grad.device(), gradient_input.device(), raw.device(), decay.device(), bias.device(), rows, H);
            CHECK_CUDA(cudaGetLastError());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_hyper_mix(float* out, const float* x, const float* w, size_t rows, long D, long S)
        {
            const float scale = 1.0f / static_cast<float>(S);
            for (auto i : grid_stride_range(0, rows * static_cast<size_t>(D)))
            {
                const size_t r = i / static_cast<size_t>(D);
                const size_t d = i % static_cast<size_t>(D);
                float sum = 0;
                for (long s = 0; s < S; ++s)
                {
                    const size_t at = (r * S + s) * D + d;
                    sum += w[at] * x[at];
                }
                out[i] = sum * scale;
            }
        }

        __global__ void _cuda_hyper_mix_gradient(float* x_grad, float* w_grad, const float* gi, const float* x,
            const float* w, size_t rows, long D, long S)
        {
            const float scale = 1.0f / static_cast<float>(S);
            for (auto i : grid_stride_range(0, rows * static_cast<size_t>(S) * D))
            {
                const size_t r = i / (static_cast<size_t>(S) * D);
                const size_t d = i % static_cast<size_t>(D);
                const float g = gi[r * D + d] * scale;
                x_grad[i] = w[i] * g;
                w_grad[i] = x[i] * g;
            }
        }

        __global__ void _cuda_hyper_inject(float* out, const float* x, const float* y, const float* inject,
            size_t rows, long D, long S)
        {
            for (auto i : grid_stride_range(0, rows * static_cast<size_t>(S) * D))
            {
                const size_t rs = i / static_cast<size_t>(D);
                const size_t r = rs / static_cast<size_t>(S);
                const size_t d = i % static_cast<size_t>(D);
                out[i] = x[i] + inject[rs] * y[r * D + d];
            }
        }

        __global__ void _cuda_hyper_inject_y_gradient(float* y_grad, const float* gi, const float* inject, size_t rows,
            long D, long S)
        {
            for (auto i : grid_stride_range(0, rows * static_cast<size_t>(D)))
            {
                const size_t r = i / static_cast<size_t>(D);
                const size_t d = i % static_cast<size_t>(D);
                float sum = 0;
                for (long s = 0; s < S; ++s) sum += inject[r * S + s] * gi[(r * S + s) * D + d];
                y_grad[i] += sum;
            }
        }

        // One block per stream of a row: the threads read the values of the stream one after the other.
        __global__ void _cuda_hyper_inject_weights_gradient(float* inject_grad, const float* gi, const float* y,
            long D, long S)
        {
            __shared__ float sums[256];
            const size_t rs = blockIdx.x;
            const size_t r = rs / static_cast<size_t>(S);
            const float* g = gi + rs * D;
            const float* yr = y + r * D;
            float part = 0;
            for (long d = threadIdx.x; d < D; d += blockDim.x) part += g[d] * yr[d];
            sums[threadIdx.x] = part;
            __syncthreads();
            for (unsigned int width = blockDim.x / 2; width > 0; width /= 2)
            {
                if (threadIdx.x < width) sums[threadIdx.x] += sums[threadIdx.x + width];
                __syncthreads();
            }
            if (threadIdx.x == 0) inject_grad[rs] = sums[0];
        }

        void hyper_mix(
            tensor& out,
            const tensor& x,
            const tensor& weights,
            long streams
        )
        {
            DLIB_CASSERT(streams > 0 && have_same_dimensions(x, weights));
            DLIB_CASSERT(x.nc() == streams * out.nc() && x.size() == static_cast<size_t>(streams) * out.size());
            const size_t rows = out.size() / static_cast<size_t>(out.nc());
            if (rows == 0) return;
            launch_kernel(_cuda_hyper_mix, max_jobs(static_cast<int>(std::min<size_t>(out.size(), 1u << 30))),
                out.device(), x.device(), weights.device(), rows, out.nc(), streams);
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
            const size_t rows = gradient_input.size() / static_cast<size_t>(gradient_input.nc());
            if (rows == 0) return;
            launch_kernel(_cuda_hyper_mix_gradient, max_jobs(static_cast<int>(std::min<size_t>(x.size(), 1u << 30))),
                x_grad.device(), weights_grad.device(), gradient_input.device(), x.device(), weights.device(), rows,
                gradient_input.nc(), streams);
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
            const size_t rows = y.size() / static_cast<size_t>(D);
            DLIB_CASSERT(inject.size() == static_cast<size_t>(S) * rows);
            if (rows == 0) return;
            launch_kernel(_cuda_hyper_inject, max_jobs(static_cast<int>(std::min<size_t>(x.size(), 1u << 30))),
                out.device(), x.device(), y.device(), inject.device(), rows, D, S);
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
            const size_t rows = y.size() / static_cast<size_t>(D);
            DLIB_CASSERT(inject.size() == static_cast<size_t>(S) * rows);
            if (rows == 0) return;
            launch_kernel(_cuda_hyper_inject_y_gradient,
                max_jobs(static_cast<int>(std::min<size_t>(y.size(), 1u << 30))), y_grad.device(),
                gradient_input.device(), inject.device(), rows, D, S);
            _cuda_hyper_inject_weights_gradient<<<static_cast<unsigned int>(rows * S), 256>>>(inject_grad.device(),
                gradient_input.device(), y.device(), D, S);
            CHECK_CUDA(cudaGetLastError());
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_cross_entropy_compute_max(
            float* max_vals,
            const float* out_data,
            long batch_size,
            long seq_len,
            long vocab_size
        )
        {
            for (auto idx : grid_stride_range(0, batch_size * seq_len))
            {
                const long i = idx / seq_len;
                const long t = idx % seq_len;
                const long base = (i * seq_len + t) * vocab_size;

                float max_val = out_data[base];
                for (long c = 1; c < vocab_size; ++c)
                {
                    max_val = fmaxf(max_val, out_data[base + c]);
                }
                max_vals[idx] = max_val;
            }
        }

        __global__ void _cuda_cross_entropy_sum_loss_and_count(
            float* total_loss,
            unsigned long long* total_valid,
            const float* position_losses,
            const unsigned long long* valid_mask,
            long num_positions
        )
        {
            float local_loss = 0.0f;
            unsigned long long local_count = 0ULL;

            for (auto idx : grid_stride_range(0, num_positions))
            {
                local_loss += position_losses[idx];
                local_count += valid_mask[idx];
            }

            warp_reduce_atomic_add(*total_loss, local_loss);

            unsigned long long warp_count = local_count;
            for (int offset = warpSize / 2; offset > 0; offset /= 2)
            {
                warp_count += __shfl_down_sync(0xffffffff, warp_count, offset);
            }
            if ((threadIdx.x & (warpSize - 1)) == 0)
            {
                atomicAdd(total_valid, warp_count);
            }
        }

        __global__ void _cuda_cross_entropy_normalize_gradient(
            float* grad,
            size_t grad_size,
            float inv_valid_tokens
        )
        {
            for (auto i : grid_stride_range(0, grad_size))
            {
                grad[i] *= inv_valid_tokens;
            }
        }

        __global__ void _cuda_cross_entropy_softmax_loss_token(
            float* grad,
            float* position_losses,
            unsigned long long* valid_mask,
            const float* out_data,
            const float* in_data,
            const unsigned long* truth,
            const float* max_vals,
            long batch_size,
            long seq_len,
            long vocab_size,
            long input_seq_len,
            long ignore_index,
            long pad_index,
            float smooth_target,
            float smooth_other,
            float z_loss_weight
        )
        {
            for (auto idx : grid_stride_range(0, batch_size* seq_len))
            {
                const long i = idx / seq_len;
                const long t = idx % seq_len;
                const long base = (i * seq_len + t) * vocab_size;

                // Query-side padding mask
                if (pad_index >= 0 &&
                    static_cast<long>(in_data[i * input_seq_len + t]) == pad_index)
                {
                    valid_mask[idx] = 0ULL;
                    position_losses[idx] = 0.0f;
                    for (long c = 0; c < vocab_size; ++c) grad[base + c] = 0.0f;
                    continue;
                }

                // One target per position, supplied by the caller. Deriving it from
                // in_data[t + 1] instead is teacher forcing, which is right for causal
                // pretraining and wrong for anything masked: it scores the prompt and the
                // padding along with the answer.
                const unsigned long target_class = truth[i * seq_len + t];

                if (ignore_index >= 0 && static_cast<long>(target_class) == ignore_index)
                {
                    valid_mask[idx] = 0ULL;
                    position_losses[idx] = 0.0f;
                    for (long c = 0; c < vocab_size; ++c) grad[base + c] = 0.0f;
                    continue;
                }

                valid_mask[idx] = 1ULL;

                const float max_val = max_vals[idx];
                float sum_exp = 0.0f;
                for (long c = 0; c < vocab_size; ++c)
                    sum_exp += expf(out_data[base + c] - max_val);

                const float inv_sum_exp = 1.0f / sum_exp;
                const float lse = max_val + logf(sum_exp);
                const float z_grad_scale = (z_loss_weight > 0.0f) ? 2.0f * z_loss_weight * lse : 0.0f;

                float pos_loss = 0.0f;
                for (long c = 0; c < vocab_size; ++c)
                {
                    const float softmax_val = expf(out_data[base + c] - max_val) * inv_sum_exp;
                    const float target_prob = (static_cast<unsigned long>(c) == target_class)
                        ? smooth_target : smooth_other;
                    if (target_prob > 0.0f)
                        pos_loss -= target_prob * logf(fmaxf(softmax_val, 1e-10f));
                    grad[base + c] = softmax_val - target_prob + z_grad_scale * softmax_val;
                }
                if (z_loss_weight > 0.0f)
                    pos_loss += z_loss_weight * lse * lse;

                position_losses[idx] = pos_loss;
            }
        }

        __global__ void _cuda_cross_entropy_softmax_loss_token_multi(
            float* grad,
            float* position_losses,
            unsigned long long* valid_mask,
            const float* out_data,
            const float* in_data,
            const unsigned long* truth,
            const float* max_vals,
            long batch_size,
            long seq_len,
            long vocab_size,
            long input_seq_len,
            const long* ignore_indices,
            long num_ignore,
            long pad_index,
            float smooth_target,
            float smooth_other,
            float z_loss_weight
        )
        {
            for (auto idx : grid_stride_range(0, batch_size* seq_len))
            {
                const long i = idx / seq_len;
                const long t = idx % seq_len;
                const long base = (i * seq_len + t) * vocab_size;

                if (pad_index >= 0 &&
                    static_cast<long>(in_data[i * input_seq_len + t]) == pad_index)
                {
                    valid_mask[idx] = 0ULL;
                    position_losses[idx] = 0.0f;
                    for (long c = 0; c < vocab_size; ++c) grad[base + c] = 0.0f;
                    continue;
                }

                // One target per position, supplied by the caller. Deriving it from
                // in_data[t + 1] instead is teacher forcing, which is right for causal
                // pretraining and wrong for anything masked: it scores the prompt and the
                // padding along with the answer.
                const unsigned long target_class = truth[i * seq_len + t];

                bool ignored = false;
                const long target_long = static_cast<long>(target_class);
                for (long k = 0; k < num_ignore; ++k)
                    if (ignore_indices[k] == target_long) { ignored = true; break; }

                if (ignored)
                {
                    valid_mask[idx] = 0ULL;
                    position_losses[idx] = 0.0f;
                    for (long c = 0; c < vocab_size; ++c) grad[base + c] = 0.0f;
                    continue;
                }

                valid_mask[idx] = 1ULL;

                const float max_val = max_vals[idx];
                float sum_exp = 0.0f;
                for (long c = 0; c < vocab_size; ++c)
                    sum_exp += expf(out_data[base + c] - max_val);

                const float inv_sum_exp = 1.0f / sum_exp;
                const float lse = max_val + logf(sum_exp);
                const float z_grad_scale = (z_loss_weight > 0.0f) ? 2.0f * z_loss_weight * lse : 0.0f;

                float pos_loss = 0.0f;
                for (long c = 0; c < vocab_size; ++c)
                {
                    const float softmax_val = expf(out_data[base + c] - max_val) * inv_sum_exp;
                    const float target_prob = (static_cast<unsigned long>(c) == target_class)
                        ? smooth_target : smooth_other;
                    if (target_prob > 0.0f)
                        pos_loss -= target_prob * logf(fmaxf(softmax_val, 1e-10f));
                    grad[base + c] = softmax_val - target_prob + z_grad_scale * softmax_val;
                }
                if (z_loss_weight > 0.0f)
                    pos_loss += z_loss_weight * lse * lse;

                position_losses[idx] = pos_loss;
            }
        }

        const int softmax_rows_threads = 256;

        /* One block per row: the largest value of the row, then the sum of the exponentials
           after it, each thread taking its share and the block adding the shares in an order
           that never changes. A value that is not a number makes the log-sum-exp of its row
           one that is not a number either. */
        __global__ void _cuda_log_softmax_rows(
            float* lse,
            float* target_log_probs,
            const float* logits,
            const long long* rows,
            const unsigned int* targets,
            long width
        )
        {
            __shared__ float share[softmax_rows_threads];
            const float* x = logits + rows[blockIdx.x] * static_cast<long long>(width);
            const int t = threadIdx.x;
            float m = -CUDART_INF_F;
            for (long c = t; c < width; c += softmax_rows_threads)
                m = fmaxf(m, x[c]);
            share[t] = m;
            __syncthreads();
            for (int half = softmax_rows_threads / 2; half > 0; half /= 2)
            {
                if (t < half)
                    share[t] = fmaxf(share[t], share[t + half]);
                __syncthreads();
            }
            const float top = share[0];
            __syncthreads();
            float sum = 0;
            for (long c = t; c < width; c += softmax_rows_threads)
                sum += expf(x[c] - top);
            share[t] = sum;
            __syncthreads();
            for (int half = softmax_rows_threads / 2; half > 0; half /= 2)
            {
                if (t < half)
                    share[t] += share[t + half];
                __syncthreads();
            }
            if (t == 0)
            {
                const float l = top + logf(share[0]);
                lse[blockIdx.x] = l;
                target_log_probs[blockIdx.x] = x[targets[blockIdx.x]] - l;
            }
        }

        // One block per row, each value of the row written by one thread.
        __global__ void _cuda_add_softmax_rows_gradient(
            float* grad,
            const float* logits,
            const long long* rows,
            const unsigned int* targets,
            const float* lse,
            const float* coefficients,
            long width
        )
        {
            const float f = coefficients[blockIdx.x];
            if (f == 0)
                return;
            const long long base = rows[blockIdx.x] * static_cast<long long>(width);
            const float l = lse[blockIdx.x];
            const long target = static_cast<long>(targets[blockIdx.x]);
            for (long c = threadIdx.x; c < width; c += softmax_rows_threads)
                grad[base + c] += f * (expf(logits[base + c] - l) - (c == target ? 1.0f : 0.0f));
        }

        namespace
        {
            /* The rows as 64-bit indices and the targets as 32-bit integers, written to the
               start of the global buffer, the eight-byte values first so that each array
               starts on its own alignment; returns the buffer, at least extra bytes longer. */
            cuda_data_void_ptr upload_rows (
                const tensor& logits,
                const std::vector<long>& rows,
                const std::vector<unsigned long>& targets,
                size_t extra
            )
            {
                const long width = logits.nc();
                const long count = static_cast<long>(logits.size() / static_cast<size_t>(width));
                const size_t n = rows.size();
                DLIB_CASSERT(targets.size() == n);
                std::vector<long long> host_rows(n);
                std::vector<unsigned int> host_targets(n);
                for (size_t i = 0; i < n; ++i)
                {
                    DLIB_CASSERT(0 <= rows[i] && rows[i] < count && targets[i] < static_cast<unsigned long>(width),
                        "row " << rows[i] << " of " << count << ", target " << targets[i] << " of " << width);
                    host_rows[i] = rows[i];
                    host_targets[i] = static_cast<unsigned int>(targets[i]);
                }
                cuda_data_void_ptr buf = device_global_buffer(n * (sizeof(long long) + sizeof(unsigned int)) + extra);
                memcpy(buf, host_rows.data(), n * sizeof(long long));
                memcpy(buf + n * sizeof(long long), host_targets.data(), n * sizeof(unsigned int));
                return buf;
            }
        }

        void log_softmax_rows (
            std::vector<float>& lse,
            std::vector<float>& target_log_probs,
            const tensor& logits,
            const std::vector<long>& rows,
            const std::vector<unsigned long>& targets
        )
        {
            const size_t n = rows.size();
            DLIB_CASSERT(logits.size() > 0 && targets.size() == n);
            DLIB_CASSERT(n <= static_cast<size_t>(std::numeric_limits<int>::max()));
            lse.assign(n, 0.0f);
            target_log_probs.assign(n, 0.0f);
            if (n == 0)
                return;
            cuda_data_void_ptr buf = upload_rows(logits, rows, targets, 2 * n * sizeof(float));
            const size_t at = n * (sizeof(long long) + sizeof(unsigned int));
            auto d_rows = static_pointer_cast<const long long>(buf, n);
            auto d_targets = static_pointer_cast<const unsigned int>(buf + n * sizeof(long long), n);
            auto d_out = static_pointer_cast<float>(buf + at, 2 * n);
            _cuda_log_softmax_rows<<<static_cast<unsigned int>(n), softmax_rows_threads>>>(
                d_out.data(), d_out.data() + n, logits.device(), d_rows.data(), d_targets.data(), logits.nc());
            CHECK_CUDA(cudaGetLastError());
            std::vector<float> out;
            memcpy(out, d_out);
            std::copy(out.begin(), out.begin() + n, lse.begin());
            std::copy(out.begin() + n, out.end(), target_log_probs.begin());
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
            const size_t n = rows.size();
            DLIB_CASSERT(have_same_dimensions(grad, logits) && !is_same_object(grad, logits) && logits.size() > 0);
            DLIB_CASSERT(targets.size() == n && lse.size() == n && coefficients.size() == n);
            DLIB_CASSERT(n <= static_cast<size_t>(std::numeric_limits<int>::max()));
            if (n == 0)
                return;
            cuda_data_void_ptr buf = upload_rows(logits, rows, targets, 2 * n * sizeof(float));
            const size_t at = n * (sizeof(long long) + sizeof(unsigned int));
            memcpy(buf + at, lse.data(), n * sizeof(float));
            memcpy(buf + at + n * sizeof(float), coefficients.data(), n * sizeof(float));
            auto d_rows = static_pointer_cast<const long long>(buf, n);
            auto d_targets = static_pointer_cast<const unsigned int>(buf + n * sizeof(long long), n);
            auto d_values = static_pointer_cast<const float>(buf + at, 2 * n);
            _cuda_add_softmax_rows_gradient<<<static_cast<unsigned int>(n), softmax_rows_threads>>>(
                grad.device(), logits.device(), d_rows.data(), d_targets.data(), d_values.data(),
                d_values.data() + n, logits.nc());
            CHECK_CUDA(cudaGetLastError());
        }

    // ----------------------------------------------------------------------------------------

        void compute_loss_cross_entropy_per_token::do_work(
            cuda_data_ptr<float> loss_out,
            cuda_data_ptr<const unsigned long> truth,
            const tensor& input_tensor,
            const tensor& output_tensor,
            tensor& grad,
            double& loss,
            long ignore_index,
            double label_smoothing,
            long pad_index,
            double z_loss_weight
        )
        {
            DLIB_CASSERT(output_tensor.k() == 1);
            DLIB_CASSERT(input_tensor.k() == 1);
            DLIB_CASSERT(input_tensor.nc() == 1);

            const long batch_size = output_tensor.num_samples();
            const long seq_len = output_tensor.nr();
            const long vocab_size = output_tensor.nc();
            const long input_seq_len = input_tensor.nr();
            const long num_positions = batch_size * seq_len;

            // A vocabulary of one class has no other class to smooth towards: its target keeps the whole mass.
            const float smooth_target =
                (label_smoothing > 0 && vocab_size > 1) ? 1.0f - static_cast<float>(label_smoothing) : 1.0f;
            const float smooth_other = (label_smoothing > 0 && vocab_size > 1) ?
                static_cast<float>(label_smoothing) / (vocab_size - 1) : 0.0f;
            const float zw = static_cast<float>(z_loss_weight);

            const size_t temp_size = num_positions * sizeof(float) +
                num_positions * sizeof(float) +
                num_positions * sizeof(unsigned long long) +
                sizeof(unsigned long long);

            cuda_data_void_ptr temp_buf = device_global_buffer(temp_size);

            auto max_vals = static_pointer_cast<float>(temp_buf, num_positions);
            auto position_losses = static_pointer_cast<float>(
                temp_buf + num_positions * sizeof(float), num_positions);
            auto valid_mask = static_pointer_cast<unsigned long long>(
                temp_buf + 2 * num_positions * sizeof(float), num_positions);
            auto total_valid = static_pointer_cast<unsigned long long>(
                temp_buf + 2 * num_positions * sizeof(float) + num_positions * sizeof(unsigned long long), 1);

            CHECK_CUDA(cudaMemsetAsync(loss_out.data(), 0, sizeof(float)));
            CHECK_CUDA(cudaMemsetAsync(total_valid.data(), 0, sizeof(unsigned long long)));

            launch_kernel(_cuda_cross_entropy_compute_max, max_jobs(num_positions),
                max_vals.data(), output_tensor.device(),
                batch_size, seq_len, vocab_size);

            launch_kernel(_cuda_cross_entropy_softmax_loss_token, max_jobs(num_positions),
                grad.device(), position_losses.data(), valid_mask.data(),
                output_tensor.device(), input_tensor.device(), truth.data(), max_vals.data(),
                batch_size, seq_len, vocab_size, input_seq_len,
                ignore_index, pad_index, smooth_target, smooth_other, zw);

            launch_kernel(_cuda_cross_entropy_sum_loss_and_count, max_jobs(num_positions),
                loss_out.data(), total_valid.data(), position_losses.data(), valid_mask.data(),
                num_positions);

            unsigned long long h_total_valid = 0ULL;
            CHECK_CUDA(cudaMemcpy(&h_total_valid, total_valid.data(), sizeof(unsigned long long), cudaMemcpyDeviceToHost));

            if (h_total_valid > 0)
            {
                const float inv_valid = 1.0f / static_cast<float>(h_total_valid);
                float h_loss = 0.0f;
                CHECK_CUDA(cudaMemcpy(&h_loss, loss_out.data(), sizeof(float), cudaMemcpyDeviceToHost));
                loss = static_cast<double>(h_loss * inv_valid);
                launch_kernel(_cuda_cross_entropy_normalize_gradient, max_jobs(grad.size()),
                    grad.device(), grad.size(), inv_valid);
            }
            else
            {
                loss = 0.0;
            }
        }

        void compute_loss_cross_entropy_per_token_multi::do_work(
            cuda_data_ptr<float> loss_out,
            cuda_data_ptr<const unsigned long> truth,
            const tensor& input_tensor,
            const tensor& output_tensor,
            tensor& grad,
            double& loss,
            const std::vector<long>& ignore_indices,
            double label_smoothing,
            long pad_index,
            double z_loss_weight
        )
        {
            DLIB_CASSERT(output_tensor.k() == 1);
            DLIB_CASSERT(input_tensor.k() == 1);
            DLIB_CASSERT(input_tensor.nc() == 1);

            const long batch_size = output_tensor.num_samples();
            const long seq_len = output_tensor.nr();
            const long vocab_size = output_tensor.nc();
            const long input_seq_len = input_tensor.nr();
            const long num_positions = batch_size * seq_len;
            const long num_ignore = static_cast<long>(ignore_indices.size());

            // A vocabulary of one class has no other class to smooth towards: its target keeps the whole mass.
            const float smooth_target =
                (label_smoothing > 0 && vocab_size > 1) ? 1.0f - static_cast<float>(label_smoothing) : 1.0f;
            const float smooth_other = (label_smoothing > 0 && vocab_size > 1) ?
                static_cast<float>(label_smoothing) / (vocab_size - 1) : 0.0f;
            const float zw = static_cast<float>(z_loss_weight);

            const size_t ignore_bytes = num_ignore * sizeof(long);
            const size_t temp_size = num_positions * sizeof(float) +
                num_positions * sizeof(float) +
                num_positions * sizeof(unsigned long long) +
                sizeof(unsigned long long) +
                ignore_bytes;

            cuda_data_void_ptr temp_buf = device_global_buffer(temp_size);

            auto max_vals = static_pointer_cast<float>(temp_buf, num_positions);
            auto position_losses = static_pointer_cast<float>(
                temp_buf + num_positions * sizeof(float), num_positions);
            auto valid_mask = static_pointer_cast<unsigned long long>(
                temp_buf + 2 * num_positions * sizeof(float), num_positions);
            auto total_valid = static_pointer_cast<unsigned long long>(
                temp_buf + 2 * num_positions * sizeof(float) + num_positions * sizeof(unsigned long long), 1);
            auto ignore_dev = static_pointer_cast<long>(
                temp_buf + 2 * num_positions * sizeof(float)
                + num_positions * sizeof(unsigned long long)
                + sizeof(unsigned long long),
                num_ignore);

            CHECK_CUDA(cudaMemsetAsync(loss_out.data(), 0, sizeof(float)));
            CHECK_CUDA(cudaMemsetAsync(total_valid.data(), 0, sizeof(unsigned long long)));

            if (num_ignore > 0)
            {
                CHECK_CUDA(cudaMemcpyAsync(ignore_dev.data(), ignore_indices.data(),
                    ignore_bytes, cudaMemcpyHostToDevice));
            }

            launch_kernel(_cuda_cross_entropy_compute_max, max_jobs(num_positions),
                max_vals.data(), output_tensor.device(),
                batch_size, seq_len, vocab_size);

            launch_kernel(_cuda_cross_entropy_softmax_loss_token_multi, max_jobs(num_positions),
                grad.device(), position_losses.data(), valid_mask.data(),
                output_tensor.device(), input_tensor.device(), truth.data(), max_vals.data(),
                batch_size, seq_len, vocab_size, input_seq_len,
                ignore_dev.data(), num_ignore, pad_index, smooth_target, smooth_other, zw);

            launch_kernel(_cuda_cross_entropy_sum_loss_and_count, max_jobs(num_positions),
                loss_out.data(), total_valid.data(), position_losses.data(), valid_mask.data(),
                num_positions);

            unsigned long long h_total_valid = 0ULL;
            CHECK_CUDA(cudaMemcpy(&h_total_valid, total_valid.data(), sizeof(unsigned long long), cudaMemcpyDeviceToHost));

            if (h_total_valid > 0)
            {
                const float inv_valid = 1.0f / static_cast<float>(h_total_valid);
                float h_loss = 0.0f;
                CHECK_CUDA(cudaMemcpy(&h_loss, loss_out.data(), sizeof(float), cudaMemcpyDeviceToHost));
                loss = static_cast<double>(h_loss * inv_valid);
                launch_kernel(_cuda_cross_entropy_normalize_gradient, max_jobs(grad.size()),
                    grad.device(), grad.size(), inv_valid);
            }
            else
            {
                loss = 0.0;
            }
        }

    // ----------------------------------------------------------------------------------------

        // The stablemax normalizer; see cpu::stablemax_value() for its definition.
        __device__ inline double cuda_stablemax_value (double x) { return x >= 0 ? x + 1 : 1 / (1 - x); }
        __device__ inline double cuda_stablemax_slope (double x) { return x >= 0 ? 1 : 1 / ((1 - x) * (1 - x)); }

        /*
            The cross-entropy of one position over the first vocab_size channels of row,
            against the distribution that puts q_target on target_class and q_other
            elsewhere, its gradient written to grad_row unscaled. Double precision, as the
            host computes it.
        */
        __device__ double cuda_token_cross_entropy (
            const float* row,
            float* grad_row,
            long vocab_size,
            unsigned long target_class,
            bool stablemax,
            double q_target,
            double q_other
        )
        {
            double loss = 0;
            if (stablemax)
            {
                double sum = 0;
                for (long c = 0; c < vocab_size; ++c)
                    sum += cuda_stablemax_value(row[c]);
                const double inv_sum = 1 / sum;
                loss = ::log(sum);
                for (long c = 0; c < vocab_size; ++c)
                {
                    const double x = row[c];
                    const double sx = cuda_stablemax_value(x);
                    const double q = static_cast<unsigned long>(c) == target_class ? q_target : q_other;
                    if (q > 0)
                        loss -= q * ::log(sx);
                    grad_row[c] = static_cast<float>(cuda_stablemax_slope(x) * (inv_sum - q / sx));
                }
            }
            else
            {
                double max_val = row[0];
                for (long c = 1; c < vocab_size; ++c)
                    max_val = ::fmax(max_val, (double)row[c]);
                double sum = 0;
                for (long c = 0; c < vocab_size; ++c)
                    sum += ::exp(row[c] - max_val);
                const double log_sum = max_val + ::log(sum);
                for (long c = 0; c < vocab_size; ++c)
                {
                    const double q = static_cast<unsigned long>(c) == target_class ? q_target : q_other;
                    if (q > 0)
                        loss -= q * (row[c] - log_sum);
                    grad_row[c] = static_cast<float>(::exp(row[c] - log_sum) - q);
                }
            }
            return loss;
        }

        __global__ void _cuda_stablemax_cross_entropy_token(
            float* grad,
            float* position_losses,
            unsigned long long* valid_mask,
            const float* out_data,
            const float* in_data,
            const unsigned long* truth,
            long batch_size,
            long seq_len,
            long vocab_size,
            long input_seq_len,
            const long* ignore_indices,
            long num_ignore,
            long pad_index,
            double smooth_target,
            double smooth_other
        )
        {
            for (auto idx : grid_stride_range(0, batch_size * seq_len))
            {
                const long i = idx / seq_len;
                const long t = idx % seq_len;
                const long base = idx * vocab_size;
                const unsigned long target_class = truth[idx];

                bool skipped = pad_index >= 0 &&
                    static_cast<long>(in_data[i * input_seq_len + t]) == pad_index;
                for (long k = 0; k < num_ignore && !skipped; ++k)
                    skipped = ignore_indices[k] == static_cast<long>(target_class);
                if (skipped)
                {
                    valid_mask[idx] = 0ULL;
                    position_losses[idx] = 0.0f;
                    for (long c = 0; c < vocab_size; ++c) grad[base + c] = 0.0f;
                    continue;
                }

                valid_mask[idx] = 1ULL;
                position_losses[idx] = static_cast<float>(cuda_token_cross_entropy(
                    out_data + base, grad + base, vocab_size, target_class, true,
                    smooth_target, smooth_other));
            }
        }

        void compute_loss_stablemax_cross_entropy_per_token::do_work(
            cuda_data_void_ptr& buf,
            const std::vector<unsigned long>& host_truth,
            const tensor& input_tensor,
            const tensor& output_tensor,
            tensor& grad,
            double& loss,
            const std::vector<long>& ignore_indices,
            double label_smoothing,
            long pad_index
        )
        {
            DLIB_CASSERT(output_tensor.k() == 1);
            DLIB_CASSERT(input_tensor.k() == 1);
            DLIB_CASSERT(input_tensor.nc() == 1);

            const long batch_size = output_tensor.num_samples();
            const long seq_len = output_tensor.nr();
            const long vocab_size = output_tensor.nc();
            const long input_seq_len = input_tensor.nr();
            const size_t num_positions = static_cast<size_t>(batch_size) * seq_len;
            const long num_ignore = static_cast<long>(ignore_indices.size());

            /* A target beyond the vocabulary would match no channel on the device and be
               scored as nothing in particular, so it is refused here, as the host refuses
               it. */
            for (const unsigned long target : host_truth)
                DLIB_CASSERT(target < static_cast<unsigned long>(vocab_size) ||
                    std::find(ignore_indices.begin(), ignore_indices.end(), static_cast<long>(target)) != ignore_indices.end(),
                    "Target class " << target << " >= vocab_size " << vocab_size);

            // A vocabulary of one class has no other class to smooth towards: its target keeps the whole mass.
            const double smooth_target = label_smoothing > 0 && vocab_size > 1 ? 1.0 - label_smoothing : 1.0;
            const double smooth_other =
                label_smoothing > 0 && vocab_size > 1 ? label_smoothing / (vocab_size - 1) : 0.0;

            // The eight-byte areas first, so that every one of them starts on an eight-byte
            // boundary, and the four-byte areas after them.
            const size_t truth_off  = 0;
            const size_t mask_off   = truth_off + num_positions * sizeof(unsigned long);
            const size_t ignore_off = mask_off + num_positions * sizeof(unsigned long long);
            const size_t count_off  = ignore_off + num_ignore * sizeof(long);
            const size_t losses_off = count_off + sizeof(unsigned long long);
            const size_t total_off  = losses_off + num_positions * sizeof(float);
            buf = device_global_buffer(total_off + sizeof(float));

            memcpy(buf + truth_off, host_truth.data(), num_positions * sizeof(unsigned long));
            if (num_ignore > 0)
                memcpy(buf + ignore_off, ignore_indices.data(), num_ignore * sizeof(long));

            auto truth = static_pointer_cast<const unsigned long>(buf + truth_off, num_positions);
            auto valid_mask = static_pointer_cast<unsigned long long>(buf + mask_off, num_positions);
            auto ignore_dev = static_pointer_cast<long>(buf + ignore_off, num_ignore);
            auto total_valid = static_pointer_cast<unsigned long long>(buf + count_off, 1);
            auto position_losses = static_pointer_cast<float>(buf + losses_off, num_positions);
            auto total_loss = static_pointer_cast<float>(buf + total_off, 1);

            CHECK_CUDA(cudaMemsetAsync(total_loss.data(), 0, sizeof(float)));
            CHECK_CUDA(cudaMemsetAsync(total_valid.data(), 0, sizeof(unsigned long long)));

            launch_kernel(_cuda_stablemax_cross_entropy_token, max_jobs(num_positions),
                grad.device(), position_losses.data(), valid_mask.data(),
                output_tensor.device(), input_tensor.device(), truth.data(),
                batch_size, seq_len, vocab_size, input_seq_len,
                ignore_dev.data(), num_ignore, pad_index, smooth_target, smooth_other);

            launch_kernel(_cuda_cross_entropy_sum_loss_and_count, max_jobs(num_positions),
                total_loss.data(), total_valid.data(), position_losses.data(), valid_mask.data(),
                static_cast<long>(num_positions));

            unsigned long long h_total_valid = 0ULL;
            CHECK_CUDA(cudaMemcpy(&h_total_valid, total_valid.data(), sizeof(unsigned long long), cudaMemcpyDeviceToHost));

            if (h_total_valid > 0)
            {
                const float inv_valid = 1.0f / static_cast<float>(h_total_valid);
                float h_loss = 0.0f;
                CHECK_CUDA(cudaMemcpy(&h_loss, total_loss.data(), sizeof(float), cudaMemcpyDeviceToHost));
                loss = static_cast<double>(h_loss) * inv_valid;
                launch_kernel(_cuda_cross_entropy_normalize_gradient, max_jobs(grad.size()),
                    grad.device(), grad.size(), inv_valid);
            }
            else
            {
                loss = 0.0;
            }
        }

    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_halting_token_pass(
            float* grad,
            float* position_losses,
            unsigned char* position_scored,
            unsigned char* position_right,
            const float* out_data,
            const unsigned long* truth,
            long batch_size,
            long seq_len,
            long channels,
            long halting_position,
            long ignore_index,
            int stablemax
        )
        {
            const long vocab_size = channels - 1;
            for (auto idx : grid_stride_range(0, batch_size * seq_len))
            {
                const long t = idx % seq_len;
                const long base = idx * channels;
                const unsigned long target_class = truth[idx];

                for (long c = 0; c < channels; ++c) grad[base + c] = 0.0f;
                position_losses[idx] = 0.0f;
                position_scored[idx] = 0;
                position_right[idx] = 0;
                if (t == halting_position ||
                    (ignore_index >= 0 && static_cast<long>(target_class) == ignore_index))
                    continue;

                position_scored[idx] = 1;
                long best = 0;
                for (long c = 1; c < vocab_size; ++c)
                    if (out_data[base + c] > out_data[base + best]) best = c;
                position_right[idx] = static_cast<unsigned long>(best) == target_class ? 1 : 0;

                position_losses[idx] = static_cast<float>(cuda_token_cross_entropy(
                    out_data + base, grad + base, vocab_size, target_class, stablemax != 0, 1.0, 0.0));
            }
        }

        __global__ void _cuda_halting_sample_pass(
            float* grad,
            float* sample_results,
            float* token_scale,
            const float* position_losses,
            const unsigned char* position_scored,
            const unsigned char* position_right,
            const float* out_data,
            long batch_size,
            long seq_len,
            long channels,
            long halting_position,
            double halting_weight
        )
        {
            for (auto i : grid_stride_range(0, batch_size))
            {
                long scored = 0, right = 0;
                double loss = 0;
                for (long t = 0; t < seq_len; ++t)
                {
                    const size_t idx = i * seq_len + t;
                    scored += position_scored[idx];
                    right += position_right[idx];
                    loss += position_losses[idx];
                }
                const long denom = scored > 0 ? scored : 1;
                const bool is_exact = right == scored;

                const size_t hidx = (i * seq_len + halting_position) * channels + (channels - 1);
                const double h = out_data[hidx];
                const double y = is_exact ? 1.0 : 0.0;
                grad[hidx] = static_cast<float>(halting_weight * (1 / (1 + ::exp(-h)) - y) / batch_size);
                token_scale[i] = static_cast<float>(1.0 / (static_cast<double>(denom) * batch_size));

                sample_results[5 * i + 0] = static_cast<float>(loss / denom);
                sample_results[5 * i + 1] = static_cast<float>(::fmax(h, 0.0) - h * y + ::log1p(::exp(-::fabs(h))));
                sample_results[5 * i + 2] = is_exact ? 1.0f : 0.0f;
                sample_results[5 * i + 3] = static_cast<float>(h);
                sample_results[5 * i + 4] = scored > 0 ? static_cast<float>(right) / scored : 1.0f;
            }
        }

        __global__ void _cuda_halting_scale_tokens(
            float* grad,
            const float* token_scale,
            long batch_size,
            long seq_len,
            long channels
        )
        {
            for (auto idx : grid_stride_range(0, batch_size * seq_len * channels))
            {
                // The halting channel carries its own scale, set by the sample pass.
                if (static_cast<long>(idx % channels) == channels - 1)
                    continue;
                grad[idx] *= token_scale[idx / (seq_len * channels)];
            }
        }

        void compute_loss_halting_cross_entropy_per_token::do_work(
            cuda_data_void_ptr& buf,
            const std::vector<unsigned long>& host_truth,
            const tensor& output_tensor,
            tensor& grad,
            long ignore_index,
            bool stablemax,
            long halting_position,
            double halting_weight,
            double& token_loss,
            double& halting_loss,
            std::vector<float>& halting_logits,
            std::vector<unsigned char>& exact,
            std::vector<float>& token_accuracy
        )
        {
            DLIB_CASSERT(output_tensor.k() == 1 && output_tensor.nc() >= 2);
            DLIB_CASSERT(0 <= halting_position && halting_position < output_tensor.nr());

            const long batch_size = output_tensor.num_samples();
            const long seq_len = output_tensor.nr();
            const long channels = output_tensor.nc();
            const size_t num_positions = static_cast<size_t>(batch_size) * seq_len;

            for (size_t idx = 0; idx < host_truth.size(); ++idx)
            {
                const long t = static_cast<long>(idx % seq_len);
                const unsigned long target = host_truth[idx];
                DLIB_CASSERT(t == halting_position || target < static_cast<unsigned long>(channels - 1) ||
                    (ignore_index >= 0 && static_cast<long>(target) == ignore_index),
                    "Target class " << target << " >= vocab_size " << channels - 1);
            }

            // Eight-byte targets first, then the four-byte areas, then the bytes.
            const size_t truth_off   = 0;
            const size_t losses_off  = truth_off + num_positions * sizeof(unsigned long);
            const size_t results_off = losses_off + num_positions * sizeof(float);
            const size_t scale_off   = results_off + 5 * batch_size * sizeof(float);
            const size_t scored_off  = scale_off + batch_size * sizeof(float);
            const size_t right_off   = scored_off + num_positions;
            buf = device_global_buffer(right_off + num_positions);

            memcpy(buf + truth_off, host_truth.data(), num_positions * sizeof(unsigned long));
            auto truth = static_pointer_cast<const unsigned long>(buf + truth_off, num_positions);
            auto position_losses = static_pointer_cast<float>(buf + losses_off, num_positions);
            auto sample_results = static_pointer_cast<float>(buf + results_off, 5 * batch_size);
            auto token_scale = static_pointer_cast<float>(buf + scale_off, batch_size);
            auto position_scored = static_pointer_cast<unsigned char>(buf + scored_off, num_positions);
            auto position_right = static_pointer_cast<unsigned char>(buf + right_off, num_positions);

            launch_kernel(_cuda_halting_token_pass, max_jobs(num_positions),
                grad.device(), position_losses.data(), position_scored.data(), position_right.data(),
                output_tensor.device(), truth.data(), batch_size, seq_len, channels,
                halting_position, ignore_index, stablemax ? 1 : 0);

            launch_kernel(_cuda_halting_sample_pass, max_jobs(batch_size),
                grad.device(), sample_results.data(), token_scale.data(),
                position_losses.data(), position_scored.data(), position_right.data(),
                output_tensor.device(), batch_size, seq_len, channels, halting_position,
                halting_weight);

            launch_kernel(_cuda_halting_scale_tokens, max_jobs(grad.size()),
                grad.device(), token_scale.data(), batch_size, seq_len, channels);

            std::vector<float> results(5 * batch_size);
            memcpy(results, sample_results);

            halting_logits.assign(batch_size, 0.0f);
            exact.assign(batch_size, 0);
            token_accuracy.assign(batch_size, 0.0f);
            token_loss = 0;
            halting_loss = 0;
            for (long i = 0; i < batch_size; ++i)
            {
                token_loss += results[5 * i + 0];
                halting_loss += results[5 * i + 1];
                exact[i] = results[5 * i + 2] > 0.5f ? 1 : 0;
                halting_logits[i] = results[5 * i + 3];
                token_accuracy[i] = results[5 * i + 4];
            }
            token_loss /= batch_size;
            halting_loss /= batch_size;
        }

    // ----------------------------------------------------------------------------------------

        __device__ float cuda_log1pexp(float x)
        {
            if (x <= -18)
                return std::exp(x);
            else if (-18 < x && x <= 9)
                return std::log1pf(std::exp(x));
            else if (9 < x && x <= 16)
                return x + expf(-x);
            else
                return x;
        }

        __global__ void _cuda_compute_loss_binary_log_per_pixel(float* loss_out, float* g, const float* truth, const float* out_data, size_t n, const float scale)
        {
            float loss = 0;
            for(auto i : grid_stride_range(0, n))
            {
                const float y = truth[i];

                if (y > 0.f)
                {
                    const float temp = cuda_log1pexp(-out_data[i]);
                    loss += y*temp;
                    g[i] = y*scale*(g[i]-1);
                }
                else if (y < 0.f)
                {
                    const float temp = -(-out_data[i]-cuda_log1pexp(-out_data[i]));
                    loss += -y*temp;
                    g[i] = -y*scale*g[i];
                }
                else
                {
                    g[i] = 0.f;
                }
            }

            warp_reduce_atomic_add(*loss_out, loss);
        }

    // ----------------------------------------------------------------------------------------

        __device__ float cuda_safe_log(float x, float epsilon = 1e-10)
        {
            // Prevent trying to calculate the logarithm of a very small number (let alone zero)
            if (x >= epsilon)
                return ::log(x);
            else
                return ::log(epsilon);
        }

        __global__ void _cuda_compute_loss_multiclass_log_per_pixel(float* loss_out, float* g, const uint16_t* truth, size_t n, size_t plane_size, size_t sample_size, size_t nk, uint16_t label_to_ignore, const float scale)
        {
            float loss = 0;
            for(auto i : grid_stride_range(0, n))
            {
                const size_t k = (i/plane_size)%nk;
                const size_t idx = (i%plane_size) + plane_size*(i/sample_size);

                const size_t y = truth[idx];

                if (k == y)
                {
                    loss -= cuda_safe_log(g[i]);
                    g[i] = scale*(g[i] - 1);
                }
                else if (y == label_to_ignore)
                {
                    g[i] = 0.f;
                }
                else
                {
                    g[i] = scale*g[i];
                }
            }

            warp_reduce_atomic_add(*loss_out, loss);
        }

        __global__ void _cuda_compute_loss_multiclass_log_per_pixel_weighted(float* loss_out, float* g, const uint16_t* truth, size_t n, size_t plane_size, size_t sample_size, size_t nk, const float* weights, const float scale)
        {
            float loss = 0;
            for(auto i : grid_stride_range(0, n))
            {
                const size_t k = (i/plane_size)%nk;
                const size_t idx = (i%plane_size) + plane_size*(i/sample_size);

                const size_t y = truth[idx];
                const float weight = weights[idx];

                if (k == y)
                {
                    loss -= weight*cuda_safe_log(g[i]);
                    g[i] = weight*scale*(g[i] - 1);
                }
                else
                {
                    g[i] = weight*scale*g[i];
                }
            }

            warp_reduce_atomic_add(*loss_out, loss);
        }
    // ----------------------------------------------------------------------------------------

        __global__ void _cuda_compute_loss_mean_squared_per_channel_and_pixel(float* loss_out, float* g, const float* truth, const float* out_data, size_t n, const float scale)
        {
            float loss = 0;
            for (auto i : grid_stride_range(0, n))
            {
                const float y = truth[i];
                const float temp = y - out_data[i];
                loss += temp * temp;
                g[i] = -temp * scale;
            }
            warp_reduce_atomic_add(*loss_out, loss);
        }

    // ----------------------------------------------------------------------------------------

        void compute_loss_binary_log_per_pixel::
        do_work(
            cuda_data_ptr<float> loss_work_buffer,
            cuda_data_ptr<const float> truth_buffer,
            const tensor& subnetwork_output,
            tensor& gradient,
            double& loss
        )
        {
            CHECK_CUDA(cudaMemset(loss_work_buffer, 0, sizeof(float)));
            sigmoid(gradient, subnetwork_output);

            // The loss we output is the average loss over the mini-batch, and also over each element of the matrix output.
            const double scale = 1.0 / (subnetwork_output.num_samples() * subnetwork_output.nr() * subnetwork_output.nc());

            launch_kernel(_cuda_compute_loss_binary_log_per_pixel, max_jobs(gradient.size()),
                loss_work_buffer.data(), gradient.device(), truth_buffer.data(), subnetwork_output.device(), gradient.size(), scale);

            float floss;
            dlib::cuda::memcpy(&floss, loss_work_buffer);
            loss = scale*floss;
        }

        void compute_loss_multiclass_log_per_pixel::
        do_work(
            cuda_data_ptr<float> loss_work_buffer,
            cuda_data_ptr<const uint16_t> truth_buffer,
            const tensor& subnetwork_output,
            tensor& gradient,
            double& loss
        )
        {
            CHECK_CUDA(cudaMemset(loss_work_buffer, 0, sizeof(float)));
            softmax(gradient, subnetwork_output);
            static const uint16_t label_to_ignore = std::numeric_limits<uint16_t>::max();

            // The loss we output is the average loss over the mini-batch, and also over each element of the matrix output.
            const double scale = 1.0 / (subnetwork_output.num_samples() * subnetwork_output.nr() * subnetwork_output.nc());

            launch_kernel(_cuda_compute_loss_multiclass_log_per_pixel, max_jobs(gradient.size()),
                loss_work_buffer.data(), gradient.device(), truth_buffer.data(), gradient.size(), gradient.nr()*gradient.nc(), gradient.nr()*gradient.nc()*gradient.k(), gradient.k(), label_to_ignore, scale);

            float floss;
            dlib::cuda::memcpy(&floss, loss_work_buffer);
            loss = scale*floss;
        }

        void compute_loss_multiclass_log_per_pixel_weighted::
        do_work(
            cuda_data_ptr<float> loss_work_buffer,
            cuda_data_ptr<const uint16_t> truth_buffer,
            cuda_data_ptr<const float> weights_buffer,
            const tensor& subnetwork_output,
            tensor& gradient,
            double& loss
        )
        {
            CHECK_CUDA(cudaMemset(loss_work_buffer, 0, sizeof(float)));
            softmax(gradient, subnetwork_output);

            // The loss we output is the average loss over the mini-batch, and also over each element of the matrix output.
            const double scale = 1.0 / (subnetwork_output.num_samples() * subnetwork_output.nr() * subnetwork_output.nc());

            launch_kernel(_cuda_compute_loss_multiclass_log_per_pixel_weighted, max_jobs(gradient.size()),
                loss_work_buffer.data(), gradient.device(), truth_buffer.data(), gradient.size(), gradient.nr()*gradient.nc(), gradient.nr()*gradient.nc()*gradient.k(), gradient.k(), weights_buffer.data(), scale);

            float floss;
            dlib::cuda::memcpy(&floss, loss_work_buffer);
            loss = scale*floss;
        }

        void compute_loss_mean_squared_per_channel_and_pixel::
        do_work(
            cuda_data_ptr<float> loss_work_buffer,
            cuda_data_ptr<const float> truth_buffer,
            const tensor& subnetwork_output,
            tensor& gradient,
            double& loss
        )
        {
            CHECK_CUDA(cudaMemset(loss_work_buffer, 0, sizeof(float)));

            // The loss we output is the average loss over the mini-batch, and also over each element of the matrix output.
            const double scale = 1.0 / (subnetwork_output.num_samples() * subnetwork_output.k() * subnetwork_output.nr() * subnetwork_output.nc());

            launch_kernel(_cuda_compute_loss_mean_squared_per_channel_and_pixel , max_jobs(gradient.size()),
                loss_work_buffer.data(), gradient.device(), truth_buffer.data(), subnetwork_output.device(), gradient.size(), scale);

            float floss;
            dlib::cuda::memcpy(&floss, loss_work_buffer);
            loss = scale*floss;
        }

    // ----------------------------------------------------------------------------------------

    }
}