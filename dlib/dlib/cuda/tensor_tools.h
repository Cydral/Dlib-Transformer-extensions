// Copyright (C) 2015  Davis E. King (davis@dlib.net)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_TeNSOR_TOOLS_H_
#define DLIB_TeNSOR_TOOLS_H_

#include "tensor.h"
#include "cudnn_dlibapi.h"
#include "cublas_dlibapi.h"
#include "cusolver_dlibapi.h"
#include "curand_dlibapi.h"
#include "cpu_dlib.h"
#include "cuda_dlib.h"
#include "cpu_gguf.h"
#include "avx2_dlib.h"
#include "cuda_gguf.h"
#include "gguf_blocks.h"
#include "kv_pages.h"
#include "npu_dlib.h"
#include "../rand.h"
#include <initializer_list>
#include <memory>
#include <string>
#include "../geometry/rectangle.h"
#include "../test_for_odr_violations.h"

namespace dlib
{
    bool dnn_prefer_fastest_algorithms();
    void set_dnn_prefer_fastest_algorithms();
    void set_dnn_prefer_smallest_algorithms();
}

namespace dlib { namespace tt
{

// ----------------------------------------------------------------------------------------

    void inverse_norms (
        resizable_tensor& invnorms,
        const tensor& data,
        const double eps
    );
    /*!
        ensures
            - #invnorms == reciprocal(sqrt(sum_cols(squared(mat(data))) + eps))
    !*/

    void inverse_sqrt(
        tensor& dest,
        const tensor& src,
        const double eps
    );
    /*!
        requires
            - dest.size() == src.size()
            - src holds non-negative values
        ensures
            - #dest == reciprocal(sqrt(mat(src) + eps))
            - This is the closing step of a normalization whose squared magnitudes were
              accumulated beforehand, where inverse_norms computes them from the vectors
              themselves. eps keeps the result finite on a zero entry.
    !*/

    void divide_by_sqrt(
        tensor& dest,
        const tensor& num,
        const tensor& sqnorm,
        const double eps
    );
    /*!
        requires
            - dest.size() == num.size()
            - dest.size() == sqnorm.size()
        ensures
            - #dest == pointwise_divide(mat(num), sqrt(lowerbound(mat(sqnorm), eps)))
            - Closes a normalization whose squared magnitudes were accumulated
              beforehand, where inverse_norms computes them from the vectors themselves.
            - The division is performed as such, not as a multiplication by a reciprocal:
              num / sqrt(sqnorm) is exactly one wherever sqnorm is the square of num,
              which a reciprocal followed by a product does not guarantee.
            - eps is a lower bound on sqnorm rather than a term added to it, so a value
              already equal to the square of its numerator passes through unchanged.
    !*/

    void dot_prods (
        resizable_tensor& out,
        const tensor& lhs,
        const tensor& rhs
    );
    /*!
        requires
            - have_same_dimensions(lhs,rhs) == true
        ensures
            - #out.num_samples() == lhs.num_samples()
            - #out.k() == #out.nr() == #out.nc() == 1
            - #out == sum_cols(pointwise_multiply(mat(lhs), mat(rhs))); 
    !*/

    void dot_prods (
        bool add_to,
        tensor& out,
        const tensor& lhs,
        const tensor& rhs
    );
    /*!
        requires
            - have_same_dimensions(lhs,rhs) == true
            - out.size() == lhs.num_samples()
            - out.k() == out.nr() == out.nc() == 1
        ensures
            - if (add_to) then
                - #out == mat(out) + sum_cols(pointwise_multiply(mat(lhs), mat(rhs))); 
            - else
                - #out == sum_cols(pointwise_multiply(mat(lhs), mat(rhs))); 
    !*/

    void scale_columns (
        tensor& out,
        const tensor& m,
        const tensor& v
    );
    /*!
        requires
            - have_same_dimensions(out,m) == true
            - is_vector(v) == true
            - v.size() == mat(m).nc()
        ensures
            - performs: out = scale_columns(mat(m),mat(v));
    !*/

    void scale_rows (
        tensor& out,
        const tensor& m,
        const tensor& v
    );
    /*!
        requires
            - have_same_dimensions(out,m) == true
            - is_vector(v) == true
            - v.size() == m.num_samples()
        ensures
            - performs: out = scale_rows(mat(m),mat(v));
    !*/

    void scale_rows2 (
        float beta, 
        tensor& out,
        const tensor& m1,
        const tensor& m2,
        const tensor& v1,
        const tensor& v2
    );
    /*!
        requires
            - have_same_dimensions(out,m1) == true
            - have_same_dimensions(out,m2) == true
            - have_same_dimensions(v1,v2) == true
            - is_vector(v1) == true
            - v1.size() == m1.num_samples()
        ensures
            - performs: 
                out = beta*out + scale_rows(mat(m1) - scale_rows(mat(m2),mat(v1)), mat(v2));
    !*/

// ----------------------------------------------------------------------------------------
    
    void exp (
        tensor& dest,
        const tensor& src
    );
    /*!
        requires
            - dest.size() == src.size()
        ensures
            - performs: dest = exp(mat(src))
    !*/

// ----------------------------------------------------------------------------------------

    void log (
        tensor& dest,
        const tensor& src
    );
    /*!
        requires
            - dest.size() == src.size()
        ensures
            - performs: dest = log(mat(src))
    !*/

// ----------------------------------------------------------------------------------------

    void log10 (
        tensor& dest,
        const tensor& src
    );
    /*!
        requires
            - dest.size() == src.size()
        ensures
            - performs: dest = log10(mat(src))
    !*/

// ----------------------------------------------------------------------------------------

    void gemm (
        float beta,
        tensor& dest,
        float alpha,
        const tensor& lhs,
        bool trans_lhs,
        const tensor& rhs,
        bool trans_rhs,
        operation_mode mode = operation_mode::CHANNEL_WISE
    );
    /*!
        requires
            - dest does not alias the memory of lhs or rhs
            - The dimensions of lhs and rhs must be compatible for matrix multiplication.
                The specific requirements depend on the mode:

                For CHANNEL_WISE mode (default):
                    - Let L == trans_lhs ? trans(mat(lhs)) : mat(lhs)
                    - Let R == trans_rhs ? trans(mat(rhs)) : mat(rhs)
                    - Let D == mat(dest)
                    - D.nr() == L.nr() && D.nc() == R.nc()
                        (i.e. dest must be preallocated and have the correct output dimensions)
                    - L.nc() == R.nr()

                For PLANE_WISE mode:
                    - lhs.num_samples() == rhs.num_samples() && lhs.k() == rhs.k()
                    - If !trans_lhs && !trans_rhs:
                        lhs.nc() == rhs.nr()
                        dest.nr() == lhs.nr() && dest.nc() == rhs.nc()
                    - If trans_lhs && !trans_rhs:
                        lhs.nr() == rhs.nr()
                        dest.nr() == lhs.nc() && dest.nc() == rhs.nc()
                    - If !trans_lhs && trans_rhs:
                        lhs.nc() == rhs.nc()
                        dest.nr() == lhs.nr() && dest.nc() == rhs.nr()
                    - If trans_lhs && trans_rhs:
                        lhs.nr() == rhs.nc()
                        dest.nr() == lhs.nc() && dest.nc() == rhs.nr()

        ensures
            - Performs matrix multiplication based on the specified mode:

                For CHANNEL_WISE mode:
                    - performs: dest = alpha*L*R + beta*mat(dest)
                        where L, R, and D are as defined above.

                For PLANE_WISE mode:
                    - Performs matrix multiplication for each corresponding 2D plane (nr x nc)
                        in lhs and rhs across all samples and channels.
                    - The operation is equivalent to performing the following for each sample
                        and channel:
                            dest[s][k] = alpha * (lhs[s][k] * rhs[s][k]) + beta * dest[s][k]
                            where [s][k] represents the 2D plane for sample s and channel k.
            
                Note that the PLANE_WISE mode is particularly useful for operations like attention
                mechanisms in neural networks, where you want to perform matrix multiplications
                on 2D planes of 4D tensors while preserving the sample and channel dimensions.
            - On the processor, a build that defines DLIB_AVX2_GEMM computes both modes with
              avx2::gemm() (avx2_dlib.h) when the processor runs it (avx2::is_available()):
              the sums then run in another order, and the results differ by the rounding of
              single precision from those of a processor that does not.
    !*/

// ----------------------------------------------------------------------------------------

    class inv
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                This is a functor for doing matrix inversion on the GPU.  The only
                reason it's an object is to avoid the reallocation of some GPU memory
                blocks if you want to do a bunch of matrix inversions in a row.
        !*/
    public:

        void operator() (
            const tensor& m,
            resizable_tensor& out
        );
        /*!
            requires
                - m.size() == m.num_samples()*m.num_samples()
                  (i.e. mat(m) must be a square matrix)
            ensures
                - out == inv(mat(m));
        !*/

    private:
#ifdef DLIB_USE_CUDA
        cuda::inv finv;
#endif
    };

// ----------------------------------------------------------------------------------------

    class tensor_rand
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                This is a tool for filling a tensor with random numbers.  

                Note that the sequence of random numbers output by this object is different
                when dlib is compiled with DLIB_USE_CUDA.  So you should not write code
                that depends on any specific sequence of numbers coming out of a
                tensor_rand.

        !*/

    public:
        // not copyable
        tensor_rand(const tensor_rand&) = delete;
        tensor_rand& operator=(const tensor_rand&) = delete;

        tensor_rand() : tensor_rand(0) {}
        tensor_rand(unsigned long long seed);

        void fill_gaussian (
            tensor& data,
            float mean = 0,
            float stddev = 1
        );
        /*!
            requires
                - data.size()%2 == 0
            ensures
                - Fills data with random numbers drawn from a Gaussian distribution
                  with the given mean and standard deviation.
        !*/

        void fill_uniform (
            tensor& data
        );
        /*!
            ensures
                - Fills data with uniform random numbers in the range (0.0, 1.0].
        !*/

#ifdef DLIB_USE_CUDA
        cuda::curand_generator rnd;
#else
        dlib::rand rnd;
#endif
    };

// ----------------------------------------------------------------------------------------

    void multiply (
        bool add_to,
        tensor& dest,
        const tensor& src1,
        const tensor& src2
    );
    /*!
        requires
            - dest.k()  == src1.k()  == src2.k()
            - dest.nr() == src1.nr() == src2.nr()
            - dest.nc() == src1.nc() == src2.nc()
            - dest.num_samples(), src1.num_samples(), and src2.num_samples() must each
              either be 1 or whichever ones aren't equal to 1 must have the same values.
        ensures
            - let MD = max(dest.num_samples(), src1.num_samples(), src2.num_samples)
            - This function pointwise multiplies src1 with src2 and stores the result into
              #dest.  However, how the multiplication happens depends on the dimensions of
              the tensors.  First, when src1 and src2 are multiplied together, if either
              has a num_samples() dimension that is != MD, then it is first replicated to
              produce a tensor with num_samples()==MD dimensions and then they are
              pointwise multiplied together.

              Second, if dest.num_samples()==1, then after the pointwise multiplication of
              src1 with src2, the result has its samples summed to produce an output tensor
              with num_samples()==1 which is then assigned to #dest.
            - if (add_to) then
                - Instead of assigning the result to dest, this function adds the result to dest.
    !*/

    void scale_channels (
        bool add_to,
        tensor& dest,
        const tensor& src,
        const tensor& scales
    );
    /*!
        requires
            - have_same_dimensions(dest, src) == true
            - scales.num_samples() == src.num_samples()
            - scales.k()           == src.k()
            - scales.nr()          == 1
            - scales.nc()          == 1
        ensures
            - Scales each channel of src by the corresponding value in scales.  To be
              precise, we will have:
                - #dest(n,k,r,c) == src(n,k,r,c)*scales(n,k,1,1)
            - if (add_to) then
                - Instead of assigning the result to dest, this function adds the result to dest.
    !*/

    void multiply_conv (
        bool add_to,
        tensor& dest,
        const tensor& src1,
        const tensor& src2
    );
    /*!
        requires
            - if (have_same_dimensions(dest, src1) == true) then
                - src2.num_samples() == 1
                - src2.nr() == 1
                - src2.nc() == 1
                - src2.k() == src1.k()
            - else
                - have_same_dimensions(src1, src2) == true) 
                - dest.num_samples() == 1
                - dest.nr() == 1
                - dest.nc() == 1
                - dest.k() == src1.k()
        ensures
            - Performs #dest == src1*src2 
              In particular, if the elements of dest, src1, and src2 were indexed by (n,k,r,c) then
              we would have:
                - if (have_same_dimensions(dest,src1)) then
                    #dest(n,k,r,c) == src1(n,k,r,c)*src2(k)
                - else
                    #dest(k) == sum over {n,r,c} of src1(n,k,r,c)*src2(n,k,r,c)
            - if (add_to) then
                - Instead of assigning the result to dest, this function adds the result to dest.
    !*/

    void multiply_zero_padded (
        bool add_to,
        tensor& dest,
        const tensor& src1,
        const tensor& src2
    );
    /*!
        ensures
            - if (add_to) then
                - performs: dest += src1 * src2
            - else
                - performs: dest = src1 * src2
            - In either case, the multiplication happens pointwise according to 4D tensor
              arithmetic.  If the dimensions don't match then missing elements are presumed
              to be equal to 0.
    !*/

// ----------------------------------------------------------------------------------------

    void affine_transform(
        tensor& dest,
        const tensor& src,
        const float A,
        const float B
    );
    /*!
        requires
            - dest.size()==src.size()
        ensures
            - #dest == A*src + B
    !*/

    void affine_transform(
        tensor& dest,
        const tensor& src,
        const float A
    );
    /*!
        requires
            - dest.size()==src.size()
        ensures
            - #dest == A*src 
    !*/

    void affine_transform(
        tensor& dest,
        const tensor& src1,
        const tensor& src2,
        const float A,
        const float B,
        const float C
    );
    /*!
        requires
            - dest.size()==src1.size()
            - dest.size()==src2.size()
        ensures
            - #dest == A*src1 + B*src2 + C
    !*/

    void affine_transform(
        tensor& dest,
        const tensor& src1,
        const tensor& src2,
        const float A,
        const float B
    );
    /*!
        requires
            - dest.size()==src1.size()
            - dest.size()==src2.size()
        ensures
            - #dest == A*src1 + B*src2
    !*/

    void affine_transform(
        tensor& dest,
        const tensor& src1,
        const tensor& src2,
        const tensor& src3,
        const float A,
        const float B,
        const float C,
        const float D
    );
    /*!
        requires 
            - dest.size()==src1.size()
            - dest.size()==src2.size()
            - dest.size()==src3.size()
        ensures
            - #dest == A*src1 + B*src2 + C*src3 + D
    !*/

    void affine_transform(
        tensor& dest,
        const tensor& src1,
        const tensor& src2,
        const tensor& src3,
        const float A,
        const float B,
        const float C
    );
    /*!
        requires 
            - dest.size()==src1.size()
            - dest.size()==src2.size()
            - dest.size()==src3.size()
        ensures
            - #dest == A*src1 + B*src2 + C*src3
    !*/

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
    );
    /*!
        requires 
            - dest.size()==src1.size()
            - dest.size()==src2.size()
            - dest.size()==src3.size()
            - begin <= end <= dest.size()
        ensures
            - This function operates much like
              affine_transform(dest,src1,src2,src3,A,B,C,0), except that it runs over only
              the half open range [begin,end) rather than processing the entire tensor.
              Specifically, it does this:
                - for i in the range [begin, end):
                    - #dest.host()[i] == A*src1.host()[i] + B*src2.host()[i] + C*src3.host()[i]
    !*/

    void affine_transform(
        const rectangle& rect,
        tensor& dest, 
        const tensor& src1, 
        const tensor& src2, 
        const tensor& src3, 
        float A, 
        float B,
        float C
    );
    /*!
        requires
            - dest.size()==src1.size()
            - dest.size()==src2.size()
            - dest.size()==src3.size()
            - dest.num_samples()==src1.num_samples()
            - dest.num_samples()==src2.num_samples()
            - dest.num_samples()==src3.num_samples()
            - get_rect(mat(dest)).contains(rect) == true
              (i.e. rect must be entirely contained within dest)
        ensures
            - This function operates much like
              affine_transform(dest,src1,src2,src3,A,B,C,0), except that it runs over only
              the sub-rectangle indicated by rect.  In particular, this function is equivalent
              to:
                set_subm(dest,rect) = A*subm(mat(src1),rect) + B*subm(mat(src2),rect) + C*subm(mat(src3),rect)
    !*/

// ----------------------------------------------------------------------------------------

    void affine_transform(
        tensor& dest,
        const tensor& src,
        const tensor& A,
        const tensor& B
    );
    /*!
        requires
            - have_same_dimensions(dest,src) == true
            - if (A.num_samples() == 1) then
                - B.num_samples() == 1
            - else
                - A.num_samples() == src.num_samples()
                - B.num_samples() == src.num_samples()
            - A.nr() == B.nr() == src.nr()
            - A.nc() == B.nc() == src.nc()
            - A.k()  == B.k()  == src.k()
        ensures
            - if (A.num_samples() == 1) then
                - #dest == A*src + B
                    (done for each sample in src)
            - else
                - for all valid i:
                    - #dest.host()[i] == A.host()[i]*src.host()[i] + B.host()[i]  
    !*/

// ----------------------------------------------------------------------------------------

    void affine_transform_conv(
        tensor& dest,
        const tensor& src,
        const tensor& A,
        const tensor& B
    );
    /*!
        requires
            - have_same_dimensions(dest,src) == true
            - have_same_dimensions(A, B) == true
            - A.num_samples() == 1
            - A.nr() == 1
            - A.nc() == 1
            - A.k() == src.k()
        ensures
            - Performs #dest == A*src + B
              In particular, if the elements of dest and src were indexed by (n,k,r,c) then
              we would have:
                #dest(n,k,r,c) == A(k)*src(n,k,r,c) + B(k).
    !*/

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
    );
    /*!
        requires
            - s.size() == m.size() = v.size() == params.size() == params_grad.size()
            - t > 0
            - learning_rate > 0
            - weight_decay >= 0
            - 0 <= momentum1 < 1
            - 0 <= momentum2 < 1
            - begin <= end <= params.size()
        ensures
            - This function implements the ADAM parameter update method described in the paper:
                Kingma, Diederik P., and Jimmy Ba Adam. "A method for stochastic
                optimization." International Conference on Learning Representation. 2015.
              Specifically, it implements the method shown as Algorithm 1.
            - #s is the update vector that should be added to the parameters.
            - The function only operates in the half open range [begin,end) of the memory
              blocks of each tensor.  E.g. to make this function run on the entire tensor
              set begin to 0 and end to params.size().
    !*/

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
    );
    /*!
        requires
            - s.size() == m.size() = v.size() == params.size() == params_grad.size()
            - t > 0
            - learning_rate > 0
            - weight_decay >= 0
            - 0 <= momentum1 < 1
            - 0 <= momentum2 < 1
            - begin <= end <= params.size()
        ensures
            - This function implements the Adam-atan2 parameter update described in the
              paper:
                Everett, Katie, et al. "Scaling Exponents Across Parameterizations and
                Optimizers." International Conference on Machine Learning. 2024.
              ADAM divides the first moment by the square root of the second plus an
              epsilon. Adam-atan2 takes the arctangent of the two instead, which bounds
              every step by pi/2 times the step size, needs no epsilon, and leaves the
              update unchanged when the gradient is scaled by any positive factor.
            - For every i in [begin,end):
                - #m(i) == momentum1*m(i) + (1-momentum1)*params_grad(i)
                - #v(i) == momentum2*v(i) + (1-momentum2)*params_grad(i)^2
                - #s(i) == -learning_rate*weight_decay*params(i)
                           - learning_rate/(1-momentum1^t) * atan2(#m(i), sqrt(#v(i)/(1-momentum2^t)))
              The first moment enters the arctangent as it is and its bias correction
              scales the step, as in the reference implementation the hierarchical
              reasoning model is trained with. The weight decay is decoupled, as in AdamW:
              it shrinks the parameters and never enters the moments.
            - #s is the update vector that should be added to the parameters.
            - The function only operates in the half open range [begin,end) of the memory
              blocks of each tensor.  E.g. to make this function run on the entire tensor
              set begin to 0 and end to params.size().
    !*/

// ----------------------------------------------------------------------------------------

    void batch_normalize_inference (
        const double eps,
        resizable_tensor& dest,
        const tensor& src,
        const tensor& gamma, 
        const tensor& beta,
        const tensor& running_means,
        const tensor& running_variances
    );
    /*!
        requires
            - eps > 0
            - gamma.num_samples() == 1 
            - gamma.nr() == src.nr() 
            - gamma.nc() == src.nc() 
            - gamma.k()  == src.k()
            - have_same_dimensions(gamma, beta) 
            - have_same_dimensions(gamma, running_means) 
            - have_same_dimensions(gamma, running_variances)
        ensures
            - Linearly transforms src as a call to batch_normalize() would if src had means
              and variances as given by running_means and running_variances.  That is, this
              function performs: 
                dest = gamma*(src-running_means)/sqrt(running_variances+eps) + beta
              Note that it does it in a pointwise fashion over the samples in src.
    !*/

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
    );
    /*!
        requires
            - eps > 0
            - src.num_samples() > 1
            - gamma.num_samples() == 1
            - beta.num_samples() == 1
            - gamma.nr() == beta.nr() == src.nr()
            - gamma.nc() == beta.nc() == src.nc()
            - gamma.k()  == beta.k()  == src.k()
            - 0 <= averaging_factor <= 1
            - if (averaging_factor != 1)
                - have_same_dimensions(running_means, means) == true
                - have_same_dimensions(running_variances, invstds) == true
        ensures
            - have_same_dimensions(#dest, src) == true
            - #means.num_samples() == 1
            - #invstds.num_samples() == 1
            - means.nr() == invstds.nr() == src.nr()
            - means.nc() == invstds.nc() == src.nc()
            - means.k()  == invstds.k()  == src.k()
            - #dest == the batch normalized version of src.
            - #means == the mean values of the contents of src.
            - #invstds == 1/(the standard deviation values of the contents of src).
            - #running_means = (1-averaging_factor)*mat(#running_means) + averaging_factor*mat(#means);
            - #running_variances = (1-averaging_factor)*mat(#running_variances) + averaging_factor*(variance of contents of src);
    !*/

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
    );
    /*!
        requires
            - eps > 0
            - invstds and means should be the output of a call to
              batch_normalize(eps,dest,means,invstds,src,gamma,beta)
            - have_same_dimensions(gradient_input, src) == true
            - have_same_dimensions(src, src_grad) == true
            - src.num_samples() > 1
            - gamma.num_samples() == 1
            - have_same_dimensions(gamma, gamma_grad) == true
            - have_same_dimensions(gamma, beta_grad) == true
            - gamma.nr() == src.nr()
            - gamma.nc() == src.nc()
            - gamma.k()  == src.k()
            - have_same_dimensions(means, gamma) == true
            - have_same_dimensions(invstds, gamma) == true
        ensures
            - Let f(src,gamma,beta) == dot(gradient_input, dest output of
              batch_normalize(eps,dest,means,invstds,src,gamma,beta))
            - Adds the gradient of f() with respect to src to #src_grad.
            - Assigns the gradient of f() with respect to gamma to #gamma_grad.
            - Assigns the gradient of f() with respect to beta to #beta_grad.
    !*/

// ----------------------------------------------------------------------------------------

    void batch_normalize_conv_inference (
        const double eps,
        resizable_tensor& dest,
        const tensor& src,
        const tensor& gamma, 
        const tensor& beta,
        const tensor& running_means,
        const tensor& running_variances
    );
    /*!
        requires
            - eps > 0
            - gamma.num_samples() == 1 
            - gamma.nr() == 1 
            - gamma.nc() == 1 
            - gamma.k()  == src.k()
            - have_same_dimensions(gamma, beta) 
            - have_same_dimensions(gamma, running_means) 
            - have_same_dimensions(gamma, running_variances)
        ensures
            - Linearly transforms src as a call to batch_normalize_conv() would if src had
              means and variances as given by running_means and running_variances.  That
              is, this function performs: 
                dest = gamma*(src-running_means)/sqrt(running_variances+eps) + beta
              Note that it does this in a pointwise fashion over the samples, rows, and
              columns in src.
    !*/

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
    );
    /*!
        requires
            - eps > 0
            - src.num_samples() > 1
            - gamma.num_samples()==gamma.nr()==gamma.nc() == 1
            - beta.num_samples() ==beta.nr() ==gamma.nc() == 1
            - gamma.k()  == beta.k()  == src.k()
            - 0 <= averaging_factor <= 1
            - if (averaging_factor != 1)
                - have_same_dimensions(running_means, means) == true
                - have_same_dimensions(running_variances, invstds) == true
        ensures
            - have_same_dimensions(#dest, src) == true
            - #means.num_samples()==means.nr()==means.nc() == 1
            - #invstds.num_samples() ==invstds.nr() ==invstds.nc() == 1
            - means.k()  == invstds.k()  == src.k()
            - #dest == the batch normalized version of src.
            - #means == the mean values of the contents of src.
            - #invstds == 1/(the standard deviation values of the contents of src).
            - #running_means = (1-averaging_factor)*mat(#running_means) + averaging_factor*mat(#means);
            - #running_variances = (1-averaging_factor)*mat(#running_variances) + averaging_factor*(variance of contents of src);
    !*/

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
    );
    /*!
        requires
            - eps > 0
            - invstds and means should be the output of a call to
              batch_normalize_conv(eps,dest,means,invstds,src,gamma,beta)
            - have_same_dimensions(gradient_input, src) == true
            - have_same_dimensions(src, src_grad) == true
            - src.num_samples() > 1
            - gamma.num_samples()==gamma.nr()==gamma.nc() == 1
            - have_same_dimensions(gamma, gamma_grad) == true
            - have_same_dimensions(gamma, beta_grad) == true
            - gamma.k()  == src.k()
            - have_same_dimensions(means, gamma) == true
            - have_same_dimensions(invstds, gamma) == true
        ensures
            - Let f(src,gamma,beta) == dot(gradient_input, dest output of
              batch_normalize_conv(eps,dest,means,invstds,src,gamma,beta))
            - Adds the gradient of f() with respect to src to #src_grad.
            - Assigns the gradient of f() with respect to gamma to #gamma_grad.
            - Assigns the gradient of f() with respect to beta to #beta_grad.
    !*/

// -----------------------------------------------------------------------------------

    void layer_normalize (
        const double eps,
        resizable_tensor& dest,
        resizable_tensor& means,
        resizable_tensor& invstds,
        const tensor& src,
        const tensor& gamma,
        const tensor& beta
    );
    /*!
        requires
            - eps > 0
            - src.k() == gamma.size() == beta.size()
            - gamma.num_samples() == gamma.nr() == gamma.nc() == 1
            - have_same_dimensions(gamma, beta) == true
        ensures
            - have_same_dimensions(#dest, src) == true
            - #means.size() == invstds.size() == src.num_samples()
            - #dest == the normalized version of src, sample-wise.
            - #means == the mean values of the contents of src.
            - #invstds == 1/(the standard deviation values of the contents of src).
    !*/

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
    );
    /*!
        requires
            - eps > 0
            - invstds and means should be the output of a call to
              layer_normalize(eps,dest,means,invstds,src,gamma,beta)
            - have_same_dimensions(gradient_input, src) == true
            - have_same_dimensions(src, src_grad) == true
            - have_same_dimensions(gamma, gamma_grad) == true
            - have_same_dimensions(gamma, beta_grad) == true
            - means.size() == src.num_samples()
            - invstds.size() == src.num_samples()
        ensures
            - Let f(src,gamma,beta) == dot(gradient_input, dest output of
              layer_normalize(eps,dest,means,invstds,src,gamma,beta))
            - Adds the gradient of f() with respect to src to #src_grad.
            - Assigns the gradient of f() with respect to gamma to #gamma_grad.
            - Assigns the gradient of f() with respect to beta to #beta_grad.
    !*/

// -----------------------------------------------------------------------------------

    void rms_normalize(
        const double eps,
        resizable_tensor& dest,
        resizable_tensor& scale,
        const tensor& src,
        const tensor& gamma,
        bool axis_is_nc
    );
    /*!
        requires
            - eps > 0
            - gamma.num_samples() == 1
            - gamma.k() == 1
            - gamma.nr() == 1
            - if axis_is_nc:  gamma.nc() == src.nc()
              else:           gamma.nc() == src.k()
        ensures
            - have_same_dimensions(#dest, src) == true
            - #dest is the RMS-normalized version of src along the embedding axis
              selected by axis_is_nc:
              * axis_is_nc == true  : embedding axis is nc(). Each src[n, k, i, :]
                vector is normalized independently by its own RMS, then multiplied
                element-wise by gamma along nc. This is the convention used by
                modern transformer architectures (LLaMA, etc.) where the embedding
                dimension sits on nc().
                    #scale.num_samples() == src.num_samples()
                    #scale.k()           == src.k()
                    #scale.nr()          == src.nr()
                    #scale.nc()          == 1
                    #dest[n, k, i, j] == src[n, k, i, j] * gamma[j] / scale[n, k, i, 0]
              * axis_is_nc == false : embedding axis is k(). Each src[n, :, i, j]
                vector is normalized independently by its own RMS, then multiplied
                element-wise by gamma along k. This is the convention used when
                the embedding dimension sits on k(), typically after a Dlib fc()
                layer that flattens nr() and nc() to 1.
                    #scale.num_samples() == src.num_samples()
                    #scale.k()           == 1
                    #scale.nr()          == src.nr()
                    #scale.nc()          == src.nc()
                    #dest[n, k, i, j] == src[n, k, i, j] * gamma[k] / scale[n, 0, i, j]
            - In both cases, the value of #scale at each normalized location is
              1 / sqrt(mean(src_vector^2) + eps), where the mean is taken over the
              selected embedding axis.
    !*/

    void rms_normalize_gradient(
        const tensor& gradient_input,
        const tensor& scale,
        const tensor& src,
        const tensor& gamma,
        tensor& src_grad,
        tensor& gamma_grad,
        resizable_tensor& dscale,
        bool axis_is_nc
    );
    /*!
        requires
            - have_same_dimensions(gradient_input, src)
            - have_same_dimensions(gradient_input, src_grad)
            - have_same_dimensions(gamma, gamma_grad)
            - gamma.num_samples() == 1
            - gamma.k() == 1
            - gamma.nr() == 1
            - scale and gamma shapes match the convention selected by axis_is_nc, as
              documented in rms_normalize() above:
              * axis_is_nc == true  : gamma.nc() == src.nc()
                                      scale shape == (src.num_samples(), src.k(), src.nr(), 1)
              * axis_is_nc == false : gamma.nc() == src.k()
                                      scale shape == (src.num_samples(), 1, src.nr(), src.nc())
        ensures
            - Computes the backward pass of rms_normalize().
            - Accumulates the gradient with respect to src into src_grad, and the
              gradient with respect to gamma into gamma_grad.
            - dscale is used internally as scratch storage; it is resized to match
              scale before use.
    !*/

// -----------------------------------------------------------------------------------

    void threshold (
        tensor& data,
        float thresh
    );
    /*!
        ensures
            - Sets all elements of data to 1 or 0 depending on if they are above or below
              the given threshold.  Specifically, for all valid i:
                - #data.host()[i] == data.host()[i]>thresh ? 1 : 0
    !*/

    void dot (
        const tensor& a,
        const tensor& b,
        tensor& result,
        size_t idx
    );
    /*!
        requires
            - a.size() == b.size()
            - idx < result.size()
        ensures
            - #result.host()[idx] == result.host()[idx] + dot(a,b);
              I.e. Adds the dot product between a and b into the idx-th element of result.
              The reason you might want to use this more complex version of dot() is
              because, when using CUDA, it runs by generating asynchronous kernel launches
              whereas the version of dot() that returns the result immediately as a scalar
              must block the host while we wait for the result to be computed and then
              transferred from the GPU do the host for return by dot().  So this version of
              dot() might be much faster in some cases.
    !*/

// ----------------------------------------------------------------------------------------

    void add(
        float beta,
        tensor& dest,
        float alpha,
        const tensor& src
    );
    /*!
        requires
            - One of the following is true: 
                - have_same_dimensions(src, dest)
                - src.num_samples()==1 && src.k()==dest.k() && src.nr()==1 && src.nc()==1
                - src.num_samples()==1 && src.k()==dest.k() && src.nr()==dest.nr() && src.nc()==dest.nc()
                - src.num_samples()==1 && src.k()==1 && src.nr()==dest.nr() && src.nc()==dest.nc()
                - src.num_samples()==dest.num_samples() && src.k()==1 && src.nr()==1 && src.nc()==1
            - is_same_object(src,dest) == false
        ensures
            - performs: dest = beta*dest + alpha*src
              However, how the addition happens depends on the dimensions of src.  In
              particular, this function adds the scaled values of one src tensor to dest.
              Each dimension of the src tensor must match the corresponding dimension of
              the dest tensor or must be equal to 1. In the latter case, the same value
              from the src tensor, for those dimensions, will be used to add into the dest
              tensor.
    !*/

// ----------------------------------------------------------------------------------------

    void add (
        tensor& dest,
        const tensor& src1,
        const tensor& src2
    );
    /*!
        ensures
            - performs: dest = src1 + src2
              The addition happens pointwise according to 4D tensor arithmetic.  If the
              dimensions don't match then missing elements are presumed to be equal to 0.
    !*/

// ----------------------------------------------------------------------------------------

    void assign_conv_bias_gradient (
        tensor& grad,
        const tensor& gradient_input
    );
    /*!
        requires
            - grad.num_samples() == 1
            - grad.k()  >= 1
            - grad.nr() == 1
            - grad.nc() == 1
            - gradient_input.k() == grad.k()
            - gradient_input.size() > 0
            - is_same_object(grad,gradient_input) == false
        ensures
            - let BIAS be a tensor with the same dimensions as grad.
            - let OUT be the output of add(1,OUT,1,BIAS)
            - let f(gradient_input,BIAS) == dot(gradient_input,OUT)
            - Then this function computes the gradient of f() with respect to BIAS and
              assigns it to grad.
    !*/

// ----------------------------------------------------------------------------------------

    void assign_bias_gradient (
        tensor& grad,
        const tensor& gradient_input
    );
    /*!
        requires
            - grad.num_samples() == 1
            - gradient_input.k() == grad.k()
            - gradient_input.nr() == grad.nr()
            - gradient_input.nc() == grad.nc()
            - gradient_input.size() > 0
            - is_same_object(grad,gradient_input) == false
        ensures
            - let BIAS be a tensor with the same dimensions as grad.
            - let OUT be the output of add(1,OUT,1,BIAS)
            - let f(gradient_input,BIAS) == dot(gradient_input,OUT)
            - Then this function computes the gradient of f() with respect to BIAS and
              assigns it to grad.
    !*/

// ----------------------------------------------------------------------------------------

    class tensor_conv
    {
    public:
        tensor_conv(const tensor_conv&) = delete;
        tensor_conv& operator=(const tensor_conv&) = delete;

        tensor_conv() {}

        void clear(
        )
        {
            impl.clear();
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
            stride_y = stride_x = padding_y = padding_x = 0;
#endif
        }

        void operator() (
            const bool add_to_output,
            tensor& output,
            const tensor& data,
            const tensor& filters
        )
        {
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
            if (npu::conv(add_to_output, output, data, filters, stride_y, stride_x, padding_y, padding_x))
                return;
            npu::cpu_measure measure;
#endif
            impl(add_to_output,output,data,filters);
        }
        /*!
            requires
                - setup() has been called.  Specifically, setup() has been called like this:
                    this->setup(data, filters, stride_y, stride_x, padding_y, padding_x);
                - is_same_object(output,data) == false
                - is_same_object(output,filters) == false
                - filters.k() == data.k()
                - filters.nr() <= src.nr() + 2*padding_y
                - filters.nc() <= src.nc() + 2*padding_x
                - #output.num_samples() == data.num_samples()
                - #output.k() == filters.num_samples()
                - #output.nr() == 1+(data.nr() + 2*padding_y - filters.nr())/stride_y
                - #output.nc() == 1+(data.nc() + 2*padding_x - filters.nc())/stride_x
            ensures
                - Convolves filters over data.  If add_to_output==true then we add the
                  results to output, otherwise we assign to output, overwriting the
                  previous values in output.
                - filters contains filters.num_samples() filters. 
        !*/

        void operator() (
            const bool add_to_output,
            resizable_tensor& output,
            const tensor& data,
            const tensor& filters
        )
        {
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
            if (stride_y > 0 && stride_x > 0)
            {
                output.set_size(data.num_samples(), filters.num_samples(),
                    1+(data.nr()+2*padding_y-filters.nr())/stride_y,
                    1+(data.nc()+2*padding_x-filters.nc())/stride_x);
                if (npu::conv(add_to_output, output, data, filters, stride_y, stride_x, padding_y, padding_x))
                    return;
            }
            npu::cpu_measure measure;
#endif
            impl(add_to_output,output,data,filters);
        }
        /*!
            requires
                - setup() has been called.  Specifically, setup() has been called like this:
                    this->setup(data, filters, stride_y, stride_x, padding_y, padding_x);
                - is_same_object(output,data) == false
                - is_same_object(output,filters) == false
                - filters.k() == data.k()
                - filters.nr() <= src.nr() + 2*padding_y
                - filters.nc() <= src.nc() + 2*padding_x
            ensures
                - Convolves filters over data.  If add_to_output==true then we add the
                  results to output, otherwise we assign to output, overwriting the
                  previous values in output.  
                - filters contains filters.num_samples() filters. 
                - #output.num_samples() == data.num_samples()
                - #output.k() == filters.num_samples()
                - #output.nr() == 1+(data.nr() + 2*padding_y - filters.nr())/stride_y
                - #output.nc() == 1+(data.nc() + 2*padding_x - filters.nc())/stride_x
        !*/

        void operator() (
            const bool add_to_output,
            tensor& output,
            const tensor& data,
            const tensor& filters,
            const tensor& biases,
            bool use_relu
        )
        {
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
            if (npu::conv(add_to_output, output, data, filters, stride_y, stride_x, padding_y, padding_x))
            {
                tt::add(1, output, 1, biases);
                if (use_relu && !npu::relu(output, output))
                    cpu::relu(output, output);
                return;
            }
#endif
            impl(add_to_output,output,data,filters,biases,use_relu);
        }
        /*!
            requires
                - setup() has been called.  Specifically, setup() has been called like this:
                    this->setup(data, filters, stride_y, stride_x, padding_y, padding_x);
                - is_same_object(output,data) == false
                - is_same_object(output,filters) == false
                - filters.k() == data.k()
                - filters.nr() <= src.nr() + 2*padding_y
                - filters.nc() <= src.nc() + 2*padding_x
                - filters.num_samples() == biases.k()
                - #output.num_samples() == data.num_samples()
                - #output.k() == filters.num_samples()
                - #output.nr() == 1+(data.nr() + 2*padding_y - filters.nr())/stride_y
                - #output.nc() == 1+(data.nc() + 2*padding_x - filters.nc())/stride_x
            ensures
                - Convolves filters over data.  If add_to_output==true then we add the
                  results to output, otherwise we assign to output, overwriting the
                  previous values in output.
                - Adds biases to the result of the convolved data
                - filters contains filters.num_samples() filters.
                - If use_relu==true, then a relu activation will be applied to the result
                  of convolution+bias.
        !*/

        void operator() (
            const bool add_to_output,
            resizable_tensor& output,
            const tensor& data,
            const tensor& filters,
            const tensor& biases,
            bool use_relu
        )
        {
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
            if (stride_y > 0 && stride_x > 0)
            {
                output.set_size(data.num_samples(), filters.num_samples(),
                    1+(data.nr()+2*padding_y-filters.nr())/stride_y,
                    1+(data.nc()+2*padding_x-filters.nc())/stride_x);
                if (npu::conv(add_to_output, output, data, filters, stride_y, stride_x, padding_y, padding_x))
                {
                    tt::add(1, output, 1, biases);
                    if (use_relu && !npu::relu(output, output))
                        cpu::relu(output, output);
                    return;
                }
            }
#endif
            impl(add_to_output,output,data,filters,biases,use_relu);
        }
        /*!
            requires
                - setup() has been called.  Specifically, setup() has been called like this:
                    this->setup(data, filters, stride_y, stride_x, padding_y, padding_x);
                - is_same_object(output,data) == false
                - is_same_object(output,filters) == false
                - filters.k() == data.k()
                - filters.nr() <= src.nr() + 2*padding_y
                - filters.nc() <= src.nc() + 2*padding_x
                - filters.num_samples() == biases.k()
            ensures
                - Convolves filters over data.  If add_to_output==true then we add the
                  results to output, otherwise we assign to output, overwriting the
                  previous values in output.
                - Adds biases to the result of the convolved data
                - filters contains filters.num_samples() filters.
                - #output.num_samples() == data.num_samples()
                - #output.k() == filters.num_samples()
                - #output.nr() == 1+(data.nr() + 2*padding_y - filters.nr())/stride_y
                - #output.nc() == 1+(data.nc() + 2*padding_x - filters.nc())/stride_x
        !*/

        void get_gradient_for_data (
            const bool add_to_output,
            const tensor& gradient_input, 
            const tensor& filters,
            tensor& data_gradient
        )
        {
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
            if (npu::conv_gradient_for_data(add_to_output, gradient_input, filters, data_gradient,
                    stride_y, stride_x, padding_y, padding_x))
                return;
            npu::cpu_measure measure;
#endif
            impl.get_gradient_for_data(add_to_output,gradient_input,filters,data_gradient);
        }
        /*!
            requires
                - One of the following must be true:
                    - filters has the same dimensions as the filters object given to the
                      last call to operator().  Also, data_gradient has the same dimensions
                      as the data object given to the last call to operator().
                    - setup() has been called.  Specifically, setup() has been called like this:
                      this->setup(data_gradient, filters, stride_y, stride_x, padding_y, padding_x);
                - gradient_input has the following dimensions:
                    - gradient_input.num_samples() == data_gradient.num_samples()
                    - gradient_input.k() == filters.num_samples()
                    - gradient_input.nr() == 1+(data_gradient.nr() + 2*padding_y - filters.nr())/stride_y
                    - gradient_input.nc() == 1+(data_gradient.nc() + 2*padding_x - filters.nc())/stride_x
                    - NOTE, these dimensions are what you would obtain if gradient_input
                      has the same dimensions as the last output of operator().  
                - is_same_object(data_gradient,filters) == false
                - is_same_object(data_gradient,gradient_input) == false
            ensures
                - let OUT be the output of (*this)(OUT,data,filters,sx,sy).
                - let f(data,filters) == dot(OUT, gradient_input)
                - if (add_to_output) then
                    - This function finds the gradient of f() with respect to data and adds
                      this gradient to data_gradient.
                - else
                    - This function finds the gradient of f() with respect to data and
                      assigns this gradient to data_gradient, overwriting the previous
                      values in data_gradient.
        !*/

        void get_gradient_for_filters (
            const bool add_to_output,
            const tensor& gradient_input, 
            const tensor& data,
            tensor& filters_gradient
        )
        {
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
            if (npu::conv_gradient_for_filters(add_to_output, gradient_input, data, filters_gradient,
                    stride_y, stride_x, padding_y, padding_x))
                return;
            npu::cpu_measure measure;
#endif
            impl.get_gradient_for_filters(add_to_output,gradient_input,data,filters_gradient);
        }
        /*!
            requires
                - One of the following must be true:
                    - filters_gradient has the same dimensions as the filters object given
                      to the last call to operator().  Also, data has the same dimensions
                      as the data object given to the last call to operator().
                    - setup() has been called.  Specifically, setup() has been called like this:
                      this->setup(data, filters_gradient, stride_y, stride_x, padding_y, padding_x);
                - gradient_input has the following dimensions:
                    - gradient_input.num_samples() == data.num_samples()
                    - gradient_input.k() == filters.num_samples()
                    - gradient_input.nr() == 1+(data.nr() + 2*padding_y - filters.nr())/stride_y
                    - gradient_input.nc() == 1+(data.nc() + 2*padding_x - filters.nc())/stride_x
                    - NOTE, these dimensions are what you would obtain if gradient_input
                      has the same dimensions as the last output of operator().  
                - is_same_object(filters_gradient,data) == false
                - is_same_object(filters_gradient,gradient_input) == false
            ensures
                - let OUT be the output of (*this)(OUT,data,filters,sx,sy).
                - let f(data,filters) == dot(OUT, gradient_input)
                - if (add_to_output) then
                    - This function finds the gradient of f() with respect to filters and
                      adds this gradient to filters_gradient.
                - else 
                    - This function finds the gradient of f() with respect to filters and
                      assigns this gradient to filters_gradient, overwriting the previous
                      values in filters_gradient.
        !*/

 
        void setup(
            const tensor& data,
            const tensor& filters,
            int stride_y,
            int stride_x,
            int padding_y,
            int padding_x
        )
        {
            impl.setup(data,filters,stride_y,stride_x,padding_y,padding_x);
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
            this->stride_y = stride_y;
            this->stride_x = stride_x;
            this->padding_y = padding_y;
            this->padding_x = padding_x;
#endif
        }
        /*!
            requires
                - filters.k() == data.k()
                - stride_y > 0
                - stride_x > 0
                - 0 <= padding_y < filters.nr()
                - 0 <= padding_x < filters.nc()
            ensures
                - When operator() is called, the output tensor will have these dimensions:
                    - output.nr() == 1+(data.nr() + 2*padding_y - filters.nr())/stride_y
                    - output.nc() == 1+(data.nc() + 2*padding_x - filters.nc())/stride_x
                    - output.num_samples() == data.num_samples()
                    - output.k() == filters.num_samples()
                - The point of setup() is to allow this object to gather information about
                  all the tensor sizes and filter layouts involved in the computation.  In
                  particular, the reason the tensors are input into setup() is just to
                  observe their sizes.  setup() doesn't do anything with the contents of
                  the tensors, or store any kind of references to the data or filter
                  tensors. 
        !*/

    private:
#ifdef DLIB_USE_CUDA
        cuda::tensor_conv impl;
#else
        cpu::tensor_conv impl;
#endif
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
        // The geometry given to setup(), which the device paths need.
        int stride_y = 0;
        int stride_x = 0;
        int padding_y = 0;
        int padding_x = 0;
#endif

    };

// ----------------------------------------------------------------------------------------

    class pooling
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The pooling object is a tool for performing spatial pooling over a tensor.
                It can be configured to do either max or average pooling.
        !*/
    public:

        pooling(const pooling&) = delete;
        pooling& operator=(const pooling&) = delete;

        pooling (
        ) = default;

        void clear(
        )
        {
            impl.clear();
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
            remember(0, 0, 0, 0, 0, 0);
#endif
        }

        void setup_max_pooling(
            int window_height,
            int window_width,
            int stride_y,
            int stride_x,
            int padding_y,
            int padding_x
        )
        {
            impl.setup_max_pooling(window_height, window_width, stride_y, stride_x, padding_y, padding_x);
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
            remember(window_height, window_width, stride_y, stride_x, padding_y, padding_x);
#endif
        }
        /*!
            requires
                - window_height > 0
                - window_width > 0
                - stride_y > 0
                - stride_x > 0
                - 0 <= padding_y < window_height
                - 0 <= padding_x < window_width
            ensures
                - When you call operator() it will do max pooling with the given
                  parameters.
        !*/

        void setup_avg_pooling(
            int window_height,
            int window_width,
            int stride_y,
            int stride_x,
            int padding_y,
            int padding_x
        )
        {
            impl.setup_avg_pooling(window_height, window_width, stride_y, stride_x, padding_y, padding_x);
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
            remember(window_height, window_width, stride_y, stride_x, padding_y, padding_x);
#endif
        }
        /*!
            requires
                - window_height > 0
                - window_width > 0
                - stride_y > 0
                - stride_x > 0
                - 0 <= padding_y < window_height
                - 0 <= padding_x < window_width
            ensures
                - When you call operator() it will do average pooling with the given
                  parameters.
        !*/

        bool does_max_pooling(
        ) const { return impl.does_max_pooling(); }

        void operator() (
            resizable_tensor& dest,
            const tensor& src
        )
        {
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
            if (geometry[2] > 0 && src.size() != 0)
            {
                dest.set_size(src.num_samples(), src.k(),
                    1+(src.nr()+2*geometry[4]-geometry[0])/geometry[2],
                    1+(src.nc()+2*geometry[5]-geometry[1])/geometry[3]);
                if (npu::pooling(impl.does_max_pooling(), geometry[0], geometry[1], geometry[2], geometry[3],
                        geometry[4], geometry[5], dest, src))
                    return;
            }
            npu::cpu_measure measure;
#endif
            impl(dest, src);
        }
        /*!
            requires
                - is_same_object(dest,src) == false
                - either setup_max_pooling() or setup_avg_pooling() has been called.
                - window_width  <= src.nc() + 2*padding_x
                - window_height <= src.nr() + 2*padding_y
            ensures
                - #dest.num_samples() == src.num_samples()
                - #dest.k() == src.k()
                - #dest.nr() == 1 + (src.nr() + 2*padding_y - window_height)/stride_y
                - #dest.nc() == 1 + (src.nc() + 2*padding_x - window_width)/stride_x
                - WINDOW == centered_rect(x*stride_x + window_width/2 - padding_x,
                                          y*stride_y + window_height/2 - padding_y,
                                          window_width,
                                          window_height)
                - for all valid s, k, r, and c:
                    - if (does_max_pooling()) then
                        - image_plane(#dest,s,k)(r,c) == max(subm_clipped(image_plane(src,s,k),WINDOW(c,r)))
                    - else
                        - image_plane(#dest,s,k)(r,c) == mean(subm_clipped(image_plane(src,s,k),WINDOW(c,r)))
        !*/

        void get_gradient(
            const tensor& gradient_input, 
            const tensor& dest,
            const tensor& src,
            tensor& grad 
        )
        {
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
            if (geometry[2] > 0 && npu::pooling_gradient(impl.does_max_pooling(), geometry[0], geometry[1],
                    geometry[2], geometry[3], geometry[4], geometry[5], gradient_input, dest, src, grad))
                return;
            npu::cpu_measure measure;
#endif
            impl.get_gradient(gradient_input, dest, src, grad);
        }
        /*!
            requires
                - have_same_dimensions(gradient_input,dest) == true
                - have_same_dimensions(src,grad) == true
                - dest contains the result of calling (*this)(dest,src)
                - is_same_object(grad,gradient_input) == false
                - is_same_object(grad,dest) == false
                - is_same_object(grad,src) == false
            ensures
                - Recalling that dest is the output of (*this)(dest,src),
                  let f(src) == dot(gradient_input,dest)
                - Then this function computes the gradient of f() with respect to src and
                  adds it to grad.
        !*/

        private:
#ifdef DLIB_USE_CUDA
        cuda::pooling impl;
#else
        cpu::pooling impl;
#endif
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
        // window height, window width, stride y, stride x, padding y, padding x
        int geometry[6] = {0, 0, 0, 0, 0, 0};
        void remember (int wh, int ww, int sy, int sx, int py, int px)
        {
            geometry[0] = wh; geometry[1] = ww; geometry[2] = sy;
            geometry[3] = sx; geometry[4] = py; geometry[5] = px;
        }
#endif
    };

// ----------------------------------------------------------------------------------------

    void softmax(
        tensor& dest,
        const tensor& src,
        operation_mode mode = operation_mode::CHANNEL_WISE
    );
    /*!
        requires
            - have_same_dimensions(dest, src) == true
            - mode == CHANNEL_WISE || mode == PLANE_WISE
        ensures
            - Note that the softmax function is a vector valued function:
              s(x) == exp(x)/sum(exp(x))
            - Computes the softmax function on src and writes the results to dest.
            - If mode == CHANNEL_WISE:
              The softmax is computed per spatial location across the different channels at
              each location. That is, softmax() outputs a new tensor, #dest, where each of
              the spatial locations in dest (i.e. image idx, row idx, and column idx)
              contains the output of s() evaluated over the channel values at each location.
            - If mode == PLANE_WISE:
              The softmax is computed across entire planes (nr x nc) of the input tensor.
              This is useful for operations in Large Language Models (LLMs) and other
              applications requiring 2D tensor processing.
            - This function supports in-place operation, i.e. having
              is_same_object(dest, src)==true
    !*/

    void softmax_gradient(
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input,
        operation_mode mode = operation_mode::CHANNEL_WISE
    );
    /*!
        requires
            - have_same_dimensions(dest,gradient_input) == true
            - have_same_dimensions(dest,grad) == true
            - mode == CHANNEL_WISE || mode == PLANE_WISE
        ensures
            - We interpret dest as the output of softmax(dest,SRC,mode) for some SRC tensor.
            Then let f(SRC) == dot(gradient_input,dest).  Then this function computes the
            gradient of f() with respect to SRC and stores it to grad.  Moreover, if
            is_same_object(grad,gradient_input)==true then the output is assigned to
            grad, replacing its previous contents.  Otherwise the output is added to grad.
            - The gradient computation takes into account the specified mode:
            - If mode == CHANNEL_WISE: The gradient is computed per spatial location across channels.
            - If mode == PLANE_WISE: The gradient is computed across entire planes of the tensor.
            - This function supports in-place operation, i.e. having
            is_same_object(grad, gradient_input)==true
    !*/

// ----------------------------------------------------------------------------------------

    void softmax_all (
        tensor& dest,
        const tensor& src
    );
    /*!
        requires
            - have_same_dimensions(dest, src) == true
        ensures
            - Note that the softmax function is a vector valued function: 
              s(x) == exp(x)/sum(exp(x)) 
            - Computes the softmax function on src and writes the results to dest.  The
              softmax is computed over the entire tensor with one invocation of s().  So
              unlike softmax() which computes many s() evaluations, one for each spatial
              location, softmax_all() calls s() once for the entire tensor.
            - This function supports in-place operation, i.e. having
              is_same_object(dest, src)==true
    !*/

    void softmax_all_gradient (
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input
    );
    /*!
        requires
            - have_same_dimensions(dest,gradient_input) == true 
            - have_same_dimensions(dest,grad) == true 
            - is_same_object(grad, dest)==false
        ensures
            - We interpret dest as the output of softmax_all(dest,SRC) for some SRC tensor.
              Then let f(SRC) == dot(gradient_input,dest) Then this function computes the
              gradient of f() with respect to SRC and assigns it to grad.
            - This function supports in-place operation, i.e. having
              is_same_object(grad, gradient_input)==true
    !*/

// ----------------------------------------------------------------------------------------

    void log_softmax_rows (
        std::vector<float>& lse,
        std::vector<float>& target_log_probs,
        const tensor& logits,
        const std::vector<long>& rows,
        const std::vector<unsigned long>& targets
    );
    /*!
        requires
            - logits.size() > 0
            - rows.size() == targets.size()
            - for all valid i:
                - 0 <= rows[i] < logits.size()/logits.nc()
                - targets[i] < logits.nc()
        ensures
            - A row of logits is the logits.nc() values of one sample, channel and row of the
              tensor: row r holds the values at the offsets [r*logits.nc(), (r+1)*logits.nc()),
              which is row r of a tensor of k() == 1 laid out as (samples, 1, positions,
              vocabulary) when r == sample*positions + position.
            - #lse.size() == #target_log_probs.size() == rows.size()
            - for all valid i, x being the row rows[i] of logits:
                - #lse[i] == log(sum over c of exp(x[c]))
                - #target_log_probs[i] == x[targets[i]] - #lse[i]
            - The logits are read where they live: with CUDA only these two values a row come
              back to the host, whatever the width of the rows.
    !*/

    void add_softmax_rows_gradient (
        tensor& grad,
        const tensor& logits,
        const std::vector<long>& rows,
        const std::vector<unsigned long>& targets,
        const std::vector<float>& lse,
        const std::vector<float>& coefficients
    );
    /*!
        requires
            - have_same_dimensions(grad, logits) == true
            - grad and logits are distinct objects
            - rows.size() == targets.size() == lse.size() == coefficients.size()
            - rows holds each row once
            - rows and targets meet the requirements of log_softmax_rows()
        ensures
            - for all valid i and every column c, x being the row rows[i] of logits, adds
                  coefficients[i] * (exp(x[c] - lse[i]) - (c == targets[i] ? 1 : 0))
              to the value c of the row rows[i] of grad: coefficients[i] times the gradient
              of the cross-entropy of the row and its target with respect to its logits.
              lse[i] must be the log-sum-exp that log_softmax_rows() gives the row: a backend
              may compute it again from the logits (the OpenVINO module does).
            - The other rows of grad keep their values, and so does a row whose coefficient
              is 0.
            - Each value is written by one thread, so that the result does not depend on the
              scheduling of the device.
    !*/

// ----------------------------------------------------------------------------------------

    void sigmoid (
        tensor& dest,
        const tensor& src
    );
    /*!
        requires
            - have_same_dimensions(dest, src) == true
        ensures
            - for all valid i:
                - #dest.host()[i] == 1/(1+std::exp(-src.host()[i])) 
            - This function supports in-place operation, i.e. having
              is_same_object(dest, src)==true
    !*/

    void sigmoid_gradient (
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input
    );
    /*!
        requires
            - have_same_dimensions(dest,gradient_input) == true 
            - have_same_dimensions(dest,grad) == true 
        ensures
            - Recalling that dest is the output of sigmoid(dest,SRC) for some SRC tensor,
              let f(SRC) == dot(gradient_input,dest).  Then this function computes the
              gradient of f() with respect to SRC and stores it to grad.  Moreover, if
              is_same_object(grad,gradient_input)==true then the output is assigned to
              grad, replacing its previous contents.  Otherwise the output is added to
              grad.
            - This function supports in-place operation, i.e. having
              is_same_object(grad, gradient_input)==true
    !*/

// ----------------------------------------------------------------------------------------

    void mish (
        tensor& dest,
        const tensor& src
    );
    /*!
        requires
            - have_same_dimensions(dest, src) == true
        ensures
            - for all valid i:
                - #dest.host()[i] == src.host()[i]*std::tanh(std::log(1+std::exp(src.host()[i])))
            - This function supports in-place operation, i.e. having
              is_same_object(dest, src)==true
    !*/

    void mish_gradient (
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input
    );
    /*!
        requires
            - have_same_dimensions(dest,gradient_input) == true
            - have_same_dimensions(dest,grad) == true
        ensures
            - This function computes the gradient of f() with respect to SRC and stores
              it to grad.  Moreover, if is_same_object(grad,gradient_input)==true then
              the output is assigned to grad, replacing its previous contents.
              Otherwise the output is added to grad.
            - This function supports in-place operation, i.e. having
              is_same_object(grad, gradient_input)==true
    !*/

// ----------------------------------------------------------------------------------------

    void relu (
        tensor& dest,
        const tensor& src
    );
    /*!
        requires
            - have_same_dimensions(dest, src) == true
        ensures
            - for all valid i:
                - #dest.host()[i] == std::max(0,src.host()[i]) 
            - This function supports in-place operation, i.e. having
              is_same_object(dest, src)==true
    !*/

    void relu_gradient (
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input
    );
    /*!
        requires
            - have_same_dimensions(dest,gradient_input) == true 
            - have_same_dimensions(dest,grad) == true 
        ensures
            - Recalling that dest is the output of relu(dest,SRC) for some SRC tensor,
              let f(SRC) == dot(gradient_input,dest).  Then this function computes the
              gradient of f() with respect to SRC and stores it to grad.  Moreover, if
              is_same_object(grad,gradient_input)==true then the output is assigned to
              grad, replacing its previous contents.  Otherwise the output is added to
              grad.
            - This function supports in-place operation, i.e. having
              is_same_object(grad, gradient_input)==true
    !*/

// ----------------------------------------------------------------------------------------

    void prelu (
        tensor& dest,
        const tensor& src,
        const tensor& param
    );
    /*!
        requires
            - have_same_dimensions(dest, src) == true
            - param.size() == 1
        ensures
            - for all valid i:
                - if (src.host()[i] > 0) then
                    - #dest.host()[i] == src.host()[i]
                - else
                    - #dest.host()[i] == src.host()[i] * param.host()[0]
            - This function supports in-place operation, i.e. having
              is_same_object(dest, src)==true
    !*/

    void prelu_gradient (
        tensor& grad,
        const tensor& src,
        const tensor& gradient_input,
        const tensor& param,
        tensor& params_grad 
    );
    /*!
        requires
            - have_same_dimensions(grad,src) == true 
            - have_same_dimensions(grad,gradient_input) == true 
            - param.size() == 1
            - params_grad.size() == 1
            - is_same_object(grad, gradient_input) == false
        ensures
            - Recalling that dest is the output of prelu(dest,src,param) let 
              f(src,param) == dot(gradient_input,dest)
            - Then this function computes the gradient of f() with respect to src and
              param.  It assigns the gradient with respect to param to #params_grad and
              adds the gradient with respect to src to #grad.
    !*/

// ----------------------------------------------------------------------------------------

    void leaky_relu (
        tensor& dest,
        const tensor& src,
        const float alpha
    );
    /*!
        requires
            - have_same_dimensions(dest, src) == true
        ensures
            - for all valid i:
                - if (src.host()[i] > 0) then
                    - #dest.host()[i] == src.host()[i]
                - else
                    - #dest.host()[i] == src.host()[i] * alpha
    !*/

    void leaky_relu_gradient (
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input,
        const float alpha
    );
    /*!
        requires
            - have_same_dimensions(dest,gradient_input) == true
            - have_same_dimensions(dest,grad) == true
        ensures
            - Recalling that dest is the output of leaky_relu(dest,SRC) for some SRC tensor,
              let f(SRC) == dot(gradient_input,dest).  Then this function computes the
              gradient of f() with respect to SRC and stores it to grad.  Moreover, if
              is_same_object(grad,gradient_input)==true then the output is assigned to
              grad, replacing its previous contents.  Otherwise the output is added to
              grad.
            - This function supports in-place operation, i.e. having
              is_same_object(grad, gradient_input)==true
    !*/

// ----------------------------------------------------------------------------------------

    void tanh (
        tensor& dest,
        const tensor& src
    );
    /*!
        requires
            - have_same_dimensions(dest, src) == true
        ensures
            - for all valid i:
                - #dest.host()[i] == std::tanh(src.host()[i]) 
            - This function supports in-place operation, i.e. having
              is_same_object(dest, src)==true
    !*/

    void tanh_gradient (
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input
    );
    /*!
        requires
            - have_same_dimensions(dest,gradient_input) == true 
            - have_same_dimensions(dest,grad) == true 
        ensures
            - Recalling that dest is the output of tanh(dest,SRC) for some SRC tensor,
              let f(SRC) == dot(gradient_input,dest).  Then this function computes the
              gradient of f() with respect to SRC and stores it to grad.  Moreover, if
              is_same_object(grad,gradient_input)==true then the output is assigned to
              grad, replacing its previous contents.  Otherwise the output is added to
              grad.
            - This function supports in-place operation, i.e. having
              is_same_object(grad, gradient_input)==true
    !*/

// ----------------------------------------------------------------------------------------

    void clipped_relu (
        tensor& dest,
        const tensor& src,
        const float ceiling
    );
    /*!
        requires
            - have_same_dimensions(dest, src) == true
        ensures
            - for all valid i:
                - #dest.host()[i] == std::min(std::max(src.host()[i], 0), ceiling)
            - This function supports in-place operation, i.e. having
              is_same_object(dest, src)==true
    !*/

    void clipped_relu_gradient (
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input,
        const float ceiling
    );
    /*!
        requires
            - have_same_dimensions(dest,gradient_input) == true
            - have_same_dimensions(dest,grad) == true
        ensures
            - Recalling that dest is the output of clipped_relu(dest,SRC,ceiling) for
              some SRC tensor, let f(SRC) == dot(gradient_input,dest).  Then this
              function computes the gradient of f() with respect to SRC and stores it
              to grad.  Moreover, if is_same_object(grad,gradient_input)==true then the
              output is assigned to grad, replacing its previous contents.  Otherwise
              the output is added to grad.
            - This function supports in-place operation, i.e. having
              is_same_object(grad, gradient_input)==true
    !*/

// ----------------------------------------------------------------------------------------

    void elu (
        tensor& dest,
        const tensor& src,
        const float alpha
    );
    /*!
        requires
            - have_same_dimensions(dest, src) == true
        ensures
            - for all valid i:
                - if (src.host()[i] > 0) then
                    - #dest.host()[i] == src.host()[i]
                - else
                    - #dest.host()[i] == alpha * (std::exp(src.host()[i]) - 1)
            - This function supports in-place operation, i.e. having
              is_same_object(dest, src)==true
    !*/

    void elu_gradient (
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input,
        const float alpha
    );
    /*!
        requires
            - have_same_dimensions(dest,gradient_input) == true
            - have_same_dimensions(dest,grad) == true
        ensures
            - Recalling that dest is the output of elu(dest,SRC) for some SRC tensor,
              let f(SRC) == dot(gradient_input,dest).  Then this function computes the
              gradient of f() with respect to SRC and stores it to grad.  Moreover, if
              is_same_object(grad,gradient_input)==true then the output is assigned to
              grad, replacing its previous contents.  Otherwise the output is added to
              grad.
            - This function supports in-place operation, i.e. having
              is_same_object(grad, gradient_input)==true
    !*/

// ----------------------------------------------------------------------------------------

    void gelu (
        tensor& dest,
        const tensor& src
    );
    /*!
        requires
            - have_same_dimensions(dest, src) == true
        ensures
            - for all valid i:
                - #dest.host()[i] == src.host()[i]/2 * (1 + erf(src.host()[i]/sqrt(2))
            - This function supports in-place operation, i.e. having
              is_same_object(dest, src)==true
    !*/

    void gelu_gradient (
        tensor& grad,
        const tensor& src,
        const tensor& gradient_input
    );
    /*!
        requires
            - have_same_dimensions(src,gradient_input) == true
            - have_same_dimensions(src,grad) == true
        ensures
            - Recalling that dest is the output of gelu(dest,src), let f(src) ==
              dot(gradient_input,dest). Then this function computes the gradient of f() with respect
              to src and stores it to grad.  Moreover, if is_same_object(grad,gradient_input)==true
              then the output is assigned to grad, replacing its previous contents.  Otherwise the
              output is added to grad.
            - This function supports in-place operation, i.e. having
              is_same_object(grad, gradient_input)==true
    !*/

// ----------------------------------------------------------------------------------------

    void smelu (
        tensor& dest,
        const tensor& src,
        const float beta
    );
    /*!
        requires
            - have_same_dimensions(dest, src) == true
            - beta > 0
        ensures
            - for all valid i:
                - if (src.host()[i] > beta) then
                    - #dest.host()[i] == src.host()[i]
                - else if (src.host()[i] < -beta) then
                    - #dest.host()[i] == 0
                - else
                    - #dest.host()[i] == std::pow(src.host()[i] + beta), 2) / (4 * beta)
    !*/

    void smelu_gradient (
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input,
        const float beta
    );
    /*!
        requires
            - have_same_dimensions(dest,gradient_input) == true
            - have_same_dimensions(dest,grad) == true
            - beta > 0
        ensures
            - Recalling that dest is the output of smelu(dest,SRC) for some SRC tensor,
              let f(SRC) == dot(gradient_input,dest).  Then this function computes the
              gradient of f() with respect to SRC and stores it to grad.  Moreover, if
              is_same_object(grad,gradient_input)==true then the output is assigned to
              grad, replacing its previous contents.  Otherwise the output is added to
              grad.
            - This function supports in-place operation, i.e. having
              is_same_object(grad, gradient_input)==true
    !*/

// ----------------------------------------------------------------------------------------

    void silu (
        tensor& dest,
        const tensor& src
    );
    /*!
        requires
            - have_same_dimensions(dest, src) == true
        ensures
            - for all valid i:
                - #dest.host()[i] == src.host()[i] * sigmoid(src.host()[i])
            - This function supports in-place operation, i.e. having
              is_same_object(dest, src)==true
    !*/

    void silu_gradient (
        tensor& grad,
        const tensor& src,
        const tensor& gradient_input
    );
    /*!
        requires
            - have_same_dimensions(src,gradient_input) == true
            - have_same_dimensions(src,grad) == true
        ensures
            - Recalling that dest is the output of silu(dest,src), let f(src) ==
              dot(gradient_input,dest). Then this function computes the gradient of f() with respect
              to src and stores it to grad.  Moreover, if is_same_object(grad,gradient_input)==true
              then the output is assigned to grad, replacing its previous contents.  Otherwise the
              output is added to grad.
            - This function supports in-place operation, i.e. having
              is_same_object(grad, gradient_input)==true
    !*/

// ----------------------------------------------------------------------------------------

    void resize_bilinear (
        tensor& dest,
        long dest_row_stride,
        long dest_channel_stride,
        const tensor& src,
        long src_row_stride,
        long src_channel_stride
    );
    /*!
        requires
            - is_same_object(dest, src)==false
            - dest.num_samples() == src.num_samples()
            - dest.k() == src.k()
        ensures
            - for all valid i,k:  image_plane(dest,i,k) is a copy of image_plane(src,i,k)
              that has been bilinearly interpolated to fit into the shape of
              image_plane(dest,i,k).
            - Instead of supposing the row stride and channel stride in the tensors is
              given by tensor::nc() and tensor::nr()*tensor::nc() respectively, we use the
              provided stride values to transition from one row and channel to the next.
              This is useful in combination with alias_tensor objects since it allows you
              to operate on subwindows in an image.
    !*/

    void resize_bilinear_gradient (
        tensor& grad,
        long grad_row_stride,
        long grad_channel_stride,
        const tensor& gradient_input,
        long gradient_input_row_stride,
        long gradient_input_channel_stride
    );
    /*!
        requires
            - is_same_object(grad, gradient_input)==false
            - gradient_input.num_samples() == grad.num_samples()
            - gradient_input.k() == grad.k()
        ensures
            - Suppose that DEST is the output of resize_bilinear(DEST,SRC) for some SRC
              tensor, let f(SRC) == dot(gradient_input,DEST).  Then this function computes
              the gradient of f() with respect to SRC and adds it to grad.   It should be
              noted that we don't need to know the contents of DEST to compute this
              gradient.  All that matters is that gradient_input have the same dimensions
              as DEST.
            - Instead of supposing the row stride and channel stride in the tensors is
              given by tensor::nc() and tensor::nr()*tensor::nc() respectively, we use the
              provided stride values to transition from one row and channel to the next.
              This is useful in combination with alias_tensor objects since it allows you
              to operate on subwindows in an image.
    !*/

    inline void resize_bilinear (
        tensor& dest,
        const tensor& src
    ) { resize_bilinear(dest, dest.nc(), dest.nr()*dest.nc(), src, src.nc(), src.nr()*src.nc()); }
    /*!
        requires
            - is_same_object(dest, src)==false
            - dest.num_samples() == src.num_samples()
            - dest.k() == src.k()
        ensures
            - for all valid i,k:  image_plane(dest,i,k) is a copy of image_plane(src,i,k)
              that has been bilinearly interpolated to fit into the shape of
              image_plane(dest,i,k).
    !*/

    inline void resize_bilinear_gradient (
        tensor& grad,
        const tensor& gradient_input
    ) { resize_bilinear_gradient(grad, grad.nc(), grad.nr()*grad.nc(), gradient_input, gradient_input.nc(), gradient_input.nr()*gradient_input.nc()); }
    /*!
        requires
            - is_same_object(grad, gradient_input)==false
            - gradient_input.num_samples() == grad.num_samples()
            - gradient_input.k() == grad.k()
        ensures
            - Suppose that DEST is the output of resize_bilinear(DEST,SRC) for some SRC
              tensor, let f(SRC) == dot(gradient_input,DEST).  Then this function computes
              the gradient of f() with respect to SRC and adds it to grad.   It should be
              noted that we don't need to know the contents of DEST to compute this
              gradient.  All that matters is that gradient_input have the same dimensions
              as DEST.
    !*/

// ----------------------------------------------------------------------------------------

    void reorg (
        bool add_to,
        tensor& dest,
        const int row_stride,
        const int col_stride,
        const tensor& src
    );
    /*!
        requires
            - !is_same_object(dest, src)
            - src.nr() % row_stride == 0
            - src.nc() % col_stride == 0
            - dest.num_samples() == src.num_samples()
            - dest.k() == src.k() * row_stride * col_stride
            - dest.nr() == src.nr() / row_stride
            - dest.nc() == src.nc() / col_stride
        ensures
            - Reorganizes the spatial resolution of src into channel information in dest, effectively
              shifting spatial data into the channel dimension based on the specified strides.
            - If add_to is false:
                - Each element in dest is set to the corresponding reorganized value from src.
            - If add_to is true:
                - Each element in dest is incremented by the corresponding reorganized value from src.
            - Specifically, for all n, k, r, c in dest:
                - If add_to is false:
                    dest.host[tensor_index(dest, n, k, r, c)] =
                        src.host[tensor_index(src,
                                            n,
                                            k % src.k(),
                                            r * row_stride + (k / src.k()) / col_stride,
                                            c * col_stride + (k / src.k()) % col_stride)];
                - If add_to is true:
                    dest.host[tensor_index(dest, n, k, r, c)] +=
                        src.host[tensor_index(src,
                                            n,
                                            k % src.k(),
                                            r * row_stride + (k / src.k()) / col_stride,
                                            c * col_stride + (k / src.k()) % col_stride)];
    !*/

    void reorg_gradient (
        bool add_to,
        tensor& grad,
        const int row_stride,
        const int col_stride,
        const tensor& gradient_input
    );
    /*!
        requires
            - !is_same_object(grad, gradient_input)
            - gradient_input.nr() % row_stride == 0
            - gradient_input.nc() % col_stride == 0
            - grad.num_samples() == gradient_input.num_samples()
            - grad.k() == gradient_input.k() / row_stride / col_stride
            - grad.nr() == gradient_input.nr() * row_stride
            - grad.nc() == gradient_input.nc() * col_stride
        ensures
            - Computes the gradient of the function f(SRC) = DEST, where DEST is the result of
              reorg(DEST, row_stride, col_stride, SRC).
            - If add_to is false:
                - Each element in grad is set to the corresponding gradient value.
            - If add_to is true:
                - Each element in grad is incremented by the corresponding gradient value.
            - Specifically, for all n, k, r, c in grad:
                - If add_to is false:
                    grad.host[tensor_index(grad, n, k, r, c)] =
                        gradient_input.host[tensor_index(gradient_input,
                                                        n,
                                                        (k*row_stride*col_stride) + (r%row_stride)*col_stride + c%col_stride,
                                                        r/row_stride,
                                                        c/col_stride)];
                - If add_to is true:
                    grad.host[tensor_index(grad, n, k, r, c)] +=
                        gradient_input.host[tensor_index(gradient_input,
                                                        n,
                                                        (k*row_stride*col_stride) + (r%row_stride)*col_stride + c%col_stride,
                                                        r/row_stride,
                                                        c/col_stride)];
            - This function effectively reverses the reorg operation, distributing gradients
              from the channel dimension of gradient_input to the spatial dimensions of grad.
    !*/

// ----------------------------------------------------------------------------------------

    void embeddings(
        resizable_tensor& dest,
        const tensor& src,
        const tensor& embs
    );
    /*!
        requires
            - src.nr() > 0
            - embs.num_samples() > 0
            - embs.k() > 0
            - embs.nr() == 1
            - embs.nc() == 1
            - dest.num_samples() == src.num_samples()
            - dest.k() == src.k()
            - dest.nr() == src.nr()
            - dest.nc() == embs.k()
        ensures
            - Projects tokens from the input tensor `src` into embeddings stored in `embs`.
            - The resulting embeddings are stored in the `dest` tensor.
            - For all valid s (0 <= s < dest.num_samples()),
                        k (0 <= k < dest.k()),
                        r (0 <= r < dest.nr()),
                        c (0 <= c < dest.nc()):
                - Let token_idx = static_cast<unsigned long>(src(s,k,r,0))
                - If token_idx < embs.num_samples():
                    - #dest(s,k,r,c) = embs(token_idx, c, 0, 0)
                - Else:
                    - #dest(s,k,r,c) = 0
            - The function iterates over all elements of src and populates dest accordingly.
            - If a token index in src is out of range (>= embs.num_samples()),
              the corresponding embedding in dest is filled with 0's.
    */

    void embeddings_gradient(
        const tensor& prev,
        const tensor& gradient_input,
        tensor& grads,
        const tensor& freqs,
        float learning_rate,
        bool scale
    );
    /*!
        requires
            - prev.nr() > 0
            - gradient_input.num_samples() == prev.num_samples()
            - gradient_input.k() == prev.k()
            - gradient_input.nr() == prev.nr()
            - gradient_input.nc() == grads.k()
            - grads.num_samples() > 0
            - grads.k() > 0
            - grads.nr() == 1
            - grads.nc() == 1
            - freqs.num_samples() == grads.num_samples()
            - freqs.k() == 1
            - freqs.nr() == 1
            - freqs.nc() == 1
            - freqs[t] > 1 for each token index t that prev holds more than once, since the CUDA
              implementation updates the rows of the other tokens without atomic operations.
        ensures
            - Updates the `grads` tensor based on the gradients in `gradient_input`.
            - For each sample s, channel k, and row r in prev:
                - Retrieves the token index from prev[s,k,r,0]
                - If the token index is valid (< grads.num_samples()):
                    - If scale is true:
                        - Computes a frequency scale factor based on freqs[token_idx]
                        - The scale factor is min(0.15, max(1.0 / freqs[token_idx], 1.0))
                    - For each column c in gradient_input:
                        - Updates grads[token_idx, c] -= gradient_input[s,k,r,c] * learning_rate * freq_scale
            - The updates of the rows whose frequency is above 1 are performed atomically, so that the
              gradients of all the positions holding the same token add up.
            - The function is thread-safe and processes samples in parallel.
    */

// ----------------------------------------------------------------------------------------

    void puzzle_embeddings(
        resizable_tensor& dest,
        const tensor& tokens,
        const tensor& token_table,
        const tensor& puzzle_table,
        float scale
    );
    /*!
        requires
            - tokens.nc() == 1
            - token_table.num_samples() > 0
            - token_table.nr() == 1 && token_table.nc() == 1
            - puzzle_table.size() == 0 or (puzzle_table.k() == token_table.k() and
              puzzle_table.nr() == 1 and puzzle_table.nc() == 1)
            - dest.num_samples() == tokens.num_samples()
            - dest.k() == tokens.k()
            - dest.nr() == tokens.nr()
            - dest.nc() == token_table.k()
        ensures
            - Let V == token_table.num_samples() and P == puzzle_table.num_samples(), or 0
              when puzzle_table is empty.
            - Every position of tokens holds an index t into two tables laid end to end: the
              tokens below V, and the puzzle identifiers from V on. For each position:
                - if t < V, its row of dest is scale * token_table(t)
                - if V <= t < V + P, its row of dest is scale * puzzle_table(t - V)
                - otherwise its row of dest is zero.
    !*/

    void puzzle_embeddings_gradient(
        const tensor& tokens,
        const tensor& gradient_input,
        tensor& token_grad,
        tensor& puzzle_table,
        float scale,
        float puzzle_rate,
        float puzzle_decay
    );
    /*!
        requires
            - tokens.nc() == 1
            - gradient_input.num_samples() == tokens.num_samples()
            - gradient_input.k() == tokens.k()
            - gradient_input.nr() == tokens.nr()
            - gradient_input.nc() == token_grad.k()
            - token_grad.num_samples() > 0
            - token_grad.nr() == 1 && token_grad.nc() == 1
            - puzzle_table.size() == 0 or puzzle_table.k() == token_grad.k()
            - puzzle_rate >= 0 && puzzle_decay >= 0
        ensures
            - With V and P as in puzzle_embeddings(), and the gradient of each position read
              from the matching row of gradient_input:
            - #token_grad(r) == scale times the sum of the gradients of the positions
              holding r, for every r < V, and zero for a row no position holds.
            - Every puzzle row p some position names, V + p, is updated in place by sign
              descent with decoupled decay:
                #puzzle_table(p) == puzzle_table(p) * (1 - puzzle_rate * puzzle_decay)
                                    - puzzle_rate * sign(g)
              where g is the sum of the gradients of every position naming p, and sign(0)
              is 0. Several positions naming the same row contribute one step, taken on
              their summed gradient.
            - Rows no position names are left unchanged, decay included.
            - No gradient is produced for tokens itself.
    !*/

// ----------------------------------------------------------------------------------------

    void repeat_channels(
        tensor& dest,
        const tensor& src,
        long repeat_factor
    );
    /*!
        requires
            - repeat_factor >= 1
            - dest.num_samples() == src.num_samples()
            - dest.k() == src.k() * repeat_factor
            - dest.nr() == src.nr()
            - dest.nc() == src.nc()
        ensures
            - Replicates each channel (k dimension) of src repeat_factor times into dest.
            - For each sample n, source channel c, and repeat index r:
                dest(n, c * repeat_factor + r, :, :) = src(n, c, :, :)
            - If repeat_factor == 1, equivalent to copy_tensor(false, dest, 0, src, 0, src.k())
    !*/

    void accumulate_repeated_channels(
        tensor& dest,
        const tensor& src,
        long repeat_factor
    );
    /*!
        requires
            - repeat_factor >= 1
            - dest.num_samples() == src.num_samples()
            - src.k() == dest.k() * repeat_factor
            - dest.nr() == src.nr()
            - dest.nc() == src.nc()
        ensures
            - Accumulates (adds) groups of repeat_factor channels from src into dest.
            - For each sample n and destination channel c:
                dest(n, c, :, :) += sum_{r=0}^{repeat_factor-1} src(n, c * repeat_factor + r, :, :)
            - Note: this ACCUMULATES into dest (does not zero it first).
            - If repeat_factor == 1, equivalent to copy_tensor(true, dest, 0, src, 0, src.k())
    !*/

// ----------------------------------------------------------------------------------------

    class multi_device_tensor_averager
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                This object is a tool for very quickly averaging a bunch of tensors
                together.
        !*/
    public:

        multi_device_tensor_averager(const multi_device_tensor_averager&) = delete;
        multi_device_tensor_averager& operator=(const multi_device_tensor_averager&) = delete;

        multi_device_tensor_averager() = default;

        void set(
            std::vector<tensor*> items
        )
        /*!
            requires
                - All the tensors in items are the same size
            ensures
                - When you call average() we will average the tensors in items.
                - It's important that the tensors already be allocated to their devices
                  before you call set().  This is because set() will setup the types of
                  between device transfers now and use them when you call average().  
        !*/
        {
            using namespace ::dlib::cuda;
            accessible_groups.clear();
            epa.clear();
            if (items.size() < 1)
                return;

            scale = 1.f/items.size();

            // split item into groups of accessible devices
            std::vector<tensor*> group, unused;
            while(items.size() > 0)
            {
                group.push_back(items[0]);
                for(size_t i = 1; i < items.size(); ++i)
                {
                    if (can_access_peer(*items[0], *items[i]))
                        group.push_back(items[i]);
                    else
                        unused.push_back(items[i]);
                }
                accessible_groups.push_back(group);
                unused.swap(items);
                unused.clear();
                group.clear();
            }
            for (auto&& g : accessible_groups)
            {
                for (size_t i = 1; i < g.size(); ++i)
                {
                    epa.emplace_back(new enable_peer_access(*g[0], *g[i]));
                }
            }
        }

        size_t num_device_groups(
        ) const { return accessible_groups.size(); }
        /*!
            ensures
                - The devices given to set() are grouped together when they can directly
                  access each other using GPUDirect.  This function returns the number of
                  such groups.  For example, if all devices can directly access each other
                  then the number of groups is 1.
        !*/

        void average()
        /*!
            requires
                - All the devices have stopped writing to the tensors given to set().  So
                  you should probably call cudaDeviceSynchronize() on each of the relevant
                  devices before calling average().
            ensures
                - Computes the average of all the tensors given to set() and then sets them
                  all equal to the average.
        !*/
        {
            using namespace ::dlib::cuda;


            // First we average things within each group
            for (auto&& g : accessible_groups)
            {
                raii_set_device set_dev(*g[0]);
                if (g.size() == 1)
                    tt::affine_transform(*g[0], *g[0], scale);
                else 
                    tt::affine_transform(*g[0], *g[0], *g[1], scale, scale);

                for (size_t i = 2; i < g.size(); ++i)
                    tt::affine_transform(*g[0], *g[0], *g[i], 1, scale);
            }

            if (accessible_groups.size() > 1)
            {
                tensor& total_avg = *accessible_groups[0][0];
                raii_set_device set_dev(total_avg);
                accum_buffer.copy_size(total_avg);
                // now we need to average things across groups
                for (size_t i = 1; i < accessible_groups.size(); ++i)
                {
                    memcpy(accum_buffer, *accessible_groups[i][0]);
                    tt::add(total_avg, total_avg, accum_buffer);
                }

                // Now total_avg has the final average in it.  So we need to send
                // copies of it back to each of the groups.
                for (size_t i = 1; i < accessible_groups.size(); ++i)
                {
                    memcpy(*accessible_groups[i][0], total_avg);
                }
            }


            // Now propagate averages back out to each element using point to point
            // communication inside a group.
            for (auto&& g : accessible_groups)
            {
                raii_set_device set_dev(*g[0]);
                for (size_t i = 1; i < g.size(); ++i)
                    memcpy(*g[i], *g[0]); 
            }
        }

    private:
        std::vector<std::unique_ptr<::dlib::cuda::enable_peer_access>> epa;
        std::vector<std::vector<tensor*>> accessible_groups;
        float scale;

        resizable_tensor accum_buffer;
    };

// ----------------------------------------------------------------------------------------

    void copy_tensor(
            bool add_to,
            tensor& dest,
            size_t dest_k_offset,
            const tensor& src,
            size_t src_k_offset,
            size_t count_k
    );
    /*!
        requires
            - dest.nc() == src.nc()
            - dest.nr() == src.nr()
            - dest.num_samples() == src.num_samples()
            - dest.k() - dest_k_offset >= count_k
            - src.k() - src_k_offset >= count_k
            - is_same_object(dest,src) == false
            - The memory areas of src and dest do not overlap.
        ensures
            - if (add_to) then
                - performs: dest[i, k + dest_k_offset, r, c] += src[i, k + src_k_offset, r, c], where k in [0..count_k]
                  i.e., adds content of each sample from src in to corresponding place of sample at dest.
            - else
                - performs: dest[i, k + dest_k_offset, r, c]  = src[i, k + src_k_offset, r, c], where k in [0..count_k]
                  i.e., copies content of each sample from src in to corresponding place of sample at dest.
    !*/

// ----------------------------------------------------------------------------------------

    void copy_tensor(
        bool add_to,
        tensor& dest,
        size_t dk, size_t dnr, size_t dnc,
        const tensor& src,
        size_t sk, size_t snr, size_t snc,
        size_t k, size_t nr, size_t nc
    );
    /*!
        requires
            - dest.num_samples() == src.num_samples()
            - dest.k() - dk >= k
            - dest.nr() - dnr >= nr
            - dest.nc() - dnc >= nc
            - src.k() - sk >= k
            - src.nr() - snr >= nr
            - src.nc() - snc >= nc
            - is_same_object(dest,src) == false
            - The memory areas of src and dest do not overlap.
        ensures
            - if (add_to) then
                - performs: dest[i, j + dk, r + dnr, c + dnc] += src[i, j + sk, r + snr, c + snc], where j in [0..k],
                  r in [0..nr] and c in [0..nc]
                  i.e., adds content of each sample from src in to corresponding place of sample at dest.
            - else
                - performs: dest[i, j + dk, r + dnr, c + dnc]  = src[i, j + sk, r + snr, c +snc], where j in [0..k],
                  r in [0..nr] and c in [0..nc]
                  i.e., copies content of each sample from src in to corresponding place of sample at dest.
    !*/

// ----------------------------------------------------------------------------------------

    void transpose(
        bool add_to,
        tensor& dest,
        const tensor& src
    );
    /*!
        requires
            - is_same_object(dest, src) == false
            - dest.num_samples() == src.num_samples()
            - dest.k() == src.k()
            - dest.nr() == src.nc()
            - dest.nc() == src.nr()            
        ensures
            - Performs a transpose operation on the nr() x nc() matrices within src.
            - If (add_to) is false:
                - The result is stored in dest, overwriting its previous contents.
                - For all valid n, k, r, c:
                    - #dest(n,k,c,r) == src(n,k,r,c)
            - If (add_to) is true:
                - The result is added to the existing contents of dest.
                - For all valid n, k, r, c:
                    - #dest(n,k,c,r) == dest(n,k,c,r) + src(n,k,r,c)
    !*/

// ----------------------------------------------------------------------------------------

    // ACT (Adaptive Computation Time) operations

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
    );
    /*!
        requires
            - batch_size > 0
            - seq_len > 0
            - num_channels > 0
            - feature_dim > 0
            - state.num_samples() == batch_size
            - state.k() == num_channels
            - state.nr() == seq_len
            - state.nc() == feature_dim
            - halt_params.size() == feature_dim + 1
            - logits.size() == batch_size * seq_len
            - halt_probs.size() == batch_size * seq_len
            - active_mask.size() == batch_size * seq_len
        ensures
            - Computes halting logits and probabilities for Adaptive Computation Time
            - For each active position pos (where active_mask[pos] >= 0.5):
                - logits[pos] = b_halt + sum over channels and features of:
                    W_halt[f] * state[pos,c,f] / num_channels
                - halt_probs[pos] = sigmoid(logits[pos])
            - For inactive positions (active_mask[pos] < 0.5):
                - logits[pos] and halt_probs[pos] are set to 0
            - halt_params contains W_halt (first feature_dim elements) and b_halt (last element)
            - batch_size: number of samples in the batch
            - seq_len: sequence length (number of positions per sample)
            - num_channels: number of feature channels (k dimension)
            - feature_dim: feature dimension per position (nc dimension)
    !*/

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
    );
    /*!
        requires
            - batch_size > 0
            - seq_len > 0
            - num_channels > 0
            - feature_dim > 0
            - current_step >= 0
            - grad_params.size() == feature_dim + 1
            - grad_state.size() == batch_size * num_channels * seq_len * feature_dim
            - gradient_input.size() == grad_state.size()
            - state.num_samples() == batch_size
            - state.k() == num_channels
            - state.nr() == seq_len
            - state.nc() == feature_dim
            - halt_probs.size() == batch_size * seq_len
            - halt_params.size() == feature_dim + 1
            - active_mask.size() == batch_size * seq_len
            - n_steps.size() == batch_size * seq_len
            - final_state.size() == state.size()
        ensures
            - Computes gradients for halting parameters in Adaptive Computation Time backward pass
            - For each active position pos where:
                - active_mask[pos] >= 0.5
                - current_step < n_steps[pos]
                - current_step != n_steps[pos] - 1 (not the final step)
            - Computes:
                - diff_term = sum of gradient_input * (state - final_state)
                - grad_h = diff_term - ponder_penalty (if not gradient_check_mode)
                - grad_logit = grad_h * sigmoid_gradient(halt_probs[pos])
            - Accumulates into grad_params:
                - grad_W_halt[f] += grad_logit * state[pos,c,f] / num_channels
                - grad_b_halt += grad_logit
            - Accumulates into grad_state:
                - grad_state[pos,c,f] += grad_logit * W_halt[f] / num_channels
            - gradient_check_mode: when true, skips ponder_penalty and threshold checks
            - ponder_penalty: regularization term to encourage early halting
    !*/

    void accumulate_weighted_state(
        tensor& output,
        const tensor& state,
        const tensor& weights,
        const tensor& active_mask,
        long batch_size,
        long seq_len,
        long num_channels,
        long feature_dim
    );
    /*!
        requires
            - batch_size > 0
            - seq_len > 0
            - num_channels > 0
            - feature_dim > 0
            - output.size() == state.size()
            - output.num_samples() == batch_size
            - output.k() == num_channels
            - output.nr() == seq_len
            - output.nc() == feature_dim
            - state.num_samples() == batch_size
            - state.k() == num_channels
            - state.nr() == seq_len
            - state.nc() == feature_dim
            - weights.size() == batch_size * seq_len
            - active_mask.size() == batch_size * seq_len
        ensures
            - Accumulates weighted state into output for Adaptive Computation Time.
            - For each position pos in [0, batch_size * seq_len):
                - If active_mask[pos] >= 0.5 (position is active):
                    - For all channels c and features f at this position:
                        - output[pos,c,f] += weights[pos] * state[pos,c,f]
                - If active_mask[pos] < 0.5 (position is inactive):
                    - No accumulation is performed for this position.
            - This function is used during the ACT forward pass to accumulate
              the weighted sum of intermediate states.
            - batch_size: number of samples in the batch
            - seq_len: sequence length (number of positions per sample)
            - num_channels: number of feature channels (k dimension)
            - feature_dim: feature dimension per position (nc dimension)
    !*/

    void apply_act_depth_scaling(
        tensor& gradients,
        const tensor& n_steps,
        long batch_size,
        long seq_len,
        long num_channels,
        long feature_dim,
        long max_steps
    );
    /*!
        requires
            - max_steps > 0
            - batch_size > 0
            - seq_len > 0
            - num_channels > 0
            - feature_dim > 0
            - gradients.num_samples() == batch_size
            - gradients.k() == num_channels
            - gradients.nr() == seq_len
            - gradients.nc() == feature_dim
            - n_steps.size() == batch_size * seq_len
        ensures
            - Applies depth-dependent gradient scaling for Adaptive Computation Time
            - For each position pos in [0, batch_size * seq_len):
                - scale = 1.0 / (1.0 + 0.1 * n_steps[pos] / max_steps)
                - All gradient values at this position are multiplied by scale
            - This scaling helps stabilize training by reducing gradients for
              positions that required more computation steps.
            - batch_size: number of samples in the batch
            - seq_len: sequence length (number of positions per sample)
            - num_channels: number of feature channels (k dimension)
            - feature_dim: feature dimension per position (nc dimension)
            - max_steps: maximum allowed computation steps in ACT
    !*/

// ----------------------------------------------------------------------------------------

// ----------------------------------------------------------------------------------------

    void broadcast_row (
        tensor& dest,
        const tensor& row
    );
    /*!
        requires
            - row.size() == dest.nc()
            - dest.size() % dest.nc() == 0
        ensures
            - Writes row across every position of dest, so that for every sample n,
              channel k, and row r: dest(n,k,r,c) == row(c) for all c.
            - Performs the write where dest already lives. A recurrent layer that resets
              its state at every forward would otherwise pull the whole state back to the
              host, write it there and leave the device copy stale, which costs the link
              a full state tensor per step and says nothing about the model.
    !*/

// ----------------------------------------------------------------------------------------

    void act_mark_active(
        tensor& active_mask,
        tensor& active_count,
        const tensor& cumulative_halting,
        float halt_threshold
    );
    /*!
        requires
            - active_mask.size() == cumulative_halting.size()
            - active_count.size() == 1
            - 0 < halt_threshold <= 1
        ensures
            - For each position pos, #active_mask.host()[pos] == 1 when the position has not
              yet reached the halting threshold, and 0 otherwise.
            - #active_count.host()[0] == the number of positions still running.
            - The count is what lets the caller leave the step loop early. Reading it is the
              only place in an ACT forward pass where the host has to wait for the device,
              and it moves four bytes rather than a step's worth of state.
    !*/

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
    );
    /*!
        requires
            - cumulative_halting, remainders, n_steps, step_weights, halt_probs and
              active_mask all have the same size
            - 0 <= step < max_steps
            - 0 < halt_threshold <= 1
        ensures
            - Advances the halting state machine of Graves (2016) by one step, for every
              position independently, leaving positions that have already halted untouched.
            - For an active position with halting probability h:
                - if the accumulated probability would reach the threshold, or this is the
                  last step, the position halts: it takes the remainder as its weight, its
                  step count is recorded, and its accumulation is pinned at the threshold,
                - otherwise it continues: h becomes its weight, the accumulation grows by h
                  and the remainder shrinks by h.
            - This is the whole of the ACT control logic. It is a per-position update with
              no dependency between positions, which is why it belongs on the device rather
              than in a host loop reading a tensor the device has just written.
    !*/

    void act_gather_final_state(
        tensor& final_state,
        const tensor& step_state,
        const tensor& n_steps,
        long step,
        long batch_size,
        long seq_len,
        long num_channels,
        long feature_dim
    );
    /*!
        requires
            - final_state and step_state have identical dimensions
            - n_steps.size() == batch_size * seq_len
        ensures
            - Copies into final_state the slice of step_state belonging to every position
              that halted at this step, and leaves the other positions alone.
            - Called once per step, it assembles the state each position ended on without
              any position index ever reaching the host.
    !*/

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
    );
    /*!
        requires
            - grad_state and gradient_input have identical dimensions
            - step_weights, active_mask and n_steps have size batch_size * seq_len
        ensures
            - For every position that was active at this step and had not yet halted,
              accumulates the halting weight times the incoming gradient into grad_state.
            - This is the term by which the weighted output of ACT reaches the state of a
              given step.
    !*/

    void apply_rotary_positional_embedding(
        bool is_backward,
        resizable_tensor& data,
        const resizable_tensor& cos_cache,
        const resizable_tensor& sin_cache
    );
    /*!
        requires
            - data.nr() == cos_cache.nr()
            - data.nr() == sin_cache.nr()
            - cos_cache.nc() == data.nc() / 2
            - sin_cache.nc() == data.nc() / 2
            - cos_cache.num_samples() == 1
            - cos_cache.k() == 1
            - sin_cache.num_samples() == 1
            - sin_cache.k() == 1
            - data.nc() >= 2
        ensures
            - Applies rotary positional embeddings (RoPE) to the input tensor
            - data is modified in-place with the rotation applied pairwise to dimensions
            - For each position pos and dimension pair (i, i+1):
                if (!is_backward):
                    // Forward rotation (encoding)
                    data[pos,i]   = data[pos,i] * cos_cache[pos,i/2] - data[pos,i+1] * sin_cache[pos,i/2]
                    data[pos,i+1] = data[pos,i] * sin_cache[pos,i/2] + data[pos,i+1] * cos_cache[pos,i/2]
                else:
                    // Backward rotation (decoding, inverse transformation for gradients)
                    data[pos,i]   = data[pos,i] * cos_cache[pos,i/2] + data[pos,i+1] * sin_cache[pos,i/2]
                    data[pos,i+1] = -data[pos,i] * sin_cache[pos,i/2] + data[pos,i+1] * cos_cache[pos,i/2]
        !*/

// ----------------------------------------------------------------------------------------

    void split_heads(bool add_to, tensor& dst, const tensor& src);
    /*!
        Multi-head split: reinterprets a flat tensor [B, 1, N, NHEADS*HDIM] as a
        canonical multi-head tensor [B, NHEADS, N, HDIM] by physically reordering
        the data. Each new "head" channel h holds the slice [h*HDIM : (h+1)*HDIM)
        from the source's nc dimension.

        Concretely:
            dst[b, h, n, d] = src[b, 0, n, h*HDIM + d]    if add_to is false
            dst[b, h, n, d] += src[b, 0, n, h*HDIM + d]   if add_to is true

        Constraints:
            - src.k() == 1
            - src.nc() == dst.k() * dst.nc()
            - dst.num_samples() == src.num_samples()
            - dst.nr() == src.nr()
    !*/

    void merge_heads(bool add_to, tensor& dst, const tensor& src);
    /*!
        Inverse of split_heads: gathers a multi-head tensor [B, NHEADS, N, HDIM]
        back into a flat tensor [B, 1, N, NHEADS*HDIM]. This is exactly the
        gradient operation of split_heads.

        dst[b, 0, n, h*HDIM + d] = src[b, h, n, d]    if add_to is false
        dst[b, 0, n, h*HDIM + d] += src[b, h, n, d]   if add_to is true

        Constraints:
            - dst.k() == 1
            - dst.nc() == src.k() * src.nc()
            - dst.num_samples() == src.num_samples()
            - dst.nr() == src.nr()
    !*/

// ----------------------------------------------------------------------------------------

    void geodesic_update(
        tensor& x,
        const tensor& g,
        float scale,
        float bias,
        long depth
    );
    /*!
        requires
            - have_same_dimensions(x, g) == true
            - depth > 0
            - x and g are distinct objects
        ensures
            - The residual update of the decoders that keep their hidden states on a sphere
              instead of normalizing them (the hybrid decoders of the olala family).  x holds
              rows of x.nc() values, x.size()/x.nc() of them, and g the output of a block for
              each row.  Each row x turns towards the part of its row g that is tangent to
              it, by an angle that grows with the size of that part:
                t = g - (dot(x,g)/max(dot(x,x), 1e-12))*x
                theta = min(|t|/max(|x|, 1e-6), pi/4)
                theta = min((theta*scale + bias)/depth, pi/4)
                x = x*cos(theta) + (t/max(|t|, 1e-8))*max(|x|, 1e-6)*sin(theta)
              A row keeps its length when t is not null.  depth is the rank of the block in
              the network, from 1: the deeper blocks turn their rows less.
            - The sums run in double precision, the rows of g being allowed values far
              beyond those of x.
    !*/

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
    );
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
    );
    /*!
        requires
            - The sizes of the tensors give the geometry of the layer: N == norms.size()/2
              values in the state of a channel, N even; H == misc.size()/2 heads;
              R == bias.size()/(2*N*H) inputs and outputs of a state; P == mo.size()/(H*R)
              channels in a head; S == dyn.size()/(B*T) - 2*R*N rotated pairs, 0 <= S <= N/2;
              Z == H*S + H*P*N + H*R*N + H*P values in the state of a sequence;
              B == state.size()/Z sequences of T tokens, B > 0 and T > 0.
            - bias.size() == 2*H*R*N, mxz.size() == 2*H*R*P, mo.size() == H*R*P
            - in.size() == B*T*H*(2*P + 3), dyn.size() == B*T*(2*R*N + S),
              out.size() == B*T*H*P and state.size() == B*Z
            - chunk >= 0
            - With CUDA, R <= 8, S <= 256, P <= 1024 and 2*R + 2*S + 3*R*N <= 11264.
        ensures
            - B sequences of T tokens, each in their order, through a Mamba-3 layer with
              several inputs and outputs (Gu and Dao's state space layers in their third
              version, as the olala family computes them), between the two projections of
              the layer.  The sequences follow one another in in, dyn, out and state.  A call
              with T tokens gives what T calls with one token each give; on a device it is
              one launch, the tokens of a prompt costing no launch each.  On a processor
              that runs the kernels of avx2_kernels.h, the channels of a head go through
              avx2::kernels::mamba3_channels().
              For each token, in holds, for each head, a gate and an input for each of its
              P channels, then a step, a decay and a trapezoid weight; dyn holds R input
              rows and R output rows of N values, shared by the heads, then S turns; out
              receives the P outputs of each head.  The constants of the layer come packed
              as the files of that family store them: norms holds the weights of the
              normalization of the input rows then of the output rows (2 x N); bias the
              biases of the input rows then of the output rows of each head (H x 2R x N);
              misc the bias of the steps then the direct weights of the heads (2 x H); mxz
              the factors of the inputs then of the gates (H x 2R x P); mo the factors of
              the outputs (H x R x P).
            - For head h, with dt = softplus(step + misc[0][h]), A = min(-softplus(decay),
              -1e-4), w = sigmoid(trapezoid weight), alpha = exp(A*dt), beta = (1-w)*dt*alpha
              and gamma = w*dt:
                - the angles of the head advance by tanh(turn)*pi*dt and stay within one turn;
                - each input row k[r] and output row q[r] is its row of dyn divided by its
                  root mean square (eps added to the mean of the squares), multiplied by
                  the weights of norms, plus its bias, its pairs (i, i + N/2), i < S, turned
                  by the angles of the head;
                - the state s of channel p, whose input is x, becomes
                    s = alpha*s + sum over r of (gamma*x*mx[r][p]*k[r]
                                                + beta*x'*mx[r][p]*k'[r])
                  x' and k' being the input and the input rows of the previous token (the
                  trapezoid rule), null for the first one;
                - out[h][p] = sum over r of silu(gate*mz[r][p]) * (dot(s, q[r])
                              + misc[1][h]*x*mx[r][p]) * mo[h][r][p]
            - The state of a sequence holds what it keeps of the layer, in this order: the
              angles (H x S), the states of the channels (H x P x N), then the input rows
              (H x R x N) and the inputs (H x P) of the last token.  A state of zeros starts a
              sequence.
            - With chunk > 0 (second form), #checkpoints holds the state of each sequence at
              the start of every run of chunk tokens, the first being the state the call
              started from: #checkpoints.num_samples() == B,
              #checkpoints.k() == (T + chunk - 1)/chunk, #checkpoints.nr() == 1 and
              #checkpoints.nc() == Z.  mamba3_step_gradient() needs them.  With chunk == 0,
              checkpoints is unchanged.
    !*/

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
    );
    /*!
        requires
            - chunk > 0, and checkpoints is what mamba3_step() gave with chunk, in, dyn,
              norms, bias, misc, mxz, mo and eps: B == checkpoints.num_samples() sequences.
            - gradient_input.size() == B*T*H*P, the size of the out of that call.
            - in_grad.size() == in.size(), dyn_grad.size() == dyn.size(), and each gradient of
              a constant has the size of that constant.
            - The gradients are distinct from one another and from the other tensors.
            - With CUDA, the limits of mamba3_step(), and
              12*R*N + 3*P*R + 4*S + 2*N + 4*R + 4 <= 11264.
        ensures
            - Let f(in, dyn, norms, bias, misc, mxz, mo) == dot(gradient_input, out), out being
              what mamba3_step() gives from the first checkpoint of each sequence.  This
              function assigns the gradients of f with respect to in, dyn, norms, bias, misc,
              mxz and mo to in_grad, dyn_grad, norms_grad, bias_grad, misc_grad, mxz_grad and
              mo_grad.
            - The states the sequences started from are constants: no gradient reaches them.
            - Each run of chunk tokens is computed again from its checkpoint, its states kept
              meanwhile: the memory this takes grows with chunk, the memory of the
              checkpoints with T/chunk.
    !*/

// ----------------------------------------------------------------------------------------

    void geodesic_update(
        tensor& x,
        const tensor& g,
        const tensor& params,
        long depth
    );
    /*!
        requires
            - params.size() == 2
            - the requirements of the form above
        ensures
            - performs geodesic_update(x, g, params[0], params[1], depth), the scale and the bias
              read where params lies: with CUDA the kernel reads them on the device, and a
              trained layer, whose parameters the solver moves there, calls it without a
              transfer.
    !*/

    void geodesic_update_gradient(
        tensor& x_grad,
        tensor& g_grad,
        tensor& params_grad,
        const tensor& gradient_input,
        const tensor& x,
        const tensor& g,
        const tensor& params,
        long depth
    );
    /*!
        requires
            - x, g, gradient_input, x_grad and g_grad have the same dimensions
            - params.size() == params_grad.size() == 2
            - depth > 0
            - x_grad, g_grad and params_grad are distinct from one another and from the other
              tensors
        ensures
            - x and g are what a call of geodesic_update(x, g, params, depth) read, x before the
              call.  Let f(x, g, params) == dot(gradient_input, #x) for the #x of that call.
              This function adds the gradients of f with respect to x and g to x_grad and
              g_grad, and assigns its gradient with respect to params, the scale then the bias,
              to params_grad.
            - A bound of the angle that is reached passes no gradient to what it bounds.
            - The sums run in double precision, as in geodesic_update().
    !*/

// ----------------------------------------------------------------------------------------

    void tensor_products (
        tensor& out,
        const tensor& a,
        const tensor& b,
        long heads,
        long rank,
        float scale
    );
    /*!
        requires
            - heads > 0, rank > 0
            - a.size() == n*heads*rank for some n > 0, and b.size() == n*rank*w for some w > 0
            - out.size() == n*heads*w
            - out is distinct from a and b
        ensures
            - The keys or the values of a tensor product attention (Zhang et al., the attention
              layers of the hybrid decoders of the olala family): for each of the n rows, the
              heads x rank factors of a times the rank x w factors of b,
                #out[r][h][e] == scale * sum over j < rank of a[r][h][j] * b[r][j][e]
              the rows one after the other in each tensor.
    !*/

    void tensor_products_gradient (
        tensor& a_grad,
        tensor& b_grad,
        const tensor& gradient_input,
        const tensor& a,
        const tensor& b,
        long heads,
        long rank,
        float scale
    );
    /*!
        requires
            - a, b, heads, rank and scale as for tensor_products(), gradient_input of the size of
              its out
            - have_same_dimensions(a_grad, a) and have_same_dimensions(b_grad, b), a_grad and
              b_grad distinct from each other and from the other tensors
        ensures
            - Let f(a, b) == dot(gradient_input, out) for the out of tensor_products().  This
              function assigns the gradients of f with respect to a and b to #a_grad and
              #b_grad.
    !*/

    void token_shift (
        tensor& out,
        const tensor& raw,
        const tensor& alpha,
        const tensor& starts
    );
    /*!
        requires
            - raw.k() == 1: B == raw.num_samples() sequences of T == raw.nr() tokens of
              raw.nc() values, G*w of them for G == alpha.nc() heads of some width w
            - alpha.num_samples() == B, alpha.k() == 1, alpha.nr() == T, alpha.nc() divides
              raw.nc()
            - starts.size() == B, each of its values a whole number of [0, T]
            - have_same_dimensions(out, raw), out distinct from raw, alpha and starts
        ensures
            - The token shift of the keys and the values of the attention layers of the hybrid
              decoders of the olala family: a token leans on the previous one in the share alpha
              of its head,
                #out(b,t,h,e) == alpha(b,t,h)*raw(b,t-1,h,e) + (1 - alpha(b,t,h))*raw(b,t,h,e)
              for t > starts[b], and #out(b,t,h,e) == raw(b,t,h,e) otherwise: the first token of a
              sequence, after the padding starts[b] counts, has no previous one.
    !*/

    void token_shift_gradient (
        tensor& raw_grad,
        tensor& alpha_grad,
        const tensor& gradient_input,
        const tensor& raw,
        const tensor& alpha,
        const tensor& starts
    );
    /*!
        requires
            - raw, alpha and starts as for token_shift(), gradient_input of the size of raw
            - have_same_dimensions(raw_grad, raw) and have_same_dimensions(alpha_grad, alpha),
              raw_grad and alpha_grad distinct from each other and from the other tensors
        ensures
            - Let f(raw, alpha) == dot(gradient_input, out) for the out of token_shift().  This
              function assigns the gradients of f with respect to raw and alpha to #raw_grad and
              #alpha_grad.
    !*/

    void scale_head_rows (
        tensor& dest,
        const tensor& src,
        const tensor& head_scale,
        const tensor& row_scale
    );
    /*!
        requires
            - B == src.num_samples(), H == src.k() heads, T == src.nr() rows, src.nc() values
            - head_scale.size() == H and row_scale.size() == B*T
            - have_same_dimensions(dest, src)
        ensures
            - #dest(b,h,t,e) == src(b,h,t,e)*head_scale[h]*row_scale[b*T + t]: the queries of an
              attention layer of the olala family, which grow with the logarithm of the
              positions they see, each head by its own factor.
            - dest may be src.
    !*/

    void scale_head_rows_gradient (
        tensor& src_grad,
        tensor& head_scale_grad,
        const tensor& gradient_input,
        const tensor& src,
        const tensor& head_scale,
        const tensor& row_scale
    );
    /*!
        requires
            - src, head_scale and row_scale as for scale_head_rows(), gradient_input of the size
              of src
            - have_same_dimensions(src_grad, src) and have_same_dimensions(head_scale_grad,
              head_scale), src_grad and head_scale_grad distinct from each other and from the
              other tensors
        ensures
            - Let f(src, head_scale) == dot(gradient_input, dest) for the dest of
              scale_head_rows().  This function assigns the gradients of f with respect to src
              and head_scale to #src_grad and #head_scale_grad.
    !*/

    void differential_heads (
        tensor& dest,
        const tensor& heads,
        const tensor& lambda,
        long group
    );
    /*!
        requires
            - group >= 2
            - B == heads.num_samples(), heads.k() == G*group heads, T == heads.nr() rows,
              heads.nc() values
            - lambda.num_samples() == B, lambda.k() == 1, lambda.nr() == T, lambda.nc() == G
            - dest.num_samples() == B, dest.k() == G*(group-1), dest.nr() == T,
              dest.nc() == heads.nc()
            - dest is distinct from heads and lambda
        ensures
            - The differential attention of the olala family: the heads go by groups of group
              heads, the last head of each group reading the noise, which every other head of
              its group gives up in the share lambda of its token:
                #dest(b, g*(group-1) + i, t, e) ==
                    heads(b, g*group + i, t, e) - lambda(b,t,g)*heads(b, g*group + group - 1, t, e)
              for i < group - 1.
    !*/

    void differential_heads_gradient (
        tensor& heads_grad,
        tensor& lambda_grad,
        const tensor& gradient_input,
        const tensor& heads,
        const tensor& lambda,
        long group
    );
    /*!
        requires
            - heads, lambda and group as for differential_heads(), gradient_input of the size of
              its dest
            - have_same_dimensions(heads_grad, heads) and have_same_dimensions(lambda_grad,
              lambda), heads_grad and lambda_grad distinct from each other and from the other
              tensors
        ensures
            - Let f(heads, lambda) == dot(gradient_input, dest) for the dest of
              differential_heads().  This function assigns the gradients of f with respect to
              heads and lambda to #heads_grad and #lambda_grad.
    !*/

// ----------------------------------------------------------------------------------------

    void causal_conv1d (
        resizable_tensor& out,
        const tensor& x,
        const tensor& w,
        long dilation,
        bool apply_silu,
        const tensor& history
    );
    /*!
        requires
            - x.k() == 1, x.nr() > 0 and x.nc() > 0: x.num_samples() sequences of x.nr() steps of
              C == x.nc() channels.
            - w.size() == C*K for some K >= 1: the K taps of each channel, channel after channel.
            - dilation >= 1
            - history.size() == 0, or history.num_samples() == x.num_samples(), history.k() == 1,
              history.nr() == (K-1)*dilation and history.nc() == C.
            - out is neither x, w nor history.
        ensures
            - The depthwise causal convolution of the short convolutions of the linear attention
              layers (the gated delta networks, the per-layer embeddings of the qwen4 family).
              With H == (K-1)*dilation and, for each sample n, step s and channel c,
              in(n,s,c) == x(n,0,s,c) when s >= 0, history(n,0,H+s,c) when -H <= s < 0 and history
              is given, and 0 otherwise:
                v(n,t,c) = sum over j in [0, K) of w[c*K + j] * in(n, t - (K-1-j)*dilation, c)
                #out(n,0,t,c) == silu(v(n,t,c)) when apply_silu, v(n,t,c) otherwise.
            - have_same_dimensions(#out, x) == true
            - history holds the last H steps of the sequence before x: a sequence cut into pieces
              gives what it gives whole when each piece receives the steps that precede it.
    !*/

    void causal_conv1d_gradient (
        tensor& x_grad,
        tensor& w_grad,
        const tensor& gradient_input,
        const tensor& x,
        const tensor& w,
        long dilation,
        bool apply_silu,
        const tensor& history
    );
    /*!
        requires
            - x, w, dilation and history meet the requirements of causal_conv1d().
            - have_same_dimensions(gradient_input, x) == true
            - have_same_dimensions(x_grad, x) == true
            - w_grad.size() == w.size()
            - x_grad and w_grad are distinct from the other tensors.
        ensures
            - Let f(x,w) == dot(gradient_input, out), out being what causal_conv1d(out, x, w,
              dilation, apply_silu, history) gives.  This function adds the gradient of f with
              respect to x to x_grad and assigns the gradient of f with respect to w to w_grad.
            - history is a constant: no gradient reaches it.
    !*/

    void gated_delta_rule (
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
    );
    /*!
        requires
            - qkv.k() == 1 and qkv.nr() > 0: qkv.num_samples() sequences of T == qkv.nr() tokens.
            - key_heads > 0, key_dim > 0, value_heads > 0 and value_heads % key_heads == 0.
            - qkv.nc() == 2*key_heads*key_dim + value_heads*V for some V > 0: each token holds the
              queries of the key_heads heads, then their keys, then the values of the value_heads
              heads, each head as key_dim (V for the values) consecutive values.
            - gates.num_samples() == qkv.num_samples(), gates.k() == 1, gates.nr() == T and
              gates.nc() == 2*value_heads: each token holds the logarithm g of the decay of each
              value head, then the strength beta of its write.
            - state.size() == 0, or state.num_samples() == qkv.num_samples(),
              state.k() == value_heads, state.nr() == key_dim and state.nc() == V.
            - chunk >= 0
            - With CUDA, key_dim <= 256 and V <= 1024.
        ensures
            - The recurrence of the gated delta networks (Yang, Kautz and Hatamizadeh, "Gated Delta
              Networks", 2024), as the qwen3-next and qwen4 families compute it.  Value head h
              reads the queries and keys of the key head h/(value_heads/key_heads), and keeps a
              state S of key_dim rows and V columns.  For each token, in their order, with q, k
              and v the query, key and value of the head:
                - q' = query_scale*q/sqrt(sum(q*q) + 1e-6) and k' = k/sqrt(sum(k*k) + 1e-6) when
                  normalize_qk, q' = query_scale*q and k' = k otherwise;
                - S = exp(g)*S, u = trans(S)*k', S = S + k'*trans(beta*(v - u));
                - the outputs of the head for the token are trans(S)*q'.
            - #out.num_samples() == qkv.num_samples(), #out.k() == 1, #out.nr() == T and
              #out.nc() == value_heads*V, the V outputs of each head after those of the head
              before.
            - With a state, the recurrence starts from it and #state is the state after the last
              token: a sequence cut into pieces gives what it gives whole.  Without one, it starts
              from zeros and its end is not kept.
            - With chunk > 0, #checkpoints holds the states at the start of every run of chunk
              tokens, the first being the state the recurrence started from:
              #checkpoints.num_samples() == qkv.num_samples(), #checkpoints.k() == value_heads,
              #checkpoints.nr() == (T + chunk - 1)/chunk and #checkpoints.nc() == key_dim*V.
              gated_delta_rule_gradient() needs them.  With chunk == 0, checkpoints is unchanged.
            - On a processor that runs the kernels of avx2_kernels.h, each token of a head goes
              through avx2::kernels::delta_rule_token(), the heads of the sequences shared among
              the threads of the processor as in the other path.
    !*/

    void gated_delta_rule_gradient (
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
    );
    /*!
        requires
            - qkv, gates, key_heads, key_dim, value_heads, query_scale and normalize_qk meet the
              requirements of gated_delta_rule(), chunk > 0, and checkpoints is what
              gated_delta_rule() gave with these arguments and this chunk.
            - gradient_input has the dimensions of the out of gated_delta_rule().
            - have_same_dimensions(qkv_grad, qkv) == true
            - have_same_dimensions(gates_grad, gates) == true
            - qkv_grad and gates_grad are distinct from the other tensors.
        ensures
            - Let f(qkv,gates) == dot(gradient_input, out), out being what gated_delta_rule()
              gives from the first checkpoint.  This function assigns the gradient of f with
              respect to qkv to qkv_grad, and with respect to gates to gates_grad.
            - The state the recurrence started from is a constant: no gradient reaches it.
            - Each run of chunk tokens is computed again from its checkpoint, its states kept
              meanwhile: the memory this takes grows with chunk, the memory of the checkpoints
              with T/chunk.
            - On a processor that runs the kernels of avx2_kernels.h, each token of a head goes
              through avx2::kernels::delta_rule_token() forward and
              avx2::kernels::delta_rule_token_gradient() backward.
    !*/

    void delta_rule_gates (
        tensor& gates,
        const tensor& raw,
        const tensor& decay,
        const tensor& bias
    );
    /*!
        requires
            - raw.nc() == 2*H with H == decay.size() == bias.size(), H > 0.
            - have_same_dimensions(gates, raw) == true
        ensures
            - The gates of a gated delta network from the projections of its input.  Each row of
              raw holds the inputs a of the decays of the H heads, then the logits b of the
              strengths of their writes; decay holds the logarithm of the decay rate of each head
              (A_log) and bias the bias of its step (dt_bias).  Each row of #gates receives, for
              each head h,
                g = -exp(decay[h])*softplus(a[h] + bias[h])
                beta = sigmoid(b[h])
              the H values of g first, the H values of beta then, as gated_delta_rule() reads
              them.
            - gates may be raw.
    !*/

    void delta_rule_gates_gradient (
        tensor& raw_grad,
        tensor& decay_grad,
        tensor& bias_grad,
        const tensor& gradient_input,
        const tensor& raw,
        const tensor& decay,
        const tensor& bias
    );
    /*!
        requires
            - raw, decay and bias meet the requirements of delta_rule_gates().
            - have_same_dimensions(gradient_input, raw) == true
            - have_same_dimensions(raw_grad, raw) == true
            - decay_grad.size() == decay.size() and bias_grad.size() == bias.size()
            - raw_grad, decay_grad and bias_grad are distinct from the other tensors.
        ensures
            - Let f(raw,decay,bias) == dot(gradient_input, gates), gates being what
              delta_rule_gates() gives.  This function assigns the gradients of f with respect
              to raw, decay and bias to raw_grad, decay_grad and bias_grad.
    !*/

    void hyper_mix (
        tensor& out,
        const tensor& x,
        const tensor& weights,
        long streams
    );
    /*!
        requires
            - streams > 0
            - have_same_dimensions(x, weights) == true
            - x.nc() == streams*out.nc() and x.size() == streams*out.size()
        ensures
            - The input of a block behind hyper-connections (Zhu et al., "Hyper-Connections",
              2024): each row of x holds the streams of a token, D == out.nc() values each, and
              the row of #out the mean over the streams of the streams weighted value by value:
                #out(r,d) == (1/streams) * sum over s of weights(r, s*D + d) * x(r, s*D + d)
              r naming the rows, x.size()/x.nc() of them.
    !*/

    void hyper_mix_gradient (
        tensor& x_grad,
        tensor& weights_grad,
        const tensor& gradient_input,
        const tensor& x,
        const tensor& weights,
        long streams
    );
    /*!
        requires
            - x, weights and streams meet the requirements of hyper_mix() with an out of the
              dimensions of gradient_input.
            - have_same_dimensions(x_grad, x) == true
            - have_same_dimensions(weights_grad, x) == true
            - x_grad and weights_grad are distinct from the other tensors and from each other.
        ensures
            - Let f(x,weights) == dot(gradient_input, out), out being what hyper_mix() gives.
              This function assigns the gradient of f with respect to x to x_grad and with
              respect to weights to weights_grad.
    !*/

    void hyper_inject (
        tensor& out,
        const tensor& x,
        const tensor& y,
        const tensor& inject
    );
    /*!
        requires
            - have_same_dimensions(out, x) == true
            - x.nc() == S*y.nc() and x.size() == S*y.size(), S == inject.nc(), S > 0
            - inject.size() == S*(y.size()/y.nc()): one value of inject per stream of each row.
        ensures
            - The output of a block behind hyper-connections added to each stream of its token:
                #out(r, s*D + d) == x(r, s*D + d) + inject(r,s)*y(r,d)
              with D == y.nc() and r naming the rows.
            - out may be x.
    !*/

    void hyper_inject_gradient (
        tensor& y_grad,
        tensor& inject_grad,
        const tensor& gradient_input,
        const tensor& y,
        const tensor& inject
    );
    /*!
        requires
            - have_same_dimensions(y_grad, y) == true
            - have_same_dimensions(inject_grad, inject) == true
            - gradient_input has the dimensions of the out of hyper_inject().
            - y_grad and inject_grad are distinct from the other tensors.
        ensures
            - Let f(y,inject) == dot(gradient_input, out), out being what hyper_inject() gives.
              This function adds the gradient of f with respect to y to y_grad and assigns the
              gradient of f with respect to inject to inject_grad.  The gradient with respect
              to x is gradient_input itself.
    !*/

// ----------------------------------------------------------------------------------------

    void gguf_matvec (
        tensor& dest,
        const tensor& src,
        const tensor& weights,
        int type,
        long rows,
        long cols,
        size_t row_bytes,
        const tensor* quantized = nullptr
    );
    /*!
        requires
            - gguf_blocks::known_format(type) == true (gguf_blocks.h)
            - row_bytes == gguf_blocks::row_bytes(type, cols) and row_bytes != 0
            - weights holds, from its first byte, the rows*row_bytes bytes of a weight matrix
              of rows rows and cols columns in the GGUF format type, as they lie in a GGUF
              file.  Its floats only store these bytes.
            - src.size() == n*cols for some n, the number of rows of src
            - dest.size() == n*rows
            - is_same_object(dest, src) == false
            - quantized is null, or holds the 8-bit form of src that
              gguf_quantize_rows(*quantized, src, cols) writes, and is not dest
        ensures
            - performs: dest[t*rows + r] = sum over i of W[r][i]*src[t*cols + i], for t < n and
              r < rows, W being the matrix the bytes of weights encode.
            - The weights are read once for every 8 rows of src, in their compact form: this is
              the product of the generation of a few tokens, which the reading of the weights
              bounds.  For many rows, gguf_gemm() reads them once.
            - With quantized, a src of one row and gguf_blocks::integer_format(type) == true,
              the product reads the 8-bit form in place of src and multiplies in whole
              numbers: each value of src then counts as the scale of its group of 32 values
              times its whole number, within half a 127th of the largest value of the group.
              The product reads a quarter of the bytes of src and decodes no weight to a
              float, which is how the generation of a token goes fastest on a device.  The
              other calls read src and ignore quantized.
    !*/

    void gguf_quantize_rows (
        tensor& dest,
        const tensor& src,
        long cols
    );
    /*!
        requires
            - cols > 0 and cols % 32 == 0
            - src.size() == n*cols for some n, the number of rows of src
            - dest.size() >= n*gguf_blocks::quantized_floats(cols)
            - is_same_object(dest, src) == false
        ensures
            - writes to dest the 8-bit forms of the n rows of src, one after the other
              (gguf_blocks::quantized_floats() in gguf_blocks.h describes the form of a row):
              what gguf_matvec(), gguf_matvec_group() and gguf_matvec_swiglu() take as their
              quantized argument for a src of one row.  The floats of dest only store these
              bytes.
            - A group of 32 values with a value that is not a finite number gets a scale that
              is not a number, and so do the products that read it.
    !*/

    void gguf_matvec_group (
        tensor* const* dests,
        const tensor& src,
        const tensor* const* weights,
        int count,
        int type,
        const long* rows,
        long cols,
        size_t row_bytes,
        const tensor* const* biases = nullptr,
        const tensor* quantized = nullptr
    );
    /*!
        requires
            - 1 <= count <= 3
            - dests, weights and rows point to count elements
            - for all p < count: *dests[p], src, *weights[p], type, rows[p], cols, row_bytes
              and quantized meet the requirements of gguf_matvec()
            - the tensors of dests are distinct objects
            - biases is null or points to count elements, each null or a tensor of rows[p]
              values
        ensures
            - performs gguf_matvec(*dests[p], src, *weights[p], type, rows[p], cols, row_bytes,
              quantized) for all p < count, with the same values: the products of several
              matrices of one format and one width with the same rows, such as the queries,
              keys and values of an attention block.
            - for all p with a bias, adds *biases[p] to every row of *dests[p], as
              add(1, *dests[p], 1, *biases[p]) does after the product.
            - With CUDA, the device computes the count products in one launch for every 8 rows
              of src, where gguf_matvec() takes a launch for each matrix.  The time of the
              generation of a token counts its launches as well as its readings.
    !*/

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
        const tensor* quantized = nullptr
    );
    /*!
        requires
            - dest, src, gate_weights, type, rows, cols, row_bytes and quantized meet the
              requirements of gguf_matvec(), and so do dest, src and up_weights
            - work.size() == dest.size()
            - dest, work and src are distinct objects
        ensures
            - performs: #dest[i] == g[i]*sigmoid(g[i])*u[i], g being the product of
              gguf_matvec() with gate_weights and u the one with up_weights, both with
              quantized: the gated values of a SwiGLU feed-forward block, as these two
              products followed by silu_multiply() give them.
            - With CUDA and a src of one row, the device computes dest in one launch and leaves
              work as it is.  Otherwise the function computes the two products and their gate,
              and work holds the product with up_weights.
    !*/

    class gguf_launch_graphs
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                Sequences of calls of the gguf functions and row operations above (gguf_matvec(),
                gguf_matvec_group(), gguf_matvec_swiglu(), gguf_matvec_picked(), rms_norm_rows(),
                add_rms_norm_rows(), silu_multiply(), rope_rows(), paged_kv_store(),
                paged_kv_gather(), paged_attention(), squared_relu(), mix_rows(), expert_routes()),
                which a device launches again as one graph each.

                A device launches a kernel for each of these calls.  Under Windows its driver
                queues the launches of a program and hands them to the system in batches, so
                that a sequence of short kernels, as the layer of a decoder for one token, costs
                the time of its launches as well as the time of its kernels.  A graph of the
                device is one submission whatever the kernels it holds.

                run() records a sequence the first time it meets its slot with a signature, and
                launches the recorded graph the next times.  The signature is the value by which
                the caller tells that the sequence launches the same kernels with the same
                arguments: it must change with the address on the device of any tensor the
                sequence uses and with any number it passes.  The values the tensors hold are
                read when the graph runs, as for the calls themselves.

            REQUIREMENTS ON A SEQUENCE
                - It calls no function that computes on the device other than those above.
                - The tensors it uses hold their device copies before the call: a recording
                  holds no transfer between the host and the device.
                - It changes nothing but tensors: when a graph replays it, the function that
                  holds it is not called.

            Without CUDA, or while the object is off, run() and direct() call the functions they
            are given and nothing else.  A recording or a launch that the device refuses turns
            the object off, failure() telling why.

            THREAD SAFETY
                An object belongs to one thread at a time.
        !*/
    public:

        void set_slots(size_t slots)
        {
#ifdef DLIB_USE_CUDA
            impl.set_slots(slots);
#else
            (void)slots;
#endif
        }
        /*!
            ensures
                - The object holds room for slots sequences, numbered from 0, and no graph.
        !*/

        void enable(bool on_)
        {
#ifdef DLIB_USE_CUDA
            impl.enable(on_);
#else
            on = on_;
#endif
        }
        /*!
            ensures
                - Turns the recording and the replay of the sequences on or off; off, the
                  object forgets its graphs.
                - #enabled() == on_, unless the device gave no stream to the object.
        !*/

        bool enabled() const
        {
#ifdef DLIB_USE_CUDA
            return impl.enabled();
#else
            return on;
#endif
        }

        template <typename F>
        void run(size_t slot, unsigned long long signature, F&& launches, std::initializer_list<tensor*> written = {})
        {
#ifdef DLIB_USE_CUDA
            impl.run(slot, signature, launches);
            // A graph wrote the device copies without the tensors knowing: their host copies are out of date.
            for (tensor* t : written) (void)t->device();
#else
            (void)slot;
            (void)signature;
            (void)written;
            launches();
#endif
        }
        /*!
            requires
                - launches() meets the requirements on a sequence
                - written lists the tensors of the sequence that the caller reads on the host
                  afterwards, if any
            ensures
                - The device copies of the tensors hold what launches() computes: from the
                  graph recorded for slot with this signature when there is one, otherwise
                  from launches() itself, which the object records for the next calls while
                  it is on and slot is below the count of set_slots().
                - A graph writes the device copies without calling the functions that tell a
                  tensor so.  The tensors of written are told; another tensor that the
                  sequence writes must not be read through host() before a function of this
                  file or its device() has taken it.
        !*/

        template <typename F>
        void direct(F&& launches)
        {
#ifdef DLIB_USE_CUDA
            impl.direct(launches);
#else
            launches();
#endif
        }
        /*!
            ensures
                - Calls launches(), whose launches keep their order with the sequences of
                  run(): a sequence whose kernels or arguments change at each call.
        !*/

        void wait()
        {
#ifdef DLIB_USE_CUDA
            impl.wait();
#endif
        }
        /*!
            ensures
                - Blocks until the device has run what run() and direct() launched.
        !*/

        std::string failure() const
        {
#ifdef DLIB_USE_CUDA
            return impl.failure();
#else
            return std::string();
#endif
        }
        /*!
            ensures
                - Returns why the device turned the object off, or an empty string.
        !*/

        unsigned long long recorded() const
        {
#ifdef DLIB_USE_CUDA
            return impl.recorded();
#else
            return 0;
#endif
        }

        unsigned long long replayed() const
        {
#ifdef DLIB_USE_CUDA
            return impl.replayed();
#else
            return 0;
#endif
        }
        /*!
            ensures
                - recorded() and replayed() count the sequences the object recorded and the
                  launches of their graphs.
        !*/

    private:
#ifdef DLIB_USE_CUDA
        cuda::gguf_launch_graphs impl;
#else
        bool on = false;
#endif
    };

    void gguf_dequantize (
        tensor& dest,
        const tensor& weights,
        int type,
        long first,
        long count,
        long cols,
        size_t row_bytes
    );
    /*!
        requires
            - type, cols, row_bytes and weights as for gguf_matvec(), the matrix holding at
              least first+count rows
            - first >= 0 and count >= 0
            - dest.size() == count*cols
        ensures
            - dest holds the rows [first, first+count) of the matrix as floats, one row of cols
              values after the other.
    !*/

    bool gguf_gemm_computes (
        gguf_precision precision
    );
    /*!
        ensures
            - Returns whether gguf_gemm() computes with that arithmetic on the device of the
              calling thread: always for gguf_precision::single; for gguf_precision::half, on
              a card whose compute capability is 7.0 at least, and for gguf_precision::tf32,
              8.0 at least, the generations of the tensor cores and of their TF32 arithmetic.
              Without CUDA, only gguf_precision::single.
    !*/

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
    );
    /*!
        requires
            - dest, src, weights, type, rows, cols and row_bytes as for gguf_matvec(), src
              holding n rows
            - gguf_gemm_computes(precision) == true
            - scratch is distinct from dest, src and weights.  With CUDA, its floats hold one
              row of the weights at least, cols floats, or with gguf_precision::half the n
              rows of src and one row of the weights in half precision,
              ((n*cols*2 + 15)/16*16 + cols*2 bytes).
            - With gguf_precision::half, saturated.size() > 0 and saturated is distinct from
              the other tensors.
        ensures
            - performs the product of gguf_matvec(), dest[t*rows + r] = sum over i of
              W[r][i]*src[t*cols + i], the way that suits many rows of src: a device expands
              the weights into scratch, as many rows at a time as it holds, and multiplies
              each such tile with src through cuBLAS, the weights being read once for all the
              rows of src.  Without CUDA the function computes as gguf_matvec() does and
              leaves scratch and saturated alone.
            - precision selects the arithmetic of the device:
                - gguf_precision::single: products and sums of floats.
                - gguf_precision::tf32: the tensor cores round the weights and the values of
                  src to 10 bits of mantissa, and add their products in single precision.
                - gguf_precision::half: the weights and the values of src are rounded to half
                  precision, the tensor cores adding their products in single precision.  A
                  weight or a value of src beyond the halves (65504), or that is not a
                  number, sets the first float of saturated to 1: dest then holds no valid
                  product.  saturated is otherwise left as it is, so that a caller sets it to
                  0 before a series of products and reads it once after them.
    !*/

    void rms_norm_rows (
        tensor& dest,
        const tensor& src,
        const tensor& gamma,
        float eps
    );
    /*!
        requires
            - gamma.size() > 0
            - src.size() is a multiple of gamma.size()
            - dest.size() == src.size()
            - eps >= 0
        ensures
            - Normalizes each row of w == gamma.size() values of src by its root mean square and
              scales it by gamma, the RMS normalization of the decoders:
                dest[r*w + i] == src[r*w + i]/sqrt(mean over j of src[r*w + j]^2 + eps)*gamma[i]
            - dest may be the same object as src.
    !*/

    void add_rms_norm_rows (
        tensor& dest,
        tensor& x,
        const tensor& addend,
        float factor,
        const tensor& gamma,
        float eps
    );
    /*!
        requires
            - gamma.size() > 0
            - x.size() is a multiple of gamma.size()
            - dest.size() == addend.size() == x.size()
            - eps >= 0
            - dest, x and addend are distinct objects
        ensures
            - #x == x + factor*addend, the residual sum of a block of a decoder
            - dest holds the rows of #x normalized as rms_norm_rows(dest, #x, gamma, eps)
              gives them: the sum that ends a block and the normalization that starts the
              next one, in one pass over the rows.
    !*/

    void silu_multiply (
        tensor& gate,
        const tensor& up
    );
    /*!
        requires
            - gate.size() == up.size()
            - is_same_object(gate, up) == false
        ensures
            - #gate[i] == gate[i]*sigmoid(gate[i])*up[i] for all i, the gate of a SwiGLU
              feed-forward block.
    !*/

    void rope_rows (
        tensor& rows,
        const tensor& angles,
        long heads,
        long head_dim,
        long rope_dims,
        bool neox
    );
    /*!
        requires
            - heads > 0 and head_dim > 0
            - 0 < rope_dims <= head_dim and rope_dims is even
            - angles.size() == n*rope_dims for some n
            - rows.size() == n*heads*head_dim
        ensures
            - Applies the rotary positions of a decoder to the rows of head_dim values of rows:
              the heads rows of token t, the rows [t*heads, (t+1)*heads), have the pairs of
              their first rope_dims values turned by the angles of t, pair i by
              c == angles[t*rope_dims + i] and s == angles[t*rope_dims + rope_dims/2 + i]:
                #x0 == x0*c - x1*s
                #x1 == x0*s + x1*c
              the pair being (x[i], x[i + rope_dims/2]) when neox is true, as in the models of
              the NeoX family, and (x[2*i], x[2*i + 1]) otherwise.  The values beyond rope_dims
              keep their values.
            - The cosines and sines may carry a factor, the scale of the attention that some
              extensions of the context apply with the rotation.
    !*/

    void rope_rows (
        tensor& first_rows,
        long first_heads,
        tensor& second_rows,
        long second_heads,
        const tensor& angles,
        long head_dim,
        long rope_dims,
        bool neox
    );
    /*!
        requires
            - as rope_rows(first_rows, angles, first_heads, head_dim, rope_dims, neox) and
              rope_rows(second_rows, angles, second_heads, head_dim, rope_dims, neox)
            - first_rows and second_rows are distinct objects whose memory does not overlap
        ensures
            - Applies the rotary positions to both sets of rows as these two calls do: the
              queries and the keys of an attention, which share the angles of their tokens,
              in one pass.
    !*/

    void paged_kv_store (
        tensor& pages,
        const kv_page_layout& layout,
        long layer,
        const tensor& keys,
        const tensor& values,
        const tensor& slots
    );
    /*!
        requires
            - layout.valid() == true
            - 0 <= layer < layout.layers
            - slots.size() == n for some n, each of its floats holding the bits of a 32-bit
              signed integer: the slot of token t is s == slots[t], the row s %
              layout.block_positions of the page s / layout.block_positions.
            - keys.size() == values.size() == n*layout.heads*layout.head_dim
            - 0 <= s and (s/layout.block_positions + 1)*layout.page_bytes() <=
              pages.size()*sizeof(float) for every slot s, the slots being distinct
            - pages, keys, values and slots are distinct objects
        ensures
            - Writes the keys and the values of layer of the n tokens into the pages
              (kv_page_layout), the rows of head h of token t, at keys[(t*layout.heads +
              h)*layout.head_dim] and values[(t*layout.heads + h)*layout.head_dim], going to
              the slabs of layer and h, at the row of the slot of t:
                - in half precision, rounded to the nearest, when layout.q8 is false;
                - otherwise in the 8-bit format, the keys rotated by kv_pages::rotate_row(),
                  each group of 32 values with the scale kv_pages::q8_scale() of its largest
                  magnitude and the integers kv_pages::q8_level().
            - The pages keep their other bytes.
    !*/

    void paged_kv_gather (
        tensor& dest,
        const tensor& pages,
        const kv_page_layout& layout,
        const tensor& slots
    );
    /*!
        requires
            - layout.valid() == true
            - slots as for paged_kv_store(), n slots of pages
            - dest.size()*sizeof(float) >= n*layout.page_bytes()/layout.block_positions
            - dest, pages and slots are distinct objects
        ensures
            - Copies into dest the bytes of the rows of the n slots, every layer, kind and
              head of each: the rows of slot t start t*2*layout.layers*layout.heads*
              layout.row_bytes() bytes in, the keys first then the values, layer after
              layer and head after head, each row as its layout.data_bytes() bytes followed
              by its layout.scale_bytes() bytes of scales.  These are the rows the
              paged_kv_store() calls of a pass wrote, in a form that crosses to the host in
              one copy.
    !*/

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
    );
    /*!
        requires
            - layout.valid() == true and 0 <= layer < layout.layers
            - layout.head_dim is 32, 64, 96, 128 or 256
            - q_heads > 0 and q_heads % layout.heads == 0
            - tokens.size() == 2*n for some n, and queries.size() == out.size() ==
              n*q_heads*layout.head_dim
            - tokens and tables hold the bits of 32-bit signed integers in their floats.
              Token t attends the positions [0, p] of its sequence, p == tokens[2*t] >= 0,
              p < span, the pages of these positions being tables[f + j] for j <= p /
              layout.block_positions, f == tokens[2*t + 1]: pages of pages that hold the keys
              and values of these positions.
            - out is distinct from queries, pages, tokens and tables
        ensures
            - Computes the attention of the decoders: for query head h of token t, whose
              key/value head is g == h/(q_heads/layout.heads), the row h of t in out becomes
                sum over j <= p of a[j]*V[j], a == softmax over j <= p of scale*dot(Q, K[j])
              Q being the row h of t in queries, K[j] and V[j] the key and the value of g at
              position j of layer as the pages store them.  With layout.q8, the keys are
              stored rotated: Q is rotated alike (kv_pages::rotate_row()) before the products.
            - The work on the positions of a token is split along them when the tokens and
              heads alone leave the device idle, the parts being merged afterwards; span bounds
              the positions of the tokens for that split.
    !*/

    size_t paged_attention_rows_scratch (
        long n,
        long q_heads,
        const kv_page_layout& layout,
        long first_position,
        long run
    );
    /*!
        requires
            - n > 0, q_heads > 0, layout.valid() == true, first_position >= 0
            - 0 < run <= n
        ensures
            - Returns the floats paged_attention_rows() needs in its scratch to attend n
              tokens that start at first_position, run of them at a time: the keys and the
              values of the positions [0, first_position + n), 2*layout.heads*layout.head_dim
              floats per position, then for each token of a run its queries and outputs,
              2*q_heads*layout.head_dim floats, and its scores, q_heads floats per position.
    !*/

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
    );
    /*!
        requires
            - layout, layer, q_heads, pages and scale as for paged_attention()
            - queries.size() == out.size() == n*q_heads*layout.head_dim for some n
            - first_entry >= 0 and first_position >= 0
            - tables holds the bits of 32-bit signed integers in its floats: tables[first_entry
              + j] is the page of the positions [j*B, (j + 1)*B) of a sequence, B ==
              layout.block_positions, for every j <= (first_position + n - 1)/B.
            - out is distinct from queries, pages, tables and scratch
            - With CUDA, scratch.size() >= paged_attention_rows_scratch(n, q_heads, layout,
              first_position, 1), and scratch is distinct from the other tensors.
        ensures
            - Computes the attention of paged_attention() for n tokens that follow one another
              in one sequence: token t sits at the position first_position + t and attends the
              positions [0, first_position + t], whose keys and values the pages hold, those of
              the n tokens included.
            - A device computes the tokens together, with matrix products: it expands the keys
              and the values of the positions into scratch, then takes the tokens by runs of as
              many as the rest of scratch holds (paged_attention_rows_scratch()), the scores of
              a run being one product of its queries with the keys and its outputs one product
              of the weights with the values.  This is the attention of the long passes of a
              prompt, whose tokens paged_attention() would attend one block each.  Without
              CUDA the function computes token by token and leaves scratch alone.
    !*/

// ----------------------------------------------------------------------------------------

    void expert_routes (
        tensor& picks,
        tensor& weights,
        const tensor& logits,
        const tensor& bias,
        long top_k,
        bool normalize,
        float scale
    );
    /*!
        requires
            - bias.size() == E for some E > 0, and logits.size() == n*E for some n
            - 0 < top_k <= E and top_k <= 64
            - picks.size() == weights.size() == n*top_k
            - picks, weights, logits and bias are distinct objects
            - With CUDA, E <= 1024.
        ensures
            - The choice of the experts of a mixture whose router gives each expert a sigmoid
              (the hybrid decoders of the olala family).  For row t of logits, the score of
              expert e is s[e] == sigmoid(logits[t*E + e]), computed in double precision, and
              the experts are ranked by s[e] + bias[e], the larger first and the lower index
              first among equals.
            - picks[t*top_k + j] holds, in the bits of its float, the 32-bit signed integer
              index of the expert of rank j of row t, for j < top_k.
            - weights[t*top_k + j] == s of that expert, divided by the sum of the scores of
              the top_k experts of the row plus 1e-20 when normalize is true, times scale.
    !*/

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
    );
    /*!
        requires
            - type, cols and row_bytes as for gguf_matvec()
            - weights holds, from its first byte, several matrices of rows rows and cols columns
              in the GGUF format type, one after the other, as the matrices of the experts of a
              mixture lie in a GGUF file.  With CUDA and the type Q4_K, the bytes of a matrix
              are a multiple of four.
            - picks.size() == p for some p, each of its floats holding the bits of a 32-bit
              signed integer: the index of a matrix that weights holds
            - per_row > 0 and p % per_row == 0
            - src.size() == (p/per_row)*cols and dest.size() == p*rows
            - dest is distinct from src, weights and picks
        ensures
            - performs: dest[j*rows + r] = sum over i of M[r][i]*src[(j/per_row)*cols + i], for
              j < p and r < rows, M being the matrix of index picks[j].  Each row of src goes
              through per_row matrices: the experts a token reaches all read its row
              (per_row == their number), and each then sends a row of its own through its
              second matrix (per_row == 1).
            - A product reads the weights of its matrix once, in their compact form.
    !*/

    void squared_relu (
        tensor& x
    );
    /*!
        ensures
            - #x[i] == max(x[i], 0)^2 for all i: the activation of the experts of the hybrid
              decoders of the olala family.
    !*/

    void mix_rows (
        tensor& dest,
        const tensor& src,
        const tensor& weights,
        long per_row
    );
    /*!
        requires
            - per_row > 0, weights.size() == n*per_row for some n
            - dest.size() == n*w for some w, and src.size() == n*per_row*w
            - dest is distinct from src and weights
        ensures
            - performs: dest[t*w + i] = sum over j < per_row of
              weights[t*per_row + j]*src[(t*per_row + j)*w + i], the sum running in the order
              of j: the outputs of the experts of a token, weighted by its router.
    !*/

    void expert_select (
        tensor& picks,
        tensor& weights,
        const tensor& scores,
        const tensor& bias,
        long top_k,
        bool normalize,
        float scale
    );
    /*!
        requires
            - bias.size() == E for some E > 0, and scores.size() == n*E for some n
            - 0 < top_k <= E and top_k <= 64
            - picks.size() == weights.size() == n*top_k
            - picks, weights, scores and bias are distinct objects
            - With CUDA, E <= 1024.
        ensures
            - The choice of the experts of a mixture whose router scores each expert for each
              token, by a sigmoid (the hybrid decoders of the olala family) or by a softmax (the
              qwen4 family) that the caller computed with sigmoid() or softmax().  For row t of
              scores, the experts are ranked by scores[t*E + e] + bias[e], the larger first and
              the lower index first among equals.
            - picks[t*top_k + j] holds, in the bits of its float, the 32-bit signed integer
              index of the expert of rank j of row t, for j < top_k.
            - weights[t*top_k + j] == the score of that expert, divided by the sum of the scores
              of the top_k experts of the row plus 1e-20 when normalize is true, times scale.
            - expert_routes(picks, weights, logits, bias, top_k, normalize, scale) gives what
              this function gives from the sigmoids of the logits.
    !*/

    void expert_select_gradient (
        tensor& scores_grad,
        const tensor& weights_grad,
        const tensor& scores,
        const tensor& picks,
        const tensor& balance,
        bool normalize,
        float scale
    );
    /*!
        requires
            - picks and the weights of the gradient weights_grad are what expert_select() gave
              from scores with normalize and scale, scores holding n == scores.num_samples()
              rows of E scores: picks.size() == weights_grad.size() == n*top_k, top_k <= 64
            - have_same_dimensions(scores_grad, scores)
            - balance.size() == E, or balance.size() == 0
            - scores_grad is distinct from the other tensors
        ensures
            - Let f(scores) == dot(weights_grad, weights), the choice of the experts held as it
              is.  #scores_grad is the gradient of f with respect to scores, plus balance[e] for
              every row and every expert e when balance is given: the gradient of a loss that
              balances the load of the experts, such as the one of the switch transformers,
              whose value the caller computes from the counts of the choices.
            - The experts a row does not choose receive no gradient but that of balance.
    !*/

    void gather_rows (
        tensor& dest,
        const tensor& src,
        const tensor& index
    );
    /*!
        requires
            - index.size() == m for some m, each of its floats holding the bits of a 32-bit
              signed integer i, 0 <= i < n, src holding n rows of w values: src.size() == n*w
            - dest.size() == m*w
            - dest is distinct from src and index
        ensures
            - #dest row j == src row index[j], for j < m: the rows of the tokens each expert
              reads, the experts one after the other.
    !*/

    void scatter_add_rows (
        tensor& dest,
        const tensor& src,
        const tensor& index
    );
    /*!
        requires
            - as for gather_rows(), the roles of dest and src exchanged: src holds m rows of w
              values, dest n rows, and index.size() == m
        ensures
            - Adds src row j to dest row index[j], for j < m: the backward pass of
              gather_rows().  The rows of src sent to the same row of dest add up, with CUDA in
              an order the device chooses.
    !*/

    void mix_rows_gradient (
        tensor& src_grad,
        tensor& weights_grad,
        const tensor& gradient_input,
        const tensor& src,
        const tensor& weights,
        long per_row
    );
    /*!
        requires
            - src, weights and per_row as for mix_rows(), gradient_input of the size of its
              dest
            - have_same_dimensions(src_grad, src) and have_same_dimensions(weights_grad,
              weights), src_grad and weights_grad distinct from each other and from the other
              tensors
        ensures
            - Let f(src, weights) == dot(gradient_input, dest) for the dest of mix_rows().
              This function assigns the gradients of f with respect to src and weights to
              #src_grad and #weights_grad.
    !*/

    void squared_relu_gradient (
        tensor& grad,
        const tensor& dest,
        const tensor& gradient_input
    );
    /*!
        requires
            - have_same_dimensions(dest, gradient_input) and have_same_dimensions(dest, grad)
        ensures
            - dest is what squared_relu() made of some x.  Let f(x) == dot(gradient_input,
              dest).  This function computes the gradient of f with respect to x,
              2*sqrt(dest)*gradient_input, and assigns it to grad when
              is_same_object(grad, gradient_input), adds it to grad otherwise.
    !*/

// ----------------------------------------------------------------------------------------

}}

#ifdef NO_MAKEFILE
#include "tensor_tools.cpp"
#endif

#endif // DLIB_TeNSOR_TOOLS_H_


