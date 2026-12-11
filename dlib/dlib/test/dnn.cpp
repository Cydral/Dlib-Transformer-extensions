// Copyright (C) 2015  Davis E. King (davis@dlib.net)
// License: Boost Software License   See LICENSE.txt for the full license.


#include <sstream>
#include <cstring>
#include <string>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <random>
#include <numeric>
#include <functional>
#include "../dnn.h"

#include "tester.h"

#ifndef __INTELLISENSE__

namespace
{

    using namespace test;
    using namespace dlib;
    using namespace std;

    logger dlog("test.dnn");

// ----------------------------------------------------------------------------------------

    template <typename T>
    float compare_gradients (
        const tensor& t,
        T grad
    )
    {
        float max_error = 0;
        auto p = t.host();
        for (size_t i = 0; i < t.size(); ++i)
        {
            max_error = std::max(max_error, std::abs(p[i]-grad(i)));
        }
        return max_error;
    }

// ----------------------------------------------------------------------------------------

    void test_tanh()
    {
        using namespace dlib::tt;
        print_spinner();
        resizable_tensor src, dest, gradient_input;
        src = matrix_cast<float>(gaussian_randm(5,5, 0));
        dest = matrix_cast<float>(gaussian_randm(5,5, 1));
        gradient_input = matrix_cast<float>(gaussian_randm(5,5, 2));



        auto grad_src = [&](long idx) {
            auto f = [&](float eps) {
                const float old = src.host()[idx];
                src.host()[idx] += eps;
                tanh(dest, src);
                float result = dot(gradient_input, dest);
                src.host()[idx] = old;
                return result;
            };
            const float eps = 0.01;
            return (f(+eps)-f(-eps))/(2*eps);
        };

        resizable_tensor src_grad;
        src_grad.copy_size(src);
        src_grad = 0;

        tanh(dest, src);
        tanh_gradient(src_grad, dest, gradient_input);

        auto grad_error = compare_gradients(src_grad, grad_src);
        dlog << LINFO << "src error: " << grad_error;
        DLIB_TEST(grad_error < 0.001);
    }

    void test_sigmoid()
    {
        using namespace dlib::tt;
        print_spinner();
        resizable_tensor src, dest, gradient_input;
        src = matrix_cast<float>(gaussian_randm(5,5, 0));
        dest = matrix_cast<float>(gaussian_randm(5,5, 1));
        gradient_input = matrix_cast<float>(gaussian_randm(5,5, 2));



        auto grad_src = [&](long idx) {
            auto f = [&](float eps) {
                const float old = src.host()[idx];
                src.host()[idx] += eps;
                sigmoid(dest, src);
                float result = dot(gradient_input, dest);
                src.host()[idx] = old;
                return result;
            };
            const float eps = 0.01;
            return (f(+eps)-f(-eps))/(2*eps);
        };

        resizable_tensor src_grad;
        src_grad.copy_size(src);
        src_grad = 0;

        sigmoid(dest, src);
        sigmoid_gradient(src_grad, dest, gradient_input);

        auto grad_error = compare_gradients(src_grad, grad_src);
        dlog << LINFO << "src error: " << grad_error;
        DLIB_TEST(grad_error < 0.001);
    }

    void test_softmax()
    {
        using namespace dlib::tt;
        print_spinner();
        const long nr = 3;
        const long nc = 3;
        resizable_tensor src(5,5,nr,nr), dest(5,5,nr,nc), gradient_input(5,5,nr,nc);
        tt::tensor_rand rnd;
        rnd.fill_uniform(src);
        rnd.fill_uniform(dest);
        // fill like this as a test of the assignment operator.
        gradient_input = matrix_cast<float>(gaussian_randm(5,5*nr*nc, 2));



        auto grad_src = [&](long idx) {
            auto f = [&](float eps) {
                const float old = src.host()[idx];
                src.host()[idx] += eps;
                tt::softmax(dest, src);
                float result = dot(gradient_input, dest);
                src.host()[idx] = old;
                return result;
            };
            const float eps = 0.01;
            return (f(+eps)-f(-eps))/(2*eps);
        };

        resizable_tensor src_grad;
        src_grad.copy_size(src);
        src_grad = 0;

        tt::softmax(dest, src);
        softmax_gradient(src_grad, dest, gradient_input);

        auto grad_error = compare_gradients(src_grad, grad_src);
        dlog << LINFO << "src error: " << grad_error;
        DLIB_TEST(grad_error < 0.001);

#ifdef DLIB_USE_CUDA
        resizable_tensor src1 = src;
        resizable_tensor src2 = src;
        resizable_tensor dest1, dest2;
        dest1.copy_size(src);
        dest2.copy_size(src);
        cuda::softmax_all(dest1, src1);
        cpu::softmax_all(dest2, src2);
        DLIB_TEST_MSG(max(abs(mat(dest1)-mat(dest2))) < 1e-5, max(abs(mat(dest1)-mat(dest2))));
#endif
    }

    void test_softmaxm()
    {
        print_spinner();
        using net_type = tag1<softmaxm<tag2<input<matrix<float>>>>>;
        net_type net;

        // Initialization
        dlib::rand rnd(std::rand());
        const long nr = 2, nc = 3;
        const int n_samples = 3;
        std::vector<matrix<float>> x(n_samples);
        matrix<float> xtmp(nr, nc);
        for (int ii = 0; ii < n_samples; ++ii) {
            for (int jj = 0; jj < nr; ++jj)
                for (int kk = 0; kk < nc; ++kk) {
                    float r = rnd.get_random_gaussian();
                    if (r > 1 || r < -1) r = -std::numeric_limits<float>::infinity();
                    xtmp(jj, kk) = r;
                }
            x[ii] = xtmp;
        }

        // Convert input matrix to tensor
        resizable_tensor input_tensor;
        net.to_tensor(&x[0], &x[0] + n_samples, input_tensor);
        net.forward(input_tensor);

        // Expected output tensor
        resizable_tensor expected_output;
        expected_output.copy_size(input_tensor);
        for (int ii = 0; ii < n_samples; ++ii) {
            for (int jj = 0; jj < nr; ++jj) {
                matrix<float> m(1, nc);
                bool all_neg_inf = true;
                for (int kk = 0; kk < nc; ++kk) {
                    m(0, kk) = input_tensor.host()[tensor_index(input_tensor, ii, 0, jj, kk)];
                    if (m(0, kk) > -std::numeric_limits<float>::infinity()) all_neg_inf = false;
                }

                matrix<float> r(1, nc);
                if (all_neg_inf)
                    for (int kk = 0; kk < nc; ++kk) r(0, kk) = 0.0f;
                else {
                    // Stabilize the computation by subtracting the max value
                    float max_val = max(m);
                    matrix<float> exp_m = exp(m - max_val);
                    float sum_exp = sum(exp_m) + std::numeric_limits<float>::epsilon();
                    r = exp_m / sum_exp;
                }
                for (int kk = 0; kk < nc; ++kk)
                    expected_output.host()[tensor_index(expected_output, ii, 0, jj, kk)] = r(0, kk);
            }
        }

        // Compare output tensor with expected output
        auto& net_output = layer<tag1>(net).get_output();
        DLIB_TEST(max(abs(mat(net_output) - mat(expected_output))) < 1e-5);

        // Compare CPU and CUDA utility functions
        resizable_tensor output_tensor, cpu_grad, gradient_input;
        output_tensor.copy_size(input_tensor);
        cpu_grad.copy_size(input_tensor);
        cpu_grad = 0;
        gradient_input.copy_size(input_tensor);
        randomize_parameters(gradient_input, nr + nc, rnd);
        cpu::softmax(output_tensor, input_tensor, operation_mode::PLANE_WISE);
        cpu::softmax_gradient(cpu_grad, output_tensor, gradient_input, operation_mode::PLANE_WISE);
        DLIB_TEST(max(abs(mat(output_tensor) - mat(expected_output))) < 1e-5);
#ifdef DLIB_USE_CUDA
        resizable_tensor cuda_grad;
        cuda_grad.copy_size(input_tensor);
        cuda_grad = 0;
        cuda::softmax(output_tensor, input_tensor, operation_mode::PLANE_WISE);
        cuda::softmax_gradient(cuda_grad, output_tensor, gradient_input, operation_mode::PLANE_WISE);
        DLIB_TEST(max(abs(mat(output_tensor) - mat(expected_output))) < 1e-5);
        DLIB_TEST(max(abs(mat(cuda_grad) - mat(cpu_grad))) < 1e-5);
#endif
    }

    void test_softmax_all()
    {
        using namespace dlib::tt;
        print_spinner();
        const long nr = 3;
        const long nc = 3;
        resizable_tensor src(5,5,nr,nc), dest(5,5,nr,nc), gradient_input(5,5,nr,nc);
        tt::tensor_rand rnd;
        rnd.fill_uniform(src);
        rnd.fill_uniform(dest);
        // fill like this as a test of the assignment operator.
        gradient_input = matrix_cast<float>(gaussian_randm(5,5*nr*nc, 2));



        auto grad_src = [&](long idx) {
            auto f = [&](float eps) {
                const float old = src.host()[idx];
                src.host()[idx] += eps;
                tt::softmax_all(dest, src);
                float result = dot(gradient_input, dest);
                src.host()[idx] = old;
                return result;
            };
            const float eps = 0.01;
            return (f(+eps)-f(-eps))/(2*eps);
        };

        resizable_tensor src_grad;
        src_grad.copy_size(src);
        src_grad = 0;

        tt::softmax_all(dest, src);
        softmax_all_gradient(src_grad, dest, gradient_input);

        auto grad_error = compare_gradients(src_grad, grad_src);
        dlog << LINFO << "src error: " << grad_error;
        DLIB_TEST(grad_error < 0.001);

#ifdef DLIB_USE_CUDA
        resizable_tensor src1 = src;
        resizable_tensor src2 = src;
        resizable_tensor dest1, dest2;
        dest1.copy_size(src);
        dest2.copy_size(src);
        cuda::softmax_all(dest1, src1);
        cpu::softmax_all(dest2, src2);
        DLIB_TEST_MSG(max(abs(mat(dest1)-mat(dest2))) < 1e-5, max(abs(mat(dest1)-mat(dest2))));
#endif
    }

    void test_mish()
    {
#ifdef DLIB_USE_CUDA
        // make sure that cuda::mish and cpu::mish return the same results
        using namespace dlib::tt;
        print_spinner();
        const long n = 4;
        const long k = 5;
        const long nr = 3;
        const long nc = 3;
        resizable_tensor src(n,k,nr,nc);
        tt::tensor_rand rnd;
        rnd.fill_gaussian(src);

        resizable_tensor dest1, dest2;
        dest1.copy_size(src);
        dest2.copy_size(src);
        // initialize to different values in order to make sure the output is actually changed
        dest1 = 1;
        dest2 = 2;
        cuda::mish(dest1, src);
        cpu::mish(dest2, src);
        DLIB_TEST_MSG(max(abs(mat(dest1) - mat(dest2))) < 1e-6, max(abs(mat(dest1) - mat(dest2))));
#endif // DLIB_USE_CUDA
    }

    void test_leaky_relu()
    {
#ifdef DLIB_USE_CUDA
        using namespace dlib::tt;
        print_spinner();
        const long n = 4;
        const long k = 5;
        const long nr = 3;
        const long nc = 3;
        const float alpha = 0.01;
        resizable_tensor src(n, k, nr, nc);
        tt::tensor_rand rnd;
        rnd.fill_gaussian(src);
        resizable_tensor dest_cuda, dest_cpu;
        dest_cuda.copy_size(src);
        dest_cpu.copy_size(src);
        // initialize to different values in order to make sure the output is actually changed
        dest_cuda = 1;
        dest_cpu = 2;
        cuda::leaky_relu(dest_cuda, src, alpha);
        cpu::leaky_relu(dest_cpu, src, alpha);

        DLIB_TEST_MSG(max(abs(mat(dest_cuda) - mat(dest_cpu))) < 1e-7, max(abs(mat(dest_cuda) - mat(dest_cpu))));
#endif // DLIB_USE_CUDA
    }

    void test_clipped_relu()
    {
#ifdef DLIB_USE_CUDA
        using namespace dlib::tt;
        print_spinner();
        const long n = 4;
        const long k = 5;
        const long nr = 3;
        const long nc = 3;
        const float ceiling = 6.0f;
        resizable_tensor src(n, k, nr, nc);
        tt::tensor_rand rnd;
        rnd.fill_gaussian(src, 0, 3);
        resizable_tensor dest_cuda, dest_cpu;
        dest_cuda.copy_size(src);
        dest_cpu.copy_size(src);
        // initialize to different values in order to make sure the output is actually changed
        dest_cuda = 1;
        dest_cpu = 2;
        cuda::clipped_relu(dest_cuda, src, ceiling);
        cpu::clipped_relu(dest_cpu, src, ceiling);
        auto error = max(abs(mat(dest_cuda) - mat(dest_cpu)));
        DLIB_TEST_MSG(error < 1e-7, "error: " << error);

        // test gradients
        resizable_tensor grad_cuda, grad_cpu, grad_input;
        grad_cuda.copy_size(src);
        grad_cpu.copy_size(src);
        grad_input.copy_size(src);
        rnd.fill_uniform(grad_input);
        grad_cuda = 0;
        grad_cpu = 0;
        cuda::clipped_relu_gradient(grad_cuda, dest_cuda, grad_input, ceiling);
        cpu::clipped_relu_gradient(grad_cpu, dest_cpu, grad_input, ceiling);
        error = max(abs(mat(grad_cuda) - mat(grad_cpu)));
        DLIB_TEST_MSG(error < 1e-7, "error: " << error);
#endif // DLIB_USE_CUDA
    }

    void test_elu()
    {
#ifdef DLIB_USE_CUDA
        using namespace dlib::tt;
        print_spinner();
        const long n = 4;
        const long k = 5;
        const long nr = 3;
        const long nc = 3;
        const float alpha = 1.0f;
        resizable_tensor src(n, k, nr, nc);
        tt::tensor_rand rnd;
        rnd.fill_gaussian(src);
        resizable_tensor dest_cuda, dest_cpu;
        dest_cuda.copy_size(src);
        dest_cpu.copy_size(src);
        // initialize to different values in order to make sure the output is actually changed
        dest_cuda = 1;
        dest_cpu = 2;
        cuda::elu(dest_cuda, src, alpha);
        cpu::elu(dest_cpu, src, alpha);
        auto error = max(abs(mat(dest_cuda) - mat(dest_cpu)));
        DLIB_TEST_MSG(error < 1e-7, "error: " << error);
        // test gradients
        resizable_tensor grad_cuda, grad_cpu, grad_input;
        grad_cuda.copy_size(src);
        grad_cpu.copy_size(src);
        grad_input.copy_size(src);
        rnd.fill_gaussian(grad_input);
        grad_cuda = 0;
        grad_cpu = 0;
        cuda::elu_gradient(grad_cuda, dest_cuda, grad_input, alpha);
        cpu::elu_gradient(grad_cpu, dest_cpu, grad_input, alpha);
        error = max(abs(mat(grad_cuda) - mat(grad_cpu)));
        DLIB_TEST_MSG(error < 1e-6, "error: " << error);
#endif // DLIB_USE_CUDA
    }

    void test_gelu()
    {
#ifdef DLIB_USE_CUDA
        // make sure that cuda::gelu and cpu::gelu return the same results
        using namespace dlib::tt;
        print_spinner();
        const long n = 4;
        const long k = 5;
        const long nr = 3;
        const long nc = 3;
        resizable_tensor src(n,k,nr,nc);
        tt::tensor_rand rnd;
        rnd.fill_gaussian(src);

        resizable_tensor dest1, dest2;
        dest1.copy_size(src);
        dest2.copy_size(src);
        // initialize to different values in order to make sure the output is actually changed
        dest1 = 1;
        dest2 = 2;
        cuda::gelu(dest1, src);
        cpu::gelu(dest2, src);
        DLIB_TEST_MSG(max(abs(mat(dest1) - mat(dest2))) < 1e-6, max(abs(mat(dest1) - mat(dest2))));
#endif // DLIB_USE_CUDA
    }

    void test_smelu()
    {
#ifdef DLIB_USE_CUDA
        using namespace dlib::tt;
        print_spinner();
        const long n = 4;
        const long k = 5;
        const long nr = 3;
        const long nc = 3;
        const float beta = 1;
        resizable_tensor src(n, k, nr, nc);
        tt::tensor_rand rnd;
        rnd.fill_gaussian(src);
        resizable_tensor dest_cuda, dest_cpu;
        dest_cuda.copy_size(src);
        dest_cpu.copy_size(src);
        // initialize to different values in order to make sure the output is actually changed
        dest_cuda = 1;
        dest_cpu = 2;
        cuda::smelu(dest_cuda, src, beta);
        cpu::smelu(dest_cpu, src, beta);

        DLIB_TEST_MSG(max(abs(mat(dest_cuda) - mat(dest_cpu))) < 1e-7, max(abs(mat(dest_cuda) - mat(dest_cpu))));
#endif // DLIB_USE_CUDA
    }

    void test_silu()
    {
#ifdef DLIB_USE_CUDA
        using namespace dlib::tt;
        print_spinner();
        const long n = 4;
        const long k = 5;
        const long nr = 3;
        const long nc = 3;
        resizable_tensor src(n, k, nr, nc);
        tt::tensor_rand rnd;
        rnd.fill_gaussian(src);
        resizable_tensor dest_cuda, dest_cpu;
        dest_cuda.copy_size(src);
        dest_cpu.copy_size(src);
        // initialize to different values in order to make sure the output is actually changed
        dest_cuda = 1;
        dest_cpu = 2;
        cuda::silu(dest_cuda, src);
        cpu::silu(dest_cpu, src);

        DLIB_TEST_MSG(max(abs(mat(dest_cuda) - mat(dest_cpu))) < 1e-6, max(abs(mat(dest_cuda) - mat(dest_cpu))));
#endif // DLIB_USE_CUDA
    }

    void test_batch_normalize()
    {
        using namespace dlib::tt;
        print_spinner();
        resizable_tensor src, gamma, beta, dest, dest2, dest3, means, vars, gradient_input;
        src = matrix_cast<float>(gaussian_randm(5,5, 0) + 10);
        gamma = matrix_cast<float>(gaussian_randm(1,5, 1));
        beta = matrix_cast<float>(gaussian_randm(1,5, 2));
        gradient_input = matrix_cast<float>(gaussian_randm(5,5, 3));

        gamma = 1;
        beta = 0;

        resizable_tensor running_means;
        resizable_tensor running_variances;
        batch_normalize(DEFAULT_BATCH_NORM_EPS,dest, means, vars, 1, running_means, running_variances, src, gamma, beta);
        const double scale = (src.num_samples())/(src.num_samples()-1.0);
        // Turn back into biased variance estimate because that's how batch_normalize() works, so if we want to match it this is necessary.
        running_variances = mat(running_variances)/scale; 
        batch_normalize_inference(DEFAULT_BATCH_NORM_EPS,dest2, src, gamma, beta, running_means, running_variances);
        DLIB_TEST_MSG(max(abs(mat(dest2)-mat(dest))) < 1e-5, max(abs(mat(dest2)-mat(dest))));
        cpu::batch_normalize_inference(DEFAULT_BATCH_NORM_EPS,dest3, src, gamma, beta, running_means, running_variances);
        DLIB_TEST_MSG(max(abs(mat(dest3)-mat(dest))) < 1e-5, max(abs(mat(dest3)-mat(dest))));


        auto grad_src = [&](long idx) {
            auto f = [&](float eps) {
                const float old = src.host()[idx];
                src.host()[idx] += eps;
                batch_normalize(DEFAULT_BATCH_NORM_EPS,dest, means, vars, 1, running_means, running_variances, src, gamma, beta);
                float result = dot(gradient_input, dest);
                src.host()[idx] = old;
                return result;
            };
            const float eps = 0.01;
            return (f(+eps)-f(-eps))/(2*eps);
        };
        auto grad_gamma = [&](long idx) {
            auto f = [&](float eps) {
                const float old = gamma.host()[idx];
                gamma.host()[idx] += eps;
                batch_normalize(DEFAULT_BATCH_NORM_EPS,dest, means, vars, 1, running_means, running_variances, src, gamma, beta);
                float result = dot(gradient_input, dest);
                gamma.host()[idx] = old;
                return result;
            };
            const float eps = 0.01;
            return (f(+eps)-f(-eps))/(2*eps);
        };
        auto grad_beta = [&](long idx) {
            auto f = [&](float eps) {
                const float old = beta.host()[idx];
                beta.host()[idx] += eps;
                batch_normalize(DEFAULT_BATCH_NORM_EPS,dest, means, vars, 1, running_means, running_variances, src, gamma, beta);
                float result = dot(gradient_input, dest);
                beta.host()[idx] = old;
                return result;
            };
            const float eps = 0.01;
            return (f(+eps)-f(-eps))/(2*eps);
        };

        resizable_tensor src_grad, gamma_grad, beta_grad;
        src_grad.copy_size(src);
        gamma_grad.copy_size(gamma);
        beta_grad.copy_size(beta);
        src_grad = 0;
        gamma_grad = 8;
        beta_grad = 8;

        batch_normalize_gradient(DEFAULT_BATCH_NORM_EPS,gradient_input, means, vars, src, gamma, src_grad, gamma_grad, beta_grad);

        auto grad_error = compare_gradients(src_grad, grad_src);
        dlog << LINFO << "src error: " << grad_error;
        DLIB_TEST(grad_error < 0.001);

        grad_error = compare_gradients(gamma_grad, grad_gamma);
        dlog << LINFO << "gamma error: " << grad_error;
        DLIB_TEST(grad_error < 0.001);

        grad_error = compare_gradients(beta_grad, grad_beta);
        dlog << LINFO << "beta error: " << grad_error;
        DLIB_TEST(grad_error < 0.001);
    }

    void test_batch_normalize_conv()
    {
        using namespace dlib::tt;
        print_spinner();
        resizable_tensor src(5,5,4,4), gamma, beta, dest, dest2, dest3, means, vars, gradient_input(5,5,4,4);
        tt::tensor_rand rnd;
        rnd.fill_gaussian(src,10);
        rnd.fill_gaussian(gradient_input);
        gamma = matrix_cast<float>(gaussian_randm(1,5, 1));
        beta = matrix_cast<float>(gaussian_randm(1,5, 2));

        gamma = 1;
        beta = 0;

        resizable_tensor running_means;
        resizable_tensor running_variances;
        batch_normalize_conv(DEFAULT_BATCH_NORM_EPS,dest, means, vars, 1, running_means, running_variances, src, gamma, beta);
        const double scale = (src.num_samples()*src.nr()*src.nc())/(src.num_samples()*src.nr()*src.nc()-1.0);
        // Turn back into biased variance estimate because that's how
        // batch_normalize_conv() works, so if we want to match it this is necessary.
        running_variances = mat(running_variances)/scale; 
        batch_normalize_conv_inference(DEFAULT_BATCH_NORM_EPS,dest2, src, gamma, beta, running_means, running_variances);
        DLIB_TEST(max(abs(mat(dest2)-mat(dest))) < 1e-5);
        cpu::batch_normalize_conv_inference(DEFAULT_BATCH_NORM_EPS,dest3, src, gamma, beta, running_means, running_variances);
        DLIB_TEST(max(abs(mat(dest3)-mat(dest))) < 1e-5);


        auto grad_src = [&](long idx) {
            auto f = [&](float eps) {
                const float old = src.host()[idx];
                src.host()[idx] += eps;
                batch_normalize_conv(DEFAULT_BATCH_NORM_EPS,dest, means, vars, 1, running_means, running_variances, src, gamma, beta);
                float result = dot(gradient_input, dest);
                src.host()[idx] = old;
                return result;
            };
            const float eps = 0.01;
            return (f(+eps)-f(-eps))/(2*eps);
        };
        auto grad_gamma = [&](long idx) {
            auto f = [&](float eps) {
                const float old = gamma.host()[idx];
                gamma.host()[idx] += eps;
                batch_normalize_conv(DEFAULT_BATCH_NORM_EPS,dest, means, vars, 1, running_means, running_variances, src, gamma, beta);
                float result = dot(gradient_input, dest);
                gamma.host()[idx] = old;
                return result;
            };
            const float eps = 0.01;
            return (f(+eps)-f(-eps))/(2*eps);
        };
        auto grad_beta = [&](long idx) {
            auto f = [&](float eps) {
                const float old = beta.host()[idx];
                beta.host()[idx] += eps;
                batch_normalize_conv(DEFAULT_BATCH_NORM_EPS,dest, means, vars, 1, running_means, running_variances, src, gamma, beta);
                float result = dot(gradient_input, dest);
                beta.host()[idx] = old;
                return result;
            };
            const float eps = 0.01;
            return (f(+eps)-f(-eps))/(2*eps);
        };


        resizable_tensor src_grad, gamma_grad, beta_grad;
        src_grad.copy_size(src);
        gamma_grad.copy_size(gamma);
        beta_grad.copy_size(beta);
        src_grad = 0;
        gamma_grad = 9;
        beta_grad = 9;

        batch_normalize_conv_gradient(DEFAULT_BATCH_NORM_EPS,gradient_input, means, vars, src, gamma, src_grad, gamma_grad, beta_grad);


        auto grad_error = compare_gradients(src_grad, grad_src);
        dlog << LINFO << "src error: " << grad_error;
        DLIB_TEST(grad_error < 0.001);

        grad_error = compare_gradients(gamma_grad, grad_gamma);
        dlog << LINFO << "gamma error: " << grad_error;
        DLIB_TEST(grad_error < 0.001);

        grad_error = compare_gradients(beta_grad, grad_beta);
        dlog << LINFO << "beta error: " << grad_error;
        DLIB_TEST(grad_error < 0.001);

    }

// ----------------------------------------------------------------------------------------

    void test_layer_normalize()
    {
        resizable_tensor x(2, 3, 4, 5);
        resizable_tensor y_cpu(x);
        tt::tensor_rand rnd(0);
        rnd.fill_uniform(x);
        resizable_tensor means_cpu(x.num_samples()), invstds_cpu(x.num_samples());
        resizable_tensor gamma(1, x.k(), 1, 1), beta(1, x.k(), 1, 1);
        gamma = 1;
        beta = 0;
        const float eps = 1e-5;
        cpu::layer_normalize(eps, y_cpu, means_cpu, invstds_cpu, x, gamma, beta);
        // check that the mean and var per sample are 0 and 1
        const float* p = y_cpu.host();
        for (long n = 0; n < y_cpu.num_samples(); ++n)
        {
            running_stats<float> rs;
            for (long k = 0; k < y_cpu.k(); ++k)
            {
                for (long r = 0; r < y_cpu.nr(); ++r)
                {
                    for (long c = 0; c < y_cpu.nc(); ++c)
                    {
                        rs.add(p[tensor_index(y_cpu, n, k, r, c)]);
                    }
                }
            }
            DLIB_TEST(::std::abs(rs.mean()) < 1e-6);
            DLIB_TEST(::std::abs(rs.stddev() - 1.0f) < 0.01);
        }
        // check that the CPU and the CUDA implementation are equivalent
#ifdef DLIB_USE_CUDA
        resizable_tensor y_cuda(x);
        resizable_tensor means_cuda(x.num_samples()), invstds_cuda(x.num_samples());
        cuda::layer_normalize(eps, y_cuda, means_cuda, invstds_cuda, x, gamma, beta);
        DLIB_TEST(max(abs(mat(y_cpu) - mat(y_cuda))) < 1e-5);
        DLIB_TEST(max(abs(mat(means_cpu) - mat(means_cuda))) < 1e-5);
        DLIB_TEST(max(abs(mat(invstds_cpu) - mat(invstds_cuda))) < 1e-5);
        resizable_tensor gradient_input(x);
        resizable_tensor src_grad_cpu(x), gamma_grad_cpu(1, x.k(), 1, 1), beta_grad_cpu(1, x.k(), 1, 1);
        resizable_tensor src_grad_cuda(x), gamma_grad_cuda(1, x.k(), 1, 1), beta_grad_cuda(1, x.k(), 1, 1);
        resizable_tensor dmeans_cpu, dvars_cpu, dmeans_cuda, dvars_cuda;
        rnd.fill_gaussian(gradient_input);
        src_grad_cpu = 0;
        src_grad_cuda = 0;
        cpu::layer_normalize_gradient(eps, gradient_input, means_cpu, invstds_cpu, x, gamma, src_grad_cpu, gamma_grad_cpu, beta_grad_cpu, dmeans_cpu, dvars_cpu);
        cuda::layer_normalize_gradient(eps, gradient_input, means_cuda, invstds_cuda, x, gamma, src_grad_cuda, gamma_grad_cuda, beta_grad_cuda, dmeans_cuda, dvars_cuda);
        DLIB_TEST(max(abs(mat(src_grad_cpu) - mat(src_grad_cuda))) < 1e-5);
        DLIB_TEST(max(abs(mat(gamma_grad_cpu) - mat(gamma_grad_cuda))) < 1e-5);
        DLIB_TEST(max(abs(mat(beta_grad_cpu) - mat(beta_grad_cuda))) < 1e-5);
        DLIB_TEST(max(abs(mat(dmeans_cpu) - mat(dmeans_cuda))) < 1e-4);
        DLIB_TEST(max(abs(mat(dvars_cpu) - mat(dvars_cuda))) < 1e-4);
#endif
    }

// ----------------------------------------------------------------------------------------

// ----------------------------------------------------------------------------------------

    void test_rms_normalize_one_axis(bool axis_is_nc, const char* label)
    {
        dlog << LINFO << "  rms_normalize axis=" << label;

        // Choose a 4D tensor where both k() and nc() are > 1 to exercise both
        // conventions on a non-trivial layout (similar to an image-shaped tensor).
        resizable_tensor x(2, 3, 4, 5);
        tt::tensor_rand rnd(0);
        rnd.fill_gaussian(x);

        const long emb_dim = axis_is_nc ? x.nc() : x.k();
        resizable_tensor gamma(1, 1, 1, emb_dim);
        // Use a non-trivial gamma so multiplication by gamma is actually exercised.
        for (size_t i = 0; i < gamma.size(); ++i)
            gamma.host()[i] = 1.0f + 0.1f * static_cast<float>(i);

        const float eps = 1e-5f;

        // FORWARD (CPU)
        resizable_tensor y_cpu(x);
        resizable_tensor scale_cpu;
        cpu::rms_normalize(eps, y_cpu, scale_cpu, x, gamma, axis_is_nc);

        // Check that scale has the expected shape.
        if (axis_is_nc)
        {
            DLIB_TEST(scale_cpu.num_samples() == x.num_samples()
                && scale_cpu.k() == x.k()
                && scale_cpu.nr() == x.nr()
                && scale_cpu.nc() == 1);
        }
        else
        {
            DLIB_TEST(scale_cpu.num_samples() == x.num_samples()
                && scale_cpu.k() == 1
                && scale_cpu.nr() == x.nr()
                && scale_cpu.nc() == x.nc());
        }

        // Check the forward result by recomputing each output element manually.
        const float* p_x = x.host();
        const float* p_y = y_cpu.host();
        const float* p_scale = scale_cpu.host();
        const float* p_gamma = gamma.host();
        bool forward_error = false;
        for (long n = 0; n < x.num_samples(); ++n)
            for (long k = 0; k < x.k(); ++k)
                for (long r = 0; r < x.nr(); ++r)
                    for (long c = 0; c < x.nc(); ++c)
                    {
                        const long src_idx = tensor_index(x, n, k, r, c);
                        float scale_val, gamma_val;
                        if (axis_is_nc)
                        {
                            const long sc_idx = ((n * x.k() + k) * x.nr() + r) * 1 + 0;
                            scale_val = p_scale[sc_idx];
                            gamma_val = p_gamma[c];
                        }
                        else
                        {
                            const long sc_idx = (n * x.nr() + r) * x.nc() + c;
                            scale_val = p_scale[sc_idx];
                            gamma_val = p_gamma[k];
                        }
                        const float expected = p_x[src_idx] * scale_val * gamma_val;
                        const float got = p_y[src_idx];
                        if (std::abs(got - expected) >= 1e-5f) forward_error = true;
                    }
        DLIB_TEST(!forward_error);

        // BACKWARD (CPU)
        resizable_tensor gradient_input(x);
        rnd.fill_gaussian(gradient_input);

        resizable_tensor src_grad_cpu(x);
        resizable_tensor gamma_grad_cpu;
        gamma_grad_cpu.copy_size(gamma);
        resizable_tensor dscale_cpu;
        src_grad_cpu = 0;
        cpu::rms_normalize_gradient(gradient_input, scale_cpu, x, gamma,
            src_grad_cpu, gamma_grad_cpu, dscale_cpu, axis_is_nc);

        // Cross-check src_grad against the analytical formula:
        //   src_grad[n,k,r,c] = grad_in[n,k,r,c] * gamma_factor * inv_rms
        //                     + dscale[group] * 2 * src[n,k,r,c] / norm_size
        // where group, inv_rms and norm_size depend on the axis.
        const float* p_grad_in = gradient_input.host();
        const float* p_src_grad = src_grad_cpu.host();
        const float* p_dscale = dscale_cpu.host();
        const float inv_norm_size = axis_is_nc
            ? 1.0f / static_cast<float>(x.nc())
            : 1.0f / static_cast<float>(x.k());
        bool backward_error = false;
        for (long n = 0; n < x.num_samples(); ++n)
            for (long k = 0; k < x.k(); ++k)
                for (long r = 0; r < x.nr(); ++r)
                    for (long c = 0; c < x.nc(); ++c)
                    {
                        const long src_idx = tensor_index(x, n, k, r, c);
                        float inv_rms, ds, gamma_val;
                        if (axis_is_nc)
                        {
                            const long sc_idx = (n * x.k() + k) * x.nr() + r;
                            inv_rms = p_scale[sc_idx];
                            ds = p_dscale[sc_idx];
                            gamma_val = p_gamma[c];
                        }
                        else
                        {
                            const long sc_idx = (n * x.nr() + r) * x.nc() + c;
                            inv_rms = p_scale[sc_idx];
                            ds = p_dscale[sc_idx];
                            gamma_val = p_gamma[k];
                        }
                        const float expected = p_grad_in[src_idx] * gamma_val * inv_rms
                            + ds * 2.0f * p_x[src_idx] * inv_norm_size;
                        const float got = p_src_grad[src_idx];
                        if (std::abs(got - expected) >= 1e-4f) backward_error = true;
                    }
        DLIB_TEST(!backward_error);

        // Cross-check gamma_grad by direct recomputation:
        //   gamma_grad[i] = sum over all positions where the embedding-axis index
        //                   equals i, of grad_in[idx] * x[idx] * inv_rms[group].
        const float* p_gg = gamma_grad_cpu.host();
        bool gamma_grad_error = false;
        for (long i = 0; i < emb_dim; ++i)
        {
            float expected_gg = 0.0f;
            for (long n = 0; n < x.num_samples(); ++n)
                for (long k = 0; k < x.k(); ++k)
                    for (long r = 0; r < x.nr(); ++r)
                        for (long c = 0; c < x.nc(); ++c)
                        {
                            if (axis_is_nc)
                            {
                                if (c != i) continue;
                                const long src_idx = tensor_index(x, n, k, r, c);
                                const long sc_idx = (n * x.k() + k) * x.nr() + r;
                                expected_gg += p_grad_in[src_idx] * p_x[src_idx] * p_scale[sc_idx];
                            }
                            else
                            {
                                if (k != i) continue;
                                const long src_idx = tensor_index(x, n, k, r, c);
                                const long sc_idx = (n * x.nr() + r) * x.nc() + c;
                                expected_gg += p_grad_in[src_idx] * p_x[src_idx] * p_scale[sc_idx];
                            }
                        }
            if (std::abs(p_gg[i] - expected_gg) >= 1e-4f) gamma_grad_error = true;
        }
        DLIB_TEST(!gamma_grad_error);

        // Verify that src_grad matches the finite-difference derivative of the
        // forward output projected onto gradient_input. We pick a handful of
        // positions to perturb so the test stays fast.
        const float h = 1e-3f;
        const long positions_to_check[] = { 0, 7, 23, 47, static_cast<long>(x.size()) - 1 };
        bool numerical_error = false;
        for (long pos : positions_to_check)
        {
            if (pos < 0 || static_cast<size_t>(pos) >= x.size()) continue;
            const float orig = x.host()[pos];

            x.host()[pos] = orig + h;
            resizable_tensor y_plus, scale_plus;
            cpu::rms_normalize(eps, y_plus, scale_plus, x, gamma, axis_is_nc);

            x.host()[pos] = orig - h;
            resizable_tensor y_minus, scale_minus;
            cpu::rms_normalize(eps, y_minus, scale_minus, x, gamma, axis_is_nc);

            x.host()[pos] = orig;

            double slope = 0.0;
            for (size_t i = 0; i < y_plus.size(); ++i)
                slope += static_cast<double>(p_grad_in[i])
                * (y_plus.host()[i] - y_minus.host()[i]);
            slope /= (2.0 * h);

            const double analytical = static_cast<double>(p_src_grad[pos]);
            if (std::abs(slope - analytical) >= 1e-2) numerical_error = true;
        }
        DLIB_TEST(!numerical_error);

        // CPU vs CUDA equivalence
#ifdef DLIB_USE_CUDA
        resizable_tensor y_cuda(x);
        resizable_tensor scale_cuda;
        cuda::rms_normalize(eps, y_cuda, scale_cuda, x, gamma, axis_is_nc);
        DLIB_TEST(max(abs(mat(y_cpu) - mat(y_cuda))) < 1e-5);
        DLIB_TEST(max(abs(mat(scale_cpu) - mat(scale_cuda))) < 1e-5);

        resizable_tensor src_grad_cuda(x);
        resizable_tensor gamma_grad_cuda;
        gamma_grad_cuda.copy_size(gamma);
        resizable_tensor dscale_cuda;
        src_grad_cuda = 0;
        cuda::rms_normalize_gradient(gradient_input, scale_cuda, x, gamma,
            src_grad_cuda, gamma_grad_cuda, dscale_cuda, axis_is_nc);
        DLIB_TEST(max(abs(mat(src_grad_cpu) - mat(src_grad_cuda))) < 1e-5);
        DLIB_TEST(max(abs(mat(gamma_grad_cpu) - mat(gamma_grad_cuda))) < 1e-5);
        DLIB_TEST(max(abs(mat(dscale_cpu) - mat(dscale_cuda))) < 1e-5);
#endif
    }

    void test_rms_normalize()
    {
        // Cover both supported conventions of the rms_normalize primitive:
        //   axis = nc : embedding axis on nc() (linear-style; LLaMA convention).
        //   axis = k  : embedding axis on k()  (fc-style and channel-norm on
        //               image-shaped [B, C, H, W] tensors).
        test_rms_normalize_one_axis(true, "nc");
        test_rms_normalize_one_axis(false, "k");
    }

// ----------------------------------------------------------------------------------------

    void test_transpose()
    {
        const long num_samples = 2;
        const long k = 3;
        const long nr = 4;
        const long nc = 5;

        resizable_tensor input(num_samples, k, nr, nc);
        resizable_tensor output_cpu_a(num_samples, k, nc, nr);    
        tt::tensor_rand rnd(0);
        rnd.fill_uniform(input);
        resizable_tensor output_cpu_b(input);

        cpu::transpose(false, output_cpu_a, input);
        cpu::transpose(true, output_cpu_b, output_cpu_a);
        input *= 2;
        DLIB_TEST(max(abs(mat(output_cpu_b) - mat(input))) < 1e-5);

#ifdef DLIB_USE_CUDA
        input /= 2;
        resizable_tensor output_cuda_a, output_cuda_b(input);    
        output_cuda_a.copy_size(output_cpu_a);
        cuda::transpose(false, output_cuda_a, input);
        cuda::transpose(true, output_cuda_b, output_cuda_a);
        DLIB_TEST(max(abs(mat(output_cpu_a) - mat(output_cuda_a))) < 1e-5);
        DLIB_TEST(max(abs(mat(output_cpu_b) - mat(output_cuda_b))) < 1e-5);
#endif
    }

// ----------------------------------------------------------------------------------------

    void test_positional_encodings()
    {
        print_spinner();
        using net_type = tag1<positional_encodings<input<matrix<float>>>>;
        net_type net;

        const unsigned long sequence_dim = 4;
        const unsigned long embedding_dim = 6;
        const unsigned long n_samples = 1, n_channels = 1;
        matrix<float> input_data(sequence_dim, embedding_dim);
        input_data = 0.0f;
    
        resizable_tensor input_tensor(n_samples, n_channels, sequence_dim, embedding_dim);
        std::vector<matrix<float>> x(n_samples);
        x[0] = input_data;
        net.to_tensor(&x[0], &x[0] + n_samples, input_tensor);
        net.forward(input_tensor);

        matrix<float> expected_output(sequence_dim, embedding_dim);
        const float n = 10000.0f;
        for (unsigned long r = 0; r < sequence_dim; ++r) {
            for (unsigned long c = 0; c < embedding_dim; ++c) {
                float theta = static_cast<float>(r) / std::pow(n, static_cast<float>(c) / embedding_dim);
                expected_output(r, c) = (c % 2 == 0) ? std::sin(theta) : std::cos(theta);
            }
        }    

        auto& net_output = layer<tag1>(net).get_output();
        DLIB_TEST(max(abs(mat(net_output) - expected_output)) < 1e-5);
    }

// ----------------------------------------------------------------------------------------

    void test_embeddings()
    {
        print_spinner();
        const size_t num_sequences = 100, sequence_length = 7, num_classes = 3, num_tokens = 50, embedding_length = 5;
        using net_type = loss_multiclass_log<fc<num_classes,
            relu<fc<32,relu<fc<64,
            embeddings<num_tokens, embedding_length,
            input<matrix<unsigned long, 0, 1>>>>>>>>>;
        net_type net;
        dnn_trainer<net_type> trainer(net, sgd(0, 0.9));
        trainer.set_learning_rate(1e-1);
        trainer.set_min_learning_rate(1e-4);
        trainer.set_mini_batch_size(16);
        trainer.set_max_num_epochs(500);

        dlib::rand rnd(std::rand());
        auto generate_sequences = [&](size_t num_sequences, size_t sequence_length, size_t num_tokens) {
            std::vector<matrix<unsigned long, 0, 1>> sequences;
            for (size_t i = 0; i < num_sequences; ++i)
            {
                matrix<unsigned long, 0, 1> seq(sequence_length, 1);
                for (size_t j = 0; j < sequence_length; ++j)
                    seq(j, 0) = rnd.get_random_32bit_number() % num_tokens;
                sequences.push_back(seq);
            }
            return sequences;
        };

        auto generate_labels = [&](size_t num_sequences, size_t num_classes) {
            std::vector<unsigned long> labels;
            for (size_t i = 0; i < num_sequences; ++i)
                labels.push_back(rnd.get_random_32bit_number() % num_classes);
            return labels;
        };

        auto sequences = generate_sequences(num_sequences, sequence_length, num_tokens);
        auto labels = generate_labels(num_sequences, num_classes);

        trainer.train(sequences, labels);
        std::vector<unsigned long> predicted_labels = net(sequences);
        size_t num_correct = 0;
        for (size_t i = 0; i < labels.size(); ++i)
            if (predicted_labels[i] == labels[i]) ++num_correct;

        double acc = static_cast<double>(num_correct) / labels.size();
        DLIB_TEST(acc > 0.9);
    }

// ----------------------------------------------------------------------------------------

    void test_embeddings_gradient()
    {
        print_spinner();
        // The table is the parameter of the layer, and each row receives the summed gradient of
        // the positions holding its token; a token outside the table gives nothing.
        using net_type = embeddings<5, 3, input<matrix<int, 0, 1>>>;
        net_type net;
        matrix<int, 0, 1> seq(4);
        seq = 1, 3, 1, 9;
        resizable_tensor x;
        net.to_tensor(&seq, &seq + 1, x);
        net.forward(x);
        DLIB_TEST(layer<0>(net).layer_details().get_layer_params().size() == 15);
        resizable_tensor g;
        g.copy_size(net.get_output());
        for (size_t i = 0; i < g.size(); ++i) g.host()[i] = 0.5f * i + 1;
        net.back_propagate_error(x, g);
        const tensor& pg = layer<0>(net).get_parameter_gradient();
        DLIB_TEST(pg.size() == 15);
        const float* gi = g.host();
        const float* gr = pg.host();
        for (long c = 0; c < 3; ++c)
        {
            DLIB_TEST(std::abs(gr[1 * 3 + c] - (gi[c] + gi[6 + c])) < 1e-6);
            DLIB_TEST(std::abs(gr[3 * 3 + c] - gi[3 + c]) < 1e-6);
            DLIB_TEST(gr[0 * 3 + c] == 0 && gr[2 * 3 + c] == 0 && gr[4 * 3 + c] == 0);
        }
    }

    template <typename solver_type>
    void check_embeddings_solver(const solver_type& solver, float rate, bool frozen)
    {
        /* The table learns a next-token task under the given solver, its loss falling and its
           rows moving; with a learning rate multiplier of zero it does not move at all. */
        using net_type = loss_cross_entropy_per_token<linear<16, embeddings<16, 8, input<matrix<int, 0, 1>>>>>;
        net_type net;
        dnn_trainer<net_type, solver_type> trainer(net, solver);
        trainer.set_learning_rate(rate);
        trainer.set_min_learning_rate(rate * 0.5);
        trainer.be_quiet();
        std::vector<matrix<int, 0, 1>> xs;
        std::vector<matrix<unsigned long, 0, 1>> ys;
        for (int s = 0; s < 16; ++s)
        {
            matrix<int, 0, 1> x(12);
            matrix<unsigned long, 0, 1> y(12);
            for (int i = 0; i < 12; ++i) { x(i) = (s + i) % 16; y(i) = (s + i + 1) % 16; }
            xs.push_back(x);
            ys.push_back(y);
        }
        trainer.train_one_step(xs, ys);
        trainer.get_net();
        if (frozen)
            layer<2>(net).layer_details().set_learning_rate_multiplier(0);
        const matrix<float> before = mat(layer<2>(net).layer_details().get_layer_params());
        const double first = trainer.get_average_loss();
        for (int i = 0; i < 200; ++i)
            trainer.train_one_step(xs, ys);
        trainer.get_net();
        const double moved = max(abs(mat(layer<2>(net).layer_details().get_layer_params()) - before));
        if (frozen)
        {
            DLIB_TEST(moved == 0);
        }
        else
        {
            DLIB_TEST(moved > 0);
            DLIB_TEST_MSG(trainer.get_average_loss() < 0.5 * first, trainer.get_average_loss() << " vs " << first);
        }
    }

    void test_embeddings_solvers()
    {
        print_spinner();
        for (int frozen = 0; frozen < 2; ++frozen)
        {
            check_embeddings_solver(sgd(0.0005, 0.9), 0.1f, frozen != 0);
            check_embeddings_solver(adam(0.0005, 0.9, 0.999), 0.01f, frozen != 0);
            check_embeddings_solver(adamw(0.01, 0.9, 0.98), 0.01f, frozen != 0);
            check_embeddings_solver(adam_atan2(0.01, 0.9, 0.98), 0.01f, frozen != 0);
        }
    }

// ----------------------------------------------------------------------------------------

    void test_adaptive_computation_time_network()
    {
        print_spinner();

        // Define constants
        constexpr long d_model = 16;
        constexpr long max_steps = 8;
        constexpr long hidden_factor = 4;
        constexpr int batch_size = 10;
        constexpr int seq_len = 4;

        // Define transition network (FFN with GELU activation)
        using transition_net = ffn<gelu, d_model, hidden_factor, input_tensor>;
        using net_type = act_steps<transition_net, max_steps, input_tensor>;

        net_type net;

        // Create test data directly as tensor (batch, k=1, seq_len, d_model)
        resizable_tensor input_data;
        input_data.set_size(batch_size, 1, seq_len, d_model);

        dlib::rand rnd(54321);
        for (size_t i = 0; i < input_data.size(); ++i)
            input_data.host()[i] = rnd.get_random_gaussian();

        // Forward pass simulation
        net(input_data);

        // Get output and verify dimensions
        const tensor& output = net.get_output();
        DLIB_TEST(output.num_samples() == batch_size);
        DLIB_TEST(output.k() == 1);
        DLIB_TEST(output.nr() == seq_len);
        DLIB_TEST(output.nc() == d_model);

        // Access the ACT layer for statistics
        auto& act_layer = layer<0>(net).layer_details();
        dlog << LINFO << "Network ACT ponder cost: " << act_layer.get_ponder_cost();
        dlog << LINFO << "Network ACT average steps: " << act_layer.get_average_steps();

        // Verify reasonable statistics
        // ponder_cost and avg_steps are between 1 and max_steps
        DLIB_TEST(act_layer.get_ponder_cost() >= 1.0f);
        DLIB_TEST(act_layer.get_ponder_cost() <= static_cast<float>(max_steps));
        DLIB_TEST(act_layer.get_average_steps() >= 1.0f);
        DLIB_TEST(act_layer.get_average_steps() <= static_cast<float>(max_steps));

        // Verify configuration accessors
        DLIB_TEST(act_layer.get_max_steps() == max_steps);
        DLIB_TEST(act_layer.get_halt_threshold() > 0.0f && act_layer.get_halt_threshold() <= 1.0f);
        DLIB_TEST(act_layer.get_ponder_penalty() >= 0.0f);

        dlog << LINFO << "ACT network tests completed successfully";
    }

// ----------------------------------------------------------------------------------------

    void test_rope_layer()
    {
        print_spinner();

        const long num_samples = 2;
        const long num_heads = 3;
        const long seq_len = 8;
        const long d_head = 16;

        resizable_tensor input(num_samples, num_heads, seq_len, d_head);
        resizable_tensor cos_cache(1, 1, seq_len, d_head / 2);
        resizable_tensor sin_cache(1, 1, seq_len, d_head / 2);

        tt::tensor_rand rnd(1234);
        rnd.fill_uniform(input);

        // Initialize cos/sin cache
        float* cos_ptr = cos_cache.host();
        float* sin_ptr = sin_cache.host();
        for (long pos = 0; pos < seq_len; ++pos)
        {
            for (long i = 0; i < d_head / 2; ++i)
            {
                const float angle = pos * 0.1f * (i + 1);
                const long idx = pos * (d_head / 2) + i;
                cos_ptr[idx] = std::cos(angle);
                sin_ptr[idx] = std::sin(angle);
            }
        }

        resizable_tensor output_cpu_a(input);
        cpu::apply_rotary_positional_embedding(false, output_cpu_a, cos_cache, sin_cache);  // forward
        output_cpu_a *= 2;
        cpu::apply_rotary_positional_embedding(true, output_cpu_a, cos_cache, sin_cache);   // backward
        DLIB_TEST(max(abs(mat(output_cpu_a) - mat(input) * 2)) < 1e-5);

        resizable_tensor output_cpu_b(input);
        cpu::apply_rotary_positional_embedding(false, output_cpu_b, cos_cache, sin_cache);  // forward
        cpu::apply_rotary_positional_embedding(true, output_cpu_b, cos_cache, sin_cache);   // backward
        DLIB_TEST(max(abs(mat(output_cpu_b) - mat(input))) < 1e-5);

        // Check that the CPU and the CUDA implementation are equivalent
#ifdef DLIB_USE_CUDA
        resizable_tensor input_cuda(input);
        resizable_tensor output_cuda_a(input_cuda);
        resizable_tensor output_cuda_b(input_cuda);

        cuda::apply_rotary_positional_embedding(false, output_cuda_a, cos_cache, sin_cache);
        output_cuda_a *= 2;
        cuda::apply_rotary_positional_embedding(true, output_cuda_a, cos_cache, sin_cache);

        cuda::apply_rotary_positional_embedding(false, output_cuda_b, cos_cache, sin_cache);
        cuda::apply_rotary_positional_embedding(true, output_cuda_b, cos_cache, sin_cache);

        DLIB_TEST(max(abs(mat(output_cpu_a) - mat(output_cuda_a))) < 1e-5);
        DLIB_TEST(max(abs(mat(output_cpu_b) - mat(output_cuda_b))) < 1e-5);
#endif

        dlog << LINFO << "RoPE tests completed successfully";
    }

// ----------------------------------------------------------------------------------------

    void test_basic_tensor_ops()
    {
        using namespace dlib::tt;
        print_spinner();
        resizable_tensor dest, src(3,4), A(1,4), B(1,4);
        src = 2;
        dest.copy_size(src);
        affine_transform(dest, src, 2, 3);
        dlog << LINFO << mat(dest);
        matrix<float> truth1(3,4), truth2(3,4);

        truth1 = 2;
        DLIB_TEST(max(abs(truth1-mat(src))) < 1e-5);
        src *= 2;
        truth1 = 4;
        DLIB_TEST(max(abs(truth1-mat(src))) < 1e-5);
        src = 2;


        truth1 = 7;
        truth2 = 7, 10,  7,  7,
        7, 10,  7,  7,
        7, 10,  7,  7;
        DLIB_TEST(max(abs(truth1-mat(dest))) < 1e-5);

        A = 2;
        B = 3;
        A.host()[1] = 3;
        B.host()[1] = 4;
        dest = 0;
        affine_transform(dest, src, A, B);
        dlog << LINFO << mat(dest);
        DLIB_TEST(max(abs(truth2-mat(dest))) < 1e-5);

        A = matrix_cast<float>(gaussian_randm(3,4, 1));
        B = matrix_cast<float>(gaussian_randm(3,4, 2));
        affine_transform(dest, src, A, B);
        dlog << LINFO << mat(dest);
        matrix<float> truth3 = pointwise_multiply(mat(src), mat(A)) + mat(B);
        DLIB_TEST(max(abs(truth3-mat(dest))) < 1e-5);

        matrix<float> truth4 = pointwise_multiply(mat(A), mat(B));
        tt::multiply(false, A, A, B);
        DLIB_TEST(max(abs(truth4-mat(A))) < 1e-5);
        truth4 = pointwise_multiply(mat(A), mat(B)) + mat(A);
        tt::multiply(true, A, A, B);
        DLIB_TEST(max(abs(truth4-mat(A))) < 1e-5);

        matrix<float> truth5 = mat(B) > 0.1;
        dlog << LINFO << truth5;
        threshold(B, 0.1);
        DLIB_TEST(max(abs(truth5-mat(B))) < 1e-5);

        int cnt = 0;
        for(auto& x : A)
            x = cnt++;

        truth1.set_size(2,2);
        truth2.set_size(2,2);
        truth3.set_size(2,2);
        truth1 = 0,1,2,3;
        truth2 = 4,5,6,7;
        truth3 = 8,9,10,11;

        alias_tensor at(2,2);
        auto A0 = at(A,0);
        auto A4 = at(A,4);
        auto A8 = at(const_cast<const resizable_tensor&>(A),8);
        DLIB_TEST(mat(A0) == truth1);
        DLIB_TEST(mat(at(A,4)) == truth2);
        DLIB_TEST(mat(A8) == truth3);

        A4 += uniform_matrix<float>(2,2,2);
        truth2 += 2;
        DLIB_TEST(mat(A4) == truth2);
        truth1 = trans(reshape_to_column_vector(truth1));
        truth2 = trans(reshape_to_column_vector(truth2));
        truth3 = trans(reshape_to_column_vector(truth3));

        DLIB_TEST(mat(A) == join_cols(truth1,join_cols(truth2,truth3)));

        affine_transform(A,A,1,2);
        truth1 += 2;
        truth2 += 2;
        truth3 += 2;
        DLIB_TEST(mat(at(A,4)) == reshape(truth2,2,2));
        DLIB_TEST(mat(A) == join_cols(truth1,join_cols(truth2,truth3)));

        {
            resizable_tensor dest(3,4);
            resizable_tensor A, B;
            A = dest;
            B = dest;

            tensor_rand rnd;
            rnd.fill_uniform(dest);
            rnd.fill_uniform(A);
            rnd.fill_uniform(B);

            dest.set_size(1,4);

            tt::multiply(false, dest, A, B);
            DLIB_TEST(max(abs(mat(dest)-sum_rows(pointwise_multiply(mat(A),mat(B))))) < 1e-6); 

            A.set_size(1,4);
            rnd.fill_uniform(A);
            matrix<float> AA = join_cols(mat(A),mat(A)); AA = join_cols(mat(A),AA);

            tt::multiply(false, dest, A, B);
            DLIB_TEST(max(abs(mat(dest)-sum_rows(pointwise_multiply(AA,mat(B))))) < 1e-6); 

            tt::multiply(false, dest, B, A);
            DLIB_TEST(max(abs(mat(dest)-sum_rows(pointwise_multiply(AA,mat(B))))) < 1e-6); 
            matrix<float> prevdest = mat(dest);
            tt::multiply(true, dest, B, A);
            DLIB_TEST(max(abs(mat(dest)-prevdest-sum_rows(pointwise_multiply(AA,mat(B))))) < 1e-6); 

            dest.set_size(3,4);
            tt::multiply(false, dest, B, A);
            DLIB_TEST(max(abs(mat(dest)-pointwise_multiply(AA,mat(B)))) < 1e-6); 
            prevdest = mat(dest);
            tt::multiply(true, dest, B, A);
            DLIB_TEST(max(abs(mat(dest)-prevdest-pointwise_multiply(AA,mat(B)))) < 1e-6); 

            tt::multiply(false, dest, A, B);
            DLIB_TEST(max(abs(mat(dest)-pointwise_multiply(AA,mat(B)))) < 1e-6); 
            prevdest = mat(dest);
            tt::multiply(true, dest, B, A);
            DLIB_TEST(max(abs(mat(dest)-prevdest-pointwise_multiply(AA,mat(B)))) < 1e-6); 
        }

        {
            resizable_tensor A, B, truth;
            A.set_size(2,3,4,5);
            truth.copy_size(A);
            B.copy_size(A);

            A = 4;
            B = 1;
            truth = 1;
            DLIB_TEST(max(abs(mat(B)- mat(truth))) < 1e-5);
            memcpy(A, truth);
            DLIB_TEST(max(abs(mat(A)- mat(truth))) < 1e-5);

            A = 4;
            A.host();
            B.host();
            memcpy(A, truth);
            DLIB_TEST(max(abs(mat(A)- mat(truth))) < 1e-5);

#ifdef DLIB_USE_CUDA
            A = 4;
            A.device();
            B.host();
            memcpy(A, truth);
            DLIB_TEST(max(abs(mat(A)- mat(truth))) < 1e-5);

            A = 4;
            A.device();
            B.device();
            memcpy(A, truth);
            DLIB_TEST(max(abs(mat(A)- mat(truth))) < 1e-5);

            A = 4;
            A.host();
            B.device();
            memcpy(A, truth);
            DLIB_TEST(max(abs(mat(A)- mat(truth))) < 1e-5);

            A = 4;
            A.host_write_only();
            B.device();
            memcpy(A, truth);
            DLIB_TEST(max(abs(mat(A)- mat(truth))) < 1e-5);
#endif
        }

        {
            const int nr = 5;
            const int nc = 6;
            tensor_rand rnd;
            resizable_tensor out1(nr,nc), m(nr,nc), v(nc), out2;
            rnd.fill_uniform(out1);
            rnd.fill_uniform(m);
            rnd.fill_uniform(v);

            tt::scale_columns(out1, m, v);
            out2 = scale_columns(mat(m), mat(v));
            DLIB_TEST(max(abs(mat(out1)-mat(out2))) < 1e-6);
        }

        {
            resizable_tensor A, B;
            A.set_size(11);
            B.copy_size(A);

            A = 4;
            B = 1;
            matrix<float> truth;


            alias_tensor at(5);
            A = 4;
            A.host();
            B.host();
            {
                // non-aliasing test
                auto aA = at(A,5);
                auto aB = at(B,5);
                memcpy(aA, aB);
                truth = {4,4,4,4,4,  1,1,1,1,1, 4};
                DLIB_TEST(max(abs(mat(A)- truth)) < 1e-5);
            }
            {
                // aliasing test
                auto aA = at(A,1);
                auto aB = at(A,6);
                memcpy(aA, aB);
                truth = {4,1,1,1,1,  4,1,1,1,1, 4};
                DLIB_TEST(max(abs(mat(A)- truth)) < 1e-5);
            }


#ifdef DLIB_USE_CUDA
            A = 4;
            A.device();
            B.host();
            {
                // non-aliasing test
                auto aA = at(A,5);
                auto aB = at(B,5);
                memcpy(aA, aB);
                truth = {4,4,4,4,4,  1,1,1,1,1, 4};
                DLIB_TEST(max(abs(mat(A)- truth)) < 1e-5);
            }
            {
                // aliasing test
                auto aA = at(A,1);
                auto aB = at(A,6);
                memcpy(aA, aB);
                truth = {4,1,1,1,1,  4,1,1,1,1, 4};
                DLIB_TEST(max(abs(mat(A)- truth)) < 1e-5);
            }


            A = 4;
            A.device();
            B.device();
            {
                // non-aliasing test
                auto aA = at(A,5);
                auto aB = at(B,5);
                memcpy(aA, aB);
                truth = {4,4,4,4,4,  1,1,1,1,1, 4};
                DLIB_TEST(max(abs(mat(A)- truth)) < 1e-5);
            }
            {
                // aliasing test
                auto aA = at(A,1);
                auto aB = at(A,6);
                memcpy(aA, aB);
                truth = {4,1,1,1,1,  4,1,1,1,1, 4};
                DLIB_TEST(max(abs(mat(A)- truth)) < 1e-5);
            }

            A = 4;
            A.host();
            B.device();
            {
                // non-aliasing test
                auto aA = at(A,5);
                auto aB = at(B,5);
                memcpy(aA, aB);
                truth = {4,4,4,4,4,  1,1,1,1,1, 4};
                DLIB_TEST(max(abs(mat(A)- truth)) < 1e-5);
            }
            {
                // aliasing test
                auto aA = at(A,1);
                auto aB = at(A,6);
                memcpy(aA, aB);
                truth = {4,1,1,1,1,  4,1,1,1,1, 4};
                DLIB_TEST(max(abs(mat(A)- truth)) < 1e-5);
            }

#endif
        }

        {
            resizable_tensor A(4,5), B(4);

            tensor_rand rnd;
            rnd.fill_uniform(A);
            rnd.fill_uniform(B);

            float alpha = 1.4;
            float beta = 0.5;

            matrix<float> a(mat(A)), b(mat(B));
            for (long c = 0; c < a.nc(); ++c)
            {
                set_colm(a,c) = beta*colm(a,c) + alpha*b;
            }

            tt::add(beta, A, alpha, B);
            DLIB_TEST_MSG(max(abs(mat(A)-a)) < 1e-6, max(abs(mat(A)-a)));

            beta = 0;
            for (long c = 0; c < a.nc(); ++c)
            {
                set_colm(a,c) = beta*colm(a,c) + alpha*b;
            }

            tt::add(beta, A, alpha, B);
            DLIB_TEST(max(abs(mat(A)-a)) < 1e-6);
        }

        {
            resizable_tensor A, B;
            A.set_size(2,3,4,5);
            B.set_size(2,3,4,5);

            tensor_rand rnd;
            rnd.fill_uniform(A);
            rnd.fill_uniform(B);

            matrix<float> truth;

            truth = 2*mat(A) + 3*mat(B);
            tt::add(2, A, 3, B);
            DLIB_TEST(max(abs(mat(A)-truth )) < 1e-6);


            rnd.fill_uniform(A);
            rnd.fill_uniform(B);
            truth = 0*mat(A) + 3*mat(B);
            tt::add(0, A, 3, B);
            DLIB_TEST(max(abs(mat(A)-truth )) < 1e-6);

            rnd.fill_uniform(A);
            rnd.fill_uniform(B);
            truth = 1*mat(A) + 0*mat(B);
            tt::add(1, A, 0, B);
            DLIB_TEST(max(abs(mat(A)-truth )) < 1e-6);


            rnd.fill_uniform(A);
            rnd.fill_uniform(B);
            truth = 0*mat(A) + 0*mat(B);
            tt::add(0, A, 0, B);
            DLIB_TEST(max(abs(mat(A)-truth )) < 1e-6);


            B.set_size(1,3,4,5);
            rnd.fill_uniform(A);
            rnd.fill_uniform(B);
            truth = 2*mat(A) + 3*join_cols(mat(B), mat(B));
            tt::add(2, A, 3, B);
            DLIB_TEST(max(abs(mat(A)-truth )) < 1e-6);
            DLIB_TEST(A.num_samples()==2);

            B.set_size(1,1,4,5);
            rnd.fill_uniform(A);
            rnd.fill_uniform(B);
            matrix<float> temp = join_rows(mat(B), join_rows(mat(B),mat(B)));
            truth = 2*mat(A) + 3*join_cols(temp,temp);
            tt::add(2, A, 3, B);
            DLIB_TEST_MSG(max(abs(mat(A)-truth )) < 1e-6, max(abs(mat(A)-truth )));

            B.set_size(1,3,1,1);
            rnd.fill_uniform(A);
            rnd.fill_uniform(B);
            resizable_tensor AA(A), BB(B);
            tt::add(2, A, 3, B);
            cpu::add(2, AA, 3, BB);
            DLIB_TEST_MSG(max(abs(mat(A)-mat(AA) )) < 1e-6, max(abs(mat(A)-mat(AA) )));
        }

        {
            print_spinner();
            resizable_tensor dest1(123,456), dest2(123,456);
            resizable_tensor src1(123,456), src2(123,456);

            tt::tensor_rand rnd;

            rnd.fill_uniform(src1); tt::affine_transform(src1, src1, 1, 2); src2 = src1;  // random in range [2, 3]
            dest1 = exp(mat(src1));
            tt::exp(dest2, src2);
            tt::exp(src2, src2); // should work in place
            DLIB_TEST_MSG(max(abs(mat(dest1)-mat(dest2))) < 1e-5, max(abs(mat(dest1)-mat(dest2))));
            DLIB_TEST(max(abs(mat(dest1)-mat(src2))) < 1e-5);

            rnd.fill_uniform(src1); tt::affine_transform(src1, src1, 1, 2); src2 = src1;  // random in range [2, 3]
            dest1 = log(mat(src1));
            tt::log(dest2, src2);
            tt::log(src2, src2); // should work in place
            DLIB_TEST(max(abs(mat(dest1)-mat(dest2))) < 1e-5);
            DLIB_TEST(max(abs(mat(dest1)-mat(src2))) < 1e-5);

            rnd.fill_uniform(src1); tt::affine_transform(src1, src1, 1, 2); src2 = src1;  // random in range [2, 3]
            dest1 = log10(mat(src1));
            tt::log10(dest2, src2);
            tt::log10(src2, src2); // should work in place
            DLIB_TEST(max(abs(mat(dest1)-mat(dest2))) < 1e-5);
            DLIB_TEST(max(abs(mat(dest1)-mat(src2))) < 1e-5);

        }
    }

// ----------------------------------------------------------------------------------------

#ifdef DLIB_USE_CUDA

    void test_scale_channels()
    {
        tt::tensor_rand rnd;

        resizable_tensor dest1(2,3,4,5), dest2;
        rnd.fill_gaussian(dest1);
        dest2 = dest1;

        resizable_tensor src(2,3,4,5);
        resizable_tensor scales(2,3);
        rnd.fill_gaussian(src);
        rnd.fill_gaussian(scales);


        cpu::scale_channels(true, dest1, src, scales);
        cuda::scale_channels(true, dest2, src, scales);

        DLIB_TEST(max(abs(mat(dest1)-mat(dest2))) < 1e-6);

        cpu::scale_channels(false, dest1, src, scales);
        cuda::scale_channels(false, dest2, src, scales);

        DLIB_TEST(max(abs(mat(dest1)-mat(dest2))) < 1e-6);
    }

// ----------------------------------------------------------------------------------------

    void test_affine_rect()
    {
        dlib::rand rnd;

        for (int iter = 0; iter < 20; ++iter)
        {

            long nr = 1 + rnd.get_random_32bit_number()%10;
            long nc = 1 + rnd.get_random_32bit_number()%10;

            resizable_tensor dest1(nr,nc), dest2(nr,nc), src1(nr,nc), src2(nr,nc), src3(nr,nc);
            matrix<float> dest3;

            dest1 = 1;
            dest2 = 1;
            dest3 = mat(dest1);
            src1 = 2;
            src2 = 3;
            src3 = 4;

            point p1(rnd.get_random_32bit_number()%nc, rnd.get_random_32bit_number()%nr);
            point p2(rnd.get_random_32bit_number()%nc, rnd.get_random_32bit_number()%nr);
            rectangle rect(p1,p2);

            cuda::affine_transform(rect, dest1, src1, src2, src3, 2,3,4);

            cpu::affine_transform(rect, dest2, src1, src2, src3, 2,3,4);

            DLIB_TEST(mat(dest1) == mat(dest2));

            set_subm(dest3,rect) = 2*subm(mat(src1),rect) + 3*subm(mat(src2),rect) + 4*subm(mat(src3),rect);
            DLIB_TEST(dest3 == mat(dest1));

            dest1 = 1;
            tt::affine_transform(rect, dest1, src1, src2, src3, 2,3,4);
            DLIB_TEST(dest3 == mat(dest1));
        }
    }

    void test_conv()
    {
        cuda::tensor_conv conv1;
        cpu::tensor_conv conv2;

        dlib::rand prnd;
        for (int iter = 0; iter < 400; ++iter)
        {
            print_spinner();

            resizable_tensor data(prnd.get_random_32bit_number()%5+1,
                prnd.get_random_32bit_number()%5+1,
                prnd.get_random_32bit_number()%25+1,
                prnd.get_random_32bit_number()%25+1
            );
            resizable_tensor filters(
                prnd.get_random_32bit_number()%5+1,
                data.k(),
                prnd.get_random_32bit_number()%6+1,
                prnd.get_random_32bit_number()%6+1 
            );

            tt::tensor_rand rnd;
            rnd.fill_uniform(data);
            rnd.fill_uniform(filters);


            resizable_tensor output1, output2;


            const int stride_y = prnd.get_random_32bit_number()%5+1;
            const int stride_x = prnd.get_random_32bit_number()%5+1;
            int padding_y = prnd.get_random_32bit_number()%(filters.nr()/2+1);
            int padding_x = prnd.get_random_32bit_number()%(filters.nc()/2+1);
            if (!(filters.nr() <= data.nr() + 2*padding_y))
                padding_y = (filters.nr()-data.nr()+1)/2;
            if (!(filters.nc() <= data.nc() + 2*padding_x))
                padding_x = (filters.nc()-data.nc()+1)/2;
            conv1.setup(data,filters,stride_y,stride_x,padding_y,padding_x);
            conv1(false, output1, data, filters);
            conv2.setup(data,filters,stride_y,stride_x,padding_y,padding_x);
            conv2(false, output2, data, filters);
            dlog << LINFO << "forward error: "<< max(abs(mat(output1)-mat(output2)));
            double eps = 1e-3 * max(abs(mat(output1)));
            DLIB_TEST_MSG(max(abs(mat(output1)-mat(output2))) < eps, max(abs(mat(output1)-mat(output2)))
                 <<"\n\t padding_y: "<< padding_y 
                 <<"\n\t padding_x: "<< padding_x 
                 <<"\n\t eps: "<< eps 
                 );

            conv1(true, output1, data, filters);
            conv2(true, output2, data, filters);
            dlog << LINFO << "forward error: "<< max(abs(mat(output1)-mat(output2)));
            eps = 1e-3 * max(abs(mat(output1)));
            DLIB_TEST_MSG(max(abs(mat(output1)-mat(output2))) < eps, max(abs(mat(output1)-mat(output2)))
                 <<"\n\t padding_y: "<< padding_y 
                 <<"\n\t padding_x: "<< padding_x 
                 <<"\n\t eps: "<< eps 
                 );



            resizable_tensor gi, data_gradient1, data_gradient2;
            gi.copy_size(output1);
            rnd.fill_uniform(gi);

            data_gradient1.copy_size(data);
            data_gradient2.copy_size(data);
            data_gradient1 = 1;
            data_gradient2 = 1;

            conv1.get_gradient_for_data(true, gi, filters, data_gradient1);
            conv2.get_gradient_for_data(true, gi, filters, data_gradient2);

            /* The tolerance follows the magnitude of what is being compared, as the forward
               checks above already do. These tensors are randomly sized on every iteration
               and the two backends do not sum in the same order, so a fixed absolute bound
               passes or fails on the scale of the draw rather than on the agreement of the
               two implementations. The floor keeps a near-zero gradient from demanding
               exactness no floating point arithmetic can offer. */
            double dg_eps = std::max(1e-3, 1e-3 * max(abs(mat(data_gradient1))));
            dlog << LINFO << "data gradient error: "<< max(abs(mat(data_gradient1)-mat(data_gradient2)));
            DLIB_TEST_MSG(max(abs(mat(data_gradient1)-mat(data_gradient2))) < dg_eps,
                max(abs(mat(data_gradient1)-mat(data_gradient2))) << "\n\t tolerance: " << dg_eps);

            conv1.get_gradient_for_data(false, gi, filters, data_gradient1);
            conv2.get_gradient_for_data(false, gi, filters, data_gradient2);

            dg_eps = std::max(2e-3, 2e-3 * max(abs(mat(data_gradient1))));
            dlog << LINFO << "data gradient error: "<< max(abs(mat(data_gradient1)-mat(data_gradient2)));
            DLIB_TEST_MSG(max(abs(mat(data_gradient1)-mat(data_gradient2))) < dg_eps,
                max(abs(mat(data_gradient1)-mat(data_gradient2))) << "\n\t tolerance: " << dg_eps);


            resizable_tensor filter_gradient1, filter_gradient2;
            gi.copy_size(output1);
            rnd.fill_uniform(gi);

            filter_gradient1.copy_size(filters);
            filter_gradient2.copy_size(filters);
            filter_gradient1 = 1;
            filter_gradient2 = 1;

            conv1.get_gradient_for_filters(false, gi, data, filter_gradient1);
            conv2.get_gradient_for_filters(false, gi, data, filter_gradient2);

            dlog << LINFO << "filter gradient error: "<< max(abs(mat(filter_gradient1)-mat(filter_gradient2)));
            {
                const double fg_eps = std::max(2e-3, 2e-3 * max(abs(mat(filter_gradient1))));
                DLIB_TEST_MSG(max(abs(mat(filter_gradient1)-mat(filter_gradient2))) < fg_eps,
                    max(abs(mat(filter_gradient1)-mat(filter_gradient2))) << "\n\t tolerance: " << fg_eps);
            }


            conv1.get_gradient_for_filters(true, gi, data, filter_gradient1);
            conv2.get_gradient_for_filters(true, gi, data, filter_gradient2);

            dlog << LINFO << "filter gradient error: "<< max(abs(mat(filter_gradient1)-mat(filter_gradient2)));
            {
                const double fg_eps = std::max(2e-3, 2e-3 * max(abs(mat(filter_gradient1))));
                DLIB_TEST_MSG(max(abs(mat(filter_gradient1)-mat(filter_gradient2))) < fg_eps,
                    max(abs(mat(filter_gradient1)-mat(filter_gradient2))) << "\n\t tolerance: " << fg_eps);
            }
        }
    }

    void compare_adam()
    {
        float t = 2;
        tt::tensor_rand rnd;
        resizable_tensor s, m, v, params, params_grad;
        s.set_size(89,90,60,73);
        m.copy_size(s);
        v.copy_size(s);
        params.copy_size(s);
        params_grad.copy_size(s);

        rnd.fill_uniform(s);
        rnd.fill_uniform(m);
        rnd.fill_uniform(v);
        rnd.fill_uniform(params);
        rnd.fill_uniform(params_grad);

        resizable_tensor mm(m), vv(v);
        cpu::compute_adam_update(0,params.size(),s, mm, vv, t, 0.01, 0.001, 0.9, 0.99, params, params_grad);
        matrix<float> s1 = mat(s);
        
        rnd.fill_uniform(s);
        cuda::compute_adam_update(0,params.size(),s, m, v, t, 0.01, 0.001, 0.9, 0.99, params, params_grad);
        matrix<float> s2 = mat(s);

        DLIB_TEST_MSG(max(abs(s1-s2)) < 1e-6, max(abs(s1-s2)));
        DLIB_TEST_MSG(max(abs(mat(m)-mat(mm))) < 1e-6, max(abs(mat(m)-mat(mm))));
        DLIB_TEST_MSG(max(abs(mat(v)-mat(vv))) < 1e-6, max(abs(mat(v)-mat(vv))));
    }

    void test_multiply_zero_padded()
    {
        print_spinner();
        dlib::rand rnd;
        tt::tensor_rand trnd;
        for (int iter = 0; iter < 300; ++iter)
        {
            resizable_tensor dest1(rnd.get_random_32bit_number()%4+1,
                                  rnd.get_random_32bit_number()%4+1,
                                  rnd.get_random_32bit_number()%4+1,
                                  rnd.get_random_32bit_number()%4+1);
            resizable_tensor dest2;
            dest2.copy_size(dest1);
            resizable_tensor src1(rnd.get_random_32bit_number()%4+1,
                                  rnd.get_random_32bit_number()%4+1,
                                  rnd.get_random_32bit_number()%4+1,
                                  rnd.get_random_32bit_number()%4+1);
            resizable_tensor src2(rnd.get_random_32bit_number()%4+1,
                                  rnd.get_random_32bit_number()%4+1,
                                  rnd.get_random_32bit_number()%4+1,
                                  rnd.get_random_32bit_number()%4+1);

            trnd.fill_uniform(dest1);
            trnd.fill_uniform(dest2);
            trnd.fill_uniform(src1);
            trnd.fill_uniform(src2);
            cpu::multiply_zero_padded(false, dest1, src1, src2);
            cuda::multiply_zero_padded(false, dest2, src1, src2);
            DLIB_TEST(max(abs(mat(dest1) - mat(dest2))) < 1e-5);

            cpu::multiply_zero_padded(true, dest1, src1, src2);
            cuda::multiply_zero_padded(true, dest2, src1, src2);
            DLIB_TEST(max(abs(mat(dest1) - mat(dest2))) < 1e-5);
        }

        // make sure we have a test for the case where all tensors have the same
        // dimensions.
        resizable_tensor dest1(3,4,5,6);
        resizable_tensor dest2;
        resizable_tensor src1;
        resizable_tensor src2;
        dest2.copy_size(dest1);
        src1.copy_size(dest1);
        src2.copy_size(dest1);

        trnd.fill_uniform(dest1);
        trnd.fill_uniform(dest2);
        trnd.fill_uniform(src1);
        trnd.fill_uniform(src2);
        cpu::multiply_zero_padded(false, dest1, src1, src2);
        cuda::multiply_zero_padded(false, dest2, src1, src2);
        DLIB_TEST(max(abs(mat(dest1) - mat(dest2))) < 1e-5);

        cpu::multiply_zero_padded(true, dest1, src1, src2);
        cuda::multiply_zero_padded(true, dest2, src1, src2);
        DLIB_TEST(max(abs(mat(dest1) - mat(dest2))) < 1e-5);
    }

    void test_add()
    {
        print_spinner();
        dlib::rand rnd;
        tt::tensor_rand trnd;
        for (int iter = 0; iter < 300; ++iter)
        {
            resizable_tensor dest1(rnd.get_random_32bit_number()%4+1,
                                  rnd.get_random_32bit_number()%4+1,
                                  rnd.get_random_32bit_number()%4+1,
                                  rnd.get_random_32bit_number()%4+1);
            resizable_tensor dest2;
            dest2.copy_size(dest1);
            resizable_tensor src1(rnd.get_random_32bit_number()%4+1,
                                  rnd.get_random_32bit_number()%4+1,
                                  rnd.get_random_32bit_number()%4+1,
                                  rnd.get_random_32bit_number()%4+1);
            resizable_tensor src2(rnd.get_random_32bit_number()%4+1,
                                  rnd.get_random_32bit_number()%4+1,
                                  rnd.get_random_32bit_number()%4+1,
                                  rnd.get_random_32bit_number()%4+1);

            trnd.fill_uniform(dest1);
            trnd.fill_uniform(dest2);
            trnd.fill_uniform(src1);
            trnd.fill_uniform(src2);
            cpu::add(dest1, src1, src2);
            cuda::add(dest2, src1, src2);

            DLIB_TEST(max(abs(mat(dest1) - mat(dest2))) < 1e-5);
        }

        // make sure we have a test for the case where all tensors have the same
        // dimensions.
        resizable_tensor dest1(3,4,5,6);
        resizable_tensor dest2;
        resizable_tensor src1;
        resizable_tensor src2;
        dest2.copy_size(dest1);
        src1.copy_size(dest1);
        src2.copy_size(dest1);

        trnd.fill_uniform(dest1);
        trnd.fill_uniform(dest2);
        trnd.fill_uniform(src1);
        trnd.fill_uniform(src2);

        cpu::add(dest1, src1, src2);
        cuda::add(dest2, src1, src2);

        DLIB_TEST(max(abs(mat(dest1) - mat(dest2))) < 1e-5);
    }

    void test_more_ops(const long nr, const long nc)
    {
        using namespace dlib::tt;
        print_spinner();
        // We are going to make sure that the CPU implementation of these things matches
        // the CUDA implementation.

        tensor_rand rnd;

        resizable_tensor dest(nr,nc), src(nr,nc), dest2, src2;
        resizable_tensor srcb(nr,nc), srcc(nr,nc), srcb2, srcc2;


        rnd.fill_uniform(dest);
        rnd.fill_uniform(src);
        dest2 = dest; src2 = src;
        cuda::multiply(false, dest, dest, src);
        cpu::multiply(false, dest2, dest2, src2);
        DLIB_TEST(equal(mat(dest),mat(dest2)));
        cuda::multiply(true, dest, dest, src);
        cpu::multiply(true, dest2, dest2, src2);
        DLIB_TEST(equal(mat(dest),mat(dest2)));


        rnd.fill_uniform(dest);
        rnd.fill_uniform(src);
        dest2 = dest; src2 = src;
        cuda::affine_transform(dest, src, 2, 3);
        cpu::affine_transform(dest2, src2, 2, 3);
        DLIB_TEST(equal(mat(dest),mat(dest2)));

        rnd.fill_uniform(dest);
        rnd.fill_uniform(src);
        rnd.fill_uniform(srcb);
        dest2 = dest; src2 = src; srcb2 = srcb;
        cuda::affine_transform(dest, src, srcb, 2, 3, 4);
        cpu::affine_transform(dest2, src2, srcb2, 2, 3, 4);
        DLIB_TEST(equal(mat(dest),mat(dest2)));

        rnd.fill_uniform(dest);
        rnd.fill_uniform(src);
        rnd.fill_uniform(srcb);
        rnd.fill_uniform(srcc);
        dest2 = dest; src2 = src; srcb2 = srcb; srcc2 = srcc;
        cuda::affine_transform(dest, src, srcb, srcc, 2, 3, 4, 5);
        cpu::affine_transform(dest2, src2, srcb2, srcc2, 2, 3, 4, 5);
        DLIB_TEST(equal(mat(dest),mat(dest2)));

        cuda::affine_transform(dest, src, srcb, srcc, 2, 3, 4, 0);
        cpu::affine_transform(dest2, src2, srcb2, srcc2, 2, 3, 4, 0);
        DLIB_TEST(equal(mat(dest),mat(dest2)));

        cuda::affine_transform_range(0, dest.size(), dest, src, srcb, srcc, 2, 3, 4);
        cpu::affine_transform_range(0, dest2.size(), dest2, src2, srcb2, srcc2, 2, 3, 4);
        DLIB_TEST(equal(mat(dest),mat(dest2)));

        if (3 < dest.size())
        {
            dest = 999;
            dest2 = 999;
            cuda::affine_transform_range(3, dest.size()-1, dest, src, srcb, srcc, 2, 3, 4);
            cpu::affine_transform_range(3, dest2.size()-1, dest2, src2, srcb2, srcc2, 2, 3, 4);
            DLIB_TEST(equal(mat(dest),mat(dest2)));

            cuda::affine_transform_range(dest.size(), dest.size(), dest, src, srcb, srcc, 2, 3, 4);
            cpu::affine_transform_range(dest2.size(), dest2.size(), dest2, src2, srcb2, srcc2, 2, 3, 4);
            DLIB_TEST(equal(mat(dest),mat(dest2)));
        }


        rnd.fill_uniform(dest);
        rnd.fill_uniform(src);
        rnd.fill_uniform(srcb);
        rnd.fill_uniform(srcc);
        dest2 = dest; src2 = src; srcb2 = srcb; srcc2 = srcc;
        cuda::affine_transform(dest, src, srcb, srcc);
        cpu::affine_transform(dest2, src2, srcb2, srcc2);
        DLIB_TEST(equal(mat(dest),mat(dest2)));
        // now exercise code path where the A/B tensors have num_samples()==1
        srcb.set_size(1,nc);
        srcc.set_size(1,nc);
        rnd.fill_uniform(dest);
        rnd.fill_uniform(src);
        rnd.fill_uniform(srcb);
        rnd.fill_uniform(srcc);
        dest2 = dest; src2 = src; srcb2 = srcb; srcc2 = srcc;
        cuda::affine_transform(dest, src, srcb, srcc);
        cpu::affine_transform(dest2, src2, srcb2, srcc2);
        DLIB_TEST(equal(mat(dest),mat(dest2)));


        rnd.fill_uniform(src);
        src2 = src;
        cuda::threshold(src, 0.5);
        cpu::threshold(src2, 0.5);
        DLIB_TEST(equal(mat(src),mat(src2)));

        {
            resizable_tensor dest(3,4);
            resizable_tensor A, B;
            A = dest;
            B = dest;

            rnd.fill_uniform(dest);
            rnd.fill_uniform(A);
            rnd.fill_uniform(B);

            dest.set_size(1,4);

            cuda::multiply(false, dest, A, B);
            DLIB_TEST_MSG(max(abs(mat(dest)-sum_rows(pointwise_multiply(mat(A),mat(B))))) < 1e-6, max(abs(mat(dest)-sum_rows(pointwise_multiply(mat(A),mat(B)))))); 

            A.set_size(1,4);
            rnd.fill_uniform(A);
            matrix<float> AA = join_cols(mat(A),mat(A)); AA = join_cols(mat(A),AA);

            cuda::multiply(false, dest, A, B);
            DLIB_TEST(max(abs(mat(dest)-sum_rows(pointwise_multiply(AA,mat(B))))) < 1e-6); 

            cuda::multiply(false, dest, B, A);
            DLIB_TEST(max(abs(mat(dest)-sum_rows(pointwise_multiply(AA,mat(B))))) < 1e-6); 
            matrix<float> prevdest = mat(dest);
            cuda::multiply(true, dest, B, A);
            DLIB_TEST(max(abs(mat(dest)-prevdest-sum_rows(pointwise_multiply(AA,mat(B))))) < 1e-6); 

            dest.set_size(3,4);
            cuda::multiply(false, dest, B, A);
            DLIB_TEST(max(abs(mat(dest)-pointwise_multiply(AA,mat(B)))) < 1e-6); 
            prevdest = mat(dest);
            cuda::multiply(true, dest, B, A);
            DLIB_TEST(max(abs(mat(dest)-prevdest-pointwise_multiply(AA,mat(B)))) < 1e-6); 

            cuda::multiply(false, dest, A, B);
            DLIB_TEST(max(abs(mat(dest)-pointwise_multiply(AA,mat(B)))) < 1e-6); 
        }

        {
            resizable_tensor invnorms1, invnorms2;
            resizable_tensor data(4,5), out1, out2;
            rnd.fill_uniform(data);

            const double eps = 0.1;

            invnorms2 = reciprocal(sqrt(sum_cols(squared(mat(data))) + eps));
            tt::inverse_norms(invnorms1, data, eps);
            DLIB_TEST(max(abs(mat(invnorms1)-mat(invnorms2))) < 1e-6);

            out1.copy_size(data);
            tt::scale_rows(out1, data, invnorms1);
            out2 = scale_rows(mat(data), mat(invnorms1));
            DLIB_TEST(max(abs(mat(out1)-mat(out2))) < 1e-6);
        }

        {
            resizable_tensor a(123,432), b(123,432);
            rnd.fill_gaussian(a);
            rnd.fill_gaussian(b);

            resizable_tensor out;
            dot_prods(out, a,b);
            const matrix<float> truth = sum_cols(pointwise_multiply(mat(a), mat(b)));
            DLIB_TEST(max(abs(mat(out) - truth)) < 1e-4);
            out = 0;
            DLIB_TEST(max(abs(mat(out) - truth)) > 1e-2);
            dot_prods(false, out, a,b);
            DLIB_TEST(max(abs(mat(out) - truth)) < 1e-4);
            dot_prods(true, out, a,b);
            DLIB_TEST(max(abs(mat(out)/2 - truth)) < 1e-4);
            DLIB_TEST(max(abs(mat(out) - truth)) > 1e-2);
        }
    }

// ----------------------------------------------------------------------------------------

    void compare_bn_gpu_and_cpu()
    {
        print_spinner();
        resizable_tensor dest, dest2;
        resizable_tensor means, means2;
        resizable_tensor invstds, invstds2;
        resizable_tensor running_means, running_means2;
        resizable_tensor running_variances, running_variances2;
        resizable_tensor src(64,20,100,100);
        resizable_tensor gamma(1,20,100,100);
        resizable_tensor beta(1,20,100,100);
        gamma = 2;
        beta = 3;
        tt::tensor_rand rnd;
        rnd.fill_uniform(src);


        cpu::batch_normalize(DEFAULT_BATCH_NORM_EPS,dest, means, invstds, 1, running_means, running_variances, src, gamma, beta);
        cuda::batch_normalize(DEFAULT_BATCH_NORM_EPS,dest2,means2,invstds2, 1, running_means2, running_variances2, src, gamma, beta);

        dlog << LINFO << "dest error:    "<< max(abs(mat(dest) -mat(dest2)));
        dlog << LINFO << "means error:   "<< max(abs(mat(means) -mat(means2)));
        dlog << LINFO << "invstds error: "<< max(abs(mat(invstds) -mat(invstds2)));
        dlog << LINFO << "running_means error:   "<< max(abs(mat(running_means) -mat(running_means2)));
        dlog << LINFO << "running_variances error: "<< max(abs(mat(running_variances) -mat(running_variances2)));

        DLIB_TEST(max(abs(mat(dest) -mat(dest2))) < 1e-4);
        DLIB_TEST(max(abs(mat(means) -mat(means2))) < 1e-4);
        DLIB_TEST(max(abs(mat(invstds) -mat(invstds2))) < 1e-4);
        DLIB_TEST(max(abs(mat(running_means) -mat(running_means2))) < 1e-4);
        DLIB_TEST_MSG(max(abs(mat(running_variances) -mat(running_variances2))) < 1e-4,
            mean(mat(running_variances)) 
            << "\n" << mean(mat(running_variances2))
            << "\n" << max(abs(mat(running_variances) -mat(running_variances2)))
            << "\n" << mean(abs(mat(running_variances) -mat(running_variances2)))
            );


        // now check that the gradients match as well
        resizable_tensor gradient_input;
        resizable_tensor src_grad, gamma_grad, beta_grad;
        resizable_tensor src_grad2, gamma_grad2, beta_grad2;
        gradient_input.copy_size(dest);
        src_grad.copy_size(src); src_grad = 0; src_grad2 = src_grad;
        gamma_grad.copy_size(gamma); gamma_grad = 0; gamma_grad2 = gamma_grad;
        beta_grad.copy_size(beta); beta_grad = 0; beta_grad2 = beta_grad;
        rnd.fill_uniform(gradient_input);


        cpu::batch_normalize_gradient(DEFAULT_BATCH_NORM_EPS,gradient_input, means, invstds, src, gamma, src_grad, gamma_grad, beta_grad);
        cuda::batch_normalize_gradient(DEFAULT_BATCH_NORM_EPS,gradient_input, means, invstds, src, gamma, src_grad2, gamma_grad2, beta_grad2);

        dlog << LINFO << "src_grad error:   " << max(abs(mat(src_grad)-mat(src_grad2)));
        dlog << LINFO << "gamma_grad error: " << max(abs(mat(gamma_grad)-mat(gamma_grad2)));
        dlog << LINFO << "beta_grad error:  " << max(abs(mat(beta_grad)-mat(beta_grad2)));
        DLIB_TEST(max(abs(mat(src_grad)-mat(src_grad2))) < 1e-4);
        DLIB_TEST(max(abs(mat(gamma_grad)-mat(gamma_grad2))) < 1e-4);
        DLIB_TEST(max(abs(mat(beta_grad)-mat(beta_grad2))) < 1e-4);
    }

    void compare_bn_conv_gpu_and_cpu()
    {
        print_spinner();
        resizable_tensor dest, dest2;
        resizable_tensor means, means2;
        resizable_tensor invstds, invstds2;
        resizable_tensor running_means, running_means2;
        resizable_tensor running_variances, running_variances2;
        resizable_tensor src(2,8,10,9);
        resizable_tensor gamma(1,8);
        resizable_tensor beta(1,8);
        gamma = 2;
        beta = 3;
        tt::tensor_rand rnd;
        rnd.fill_uniform(src);

        cpu::batch_normalize_conv(DEFAULT_BATCH_NORM_EPS,dest,means,invstds,1,running_means,running_variances, src, gamma, beta);
        cuda::batch_normalize_conv(DEFAULT_BATCH_NORM_EPS,dest2,means2,invstds2,1,running_means2,running_variances2, src, gamma, beta);

        dlog << LINFO << "dest error:    "<< max(abs(mat(dest) -mat(dest2)));
        dlog << LINFO << "means error:   "<< max(abs(mat(means) -mat(means2)));
        dlog << LINFO << "invstds error: "<< max(abs(mat(invstds) -mat(invstds2)));
        dlog << LINFO << "running_means error:   "<< max(abs(mat(running_means) -mat(running_means2)));
        dlog << LINFO << "running_variances error: "<< max(abs(mat(running_variances) -mat(running_variances2)));

        DLIB_TEST(max(abs(mat(dest) -mat(dest2))) < 1e-4);
        DLIB_TEST(max(abs(mat(means) -mat(means2))) < 1e-4);
        DLIB_TEST(max(abs(mat(invstds) -mat(invstds2))) < 1e-4);
        DLIB_TEST(max(abs(mat(running_means) -mat(running_means2))) < 1e-4);
        DLIB_TEST(max(abs(mat(running_variances) -mat(running_variances2))) < 1e-4);

        resizable_tensor gradient_input;
        resizable_tensor src_grad, gamma_grad, beta_grad;
        resizable_tensor src_grad2, gamma_grad2, beta_grad2;
        gradient_input.copy_size(dest);
        src_grad.copy_size(src); src_grad = 0; src_grad2 = src_grad;
        gamma_grad.copy_size(gamma); gamma_grad = 0; gamma_grad2 = gamma_grad;
        beta_grad.copy_size(beta); beta_grad = 0; beta_grad2 = beta_grad;
        rnd.fill_uniform(gradient_input);


        cpu::batch_normalize_conv_gradient(DEFAULT_BATCH_NORM_EPS,gradient_input, means, invstds, src, gamma, src_grad, gamma_grad, beta_grad);
        cuda::batch_normalize_conv_gradient(DEFAULT_BATCH_NORM_EPS,gradient_input, means, invstds, src, gamma, src_grad2, gamma_grad2, beta_grad2);

        dlog << LINFO << "src_grad error:   " << max(abs(mat(src_grad)-mat(src_grad2)));
        dlog << LINFO << "gamma_grad error: " << max(abs(mat(gamma_grad)-mat(gamma_grad2)));
        dlog << LINFO << "beta_grad error:  " << max(abs(mat(beta_grad)-mat(beta_grad2)));
        DLIB_TEST(max(abs(mat(src_grad)-mat(src_grad2))) < 1e-4);
        DLIB_TEST(max(abs(mat(gamma_grad)-mat(gamma_grad2))) < 1e-4);
        DLIB_TEST(max(abs(mat(beta_grad)-mat(beta_grad2))) < 1e-4);
    }


    void test_more_ops2()
    {
        dlib::rand rnd;
        tt::tensor_rand trand;

        for (int iter = 0; iter < 100; ++iter)
        {
            print_spinner();
            resizable_tensor dest1, dest2, src1, src2;
            src1.set_size(rnd.get_random_32bit_number()%30+1,
                rnd.get_random_32bit_number()%30+1,
                rnd.get_random_32bit_number()%30+1,
                rnd.get_random_32bit_number()%30+1);
            dest1.copy_size(src1);
            dest2.copy_size(src1);
            src2.set_size(1,src1.k(),1,1);

            trand.fill_uniform(dest1);
            trand.fill_uniform(dest2);
            trand.fill_uniform(src1);
            trand.fill_uniform(src2);

            cpu::multiply_conv(false, dest1, src1, src2);
            cuda::multiply_conv(false, dest2, src1, src2);
            DLIB_TEST(max(abs(mat(dest1)-mat(dest2))) < 1e-5);
            cpu::multiply_conv(true, dest1, src1, src2);
            cuda::multiply_conv(true, dest2, src1, src2);
            DLIB_TEST(max(abs(mat(dest1)-mat(dest2))) < 1e-5);


            // now try it using the other mode of multiply_conv
            src2.copy_size(src1);
            dest1.set_size(1,src1.k(),1,1);
            dest2.set_size(1,src1.k(),1,1);
            trand.fill_uniform(dest1);
            trand.fill_uniform(dest2);
            trand.fill_uniform(src1);
            trand.fill_uniform(src2);
            cpu::multiply_conv(false, dest1, src1, src2);
            cuda::multiply_conv(false, dest2, src1, src2);
            float scale = max(abs(mat(dest1)));
            float scalem = mean(abs(mat(dest1)));
            DLIB_TEST_MSG(max(abs(mat(dest1)-mat(dest2)))/scale < 1e-4 , max(abs(mat(dest1)-mat(dest2)))/scale);
            DLIB_TEST_MSG(mean(abs(mat(dest1)-mat(dest2)))/scalem < 1e-5 , mean(abs(mat(dest1)-mat(dest2)))/scalem);
            matrix<float> prevd2 = mat(dest2);
            cpu::multiply_conv(false, dest1, src1, src2);
            cuda::multiply_conv(true, dest2, src1, src2);
            scale = max(abs(mat(dest1)));
            scalem = mean(abs(mat(dest1)));
            DLIB_TEST_MSG(max(abs(mat(dest1)-mat(dest2)+prevd2))/scale < 1e-4 , max(abs(mat(dest1)-mat(dest2)+prevd2))/scale);
            DLIB_TEST_MSG(mean(abs(mat(dest1)-mat(dest2)+prevd2))/scalem < 1e-5 , mean(abs(mat(dest1)-mat(dest2)+prevd2))/scalem);
        }

        for (int iter = 0; iter < 100; ++iter)
        {
            print_spinner();
            resizable_tensor dest1, dest2, src, A, B;
            src.set_size(rnd.get_random_32bit_number()%30+1,
                rnd.get_random_32bit_number()%30+1,
                rnd.get_random_32bit_number()%30+1,
                rnd.get_random_32bit_number()%30+1);
            dest1.copy_size(src);
            dest2.copy_size(src);
            A.set_size(1,src.k(),1,1);
            B.set_size(1,src.k(),1,1);

            trand.fill_uniform(dest1);
            trand.fill_uniform(dest2);
            trand.fill_uniform(src);
            trand.fill_uniform(A);
            trand.fill_uniform(B);

            cpu::affine_transform_conv(dest1, src, A, B);
            cuda::affine_transform_conv(dest2, src, A, B);
            DLIB_TEST(max(abs(mat(dest1)-mat(dest2))) < 1e-5);
        }

        for (int iter = 0; iter < 100; ++iter)
        {
            print_spinner();
            resizable_tensor dest1, dest2, g;
            g.set_size(rnd.get_random_32bit_number()%30+1,
                rnd.get_random_32bit_number()%30+1,
                rnd.get_random_32bit_number()%30+1,
                rnd.get_random_32bit_number()%30+1);
            dest1.set_size(1,g.k(),1,1);
            dest2.set_size(1,g.k(),1,1);

            trand.fill_uniform(dest1);
            trand.fill_uniform(dest2);
            trand.fill_uniform(g);

            cpu::assign_conv_bias_gradient(dest1, g);
            cuda::assign_conv_bias_gradient(dest2, g);
            const float scale = max(abs(mat(dest1)));
            const float scalem = mean(abs(mat(dest1)));
            DLIB_TEST_MSG(max(abs(mat(dest1)-mat(dest2)))/scale < 1e-4 , max(abs(mat(dest1)-mat(dest2)))/scale);
            DLIB_TEST_MSG(mean(abs(mat(dest1)-mat(dest2)))/scalem < 1e-5 , mean(abs(mat(dest1)-mat(dest2)))/scalem);
        }

    }

#endif // DLIB_USE_CUDA

// ----------------------------------------------------------------------------------------

    void test_max_pool(
        const int window_height,
        const int window_width,
        const int stride_y,
        const int stride_x,
        const int padding_y,
        const int padding_x
    )
    {
        print_spinner();
        resizable_tensor A, B, gradient_input;
        A.set_size(4,5,16,7);
        B.copy_size(A);
        gradient_input.copy_size(A);

        tt::tensor_rand rnd;
        rnd.fill_gaussian(A,0,1);
        rnd.fill_gaussian(B,0,1);
        rnd.fill_gaussian(gradient_input,0,1);


        tt::pooling mp;

        mp.setup_max_pooling(window_height,window_width,stride_y,stride_x,padding_y,padding_x);
        mp(A, B);

        // make sure max pooling does what it's spec says it should.
        DLIB_TEST( A.num_samples() == B.num_samples());
        DLIB_TEST( A.k() == B.k());

        DLIB_TEST( A.nr() == 1+(B.nr()+2*padding_y-window_height)/stride_y);
        DLIB_TEST( A.nc() == 1+(B.nc()+2*padding_x-window_width)/stride_x);

        const long x_offset = window_width/2 - padding_x;
        const long y_offset = window_height/2 - padding_y;
        for (long s = 0; s < A.num_samples(); ++s)
        {
            for (long k = 0; k < A.k(); ++k)
            {
                for (long r = 0; r < A.nr(); ++r)
                {
                    for (long c = 0; c < A.nc(); ++c)
                    {
                        DLIB_TEST_MSG(image_plane(A,s,k)(r,c) == max(subm_clipped(image_plane(B,s,k),
                                    centered_rect(c*stride_x+x_offset,
                                                  r*stride_y+y_offset,
                                                  window_width,
                                                  window_height))), 
                                                  "padding: "<< padding_x << "  " << padding_y 
                                                  << " window size: " << window_width << " " << window_height 
                                                  << " stride: " << stride_x << " " << stride_y
                                                  );
                    }
                }
            }
        }
    }

// ----------------------------------------------------------------------------------------

    void test_avg_pool(
        const int window_height,
        const int window_width,
        const int stride_y,
        const int stride_x,
        const int padding_y,
        const int padding_x
    )
    {
        print_spinner();
        resizable_tensor A, B, gradient_input;
        A.set_size(4,5,16,7);
        B.copy_size(A);
        gradient_input.copy_size(A);

        tt::tensor_rand rnd;
        rnd.fill_gaussian(A,0,1);
        rnd.fill_gaussian(B,0,1);
        rnd.fill_gaussian(gradient_input,0,1);


        tt::pooling mp;

        mp.setup_avg_pooling(window_height,window_width,stride_y,stride_x,padding_y,padding_x);
        mp(A, B);

        // make sure avg pooling does what it's spec says it should.
        DLIB_TEST( A.num_samples() == B.num_samples());
        DLIB_TEST( A.k() == B.k());
        DLIB_TEST( A.nr() == 1+(B.nr()+2*padding_y-window_height)/stride_y);
        DLIB_TEST( A.nc() == 1+(B.nc()+2*padding_x-window_width)/stride_x);

        const long x_offset = window_width/2 - padding_x;
        const long y_offset = window_height/2 - padding_y;
        for (long s = 0; s < A.num_samples(); ++s)
        {
            for (long k = 0; k < A.k(); ++k)
            {
                for (long r = 0; r < A.nr(); ++r)
                {
                    for (long c = 0; c < A.nc(); ++c)
                    {
                        float expected = mean(subm_clipped(image_plane(B,s,k),
                                            centered_rect(c*stride_x+x_offset,
                                                        r*stride_y+y_offset,
                                                        window_width,
                                                        window_height)));
                        float err = abs(image_plane(A,s,k)(r,c) - expected);
                        DLIB_TEST_MSG(err < 1e-5, err << "  " << expected << "  " << image_plane(A,s,k)(r,c));
                    }
                }
            }
        }
    }

// ----------------------------------------------------------------------------------------

    void test_layers()
    {
        {
            print_spinner();
            reorg_<2,2> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            tril_<-5, void, 1, 2> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }        
        {
            print_spinner();
            extract_<0,2,2,2> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            extract_<3,2,1,2> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            extract_<0,2,1,2> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            slice_<0,0,0,2,2,2> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            slice_<1,1,1,1,1,1> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            slice_<0,0,0,1,1,1> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            upsample_<1,1> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            upsample_<2,1> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            upsample_<2,2> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            upsample_<3,3> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            resize_to_<1,1> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            resize_to_<2,1> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            resize_to_<2,2> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            l2normalize_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            multiply_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            max_pool_<3,3,1,1> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            avg_pool_<3,3,1,1> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            affine_ l(CONV_MODE);
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            affine_ l(FC_MODE);
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            bn_<CONV_MODE> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            bn_<FC_MODE> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            layer_norm_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {  
            print_spinner();  
            rms_norm_ l;  
            auto res = test_layer(l);  
            DLIB_TEST_MSG(res, res);  
        }         
        {
            print_spinner();
            unit_rms_norm_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            cont_<3,3,3,2,2,0,0> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            cont_<3,3,3,2,2> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            cont_<3,3,3,1,1> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            cont_<3,3,3,1,1,0,0> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            cont_<3,2,2,2,2> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            con_<3,2,2,2,2> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            con_<3,3,3,1,1>l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            con_<3,3,2,1,1> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            con_<2,1,1,1,1> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            con_<3,0,2,2,2> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            con_<3,2,0,2,2> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            con_<3,0,0,2,2> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            fc_<1,FC_HAS_BIAS> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            fc_<5,FC_HAS_BIAS> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            fc_<4,FC_NO_BIAS> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            linear_<1, LINEAR_NO_BIAS> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            linear_<5, LINEAR_NO_BIAS> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            linear_<4, LINEAR_NO_BIAS> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            relu_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            prelu_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            leaky_relu_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            sig_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            mish_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            htan_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            clipped_relu_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            elu_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            gelu_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            smelu_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            silu_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            softmax_<operation_mode::CHANNEL_WISE> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            softmax_<operation_mode::PLANE_WISE> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            softmax_all_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            transpose_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            positional_encodings_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            embeddings_<7, 12> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            reshape_to_<-1, -1, -1> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            reshape_to_<-1, 3, 5> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            dlib::timpl::test_layer_params p({ 0, 0, 0, 8 /* d_model*/ });
            using transition_net = ffn<gelu, 8 /* d_model */, 2, input_tensor>;
            adaptive_computation_time_<transition_net, 3> l;
            l.enable_gradient_check_mode();
            auto res = test_layer(l, p);
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            rotary_positional_embedding_ l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, res);
        }
    }

// ----------------------------------------------------------------------------------------

    template <unsigned long n, typename SUBNET> using rcon = max_pool<2,2,2,2,relu<bn_con<con<n,5,5,1,1,SUBNET>>>>;
    template <unsigned long n, typename SUBNET> using rfc = relu<bn_fc<fc<n,SUBNET>>>;

    void test_tagging(
    )
    {
        typedef loss_multiclass_log<rfc<10,skip1<rfc<84,rfc<120,tag1<rcon<16,rcon<6,input<matrix<unsigned char>>>>>>>>>> net_type;

        net_type net;
        net_type net2(num_fc_outputs(4));

        DLIB_TEST(layer<tag1>(net).num_computational_layers == 8);
        DLIB_TEST(layer<skip1>(net).num_computational_layers == 8+3+3);
        DLIB_TEST(layer<tag1>(net).num_layers == 10);
        DLIB_TEST(layer<skip1>(net).num_layers == 10+3+3+1);
        DLIB_TEST(&layer<skip1>(net).get_output() == &layer<tag1>(net).get_output());
        DLIB_TEST(&layer<skip1>(net).get_output() != &layer<tag1>(net).subnet().subnet().get_output());
        DLIB_TEST(net.subnet().subnet().subnet().layer_details().get_num_outputs() == 10);
        DLIB_TEST(net2.subnet().subnet().subnet().layer_details().get_num_outputs() == 4);
    }

// ----------------------------------------------------------------------------------------

    template <
        int N, 
        template <typename> class BN, 
        int stride, 
        typename SUBNET
        > 
    using block  = BN<con<N,3,3,1,1,relu<BN<con<N,3,3,stride,stride,SUBNET>>>>>;

    template <
        template <int,template<typename>class,int,typename> class block, 
        int N, 
        template<typename>class BN, 
        typename SUBNET
        >
    using residual = add_prev1<block<N,BN,1,tag1<SUBNET>>>;

    template <
        template <int,template<typename>class,int,typename> class block, 
        int N, 
        template<typename>class BN, 
        typename SUBNET
        >
    using residual_down = add_prev2<avg_pool<2,2,2,2,skip1<tag2<block<N,BN,2,tag1<SUBNET>>>>>>;


    template <typename SUBNET> using res       = relu<residual<block,8,bn_con,SUBNET>>;
    template <typename SUBNET> using ares      = relu<residual<block,8,affine,SUBNET>>;
    template <typename SUBNET> using res_down  = relu<residual_down<block,8,bn_con,SUBNET>>;
    template <typename SUBNET> using ares_down = relu<residual_down<block,8,affine,SUBNET>>;

    template <typename SUBNET> 
    using pres  = prelu<add_prev1<bn_con<con<8,3,3,1,1,prelu<bn_con<con<8,3,3,1,1,tag1<SUBNET>>>>>>>>;

    void test_visit_functions()
    {
        using net_type2 = loss_multiclass_log<fc<10,
            avg_pool_everything<
            pres<res<res<res_down< // 2 prelu layers here
            tag4<repeat<9,pres,    // 9 groups, each containing 2 prelu layers  
            res_down<
            leaky_relu<res<
            input<matrix<unsigned char>>
            >>>>>>>>>>>>;

        net_type2 pnet;
        const net_type2& const_pnet = pnet;

        DLIB_TEST_MSG(pnet.num_layers == 132, pnet.num_layers);
        DLIB_TEST_MSG(pnet.num_computational_layers == 110, pnet.num_computational_layers);

        {
            std::vector<bool> hit(pnet.num_computational_layers, false);
            size_t count = 0;
            visit_layer_parameter_gradients(pnet, [&](size_t i, tensor& ){hit[i] = true; ++count; });
            for (auto x : hit)
                DLIB_TEST(x);
            DLIB_TEST(count == pnet.num_computational_layers);
        }
        {
            std::vector<bool> hit(pnet.num_computational_layers, false);
            size_t count = 0;
            visit_layer_parameter_gradients(const_pnet, [&](size_t i, const tensor& ){hit[i] = true; ++count; });
            for (auto x : hit)
                DLIB_TEST(x);
            DLIB_TEST(count == pnet.num_computational_layers);
        }

        {
            size_t count = 0;
            std::vector<bool> hit2(pnet.num_computational_layers, false);
            visit_layer_parameters(pnet, [&](size_t i, tensor& ){hit2[i] = true; ++count; });
            for (auto x : hit2)
                DLIB_TEST(x);
            DLIB_TEST(count == pnet.num_computational_layers);
        }
        {
            size_t count = 0;
            std::vector<bool> hit2(pnet.num_computational_layers, false);
            visit_layer_parameters(const_pnet, [&](size_t i, const tensor& ){hit2[i] = true; ++count; });
            for (auto x : hit2)
                DLIB_TEST(x);
            DLIB_TEST(count == pnet.num_computational_layers);
        }

        int num_relus = 0;
        visit_computational_layers(pnet, [&num_relus](relu_&) { ++num_relus; });
        DLIB_TEST(num_relus == 10);
        num_relus = 0;
        visit_computational_layers(const_pnet, [&num_relus](const relu_&) { ++num_relus; });
        DLIB_TEST(num_relus == 10);
        num_relus = 0;
        visit_computational_layers(const_pnet, [&num_relus](relu_&) { ++num_relus; });
        // Visiting doesn't happen in this case because a const network can't bind the non-const
        // relu_ reference used above. 
        DLIB_TEST(num_relus == 0);

        DLIB_TEST(layer<leaky_relu>(pnet).layer_details().get_alpha() == 0.01f);
        visit_computational_layers(pnet, [](leaky_relu_& l) { l = leaky_relu_(0.001f); });
        DLIB_TEST(layer<leaky_relu>(pnet).layer_details().get_alpha() == 0.001f);

        // make sure count_parameters() works since it depends on visiting too.  Initially the
        // network has 0 parameters.  But once we run something through it it will allocate its
        // parameters.
        DLIB_TEST_MSG(count_parameters(pnet) == 0, "count_parameters(pnet): "<< count_parameters(pnet));
        const matrix<unsigned char> input = zeros_matrix<unsigned char>(40,40);
        pnet(input);
        DLIB_TEST_MSG(count_parameters(pnet) == 17606, "count_parameters(pnet): "<< count_parameters(pnet));

    }

    float tensor_read_cpu(const tensor& t, long i, long k, long r, long c)
    {
        const float* p = t.host() + t.k() * t.nr() * t.nc() * i +
                        t.nr() * t.nc() * k + t.nc() * r + c;
        return *p;
    }
    void test_copy_tensor_cpu()
    {
        using namespace dlib::tt;
        print_spinner();
        resizable_tensor dest(10, 9, 7, 15);
        resizable_tensor src1(10, 3, 7, 15);
        resizable_tensor src2(10, 3, 7, 15);
        resizable_tensor src3(10, 9, 7, 15);
        tt::tensor_rand rnd;
        rnd.fill_gaussian(dest);
        rnd.fill_gaussian(src1);
        rnd.fill_gaussian(src2);
        rnd.fill_gaussian(src3);

        cpu::copy_tensor(false, dest, 0, src1, 0,  src1.k()); //full copy src1->dest
        cpu::copy_tensor(false, dest, src1.k(), src2, 0,  src2.k()); //full copy src2->dest with offset of src1
        cpu::copy_tensor(false, dest, src1.k() + src2.k(), src3, 3,  3); //partial copy src3 into the rest place of dest


        for (long i = 0; i < dest.num_samples(); ++i)
        {
            for (long k = 0; k < dest.k(); ++k)
            {
                for (long r = 0; r < dest.nr(); ++r)
                {
                    for (long c = 0; c < dest.nc(); ++c)
                    {
                        float dest_value = tensor_read_cpu(dest, i, k, r, c);
                        // first part is from src1
                        if (k < src1.k())
                        {
                            float src_value = tensor_read_cpu(src1, i, k, r, c);
                            DLIB_TEST(src_value == dest_value);
                        }
                        // second part is from src2
                        else if (k < src1.k() + src2.k())
                        {
                            float src_value = tensor_read_cpu(src2, i, k - src1.k(), r, c);
                            DLIB_TEST(src_value == dest_value);
                        }
                        // third part is from src3
                        else
                        {
                            float src_value = tensor_read_cpu(src3, i, k - src1.k() - src2.k() + 3, r, c);
                            DLIB_TEST(src_value == dest_value);
                        }
                    }
                }
            }
        }
    }
    void test_copy_tensor_add_to_cpu()
    {
        using namespace dlib::tt;
        print_spinner();
        resizable_tensor dest(10, 9, 7, 15);
        resizable_tensor src1(10, 3, 7, 15);
        resizable_tensor src2(10, 3, 7, 15);
        resizable_tensor src3(10, 9, 7, 15);
        tt::tensor_rand rnd;
        rnd.fill_gaussian(dest);
        rnd.fill_gaussian(src1);
        rnd.fill_gaussian(src2);
        rnd.fill_gaussian(src3);

        const resizable_tensor old_dest = dest;

        cpu::copy_tensor(true, dest, 0, src1, 0,  src1.k()); //full copy src1->dest
        cpu::copy_tensor(true, dest, src1.k(), src2, 0,  src2.k()); //full copy src2->dest with offset of src1
        cpu::copy_tensor(true, dest, src1.k() + src2.k(), src3, 3,  3); //partial copy src3 into the rest place of dest


        for (long i = 0; i < dest.num_samples(); ++i)
        {
            for (long k = 0; k < dest.k(); ++k)
            {
                for (long r = 0; r < dest.nr(); ++r)
                {
                    for (long c = 0; c < dest.nc(); ++c)
                    {
                        float old_dest_value = tensor_read_cpu(old_dest, i, k, r, c);
                        float dest_value = tensor_read_cpu(dest, i, k, r, c);
                        // first part is from src1
                        if (k < src1.k())
                        {
                            float src_value = tensor_read_cpu(src1, i, k, r, c)+old_dest_value;
                            DLIB_TEST(std::abs(src_value - dest_value) < 1e-6);
                        }
                        // second part is from src2
                        else if (k < src1.k() + src2.k())
                        {
                            float src_value = tensor_read_cpu(src2, i, k - src1.k(), r, c)+old_dest_value;
                            DLIB_TEST(std::abs(src_value - dest_value) < 1e-6);
                        }
                        // third part is from src3
                        else
                        {
                            float src_value = tensor_read_cpu(src3, i, k - src1.k() - src2.k() + 3, r, c)+old_dest_value;
                            DLIB_TEST(std::abs(src_value - dest_value) < 1e-6);
                        }
                    }
                }
            }
        }
    }
    void test_copy_tensor_slice_cpu()
    {
        using namespace dlib::tt;
        print_spinner();
        resizable_tensor dest(10, 9, 7, 15);
        resizable_tensor src1(10, 3, 7, 15);
        resizable_tensor src2(10, 3, 6, 12);
        resizable_tensor src3(10, 9, 7, 15);
        tt::tensor_rand rnd;
        rnd.fill_gaussian(dest);
        rnd.fill_gaussian(src1);
        rnd.fill_gaussian(src2);
        rnd.fill_gaussian(src3);

        const resizable_tensor old_dest = dest;

        cpu::copy_tensor(false, dest, 0, 0, 0, src1, 0, 0, 0, src1.k(), src1.nr(), src1.nc()); //full copy src1->dest
        cpu::copy_tensor(false, dest, src1.k(), 0, 0, src2, 0, 0, 0, src2.k(), src2.nr(), src2.nc()); //full copy src2->dest with offset of src1
        cpu::copy_tensor(false, dest, src1.k() + src2.k(), 1, 1, src3, 3, 1, 1, 3, src3.nr()-2, src3.nc()-2); //partial copy src3 into the rest place of dest


        for (long i = 0; i < dest.num_samples(); ++i)
        {
            for (long k = 0; k < dest.k(); ++k)
            {
                for (long r = 0; r < dest.nr(); ++r)
                {
                    for (long c = 0; c < dest.nc(); ++c)
                    {
                        float old_dest_value = tensor_read_cpu(old_dest, i, k, r, c);
                        float dest_value = tensor_read_cpu(dest, i, k, r, c);
                        // first part is from src1
                        if (k < src1.k())
                        {
                            float src_value = tensor_read_cpu(src1, i, k, r, c);
                            DLIB_TEST(src_value == dest_value);
                        }
                        // second part is from src2
                        else if (k < src1.k() + src2.k())
                        {
                            if (r < src2.nr() && c < src2.nc())
                            {
                                float src_value = tensor_read_cpu(src2, i, k - src1.k(), r, c);
                                DLIB_TEST(src_value == dest_value);
                            }
                            else
                            {
                                DLIB_TEST(old_dest_value == dest_value);
                            }
                        }
                        // third part is from src3
                        else
                        {
                            if (r > 0 && c > 0 && r + 1 < src3.nr() && c + 1 < src3.nc())
                            {
                                float src_value = tensor_read_cpu(src3, i, k - src1.k() - src2.k() + 3, r, c);
                                DLIB_TEST(src_value == dest_value);
                            }
                            else {
                                DLIB_TEST(old_dest_value == dest_value);
                            }
                        }
                    }
                }
            }
        }
    }
    void test_copy_tensor_slice_add_to_cpu()
    {
        using namespace dlib::tt;
        print_spinner();
        resizable_tensor dest(10, 9, 7, 15);
        resizable_tensor src1(10, 3, 7, 15);
        resizable_tensor src2(10, 3, 6, 12);
        resizable_tensor src3(10, 9, 7, 15);
        tt::tensor_rand rnd;
        rnd.fill_gaussian(dest);
        rnd.fill_gaussian(src1);
        rnd.fill_gaussian(src2);
        rnd.fill_gaussian(src3);

        const resizable_tensor old_dest = dest;

        cpu::copy_tensor(true, dest, 0, 0, 0, src1, 0, 0, 0, src1.k(), src1.nr(), src1.nc()); //full copy src1->dest
        cpu::copy_tensor(true, dest, src1.k(), 0, 0, src2, 0, 0, 0, src2.k(), src2.nr(), src2.nc()); //full copy src2->dest with offset of src1
        cpu::copy_tensor(true, dest, src1.k() + src2.k(), 1, 1, src3, 3, 1, 1, 3, src3.nr()-2, src3.nc()-2); //partial copy src3 into the rest place of dest

        for (long i = 0; i < dest.num_samples(); ++i)
        {
            for (long k = 0; k < dest.k(); ++k)
            {
                for (long r = 0; r < dest.nr(); ++r)
                {
                    for (long c = 0; c < dest.nc(); ++c)
                    {
                        float old_dest_value = tensor_read_cpu(old_dest, i, k, r, c);
                        float dest_value = tensor_read_cpu(dest, i, k, r, c);
                        // first part is from src1
                        if (k < src1.k())
                        {
                            float src_value = tensor_read_cpu(src1, i, k, r, c)+old_dest_value;
                            DLIB_TEST(std::abs(src_value - dest_value) < 1e-6);
                        }
                        // second part is from src2
                        else if (k < src1.k() + src2.k())
                        {
                            if (r < src2.nr() && c < src2.nc())
                            {
                                float src_value = tensor_read_cpu(src2, i, k - src1.k(), r, c)+old_dest_value;
                                DLIB_TEST(std::abs(src_value - dest_value) < 1e-6);
                            }
                            else
                            {
                                DLIB_TEST(old_dest_value == dest_value);
                            }
                        }
                        // third part is from src3
                        else
                        {
                            if (r > 0 && c > 0 && r + 1 < src3.nr() && c + 1 < src3.nc())
                            {
                                float src_value = tensor_read_cpu(src3, i, k - src1.k() - src2.k() + 3, r, c)+old_dest_value;
                                DLIB_TEST(std::abs(src_value - dest_value) < 1e-6);
                            }
                            else
                            {
                                DLIB_TEST(old_dest_value == dest_value);
                            }
                        }
                    }
                }
            }
        }
    }
#ifdef DLIB_USE_CUDA
    void test_copy_tensor_gpu()
    {
        using namespace dlib::tt;
        print_spinner();
        resizable_tensor dest(10, 9, 7, 15);
        resizable_tensor src1(10, 3, 7, 15);
        resizable_tensor src2(10, 3, 7, 15);
        resizable_tensor src3(10, 9, 7, 15);
        tt::tensor_rand rnd;
        rnd.fill_gaussian(dest);
        rnd.fill_gaussian(src1);
        rnd.fill_gaussian(src2);
        rnd.fill_gaussian(src3);
        cuda::copy_tensor(false, dest, 0, src1, 0,  src1.k()); //full copy src1->dest
        cuda::copy_tensor(false, dest, src1.k(), src2, 0,  src2.k()); //full copy src2->dest with offset of src1
        cuda::copy_tensor(false, dest, src1.k() + src2.k(), src3, 3,  3); //partial copy src3 into the rest place of dest


        for (long i = 0; i < dest.num_samples(); ++i)
        {
            for (long k = 0; k < dest.k(); ++k)
            {
                for (long r = 0; r < dest.nr(); ++r)
                {
                    for (long c = 0; c < dest.nc(); ++c)
                    {
                        float dest_value = tensor_read_cpu(dest, i, k, r, c);
                        // first part is from src1
                        if (k < src1.k())
                        {
                            float src_value = tensor_read_cpu(src1, i, k, r, c);
                            DLIB_TEST(src_value == dest_value);
                        }
                            // second part is from src2
                        else if (k < src1.k() + src2.k())
                        {
                            float src_value = tensor_read_cpu(src2, i, k - src1.k(), r, c);
                            DLIB_TEST(src_value == dest_value);
                        }
                            // third part is from src3
                        else
                        {
                            float src_value = tensor_read_cpu(src3, i, k - src1.k() - src2.k() + 3, r, c);
                            DLIB_TEST(src_value == dest_value);
                        }
                    }
                }
            }
        }
    }
    void test_copy_tensor_add_to_gpu()
    {
        using namespace dlib::tt;
        print_spinner();
        resizable_tensor dest(10, 9, 7, 15);
        resizable_tensor src1(10, 3, 7, 15);
        resizable_tensor src2(10, 3, 7, 15);
        resizable_tensor src3(10, 9, 7, 15);
        tt::tensor_rand rnd;
        rnd.fill_gaussian(dest);
        rnd.fill_gaussian(src1);
        rnd.fill_gaussian(src2);
        rnd.fill_gaussian(src3);

        const resizable_tensor old_dest = dest;

        cuda::copy_tensor(true, dest, 0, src1, 0,  src1.k()); //full copy src1->dest
        cuda::copy_tensor(true, dest, src1.k(), src2, 0,  src2.k()); //full copy src2->dest with offset of src1
        cuda::copy_tensor(true, dest, src1.k() + src2.k(), src3, 3,  3); //partial copy src3 into the rest place of dest


        for (long i = 0; i < dest.num_samples(); ++i)
        {
            for (long k = 0; k < dest.k(); ++k)
            {
                for (long r = 0; r < dest.nr(); ++r)
                {
                    for (long c = 0; c < dest.nc(); ++c)
                    {
                        float old_dest_value = tensor_read_cpu(old_dest, i, k, r, c);
                        float dest_value = tensor_read_cpu(dest, i, k, r, c);
                        // first part is from src1
                        if (k < src1.k())
                        {
                            float src_value = tensor_read_cpu(src1, i, k, r, c)+old_dest_value;
                            DLIB_TEST_MSG(std::abs(src_value - dest_value) < 1e-6, std::abs(src_value - dest_value));
                        }
                            // second part is from src2
                        else if (k < src1.k() + src2.k())
                        {
                            float src_value = tensor_read_cpu(src2, i, k - src1.k(), r, c)+old_dest_value;
                            DLIB_TEST(std::abs(src_value - dest_value) < 1e-6);
                        }
                            // third part is from src3
                        else
                        {
                            float src_value = tensor_read_cpu(src3, i, k - src1.k() - src2.k() + 3, r, c)+old_dest_value;
                            DLIB_TEST(std::abs(src_value - dest_value) < 1e-6);
                        }
                    }
                }
            }
        }
    }
    void test_copy_tensor_slice_gpu()
    {
        using namespace dlib::tt;
        print_spinner();
        resizable_tensor dest(10, 9, 7, 15);
        resizable_tensor src1(10, 3, 7, 15);
        resizable_tensor src2(10, 3, 6, 12);
        resizable_tensor src3(10, 9, 7, 15);
        tt::tensor_rand rnd;
        rnd.fill_gaussian(dest);
        rnd.fill_gaussian(src1);
        rnd.fill_gaussian(src2);
        rnd.fill_gaussian(src3);

        const resizable_tensor old_dest = dest;

        cuda::copy_tensor(false, dest, 0, 0, 0, src1, 0, 0, 0, src1.k(), src1.nr(), src1.nc()); //full copy src1->dest
        cuda::copy_tensor(false, dest, src1.k(), 0, 0, src2, 0, 0, 0, src2.k(), src2.nr(), src2.nc()); //full copy src2->dest with offset of src1
        cuda::copy_tensor(false, dest, src1.k() + src2.k(), 1, 1, src3, 3, 1, 1, 3, src3.nr()-2, src3.nc()-2); //partial copy src3 into the rest place of dest


        for (long i = 0; i < dest.num_samples(); ++i)
        {
            for (long k = 0; k < dest.k(); ++k)
            {
                for (long r = 0; r < dest.nr(); ++r)
                {
                    for (long c = 0; c < dest.nc(); ++c)
                    {
                        float old_dest_value = tensor_read_cpu(old_dest, i, k, r, c);
                        float dest_value = tensor_read_cpu(dest, i, k, r, c);
                        // first part is from src1
                        if (k < src1.k())
                        {
                            float src_value = tensor_read_cpu(src1, i, k, r, c);
                            DLIB_TEST(src_value == dest_value);
                        }
                        // second part is from src2
                        else if (k < src1.k() + src2.k())
                        {
                            if (r < src2.nr() && c < src2.nc())
                            {
                                float src_value = tensor_read_cpu(src2, i, k - src1.k(), r, c);
                                DLIB_TEST(src_value == dest_value);
                            }
                            else
                            {
                                DLIB_TEST(old_dest_value == dest_value);
                            }
                        }
                        // third part is from src3
                        else
                        {
                            if (r > 0 && c > 0 && r + 1 < src3.nr() && c + 1 < src3.nc())
                            {
                                float src_value = tensor_read_cpu(src3, i, k - src1.k() - src2.k() + 3, r, c);
                                DLIB_TEST(src_value == dest_value);
                            }
                            else {
                                DLIB_TEST(old_dest_value == dest_value);
                            }
                        }
                    }
                }
            }
        }
    }
    void test_copy_tensor_slice_add_to_gpu()
    {
        using namespace dlib::tt;
        print_spinner();
        resizable_tensor dest(10, 9, 7, 15);
        resizable_tensor src1(10, 3, 7, 15);
        resizable_tensor src2(10, 3, 6, 12);
        resizable_tensor src3(10, 9, 7, 15);
        tt::tensor_rand rnd;
        rnd.fill_gaussian(dest);
        rnd.fill_gaussian(src1);
        rnd.fill_gaussian(src2);
        rnd.fill_gaussian(src3);

        const resizable_tensor old_dest = dest;

        cuda::copy_tensor(true, dest, 0, 0, 0, src1, 0, 0, 0, src1.k(), src1.nr(), src1.nc()); //full copy src1->dest
        cuda::copy_tensor(true, dest, src1.k(), 0, 0, src2, 0, 0, 0, src2.k(), src2.nr(), src2.nc()); //full copy src2->dest with offset of src1
        cuda::copy_tensor(true, dest, src1.k() + src2.k(), 1, 1, src3, 3, 1, 1, 3, src3.nr()-2, src3.nc()-2); //partial copy src3 into the rest place of dest

        for (long i = 0; i < dest.num_samples(); ++i)
        {
            for (long k = 0; k < dest.k(); ++k)
            {
                for (long r = 0; r < dest.nr(); ++r)
                {
                    for (long c = 0; c < dest.nc(); ++c)
                    {
                        float old_dest_value = tensor_read_cpu(old_dest, i, k, r, c);
                        float dest_value = tensor_read_cpu(dest, i, k, r, c);
                        // first part is from src1
                        if (k < src1.k())
                        {
                            float src_value = tensor_read_cpu(src1, i, k, r, c)+old_dest_value;
                            DLIB_TEST(std::abs(src_value - dest_value) < 1e-6);
                        }
                        // second part is from src2
                        else if (k < src1.k() + src2.k())
                        {
                            if (r < src2.nr() && c < src2.nc())
                            {
                                float src_value = tensor_read_cpu(src2, i, k - src1.k(), r, c)+old_dest_value;
                                DLIB_TEST(std::abs(src_value - dest_value) < 1e-6);
                            }
                            else
                            {
                                DLIB_TEST(old_dest_value == dest_value);
                            }
                        }
                        // third part is from src3
                        else
                        {
                            if (r > 0 && c > 0 && r + 1 < src3.nr() && c + 1 < src3.nc())
                            {
                                float src_value = tensor_read_cpu(src3, i, k - src1.k() - src2.k() + 3, r, c)+old_dest_value;
                                DLIB_TEST(std::abs(src_value - dest_value) < 1e-6);
                            }
                            else
                            {
                                DLIB_TEST(old_dest_value == dest_value);
                            }
                        }
                    }
                }
            }
        }
    }
#endif//DLIB_USE_CUDA

    template <typename SUBNET> using concat_block1 = con<5,1,1,1,1,SUBNET>;
    template <typename SUBNET> using concat_block2 = con<8,3,3,1,1,SUBNET>;
    template <typename SUBNET> using concat_block3 = max_pool<3,3,1,1,SUBNET>;
    template <typename SUBNET> using concat_incept = inception3<concat_block1,concat_block2,concat_block3,SUBNET>;

    void test_concat()
    {
        using namespace dlib::tt;
        print_spinner();

        using net_type = concat_incept<input<matrix<float>>>;

        resizable_tensor data(10, 1, 111, 222);
        tt::tensor_rand rnd;
        rnd.fill_gaussian(data);

        net_type net;


        auto& out = net.forward(data);

        auto& b1o = layer<itag1>(net).get_output();
        auto& b2o = layer<itag2>(net).get_output();
        auto& b3o = layer<itag3>(net).get_output();

        resizable_tensor dest(10, 14, 111, 222);
        copy_tensor(false, dest, 0, b1o, 0,  b1o.k());
        copy_tensor(false, dest, b1o.k(), b2o, 0,  b2o.k());
        copy_tensor(false, dest, b1o.k() + b2o.k(), b3o, 0,  b3o.k());

        DLIB_TEST(dest.size() == out.size());
        int error = memcmp(dest.host(), out.host(), dest.size());
        DLIB_TEST(error == 0);

        resizable_tensor gr(10, 14, 111, 222);
        rnd.fill_gaussian(gr);

        resizable_tensor params;
        net.layer_details().backward(gr, net, params);

        auto& b1g = layer<itag1>(net).subnet().get_gradient_input();
        auto& b2g = layer<itag2>(net).subnet().get_gradient_input();
        auto& b3g = layer<itag3>(net).subnet().get_gradient_input();

        resizable_tensor g1(10, 5, 111, 222);
        resizable_tensor g2(10, 8, 111, 222);
        resizable_tensor g3(10, 1, 111, 222);

        copy_tensor(false, g1, 0, gr, 0,  g1.k());
        copy_tensor(false, g2, 0, gr, g1.k(), g2.k());
        copy_tensor(false, g3, 0, gr, g1.k() + g2.k(), g3.k());
        DLIB_TEST(g1.size() == b1g.size());
        error = memcmp(g1.host(), b1g.host(), b1g.size());
        DLIB_TEST(error == 0);
        DLIB_TEST(g2.size() == b2g.size());
        error = memcmp(g2.host(), b2g.host(), b2g.size());
        DLIB_TEST(error == 0);
        DLIB_TEST(g3.size() == b3g.size());
        error = memcmp(g3.host(), b3g.host(), b3g.size());
        DLIB_TEST(error == 0);
    }

// ----------------------------------------------------------------------------------------

    void test_simple_linear_regression()
    {
        const int num_samples = 1000;
        ::std::vector<matrix<double>> x(num_samples);
        ::std::vector<float> y(num_samples);
        ::std::default_random_engine generator(16);
        ::std::normal_distribution<float> distribution(0,0.1);
        const float true_intercept = 50.0;
        const float true_slope = 10.0;
        for ( int ii = 0; ii < num_samples; ++ii )
        {
            const double val = static_cast<double>(ii)/10;
            matrix<double> tmp(1,1);
            tmp = val;
            x[ii] = tmp;
            y[ii] = (true_intercept + true_slope*static_cast<float>(val) + distribution(generator));
        }

        using net_type = loss_mean_squared<fc<1, input<matrix<double>>>>;
        net_type net;
        layer<1>(net).layer_details().set_bias_learning_rate_multiplier(300);
        sgd defsolver(0,0.9);
        dnn_trainer<net_type> trainer(net, defsolver);
        trainer.set_learning_rate(1e-5);
        trainer.set_min_learning_rate(1e-6);
        trainer.set_mini_batch_size(50);
        trainer.set_max_num_epochs(170);
        trainer.train(x, y);

        const float slope = layer<1>(net).layer_details().get_weights().host()[0];
        const float slope_error = abs(true_slope - slope);
        const float intercept = layer<1>(net).layer_details().get_biases().host()[0];
        const float intercept_error = abs(true_intercept - intercept);
        const float eps_slope = 0.05, eps_intercept = 0.1;

        DLIB_TEST_MSG(slope_error <= eps_slope,
                      "Expected slope = " << true_slope << " Estimated slope = " << slope << " Error limit = " << eps_slope);
        DLIB_TEST_MSG(intercept_error <= eps_intercept,
                      "Expected intercept = " << true_intercept << " Estimated intercept = " << intercept << " Error limit = " << eps_intercept);

    }

// ----------------------------------------------------------------------------------------

    void test_simple_linear_regression_eil()
    {
        print_spinner();
        const int num_samples = 1000;
        ::std::vector<matrix<double>> x(num_samples);
        ::std::vector<float> y(num_samples);
        ::std::default_random_engine generator(16);
        ::std::normal_distribution<float> distribution(0,0.0001);
        const float true_intercept = 50.0;
        const float true_slope = 10.0;
        for ( int ii = 0; ii < num_samples; ++ii )
        {
            const double val = static_cast<double>(ii)/10;
            matrix<double> tmp(1,1);
            tmp = val;
            x[ii] = tmp;
            y[ii] = (true_intercept + true_slope*static_cast<float>(val) + distribution(generator));
        }

        using net_type = loss_epsilon_insensitive<fc<1, input<matrix<double>>>>;
        net_type net(0.01);
        layer<1>(net).layer_details().set_bias_learning_rate_multiplier(300);
        sgd defsolver(0,0.9);
        dnn_trainer<net_type> trainer(net, defsolver);
        trainer.set_learning_rate(1e-5);
        trainer.set_min_learning_rate(1e-8);
        trainer.set_mini_batch_size(50);
        trainer.set_max_num_epochs(570);
        trainer.train(x, y);

        const float slope = layer<1>(net).layer_details().get_weights().host()[0];
        const float slope_error = abs(true_slope - slope);
        const float intercept = layer<1>(net).layer_details().get_biases().host()[0];
        const float intercept_error = abs(true_intercept - intercept);
        const float eps_slope = 0.01, eps_intercept = 0.1;

        dlog << LINFO << "slope_error: "<< slope_error;
        dlog << LINFO << "intercept_error: "<< intercept_error;
        DLIB_TEST_MSG(slope_error <= eps_slope,
                      "Expected slope = " << true_slope << " Estimated slope = " << slope << " Error limit = " << eps_slope);
        DLIB_TEST_MSG(intercept_error <= eps_intercept,
                      "Expected intercept = " << true_intercept << " Estimated intercept = " << intercept << " Error limit = " << eps_intercept);

    }

// ----------------------------------------------------------------------------------------

    void test_simple_linear_regression_with_mult_prev()
    {
        srand(1234);
        print_spinner();
        const int num_samples = 1000;
        ::std::vector<matrix<double>> x(num_samples);
        ::std::vector<float> y(num_samples);
        const float true_slope = 2.0;
        for ( int ii = 0; ii < num_samples; ++ii )
        {
            const double val = static_cast<double>(ii-500)/100;
            matrix<double> tmp(1,1);
            tmp = val;
            x[ii] = tmp;
            y[ii] = ( true_slope*static_cast<float>(val*val));
        }

        randomize_samples(x,y);

        using net_type = loss_mean_squared<fc<1, mult_prev1<fc<2,tag1<fc<2,input<matrix<double>>>>>>>>;
        net_type net;
        sgd defsolver(0,0.9);
        dnn_trainer<net_type> trainer(net, defsolver);
        trainer.set_learning_rate(1e-5);
        trainer.set_min_learning_rate(1e-11);
        trainer.set_mini_batch_size(50);
        trainer.set_max_num_epochs(2000);
        trainer.train(x, y);

        running_stats<double> rs;
        for (size_t i = 0; i < x.size(); ++i)
        {
            double val = y[i];
            double out = net(x[i]);
            rs.add(std::abs(val-out));
        }
        dlog << LINFO << "rs.mean(): " << rs.mean();
        dlog << LINFO << "rs.stddev(): " << rs.stddev();
        dlog << LINFO << "rs.max(): " << rs.max();
        DLIB_TEST(rs.mean() < 0.1);
    }

// ----------------------------------------------------------------------------------------

void test_multm_prev()
{
    print_spinner();
    using net_type = tag1<multm_prev6<skip5<tag6<transpose<tag5<input<matrix<float>>>>>>>>;
    net_type net;

    dlib::rand rnd;
    const int nr = 3, nc = 4;
    const int n_samples = 3, k = 1;
    std::vector<matrix<float>> x(n_samples);
    matrix<float> xtmp(nr, nc);
    for (int ii = 0; ii < n_samples; ++ii) {
        for (int jj = 0; jj < nr; ++jj)
            for (int kk = 0; kk < nc; ++kk)
                xtmp(jj, kk) = rnd.get_random_gaussian();
        x[ii] = xtmp;
    }

    resizable_tensor input_tensor;
    net.to_tensor(&x[0], &x[0] + n_samples, input_tensor);
    net.forward(input_tensor);

    resizable_tensor expected_output(n_samples, k, nr, nr);
    matrix<float> input_mat(nr, nc);
    matrix<float> output_mat(nr, nr);

    for (long s = 0; s < n_samples; ++s) {
        for (long r = 0; r < nr; ++r) {
            for (long c = 0; c < nc; ++c) {
                input_mat(r, c) = input_tensor.host()[tensor_index(input_tensor, s, 0, r, c)];
            }
        }
        output_mat = input_mat * trans(input_mat);

        for (long r = 0; r < nr; ++r) {
            for (long c = 0; c < nr; ++c) {
                expected_output.host()[tensor_index(expected_output, s, 0, r, c)] = output_mat(r, c);
            }
        }
    }

    auto& net_output = layer<tag1>(net).get_output();
    DLIB_TEST(max(abs(mat(net_output) - mat(expected_output))) < 1e-5);
}

// ----------------------------------------------------------------------------------------

    void test_multioutput_linear_regression()
    {
        const int num_outputs = 2;
        const int num_samples = 1000;
        ::std::vector<matrix<double>> x(num_samples);
        ::std::vector<matrix<float>> y(num_samples);
        ::std::default_random_engine generator(16);
        ::std::normal_distribution<float> distribution(0,0.1);
        ::std::normal_distribution<float> slope_distribution(10,5);
        ::std::normal_distribution<float> intercept_distribution(50,10);
        ::std::vector<float> true_intercepts(num_outputs);
        ::std::vector<float> true_slopes(num_outputs);
        for ( int jj = 0; jj < num_outputs; ++jj )
        {
            true_slopes[jj] = slope_distribution(generator);
            true_intercepts[jj] = intercept_distribution(generator);
        }
        matrix<float> ytmp(num_outputs, 1);
        for ( int ii = 0; ii < num_samples; ++ii )
        {
            const double val = static_cast<double>(ii)/10;
            matrix<double> tmp(1,1);
            tmp = val;
            x[ii] = tmp;
            for ( int jj = 0; jj < num_outputs; ++jj )
                ytmp(jj, 0) = (true_intercepts[jj] + true_slopes[jj]*static_cast<float>(val) + distribution(generator));

            y[ii] = ytmp;
        }

        using net_type = loss_mean_squared_multioutput<fc<num_outputs, input<matrix<double>>>>;
        net_type net;
        layer<1>(net).layer_details().set_bias_learning_rate_multiplier(900);
        sgd defsolver(0,0.9);
        dnn_trainer<net_type> trainer(net, defsolver);
        trainer.set_learning_rate(1e-5);
        trainer.set_min_learning_rate(1e-6);
        trainer.set_mini_batch_size(50);
        trainer.set_max_num_epochs(170);
        trainer.train(x, y);

        float slope_error = 0.0;
        float intercept_error = 0.0;
        const float eps_slope = 0.05, eps_intercept = 0.1;

        for ( int jj = 0; jj < num_outputs; ++jj )
        {
            slope_error += abs(layer<1>(net).layer_details().get_weights().host()[jj] - true_slopes[jj]);
            intercept_error += abs(layer<1>(net).layer_details().get_biases().host()[jj] - true_intercepts[jj]);
        }

        slope_error /= float(num_outputs);
        intercept_error /= float(num_outputs);

        DLIB_TEST_MSG(slope_error <= eps_slope,
                      "Average absolute slope error = " << slope_error << " Error limit = " << eps_slope);
        DLIB_TEST_MSG(intercept_error <= eps_intercept,
                      "Average absolute intercept error = " << intercept_error << " Error limit = " << eps_intercept);

    }

// ----------------------------------------------------------------------------------------

    void test_simple_autoencoder()
    {
        print_spinner();

        srand(1234);

        const int output_width = 7;
        const int output_height = 7;
        const int num_samples = 100;
        ::std::vector<matrix<float>> x(num_samples);

        matrix<float> tmp(output_width, output_height);
        for (int i = 0; i < num_samples; ++i)
        {
            const int model = i % 4;

            for (int r = 0; r < output_height; ++r)
                for (int c = 0; c < output_width; ++c)
                    switch (model) {
                    case 0: tmp(r, c) = r / output_height; break;
                    case 1: tmp(r, c) = c / output_width; break;
                    case 2: tmp(r, c) = 1.0 - r / output_height; break;
                    case 3: tmp(r, c) = 1.0 - c / output_width; break;
                    default: DLIB_TEST_MSG(false, "Invalid model: " << model << " (should be between 0 and 3)");
                    }

            x[i] = tmp;
        }

        using net_type = loss_mean_squared_per_pixel<
                            cont<1,output_height,output_width,2,2,
                            relu<con<4,output_height,output_width,2,2,
                            input<matrix<float>>>>>>;
        net_type net;

        const auto autoencoder_error = [&x, &net, &output_height, &output_width]()
        {
            const auto y = net(x);
            double error = 0.0;
            for (size_t i = 0; i < x.size(); ++i)
                for (int r = 0; r < output_height; ++r)
                    for (int c = 0; c < output_width; ++c)
                        error += fabs(y[i](r, c) - x[i](r, c));

            return error / (x.size() * output_height * output_width);
        };

        // The autoencoder can't be very good before it's been trained
        // (or at least the probability of the reconstruction error
        // being small should be super low; in fact, the error ought to
        // be much higher than 0.01, however since the initialization
        // is random, putting the limit below too high could make the
        // tests fail when other, unrelated tests are added into the
        // sequence)
        const double error_before = autoencoder_error();
        DLIB_TEST_MSG(error_before > 0.01, "Autoencoder error before training = " << error_before);

        // Make sure there's an information bottleneck, as intended
        const auto& output2 = dlib::layer<2>(net).get_output();
        DLIB_TEST(output2.nr() == 1);
        DLIB_TEST(output2.nc() == 1);
        DLIB_TEST(output2.k() == 4);

        sgd defsolver(0,0.9);
        dnn_trainer<net_type> trainer(net, defsolver);
        trainer.set_learning_rate(0.01);
        trainer.set_max_num_epochs(1000);
        trainer.train(x, x);

        // Now we should have learned everything there is to it
        const double error_after = autoencoder_error();
        DLIB_TEST_MSG(error_after < 1e-6, "Autoencoder error after training = " << error_after);
    }

// ----------------------------------------------------------------------------------------
    void test_linear()
    {
        print_spinner();

        // Define the network
        using net_type = tag2<linear_no_bias<6, tag1<input<matrix<float>>>>>;
        net_type net;

        // Input tensor
        const int n_samples = 3;
        std::vector<matrix<float>> x(n_samples);
        matrix<float> xtmp(2, 4);
        xtmp = 1.0f, 2.0f, 3.0f, 4.0f,
            5.0f, 6.0f, 7.0f, 8.0f;
        x[0] = xtmp;
        xtmp = 9.0f, 10.0f, 11.0f, 12.0f,
            13.0f, 14.0f, 15.0f, 16.0f;
        x[1] = xtmp;
        xtmp = 17.0f, 18.0f, 19.0f, 20.0f,
            21.0f, 22.0f, 23.0f, 24.0f;
        x[2] = xtmp;

        // Convert input matrix to tensor
        resizable_tensor input_tensor;
        net.to_tensor(&x[0], &x[0] + n_samples, input_tensor);
        net.forward(input_tensor);

        // Get the internal linear weights
        matrix<float> w = mat(layer<tag2>(net).subnet().layer_details().get_weights());

        // Theoretical calculation of the output
        std::vector<matrix<float>> expected_outputs(n_samples);
        for (int i = 0; i < n_samples; ++i) {
            matrix<float> input_matrix = x[i];
            expected_outputs[i] = input_matrix * w;
        }

        // Compare output tensor with expected output
        auto& net_output = layer<tag2>(net).get_output();

        // Display results
        for (int i = 0; i < n_samples; ++i) {
            matrix<float> output_sample;
            output_sample.set_size(2, 6);
            for (long r = 0; r < output_sample.nr(); ++r) {
                for (long c = 0; c < output_sample.nc(); ++c) {
                    output_sample(r, c) = net_output.host()[tensor_index(net_output, i, 0, r, c)];
                }
            }
            DLIB_TEST_MSG(max(abs(output_sample - expected_outputs[i])) < 1e-5,
                "linear layer - sample " + std::to_string(i));
        }
    }

// ----------------------------------------------------------------------------------------

    void test_loss_mean_squared_per_channel_and_pixel()
    {
        print_spinner();

        const int num_samples = 1000;
        const long num_channels = 10;
        const long dimension = 3;
        ::std::vector<matrix<float>> inputs;
        ::std::vector<::std::array<matrix<float>, num_channels>> labels;
        for (int i = 0; i < num_samples; ++i)
        {
            matrix<float> x = matrix_cast<float>(randm(5, dimension));
            matrix<float> w = matrix_cast<float>(randm(num_channels, 5));
            matrix<float> y = w * x;
            DLIB_CASSERT(y.nr() == num_channels);
            ::std::array<matrix<float>, num_channels> y_arr;
            // convert y to an array of matrices
            for (long c = 0; c < num_channels; ++c)
            {
                y_arr[c] = rowm(y, c);
            }
            inputs.push_back(::std::move(x));
            labels.push_back(::std::move(y_arr));
        }

        const long num_outputs = num_channels * dimension;
        using net_type = loss_mean_squared_per_channel_and_pixel<num_channels,
                            extract<0, num_channels, 1, dimension,
                            fc<num_outputs,
                            relu<bn_fc<fc<500,
                            input<matrix<float>>>>>>>>;
        net_type net;

        const auto compute_error = [&inputs, &labels, &net, num_channels]()
        {
            const auto out = net(inputs);
            double error = 0.0;
            for (size_t i = 0; i < out.size(); ++i)
            {
                for (long c = 0; c < num_channels; ++c)
                {
                    error += mean(squared(out[i][c] - labels[i][c]));
                }
            }
            return error / out.size() / num_channels;
        };

        const auto error_before = compute_error();
        dnn_trainer<net_type> trainer(net);
        trainer.set_learning_rate(0.1);
        trainer.set_iterations_without_progress_threshold(500);
        trainer.set_min_learning_rate(1e-6);
        trainer.set_mini_batch_size(50);
        trainer.set_max_num_epochs(100);
        trainer.train(inputs, labels);
        const auto error_after = compute_error();
        DLIB_TEST_MSG(error_after < error_before, "multi channel error increased after training");
#if DLIB_USE_CUDA
        cuda::compute_loss_mean_squared_per_channel_and_pixel cuda_compute;
        cpu::compute_loss_mean_squared_per_channel_and_pixel cpu_compute;
        double cuda_loss, cpu_loss;
        const tensor& output_tensor = net.subnet().get_output();
        resizable_tensor cuda_grad(output_tensor), cpu_grad(output_tensor);
        cuda_compute(labels.begin(), output_tensor, cuda_grad, cuda_loss);
        cpu_compute(labels.begin(), output_tensor, cpu_grad, cpu_loss);
        DLIB_TEST(cuda_grad.size() == cpu_grad.size());
        for (size_t i = 0; i < cuda_grad.size(); ++i)
        {
            DLIB_TEST(::std::abs(*(cuda_grad.begin() + i) - *(cpu_grad.begin() + i)) < 1e-8);
        }
        const auto err = abs(cuda_loss - cpu_loss) / cpu_loss;
        DLIB_TEST_MSG(err < 1e-6, "multi channel cuda and cpu losses differ");
#endif
    }

// ----------------------------------------------------------------------------------------

    void test_loss_binary_log_per_pixel_learned_params_on_trivial_two_pixel_task()
    {
        print_spinner();

        ::std::vector<matrix<float>> x({ matrix<float,2,1>({ -1, 1 }) });
        ::std::vector<matrix<float>> y({ matrix<float,2,1>({ -1, 1 }) });

        using net_type = loss_binary_log_per_pixel<con<1,1,1,1,1,input<matrix<float>>>>;
        net_type net;

        dnn_trainer<net_type> trainer(net, sgd(0,0));
        trainer.set_learning_rate(1e7);
        trainer.set_max_num_epochs(1);
        trainer.train(x, y);

        const tensor& learned_params = layer<1>(net).layer_details().get_layer_params();
        const float* learned_params_data = learned_params.host();

        DLIB_TEST(learned_params_data[0] > 1e5);
        DLIB_TEST(abs(learned_params_data[1]) < 1);
    }

// ----------------------------------------------------------------------------------------

    void test_loss_binary_log_per_pixel_outputs_on_trivial_task()
    {
        print_spinner();

        constexpr int input_height = 7;
        constexpr int input_width = 5;
        constexpr int output_height = input_height;
        constexpr int output_width = input_width;
        constexpr int num_samples = 7;

        ::std::vector<matrix<double>> x(num_samples);
        ::std::vector<matrix<float>> y(num_samples);

        matrix<double> xtmp(input_height, input_width);
        matrix<float> ytmp(output_height, output_width);

        ::std::default_random_engine generator(16);
        ::std::normal_distribution<double> n01(0);

        const auto z = 0.674490; // This should give us a 50/50 split between the classes

        // Generate training data: random inputs x, and the corresponding target outputs y
        for (int ii = 0; ii < num_samples; ++ii) {
            for (int jj = 0; jj < input_height; ++jj) {
                for (int kk = 0; kk < input_width; ++kk) {
                    xtmp(jj, kk) = n01(generator);
                    ytmp(jj, kk) = std::abs(xtmp(jj, kk)) > z ? 1.f : -1.f;
                }
            }
            x[ii] = xtmp;
            y[ii] = ytmp;
        }

        using net_type = loss_binary_log_per_pixel<con<1,1,1,1,1,relu<con<10,1,1,1,1,input<matrix<double>>>>>>;
        net_type net;

        dnn_trainer<net_type> trainer(net, sgd(0, 0.9));
        trainer.set_learning_rate(1);
        trainer.set_max_num_epochs(800);
        trainer.train(x, y);

        // The learning task is easy, so the net should have no problem
        // getting all the outputs right.
        const auto response = net(x);
        for (int ii = 0; ii < num_samples; ++ii)
            for (int jj = 0; jj < output_height; ++jj)
                for (int kk = 0; kk < output_width; ++kk)
                    DLIB_TEST((response[ii](jj,kk) > 0) == (y[ii](jj,kk) > 0));
    }

// ----------------------------------------------------------------------------------------

    void test_loss_binary_log_per_pixel_with_noise_and_pixels_to_ignore()
    {
        // Test learning when some pixels are to be ignored, etc.

        print_spinner();

        constexpr int input_height = 5;
        constexpr int input_width = 7;
        constexpr int output_height = input_height;
        constexpr int output_width = input_width;
        const int num_samples = 1000;
        const double ignore_probability = 0.5;
        const double noise_probability = 0.05;

        ::std::default_random_engine generator(16);
        ::std::bernoulli_distribution ignore(ignore_probability);
        ::std::bernoulli_distribution noise_occurrence(noise_probability);
        ::std::bernoulli_distribution noisy_label(0.5);

        ::std::vector<matrix<double>> x(num_samples);
        ::std::vector<matrix<float>> y(num_samples);

        ::std::vector<int> truth_histogram(2);

        matrix<double> xtmp(input_height, input_width);
        matrix<float> ytmp(output_height, output_width);

        // The function to be learned.
        const auto ground_truth = [](const matrix<double>& x, int row, int column) {
            double sum = 0.0;
            const int first_column = std::max(0, column - 1);
            const int last_column = std::min(static_cast<int>(x.nc() - 1), column + 1);
            for (int c = first_column; c <= last_column; ++c) {
                sum += x(row, c);
            }
            DLIB_TEST(sum < 2.0 * (last_column - first_column + 1));
            return sum > (last_column - first_column + 1);
        };

        for ( int ii = 0; ii < num_samples; ++ii ) {
            for ( int jj = 0; jj < input_height; ++jj ) {
                for ( int kk = 0; kk < input_width; ++kk ) {
                    // Generate numbers between 0 and 2.
                    double value = static_cast<double>(ii + jj + kk) / 10.0;
                    value -= (static_cast<int>(value) / 2) * 2;
                    DLIB_TEST(value >= 0.0 && value < 2.0);
                    xtmp(jj, kk) = value;
                }
            }
            x[ii] = xtmp;

            for ( int jj = 0; jj < output_height; ++jj ) {
                for ( int kk = 0; kk < output_width; ++kk ) {
                    const bool truth = ground_truth(x[ii], jj, kk);
                    ++truth_histogram[truth];
                    if (ignore(generator)) {
                        ytmp(jj, kk) = 0.f;
                    }
                    else if (noise_occurrence(generator)) {
                        ytmp(jj, kk) = noisy_label(generator) ? 1.f : -1.f;
                    }
                    else {
                        ytmp(jj, kk) = truth ? 1.f : -1.f;
                    }
                }
            }

            y[ii] = ytmp;
        }

        const int num_total_elements = num_samples * output_height * output_width;

        { // Require a reasonably balanced truth histogram in order to make sure that a trivial classifier is not enough
            const int required_min_histogram_value = static_cast<int>(::std::ceil(num_total_elements / 2.0 * 0.375));
            for (auto histogram_value : truth_histogram) {
                DLIB_TEST_MSG(histogram_value >= required_min_histogram_value,
                              "Histogram value = " << histogram_value << ", required = " << required_min_histogram_value);
            }
        }

        using net_type = loss_binary_log_per_pixel<con<1,1,input_width,1,1,input<matrix<double>>>>;
        net_type net;
        sgd defsolver(0,0.9);
        dnn_trainer<net_type> trainer(net, defsolver);
        trainer.set_learning_rate(0.1);
        trainer.set_min_learning_rate(0.01);
        trainer.set_mini_batch_size(50);
        trainer.set_max_num_epochs(170);
        trainer.train(x, y);

        const ::std::vector<matrix<float>> predictions = net(x);

        int num_correct = 0;

        for ( int ii = 0; ii < num_samples; ++ii ) {
            const matrix<float>& prediction = predictions[ii];
            DLIB_TEST(prediction.nr() == output_height);
            DLIB_TEST(prediction.nc() == output_width);
            for ( int jj = 0; jj < output_height; ++jj )
                for ( int kk = 0; kk < output_width; ++kk )
                    if ( (prediction(jj, kk) > 0.f) == ground_truth(x[ii], jj, kk) )
                        ++num_correct;
        }

        // First some sanity checks.
        const int num_correct_max = num_total_elements;
        DLIB_TEST(num_correct_max == ::std::accumulate(truth_histogram.begin(), truth_histogram.end(), 0));
        DLIB_TEST_MSG(num_correct <= num_correct_max,
                      "Number of correctly classified elements = " << num_correct << ", max = " << num_correct_max);

        // This is the real test, verifying that we have actually learned something.
        const int num_correct_required = static_cast<int>(::std::ceil(0.9 * num_correct_max));
        DLIB_TEST_MSG(num_correct >= num_correct_required,
                      "Number of correctly classified elements = " << num_correct << ", required = " << num_correct_required);

#if DLIB_USE_CUDA
        cuda::compute_loss_binary_log_per_pixel cuda_compute;
        cpu::compute_loss_binary_log_per_pixel cpu_compute;
        double cuda_loss, cpu_loss;
        const tensor& output_tensor = net.subnet().get_output();
        resizable_tensor cuda_grad(output_tensor), cpu_grad(output_tensor);
        cuda_compute(y.begin(), output_tensor, cuda_grad, cuda_loss);
        cpu_compute(y.begin(), output_tensor, cpu_grad, cpu_loss);
        DLIB_TEST(cuda_grad.size() == cpu_grad.size());
        for (size_t i = 0; i < cuda_grad.size(); ++i)
        {
            DLIB_TEST(::std::abs(*(cuda_grad.begin() + i) - *(cpu_grad.begin() + i)) < 1e-8);
        }
        const auto err = abs(cuda_loss - cpu_loss) / cpu_loss;
        DLIB_TEST_MSG(err < 1e-6, "binary log per pixel cuda and cpu losses differ");
#endif
    }

// ----------------------------------------------------------------------------------------

    void test_loss_multiclass_per_pixel_learned_params_on_trivial_single_pixel_task()
    {
        print_spinner();

        constexpr uint16_t num_classes = 7;
        constexpr uint16_t true_label = num_classes / 2;

        ::std::vector<matrix<float>> x({ matrix<float,1,1>({ 1 }) });
        ::std::vector<matrix<uint16_t>> y({ matrix<uint16_t,1,1>({ true_label }) });

        using net_type = loss_multiclass_log_per_pixel<con<num_classes,1,1,1,1,input<matrix<float>>>>;
        net_type net;

        dnn_trainer<net_type> trainer(net, sgd(0,0));
        trainer.set_learning_rate(1e7);
        trainer.set_max_num_epochs(1);
        trainer.train(x, y);

        const tensor& learned_params = layer<1>(net).layer_details().get_layer_params();
        const float* learned_params_data = learned_params.host();

        for (int is_bias = 0; is_bias <= 1; ++is_bias) {
            for (uint16_t k = 0; k < num_classes; ++k) {
                size_t index = k + is_bias * num_classes;
                DLIB_TEST(index < learned_params.size());
                if (k == true_label) {
                    DLIB_TEST(learned_params_data[index] > 1e5);
                }
                else {
                    DLIB_TEST(learned_params_data[index] < -1e5);
                }
            }
        }
    }

// ----------------------------------------------------------------------------------------

    void test_loss_multiclass_per_pixel_activations_on_trivial_single_pixel_task()
    {
        print_spinner();

        constexpr int input_height = 35;
        constexpr int input_width = 27;
        constexpr int output_height = input_height;
        constexpr int output_width = input_width;
        constexpr int num_samples = 7;
        constexpr int num_classes = 5;

        ::std::vector<matrix<float>> x(num_samples);
        ::std::vector<matrix<uint16_t>> y(num_samples);

        matrix<float> xtmp(input_height, input_width);
        matrix<uint16_t> ytmp(output_height, output_width);

        ::std::default_random_engine generator(16);
        ::std::bernoulli_distribution coinflip(0.5);

        using filter_type = con<num_classes,1,1,1,1,input<matrix<float>>>;

        // Define a "truth" filter
        filter_type truth_filter;
        truth_filter(xtmp); // Set up the convolutional layer

        // Generate training data
        for (int ii = 0; ii < num_samples; ++ii) {
            // Generate random inputs x
            for (int jj = 0; jj < input_height; ++jj)
                for (int kk = 0; kk < input_width; ++kk)
                    xtmp(jj, kk) = coinflip(generator) ? 1.f : -1.f;
            x[ii] = xtmp;

            // Generate target output y by applying the truth filter on x
            const tensor& output = truth_filter(xtmp);
            const float* const out_data = output.host();

            const auto out_element = [&](int row, int column, int k) {
                return out_data[(k * output.nr() + row) * output.nc() + column];
            };

            for (int jj = 0; jj < output_height; ++jj) {
                for (int kk = 0; kk < output_width; ++kk) {
                    uint16_t label = 0;
                    float max_value = out_element(jj, kk, 0);
                    for (long k = 1; k < num_classes; ++k) {
                        const float value = out_element(jj, kk, k);
                        if (value > max_value) {
                            label = static_cast<uint16_t>(k);
                            max_value = value;
                        }
                    }
                    ytmp(jj, kk) = label;
                }
            }
            y[ii] = ytmp;
        }

        using net_type = loss_multiclass_log_per_pixel<filter_type>;
        net_type net;

        dnn_trainer<net_type> trainer(net, sgd(0,0));
        trainer.set_learning_rate(1e6);
        trainer.set_max_num_epochs(1);
        trainer.train(x, y);

        // Feed forward the training samples.
        resizable_tensor temp_tensor;
        net.to_tensor(&x[0], &x[0] + num_samples, temp_tensor);
        net.forward(temp_tensor);
        const dimpl::subnet_wrapper<filter_type> wsub(net.subnet());
        const tensor& output_tensor = wsub.get_output();
        const float* const out_data = output_tensor.host();

        // Let's have a look at the activations before softmax. They should be pretty high
        // (in terms of absolute value), because the learning task is trivial.
        for (int ii = 0; ii < num_samples; ++ii) {
            for (int jj = 0; jj < output_height; ++jj) {
                for (int kk = 0; kk < output_width; ++kk) {
                    const uint16_t true_label = y[ii](jj, kk);

                    for (long k = 0; k < num_classes; ++k) {
                        const size_t index = ((ii * output_tensor.k() + k) * output_tensor.nr() + jj) * output_tensor.nc() + kk;
                        DLIB_TEST(index < output_tensor.size());

                        if (k == true_label) {
                            DLIB_TEST(out_data[index] > 1e4);
                        }
                        else {
                            DLIB_TEST(out_data[index] < -1e4);
                        }
                    }
                }
            }
        }
    }

// ----------------------------------------------------------------------------------------

    void test_loss_multiclass_per_pixel_outputs_on_trivial_task()
    {
        print_spinner();

        constexpr int input_height = 7;
        constexpr int input_width = 5;
        constexpr int output_height = input_height;
        constexpr int output_width = input_width;
        constexpr int num_samples = 7;
        constexpr int num_classes = 5;
        constexpr int filter_height = 3;
        constexpr int filter_width = 3;

        ::std::vector<matrix<float>> x(num_samples);
        ::std::vector<matrix<uint16_t>> y(num_samples);

        matrix<float> xtmp(input_height, input_width);
        matrix<uint16_t> ytmp(output_height, output_width);

        ::std::default_random_engine generator(16);
        ::std::bernoulli_distribution coinflip(0.5);

        using filter_type = con<num_classes, filter_height, filter_width, 1, 1, input<matrix<float>>>;

        // Define a "truth" filter
        filter_type truth_filter;
        truth_filter(xtmp); // Set up the convolutional layer

        // Generate training data
        for (int ii = 0; ii < num_samples; ++ii) {
            // Generate random inputs x
            for (int jj = 0; jj < input_height; ++jj)
                for (int kk = 0; kk < input_width; ++kk)
                    xtmp(jj, kk) = coinflip(generator) ? 1.f : -1.f;
            x[ii] = xtmp;

            // Generate target output y by applying the truth filter on x
            const tensor& output = truth_filter(xtmp);
            const float* const out_data = output.host();

            const auto out_element = [&](int row, int column, int k) {
                return out_data[(k * output.nr() + row) * output.nc() + column];
            };

            for (int jj = 0; jj < output_height; ++jj) {
                for (int kk = 0; kk < output_width; ++kk) {
                    uint16_t label = 0;
                    float max_value = out_element(jj, kk, 0);
                    for (long k = 1; k < num_classes; ++k) {
                        const float value = out_element(jj, kk, k);
                        if (value > max_value) {
                            label = static_cast<uint16_t>(k);
                            max_value = value;
                        }
                    }
                    ytmp(jj, kk) = label;
                }
            }
            y[ii] = ytmp;
        }

        using net_type = loss_multiclass_log_per_pixel<filter_type>;
        net_type net;

        dnn_trainer<net_type> trainer(net, sgd(0, 0.9));
        trainer.set_learning_rate(1);
        trainer.set_max_num_epochs(2000);
        trainer.train(x, y);

        // The learning task is separable, so the net should have no problem
        // getting all the outputs right.
        DLIB_TEST(net(x) == y);
    }

// ----------------------------------------------------------------------------------------

    void test_loss_multiclass_per_pixel_with_noise_and_pixels_to_ignore()
    {
        // "Semantic segmentation" - see https://github.com/davisking/dlib/issues/288
        // Test learning when some pixels are to be ignored, etc.

        print_spinner();

        constexpr int input_height = 5;
        constexpr int input_width = 7;
        constexpr int output_height = input_height;
        constexpr int output_width = input_width;
        const int num_samples = 1000;
        const int num_classes = 6;
        const double ignore_probability = 0.5;
        const double noise_probability = 0.05;

        ::std::default_random_engine generator(16);
        ::std::bernoulli_distribution ignore(ignore_probability);
        ::std::bernoulli_distribution noise_occurrence(noise_probability);
        ::std::uniform_int_distribution<uint16_t> noisy_label(0, num_classes - 1);

        ::std::vector<matrix<double>> x(num_samples);
        ::std::vector<matrix<uint16_t>> y(num_samples);

        ::std::vector<int> truth_histogram(num_classes);

        matrix<double> xtmp(input_height, input_width);
        matrix<uint16_t> ytmp(output_height, output_width);

        // The function to be learned.
        const auto ground_truth = [num_classes](const matrix<double>& x, int row, int column) {
            double sum = 0.0;
            const int first_column = std::max(0, column - 1);
            const int last_column = std::min(static_cast<int>(x.nc() - 1), column + 1);
            for (int c = first_column; c <= last_column; ++c) {
                sum += x(row, c);
            }
            DLIB_TEST(sum < num_classes);
            return static_cast<uint16_t>(sum);
        };

        for ( int ii = 0; ii < num_samples; ++ii ) {
            for ( int jj = 0; jj < input_height; ++jj ) {
                for ( int kk = 0; kk < input_width; ++kk ) {
                    // Generate numbers between 0 and 2.
                    double value = static_cast<double>(ii + jj + kk) / 10.0;
                    value -= (static_cast<int>(value) / 2) * 2;
                    DLIB_TEST(value >= 0.0 && value < 2.0);
                    xtmp(jj, kk) = value;
                }
            }
            x[ii] = xtmp;

            for ( int jj = 0; jj < output_height; ++jj ) {
                for ( int kk = 0; kk < output_width; ++kk ) {
                    uint16_t truth = ground_truth(x[ii], jj, kk);
                    DLIB_TEST(truth < num_classes);
                    ++truth_histogram[truth];
                    if (ignore(generator)) {
                        ytmp(jj, kk) = loss_multiclass_log_per_pixel_::label_to_ignore;
                    }
                    else if (noise_occurrence(generator)) {
                        ytmp(jj, kk) = noisy_label(generator);
                    }
                    else {
                        ytmp(jj, kk) = truth;
                    }
                }
            }

            y[ii] = ytmp;
        }

        const int num_total_elements = num_samples * output_height * output_width;

        { // Require a reasonably balanced truth histogram in order to make sure that a trivial classifier is not enough
            const int required_min_histogram_value = static_cast<int>(::std::ceil(num_total_elements / num_classes * 0.375));
            for (auto histogram_value : truth_histogram) {
                DLIB_TEST_MSG(histogram_value >= required_min_histogram_value,
                              "Histogram value = " << histogram_value << ", required = " << required_min_histogram_value);
            }
        }

        using net_type = loss_multiclass_log_per_pixel<bn_con<con<num_classes,1,input_width,1,1,input<matrix<double>>>>>;
        net_type net;
        sgd defsolver(0,0.9);
        dnn_trainer<net_type> trainer(net, defsolver);
        trainer.set_learning_rate(0.1);
        trainer.set_min_learning_rate(0.01);
        trainer.set_mini_batch_size(50);
        trainer.set_max_num_epochs(170);
        trainer.train(x, y);

        const ::std::vector<matrix<uint16_t>> predictions = net(x);

        int num_correct = 0;

        for ( int ii = 0; ii < num_samples; ++ii ) {
            const matrix<uint16_t>& prediction = predictions[ii];
            DLIB_TEST(prediction.nr() == output_height);
            DLIB_TEST(prediction.nc() == output_width);
            for ( int jj = 0; jj < output_height; ++jj )
                for ( int kk = 0; kk < output_width; ++kk )
                    if ( prediction(jj, kk) == ground_truth(x[ii], jj, kk) )
                        ++num_correct;
        }

        // First some sanity checks.
        const int num_correct_max = num_total_elements;
        DLIB_TEST(num_correct_max == ::std::accumulate(truth_histogram.begin(), truth_histogram.end(), 0));
        DLIB_TEST_MSG(num_correct <= num_correct_max,
                      "Number of correctly classified elements = " << num_correct << ", max = " << num_correct_max);

        // This is the real test, verifying that we have actually learned something.
        const int num_correct_required = static_cast<int>(::std::ceil(0.9 * num_correct_max));
        DLIB_TEST_MSG(num_correct >= num_correct_required,
                      "Number of correctly classified elements = " << num_correct << ", required = " << num_correct_required);

#if DLIB_USE_CUDA
        cuda::compute_loss_multiclass_log_per_pixel cuda_compute;
        cpu::compute_loss_multiclass_log_per_pixel cpu_compute;
        double cuda_loss, cpu_loss;
        const tensor& output_tensor = net.subnet().get_output();
        resizable_tensor cuda_grad(output_tensor), cpu_grad(output_tensor);
        cuda_compute(y.begin(), output_tensor, cuda_grad, cuda_loss);
        cpu_compute(y.begin(), output_tensor, cpu_grad, cpu_loss);
        DLIB_TEST(cuda_grad.size() == cpu_grad.size());
        for (size_t i = 0; i < cuda_grad.size(); ++i)
        {
            DLIB_TEST(::std::abs(*(cuda_grad.begin() + i) - *(cpu_grad.begin() + i)) < 1e-8);
        }
        const auto err = abs(cuda_loss - cpu_loss) / cpu_loss;
        DLIB_TEST_MSG(err < 1e-6, "multiclass log per pixel cuda and cpu losses differ");
#endif
    }

// ----------------------------------------------------------------------------------------

    void test_loss_multiclass_per_pixel_weighted()
    {
        // Train with pixel-specific weights

        print_spinner();

        constexpr int input_height = 5;
        constexpr int input_width = 7;
        constexpr int output_height = input_height;
        constexpr int output_width = input_width;
        const int num_samples = 1000;
        const int num_classes = 6;

        ::std::default_random_engine generator(16);
        ::std::uniform_real_distribution<double> u01(0.0, 1.0);
        ::std::uniform_int_distribution<uint16_t> noisy_label(0, num_classes - 1);

        ::std::vector<matrix<double>> x(num_samples);
        ::std::vector<matrix<uint16_t>> y(num_samples);

        matrix<double> xtmp(input_height, input_width);
        matrix<uint16_t> ytmp(output_height, output_width);

        // Generate input data
        for (int ii = 0; ii < num_samples; ++ii) {
            for (int jj = 0; jj < input_height; ++jj) {
                for (int kk = 0; kk < input_width; ++kk) {
                    xtmp(jj, kk) = u01(generator);
                    ytmp(jj, kk) = noisy_label(generator);
                }
            }
            x[ii] = xtmp;
            y[ii] = ytmp;
        }

        using net_type = loss_multiclass_log_per_pixel_weighted<con<num_classes,1,1,1,1,input<matrix<double>>>>;
        using weighted_label = loss_multiclass_log_per_pixel_weighted_::weighted_label;

        ::std::vector<matrix<weighted_label>> y_weighted(num_samples);

        for (int weighted_class = 0; weighted_class < num_classes; ++weighted_class) {

            print_spinner();

            // Assign weights
            for (int ii = 0; ii < num_samples; ++ii) {
                if (weighted_class == 0) {
                    y_weighted[ii].set_size(input_height, input_width);
                }
                for (int jj = 0; jj < input_height; ++jj) {
                    for (int kk = 0; kk < input_width; ++kk) {
                        const uint16_t label = y[ii](jj, kk);
                        const float weight
                            = label == weighted_class
                            ? 1.1f
                            : 0.9f;
                        y_weighted[ii](jj, kk) = weighted_label(label, weight);
                    }
                }
            }

            net_type net;
            sgd defsolver(0,0.9);
            dnn_trainer<net_type> trainer(net, defsolver);
            trainer.set_learning_rate(0.1);
            trainer.set_min_learning_rate(0.01);
            trainer.set_mini_batch_size(10);
            trainer.set_max_num_epochs(10);
            trainer.train(x, y_weighted);

            const ::std::vector<matrix<uint16_t>> predictions = net(x);

            int num_weighted_class = 0;
            int num_not_weighted_class = 0;

            for ( int ii = 0; ii < num_samples; ++ii ) {
                const matrix<uint16_t>& prediction = predictions[ii];
                DLIB_TEST(prediction.nr() == output_height);
                DLIB_TEST(prediction.nc() == output_width);
                for ( int jj = 0; jj < output_height; ++jj )
                    for ( int kk = 0; kk < output_width; ++kk )
                        if ( prediction(jj, kk) == weighted_class )
                            ++num_weighted_class;
                        else 
                            ++num_not_weighted_class;
            }

            DLIB_TEST_MSG(num_weighted_class > num_not_weighted_class,
                          "The weighted class (" << weighted_class << ") does not dominate: "
                          << num_weighted_class << " <= " << num_not_weighted_class);

#if DLIB_USE_CUDA
            cuda::compute_loss_multiclass_log_per_pixel_weighted cuda_compute;
            cpu::compute_loss_multiclass_log_per_pixel_weighted cpu_compute;
            double cuda_loss, cpu_loss;
            const tensor& output_tensor = net.subnet().get_output();
            resizable_tensor cuda_grad(output_tensor), cpu_grad(output_tensor);
            cuda_compute(y_weighted.begin(), output_tensor, cuda_grad, cuda_loss);
            cpu_compute(y_weighted.begin(), output_tensor, cpu_grad, cpu_loss);
            DLIB_TEST(cuda_grad.size() == cpu_grad.size());
            for (size_t i = 0; i < cuda_grad.size(); ++i)
            {
                DLIB_TEST(::std::abs(*(cuda_grad.begin() + i) - *(cpu_grad.begin() + i)) < 1e-8);
            }
            const auto err = abs(cuda_loss - cpu_loss) / cpu_loss;
            DLIB_TEST_MSG(err < 1e-5, "multi class log per pixel weighted cuda and cpu losses differ: " << err);
#endif
        }
    }

// ----------------------------------------------------------------------------------------

    void test_loss_multiclass_log_weighted()
    {

        print_spinner();

        constexpr int input_height = 5;
        constexpr int input_width = 7;
        const size_t num_samples = 1000;
        const size_t num_classes = 4;

        ::std::vector<matrix<double>> x(num_samples);
        ::std::vector<unsigned long> y(num_samples);

        matrix<double> xtmp(input_height, input_width);

        dlib::rand rnd;
        // Generate input data
        for (size_t ii = 0; ii < num_samples; ++ii)
        {
            for (int jj = 0; jj < input_height; ++jj)
            {
                for (int kk = 0; kk < input_width; ++kk)
                {
                    xtmp(jj, kk) = rnd.get_random_float();
                }
            }
            x[ii] = xtmp;
            y[ii] = rnd.get_integer_in_range(0, num_classes);
        }

        using net_type = loss_multiclass_log_weighted<fc<num_classes, input<matrix<double>>>>;

        ::std::vector<weighted_label<unsigned long>> y_weighted(num_samples);

        for (size_t weighted_class = 0; weighted_class < num_classes; ++weighted_class)
        {

            print_spinner();

            // Assign weights
            for (size_t ii = 0; ii < num_samples; ++ii)
            {
                const unsigned long label = y[ii];
                const float weight
                    = label == weighted_class
                    ? 1.4f
                    : 0.6f;
                y_weighted[ii] = weighted_label<unsigned long>(label, weight);
            }

            net_type net;
            sgd defsolver(0, 0.9);
            dnn_trainer<net_type> trainer(net, defsolver);
            trainer.set_learning_rate(0.1);
            trainer.set_min_learning_rate(0.01);
            trainer.set_mini_batch_size(10);
            trainer.set_max_num_epochs(10);
            trainer.train(x, y_weighted);

            const ::std::vector<unsigned long> predictions = net(x);

            int num_weighted_class = 0;
            int num_not_weighted_class = 0;

            for (size_t ii = 0; ii < num_samples; ++ii)
            {
                if (predictions[ii] == weighted_class)
                    ++num_weighted_class;
                else
                    ++num_not_weighted_class;
            }

            DLIB_TEST_MSG(num_weighted_class > num_not_weighted_class,
                          "The weighted class (" << weighted_class << ") does not dominate: "
                          << num_weighted_class << " <= " << num_not_weighted_class);
        }
    }

// ----------------------------------------------------------------------------------------

    void test_loss_multibinary_log()
    {
        print_spinner();
        dlib::rand rnd;

        const long dims = 3;
        const std::vector<float> empty_label(2, -1.f);
        std::vector<matrix<float, 0, 1>> samples;
        std::vector<std::vector<float>> labels(128, empty_label);

        for (size_t i = 0; i < labels.size(); ++i)
        {
            const double class_boundary_1 = 3.0;
            const double class_boundary_2 = 6.0;

            const double desired_margin = 0.1;

            const auto get_random_matrix = [&rnd, dims]()
            {
                return matrix<float, 0, 1>(matrix_cast<float>(randm(dims, 1)) * rnd.get_double_in_range(1, 9));
            };

            const auto get_distance_from_nearest_class_boundary = [class_boundary_1, class_boundary_2](double norm)
            {
                return std::min(
                    std::abs(norm - class_boundary_1),
                    std::abs(norm - class_boundary_2)
                );
            };

            auto x = get_random_matrix();
            auto norm = sqrt(sum(squared(x)));
            auto distance_from_nearest_class_boundary = get_distance_from_nearest_class_boundary(norm);

            // Try again if the newly generated sample is very close to either of the class boundaries
            int retry_counter = 0;
            const int max_retry_counter = 10;
            while (distance_from_nearest_class_boundary < desired_margin && ++retry_counter <= max_retry_counter)
            {
                const auto new_x = get_random_matrix();
                const auto new_norm = sqrt(sum(squared(new_x)));
                const auto new_distance_from_nearest_class_boundary = get_distance_from_nearest_class_boundary(new_norm);

                if (new_distance_from_nearest_class_boundary > distance_from_nearest_class_boundary)
                {
                    x = new_x;
                    norm = new_norm;
                    distance_from_nearest_class_boundary = new_distance_from_nearest_class_boundary;
                }
            }

            if (norm < class_boundary_1)
            {
                labels[i][0] = 1.f;
            }
            else if (class_boundary_1 <= norm && norm < class_boundary_2)
            {
                labels[i][0] = 1.f;
                labels[i][1] = 1.f;
            }
            else
            {
                labels[i][1] = 1.f;
            }
            samples.push_back(std::move(x));
        }

        using net_type = loss_multibinary_log<fc<2, relu<bn_fc<fc<10, input<matrix<float, 0, 1>>>>>>>;
        net_type net;

        auto compute_error = [&net, &samples, &labels, dims]()
        {
            const auto preds = net(samples);
            double num_wrong = 0;
            for (size_t i = 0; i < labels.size(); ++i)
            {
                for (size_t j = 0; j < labels[i].size(); ++j)
                {
                    if ((labels[i][j] == 1 && preds[i][j] < 0) ||
                        (labels[i][j] == 0 && preds[i][j] > 0))
                    {
                        ++num_wrong;
                    }
                }
            }
            return num_wrong / labels.size() / dims;
        };

        dnn_trainer<net_type> trainer(net);
        const auto error_before = compute_error();
        trainer.set_learning_rate(0.1);
        trainer.set_iterations_without_progress_threshold(10);
        trainer.set_mini_batch_size(128);
        trainer.set_min_learning_rate(1e-3);
        trainer.train(samples, labels);
        const auto error_after = compute_error();

        DLIB_TEST_MSG(error_after < error_before && error_after == 0, "multibinary_log error increased after training");
    }

// ----------------------------------------------------------------------------------------

    void test_loss_cross_entropy_per_token_cpu_vs_cuda()
    {
#ifdef DLIB_USE_CUDA
        constexpr long vocab_size = 16;
        constexpr long seq_len = 8;
        constexpr long batch_size = 4;
        constexpr long IGNORE_INDEX = 0;
        constexpr long PAD_INDEX = 0;
        constexpr double label_smoothing = 0.1;
        constexpr double z_loss_weight = 1e-4;

        dlib::rand rnd(789);

        /* One target per position, which is what this loss supervises: truth[i](t) is the
           target of position t of sample i. Both backends are given the same tensors rather
           than two draws from a re-seeded generator, so the comparison cannot be defeated by
           a difference in the order the values were produced. */
        resizable_tensor input_tensor;
        input_tensor.set_size(batch_size, 1, seq_len, 1);
        float* in_data = input_tensor.host();
        for (long i = 0; i < batch_size * seq_len; ++i)
            in_data[i] = static_cast<float>(rnd.get_integer_in_range(1, vocab_size));

        resizable_tensor output_tensor;
        output_tensor.set_size(batch_size, 1, seq_len, vocab_size);
        float* out_data = output_tensor.host();
        for (size_t i = 0; i < output_tensor.size(); ++i)
            out_data[i] = rnd.get_random_gaussian() * 0.5f;

        std::vector<matrix<unsigned long, 0, 1>> truth(batch_size);
        for (long i = 0; i < batch_size; ++i)
        {
            truth[i].set_size(seq_len);
            for (long t = 0; t < seq_len; ++t)
            {
                // A few positions carry the ignore index, so the masked path is exercised.
                truth[i](t) = (t % 4 == 3) ? static_cast<unsigned long>(IGNORE_INDEX)
                                           : static_cast<unsigned long>(rnd.get_integer_in_range(1, vocab_size));
            }
        }

        resizable_tensor cpu_grad, cuda_grad;
        cpu_grad.copy_size(output_tensor);
        cuda_grad.copy_size(output_tensor);
        cpu_grad = 0;
        cuda_grad = 0;

        double cpu_loss = 0, cuda_loss = 0;

        cpu::compute_loss_cross_entropy_per_token cpu_compute;
        cpu_compute(truth.begin(), input_tensor, output_tensor, cpu_grad, cpu_loss,
            IGNORE_INDEX, label_smoothing, PAD_INDEX, z_loss_weight);

        cuda::compute_loss_cross_entropy_per_token cuda_compute;
        cuda_compute(truth.begin(), input_tensor, output_tensor, cuda_grad, cuda_loss,
            IGNORE_INDEX, label_smoothing, PAD_INDEX, z_loss_weight);

        const double loss_diff = std::abs(cuda_loss - cpu_loss);
        const double loss_rel_err = (cpu_loss != 0) ? loss_diff / std::abs(cpu_loss) : loss_diff;
        DLIB_TEST_MSG(loss_rel_err < 1e-5,
            "CPU vs CUDA loss mismatch: cpu=" << cpu_loss << ", cuda=" << cuda_loss
            << ", rel_err=" << loss_rel_err);

        /* The gradient matters as much as the loss and the previous version of this test
           did not look at it: a backend can agree on a scalar and still send the network
           the wrong way. */
        const float* gc = cpu_grad.host();
        const float* gg = cuda_grad.host();
        float max_abs_diff = 0;
        for (size_t i = 0; i < cpu_grad.size(); ++i)
            max_abs_diff = std::max(max_abs_diff, std::abs(gc[i] - gg[i]));
        DLIB_TEST_MSG(max_abs_diff < 1e-5,
            "CPU vs CUDA gradient mismatch: largest absolute difference " << max_abs_diff);
#endif
    }

// ----------------------------------------------------------------------------------------

    void test_tensor_resize_bilinear(long samps, long k, long nr, long nc,  long onr, long onc)
    {
        resizable_tensor img(samps,k,nr,nc);
        resizable_tensor out(samps,k,onr,onc);
        resizable_tensor out2(samps,k,onr,onc);

        dlib::rand rnd;
        for (int iter = 0; iter < 10; ++iter)
        {
            print_spinner();

            const size_t idx = rnd.get_random_64bit_number()%img.size();

            img = 1;
            img.host()[idx] = 2;
            cpu::resize_bilinear(out, img);
#ifdef DLIB_USE_CUDA
            cuda::resize_bilinear(out2, img);
            DLIB_TEST(max(abs(mat(out)-mat(out2))) < 1e-5);
#endif

            resizable_tensor gradient_input;
            gradient_input.copy_size(out);
            tt::tensor_rand rnd;
            rnd.fill_uniform(gradient_input);

            const float h = 1e-2;

            img.host()[idx] = 2;
            cpu::resize_bilinear(out, img);
            float f1 = dot(out, gradient_input); 

            img.host()[idx] = 2+h;
            cpu::resize_bilinear(out, img);
            float f2 = dot(out, gradient_input); 

            const float numerical_grad = (f2-f1)/h;
            dlog << LINFO << "numerical grad: " << numerical_grad;


            resizable_tensor grad, grad2;
            grad.copy_size(img);
            grad = 0.1;
            grad2.copy_size(img);
            grad2 = 0.1;

            cpu::resize_bilinear_gradient(grad2, gradient_input);
            dlog << LINFO << "analytic grad: "<< grad2.host()[idx]-0.1;
            DLIB_TEST_MSG(std::abs(numerical_grad - grad2.host()[idx]+0.1) < 1e-2, std::abs(numerical_grad - grad2.host()[idx]+0.1) << "  numerical_grad: " << numerical_grad);

#ifdef DLIB_USE_CUDA
            cuda::resize_bilinear_gradient(grad, gradient_input);
            dlog << LINFO << "analytic grad: "<< grad.host()[idx]-0.1;
            DLIB_TEST_MSG(std::abs(numerical_grad - grad.host()[idx]+0.1) < 1e-2, std::abs(numerical_grad - grad.host()[idx]+0.1) << "  numerical_grad: " << numerical_grad);
            DLIB_TEST(max(abs(mat(grad)-mat(grad2))) < 1e-5);
#endif

        }


        // now test with strided/sub-window calls
        alias_tensor aimg(samps, k, nr-2,nc-2);
        alias_tensor aout(samps, k, onr-2,onc-2);
        for (int iter = 0; iter < 10; ++iter)
        {
            print_spinner();

            const size_t idx = rnd.get_random_64bit_number()%img.size();

            img = 1;
            img.host()[idx] = 2;
            out = 9;
            out2 = 9;
            auto wout = aout(out, out.nc()*1+1);
            auto wimg = aimg(img, img.nc()*1+1);
            cpu::resize_bilinear(wout,out.nc(),out.nr()*out.nc(),  wimg,img.nc(),img.nr()*img.nc());
#ifdef DLIB_USE_CUDA
            auto wout2 = aout(out2, out2.nc()*1+1);
            cuda::resize_bilinear(wout2,out2.nc(),out2.nr()*out2.nc(),  wimg,img.nc(),img.nr()*img.nc());
            DLIB_TEST(max(abs(mat(out)-mat(out2))) < 1e-5);
#endif


            resizable_tensor gradient_input;
            gradient_input.copy_size(out);
            tt::tensor_rand rnd;
            rnd.fill_uniform(gradient_input);

            const float h = 1e-2;

            img.host()[idx] = 2;
            out = 0;
            wout = aout(out, out.nc()*1+1);
            wimg = aimg(img, img.nc()*1+1);
            cpu::resize_bilinear(wout,out.nc(),out.nr()*out.nc(),  wimg,img.nc(),img.nr()*img.nc());
            float f1 = dot(out, gradient_input); 

            img.host()[idx] = 2+h;
            out = 0;
            cpu::resize_bilinear(wout,out.nc(),out.nr()*out.nc(),  wimg,img.nc(),img.nr()*img.nc());
            float f2 = dot(out, gradient_input); 

            const float numerical_grad = (f2-f1)/h;
            dlog << LINFO << "numerical grad: " << numerical_grad;


            resizable_tensor grad, grad2;
            grad.copy_size(img);
            grad = 0.1;
            grad2.copy_size(img);
            grad2 = 0.1;

            auto wgrad2 = aimg(grad2, grad2.nc()*1+1);
            auto wgradient_input = aout(gradient_input, gradient_input.nc()*1+1);
            cpu::resize_bilinear_gradient(wgrad2,grad2.nc(),grad2.nr()*grad2.nc(),  wgradient_input,gradient_input.nc(),gradient_input.nr()*gradient_input.nc());
            dlog << LINFO << "analytic grad: "<< grad2.host()[idx]-0.1;
            DLIB_TEST_MSG(std::abs(numerical_grad - grad2.host()[idx]+0.1) < 1e-2, std::abs(numerical_grad - grad2.host()[idx]+0.1) << "  numerical_grad: " << numerical_grad);

#ifdef DLIB_USE_CUDA
            wgrad2 = aimg(grad, grad.nc()*1+1);
            wgradient_input = aout(gradient_input, gradient_input.nc()*1+1);
            cuda::resize_bilinear_gradient(wgrad2,grad.nc(),grad.nr()*grad.nc(),  wgradient_input,gradient_input.nc(),gradient_input.nr()*gradient_input.nc());
            dlog << LINFO << "analytic grad: "<< grad.host()[idx]-0.1;
            DLIB_TEST_MSG(std::abs(numerical_grad - grad.host()[idx]+0.1) < 1e-2, std::abs(numerical_grad - grad.host()[idx]+0.1) << "  numerical_grad: " << numerical_grad);
            DLIB_TEST_MSG(max(abs(mat(grad)-mat(grad2))) < 1e-5, max(abs(mat(grad)-mat(grad2))));
#endif


        }
    }


    void test_serialization()
    {
        print_spinner();

        using net_type = loss_mean_squared<fc<1, input<matrix<double>>>>;
        net_type net, net2;

        std::ostringstream out;
        serialize(net, out);
        const std::string serialized = out.str();
        std::istringstream in(serialized);
        dlib::deserialize(net2, in);
        
        std::vector<char> buf1;
        dlib::serialize(buf1) << net;
        std::vector<uint8_t> buf2(buf1.begin(), buf1.end());
        dlib::deserialize(buf2) >> net2;
    }

// ----------------------------------------------------------------------------------------

    void test_loss_dot()
    {
        print_spinner();

        std::vector<matrix<float,0,1>> samples;
        std::vector<matrix<float,0,1>> labels;

        const matrix<float> proj = matrix_cast<float>(randm(2,3));
        for (int i = 0; i < 128; ++i)
        {
            // The task is going to be to learn the matrix proj.  So we make our
            // training data thusly:
            matrix<float,0,1> x = matrix_cast<float>(randm(3,1));
            matrix<float,0,1> y = normalize(proj*x);
            samples.push_back(x);
            labels.push_back(y);
        }

        using net_type = loss_dot<
            l2normalize<fc_no_bias<2, 
            input<matrix<float,0,1>> 
            >>>;

        net_type net;
        dnn_trainer<net_type> trainer(net, sgd(1e-4, 0.9));
        trainer.set_learning_rate(0.01);
        trainer.set_min_learning_rate(0.0000001);
        trainer.set_mini_batch_size(128);
        trainer.set_max_num_epochs(50000);
        trainer.train(samples, labels);


        for (size_t i = 0; i < samples.size(); ++i)
        {
            DLIB_TEST(std::abs(1-dot(net(samples[i]),labels[i])) < 0.001);
        }
    }

// ----------------------------------------------------------------------------------------

    void test_loss_multimulticlass_log()
    {
        print_spinner();
        std::map<string,std::vector<string>> all_labels;
        all_labels["c1"] = {"a", "b", "c"};
        all_labels["c2"] = {"d", "e", "f"};

        // make training data
        std::vector<matrix<float>> samples;
        std::vector<std::map<string,string>> labels;
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                matrix<float> samp(2,3);
                samp = 0;
                samp(0,i) = 1;
                samp(1,j) = 1;
                samples.push_back(samp);

                std::map<string,string> l;
                if (i == 0) l["c1"] = "a";
                if (i == 1) l["c1"] = "b";
                if (i == 2) l["c1"] = "c";
                if (j == 0) l["c2"] = "d";
                if (j == 1) l["c2"] = "e";
                if (j == 2) l["c2"] = "f";
                labels.push_back(l);
            }
        }

        using net_type = loss_multimulticlass_log<
            fc<1,        
            input<matrix<float>> 
            >>;

        net_type net(all_labels);
        net.subnet().layer_details().set_num_outputs(net.loss_details().number_of_labels());

        dnn_trainer<net_type> trainer(net, sgd(0.1));
        trainer.set_learning_rate(0.1);
        trainer.set_min_learning_rate(0.00001);
        trainer.set_iterations_without_progress_threshold(500);

        trainer.train(samples, labels);

        auto predicted_labels = net(samples);

        // make sure the network predicts the right labels
        for (size_t i = 0; i < samples.size(); ++i)
        {
            DLIB_TEST(predicted_labels[i]["c1"] == labels[i]["c1"]);
            DLIB_TEST(predicted_labels[i]["c2"] == labels[i]["c2"]);
        }

    }

    void test_layers_scale_and_scale_prev()
    {
        print_spinner();
        using net_type1 = scale1<con<3,1,1,1,1,avg_pool_everything<tag1<input_rgb_image>>>>;
        using net_type2 = scale_prev2<skip1<tag2<con<3,1,1,1,1,avg_pool_everything<tag1<input_rgb_image>>>>>>;

        dlib::tt::tensor_rand rnd;
        dlib::resizable_tensor x(1, 3, 64, 64);
        rnd.fill_gaussian(x);
        net_type1 net1;
        net_type2 net2;
        net1.forward(x);
        net2.forward(x);

        // make sure both convolutional layers have the same weights
        layer<3>(net2).layer_details() = layer<1>(net1).layer_details();
        const auto& params1 = layer<1>(net1).layer_details().get_layer_params();
        const auto& params2 = layer<3>(net2).layer_details().get_layer_params();
        DLIB_CASSERT(params1.size() == params2.size());
        for (size_t i = 0; i < params1.size(); ++i)
        {
            DLIB_CASSERT(*(params1.begin() + i) == *(params2.begin() + i));
        }
        net2.forward(x);

        // make sure both outputs are the same
        const auto& out1 = net1.get_output();
        const auto& out2 = net2.get_output();
        DLIB_TEST(out1.size() == out2.size());
        for (size_t i = 0; i < out1.size(); ++i)
        {
            DLIB_TEST(*(out1.begin() + i) == *(out2.begin() + i));
        }

        // make sure gradients are the same (within some precision)
        const double epsilon = 1e-4;
        dlib::resizable_tensor gradient(out1);
        rnd.fill_gaussian(gradient);

        net1.back_propagate_error(x, gradient);
        const auto& grad1 = layer<1>(net1).get_parameter_gradient();

        net2.back_propagate_error(x, gradient);
        const auto& grad2 = layer<3>(net2).get_parameter_gradient();

        DLIB_TEST(grad1.size() == grad2.size());
        for (size_t i = 0; i < grad1.size(); ++i)
        {
            DLIB_TEST(::std::abs(*(grad1.begin() + i) - *(grad2.begin() + i)) < epsilon);
        }
    }

    void test_resize_to() {
        print_spinner();
        const long nr = 8, nc = 12;
        const long n_samples = 5, k = 1, h = 4;

        using net_type = tag1<reshape_to<k, nr, nc,
            flatten<h, nr, nc / h, reshape_to<h, nr, nc / h,
            input<matrix<float>>>>>>;
        net_type net;

        dlib::rand rnd;
        std::vector<matrix<float>> x(n_samples);
        matrix<float> xtmp(nr, nc);
        for (int ii = 0; ii < n_samples; ++ii) {
            for (int jj = 0; jj < nr; ++jj)
                for (int kk = 0; kk < nc; ++kk)
                    xtmp(jj, kk) = rnd.get_random_gaussian();
            x[ii] = xtmp;
        }

        resizable_tensor input_tensor;
        net.to_tensor(&x[0], &x[0] + n_samples, input_tensor);
        net.forward(input_tensor);

        auto& output_tensor = layer<tag1>(net).get_output();

        DLIB_TEST(output_tensor.num_samples() == input_tensor.num_samples());
        DLIB_TEST(output_tensor.k() == input_tensor.k());
        DLIB_TEST(output_tensor.nr() == input_tensor.nr());
        DLIB_TEST(output_tensor.nc() == input_tensor.nc());
        DLIB_TEST(max(abs(mat(output_tensor) - mat(input_tensor))) < 1e-5);
    }

// ----------------------------------------------------------------------------------------

    template <long num_filters, long ks, int s, typename SUBNET>
    using conp = add_layer<con_<num_filters, ks, ks, s, s, ks/2, ks/2>, SUBNET>;
    template <typename INPUT>
    using stem = add_layer<max_pool_<3, 3, 2, 2, 1, 1>, relu<bn_con<conp<16, 7, 2, INPUT>>>>;
    template <long num_filters, long growth_rate, typename SUBNET>
    using dense_layer = concat2<tag1, tag2,
                        tag2<conp<growth_rate, 3, 1,
                        relu<bn_con<conp<4 * growth_rate, 1, 1,
                        relu<bn_con<tag1<SUBNET>>>>>>>>>;
    template <typename SUBNET> using dense_layer_32 = dense_layer<32, 8, SUBNET>;
    void test_disable_duplicative_biases()
    {
        print_spinner();
        using net_type = fc<10, relu<layer_norm<fc<15, relu<bn_fc<fc<20,
                         relu<layer_norm<conp<32, 3, 1,
                         repeat<2, dense_layer_32,
                         stem<input_rgb_image>>>>>>>>>>>>;
        net_type net;
        DLIB_TEST(layer<0>(net).layer_details().bias_is_disabled() == false);
        DLIB_TEST(layer<3>(net).layer_details().bias_is_disabled() == false);
        DLIB_TEST(layer<6>(net).layer_details().bias_is_disabled() == false);
        DLIB_TEST(layer<9>(net).layer_details().bias_is_disabled() == false);
        DLIB_TEST(layer<12>(net).layer_details().bias_is_disabled() == false);
        DLIB_TEST(layer<15>(net).layer_details().bias_is_disabled() == false);
        DLIB_TEST(layer<21>(net).layer_details().bias_is_disabled() == false);
        DLIB_TEST(layer<24>(net).layer_details().bias_is_disabled() == false);
        DLIB_TEST(layer<31>(net).layer_details().bias_is_disabled() == false);
        disable_duplicative_biases(net);
        DLIB_TEST(layer<0>(net).layer_details().bias_is_disabled() == false);
        DLIB_TEST(layer<3>(net).layer_details().bias_is_disabled() == true);
        DLIB_TEST(layer<6>(net).layer_details().bias_is_disabled() == true);
        DLIB_TEST(layer<9>(net).layer_details().bias_is_disabled() == true);
        DLIB_TEST(layer<12>(net).layer_details().bias_is_disabled() == false);
        DLIB_TEST(layer<15>(net).layer_details().bias_is_disabled() == true);
        DLIB_TEST(layer<21>(net).layer_details().bias_is_disabled() == false);
        DLIB_TEST(layer<24>(net).layer_details().bias_is_disabled() == true);
        DLIB_TEST(layer<31>(net).layer_details().bias_is_disabled() == true);
    }

// ----------------------------------------------------------------------------------------

    void test_set_learning_rate_multipliers()
    {
        print_spinner();
        using net_type = loss_binary_log<fc<2, relu<bn_con<con<16, 5, 5, 2, 2, input<matrix<float>>>>>>>;
        net_type net;
        set_all_learning_rate_multipliers(net, 0.5);
        DLIB_TEST(layer<1>(net).layer_details().get_learning_rate_multiplier() == 0.5);
        DLIB_TEST(layer<3>(net).layer_details().get_learning_rate_multiplier() == 0.5);
        DLIB_TEST(layer<4>(net).layer_details().get_learning_rate_multiplier() == 0.5);
        set_learning_rate_multipliers_range<2, 4>(net, 0.1);
        set_learning_rate_multipliers_range<4, 6>(net, 0.01);
        DLIB_TEST(layer<1>(net).layer_details().get_learning_rate_multiplier() == 0.5);
        DLIB_TEST(layer<3>(net).layer_details().get_learning_rate_multiplier() == 0.1);
        DLIB_TEST(layer<4>(net).layer_details().get_learning_rate_multiplier() == 0.01);
    }

// ----------------------------------------------------------------------------------------

    template <typename SUBNET>
    using conblock = relu<bn_con<add_layer<con_<16, 3, 3, 2, 2, 1, 1>, SUBNET>>>;

    void test_input_ouput_mappers()
    {
        using net_type = loss_binary_log_per_pixel<con<1, 1, 1, 1, 1,repeat<3, conblock, tag1<input_rgb_image>>>>;
        net_type net;
        point p(32, 32);
        DLIB_TEST(input_tensor_to_output_tensor(net, p) == p / 8);
        DLIB_TEST(output_tensor_to_input_tensor(net, p) == p * 8);
    }

// ----------------------------------------------------------------------------------------

    // This test really just checks if the mmod loss goes negative when a whole lot of overlapping
    // truth rectangles are given.  
    void test_loss_mmod()
    {
        print_spinner();

        // Define input image size.
        constexpr int nc = 20;
        constexpr int nr = 20;

        constexpr int margin = 3;

        // Create a checkerboard pattern.
        std::deque<point> labeled_points;
        for (int y = margin; y < nr - margin; ++y)
            for (int x = margin + 1 - y % 2; x < nc - margin; x += 2)
                labeled_points.emplace_back(x, y);

        // Create training data that follows the generated pattern.
        typedef matrix<float> input_image_type;

        const auto generate_input_image = [&labeled_points, nr, nc]()
        {
            input_image_type sample(nr, nc);
            sample = -1.0;

            for (const auto& point : labeled_points)
                sample(point.y(), point.x()) = 1.0;

            return sample;
        };

        const auto generate_labels = [&labeled_points]()
        {
            const auto point_to_rect = [](const point& point) {
                constexpr int rect_size = 5;
                return centered_rect(
                    point.x(), point.y(),
                    rect_size, rect_size
                );
            };

            std::vector<mmod_rect> labels;

            std::transform(
                labeled_points.begin(),
                labeled_points.end(),
                std::back_inserter(labels),
                point_to_rect
            );

            return labels;
        };

        const input_image_type input_image = generate_input_image();
        const std::vector<mmod_rect> labels = generate_labels();

        mmod_options options(use_image_pyramid::no, { labels });
        options.be_quiet = true;

        // Define a simple network.
        using net_type = loss_mmod<con<1,5,5,1,1,con<1,5,5,2,2,input<input_image_type>>>>;
        net_type net(options);
        dnn_trainer<net_type> trainer(net, sgd(0.1));

        // Train the network. The loss is not supposed to go negative.
        for (int i = 0; i < 100; ++i) {
            print_spinner();
            trainer.train_one_step({ input_image }, { labels });
            DLIB_TEST(trainer.get_average_loss() >= 0.0);
        }

        // Inference should return something for the training data.
        const auto dets = net(input_image);
        DLIB_TEST(dets.size() > 0);

        // Indeed many truth objects should be found.
        const auto approximate_desired_det_count = (nr - 2 * margin) * (nc - 2 * margin) / 2.0;
        DLIB_TEST(dets.size() > approximate_desired_det_count * 0.45);
        DLIB_TEST(dets.size() < approximate_desired_det_count * 1.05);
    }

// ----------------------------------------------------------------------------------------

    void test_fuse_layers()
    {
        print_spinner();
        using net_type = fc<10, avg_pool_everything<relu<bn_con<con<16, 3, 3, 1, 1, input_rgb_image>>>>>;
        using net_type_fused = fc<10, avg_pool_everything<relu<affine<con<16, 3, 3, 1, 1, input_rgb_image>>>>>;
        net_type net_bias, net_nobias;
        disable_duplicative_biases(net_nobias);
        resizable_tensor x;
        matrix<rgb_pixel> image(8, 8);
        net_bias.to_tensor(&image, &image+1, x);
        net_nobias.to_tensor(&image, &image+1, x);
        net_bias.forward(x);
        net_nobias.forward(x);
        net_type_fused net_fused_bias(net_bias);
        net_type_fused net_fused_nobias(net_nobias);
        const resizable_tensor out_bias = net_bias.get_output();
        const resizable_tensor out_nobias = net_nobias.get_output();
        fuse_layers(net_fused_bias);
        fuse_layers(net_fused_nobias);
        net_fused_bias.forward(x);
        net_fused_nobias.forward(x);
        const resizable_tensor out_bias_fused = net_fused_bias.get_output();
        const resizable_tensor out_nobias_fused = net_fused_nobias.get_output();

        DLIB_TEST(max(squared(mat(out_bias) - mat(out_bias_fused))) < 1e-10);
        DLIB_TEST(max(squared(mat(out_nobias) - mat(out_nobias_fused))) < 1e-10);
    }

// ----------------------------------------------------------------------------------------

    void test_reorg()
    {
#ifdef DLIB_USE_CUDA
        print_spinner();
        resizable_tensor x(2, 4, 8, 16);
        resizable_tensor out_cpu(2, 16, 4, 8), out_cuda(2, 16, 4, 8);
        resizable_tensor grad_cpu(x), grad_cuda(x);
        tt::tensor_rand rnd;
        rnd.fill_gaussian(x);
        cpu::reorg(false, out_cpu, 2, 2, x);
        cuda::reorg(false, out_cuda, 2, 2, x);
        DLIB_TEST(max(squared(mat(out_cuda) - mat(out_cpu))) == 0);
        cpu::reorg_gradient(false, grad_cpu, 2, 2, out_cpu);
        cuda::reorg_gradient(false, grad_cuda, 2, 2, out_cuda);
        DLIB_TEST(max(squared(mat(out_cuda) - mat(out_cpu))) == 0);
#endif
    }

    void test_input_tensor()
    {
        using namespace dlib::tt;
        print_spinner();
        tt::tensor_rand rnd;
        std::vector<resizable_tensor> tensors(3);

        for (auto& t : tensors) {
            t.set_size(1, 3, 224, 224);
            rnd.fill_gaussian(t);
        }

        resizable_tensor out;
        input_tensor input_layer;

        input_layer.to_tensor(tensors.begin(), tensors.end(), out);

        DLIB_TEST(out.num_samples() == 3);
        DLIB_TEST(out.k() == 3);
        DLIB_TEST(out.nr() == 224);
        DLIB_TEST(out.nc() == 224);
        size_t stride = out.k() * out.nr() * out.nc();
        size_t offset = 0;
        int error = 0;

        for (auto& t : tensors) {
            error = memcmp(out.host() + offset, t.host(), sizeof(float) * t.size());
            DLIB_TEST(error == 0);
            offset += stride;
        }
    }

// ----------------------------------------------------------------------------------------

    void test_gradient_check_near_zero()
    {
        /* test_layer() perturbs each value by a step proportional to it. The inputs it
           draws include values very close to zero, and a step proportional to one of those
           is too small for single precision: the check then fails a correct layer, or
           passes it, depending on the parameters std::rand happened to give it and on how
           the matrix product rounds. A fully connected layer has an exact gradient, so the
           check has to pass it under every random state.

           This runs last because it reseeds std::rand, which every layer's setup() draws
           from. It runs in the CPU build only: the harness is the same in both builds, and
           on a device each of its forward passes also pays two transfers. */
        print_spinner();
        for (unsigned int seed = 0; seed < 100; ++seed)
        {
            srand(seed);
            fc_<5,FC_HAS_BIAS> l;
            auto res = test_layer(l);
            DLIB_TEST_MSG(res, "std::rand seeded with " << seed << "\n" << res);
        }
    }

// ----------------------------------------------------------------------------------------

    void test_adam_atan2()
    {
        /* Two steps of the solver on an fc_ whose biases carry multipliers of their own,
           against the update computed here in double precision, then the properties the
           arctangent buys and the serialized forms. */
        print_spinner();
        using net_type = loss_mean_squared_multioutput<fc<3, input<matrix<float>>>>;
        net_type net;
        dlib::rand rnd(11);
        std::vector<matrix<float>> samples(2, matrix<float>(4, 1));
        for (auto& m : samples)
            for (long r = 0; r < m.nr(); ++r)
                m(r) = static_cast<float>(rnd.get_random_gaussian());
        resizable_tensor x;
        net.to_tensor(samples.begin(), samples.end(), x);
        net.forward(x);

        auto& l = layer<1>(net).layer_details();
        l.set_bias_learning_rate_multiplier(2);
        l.set_bias_weight_decay_multiplier(0);
        const tensor& params = l.get_layer_params();
        resizable_tensor grad;
        grad.copy_size(params);
        for (size_t i = 0; i < grad.size(); ++i)
            grad.host()[i] = static_cast<float>(rnd.get_random_gaussian());

        const std::vector<float> p0(params.host(), params.host() + params.size());
        const std::vector<float> g(grad.host(), grad.host() + grad.size());
        const size_t bias_offset = params.size() - 3;
        const double lr = 0.01, wd = 0.1, b1 = 0.9, b2 = 0.95;

        adam_atan2 solver(wd, b1, b2);
        std::vector<double> m(params.size(), 0), v(params.size(), 0);
        std::vector<float> second_step;
        for (int t = 1; t <= 2; ++t)
        {
            const tensor& s = solver(lr, l, grad);
            const float* ps = s.host();
            double max_err = 0;
            for (size_t i = 0; i < params.size(); ++i)
            {
                const bool bias = i >= bias_offset;
                const double lri = lr * (bias ? 2 : 1);
                const double wdi = wd * (bias ? 0 : 1);
                m[i] = b1 * m[i] + (1 - b1) * g[i];
                v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
                const double expected = -lri * wdi * p0[i] - lri / (1 - std::pow(b1, t)) *
                    std::atan2(m[i], std::sqrt(v[i] / (1 - std::pow(b2, t))));
                max_err = std::max(max_err, std::abs(expected - ps[i]));
            }
            DLIB_TEST_MSG(max_err < 1e-6, "adam_atan2 step " << t << " off by " << max_err);
            if (t == 2)
                second_step.assign(ps, ps + s.size());
        }

        // No step exceeds pi/2 times the step size, and the gradient's scale is irrelevant.
        {
            adam_atan2 plain(0, b1, b2), scaled(0, b1, b2);
            resizable_tensor big;
            big.copy_size(grad);
            for (size_t i = 0; i < big.size(); ++i)
                big.host()[i] = 1000 * g[i];
            const tensor& s1 = plain(lr, l, grad);
            const std::vector<float> a(s1.host(), s1.host() + s1.size());
            const tensor& s2 = scaled(lr, l, big);
            double max_diff = 0, max_step = 0;
            for (size_t i = 0; i < a.size(); ++i)
            {
                max_diff = std::max(max_diff, (double)std::abs(a[i] - s2.host()[i]));
                max_step = std::max(max_step, (double)std::abs(a[i]));
            }
            DLIB_TEST_MSG(max_diff < 1e-7, "adam_atan2 depends on the scale of the gradient: " << max_diff);
            DLIB_TEST(max_step <= 2 * lr / (1 - b1) * 1.5708);
        }

        // A solver read back takes the step the original takes.
        {
            adam_atan2 original(wd, b1, b2);
            original(lr, l, grad);
            std::vector<char> buf;
            serialize(buf) << original;
            adam_atan2 restored;
            deserialize(buf) >> restored;
            const tensor& s1 = original(lr, l, grad);
            const std::vector<float> a(s1.host(), s1.host() + s1.size());
            const tensor& s2 = restored(lr, l, grad);
            double max_diff = 0;
            for (size_t i = 0; i < a.size(); ++i)
                max_diff = std::max(max_diff, (double)std::abs(a[i] - s2.host()[i]));
            DLIB_TEST_MSG(max_diff == 0, "a deserialized adam_atan2 steps differently: " << max_diff);
            DLIB_TEST(restored.get_weight_decay() == (float)wd);
        }

        /* A vector of subnet_solver objects applying AdamW reads what a vector of adamw
           wrote and writes it back byte for byte, so the solvers serialized inside existing
           models keep loading. One applying Adam-atan2 reads back as itself. */
        {
            std::vector<adamw> written(3, adamw(0.02f, 0.8f, 0.9f));
            std::vector<char> buf;
            serialize(buf) << written;
            std::vector<subnet_solver> read;
            deserialize(buf) >> read;
            std::vector<char> again;
            serialize(again) << read;
            DLIB_TEST(buf == again);
            DLIB_TEST(read[0].get_type() == network_context::optimizer_type::adamw);

            std::vector<subnet_solver> atan2_solvers(2,
                subnet_solver(network_context::optimizer_type::adam_atan2, 0.1f, 0.9f, 0.95f));
            buf.clear();
            serialize(buf) << atan2_solvers;
            std::vector<subnet_solver> back;
            deserialize(buf) >> back;
            DLIB_TEST(back.size() == 2 && back[1].get_type() == network_context::optimizer_type::adam_atan2);
            std::vector<adam_atan2> as_solver;
            deserialize(buf) >> as_solver;
            DLIB_TEST(as_solver.size() == 2 && as_solver[0].get_momentum2() == 0.95f);
        }
    }

// ----------------------------------------------------------------------------------------

    struct token_loss_probe
    {
        // The two things a per-token loss reads from the network, and nothing else.
        resizable_tensor out, grad;
        const tensor& get_output() const { return out; }
        tensor& get_gradient_input() { return grad; }
        unsigned int sample_expansion_factor() const { return 1; }
    };

    /*
        Largest gap between the gradient a loss writes and the central difference of the
        value it returns. accept() can refuse a coordinate whose perturbation changes
        something the loss is not differentiable in, such as which answer is exact.
    */
    template <typename loss_type, typename accept_type>
    double token_loss_gradient_error (
        const loss_type& loss,
        token_loss_probe& probe,
        const resizable_tensor& input,
        const std::vector<matrix<unsigned long, 0, 1>>& truth,
        double eps,
        accept_type accept
    )
    {
        probe.grad.copy_size(probe.out);
        loss.compute_loss_value_and_gradient(input, truth.begin(), probe);
        const resizable_tensor analytic = probe.grad;
        double max_err = 0;
        float* o = probe.out.host();
        for (size_t j = 0; j < probe.out.size(); ++j)
        {
            const float old = o[j];
            o[j] = static_cast<float>(old + eps);
            const double plus = loss.compute_loss_value_and_gradient(input, truth.begin(), probe);
            bool kept = accept();
            o = probe.out.host();
            o[j] = static_cast<float>(old - eps);
            const double minus = loss.compute_loss_value_and_gradient(input, truth.begin(), probe);
            kept = kept && accept();
            o = probe.out.host();
            o[j] = old;
            if (!kept)
                continue;
            const double numeric = (plus - minus) / (2 * eps);
            max_err = std::max(max_err, std::abs(numeric - analytic.host()[j]));
        }
        return max_err;
    }

    void test_loss_stablemax_cross_entropy_per_token()
    {
        print_spinner();
        const long batch = 3, seq_len = 6, vocab = 5;
        const long ignored = 99, pad = 0;
        dlib::rand rnd(5);

        token_loss_probe probe;
        probe.out.set_size(batch, 1, seq_len, vocab);
        for (size_t i = 0; i < probe.out.size(); ++i)
            probe.out.host()[i] = static_cast<float>(2 * rnd.get_random_gaussian());
        resizable_tensor input(batch, 1, seq_len, 1);
        for (size_t i = 0; i < input.size(); ++i)
            input.host()[i] = static_cast<float>(rnd.get_integer_in_range(1, vocab));
        input.host()[2] = pad;
        std::vector<matrix<unsigned long, 0, 1>> truth(batch, matrix<unsigned long, 0, 1>(seq_len));
        for (long i = 0; i < batch; ++i)
            for (long t = 0; t < seq_len; ++t)
                truth[i](t) = rnd.get_integer_in_range(0, vocab);
        truth[1](3) = ignored;

        loss_stablemax_cross_entropy_per_token_ loss;
        loss.set_ignore_index(ignored);
        loss.set_pad_index(pad);
        loss.set_label_smoothing(0.1);
        const double err = token_loss_gradient_error(loss, probe, input, truth, 1e-2, [] { return true; });
        DLIB_TEST_MSG(err < 5e-4, "stablemax cross-entropy gradient off by " << err);

        // The value, against the definition evaluated here.
        loss.set_label_smoothing(0);
        loss.set_pad_index(-1);
        probe.grad.copy_size(probe.out);
        const double value = loss.compute_loss_value_and_gradient(input, truth.begin(), probe);
        auto s = [](double x) { return x >= 0 ? x + 1 : 1 / (1 - x); };
        double expected = 0;
        long scored = 0;
        for (long i = 0; i < batch; ++i)
            for (long t = 0; t < seq_len; ++t)
            {
                if ((long)truth[i](t) == ignored)
                    continue;
                const float* row = probe.out.host() + (i * seq_len + t) * vocab;
                double sum = 0;
                for (long c = 0; c < vocab; ++c)
                    sum += s(row[c]);
                expected -= std::log(s(row[truth[i](t)]) / sum);
                ++scored;
            }
        expected /= scored;
        DLIB_TEST_MSG(std::abs(value - expected) < 1e-5 * expected,
            "stablemax cross-entropy: " << value << " where " << expected << " is expected");

        std::vector<char> buf;
        serialize(buf) << loss;
        loss_stablemax_cross_entropy_per_token_ back;
        deserialize(buf) >> back;
        DLIB_TEST(back.get_ignore_index() == ignored && back.get_pad_index() == -1);
    }

    void test_loss_halting_cross_entropy_per_token()
    {
        print_spinner();
        const long batch = 3, seq_len = 6, vocab = 5;
        const long ignored = 99;
        dlib::rand rnd(9);

        for (int normalization = 0; normalization < 2; ++normalization)
        {
            token_loss_probe probe;
            probe.out.set_size(batch, 1, seq_len, vocab + 1);
            for (size_t i = 0; i < probe.out.size(); ++i)
                probe.out.host()[i] = static_cast<float>(1.5 * rnd.get_random_gaussian());
            resizable_tensor input(batch, 1, seq_len, 1);
            input = 0;

            // The targets of the last sample are where its logits peak, so it is exact.
            std::vector<matrix<unsigned long, 0, 1>> truth(batch, matrix<unsigned long, 0, 1>(seq_len));
            for (long i = 0; i < batch; ++i)
                for (long t = 0; t < seq_len; ++t)
                {
                    const float* row = probe.out.host() + (i * seq_len + t) * (vocab + 1);
                    long best = 0;
                    for (long c = 1; c < vocab; ++c)
                        if (row[c] > row[best]) best = c;
                    truth[i](t) = i == batch - 1 ? best : (best + 1) % vocab;
                }
            truth[0](4) = ignored;

            loss_halting_cross_entropy_per_token_ loss;
            loss.set_ignore_index(ignored);
            loss.set_normalization(normalization ? token_normalization::stablemax
                                                 : token_normalization::softmax);
            loss.set_halting_position(0);
            loss.set_halting_weight(0.5);

            probe.grad.copy_size(probe.out);
            loss.compute_loss_value_and_gradient(input, truth.begin(), probe);
            const std::vector<unsigned char> exact = loss.get_exact();
            DLIB_TEST(exact.size() == (size_t)batch);
            DLIB_TEST(exact[0] == 0 && exact[1] == 0 && exact[batch - 1] == 1);
            DLIB_TEST(loss.get_token_accuracy()[0] == 0 && loss.get_token_accuracy()[batch - 1] == 1);
            DLIB_TEST(loss.get_halting_logits()[1] == probe.out.host()[(1 * seq_len + 0) * (vocab + 1) + vocab]);

            // Where a perturbation moves a peak, exactness changes and there is no gradient.
            const double err = token_loss_gradient_error(loss, probe, input, truth, 1e-2,
                [&] { return loss.get_exact() == exact; });
            DLIB_TEST_MSG(err < 5e-4, "halting cross-entropy gradient off by " << err
                << (normalization ? " under stablemax" : " under softmax"));

            // Only the halting position carries a gradient on the halting channel.
            probe.grad.copy_size(probe.out);
            loss.compute_loss_value_and_gradient(input, truth.begin(), probe);
            for (long i = 0; i < batch; ++i)
                for (long t = 1; t < seq_len; ++t)
                    DLIB_TEST(probe.grad.host()[(i * seq_len + t) * (vocab + 1) + vocab] == 0);
        }

        loss_halting_cross_entropy_per_token_ loss;
        loss.set_normalization(token_normalization::stablemax);
        loss.set_halting_position(2);
        loss.set_halting_weight(0.25);
        std::vector<char> buf;
        serialize(buf) << loss;
        loss_halting_cross_entropy_per_token_ back;
        deserialize(buf) >> back;
        DLIB_TEST(back.get_normalization() == token_normalization::stablemax);
        DLIB_TEST(back.get_halting_position() == 2 && back.get_halting_weight() == 0.25);
    }

// ----------------------------------------------------------------------------------------

    void test_hrm_restarts_and_solvers()
    {
        /* A hierarchical layer driven segment by segment, as a training loop that halts
           sequences one at a time drives it. The samples flagged start afresh and the others
           resume, so the answer of a restarted sample must be the answer of a fresh pass, and
           the answer of a resumed one that of an uninterrupted chain. */
        print_spinner();
        using module = rms_norm<linear<8, tag10<input_tensor>>>;
        using net_type = loss_halting_cross_entropy_per_token<linear<5,
            hrm<module, module, 2, 2, embeddings<12, 8, input<matrix<int, 0, 1>>>>>>;

        net_type net;
        dlib::rand rnd(3);
        std::vector<matrix<int, 0, 1>> xs(2, matrix<int, 0, 1>(5));
        std::vector<matrix<unsigned long, 0, 1>> ys(2, matrix<unsigned long, 0, 1>(5));
        for (long i = 0; i < 2; ++i)
            for (long t = 0; t < 5; ++t)
            {
                xs[i](t) = rnd.get_integer_in_range(0, 12);
                ys[i](t) = t == 0 ? 1000 : rnd.get_integer_in_range(0, 4);
            }
        net.loss_details().set_ignore_index(1000);
        resizable_tensor x;
        net.to_tensor(xs.begin(), xs.end(), x);

        auto& recurrence = layer<2>(net).layer_details();
        auto answer = [&]() {
            const tensor& out = net.subnet().get_output();
            return std::vector<float>(out.host(), out.host() + out.size());
        };

        recurrence.reset_state();
        recurrence.set_carry_state(true);
        net.forward(x);
        const std::vector<float> fresh = answer();
        net.forward(x);
        net.forward(x);
        const std::vector<float> chained = answer();

        recurrence.reset_state();
        net.forward(x);
        net.forward(x);
        recurrence.reset_state(std::vector<bool>{true, false});
        net.forward(x);
        const std::vector<float> mixed = answer();

        const size_t per_sample = fresh.size() / 2;
        double first = 0, second = 0;
        for (size_t j = 0; j < per_sample; ++j)
        {
            first = std::max(first, (double)std::abs(mixed[j] - fresh[j]));
            second = std::max(second, (double)std::abs(mixed[per_sample + j] - chained[per_sample + j]));
        }
        DLIB_TEST_MSG(first < 1e-5, "a restarted sample does not answer as a fresh one: " << first);
        DLIB_TEST_MSG(second < 1e-5, "a resumed sample does not answer as the chain does: " << second);

        // A batch of another size is left alone, since the next forward starts afresh.
        recurrence.reset_state(std::vector<bool>{true, false, true});
        recurrence.set_carry_state(false);

        /* The modules follow the algorithm network_context names, and a change of
           algorithm rebuilds their solvers. */
        auto holds = [&](const std::string& tag) {
            std::vector<char> buf;
            serialize(buf) << net;
            return std::search(buf.begin(), buf.end(), tag.begin(), tag.end()) != buf.end();
        };
        network_context::set_optimizer_params(0.1, 0.9, 0.95, network_context::optimizer_type::adam_atan2);
        network_context::set_learning_rate(1e-3);
        net.compute_parameter_gradients(x, ys.begin());
        DLIB_TEST(holds("adam_atan2"));
        network_context::set_optimizer_params(0.1, 0.9, 0.95, network_context::optimizer_type::adamw);
        net.compute_parameter_gradients(x, ys.begin());
        DLIB_TEST(!holds("adam_atan2") && holds("adamw"));
        network_context::reset();
    }

// ----------------------------------------------------------------------------------------

    /* The deviation of the weights of a bias-free projection against the one its input
       width calls for under weight_init::truncated_lecun_normal. */
    template <unsigned long N>
    void lecun_deviation(const linear_<N, LINEAR_NO_BIAS>& l, double& worst, long& count)
    {
        const matrix<float> w = mat(l.get_weights());
        const double expected = 1.0 / std::sqrt((double)l.get_num_inputs());
        worst = std::max(worst, std::abs(std::sqrt(mean(squared(w))) / expected - 1));
        worst = std::max(worst, max(abs(w)) / (2 * 1.1368472343385565 * expected) - 1);
        ++count;
    }
    template <long E, long H, long KV, long HD, bool QK, bool C>
    void lecun_deviation(const gqa_attention_<E, H, KV, HD, QK, C>& l, double& worst, long& count)
    {
        // The four projections are square here, so their deviation is one over sqrt(E).
        const matrix<float> p = mat(l.get_layer_params());
        const matrix<float> w = colm(p, range(0, 4 * E * E - 1));
        const double expected = 1.0 / std::sqrt((double)E);
        worst = std::max(worst, std::abs(std::sqrt(mean(squared(w))) / expected - 1));
        ++count;
    }
    template <typename T>
    void lecun_deviation(const T&, double&, long&) {}

    template <typename T>
    auto draw_requested(const T& l, long& lecun, long& other, int)
        -> decltype(l.get_weight_init(), void())
    {
        if (l.get_weight_init() == weight_init::truncated_lecun_normal) ++lecun; else ++other;
    }
    template <typename T>
    void draw_requested(const T&, long&, long&, long) {}

    void test_hrm_reference_structure()
    {
        /* The reference structure of hrm_transformer_config: post-norm blocks without a gain,
           a bias-free SwiGLU of the reference width, no normalization around the modules, and
           fixed initial states drawn from a truncated normal law. The default structure stays
           the library's. */
        print_spinner();
        static_assert(impl::hrm_reference_ffn_width(512) == 1536, "reference SwiGLU width");
        static_assert(impl::hrm_reference_ffn_width(384) == 1024, "reference SwiGLU width");
        static_assert(impl::hrm_reference_ffn_width(256) == 768, "reference SwiGLU width");

        const long D = 32, H = 4, V = 10, L = 6, B = 3;
        const long hidden = impl::hrm_reference_ffn_width(D);
        using config = hrm_transformer_config<V, 2, 2, H, D, 2, 2, gelu, dropout_10,
            attention_impl::unified, H, false, 0, false, hrm_structure::reference>;
        using library = hrm_transformer_config<V, 2, 2, H, D, 2, 2, gelu, dropout_10,
            attention_impl::unified, H, false, 0, false>;
        static_assert(std::is_same<config::train_h_net_type,
            gqa_transformer_unified::transformer_stack<2, D, H, H, input_tensor, false, hidden, D,
            linear_no_bias, D / H, false, false, norm_placement::post>>::value,
            "a reference module is a bare post-norm stack");
        static_assert(std::is_same<library::train_h_net_type, rms_norm<
            gqa_transformer_unified::transformer_stack<2, D, H, H, input_tensor, false, 8, 3,
            linear, D / H, false, false>>>::value,
            "a library module is a pre-norm stack under an rms_norm");
        static_assert(config::INIT == hrm_init::reference && library::INIT == hrm_init::library,
            "initialization by structure");

        using net_type = config::network_type<true>;
        net_type net;
        dlib::rand rnd(5);
        std::vector<matrix<int, 0, 1>> xs(B, matrix<int, 0, 1>(L));
        std::vector<matrix<unsigned long, 0, 1>> ys(B, matrix<unsigned long, 0, 1>(L));
        for (long i = 0; i < B; ++i)
            for (long t = 0; t < L; ++t)
            {
                xs[i](t) = rnd.get_integer_in_range(0, V);
                ys[i](t) = (xs[i](t) + t) % V;
            }
        resizable_tensor x;
        net.to_tensor(xs.begin(), xs.end(), x);
        net.forward(x);

        // The H state the head reads has unit RMS at every position.
        const matrix<float> z = reshape(mat(layer<2>(net).get_output()), B * L, D);
        const matrix<float> rms = sqrt(sum_cols(squared(z)) / D);
        DLIB_TEST_MSG(max(abs(rms - 1)) < 1e-4, "post-norm output RMS off by " << max(abs(rms - 1)));

        auto& recurrence = layer<2>(net).layer_details();
        const matrix<float> h0 = mat(recurrence.get_h_init()), l0 = mat(recurrence.get_l_init());
        DLIB_TEST(h0.size() == D && l0.size() == D);
        DLIB_TEST(max(abs(h0)) > 0 && max(abs(h0 - l0)) > 0);
        DLIB_TEST(max(abs(h0)) <= 2 * 1.1368472343385565 + 1e-6);
        DLIB_TEST(max(abs(l0)) <= 2 * 1.1368472343385565 + 1e-6);

        // Every projection of the modules is drawn as the reference draws it.
        {
            double worst = 0;
            long count = 0;
            auto check = [&](const auto& l) { lecun_deviation(l, worst, count); };
            visit_computational_layers(recurrence.get_h_net(), check);
            visit_computational_layers(recurrence.get_l_net(), check);
            DLIB_TEST_MSG(count == 4 * 4, "visited " << count << " projections");
            DLIB_TEST_MSG(worst < 0.06, "projection deviation off by " << worst);
        }

        /* The request reaches the transition networks of the adaptive layers, which set up
           their layers on a later forward. */
        {
            using act_config = hrm_transformer_config<V, 2, 2, H, D, 2, 2, gelu, dropout_10,
                attention_impl::unified, H, true, 0, false, hrm_structure::reference>;
            act_config::train_h_net_type module;
            impl::request_weight_init(module, weight_init::truncated_lecun_normal);
            long lecun = 0, other = 0, nested = 0;
            visit_computational_layers(module, [&](auto& l) {
                draw_requested(l, lecun, other, 0);
                call_if_valid([&](auto& a) -> decltype(a.get_transition_net(), void()) {
                    ++nested;
                    visit_computational_layers(a.get_transition_net(), [&](auto& t) {
                        draw_requested(t, lecun, other, 0); });
                }, l);
            });
            DLIB_TEST_MSG(nested == 2 && lecun == 2 + 2 * 3 && other == 0,
                "the draw reached " << lecun << " projections and missed " << other
                << ", through " << nested << " adaptive layers");
        }

        // Bias-free projections only, and no gain anywhere.
        const size_t per_block = 4 * D * D + 3 * D * hidden;
        DLIB_TEST_MSG(count_parameters(recurrence.get_h_net()) == 2 * per_block,
            "a reference module holds " << count_parameters(recurrence.get_h_net())
            << " parameters instead of " << 2 * per_block);

        // The states and the weights come back from serialization, and so does the answer.
        {
            std::vector<char> buf;
            serialize(buf) << net;
            net_type back;
            deserialize(buf) >> back;
            back.forward(x);
            const auto& ra = layer<2>(back).layer_details();
            DLIB_TEST(max(abs(mat(ra.get_h_init()) - h0)) == 0);
            DLIB_TEST(max(abs(mat(layer<1>(back).get_output()) - mat(layer<1>(net).get_output()))) < 1e-5);
        }

        // The gradient runs through the post-norm blocks: a few steps fit the batch.
        network_context::set_optimizer_params(0.0, 0.9, 0.99, network_context::optimizer_type::adamw);
        network_context::set_learning_rate(3e-3);
        std::vector<adamw> solvers(net_type::num_computational_layers, adamw(0.0, 0.9, 0.99));
        double first = 0, last = 0;
        for (int step = 0; step < 40; ++step)
        {
            const double loss = net.compute_parameter_gradients(x, ys.begin());
            if (step == 0) first = loss;
            last = loss;
            net.update_parameters(solvers, 3e-3);
        }
        network_context::reset();
        DLIB_TEST_MSG(std::isfinite(last) && last < 0.5 * first,
            "the reference structure does not train: loss " << first << " then " << last);
    }

// ----------------------------------------------------------------------------------------

    void test_act_solvers_follow_context()
    {
        /* The transition network of the adaptive layer trains with the algorithm
           network_context names, as the modules of hrm_ do, and with AdamW without one. */
        print_spinner();
        using transition_net = ffn<gelu, 8, 2, input_tensor>;
        using net_type = loss_mean_squared_multioutput<fc<2, act_steps<transition_net, 3,
            input<matrix<float>>>>>;

        net_type net;
        dlib::rand rnd(5);
        std::vector<matrix<float>> xs(3, matrix<float>(4, 8));
        std::vector<matrix<float>> ys(3, matrix<float>(2, 1));
        for (auto& m : xs)
            for (long r = 0; r < m.nr(); ++r)
                for (long c = 0; c < m.nc(); ++c)
                    m(r, c) = static_cast<float>(rnd.get_random_gaussian());
        for (auto& m : ys)
            for (long r = 0; r < m.nr(); ++r)
                m(r) = static_cast<float>(rnd.get_random_gaussian());
        resizable_tensor x;
        net.to_tensor(xs.begin(), xs.end(), x);

        const auto& adaptive = layer<2>(net).layer_details();
        auto all_are = [&](network_context::optimizer_type type) {
            const auto& solvers = adaptive.get_transition_solvers();
            if (solvers.size() != transition_net::num_computational_layers)
                return false;
            for (const auto& s : solvers)
                if (s.get_type() != type)
                    return false;
            return true;
        };

        network_context::reset();
        DLIB_TEST(adaptive.get_transition_solvers().empty());
        net.compute_parameter_gradients(x, ys.begin());
        DLIB_TEST(all_are(network_context::optimizer_type::adamw));

        network_context::set_optimizer_params(0.1, 0.9, 0.95, network_context::optimizer_type::adam_atan2);
        network_context::set_learning_rate(1e-3);
        net.compute_parameter_gradients(x, ys.begin());
        DLIB_TEST(all_are(network_context::optimizer_type::adam_atan2));

        network_context::set_optimizer_params(0.1, 0.9, 0.95, network_context::optimizer_type::adamw);
        net.compute_parameter_gradients(x, ys.begin());
        DLIB_TEST(all_are(network_context::optimizer_type::adamw));
        network_context::reset();

        // The solvers go with a serialized network and stay out of a copy.
        std::vector<char> buf;
        serialize(buf) << net;
        net_type back;
        deserialize(buf) >> back;
        const auto& restored = layer<2>(back).layer_details().get_transition_solvers();
        DLIB_TEST(restored.size() == transition_net::num_computational_layers);
        DLIB_TEST(restored.front().get_type() == network_context::optimizer_type::adamw);
        const net_type copy(net);
        DLIB_TEST(layer<2>(copy).layer_details().get_transition_solvers().empty());
    }

// ----------------------------------------------------------------------------------------

    void test_puzzle_embeddings()
    {
        print_spinner();

        /* The two lookups and the two updates, on positions that name the token table, the
           puzzle table, a puzzle row several times over, and nothing at all. */
        {
            const long V = 4, P = 4, D = 6;
            const float scale = 2.5f, rate = 0.01f, decay = 0.1f;
            const float toks[] = {0, 3, 4, 6, 9, 4,
                                  1, 5, 4, 2, 6, 8};
            resizable_tensor tokens(2, 1, 6, 1);
            std::copy(toks, toks + 12, tokens.host());

            resizable_tensor token_table(V, D), puzzle_table(P, D), gradient(2, 1, 6, D);
            tt::tensor_rand trnd(7);
            trnd.fill_gaussian(token_table);
            trnd.fill_gaussian(puzzle_table);
            trnd.fill_gaussian(gradient);
            // The one position naming puzzle row 1 sends no gradient through column 0.
            gradient.host()[7 * D + 0] = 0;

            const matrix<float> tokens_before = mat(token_table);
            const matrix<float> puzzles_before = mat(puzzle_table);
            const matrix<float> g = reshape(mat(gradient), 12, D);

            resizable_tensor out(2, 1, 6, D);
            tt::puzzle_embeddings(out, tokens, token_table, puzzle_table, scale);
            const matrix<float> o = reshape(mat(out), 12, D);
            double lookup_error = 0;
            for (long p = 0; p < 12; ++p)
            {
                const long t = (long)toks[p];
                for (long c = 0; c < D; ++c)
                {
                    const float expected = t < V ? scale * tokens_before(t, c)
                                         : t < V + P ? scale * puzzles_before(t - V, c) : 0.0f;
                    lookup_error = std::max(lookup_error, (double)std::abs(o(p, c) - expected));
                }
            }
            DLIB_TEST_MSG(lookup_error < 1e-6, "puzzle_embeddings looks up the wrong rows: " << lookup_error);

            resizable_tensor token_grad(V, D);
            tt::puzzle_embeddings_gradient(tokens, gradient, token_grad, puzzle_table, scale, rate, decay);

            matrix<float> expected_grad = zeros_matrix<float>(V, D);
            matrix<float> named_sum = zeros_matrix<float>(P, D);
            std::vector<bool> named(P, false);
            for (long p = 0; p < 12; ++p)
            {
                const long t = (long)toks[p];
                if (t < V)
                    set_rowm(expected_grad, t) = rowm(expected_grad, t) + scale * rowm(g, p);
                else if (t < V + P)
                {
                    set_rowm(named_sum, t - V) = rowm(named_sum, t - V) + rowm(g, p);
                    named[t - V] = true;
                }
            }
            DLIB_TEST_MSG(max(abs(mat(token_grad) - expected_grad)) < 1e-5,
                "token gradient off by " << max(abs(mat(token_grad) - expected_grad)));

            const matrix<float> after = mat(puzzle_table);
            double update_error = 0;
            for (long r = 0; r < P; ++r)
                for (long c = 0; c < D; ++c)
                {
                    const float s = named_sum(r, c);
                    const float sign = s > 0 ? 1.0f : (s < 0 ? -1.0f : 0.0f);
                    const float expected = named[r]
                        ? puzzles_before(r, c) * (1 - rate * decay) - rate * sign
                        : puzzles_before(r, c);
                    update_error = std::max(update_error, (double)std::abs(after(r, c) - expected));
                }
            DLIB_TEST_MSG(update_error < 1e-6, "puzzle rows updated wrongly: " << update_error);
            DLIB_TEST(!named[3] && max(abs(rowm(after, 3) - rowm(puzzles_before, 3))) == 0);
            DLIB_TEST(std::abs(after(1, 0) - puzzles_before(1, 0) * (1 - rate * decay)) < 1e-7);
        }

        /* The layer in a network: the puzzle table follows the context, the token table goes
           to the solver, and both survive serialization. */
        {
            using net_type = loss_halting_cross_entropy_per_token<linear<5,
                puzzle_embeddings<4, 8, input<matrix<int, 0, 1>>>>>;
            net_type net;
            auto& emb = layer<2>(net).layer_details();
            emb.set_num_puzzles(3);
            emb.set_puzzle_rate_multiplier(10);
            emb.set_puzzle_weight_decay(0.1);
            DLIB_TEST(emb.get_num_tokens() == 4 && emb.get_embedding_dim() == 8);
            DLIB_TEST(std::abs(emb.get_scale() - std::sqrt(8.0f)) < 1e-6);

            // The first sample names puzzle 0, the second puzzle 2 and, at its last
            // position, an index beyond both tables. Token 0 appears nowhere.
            std::vector<matrix<int, 0, 1>> xs(2, matrix<int, 0, 1>(4));
            std::vector<matrix<unsigned long, 0, 1>> ys(2, matrix<unsigned long, 0, 1>(4));
            xs[0] = 4, 1, 2, 3;
            xs[1] = 6, 2, 1, 9;
            ys[0] = 1000, 1, 3, 2;
            ys[1] = 1000, 2, 0, 1;
            net.loss_details().set_ignore_index(1000);
            resizable_tensor x;
            net.to_tensor(xs.begin(), xs.end(), x);

            network_context::reset();
            net.compute_parameter_gradients(x, ys.begin());
            const tensor& table = emb.get_puzzle_table();
            DLIB_TEST(table.num_samples() == 3 && table.k() == 8 && table.nr() == 1 && table.nc() == 1);
            DLIB_TEST_MSG(max(abs(mat(table))) == 0, "the puzzle table moved without a context");

            const matrix<float> e = reshape(mat(layer<2>(net).get_output()), 8, 8);
            DLIB_TEST(max(abs(rowm(e, 7))) == 0);
            const matrix<float> token_grad = mat(layer<2>(net).get_parameter_gradient());
            DLIB_TEST(max(abs(rowm(token_grad, 0))) == 0);
            DLIB_TEST(min(sum_cols(abs(rowm(token_grad, range(1, 3))))) > 0);

            network_context::set_learning_rate(1e-3);
            net.compute_parameter_gradients(x, ys.begin());
            const matrix<float> moved = mat(table);
            DLIB_TEST_MSG(max(abs(abs(rowm(moved, 0)) - 0.01f)) < 1e-9, rowm(moved, 0));
            DLIB_TEST_MSG(max(abs(abs(rowm(moved, 2)) - 0.01f)) < 1e-9, rowm(moved, 2));
            DLIB_TEST(max(abs(rowm(moved, 1))) == 0);
            network_context::reset();

            std::vector<char> buf;
            serialize(buf) << net;
            net_type back;
            deserialize(buf) >> back;
            const auto& b = layer<2>(back).layer_details();
            DLIB_TEST(b.get_num_puzzles() == 3);
            DLIB_TEST(b.get_puzzle_rate_multiplier() == 10 && b.get_puzzle_weight_decay() == 0.1);
            DLIB_TEST(max(abs(mat(b.get_puzzle_table()) - moved)) == 0);
            DLIB_TEST(max(abs(mat(b.get_layer_params()) - mat(emb.get_layer_params()))) == 0);

            std::ostringstream sout;
            serialize(emb, sout);
            std::istringstream sin(sout.str());
            puzzle_embeddings_<5, 8> wider;
            bool refused = false;
            try { deserialize(wider, sin); }
            catch (const serialization_error&) { refused = true; }
            DLIB_TEST(refused);
        }
    }

#ifdef DLIB_USE_CUDA
    void compare_adam_atan2()
    {
        print_spinner();
        tt::tensor_rand rnd;
        resizable_tensor s, m, v, params, params_grad;
        s.set_size(8, 9, 11, 13);
        m.copy_size(s);
        v.copy_size(s);
        params.copy_size(s);
        params_grad.copy_size(s);
        rnd.fill_gaussian(m);
        rnd.fill_uniform(v);
        rnd.fill_gaussian(params);
        rnd.fill_gaussian(params_grad);

        resizable_tensor mm(m), vv(v);
        cpu::compute_adam_atan2_update(0, params.size(), s, mm, vv, 3, 0.01f, 0.1f, 0.9f, 0.95f, params, params_grad);
        const matrix<float> s1 = mat(s);
        s = 0;
        cuda::compute_adam_atan2_update(0, params.size(), s, m, v, 3, 0.01f, 0.1f, 0.9f, 0.95f, params, params_grad);
        const matrix<float> s2 = mat(s);

        DLIB_TEST_MSG(max(abs(s1 - s2)) < 1e-6, max(abs(s1 - s2)));
        DLIB_TEST_MSG(max(abs(mat(m) - mat(mm))) < 1e-6, max(abs(mat(m) - mat(mm))));
        DLIB_TEST_MSG(max(abs(mat(v) - mat(vv))) < 1e-6, max(abs(mat(v) - mat(vv))));
    }

    void compare_token_losses_cpu_vs_cuda()
    {
        print_spinner();
        const long batch = 4, seq_len = 9, vocab = 7;
        dlib::rand rnd(21);

        resizable_tensor input(batch, 1, seq_len, 1);
        for (size_t i = 0; i < input.size(); ++i)
            input.host()[i] = static_cast<float>(rnd.get_integer_in_range(0, vocab));
        std::vector<matrix<unsigned long, 0, 1>> truth(batch, matrix<unsigned long, 0, 1>(seq_len));
        for (long i = 0; i < batch; ++i)
            for (long t = 0; t < seq_len; ++t)
                truth[i](t) = (t % 4 == 1) ? 50 : rnd.get_integer_in_range(0, vocab);

        auto max_diff = [](const tensor& a, const tensor& b) {
            double d = 0;
            for (size_t i = 0; i < a.size(); ++i)
                d = std::max(d, (double)std::abs(a.host()[i] - b.host()[i]));
            return d;
        };

        {
            resizable_tensor out(batch, 1, seq_len, vocab), g1, g2;
            for (size_t i = 0; i < out.size(); ++i)
                out.host()[i] = static_cast<float>(3 * rnd.get_random_gaussian());
            g1.copy_size(out);
            g2.copy_size(out);
            double l1 = 0, l2 = 0;
            const std::vector<long> ignore = {50};
            cpu::compute_loss_stablemax_cross_entropy_per_token()(truth.begin(), input, out, g1, l1, ignore, 0.1, 0);
            cuda::compute_loss_stablemax_cross_entropy_per_token()(truth.begin(), input, out, g2, l2, ignore, 0.1, 0);
            DLIB_TEST_MSG(std::abs(l1 - l2) < 1e-5 * std::abs(l1), "stablemax loss: cpu " << l1 << ", cuda " << l2);
            DLIB_TEST_MSG(max_diff(g1, g2) < 1e-6, "stablemax gradient differs by " << max_diff(g1, g2));
        }

        for (int stablemax = 0; stablemax < 2; ++stablemax)
        {
            resizable_tensor out(batch, 1, seq_len, vocab + 1), g1, g2;
            for (size_t i = 0; i < out.size(); ++i)
                out.host()[i] = static_cast<float>(3 * rnd.get_random_gaussian());
            g1.copy_size(out);
            g2.copy_size(out);
            double t1 = 0, h1 = 0, t2 = 0, h2 = 0;
            std::vector<float> q1, q2, a1, a2;
            std::vector<unsigned char> e1, e2;
            cpu::compute_loss_halting_cross_entropy_per_token()(truth.begin(), out, g1, 50,
                stablemax != 0, 0, 0.5, t1, h1, q1, e1, a1);
            cuda::compute_loss_halting_cross_entropy_per_token()(truth.begin(), out, g2, 50,
                stablemax != 0, 0, 0.5, t2, h2, q2, e2, a2);
            DLIB_TEST_MSG(std::abs(t1 - t2) < 1e-5 * std::abs(t1), "halting token loss: cpu " << t1 << ", cuda " << t2);
            DLIB_TEST_MSG(std::abs(h1 - h2) < 1e-5 * std::abs(h1), "halting loss: cpu " << h1 << ", cuda " << h2);
            DLIB_TEST(q1 == q2 && e1 == e2 && a1 == a2);
            DLIB_TEST_MSG(max_diff(g1, g2) < 1e-6, "halting gradient differs by " << max_diff(g1, g2));
        }
    }

    void compare_puzzle_embeddings_cpu_vs_cuda()
    {
        print_spinner();
        const long V = 12, P = 20, D = 64, N = 3, L = 50;
        const float scale = 1.5f, rate = 0.01f, decay = 0.1f;
        dlib::rand rnd(11);

        // Indices over both tables and a few beyond them, so that puzzle rows repeat.
        resizable_tensor tokens(N, 1, L, 1);
        for (size_t i = 0; i < tokens.size(); ++i)
            tokens.host()[i] = static_cast<float>(rnd.get_integer_in_range(0, V + P + 3));

        resizable_tensor token_table(V, D), puzzle_table(P, D), gradient(N, 1, L, D);
        tt::tensor_rand trnd(5);
        trnd.fill_gaussian(token_table);
        trnd.fill_gaussian(puzzle_table);
        trnd.fill_gaussian(gradient);

        resizable_tensor out1(N, 1, L, D), out2(N, 1, L, D);
        cpu::puzzle_embeddings(out1, tokens, token_table, puzzle_table, scale);
        cuda::puzzle_embeddings(out2, tokens, token_table, puzzle_table, scale);
        DLIB_TEST_MSG(max(abs(mat(out1) - mat(out2))) == 0,
            "puzzle_embeddings: cpu and cuda differ by " << max(abs(mat(out1) - mat(out2))));

        resizable_tensor grad1(V, D), grad2(V, D), table1(puzzle_table), table2(puzzle_table);
        cpu::puzzle_embeddings_gradient(tokens, gradient, grad1, table1, scale, rate, decay);
        cuda::puzzle_embeddings_gradient(tokens, gradient, grad2, table2, scale, rate, decay);
        DLIB_TEST_MSG(max(abs(mat(grad1) - mat(grad2))) < 1e-4,
            "puzzle_embeddings_gradient: token gradients differ by " << max(abs(mat(grad1) - mat(grad2))));
        DLIB_TEST_MSG(max(abs(mat(table1) - mat(table2))) < 1e-6,
            "puzzle_embeddings_gradient: puzzle rows differ by " << max(abs(mat(table1) - mat(table2))));
        DLIB_TEST(max(abs(mat(table1) - mat(puzzle_table))) > 0);
    }

    void compare_plane_wise_cpu_vs_cuda()
    {
        /* The device computes the plane-wise products and softmax in batched calls. They are
           checked against a host reference over several samples and channels, both
           transpositions, a nonzero beta, a matrix shared by every plane, and a batch large
           enough to be split across calls. */
        print_spinner();
        dlib::rand rnd(7);
        auto fill = [&](tensor& t) {
            float* p = t.host_write_only();
            for (size_t i = 0; i < t.size(); ++i)
                p[i] = static_cast<float>(rnd.get_random_gaussian());
        };

        // One plane on the host, row-major as tensors store it.
        auto reference = [](const float* lhs, bool tl, const float* rhs, bool tr, float* dest,
                            long rows, long inner, long cols, float alpha, float beta) {
            for (long i = 0; i < rows; ++i)
            {
                for (long j = 0; j < cols; ++j)
                {
                    double sum = 0;
                    for (long l = 0; l < inner; ++l)
                    {
                        const float a = tl ? lhs[l * rows + i] : lhs[i * inner + l];
                        const float b = tr ? rhs[j * inner + l] : rhs[l * cols + j];
                        sum += static_cast<double>(a) * b;
                    }
                    dest[i * cols + j] = static_cast<float>(alpha * sum + beta * dest[i * cols + j]);
                }
            }
        };

        // shared: 0 when every operand is batched, 1 when lhs is one matrix, 2 when rhs is.
        auto check_product = [&](long n, long k, long rows, long inner, long cols,
                                 bool tl, bool tr, int shared, float alpha, float beta) {
            resizable_tensor lhs, rhs, dest(n, k, rows, cols), expected;
            if (shared == 1)
                lhs.set_size(tl ? inner : rows, tl ? rows : inner);
            else
                lhs.set_size(n, k, tl ? inner : rows, tl ? rows : inner);
            if (shared == 2)
                rhs.set_size(tr ? cols : inner, tr ? inner : cols);
            else
                rhs.set_size(n, k, tr ? cols : inner, tr ? inner : cols);
            fill(lhs);
            fill(rhs);
            fill(dest);
            expected = dest;

            for (long p = 0; p < n * k; ++p)
                reference(lhs.host() + (shared == 1 ? 0 : p * rows * inner), tl,
                          rhs.host() + (shared == 2 ? 0 : p * inner * cols), tr,
                          expected.host() + p * rows * cols, rows, inner, cols, alpha, beta);
            cuda::gemm(beta, dest, alpha, lhs, tl, rhs, tr, operation_mode::PLANE_WISE);

            const float err = max(abs(mat(dest) - mat(expected)));
            DLIB_TEST_MSG(err < 1e-4, "plane-wise product of " << n << "x" << k << " planes, transposed "
                          << tl << tr << ", shared " << shared << ", beta " << beta << ": error " << err);
        };

        for (int t = 0; t < 4; ++t)
        {
            const bool tl = (t & 1) != 0, tr = (t & 2) != 0;
            for (int shared = 0; shared < 3; ++shared)
                check_product(3, 4, 5, 6, 7, tl, tr, shared, 1.5f, 0.5f);
            check_product(3, 4, 5, 6, 7, tl, tr, 0, 1.0f, 0.0f);
        }
        check_product(70000, 1, 2, 2, 2, false, false, 0, 1.0f, 0.5f);

        resizable_tensor src(3, 4, 5, 7), out_cpu, out_cuda;
        fill(src);
        out_cpu.copy_size(src);
        out_cuda.copy_size(src);
        cpu::softmax(out_cpu, src, operation_mode::PLANE_WISE);
        cuda::softmax(out_cuda, src, operation_mode::PLANE_WISE);
        DLIB_TEST_MSG(max(abs(mat(out_cpu) - mat(out_cuda))) < 1e-6,
                      "plane-wise softmax differs by " << max(abs(mat(out_cpu) - mat(out_cuda))));

        // Into a separate gradient the result accumulates; in place it replaces the input.
        resizable_tensor gi, g_cpu, g_cuda;
        gi.copy_size(src);
        g_cpu.copy_size(src);
        fill(gi);
        fill(g_cpu);
        g_cuda = g_cpu;
        cpu::softmax_gradient(g_cpu, out_cpu, gi, operation_mode::PLANE_WISE);
        cuda::softmax_gradient(g_cuda, out_cpu, gi, operation_mode::PLANE_WISE);
        DLIB_TEST_MSG(max(abs(mat(g_cpu) - mat(g_cuda))) < 1e-5,
                      "plane-wise softmax gradient differs by " << max(abs(mat(g_cpu) - mat(g_cuda))));

        resizable_tensor in_place_cpu(gi), in_place_cuda(gi);
        cpu::softmax_gradient(in_place_cpu, out_cpu, in_place_cpu, operation_mode::PLANE_WISE);
        cuda::softmax_gradient(in_place_cuda, out_cpu, in_place_cuda, operation_mode::PLANE_WISE);
        DLIB_TEST_MSG(max(abs(mat(in_place_cpu) - mat(in_place_cuda))) < 1e-5,
                      "in-place plane-wise softmax gradient differs by "
                      << max(abs(mat(in_place_cpu) - mat(in_place_cuda))));
    }
#endif

// ----------------------------------------------------------------------------------------

    void test_gqa_attention_causality()
    {
        /* Two things the attention layer must guarantee and that nothing else here checks.

           The causal switch has to reach the whole stack and not stop at one layer: a
           recursion that forgot to relay it would leave some blocks causal without any
           compile error. Changing only the last position must leave the first unmoved
           when causal, and move it when not.

           And each variant must read back what it writes, and refuse what another
           variant wrote. The tag was once written as a single byte through a pointer that
           serialize() took for a bool, which made every checkpoint unreadable; a round
           trip catches that. The checkpoint also records its shape and switches, so a
           causal one cannot pass for a bidirectional one, nor one width for another. */
        print_spinner();
        namespace u = gqa_transformer_unified;

        auto first_moves = [](auto net) {
            resizable_tensor x(1, 1, 6, 32);
            tt::tensor_rand rnd(3); rnd.fill_gaussian(x);
            std::vector<resizable_tensor> one(1, x); resizable_tensor staged;
            net.to_tensor(one.begin(), one.end(), staged);
            net.forward(x);
            resizable_tensor a; a = net.get_output();
            x.host()[5*32] += 3.0f;
            net.forward(x);
            const tensor& b = net.get_output();
            double d = 0;
            for (long c = 0; c < b.nc(); ++c) d += std::abs(a.host()[c] - b.host()[c]);
            return d;
        };
        using stack_c = u::transformer_stack<4, 32, 4, 2, input_tensor, false, 8, 3, linear, 8, false, true>;
        using stack_b = u::transformer_stack<4, 32, 4, 2, input_tensor, false, 8, 3, linear, 8, false, false>;
        DLIB_TEST(first_moves(stack_c()) < 1e-6);
        DLIB_TEST(first_moves(stack_b()) > 1e-6);

        auto loads = [](auto& from, auto& to) {
            std::ostringstream o; serialize(from, o);
            std::istringstream i(o.str());
            try { deserialize(to, i); return true; } catch (serialization_error&) { return false; }
        };
        gqa_attention_<16, 2, 1, 8, false, true>  c1, c2;
        gqa_attention_<16, 2, 1, 8, false, false> b1, b2;
        gqa_attention_<32, 4, 1, 8, false, true>  wide;
        DLIB_TEST(loads(c1, c2));
        DLIB_TEST(loads(b1, b2));
        DLIB_TEST(!loads(c1, b2));
        DLIB_TEST(!loads(b1, c2));
        DLIB_TEST(!loads(c1, wide));
    }

    void test_gqa_attention_bias_slots()
    {
        /* The QKV bias slots exist only in a layer that carries biases. Enabling them on a
           layer already set up lays the parameters out again, the weights and the adapter
           blocks kept and the slots added at zero, and disabling them restores the layout. */
        print_spinner();
        using net_type = gqa_attention<16, 2, 1, 8, input_tensor>;
        const long weights = 16 * 16 + 2 * 16 * 8 + 16 * 16;   // wq, wk, wv, wo
        const long slots = 16 + 2 * 8;
        resizable_tensor x(1, 1, 5, 16), staged;
        tt::tensor_rand rnd(7);
        rnd.fill_gaussian(x);
        const std::vector<resizable_tensor> one(1, x);

        net_type plain;
        plain.to_tensor(one.begin(), one.end(), staged);
        plain.forward(x);
        auto& pl = plain.layer_details();
        DLIB_TEST(pl.get_layer_params().size() == (size_t)weights);

        net_type biased;
        biased.layer_details().set_qkv_bias_enabled(true);
        biased.to_tensor(one.begin(), one.end(), staged);
        biased.forward(x);
        DLIB_TEST(biased.layer_details().get_layer_params().size() == (size_t)(weights + slots));

        // Slots added at zero leave the weights and the answer as they were.
        const matrix<float> answer = mat(plain.get_output());
        const matrix<float> base = mat(pl.get_layer_params());
        pl.set_qkv_bias_enabled(true);
        const matrix<float> grown = mat(pl.get_layer_params());
        DLIB_TEST(grown.size() == weights + slots);
        DLIB_TEST(max(abs(colm(grown, range(0, weights - 1)) - base)) == 0);
        DLIB_TEST(max(abs(colm(grown, range(weights, weights + slots - 1)))) == 0);
        plain.forward(x);
        DLIB_TEST(max(abs(mat(plain.get_output()) - answer)) < 1e-6);
        pl.set_qkv_bias_enabled(false);
        DLIB_TEST(max(abs(mat(pl.get_layer_params()) - base)) == 0);

        // The adapter blocks follow the slots.
        pl.configure_adapters(2, adapter_method::lora, 4.0);
        const matrix<float> adapted = mat(pl.get_layer_params());
        const long adapters = adapted.size() - weights;
        DLIB_TEST(adapters > 0);
        pl.set_qkv_bias_enabled(true);
        const matrix<float> moved = mat(pl.get_layer_params());
        DLIB_TEST(moved.size() == weights + slots + adapters);
        DLIB_TEST(max(abs(colm(moved, range(weights + slots, moved.size() - 1))
            - colm(adapted, range(weights, adapted.size() - 1)))) == 0);
        DLIB_TEST(max(abs(colm(moved, range(0, weights - 1)) - colm(adapted, range(0, weights - 1)))) == 0);

        // Each layout reads back as written.
        std::ostringstream o;
        serialize(biased, o);
        std::istringstream i(o.str());
        net_type back;
        deserialize(back, i);
        DLIB_TEST(back.layer_details().qkv_bias_enabled());
        DLIB_TEST(back.layer_details().get_layer_params().size() == (size_t)(weights + slots));
    }

    void test_tril()
    {
        print_spinner();        
        using net_type = tag1<tril_mask<tag2<input<matrix<float>>>>>;
        net_type net;

        // Input tensor
        dlib::rand rnd;
        const int nr = 2, nc = 3;
        constexpr int n_samples = 3;
        std::vector<matrix<float>> x(n_samples);
        matrix<float> xtmp(nr, nc);
        for (int ii = 0; ii < n_samples; ++ii) {
            for (int jj = 0; jj < nr; ++jj)
                for (int kk = 0; kk < nc; ++kk)
                    xtmp(jj, kk) = rnd.get_random_gaussian();
            x[ii] = xtmp;
        }

        // Convert input matrix to tensor
        resizable_tensor input_tensor;
        net.to_tensor(&x[0], &x[0] + n_samples, input_tensor);
        net.forward(input_tensor);

        // Expected output tensor (manually set for comparison)
        resizable_tensor expected_output;
        expected_output.copy_size(input_tensor);
        tt::copy_tensor(false, expected_output, 0, input_tensor, 0, input_tensor.k());
        for (int ii = 0; ii < n_samples; ++ii) {
            expected_output.host()[tensor_index(expected_output, ii, 0, 0, 1)] = -std::numeric_limits<float>::infinity();
            expected_output.host()[tensor_index(expected_output, ii, 0, 0, 2)] = -std::numeric_limits<float>::infinity();
            expected_output.host()[tensor_index(expected_output, ii, 0, 1, 2)] = -std::numeric_limits<float>::infinity();
        }

        // Compare output tensor with expected output
        auto& net_output = layer<tag1>(net).get_output();
        DLIB_TEST(max(abs(mat(net_output) - mat(expected_output))) < 1e-5);
    }

// ----------------------------------------------------------------------------------------

    /* The layers of the hybrid decoders of the qwen4 family: the short causal convolution,
       the gated delta network, the hyper-connections and the gated attention. The operations
       are checked against references in double precision and central differences of them,
       the layers against those references and against central differences of their own
       outputs, and the states of the prefill and incremental modes against whole sequences. */

    void linear_attention_fill(tensor& t, dlib::rand& rnd, double scale = 1.0)
    {
        float* p = t.host();
        for (size_t i = 0; i < t.size(); ++i) p[i] = static_cast<float>(rnd.get_random_gaussian() * scale);
    }

    // The causal convolution in double precision, history first, zeros before it.
    std::vector<double> causal_conv1d_reference(const std::vector<double>& x, const std::vector<double>& w,
        const std::vector<double>& hist, long B, long T, long C, long K, long D, bool silu)
    {
        const long H = (K - 1) * D;
        std::vector<double> out(static_cast<size_t>(B * T * C));
        for (long b = 0; b < B; ++b)
            for (long t = 0; t < T; ++t)
                for (long c = 0; c < C; ++c)
                {
                    double v = 0;
                    for (long j = 0; j < K; ++j)
                    {
                        const long s = t - (K - 1 - j) * D;
                        double in = 0;
                        if (s >= 0) in = x[(b * T + s) * C + c];
                        else if (!hist.empty() && s >= -H) in = hist[(b * H + H + s) * C + c];
                        v += w[c * K + j] * in;
                    }
                    out[(b * T + t) * C + c] = silu ? v / (1 + std::exp(-v)) : v;
                }
        return out;
    }

    struct delta_rule_shape
    {
        long B, T, Hk, Dk, Hv, Dv;
        double scale;
        bool normalize;
    };

    // The recurrence of tt::gated_delta_rule() in double precision, from zeros.
    std::vector<double> gated_delta_rule_reference(const delta_rule_shape& p, const std::vector<double>& qkv,
        const std::vector<double>& gates)
    {
        const long W = 2 * p.Hk * p.Dk + p.Hv * p.Dv, G = p.Hv / p.Hk;
        std::vector<double> out(static_cast<size_t>(p.B * p.T * p.Hv * p.Dv));
        for (long b = 0; b < p.B; ++b)
            for (long h = 0; h < p.Hv; ++h)
            {
                const long hk = h / G;
                std::vector<double> S(static_cast<size_t>(p.Dk * p.Dv), 0.0), q(p.Dk), k(p.Dk);
                for (long t = 0; t < p.T; ++t)
                {
                    const double* row = qkv.data() + (b * p.T + t) * W;
                    double qq = 0, kk = 0;
                    for (long i = 0; i < p.Dk; ++i)
                    {
                        q[i] = row[hk * p.Dk + i];
                        k[i] = row[p.Hk * p.Dk + hk * p.Dk + i];
                        qq += q[i] * q[i];
                        kk += k[i] * k[i];
                    }
                    for (long i = 0; i < p.Dk; ++i)
                    {
                        q[i] *= p.normalize ? p.scale / std::sqrt(qq + 1e-6) : p.scale;
                        k[i] *= p.normalize ? 1 / std::sqrt(kk + 1e-6) : 1;
                    }
                    const double a = std::exp(gates[(b * p.T + t) * 2 * p.Hv + h]);
                    const double beta = gates[(b * p.T + t) * 2 * p.Hv + p.Hv + h];
                    for (auto& s : S) s *= a;
                    for (long j = 0; j < p.Dv; ++j)
                    {
                        double u = 0;
                        for (long i = 0; i < p.Dk; ++i) u += S[i * p.Dv + j] * k[i];
                        const double delta = beta * (row[2 * p.Hk * p.Dk + h * p.Dv + j] - u);
                        for (long i = 0; i < p.Dk; ++i) S[i * p.Dv + j] += k[i] * delta;
                    }
                    for (long j = 0; j < p.Dv; ++j)
                    {
                        double o = 0;
                        for (long i = 0; i < p.Dk; ++i) o += S[i * p.Dv + j] * q[i];
                        out[((b * p.T + t) * p.Hv + h) * p.Dv + j] = o;
                    }
                }
            }
        return out;
    }

    // The largest difference between the central differences of f along v and the gradient g.
    double linear_attention_gradient_error(std::vector<double>& v, const float* g, const std::function<double()>& f,
        double h, size_t stride = 1)
    {
        double worst = 0;
        for (size_t i = 0; i < v.size(); i += stride)
        {
            const double keep = v[i];
            v[i] = keep + h;
            const double fp = f();
            v[i] = keep - h;
            const double fm = f();
            v[i] = keep;
            const double num = (fp - fm) / (2 * h);
            worst = std::max(worst, std::abs(num - g[i]) / std::max(1.0, std::abs(num)));
        }
        return worst;
    }

    void test_linear_attention_operations()
    {
        print_spinner();
        dlib::rand rnd(21);
        // The causal convolution, its gradients, and a sequence cut in two pieces.
        for (long D : { 1L, 3L })
            for (bool silu : { false, true })
            {
                const long B = 2, T = 7, C = 5, K = 4, H = (K - 1) * D;
                resizable_tensor x(B, 1, T, C), w(1, 1, C, K), hist(B, 1, H, C), out, none;
                linear_attention_fill(x, rnd);
                linear_attention_fill(w, rnd, 0.5);
                linear_attention_fill(hist, rnd);
                tt::causal_conv1d(out, x, w, D, silu, hist);
                std::vector<double> xd(x.host(), x.host() + x.size()), wd(w.host(), w.host() + w.size()),
                    hd(hist.host(), hist.host() + hist.size());
                const auto ref = causal_conv1d_reference(xd, wd, hd, B, T, C, K, D, silu);
                double err = 0;
                for (size_t i = 0; i < out.size(); ++i) err = std::max<double>(err, std::abs(out.host()[i] - ref[i]));
                DLIB_TEST_MSG(err < 1e-5, err);

                resizable_tensor whole, first(B, 1, 3, C), second(B, 1, T - 3, C), kept(B, 1, H, C), o1, o2;
                tt::causal_conv1d(whole, x, w, D, silu, none);
                tt::copy_tensor(false, first, 0, 0, 0, x, 0, 0, 0, 1, 3, C);
                tt::copy_tensor(false, second, 0, 0, 0, x, 0, 3, 0, 1, T - 3, C);
                kept = 0;
                tt::copy_tensor(false, kept, 0, H - 3, 0, x, 0, 0, 0, 1, 3, C);
                tt::causal_conv1d(o1, first, w, D, silu, none);
                tt::causal_conv1d(o2, second, w, D, silu, kept);
                double cut = 0;
                for (long b = 0; b < B; ++b)
                    for (long t = 0; t < T; ++t)
                        for (long c = 0; c < C; ++c)
                        {
                            const float v = t < 3 ? o1.host()[(b * 3 + t) * C + c]
                                : o2.host()[(b * (T - 3) + t - 3) * C + c];
                            cut = std::max<double>(cut, std::abs(v - whole.host()[(b * T + t) * C + c]));
                        }
                DLIB_TEST_MSG(cut < 1e-6, cut);

                resizable_tensor gi(B, 1, T, C), xg(B, 1, T, C), wg(1, 1, C, K);
                linear_attention_fill(gi, rnd);
                xg = 0;
                tt::causal_conv1d_gradient(xg, wg, gi, x, w, D, silu, hist);
                const std::vector<double> gd(gi.host(), gi.host() + gi.size());
                auto f = [&]() {
                    const auto o = causal_conv1d_reference(xd, wd, hd, B, T, C, K, D, silu);
                    double s = 0;
                    for (size_t i = 0; i < o.size(); ++i) s += o[i] * gd[i];
                    return s;
                };
                const double ex = linear_attention_gradient_error(xd, xg.host(), f, 1e-5);
                const double ew = linear_attention_gradient_error(wd, wg.host(), f, 1e-5);
                DLIB_TEST_MSG(ex < 1e-3 && ew < 1e-3, ex << " " << ew);
            }

        // The recurrence of the gated delta networks, its state, its checkpoints and its gradients.
        const delta_rule_shape shapes[] = {
            { 2, 9, 2, 4, 4, 3, 0.5, true }, { 1, 7, 1, 3, 2, 5, 1.0, false }, { 2, 12, 1, 5, 3, 4, 0.45, true }
        };
        const long chunks[] = { 4, 3, 1 };
        for (int n = 0; n < 3; ++n)
        {
            const delta_rule_shape& p = shapes[n];
            const long W = 2 * p.Hk * p.Dk + p.Hv * p.Dv;
            resizable_tensor qkv(p.B, 1, p.T, W), gates(p.B, 1, p.T, 2 * p.Hv), out, ckpt, none;
            linear_attention_fill(qkv, rnd);
            for (long r = 0; r < p.B * p.T; ++r)
                for (long h = 0; h < p.Hv; ++h)
                {
                    gates.host()[r * 2 * p.Hv + h] = static_cast<float>(-0.05 - 0.5 * rnd.get_random_double());
                    gates.host()[r * 2 * p.Hv + p.Hv + h] = static_cast<float>(0.1 + 0.8 * rnd.get_random_double());
                }
            tt::gated_delta_rule(out, none, ckpt, qkv, gates, p.Hk, p.Dk, p.Hv, static_cast<float>(p.scale),
                p.normalize, chunks[n]);
            std::vector<double> qd(qkv.host(), qkv.host() + qkv.size()), gd(gates.host(), gates.host() + gates.size());
            const auto ref = gated_delta_rule_reference(p, qd, gd);
            double err = 0;
            for (size_t i = 0; i < out.size(); ++i) err = std::max<double>(err, std::abs(out.host()[i] - ref[i]));
            DLIB_TEST_MSG(err < 1e-4, err);

            // A state carries a sequence over two calls.
            const long T1 = p.T / 2 + 1, T2 = p.T - T1;
            resizable_tensor state(p.B, p.Hv, p.Dk, p.Dv), q1(p.B, 1, T1, W), q2(p.B, 1, T2, W),
                g1(p.B, 1, T1, 2 * p.Hv), g2(p.B, 1, T2, 2 * p.Hv), o1, o2, unused;
            state = 0;
            tt::copy_tensor(false, q1, 0, 0, 0, qkv, 0, 0, 0, 1, T1, W);
            tt::copy_tensor(false, q2, 0, 0, 0, qkv, 0, T1, 0, 1, T2, W);
            tt::copy_tensor(false, g1, 0, 0, 0, gates, 0, 0, 0, 1, T1, 2 * p.Hv);
            tt::copy_tensor(false, g2, 0, 0, 0, gates, 0, T1, 0, 1, T2, 2 * p.Hv);
            tt::gated_delta_rule(o1, state, unused, q1, g1, p.Hk, p.Dk, p.Hv, static_cast<float>(p.scale),
                p.normalize, 0);
            tt::gated_delta_rule(o2, state, unused, q2, g2, p.Hk, p.Dk, p.Hv, static_cast<float>(p.scale),
                p.normalize, 0);
            double cut = 0;
            const long V = p.Hv * p.Dv;
            for (long b = 0; b < p.B; ++b)
                for (long t = 0; t < p.T; ++t)
                    for (long c = 0; c < V; ++c)
                    {
                        const float v = t < T1 ? o1.host()[(b * T1 + t) * V + c] : o2.host()[(b * T2 + t - T1) * V + c];
                        cut = std::max<double>(cut, std::abs(v - out.host()[(b * p.T + t) * V + c]));
                    }
            DLIB_TEST_MSG(cut < 1e-5, cut);

            resizable_tensor gi, dqkv, dgates;
            gi.copy_size(out);
            linear_attention_fill(gi, rnd);
            dqkv.copy_size(qkv);
            dgates.copy_size(gates);
            tt::gated_delta_rule_gradient(dqkv, dgates, gi, qkv, gates, ckpt, p.Hk, p.Dk, p.Hv,
                static_cast<float>(p.scale), p.normalize, chunks[n]);
            const std::vector<double> god(gi.host(), gi.host() + gi.size());
            auto f = [&]() {
                const auto o = gated_delta_rule_reference(p, qd, gd);
                double s = 0;
                for (size_t i = 0; i < o.size(); ++i) s += o[i] * god[i];
                return s;
            };
            const double eq = linear_attention_gradient_error(qd, dqkv.host(), f, 1e-5);
            const double eg = linear_attention_gradient_error(gd, dgates.host(), f, 1e-5);
            DLIB_TEST_MSG(eq < 2e-3 && eg < 2e-3, eq << " " << eg);
        }

        // The gates of the recurrence and their gradients.
        {
            const long H = 3, rows = 6;
            resizable_tensor raw(rows, 1, 1, 2 * H), A(H), dt(H), gates, gi, rg, ag(H), bg(H);
            linear_attention_fill(raw, rnd, 2.0);
            linear_attention_fill(A, rnd);
            linear_attention_fill(dt, rnd);
            gates.copy_size(raw);
            tt::delta_rule_gates(gates, raw, A, dt);
            std::vector<double> rd(raw.host(), raw.host() + raw.size()), ad(A.host(), A.host() + A.size()),
                dd(dt.host(), dt.host() + dt.size());
            auto reference = [&]() {
                std::vector<double> g(rd.size());
                for (long r = 0; r < rows; ++r)
                    for (long h = 0; h < H; ++h)
                    {
                        g[r * 2 * H + h] = -std::exp(ad[h]) * std::log1p(std::exp(rd[r * 2 * H + h] + dd[h]));
                        g[r * 2 * H + H + h] = 1 / (1 + std::exp(-rd[r * 2 * H + H + h]));
                    }
                return g;
            };
            const auto expected = reference();
            double err = 0;
            for (size_t i = 0; i < gates.size(); ++i)
                err = std::max<double>(err, std::abs(gates.host()[i] - expected[i]));
            DLIB_TEST_MSG(err < 1e-5, err);
            gi.copy_size(raw);
            rg.copy_size(raw);
            linear_attention_fill(gi, rnd);
            tt::delta_rule_gates_gradient(rg, ag, bg, gi, raw, A, dt);
            const std::vector<double> gid(gi.host(), gi.host() + gi.size());
            auto f = [&]() {
                const auto g = reference();
                double s = 0;
                for (size_t i = 0; i < g.size(); ++i) s += g[i] * gid[i];
                return s;
            };
            const double e = std::max({ linear_attention_gradient_error(rd, rg.host(), f, 1e-6),
                linear_attention_gradient_error(ad, ag.host(), f, 1e-6),
                linear_attention_gradient_error(dd, bg.host(), f, 1e-6) });
            DLIB_TEST_MSG(e < 1e-3, e);
        }

        // The mix and the injection of the streams of hyper-connections.
        {
            const long B = 2, T = 3, S = 4, D = 5;
            resizable_tensor x(B, 1, T, S * D), w(B, 1, T, S * D), out(B, 1, T, D), gi(B, 1, T, D), xg, wg;
            linear_attention_fill(x, rnd);
            linear_attention_fill(w, rnd);
            linear_attention_fill(gi, rnd);
            tt::hyper_mix(out, x, w, S);
            xg.copy_size(x);
            wg.copy_size(x);
            tt::hyper_mix_gradient(xg, wg, gi, x, w, S);
            double err = 0;
            for (long r = 0; r < B * T; ++r)
                for (long d = 0; d < D; ++d)
                {
                    double s = 0;
                    for (long st = 0; st < S; ++st)
                    {
                        const size_t at = (r * S + st) * D + d;
                        s += w.host()[at] * x.host()[at];
                        err = std::max<double>(err, std::abs(xg.host()[at] - w.host()[at] * gi.host()[r * D + d] / S));
                        err = std::max<double>(err, std::abs(wg.host()[at] - x.host()[at] * gi.host()[r * D + d] / S));
                    }
                    err = std::max<double>(err, std::abs(out.host()[r * D + d] - s / S));
                }
            DLIB_TEST_MSG(err < 1e-5, err);

            resizable_tensor y(B, 1, T, D), inject(B, 1, T, S), o, g2(B, 1, T, S * D), yg(B, 1, T, D), ig(B, 1, T, S);
            linear_attention_fill(y, rnd);
            linear_attention_fill(inject, rnd);
            linear_attention_fill(g2, rnd);
            o.copy_size(x);
            tt::hyper_inject(o, x, y, inject);
            yg = 0;
            tt::hyper_inject_gradient(yg, ig, g2, y, inject);
            err = 0;
            for (long r = 0; r < B * T; ++r)
            {
                for (long st = 0; st < S; ++st)
                {
                    double s = 0;
                    for (long d = 0; d < D; ++d)
                    {
                        const size_t at = (r * S + st) * D + d;
                        err = std::max<double>(err, std::abs(o.host()[at] - x.host()[at]
                            - inject.host()[r * S + st] * y.host()[r * D + d]));
                        s += g2.host()[at] * y.host()[r * D + d];
                    }
                    err = std::max<double>(err, std::abs(ig.host()[r * S + st] - s));
                }
                for (long d = 0; d < D; ++d)
                {
                    double s = 0;
                    for (long st = 0; st < S; ++st) s += inject.host()[r * S + st] * g2.host()[(r * S + st) * D + d];
                    err = std::max<double>(err, std::abs(yg.host()[r * D + d] - s));
                }
            }
            DLIB_TEST_MSG(err < 1e-5, err);
        }
    }

    template <long E, long Hk, long Dk, long Hv, long Dv, delta_output_gate GATE>
    void check_gated_deltanet_against_reference(long B, long T, unsigned long seed)
    {
        using net_type = add_layer<gated_deltanet_<E, Hk, Dk, Hv, Dv, 4, GATE>, input_tensor>;
        net_type net;
        resizable_tensor x(B, 1, T, E), staged, R;
        tt::tensor_rand rnd(seed);
        rnd.fill_gaussian(x);
        const std::vector<resizable_tensor> one(1, x);
        net.to_tensor(one.begin(), one.end(), staged);
        net.forward(x);
        R.copy_size(net.get_output());
        rnd.fill_gaussian(R);
        net.back_propagate_error(x, R);
        const tensor& P = net.layer_details().get_layer_params();
        const resizable_tensor G = net.get_parameter_gradient();
        const resizable_tensor DX = net.get_final_data_gradient();
        const long C = 2 * Hk * Dk + Hv * Dv, V = Hv * Dv, K = 4, N = B * T;
        std::vector<double> p(P.host(), P.host() + P.size()), xd(x.host(), x.host() + x.size());
        const std::vector<double> rd(R.host(), R.host() + R.size());
        auto f = [&]() {
            size_t o = 0;
            const double* Wqkv = p.data() + o; o += E * C;
            const double* Wz = p.data() + o; o += E * V;
            const double* Wab = p.data() + o; o += E * 2 * Hv;
            const std::vector<double> taps(p.begin() + o, p.begin() + o + C * K); o += C * K;
            const double* A = p.data() + o; o += Hv;
            const double* dt = p.data() + o; o += Hv;
            const double* nw = p.data() + o; o += Dv;
            const double* Wo = p.data() + o;
            std::vector<double> pre(N * C), z(N * V), ab(N * 2 * Hv), gates(N * 2 * Hv), y(N * V);
            auto project = [&](const double* Wm, long cols, std::vector<double>& out) {
                for (long r = 0; r < N; ++r)
                    for (long c = 0; c < cols; ++c)
                    {
                        double s = 0;
                        for (long e = 0; e < E; ++e) s += xd[r * E + e] * Wm[e * cols + c];
                        out[r * cols + c] = s;
                    }
            };
            project(Wqkv, C, pre);
            project(Wz, V, z);
            project(Wab, 2 * Hv, ab);
            const auto qkv = causal_conv1d_reference(pre, taps, std::vector<double>(), B, T, C, K, 1, true);
            for (long r = 0; r < N; ++r)
                for (long h = 0; h < Hv; ++h)
                {
                    gates[r * 2 * Hv + h] = -std::exp(A[h]) * std::log1p(std::exp(ab[r * 2 * Hv + h] + dt[h]));
                    gates[r * 2 * Hv + Hv + h] = 1 / (1 + std::exp(-ab[r * 2 * Hv + Hv + h]));
                }
            const delta_rule_shape shape = { B, T, Hk, Dk, Hv, Dv,
                static_cast<float>(1.0 / std::sqrt(static_cast<double>(Dk))), true };
            const auto core = gated_delta_rule_reference(shape, qkv, gates);
            for (long r = 0; r < N; ++r)
                for (long h = 0; h < Hv; ++h)
                {
                    double ms = 0;
                    for (long d = 0; d < Dv; ++d) ms += core[r * V + h * Dv + d] * core[r * V + h * Dv + d];
                    ms = 1 / std::sqrt(ms / Dv + 1e-6);
                    for (long d = 0; d < Dv; ++d)
                    {
                        const double zz = z[r * V + h * Dv + d];
                        const double gate = GATE == delta_output_gate::sigmoid ? 1 / (1 + std::exp(-zz))
                            : zz / (1 + std::exp(-zz));
                        y[r * V + h * Dv + d] = core[r * V + h * Dv + d] * ms * (1 + nw[d]) * gate;
                    }
                }
            double s = 0;
            for (long r = 0; r < N; ++r)
                for (long e = 0; e < E; ++e)
                {
                    double v = 0;
                    for (long c = 0; c < V; ++c) v += y[r * V + c] * Wo[c * E + e];
                    s += v * rd[r * E + e];
                }
            return s;
        };
        double forward = 0;
        for (size_t i = 0; i < R.size(); ++i) forward += static_cast<double>(net.get_output().host()[i]) * R.host()[i];
        DLIB_TEST_MSG(std::abs(forward - f()) < 1e-4 * std::max(1.0, std::abs(forward)), forward << " " << f());
        const double ep = linear_attention_gradient_error(p, G.host(), f, 1e-6);
        const double ex = linear_attention_gradient_error(xd, DX.host(), f, 1e-6);
        DLIB_TEST_MSG(ep < 1e-3 && ex < 1e-3, ep << " " << ex);
    }

    void test_gated_deltanet()
    {
        print_spinner();
        check_gated_deltanet_against_reference<8, 2, 4, 4, 3, delta_output_gate::sigmoid>(2, 6, 1);
        check_gated_deltanet_against_reference<6, 1, 5, 1, 4, delta_output_gate::silu>(1, 5, 2);
        // More tokens than the checkpoint interval.
        check_gated_deltanet_against_reference<8, 2, 4, 4, 3, delta_output_gate::sigmoid>(1, 70, 3);

        // The prefill of a part of a sequence then the incremental steps give the whole sequence.
        using net_type = gated_deltanet<6, 1, 4, 2, 3, causal_conv1d<4, 2, true, input_tensor>>;
        net_type net;
        resizable_tensor x(2, 1, 7, 6), staged;
        tt::tensor_rand rnd(4);
        rnd.fill_gaussian(x);
        const std::vector<resizable_tensor> one(1, x);
        net.to_tensor(one.begin(), one.end(), staged);
        net.forward(x);
        const resizable_tensor whole = net.get_output();
        network_context::set_inference_mode(network_context::inference_mode::prefill);
        resizable_tensor part(2, 1, 4, 6);
        tt::copy_tensor(false, part, 0, 0, 0, x, 0, 0, 0, 1, 4, 6);
        net.forward(part);
        double err = 0;
        for (long b = 0; b < 2; ++b)
            for (long t = 0; t < 4; ++t)
                for (long c = 0; c < 6; ++c)
                    err = std::max<double>(err, std::abs(net.get_output().host()[(b * 4 + t) * 6 + c]
                        - whole.host()[(b * 7 + t) * 6 + c]));
        network_context::set_inference_mode(network_context::inference_mode::incremental);
        for (long t = 4; t < 7; ++t)
        {
            resizable_tensor step(2, 1, 1, 6);
            tt::copy_tensor(false, step, 0, 0, 0, x, 0, t, 0, 1, 1, 6);
            net.forward(step);
            for (long b = 0; b < 2; ++b)
                for (long c = 0; c < 6; ++c)
                    err = std::max<double>(err, std::abs(net.get_output().host()[b * 6 + c]
                        - whole.host()[(b * 7 + t) * 6 + c]));
        }
        network_context::set_inference_mode(network_context::inference_mode::training);
        DLIB_TEST_MSG(err < 1e-5, err);

        // A layer reads back what it wrote, and refuses another geometry.
        std::ostringstream out;
        serialize(net, out);
        net_type back;
        std::istringstream in(out.str());
        deserialize(back, in);
        back.to_tensor(one.begin(), one.end(), staged);
        back.forward(x);
        DLIB_TEST(max(abs(mat(back.get_output()) - mat(whole))) == 0);
        gated_deltanet_<6, 1, 4, 2, 3> written;
        gated_deltanet_<6, 1, 4, 1, 3> other;
        std::ostringstream o2;
        serialize(written, o2);
        std::istringstream i2(o2.str());
        bool refused = false;
        try { deserialize(other, i2); } catch (serialization_error&) { refused = true; }
        DLIB_TEST(refused);
    }

    // ------------------------------------------------------------------------------------

    /* The output of a Mamba-3 layer computed in double precision from its parameters, as
       tt::mamba3_step() describes it, the steps of the padding entering as zeros. */
    template <long E, long H, long P, long N, long R, long S>
    std::vector<double> mamba3_reference(const std::vector<double>& p, const std::vector<double>& x, long B, long T,
        const std::vector<long>& pads)
    {
        const long I = H * (2 * P + 3), D = 2 * R * N + S, O = H * P;
        const double* Win = p.data();
        const double* Wdyn = Win + E * I;
        const double* Wout = Wdyn + E * D;
        const double* gam = Wout + O * E;
        const double* bias = gam + 2 * N;
        const double* misc = bias + 2 * H * R * N;
        const double* mxz = misc + 2 * H;
        const double* mo = mxz + 2 * H * R * P;
        const double pi = 3.14159265358979323846;
        auto softplus = [](double v) { return v > 20 ? v : std::log1p(std::exp(v)); };
        std::vector<double> in(B * T * I, 0.0), dyn(B * T * D, 0.0), y(B * T * O, 0.0), out(B * T * E, 0.0);
        for (long b = 0; b < B; ++b)
            for (long t = pads.empty() ? 0 : pads[b]; t < T; ++t)
            {
                const double* row = x.data() + (b * T + t) * E;
                for (long c = 0; c < I; ++c)
                {
                    double v = 0;
                    for (long e = 0; e < E; ++e) v += row[e] * Win[e * I + c];
                    in[(b * T + t) * I + c] = v;
                }
                for (long c = 0; c < D; ++c)
                {
                    double v = 0;
                    for (long e = 0; e < E; ++e) v += row[e] * Wdyn[e * D + c];
                    dyn[(b * T + t) * D + c] = v;
                }
            }
        for (long b = 0; b < B; ++b)
            for (long h = 0; h < H; ++h)
            {
                std::vector<double> st(P * N, 0.0), angle(S, 0.0), kb(R * N, 0.0), xb(P, 0.0), k(R * N), q(R * N);
                const double* mx = mxz + h * 2 * R * P;
                const double* mz = mx + R * P;
                for (long t = 0; t < T; ++t)
                {
                    const double* head = in.data() + ((b * T + t) * H + h) * (2 * P + 3);
                    const double* tok = dyn.data() + (b * T + t) * D;
                    const double dt = softplus(head[2 * P] + misc[h]);
                    const double A = std::min(-softplus(head[2 * P + 1]), -1e-4);
                    const double w = 1 / (1 + std::exp(-head[2 * P + 2]));
                    const double al = std::exp(A * dt), be = (1 - w) * dt * al, ga = w * dt;
                    for (long i = 0; i < S; ++i) angle[i] += std::tanh(tok[2 * R * N + i]) * pi * dt;
                    for (long j = 0; j < 2 * R; ++j)
                    {
                        double ss = 0;
                        for (long n = 0; n < N; ++n) ss += tok[j * N + n] * tok[j * N + n];
                        const double sc = 1 / std::sqrt(ss / N + 1e-5);
                        double* v = j < R ? k.data() + j * N : q.data() + (j - R) * N;
                        for (long n = 0; n < N; ++n)
                            v[n] = tok[j * N + n] * sc * gam[(j < R ? 0 : N) + n] + bias[h * 2 * R * N + j * N + n];
                        for (long i = 0; i < S; ++i)
                        {
                            const double c = std::cos(angle[i]), sn = std::sin(angle[i]), a0 = v[i], b0 = v[i + N / 2];
                            v[i] = a0 * c - b0 * sn;
                            v[i + N / 2] = a0 * sn + b0 * c;
                        }
                    }
                    for (long pc = 0; pc < P; ++pc)
                    {
                        double* sp = st.data() + pc * N;
                        for (long n = 0; n < N; ++n)
                        {
                            sp[n] *= al;
                            for (long r = 0; r < R; ++r)
                                sp[n] += ga * head[P + pc] * mx[r * P + pc] * k[r * N + n]
                                    + be * xb[pc] * mx[r * P + pc] * kb[r * N + n];
                        }
                        double sum = 0;
                        for (long r = 0; r < R; ++r)
                        {
                            double yr = 0;
                            for (long n = 0; n < N; ++n) yr += sp[n] * q[r * N + n];
                            const double g = head[pc] * mz[r * P + pc];
                            sum += g / (1 + std::exp(-g)) * (yr + misc[H + h] * head[P + pc] * mx[r * P + pc])
                                * mo[(h * R + r) * P + pc];
                        }
                        y[(b * T + t) * O + h * P + pc] = sum;
                    }
                    kb = k;
                    for (long pc = 0; pc < P; ++pc) xb[pc] = head[P + pc];
                }
            }
        for (long r = 0; r < B * T; ++r)
            for (long e = 0; e < E; ++e)
            {
                double v = 0;
                for (long c = 0; c < O; ++c) v += y[r * O + c] * Wout[c * E + e];
                out[r * E + e] = v;
            }
        return out;
    }

    /* The forward pass of a Mamba-3 layer, in training and out of it, and its gradients, against
       the reference in double precision, with random constants. */
    // Gaussian values for a tensor of any size.
    void fill_normal(tensor& t, dlib::rand& rnd, float sd)
    {
        float* p = t.host();
        for (size_t i = 0; i < t.size(); ++i) p[i] = sd * static_cast<float>(rnd.get_random_gaussian());
    }

    template <long E, long H, long P, long N, long R, long S>
    void check_mamba3_against_reference(long B, long T, const std::vector<long>& pads, unsigned long seed,
        long interval)
    {
        using layer_type = mamba3_<E, H, P, N, R, S>;
        using net_type = add_layer<layer_type, input_tensor>;
        net_type net;
        net.layer_details() = layer_type(1e-5, interval);
        resizable_tensor x(B, 1, T, E), staged, Rg;
        dlib::rand rnd(seed);
        fill_normal(x, rnd, 1);
        const std::vector<resizable_tensor> one(1, x);
        net.to_tensor(one.begin(), one.end(), staged);
        if (!pads.empty()) network_context::set_padding_from_lengths(pads);
        net.forward(x);
        fill_normal(net.layer_details().get_layer_params(), rnd, 0.5f);
        net.forward(x);
        Rg.copy_size(net.get_output());
        fill_normal(Rg, rnd, 1);
        net.back_propagate_error(x, Rg);
        const resizable_tensor trained = net.get_output();
        const tensor& Pm = net.layer_details().get_layer_params();
        const resizable_tensor G = net.get_parameter_gradient();
        const resizable_tensor DX = net.get_final_data_gradient();
        std::vector<double> p(Pm.host(), Pm.host() + Pm.size()), xd(x.host(), x.host() + x.size());
        const std::vector<double> rd(Rg.host(), Rg.host() + Rg.size());
        auto f = [&]() {
            const auto out = mamba3_reference<E, H, P, N, R, S>(p, xd, B, T, pads);
            double v = 0;
            for (size_t i = 0; i < out.size(); ++i) v += out[i] * rd[i];
            return v;
        };
        double forward = 0;
        for (size_t i = 0; i < Rg.size(); ++i) forward += static_cast<double>(trained.host()[i]) * Rg.host()[i];
        DLIB_TEST_MSG(std::abs(forward - f()) < 1e-4 * std::max(1.0, std::abs(forward)), forward << " " << f());
        const double ep = linear_attention_gradient_error(p, G.host(), f, 1e-6);
        const double ex = linear_attention_gradient_error(xd, DX.host(), f, 1e-6);
        DLIB_TEST_MSG(ep < 1e-3 && ex < 1e-3, ep << " " << ex);
        // Out of training the sequences go through tt::mamba3_step().
        network_context::set_inference_mode(network_context::inference_mode::full);
        net.forward(x);
        const double gap = max(abs(mat(net.get_output()) - mat(trained)));
        DLIB_TEST_MSG(gap < 1e-4 * std::max<double>(1.0, max(abs(mat(trained)))), gap);
        network_context::set_inference_mode(network_context::inference_mode::training);
        network_context::clear_padding();
    }

    void test_mamba3_kernels()
    {
        print_spinner();
        // tt::mamba3_step() over a batch with checkpoints, against one sequence at a time, and its gradient.
        const long B = 3, T = 11, H = 2, P = 5, N = 8, R = 2, S = 2, chunk = 4;
        const long Z = H * S + H * P * N + H * R * N + H * P, C = (T + chunk - 1) / chunk;
        dlib::rand rnd(31);
        resizable_tensor in(B * T, H * (2 * P + 3)), dyn(B * T, 2 * R * N + S);
        resizable_tensor norms(1, 2 * N), bias(1, 2 * H * R * N), misc(1, 2 * H), mxz(1, 2 * H * R * P), mo(1, H * R * P);
        fill_normal(in, rnd, 0.7f);
        fill_normal(dyn, rnd, 0.7f);
        fill_normal(norms, rnd, 0.3f);
        fill_normal(bias, rnd, 0.3f);
        fill_normal(misc, rnd, 0.5f);
        fill_normal(mxz, rnd, 0.5f);
        fill_normal(mo, rnd, 0.5f);
        for (size_t i = 0; i < norms.size(); ++i) norms.host()[i] += 1;
        resizable_tensor out(B * T, H * P), state(B, Z), checkpoints;
        state = 0;
        tt::mamba3_step(out, state, checkpoints, chunk, in, dyn, norms, bias, misc, mxz, mo, 1e-5f);
        DLIB_TEST(checkpoints.num_samples() == B && checkpoints.k() == C && checkpoints.nr() == 1 && checkpoints.nc() == Z);

        // count rows of width values of t, from row first.
        auto rows_of = [](const tensor& t, long first, long count, long width)
        {
            resizable_tensor r(count, width);
            std::memcpy(r.host(), t.host() + first * width, sizeof(float) * r.size());
            return r;
        };
        const long IN = H * (2 * P + 3), DY = 2 * R * N + S, OUT = H * P;
        for (long b = 0; b < B; ++b)
        {
            // The whole sequence alone, and its first runs of tokens, from a state of zeros.
            resizable_tensor in_b = rows_of(in, b * T, T, IN), dyn_b = rows_of(dyn, b * T, T, DY);
            resizable_tensor out_b(T, H * P), state_b(1, Z);
            state_b = 0;
            tt::mamba3_step(out_b, state_b, in_b, dyn_b, norms, bias, misc, mxz, mo, 1e-5f);
            DLIB_TEST(max(abs(mat(out_b) - mat(rows_of(out, b * T, T, OUT)))) < 1e-6);
            DLIB_TEST(max(abs(mat(state_b) - mat(rows_of(state, b, 1, Z)))) < 1e-6);
            for (long c = 0; c < C; ++c)
            {
                resizable_tensor kept = rows_of(checkpoints, b * C + c, 1, Z);
                if (c == 0)
                {
                    DLIB_TEST(max(abs(mat(kept))) == 0);
                    continue;
                }
                resizable_tensor part_out(c * chunk, H * P), part_state(1, Z);
                part_state = 0;
                tt::mamba3_step(part_out, part_state, rows_of(in_b, 0, c * chunk, IN), rows_of(dyn_b, 0, c * chunk, DY),
                    norms, bias, misc, mxz, mo, 1e-5f);
                DLIB_TEST(max(abs(mat(part_state) - mat(kept))) < 1e-6);
            }
        }

        // The gradient: the kernels of the build against the loop of cpu_dlib.cpp.
        resizable_tensor g(B * T, H * P);
        fill_normal(g, rnd, 1.0f);
        resizable_tensor in_grad, dyn_grad, norms_grad, bias_grad, misc_grad, mxz_grad, mo_grad;
        in_grad.copy_size(in); dyn_grad.copy_size(dyn); norms_grad.copy_size(norms); bias_grad.copy_size(bias);
        misc_grad.copy_size(misc); mxz_grad.copy_size(mxz); mo_grad.copy_size(mo);
        tt::mamba3_step_gradient(in_grad, dyn_grad, norms_grad, bias_grad, misc_grad, mxz_grad, mo_grad, g, checkpoints,
            chunk, in, dyn, norms, bias, misc, mxz, mo, 1e-5f);
        resizable_tensor in_ref, dyn_ref, norms_ref, bias_ref, misc_ref, mxz_ref, mo_ref;
        in_ref.copy_size(in); dyn_ref.copy_size(dyn); norms_ref.copy_size(norms); bias_ref.copy_size(bias);
        misc_ref.copy_size(misc); mxz_ref.copy_size(mxz); mo_ref.copy_size(mo);
        resizable_tensor out_ref(B * T, H * P), state_ref(B, Z), checkpoints_ref;
        state_ref = 0;
        cpu::mamba3_step(out_ref, state_ref, checkpoints_ref, chunk, in, dyn, norms, bias, misc, mxz, mo, 1e-5f);
        DLIB_TEST(max(abs(mat(out_ref) - mat(out))) < 1e-4);
        DLIB_TEST(max(abs(mat(checkpoints_ref) - mat(checkpoints))) < 1e-4);
        cpu::mamba3_step_gradient(in_ref, dyn_ref, norms_ref, bias_ref, misc_ref, mxz_ref, mo_ref, g, checkpoints_ref,
            chunk, in, dyn, norms, bias, misc, mxz, mo, 1e-5f);
        auto close = [](const tensor& a, const tensor& b)
        {
            const double scale = std::max(1.0, static_cast<double>(max(abs(mat(b)))));
            return max(abs(mat(a) - mat(b))) / scale < 1e-4;
        };
        DLIB_TEST(close(in_grad, in_ref));
        DLIB_TEST(close(dyn_grad, dyn_ref));
        DLIB_TEST(close(norms_grad, norms_ref));
        DLIB_TEST(close(bias_grad, bias_ref));
        DLIB_TEST(close(misc_grad, misc_ref));
        DLIB_TEST(close(mxz_grad, mxz_ref));
        DLIB_TEST(close(mo_grad, mo_ref));
    }

    void test_mamba3()
    {
        print_spinner();
        check_mamba3_against_reference<6, 2, 3, 4, 2, 1>(2, 6, {}, 1, 4);
        check_mamba3_against_reference<5, 1, 2, 6, 1, 3>(1, 9, {}, 2, 2);
        check_mamba3_against_reference<4, 2, 2, 4, 1, 0>(1, 5, {}, 3, 32);
        // The steps of the padding, garbage in the input, take no part in the output or the gradients.
        check_mamba3_against_reference<6, 2, 3, 4, 2, 2>(2, 7, { 3, 0 }, 4, 3);
        // A padded sequence gives, on its real steps, what the same steps give alone.
        using layer_type = mamba3_<6, 2, 3, 4, 2, 2>;
        using net_type = add_layer<layer_type, input_tensor>;
        net_type net;
        resizable_tensor x(1, 1, 7, 6), cropped(1, 1, 4, 6), staged, Rg(1, 1, 7, 6), Rc(1, 1, 4, 6);
        dlib::rand rnd(5);
        fill_normal(x, rnd, 1);
        fill_normal(Rg, rnd, 1);
        tt::copy_tensor(false, cropped, 0, 0, 0, x, 0, 3, 0, 1, 4, 6);
        tt::copy_tensor(false, Rc, 0, 0, 0, Rg, 0, 3, 0, 1, 4, 6);
        const std::vector<resizable_tensor> one(1, x);
        net.to_tensor(one.begin(), one.end(), staged);
        net.forward(cropped);
        fill_normal(net.layer_details().get_layer_params(), rnd, 0.5f);
        net.forward(cropped);
        net.back_propagate_error(cropped, Rc);
        const resizable_tensor alone = net.get_output();
        const resizable_tensor alone_grad = net.get_parameter_gradient();
        network_context::set_padding_from_lengths({ 3 });
        net.forward(x);
        net.back_propagate_error(x, Rg);
        double err = 0;
        for (long t = 0; t < 7; ++t)
            for (long c = 0; c < 6; ++c)
                err = std::max<double>(err, std::abs(net.get_output().host()[t * 6 + c]
                    - (t < 3 ? 0.0f : alone.host()[(t - 3) * 6 + c])));
        DLIB_TEST_MSG(err < 1e-5, err);
        const double gerr = max(abs(mat(net.get_parameter_gradient()) - mat(alone_grad)));
        DLIB_TEST_MSG(gerr < 1e-4 * std::max<double>(1.0, max(abs(mat(alone_grad)))), gerr);
        const resizable_tensor dx = net.get_final_data_gradient();
        DLIB_TEST(max(abs(subm(mat(dx), 0, 0, 1, 18))) == 0);
        network_context::set_inference_mode(network_context::inference_mode::full);
        net.forward(x);
        err = 0;
        for (long t = 3; t < 7; ++t)
            for (long c = 0; c < 6; ++c)
                err = std::max<double>(err, std::abs(net.get_output().host()[t * 6 + c] - alone.host()[(t - 3) * 6 + c]));
        DLIB_TEST_MSG(err < 1e-5, err);
        network_context::clear_padding();

        // The prefill of a part of a sequence then the incremental steps give the whole sequence.
        resizable_tensor y(2, 1, 7, 6);
        fill_normal(y, rnd, 1);
        network_context::set_inference_mode(network_context::inference_mode::training);
        net.forward(y);
        const resizable_tensor whole = net.get_output();
        network_context::set_inference_mode(network_context::inference_mode::prefill);
        resizable_tensor part(2, 1, 4, 6);
        tt::copy_tensor(false, part, 0, 0, 0, y, 0, 0, 0, 1, 4, 6);
        net.forward(part);
        err = 0;
        for (long b = 0; b < 2; ++b)
            for (long t = 0; t < 4; ++t)
                for (long c = 0; c < 6; ++c)
                    err = std::max<double>(err, std::abs(net.get_output().host()[(b * 4 + t) * 6 + c]
                        - whole.host()[(b * 7 + t) * 6 + c]));
        network_context::set_inference_mode(network_context::inference_mode::incremental);
        for (long t = 4; t < 7; ++t)
        {
            resizable_tensor step(2, 1, 1, 6);
            tt::copy_tensor(false, step, 0, 0, 0, y, 0, t, 0, 1, 1, 6);
            net.forward(step);
            for (long b = 0; b < 2; ++b)
                for (long c = 0; c < 6; ++c)
                    err = std::max<double>(err, std::abs(net.get_output().host()[b * 6 + c]
                        - whole.host()[(b * 7 + t) * 6 + c]));
        }
        network_context::set_inference_mode(network_context::inference_mode::training);
        DLIB_TEST_MSG(err < 1e-5, err);

        // A layer reads back what it wrote, and refuses another geometry.
        std::ostringstream out;
        serialize(net, out);
        net_type back;
        std::istringstream in(out.str());
        deserialize(back, in);
        back.forward(y);
        DLIB_TEST(max(abs(mat(back.get_output()) - mat(whole))) == 0);
        mamba3_<6, 2, 3, 4, 2, 2> written;
        mamba3_<6, 2, 3, 4, 1, 2> other;
        std::ostringstream o2;
        serialize(written, o2);
        std::istringstream i2(o2.str());
        bool refused = false;
        try { deserialize(other, i2); } catch (serialization_error&) { refused = true; }
        DLIB_TEST(refused);
    }

    // ------------------------------------------------------------------------------------

    template <typename SUBNET> using hyper_test_block = linear_no_bias<6, silu<linear_no_bias<6, SUBNET>>>;

    void test_hyper_connections()
    {
        print_spinner();
        using net_type = hyper_merge<3, 4, hyper_block<3, 4, hyper_test_block, hyper_block<3, 4, hyper_test_block,
            hyper_expand<3, input_tensor>>>>;
        net_type net;
        resizable_tensor x(2, 1, 5, 6), staged, R;
        tt::tensor_rand rnd(3);
        rnd.fill_gaussian(x);
        const std::vector<resizable_tensor> one(1, x);
        net.to_tensor(one.begin(), one.end(), staged);
        net.forward(x);
        R.copy_size(net.get_output());
        rnd.fill_gaussian(R);
        net.back_propagate_error(x, R);
        const resizable_tensor dx = net.get_final_data_gradient();
        std::vector<resizable_tensor> grads;
        visit_layer_parameter_gradients(net, [&](size_t, tensor& g) { grads.emplace_back(); grads.back() = g; });
        auto f = [&](const resizable_tensor& in) {
            net.forward(in);
            return static_cast<double>(dot(net.get_output(), R));
        };
        // Central differences in single precision, with steps the outputs of the layers resolve.
        const float h = 1e-2f;
        double worst = 0, scale = 0;
        resizable_tensor xp = x;
        for (size_t i = 0; i < x.size(); i += 3)
        {
            const float keep = xp.host()[i];
            xp.host()[i] = keep + h;
            const double fp = f(xp);
            xp.host()[i] = keep - h;
            const double fm = f(xp);
            xp.host()[i] = keep;
            const double num = (fp - fm) / (2 * h);
            worst = std::max(worst, std::abs(num - dx.host()[i]));
            scale = std::max(scale, std::abs(num));
        }
        size_t which = 0;
        visit_layer_parameters(net, [&](size_t, tensor& p) {
            const resizable_tensor& g = grads[which++];
            if (p.size() == 0 || g.size() != p.size()) return;
            for (size_t i = 0; i < p.size(); i += 5)
            {
                const float keep = p.host()[i];
                p.host()[i] = keep + h;
                const double fp = f(x);
                p.host()[i] = keep - h;
                const double fm = f(x);
                p.host()[i] = keep;
                const double num = (fp - fm) / (2 * h);
                worst = std::max(worst, std::abs(num - g.host()[i]));
                scale = std::max(scale, std::abs(num));
            }
        });
        DLIB_TEST_MSG(worst < 2e-2 * std::max(1.0, scale), worst << " " << scale);

        net.forward(x);
        const resizable_tensor first = net.get_output();
        std::ostringstream out;
        serialize(net, out);
        net_type back;
        std::istringstream in(out.str());
        deserialize(back, in);
        back.to_tensor(one.begin(), one.end(), staged);
        back.forward(x);
        DLIB_TEST(max(abs(mat(back.get_output()) - mat(first))) == 0);
    }

    template <typename SUBNET> using ple_tokens = add_tag_layer<4411, SUBNET>;
    template <typename SUBNET> using gate_input = add_tag_layer<4412, SUBNET>;

    // The largest difference between the gradients of a network and the central differences of the dot product
    // of its output with R, over its parameters, one in every step, with steps of h.
    template <typename NET, typename INPUT>
    double central_difference_error(NET& net, const INPUT& in, const resizable_tensor& R, size_t step, float h,
        double& scale)
    {
        net.back_propagate_error(in, R);
        std::vector<resizable_tensor> grads;
        visit_layer_parameter_gradients(net, [&](size_t, tensor& g) { grads.emplace_back(); grads.back() = g; });
        auto f = [&]() {
            net.forward(in);
            return static_cast<double>(dot(net.get_output(), R));
        };
        double worst = 0;
        size_t which = 0;
        visit_layer_parameters(net, [&](size_t, tensor& p) {
            const resizable_tensor& g = grads[which++];
            if (p.size() == 0 || g.size() != p.size()) return;
            for (size_t i = 0; i < p.size(); i += step)
            {
                const float keep = p.host()[i];
                double num[2];
                for (int k = 0; k < 2; ++k)
                {
                    const float d = k == 0 ? h : h / 2;
                    p.host()[i] = keep + d;
                    const double fp = f();
                    p.host()[i] = keep - d;
                    const double fm = f();
                    num[k] = (fp - fm) / (2 * d);
                }
                p.host()[i] = keep;
                // A step that crosses a kink, such as that of a signed square root at 0, gives two slopes apart.
                if (std::abs(num[0] - num[1]) > 1e-2 * std::max(1.0, std::abs(num[1]))) continue;
                worst = std::max(worst, std::abs(num[1] - g.host()[i]));
                scale = std::max(scale, std::abs(num[1]));
            }
        });
        return worst;
    }

    void test_ngram_embeddings()
    {
        print_spinner();
        // The hash of Qwen4-35B-A3B, as its GGUF files give it.
        {
            std::vector<uint64_t> m, sizes, offsets;
            impl::ngram_hash_tables(248320, 3, 8, 10000000, 0, 1234, m, sizes, offsets);
            DLIB_TEST(m.size() == 3 && m[0] == 23703573157769ull && m[1] == 20109073645365ull
                && m[2] == 8052911324071ull);
            const uint64_t expected[16] = { 10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169,
                10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339 };
            DLIB_TEST(sizes.size() == 16 && offsets.size() == 16);
            uint64_t total = 0;
            for (size_t h = 0; h < 16; ++h)
            {
                DLIB_TEST(sizes[h] == expected[h] && offsets[h] == total);
                total += sizes[h];
            }
        }

        // The tokens projected into two streams, then the per-layer embeddings, the end of text being token 5.
        using ple_layer = ngram_embeddings_<2, 3, 2, 4, 4, ple_tokens>;
        using net_type = ngram_embeddings<2, 3, 2, 4, 4, ple_tokens, hyper_expand<2, linear_no_bias<8,
            ple_tokens<input<matrix<int, 0, 1>>>>>>;
        net_type net(ple_layer(16, 5, 11));
        DLIB_TEST(net.layer_details().table_rows() == 11 + 13 + 17 + 19);
        std::vector<matrix<int, 0, 1>> samples(2);
        samples[0] = { 1, 2, 3, 5, 4, 4, 2, 7, 8, 1 };
        samples[1] = { 9, 9, 5, 5, 1, 0, 3, 6, 2, 2 };
        resizable_tensor x;
        net.to_tensor(samples.begin(), samples.end(), x);
        net.forward(x);
        resizable_tensor R;
        R.copy_size(net.get_output());
        tt::tensor_rand rnd(5);
        rnd.fill_gaussian(R);
        double scale = 0;
        // Steps of 1e-3: the norms of the keys make the output steep along the small values of the table.
        const double worst = central_difference_error(net, x, R, 3, 1e-3f, scale);
        DLIB_TEST_MSG(worst < 1e-2 * std::max(1.0, scale), worst << " " << scale);

        /*
            An end of text cuts the n-grams: the third step of 3 5 4 and of 7 5 4 reads the n-grams 4 5 and 4 5 5
            in both, and its convolution no earlier step, so that both give the same output, which 3 6 4 does not.
        */
        {
            auto third = [&](const matrix<int, 0, 1>& tokens) {
                std::vector<matrix<int, 0, 1>> one_sample(1, tokens);
                net.to_tensor(one_sample.begin(), one_sample.end(), x);
                net.forward(x);
                matrix<float> step(16, 1);
                for (long c = 0; c < 16; ++c) step(c) = net.get_output().host()[2 * 16 + c];
                return step;
            };
            const matrix<float> a = third({ 3, 5, 4 }), b = third({ 7, 5, 4 }), c = third({ 3, 6, 4 });
            DLIB_TEST(max(abs(a - b)) == 0);
            DLIB_TEST(max(abs(a - c)) > 1e-6);
        }

        // The prefill then the incremental steps give the whole sequence.
        {
            std::vector<matrix<int, 0, 1>> whole_seq(1, samples[0]);
            net.to_tensor(whole_seq.begin(), whole_seq.end(), x);
            network_context::set_inference_mode(network_context::inference_mode::full);
            net.forward(x);
            const resizable_tensor whole = net.get_output();
            network_context::set_inference_mode(network_context::inference_mode::prefill);
            // The first six tokens, then the four others one by one.
            std::vector<matrix<int, 0, 1>> part(1, rowm(samples[0], range(0, 5)));
            net.to_tensor(part.begin(), part.end(), x);
            net.forward(x);
            double err = 0;
            for (long i = 0; i < 6 * 16; ++i)
                err = std::max<double>(err, std::abs(net.get_output().host()[i] - whole.host()[i]));
            network_context::set_inference_mode(network_context::inference_mode::incremental);
            for (long t = 6; t < 10; ++t)
            {
                std::vector<matrix<int, 0, 1>> step(1, rowm(samples[0], range(t, t)));
                net.to_tensor(step.begin(), step.end(), x);
                net.forward(x);
                for (long c = 0; c < 16; ++c)
                    err = std::max<double>(err, std::abs(net.get_output().host()[c] - whole.host()[t * 16 + c]));
            }
            network_context::set_inference_mode(network_context::inference_mode::training);
            DLIB_TEST_MSG(err < 1e-5, err);
        }

        // A copy through serialization gives the same outputs; another geometry is refused.
        {
            net.to_tensor(samples.begin(), samples.end(), x);
            net.forward(x);
            const resizable_tensor first = net.get_output();
            std::ostringstream out;
            serialize(net, out);
            net_type back;
            std::istringstream in(out.str());
            deserialize(back, in);
            back.forward(x);
            DLIB_TEST(max(abs(mat(back.get_output()) - mat(first))) == 0);
            DLIB_TEST(back.layer_details().get_eos_id() == 5 && back.layer_details().table_rows() == 60);
            ngram_embeddings<2, 3, 1, 4, 4, ple_tokens, hyper_expand<2, linear_no_bias<8,
                ple_tokens<input<matrix<int, 0, 1>>>>>> other;
            std::istringstream again(out.str());
            bool refused = false;
            try { deserialize(other, again); } catch (serialization_error&) { refused = true; }
            DLIB_TEST(refused);
        }
    }

    void test_sigmoid_gate()
    {
        print_spinner();
        // A gated branch beside the input: out = x + sigmoid(x*w) * silu(x*W).
        using net_type = add_prev<gate_input, sigmoid_gate<gate_input, silu<linear_no_bias<6, gate_input<
            linear_no_bias<6, input_tensor>>>>>>;
        net_type net;
        resizable_tensor x(2, 1, 5, 4), staged;
        tt::tensor_rand rnd(11);
        rnd.fill_gaussian(x);
        const std::vector<resizable_tensor> one(1, x);
        net.to_tensor(one.begin(), one.end(), staged);
        net.forward(x);
        resizable_tensor R;
        R.copy_size(net.get_output());
        rnd.fill_gaussian(R);
        double scale = 0;
        const double worst = central_difference_error(net, x, R, 1, 1e-2f, scale);
        DLIB_TEST_MSG(worst < 1e-2 * std::max(1.0, scale), worst << " " << scale);
        // Each row is the branch weighed by the sigmoid of the product of the tagged row with the weights.
        net.forward(x);
        const tensor& w = layer<1>(net).layer_details().get_layer_params();
        const tensor& in = layer<gate_input>(net).get_output();
        const tensor& branch = layer<2>(net).get_output();
        const tensor& out = layer<1>(net).get_output();
        double gap = 0;
        for (long r = 0; r < 10; ++r)
        {
            double z = 0;
            for (long c = 0; c < 6; ++c) z += in.host()[r * 6 + c] * w.host()[c];
            const double g = 1 / (1 + std::exp(-z));
            for (long c = 0; c < 6; ++c)
                gap = std::max(gap, std::abs(g * branch.host()[r * 6 + c] - out.host()[r * 6 + c]));
        }
        DLIB_TEST_MSG(gap < 1e-5, gap);
        std::ostringstream o;
        serialize(net, o);
        net_type back;
        std::istringstream i(o.str());
        deserialize(back, i);
        back.forward(x);
        DLIB_TEST(max(abs(mat(back.get_output()) - mat(net.get_output()))) == 0);
    }

    void test_gated_attention()
    {
        print_spinner();
        {
            gqa_attention_<16, 2, 1, 8, true, true, true, 4> l;
            auto res = test_layer(l, dlib::timpl::test_layer_params({ 0, 1, 0, 16 }));
            DLIB_TEST_MSG(res, res);
        }
        {
            gqa_attention_<16, 4, 2, 4, false, true, true> l;
            auto res = test_layer(l, dlib::timpl::test_layer_params({ 0, 1, 0, 16 }));
            DLIB_TEST_MSG(res, res);
        }
        // The rotary embedding of a head turns its first values only, the others keep theirs.
        {
            gqa_attention_<16, 2, 1, 8, false, true, false, 4> partial;
            gqa_attention_<16, 2, 1, 8, false, true, false, 0> whole;
            DLIB_TEST(std::abs(partial.get_rope_cos_probe(3, 1) - std::cos(3.0 * std::pow(10000.0, -2.0 / 4))) < 1e-5);
            DLIB_TEST(partial.get_rope_cos_probe(3, 2) == 1.0f && partial.get_rope_cos_probe(3, 3) == 1.0f);
            DLIB_TEST(std::abs(whole.get_rope_cos_probe(3, 1) - std::cos(3.0 * std::pow(10000.0, -2.0 / 8))) < 1e-5);
        }
        // The prefill then the incremental steps of the gated attention give the whole sequence.
        {
            using net_type = gated_gqa_attention<16, 2, 1, 8, 4, input_tensor>;
            net_type net;
            resizable_tensor x(1, 1, 6, 16), staged;
            tt::tensor_rand rnd(8);
            rnd.fill_gaussian(x);
            const std::vector<resizable_tensor> one(1, x);
            net.to_tensor(one.begin(), one.end(), staged);
            network_context::set_inference_mode(network_context::inference_mode::full);
            net.forward(x);
            const resizable_tensor whole = net.get_output();
            // A cache that holds the whole sequence, which a shorter one would slide.
            network_context::set_kv_cache_capacity(16);
            network_context::set_inference_mode(network_context::inference_mode::prefill);
            resizable_tensor part(1, 1, 4, 16);
            tt::copy_tensor(false, part, 0, 0, 0, x, 0, 0, 0, 1, 4, 16);
            net.forward(part);
            double err = 0;
            for (long i = 0; i < 4 * 16; ++i)
                err = std::max<double>(err, std::abs(net.get_output().host()[i] - whole.host()[i]));
            network_context::set_inference_mode(network_context::inference_mode::incremental);
            for (long t = 4; t < 6; ++t)
            {
                resizable_tensor step(1, 1, 1, 16);
                tt::copy_tensor(false, step, 0, 0, 0, x, 0, t, 0, 1, 1, 16);
                net.forward(step);
                for (long c = 0; c < 16; ++c)
                    err = std::max<double>(err, std::abs(net.get_output().host()[c] - whole.host()[t * 16 + c]));
            }
            network_context::set_inference_mode(network_context::inference_mode::training);
            network_context::set_kv_cache_capacity(0);
            DLIB_TEST_MSG(err < 1e-4, err);

            std::ostringstream out;
            serialize(net, out);
            net_type back;
            std::istringstream in(out.str());
            deserialize(back, in);
            DLIB_TEST(back.layer_details().get_layer_params().size() == net.layer_details().get_layer_params().size());
            // A layer without the gate refuses the parameters of one with it.
            gqa_attention<16, 2, 1, 8, input_tensor, true> plain;
            std::istringstream again(out.str());
            bool refused = false;
            try { deserialize(plain, again); } catch (serialization_error&) { refused = true; }
            DLIB_TEST(refused);
        }
    }

    // ------------------------------------------------------------------------------------

    // The values of a tensor in double precision.
    std::vector<double> doubles_of(const tensor& t)
    {
        return std::vector<double>(t.host(), t.host() + t.size());
    }

    // A tensor holding the values of a vector, in the shape asked for.
    void assign_doubles(tensor& t, const std::vector<double>& v)
    {
        DLIB_CASSERT(t.size() == v.size());
        float* p = t.host();
        for (size_t i = 0; i < v.size(); ++i) p[i] = static_cast<float>(v[i]);
    }

    double dot_doubles(const std::vector<double>& a, const std::vector<double>& b)
    {
        double v = 0;
        for (size_t i = 0; i < a.size(); ++i) v += a[i] * b[i];
        return v;
    }

    // The rows of the geodesic update in double precision, as tt::geodesic_update() describes them.
    std::vector<double> geodesic_reference(std::vector<double> x, const std::vector<double>& g, long nc, double scale,
        double bias, long depth)
    {
        const double quarter = 0.78539816339744830962;
        for (size_t r = 0; r < x.size() / nc; ++r)
        {
            double* xr = x.data() + r * nc;
            const double* gr = g.data() + r * nc;
            double xx = 0, xg = 0;
            for (long i = 0; i < nc; ++i) { xx += xr[i] * xr[i]; xg += xr[i] * gr[i]; }
            const double along = xg / std::max(xx, 1e-12);
            double tt = 0;
            for (long i = 0; i < nc; ++i) tt += (gr[i] - along * xr[i]) * (gr[i] - along * xr[i]);
            const double norm = std::max(std::sqrt(tt), 1e-8), radius = std::max(std::sqrt(xx), 1e-6);
            double theta = std::min(norm / radius, quarter);
            theta = std::min((theta * scale + bias) / depth, quarter);
            const double c = std::cos(theta), s = std::sin(theta) * radius / norm;
            std::vector<double> o(nc);
            for (long i = 0; i < nc; ++i) o[i] = xr[i] * c + (gr[i] - along * xr[i]) * s;
            std::copy(o.begin(), o.end(), xr);
        }
        return x;
    }

    void test_hybrid_training_tools()
    {
        print_spinner();
        dlib::rand rnd(31);
        const double h = 1e-6;

        // The geodesic update: its gradients against central differences, in double precision.
        {
            const long rows = 4, nc = 7;
            resizable_tensor x(rows, 1, 1, nc), g(rows, 1, 1, nc), gi(rows, 1, 1, nc), dx(rows, 1, 1, nc), dg(rows, 1, 1, nc), p(2), dp(2);
            fill_normal(x, rnd, 1);
            fill_normal(g, rnd, 0.6f);
            fill_normal(gi, rnd, 1);
            p.host()[0] = 0.8f;
            p.host()[1] = 0.05f;
            dx = 0;
            dg = 0;
            tt::geodesic_update_gradient(dx, dg, dp, gi, x, g, p, 3);
            std::vector<double> xd = doubles_of(x), gd = doubles_of(g), pd = doubles_of(p);
            const std::vector<double> gid = doubles_of(gi);
            auto f = [&]() { return dot_doubles(gid, geodesic_reference(xd, gd, nc, pd[0], pd[1], 3)); };
            const double ex = linear_attention_gradient_error(xd, dx.host(), f, h);
            const double eg = linear_attention_gradient_error(gd, dg.host(), f, h);
            const double ep = linear_attention_gradient_error(pd, dp.host(), f, h);
            DLIB_TEST_MSG(ex < 1e-3 && eg < 1e-3 && ep < 1e-3, ex << " " << eg << " " << ep);
            // The form that reads its scale and bias from a tensor gives what the other gives.
            resizable_tensor a = x, b = x;
            tt::geodesic_update(a, g, p, 3);
            tt::geodesic_update(b, g, p.host()[0], p.host()[1], 3);
            DLIB_TEST(max(abs(mat(a) - mat(b))) < 1e-6);
        }

        // The tensor products of the keys and the values.
        {
            const long n = 3, heads = 2, rank = 3, w = 4;
            resizable_tensor a(n, heads * rank), b(n, rank * w), out(n, heads * w), gi(n, heads * w), da, db;
            fill_normal(a, rnd, 1);
            fill_normal(b, rnd, 1);
            fill_normal(gi, rnd, 1);
            tt::tensor_products(out, a, b, heads, rank, 0.5f);
            da.copy_size(a);
            db.copy_size(b);
            tt::tensor_products_gradient(da, db, gi, a, b, heads, rank, 0.5f);
            std::vector<double> ad = doubles_of(a), bd = doubles_of(b);
            const std::vector<double> gid = doubles_of(gi);
            auto products = [&]() {
                std::vector<double> o(n * heads * w, 0.0);
                for (long r = 0; r < n; ++r)
                    for (long hh = 0; hh < heads; ++hh)
                        for (long e = 0; e < w; ++e)
                            for (long j = 0; j < rank; ++j)
                                o[(r * heads + hh) * w + e] += 0.5 * ad[(r * heads + hh) * rank + j] * bd[(r * rank + j) * w + e];
                return o;
            };
            const std::vector<double> want = products();
            double err = 0;
            for (size_t i = 0; i < want.size(); ++i) err = std::max(err, std::abs(want[i] - out.host()[i]));
            DLIB_TEST_MSG(err < 1e-5, err);
            auto f = [&]() { return dot_doubles(gid, products()); };
            DLIB_TEST(linear_attention_gradient_error(ad, da.host(), f, h) < 1e-3);
            DLIB_TEST(linear_attention_gradient_error(bd, db.host(), f, h) < 1e-3);
        }

        // The token shift, with a padded sequence.
        {
            const long B = 2, T = 5, G = 2, w = 3;
            resizable_tensor raw(B, 1, T, G * w), alpha(B, 1, T, G), starts(B), out, gi(B, 1, T, G * w), dr, da;
            fill_normal(raw, rnd, 1);
            fill_normal(gi, rnd, 1);
            for (size_t i = 0; i < alpha.size(); ++i) alpha.host()[i] = rnd.get_random_float();
            starts.host()[0] = 0;
            starts.host()[1] = 2;
            out.copy_size(raw);
            tt::token_shift(out, raw, alpha, starts);
            dr.copy_size(raw);
            da.copy_size(alpha);
            tt::token_shift_gradient(dr, da, gi, raw, alpha, starts);
            std::vector<double> rd = doubles_of(raw), ad = doubles_of(alpha);
            const std::vector<double> gid = doubles_of(gi);
            auto shifted = [&]() {
                std::vector<double> o = rd;
                for (long b = 0; b < B; ++b)
                    for (long t = static_cast<long>(starts.host()[b]) + 1; t < T; ++t)
                        for (long hh = 0; hh < G; ++hh)
                            for (long e = 0; e < w; ++e)
                            {
                                const double al = ad[(b * T + t) * G + hh];
                                const size_t at = (b * T + t) * G * w + hh * w + e;
                                o[at] = al * rd[at - G * w] + (1 - al) * rd[at];
                            }
                return o;
            };
            const std::vector<double> want = shifted();
            double err = 0;
            for (size_t i = 0; i < want.size(); ++i) err = std::max(err, std::abs(want[i] - out.host()[i]));
            DLIB_TEST_MSG(err < 1e-6, err);
            auto f = [&]() { return dot_doubles(gid, shifted()); };
            DLIB_TEST(linear_attention_gradient_error(rd, dr.host(), f, h) < 1e-3);
            DLIB_TEST(linear_attention_gradient_error(ad, da.host(), f, h) < 1e-3);
        }

        // The scale of the queries by a factor of their head and of their row.
        {
            const long B = 2, H = 3, T = 4, w = 2;
            resizable_tensor src(B, H, T, w), hs(H), rs(B * T), dest, gi(B, H, T, w), ds, dh;
            fill_normal(src, rnd, 1);
            fill_normal(hs, rnd, 1);
            fill_normal(rs, rnd, 1);
            fill_normal(gi, rnd, 1);
            dest.copy_size(src);
            tt::scale_head_rows(dest, src, hs, rs);
            ds.copy_size(src);
            dh.copy_size(hs);
            tt::scale_head_rows_gradient(ds, dh, gi, src, hs, rs);
            std::vector<double> sd = doubles_of(src), hd = doubles_of(hs);
            const std::vector<double> rd = doubles_of(rs), gid = doubles_of(gi);
            auto scaled = [&]() {
                std::vector<double> o(sd.size());
                for (long b = 0; b < B; ++b)
                    for (long hh = 0; hh < H; ++hh)
                        for (long t = 0; t < T; ++t)
                            for (long e = 0; e < w; ++e)
                            {
                                const size_t at = ((b * H + hh) * T + t) * w + e;
                                o[at] = sd[at] * hd[hh] * rd[b * T + t];
                            }
                return o;
            };
            const std::vector<double> want = scaled();
            double err = 0;
            for (size_t i = 0; i < want.size(); ++i) err = std::max(err, std::abs(want[i] - dest.host()[i]));
            DLIB_TEST_MSG(err < 1e-5, err);
            auto f = [&]() { return dot_doubles(gid, scaled()); };
            DLIB_TEST(linear_attention_gradient_error(sd, ds.host(), f, h) < 1e-3);
            DLIB_TEST(linear_attention_gradient_error(hd, dh.host(), f, h) < 1e-3);
            // In place, as the layers call it.
            resizable_tensor inplace = src;
            tt::scale_head_rows(inplace, inplace, hs, rs);
            DLIB_TEST(max(abs(mat(inplace) - mat(dest))) < 1e-6);
        }

        // The differential heads: groups of three heads, the last one reading the noise.
        {
            const long B = 2, G = 2, group = 3, T = 3, w = 2;
            resizable_tensor heads(B, G * group, T, w), lambda(B, 1, T, G), dest(B, G * (group - 1), T, w);
            resizable_tensor gi(B, G * (group - 1), T, w), dhd, dl;
            fill_normal(heads, rnd, 1);
            fill_normal(gi, rnd, 1);
            for (size_t i = 0; i < lambda.size(); ++i) lambda.host()[i] = rnd.get_random_float();
            tt::differential_heads(dest, heads, lambda, group);
            dhd.copy_size(heads);
            dl.copy_size(lambda);
            tt::differential_heads_gradient(dhd, dl, gi, heads, lambda, group);
            std::vector<double> hd = doubles_of(heads), ld = doubles_of(lambda);
            const std::vector<double> gid = doubles_of(gi);
            auto differences = [&]() {
                std::vector<double> o(B * G * (group - 1) * T * w);
                for (long b = 0; b < B; ++b)
                    for (long g = 0; g < G; ++g)
                        for (long i = 0; i < group - 1; ++i)
                            for (long t = 0; t < T; ++t)
                                for (long e = 0; e < w; ++e)
                                    o[(((b * G + g) * (group - 1) + i) * T + t) * w + e] =
                                        hd[(((b * G + g) * group + i) * T + t) * w + e]
                                        - ld[(b * T + t) * G + g] * hd[(((b * G + g) * group + group - 1) * T + t) * w + e];
                return o;
            };
            const std::vector<double> want = differences();
            double err = 0;
            for (size_t i = 0; i < want.size(); ++i) err = std::max(err, std::abs(want[i] - dest.host()[i]));
            DLIB_TEST_MSG(err < 1e-6, err);
            auto f = [&]() { return dot_doubles(gid, differences()); };
            DLIB_TEST(linear_attention_gradient_error(hd, dhd.host(), f, h) < 1e-3);
            DLIB_TEST(linear_attention_gradient_error(ld, dl.host(), f, h) < 1e-3);
        }

        // The choice of the experts from their scores, its gradient, and the rows it moves.
        {
            const long n = 5, E = 6, K = 2;
            resizable_tensor logits(n, E), scores, bias(E), picks(n * K), weights(n * K), picks2(n * K), weights2(n * K);
            fill_normal(logits, rnd, 2);
            fill_normal(bias, rnd, 0.1f);
            scores.copy_size(logits);
            tt::sigmoid(scores, logits);
            tt::expert_select(picks, weights, scores, bias, K, true, 1.5f);
            tt::expert_routes(picks2, weights2, logits, bias, K, true, 1.5f);
            DLIB_TEST(max(abs(mat(picks) - mat(picks2))) == 0);
            DLIB_TEST(max(abs(mat(weights) - mat(weights2))) < 1e-6);
            resizable_tensor gw(n * K), balance(E), ds;
            fill_normal(gw, rnd, 1);
            fill_normal(balance, rnd, 0.01f);
            ds.copy_size(scores);
            tt::expert_select_gradient(ds, gw, scores, picks, balance, true, 1.5f);
            std::vector<double> sd = doubles_of(scores);
            const std::vector<double> gwd = doubles_of(gw), bd = doubles_of(balance);
            std::vector<int32_t> chosen(n * K);
            std::memcpy(chosen.data(), picks.host(), sizeof(int32_t) * chosen.size());
            // The choice held as it is, the weights and the balance as functions of the scores.
            auto f = [&]() {
                double v = 0;
                for (long t = 0; t < n; ++t)
                {
                    double sum = 0;
                    for (long k = 0; k < K; ++k) sum += sd[t * E + chosen[t * K + k]];
                    for (long k = 0; k < K; ++k) v += gwd[t * K + k] * 1.5 * sd[t * E + chosen[t * K + k]] / (sum + 1e-20);
                    for (long e = 0; e < E; ++e) v += bd[e] * sd[t * E + e];
                }
                return v;
            };
            DLIB_TEST(linear_attention_gradient_error(sd, ds.host(), f, h) < 1e-3);

            const long w = 3;
            resizable_tensor src(n, w), gathered(n * K, w), back(n, w), index(n * K);
            fill_normal(src, rnd, 1);
            for (long j = 0; j < n * K; ++j)
            {
                const int32_t r = static_cast<int32_t>((j * 3) % n);
                std::memcpy(index.host() + j, &r, sizeof(r));
            }
            tt::gather_rows(gathered, src, index);
            back = 0;
            tt::scatter_add_rows(back, gathered, index);
            double err = 0;
            for (long j = 0; j < n * K; ++j)
                for (long i = 0; i < w; ++i)
                    err = std::max<double>(err, std::abs(gathered.host()[j * w + i] - src.host()[((j * 3) % n) * w + i]));
            DLIB_TEST(err == 0);
            for (long r = 0; r < n; ++r)
            {
                long count = 0;
                for (long j = 0; j < n * K; ++j) count += (j * 3) % n == r;
                for (long i = 0; i < w; ++i)
                    err = std::max<double>(err, std::abs(back.host()[r * w + i] - count * src.host()[r * w + i]));
            }
            DLIB_TEST_MSG(err < 1e-6, err);

            resizable_tensor mixed(n, w), gm(n, w), dsrc, dw;
            fill_normal(gm, rnd, 1);
            tt::mix_rows(mixed, gathered, weights, K);
            dsrc.copy_size(gathered);
            dw.copy_size(weights);
            tt::mix_rows_gradient(dsrc, dw, gm, gathered, weights, K);
            std::vector<double> srcd = doubles_of(gathered), wd = doubles_of(weights);
            const std::vector<double> gmd = doubles_of(gm);
            auto fm = [&]() {
                double v = 0;
                for (long t = 0; t < n; ++t)
                    for (long i = 0; i < w; ++i)
                        for (long k = 0; k < K; ++k) v += gmd[t * w + i] * wd[t * K + k] * srcd[(t * K + k) * w + i];
                return v;
            };
            DLIB_TEST(linear_attention_gradient_error(srcd, dsrc.host(), fm, h) < 1e-3);
            DLIB_TEST(linear_attention_gradient_error(wd, dw.host(), fm, h) < 1e-3);

            resizable_tensor x(4, 5), y, gy(4, 5), dy(4, 5);
            fill_normal(x, rnd, 1);
            fill_normal(gy, rnd, 1);
            y = x;
            tt::squared_relu(y);
            dy = 0;
            tt::squared_relu_gradient(dy, y, gy);
            std::vector<double> xd = doubles_of(x);
            const std::vector<double> gyd = doubles_of(gy);
            auto fr = [&]() {
                double v = 0;
                for (size_t i = 0; i < xd.size(); ++i) v += gyd[i] * (xd[i] > 0 ? xd[i] * xd[i] : 0.0);
                return v;
            };
            DLIB_TEST(linear_attention_gradient_error(xd, dy.host(), fr, h) < 1e-3);
        }
    }

    // ------------------------------------------------------------------------------------

    /* The output of routed experts in double precision, from their parameters, their selection
       bias and their rows, with the mean scores of the experts when means is given. */
    template <long d, long E, long K, long H, long L, bool sig, bool glu>
    std::vector<double> experts_reference(const std::vector<double>& p, const std::vector<double>& sel,
        const std::vector<double>& x, long n, bool normalize, double scale, std::vector<double>* means = nullptr)
    {
        const long D = L > 0 ? L : d;
        const long per = (glu ? 3 : 2) * D * H;
        const double* Wr = p.data();
        const double* Wd = Wr + d * E;
        const double* Wu = Wd + (L > 0 ? d * L : 0);
        const double* ex = Wu + (L > 0 ? L * d : 0);
        std::vector<double> out(n * d, 0.0);
        if (means) means->assign(E, 0.0);
        for (long t = 0; t < n; ++t)
        {
            const double* xr = x.data() + t * d;
            std::vector<double> score(E, 0.0);
            for (long e = 0; e < E; ++e)
                for (long i = 0; i < d; ++i) score[e] += xr[i] * Wr[i * E + e];
            if (sig)
            {
                for (long e = 0; e < E; ++e) score[e] = 1 / (1 + std::exp(-score[e]));
            }
            else
            {
                const double top = *std::max_element(score.begin(), score.end());
                double sum = 0;
                for (long e = 0; e < E; ++e) sum += (score[e] = std::exp(score[e] - top));
                for (long e = 0; e < E; ++e) score[e] /= sum;
            }
            if (means) for (long e = 0; e < E; ++e) (*means)[e] += score[e] / n;
            std::vector<long> order(E);
            for (long e = 0; e < E; ++e) order[e] = e;
            std::stable_sort(order.begin(), order.end(), [&](long a, long b) {
                return score[a] + sel[a] > score[b] + sel[b];
            });
            double chosen = 0;
            for (long k = 0; k < K; ++k) chosen += score[order[k]];
            std::vector<double> in(D, 0.0), mixed(D, 0.0);
            for (long j = 0; j < D; ++j)
            {
                if (L > 0) for (long i = 0; i < d; ++i) in[j] += xr[i] * Wd[i * L + j];
                else in[j] = xr[j];
            }
            for (long k = 0; k < K; ++k)
            {
                const long e = order[k];
                const double wgt = (normalize ? score[e] / (chosen + 1e-20) : score[e]) * scale;
                const double* up = ex + e * per;
                const double* gate = up + D * H;
                const double* down = up + (glu ? 2 : 1) * D * H;
                std::vector<double> hid(H, 0.0);
                for (long c = 0; c < H; ++c)
                {
                    double u = 0, g = 0;
                    for (long j = 0; j < D; ++j)
                    {
                        u += in[j] * up[j * H + c];
                        if (glu) g += in[j] * gate[j * H + c];
                    }
                    hid[c] = glu ? g / (1 + std::exp(-g)) * u : (u > 0 ? u * u : 0.0);
                }
                for (long j = 0; j < D; ++j)
                {
                    double y = 0;
                    for (long c = 0; c < H; ++c) y += hid[c] * down[c * D + j];
                    mixed[j] += wgt * y;
                }
            }
            for (long i = 0; i < d; ++i)
            {
                if (L > 0)
                {
                    double v = 0;
                    for (long j = 0; j < L; ++j) v += mixed[j] * Wu[j * d + i];
                    out[t * d + i] = v;
                }
                else out[t * d + i] = mixed[i];
            }
        }
        return out;
    }

    template <long d, long E, long K, long H, long L, expert_gating gating, expert_activation activation>
    void check_experts_against_reference(unsigned long seed, double balance_weight)
    {
        using layer_type = routed_experts_<d, E, K, H, L, gating, activation>;
        using net_type = add_layer<layer_type, input_tensor>;
        const bool sig = gating == expert_gating::sigmoid, glu = activation == expert_activation::swiglu;
        net_type net;
        const long B = 2, T = 4, n = B * T;
        resizable_tensor x(B, 1, T, d), staged, Rg;
        dlib::rand rnd(seed);
        fill_normal(x, rnd, 1);
        const std::vector<resizable_tensor> one(1, x);
        net.to_tensor(one.begin(), one.end(), staged);
        net.forward(x);
        fill_normal(net.layer_details().get_layer_params(), rnd, 0.6f);
        fill_normal(net.layer_details().get_selection_bias(), rnd, 0.05f);
        net.layer_details().set_weights_scale(1.3f);
        net.layer_details().set_balance_loss_weight(balance_weight);
        net.forward(x);
        Rg.copy_size(net.get_output());
        fill_normal(Rg, rnd, 1);
        net.back_propagate_error(x, Rg);
        const resizable_tensor out = net.get_output();
        const resizable_tensor G = net.get_parameter_gradient();
        const resizable_tensor DX = net.get_final_data_gradient();
        std::vector<double> p = doubles_of(net.layer_details().get_layer_params()), xd = doubles_of(x);
        const std::vector<double> sel = doubles_of(net.layer_details().get_selection_bias()), rd = doubles_of(Rg);
        const std::vector<float> load = net.layer_details().get_load();
        auto f = [&]() {
            std::vector<double> means;
            const auto o = experts_reference<d, E, K, H, L, sig, glu>(p, sel, xd, n, true, 1.3, &means);
            double v = dot_doubles(o, rd);
            for (long e = 0; e < E; ++e) v += balance_weight * E * load[e] * means[e];
            return v;
        };
        const auto want = experts_reference<d, E, K, H, L, sig, glu>(p, sel, xd, n, true, 1.3);
        double err = 0;
        for (size_t i = 0; i < want.size(); ++i) err = std::max(err, std::abs(want[i] - out.host()[i]));
        DLIB_TEST_MSG(err < 1e-4 * std::max(1.0, static_cast<double>(max(abs(mat(out))))), err);
        const double ep = linear_attention_gradient_error(p, G.host(), f, 1e-6);
        const double ex = linear_attention_gradient_error(xd, DX.host(), f, 1e-6);
        DLIB_TEST_MSG(ep < 1e-3 && ex < 1e-3, ep << " " << ex);
        if (balance_weight > 0)
        {
            double check = 0;
            std::vector<double> means;
            experts_reference<d, E, K, H, L, sig, glu>(p, sel, xd, n, true, 1.3, &means);
            for (long e = 0; e < E; ++e) check += balance_weight * E * load[e] * means[e];
            DLIB_TEST(std::abs(check - net.layer_details().get_balance_loss()) < 1e-4);
        }
    }

    void test_routed_experts()
    {
        print_spinner();
        check_experts_against_reference<5, 6, 2, 4, 3, expert_gating::sigmoid, expert_activation::squared_relu>(1, 0);
        check_experts_against_reference<4, 5, 3, 3, 0, expert_gating::softmax, expert_activation::swiglu>(2, 0);
        check_experts_against_reference<4, 7, 2, 3, 2, expert_gating::softmax, expert_activation::squared_relu>(3, 0.05);
        check_experts_against_reference<6, 8, 1, 3, 0, expert_gating::sigmoid, expert_activation::swiglu>(4, 0.02);

        // The balance without a loss: each backward pass moves the bias towards the mean load.
        using layer_type = routed_experts_<4, 4, 1, 3, 0, expert_gating::sigmoid, expert_activation::squared_relu>;
        add_layer<layer_type, input_tensor> net;
        resizable_tensor x(2, 1, 6, 4), staged, gi;
        dlib::rand rnd(9);
        fill_normal(x, rnd, 1);
        const std::vector<resizable_tensor> one(1, x);
        net.to_tensor(one.begin(), one.end(), staged);
        net.layer_details().set_bias_update_rate(0.01);
        net.forward(x);
        const std::vector<float> load = net.layer_details().get_load();
        const tensor& sel = net.layer_details().get_selection_bias();
        DLIB_TEST(max(abs(mat(sel))) == 0);
        gi.copy_size(net.get_output());
        fill_normal(gi, rnd, 1);
        net.back_propagate_error(x, gi);
        for (long e = 0; e < 4; ++e)
        {
            const double expected = load[e] < 0.25f ? 0.01 : (load[e] > 0.25f ? -0.01 : 0.0);
            DLIB_TEST_MSG(std::abs(sel.host()[e] - expected) < 1e-6, e << " " << load[e] << " " << sel.host()[e]);
        }
        // A forward pass alone, as in inference, leaves the bias where it is.
        const resizable_tensor before = sel;
        net.forward(x);
        DLIB_TEST(max(abs(mat(sel) - mat(before))) == 0);

        // Serialization keeps the parameters, the bias and the settings.
        std::ostringstream sout;
        serialize(net, sout);
        add_layer<layer_type, input_tensor> net2;
        std::istringstream sin(sout.str());
        deserialize(net2, sin);
        net.forward(x);
        net2.forward(x);
        DLIB_TEST(max(abs(mat(net.get_output()) - mat(net2.get_output()))) < 1e-6);
        DLIB_TEST(net2.layer_details().get_bias_update_rate() == 0.01);
    }

    // ------------------------------------------------------------------------------------

    /* The output of the differential attention of the olala family in double precision, from
       its parameters, for B sequences of T tokens, the first pads[b] of sequence b padding.
       Each quantity of a sequence is one buffer whose token t starts at t times its width. */
    template <long d, long H, long KV, long hd, long R>
    std::vector<double> differential_reference(const std::vector<double>& p, const std::vector<double>& x, long B,
        long T, const std::vector<long>& pads, double eps, double scale, double cap, long window)
    {
        using layer_type = differential_attention_<d, H, KV, hd, R>;
        const long G = H / KV, S = KV * (G - 1), Q = H * hd, KVD = KV * hd, OUT = S * hd;
        auto row_times = [&](const double* row, size_t offset, long cols, long c) {
            double v = 0;
            for (long i = 0; i < d; ++i) v += row[i] * p[offset + i * cols + c];
            return v;
        };
        auto sigmoid = [](double v) { return 1 / (1 + std::exp(-v)); };
        // The hd values at v divided by their root mean square, times the weights at gamma, into o.
        auto normed = [&](const double* v, size_t gamma, double* o) {
            double ss = 0;
            for (long e = 0; e < hd; ++e) ss += v[e] * v[e];
            const double inv = 1 / std::sqrt(ss / hd + eps);
            for (long e = 0; e < hd; ++e) o[e] = v[e] * inv * p[gamma + e];
        };
        std::vector<double> out(B * T * d, 0.0);
        std::vector<double> q(T * Q), kr(T * KVD), vr(T * KVD), ak(T * KV), av(T * KV), kn(T * KVD), vs(T * KVD);
        std::vector<double> k(KVD), qn(hd), s(T), ctx(Q), gated(OUT);
        for (long b = 0; b < B; ++b)
        {
            const long pad = pads.empty() ? 0 : pads[b];
            for (long t = 0; t < T; ++t)
            {
                const double* row = x.data() + (b * T + t) * d;
                for (long c = 0; c < Q; ++c) q[t * Q + c] = row_times(row, layer_type::wq_offset(), Q, c);
                for (long hh = 0; hh < KV; ++hh)
                {
                    ak[t * KV + hh] = sigmoid(row_times(row, layer_type::shift_k_offset(), KV, hh));
                    av[t * KV + hh] = sigmoid(row_times(row, layer_type::shift_v_offset(), KV, hh));
                    for (long e = 0; e < hd; ++e)
                    {
                        double kk = 0, vv = 0;
                        for (long r = 0; r < R; ++r)
                        {
                            kk += row_times(row, layer_type::wa_k_offset(), KV * R, hh * R + r)
                                * row_times(row, layer_type::wb_k_offset(), R * hd, r * hd + e);
                            vv += row_times(row, layer_type::wa_v_offset(), KV * R, hh * R + r)
                                * row_times(row, layer_type::wb_v_offset(), R * hd, r * hd + e);
                        }
                        kr[t * KVD + hh * hd + e] = kk / R;
                        vr[t * KVD + hh * hd + e] = vv / R;
                    }
                }
            }
            for (long t = 0; t < T; ++t)
            {
                std::copy(kr.begin() + t * KVD, kr.begin() + (t + 1) * KVD, k.begin());
                std::copy(vr.begin() + t * KVD, vr.begin() + (t + 1) * KVD, vs.begin() + t * KVD);
                if (t > pad)
                    for (long hh = 0; hh < KV; ++hh)
                    {
                        const double wk = ak[t * KV + hh], wv = av[t * KV + hh];
                        for (long e = 0; e < hd; ++e)
                        {
                            const long c = hh * hd + e;
                            k[c] = wk * kr[(t - 1) * KVD + c] + (1 - wk) * kr[t * KVD + c];
                            vs[t * KVD + c] = wv * vr[(t - 1) * KVD + c] + (1 - wv) * vr[t * KVD + c];
                        }
                    }
                for (long hh = 0; hh < KV; ++hh)
                    normed(k.data() + hh * hd, layer_type::gamma_k_offset(), kn.data() + t * KVD + hh * hd);
            }
            for (long t = pad; t < T; ++t)
            {
                const double* row = x.data() + (b * T + t) * d;
                const double reach = std::log(static_cast<double>(window > 0 ? std::min(t - pad + 1, window) : t - pad + 1));
                std::fill(ctx.begin(), ctx.end(), 0.0);
                for (long hh = 0; hh < H; ++hh)
                {
                    normed(q.data() + t * Q + hh * hd, layer_type::gamma_q_offset(), qn.data());
                    for (long e = 0; e < hd; ++e) qn[e] *= p[layer_type::scaler_offset() + hh] * reach;
                    const long kvh = hh / G;
                    double top = -1e300;
                    for (long j = pad; j <= t; ++j)
                    {
                        double v = 0;
                        for (long e = 0; e < hd; ++e) v += qn[e] * kn[j * KVD + kvh * hd + e];
                        v *= scale;
                        if (cap > 0) v = cap * std::tanh(v / cap);
                        s[j - pad] = v;
                        top = std::max(top, v);
                    }
                    double sum = 0;
                    for (long j = pad; j <= t; ++j) sum += (s[j - pad] = std::exp(s[j - pad] - top));
                    for (long j = pad; j <= t; ++j)
                        for (long e = 0; e < hd; ++e) ctx[hh * hd + e] += s[j - pad] / sum * vs[j * KVD + kvh * hd + e];
                }
                for (long g = 0; g < KV; ++g)
                {
                    const double lambda = sigmoid(row_times(row, layer_type::noise_offset(), KV, g));
                    for (long i = 0; i < G - 1; ++i)
                        for (long e = 0; e < hd; ++e)
                        {
                            const long c = (g * (G - 1) + i) * hd + e;
                            const double diff = ctx[(g * G + i) * hd + e] - lambda * ctx[(g * G + G - 1) * hd + e];
                            const double z = row_times(row, layer_type::gate_offset(), OUT, c);
                            gated[c] = z * sigmoid(z) * diff;
                        }
                }
                for (long i = 0; i < d; ++i)
                {
                    double v = 0;
                    for (long c = 0; c < OUT; ++c) v += gated[c] * p[layer_type::wo_offset() + c * d + i];
                    out[(b * T + t) * d + i] = v;
                }
            }
        }
        return out;
    }

    template <long d, long H, long KV, long hd, long R>
    void check_differential_against_reference(long B, long T, const std::vector<long>& pads, unsigned long seed,
        float cap, long window)
    {
        using layer_type = differential_attention_<d, H, KV, hd, R>;
        using net_type = add_layer<layer_type, input_tensor>;
        net_type net;
        resizable_tensor x(B, 1, T, d), staged, Rg;
        dlib::rand rnd(seed);
        fill_normal(x, rnd, 1);
        const std::vector<resizable_tensor> one(1, x);
        net.to_tensor(one.begin(), one.end(), staged);
        if (!pads.empty()) network_context::set_padding_from_lengths(pads);
        net.layer_details().set_softcap(cap);
        net.layer_details().set_window(window);
        net.forward(x);
        fill_normal(net.layer_details().get_layer_params(), rnd, 0.5f);
        net.forward(x);
        Rg.copy_size(net.get_output());
        fill_normal(Rg, rnd, 1);
        net.back_propagate_error(x, Rg);
        const resizable_tensor out = net.get_output();
        const resizable_tensor Gp = net.get_parameter_gradient();
        const resizable_tensor DX = net.get_final_data_gradient();
        std::vector<double> p = doubles_of(net.layer_details().get_layer_params()), xd = doubles_of(x);
        const std::vector<double> rd = doubles_of(Rg);
        const double scale = net.layer_details().get_attention_scale();
        auto f = [&]() {
            return dot_doubles(rd, differential_reference<d, H, KV, hd, R>(p, xd, B, T, pads, 1e-6, scale, cap, window));
        };
        const auto want = differential_reference<d, H, KV, hd, R>(p, xd, B, T, pads, 1e-6, scale, cap, window);
        double err = 0;
        for (size_t i = 0; i < want.size(); ++i) err = std::max(err, std::abs(want[i] - out.host()[i]));
        DLIB_TEST_MSG(err < 1e-4 * std::max(1.0, static_cast<double>(max(abs(mat(out))))), err);
        const double ep = linear_attention_gradient_error(p, Gp.host(), f, 1e-6);
        const double ex = linear_attention_gradient_error(xd, DX.host(), f, 1e-6);
        DLIB_TEST_MSG(ep < 1e-3 && ex < 1e-3, ep << " " << ex);
        network_context::clear_padding();
    }

    void test_differential_attention()
    {
        print_spinner();
        check_differential_against_reference<6, 4, 2, 2, 2>(2, 5, {}, 1, 0, 0);
        check_differential_against_reference<5, 6, 2, 4, 3>(1, 6, {}, 2, 1.5f, 0);
        check_differential_against_reference<4, 3, 1, 2, 1>(2, 6, { 2, 0 }, 3, 2.0f, 3);

        // A sequence read in pieces gives what it gives whole: the prefill, then one token at a time.
        using layer_type = differential_attention_<6, 4, 2, 2, 2>;
        add_layer<layer_type, input_tensor> net;
        resizable_tensor x(1, 1, 7, 6), part(1, 1, 4, 6), token(1, 1, 1, 6), staged;
        dlib::rand rnd(7);
        fill_normal(x, rnd, 1);
        const std::vector<resizable_tensor> one(1, x);
        net.to_tensor(one.begin(), one.end(), staged);
        net.layer_details().set_softcap(3.0f);
        net.forward(x);
        fill_normal(net.layer_details().get_layer_params(), rnd, 0.5f);
        network_context::set_inference_mode(network_context::inference_mode::full);
        net.forward(x);
        const resizable_tensor whole = net.get_output();
        tt::copy_tensor(false, part, 0, 0, 0, x, 0, 0, 0, 1, 4, 6);
        network_context::set_inference_mode(network_context::inference_mode::prefill);
        net.forward(part);
        double err = 0;
        for (long t = 0; t < 4; ++t)
            for (long c = 0; c < 6; ++c)
                err = std::max<double>(err, std::abs(net.get_output().host()[t * 6 + c] - whole.host()[t * 6 + c]));
        network_context::set_inference_mode(network_context::inference_mode::incremental);
        for (long t = 4; t < 7; ++t)
        {
            tt::copy_tensor(false, token, 0, 0, 0, x, 0, t, 0, 1, 1, 6);
            net.forward(token);
            for (long c = 0; c < 6; ++c)
                err = std::max<double>(err, std::abs(net.get_output().host()[c] - whole.host()[t * 6 + c]));
        }
        DLIB_TEST_MSG(err < 1e-5, err);
        DLIB_TEST(net.layer_details().get_kv_cache_filled_len() == 7);
        network_context::set_inference_mode(network_context::inference_mode::training);
    }

    // ------------------------------------------------------------------------------------

    void test_geodesic_layer()
    {
        print_spinner();
        /* The state x, tagged, and the output of its block, tanh(x): the gradient reaches x by
           both paths, and the scale and the bias of the turn. */
        using net_type = geodesic_update<2, tag1, htan<tag1<input_tensor>>>;
        net_type net;
        resizable_tensor x(2, 1, 3, 5), staged, Rg;
        dlib::rand rnd(11);
        fill_normal(x, rnd, 1);
        const std::vector<resizable_tensor> one(1, x);
        net.to_tensor(one.begin(), one.end(), staged);
        net.layer_details().set_scale_and_bias(0.9f, 0.03f);
        net.forward(x);
        Rg.copy_size(net.get_output());
        fill_normal(Rg, rnd, 1);
        net.back_propagate_error(x, Rg);
        const resizable_tensor out = net.get_output();
        const resizable_tensor Gp = net.get_parameter_gradient();
        const resizable_tensor DX = net.get_final_data_gradient();
        std::vector<double> xd = doubles_of(x), pd = { 0.9, 0.03 };
        const std::vector<double> rd = doubles_of(Rg);
        auto forward = [&]() {
            std::vector<double> g(xd.size());
            for (size_t i = 0; i < xd.size(); ++i) g[i] = std::tanh(xd[i]);
            return geodesic_reference(xd, g, 5, pd[0], pd[1], 2);
        };
        auto f = [&]() { return dot_doubles(rd, forward()); };
        const auto want = forward();
        double err = 0;
        for (size_t i = 0; i < want.size(); ++i) err = std::max(err, std::abs(want[i] - out.host()[i]));
        DLIB_TEST_MSG(err < 1e-5, err);
        const double ep = linear_attention_gradient_error(pd, Gp.host(), f, 1e-6);
        const double ex = linear_attention_gradient_error(xd, DX.host(), f, 1e-6);
        DLIB_TEST_MSG(ep < 1e-3 && ex < 1e-3, ep << " " << ex);
        std::ostringstream sout;
        serialize(net, sout);
        net_type net2;
        std::istringstream sin(sout.str());
        deserialize(net2, sin);
        DLIB_TEST(net2.layer_details().get_scale() == 0.9f && net2.layer_details().get_bias() == 0.03f);

        squared_relu_ l;
        auto res = test_layer(l);
        DLIB_TEST_MSG(res, res);
    }

    // ------------------------------------------------------------------------------------

    void test_olala_blocks()
    {
        print_spinner();
        /* Two layers of the olala family, a Mamba-3 layer then a differential attention, each
           with its experts: the whole stack trains, and its file gives back the same network. */
        using namespace hybrid_transformer;
        using net_type = geodesic_stack<2, 2, mamba3_mixer<8, 2, 4, 4, 1, 1>, differential_mixer<8, 4, 2, 4, 2>,
            8, 4, 2, 6, 4, 10, input_tensor>;
        net_type net;
        resizable_tensor x(2, 1, 5, 8), staged, Rg;
        dlib::rand rnd(13);
        fill_normal(x, rnd, 1);
        const std::vector<resizable_tensor> one(1, x);
        net.to_tensor(one.begin(), one.end(), staged);
        net.forward(x);
        Rg.copy_size(net.get_output());
        fill_normal(Rg, rnd, 1);
        net.back_propagate_error(x, Rg);
        const resizable_tensor out = net.get_output();
        DLIB_TEST(is_finite(mat(out)));
        DLIB_TEST(is_finite(mat(net.get_final_data_gradient())));
        DLIB_TEST(max(abs(mat(net.get_final_data_gradient()))) > 0);
        std::ostringstream sout;
        serialize(net, sout);
        net_type net2;
        std::istringstream sin(sout.str());
        deserialize(net2, sin);
        net2.forward(x);
        DLIB_TEST(max(abs(mat(net2.get_output()) - mat(out))) < 1e-5);

        /* The feed-forward sublayer of the qwen4 family: the routed experts beside the shared expert
           that its gate weighs. Its gradient matches central differences where the choices of the
           router stay the same, and its file gives back the same sublayer. */
        using moe_type = token_moe<8, 4, 2, 6, 10, input_tensor>;
        moe_type moe;
        resizable_tensor y(2, 1, 3, 8), staged2, G;
        fill_normal(y, rnd, 1);
        const std::vector<resizable_tensor> one2(1, y);
        moe.to_tensor(one2.begin(), one2.end(), staged2);
        moe.forward(y);
        G.copy_size(moe.get_output());
        fill_normal(G, rnd, 1);
        moe.back_propagate_error(y, G);
        const resizable_tensor moe_out = moe.get_output();
        const resizable_tensor grad = moe.get_final_data_gradient();
        DLIB_TEST(is_finite(mat(moe_out)) && is_finite(mat(grad)));
        const std::vector<double> g = doubles_of(G);
        const float eps = 1e-3f;
        double worst = 0;
        for (long i = 0; i < 8; ++i)
        {
            const long k = (i * 11) % static_cast<long>(y.size());
            const float saved = y.host()[k];
            y.host()[k] = saved + eps;
            moe.forward(y);
            const double up = dot_doubles(g, doubles_of(moe.get_output()));
            y.host()[k] = saved - eps;
            moe.forward(y);
            const double down = dot_doubles(g, doubles_of(moe.get_output()));
            y.host()[k] = saved;
            const double numeric = (up - down) / (2 * eps);
            worst = std::max(worst, std::abs(numeric - grad.host()[k]) / (1 + std::abs(numeric)));
        }
        DLIB_TEST_MSG(worst < 2e-2, worst);
        std::ostringstream mout;
        serialize(moe, mout);
        moe_type moe2;
        std::istringstream moe_in(mout.str());
        deserialize(moe2, moe_in);
        moe.forward(y);
        moe2.forward(y);
        DLIB_TEST(max(abs(mat(moe2.get_output()) - mat(moe.get_output()))) < 1e-5);
    }

    void test_hybrid_layers()
    {
        test_linear_attention_operations();
        test_gated_deltanet();
        test_mamba3();
        test_mamba3_kernels();
        test_hybrid_training_tools();
        test_routed_experts();
        test_differential_attention();
        test_geodesic_layer();
        test_olala_blocks();
        test_hyper_connections();
        test_ngram_embeddings();
        test_sigmoid_gate();
        test_gated_attention();
        {
            print_spinner();
            causal_conv1d_<4, 1, true> l;
            auto res = test_layer(l, dlib::timpl::test_layer_params({ 0, 1, 0, 0 }));
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            causal_conv1d_<3, 2, false> l;
            auto res = test_layer(l, dlib::timpl::test_layer_params({ 0, 1, 0, 0 }));
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            hyper_expand_<3> l;
            auto res = test_layer(l, dlib::timpl::test_layer_params({ 0, 1, 0, 0 }));
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            hyper_norm_<2> l;
            auto res = test_layer(l, dlib::timpl::test_layer_params({ 0, 1, 0, 8 }));
            DLIB_TEST_MSG(res, res);
        }
        {
            print_spinner();
            hyper_mix_<2, 3> l;
            auto res = test_layer(l, dlib::timpl::test_layer_params({ 0, 1, 0, 8 }));
            DLIB_TEST_MSG(res, res);
        }
    }

#ifdef DLIB_USE_CUDA
    // The operations of the hybrid layers on the device against the processor code.
    void compare_hybrid_operations_cpu_vs_cuda()
    {
        print_spinner();
        dlib::rand rnd(31);
        const long B = 2, T = 37, Hk = 2, Dk = 40, Hv = 4, Dv = 37, W = 2 * Hk * Dk + Hv * Dv, chunk = 8;
        resizable_tensor qkv(B, 1, T, W), gates(B, 1, T, 2 * Hv), s1(B, Hv, Dk, Dv), s2, o1, o2, c1, c2;
        linear_attention_fill(qkv, rnd);
        linear_attention_fill(s1, rnd, 0.2);
        s2 = s1;
        for (long r = 0; r < B * T; ++r)
            for (long h = 0; h < Hv; ++h)
            {
                gates.host()[r * 2 * Hv + h] = static_cast<float>(-0.05 - 0.5 * rnd.get_random_double());
                gates.host()[r * 2 * Hv + Hv + h] = static_cast<float>(0.1 + 0.8 * rnd.get_random_double());
            }
        cpu::gated_delta_rule(o1, s1, c1, qkv, gates, Hk, Dk, Hv, 0.3f, true, chunk);
        cuda::gated_delta_rule(o2, s2, c2, qkv, gates, Hk, Dk, Hv, 0.3f, true, chunk);
        DLIB_TEST(max(abs(mat(o1) - mat(o2))) < 1e-3);
        DLIB_TEST(max(abs(mat(s1) - mat(s2))) < 1e-3);
        DLIB_TEST(max(abs(mat(c1) - mat(c2))) < 1e-3);
        resizable_tensor gi, q1, q2, g1, g2;
        gi.copy_size(o1);
        linear_attention_fill(gi, rnd);
        q1.copy_size(qkv);
        q2.copy_size(qkv);
        g1.copy_size(gates);
        g2.copy_size(gates);
        cpu::gated_delta_rule_gradient(q1, g1, gi, qkv, gates, c1, Hk, Dk, Hv, 0.3f, true, chunk);
        cuda::gated_delta_rule_gradient(q2, g2, gi, qkv, gates, c1, Hk, Dk, Hv, 0.3f, true, chunk);
        DLIB_TEST(max(abs(mat(q1) - mat(q2))) < 1e-2);
        DLIB_TEST(max(abs(mat(g1) - mat(g2))) < 1e-2);

        const long C = 37, K = 4, D = 3;
        resizable_tensor x(B, 1, T, C), w(1, 1, C, K), hist(B, 1, (K - 1) * D, C), y1, y2, xg1(B, 1, T, C),
            xg2(B, 1, T, C), wg1(1, 1, C, K), wg2(1, 1, C, K), cg(B, 1, T, C);
        linear_attention_fill(x, rnd);
        linear_attention_fill(w, rnd, 0.5);
        linear_attention_fill(hist, rnd);
        linear_attention_fill(cg, rnd);
        cpu::causal_conv1d(y1, x, w, D, true, hist);
        cuda::causal_conv1d(y2, x, w, D, true, hist);
        DLIB_TEST(max(abs(mat(y1) - mat(y2))) < 1e-5);
        xg1 = 0.5f;
        xg2 = 0.5f;
        cpu::causal_conv1d_gradient(xg1, wg1, cg, x, w, D, true, hist);
        cuda::causal_conv1d_gradient(xg2, wg2, cg, x, w, D, true, hist);
        DLIB_TEST(max(abs(mat(xg1) - mat(xg2))) < 1e-4);
        DLIB_TEST(max(abs(mat(wg1) - mat(wg2))) < 1e-3);

        const long H = 5;
        resizable_tensor raw(B, 1, T, 2 * H), A(H), dt(H), r1, r2, gq, rg1, rg2, ag1(H), ag2(H), bg1(H), bg2(H);
        linear_attention_fill(raw, rnd, 2);
        linear_attention_fill(A, rnd);
        linear_attention_fill(dt, rnd);
        r1.copy_size(raw);
        r2.copy_size(raw);
        cpu::delta_rule_gates(r1, raw, A, dt);
        cuda::delta_rule_gates(r2, raw, A, dt);
        DLIB_TEST(max(abs(mat(r1) - mat(r2))) < 1e-5);
        gq.copy_size(raw);
        linear_attention_fill(gq, rnd);
        rg1.copy_size(raw);
        rg2.copy_size(raw);
        cpu::delta_rule_gates_gradient(rg1, ag1, bg1, gq, raw, A, dt);
        cuda::delta_rule_gates_gradient(rg2, ag2, bg2, gq, raw, A, dt);
        DLIB_TEST(max(abs(mat(rg1) - mat(rg2))) < 1e-4);
        DLIB_TEST(max(abs(mat(ag1) - mat(ag2))) < 1e-3 && max(abs(mat(bg1) - mat(bg2))) < 1e-3);

        const long S = 4, E = 37;
        resizable_tensor hx(B, 1, T, S * E), hw(B, 1, T, S * E), m1(B, 1, T, E), m2(B, 1, T, E), hg(B, 1, T, E),
            hx1, hx2, hw1, hw2;
        linear_attention_fill(hx, rnd);
        linear_attention_fill(hw, rnd);
        linear_attention_fill(hg, rnd);
        cpu::hyper_mix(m1, hx, hw, S);
        cuda::hyper_mix(m2, hx, hw, S);
        DLIB_TEST(max(abs(mat(m1) - mat(m2))) < 1e-5);
        hx1.copy_size(hx);
        hx2.copy_size(hx);
        hw1.copy_size(hx);
        hw2.copy_size(hx);
        cpu::hyper_mix_gradient(hx1, hw1, hg, hx, hw, S);
        cuda::hyper_mix_gradient(hx2, hw2, hg, hx, hw, S);
        DLIB_TEST(max(abs(mat(hx1) - mat(hx2))) < 1e-5 && max(abs(mat(hw1) - mat(hw2))) < 1e-5);
        resizable_tensor inj(B, 1, T, S), i1, i2, ig(B, 1, T, S * E), yg1(B, 1, T, E), yg2(B, 1, T, E), ig1, ig2;
        linear_attention_fill(inj, rnd);
        linear_attention_fill(ig, rnd);
        i1.copy_size(hx);
        i2.copy_size(hx);
        cpu::hyper_inject(i1, hx, hg, inj);
        cuda::hyper_inject(i2, hx, hg, inj);
        DLIB_TEST(max(abs(mat(i1) - mat(i2))) < 1e-5);
        yg1 = 0.25f;
        yg2 = 0.25f;
        ig1.copy_size(inj);
        ig2.copy_size(inj);
        cpu::hyper_inject_gradient(yg1, ig1, ig, hg, inj);
        cuda::hyper_inject_gradient(yg2, ig2, ig, hg, inj);
        DLIB_TEST(max(abs(mat(yg1) - mat(yg2))) < 1e-4 && max(abs(mat(ig1) - mat(ig2))) < 1e-3);
    }
#endif

// ----------------------------------------------------------------------------------------

    class dnn_tester : public tester
    {
    public:
        dnn_tester (
        ) :
            tester ("test_dnn",
                "Runs tests on the deep neural network tools.")
        {}

        void run_tests (
        )
        {
            // make the tests repeatable
            srand(1234);

            test_gqa_attention_causality();
            test_tagging();
#ifdef DLIB_USE_CUDA
            test_affine_rect();
            test_conv();
            test_more_ops2();
            test_more_ops(1,1);
            test_more_ops(3,4);
            test_more_ops(4,3);
            test_more_ops(4,1);
            test_more_ops(1,4);
            test_more_ops(10000,4);
            compare_bn_gpu_and_cpu();
            compare_bn_conv_gpu_and_cpu();
            test_add();
            test_multiply_zero_padded();
            compare_adam();
            test_copy_tensor_gpu();
            test_copy_tensor_add_to_gpu();
            test_copy_tensor_gpu();
            test_copy_tensor_add_to_gpu();
            test_scale_channels();
#endif
            test_tensor_resize_bilinear(2, 3, 6,6, 11, 11);
            test_tensor_resize_bilinear(2, 3, 6,6, 3, 4);
            test_tensor_resize_bilinear(2, 3, 5,6, 12, 21);
            test_max_pool(1,1,2,3,0,0);
            test_max_pool(3,3,1,1,0,0);
            test_max_pool(3,3,2,2,0,0);
            test_max_pool(2,2,2,2,0,0);
            test_max_pool(4,5,3,1,0,0);
            test_avg_pool(1,1,2,3,0,0);
            test_avg_pool(3,3,1,1,0,0);
            test_avg_pool(3,3,2,2,0,0);
            test_avg_pool(2,2,2,2,0,0);
            test_avg_pool(4,5,3,1,0,0);
            test_avg_pool(4,4,2,2,0,0);
            test_avg_pool(4,5,40,50,0,0);
            test_max_pool(2,2,2,3,1,1);
            test_max_pool(3,3,1,1,1,1);
            test_max_pool(3,3,2,2,2,1);
            test_max_pool(2,2,2,2,1,0);
            test_max_pool(4,5,3,1,2,3);
            test_avg_pool(1,1,2,3,0,0);
            test_avg_pool(3,3,1,1,1,2);
            test_avg_pool(3,3,2,2,2,1);
            test_avg_pool(2,2,2,2,1,0);
            test_avg_pool(4,5,3,1,2,4);
            test_avg_pool(4,4,2,2,1,3);
            test_avg_pool(4,5,40,50,0,1);
            test_tanh();
            test_softmax();
            test_softmaxm();
            test_softmax_all();
            test_sigmoid();
            test_mish();
            test_leaky_relu();
            test_clipped_relu();
            test_elu();
            test_gelu();
            test_smelu();
            test_silu();
            test_batch_normalize();
            test_batch_normalize_conv();
            test_layer_normalize();
            test_rms_normalize();
            test_transpose();
            test_positional_encodings();
            test_embeddings();
            test_embeddings_gradient();
            test_embeddings_solvers();
            test_tril();
            test_adaptive_computation_time_network();
            test_rope_layer();
            test_basic_tensor_ops();
            test_resize_to();
            test_layers();
            test_visit_functions();
            test_copy_tensor_cpu();
            test_copy_tensor_add_to_cpu();
            test_copy_tensor_slice_cpu();
            test_copy_tensor_slice_add_to_cpu();
            test_concat();
            test_multm_prev();
            test_simple_linear_regression();
            test_simple_linear_regression_eil();
            test_simple_linear_regression_with_mult_prev();
            test_multioutput_linear_regression();
            test_simple_autoencoder();
            test_linear();
            test_loss_mean_squared_per_channel_and_pixel();
            test_loss_binary_log_per_pixel_learned_params_on_trivial_two_pixel_task();
            test_loss_binary_log_per_pixel_outputs_on_trivial_task();
            test_loss_binary_log_per_pixel_with_noise_and_pixels_to_ignore();
            test_loss_multiclass_per_pixel_learned_params_on_trivial_single_pixel_task();
            test_loss_multiclass_per_pixel_activations_on_trivial_single_pixel_task();
            test_loss_multiclass_per_pixel_outputs_on_trivial_task();
            test_loss_multiclass_per_pixel_with_noise_and_pixels_to_ignore();
            test_loss_multiclass_per_pixel_weighted();
            test_loss_multiclass_log_weighted();
            test_loss_multibinary_log();
            test_loss_cross_entropy_per_token_cpu_vs_cuda();
            test_serialization();
            test_loss_dot();
            test_loss_multimulticlass_log();
            test_loss_mmod();
            test_layers_scale_and_scale_prev();
            test_disable_duplicative_biases();
            test_set_learning_rate_multipliers();
            test_input_ouput_mappers();
            test_fuse_layers();
            test_reorg();
            test_input_tensor();
#ifndef DLIB_USE_CUDA
            test_gradient_check_near_zero();
#endif
            /* Last, since building their networks draws from std::rand and every test above
               depends on the state it leaves. */
            test_adam_atan2();
            test_loss_stablemax_cross_entropy_per_token();
            test_loss_halting_cross_entropy_per_token();
            test_hrm_restarts_and_solvers();
            test_act_solvers_follow_context();
            test_puzzle_embeddings();
            test_hrm_reference_structure();
            test_gqa_attention_bias_slots();
            test_hybrid_layers();
#ifdef DLIB_USE_CUDA
            compare_adam_atan2();
            compare_token_losses_cpu_vs_cuda();
            compare_plane_wise_cpu_vs_cuda();
            compare_puzzle_embeddings_cpu_vs_cuda();
            compare_hybrid_operations_cpu_vs_cuda();
#endif
        }

        void perform_test()
        {
            dlog << LINFO << "NOW RUNNING TESTS WITH set_dnn_prefer_fastest_algorithms()";
            set_dnn_prefer_fastest_algorithms();
            run_tests();

            dlog << LINFO << "NOW RUNNING TESTS WITH set_dnn_prefer_smallest_algorithms()";
            set_dnn_prefer_smallest_algorithms();
            run_tests();


            {
                resizable_tensor a(2,3,4,5);
                resizable_tensor b(2,3,4,5);
                DLIB_TEST(have_same_dimensions(a,b));

                a.set_size(2,3,4,4);
                DLIB_TEST(!have_same_dimensions(a,b));
                a.set_size(2,3,3,5);
                DLIB_TEST(!have_same_dimensions(a,b));
                a.set_size(2,2,4,5);
                DLIB_TEST(!have_same_dimensions(a,b));
                a.set_size(1,3,4,5);
                DLIB_TEST(!have_same_dimensions(a,b));

                static_assert(!is_image_type<resizable_tensor>::value, "should be false");
            }
        }
    } a;
}

#endif // __INTELLISENSE__

