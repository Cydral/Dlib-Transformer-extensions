// Copyright (C) 2015  Davis E. King (davis@dlib.net)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_DNN_CPU_H_
#define DLIB_DNN_CPU_H_

// This file contains CPU implementations of the GPU based functions in cuda_dlib.h
// and cudnn_dlibapi.h

#include "tensor.h"
#include "npu_dlib.h"
#include "avx2_dlib.h"
#include "../geometry/rectangle.h"
#include "../dnn/utilities.h"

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
        );

        void multiply(
            bool add_to,
            tensor& dest,
            const tensor& src1,
            const tensor& src2
        );

        void multiply_conv(
            bool add_to,
            tensor& dest,
            const tensor& src1,
            const tensor& src2
        );

        void multiply_zero_padded(
            bool add_to,
            tensor& dest,
            const tensor& src1,
            const tensor& src2
        );

        void scale_channels(
            bool add_to,
            tensor& dest,
            const tensor& src,
            const tensor& scales
        );

        void add(
            float beta,
            tensor& dest,
            float alpha,
            const tensor& src
        );

        void assign_bias_gradient(
            tensor& grad,
            const tensor& gradient_input
        );

        void add(
            tensor& dest,
            const tensor& src1,
            const tensor& src2
        );

        void assign_conv_bias_gradient(
            tensor& grad,
            const tensor& gradient_input
        );

    // -----------------------------------------------------------------------------------

        void affine_transform(
            tensor& dest,
            const tensor& src,
            const float A,
            const float B
        );

        void affine_transform(
            tensor& dest,
            const tensor& src1,
            const tensor& src2,
            const float A,
            const float B,
            const float C
        );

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

    // -----------------------------------------------------------------------------------

        void affine_transform(
            tensor& dest,
            const tensor& src,
            const tensor& A,
            const tensor& B
        );

    // -----------------------------------------------------------------------------------

        void affine_transform_conv(
            tensor& dest,
            const tensor& src,
            const tensor& A,
            const tensor& B
        );

    // -----------------------------------------------------------------------------------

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
        );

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

    // -----------------------------------------------------------------------------------

        void batch_normalize_inference (
            const double eps,
            resizable_tensor& dest,
            const tensor& src,
            const tensor& gamma, 
            const tensor& beta,
            const tensor& running_means,
            const tensor& running_variances
        );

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

        void batch_normalize_conv_inference (
            const double eps,
            resizable_tensor& dest,
            const tensor& src,
            const tensor& gamma, 
            const tensor& beta,
            const tensor& running_means,
            const tensor& running_variances
        );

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

   // -----------------------------------------------------------------------------------

        void rms_normalize(
            const double eps,
            resizable_tensor& dest,
            resizable_tensor& scale,
            const tensor& src,
            const tensor& gamma,
            bool axis_is_nc
        );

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

    // -----------------------------------------------------------------------------------

        void threshold (
            tensor& data,
            float thresh
        );

        void dot (
            const tensor& a,
            const tensor& b,
            tensor& result,
            size_t idx
        );

    // -----------------------------------------------------------------------------------

        void softmax(
            tensor& dest,
            const tensor& src,
            operation_mode mode = operation_mode::CHANNEL_WISE
        );

        void softmax_gradient(
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input,
            operation_mode mode = operation_mode::CHANNEL_WISE
        );

    // ------------------------------------------------------------------------------------

        void softmax_all (
            tensor& dest,
            const tensor& src
        );

        void softmax_all_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input
        );

    // ------------------------------------------------------------------------------------

        void log_softmax_rows (
            std::vector<float>& lse,
            std::vector<float>& target_log_probs,
            const tensor& logits,
            const std::vector<long>& rows,
            const std::vector<unsigned long>& targets
        );

        void add_softmax_rows_gradient (
            tensor& grad,
            const tensor& logits,
            const std::vector<long>& rows,
            const std::vector<unsigned long>& targets,
            const std::vector<float>& lse,
            const std::vector<float>& coefficients
        );

    // ------------------------------------------------------------------------------------

        void sigmoid (
            tensor& dest,
            const tensor& src
        );

        void sigmoid_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input
        );

    // ------------------------------------------------------------------------------------

        void mish (
            tensor& dest,
            const tensor& src
        );

        void mish_gradient (
            tensor& grad,
            const tensor& src,
            const tensor& gradient_input
        );

    // ------------------------------------------------------------------------------------

        void relu (
            tensor& dest,
            const tensor& src
        );

        void relu_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input
        );

    // ----------------------------------------------------------------------------------------

        void prelu (
            tensor& dest,
            const tensor& src,
            const tensor& param
        );

        void prelu_gradient (
            tensor& grad,
            const tensor& src,
            const tensor& gradient_input,
            const tensor& param,
            tensor& params_grad 
        );

    // ------------------------------------------------------------------------------------

        void leaky_relu (
            tensor& dest,
            const tensor& src,
            const float alpha
        );

        void leaky_relu_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input,
            const float alpha
        );

    // ------------------------------------------------------------------------------------

        void tanh (
            tensor& dest,
            const tensor& src
        );

        void tanh_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input
        );

    // ------------------------------------------------------------------------------------

        void clipped_relu (
            tensor& dest,
            const tensor& src,
            const float ceiling
        );

        void clipped_relu_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input,
            const float ceiling
        );

    // ------------------------------------------------------------------------------------

        void elu (
            tensor& dest,
            const tensor& src,
            const float alpha
        );

        void elu_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input,
            const float alpha
        );

    // ----------------------------------------------------------------------------------------

        void gelu (
            tensor& dest,
            const tensor& src
        );

        void gelu_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input
        );

    // ----------------------------------------------------------------------------------------

        void smelu (
            tensor& dest,
            const tensor& src,
            const float beta
        );

        void smelu_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input,
            const float beta
        );

    // ----------------------------------------------------------------------------------------

        void silu (
            tensor& dest,
            const tensor& src
        );

        void silu_gradient (
            tensor& grad,
            const tensor& dest,
            const tensor& gradient_input
        );

    // ------------------------------------------------------------------------------------

        void resize_bilinear (
            tensor& dest,
            long long dest_row_stride,
            long long dest_channel_stride,
            const tensor& src,
            long long src_row_stride,
            long long src_channel_stride
        );

        void resize_bilinear_gradient (
            tensor& grad,
            long long grad_row_stride,
            long long grad_channel_stride,
            const tensor& gradient_input,
            long long gradient_input_row_stride,
            long long gradient_input_channel_stride
        );

        inline void resize_bilinear (
            tensor& dest,
            const tensor& src
        ) { resize_bilinear(dest, dest.nc(), dest.nr()*dest.nc(), src, src.nc(), src.nr()*src.nc()); }

        inline void resize_bilinear_gradient (
            tensor& grad,
            const tensor& gradient_input
        ) { resize_bilinear_gradient(grad, grad.nc(), grad.nr()*grad.nc(), gradient_input, gradient_input.nc(), gradient_input.nr()*gradient_input.nc()); }

    // -----------------------------------------------------------------------------------

        void reorg (
            bool add_to,
            tensor& dest,
            const int row_stride,
            const int col_stride,
            const tensor& src
        );

        void reorg_gradient (
            bool add_to,
            tensor& grad,
            const int row_stride,
            const int col_stride,
            const tensor& gradient_input
        );

    // -----------------------------------------------------------------------------------

        void embeddings(
            resizable_tensor& dest,
            const tensor& src,
            const tensor& embs
        );

        void embeddings_gradient(
            const tensor& prev,
            const tensor& gradient_input,
            tensor& grads,
            const tensor& freqs,
            float learning_rate,
            bool scale
        );

        void puzzle_embeddings(
            resizable_tensor& dest,
            const tensor& tokens,
            const tensor& token_table,
            const tensor& puzzle_table,
            float scale
        );

        void puzzle_embeddings_gradient(
            const tensor& tokens,
            const tensor& gradient_input,
            tensor& token_grad,
            tensor& puzzle_table,
            float scale,
            float puzzle_rate,
            float puzzle_decay
        );

    // -----------------------------------------------------------------------------------

        void repeat_channels(
            tensor& dest,
            const tensor& src,
            long repeat_factor
        );

        void accumulate_repeated_channels(
            tensor& dest,
            const tensor& src,
            long repeat_factor
        );

    // -----------------------------------------------------------------------------------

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

        void apply_act_depth_scaling(
            tensor& gradients,
            const tensor& n_steps,
            long batch_size,
            long seq_len,
            long num_channels,
            long feature_dim,
            long max_steps
        );

    // -----------------------------------------------------------------------------------

        void broadcast_row (
            tensor& dest,
            const tensor& row
        );

        void act_mark_active(
            tensor& active_mask,
            tensor& active_count,
            const tensor& cumulative_halting,
            float halt_threshold
        );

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

    // -----------------------------------------------------------------------------------

        void apply_rotary_positional_embedding(
            bool is_backward,
            resizable_tensor& data,
            const resizable_tensor& cos_cache,
            const resizable_tensor& sin_cache
        );

    // ----------------------------------------------------------------------------------------

        void split_heads(
            bool add_to,
            tensor& dst,
            const tensor& src
        );

        void merge_heads(
            bool add_to,
            tensor& dst,
            const tensor& src
        );

    // -----------------------------------------------------------------------------------

        void geodesic_update(
            tensor& x,
            const tensor& g,
            float scale,
            float bias,
            long depth
        );

        void geodesic_update(
            tensor& x,
            const tensor& g,
            const tensor& params,
            long depth
        );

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

        void tensor_products(
            tensor& out,
            const tensor& a,
            const tensor& b,
            long heads,
            long rank,
            float scale
        );

        void tensor_products_gradient(
            tensor& a_grad,
            tensor& b_grad,
            const tensor& gradient_input,
            const tensor& a,
            const tensor& b,
            long heads,
            long rank,
            float scale
        );

        void token_shift(
            tensor& out,
            const tensor& raw,
            const tensor& alpha,
            const tensor& starts
        );

        void token_shift_gradient(
            tensor& raw_grad,
            tensor& alpha_grad,
            const tensor& gradient_input,
            const tensor& raw,
            const tensor& alpha,
            const tensor& starts
        );

        void scale_head_rows(
            tensor& dest,
            const tensor& src,
            const tensor& head_scale,
            const tensor& row_scale
        );

        void scale_head_rows_gradient(
            tensor& src_grad,
            tensor& head_scale_grad,
            const tensor& gradient_input,
            const tensor& src,
            const tensor& head_scale,
            const tensor& row_scale
        );

        void differential_heads(
            tensor& dest,
            const tensor& heads,
            const tensor& lambda,
            long group
        );

        void differential_heads_gradient(
            tensor& heads_grad,
            tensor& lambda_grad,
            const tensor& gradient_input,
            const tensor& heads,
            const tensor& lambda,
            long group
        );

        /* The channels of a head through one token, as avx2::kernels::mamba3_channels() computes
           them; the functions below run their own loop when given none. */
        typedef void (*mamba3_channels_kernel)(size_t, size_t, size_t, float*, const float*, const float*,
            const float*, const float*, const float*, float, float*);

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
            float eps,
            mamba3_channels_kernel channels = nullptr
        );

        // The same step without checkpoints, for the callers that only run the layer.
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
            float eps,
            mamba3_channels_kernel channels = nullptr
        );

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
            float eps,
            mamba3_channels_kernel channels = nullptr
        );

    // -----------------------------------------------------------------------------------

        void causal_conv1d(
            resizable_tensor& out,
            const tensor& x,
            const tensor& w,
            long dilation,
            bool apply_silu,
            const tensor& history
        );

        void causal_conv1d_gradient(
            tensor& x_grad,
            tensor& w_grad,
            const tensor& gradient_input,
            const tensor& x,
            const tensor& w,
            long dilation,
            bool apply_silu,
            const tensor& history
        );

        /* One token through the state of a head of a gated delta network, and the same token
           backward, as avx2::kernels::delta_rule_token() and delta_rule_token_gradient() compute
           them; the functions below run their own loops when given none. */
        typedef void (*delta_rule_token_kernel)(size_t, size_t, float*, const float*, const float*,
            const float*, float, float, float*, float*, float*);
        typedef void (*delta_rule_gradient_kernel)(size_t, size_t, const float*, const float*,
            const float*, const float*, const float*, float, float, float*, float*, float*, float*,
            float*, float*, float*);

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
            long chunk,
            delta_rule_token_kernel token = nullptr
        );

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
            long chunk,
            delta_rule_token_kernel token = nullptr,
            delta_rule_gradient_kernel gradient = nullptr
        );

        void delta_rule_gates(
            tensor& gates,
            const tensor& raw,
            const tensor& decay,
            const tensor& bias
        );

        void delta_rule_gates_gradient(
            tensor& raw_grad,
            tensor& decay_grad,
            tensor& bias_grad,
            const tensor& gradient_input,
            const tensor& raw,
            const tensor& decay,
            const tensor& bias
        );

        void hyper_mix(
            tensor& out,
            const tensor& x,
            const tensor& weights,
            long streams
        );

        void hyper_mix_gradient(
            tensor& x_grad,
            tensor& weights_grad,
            const tensor& gradient_input,
            const tensor& x,
            const tensor& weights,
            long streams
        );

        void hyper_inject(
            tensor& out,
            const tensor& x,
            const tensor& y,
            const tensor& inject
        );

        void hyper_inject_gradient(
            tensor& y_grad,
            tensor& inject_grad,
            const tensor& gradient_input,
            const tensor& y,
            const tensor& inject
        );

    // -----------------------------------------------------------------------------------

        class pooling
        {
        public:

            pooling(const pooling&) = delete;
            pooling& operator=(const pooling&) = delete;

            pooling (
            );

            void clear(
            );

            void setup_max_pooling(
                int window_height,
                int window_width,
                int stride_y,
                int stride_x,
                int padding_y,
                int padding_x
            );

            void setup_avg_pooling(
                int window_height,
                int window_width,
                int stride_y,
                int stride_x,
                int padding_y,
                int padding_x
            );

            bool does_max_pooling(
            ) const { return do_max_pooling; }

            void operator() (
                resizable_tensor& dest,
                const tensor& src
            );

            void get_gradient(
                const tensor& gradient_input, 
                const tensor& dest,
                const tensor& src,
                tensor& grad 
            );

        private:
            int window_height;
            int window_width;
            int stride_y;
            int stride_x;
            int padding_y;
            int padding_x;
            bool do_max_pooling;

        };

    // -----------------------------------------------------------------------------------

        class tensor_conv
        {
        public:
            tensor_conv(const tensor_conv&) = delete;
            tensor_conv& operator=(const tensor_conv&) = delete;

            tensor_conv() {}

            void clear(
            ) {}

            void setup(
                const tensor& data,    /* not used but required for interface */
                const tensor& filters, /* not used but required for interface */
                int stride_y,
                int stride_x,
                int padding_y,
                int padding_x
            ) 
            {
                (void)data;    /* silence compiler */
                DLIB_CASSERT(stride_y > 0 && stride_x > 0);
                DLIB_CASSERT(0 <= padding_y && padding_y < filters.nr());
                DLIB_CASSERT(0 <= padding_x && padding_x < filters.nc());
                last_stride_y = stride_y;
                last_stride_x = stride_x;
                last_padding_y = padding_y;
                last_padding_x = padding_x;            
            }

             void operator() (
                const bool add_to_output,
                resizable_tensor& output,
                const tensor& data,
                const tensor& filters
            );

             void operator() (
                const bool add_to_output,
                tensor& output,
                const tensor& data,
                const tensor& filters
            );

            void operator() (
                const bool add_to_output,
                resizable_tensor& output,
                const tensor& data,
                const tensor& filters,
                const tensor& biases,
                bool use_relu
            );

            void operator() (
                const bool add_to_output,
                tensor& output,
                const tensor& data,
                const tensor& filters,
                const tensor& biases,
                bool use_relu
            );

            void get_gradient_for_data (
                const bool add_to_output,
                const tensor& gradient_input, 
                const tensor& filters,
                tensor& data_gradient
            );

            void get_gradient_for_filters (
                const bool add_to_output,
                const tensor& gradient_input, 
                const tensor& data,
                tensor& filters_gradient
            );

        private:

            long last_stride_y = 0;
            long last_stride_x = 0;
            long last_padding_y = 0;
            long last_padding_x = 0;
        };

    // -----------------------------------------------------------------------------------

        void copy_tensor(
            bool add_to,
            tensor& dest,
            size_t dest_k_offset,
            const tensor& src,
            size_t src_k_offset,
            size_t count_k
        );

    // -----------------------------------------------------------------------------------

        void copy_tensor(
            bool add_to,
            tensor& dest,
            size_t dk, size_t dnr, size_t dnc,
            const tensor& src,
            size_t sk, size_t snr, size_t snc,
            size_t k, size_t nr, size_t nc
        );

    // -----------------------------------------------------------------------------------

        void transpose(
            bool add_to,
            tensor& dest,
            const tensor& src
        );

    // -----------------------------------------------------------------------------------

    class compute_loss_binary_log_per_pixel
    {

        /*! The point of this class is to compute the loss for loss_binary_log_per_pixel_
            on the cpu to provide an analogous implementation of the cuda version
        !*/
    public:
        compute_loss_binary_log_per_pixel(
        )
        {
        }

        template <
            typename const_label_iterator
            >
        void operator()(
            const_label_iterator truth,
            const tensor& output_tensor,
            tensor& grad,
            double& loss
        ) const
        {
#ifdef DLIB_USE_NPU
            if (!npu::sigmoid(grad, output_tensor))
            {
                npu::cpu_measure measure;
                sigmoid(grad, output_tensor);
            }
#else
            sigmoid(grad, output_tensor);
#endif
            // The loss we output is the average loss over the mini-batch, and also over each element of the matrix output.
            const double scale = 1.0/(output_tensor.num_samples()*output_tensor.nr()*output_tensor.nc());
            loss = 0;
            float* const g = grad.host();
            const float* const out_data = output_tensor.host();
            for (long i = 0; i < output_tensor.num_samples(); ++i, ++truth)
            {
                for (long r = 0; r < output_tensor.nr(); ++r)
                {
                    for (long c = 0; c < output_tensor.nc(); ++c)
                    {
                        const float y = truth->operator()(r, c);
                        const size_t idx = tensor_index(output_tensor, i, 0, r, c);

                        if (y > 0.f)
                        {
                            const float temp = log1pexp(-out_data[idx]);
                            loss += y*scale*temp;
                            g[idx] = y*scale*(g[idx]-1);
                        }
                        else if (y < 0.f)
                        {
                            const float temp = -(-out_data[idx]-log1pexp(-out_data[idx]));
                            loss += -y*scale*temp;
                            g[idx] = -y*scale*g[idx];
                        }
                        else
                        {
                            g[idx] = 0.f;
                        }
                    }
                }
            }
        }
    };

    // -----------------------------------------------------------------------------------

    class compute_loss_cross_entropy_per_token
    {
        /*!
            Host computation behind loss_cross_entropy_per_token_. Cross-entropy over
            every sequence position, each position supervised against the target the
            caller supplies for it: truth[i](t) is the target of position t of sample i,
            and a target equal to ignore_index leaves that position unscored.

            Reading the target from the labels rather than from input[t+1] is what makes
            supervised fine-tuning possible at all. Teacher forcing from the input is the
            same thing for causal pretraining, where the target of a position is by
            construction the next input token, but it silently scores the prompt and the
            padding of a masked dataset, which is the opposite of what such a dataset
            asks for.
              - pad_index: query-side mask. A position whose own input token equals
                pad_index is skipped (its attention output is masked, hence meaningless).
                pad_index < 0 disables it.
              - z_loss_weight: adds z_loss_weight * logsumexp(logits)^2 per supervised
                position; 0 reproduces plain cross-entropy exactly.

            input  : [N, 1, seq_len, 1] token ids as floats.
            output : [N, 1, seq_len, vocab_size] logits.
        !*/
    public:
        compute_loss_cross_entropy_per_token() {}

        template <typename const_label_iterator>
        void operator()(
            const_label_iterator truth,
            const tensor& input_tensor,
            const tensor& output_tensor,
            tensor& grad,
            double& loss,
            long ignore_index,
            double label_smoothing,
            long pad_index,
            double z_loss_weight
            ) const
        {
            DLIB_CASSERT(output_tensor.k() == 1);
            DLIB_CASSERT(input_tensor.k() == 1);
            DLIB_CASSERT(input_tensor.nc() == 1);

            const long batch_size = output_tensor.num_samples();
            const long seq_len = output_tensor.nr();
            const long vocab_size = output_tensor.nc();

            // The scored positions, selected here from the labels, for the device or the kernels for AVX2.
            std::vector<long> rows;
            std::vector<unsigned long> targets;
            const auto select = [&]() {
                const float* in = input_tensor.host();
                for (long i = 0; i < batch_size; ++i)
                    for (long t = 0; t < seq_len; ++t)
                    {
                        const long token = static_cast<long>(in[tensor_index(input_tensor, i, 0, t, 0)]);
                        if (pad_index >= 0 && token == pad_index)
                            continue;
                        const unsigned long target_class = (*(truth + i))(t);
                        if (ignore_index >= 0 && static_cast<long>(target_class) == ignore_index)
                            continue;
                        DLIB_CASSERT(target_class < static_cast<unsigned long>(vocab_size),
                            "Target class " << target_class << " >= vocab_size " << vocab_size);
                        rows.push_back(i * seq_len + t);
                        targets.push_back(target_class);
                    }
            };
            bool selected = false;
#ifdef DLIB_USE_NPU
            if (npu::is_available())
            {
                select();
                selected = true;
                if (npu::cross_entropy_rows(output_tensor, grad, rows, targets, label_smoothing, z_loss_weight, loss))
                    return;
            }
            npu::cpu_measure measure;
#endif
            if (avx2::is_available())
            {
                if (!selected)
                    select();
                if (avx2::cross_entropy_rows(output_tensor, grad, rows, targets, label_smoothing, z_loss_weight,
                        loss))
                    return;
            }

            const float* out_data = output_tensor.host();
            const float* in_data = input_tensor.host();
            float* g = grad.host();

            // A vocabulary of one class has no other class to smooth towards: its target keeps the whole mass.
            const float smooth_target =
                (label_smoothing > 0 && vocab_size > 1) ? 1.0f - static_cast<float>(label_smoothing) : 1.0f;
            const float smooth_other = (label_smoothing > 0 && vocab_size > 1) ?
                static_cast<float>(label_smoothing / (vocab_size - 1)) : 0.0f;
            const float zw = static_cast<float>(z_loss_weight);

            long valid_tokens = 0;
            loss = 0.0;

            for (long i = 0; i < batch_size; ++i)
            {
                for (long t = 0; t < seq_len; ++t)
                {
                    // Query-side padding mask: skip rows whose own token is padding
                    if (pad_index >= 0 &&
                        static_cast<long>(in_data[tensor_index(input_tensor, i, 0, t, 0)]) == pad_index)
                        continue;

                    const unsigned long target_class = (*(truth + i))(t);

                    if (ignore_index >= 0 && static_cast<long>(target_class) == ignore_index)
                        continue;

                    DLIB_CASSERT(target_class < static_cast<unsigned long>(vocab_size),
                        "Target class " << target_class << " >= vocab_size " << vocab_size);

                    valid_tokens++;

                    float max_val = out_data[tensor_index(output_tensor, i, 0, t, 0)];
                    for (long c = 1; c < vocab_size; ++c)
                        max_val = std::max(max_val, out_data[tensor_index(output_tensor, i, 0, t, c)]);

                    float sum_exp = 0.0f;
                    for (long c = 0; c < vocab_size; ++c)
                    {
                        const unsigned long idx = tensor_index(output_tensor, i, 0, t, c);
                        const float e = std::exp(out_data[idx] - max_val);
                        g[idx] = e;
                        sum_exp += e;
                    }

                    const float inv_sum_exp = 1.0f / sum_exp;
                    const float lse = max_val + std::log(sum_exp);
                    const float z_grad_scale = (zw > 0.0f) ? 2.0f * zw * lse : 0.0f;

                    for (long c = 0; c < vocab_size; ++c)
                    {
                        const unsigned long idx = tensor_index(output_tensor, i, 0, t, c);
                        const float softmax_val = g[idx] * inv_sum_exp;

                        const float target_prob = (static_cast<unsigned long>(c) == target_class)
                            ? smooth_target : smooth_other;

                        if (target_prob > 0)
                            loss -= target_prob * std::log(std::max(softmax_val, 1e-10f));

                        g[idx] = softmax_val - target_prob + z_grad_scale * softmax_val;
                    }

                    if (zw > 0.0f)
                        loss += zw * lse * lse;
                }
            }

            if (valid_tokens > 0)
            {
                const float inv_valid = 1.0f / valid_tokens;
                loss *= inv_valid;
                for (size_t n = 0; n < grad.size(); ++n)
                    g[n] *= inv_valid;
            }
            else
            {
                loss = 0.0;
            }
        }
    };

    class compute_loss_cross_entropy_per_token_multi
    {
        /*!
            Multi-index variant of compute_loss_cross_entropy_per_token: a position is
            excluded when its target token appears in ignore_indices (instruct prompt
            masking). The pad_index query mask and the z-loss term behave as in the
            single-index variant. pad_index must be set explicitly here, as the ignore
            set typically contains prompt markers rather than the pad token.
        !*/
    public:
        compute_loss_cross_entropy_per_token_multi() {}

        template <typename const_label_iterator>
        void operator()(
            const_label_iterator truth,
            const tensor& input_tensor,
            const tensor& output_tensor,
            tensor& grad,
            double& loss,
            const std::vector<long>& ignore_indices,
            double label_smoothing,
            long pad_index,
            double z_loss_weight
            ) const
        {
            DLIB_CASSERT(output_tensor.k() == 1);
            DLIB_CASSERT(input_tensor.k() == 1);
            DLIB_CASSERT(input_tensor.nc() == 1);

            const long batch_size = output_tensor.num_samples();
            const long seq_len = output_tensor.nr();
            const long vocab_size = output_tensor.nc();

            const float* out_data = output_tensor.host();
            const float* in_data = input_tensor.host();
            float* g = grad.host();

            // A vocabulary of one class has no other class to smooth towards: its target keeps the whole mass.
            const float smooth_target =
                (label_smoothing > 0 && vocab_size > 1) ? 1.0f - static_cast<float>(label_smoothing) : 1.0f;
            const float smooth_other = (label_smoothing > 0 && vocab_size > 1) ?
                static_cast<float>(label_smoothing / (vocab_size - 1)) : 0.0f;
            const float zw = static_cast<float>(z_loss_weight);

            std::vector<long> sorted_ignore(ignore_indices);
            std::sort(sorted_ignore.begin(), sorted_ignore.end());
            auto is_ignored = [&](long target) -> bool
                { return std::binary_search(sorted_ignore.begin(), sorted_ignore.end(), target); };

            // The scored positions, selected here from the labels, for the device or the kernels for AVX2.
            std::vector<long> rows;
            std::vector<unsigned long> targets;
            const auto select = [&]() {
                for (long i = 0; i < batch_size; ++i)
                    for (long t = 0; t < seq_len; ++t)
                    {
                        const long token = static_cast<long>(in_data[tensor_index(input_tensor, i, 0, t, 0)]);
                        if (pad_index >= 0 && token == pad_index)
                            continue;
                        const unsigned long target_class = (*(truth + i))(t);
                        if (is_ignored(static_cast<long>(target_class)))
                            continue;
                        DLIB_CASSERT(target_class < static_cast<unsigned long>(vocab_size),
                            "Target class " << target_class << " >= vocab_size " << vocab_size);
                        rows.push_back(i * seq_len + t);
                        targets.push_back(target_class);
                    }
            };
            bool selected = false;
#ifdef DLIB_USE_NPU
            if (npu::is_available())
            {
                select();
                selected = true;
                if (npu::cross_entropy_rows(output_tensor, grad, rows, targets, label_smoothing, z_loss_weight, loss))
                    return;
            }
            npu::cpu_measure measure;
#endif
            if (avx2::is_available())
            {
                if (!selected)
                    select();
                if (avx2::cross_entropy_rows(output_tensor, grad, rows, targets, label_smoothing, z_loss_weight,
                        loss))
                    return;
            }

            long valid_tokens = 0;
            loss = 0.0;

            for (long i = 0; i < batch_size; ++i)
            {
                for (long t = 0; t < seq_len; ++t)
                {
                    if (pad_index >= 0 &&
                        static_cast<long>(in_data[tensor_index(input_tensor, i, 0, t, 0)]) == pad_index)
                        continue;

                    const unsigned long target_class = (*(truth + i))(t);

                    if (is_ignored(static_cast<long>(target_class)))
                        continue;

                    DLIB_CASSERT(target_class < static_cast<unsigned long>(vocab_size),
                        "Target class " << target_class << " >= vocab_size " << vocab_size);

                    valid_tokens++;

                    float max_val = out_data[tensor_index(output_tensor, i, 0, t, 0)];
                    for (long c = 1; c < vocab_size; ++c)
                        max_val = std::max(max_val, out_data[tensor_index(output_tensor, i, 0, t, c)]);

                    float sum_exp = 0.0f;
                    for (long c = 0; c < vocab_size; ++c)
                    {
                        const unsigned long idx = tensor_index(output_tensor, i, 0, t, c);
                        const float e = std::exp(out_data[idx] - max_val);
                        g[idx] = e;
                        sum_exp += e;
                    }

                    const float inv_sum_exp = 1.0f / sum_exp;
                    const float lse = max_val + std::log(sum_exp);
                    const float z_grad_scale = (zw > 0.0f) ? 2.0f * zw * lse : 0.0f;

                    for (long c = 0; c < vocab_size; ++c)
                    {
                        const unsigned long idx = tensor_index(output_tensor, i, 0, t, c);
                        const float softmax_val = g[idx] * inv_sum_exp;

                        const float target_prob = (static_cast<unsigned long>(c) == target_class)
                            ? smooth_target : smooth_other;

                        if (target_prob > 0)
                            loss -= target_prob * std::log(std::max(softmax_val, 1e-10f));

                        g[idx] = softmax_val - target_prob + z_grad_scale * softmax_val;
                    }

                    if (zw > 0.0f)
                        loss += zw * lse * lse;
                }
            }

            if (valid_tokens > 0)
            {
                const float inv_valid = 1.0f / valid_tokens;
                loss *= inv_valid;
                for (size_t n = 0; n < grad.size(); ++n)
                    g[n] *= inv_valid;
            }
            else
            {
                loss = 0.0;
            }
        }
    };

    // -----------------------------------------------------------------------------------

    /*!
        The stablemax normalizer of Prieto et al., "Grokking at the Edge of Numerical
        Stability" (2025). Each logit x is mapped through s(x) = x + 1 for x >= 0 and
        s(x) = 1/(1 - x) below zero, and the probabilities are s(x_c) / sum_k s(x_k).

        s is positive, increasing and continuously differentiable, with s(0) = 1 and
        s'(0) = 1 on both sides. It grows linearly where the exponential grows
        exponentially, so a confident prediction does not round its probability to exactly
        one in floating point, the failure the paper calls softmax collapse. Being
        increasing, it leaves the most likely class where the logits put it.
    !*/
    inline double stablemax_value (double x) { return x >= 0 ? x + 1 : 1 / (1 - x); }
    inline double stablemax_slope (double x) { return x >= 0 ? 1 : 1 / ((1 - x) * (1 - x)); }

    class compute_loss_stablemax_cross_entropy_per_token
    {
        /*!
            Host computation behind loss_stablemax_cross_entropy_per_token_, a per-position
            cross-entropy under the stablemax normalizer, each position supervised against
            the target the caller supplies for it, truth[i](t).

            With target distribution q (one-hot, or smoothed: 1 - label_smoothing on the
            target and label_smoothing / (vocab_size - 1) elsewhere, one-hot over a vocabulary
            of one class) and S = sum_k s(x_k):
                loss(t) = log S - sum_c q_c log s(x_c)
                dloss/dx_c = s'(x_c) * (1/S - q_c / s(x_c))
            computed in double precision, as the reference implementation does.

              - ignore_indices: a position whose target appears here is unscored.
              - pad_index: query-side mask. A position whose own input token equals
                pad_index is skipped. pad_index < 0 disables it.

            The loss and the gradient are averaged over the positions scored.

            input  : [N, 1, seq_len, 1] token ids as floats.
            output : [N, 1, seq_len, vocab_size] logits.
        !*/
    public:
        compute_loss_stablemax_cross_entropy_per_token() {}

        template <typename const_label_iterator>
        void operator()(
            const_label_iterator truth,
            const tensor& input_tensor,
            const tensor& output_tensor,
            tensor& grad,
            double& loss,
            const std::vector<long>& ignore_indices,
            double label_smoothing,
            long pad_index
            ) const
        {
            DLIB_CASSERT(output_tensor.k() == 1);
            DLIB_CASSERT(input_tensor.k() == 1);
            DLIB_CASSERT(input_tensor.nc() == 1);

            const long batch_size = output_tensor.num_samples();
            const long seq_len = output_tensor.nr();
            const long vocab_size = output_tensor.nc();

            const float* out_data = output_tensor.host();
            const float* in_data = input_tensor.host();
            float* g = grad.host();

            // A vocabulary of one class has no other class to smooth towards: its target keeps the whole mass.
            const double smooth_target = label_smoothing > 0 && vocab_size > 1 ? 1.0 - label_smoothing : 1.0;
            const double smooth_other =
                label_smoothing > 0 && vocab_size > 1 ? label_smoothing / (vocab_size - 1) : 0.0;

            auto is_ignored = [&](long target) {
                return std::find(ignore_indices.begin(), ignore_indices.end(), target) != ignore_indices.end();
            };

            long valid_tokens = 0;
            double total = 0.0;

            for (long i = 0; i < batch_size; ++i)
            {
                for (long t = 0; t < seq_len; ++t)
                {
                    const unsigned long base = tensor_index(output_tensor, i, 0, t, 0);
                    const unsigned long target_class = (*(truth + i))(t);

                    const bool skipped = (pad_index >= 0 &&
                        static_cast<long>(in_data[tensor_index(input_tensor, i, 0, t, 0)]) == pad_index) ||
                        is_ignored(static_cast<long>(target_class));
                    if (skipped)
                    {
                        for (long c = 0; c < vocab_size; ++c) g[base + c] = 0;
                        continue;
                    }

                    DLIB_CASSERT(target_class < static_cast<unsigned long>(vocab_size),
                        "Target class " << target_class << " >= vocab_size " << vocab_size);
                    ++valid_tokens;

                    double sum = 0;
                    for (long c = 0; c < vocab_size; ++c)
                        sum += stablemax_value(out_data[base + c]);
                    const double inv_sum = 1 / sum;

                    double pos_loss = std::log(sum);
                    for (long c = 0; c < vocab_size; ++c)
                    {
                        const double x = out_data[base + c];
                        const double sx = stablemax_value(x);
                        const double q = static_cast<unsigned long>(c) == target_class ? smooth_target : smooth_other;
                        if (q > 0)
                            pos_loss -= q * std::log(sx);
                        g[base + c] = static_cast<float>(stablemax_slope(x) * (inv_sum - q / sx));
                    }
                    total += pos_loss;
                }
            }

            if (valid_tokens > 0)
            {
                const double inv_valid = 1.0 / valid_tokens;
                loss = total * inv_valid;
                for (size_t n = 0; n < grad.size(); ++n)
                    g[n] = static_cast<float>(g[n] * inv_valid);
            }
            else
            {
                loss = 0.0;
            }
        }
    };

    // -----------------------------------------------------------------------------------

    class compute_loss_halting_cross_entropy_per_token
    {
        /*!
            Host computation behind loss_halting_cross_entropy_per_token_.

            The output holds vocab_size = nc - 1 token logits per position followed by one
            halting logit. Every position except halting_position is scored against its
            target, under softmax or stablemax, unless the target equals ignore_index
            (ignore_index < 0 scores every target). The token loss of a sample is the mean
            over its scored positions, and the batch's is the mean over samples.

            A sample is exact when the largest token logit of every scored position is at
            its target. The halting logit h read at halting_position is trained by binary
            cross-entropy towards exactness, softplus(h) - exact * h, averaged over samples
            and weighted by halting_weight.

            On return, halting_logits[i], exact[i] and token_accuracy[i] hold, for each
            sample, the halting logit read, whether the sample was exact, and the fraction
            of its scored positions whose largest logit is at the target.
        !*/
    public:
        compute_loss_halting_cross_entropy_per_token() {}

        template <typename const_label_iterator>
        void operator()(
            const_label_iterator truth,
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
            ) const
        {
            DLIB_CASSERT(output_tensor.k() == 1 && output_tensor.nc() >= 2);
            DLIB_CASSERT(0 <= halting_position && halting_position < output_tensor.nr());

            const long batch_size = output_tensor.num_samples();
            const long seq_len = output_tensor.nr();
            const long channels = output_tensor.nc();
            const long vocab_size = channels - 1;

            const float* out_data = output_tensor.host();
            float* g = grad.host();

            halting_logits.assign(batch_size, 0.0f);
            exact.assign(batch_size, 0);
            token_accuracy.assign(batch_size, 0.0f);
            token_loss = 0;
            halting_loss = 0;

            std::vector<double> probs(vocab_size);
            for (long i = 0; i < batch_size; ++i)
            {
                long scored = 0, right = 0;
                double sample_loss = 0;
                for (long t = 0; t < seq_len; ++t)
                {
                    const unsigned long base = tensor_index(output_tensor, i, 0, t, 0);
                    const unsigned long target_class = (*(truth + i))(t);
                    for (long c = 0; c < channels; ++c) g[base + c] = 0;

                    if (t == halting_position ||
                        (ignore_index >= 0 && static_cast<long>(target_class) == ignore_index))
                        continue;

                    DLIB_CASSERT(target_class < static_cast<unsigned long>(vocab_size),
                        "Target class " << target_class << " >= vocab_size " << vocab_size);
                    ++scored;

                    long best = 0;
                    for (long c = 1; c < vocab_size; ++c)
                        if (out_data[base + c] > out_data[base + best]) best = c;
                    if (static_cast<unsigned long>(best) == target_class) ++right;

                    if (stablemax)
                    {
                        double sum = 0;
                        for (long c = 0; c < vocab_size; ++c)
                            sum += stablemax_value(out_data[base + c]);
                        const double inv_sum = 1 / sum;
                        sample_loss += std::log(sum) - std::log(stablemax_value(out_data[base + target_class]));
                        for (long c = 0; c < vocab_size; ++c)
                        {
                            const double x = out_data[base + c];
                            const double q = static_cast<unsigned long>(c) == target_class ? 1.0 : 0.0;
                            g[base + c] = static_cast<float>(stablemax_slope(x) * (inv_sum - q / stablemax_value(x)));
                        }
                    }
                    else
                    {
                        const double max_val = out_data[base + best];
                        double sum = 0;
                        for (long c = 0; c < vocab_size; ++c)
                        {
                            probs[c] = std::exp(out_data[base + c] - max_val);
                            sum += probs[c];
                        }
                        sample_loss += max_val + std::log(sum) - out_data[base + target_class];
                        for (long c = 0; c < vocab_size; ++c)
                        {
                            const double q = static_cast<unsigned long>(c) == target_class ? 1.0 : 0.0;
                            g[base + c] = static_cast<float>(probs[c] / sum - q);
                        }
                    }
                }

                // The token gradient of this sample takes the sample's mean and the batch's.
                const double token_scale = 1.0 / (std::max(scored, 1L) * (double)batch_size);
                for (long t = 0; t < seq_len; ++t)
                {
                    const unsigned long base = tensor_index(output_tensor, i, 0, t, 0);
                    for (long c = 0; c < vocab_size; ++c)
                        g[base + c] = static_cast<float>(g[base + c] * token_scale);
                }
                token_loss += sample_loss / std::max(scored, 1L);

                const bool is_exact = right == scored;
                const unsigned long hidx = tensor_index(output_tensor, i, 0, halting_position, vocab_size);
                const double h = out_data[hidx];
                const double y = is_exact ? 1.0 : 0.0;
                halting_loss += std::max(h, 0.0) - h * y + std::log1p(std::exp(-std::abs(h)));
                g[hidx] = static_cast<float>(halting_weight * (1 / (1 + std::exp(-h)) - y) / batch_size);

                halting_logits[i] = static_cast<float>(h);
                exact[i] = is_exact ? 1 : 0;
                token_accuracy[i] = scored > 0 ? static_cast<float>(right) / scored : 1.0f;
            }

            token_loss /= batch_size;
            halting_loss /= batch_size;
        }
    };

    // -----------------------------------------------------------------------------------

    class compute_loss_multiclass_log_per_pixel
    {

        /*! The point of this class is to compute the loss for loss_multiclass_log_per_pixel_
            on the cpu to provide an analogous implementation of the cuda version
        !*/
    public:
        compute_loss_multiclass_log_per_pixel(
        )
        {
        }

        template <
            typename const_label_iterator
            >
        void operator()(
            const_label_iterator truth,
            const tensor& output_tensor,
            tensor& grad,
            double& loss
        ) const
        {
#ifdef DLIB_USE_NPU
            if (!npu::softmax(grad, output_tensor, operation_mode::CHANNEL_WISE))
            {
                npu::cpu_measure measure;
                softmax(grad, output_tensor);
            }
#else
            softmax(grad, output_tensor);
#endif
            // The loss we output is the average loss over the mini-batch, and also over each element of the matrix output.
            const double scale = 1.0 / (output_tensor.num_samples() * output_tensor.nr() * output_tensor.nc());
            loss = 0;
            float* const g = grad.host();
            for (long i = 0; i < output_tensor.num_samples(); ++i, ++truth)
            {
                for (long r = 0; r < output_tensor.nr(); ++r)
                {
                    for (long c = 0; c < output_tensor.nc(); ++c)
                    {
                        const uint16_t y = truth->operator()(r, c);
                        // The network must produce a number of outputs that is equal to the number
                        // of labels when using this type of loss.
                        DLIB_CASSERT(static_cast<long>(y) < output_tensor.k() || y == label_to_ignore,
                                        "y: " << y << ", output_tensor.k(): " << output_tensor.k());
                        for (long k = 0; k < output_tensor.k(); ++k)
                        {
                            const size_t idx = tensor_index(output_tensor, i, k, r, c);
                            if (k == y)
                            {
                                loss += scale*-safe_log(g[idx]);
                                g[idx] = scale*(g[idx] - 1);
                            }
                            else if (y == label_to_ignore)
                            {
                                g[idx] = 0.f;
                            }
                            else
                            {
                                g[idx] = scale*g[idx];
                            }
                        }
                    }
                }
            }
        }
    private:
        static const uint16_t label_to_ignore = std::numeric_limits<uint16_t>::max();
    };

    // -----------------------------------------------------------------------------------

    class compute_loss_multiclass_log_per_pixel_weighted
    {

        /*! The point of this class is to compute the loss for loss_multiclass_log_per_pixel_weighted_
            on the cpu to provide an analogous implementation of the cuda version
        !*/
    public:
        compute_loss_multiclass_log_per_pixel_weighted(
        )
        {
        }

        template <
            typename const_label_iterator
            >
        void operator()(
            const_label_iterator truth,
            const tensor& output_tensor,
            tensor& grad,
            double& loss
        ) const
        {
#ifdef DLIB_USE_NPU
            if (!npu::softmax(grad, output_tensor, operation_mode::CHANNEL_WISE))
            {
                npu::cpu_measure measure;
                softmax(grad, output_tensor);
            }
#else
            softmax(grad, output_tensor);
#endif
            // The loss we output is the weighted average loss over the mini-batch, and also over each element of the matrix output.
            const double scale = 1.0 / (output_tensor.num_samples() * output_tensor.nr() * output_tensor.nc());
            loss = 0;
            float* const g = grad.host();
            for (long i = 0; i < output_tensor.num_samples(); ++i, ++truth)
            {
                for (long r = 0; r < output_tensor.nr(); ++r)
                {
                    for (long c = 0; c < output_tensor.nc(); ++c)
                    {
                        const weighted_label<uint16_t>& weighted_label = truth->operator()(r, c);
                        const uint16_t y = weighted_label.label;
                        const float weight = weighted_label.weight;
                        // The network must produce a number of outputs that is equal to the number
                        // of labels when using this type of loss.
                        DLIB_CASSERT(static_cast<long>(y) < output_tensor.k() || weight == 0.f,
                                        "y: " << y << ", output_tensor.k(): " << output_tensor.k());
                        for (long k = 0; k < output_tensor.k(); ++k)
                        {
                            const size_t idx = tensor_index(output_tensor, i, k, r, c);
                            if (k == y)
                            {
                                loss += weight*scale*-safe_log(g[idx]);
                                g[idx] = weight*scale*(g[idx] - 1);
                            }
                            else
                            {
                                g[idx] = weight*scale*g[idx];
                            }
                        }
                    }
                }
            }
        }

    };

    // -----------------------------------------------------------------------------------

    class compute_loss_mean_squared_per_channel_and_pixel
    {
        /*! The point of this class is to compute the loss for loss_mean_squared_per_channel_and_pixel_
            on the cpu to provide an analogous implementation of the cuda version
        !*/
        public:

            compute_loss_mean_squared_per_channel_and_pixel(
            )
            {
            }

        template <
            typename const_label_iterator
            >
        void operator()(
            const_label_iterator truth,
            const tensor& output_tensor,
            tensor& grad,
            double& loss
        ) const
        {
#ifdef DLIB_USE_NPU
            {
                auto fill = [&](float* targets)
                {
                    const_label_iterator t = truth;
                    for (long i = 0; i < output_tensor.num_samples(); ++i, ++t)
                        for (long k = 0; k < output_tensor.k(); ++k)
                            for (long r = 0; r < output_tensor.nr(); ++r)
                                for (long c = 0; c < output_tensor.nc(); ++c)
                                    targets[tensor_index(output_tensor, i, k, r, c)] = (*t)[k].operator()(r, c);
                };
                if (npu::mean_squared_per_pixel(output_tensor, fill, grad, loss))
                    return;
            }
            npu::cpu_measure measure;
#endif
            // The loss we output is the average loss over the mini-batch, and also over each element of the matrix output.
            const double scale = 1.0 / (output_tensor.num_samples() * output_tensor.k() * output_tensor.nr() * output_tensor.nc());
            loss = 0;
            float* const g = grad.host();
            const float* out_data = output_tensor.host();
            for (long i = 0; i < output_tensor.num_samples(); ++i, ++truth)
            {
                for (long k = 0; k < output_tensor.k(); ++k)
                {
                    for (long r = 0; r < output_tensor.nr(); ++r)
                    {
                        for (long c = 0; c < output_tensor.nc(); ++c)
                        {
                            const float y = (*truth)[k].operator()(r, c);
                            const size_t idx = tensor_index(output_tensor, i, k, r, c);
                            const float temp1 = y - out_data[idx];
                            const float temp2 = scale*temp1;
                            loss += temp2*temp1;
                            g[idx] = -temp2;
                        }
                    }
                }
            }
        }

    };

    // -----------------------------------------------------------------------------------

    } 
}

#ifdef NO_MAKEFILE
#include "cpu_dlib.cpp"
#endif

#endif // DLIB_DNN_CPU_H_


