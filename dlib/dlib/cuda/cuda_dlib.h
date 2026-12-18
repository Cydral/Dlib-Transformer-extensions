// Copyright (C) 2015  Davis E. King (davis@dlib.net)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_DNN_CuDA_H_
#define DLIB_DNN_CuDA_H_


#include "tensor.h"
#include <vector>
#include "../geometry/rectangle.h"
#include "../dnn/utilities.h"

namespace dlib
{
    namespace cuda 
    {

    // ----------------------------------------------------------------------------------------

        void set_device (
            int dev
        );

        int get_device (
        );

        int get_num_devices (
        );

        std::string get_device_name (
            int device
        );

        void set_current_device_blocking_sync(
        );

        bool can_access_peer (int device_id, int peer_device_id);
        bool can_access_peer (const tensor& device, const tensor& peer_device);

        void device_synchronize (int dev);
        void device_synchronize (const tensor& dev);


        class raii_set_device
        {
        public:
            raii_set_device() = delete;
            raii_set_device(const raii_set_device&) = delete;
            raii_set_device& operator=(const raii_set_device&) = delete;

            raii_set_device(int dev)
            {
                prev_dev = get_device();
                set_device(dev);
            }

            raii_set_device(const tensor& dev)
            {
                prev_dev = get_device();
                set_device(dev.device_id());
            }

            void operator() (int dev)
            {
                set_device(dev);
            }

            void operator() (const tensor& dev)
            {
                set_device(dev.device_id());
            }

            ~raii_set_device() noexcept(false)
            {
                set_device(prev_dev);
            }

        private:
            int prev_dev;
        };


#ifdef DLIB_USE_CUDA

        class enable_peer_access
        {
        public:

            enable_peer_access() = delete;
            enable_peer_access(const enable_peer_access&) = delete;
            enable_peer_access& operator=(const enable_peer_access&) = delete;

            enable_peer_access(
                int device_id,
                int peer_device_id
            );

            enable_peer_access(
                const tensor& device,
                const tensor& peer_device
            ) : enable_peer_access(device.device_id(), peer_device.device_id())
            {}

            ~enable_peer_access() noexcept(false);

        private:

            bool call_disable;
            int device_id;
            int peer_device_id;
        };

    // -----------------------------------------------------------------------------------

        void inverse_norms (
            resizable_tensor& invnorms,
            const tensor& data,
            const double eps
        );

        void inverse_sqrt(
            tensor& dest,
            const tensor& src,
            const double eps
        );

        void divide_by_sqrt(
            tensor& dest,
            const tensor& num,
            const tensor& sqnorm,
            const double eps
        );

        void dot_prods (
            resizable_tensor& out,
            const tensor& lhs,
            const tensor& rhs
        );

        void dot_prods (
            bool add_to,
            tensor& out,
            const tensor& lhs,
            const tensor& rhs
        );

        void scale_columns (
            tensor& out,
            const tensor& m,
            const tensor& v
        );

        void scale_rows (
            tensor& out,
            const tensor& m,
            const tensor& v
        );

        void scale_rows2 (
            float beta, 
            tensor& out,
            const tensor& m1,
            const tensor& m2,
            const tensor& v1,
            const tensor& v2
        );

        void exp (
            tensor& dest,
            const tensor& src
        );

        void log (
            tensor& dest,
            const tensor& src
        );

        void log10 (
            tensor& dest,
            const tensor& src
        );

    // ------------------------------------------------------------------------------------

        void set_tensor (
            tensor& t,
            float value
        );

        void scale_tensor (
            tensor& t,
            float value
        );

    // ------------------------------------------------------------------------------------

        void multiply (
            bool add_to,
            tensor& dest,
            const tensor& src1,
            const tensor& src2
        );

        void multiply_conv (
            bool add_to,
            tensor& dest,
            const tensor& src1,
            const tensor& src2
        );

        void multiply_zero_padded (
            bool add_to,
            tensor& dest,
            const tensor& src1,
            const tensor& src2
        );

        void scale_channels (
            bool add_to,
            tensor& dest,
            const tensor& src,
            const tensor& scales
        );

        void add (
            tensor& dest,
            const tensor& src1,
            const tensor& src2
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
            const tensor& src,
            const float A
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
            const float A,
            const float B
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

        // Note that this function isn't in the tt:: namespace because add_scaled() is
        // called by cuda::add() so we don't need a tt:: version of add_scaled().  
        void add_scaled(
            tensor& dest,
            const float scale,
            const tensor& src
        );

        void add_cv_to_all_columns(
            float beta,
            tensor& dest,
            float alpha,
            const tensor& src
        );

        void add_to_all_samples(
            float beta,
            tensor& dest,
            float alpha,
            const tensor& src
        );
        /*!
            requires
                - src.num_samples() == 1
                - src.k() == dest.k() && src.nr() == dest.nr() && src.nc() == dest.nc()
            ensures
                - performs: dest = beta*dest + alpha*src, src added to each sample of dest, as
                  the biases of a layer are.  With beta == 0, dest becomes alpha*src whatever
                  it held.  The kernel is one of dlib, so that cuDNN need not load the
                  libraries of its engines for this broadcast.
        !*/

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

        void assign_bias_gradient (
            tensor& grad,
            const tensor& gradient_input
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

    // ----------------------------------------------------------------------------------------

        void dot (
            const tensor& a,
            const tensor& b,
            tensor& result,
            size_t idx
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

    // ----------------------------------------------------------------------------------------

        void leaky_relu (
            tensor& dest,
            const tensor& src,
            const float alpha
        );

        void leaky_relu_gradient (
            tensor& grad,
            const tensor& src,
            const tensor& gradient_input,
            const float alpha
        );

    // ----------------------------------------------------------------------------------------

        void mish (
            tensor& dest,
            const tensor& src
        );

        void mish_gradient (
            tensor& grad,
            const tensor& src,
            const tensor& gradient_input
        );

    // ----------------------------------------------------------------------------------------

        void clipped_relu (
            tensor& dest,
            const tensor& src,
            const float coef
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
            const tensor& src,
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
            const tensor& src,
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

    // ----------------------------------------------------------------------------------------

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

    // ----------------------------------------------------------------------------------------

        void copy_tensor(
            bool add_to,
            tensor& dest,
            size_t dest_k_offset,
            const tensor& src,
            size_t src_k_offset,
            size_t count_k
        );

    // ----------------------------------------------------------------------------------------

        void copy_tensor(
            bool add_to,
            tensor& dest,
            size_t dk, size_t dnr, size_t dnc,
            const tensor& src,
            size_t sk, size_t snr, size_t snc,
            size_t k, size_t nr, size_t nc
        );
 
    // ----------------------------------------------------------------------------------------

        void transpose(
            bool add_to,
            tensor& dest,
            const tensor& src
        );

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

    // ----------------------------------------------------------------------------------------

        void apply_rotary_positional_embedding(
            bool is_backward,
            tensor& data,
            const tensor& cos_cache,
            const tensor& sin_cache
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

    // ----------------------------------------------------------------------------------------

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
            float eps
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
            float eps
        );

    // ----------------------------------------------------------------------------------------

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
            long chunk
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

    // ----------------------------------------------------------------------------------------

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
        /*!
            The functions of the same names of tensor_tools.h, one block of threads a row: the
            logits stay on the device, the rows, targets, log-sum-exps and coefficients going
            to it and two values a row coming back.  The reductions of a row follow an order
            that never changes, so that two calls give the same values.
        !*/

    // ----------------------------------------------------------------------------------------

        class compute_loss_cross_entropy_per_token
        {
            /*!
                CUDA computation behind loss_cross_entropy_per_token_. Same semantics as
                compute_loss_cross_entropy_per_logit, plus a query-side pad_index mask and
                an optional z-loss term (z_loss_weight). pad_index < 0 and
                z_loss_weight == 0 reproduce the plain per-position cross-entropy.
            !*/
        public:
            compute_loss_cross_entropy_per_token() {}

            template <typename const_label_iterator>
            void operator() (
                const_label_iterator truth,
                const tensor& input_tensor,
                const tensor& subnetwork_output,
                tensor& gradient,
                double& loss,
                long ignore_index,
                double label_smoothing,
                long pad_index,
                double z_loss_weight
                ) const
            {
                /* One target per position now, not one per sample: the whole label matrix
                   travels to the device, laid out sample-major so that the kernel indexes
                   it as truth[i * seq_len + t]. */
                const long samples = subnetwork_output.num_samples();
                const long seq_len = subnetwork_output.nr();
                const size_t count = static_cast<size_t>(samples) * static_cast<size_t>(seq_len);
                std::vector<unsigned long> host_truth(count);
                for (long i = 0; i < samples; ++i, ++truth)
                {
                    const auto& labels = *truth;
                    DLIB_CASSERT(labels.nr() == seq_len,
                        "The label column must have one entry per sequence position: got "
                        << labels.nr() << " for a sequence of " << seq_len << ".");
                    for (long t = 0; t < seq_len; ++t)
                        host_truth[static_cast<size_t>(i) * seq_len + t] = labels(t);
                }

                /* The targets come first in the buffer, the scalar loss after them.

                   The other order looks harmless and is not: a float takes the first four
                   bytes, so an array of eight-byte targets placed behind it starts on a
                   four-byte boundary, and the kernel reading it performs a misaligned
                   eight-byte load. The device reports "misaligned address", then every
                   later CUDA call echoes the same sticky error, which is why the failure
                   surfaces far from its cause. Targets first, and every offset that
                   follows is a multiple of eight. */
                buf = device_global_buffer(count * sizeof(unsigned long) + sizeof(float));
                memcpy(buf, host_truth.data(), count * sizeof(unsigned long));
                auto truth_buf = static_pointer_cast<const unsigned long>(buf, count);
                cuda_data_ptr<float> loss_buf = static_pointer_cast<float>(
                    buf + count * sizeof(unsigned long), 1);
                do_work(loss_buf, truth_buf, input_tensor, subnetwork_output, gradient, loss,
                    ignore_index, label_smoothing, pad_index, z_loss_weight);
            }

        private:
            static void do_work(
                cuda_data_ptr<float> loss_work_buffer,
                cuda_data_ptr<const unsigned long> truth_buffer,
                const tensor& input_tensor,
                const tensor& subnetwork_output,
                tensor& gradient,
                double& loss,
                long ignore_index,
                double label_smoothing,
                long pad_index,
                double z_loss_weight
            );

            mutable cuda_data_void_ptr buf;
        };

        class compute_loss_cross_entropy_per_token_multi
        {
            /*!
                Multi-index variant of compute_loss_cross_entropy_per_token. A position is
                excluded when its target token appears in ignore_indices. pad_index and
                z_loss_weight behave as in the single-index variant.
            !*/
        public:
            compute_loss_cross_entropy_per_token_multi() {}

            template <typename const_label_iterator>
            void operator() (
                const_label_iterator truth,
                const tensor& input_tensor,
                const tensor& subnetwork_output,
                tensor& gradient,
                double& loss,
                const std::vector<long>& ignore_indices,
                double label_smoothing,
                long pad_index,
                double z_loss_weight
                ) const
            {
                /* One target per position now, not one per sample: the whole label matrix
                   travels to the device, laid out sample-major so that the kernel indexes
                   it as truth[i * seq_len + t]. */
                const long samples = subnetwork_output.num_samples();
                const long seq_len = subnetwork_output.nr();
                const size_t count = static_cast<size_t>(samples) * static_cast<size_t>(seq_len);
                std::vector<unsigned long> host_truth(count);
                for (long i = 0; i < samples; ++i, ++truth)
                {
                    const auto& labels = *truth;
                    DLIB_CASSERT(labels.nr() == seq_len,
                        "The label column must have one entry per sequence position: got "
                        << labels.nr() << " for a sequence of " << seq_len << ".");
                    for (long t = 0; t < seq_len; ++t)
                        host_truth[static_cast<size_t>(i) * seq_len + t] = labels(t);
                }

                /* The targets come first in the buffer, the scalar loss after them.

                   The other order looks harmless and is not: a float takes the first four
                   bytes, so an array of eight-byte targets placed behind it starts on a
                   four-byte boundary, and the kernel reading it performs a misaligned
                   eight-byte load. The device reports "misaligned address", then every
                   later CUDA call echoes the same sticky error, which is why the failure
                   surfaces far from its cause. Targets first, and every offset that
                   follows is a multiple of eight. */
                buf = device_global_buffer(count * sizeof(unsigned long) + sizeof(float));
                memcpy(buf, host_truth.data(), count * sizeof(unsigned long));
                auto truth_buf = static_pointer_cast<const unsigned long>(buf, count);
                cuda_data_ptr<float> loss_buf = static_pointer_cast<float>(
                    buf + count * sizeof(unsigned long), 1);
                do_work(loss_buf, truth_buf, input_tensor, subnetwork_output, gradient, loss,
                    ignore_indices, label_smoothing, pad_index, z_loss_weight);
            }

        private:
            static void do_work(
                cuda_data_ptr<float> loss_work_buffer,
                cuda_data_ptr<const unsigned long> truth_buffer,
                const tensor& input_tensor,
                const tensor& subnetwork_output,
                tensor& gradient,
                double& loss,
                const std::vector<long>& ignore_indices,
                double label_smoothing,
                long pad_index,
                double z_loss_weight
            );
            mutable cuda_data_void_ptr buf;
        };

    // ----------------------------------------------------------------------------------------

        /*
            Lays the per-position targets out on the host, sample-major, so that a kernel
            reads the target of position t of sample i as truth[i * seq_len + t].
        */
        template <typename const_label_iterator>
        std::vector<unsigned long> gather_token_targets (
            const_label_iterator truth,
            long samples,
            long seq_len
        )
        {
            std::vector<unsigned long> host_truth(static_cast<size_t>(samples) * static_cast<size_t>(seq_len));
            for (long i = 0; i < samples; ++i, ++truth)
            {
                const auto& labels = *truth;
                DLIB_CASSERT(labels.nr() == seq_len,
                    "The label column must have one entry per sequence position: got "
                    << labels.nr() << " for a sequence of " << seq_len << ".");
                for (long t = 0; t < seq_len; ++t)
                    host_truth[static_cast<size_t>(i) * seq_len + t] = labels(t);
            }
            return host_truth;
        }

        class compute_loss_stablemax_cross_entropy_per_token
        {
            /*!
                CUDA computation behind loss_stablemax_cross_entropy_per_token_, with the
                semantics of cpu::compute_loss_stablemax_cross_entropy_per_token.
            !*/
        public:
            compute_loss_stablemax_cross_entropy_per_token() {}

            template <typename const_label_iterator>
            void operator() (
                const_label_iterator truth,
                const tensor& input_tensor,
                const tensor& subnetwork_output,
                tensor& gradient,
                double& loss,
                const std::vector<long>& ignore_indices,
                double label_smoothing,
                long pad_index
                ) const
            {
                const auto host_truth = gather_token_targets(truth,
                    subnetwork_output.num_samples(), subnetwork_output.nr());
                do_work(buf, host_truth, input_tensor, subnetwork_output, gradient, loss,
                    ignore_indices, label_smoothing, pad_index);
            }

        private:
            /* One device buffer carries the targets and every scratch area, so that no
               second request to the shared buffer can be handed the memory the targets
               occupy. Holding it across calls also keeps it from being reallocated. */
            static void do_work(
                cuda_data_void_ptr& buf,
                const std::vector<unsigned long>& host_truth,
                const tensor& input_tensor,
                const tensor& subnetwork_output,
                tensor& gradient,
                double& loss,
                const std::vector<long>& ignore_indices,
                double label_smoothing,
                long pad_index
            );
            mutable cuda_data_void_ptr buf;
        };

        class compute_loss_halting_cross_entropy_per_token
        {
            /*!
                CUDA computation behind loss_halting_cross_entropy_per_token_, with the
                semantics of cpu::compute_loss_halting_cross_entropy_per_token.
            !*/
        public:
            compute_loss_halting_cross_entropy_per_token() {}

            template <typename const_label_iterator>
            void operator() (
                const_label_iterator truth,
                const tensor& subnetwork_output,
                tensor& gradient,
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
                const auto host_truth = gather_token_targets(truth,
                    subnetwork_output.num_samples(), subnetwork_output.nr());
                do_work(buf, host_truth, subnetwork_output, gradient, ignore_index, stablemax,
                    halting_position, halting_weight, token_loss, halting_loss,
                    halting_logits, exact, token_accuracy);
            }

        private:
            static void do_work(
                cuda_data_void_ptr& buf,
                const std::vector<unsigned long>& host_truth,
                const tensor& subnetwork_output,
                tensor& gradient,
                long ignore_index,
                bool stablemax,
                long halting_position,
                double halting_weight,
                double& token_loss,
                double& halting_loss,
                std::vector<float>& halting_logits,
                std::vector<unsigned char>& exact,
                std::vector<float>& token_accuracy
            );
            mutable cuda_data_void_ptr buf;
        };

    // ----------------------------------------------------------------------------------------

        class compute_loss_binary_log_per_pixel
        {
            /*!
                The point of this class is to compute the loss computed by
                loss_binary_log_per_pixel_, but to do so with CUDA.
            !*/
        public:

            compute_loss_binary_log_per_pixel(
            )
            {
            }

            template <
                typename const_label_iterator
                >
            void operator() (
                const_label_iterator truth,
                const tensor& subnetwork_output,
                tensor& gradient,
                double& loss
            ) const
            {
                const auto image_size = subnetwork_output.nr()*subnetwork_output.nc();
                const size_t bytes_per_plane = image_size*sizeof(float);
                // Allocate a cuda buffer to store all the truth images and also one float
                // for the scalar loss output.
                buf = device_global_buffer(subnetwork_output.num_samples()*bytes_per_plane + sizeof(float));

                cuda_data_ptr<float> loss_buf = static_pointer_cast<float>(buf, 1);
                buf = buf+sizeof(float);

                // copy the truth data into a cuda buffer.
                for (long i = 0; i < subnetwork_output.num_samples(); ++i, ++truth)
                {
                    const matrix<float>& t = *truth;
                    DLIB_ASSERT(t.nr() == subnetwork_output.nr());
                    DLIB_ASSERT(t.nc() == subnetwork_output.nc());
                    memcpy(buf + i*bytes_per_plane, &t(0,0), bytes_per_plane);
                }

                auto truth_buf = static_pointer_cast<const float>(buf, subnetwork_output.num_samples()*image_size);

                do_work(loss_buf, truth_buf, subnetwork_output, gradient, loss);
            }

        private:

            static void do_work(
                cuda_data_ptr<float> loss_work_buffer,
                cuda_data_ptr<const float> truth_buffer,
                const tensor& subnetwork_output,
                tensor& gradient,
                double& loss
            );

            mutable cuda_data_void_ptr buf;
        };

    // ----------------------------------------------------------------------------------------

        class compute_loss_multiclass_log_per_pixel
        {
            /*!
                The point of this class is to compute the loss computed by
                loss_multiclass_log_per_pixel_, but to do so with CUDA.
            !*/
        public:

            compute_loss_multiclass_log_per_pixel(
            )
            {
            }

            template <
                typename const_label_iterator
                >
            void operator() (
                const_label_iterator truth,
                const tensor& subnetwork_output,
                tensor& gradient,
                double& loss
            ) const
            {
                const auto image_size = subnetwork_output.nr()*subnetwork_output.nc();
                const size_t bytes_per_plane = image_size*sizeof(uint16_t);
                // Allocate a cuda buffer to store all the truth images and also one float
                // for the scalar loss output.
                buf = device_global_buffer(subnetwork_output.num_samples()*bytes_per_plane + sizeof(float));

                cuda_data_ptr<float> loss_buf = static_pointer_cast<float>(buf, 1);
                buf = buf+sizeof(float);

                // copy the truth data into a cuda buffer.
                for (long i = 0; i < subnetwork_output.num_samples(); ++i, ++truth)
                {
                    const matrix<uint16_t>& t = *truth;
                    DLIB_ASSERT(t.nr() == subnetwork_output.nr());
                    DLIB_ASSERT(t.nc() == subnetwork_output.nc());
                    memcpy(buf + i*bytes_per_plane, &t(0,0), bytes_per_plane);
                }

                auto truth_buf = static_pointer_cast<const uint16_t>(buf, subnetwork_output.num_samples()*image_size);

                do_work(loss_buf, truth_buf, subnetwork_output, gradient, loss);
            }

        private:

            static void do_work(
                cuda_data_ptr<float> loss_work_buffer,
                cuda_data_ptr<const uint16_t> truth_buffer,
                const tensor& subnetwork_output,
                tensor& gradient,
                double& loss
            );
            
            mutable cuda_data_void_ptr buf;
        };

    // ----------------------------------------------------------------------------------------

        class compute_loss_multiclass_log_per_pixel_weighted
        {
            /*!
                The point of this class is to compute the loss computed by
                loss_multiclass_log_per_pixel_weighted_, but to do so with CUDA.
            !*/
        public:

            compute_loss_multiclass_log_per_pixel_weighted(
            )
            {
            }

            template <
                typename const_label_iterator
                >
            void operator() (
                const_label_iterator truth,
                const tensor& subnetwork_output,
                tensor& gradient,
                double& loss
            ) const
            {
                const auto image_size = subnetwork_output.nr()*subnetwork_output.nc();
                const size_t bytes_per_plane = image_size*sizeof(uint16_t);
                const size_t weight_bytes_per_plane = image_size*sizeof(float);
                matrix<uint16_t> labels(truth->nr(), truth->nc());
                matrix<float> weights(truth->nr(), truth->nc());
                // Allocate a cuda buffer to store all the truth images and also one float
                // for the scalar loss output.
                buf = device_global_buffer(subnetwork_output.num_samples()*(bytes_per_plane + weight_bytes_per_plane) + sizeof(float));

                cuda_data_ptr<float> loss_buf = static_pointer_cast<float>(buf, 1);
                buf = buf+sizeof(float);
                const auto truth_offset = subnetwork_output.num_samples() * weight_bytes_per_plane;
                // copy the truth data into a cuda buffer.
                for (long i = 0; i < subnetwork_output.num_samples(); ++i, ++truth)
                {
                    const matrix<weighted_label<uint16_t>>& t = *truth;
                    DLIB_ASSERT(t.nr() == subnetwork_output.nr());
                    DLIB_ASSERT(t.nc() == subnetwork_output.nc());
                    for (long r = 0; r < t.nr(); ++r)
                    {
                        for (long c = 0; c < t.nc(); ++c)
                        {
                            labels(r, c) = t(r, c).label;
                            weights(r, c) = t(r, c).weight;
                        }
                    }
                    memcpy(buf + truth_offset + i*bytes_per_plane, &labels(0,0), bytes_per_plane);
                    memcpy(buf + i*weight_bytes_per_plane, &weights(0, 0), weight_bytes_per_plane);
                }

                auto weights_buf = static_pointer_cast<const float>(buf, subnetwork_output.num_samples()*image_size);
                buf = buf+truth_offset;
                auto truth_buf = static_pointer_cast<const uint16_t>(buf, subnetwork_output.num_samples()*image_size);

                do_work(loss_buf, truth_buf, weights_buf, subnetwork_output, gradient, loss);
            }

        private:

            static void do_work(
                cuda_data_ptr<float> loss_work_buffer,
                cuda_data_ptr<const uint16_t> truth_buffer,
                cuda_data_ptr<const float> weights_buffer,
                const tensor& subnetwork_output,
                tensor& gradient,
                double& loss
            );

            mutable cuda_data_void_ptr buf;
        };

    // ----------------------------------------------------------------------------------------

        class compute_loss_mean_squared_per_channel_and_pixel
        {
            /*!
                The point of this class is to compute the loss computed by
                loss_mean_squared_per_channel_and_pixel_, but to do so with CUDA.
            !*/
        public:

            compute_loss_mean_squared_per_channel_and_pixel(
            )
            {
            }

            template <
                typename const_label_iterator
                >
            void operator() (
                const_label_iterator truth,
                const tensor& subnetwork_output,
                tensor& gradient,
                double& loss
            ) const
            {
                const auto image_size = subnetwork_output.nr()*subnetwork_output.nc()*subnetwork_output.k();
                const size_t bytes_per_image = image_size*sizeof(float);
                // Allocate a cuda buffer to store all the truth images and also one float
                // for the scalar loss output.
                buf = device_global_buffer(subnetwork_output.num_samples()*bytes_per_image + sizeof(float));

                cuda_data_ptr<float> loss_buf = static_pointer_cast<float>(buf, 1);
                buf = buf+sizeof(float);

                const size_t bytes_per_plane = subnetwork_output.nr()*subnetwork_output.nc()*sizeof(float);

                // copy the truth data into a cuda buffer.
                for (long i = 0; i < subnetwork_output.num_samples(); ++i, ++truth)
                {
                    const auto& t = *truth;
                    DLIB_ASSERT(static_cast<long>(t.size()) == subnetwork_output.k());
                    for (size_t j = 0; j < t.size(); ++j) {
                        DLIB_ASSERT(t[j].nr() == subnetwork_output.nr());
                        DLIB_ASSERT(t[j].nc() == subnetwork_output.nc());
                        memcpy(buf + i*bytes_per_image + j*bytes_per_plane, &t[j](0,0), bytes_per_plane);
                    }
                }

                auto truth_buf = static_pointer_cast<const float>(buf, subnetwork_output.num_samples()*image_size);

                do_work(loss_buf, truth_buf, subnetwork_output, gradient, loss);
            }

        private:

            static void do_work(
                cuda_data_ptr<float> loss_work_buffer,
                cuda_data_ptr<const float> truth_buffer,
                const tensor& subnetwork_output,
                tensor& gradient,
                double& loss
            );

            mutable cuda_data_void_ptr buf;
        };

    // ------------------------------------------------------------------------------------
    // ------------------------------------------------------------------------------------
    // ------------------------------------------------------------------------------------
    // ------------------------------------------------------------------------------------

#else // if DLIB_USE_CUDA NOT DEFINED

        inline void set_device (
            int id
        )
        {
            DLIB_CASSERT(id == 0, "dlib::cuda::set_device(id) called with an invalid device id.");
        }

        inline int get_device (
        ){ return 0; }

        inline int get_num_devices (
        ) { return 1; }

        inline std::string get_device_name (
            int device
        ) 
        {
            DLIB_CASSERT(device == 0, "dlib::cuda::set_device(id) called with an invalid device id.");
            return "CUDA_DISABLED";
        }

        inline void set_current_device_blocking_sync(
        ) {}


        inline bool can_access_peer (int , int )
        { return false; }
        inline bool can_access_peer (const tensor& , const tensor& )
        { return false; }

        inline void device_synchronize (int ){}
        inline void device_synchronize (const tensor& ){}

        class enable_peer_access
        {
        public:
            enable_peer_access() = delete;
            enable_peer_access(const enable_peer_access&) = delete;
            enable_peer_access& operator=(const enable_peer_access&) = delete;
            enable_peer_access( int, int ){}
            enable_peer_access( const tensor&, const tensor& ) {}
        };

#endif // DLIB_USE_CUDA

    } 
}


#endif // DLIB_DNN_CuDA_H_

