// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_DNN_HYPER_CONNECTIONS_H_
#define DLIB_DNN_HYPER_CONNECTIONS_H_

#include "hyper_connections_abstract.h"
#include "linear_attention.h"
#include "layers.h"
#include "../cuda/tensor_tools.h"
#include "../rand.h"
#include <cmath>
#include <cstdlib>
#include <string>

namespace dlib
{

// ----------------------------------------------------------------------------------------

    template <long STREAMS_>
    class hyper_expand_
    {
    public:
        static constexpr long STREAMS = STREAMS_;
        static_assert(STREAMS_ > 0, "A hyper-connection has at least one stream");

        hyper_expand_() {}

        inline dpoint map_input_to_output(const dpoint& p) const { return p; }
        inline dpoint map_output_to_input(const dpoint& p) const { return p; }

        template <typename SUBNET>
        void setup(const SUBNET& sub)
        {
            DLIB_CASSERT(sub.get_output().k() == 1,
                "hyper_expand expects tensors of shape (batch, 1, tokens, embedding)");
        }

        template <typename SUBNET>
        void forward(const SUBNET& sub, resizable_tensor& output)
        {
            const tensor& x = sub.get_output();
            DLIB_CASSERT(x.k() == 1);
            const size_t T = static_cast<size_t>(x.nr()), D = static_cast<size_t>(x.nc());
            output.set_size(x.num_samples(), 1, x.nr(), STREAMS_ * x.nc());
            for (long s = 0; s < STREAMS_; ++s)
                tt::copy_tensor(false, output, 0, 0, static_cast<size_t>(s) * D, x, 0, 0, 0, 1, T, D);
        }

        template <typename SUBNET>
        void backward(const tensor& gradient_input, SUBNET& sub, tensor& /*params_grad*/)
        {
            tensor& g = sub.get_gradient_input();
            const size_t T = static_cast<size_t>(g.nr()), D = static_cast<size_t>(g.nc());
            for (long s = 0; s < STREAMS_; ++s)
                tt::copy_tensor(true, g, 0, 0, 0, gradient_input, 0, 0, static_cast<size_t>(s) * D, 1, T, D);
        }

        const tensor& get_layer_params() const { return params; }
        tensor& get_layer_params() { return params; }

        friend void serialize(const hyper_expand_& /*item*/, std::ostream& out)
        {
            serialize("hyper_expand_", out);
            serialize(STREAMS_, out);
        }

        friend void deserialize(hyper_expand_& /*item*/, std::istream& in)
        {
            std::string version;
            deserialize(version, in);
            if (version != "hyper_expand_")
                throw serialization_error("Unexpected version '" + version
                    + "' found while deserializing dlib::hyper_expand_.");
            long streams = 0;
            deserialize(streams, in);
            if (streams != STREAMS_) throw serialization_error("The hyper_expand_ read has another number of streams.");
        }

        friend std::ostream& operator<<(std::ostream& out, const hyper_expand_& /*item*/)
        {
            out << "hyper_expand (streams=" << STREAMS_ << ")";
            return out;
        }

        friend void to_xml(const hyper_expand_& /*item*/, std::ostream& out)
        {
            out << "<hyper_expand streams='" << STREAMS_ << "'/>\n";
        }

    private:
        resizable_tensor params;
    };

    template <long STREAMS, typename SUBNET>
    using hyper_expand = add_layer<hyper_expand_<STREAMS>, SUBNET>;

// ----------------------------------------------------------------------------------------

    template <long STREAMS_>
    class hyper_norm_
    {
    public:
        static constexpr long STREAMS = STREAMS_;
        static_assert(STREAMS_ > 0, "A hyper-connection has at least one stream");

        explicit hyper_norm_(double eps_ = 1e-6) :
            eps(eps_),
            learning_rate_multiplier(1),
            weight_decay_multiplier(0)
        {
        }

        double get_eps() const { return eps; }

        double get_learning_rate_multiplier() const { return learning_rate_multiplier; }
        double get_weight_decay_multiplier() const { return weight_decay_multiplier; }
        void set_learning_rate_multiplier(double val) { learning_rate_multiplier = val; }
        void set_weight_decay_multiplier(double val) { weight_decay_multiplier = val; }

        inline dpoint map_input_to_output(const dpoint& p) const { return p; }
        inline dpoint map_output_to_input(const dpoint& p) const { return p; }

        template <typename SUBNET>
        void setup(const SUBNET& sub)
        {
            const tensor& x = sub.get_output();
            DLIB_CASSERT(x.k() == 1 && x.nc() > 0 && x.nc() % STREAMS_ == 0,
                "hyper_norm expects tensors of shape (batch, 1, tokens, streams*embedding)");
            // The weights are kept as their differences from 1, which weight decay draws to 0.
            params.set_size(1, 1, 1, x.nc());
            params = 0;
            ones.set_size(1, 1, 1, x.nc() / STREAMS_);
            ones = 1;
        }

        template <typename SUBNET>
        void forward(const SUBNET& sub, resizable_tensor& output)
        {
            const tensor& x = sub.get_output();
            DLIB_CASSERT(x.k() == 1 && x.nc() == params.nc());
            const long N = x.num_samples() * x.nr(), D = x.nc() / STREAMS_;
            gamma.copy_size(params);
            tt::affine_transform(gamma, params, 1, 1);
            tt::rms_normalize(eps, unit, scale, alias_tensor(N, STREAMS_, 1, D)(x).get(), ones, true);
            output.copy_size(x);
            auto ov = alias_tensor(N, 1, 1, x.nc())(output);
            tt::multiply(false, ov, alias_tensor(N, 1, 1, x.nc())(unit), gamma);
        }

        template <typename SUBNET>
        void backward(const tensor& gradient_input, SUBNET& sub, tensor& params_grad)
        {
            const tensor& x = sub.get_output();
            const long N = x.num_samples() * x.nr(), D = x.nc() / STREAMS_;
            auto gv = alias_tensor(N, 1, 1, x.nc())(gradient_input);
            tt::multiply(false, params_grad, gv.get(), alias_tensor(N, 1, 1, x.nc())(unit));
            dunit.copy_size(unit);
            auto du = alias_tensor(N, 1, 1, x.nc())(dunit);
            tt::multiply(false, du, gv.get(), gamma);
            dones.copy_size(ones);
            auto dx = alias_tensor(N, STREAMS_, 1, D)(sub.get_gradient_input());
            tt::rms_normalize_gradient(dunit, scale, alias_tensor(N, STREAMS_, 1, D)(x).get(), ones, dx, dones, dscale,
                true);
        }

        void clean()
        {
            unit.clear();
            scale.clear();
            dunit.clear();
            dscale.clear();
        }

        const tensor& get_layer_params() const { return params; }
        tensor& get_layer_params() { return params; }

        friend void serialize(const hyper_norm_& item, std::ostream& out)
        {
            serialize("hyper_norm_", out);
            serialize(STREAMS_, out);
            serialize(item.params, out);
            serialize(item.eps, out);
            serialize(item.learning_rate_multiplier, out);
            serialize(item.weight_decay_multiplier, out);
        }

        friend void deserialize(hyper_norm_& item, std::istream& in)
        {
            std::string version;
            deserialize(version, in);
            if (version != "hyper_norm_")
                throw serialization_error("Unexpected version '" + version
                    + "' found while deserializing dlib::hyper_norm_.");
            long streams = 0;
            deserialize(streams, in);
            if (streams != STREAMS_) throw serialization_error("The hyper_norm_ read has another number of streams.");
            deserialize(item.params, in);
            deserialize(item.eps, in);
            deserialize(item.learning_rate_multiplier, in);
            deserialize(item.weight_decay_multiplier, in);
            item.ones.set_size(1, 1, 1, item.params.size() / STREAMS_);
            item.ones = 1;
            item.clean();
        }

        friend std::ostream& operator<<(std::ostream& out, const hyper_norm_& item)
        {
            out << "hyper_norm (streams=" << STREAMS_ << ", eps=" << item.eps << ")"
                << " learning_rate_mult=" << item.learning_rate_multiplier
                << " weight_decay_mult=" << item.weight_decay_multiplier;
            return out;
        }

        friend void to_xml(const hyper_norm_& item, std::ostream& out)
        {
            out << "<hyper_norm streams='" << STREAMS_ << "' eps='" << item.eps
                << "' learning_rate_mult='" << item.learning_rate_multiplier
                << "' weight_decay_mult='" << item.weight_decay_multiplier << "'>\n";
            out << mat(item.params);
            out << "</hyper_norm>\n";
        }

    private:
        resizable_tensor params;
        double eps;
        resizable_tensor gamma, ones, unit, scale, dunit, dones, dscale;
        double learning_rate_multiplier;
        double weight_decay_multiplier;
    };

    template <long STREAMS, typename SUBNET>
    using hyper_norm = add_layer<hyper_norm_<STREAMS>, SUBNET>;

// ----------------------------------------------------------------------------------------

    template <long STREAMS_, long RANK_>
    class hyper_mix_
    {
    public:
        static constexpr long STREAMS = STREAMS_;
        static constexpr long RANK = RANK_;
        static_assert(STREAMS_ > 0, "A hyper-connection has at least one stream");
        static_assert(RANK_ > 0, "The weights of the streams come through a rank of at least 1");

        hyper_mix_() : width(0), learning_rate_multiplier(1), weight_decay_multiplier(1) {}

        double get_learning_rate_multiplier() const { return learning_rate_multiplier; }
        double get_weight_decay_multiplier() const { return weight_decay_multiplier; }
        void set_learning_rate_multiplier(double val) { learning_rate_multiplier = val; }
        void set_weight_decay_multiplier(double val) { weight_decay_multiplier = val; }

        // The two projections that give the weights of the streams, for the loaders of trained weights.
        alias_tensor_instance down_weights() { return alias_tensor(width, RANK_)(params, 0); }
        alias_tensor_instance up_weights()
        {
            return alias_tensor(RANK_, width)(params, static_cast<size_t>(width) * RANK_);
        }

        inline dpoint map_input_to_output(const dpoint& p) const { return p; }
        inline dpoint map_output_to_input(const dpoint& p) const { return p; }

        template <typename SUBNET>
        void setup(const SUBNET& sub)
        {
            const tensor& x = sub.get_output();
            DLIB_CASSERT(x.k() == 1 && x.nc() > 0 && x.nc() % STREAMS_ == 0,
                "hyper_mix expects tensors of shape (batch, 1, tokens, streams*embedding)");
            width = x.nc();
            params.set_size(1, 2 * width * RANK_);
            dlib::rand rnd(std::rand());
            impl::fill_uniform(params, 0, static_cast<size_t>(width) * RANK_,
                1.0 / std::sqrt(static_cast<double>(width)), rnd);
            impl::fill_uniform(params, static_cast<size_t>(width) * RANK_, static_cast<size_t>(width) * RANK_,
                1.0 / std::sqrt(static_cast<double>(RANK_)), rnd);
        }

        template <typename SUBNET>
        void forward(const SUBNET& sub, resizable_tensor& output)
        {
            const tensor& x = sub.get_output();
            DLIB_CASSERT(x.k() == 1 && x.nc() == width);
            const long N = x.num_samples() * x.nr();
            const float shrink = 1.0f / static_cast<float>(STREAMS_);
            auto xv = alias_tensor(N, width)(x);
            pre.set_size(N, RANK_);
            tt::gemm(0, pre, shrink, xv.get(), false, down_weights(), false);
            low.copy_size(pre);
            tt::silu(low, pre);
            weights.set_size(N, width);
            tt::gemm(0, weights, 1, low, false, up_weights(), false);
            tt::sigmoid(weights, weights);
            output.set_size(x.num_samples(), 1, x.nr(), width / STREAMS_);
            tt::hyper_mix(output, x, alias_tensor(x.num_samples(), 1, x.nr(), width)(weights), STREAMS_);
        }

        template <typename SUBNET>
        void backward(const tensor& gradient_input, SUBNET& sub, tensor& params_grad)
        {
            const tensor& x = sub.get_output();
            const long N = x.num_samples() * x.nr();
            const float shrink = 1.0f / static_cast<float>(STREAMS_);
            dx.copy_size(x);
            dweights.copy_size(x);
            tt::hyper_mix_gradient(dx, dweights, gradient_input, x,
                alias_tensor(x.num_samples(), 1, x.nr(), width)(weights), STREAMS_);
            auto dw = alias_tensor(N, width)(dweights);
            tt::sigmoid_gradient(dw, weights, dw);
            auto dup = alias_tensor(RANK_, width)(params_grad, static_cast<size_t>(width) * RANK_);
            tt::gemm(0, dup, 1, low, true, dw, false);
            dlow.copy_size(low);
            tt::gemm(0, dlow, 1, dw, false, up_weights(), true);
            tt::silu_gradient(dlow, pre, dlow);
            auto xv = alias_tensor(N, width)(x);
            auto ddown = alias_tensor(width, RANK_)(params_grad, 0);
            tt::gemm(0, ddown, shrink, xv.get(), true, dlow, false);
            auto dxv = alias_tensor(N, width)(dx);
            tt::gemm(1, dxv, shrink, dlow, false, down_weights(), true);
            tt::add(1, sub.get_gradient_input(), 1, dx);
        }

        void clean()
        {
            pre.clear();
            low.clear();
            weights.clear();
            dx.clear();
            dweights.clear();
            dlow.clear();
        }

        const tensor& get_layer_params() const { return params; }
        tensor& get_layer_params() { return params; }

        friend void serialize(const hyper_mix_& item, std::ostream& out)
        {
            serialize("hyper_mix_", out);
            serialize(STREAMS_, out);
            serialize(RANK_, out);
            serialize(item.width, out);
            serialize(item.params, out);
            serialize(item.learning_rate_multiplier, out);
            serialize(item.weight_decay_multiplier, out);
        }

        friend void deserialize(hyper_mix_& item, std::istream& in)
        {
            std::string version;
            deserialize(version, in);
            if (version != "hyper_mix_")
                throw serialization_error("Unexpected version '" + version
                    + "' found while deserializing dlib::hyper_mix_.");
            long streams = 0, rank = 0;
            deserialize(streams, in);
            deserialize(rank, in);
            if (streams != STREAMS_ || rank != RANK_)
                throw serialization_error("The hyper_mix_ read has another number of streams or another rank.");
            deserialize(item.width, in);
            deserialize(item.params, in);
            deserialize(item.learning_rate_multiplier, in);
            deserialize(item.weight_decay_multiplier, in);
            item.clean();
        }

        friend std::ostream& operator<<(std::ostream& out, const hyper_mix_& item)
        {
            out << "hyper_mix (streams=" << STREAMS_ << ", rank=" << RANK_ << ")"
                << " learning_rate_mult=" << item.learning_rate_multiplier
                << " weight_decay_mult=" << item.weight_decay_multiplier;
            return out;
        }

        friend void to_xml(const hyper_mix_& item, std::ostream& out)
        {
            out << "<hyper_mix streams='" << STREAMS_ << "' rank='" << RANK_
                << "' learning_rate_mult='" << item.learning_rate_multiplier
                << "' weight_decay_mult='" << item.weight_decay_multiplier << "'>\n";
            out << mat(item.params);
            out << "</hyper_mix>\n";
        }

    private:
        long width;
        resizable_tensor params;
        resizable_tensor pre, low, weights, dx, dweights, dlow;
        double learning_rate_multiplier;
        double weight_decay_multiplier;
    };

    template <long STREAMS, long RANK, typename SUBNET>
    using hyper_mix = add_layer<hyper_mix_<STREAMS, RANK>, SUBNET>;

// ----------------------------------------------------------------------------------------

    template <template <typename> class NORM_TAG, template <typename> class STREAM_TAG>
    class hyper_inject_
    {
    public:
        hyper_inject_() : streams(0), width(0), learning_rate_multiplier(1), weight_decay_multiplier(1) {}

        double get_learning_rate_multiplier() const { return learning_rate_multiplier; }
        double get_weight_decay_multiplier() const { return weight_decay_multiplier; }
        void set_learning_rate_multiplier(double val) { learning_rate_multiplier = val; }
        void set_weight_decay_multiplier(double val) { weight_decay_multiplier = val; }

        long get_streams() const { return streams; }

        // The projection that gives the weights of the injection, for the loaders of trained weights.
        alias_tensor_instance inject_weights() { return alias_tensor(width, streams)(params, 0); }

        inline dpoint map_input_to_output(const dpoint& p) const { return p; }
        inline dpoint map_output_to_input(const dpoint& p) const { return p; }

        template <typename SUBNET>
        void setup(const SUBNET& sub)
        {
            const tensor& y = sub.get_output();
            const tensor& x = layer<STREAM_TAG>(sub).get_output();
            const tensor& xn = layer<NORM_TAG>(sub).get_output();
            DLIB_CASSERT(y.k() == 1 && x.k() == 1 && y.nc() > 0 && x.nc() % y.nc() == 0 && have_same_dimensions(x, xn),
                "hyper_inject expects a block of output (batch, 1, tokens, embedding) behind streams of shape "
                "(batch, 1, tokens, streams*embedding)");
            streams = x.nc() / y.nc();
            width = x.nc();
            params.set_size(1, width * streams);
            dlib::rand rnd(std::rand());
            impl::fill_uniform(params, 0, params.size(), 1.0 / std::sqrt(static_cast<double>(width)), rnd);
        }

        template <typename SUBNET>
        void forward(const SUBNET& sub, resizable_tensor& output)
        {
            const tensor& y = sub.get_output();
            const tensor& x = layer<STREAM_TAG>(sub).get_output();
            const tensor& xn = layer<NORM_TAG>(sub).get_output();
            DLIB_CASSERT(x.nc() == width && y.nc() * streams == width && have_same_dimensions(x, xn)
                && x.num_samples() == y.num_samples() && x.nr() == y.nr());
            const long N = x.num_samples() * x.nr();
            gate.set_size(x.num_samples(), 1, x.nr(), streams);
            auto gv = alias_tensor(N, streams)(gate);
            tt::gemm(0, gv, 1.0f / static_cast<float>(streams), alias_tensor(N, width)(xn).get(), false,
                inject_weights(), false);
            tt::sigmoid(gate, gate);
            inject.copy_size(gate);
            tt::affine_transform(inject, gate, 2);
            output.copy_size(x);
            tt::hyper_inject(output, x, y, inject);
        }

        template <typename SUBNET>
        void backward(const tensor& gradient_input, SUBNET& sub, tensor& params_grad)
        {
            const tensor& y = sub.get_output();
            const tensor& xn = layer<NORM_TAG>(sub).get_output();
            const long N = xn.num_samples() * xn.nr();
            const float shrink = 1.0f / static_cast<float>(streams);
            tensor& dx = layer<STREAM_TAG>(sub).get_gradient_input();
            tt::add(1, dx, 1, gradient_input);
            dinject.copy_size(inject);
            tt::hyper_inject_gradient(sub.get_gradient_input(), dinject, gradient_input, y, inject);
            tt::affine_transform(dinject, dinject, 2);
            tt::sigmoid_gradient(dinject, gate, dinject);
            auto dv = alias_tensor(N, streams)(dinject);
            auto dweights = alias_tensor(width, streams)(params_grad, 0);
            tt::gemm(0, dweights, shrink, alias_tensor(N, width)(xn).get(), true, dv, false);
            auto dxn = alias_tensor(N, width)(layer<NORM_TAG>(sub).get_gradient_input());
            tt::gemm(1, dxn, shrink, dv, false, inject_weights(), true);
        }

        void clean()
        {
            gate.clear();
            inject.clear();
            dinject.clear();
        }

        const tensor& get_layer_params() const { return params; }
        tensor& get_layer_params() { return params; }

        friend void serialize(const hyper_inject_& item, std::ostream& out)
        {
            serialize("hyper_inject_", out);
            serialize(item.streams, out);
            serialize(item.width, out);
            serialize(item.params, out);
            serialize(item.learning_rate_multiplier, out);
            serialize(item.weight_decay_multiplier, out);
        }

        friend void deserialize(hyper_inject_& item, std::istream& in)
        {
            std::string version;
            deserialize(version, in);
            if (version != "hyper_inject_")
                throw serialization_error("Unexpected version '" + version
                    + "' found while deserializing dlib::hyper_inject_.");
            deserialize(item.streams, in);
            deserialize(item.width, in);
            deserialize(item.params, in);
            deserialize(item.learning_rate_multiplier, in);
            deserialize(item.weight_decay_multiplier, in);
            item.clean();
        }

        friend std::ostream& operator<<(std::ostream& out, const hyper_inject_& item)
        {
            out << "hyper_inject (streams=" << item.streams << ", norm_tag=" << tag_id<NORM_TAG>::id
                << ", stream_tag=" << tag_id<STREAM_TAG>::id << ")"
                << " learning_rate_mult=" << item.learning_rate_multiplier
                << " weight_decay_mult=" << item.weight_decay_multiplier;
            return out;
        }

        friend void to_xml(const hyper_inject_& item, std::ostream& out)
        {
            out << "<hyper_inject streams='" << item.streams << "' norm_tag='" << tag_id<NORM_TAG>::id
                << "' stream_tag='" << tag_id<STREAM_TAG>::id
                << "' learning_rate_mult='" << item.learning_rate_multiplier
                << "' weight_decay_mult='" << item.weight_decay_multiplier << "'>\n";
            out << mat(item.params);
            out << "</hyper_inject>\n";
        }

    private:
        long streams;
        long width;
        resizable_tensor params;
        resizable_tensor gate, inject, dinject;
        double learning_rate_multiplier;
        double weight_decay_multiplier;
    };

    template <template <typename> class NORM_TAG, template <typename> class STREAM_TAG, typename SUBNET>
    using hyper_inject = add_layer<hyper_inject_<NORM_TAG, STREAM_TAG>, SUBNET>;

// ----------------------------------------------------------------------------------------

    // The tags that link the layers of a block behind hyper-connections.
    template <typename SUBNET> using hyper_stream_tag = add_tag_layer<4401, SUBNET>;
    template <typename SUBNET> using hyper_norm_tag = add_tag_layer<4402, SUBNET>;

    // A block of the streams of hyper-connections: its input mixed from the streams, its output added to each.
    template <long STREAMS, long RANK, template <typename> class BLOCK, typename SUBNET>
    using hyper_block = hyper_inject<hyper_norm_tag, hyper_stream_tag,
        BLOCK<hyper_mix<STREAMS, RANK, hyper_norm_tag<hyper_norm<STREAMS, hyper_stream_tag<SUBNET>>>>>>;

    // The last mix of the streams, into the embedding of each token.
    template <long STREAMS, long RANK, typename SUBNET>
    using hyper_merge = hyper_mix<STREAMS, RANK, hyper_norm<STREAMS, SUBNET>>;

// ----------------------------------------------------------------------------------------

}

#endif // DLIB_DNN_HYPER_CONNECTIONS_H_
