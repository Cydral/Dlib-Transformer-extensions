// Copyright (C) 2022  Davis E. King (davis@dlib.net)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_DNn_VISITORS_H_
#define DLIB_DNn_VISITORS_H_

#include "visitors_abstract.h"
#include "utilities.h"
#include "input.h"
#include "layers.h"
#include "transformer.h"
#include "loss.h"
#include <iomanip>
#include <sstream>
#include <type_traits>
#include <utility>
#include <vector>

namespace dlib
{

// ----------------------------------------------------------------------------------------

    namespace impl
    {

        class visitor_net_map_input_to_output
        {
        public:

            visitor_net_map_input_to_output(dpoint& p_) : p(p_) {}

            dpoint& p;

            template<typename input_layer_type>
            void operator()(const input_layer_type& )
            {
            }

            template <typename T, typename U>
            void operator()(const add_loss_layer<T,U>& net)
            {
                (*this)(net.subnet());
            }

            template <typename T, typename U, typename E>
            void operator()(const add_layer<T,U,E>& net)
            {
                (*this)(net.subnet());
                p = net.layer_details().map_input_to_output(p);
            }
            template <bool B, typename T, typename U, typename E>
            void operator()(const dimpl::subnet_wrapper<add_layer<T,U,E>,B>& net)
            {
                (*this)(net.subnet());
                p = net.layer_details().map_input_to_output(p);
            }
            template <size_t N, template <typename> class R, typename U>
            void operator()(const repeat<N, R, U>& net)
            {
                (*this)(net.subnet());
                for (size_t i = 0; i < N; ++i)
                {
                    (*this)(net.get_repeated_layer(N-1-i).subnet());
                }
            }


            template <unsigned long ID, typename U, typename E>
            void operator()(const add_tag_layer<ID,U,E>& net)
            {
                // tag layers are an identity transform, so do nothing
                (*this)(net.subnet());
            }
            template <bool is_first, unsigned long ID, typename U, typename E>
            void operator()(const dimpl::subnet_wrapper<add_tag_layer<ID,U,E>,is_first>& net)
            {
                // tag layers are an identity transform, so do nothing
                (*this)(net.subnet());
            }


            template <template<typename> class TAG_TYPE, typename U>
            void operator()(const add_skip_layer<TAG_TYPE,U>& net)
            {
                (*this)(layer<TAG_TYPE>(net));
            }
            template <bool is_first, template<typename> class TAG_TYPE, typename SUBNET>
            void operator()(const dimpl::subnet_wrapper<add_skip_layer<TAG_TYPE,SUBNET>,is_first>& net)
            {
                // skip layers are an identity transform, so do nothing
                (*this)(layer<TAG_TYPE>(net));
            }

        };

        class visitor_net_map_output_to_input
        {
        public:
            visitor_net_map_output_to_input(dpoint& p_) : p(p_) {}

            dpoint& p;

            template<typename input_layer_type>
            void operator()(const input_layer_type& )
            {
            }

            template <typename T, typename U>
            void operator()(const add_loss_layer<T,U>& net)
            {
                (*this)(net.subnet());
            }

            template <typename T, typename U, typename E>
            void operator()(const add_layer<T,U,E>& net)
            {
                p = net.layer_details().map_output_to_input(p);
                (*this)(net.subnet());
            }
            template <bool B, typename T, typename U, typename E>
            void operator()(const dimpl::subnet_wrapper<add_layer<T,U,E>,B>& net)
            {
                p = net.layer_details().map_output_to_input(p);
                (*this)(net.subnet());
            }
            template <size_t N, template <typename> class R, typename U>
            void operator()(const repeat<N, R, U>& net)
            {
                for (size_t i = 0; i < N; ++i)
                {
                    (*this)(net.get_repeated_layer(i).subnet());
                }
                (*this)(net.subnet());
            }


            template <unsigned long ID, typename U, typename E>
            void operator()(const add_tag_layer<ID,U,E>& net)
            {
                // tag layers are an identity transform, so do nothing
                (*this)(net.subnet());
            }
            template <bool is_first, unsigned long ID, typename U, typename E>
            void operator()(const dimpl::subnet_wrapper<add_tag_layer<ID,U,E>,is_first>& net)
            {
                // tag layers are an identity transform, so do nothing
                (*this)(net.subnet());
            }


            template <template<typename> class TAG_TYPE, typename U>
            void operator()(const add_skip_layer<TAG_TYPE,U>& net)
            {
                (*this)(layer<TAG_TYPE>(net));
            }
            template <bool is_first, template<typename> class TAG_TYPE, typename SUBNET>
            void operator()(const dimpl::subnet_wrapper<add_skip_layer<TAG_TYPE,SUBNET>,is_first>& net)
            {
                // skip layers are an identity transform, so do nothing
                (*this)(layer<TAG_TYPE>(net));
            }

        };
    }

    template <typename net_type>
    inline dpoint input_tensor_to_output_tensor(
        const net_type& net,
        dpoint p
    )
    {
        impl::visitor_net_map_input_to_output temp(p);
        temp(net);
        return p;
    }

    template <typename net_type>
    inline dpoint output_tensor_to_input_tensor(
        const net_type& net,
        dpoint p
    )
    {
        impl::visitor_net_map_output_to_input temp(p);
        temp(net);
        return p;
    }

// ----------------------------------------------------------------------------------------
    
    struct parameter_counts
    {
        size_t total;
        size_t active;
        operator size_t() const { return total; }
    };

    namespace impl
    {
        struct priority_low {};
        struct priority_high : priority_low {};

        // Layers with both internal_parameters() and active_parameters() (e.g. MoE)
        template<typename T>
        auto get_layer_parameter_counts_impl(const T& layer, priority_high)
            -> decltype(layer.internal_parameters(), layer.active_parameters(), parameter_counts{})
        {
            return { layer.internal_parameters(), layer.active_parameters() };
        }

        // Layers with internal_parameters() only: all internal params are active
        template<typename T>
        auto get_layer_parameter_counts_impl(const T& layer, priority_low)
            -> decltype(layer.internal_parameters(), parameter_counts{})
        {
            const size_t n = layer.internal_parameters();
            return { n, n };
        }

        // Fallback: standard layer, no nested subnet
        template<typename T>
        parameter_counts get_layer_parameter_counts_impl(const T&, ...)
        {
            return { 0, 0 };
        }

        template<typename T>
        parameter_counts get_layer_parameter_counts(const T& layer)
        {
            return get_layer_parameter_counts_impl(layer, priority_high{});
        }
    }

    template <typename net_type>
    parameter_counts count_parameters(const net_type& net)
    {
        parameter_counts counts = { 0, 0 };

        visit_layer_parameters(net, [&](const tensor& t) {
            counts.total += t.size();
            counts.active += t.size();
            });

        visit_computational_layers(net, [&](const auto& layer) {
            auto lc = impl::get_layer_parameter_counts(layer);
            counts.total += lc.total;
            counts.active += lc.active;
            });

        return counts;
    }

// ----------------------------------------------------------------------------------------

    template <typename net_type>
    void ensure_network_initialized(net_type& net, long seq_len = 10)
    {
        matrix<int, 0, 1> dummy(seq_len, 1);
        set_all_elements(dummy, 0);
        net(dummy);
    }

    // Convenience: initialize if needed, then return full parameter breakdown
    template <typename net_type>
    parameter_counts count_network_parameters(net_type& net, long seq_len = 10)
    {
        ensure_network_initialized(net, seq_len);
        return count_parameters(net);
    }

// ----------------------------------------------------------------------------------------
// Every learnable tensor of a network, nested networks included
// ----------------------------------------------------------------------------------------

    namespace impl
    {
        template <typename net_type, typename visitor>
        void visit_all_parameters (net_type& net, visitor& v);

        /* The layers that hold networks of their own, found by the accessors they offer: the
           recurrent layer of hierarchical reasoning and its two modules, the adaptive layer
           and its transition network, the mixture of experts and its gate and experts, and
           modality fusion and its encoder. */
        template <typename layer_type, typename visitor>
        auto visit_modules (layer_type& l, visitor& v, int)
            -> decltype(l.get_h_net(), l.get_l_net(), void())
        {
            impl::visit_all_parameters(l.get_h_net(), v);
            impl::visit_all_parameters(l.get_l_net(), v);
        }
        template <typename layer_type, typename visitor>
        void visit_modules (layer_type&, visitor&, long) {}

        template <typename layer_type, typename visitor>
        auto visit_transition_net (layer_type& l, visitor& v, int)
            -> decltype(l.get_transition_net(), void())
        {
            impl::visit_all_parameters(l.get_transition_net(), v);
        }
        template <typename layer_type, typename visitor>
        void visit_transition_net (layer_type&, visitor&, long) {}

        template <typename layer_type, typename visitor>
        auto visit_experts (layer_type& l, visitor& v, int)
            -> decltype(l.get_gate(), l.get_experts(), void())
        {
            impl::visit_all_parameters(l.get_gate(), v);
            for (auto& expert : l.get_experts())
                impl::visit_all_parameters(expert, v);
        }
        template <typename layer_type, typename visitor>
        void visit_experts (layer_type&, visitor&, long) {}

        template <typename layer_type, typename visitor>
        auto visit_encoder (layer_type& l, visitor& v, int)
            -> decltype(l.get_encoder(), void())
        {
            impl::visit_all_parameters(l.get_encoder(), v);
        }
        template <typename layer_type, typename visitor>
        void visit_encoder (layer_type&, visitor&, long) {}

        template <typename T, typename = void>
        struct holds_modules : std::false_type {};
        template <typename T>
        struct holds_modules<T, decltype((void)std::declval<T&>().get_h_net())> : std::true_type {};

        template <typename T, typename = void>
        struct holds_transition_net : std::false_type {};
        template <typename T>
        struct holds_transition_net<T, decltype((void)std::declval<T&>().get_transition_net())> : std::true_type {};

        template <typename T, typename = void>
        struct holds_experts : std::false_type {};
        template <typename T>
        struct holds_experts<T, decltype((void)std::declval<T&>().get_experts())> : std::true_type {};

        template <typename T, typename = void>
        struct holds_encoder : std::false_type {};
        template <typename T>
        struct holds_encoder<T, decltype((void)std::declval<T&>().get_encoder())> : std::true_type {};

        template <typename T, typename = void>
        struct reports_internal_parameters : std::false_type {};
        template <typename T>
        struct reports_internal_parameters<T, decltype((void)std::declval<const T&>().internal_parameters())>
            : std::true_type {};

        template <typename net_type, typename visitor>
        void visit_all_parameters (net_type& net, visitor& v)
        {
            visit_computational_layers(net, [&v](auto& l) {
                using layer_type = typename std::remove_reference<decltype(l)>::type;
                /* A layer that counts parameters of its own beyond its parameter tensor keeps
                   them in networks it holds, and a layer reached by none of the accessors
                   above would have them skipped without a word. */
                static_assert(!reports_internal_parameters<layer_type>::value ||
                              holds_modules<layer_type>::value || holds_transition_net<layer_type>::value ||
                              holds_experts<layer_type>::value || holds_encoder<layer_type>::value,
                              "This layer holds parameters in networks that visit_learnable_parameters() "
                              "does not know how to reach");
                v(l.get_layer_params());
                visit_modules(l, v, 0);
                visit_transition_net(l, v, 0);
                visit_experts(l, v, 0);
                visit_encoder(l, v, 0);
            });
        }
    }

    template <typename net_type, typename visitor>
    void visit_learnable_parameters (
        net_type& net,
        visitor v
    )
    {
        impl::visit_all_parameters(net, v);
    }

// ----------------------------------------------------------------------------------------
// An exponential moving average of the learnable parameters
// ----------------------------------------------------------------------------------------

    class parameter_average
    {
    public:
        parameter_average () = default;

        explicit parameter_average (
            double decay
        )
        {
            set_decay(decay);
        }

        double get_decay () const { return decay_; }

        void set_decay (double decay)
        {
            DLIB_CASSERT(0 <= decay && decay < 1,
                "parameter_average: the decay " << decay << " lies outside [0, 1)");
            decay_ = decay;
        }

        bool empty () const { return averages_.empty(); }
        void clear () { averages_.clear(); }

        template <typename net_type>
        void update (
            net_type& net
        )
        {
            const std::vector<tensor*> live = gather(net);
            if (averages_.empty())
            {
                averages_.resize(live.size());
                for (size_t i = 0; i < live.size(); ++i)
                    start(averages_[i], *live[i]);
                return;
            }
            check_layout(live);
            const float keep = static_cast<float>(decay_);
            const float take = static_cast<float>(1 - decay_);
            for (size_t i = 0; i < live.size(); ++i)
            {
                tensor& p = *live[i];
                if (p.size() == 0)
                    continue;
                // A tensor allocated after the average started, an expert's first route.
                if (averages_[i].size() == 0)
                {
                    start(averages_[i], p);
                    continue;
                }
                tt::affine_transform(averages_[i], averages_[i], p, keep, take);
            }
        }

        template <typename net_type>
        void swap (
            net_type& net
        )
        {
            const std::vector<tensor*> live = gather(net);
            check_layout(live);
            for (size_t i = 0; i < live.size(); ++i)
            {
                tensor& p = *live[i];
                if (p.size() == 0 || averages_[i].size() == 0)
                    continue;
                scratch_.copy_size(p);
                memcpy(scratch_, p);
                memcpy(p, averages_[i]);
                memcpy(averages_[i], scratch_);
            }
        }

        friend void serialize (const parameter_average& item, std::ostream& out)
        {
            serialize("parameter_average", out);
            serialize(item.decay_, out);
            serialize(item.averages_, out);
        }

        friend void deserialize (parameter_average& item, std::istream& in)
        {
            std::string version;
            deserialize(version, in);
            if (version != "parameter_average")
                throw serialization_error("Unexpected version '" + version +
                                          "' found while deserializing dlib::parameter_average.");
            deserialize(item.decay_, in);
            deserialize(item.averages_, in);
        }

    private:
        template <typename net_type>
        static std::vector<tensor*> gather (net_type& net)
        {
            std::vector<tensor*> live;
            visit_learnable_parameters(net, [&live](tensor& t) { live.push_back(&t); });
            return live;
        }

        static void start (resizable_tensor& average, const tensor& p)
        {
            average.copy_size(p);
            if (p.size() != 0)
                memcpy(average, p);
        }

        void check_layout (const std::vector<tensor*>& live) const
        {
            if (live.size() != averages_.size())
                throw error("parameter_average: the network holds " + std::to_string(live.size()) +
                            " parameter tensors where the average holds " +
                            std::to_string(averages_.size()) + ". It was started on another network.");
            for (size_t i = 0; i < live.size(); ++i)
                if (live[i]->size() != 0 && averages_[i].size() != 0 &&
                    live[i]->size() != averages_[i].size())
                    throw error("parameter_average: parameter tensor " + std::to_string(i) + " holds " +
                                std::to_string(live[i]->size()) + " values where the average holds " +
                                std::to_string(averages_[i].size()) + ". It was started on another network.");
        }

        double decay_ = 0.999;
        std::vector<resizable_tensor> averages_;
        resizable_tensor scratch_;
    };

// ----------------------------------------------------------------------------------------
// The learnable parameters of a network as one vector
// ----------------------------------------------------------------------------------------

    class visitor_parameter_layout
    {
    public:
        explicit visitor_parameter_layout (parameter_layout& layout) : layout_(layout) {}

        void operator() (tensor& t)
        {
            if (t.size() == 0)
                return;
            const long rows = std::max<long>(1, t.num_samples());
            layout_.add_block(rows, static_cast<long>(t.size() / static_cast<size_t>(rows)));
        }

    private:
        parameter_layout& layout_;
    };

    class visitor_get_parameters
    {
    public:
        explicit visitor_get_parameters (std::vector<float>& values) : values_(values) {}

        void operator() (tensor& t)
        {
            if (t.size() == 0)
                return;
            const float* p = t.host();
            values_.insert(values_.end(), p, p + t.size());
        }

    private:
        std::vector<float>& values_;
    };

    class visitor_set_parameters
    {
    public:
        explicit visitor_set_parameters (const std::vector<float>& values) : values_(values) {}

        void operator() (tensor& t)
        {
            if (t.size() == 0)
                return;
            DLIB_CASSERT(position_ + t.size() <= values_.size(),
                "set_parameter_vector: the vector is shorter than the parameters of the network");
            std::memcpy(t.host_write_only(), values_.data() + position_, t.size() * sizeof(float));
            position_ += t.size();
        }

        size_t position () const { return position_; }

    private:
        const std::vector<float>& values_;
        size_t position_ = 0;
    };

    template <typename net_type>
    parameter_layout get_parameter_layout (
        net_type& net
    )
    {
        parameter_layout layout;
        visit_learnable_parameters(net, visitor_parameter_layout(layout));
        return layout;
    }

    template <typename net_type>
    void get_parameter_vector (
        net_type& net,
        std::vector<float>& values
    )
    {
        values.clear();
        visit_learnable_parameters(net, visitor_get_parameters(values));
    }

    template <typename net_type>
    void set_parameter_vector (
        net_type& net,
        const std::vector<float>& values
    )
    {
        size_t expected = 0;
        visit_learnable_parameters(net, [&expected](tensor& t) { expected += t.size(); });
        if (expected != values.size())
            throw error("set_parameter_vector: the vector holds " + std::to_string(values.size()) +
                        " values where the network holds " + std::to_string(expected));
        /* The visitor is copied into the traversal, so the position it reached is read back
           through a reference held outside. */
        visitor_set_parameters writer(values);
        visit_learnable_parameters(net, [&writer](tensor& t) { writer(t); });
        if (writer.position() != values.size())
            throw error("set_parameter_vector: the vector holds " + std::to_string(values.size()) +
                        " values where the network holds " + std::to_string(writer.position()));
    }

    namespace impl
    {
        /* Each parameter tensor with the gradient its layer holds, in the order of
           visit_learnable_parameters(): a layer, then the networks it holds (its modules, its
           transition network, its gate and its experts, its encoder), each the same way. */
        template <typename net_type, typename F>
        void visit_parameter_pairs (net_type& net, F& f);

        template <typename layer_type, typename F>
        auto pairs_of_modules (layer_type& l, F& f, int) -> decltype(l.get_h_net(), l.get_l_net(), void())
        {
            visit_parameter_pairs(l.get_h_net(), f);
            visit_parameter_pairs(l.get_l_net(), f);
        }
        template <typename layer_type, typename F>
        void pairs_of_modules (layer_type&, F&, long) {}

        template <typename layer_type, typename F>
        auto pairs_of_transition_net (layer_type& l, F& f, int) -> decltype(l.get_transition_net(), void())
        {
            visit_parameter_pairs(l.get_transition_net(), f);
        }
        template <typename layer_type, typename F>
        void pairs_of_transition_net (layer_type&, F&, long) {}

        template <typename layer_type, typename F>
        auto pairs_of_experts (layer_type& l, F& f, int) -> decltype(l.get_gate(), l.get_experts(), void())
        {
            visit_parameter_pairs(l.get_gate(), f);
            for (auto& expert : l.get_experts())
                visit_parameter_pairs(expert, f);
        }
        template <typename layer_type, typename F>
        void pairs_of_experts (layer_type&, F&, long) {}

        template <typename layer_type, typename F>
        auto pairs_of_encoder (layer_type& l, F& f, int) -> decltype(l.get_encoder(), void())
        {
            visit_parameter_pairs(l.get_encoder(), f);
        }
        template <typename layer_type, typename F>
        void pairs_of_encoder (layer_type&, F&, long) {}

        template <typename F>
        class parameter_pair_visitor
        {
        public:
            explicit parameter_pair_visitor (F& f) : f_(f) {}

            template <typename T, typename U, typename E>
            void operator() (add_layer<T,U,E>& l)
            {
                f_(l.layer_details().get_layer_params(), l.get_parameter_gradient());
                pairs_of_modules(l.layer_details(), f_, 0);
                pairs_of_transition_net(l.layer_details(), f_, 0);
                pairs_of_experts(l.layer_details(), f_, 0);
                pairs_of_encoder(l.layer_details(), f_, 0);
            }

            template <typename T>
            void operator() (T&) {}

        private:
            F& f_;
        };

        template <typename net_type, typename F>
        void visit_parameter_pairs (net_type& net, F& f)
        {
            visit_layers(net, parameter_pair_visitor<F>(f));
        }
    }

    template <typename net_type>
    void accumulate_squared_gradients (
        net_type& net,
        std::vector<float>& accumulator,
        float weight = 1
    )
    {
        /* The gradients are those the layers hold after the last backward pass, the layers of
           the networks a layer holds included, matched with their parameter tensors in the
           order of the parameter vector. */
        std::vector<std::pair<tensor*, tensor*>> pairs;
        auto collect = [&pairs](tensor& p, tensor& g) { pairs.push_back(std::make_pair(&p, &g)); };
        impl::visit_parameter_pairs(net, collect);
        size_t learnable = 0;
        visit_learnable_parameters(net, [&learnable](tensor& t) { learnable += t.size(); });
        size_t total = 0;
        for (const auto& p : pairs)
            total += p.first->size();
        if (total != learnable)
            throw error("accumulate_squared_gradients: the network holds parameters out of reach of its "
                        "layer gradients");
        if (accumulator.size() != total)
            accumulator.assign(total, 0.0f);
        size_t at = 0;
        for (const auto& p : pairs)
        {
            const size_t n = p.first->size();
            if (n == 0)
                continue;
            if (p.second->size() == n)
            {
                const float* g = p.second->host();
                float* a = accumulator.data() + at;
                for (size_t j = 0; j < n; ++j)
                    a[j] += weight * g[j] * g[j];
            }
            at += n;
        }
    }

// ----------------------------------------------------------------------------------------

// ----------------------------------------------------------------------------------------
// Low-rank adaptation across a network
// ----------------------------------------------------------------------------------------

    namespace impl
    {
        /* Only the layers that carry adapters expose these methods; every other layer type
           falls through to the ellipsis overload and is left alone. The detection is by
           expression rather than by layer type so that a second adaptable layer, a
           feed-forward projection for instance, joins in by declaring the same members. */
        template<typename T>
        auto configure_adapters_impl(T& layer, const adapter_plan& plan, int)
            -> decltype(layer.configure_adapters(plan), size_t())
        {
            layer.configure_adapters(plan);
            return layer.adapters_active() ? 1 : 0;
        }

        template<typename T>
        size_t configure_adapters_impl(T&, const adapter_plan&, ...)
        {
            return 0;
        }

        template<typename T>
        auto merge_adapters_impl(T& layer, int) -> decltype(layer.merge_adapters(), size_t())
        {
            const bool had = layer.adapters_active();
            layer.merge_adapters();
            return had ? 1 : 0;
        }

        template<typename T>
        size_t merge_adapters_impl(T&, ...)
        {
            return 0;
        }

        template<typename T>
        auto adapter_parameter_count_impl(const T& layer, int)
            -> decltype(layer.trainable_parameter_count())
        {
            return layer.trainable_parameter_count();
        }

        template<typename T>
        size_t adapter_parameter_count_impl(const T&, ...)
        {
            return 0;
        }

        template<typename T>
        auto adapters_active_impl(const T& layer, int) -> decltype(layer.adapters_active())
        {
            return layer.adapters_active();
        }

        template<typename T>
        bool adapters_active_impl(const T&, ...)
        {
            return false;
        }
    }

    /* Configures a low-rank adapter on every layer that supports one, and returns how many
       were configured. Run it once the weights are in place: DoRA initializes its
       magnitudes from the column norms of the base, so an adapter configured on an
       untrained network would carry the norms of the random initialization instead.

       A rank of zero removes the adapters and returns each layer to its original layout. */
    template <typename net_type>
    size_t configure_network_adapters(net_type& net, const adapter_plan& plan)
    {
        size_t configured = 0;
        visit_computational_layers(net, [&](auto& layer) {
            configured += impl::configure_adapters_impl(layer, plan, 0);
            });
        return configured;
    }

    /* Folds every adapter into the weights it adapts and deactivates it. Needed between
       two stages of a sequential fine-tuning, where resuming on saved adapters alone would
       leave the base exactly where the previous stage left it, and needed again to export
       an adapted model at no inference cost. Returns how many layers were merged. */
    template <typename net_type>
    size_t merge_network_adapters(net_type& net)
    {
        size_t merged = 0;
        visit_computational_layers(net, [&](auto& layer) {
            merged += impl::merge_adapters_impl(layer, 0);
            });
        return merged;
    }

    struct trainable_counts
    {
        size_t total = 0;           // every parameter of the network
        size_t trainable = 0;       // those an optimizer step can actually move
        size_t adapter = 0;         // those belonging to low-rank adapters
        size_t adapted_layers = 0;

        double trainable_fraction() const
        {
            return total ? static_cast<double>(trainable) / total : 0.0;
        }

        std::string describe() const
        {
            std::ostringstream o;
            o << "parameters    : " << total << " total, " << trainable << " trainable ("
              << std::fixed << std::setprecision(3) << 100.0 * trainable_fraction() << "%)";
            if (adapted_layers)
                o << "\nadapters      : " << adapter << " parameters over "
                  << adapted_layers << " layers";
            return o.str();
        }
    };

    /* What an optimizer step can move, layer by layer.

       A parameter-efficient method is worth its name only if a small fraction of the
       network moves, and nothing in a training log says whether the freezing took. Reading
       this before a run costs nothing; discovering an hour later that the whole model was
       trainable costs the run. */
    template <typename net_type>
    trainable_counts count_trainable_parameters(const net_type& net)
    {
        trainable_counts c;
        visit_computational_layers(net, [&](const auto& layer) {
            const size_t n = layer.get_layer_params().size();
            c.total += n;
            if (impl::adapters_active_impl(layer, 0))
            {
                /* An adapted layer keeps a non-zero multiplier, since that is what lets its
                   adapter blocks move; its frozen regions have their gradient zeroed in the
                   layer's own backward. */
                const size_t a = impl::adapter_parameter_count_impl(layer, 0);
                c.adapter += a;
                c.trainable += a;
                c.adapted_layers += 1;
            }
            else if (dlib::get_learning_rate_multiplier(layer) != 0)
            {
                /* A layer that exposes no multiplier reports one, which is the honest
                   answer: nothing can freeze it, so whatever parameters it holds do move.
                   In practice such layers hold none. */
                c.trainable += n;
            }
            });
        return c;
    }

    /* Freezes everything but the adapters: every layer gets a zero learning-rate and
       weight-decay multiplier, except those carrying an active adapter, which keep theirs
       so that their adapter blocks can move. */
    template <typename net_type>
    void freeze_all_but_adapters(net_type& net)
    {
        /* The free functions of core.h rather than the members: a computational layer is
           not required to expose either multiplier, and several here do not, so calling
           the members directly would fail to compile on the first activation visited. */
        visit_computational_layers(net, [&](auto& layer) {
            if (impl::adapters_active_impl(layer, 0)) return;
            dlib::set_learning_rate_multiplier(layer, 0);
            dlib::set_weight_decay_multiplier(layer, 0);
            });
    }

// ----------------------------------------------------------------------------------------

    namespace impl
    {
        template<typename T>
        using has_set_learning_rate = decltype(std::declval<T&>().set_learning_rate(std::declval<double>()));

        template<typename T>
        using has_get_learning_rate = decltype(std::declval<const T&>().get_learning_rate());

        template<typename T>
        auto set_learning_rate_impl(T& layer, double lr, int)
            -> decltype(layer.set_learning_rate(lr), void())
        {
            layer.set_learning_rate(lr);
        }

        template<typename T>
        void set_learning_rate_impl(T&, double, ...)
        {
            // no-op
        }

        template<typename T>
        auto get_learning_rate_impl(const T& layer, int)
            -> decltype(layer.get_learning_rate())
        {
            return layer.get_learning_rate();
        }

        template<typename T>
        double get_learning_rate_impl(const T&, ...)
        {
            return -1.0;
        }

        class visitor_learning_rate
        {
        public:
            visitor_learning_rate(double lr) : learning_rate_(lr) {}

            template <typename layer>
            void operator()(layer& l) const
            {
                set_learning_rate_impl(l, learning_rate_, 0);
            }

        private:
            double learning_rate_;
        };
    }

    template <typename layer_type>
    void set_learning_rate(layer_type& layer, double lr)
    {
        impl::set_learning_rate_impl(layer, lr, 0);
    }

    template <typename layer_type>
    double get_learning_rate(const layer_type& layer)
    {
        return impl::get_learning_rate_impl(layer, 0);
    }

    template <typename net_type>
    void set_all_learning_rates(net_type& net, double lr)
    {
        DLIB_CASSERT(lr >= 0);
        impl::visitor_learning_rate temp(lr);
        visit_computational_layers(net, temp);
    }

    template <size_t begin, size_t end, typename net_type>
    void set_learning_rates_range(net_type& net, double lr)
    {
        static_assert(begin <= end, "Invalid range");
        static_assert(end <= net_type::num_layers, "Invalid range");
        DLIB_CASSERT(lr >= 0);
        impl::visitor_learning_rate temp(lr);
        visit_computational_layers_range<begin, end>(net, temp);
    }

// ----------------------------------------------------------------------------------------

    namespace impl
    {
        class visitor_learning_rate_multiplier
        {
        public:
            visitor_learning_rate_multiplier(double new_learning_rate_multiplier_) :
                new_learning_rate_multiplier(new_learning_rate_multiplier_) {}

            template <typename layer>
            void operator()(layer& l) const
            {
                set_learning_rate_multiplier(l, new_learning_rate_multiplier);
            }

        private:

            double new_learning_rate_multiplier;
        };
    }

    template <typename net_type>
    void set_all_learning_rate_multipliers(
        net_type& net,
        double learning_rate_multiplier
    )
    {
        DLIB_CASSERT(learning_rate_multiplier >= 0);
        impl::visitor_learning_rate_multiplier temp(learning_rate_multiplier);
        visit_computational_layers(net, temp);
    }

    template <size_t begin, size_t end, typename net_type>
    void set_learning_rate_multipliers_range(
        net_type& net,
        double learning_rate_multiplier
    )
    {
        static_assert(begin <= end, "Invalid range");
        static_assert(end <= net_type::num_layers, "Invalid range");
        DLIB_CASSERT(learning_rate_multiplier >= 0);
        impl::visitor_learning_rate_multiplier temp(learning_rate_multiplier);
        visit_computational_layers_range<begin, end>(net, temp);
    }

// ----------------------------------------------------------------------------------------

    namespace impl
    {
        class visitor_bn_running_stats_window_size
        {
        public:

            visitor_bn_running_stats_window_size(unsigned long new_window_size_) : new_window_size(new_window_size_) {}

            template <typename T>
            void set_window_size(T&) const
            {
                // ignore other layer detail types
            }

            template < layer_mode mode >
            void set_window_size(bn_<mode>& l) const
            {
                l.set_running_stats_window_size(new_window_size);
            }

            template<typename input_layer_type>
            void operator()(size_t , input_layer_type& )  const
            {
                // ignore other layers
            }

            template <typename T, typename U, typename E>
            void operator()(size_t , add_layer<T,U,E>& l)  const
            {
                set_window_size(l.layer_details());
            }

        private:

            unsigned long new_window_size;
        };
    }

    template <typename net_type>
    void set_all_bn_running_stats_window_sizes (
        net_type& net,
        unsigned long new_window_size
    )
    {
        visit_layers(net, impl::visitor_bn_running_stats_window_size(new_window_size));
    }

// ----------------------------------------------------------------------------------------

    namespace impl
    {
        class visitor_disable_input_bias
        {
        public:

            template <typename T>
            void disable_input_bias(T&) const
            {
                // ignore other layer types
            }

            // handle the standard case
            template <typename U, typename E>
            void disable_input_bias(add_layer<layer_norm_, U, E>& l)
            {
                disable_bias(l.subnet().layer_details());
                set_bias_learning_rate_multiplier(l.subnet().layer_details(), 0);
                set_bias_weight_decay_multiplier(l.subnet().layer_details(), 0);
            }

            template <typename U, typename E>
            void disable_input_bias(add_layer<rms_norm_, U, E>& l)
            {
                disable_bias(l.subnet().layer_details());
                set_bias_learning_rate_multiplier(l.subnet().layer_details(), 0);
                set_bias_weight_decay_multiplier(l.subnet().layer_details(), 0);
            }            

            template <layer_mode mode, typename U, typename E>
            void disable_input_bias(add_layer<bn_<mode>, U, E>& l)
            {
                disable_bias(l.subnet().layer_details());
                set_bias_learning_rate_multiplier(l.subnet().layer_details(), 0);
                set_bias_weight_decay_multiplier(l.subnet().layer_details(), 0);
            }

            // handle input repeat layer case
            template <layer_mode mode, size_t N, template <typename> class R, typename U, typename E>
            void disable_input_bias(add_layer<bn_<mode>, repeat<N, R, U>, E>& l)
            {
                disable_bias(l.subnet().get_repeated_layer(0).layer_details());
                set_bias_learning_rate_multiplier(l.subnet().get_repeated_layer(0).layer_details(), 0);
                set_bias_weight_decay_multiplier(l.subnet().get_repeated_layer(0).layer_details(), 0);
            }

            template <size_t N, template <typename> class R, typename U, typename E>
            void disable_input_bias(add_layer<layer_norm_, repeat<N, R, U>, E>& l)
            {
                disable_bias(l.subnet().get_repeated_layer(0).layer_details());
                set_bias_learning_rate_multiplier(l.subnet().get_repeated_layer(0).layer_details(), 0);
                set_bias_weight_decay_multiplier(l.subnet().get_repeated_layer(0).layer_details(), 0);
            }

            template <size_t N, template <typename> class R, typename U, typename E>
            void disable_input_bias(add_layer<rms_norm_, repeat<N, R, U>, E>& l)
            {
                disable_bias(l.subnet().get_repeated_layer(0).layer_details());
                set_bias_learning_rate_multiplier(l.subnet().get_repeated_layer(0).layer_details(), 0);
                set_bias_weight_decay_multiplier(l.subnet().get_repeated_layer(0).layer_details(), 0);
            }            

            // handle input repeat layer with tag case
            template <layer_mode mode, unsigned long ID, typename E>
            void disable_input_bias(add_layer<bn_<mode>, add_tag_layer<ID, impl::repeat_input_layer>, E>& )
            {
            }

            template <unsigned long ID, typename E>
            void disable_input_bias(add_layer<layer_norm_, add_tag_layer<ID, impl::repeat_input_layer>, E>& )
            {
            }

            template <unsigned long ID, typename E>
            void disable_input_bias(add_layer<rms_norm_, add_tag_layer<ID, impl::repeat_input_layer>, E>& )
            {
            }            

            // handle tag layer case
            template <layer_mode mode, unsigned long ID, typename U, typename E>
            void disable_input_bias(add_layer<bn_<mode>, add_tag_layer<ID, U>, E>& )
            {
            }

            template <unsigned long ID, typename U, typename E>
            void disable_input_bias(add_layer<layer_norm_, add_tag_layer<ID, U>, E>& )
            {
            }

            template <unsigned long ID, typename U, typename E>
            void disable_input_bias(add_layer<rms_norm_, add_tag_layer<ID, U>, E>& )
            {
            }            

            // handle skip layer case
            template <layer_mode mode, template <typename> class TAG, typename U, typename E>
            void disable_input_bias(add_layer<bn_<mode>, add_skip_layer<TAG, U>, E>& )
            {
            }

            template <template <typename> class TAG, typename U, typename E>
            void disable_input_bias(add_layer<layer_norm_, add_skip_layer<TAG, U>, E>& )
            {
            }

            template <template <typename> class TAG, typename U, typename E>
            void disable_input_bias(add_layer<rms_norm_, add_skip_layer<TAG, U>, E>& )
            {
            }            

            template<typename input_layer_type>
            void operator()(size_t , input_layer_type& ) const
            {
                // ignore other layers
            }

            template <typename T, typename U, typename E>
            void operator()(size_t , add_layer<T,U,E>& l)
            {
                disable_input_bias(l);
            }
        };
    }


    template <typename net_type>
    void disable_duplicative_biases (
        net_type& net
    )
    {
        visit_layers(net, impl::visitor_disable_input_bias());
    }

// ----------------------------------------------------------------------------------------

    namespace impl
    {
        class visitor_fuse_layers
        {
            public:
            template <typename T>
            void fuse_convolution(T&) const
            {
                // disable other layer types
            }

            // handle the case of convolutional layer followed by relu
            template <long nf, long nr, long nc, int sy, int sx, int py, int px, typename U, typename R>
            void fuse_convolution(add_layer<relu_, add_layer<con_<nf, nr, nc, sy, sx, py, px>, U>, R>& l)
            {
                if (l.layer_details().is_disabled())
                    return;

                // get the convolution below the relu layer
                auto& conv = l.subnet().layer_details();

                conv.enable_relu();

                // disable the relu layer
                l.layer_details().disable();
            }

            // handle the case of convolutional layer followed by affine followed by relu
            template <long nf, long nr, long nc, int sy, int sx, int py, int px, typename U, typename E, typename R>
            void fuse_convolution(add_layer<relu_, add_layer<affine_, add_layer<con_<nf, nr, nc, sy, sx, py, px>, U>, E>, R>& l)
            {
                if (l.layer_details().is_disabled())
                    return;

                // fuse the convolutional layer followed by affine
                fuse_convolution(l.subnet());

                // get the convolution below the affine layer
                auto& conv = l.subnet().subnet().layer_details();

                conv.enable_relu();

                // disable the relu layer
                l.layer_details().disable();
            }

            // handle the case of convolutional layer followed by affine
            template <long nf, long nr, long nc, int sy, int sx, int py, int px, typename U, typename E>
            void fuse_convolution(add_layer<affine_, add_layer<con_<nf, nr, nc, sy, sx, py, px>, U>, E>& l)
            {
                if (l.layer_details().is_disabled())
                    return;

                // get the convolution below the affine layer
                auto& conv = l.subnet().layer_details();

                // get the parameters from the affine layer as alias_tensor_instance
                alias_tensor_instance gamma = l.layer_details().get_gamma();
                alias_tensor_instance beta = l.layer_details().get_beta();

                if (conv.bias_is_disabled())
                {
                    conv.enable_bias();
                }

                tensor& params = conv.get_layer_params();

                // update the biases
                auto biases = alias_tensor(1, conv.num_filters());
                biases(params, params.size() - conv.num_filters()) += mat(beta);

                // guess the number of input channels
                const long k_in = (params.size() - conv.num_filters()) / conv.num_filters() / conv.nr() / conv.nc();

                // rescale the filters
                DLIB_CASSERT(conv.num_filters() == gamma.k());
                alias_tensor filter(1, k_in, conv.nr(), conv.nc());
                const float* g = gamma.host();
                for (long n = 0; n < conv.num_filters(); ++n)
                {
                    filter(params, n * filter.size()) *= g[n];
                }

                // disable the affine layer
                l.layer_details().disable();
            }

            template <typename input_layer_type>
            void operator()(size_t , input_layer_type& ) const
            {
                // ignore other layers
            }

            template <typename T, typename U, typename E>
            void operator()(size_t , add_layer<T, U, E>& l)
            {
                fuse_convolution(l);
            }
        };
    }

    template <typename net_type>
    void fuse_layers (
        net_type& net
    )
    {
        DLIB_CASSERT(count_parameters(net) > 0, "The network has to be allocated before fusing the layers.");
        visit_layers(net, impl::visitor_fuse_layers());
    }

// ----------------------------------------------------------------------------------------

    namespace impl
    {
        class visitor_net_to_xml
        {
        public:

            visitor_net_to_xml(std::ostream& out_) : out(out_) {}

            template<typename input_layer_type>
            void operator()(size_t idx, const input_layer_type& l)
            {
                out << "<layer idx='"<<idx<<"' type='input'>\n";
                to_xml(l,out);
                out << "</layer>\n";
            }

            template <typename T, typename U>
            void operator()(size_t idx, const add_loss_layer<T,U>& l)
            {
                out << "<layer idx='"<<idx<<"' type='loss'>\n";
                to_xml(l.loss_details(),out);
                out << "</layer>\n";
            }

            template <typename T, typename U, typename E>
            void operator()(size_t idx, const add_layer<T,U,E>& l)
            {
                out << "<layer idx='"<<idx<<"' type='comp'>\n";
                to_xml(l.layer_details(),out);
                out << "</layer>\n";
            }

            template <unsigned long ID, typename U, typename E>
            void operator()(size_t idx, const add_tag_layer<ID,U,E>& /*l*/)
            {
                out << "<layer idx='"<<idx<<"' type='tag' id='"<<ID<<"'/>\n";
            }

            template <template<typename> class T, typename U>
            void operator()(size_t idx, const add_skip_layer<T,U>& /*l*/)
            {
                out << "<layer idx='"<<idx<<"' type='skip' id='"<<(tag_id<T>::id)<<"'/>\n";
            }

        private:

            std::ostream& out;
        };
    }

    template <typename net_type>
    void net_to_xml (
        const net_type& net,
        std::ostream& out
    )
    {
        auto old_precision = out.precision(9);
        out << "<net>\n";
        visit_layers(net, impl::visitor_net_to_xml(out));
        out << "</net>\n";
        // restore the original stream precision.
        out.precision(old_precision);
    }

    template <typename net_type>
    void net_to_xml (
        const net_type& net,
        const std::string& filename
    )
    {
        std::ofstream fout(filename);
        net_to_xml(net, fout);
    }

// ----------------------------------------------------------------------------------------

    namespace impl
    {
        class visitor_net_to_dot
        {
        public:

            visitor_net_to_dot(std::ostream& out) : out(out) {}

            template <typename input_layer_type>
            void operator()(size_t i, input_layer_type&)
            {
                start_node(i, "input");
                end_node();
                from = i;
            }

            template <typename T, typename U>
            void operator()(size_t i, const add_loss_layer<T, U>&)
            {
                start_node(i, "loss");
                end_node();
                update(i);
            }

            template <template <typename> class... TAGS, typename U>
            void operator()(size_t i, const add_loss_layer<loss_yolo_<TAGS...>, U>&)
            {
                start_node(i, "loss_yolo");
                end_node();
                std::ostringstream sout;
                concat_helper_impl<TAGS...>::list_tags(sout);
                const auto tags = dlib::split(sout.str(), ",");
                for (const auto& tag : tags)
                    out << tag_to_layer.at(std::stoul(tag)) << " -> " << i << '\n';
            }

            template <unsigned long ID, typename U, typename E>
            void operator()(size_t i, const add_tag_layer<ID, U, E>&)
            {
                // check for consecutive tag layers
                tagged_layers.push_back(i);
                std::sort(tagged_layers.begin(), tagged_layers.end());
                std::vector<unsigned long> diffs;
                std::adjacent_difference(tagged_layers.begin(), tagged_layers.end(), std::back_inserter(diffs));
                from = i + 1;
                if (diffs.size() > 1 && diffs[1] == 1)
                {
                    for (size_t id = 1; id < diffs.size(); ++id)
                    {
                        if (diffs[id] == 1)
                            ++from;
                        else
                            break;
                    }
                }
                tag_to_layer[ID] = from;

                // In case we wanted to draw the tagged layers, instead:
                // tag_to_layer[ID] = i;
                // start_node(i, "tag", "Mrecord");
                // out << " | {id|{" << ID << "}}";
                // end_node();
                // update(i);
            }

            // Handle the special case when the tag layer is followed by a skip layer
            template <unsigned long ID, template <typename> class TAG, typename U, typename E>
            void operator()(size_t i, const add_tag_layer<ID, add_skip_layer<TAG, U>, E>&)
            {
                tagged_layers.push_back(i);
                const auto t = tag_id<TAG>::id;
                tag_to_layer.at(t) = from;
            }

            template <template <typename> class TAG, typename U>
            void operator()(size_t, const add_skip_layer<TAG, U>&)
            {
                const auto t = tag_id<TAG>::id;
                from = tag_to_layer.at(t);
            }

            template <long nf, long nr, long nc, int sy, int sx, int py, int px, typename U, typename E>
            void operator()(size_t i, const add_layer<con_<nf, nr, nc, sy, sx, py, px>, U, E>& l)
            {
                start_node(i, "con");
                out << " | {filters|{" << l.layer_details().num_filters() << "}}";
                out << " | {size|{" << nr << "," << nc << "}}";
                if (sy != 1 || sx != 1)
                    out << " | {stride|{" << sy<< "," << sx << "}}";
                if (py != 0 || px != 0)
                    out << " | {pad|{" << py<< "," << px << "}}";
                end_node();
                update(i);
            }

            template <long nf, long nr, long nc, int sy, int sx, int py, int px, typename U, typename E>
            void operator()(size_t i, const add_layer<cont_<nf, nr, nc, sy, sx, py, px>, U, E>& l)
            {
                start_node(i, "cont");
                out << " | {filters|{" << l.layer_details().num_filters() << "}}";
                out << " | {size|{" << nr << "," << nc << "}}";
                if (sy != 1 || sx != 1)
                    out << " | {stride|{" << sy<< "," << sx << "}}";
                if (py != 0 || px != 0)
                    out << " | {pad|{" << py<< "," << px << "}}";
                end_node();
                update(i);
            }

            template <int sy, int sx, typename U, typename E>
            void operator()(size_t i, const add_layer<upsample_<sy, sx>, U, E>&)
            {
                start_node(i, "upsample");
                if (sy != 1 || sx != 1)
                    out << " | {scale|{" << sy<< "," << sx << "}}";
                end_node();
                update(i);
            }

            template <int NR, int NC, typename U, typename E>
            void operator()(size_t i, const add_layer<resize_to_<NR, NC>, U, E>&)
            {
                start_node(i, "resize_to");
                out << " | {size|{" << NR << "," << NC << "}}";
                end_node();
                update(i);
            }

            template <long nr, long nc, int sy, int sx, int py, int px, typename U, typename E>
            void operator()(size_t i, const add_layer<max_pool_<nr, nc, sy, sx, py, px>, U, E>&)
            {
                start_node(i, "max_pool");
                out << " | {size|{" << nr << "," << nc << "}}";
                if (sy != 1 || sx != 1)
                    out << " | {stride|{" << sy<< "," << sx << "}}";
                if (py != 0 || px != 0)
                    out << " | {pad|{" << py<< "," << px << "}}";
                end_node();
                update(i);
            }

            template <long nr, long nc, int sy, int sx, int py, int px, typename U, typename E>
            void operator()(size_t i, const add_layer<avg_pool_<nr, nc, sy, sx, py, px>, U, E>&)
            {
                start_node(i, "avg_pool");
                out << " | {size|{" << nr << "," << nc << "}}";
                if (sy != 1 || sx != 1)
                    out << " | {stride|{" << sy<< "," << sx << "}}";
                if (py != 0 || px != 0)
                    out << " | {pad|{" << py<< "," << px << "}}";
                end_node();
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<layer_norm_, U, E>&)
            {
                start_node(i, "layer_norm");
                end_node();
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<rms_norm_, U, E>&)
            {
                start_node(i, "rms_norm");
                end_node();
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<unit_rms_norm_, U, E>&)
            {
                start_node(i, "unit_rms_norm");
                end_node();
                update(i);
            }

            template <layer_mode MODE, typename U, typename E>
            void operator()(size_t i, const add_layer<bn_<MODE>, U, E>&)
            {
                start_node(i, "batch_norm");
                end_node();
                update(i);
            }

            template <unsigned long no, fc_bias_mode bm, typename U, typename E>
            void operator()(size_t i, const add_layer<fc_<no, bm>, U, E>& l)
            {
                start_node(i, "fc");
                out << " | { outputs |{" << l.layer_details().get_num_outputs() << "}}";
                end_node();
                update(i);
            }

            template <unsigned long no, linear_bias_mode bm, typename U, typename E>
            void operator()(size_t i, const add_layer<linear_<no, bm>, U, E>& l)
            {
                start_node(i, "linear");
                out << " | { outputs |{" << l.layer_details().get_num_outputs() << "}}";
                end_node();
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<dropout_, U, E>&)
            {
                start_node(i, "dropout");
                end_node();
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<multiply_, U, E>&)
            {
                start_node(i, "multiply");
                end_node();
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<affine_, U, E>&)
            {
                start_node(i, "affine");
                end_node();
                update(i);
            }

            template <template <typename> class TAG, typename U, typename E>
            void operator()(size_t i, const add_layer<add_prev_<TAG>, U, E>&)
            {
                start_node(i, "add");
                end_node();
                const auto t = tag_id<TAG>::id;
                out << tag_to_layer.at(t) << " -> " << i << '\n';
                update(i);
            }

            template <template <typename> class TAG, typename U, typename E>
            void operator()(size_t i, const add_layer<mult_prev_<TAG>, U, E>&)
            {
                start_node(i, "mult");
                end_node();
                const auto t = tag_id<TAG>::id;
                out << tag_to_layer.at(t) << " -> " << i << '\n';
                update(i);
            }

            template <template <typename> class TAG, typename U, typename E>
            void operator()(size_t i, const add_layer<multm_prev_<TAG>, U, E>&)
            {
                start_node(i, "multm");
                end_node();
                const auto t = tag_id<TAG>::id;
                out << tag_to_layer.at(t) << " -> " << i << '\n';
                update(i);
            }            

            template <template <typename> class TAG, typename U, typename E>
            void operator()(size_t i, const add_layer<resize_prev_to_tagged_<TAG>, U, E>&)
            {
                start_node(i, "resize_as");
                end_node();
                const auto t = tag_id<TAG>::id;
                out << i << " -> " << tag_to_layer.at(t) << "[style=dashed]\n";
                update(i);
                from = i;
            }

            template <template <typename> class TAG, typename U, typename E>
            void operator()(size_t i, const add_layer<scale_<TAG>, U, E>&)
            {
                start_node(i, "scale");
                end_node();
                const auto t = tag_id<TAG>::id;
                out << tag_to_layer.at(t) << " -> " << i << '\n';
                update(i);
            }

            template <template <typename> class TAG, typename U, typename E>
            void operator()(size_t i, const add_layer<scale_prev_<TAG>, U, E>&)
            {
                start_node(i, "scale");
                end_node();
                const auto t = tag_id<TAG>::id;
                out << tag_to_layer.at(t) << " -> " << i << '\n';
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<relu_, U, E>&)
            {
                start_node(i, "relu");
                end_node();
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<prelu_, U, E>&)
            {
                start_node(i, "prelu");
                end_node();
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<leaky_relu_, U, E>& l)
            {
                start_node(i, "leaky_relu");
                out << " | { alpha |{" << l.layer_details().get_alpha() << "}}";
                end_node();
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<sig_, U, E>&)
            {
                start_node(i, "sigmoid");
                end_node();
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<mish_, U, E>&)
            {
                start_node(i, "mish");
                end_node();
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<htan_, U, E>&)
            {
                start_node(i, "htan");
                end_node();
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<clipped_relu_, U, E>&)
            {
                start_node(i, "clipped_relu");
                end_node();
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<elu_, U, E>&)
            {
                start_node(i, "elu");
                end_node();
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<gelu_, U, E>&)
            {
                start_node(i, "gelu");
                end_node();
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<smelu_, U, E>& l)
            {
                start_node(i, "smelu");
                out << " | { beta |{" << l.layer_details().get_beta() << "}}";
                end_node();
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<silu_, U, E>&)
            {
                start_node(i, "silu");
                end_node();
                update(i);
            }

            template <operation_mode sm, typename U, typename E>
            void operator()(size_t i, const add_layer<softmax_<sm>, U, E>&)
            {
                start_node(i, "softmax");
                end_node();
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<softmax_all_, U, E>&)
            {
                start_node(i, "softmax_all");
                end_node();
                update(i);
            }

            template <template <typename> class... TAGS, typename U, typename E>
            void operator()(size_t i, const add_layer<concat_<TAGS...>, U, E>&)
            {
                start_node(i, "concat");
                end_node();
                std::ostringstream sout;
                concat_helper_impl<TAGS...>::list_tags(sout);
                const auto tags = dlib::split(sout.str(), ",");
                for (const auto& tag : tags)
                    out << tag_to_layer.at(std::stoul(tag)) << " -> " << i << '\n';
                from = i;
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<l2normalize_, U, E>&)
            {
                start_node(i, "l2normalize");
                end_node();
                update(i);
            }

            template <long offset, long k, int nr, int nc, typename U, typename E>
            void operator()(size_t i, const add_layer<extract_<offset, k, nr, nc>, U, E>&)
            {
                start_node(i, "extract");
                out << " | {offset|{" << offset << "}}";
                out << " | {k|{" << k << "}}";
                out << " | {nr|{" << nr << "}}";
                out << " | {nc|{" << nc << "}}";
                end_node();
                update(i);
            }

            template <long long sy, long long sx, typename U, typename E>
            void operator()(size_t i, const add_layer<reorg_<sy, sx>, U, E>&)
            {
                start_node(i, "reorg");
                if (sy != 1 || sx != 1)
                    out << " | {stride|{" << sy<< "," << sx << "}}";
                end_node();
                update(i);
            }

            template <long k, long nr, long nc, typename U, typename E>
            void operator()(size_t i, const add_layer<reshape_to_<k, nr, nc>, U, E>&)
            {
                start_node(i, "reshape_to");
                if (k == -1) out << " | {k|{unchanged}}";
                else out << " | {k|{" << k << "}}";
                if (nr == -1) out << " | {nr|{unchanged}}";
                else out << " | {nr|{" << nr << "}}";
                if (nc == -1) out << " | {nc|{unchanged}}";
                else out << " | {nc|{" << nc << "}}";
                end_node();
                update(i);
            }

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<transpose_, U, E>&)
            {
                start_node(i, "transpose");
                end_node();
                update(i);
            }

            template <unsigned long ne, unsigned long ed, typename U, typename E>
            void operator()(size_t i, const add_layer<embeddings_<ne, ed>, U, E>& l)
            {
                start_node(i, "embeddings");
                out << " | {num_embeddings|{" << l.layer_details().get_num_embeddings() << "}}";
                out << " | {embedding_dim|{" << l.layer_details().get_embedding_dim() << "}}";
                end_node();
                update(i);
            }            

            template <typename U, typename E>
            void operator()(size_t i, const add_layer<positional_encodings_, U, E>&)
            {
                start_node(i, "positional_encodings");
                end_node();
                update(i);
            }

            template <long diag, typename tag, long num, long den, typename U, typename E>
            void operator()(size_t i, const add_layer<tril_<diag, tag, num, den>, U, E>&)
            {
                start_node(i, "tril");
                out << " | {diag|{" << diag << "}}";
                out << " | {diag_value|{";
                
                if (std::is_same<tag, neg_infinity_tag>::value) out << "-inf";
                else if (std::is_same<tag, zero_tag>::value) out << "0";
                else out << static_cast<float>(num) / static_cast<float>(den);
                
                out << "}}";
                end_node();
                update(i);
            }

            template <long repeat_factor, typename U, typename E>
            void operator()(size_t i, const add_layer<repeat_heads_<repeat_factor>, U, E>&)
            {
                start_node(i, "repeat_heads");
                out << " | {repeat_factor|{" << repeat_factor << "}}";
                end_node();
                update(i);
            }

            template <typename H_NET, typename L_NET, int N, int T, hrm_init INIT,
                typename U, typename E>
            void operator()(size_t i, const add_layer<hrm_<H_NET, L_NET, N, T, INIT>, U, E>& l)
            {
                start_node(i, "hrm");
                out << " | {H_cycles|{" << N << "}}";
                out << " | {L_steps|{" << T << "}}";
                out << " | {hidden_dim|{" << l.layer_details().get_hidden_dim() << "}}";
                out << " | {h_params|{" << count_parameters(l.layer_details().get_h_net()) << "}}";
                out << " | {l_params|{" << count_parameters(l.layer_details().get_l_net()) << "}}";
                end_node();
                update(i);
            }

            template <typename EXPERT_NET, typename GATE_NET, long NE, long TOP_E, typename MODE, typename U, typename E>
            void operator()(size_t i, const add_layer<moe_<EXPERT_NET, GATE_NET, NE, TOP_E, MODE>, U, E>& l)
            {
                start_node(i, "moe");
                out << " | {experts|{" << l.layer_details().num_experts() << "}}";
                out << " | {top_k|{" << l.layer_details().num_active_experts() << "}}";
                if (l.layer_details().num_experts() > 0)
                    out << " | {expert_params|{" << count_parameters(l.layer_details().get_expert(0)) << "}}";
                out << " | {gate_params|{" << count_parameters(l.layer_details().get_gate()) << "}}";
                out << " | {training|{" << (l.layer_details().is_training_mode() ? "yes" : "no") << "}}";
                end_node();
                update(i);
            }
            
            template <typename T, typename U, typename E>
            void operator()(size_t i, const add_layer<T, U, E>&)
            {
                start_node(i, "unhandled layer");
                update(i);
            }

        private:
            size_t from;
            std::ostream& out;
            std::unordered_map<size_t, size_t> tag_to_layer;
            std::vector<size_t> tagged_layers;
            void update(const size_t i)
            {
                out << from << " -> " << i << '\n';
                from = i;
            }
            void start_node(const size_t i, const std::string& name, const std::string& shape = "record")
            {
                out << i << " [shape=" << shape << ", label=\"{layer|{" << i << "}} | " << name;
            }
            void end_node()
            {
                out << "\"]\n";
            }

        };
    }
    template <typename net_type>
    void net_to_dot (
        const net_type& net,
        std::ostream& out
    )
    {
        out << "digraph G {\n";
        out << "rankdir = BT\n";
        visit_layers_backwards(net, impl::visitor_net_to_dot(out));
        out << "}";
    }

    template <typename net_type>
    void net_to_dot (
        const net_type& net,
        const std::string& filename
    )
    {
        std::ofstream fout(filename);
        net_to_dot(net, fout);
    }

// ----------------------------------------------------------------------------------------

}

#endif // DLIB_DNn_VISITORS_H_

