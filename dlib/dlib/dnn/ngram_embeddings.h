// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_DNn_NGRAM_EMBEDDINGS_H_
#define DLIB_DNn_NGRAM_EMBEDDINGS_H_

#include "ngram_embeddings_abstract.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "../cuda/tensor_tools.h"
#include "core.h"
#include "linear_attention.h"
#include "network_context.h"

namespace dlib
{

// ----------------------------------------------------------------------------------------

    namespace impl
    {
        inline uint64_t ngram_splitmix64(uint64_t value)
        {
            value += 0x9E3779B97F4A7C15ull;
            value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
            value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
            return value ^ (value >> 31);
        }

        inline bool ngram_is_prime(uint64_t value)
        {
            if (value < 2) return false;
            if (value % 2 == 0) return value == 2;
            for (uint64_t d = 3; d * d <= value; d += 2)
                if (value % d == 0) return false;
            return true;
        }

        inline void ngram_hash_tables(
            uint64_t vocab_bound,
            long ngram,
            long heads_per_ngram,
            uint64_t table_base,
            long layer_index,
            uint64_t seed,
            std::vector<uint64_t>& multipliers,
            std::vector<uint64_t>& sizes,
            std::vector<uint64_t>& offsets
        )
        {
            // The multipliers keep each product of a token below 2^63, as the reference draws them.
            const uint64_t largest = (uint64_t(1) << 63) - 1;
            const uint64_t half_bound = std::max<uint64_t>(1, largest / std::max<uint64_t>(vocab_bound, 1) / 2);
            const uint64_t base_seed = seed + 10007ull * static_cast<uint64_t>(layer_index);
            multipliers.clear();
            for (long i = 0; i < ngram; ++i)
                multipliers.push_back(2 * (ngram_splitmix64(base_seed + 0x9E3779B97F4A7C15ull
                    * static_cast<uint64_t>(i + 1)) % half_bound) + 1);
            // Each head takes the next prime after those of the heads before it, the heads of the
            // earlier layers included.
            const long heads = (ngram - 1) * heads_per_ngram;
            sizes.clear();
            offsets.clear();
            uint64_t prime = table_base - 1, total = 0;
            for (long h = 0; h < (layer_index + 1) * heads; ++h)
            {
                ++prime;
                while (!ngram_is_prime(prime)) ++prime;
                if (h < layer_index * heads) continue;
                sizes.push_back(prime);
                offsets.push_back(total);
                total += prime;
            }
        }
    }

// ----------------------------------------------------------------------------------------

    template <
        long STREAMS_,
        long NGRAM_,
        long HEADS_PER_NGRAM_,
        long HEAD_DIM_,
        long KERNEL_,
        template <typename> class TOKENS_TAG
        >
    class ngram_embeddings_
    {
    public:
        static constexpr long STREAMS = STREAMS_;
        static constexpr long NGRAM = NGRAM_;
        static constexpr long HEADS_PER_NGRAM = HEADS_PER_NGRAM_;
        static constexpr long HEAD_DIM = HEAD_DIM_;
        static constexpr long KERNEL = KERNEL_;
        static constexpr long HEADS = (NGRAM_ - 1) * HEADS_PER_NGRAM_;
        static constexpr long WIDTH = HEADS * HEAD_DIM_;
        static_assert(STREAMS_ > 0, "The per-layer embeddings read at least one stream");
        static_assert(NGRAM_ >= 2, "The n-grams hold at least two tokens");
        static_assert(HEADS_PER_NGRAM_ > 0 && HEAD_DIM_ > 0, "Each size of n-gram has heads of some values");
        static_assert(KERNEL_ > 0, "The convolution has at least one tap");

        explicit ngram_embeddings_(
            long vocab_bound_ = 65536,
            long eos_id_ = -1,
            unsigned long long table_base_ = 1009,
            long layer_index_ = 0,
            unsigned long long seed_ = 1234,
            double eps_ = 1e-6
        ) :
            vocab_bound(vocab_bound_),
            eos_id(eos_id_),
            table_base(table_base_),
            layer_index(layer_index_),
            seed(seed_),
            eps(eps_),
            learning_rate_multiplier(1),
            weight_decay_multiplier(0)
        {
            DLIB_CASSERT(vocab_bound > eos_id && table_base > 1 && table_base <= (1u << 24) && layer_index >= 0 &&
                layer_index <= 4096);
            impl::ngram_hash_tables(static_cast<uint64_t>(vocab_bound), NGRAM_, HEADS_PER_NGRAM_, table_base,
                layer_index, seed, multipliers, sizes, offsets);
        }

        long get_vocab_bound() const { return vocab_bound; }
        long get_eos_id() const { return eos_id; }
        unsigned long long get_table_base() const { return table_base; }
        long get_layer_index() const { return layer_index; }
        unsigned long long get_seed() const { return seed; }
        double get_eps() const { return eps; }
        long table_rows() const { return static_cast<long>(offsets.back() + sizes.back()); }
        const std::vector<uint64_t>& get_multipliers() const { return multipliers; }
        const std::vector<uint64_t>& get_head_sizes() const { return sizes; }
        const std::vector<uint64_t>& get_head_offsets() const { return offsets; }

        double get_learning_rate_multiplier() const { return learning_rate_multiplier; }
        double get_weight_decay_multiplier() const { return weight_decay_multiplier; }
        void set_learning_rate_multiplier(double val) { learning_rate_multiplier = val; }
        void set_weight_decay_multiplier(double val) { weight_decay_multiplier = val; }

        inline dpoint map_input_to_output(const dpoint& p) const { return p; }
        inline dpoint map_output_to_input(const dpoint& p) const { return p; }

        // The state kept for the next call in the prefill and incremental modes.
        void reset_state()
        {
            history.clear();
            token_history.clear();
        }

        template <typename SUBNET>
        void setup(const SUBNET& sub)
        {
            const tensor& x = sub.get_output();
            DLIB_CASSERT(x.k() == 1 && x.nc() > 0 && x.nc() % STREAMS_ == 0,
                "ngram_embeddings expects tensors of shape (batch, 1, tokens, streams*embedding)");
            S = x.nc();
            D = S / STREAMS_;
            const size_t rows = static_cast<size_t>(table_rows());
            params.set_size(1, 1, 1, static_cast<long long>(rows * HEAD_DIM_ + WIDTH * S + WIDTH * D + 3 * S
                + S * KERNEL_));
            DLIB_CASSERT(table_rows() <= (1 << 24), "the rows of the table are read as single precision values");
            dlib::rand rnd(static_cast<time_t>(seed));
            // The table as the reference draws it, the projections by the sizes of their inputs and outputs,
            // the norms kept as their differences from 1, the convolution by its taps.
            float* p = params.host();
            for (size_t i = 0; i < rows * HEAD_DIM_; ++i) p[i] = static_cast<float>(0.02 * rnd.get_random_gaussian());
            size_t at = rows * HEAD_DIM_;
            impl::fill_uniform(params, at, static_cast<size_t>(WIDTH * S), std::sqrt(6.0 / (WIDTH + S)), rnd);
            at += static_cast<size_t>(WIDTH * S);
            impl::fill_uniform(params, at, static_cast<size_t>(WIDTH * D), std::sqrt(6.0 / (WIDTH + D)), rnd);
            at += static_cast<size_t>(WIDTH * D);
            for (size_t i = 0; i < static_cast<size_t>(3 * S); ++i) p[at + i] = 0;
            at += static_cast<size_t>(3 * S);
            impl::fill_uniform(params, at, static_cast<size_t>(S * KERNEL_), 1.0 / std::sqrt(double(KERNEL_)), rnd);
            ones.set_size(1, 1, 1, D);
            ones = 1;
            prepare_frequencies();
            reset_state();
        }

        template <typename SUBNET>
        void forward(const SUBNET& sub, resizable_tensor& output)
        {
            const tensor& x = sub.get_output();
            const tensor& tokens = layer<TOKENS_TAG>(sub).get_output();
            DLIB_CASSERT(x.k() == 1 && x.nc() == S, "ngram_embeddings expects the width it was set up with");
            const long B = x.num_samples(), T = x.nr(), M = B * T;
            DLIB_CASSERT(tokens.num_samples() == B && tokens.size() == static_cast<size_t>(M),
                "ngram_embeddings reads one token per step of the stream");

            const auto mode = network_context::get_inference_mode();
            stateful = impl::stateful_mode(mode);
            if (network_context::consume_kv_cache_clear_request() || mode == network_context::inference_mode::prefill
                || (history.size() != 0 && history.num_samples() != B)
                || (!token_history.empty() && static_cast<long>(token_history.size()) != B * (NGRAM_ - 1)))
                reset_state();
            const bool continued = stateful && !token_history.empty();
            used_history.clear();
            if (stateful && history.size() != 0) used_history = history;

            // The rows each step reads: its n-grams hashed into each head.
            masked = impl::padding_mask(B, T, mask);
            const uint64_t start = static_cast<uint64_t>(eos_id >= 0 ? eos_id : 0);
            rows_.set_size(M, HEADS, 1, 1);
            const float* id = tokens.host();
            float* r = rows_.host();
            const float* m = masked ? mask.host() : nullptr;
            std::vector<uint64_t> before(static_cast<size_t>(NGRAM_ - 1)), gram(static_cast<size_t>(NGRAM_));
            if (stateful) token_history.resize(static_cast<size_t>(B * (NGRAM_ - 1)));
            for (long b = 0; b < B; ++b)
            {
                for (long k = 0; k < NGRAM_ - 1; ++k)
                    before[static_cast<size_t>(k)] = continued
                        ? token_history[static_cast<size_t>(b * (NGRAM_ - 1) + k)] : start;
                for (long t = 0; t < T; ++t)
                {
                    const long row = b * T + t;
                    // A step of the padding reads as an end of text.
                    gram[0] = m && m[row] == 0 ? start : static_cast<uint64_t>(std::max(0.0f, id[row]));
                    bool ended = false;
                    for (long k = 1; k < NGRAM_; ++k)
                    {
                        const uint64_t prev = before[static_cast<size_t>(k - 1)];
                        ended = ended || (eos_id >= 0 && prev == start);
                        gram[static_cast<size_t>(k)] = ended ? start : prev;
                    }
                    for (long k = NGRAM_ - 2; k > 0; --k)
                        before[static_cast<size_t>(k)] = before[static_cast<size_t>(k - 1)];
                    before[0] = gram[0];
                    for (long n = 2; n <= NGRAM_; ++n)
                    {
                        uint64_t mixed = gram[0] * multipliers[0];
                        for (long k = 1; k < n; ++k)
                            mixed ^= gram[static_cast<size_t>(k)] * multipliers[static_cast<size_t>(k)];
                        for (long h = (n - 2) * HEADS_PER_NGRAM_; h < (n - 1) * HEADS_PER_NGRAM_; ++h)
                            r[row * HEADS + h] = static_cast<float>(mixed % sizes[static_cast<size_t>(h)]
                                + offsets[static_cast<size_t>(h)]);
                    }
                }
                if (stateful)
                    for (long k = 0; k < NGRAM_ - 1; ++k)
                        token_history[static_cast<size_t>(b * (NGRAM_ - 1) + k)] = before[static_cast<size_t>(k)];
            }

            // The embedding of each step, its key for each stream and the value the streams share.
            embedded.set_size(M, HEADS, 1, HEAD_DIM_);
            tt::embeddings(embedded, rows_, table());
            keys.set_size(M, S);
            tt::gemm(0, keys, 1, alias_tensor(M, WIDTH)(embedded), false, key_weights(), false);
            values.set_size(M, D);
            tt::gemm(0, values, 1, alias_tensor(M, WIDTH)(embedded), false, value_weights(), false);
            norm_forward(keys, M, norm_weights(0), key_norm);
            norm_forward(x, M, norm_weights(1), query_norm);

            // The gate of each stream: the square root of the scaled product of its key and query, kept signed.
            products.set_size(M * STREAMS_);
            tt::dot_prods(false, products, alias_tensor(M * STREAMS_, 1, 1, D)(key_norm.y),
                alias_tensor(M * STREAMS_, 1, 1, D)(query_norm.y));
            gates.set_size(M, STREAMS_);
            const float* g = products.host();
            float* w = gates.host();
            const double root = std::sqrt(static_cast<double>(D));
            for (long i = 0; i < M * STREAMS_; ++i)
            {
                const double v = g[i] / root;
                const double s = std::sqrt(std::max(std::abs(v), 1e-6)) * (v > 0 ? 1.0 : v < 0 ? -1.0 : 0.0);
                w[i] = static_cast<float>(1.0 / (1.0 + std::exp(-s)));
            }
            repeated.set_size(M, STREAMS_, 1, D);
            for (long s = 0; s < STREAMS_; ++s)
                tt::copy_tensor(false, repeated, s, alias_tensor(M, 1, 1, D)(values), 0, 1);
            gated.set_size(M, STREAMS_, 1, D);
            tt::scale_channels(false, gated, repeated, alias_tensor(M, STREAMS_, 1, 1)(gates));
            if (masked) mask_rows(gated, M);

            // The gated values, normalized, through the dilated causal convolution, then SiLU.
            norm_forward(gated, M, norm_weights(2), conv_norm);
            if (masked) mask_rows(conv_norm.y, M);
            tt::causal_conv1d(convolved, alias_tensor(B, 1, T, S)(conv_norm.y), conv_weights(), NGRAM_, true,
                used_history);
            if (stateful) impl::advance_history(history, alias_tensor(B, 1, T, S)(conv_norm.y),
                (KERNEL_ - 1) * NGRAM_);

            output.copy_size(x);
            tt::add(output, x, alias_tensor(B, 1, T, S)(gated));
            tt::add(1, output, 1, convolved);
        }

        template <typename SUBNET>
        void backward(const tensor& gradient_input, SUBNET& sub, tensor& params_grad)
        {
            const tensor& x = sub.get_output();
            const long B = x.num_samples(), T = x.nr(), M = B * T;
            tensor& x_grad = sub.get_gradient_input();
            tt::add(1, x_grad, 1, gradient_input);

            // The convolution, then the norm of its inputs.
            d_normed.copy_size(conv_norm.y);
            d_normed = 0;
            auto dn = alias_tensor(B, 1, T, S)(d_normed);
            auto conv_grad = alias_tensor(S * KERNEL_)(params_grad, conv_offset());
            tt::causal_conv1d_gradient(dn, conv_grad, gradient_input, alias_tensor(B, 1, T, S)(conv_norm.y),
                conv_weights(), NGRAM_, true, used_history);
            if (masked) mask_rows(d_normed, M);
            d_gated.copy_size(gated);
            tt::copy_tensor(false, d_gated, 0, alias_tensor(M, STREAMS_, 1, D)(gradient_input), 0, STREAMS_);
            auto conv_norm_grad = alias_tensor(1, 1, 1, S)(params_grad, norm_offset(2));
            norm_backward(d_normed, gated, M, conv_norm, d_gated, conv_norm_grad);
            if (masked) mask_rows(d_gated, M);

            // The gates: the sigmoid of the signed square root of the scaled products.
            d_weights.set_size(M * STREAMS_);
            tt::dot_prods(false, d_weights, alias_tensor(M * STREAMS_, 1, 1, D)(d_gated),
                alias_tensor(M * STREAMS_, 1, 1, D)(repeated));
            coefficients.set_size(M, STREAMS_);
            const float* g = products.host();
            const float* w = gates.host();
            const float* dw = d_weights.host();
            float* c = coefficients.host();
            const double root = std::sqrt(static_cast<double>(D));
            for (long i = 0; i < M * STREAMS_; ++i)
            {
                const double v = g[i] / root;
                const double ds = dw[i] * w[i] * (1.0 - w[i]);
                // The square root is flat where the magnitude of the product is held at its floor.
                c[i] = std::abs(v) > 1e-6 ? static_cast<float>(ds * 0.5 / std::sqrt(std::abs(v)) / root) : 0.0f;
            }
            d_repeated.copy_size(d_gated);
            tt::scale_channels(false, d_repeated, d_gated, alias_tensor(M, STREAMS_, 1, 1)(gates));
            d_values.set_size(M, 1, 1, D);
            for (long s = 0; s < STREAMS_; ++s) tt::copy_tensor(s > 0, d_values, 0, d_repeated, s, 1);
            d_keys_normed.set_size(M, STREAMS_, 1, D);
            tt::scale_channels(false, d_keys_normed, alias_tensor(M, STREAMS_, 1, D)(query_norm.y),
                alias_tensor(M, STREAMS_, 1, 1)(coefficients));
            d_queries_normed.set_size(M, STREAMS_, 1, D);
            tt::scale_channels(false, d_queries_normed, alias_tensor(M, STREAMS_, 1, D)(key_norm.y),
                alias_tensor(M, STREAMS_, 1, 1)(coefficients));

            // The norms of the queries, read from the streams, and of the keys.
            auto query_norm_grad = alias_tensor(1, 1, 1, S)(params_grad, norm_offset(1));
            norm_backward(d_queries_normed, x, M, query_norm, x_grad, query_norm_grad);
            d_keys.set_size(M, S);
            d_keys = 0;
            auto key_norm_grad = alias_tensor(1, 1, 1, S)(params_grad, norm_offset(0));
            norm_backward(d_keys_normed, keys, M, key_norm, d_keys, key_norm_grad);

            // The projections, then the rows of the table the steps read.
            auto emb = alias_tensor(M, WIDTH)(embedded);
            auto key_grad = alias_tensor(WIDTH, S)(params_grad, key_offset());
            tt::gemm(0, key_grad, 1, emb, true, d_keys, false);
            auto value_grad = alias_tensor(WIDTH, D)(params_grad, value_offset());
            tt::gemm(0, value_grad, 1, emb, true, alias_tensor(M, D)(d_values), false);
            d_embedded.copy_size(embedded);
            auto de = alias_tensor(M, WIDTH)(d_embedded);
            tt::gemm(0, de, 1, d_keys, false, key_weights(), true);
            tt::gemm(1, de, 1, alias_tensor(M, D)(d_values), false, value_weights(), true);
            auto table_grad = alias_tensor(table_rows(), HEAD_DIM_)(params_grad, 0);
            table_grad = 0;
            tt::embeddings_gradient(rows_, d_embedded, table_grad, frequencies, -1.0f, false);
        }

        void clean()
        {
            rows_.clear();
            embedded.clear();
            keys.clear();
            values.clear();
            key_norm.clear();
            query_norm.clear();
            conv_norm.clear();
            products.clear();
            gates.clear();
            repeated.clear();
            gated.clear();
            convolved.clear();
            d_normed.clear();
            d_gated.clear();
            d_weights.clear();
            coefficients.clear();
            d_repeated.clear();
            d_values.clear();
            d_keys_normed.clear();
            d_queries_normed.clear();
            d_keys.clear();
            d_embedded.clear();
            scratch.clear();
            used_history.clear();
        }

        const tensor& get_layer_params() const { return params; }
        tensor& get_layer_params() { return params; }

        friend void serialize(const ngram_embeddings_& item, std::ostream& out)
        {
            serialize("ngram_embeddings_", out);
            serialize(STREAMS_, out);
            serialize(NGRAM_, out);
            serialize(HEADS_PER_NGRAM_, out);
            serialize(HEAD_DIM_, out);
            serialize(KERNEL_, out);
            serialize(item.vocab_bound, out);
            serialize(item.eos_id, out);
            serialize(item.table_base, out);
            serialize(item.layer_index, out);
            serialize(item.seed, out);
            serialize(item.eps, out);
            serialize(item.S, out);
            serialize(item.params, out);
            serialize(item.learning_rate_multiplier, out);
            serialize(item.weight_decay_multiplier, out);
        }

        friend void deserialize(ngram_embeddings_& item, std::istream& in)
        {
            std::string version;
            deserialize(version, in);
            if (version != "ngram_embeddings_")
                throw serialization_error("Unexpected version '" + version
                    + "' found while deserializing dlib::ngram_embeddings_.");
            long streams = 0, ngram = 0, per = 0, dim = 0, kernel = 0;
            deserialize(streams, in);
            deserialize(ngram, in);
            deserialize(per, in);
            deserialize(dim, in);
            deserialize(kernel, in);
            if (streams != STREAMS_ || ngram != NGRAM_ || per != HEADS_PER_NGRAM_ || dim != HEAD_DIM_
                || kernel != KERNEL_)
                throw serialization_error("The ngram_embeddings_ read has another geometry.");
            long vocab_bound = 0, eos_id = 0, layer_index = 0, S = 0;
            unsigned long long table_base = 0, seed = 0;
            double eps = 0, learning_rate_multiplier = 0, weight_decay_multiplier = 0;
            resizable_tensor params;
            deserialize(vocab_bound, in);
            deserialize(eos_id, in);
            deserialize(table_base, in);
            deserialize(layer_index, in);
            deserialize(seed, in);
            deserialize(eps, in);
            deserialize(S, in);
            deserialize(params, in);
            deserialize(learning_rate_multiplier, in);
            deserialize(weight_decay_multiplier, in);
            /*
                A geometry the constructor refuses, or whose table exceeds the rows forward() reads, is
                refused before the tables are drawn from it: the heads of this layer take primes from
                table_base on, after those of the layers before it, each two above the one before at
                least, and their rows add up to 2^24 at most. So are a width of the streams and
                parameters that setup() would not give. The layer keeps what it held when the one read
                is refused.
            */
            const unsigned long long heads = HEADS, layer = static_cast<unsigned long long>(layer_index);
            if (!(vocab_bound > eos_id && table_base > 1 && table_base <= (1u << 24) && layer_index >= 0 &&
                  layer_index <= 4096 &&
                  heads * (table_base - 1) + 2 * layer * heads * heads + heads * (heads - 1) <= (1u << 24)))
                throw serialization_error("The ngram_embeddings_ read has a geometry out of its bounds.");
            std::vector<uint64_t> multipliers, sizes, offsets;
            impl::ngram_hash_tables(static_cast<uint64_t>(vocab_bound), NGRAM_, HEADS_PER_NGRAM_, table_base,
                layer_index, seed, multipliers, sizes, offsets);
            const unsigned long long rows = offsets.back() + sizes.back();
            if (rows > (1u << 24) || S < 0 || S % STREAMS_ != 0 || static_cast<unsigned long long>(S) > params.size())
                throw serialization_error("The ngram_embeddings_ read has a geometry out of its bounds.");
            const unsigned long long s = static_cast<unsigned long long>(S), d = s / STREAMS_;
            const unsigned long long expected = s == 0 ? 0 : rows * HEAD_DIM_ + WIDTH * s + WIDTH * d + 3 * s +
                s * KERNEL_;
            if (params.size() != expected)
                throw serialization_error("The parameters of the ngram_embeddings_ read do not match its geometry.");
            item.vocab_bound = vocab_bound;
            item.eos_id = eos_id;
            item.table_base = table_base;
            item.layer_index = layer_index;
            item.seed = seed;
            item.eps = eps;
            item.S = S;
            item.params = std::move(params);
            item.learning_rate_multiplier = learning_rate_multiplier;
            item.weight_decay_multiplier = weight_decay_multiplier;
            item.multipliers.swap(multipliers);
            item.sizes.swap(sizes);
            item.offsets.swap(offsets);
            item.D = item.S / STREAMS_;
            item.ones.set_size(1, 1, 1, item.D);
            item.ones = 1;
            item.prepare_frequencies();
            item.reset_state();
            item.clean();
        }

        friend std::ostream& operator<<(std::ostream& out, const ngram_embeddings_& item)
        {
            out << "ngram_embeddings (streams=" << STREAMS_ << ", ngram=" << NGRAM_ << ", heads="
                << HEADS << "x" << HEAD_DIM_ << ", rows=" << item.table_rows() << ", kernel=" << KERNEL_
                << ", dilation=" << NGRAM_ << ")"
                << " learning_rate_mult=" << item.learning_rate_multiplier
                << " weight_decay_mult=" << item.weight_decay_multiplier;
            return out;
        }

        friend void to_xml(const ngram_embeddings_& item, std::ostream& out)
        {
            out << "<ngram_embeddings streams='" << STREAMS_ << "' ngram='" << NGRAM_ << "' heads_per_ngram='"
                << HEADS_PER_NGRAM_ << "' head_dim='" << HEAD_DIM_ << "' kernel='" << KERNEL_ << "' rows='"
                << item.table_rows() << "' eos='" << item.eos_id << "' learning_rate_mult='"
                << item.learning_rate_multiplier << "' weight_decay_mult='" << item.weight_decay_multiplier << "'>\n";
            out << mat(item.params);
            out << "</ngram_embeddings>\n";
        }

    private:
        // What a grouped norm keeps for its backward pass: its weights, its normalized input, its scales, its output.
        struct norm_state
        {
            resizable_tensor gamma, unit, scale, y;
            void clear() { gamma.clear(); unit.clear(); scale.clear(); y.clear(); }
        };

        // The places of the parts of the parameters: the table, the projections of the keys and of the
        // value, the weights of the three norms, the taps of the convolution.
        size_t key_offset() const { return static_cast<size_t>(table_rows()) * HEAD_DIM_; }
        size_t value_offset() const { return key_offset() + static_cast<size_t>(WIDTH * S); }
        size_t norm_offset(int which) const { return value_offset() + static_cast<size_t>(WIDTH * D + which * S); }
        size_t conv_offset() const { return norm_offset(3); }

        alias_tensor_instance table() { return alias_tensor(table_rows(), HEAD_DIM_)(params, 0); }
        alias_tensor_instance key_weights() { return alias_tensor(WIDTH, S)(params, key_offset()); }
        alias_tensor_instance value_weights() { return alias_tensor(WIDTH, D)(params, value_offset()); }
        alias_tensor_instance norm_weights(int which) { return alias_tensor(1, 1, 1, S)(params, norm_offset(which)); }
        alias_tensor_instance conv_weights() { return alias_tensor(S * KERNEL_)(params, conv_offset()); }

        // y = x / rms(x) * (1 + w) over each group of D values of the M rows of S values of x.
        void norm_forward(const tensor& x, long M, const tensor& w, norm_state& n)
        {
            n.gamma.set_size(1, 1, 1, S);
            tt::affine_transform(n.gamma, w, 1, 1);
            tt::rms_normalize(eps, n.unit, n.scale, alias_tensor(M, STREAMS_, 1, D)(x).get(), ones, true);
            n.y.set_size(M, 1, 1, S);
            tt::multiply(false, n.y, alias_tensor(M, 1, 1, S)(n.unit), n.gamma);
        }

        // Adds the gradient of the norm with respect to x to x_grad and assigns that of its weights to w_grad.
        void norm_backward(const tensor& dy, const tensor& x, long M, const norm_state& n, tensor& x_grad,
            tensor& w_grad)
        {
            auto gy = alias_tensor(M, 1, 1, S)(dy);
            tt::multiply(false, w_grad, gy.get(), alias_tensor(M, 1, 1, S)(n.unit));
            scratch.copy_size(n.unit);
            d_ones.copy_size(ones);
            auto du = alias_tensor(M, 1, 1, S)(scratch);
            tt::multiply(false, du, gy.get(), n.gamma);
            auto dx = alias_tensor(M, STREAMS_, 1, D)(x_grad);
            tt::rms_normalize_gradient(scratch, n.scale, alias_tensor(M, STREAMS_, 1, D)(x).get(), ones, dx, d_ones,
                d_scale, true);
        }

        /* The device code of tt::embeddings_gradient() adds into a row of the table with atomic operations
           only when the frequency of that row is above 1, and the steps of a batch read the same rows
           through repeated n-grams and through the hash, so every row gets the frequency 2. The layer asks
           for no scaling by frequency, so these values change no gradient. */
        void prepare_frequencies()
        {
            frequencies.set_size(static_cast<long long>(table_rows()), 1, 1, 1);
            frequencies = 2;
        }

        // Zeros the rows of t that the padding of the network context marks.
        void mask_rows(tensor& t, long M)
        {
            auto rows = alias_tensor(M, 1, 1, static_cast<long long>(t.size() / M))(t);
            tt::scale_channels(false, rows, rows, alias_tensor(M, 1, 1, 1)(mask));
        }

        long vocab_bound;
        long eos_id;
        unsigned long long table_base;
        long layer_index;
        unsigned long long seed;
        double eps;
        double learning_rate_multiplier;
        double weight_decay_multiplier;
        long S = 0;
        long D = 0;
        std::vector<uint64_t> multipliers, sizes, offsets;
        resizable_tensor params;
        resizable_tensor ones, d_ones, d_scale, frequencies;
        bool stateful = false;
        bool masked = false;
        resizable_tensor mask;
        resizable_tensor history, used_history;
        std::vector<uint64_t> token_history;
        resizable_tensor rows_, embedded, keys, values, products, gates, repeated, gated, convolved;
        norm_state key_norm, query_norm, conv_norm;
        resizable_tensor d_normed, d_gated, d_weights, coefficients, d_repeated, d_values, d_keys_normed,
            d_queries_normed, d_keys, d_embedded, scratch;
    };

    template <
        long STREAMS,
        long NGRAM,
        long HEADS_PER_NGRAM,
        long HEAD_DIM,
        long KERNEL,
        template <typename> class TOKENS_TAG,
        typename SUBNET
        >
    using ngram_embeddings = add_layer<ngram_embeddings_<STREAMS, NGRAM, HEADS_PER_NGRAM, HEAD_DIM, KERNEL,
        TOKENS_TAG>, SUBNET>;

// ----------------------------------------------------------------------------------------

}

#endif // DLIB_DNn_NGRAM_EMBEDDINGS_H_
