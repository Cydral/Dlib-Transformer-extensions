// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_MODEL_IMPL_H_
#define ALBIREO_TRAINING_CORE_MODEL_IMPL_H_

// The trainable of an architecture, instantiated in one source per architecture (model_*.cpp) so
// that no compilation holds more than one network type.

#include <algorithm>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <dlib/data_io/distillation_traces.h>
#include <dlib/data_io/language_model_data.h>

#include "model.h"

namespace albireo
{
namespace training
{
    namespace forms
    {
        /*
            The settings configure() gives the networks of the forms beyond what their types carry, the same on
            every computer of a session: no token cuts the n-grams (end of text -1), since a form does not know the
            tokenizer of its session; the selection bias of the experts stays at 0, a state outside the parameters
            that the rounds would leave behind; and their balance loss, of weight 0.01, reaches the routers through
            the parameters the rounds exchange. The examples of the library, which know their tokenizer, cut the
            n-grams at </text>.
        */
        constexpr long form_end_of_text = -1;
        constexpr double form_bias_update_rate = 0;
        constexpr double form_balance_loss_weight = 1e-2;

        /*
            The chunks of the teachers (0.17.0): a batch whose windows hold chunks adds their term to the gradient
            the cross-entropy wrote (dlib::add_chunk_likelihood_gradient()), with the temperature of approximate
            likelihood matching, a weight equal to that of the cross-entropy, and the weight of one chunk bounded.
            The loss of the network, and so the fingerprint of the form, stays the cross-entropy: a session with
            probabilities computes with the networks of a session without them.
        */
        constexpr double chunk_temperature = 100;
        constexpr double chunk_weight = 1;
        constexpr double chunk_weight_bound = 8;

        template <typename config, typename net_type>
        void configure_form(net_type& net)
        {
            config::configure(net, form_end_of_text, form_bias_update_rate, form_balance_loss_weight);
        }

        /*
            What computes with the parameters of a form, for architecture_fingerprint(): its network configured as
            the form configures it, before its first pass, in the archive of dlib, which holds the settings its
            layers write (the widths, the heads, the hash and the end of text of the n-grams, the epsilons, the
            rotary base, the balance of the experts) and no parameter yet, then the description of its definition,
            which names what the type alone carries, such as the rotated values of each head of the attention. Both
            are the same on every platform.
        */
        template <typename config>
        std::string signature_of()
        {
            typename config::template network_type<true> net;
            configure_form<config>(net);
            std::ostringstream out;
            dlib::serialize(net, out);
            const std::string definition = config::model_info::describe();
            dlib::serialize(definition, out);
            return out.str();
        }

        // The shapes of the parameters of a form, from a pass on a few tokens: no dataset and no copy of them.
        template <typename config>
        dlib::parameter_layout layout_of_form()
        {
            typename config::template network_type<true> net;
            configure_form<config>(net);
            std::vector<dlib::matrix<int, 0, 1>> x(1, dlib::matrix<int, 0, 1>(8));
            x[0] = 0;
            dlib::resizable_tensor in;
            net.to_tensor(x.begin(), x.end(), in);
            net.forward(in);
            return dlib::get_parameter_layout(net);
        }

        template <typename config>
        class language_model : public trainable
        {
        public:
            using net_type = typename config::template network_type<true>;
            /*
                The evaluations run on the network that trains: a hybrid decoder has one type for training and
                inference, its layers reading their mode from network_context, which the forms leave in training,
                so that a second network would hold a second copy of every parameter (1 GB for Cygnus-M).
            */
            static_assert(std::is_same<net_type, typename config::template network_type<false>>::value,
                "a form evaluates on the network that trains, of the type of the form for inference");

            /*
                The windows of the documents, then those of the examples (D30), as positions in the streams of the
                corpus (0.15.0): each answer, its end mark included, scored after its question, whose positions
                carry the label one past the vocabulary, which the loss ignores, so that the model learns the
                answers and never the questions whatever their length against the window. The positions that no
                token follows, at the end of the last window of the documents, carry that label as well. The
                windows split as dlib::split_training_dataset() splits the windows it is given, by the same
                draws, and each batch reads its windows from the corpus, which no window copies.
            */
            language_model(const std::shared_ptr<token_corpus>& corpus, long window, const training_options& o)
                : options_(o), rnd_(o.seed), solvers_(net_type::num_computational_layers,
                      dlib::adamw(static_cast<float>(o.weight_decay), 0.9f, 0.99f)), corpus_(corpus), window_(window)
            {
                configure_form<config>(net_);
                ignored_ = static_cast<unsigned long>(config::VOCAB_SIZE);
                net_.loss_details().set_ignore_index(static_cast<long>(ignored_));
                if (!corpus_ || corpus_->vocabulary() <= 0 || corpus_->vocabulary() > config::VOCAB_SIZE)
                    throw std::invalid_argument("make_trainable: a token out of the vocabulary");
                std::vector<token_window> all;
                next_document_ = document_windows(*corpus_, window_, 0, all);
                next_example_ = example_windows(*corpus_, window_, 0, all);
                const size_t n = all.size();
                std::vector<size_t> order(n);
                for (size_t i = 0; i < n; ++i)
                    order[i] = i;
                dlib::rand draws;
                if (o.seed != 0)
                    draws = dlib::rand(o.seed);
                for (size_t i = n; i > 1; --i)
                    std::swap(order[i - 1], order[draws.get_random_32bit_number() % i]);
                const size_t held = static_cast<size_t>(n * o.held_out);
                for (size_t k = 0; k < n; ++k)
                    (k < held ? eval_ : train_).push_back(all[order[k]]);
                // A small corpus keeps one window to evaluate on, as soon as it gives two.
                if (eval_.empty() && train_.size() >= 2)
                {
                    eval_.push_back(train_.back());
                    train_.pop_back();
                }
                if (train_.empty() || eval_.empty())
                    throw std::invalid_argument("make_trainable: a corpus too short for one window to train on and "
                        "one to evaluate");
                if (eval_.size() > o.max_evaluation_windows)
                    eval_.resize(o.max_evaluation_windows);
                // The windows of the evaluation read the tokens they hold now, however the corpus grows (0.15.0): a
                // corpus fed anew, a slice for instance, draws a split of its own.
                for (token_window& w : eval_)
                    w.end = w.examples ? corpus_->example_tokens() : corpus_->document_tokens();
                // The first pass gives every layer its parameters, every expert included.
                batch_x_.resize(1);
                batch_y_.resize(1);
                read_window(*corpus_, train_[0], window_, ignored_, batch_x_[0], batch_y_[0]);
                net_.to_tensor(batch_x_.begin(), batch_x_.end(), in_);
                net_.forward(in_);
            }

            bool reads_corpus() const override { return true; }

            void corpus_grew() override
            {
                // The tokens added since the last windows, for the training: the evaluations keep their windows.
                next_document_ = document_windows(*corpus_, window_, next_document_, train_);
                next_example_ = example_windows(*corpus_, window_, next_example_, train_);
            }

            dlib::parameter_layout layout() override { return dlib::get_parameter_layout(net_); }
            void get_parameters(std::vector<float>& out) override { dlib::get_parameter_vector(net_, out); }
            void set_parameters(const std::vector<float>& in) override { dlib::set_parameter_vector(net_, in); }
            double tokens_per_step() override
            {
                return static_cast<double>(options_.batch) * static_cast<double>(window_);
            }

            double train_step(std::vector<float>* squares) override
            {
                batch_x_.resize(static_cast<size_t>(options_.batch));
                batch_y_.resize(static_cast<size_t>(options_.batch));
                batch_chunks_.resize(static_cast<size_t>(options_.batch));
                bool chunks = false;
                for (size_t b = 0; b < batch_x_.size(); ++b)
                {
                    const size_t k = static_cast<size_t>(rnd_.get_random_64bit_number() % train_.size());
                    read_window(*corpus_, train_[k], window_, ignored_, batch_x_[b], batch_y_[b],
                        corpus_->chunks() > 0 ? &batch_chunks_[b] : nullptr);
                    chunks = chunks || !batch_chunks_[b].empty();
                }
                net_.to_tensor(batch_x_.begin(), batch_x_.end(), in_);
                double loss = 0;
                if (chunks)
                {
                    // The cross-entropy writes its gradient, the chunks of the teachers add theirs (0.17.0).
                    loss = net_.compute_loss(in_, batch_y_.begin());
                    targets_.resize(batch_x_.size());
                    for (size_t b = 0; b < batch_x_.size(); ++b)
                    {
                        targets_[b].hard = batch_y_[b];
                        targets_[b].chunks.clear();
                        for (const window_chunk& c : batch_chunks_[b])
                        {
                            dlib::chunk_target t;
                            t.begin = c.begin;
                            t.end = c.end;
                            t.teacher_log_prob = c.log_prob;
                            targets_[b].chunks.push_back(t);
                        }
                    }
                    dlib::add_chunk_likelihood_gradient(net_.subnet().get_output(), targets_.begin(),
                        chunk_temperature, chunk_weight, chunk_weight_bound, static_cast<long>(ignored_),
                        net_.subnet().get_gradient_input());
                    net_.back_propagate_error(in_);
                }
                else
                {
                    loss = net_.compute_parameter_gradients(in_, batch_y_.begin());
                }
                if (squares)
                    dlib::accumulate_squared_gradients(net_, *squares);
                net_.update_parameters(dlib::make_sstack(solvers_), options_.learning_rate);
                return loss;
            }

            double evaluation_loss() override
            {
                // The mean over the held-out windows, by batches of the size of the training ones. A forward pass
                // changes no parameter, and the next step of training runs its own before its backward pass.
                double sum = 0;
                size_t count = 0;
                const size_t step = static_cast<size_t>(options_.batch);
                for (size_t at = 0; at < eval_.size(); at += step)
                {
                    const size_t end = std::min(eval_.size(), at + step);
                    batch_x_.resize(end - at);
                    batch_y_.resize(end - at);
                    for (size_t k = at; k < end; ++k)
                        read_window(*corpus_, eval_[k], window_, ignored_, batch_x_[k - at], batch_y_[k - at]);
                    net_.to_tensor(batch_x_.begin(), batch_x_.end(), in_);
                    sum += net_.compute_loss(in_, batch_y_.begin()) * (end - at);
                    count += end - at;
                }
                return sum / static_cast<double>(count);
            }

        private:
            training_options options_;
            dlib::rand rnd_;
            net_type net_;
            std::vector<dlib::adamw> solvers_;
            std::shared_ptr<const token_corpus> corpus_;
            long window_;
            unsigned long ignored_ = 0;
            std::vector<token_window> train_, eval_;
            // Where the windows of the tokens the corpus takes next begin, in each of its streams.
            size_t next_document_ = 0, next_example_ = 0;
            std::vector<dlib::matrix<int, 0, 1>> batch_x_;
            std::vector<dlib::matrix<unsigned long, 0, 1>> batch_y_;
            // The chunks of the teachers in the windows of a batch, and the targets of their term (0.17.0).
            std::vector<std::vector<window_chunk>> batch_chunks_;
            std::vector<dlib::cross_tokenizer_target> targets_;
            dlib::resizable_tensor in_;
        };

        template <typename config>
        size_t count_of()
        {
            typename config::template network_type<true> net;
            configure_form<config>(net);
            std::vector<dlib::matrix<int, 0, 1>> x(1, dlib::matrix<int, 0, 1>(8));
            x[0] = 0;
            dlib::resizable_tensor in;
            net.to_tensor(x.begin(), x.end(), in);
            net.forward(in);
            return dlib::count_parameters(net);
        }

        std::unique_ptr<trainable> make_cygnus_m(const std::shared_ptr<token_corpus>& corpus, long window,
            const training_options& o);
        std::unique_ptr<trainable> make_cygnus_s(const std::shared_ptr<token_corpus>& corpus, long window,
            const training_options& o);
        std::unique_ptr<trainable> make_cygnus_test(const std::shared_ptr<token_corpus>& corpus, long window,
            const training_options& o);
        size_t count_cygnus_m();
        size_t count_cygnus_s();
        size_t count_cygnus_test();
        std::string signature_cygnus_m();
        std::string signature_cygnus_s();
        std::string signature_cygnus_test();
        dlib::parameter_layout layout_cygnus_m();
        dlib::parameter_layout layout_cygnus_s();
        dlib::parameter_layout layout_cygnus_test();
    }
}
}

#endif // ALBIREO_TRAINING_CORE_MODEL_IMPL_H_
