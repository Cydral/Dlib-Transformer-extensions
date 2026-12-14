// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_MODEL_IMPL_H_
#define ALBIREO_TRAINING_CORE_MODEL_IMPL_H_

// The trainable of an architecture, instantiated in one source per architecture (model_*.cpp) so
// that no compilation holds more than one network type.

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

#include <dlib/data_io/language_model_data.h>

#include "model.h"

namespace albireo
{
namespace training
{
    namespace forms
    {
        template <typename config>
        class language_model : public trainable
        {
        public:
            using net_type = typename config::template network_type<true>;
            // The evaluations run on the form for inference, whose mixtures route without noise.
            using infer_type = typename config::template network_type<false>;

            language_model(const std::vector<std::vector<int>>& documents,
                const std::vector<supervised_tokens>& examples, long window, const training_options& o)
                : options_(o), rnd_(o.seed), solvers_(net_type::num_computational_layers,
                      dlib::adamw(static_cast<float>(o.weight_decay), 0.9f, 0.99f))
            {
                const auto in_vocabulary = [](const std::vector<int>& tokens) {
                    for (int t : tokens)
                        if (t < 0 || t >= config::VOCAB_SIZE)
                            throw std::invalid_argument("make_trainable: a token out of the vocabulary");
                };
                for (const auto& d : documents)
                    in_vocabulary(d);
                std::vector<dlib::matrix<int, 0, 1>> x;
                std::vector<dlib::matrix<unsigned long, 0, 1>> y;
                if (!documents.empty())
                    dlib::build_causal_lm_dataset(documents, window, window, 0, 0, true, x, y);
                /*
                    The examples (D30), end to end as the documents are: each answer, its end mark included, scored
                    after its question, whose positions carry the label one past the vocabulary, which the loss of
                    both forms ignores, so that the model learns the answers and never the questions whatever their
                    length against the window. The last window is padded with that label, and a window that scores
                    nothing is left out.
                */
                if (!examples.empty())
                {
                    const unsigned long ignored = static_cast<unsigned long>(config::VOCAB_SIZE);
                    std::vector<int> stream;
                    std::vector<bool> scored;
                    for (const supervised_tokens& e : examples)
                    {
                        in_vocabulary(e.prompt);
                        in_vocabulary(e.response);
                        stream.insert(stream.end(), e.prompt.begin(), e.prompt.end());
                        scored.insert(scored.end(), e.prompt.size(), false);
                        stream.insert(stream.end(), e.response.begin(), e.response.end());
                        scored.insert(scored.end(), e.response.size(), true);
                    }
                    // Position t of a window predicts the token after it: every scored token is predicted once.
                    for (size_t start = 0; start + 1 < stream.size(); start += static_cast<size_t>(window))
                    {
                        dlib::matrix<int, 0, 1> wx(window);
                        dlib::matrix<unsigned long, 0, 1> wy(window);
                        long count = 0;
                        for (long t = 0; t < window; ++t)
                        {
                            const size_t at = start + static_cast<size_t>(t);
                            const bool scores = at + 1 < stream.size() && scored[at + 1];
                            wx(t) = at < stream.size() ? stream[at] : 0;
                            wy(t) = scores ? static_cast<unsigned long>(stream[at + 1]) : ignored;
                            count += scores ? 1 : 0;
                        }
                        if (count > 0)
                        {
                            x.push_back(std::move(wx));
                            y.push_back(std::move(wy));
                        }
                    }
                    net_.loss_details().set_ignore_index(static_cast<long>(ignored));
                    infer_.loss_details().set_ignore_index(static_cast<long>(ignored));
                }
                dlib::split_training_dataset(x, y, o.held_out, o.seed, train_x_, train_y_, eval_x_, eval_y_);
                // A small corpus keeps one window to evaluate on, as soon as it gives two.
                if (eval_x_.empty() && train_x_.size() >= 2)
                {
                    eval_x_.push_back(std::move(train_x_.back()));
                    eval_y_.push_back(std::move(train_y_.back()));
                    train_x_.pop_back();
                    train_y_.pop_back();
                }
                if (train_x_.empty() || eval_x_.empty())
                    throw std::invalid_argument("make_trainable: a corpus too short for one window to train on and "
                        "one to evaluate");
                if (eval_x_.size() > o.max_evaluation_windows)
                {
                    eval_x_.resize(o.max_evaluation_windows);
                    eval_y_.resize(o.max_evaluation_windows);
                }
                // The first pass gives every layer its parameters, every expert included.
                std::vector<dlib::matrix<int, 0, 1>> first(1, train_x_[0]);
                net_.to_tensor(first.begin(), first.end(), in_);
                net_.forward(in_);
                infer_.to_tensor(first.begin(), first.end(), in_);
                infer_.forward(in_);
                if (dlib::get_parameter_layout(infer_) != dlib::get_parameter_layout(net_))
                    throw std::invalid_argument("make_trainable: the forms for training and inference differ");
            }

            dlib::parameter_layout layout() override { return dlib::get_parameter_layout(net_); }
            void get_parameters(std::vector<float>& out) override { dlib::get_parameter_vector(net_, out); }
            void set_parameters(const std::vector<float>& in) override { dlib::set_parameter_vector(net_, in); }
            double tokens_per_step() override
            {
                return static_cast<double>(options_.batch) * static_cast<double>(train_x_[0].size());
            }

            double train_step(std::vector<float>* squares) override
            {
                batch_x_.resize(static_cast<size_t>(options_.batch));
                batch_y_.resize(static_cast<size_t>(options_.batch));
                for (size_t b = 0; b < batch_x_.size(); ++b)
                {
                    const size_t k = static_cast<size_t>(rnd_.get_random_64bit_number() % train_x_.size());
                    batch_x_[b] = train_x_[k];
                    batch_y_[b] = train_y_[k];
                }
                net_.to_tensor(batch_x_.begin(), batch_x_.end(), in_);
                const double loss = net_.compute_parameter_gradients(in_, batch_y_.begin());
                if (squares)
                    dlib::accumulate_squared_gradients(net_, *squares);
                net_.update_parameters(dlib::make_sstack(solvers_), options_.learning_rate);
                return loss;
            }

            double evaluation_loss() override
            {
                // The mean over the held-out windows, by batches of the size of the training ones, on
                // the form for inference holding the parameters of the form for training.
                dlib::get_parameter_vector(net_, buffer_);
                dlib::set_parameter_vector(infer_, buffer_);
                double sum = 0;
                size_t count = 0;
                const size_t step = static_cast<size_t>(options_.batch);
                for (size_t at = 0; at < eval_x_.size(); at += step)
                {
                    const size_t end = std::min(eval_x_.size(), at + step);
                    infer_.to_tensor(eval_x_.begin() + static_cast<std::ptrdiff_t>(at),
                        eval_x_.begin() + static_cast<std::ptrdiff_t>(end), in_);
                    sum += infer_.compute_loss(in_, eval_y_.begin() + static_cast<std::ptrdiff_t>(at)) * (end - at);
                    count += end - at;
                }
                return sum / static_cast<double>(count);
            }

        private:
            training_options options_;
            dlib::rand rnd_;
            net_type net_;
            infer_type infer_;
            std::vector<float> buffer_;
            std::vector<dlib::adamw> solvers_;
            std::vector<dlib::matrix<int, 0, 1>> train_x_, eval_x_, batch_x_;
            std::vector<dlib::matrix<unsigned long, 0, 1>> train_y_, eval_y_, batch_y_;
            dlib::resizable_tensor in_;
        };

        template <typename config>
        size_t count_of()
        {
            typename config::template network_type<true> net;
            std::vector<dlib::matrix<int, 0, 1>> x(1, dlib::matrix<int, 0, 1>(8));
            x[0] = 0;
            dlib::resizable_tensor in;
            net.to_tensor(x.begin(), x.end(), in);
            net.forward(in);
            return dlib::count_parameters(net);
        }

        std::unique_ptr<trainable> make_cygnus_m(const std::vector<std::vector<int>>& documents,
            const std::vector<supervised_tokens>& examples, long window, const training_options& o);
        std::unique_ptr<trainable> make_cygnus_s(const std::vector<std::vector<int>>& documents,
            const std::vector<supervised_tokens>& examples, long window, const training_options& o);
        std::unique_ptr<trainable> make_cygnus_test(const std::vector<std::vector<int>>& documents,
            const std::vector<supervised_tokens>& examples, long window, const training_options& o);
        size_t count_cygnus_m();
        size_t count_cygnus_s();
        size_t count_cygnus_test();
    }
}
}

#endif // ALBIREO_TRAINING_CORE_MODEL_IMPL_H_
