// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_TESTS_SMALL_STUDENT_H_
#define ALBIREO_TRAINING_TESTS_SMALL_STUDENT_H_

// The small trainable the tests of the rounds train, grouped queries and one of two experts chosen per window
// (gqa_moe_transformer_config), on a text of its own per student: the rounds exchange its parameters as
// they exchange those of any form, cygnus-test of the registry included.

#include <string>
#include <vector>
#include <dlib/dnn.h>
#include "../core/round.h"

namespace test_support
{
    using namespace dlib;
    using albireo::training::trainable;

    using small_cygnus = gqa_moe_transformer_config<256, 2, 4, 2, 32, 2, 1>;
    using small_net = small_cygnus::network_type<true>;
    const long window = 24;

    const char* const texts[3] = {
        "Shall I compare thee to a summer's day? Thou art more lovely and more temperate: rough winds do shake "
        "the darling buds of May, and summer's lease hath all too short a date.",
        "Let me not to the marriage of true minds admit impediments. Love is not love which alters when it "
        "alteration finds, or bends with the remover to remove.",
        "My mistress' eyes are nothing like the sun; coral is far more red than her lips' red; if snow be white, "
        "why then her breasts are dun; if hairs be wires, black wires grow on her head."
    };

    class cygnus_student : public trainable
    {
    public:
        cygnus_student(const std::string& text, unsigned long seed)
            : rnd_(seed), solvers_(small_net::num_computational_layers, adamw(0.0f, 0.9f, 0.99f))
        {
            std::vector<matrix<int, 0, 1>> x(1, matrix<int, 0, 1>(window));
            x[0] = 0;
            resizable_tensor in;
            net_.to_tensor(x.begin(), x.end(), in);
            net_.forward(in);
            set_text(text);
        }

        // The text the student trains on from now on, as a share of the data of a master brings it.
        void set_text(const std::string& text)
        {
            text_ = text;
            ex_.clear();
            ey_.clear();
            for (long s = 0; s + window + 1 <= static_cast<long>(text_.size()); s += window)
            {
                ex_.emplace_back();
                ey_.emplace_back();
                make(s, ex_.back(), ey_.back());
            }
        }
        const std::string& text() const { return text_; }

        parameter_layout layout() override { return get_parameter_layout(net_); }
        void get_parameters(std::vector<float>& out) override { get_parameter_vector(net_, out); }
        void set_parameters(const std::vector<float>& in) override { set_parameter_vector(net_, in); }
        double tokens_per_step() override { return 8.0 * window; }

        double train_step(std::vector<float>* squares) override
        {
            x_.resize(8);
            y_.resize(8);
            for (size_t b = 0; b < 8; ++b)
                make(static_cast<long>(rnd_.get_random_32bit_number() % (text_.size() - window)), x_[b], y_[b]);
            net_.to_tensor(x_.begin(), x_.end(), in_);
            const double loss = net_.compute_parameter_gradients(in_, y_.begin());
            if (squares)
                accumulate_squared_gradients(net_, *squares);
            net_.update_parameters(make_sstack(solvers_), 3e-3);
            return loss;
        }

        double evaluation_loss() override
        {
            net_.to_tensor(ex_.begin(), ex_.end(), in_);
            return net_.compute_loss(in_, ey_.begin());
        }

    private:
        void make(long start, matrix<int, 0, 1>& x, matrix<unsigned long, 0, 1>& y)
        {
            x.set_size(window);
            y.set_size(window);
            for (long t = 0; t < window; ++t)
            {
                x(t) = static_cast<unsigned char>(text_[static_cast<size_t>(start + t)]);
                y(t) = static_cast<unsigned char>(text_[static_cast<size_t>(start + t + 1)]);
            }
        }

        std::string text_;
        dlib::rand rnd_;
        small_net net_;
        std::vector<adamw> solvers_;
        std::vector<matrix<int, 0, 1>> x_, ex_;
        std::vector<matrix<unsigned long, 0, 1>> y_, ey_;
        resizable_tensor in_;
    };
}

#endif // ALBIREO_TRAINING_TESTS_SMALL_STUDENT_H_
