// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the architectures the component trains (core/model.h):
        test_model            the registry, the small form for the tests trained on a text, the
                              count of the dense form for processors, and the refusals;
        test_model full       the same, and the count of Cygnus-M, which takes about 1.5 GB.
*/

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "../core/model.h"

using namespace albireo::training;

namespace
{
    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok) ++failures;
    }

    std::vector<int> bytes_of(const std::string& text)
    {
        std::vector<int> t;
        for (unsigned char c : text)
            t.push_back(c);
        return t;
    }
}

int main(int argc, char** argv)
{
    const bool full = argc > 1 && std::string(argv[1]) == "full";
    try
    {
#if defined(ALBIREO_TRAINING_WITHOUT_CYGNUS_M)
        const bool with_m = false;
#else
        const bool with_m = true;
#endif
        check(architectures().size() == (with_m ? 3u : 2u) && (find_architecture("cygnus-m") != nullptr) == with_m &&
              find_architecture("cygnus-s") && find_architecture("cygnus-test") && !find_architecture("other"),
            "the registry holds Cygnus-M when compiled, its dense form for processors and the form of the tests");

        std::string text;
        for (int k = 0; k < 30; ++k)
            text += "Shall I compare thee to a summer's day? Thou art more lovely and more temperate. ";
        std::vector<std::vector<int>> documents(1, bytes_of(text));
        training_options o;
        o.learning_rate = 3e-3;
        auto model = make_trainable("cygnus-test", documents, o);
        auto twin = make_trainable("cygnus-test", documents, o);
        std::vector<float> a, b;
        model->get_parameters(a);
        twin->get_parameters(b);
        check(model->layout() == twin->layout() && a.size() == model->layout().size(),
            "two models of an architecture share their layout");
        twin->set_parameters(a);
        const double before = model->evaluation_loss();
        double last = 0;
        for (int s = 0; s < 60; ++s)
            last = model->train_step(nullptr);
        const double after = model->evaluation_loss();
        std::printf("     held-out loss %.4f -> %.4f, last training loss %.4f\n", before, after, last);
        check(std::isfinite(before) && after < 0.7 * before, "the held-out loss goes down as the model trains");
        std::vector<float> squares(a.size(), 0.0f);
        model->train_step(&squares);
        double total = 0;
        for (float v : squares)
            total += v;
        check(total > 0 && model->tokens_per_step() == 8.0 * 24, "a step gives the squares of its gradients");
        check(std::abs(twin->evaluation_loss() - before) < 1e-6, "a state set on a model gives the loss of that state");

        const size_t small = parameter_count("cygnus-s");
        std::printf("     cygnus-s: %zu parameters\n", small);
        check(small > 20000000 && small < 40000000, "the dense form for processors holds 20 to 40 million parameters");
        if (full && with_m)
        {
            const size_t m = parameter_count("cygnus-m");
            std::printf("     cygnus-m: %zu parameters\n", m);
            check(m > 250000000 && m < 290000000, "Cygnus-M holds about 269 million parameters");
        }

        bool refused = false;
        try { make_trainable("other", documents, o); }
        catch (const std::invalid_argument&) { refused = true; }
        bool vocabulary = false;
        try { make_trainable("cygnus-test", std::vector<std::vector<int>>(1, std::vector<int>(100, 300)), o); }
        catch (const std::invalid_argument&) { vocabulary = true; }
        bool short_corpus = false;
        try { make_trainable("cygnus-test", std::vector<std::vector<int>>(1, bytes_of("too short")), o); }
        catch (const std::invalid_argument&) { short_corpus = true; }
        training_options wide = o;
        wide.window = 100000;
        bool window = false;
        try { make_trainable("cygnus-test", documents, wide); }
        catch (const std::invalid_argument&) { window = true; }
        check(refused && vocabulary && short_corpus && window,
            "an unknown architecture, a token out of the vocabulary, a short corpus and a wide window are refused");
    }
    catch (const std::exception& e)
    {
        check(false, std::string("unexpected exception: ") + e.what());
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
