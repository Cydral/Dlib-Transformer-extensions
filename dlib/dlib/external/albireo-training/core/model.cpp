// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "model.h"

#include <sstream>
#include <stdexcept>

#include "keys.h"
#include "model_impl.h"

namespace albireo
{
namespace training
{
    const std::vector<architecture>& architectures()
    {
        static const std::vector<architecture> v = {
#if !defined(ALBIREO_TRAINING_WITHOUT_CYGNUS_M)
            { "cygnus-m", dlib::cygnus_m::VOCAB_SIZE, dlib::cygnus_m::WINDOW, true },
#endif
            { "cygnus-s", dlib::cygnus_s::VOCAB_SIZE, dlib::cygnus_s::WINDOW, false },
            { "cygnus-test", 256, 24, false },
        };
        return v;
    }

    const architecture* find_architecture(const std::string& id)
    {
        for (const architecture& a : architectures())
            if (a.id == id)
                return &a;
        return nullptr;
    }

    std::unique_ptr<trainable> make_trainable(const std::string& architecture_id,
        const std::vector<std::vector<int>>& documents, const training_options& options,
        const std::vector<supervised_tokens>& examples)
    {
        const architecture* a = find_architecture(architecture_id);
        if (!a)
            throw std::invalid_argument("make_trainable: unknown architecture " + architecture_id);
        // The streams of a corpus checked against the vocabulary of the architecture.
        std::shared_ptr<token_corpus> corpus = std::make_shared<token_corpus>(a->vocabulary);
        try
        {
            for (const std::vector<int>& d : documents)
                corpus->add_document(d);
            for (const supervised_tokens& e : examples)
                corpus->add_example(e.prompt, e.response);
        }
        catch (const std::invalid_argument&)
        {
            throw std::invalid_argument("make_trainable: a token out of the vocabulary");
        }
        return make_trainable(architecture_id, corpus, options);
    }

    std::unique_ptr<trainable> make_trainable(const std::string& architecture_id,
        const std::shared_ptr<token_corpus>& corpus, const training_options& options)
    {
        const architecture* a = find_architecture(architecture_id);
        if (!a)
            throw std::invalid_argument("make_trainable: unknown architecture " + architecture_id);
        if (options.batch < 1 || options.batch > 4096 || !(options.learning_rate > 0 && options.learning_rate < 1) ||
            !(options.weight_decay >= 0 && options.weight_decay < 1) || options.window < 0 ||
            options.window > a->window || !(options.held_out > 0 && options.held_out < 0.5) ||
            options.max_evaluation_windows < 1)
            throw std::invalid_argument("make_trainable: options out of range");
        const long window = options.window > 0 ? options.window : a->window;
        if (window < 2)
            throw std::invalid_argument("make_trainable: a window of at least two tokens");
        if (!corpus || corpus->vocabulary() <= 0 || corpus->vocabulary() > a->vocabulary)
            throw std::invalid_argument("make_trainable: a corpus of another vocabulary than the architecture");
#if !defined(ALBIREO_TRAINING_WITHOUT_CYGNUS_M)
        if (a->id == "cygnus-m")
            return forms::make_cygnus_m(corpus, window, options);
#endif
        if (a->id == "cygnus-s")
            return forms::make_cygnus_s(corpus, window, options);
        return forms::make_cygnus_test(corpus, window, options);
    }

    dlib::parameter_layout architecture_layout(const std::string& architecture_id)
    {
#if !defined(ALBIREO_TRAINING_WITHOUT_CYGNUS_M)
        if (architecture_id == "cygnus-m") return forms::layout_cygnus_m();
#endif
        if (architecture_id == "cygnus-s") return forms::layout_cygnus_s();
        if (architecture_id == "cygnus-test") return forms::layout_cygnus_test();
        throw std::invalid_argument("architecture_layout: unknown architecture " + architecture_id);
    }

    std::string architecture_fingerprint(const std::string& architecture_id, const dlib::parameter_layout& layout)
    {
        std::string signature;
#if !defined(ALBIREO_TRAINING_WITHOUT_CYGNUS_M)
        if (architecture_id == "cygnus-m") signature = forms::signature_cygnus_m();
#endif
        if (architecture_id == "cygnus-s") signature = forms::signature_cygnus_s();
        if (architecture_id == "cygnus-test") signature = forms::signature_cygnus_test();
        if (signature.empty())
            throw std::invalid_argument("architecture_fingerprint: unknown architecture " + architecture_id);
        std::ostringstream shapes;
        dlib::serialize(layout, shapes);
        const std::string s = shapes.str();
        // The length of the shapes first, so that no part of one runs into the other.
        return to_hex(sha256(std::to_string(s.size()) + ":" + s + signature));
    }

    std::string architecture_refusal(const std::string& architecture_id, const std::string& published,
        const std::string& computed)
    {
        if (published == computed)
            return std::string();
        return "the session trains a form of " + architecture_id + " that this release of Albireo-Training does "
            "not build: its master and this computer run releases that build it otherwise";
    }

    size_t parameter_count(const std::string& architecture_id)
    {
#if !defined(ALBIREO_TRAINING_WITHOUT_CYGNUS_M)
        if (architecture_id == "cygnus-m") return forms::count_cygnus_m();
#endif
        if (architecture_id == "cygnus-s") return forms::count_cygnus_s();
        if (architecture_id == "cygnus-test") return forms::count_cygnus_test();
        throw std::invalid_argument("parameter_count: unknown architecture " + architecture_id);
    }
}
}
