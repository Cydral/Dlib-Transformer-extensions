// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "model.h"

#include <stdexcept>

#include "model_impl.h"

namespace albireo
{
namespace training
{
    const std::vector<architecture>& architectures()
    {
        static const std::vector<architecture> v = {
#if !defined(ALBIREO_TRAINING_WITHOUT_CYGNUS_M)
            { "cygnus-m", 24576, 1024, true },
#endif
            { "cygnus-s", 24576, 256, false },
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
        if (options.batch < 1 || options.batch > 4096 || !(options.learning_rate > 0 && options.learning_rate < 1) ||
            !(options.weight_decay >= 0 && options.weight_decay < 1) || options.window < 0 ||
            options.window > a->window || !(options.held_out > 0 && options.held_out < 0.5) ||
            options.max_evaluation_windows < 1)
            throw std::invalid_argument("make_trainable: options out of range");
        const long window = options.window > 0 ? options.window : a->window;
        if (window < 2)
            throw std::invalid_argument("make_trainable: a window of at least two tokens");
#if !defined(ALBIREO_TRAINING_WITHOUT_CYGNUS_M)
        if (a->id == "cygnus-m")
            return forms::make_cygnus_m(documents, examples, window, options);
#endif
        if (a->id == "cygnus-s")
            return forms::make_cygnus_s(documents, examples, window, options);
        return forms::make_cygnus_test(documents, examples, window, options);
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
