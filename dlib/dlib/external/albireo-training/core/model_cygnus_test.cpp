// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

// The small form of the tests.
#include "model_impl.h"

namespace albireo
{
namespace training
{
namespace forms
{
    using config_cygnus_test = dlib::gqa_moe_transformer_config<256, 2, 4, 2, 32, 2, 1>;

    std::unique_ptr<trainable> make_cygnus_test(const std::vector<std::vector<int>>& documents,
        const std::vector<supervised_tokens>& examples, long window, const training_options& o)
    {
        return std::unique_ptr<trainable>(new language_model<config_cygnus_test>(documents, examples, window, o));
    }

    size_t count_cygnus_test()
    {
        return count_of<config_cygnus_test>();
    }
}
}
}
