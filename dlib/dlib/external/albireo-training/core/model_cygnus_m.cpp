// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

// The GQA-MoE of slm_cygnus_foundation_ex.
#include "model_impl.h"

namespace albireo
{
namespace training
{
namespace forms
{
    using config_cygnus_m = dlib::gqa_moe_transformer_config<24576, 18, 10, 2, 640, 4, 2>;

    std::unique_ptr<trainable> make_cygnus_m(const std::vector<std::vector<int>>& documents,
        const std::vector<supervised_tokens>& examples, long window, const training_options& o)
    {
        return std::unique_ptr<trainable>(new language_model<config_cygnus_m>(documents, examples, window, o));
    }

    size_t count_cygnus_m()
    {
        return count_of<config_cygnus_m>();
    }
}
}
}
