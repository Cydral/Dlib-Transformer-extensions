// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

// The dense form for processors.
#include "model_impl.h"

namespace albireo
{
namespace training
{
namespace forms
{
    using config_cygnus_s = dlib::gqa_transformer_config<24576, 6, 6, 2, 384, dlib::attention_impl::chained, false>;

    std::unique_ptr<trainable> make_cygnus_s(const std::vector<std::vector<int>>& documents,
        const std::vector<supervised_tokens>& examples, long window, const training_options& o)
    {
        return std::unique_ptr<trainable>(new language_model<config_cygnus_s>(documents, examples, window, o));
    }

    size_t count_cygnus_s()
    {
        return count_of<config_cygnus_s>();
    }
}
}
}
