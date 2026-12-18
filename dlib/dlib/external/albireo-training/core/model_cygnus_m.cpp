// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

// Cygnus-M, as the core of the library defines it (dlib/dnn/decoder_models.h).
#include "model_impl.h"

namespace albireo
{
namespace training
{
namespace forms
{
    using config_cygnus_m = dlib::cygnus_m;

    std::unique_ptr<trainable> make_cygnus_m(const std::shared_ptr<token_corpus>& corpus, long window,
        const training_options& o)
    {
        return std::unique_ptr<trainable>(new language_model<config_cygnus_m>(corpus, window, o));
    }

    size_t count_cygnus_m()
    {
        return count_of<config_cygnus_m>();
    }

    std::string signature_cygnus_m()
    {
        return signature_of<config_cygnus_m>();
    }

    dlib::parameter_layout layout_cygnus_m()
    {
        return layout_of_form<config_cygnus_m>();
    }
}
}
}
