// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

// The small form of the tests: the composition of Cygnus (dlib/dnn/decoder_models.h) at the width of 32, three gated
// delta networks for one gated attention, 1 of 2 experts per token beside a shared expert, and a table of the n-grams
// of a few hundred rows.
#include "model_impl.h"

namespace albireo
{
namespace training
{
namespace forms
{
    using test_delta = dlib::hybrid_transformer::delta_mixer<32, 1, 16, 2, 16>;
    using config_cygnus_test = dlib::hybrid_decoder_config<256, 4, 32,
        dlib::hybrid_decoder::mixer_cycle<test_delta, test_delta, test_delta,
            dlib::hybrid_transformer::attention_mixer<32, 4, 2, 8, 4>>,
        dlib::hybrid_decoder::token_experts_ffn<32, 2, 1, 32, 32>,
        dlib::hybrid_decoder::ngram_memory<3, 1, 8, 2, 1, 127>>;

    std::unique_ptr<trainable> make_cygnus_test(const std::shared_ptr<token_corpus>& corpus, long window,
        const training_options& o)
    {
        return std::unique_ptr<trainable>(new language_model<config_cygnus_test>(corpus, window, o));
    }

    size_t count_cygnus_test()
    {
        return count_of<config_cygnus_test>();
    }

    std::string signature_cygnus_test()
    {
        return signature_of<config_cygnus_test>();
    }

    dlib::parameter_layout layout_cygnus_test()
    {
        return layout_of_form<config_cygnus_test>();
    }
}
}
}
