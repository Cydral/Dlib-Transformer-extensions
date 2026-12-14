// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_MODEL_H_
#define ALBIREO_TRAINING_CORE_MODEL_H_

#include <memory>
#include <string>
#include <vector>

#include "round.h"

/*
    The architectures the component trains, compiled in, since a network under dlib is a static
    type, and a trainable that learns the next token on the causal windows of a corpus with one of
    them. The tokens come from the tokenizer of the session, which the master provides with its
    initial model: no tokenizer learns from the documents of a student. A share of the windows,
    2 % by default, is held out for the evaluations of the rounds.

        cygnus-m     the GQA-MoE of slm_cygnus_foundation_ex: 24 576 tokens, 18 blocks of width 640,
                     10 query heads on 2 key-value heads, 4 experts of which 2 are active, windows of
                     1 024 tokens; foundation and fine-tuning, a CUDA card advised
        cygnus-s     the same vocabulary in a dense form for processors: 6 blocks of width 384,
                     6 query heads on 2 key-value heads, windows of 256 tokens
        cygnus-test  a small form for the tests: 256 tokens, 2 blocks of width 32, 2 experts

    The compilation of Cygnus-M takes more memory than a small build machine holds: a build defines
    ALBIREO_TRAINING_WITHOUT_CYGNUS_M (option ALBIREO_TRAINING_CYGNUS_M of the CMake project) to leave
    it out, and the registry then does not list it.
*/

namespace albireo
{
namespace training
{
    struct architecture
    {
        std::string id;
        long vocabulary = 0;
        long window = 0;            // tokens per window
        bool card_advised = false;
    };

    const std::vector<architecture>& architectures();

    // The architecture of that identifier, nullptr when the component does not hold it.
    const architecture* find_architecture(const std::string& id);

    struct training_options
    {
        long batch = 8;                     // windows per step
        double learning_rate = 3e-4;
        double weight_decay = 0.01;
        long window = 0;                    // 0 for the window of the architecture
        double held_out = 0.02;             // share of the windows kept for the evaluations
        size_t max_evaluation_windows = 256;
        unsigned long seed = 1;
    };

    /*
        A supervised example (D30): the prompt, which the loss leaves out, and the answer the model learns,
        its end mark included, as token identifiers of the tokenizer of the session or of a container.
    */
    struct supervised_tokens
    {
        std::vector<int> prompt, response;
    };

    /*!
        ensures
            - Returns a trainable of the architecture on the windows of documents, sequences of
              token identifiers below the vocabulary of the architecture, packed end to end, and of
              examples, packed end to end as well, whose prompts the loss leaves out, so that an answer
              of any length is learned across the windows it spans (D30).
            - Throws std::invalid_argument for an unknown architecture, options out of range, a
              token out of the vocabulary, or a corpus too short to give one window to train on
              and one to evaluate.
    !*/
    std::unique_ptr<trainable> make_trainable(const std::string& architecture_id,
        const std::vector<std::vector<int>>& documents, const training_options& options,
        const std::vector<supervised_tokens>& examples = std::vector<supervised_tokens>());

    // The number of parameters of the architecture, as count_parameters() gives it.
    size_t parameter_count(const std::string& architecture_id);
}
}

#endif // ALBIREO_TRAINING_CORE_MODEL_H_
