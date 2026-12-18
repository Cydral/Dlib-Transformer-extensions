// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_MODEL_H_
#define ALBIREO_TRAINING_CORE_MODEL_H_

#include <memory>
#include <string>
#include <vector>

#include "round.h"
#include "token_corpus.h"

/*
    The architectures the component trains, compiled in, since a network under dlib is a static
    type, and a trainable that learns the next token on the causal windows of a corpus with one of
    them. The tokens come from the tokenizer of the session, which the master provides with its
    initial model: no tokenizer learns from the documents of a student. A share of the windows,
    2 % by default, is held out for the evaluations of the rounds.

        cygnus-m     dlib::cygnus_m, defined in the core of the library: 24 576 tokens, 16 layers of
                     width 640, three gated delta networks for one gated attention, 8 experts chosen
                     2 at a time per token beside a shared expert, a memory of the n-grams above the
                     first layer; windows of 1 024 tokens, foundation and fine-tuning, a CUDA card
                     advised
        cygnus-s     dlib::cygnus_s, the same composition dense for processors: 8 layers of width 384,
                     squared ReLU feed-forward sublayers, windows of 256 tokens
        cygnus-test  a small form of that composition for the tests: 256 tokens, 4 layers of width 32,
                     1 of 2 experts per token beside a shared expert

    The networks take their settings from configure() of their definition, as model_impl.h pins them:
    no token cuts the n-grams (end of text -1, a form not knowing the tokenizer of its session), and
    the balance of the experts goes through their loss alone, whose routers learn it in the parameters
    that the rounds exchange. A network evaluates on its own parameters, with no second network for
    inference. The compilation of Cygnus-M takes more memory than a small build machine holds: a build
    defines ALBIREO_TRAINING_WITHOUT_CYGNUS_M (option ALBIREO_TRAINING_CYGNUS_M of the CMake project)
    to leave it out, and the registry then does not list it.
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

    /*!
        ensures
            - The same trainable on the streams of corpus (0.15.0), which it reads as it builds each batch and
              shares with its caller: a text added to corpus afterwards reaches its training through
              corpus_grew(), and its windows are those make_trainable() above cuts from the same documents and
              examples, split by the same draws.
    !*/
    std::unique_ptr<trainable> make_trainable(const std::string& architecture_id,
        const std::shared_ptr<token_corpus>& corpus, const training_options& options);

    // The number of parameters of the architecture, as count_parameters() gives it.
    size_t parameter_count(const std::string& architecture_id);

    /*!
        ensures
            - Returns the shapes of the parameters of the architecture, from its network after a pass on a few
              tokens, without the dataset and the copy of the parameters that make_trainable() takes (about
              1.1 GB for Cygnus-M at its peak).
            - Throws std::invalid_argument for an unknown architecture.
    !*/
    dlib::parameter_layout architecture_layout(const std::string& architecture_id);

    /*!
        ensures
            - Returns the fingerprint of the architecture whose parameters have that layout: the SHA-256, in
              hexadecimal, of the shapes of its parameters and of what computes with them: its network as
              configure() sets it here, before its first pass, in the archive of dlib, which holds the settings
              its layers write and no parameter yet, and the description of its definition, which names what the
              type alone carries. A master publishes it in the description of its session; a
              student that computes another one for that architecture does not take the session, since the two
              releases build it otherwise. test_model pins the fingerprints of the architectures, so that a
              change of the library that changes them is a deliberate one.
            - Throws std::invalid_argument for an unknown architecture.
    !*/
    std::string architecture_fingerprint(const std::string& architecture_id, const dlib::parameter_layout& layout);

    /*!
        ensures
            - Returns why a computer that computes the fingerprint computed for the architecture does not take a
              session whose description publishes the fingerprint published, or an empty string when the two
              agree.
    !*/
    std::string architecture_refusal(const std::string& architecture_id, const std::string& published,
        const std::string& computed);
}
}

#endif // ALBIREO_TRAINING_CORE_MODEL_H_
