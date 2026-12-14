// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    @file slm_hybrid_ex.cpp
    @brief A character-level hybrid decoder built from the layers of the qwen4 family

    This program trains and runs a small language model whose decoder follows the structure
    of the hybrid decoders of the qwen3-next and qwen4 families, with the layers dlib offers
    for them:

        - gated_deltanet: a linear attention whose state forgets through a gate and writes
          through the delta rule, behind a short causal convolution;
        - gated_gqa_attention: the attention of these families, with the gate of its output,
          the normalization of its queries and keys, and a rotary embedding on part of each
          head;
        - hyper_expand, hyper_block and hyper_merge: the residual stream replaced by several
          streams, each block reading their mix and adding its output to each of them;
        - ngram_embeddings: the per-layer embeddings of Qwen 4, the n-grams of the tokens hashed
          into a table and added to the streams before the second layer;
        - sigmoid_gate: the gate of the shared expert of Qwen 4, which weighs the feed-forward
          block of each layer by the sigmoid of a linear form of its input.

    Three layers of gated delta networks come before one layer of attention, as in Qwen 4,
    each followed by a feed-forward block, every block behind the hyper-connections.  The
    feed-forward block is the shared expert alone: the routed experts of Qwen 4, which choose
    their experts token by token, are left out.

        ./slm_hybrid_ex --train [--max-samples N] [--epochs N]
        ./slm_hybrid_ex --generate [--generation-length N]

    The training reads the extract of Shakespeare of slm_data.h; the generation continues the
    prompt of the same file, one character at a time.  In the prefill and incremental modes of
    network_context, the gated delta networks keep their state between calls and the attention
    its keys and values: the generation then feeds the prompt once and each new character
    alone.
*/

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <dlib/cmd_line_parser.h>
#include <dlib/data_io.h>
#include <dlib/dnn.h>
#include <dlib/misc_api.h>

#include "slm_data.h"

using namespace std;
using namespace dlib;

namespace
{
    const int max_token_id = 255;
    const int pad_token = 256;
    const long vocab_size = max_token_id + 2;
    const long embedding = 64;
    const long streams = 2;
    const long rank = 16;
    const long window = 48;

    // The mixers: a gated delta network of 2 key heads and 4 value heads of 16 values, and the gated
    // attention of 4 heads of 16 values over 2 key-value heads, the first 8 values of each head turned.
    template <typename SUBNET> using delta_mixer = gated_deltanet<embedding, 2, 16, 4, 16, SUBNET>;
    template <typename SUBNET> using attention_mixer = gated_gqa_attention<embedding, 4, 2, 16, 8, SUBNET>;

    // The feed-forward block: a gated linear unit, silu(x*W1) times x*W2, then W3, weighed by the
    // sigmoid of x*w as the shared expert of Qwen 4 is.
    template <typename SUBNET> using gate_branch = silu<linear_no_bias<2 * embedding, SUBNET>>;
    template <typename SUBNET> using feed_forward = sigmoid_gate<tag3, linear_no_bias<embedding,
        mult_prev1<gate_branch<skip2<tag1<linear_no_bias<2 * embedding, tag2<tag3<SUBNET>>>>>>>>>;

    // The per-layer embeddings: the n-grams of 2 and 3 characters in 2 heads each of 16 values, which
    // the tokens of the input give, then a convolution of 4 taps 3 steps apart.
    template <typename SUBNET> using tokens = add_tag_layer<10, SUBNET>;
    template <typename SUBNET> using ngram_layer = ngram_embeddings<streams, 3, 2, embedding / 4, 4, tokens, SUBNET>;

    // A layer of the decoder: its mixer, then its feed-forward block, each behind the hyper-connections.
    template <template <typename> class MIXER, typename SUBNET>
    using hybrid_layer = hyper_block<streams, rank, feed_forward, hyper_block<streams, rank, MIXER, SUBNET>>;

    using net_type = loss_cross_entropy_per_token<linear<vocab_size, rms_norm<hyper_merge<streams, rank,
        hybrid_layer<attention_mixer, hybrid_layer<delta_mixer, hybrid_layer<delta_mixer, ngram_layer<
        hybrid_layer<delta_mixer, hyper_expand<streams, embeddings<vocab_size, embedding,
        tokens<input<matrix<int, 0, 1>>>>>>>>>>>>>>;

    std::vector<int> tokenize(const std::string& text)
    {
        std::vector<int> tokens;
        tokens.reserve(text.size());
        for (const unsigned char c : text) tokens.push_back(std::min<int>(c, max_token_id));
        return tokens;
    }

    char to_char(unsigned long token)
    {
        return static_cast<char>(std::min<unsigned long>(token, max_token_id));
    }
}

int main(int argc, char** argv)
{
    try
    {
        command_line_parser parser;
        parser.add_option("train", "Train the hybrid model on the extract of Shakespeare");
        parser.add_option("generate", "Continue the prompt with the trained model");
        parser.add_option("max-samples", "The training windows, at most (default: 20000)", 1);
        parser.add_option("epochs", "The passes over the windows, at most (default: 40)", 1);
        parser.add_option("generation-length", "The characters to generate (default: 400)", 1);
        parser.parse(argc, argv);
        if (!parser.option("train") && !parser.option("generate"))
        {
            parser.print_options();
            return 0;
        }
        const std::string model_file = "dlib_hybrid_chars_model.dat";

        if (parser.option("train"))
        {
            // Each window predicts, at each position, the character that follows it.
            std::vector<matrix<int, 0, 1>> samples;
            std::vector<matrix<unsigned long, 0, 1>> labels;
            build_single_token_prediction_dataset(
                std::vector<std::vector<int>>{ tokenize(get_dataset_as_text(dataset_id::SHAKESPEARE_EXTRACT)) },
                window, pad_token, false, samples, labels);
            const size_t max_samples = get_option(parser, "max-samples", 20000);
            if (samples.size() > max_samples)
            {
                samples.resize(max_samples);
                labels.resize(max_samples);
            }
            std::vector<size_t> order(samples.size());
            std::iota(order.begin(), order.end(), 0);
            std::shuffle(order.begin(), order.end(), std::default_random_engine{});
            std::vector<matrix<int, 0, 1>> shuffled_samples;
            std::vector<matrix<unsigned long, 0, 1>> shuffled_labels;
            for (size_t i : order)
            {
                shuffled_samples.push_back(samples[i]);
                shuffled_labels.push_back(labels[i]);
            }
            cout << "Training windows: " << shuffled_samples.size() << "\n";

            net_type net;
            if (file_exists(model_file)) deserialize(model_file) >> net;
            dnn_trainer<net_type, adam> trainer(net, adam(0.004, 0.9, 0.999));
            trainer.set_learning_rate(1e-3);
            trainer.set_min_learning_rate(1e-6);
            trainer.set_mini_batch_size(32);
            trainer.set_iterations_without_progress_threshold(3000);
            trainer.set_max_num_epochs(get_option(parser, "epochs", 40));
            trainer.be_verbose();
            trainer.train(shuffled_samples, shuffled_labels);

            net.clean();
            const auto predicted = net(shuffled_samples);
            size_t correct = 0;
            for (size_t i = 0; i < predicted.size(); ++i)
                correct += predicted[i] == shuffled_labels[i](shuffled_labels[i].size() - 1);
            cout << "Accuracy of the last character of the training windows: "
                << static_cast<double>(correct) / predicted.size() << "\n";
            serialize(model_file) << net;
            cout << net << "\n";
            cout << "Model saved to " << model_file << "\n";
        }

        if (parser.option("generate"))
        {
            net_type net;
            if (!file_exists(model_file))
            {
                cerr << "No model: run --train first.\n";
                return 1;
            }
            deserialize(model_file) >> net;
            const std::string prompt = get_dataset_as_text(dataset_id::SHAKESPEARE_PROMPT);
            std::vector<int> tokens = tokenize(prompt);
            if (tokens.size() > static_cast<size_t>(window))
                tokens.erase(tokens.begin(), tokens.end() - window);
            cout << prompt;

            /*
                The prompt goes through the network once in the prefill mode: the gated delta networks
                keep their states and the attention its keys and values.  Each new character then goes
                alone in the incremental mode.  The cache of the attention holds the whole generation.
            */
            const long length = get_option(parser, "generation-length", 400);
            network_context::set_kv_cache_capacity(static_cast<long>(tokens.size()) + length + 1);
            network_context::request_kv_cache_clear();
            network_context::set_inference_mode(network_context::inference_mode::prefill);
            matrix<int, 0, 1> input = mat(tokens);
            unsigned long next = net(input);
            network_context::clear_kv_cache_request();
            network_context::set_inference_mode(network_context::inference_mode::incremental);
            for (long i = 0; i < length; ++i)
            {
                cout << to_char(next) << flush;
                matrix<int, 0, 1> one(1);
                one(0) = static_cast<int>(next);
                next = net(one);
            }
            network_context::set_inference_mode(network_context::inference_mode::training);
            cout << "\n";
        }
        return 0;
    }
    catch (std::exception& e)
    {
        cerr << "Exception thrown: " << e.what() << endl;
        return 1;
    }
}
