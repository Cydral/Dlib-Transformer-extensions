// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_TESTS_SMALL_CONTAINER_H_
#define ALBIREO_TRAINING_TESTS_SMALL_CONTAINER_H_

/*
    The container of the tests of the adapters: a small dense decoder, the form adapters train, its
    weights those of a network trained on a text of its own, written as GGUF with a byte-level
    tokenizer over the same identifiers as the windows of the tests, so that the model it holds
    predicts that text before any adapter touches it.
*/

#include <cstdint>
#include <string>
#include <vector>

#include <dlib/dnn.h>
#include <dlib/data_io/gguf_weight_loader.h>

namespace test_support
{
    // The bytes, a start token, two tokens of the template of a turn, and padding to a round count.
    const long container_vocabulary = 264;
    const int container_start_token = 256;
    const int container_turn_end = 258;
    const long container_context = 24;

    using container_decoder = dlib::decoder_transformer_config<container_vocabulary, 2, 2, 1, 32, 4, 1>;
    using container_net = container_decoder::network_type<true>;

    // The text the network of the container learns: a sonnet of Shakespeare (1609), in the public domain.
    const char* const container_text =
        "Shall I compare thee to a summer's day? Thou art more lovely and more temperate: rough winds do shake "
        "the darling buds of May, and summer's lease hath all too short a date.";

    inline dlib::model_spec container_spec()
    {
        dlib::model_spec s;
        s.arch_name = "llama";
        s.model_name = "albireo-training-test";
        s.n_layers = container_decoder::NUM_LAYERS;
        s.n_heads = container_decoder::NUM_HEADS;
        s.n_kv_heads = container_decoder::NUM_KV_HEADS;
        s.d_model = container_decoder::EMBEDDING_DIM;
        s.head_dim = container_decoder::HEAD_DIM;
        s.d_ffn = container_decoder::FFN_HIDDEN;
        s.vocab_size = container_vocabulary;
        s.rms_eps = 1e-5;
        s.rope_freq_base = 10000.0;
        return s;
    }

    // The printable bytes stand for themselves, the others take the code points from 256 on.
    inline void write_container_tokenizer(dlib::gguf_writer& w)
    {
        std::vector<std::string> tokens(256);
        int extra = 0;
        for (int b = 0; b < 256; ++b)
        {
            const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            const int cp = printable ? b : 256 + extra++;
            std::string s;
            if (cp < 0x80)
            {
                s += static_cast<char>(cp);
            }
            else
            {
                s += static_cast<char>(0xC0 | (cp >> 6));
                s += static_cast<char>(0x80 | (cp & 0x3F));
            }
            tokens[static_cast<size_t>(b)] = s;
        }
        std::vector<int32_t> types(256, 1);
        for (const char* t : { "<|endoftext|>", "<|im_start|>", "<|im_end|>" })
        {
            tokens.push_back(t);
            types.push_back(3);
        }
        while (static_cast<long>(tokens.size()) < container_vocabulary)
        {
            tokens.push_back("[PAD" + std::to_string(tokens.size()) + "]");
            types.push_back(5);
        }
        w.set_string("tokenizer.ggml.model", "gpt2");
        w.set_string("tokenizer.ggml.pre", "default");
        w.set_string_array("tokenizer.ggml.tokens", tokens);
        w.set_int32_array("tokenizer.ggml.token_type", types);
        w.set_string_array("tokenizer.ggml.merges", std::vector<std::string>());
        w.set_uint32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(container_start_token));
        w.set_uint32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(container_turn_end));
        w.set_bool("tokenizer.ggml.add_bos_token", false);
    }

    // The tokens of a text, behind a context of start tokens.
    inline std::vector<int> container_tokens(const std::string& text)
    {
        std::vector<int> out(static_cast<size_t>(container_context), container_start_token);
        for (unsigned char c : text)
            out.push_back(static_cast<int>(c));
        return out;
    }

    // A window of the stream and the tokens that follow it, as the training of a network takes them.
    inline void container_window(const std::vector<int>& stream, long start, dlib::matrix<int, 0, 1>& x,
        dlib::matrix<unsigned long, 0, 1>& y)
    {
        x.set_size(container_context);
        y.set_size(container_context);
        for (long t = 0; t < container_context; ++t)
        {
            x(t) = stream[static_cast<size_t>(start + t)];
            y(t) = static_cast<unsigned long>(stream[static_cast<size_t>(start + t + 1)]);
        }
    }

    // Writes at path the container of the network trained steps steps on container_text.
    inline void write_container(const std::string& path, long steps)
    {
        const std::vector<int> stream = container_tokens(container_text);
        container_net net;
        {
            std::vector<dlib::matrix<int, 0, 1>> first(1, dlib::matrix<int, 0, 1>(container_context));
            first[0] = 0;
            dlib::resizable_tensor in;
            net.to_tensor(first.begin(), first.end(), in);
            net.forward(in);
        }
        std::vector<dlib::adamw> solvers(container_net::num_computational_layers, dlib::adamw(0.0f, 0.9f, 0.99f));
        dlib::rand rnd(7);
        const long last = static_cast<long>(stream.size()) - container_context - 1;
        std::vector<dlib::matrix<int, 0, 1>> x(4);
        std::vector<dlib::matrix<unsigned long, 0, 1>> y(4);
        dlib::resizable_tensor in;
        for (long s = 0; s < steps; ++s)
        {
            for (size_t b = 0; b < x.size(); ++b)
                container_window(stream, static_cast<long>(rnd.get_random_64bit_number() % (last + 1)), x[b], y[b]);
            net.to_tensor(x.begin(), x.end(), in);
            net.compute_parameter_gradients(in, y.begin());
            net.update_parameters(dlib::make_sstack(solvers), 0.003);
        }
        dlib::gguf_writer w;
        write_container_tokenizer(w);
        dlib::export_gguf_weights(net, container_spec(), w, dlib::ggml_type::F32);
        w.write(path);
    }
}

#endif // ALBIREO_TRAINING_TESTS_SMALL_CONTAINER_H_
