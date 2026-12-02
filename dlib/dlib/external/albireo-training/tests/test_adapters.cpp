// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the fine-tuning of a model by low-rank adapters:
        test_adapters <folder>
    A container of a small dense decoder, trained on a first text, is written in the folder given.
    Its adapters then learn a second text: the loss of the held-out windows goes down, the container
    with the adapters merged into its weights gives that same loss on its own, and the adapters of a
    session whose two students each hold one half of the second text bring the loss of the whole of
    it below what the container alone reaches. The container names itself by the digest of its bytes,
    which a copy of one byte changed no longer matches, and a file that holds no container, a rank
    out of its bounds, parameters of another geometry and a corpus too short to evaluate are each
    refused.
*/

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <dlib/dnn.h>
#include <dlib/data_io/gguf_weight_loader.h>

#include "../core/adapters.h"
#include "../core/keys.h"
#include "../core/round.h"

using namespace dlib;
using namespace albireo;
using namespace albireo::training;

namespace
{
    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::printf("%-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
        if (!ok)
            ++failures;
    }

    // The bytes, a start token, two tokens of the template of a turn, and padding to a round count.
    const long vocabulary = 264;
    const int start_token = 256;
    const int turn_end = 258;

    // A decoder small enough for a test, dense, which is the form adapters train.
    using decoder = decoder_transformer_config<vocabulary, 2, 2, 1, 32, 4, 1>;
    using decoder_net = decoder::network_type<true>;
    const long context = 24;

    const char* const base_text =
        "Shall I compare thee to a summer's day? Thou art more lovely and more temperate: rough winds do shake "
        "the darling buds of May, and summer's lease hath all too short a date.";
    /* The second text the adapters learn, long enough for the windows kept out of the training to
       stand for it: sonnets of Shakespeare (1609), in the public domain. */
    const char* const adapted_text =
        "Let me not to the marriage of true minds admit impediments. Love is not love which alters when it "
        "alteration finds, or bends with the remover to remove. O no, it is an ever fixed mark that looks on "
        "tempests and is never shaken; it is the star to every wandering bark, whose worth is unknown although "
        "his height be taken. Love is not Time's fool, though rosy lips and cheeks within his bending sickle's "
        "compass come; love alters not with his brief hours and weeks, but bears it out even to the edge of "
        "doom. If this be error and upon me proved, I never writ, nor no man ever loved. When, in disgrace with "
        "fortune and men's eyes, I all alone beweep my outcast state, and trouble deaf heaven with my bootless "
        "cries, and look upon myself and curse my fate, wishing me like to one more rich in hope, featured like "
        "him, like him with friends possessed, desiring this man's art and that man's scope, with what I most "
        "enjoy contented least; yet in these thoughts myself almost despising, haply I think on thee, and then "
        "my state, like to the lark at break of day arising from sullen earth, sings hymns at heaven's gate; "
        "for thy sweet love remembered such wealth brings that then I scorn to change my state with kings. "
        "Not marble, nor the gilded monuments of princes, shall outlive this powerful rhyme; but you shall "
        "shine more bright in these contents than unswept stone besmeared with sluttish time. When wasteful "
        "war shall statues overturn, and broils root out the work of masonry, nor Mars his sword nor war's "
        "quick fire shall burn the living record of your memory.";

    model_spec decoder_spec()
    {
        model_spec s;
        s.arch_name = "llama";
        s.model_name = "albireo-training-test";
        s.n_layers = decoder::NUM_LAYERS;
        s.n_heads = decoder::NUM_HEADS;
        s.n_kv_heads = decoder::NUM_KV_HEADS;
        s.d_model = decoder::EMBEDDING_DIM;
        s.head_dim = decoder::HEAD_DIM;
        s.d_ffn = decoder::FFN_HIDDEN;
        s.vocab_size = vocabulary;
        s.rms_eps = 1e-5;
        s.rope_freq_base = 10000.0;
        return s;
    }

    /* The metadata of a byte-level tokenizer over the same identifiers as the windows of the tests:
       the printable bytes stand for themselves, the others take the code points from 256 on. */
    void write_tokenizer(gguf_writer& w)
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
        while (static_cast<long>(tokens.size()) < vocabulary)
        {
            tokens.push_back("[PAD" + std::to_string(tokens.size()) + "]");
            types.push_back(5);
        }
        w.set_string("tokenizer.ggml.model", "gpt2");
        w.set_string("tokenizer.ggml.pre", "default");
        w.set_string_array("tokenizer.ggml.tokens", tokens);
        w.set_int32_array("tokenizer.ggml.token_type", types);
        w.set_string_array("tokenizer.ggml.merges", std::vector<std::string>());
        w.set_uint32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(start_token));
        w.set_uint32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(turn_end));
        w.set_bool("tokenizer.ggml.add_bos_token", false);
    }

    std::vector<int> byte_tokens(const std::string& text)
    {
        std::vector<int> out(static_cast<size_t>(context), start_token);
        for (unsigned char c : text)
            out.push_back(static_cast<int>(c));
        return out;
    }

    // A window of the stream and the tokens that follow it, as the training of a network takes them.
    void make_window(const std::vector<int>& stream, long start, matrix<int, 0, 1>& x,
        matrix<unsigned long, 0, 1>& y)
    {
        x.set_size(context);
        y.set_size(context);
        for (long t = 0; t < context; ++t)
        {
            x(t) = stream[static_cast<size_t>(start + t)];
            y(t) = static_cast<unsigned long>(stream[static_cast<size_t>(start + t + 1)]);
        }
    }

    /* A container of the small decoder, its weights those of a network trained on base_text, so that
       the model it holds predicts a text of its own before any adapter touches it. */
    void write_container(const std::string& path, long steps)
    {
        const std::vector<int> stream = byte_tokens(base_text);
        decoder_net net;
        {
            std::vector<matrix<int, 0, 1>> first(1, matrix<int, 0, 1>(context));
            first[0] = 0;
            resizable_tensor in;
            net.to_tensor(first.begin(), first.end(), in);
            net.forward(in);
        }
        std::vector<adamw> solvers(decoder_net::num_computational_layers, adamw(0.0f, 0.9f, 0.99f));
        dlib::rand rnd(7);
        const long last = static_cast<long>(stream.size()) - context - 1;
        std::vector<matrix<int, 0, 1>> x(4);
        std::vector<matrix<unsigned long, 0, 1>> y(4);
        resizable_tensor in;
        for (long s = 0; s < steps; ++s)
        {
            for (size_t b = 0; b < x.size(); ++b)
                make_window(stream, static_cast<long>(rnd.get_random_64bit_number() % (last + 1)), x[b], y[b]);
            net.to_tensor(x.begin(), x.end(), in);
            net.compute_parameter_gradients(in, y.begin());
            net.update_parameters(make_sstack(solvers), 0.003);
        }
        gguf_writer w;
        write_tokenizer(w);
        export_gguf_weights(net, decoder_spec(), w, ggml_type::F32);
        w.write(path);
    }

    adapter_settings test_settings()
    {
        adapter_settings s;
        s.method = "lora";
        s.rank = 8;
        s.feed_forward = true;
        return s;
    }

    training_options test_options()
    {
        training_options o;
        o.batch = 4;
        o.learning_rate = 0.001;
        o.weight_decay = 0;
        o.window = context;
        o.held_out = 0.25;
        o.seed = 3;
        return o;
    }

    std::vector<std::vector<int>> corpus_of(const std::string& text)
    {
        std::vector<std::vector<int>> documents;
        documents.push_back(byte_tokens(text));
        return documents;
    }

    void names_the_container(const std::string& folder)
    {
        const std::string path = folder + "/base.gguf";
        const base_model named = read_base_model(path);
        check(named.name == "albireo-training-test" && named.vocabulary == vocabulary && named.bytes > 0 &&
            named.digest.size() == 64, "the container names itself by its name, its vocabulary and its digest");
        check(base_model_matches(path, named), "the container matches what names it");

        // A copy of one byte changed: the same size, another digest.
        const std::string other = folder + "/changed.gguf";
        {
            std::ifstream from(path.c_str(), std::ios::binary);
            std::string bytes((std::istreambuf_iterator<char>(from)), std::istreambuf_iterator<char>());
            bytes[bytes.size() / 2] = static_cast<char>(bytes[bytes.size() / 2] ^ 0x01);
            std::ofstream to(other.c_str(), std::ios::binary);
            to.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
        check(!base_model_matches(other, named), "a copy of one byte changed does not match");

        base_model unnamed = named;
        unnamed.digest.clear();
        check(!base_model_matches(path, unnamed), "a container named by no digest matches nothing");
        std::remove(other.c_str());
    }

    void tokens_of_the_container(const std::string& folder)
    {
        const std::string path = folder + "/base.gguf";
        const base_tokenizer tokenizer(path);
        const std::vector<int> tokens = tokenizer.tokens_of("Love is not love");
        bool inside = !tokens.empty();
        for (int t : tokens)
            inside = inside && t >= 0 && t < vocabulary;
        check(inside, "the tokenizer of the container splits a text into its own vocabulary");
        check(tokens == tokenizer.tokens_of("Love is not love") && tokenizer.vocabulary() == vocabulary,
            "it splits the same text the same way, over the vocabulary of the model");
    }

    void adapters_learn(const std::string& folder)
    {
        const std::string path = folder + "/base.gguf";
        const adapter_settings settings = test_settings();
        const training_options options = test_options();
        parameter_layout layout;
        std::vector<float> initial;
        initial_adapters(path, settings, options.seed, layout, initial);
        check(!initial.empty() && layout.num_blocks() > 0 && layout.size() == initial.size(),
            "the adapters of the container start from a state of the layout they publish (" +
            std::to_string(initial.size()) + " parameters in " + std::to_string(layout.num_blocks()) + " blocks)");

        std::unique_ptr<trainable> t = make_adapter_trainable(path, settings, corpus_of(adapted_text), options);
        check(t->layout() == layout, "a student of the session holds the adapters of the same layout");
        t->set_parameters(initial);
        const double before = t->evaluation_loss();
        double last = 0;
        for (long s = 0; s < 150; ++s)
            last = t->train_step(nullptr);
        const double after = t->evaluation_loss();
        check(std::isfinite(last) && std::isfinite(after) && after < before * 0.8,
            "the adapters bring the loss of the text down (" + std::to_string(before) + " to " +
            std::to_string(after) + ")");

        // The container with the adapters merged: the same loss, the model holding them in its weights.
        std::vector<float> trained;
        t->get_parameters(trained);
        const std::string merged = folder + "/merged.gguf";
        write_merged_model(path, settings, trained, merged);
        const base_model named = read_base_model(merged);
        check(named.vocabulary == vocabulary && named.digest != read_base_model(path).digest,
            "the merged container is a container of the same model and another file");
        std::unique_ptr<trainable> after_merge =
            make_adapter_trainable(merged, settings, corpus_of(adapted_text), options);
        std::vector<float> fresh;
        parameter_layout merged_layout;
        initial_adapters(merged, settings, options.seed, merged_layout, fresh);
        after_merge->set_parameters(fresh);
        const double merged_loss = after_merge->evaluation_loss();
        check(std::fabs(merged_loss - after) < 1e-3, "the merged container gives that loss on its own (" +
            std::to_string(merged_loss) + " against " + std::to_string(after) + ")");
        std::remove(merged.c_str());
    }

    /* A session of two students over the same container, each on one half of the text: the adapters
       the master consolidates bring the loss of the whole of the text below what the container alone
       reaches, and the state of each student ends on that of its master. */
    void federated_adapters(const std::string& folder)
    {
        const std::string path = folder + "/base.gguf";
        const adapter_settings settings = test_settings();
        const training_options options = test_options();
        memory_relay relay;
        const std::string session = new_identifier();
        session_settings rules;
        rules.uplink.bits = 8;
        rules.uplink.keep_fraction = 1;
        rules.downlink.bits = 8;
        rules.downlink.keep_fraction = 1;
        rules.inner_steps = 25;
        rules.rounds = 6;
        rules.min_students = 2;
        rules.round_seconds = 600;
        parameter_layout layout;
        std::vector<float> initial;
        initial_adapters(path, settings, options.seed, layout, initial);
        master_engine master(relay, session, layout, initial, rules);
        subscription_rules admit_at_once;
        admit_at_once.automatic = true;
        master.set_subscription_rules(admit_at_once);

        const std::string whole = adapted_text;
        const std::string halves[2] = { whole.substr(0, whole.size() / 2), whole.substr(whole.size() / 2) };
        student_privacy privacy;
        privacy.local_data = false;
        subscription_offer offer;
        offer.memory_mb = 4096;
        offer.tokens_per_second = 100;
        std::vector<std::unique_ptr<trainable>> models;
        std::vector<std::unique_ptr<student_engine>> students;
        for (int k = 0; k < 2; ++k)
        {
            training_options theirs = options;
            theirs.seed = static_cast<unsigned long>(5 + k);
            models.emplace_back(make_adapter_trainable(path, settings, corpus_of(halves[k]), theirs));
            students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(),
                *models.back(), layout, rules, privacy, static_cast<unsigned long>(31 + k)));
            students.back()->subscribe(offer);
        }
        long long now = 1000;
        for (int iteration = 0; iteration < 100000 && !master.finished(); ++iteration)
        {
            bool moved = master.step(now);
            for (auto& one : students)
                moved = one->step(now) || moved;
            if (!moved)
                now += 60;
        }
        std::unique_ptr<trainable> judge = make_adapter_trainable(path, settings, corpus_of(whole), options);
        judge->set_parameters(initial);
        const double before = judge->evaluation_loss();
        judge->set_parameters(master.state());
        const double after = judge->evaluation_loss();
        std::vector<float> theirs;
        models[0]->get_parameters(theirs);
        check(master.finished() && std::isfinite(after) && after < before * 0.9,
            "the adapters of a session on two shares bring the loss of the whole of the text down (" +
            std::to_string(before) + " to " + std::to_string(after) + ")");
        check(theirs == master.state(), "a student ends the session on the adapters of its master");
    }

    void refusals(const std::string& folder)
    {
        const std::string path = folder + "/base.gguf";
        const training_options options = test_options();
        const std::string junk = folder + "/junk.gguf";
        {
            std::ofstream out(junk.c_str(), std::ios::binary);
            out << "not a container at all";
        }
        bool refused = false;
        try { read_base_model(junk); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "a file that holds no container is refused");
        std::remove(junk.c_str());

        adapter_settings out_of_bounds = test_settings();
        out_of_bounds.rank = 0;
        refused = false;
        try { make_adapter_trainable(path, out_of_bounds, corpus_of(adapted_text), options); }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "a rank out of its bounds is refused");

        adapter_settings unknown = test_settings();
        unknown.method = "prefix";
        refused = false;
        try { make_adapter_trainable(path, unknown, corpus_of(adapted_text), options); }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "a method the component does not hold is refused");

        refused = false;
        try
        {
            std::vector<std::vector<int>> one;
            one.push_back(std::vector<int>(static_cast<size_t>(context) + 2, start_token));
            make_adapter_trainable(path, test_settings(), one, options);
        }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "a corpus too short for one window to train on and one to evaluate is refused");

        refused = false;
        try { write_merged_model(path, test_settings(), std::vector<float>(3, 0.0f), folder + "/no.gguf"); }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "parameters of another geometry are refused");

        refused = false;
        try
        {
            std::vector<std::vector<int>> wide;
            wide.push_back(std::vector<int>(static_cast<size_t>(context) * 4, vocabulary + 1));
            make_adapter_trainable(path, test_settings(), wide, options);
        }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "a token out of the vocabulary of the model is refused");
    }
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::printf("usage: test_adapters <folder>\n");
        return 2;
    }
    const std::string folder = argv[1];
    try
    {
        write_container(folder + "/base.gguf", 400);
        names_the_container(folder);
        tokens_of_the_container(folder);
        adapters_learn(folder);
        federated_adapters(folder);
        refusals(folder);
        std::remove((folder + "/base.gguf").c_str());
    }
    catch (const std::exception& e)
    {
        std::printf("FAIL unexpected failure: %s\n", e.what());
        ++failures;
    }
    std::printf(failures ? "FAILED: %d failure(s)\n" : "PASSED: %d failure(s)\n", failures);
    return failures ? 1 : 0;
}
