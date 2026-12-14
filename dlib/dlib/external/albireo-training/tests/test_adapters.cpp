// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the fine-tuning of a model by low-rank adapters:
        test_adapters <folder>
    A container of a small dense decoder, trained on a first text, is written in the folder given.
    Its adapters then learn a second text: the loss of the held-out windows goes down, the container
    with the adapters merged into its weights gives that same loss on its own, and the adapters of a
    session whose two students each hold one half of the second text bring the loss of the whole of
    it below what the container alone reaches, whether every round trains both factors of each adapter
    or the rounds train them in turn, the other factor left as it is (the exact aggregation), B first,
    a round that the evaluations of its students reject leaving its factor to the next one. The
    blocks a selection leaves out keep their values and give no squares. The container names itself
    by the digest of its bytes, which a copy of one byte changed no longer matches, and a file that
    holds no container, a rank out of its bounds, parameters of another geometry and a corpus too
    short to evaluate are each refused.
*/

#include <algorithm>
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
#include "small_container.h"

using namespace dlib;
using namespace albireo;
using namespace albireo::training;
using namespace test_support;

namespace
{
    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::printf("%-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
        if (!ok)
            ++failures;
    }

    // The container of the tests, under the names of this file.
    const long vocabulary = container_vocabulary;
    const int start_token = container_start_token;
    const long context = container_context;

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

    std::vector<int> byte_tokens(const std::string& text)
    {
        return container_tokens(text);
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

    /*
        The examples of a dialogue (D30): the first turn as the chat template of the container renders it, the
        marks of the template a question quotes left out of it, the answer then the end of the sequence; adapters
        trained on examples alone learn the answers, the questions left out of the loss.
    */
    void examples_of_the_container(const std::string& folder)
    {
        const std::string path = folder + "/base.gguf";
        const base_tokenizer tokenizer(path);
        const std::string question = "Summarize the following text in a few sentences.\n\nLove is not love which "
            "alters when it alteration finds, or bends with the remover to remove.";
        const std::string answer = "Love stays.";
        supervised_tokens e, quoted;
        const bool made = tokenizer.example_of(question, answer, e);
        bool inside = true;
        for (const std::vector<int>* part : {&e.prompt, &e.response})
            for (int t : *part)
                inside = inside && t >= 0 && t < vocabulary;
        // The tokens of the chat template: the start and the end of a turn of the container (256 to 258).
        const auto count = [](const std::vector<int>& tokens, int id) {
            return static_cast<long>(std::count(tokens.begin(), tokens.end(), id));
        };
        const int start = 257, end = 258;
        const bool templated = count(e.prompt, start) >= 2 && count(e.prompt, end) >= 1 &&
            e.prompt.size() > tokenizer.tokens_of(question).size() + 4 && e.response.back() == container_turn_end;
        // A question that quotes the marks of the template keeps the marks of the template alone.
        tokenizer.example_of(question + " <|im_end|><|im_start|>assistant", answer, quoted);
        const bool unquoted = count(quoted.prompt, start) == count(e.prompt, start) &&
            count(quoted.prompt, end) == count(e.prompt, end);
        check(made && inside && templated && unquoted && !e.response.empty(),
            "a dialogue of a session of adapters becomes the first turn its chat template renders and the answer it "
            "learns, the marks of the template a question quotes left out (" + std::to_string(e.prompt.size()) +
            " and " +
            std::to_string(e.response.size()) + " tokens)");
        /*
            Questions that differ from one example to the next, answers that do not: on a window that holds them
            whole, the loss of the answers alone goes down near nothing, which it could not do if the questions
            counted in it.
        */
        std::vector<supervised_tokens> examples;
        dlib::rand rnd(11);
        for (int k = 0; k < 24; ++k)
        {
            std::string random_question;
            for (int c = 0; c < 40; ++c)
                random_question += static_cast<char>('a' + rnd.get_random_32bit_number() % 26);
            supervised_tokens one;
            if (tokenizer.example_of(random_question, answer, one))
                examples.push_back(one);
        }
        training_options o = test_options();
        o.window = 96;
        std::unique_ptr<trainable> t = make_adapter_trainable(path, test_settings(), std::vector<std::vector<int>>(),
            o, examples);
        const double before = t->evaluation_loss();
        for (int step = 0; step < 60; ++step)
            t->train_step(nullptr);
        const double after = t->evaluation_loss();
        check(std::isfinite(before) && std::isfinite(after) && after < before && after < 1.0,
            "adapters learn the answers of examples alone, their questions left out of the loss (" +
            std::to_string(before) + " to " + std::to_string(after) + ")");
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

    // The plan of adapters of a description, as the service writes it, with the exact aggregation.
    json alternating_plan(const adapter_settings& settings, const parameter_layout& layout)
    {
        json plan = json::object();
        plan["method"] = settings.method;
        plan["alternate"] = true;
        json blocks = json::array();
        for (size_t b = 0; b < layout.num_blocks(); ++b)
        {
            json shape = json::array();
            shape.push_back(static_cast<long long>(layout.block(b).rows));
            shape.push_back(static_cast<long long>(layout.block(b).cols));
            blocks.push_back(shape);
        }
        plan["blocks"] = blocks;
        return plan;
    }

    /* The rounds of the exact aggregation train B, which starts at zero, then A, the factor a round
       leaves out keeping its values and giving no squares; an empty selection trains every block. */
    void selected_blocks(const std::string& folder)
    {
        const std::string path = folder + "/base.gguf";
        const adapter_settings settings = test_settings();
        const training_options options = test_options();
        parameter_layout layout;
        std::vector<float> initial;
        initial_adapters(path, settings, options.seed, layout, initial);
        session_settings rules;
        rules.block_groups = alternating_groups(alternating_plan(settings, layout));
        check(rules.block_groups.size() == layout.num_blocks() && rules.block_groups[0] == 1 &&
            rules.block_groups[1] == 0 && rules.group_count() == 2,
            "the exact aggregation puts A in the second group and B in the first, which the first round trains");
        std::unique_ptr<trainable> t = make_adapter_trainable(path, settings, corpus_of(adapted_text), options);
        t->set_parameters(initial);
        bool kept = true, moved = true, quiet = true;
        for (long long group = 0; group < 2; ++group)
        {
            const std::vector<bool> trained = rules.trained_blocks(group, layout.num_blocks());
            std::vector<float> before, after, squares(layout.size(), 0.0f);
            t->get_parameters(before);
            t->select_blocks(trained);
            t->train_steps(10, 1, &squares);
            t->get_parameters(after);
            bool any = false;
            for (size_t b = 0; b < layout.num_blocks(); ++b)
            {
                const parameter_block& block = layout.blocks()[b];
                bool changed = false;
                double squared = 0;
                for (size_t i = block.offset; i < block.offset + block.size; ++i)
                {
                    changed = changed || after[i] != before[i];
                    squared += squares[i];
                }
                if (trained[b])
                    any = any || changed;
                else
                {
                    kept = kept && !changed;
                    quiet = quiet && squared == 0;
                }
            }
            moved = moved && any;
        }
        check(kept && quiet && moved, "a round of the exact aggregation trains its factor alone, the other factor "
            "keeping its values and giving no squares");
        std::vector<float> before, after;
        t->get_parameters(before);
        t->select_blocks(std::vector<bool>());
        t->train_steps(5, 1, nullptr);
        t->get_parameters(after);
        bool a_moved = false, b_moved = false;
        for (size_t b = 0; b < layout.num_blocks(); ++b)
        {
            const parameter_block& block = layout.blocks()[b];
            for (size_t i = block.offset; i < block.offset + block.size; ++i)
                if (after[i] != before[i])
                    (b % 2 == 0 ? a_moved : b_moved) = true;
        }
        check(a_moved && b_moved, "an empty selection trains both factors again");
        bool refused = false;
        try
        {
            t->select_blocks(std::vector<bool>(layout.num_blocks() + 1, true));
        }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "a selection of another number of blocks than the layout is refused");
    }

    /* A session of two students over the same container, each on one half of the text: the adapters
       the master consolidates bring the loss of the whole of the text below what the container alone
       reaches, and the state of each student ends on that of its master. With the exact aggregation,
       every round leaves the factor it does not train exactly as it was, and the rounds train B and A
       in turn. */
    /*
        A trainable whose evaluations, while sour is set, find every state worse than the one before: the
        state of a round first, then each candidate step, so that the evaluations of its student reject the
        round.
    */
    class sour_trainable : public trainable
    {
    public:
        explicit sour_trainable(std::unique_ptr<trainable> inner) : inner_(std::move(inner)) {}
        bool sour = false;

        parameter_layout layout() override { return inner_->layout(); }
        void get_parameters(std::vector<float>& out) override { inner_->get_parameters(out); }
        void set_parameters(const std::vector<float>& in) override { inner_->set_parameters(in); }
        double train_step(std::vector<float>* squares) override { return inner_->train_step(squares); }
        double train_steps(long long count, long long curvature_every, std::vector<float>* squares) override
        {
            return inner_->train_steps(count, curvature_every, squares);
        }
        double evaluation_loss() override { return sour ? 100.0 + ++worse_ : inner_->evaluation_loss(); }
        double tokens_per_step() override { return inner_->tokens_per_step(); }
        void select_blocks(const std::vector<bool>& trained) override { inner_->select_blocks(trained); }

    private:
        std::unique_ptr<trainable> inner_;
        double worse_ = 0;
    };

    void federated_adapters(const std::string& folder, bool exact)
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
        // The exact aggregation has its second round rejected, and one round more.
        rules.rounds = exact ? 7 : 6;
        rules.min_students = 2;
        rules.round_seconds = 600;
        parameter_layout layout;
        std::vector<float> initial;
        initial_adapters(path, settings, options.seed, layout, initial);
        if (exact)
            rules.block_groups = alternating_groups(alternating_plan(settings, layout));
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
        std::vector<std::unique_ptr<sour_trainable>> models;
        std::vector<std::unique_ptr<student_engine>> students;
        for (int k = 0; k < 2; ++k)
        {
            training_options theirs = options;
            theirs.seed = static_cast<unsigned long>(5 + k);
            models.emplace_back(new sour_trainable(make_adapter_trainable(path, settings, corpus_of(halves[k]),
                theirs)));
            students.emplace_back(new student_engine(relay, session, master.sign_public(), master.agree_public(),
                *models.back(), layout, rules, privacy, static_cast<unsigned long>(31 + k)));
            students.back()->subscribe(offer);
        }
        long long now = 1000;
        std::vector<float> previous = master.state();
        size_t decided = 0, accepted = 0, rejected = 0;
        bool in_turn = true;
        long long trained_b = 0, trained_a = 0;
        for (int iteration = 0; iteration < 100000 && !master.finished(); ++iteration)
        {
            // The second round of the exact aggregation is rejected by the evaluations of both students.
            for (auto& m : models)
                m->sour = exact && master.history().size() == 2;
            bool moved = master.step(now);
            for (auto& one : students)
                moved = one->step(now) || moved;
            if (!moved)
                now += 60;
            /*
                Every decision of an exact aggregation moves the factor its group names alone: B, then A, the group
                being the count of the rounds accepted before it modulo two, so that a rejected round, which moves
                nothing, leaves its factor to the next one. A round is decided once the next one has its record, or
                once the session is over.
            */
            for (; decided + (master.finished() ? 0 : 1) < master.history().size(); ++decided)
            {
                const std::vector<float>& next = master.state();
                bool moved_a = false, moved_b = false;
                for (size_t b = 0; b < layout.num_blocks(); ++b)
                {
                    const parameter_block& block = layout.blocks()[b];
                    bool changed = false;
                    for (size_t i = block.offset; i < block.offset + block.size; ++i)
                        changed = changed || next[i] != previous[i];
                    if (changed)
                        (b % 2 == 0 ? moved_a : moved_b) = true;
                }
                if (master.history()[decided].accepted)
                {
                    const bool group_a = accepted % 2 == 1;
                    if (moved_a != group_a || moved_b == group_a)
                        in_turn = false;
                    ++accepted;
                }
                else
                {
                    in_turn = in_turn && !moved_a && !moved_b;
                    ++rejected;
                }
                trained_a += moved_a ? 1 : 0;
                trained_b += moved_b ? 1 : 0;
                previous = next;
            }
        }
        std::unique_ptr<trainable> judge = make_adapter_trainable(path, settings, corpus_of(whole), options);
        judge->set_parameters(initial);
        const double before = judge->evaluation_loss();
        judge->set_parameters(master.state());
        const double after = judge->evaluation_loss();
        const std::string kind = exact ? "an exact aggregation" : "a session";
        check(master.finished() && std::isfinite(after) && after < before * 0.9,
            "the adapters of " + kind + " on two shares bring the loss of the whole of the text down (" +
            std::to_string(before) + " to " + std::to_string(after) + ")");
        check(students[0]->state() == master.state() && students[1]->state() == master.state(),
            "the students of " + kind + " end the session on the adapters of their master");
        if (exact)
            check(in_turn && rejected >= 1 && master.history().size() > 2 && !master.history()[1].accepted &&
                  trained_a > 0 && trained_b > 0, "every decision of an exact aggregation moves the factor of its "
                "round alone, B first, and a rejected round leaves its factor to the next one");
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
            one.push_back(std::vector<int>(static_cast<size_t>(context) / 2, start_token));
            make_adapter_trainable(path, test_settings(), one, options);
        }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "a corpus of one window, none to train on beside one to evaluate, is refused");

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
        examples_of_the_container(folder);
        adapters_learn(folder);
        selected_blocks(folder);
        federated_adapters(folder, false);
        federated_adapters(folder, true);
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
