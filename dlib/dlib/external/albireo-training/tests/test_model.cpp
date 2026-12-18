// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the architectures the component trains (core/model.h):
        test_model            the registry, the small form for the tests trained on a text, the
                              count of the dense form for processors, the fingerprints of the
                              architectures, and the refusals;
        test_model full       the same, and the count of Cygnus-M, which takes about 1.5 GB.
*/

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include <dlib/data_io/language_model_data.h>
#include <dlib/rand.h>

#include "../core/model.h"

using namespace albireo::training;

namespace
{
    int failures = 0;

    // The fingerprints of the architectures of this release (architecture_fingerprint()).
    const char* const PRINT_TEST = "2268d870a6907e3f3bf1a78604cbb43abae22a03eb5aefee73380c5a1163977b";
    const char* const PRINT_S = "d03a48645f5ef066afb4863fda89bc593e2d35d4acc3dc8d056b0c3e2a0af350";
    const char* const PRINT_M = "0610f1b0a22b68d952b703faa5a2ba1fc790648f97084bef7141d9c306e56ae2";

    void check(bool ok, const std::string& what)
    {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok) ++failures;
    }

    std::vector<int> bytes_of(const std::string& text)
    {
        std::vector<int> t;
        for (unsigned char c : text)
            t.push_back(c);
        return t;
    }
}

int main(int argc, char** argv)
{
    const bool full = argc > 1 && std::string(argv[1]) == "full";
    try
    {
#if defined(ALBIREO_TRAINING_WITHOUT_CYGNUS_M)
        const bool with_m = false;
#else
        const bool with_m = true;
#endif
        check(architectures().size() == (with_m ? 3u : 2u) && (find_architecture("cygnus-m") != nullptr) == with_m &&
              find_architecture("cygnus-s") && find_architecture("cygnus-test") && !find_architecture("other"),
            "the registry holds Cygnus-M when compiled, its dense form for processors and the form of the tests");

        std::string text;
        for (int k = 0; k < 30; ++k)
            text += "Shall I compare thee to a summer's day? Thou art more lovely and more temperate. ";
        std::vector<std::vector<int>> documents(1, bytes_of(text));
        training_options o;
        o.learning_rate = 3e-3;
        auto model = make_trainable("cygnus-test", documents, o);
        auto twin = make_trainable("cygnus-test", documents, o);
        std::vector<float> a, b;
        model->get_parameters(a);
        twin->get_parameters(b);
        check(model->layout() == twin->layout() && a.size() == model->layout().size(),
            "two models of an architecture share their layout");
        twin->set_parameters(a);
        const double before = model->evaluation_loss();
        double last = 0;
        for (int s = 0; s < 60; ++s)
            last = model->train_step(nullptr);
        const double after = model->evaluation_loss();
        std::printf("     held-out loss %.4f -> %.4f, last training loss %.4f\n", before, after, last);
        check(std::isfinite(before) && after < 0.7 * before, "the held-out loss goes down as the model trains");
        std::vector<float> squares(a.size(), 0.0f);
        model->train_step(&squares);
        double total = 0;
        for (float v : squares)
            total += v;
        check(total > 0 && model->tokens_per_step() == 8.0 * 24, "a step gives the squares of its gradients");
        check(std::abs(twin->evaluation_loss() - before) < 1e-6, "a state set on a model gives the loss of that state");

        const size_t small = parameter_count("cygnus-s");
        std::printf("     cygnus-s: %zu parameters\n", small);
        check(small == 37387720, "the dense form for processors holds the 37,387,720 parameters of dlib::cygnus_s");
        if (full && with_m)
        {
            const size_t m = parameter_count("cygnus-m");
            std::printf("     cygnus-m: %zu parameters\n", m);
            check(m == 271080176, "Cygnus-M holds the 271,080,176 parameters of dlib::cygnus_m");
        }

        // The fingerprint of an architecture follows the shapes of its parameters and what computes with them.
        const dlib::parameter_layout layout = model->layout();
        const std::string mine = architecture_fingerprint("cygnus-test", layout);
        dlib::parameter_layout other_shapes = layout;
        other_shapes.add_block(1, 1);
        const std::string reshaped = architecture_fingerprint("cygnus-test", other_shapes);
        const std::string recomputed = architecture_fingerprint("cygnus-s", layout);
        check(mine.size() == 64 && mine.find_first_not_of("0123456789abcdef") == std::string::npos &&
              mine == architecture_fingerprint("cygnus-test", twin->layout()) && reshaped != mine &&
              recomputed != mine, "the fingerprint of an architecture follows its shapes and its definition");
        check(architecture_refusal("cygnus-test", mine, mine).empty() &&
              !architecture_refusal("cygnus-test", reshaped, mine).empty(),
            "a computer refuses a session whose fingerprint is not the one it computes");
        bool unknown = false;
        try { architecture_fingerprint("other", layout); }
        catch (const std::invalid_argument&) { unknown = true; }
        check(unknown, "an unknown architecture has no fingerprint");
        check(architecture_layout("cygnus-test") == layout,
            "the layout of an architecture is the one of its trainable");

        /*
            The fingerprints of the architectures, pinned: a change of the library or of the forms that changes one
            makes the masters of this release dissolve the sessions of that architecture at their next start, and is
            made on purpose, with the values here.
        */
        const std::string test_print = architecture_fingerprint("cygnus-test", architecture_layout("cygnus-test"));
        const std::string s_print = architecture_fingerprint("cygnus-s", architecture_layout("cygnus-s"));
        std::printf("     cygnus-test: %s\n     cygnus-s: %s\n", test_print.c_str(), s_print.c_str());
        check(test_print == PRINT_TEST && s_print == PRINT_S,
            "the fingerprints of cygnus-test and cygnus-s are those of this release");
        if (full && with_m)
        {
            const std::string m_print = architecture_fingerprint("cygnus-m", architecture_layout("cygnus-m"));
            std::printf("     cygnus-m: %s\n", m_print.c_str());
            check(m_print == PRINT_M, "the fingerprint of cygnus-m is the one of this release");
        }

        /*
            The token corpus (0.15.0): its windows are those dlib::build_causal_lm_dataset() cuts from the packed
            documents, and those of its examples the ones the language model cut from their stream before; tokens
            of 16 bits below 65,536, and a model on a corpus that grows takes its new windows.
        */
        {
            dlib::rand rnd(5);
            bool same_documents = true, same_examples = true;
            for (int round = 0; round < 20 && same_documents && same_examples; ++round)
            {
                const long window = 2 + static_cast<long>(rnd.get_random_32bit_number() % 40);
                std::vector<std::vector<int>> docs(1 + rnd.get_random_32bit_number() % 6);
                for (auto& d : docs)
                    for (unsigned n = rnd.get_random_32bit_number() % 90; n > 0; --n)
                        d.push_back(static_cast<int>(rnd.get_random_32bit_number() % 256));
                token_corpus c(256);
                for (const auto& d : docs)
                    c.add_document(d);
                std::vector<dlib::matrix<int, 0, 1>> x;
                std::vector<dlib::matrix<unsigned long, 0, 1>> y;
                bool any = false;
                for (const auto& d : docs)
                    any = any || !d.empty();
                if (any)
                    dlib::build_causal_lm_dataset(docs, window, window, 0, 256, true, x, y);
                std::vector<token_window> w;
                document_windows(c, window, 0, w);
                same_documents = same_documents && w.size() == x.size();
                for (size_t k = 0; k < w.size() && same_documents; ++k)
                {
                    dlib::matrix<int, 0, 1> wx;
                    dlib::matrix<unsigned long, 0, 1> wy;
                    read_window(c, w[k], window, 256, wx, wy);
                    same_documents = dlib::max(dlib::abs(wx - x[k])) == 0 && wx.size() == x[k].size();
                    for (long t = 0; t < wy.size() && same_documents; ++t)
                        same_documents = wy(t) == y[k](t);
                }
                // The examples, as the language model cut their stream before this release.
                std::vector<int> stream;
                std::vector<bool> scored;
                token_corpus e(256);
                for (int k = 1 + static_cast<int>(rnd.get_random_32bit_number() % 5); k > 0; --k)
                {
                    std::vector<int> prompt, response;
                    for (unsigned n = rnd.get_random_32bit_number() % 30; n > 0; --n)
                        prompt.push_back(static_cast<int>(rnd.get_random_32bit_number() % 256));
                    for (unsigned n = rnd.get_random_32bit_number() % 30; n > 0; --n)
                        response.push_back(static_cast<int>(rnd.get_random_32bit_number() % 256));
                    e.add_example(prompt, response);
                    stream.insert(stream.end(), prompt.begin(), prompt.end());
                    scored.insert(scored.end(), prompt.size(), false);
                    stream.insert(stream.end(), response.begin(), response.end());
                    scored.insert(scored.end(), response.size(), true);
                }
                std::vector<dlib::matrix<int, 0, 1>> ex;
                std::vector<dlib::matrix<unsigned long, 0, 1>> ey;
                for (size_t start = 0; start + 1 < stream.size(); start += static_cast<size_t>(window))
                {
                    dlib::matrix<int, 0, 1> wx(window);
                    dlib::matrix<unsigned long, 0, 1> wy(window);
                    long count = 0;
                    for (long t = 0; t < window; ++t)
                    {
                        const size_t at = start + static_cast<size_t>(t);
                        const bool scores = at + 1 < stream.size() && scored[at + 1];
                        wx(t) = at < stream.size() ? stream[at] : 0;
                        wy(t) = scores ? static_cast<unsigned long>(stream[at + 1]) : 256;
                        count += scores ? 1 : 0;
                    }
                    if (count > 0)
                    {
                        ex.push_back(wx);
                        ey.push_back(wy);
                    }
                }
                std::vector<token_window> v;
                example_windows(e, window, 0, v);
                same_examples = v.size() == ex.size();
                for (size_t k = 0; k < v.size() && same_examples; ++k)
                {
                    dlib::matrix<int, 0, 1> wx;
                    dlib::matrix<unsigned long, 0, 1> wy;
                    read_window(e, v[k], window, 256, wx, wy);
                    same_examples = dlib::max(dlib::abs(wx - ex[k])) == 0;
                    for (long t = 0; t < wy.size() && same_examples; ++t)
                        same_examples = wy(t) == ey[k](t);
                }
            }
            check(same_documents && same_examples, "the windows of the token corpus are those of the packed documents "
                "and of the examples of the language model, label for label");
            token_corpus narrow(256), wide(100000);
            narrow.add_document(std::vector<int>(1000, 7));
            wide.add_document(std::vector<int>(1000, 70000));
            bool refused_token = false;
            try { narrow.add_document(std::vector<int>(3, 256)); }
            catch (const std::invalid_argument&) { refused_token = true; }
            check(narrow.bytes() < 2200 && wide.bytes() >= 4000 && wide.document_token(5) == 70000 &&
                  refused_token && narrow.tokens() == 1000, "a token takes 16 bits below 65,536 tokens and 32 beyond, "
                  "and a token out of the vocabulary is refused");
            /*
                The chunks of a teacher (0.17.0): kept at the last token of each, refused out of their text, over one
                another, too long or with a probability above one; a window gives the chunks it holds whole, at the
                positions whose targets write them, and an example only those of its response.
            */
            {
                token_corpus k(256);
                k.add_document(std::vector<int>(10, 1));
                k.add_document(std::vector<int>(20, 2), {{2, 5, -1.5f}, {5, 6, -0.25f}, {4, 8, -1.0f},
                    {8, 30, -1.0f}, {9, 12, 0.5f}, {12, 14, -2.0f}});
                const bool kept = k.chunks() == 3 && k.chunk_length(false, 10 + 4) == 3 &&
                    k.chunk_log_prob(false, 14) == -1.5f && k.chunk_length(false, 15) == 1 &&
                    k.chunk_length(false, 23) == 2 && k.chunk_length(false, 7) == 0;
                std::vector<window_chunk> wc;
                dlib::matrix<int, 0, 1> wx;
                dlib::matrix<unsigned long, 0, 1> wy;
                token_window w;
                w.start = 10;
                read_window(k, w, 10, 256, wx, wy, &wc);
                // Tokens [12, 15) of the stream take positions [1, 4), token 15 position 4; the chunk of tokens
                // [22, 24) ends past the window.
                const bool placed = wc.size() == 2 && wc[0].begin == 1 && wc[0].end == 4 && wc[0].log_prob == -1.5f &&
                    wc[1].begin == 4 && wc[1].end == 5;
                // From token 13, the chunk of tokens [12, 15) begins before the window, and that of [22, 24) ends
                // at its last position.
                w.start = 13;
                read_window(k, w, 10, 256, wx, wy, &wc);
                const bool whole = wc.size() == 2 && wc[0].begin == 1 && wc[0].end == 2 && wc[1].begin == 8 &&
                    wc[1].end == 10;
                token_corpus e(256);
                e.add_example(std::vector<int>(4, 3), std::vector<int>(6, 4), {{0, 2, -1.0f}, {2, 6, -3.0f}});
                token_window ew;
                ew.examples = true;
                read_window(e, ew, 12, 256, wx, wy, &wc);
                const bool examples = e.chunks() == 2 && wc.size() == 2 && wc[0].begin == 3 && wc[0].end == 5 &&
                    wc[1].begin == 5 && wc[1].end == 9;
                token_corpus none(256);
                none.add_document(std::vector<int>(50, 5));
                check(kept && placed && whole && examples && none.chunks() == 0 && none.bytes() < 200,
                    "the chunks of a teacher are kept at their last token, and a window gives those it holds whole");
            }
            /*
                The bound of the tokens of the worker counts the capacity of both streams (0.18.0): documents and
                examples with chunks added in turn, as the worker adds them under its bound, never reserve more than
                it, and the streams grow a few dozen times, not at each text.
            */
            {
                /*
                    Texts added in turn as compute.cpp adds them: chunks kept when the text fits the bound with them,
                    the text kept without them when it fits that way in a stream that holds none yet, and refused
                    otherwise. Documents and examples both bring chunks, in tokens of 16 bits, then of 32.
                */
                const long long bound = 200000;
                for (long vocabulary : {256L, 100000L})
                {
                    token_corpus b(vocabulary);
                    b.set_capacity_bound(bound);
                    dlib::rand rnd(7);
                    long long worst = 0, reserved = 0;
                    int kept = 0, changes = 0;
                    for (int k = 0; k < 20000; ++k)
                    {
                        const bool example = rnd.get_random_32bit_number() % 4 == 0;
                        const size_t n = 10 + rnd.get_random_32bit_number() % 200;
                        std::vector<text_chunk> chunks;
                        if (rnd.get_random_32bit_number() % 3 == 0)
                            chunks.push_back({0, 2, -1.0f});
                        const size_t more = n + (example ? 4 : 0);
                        if (!chunks.empty() && b.bound_tokens(example, more, true) > bound &&
                                b.bound_tokens(example, more, false) <= bound)
                            chunks.clear();
                        if (b.bound_tokens(example, more, !chunks.empty()) > bound)
                            continue;
                        if (example)
                            b.add_example(std::vector<int>(4, 3), std::vector<int>(n, 4), chunks);
                        else
                            b.add_document(std::vector<int>(n, 5), chunks);
                        ++kept;
                        if (b.reserved_tokens() != reserved)
                        {
                            ++changes;
                            reserved = b.reserved_tokens();
                        }
                        worst = std::max(worst, reserved);
                    }
                    // Full: within the largest text, 213 tokens of 3.5 at most, of the bound.
                    const long long filled = b.bound_tokens(false, 0, false);
                    check(worst <= bound && filled > bound - 750 && b.chunks() > 0 && changes < 120, "the bound of "
                        "the tokens of the worker holds the capacity of both streams, and their reservations change a "
                        "few dozen times (tokens of " + std::string(vocabulary > 65536 ? "32" : "16") + " bits, " +
                        std::to_string(worst) + " tokens reserved at most for a bound of " + std::to_string(bound) +
                        ", " + std::to_string(filled) + " held, " + std::to_string(kept) + " texts, " +
                        std::to_string(changes) + " changes)");
                }
                /*
                    The first chunk of a stream that grew without chunks brings its capacity within the room of a
                    stream with chunks; and when the other stream reserved more than its tokens, it gives that back.
                */
                token_corpus x1(256);
                x1.set_capacity_bound(100000);
                for (int k = 0; k < 20; ++k)
                    x1.add_document(std::vector<int>(1000, 5));
                const long long x1_before = x1.reserved_tokens();
                x1.add_document(std::vector<int>(1000, 6), {{0, 3, -1.0f}});
                token_corpus x2(256);
                x2.set_capacity_bound(100000);
                x2.add_document(std::vector<int>(25025, 5));
                x2.add_document(std::vector<int>(15000, 5));
                for (int k = 0; k < 10; ++k)
                    x2.add_example(std::vector<int>(500, 3), std::vector<int>(1000, 4));
                const long long x2_before = x2.reserved_tokens();
                x2.add_example(std::vector<int>(500, 3), std::vector<int>(1000, 4), {{0, 2, -1.0f}});
                check(x1.chunks() == 1 && x1.reserved_tokens() <= 100000 && x2.chunks() == 1 &&
                    x2.reserved_tokens() <= 100000, "the first chunk of a stream keeps the streams within the bound, "
                    "the other stream giving back what it reserved beyond its tokens when needed (" +
                    std::to_string(x1_before) + " then " + std::to_string(x1.reserved_tokens()) + ", " +
                    std::to_string(x2_before) + " then " + std::to_string(x2.reserved_tokens()) +
                    " tokens reserved for a bound of 100000)");
                /*
                    The counts that the rule of compute.cpp reads (test_compute checks the rule): a text whose chunks
                    would take its stream past the bound, five bytes more for each of its tokens and of those before
                    it, fits without them, and the stream that keeps it so holds none.
                */
                token_corpus x3(256);
                x3.set_capacity_bound(100000);
                x3.add_document(std::vector<int>(40000, 5));
                const bool with_chunks = x3.bound_tokens(false, 1000, true) <= 100000;
                const bool without_chunks = x3.bound_tokens(false, 1000, false) <= 100000;
                x3.add_document(std::vector<int>(1000, 6));
                check(!with_chunks && without_chunks && x3.documents() == 2 && x3.chunks() == 0 &&
                    x3.reserved_tokens() <= 100000, "the bound counts a text past it with its chunks and within it "
                    "without them (" + std::to_string(x3.bound_tokens(false, 0, false)) + " tokens held, " +
                    std::to_string(x3.reserved_tokens()) + " reserved for a bound of 100000)");
            }
            // A model on a corpus that grows after its construction trains on the tokens added.
            std::shared_ptr<token_corpus> shared = std::make_shared<token_corpus>(256);
            shared->add_document(bytes_of(text));
            auto growing = make_trainable("cygnus-test", shared, o);
            const double first_loss = growing->train_step(nullptr);
            std::string more;
            for (int k = 0; k < 30; ++k)
                more += "But thy eternal summer shall not fade, nor lose possession of that fair thou owest. ";
            shared->add_document(bytes_of(more));
            growing->corpus_grew();
            double grown_loss = 0;
            for (int s = 0; s < 5; ++s)
                grown_loss = growing->train_step(nullptr);
            check(growing->reads_corpus() && std::isfinite(first_loss) && std::isfinite(grown_loss) &&
                  shared->documents() == 2, "a model of the component reads its corpus, and trains on as it grows");
        }

        bool refused = false;
        try { make_trainable("other", documents, o); }
        catch (const std::invalid_argument&) { refused = true; }
        bool vocabulary = false;
        try { make_trainable("cygnus-test", std::vector<std::vector<int>>(1, std::vector<int>(100, 300)), o); }
        catch (const std::invalid_argument&) { vocabulary = true; }
        bool short_corpus = false;
        try { make_trainable("cygnus-test", std::vector<std::vector<int>>(1, bytes_of("too short")), o); }
        catch (const std::invalid_argument&) { short_corpus = true; }
        training_options wide = o;
        wide.window = 100000;
        bool window = false;
        try { make_trainable("cygnus-test", documents, wide); }
        catch (const std::invalid_argument&) { window = true; }
        check(refused && vocabulary && short_corpus && window,
            "an unknown architecture, a token out of the vocabulary, a short corpus and a wide window are refused");
    }
    catch (const std::exception& e)
    {
        check(false, std::string("unexpected exception: ") + e.what());
    }
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
