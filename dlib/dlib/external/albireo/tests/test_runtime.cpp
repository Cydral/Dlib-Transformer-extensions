// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the processor runtime on a real model.

        test_runtime model.gguf reference.bin [exact] id id id ...

    reference.bin holds the logits of every position of the token sequence computed by
    tests/reference_forward.py.  The program compares them with the logits of the
    runtime, then checks that the runtime gives the same results however the work is
    cut: the whole sequence in one pass, a prompt followed by one token at a time, two
    sequences sharing a batch, and a sequence truncated and extended again; the keys and
    values in 8 bits then agree with those in half precision.  A sequence goes back to the
    lengths its runtime restores (model_runtime::restorable_length()): any length for the
    decoders that keep keys and values only, the lengths of its saved states for a hybrid
    decoder, whose tokens after them are then read again.

    With "exact", the products run on floats (qk_set_exact_products) and the comparison
    with the reference is tight; otherwise the activations are quantized as in normal
    operation and the comparison bears on the distributions, and the passes of a few tokens
    then give the same logits, bit for bit, whether the products of a layer share their
    parallel sections (qk_matmul_group) or take one each.

        test_runtime synthetic [folder [hybrid.golden]]

    checks the attention on the tiny model of tiny_gguf.h, written in folder: the split of
    the positions among the threads of a single step against the attention of one task per
    key/value head, with keys and values in half precision and in 8 bits.  It then checks
    the tiny hybrid decoder of tiny_gguf.h (Mamba-3 layers, differential attentions, experts
    in a latent space, geodesic updates): the logits of hybrid_tokens tokens against those of
    tests/reference_forward.py, which hybrid.golden holds, when the file is given; then the
    same results however the work is cut, with two threads and with twelve, and with keys
    and values in 8 bits.  The tiny mixture of experts of tiny_gguf.h follows, cut the same
    ways.  Both models also compare their passes of a few tokens with and without the
    common sections of their products.

        test_runtime hybrid-model file.gguf

    writes the tiny hybrid decoder, to compute hybrid.golden again:

        python3 reference_forward.py file.gguf hybrid.golden 1 2 3 ... 24
*/

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "../engine/cpu_runtime.h"
#include "tiny_gguf.h"

using namespace albireo;

namespace
{
    int failures = 0;

    struct stats
    {
        double max_abs = 0;     // largest logit difference
        double scale = 0;       // largest reference logit magnitude
        double mean_kl = 0;     // mean KL(reference || runtime) over positions
        double top1 = 0;        // fraction of positions with the same argmax
    };

    stats compare(const float* ref, const float* got, long rows, long vocab)
    {
        stats s;
        long same = 0;
        for (long r = 0; r < rows; ++r)
        {
            const float* a = ref + r * vocab;
            const float* b = got + r * vocab;
            double ma = -1e30, mb = -1e30;
            long ia = 0, ib = 0;
            for (long v = 0; v < vocab; ++v)
            {
                s.max_abs = std::max(s.max_abs, static_cast<double>(std::fabs(a[v] - b[v])));
                s.scale = std::max(s.scale, static_cast<double>(std::fabs(a[v])));
                if (a[v] > ma) { ma = a[v]; ia = v; }
                if (b[v] > mb) { mb = b[v]; ib = v; }
            }
            if (ia == ib) ++same;
            double za = 0, zb = 0;
            for (long v = 0; v < vocab; ++v)
            {
                za += std::exp(a[v] - ma);
                zb += std::exp(b[v] - mb);
            }
            double kl = 0;
            for (long v = 0; v < vocab; ++v)
            {
                const double pa = std::exp(a[v] - ma) / za;
                const double lpa = a[v] - ma - std::log(za);
                const double lpb = b[v] - mb - std::log(zb);
                kl += pa * (lpa - lpb);
            }
            s.mean_kl += kl;
        }
        s.mean_kl /= rows;
        s.top1 = static_cast<double>(same) / rows;
        return s;
    }

    void report(const char* what, const stats& s)
    {
        std::printf("  %-34s max |diff| %.3g (logits up to %.3g), mean KL %.3g, top-1 %.1f%%\n",
            what, s.max_abs, s.scale, s.mean_kl, 100.0 * s.top1);
    }

    void expect(bool ok, const char* what)
    {
        if (!ok)
        {
            ++failures;
            std::printf("FAILED: %s\n", what);
        }
    }

    std::vector<float> run_whole(cpu_runtime& rt, const std::vector<int>& tokens)
    {
        const int seq = rt.create_sequence();
        expect(rt.reserve_sequence(seq, static_cast<long>(tokens.size())), "reserve");
        forward_batch b;
        b.tokens = tokens;
        b.segments.push_back({ seq, 0, static_cast<long>(tokens.size()) });
        for (long i = 0; i < static_cast<long>(tokens.size()); ++i) b.logit_rows.push_back(i);
        std::vector<float> logits;
        rt.forward(b, logits);
        expect(rt.sequence_length(seq) == static_cast<long>(tokens.size()), "sequence length after a pass");
        rt.release_sequence(seq);
        return logits;
    }
}

namespace
{
    // The logits of the steps of one token that follow a prompt of the first prompt tokens, read in one pass.
    std::vector<float> run_steps(cpu_runtime& rt, const std::vector<int>& tokens, long prompt)
    {
        const long T = static_cast<long>(tokens.size());
        const long V = rt.config().vocab;
        const int seq = rt.create_sequence();
        std::vector<float> got, logits;
        forward_batch b;
        expect(rt.reserve_sequence(seq, prompt), "reserve the prompt");
        b.tokens.assign(tokens.begin(), tokens.begin() + prompt);
        b.segments.push_back({ seq, 0, prompt });
        b.logit_rows.push_back(prompt - 1);
        rt.forward(b, logits);
        for (long i = prompt; i < T; ++i)
        {
            expect(rt.reserve_sequence(seq, i + 1), "reserve a step");
            b.clear();
            b.tokens.push_back(tokens[static_cast<size_t>(i)]);
            b.segments.push_back({ seq, 0, 1 });
            b.logit_rows.push_back(0);
            rt.forward(b, logits);
            got.insert(got.end(), logits.begin(), logits.begin() + V);
        }
        rt.release_sequence(seq);
        return got;
    }

    // The logits of every token of a sequence read by passes of chunk tokens.
    std::vector<float> run_chunks(cpu_runtime& rt, const std::vector<int>& tokens, long chunk)
    {
        const long T = static_cast<long>(tokens.size());
        const int seq = rt.create_sequence();
        std::vector<float> got, logits;
        forward_batch b;
        for (long from = 0; from < T; from += chunk)
        {
            const long count = std::min(chunk, T - from);
            expect(rt.reserve_sequence(seq, from + count), "reserve a chunk");
            b.clear();
            b.tokens.assign(tokens.begin() + from, tokens.begin() + from + count);
            b.segments.push_back({ seq, 0, count });
            for (long i = 0; i < count; ++i) b.logit_rows.push_back(i);
            rt.forward(b, logits);
            got.insert(got.end(), logits.begin(), logits.end());
        }
        rt.release_sequence(seq);
        return got;
    }

    /*
        The passes of a few tokens, whose products go through the integer kernels: single steps
        after a prompt, then passes of five tokens, with the products of a layer in common
        sections of the pool and with one section each.  The logits are the same bit for bit.
    */
    void grouped_products(cpu_runtime& rt, const std::vector<int>& tokens)
    {
        const long prompt = std::max<long>(1, static_cast<long>(tokens.size()) / 3);
        const std::vector<float> steps = run_steps(rt, tokens, prompt);
        const std::vector<float> chunks = run_chunks(rt, tokens, 5);
        qk_set_grouped_products(false);
        const std::vector<float> steps_alone = run_steps(rt, tokens, prompt);
        const std::vector<float> chunks_alone = run_chunks(rt, tokens, 5);
        qk_set_grouped_products(true);
        auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
            return !a.empty() && a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
        };
        const bool ok = same(steps, steps_alone) && same(chunks, chunks_alone);
        std::printf("  %-34s %s\n", "products in common sections",
            ok ? "the bits of the products one by one" : "other bits than the products one by one");
        expect(same(steps, steps_alone), "single steps with the products of a layer in common sections");
        expect(same(chunks, chunks_alone), "passes of five tokens with the products of a layer in common sections");
    }

    int synthetic(const std::string& folder)
    {
        const std::string path = folder + "test_runtime_synthetic.gguf";
        const albireo_test::tiny_gguf model = albireo_test::tiny_gguf_writer().head_dim(32).build();
        if (!model.save(path, model.bytes))
        {
            std::printf("cannot write %s\n", path.c_str());
            return 2;
        }
        {
            auto file = std::make_shared<model_file>(path);
            const model_config cfg = read_model_config(*file);
            std::printf("%s\n", describe(cfg).c_str());
            std::vector<int> tokens(1100);
            uint32_t state = 7;
            for (auto& t : tokens)
            {
                state = state * 1664525u + 1013904223u;
                t = static_cast<int>((state >> 8) % 256);
            }
            const long prompt = 1024;
            const long steps = static_cast<long>(tokens.size()) - prompt;
            const long V = cfg.vocab;

            /*
                Two threads take one task per key/value head of a step; twelve split the
                positions of the step among them (cpu_runtime::attention).  Blocks of 16
                positions, so that the ranges start inside blocks.
            */
            thread_pool narrow(2), wide(12);
            std::vector<float> results[4];
            const kv_format formats[2] = { kv_format::f16, kv_format::q8 };
            for (int f = 0; f < 2; ++f)
            {
                cpu_runtime one(file, cfg, narrow, size_t(64) << 20, 16, formats[f]);
                cpu_runtime split(file, cfg, wide, size_t(64) << 20, 16, formats[f]);
                const size_t row = formats[f] == kv_format::q8 ? 32 + 2 : 64;
                expect(one.kv_bytes_per_token() == 2 * 2 * 2 * row, "bytes of the keys and values of a token");
                results[2 * f] = run_steps(one, tokens, prompt);
                results[2 * f + 1] = run_steps(split, tokens, prompt);
                expect(one.kv_bytes_used() == 0 && split.kv_bytes_used() == 0, "every block returned");
                const stats d = compare(results[2 * f].data(), results[2 * f + 1].data(), steps, V);
                report(f ? "split attention, 8 bits" : "split attention, half precision", d);
                expect(d.max_abs <= 1e-4 * std::max(1.0, d.scale), "split attention against one task per head");
            }
            const stats q = compare(results[0].data(), results[2].data(), steps, V);
            report("8 bits against half precision", q);
            expect(q.mean_kl < 1e-3, "8-bit keys and values against half precision");
        }
        std::remove(path.c_str());
        return 0;
    }
}

namespace
{
    /*
        The checks of a sequence however the work is cut, against the logits of the whole sequence
        in one pass: a prompt then single steps (2), two sequences in one batch (3), a sequence
        truncated and extended (4), sequences that share a prefix (5).
    */
    void consistency(cpu_runtime& rt, const model_config& cfg, const std::vector<int>& tokens,
        const std::vector<float>& whole, bool exact)
    {
        const long T = static_cast<long>(tokens.size());
        const long V = cfg.vocab;

        // 2. A prompt, then one token at a time.
        {
            const long k = std::max<long>(1, T / 3);
            const int seq = rt.create_sequence();
            std::vector<float> got(static_cast<size_t>(T * V));
            std::vector<float> logits;
            forward_batch b;
            expect(rt.reserve_sequence(seq, k), "reserve prompt");
            b.tokens.assign(tokens.begin(), tokens.begin() + k);
            b.segments.push_back({ seq, 0, k });
            for (long i = 0; i < k; ++i) b.logit_rows.push_back(i);
            rt.forward(b, logits);
            std::copy(logits.begin(), logits.end(), got.begin());
            for (long i = k; i < T; ++i)
            {
                expect(rt.reserve_sequence(seq, i + 1), "reserve step");
                b.clear();
                b.tokens.push_back(tokens[static_cast<size_t>(i)]);
                b.segments.push_back({ seq, 0, 1 });
                b.logit_rows.push_back(0);
                rt.forward(b, logits);
                std::copy(logits.begin(), logits.end(), got.begin() + i * V);
            }
            // The prompt goes through the float products and the single steps through the
            // integer kernels, so the two passes agree as distributions, not bit for bit.
            const stats d = compare(whole.data(), got.data(), T, V);
            report("prompt then single steps", d);
            if (exact)
                expect(d.max_abs <= 1e-3 * std::max(1.0, d.scale), "single steps against one pass");
            else
                expect(d.mean_kl < 0.05 && d.top1 >= 0.85, "single steps against one pass");

            // 4. Truncation: drop the last third, or what follows the last state before it, and compute it again.
            const long m = rt.restorable_length(seq, std::max<long>(1, 2 * T / 3));
            expect(cfg.hybrid() ? m == k : m == std::max<long>(1, 2 * T / 3), "length a sequence goes back to");
            rt.truncate_sequence(seq, m);
            expect(rt.sequence_length(seq) == m, "length after truncation");
            // The blocks beyond the kept positions went back to the pool.
            expect(rt.reserve_sequence(seq, T), "reserve after truncation");
            b.clear();
            b.tokens.assign(tokens.begin() + m, tokens.end());
            b.segments.push_back({ seq, 0, T - m });
            for (long i = 0; i < T - m; ++i) b.logit_rows.push_back(i);
            rt.forward(b, logits);
            const stats r = compare(whole.data() + m * V, logits.data(), T - m, V);
            report("truncated and extended", r);
            if (exact)
                expect(r.max_abs <= 1e-3 * std::max(1.0, r.scale), "truncated sequence");
            else
                expect(r.mean_kl < 0.05 && r.top1 >= 0.85, "truncated sequence");
            rt.release_sequence(seq);
        }

        // 3. Two sequences in one batch: the whole sequence, and its second half as a
        //    sequence of its own that starts at position 0.
        {
            const long h = T / 2;
            std::vector<int> second(tokens.begin() + h, tokens.end());
            const std::vector<float> alone = run_whole(rt, second);

            const int a = rt.create_sequence();
            const int c = rt.create_sequence();
            expect(rt.reserve_sequence(a, T) && rt.reserve_sequence(c, T - h), "reserve batch");
            forward_batch b;
            b.tokens = second;
            b.tokens.insert(b.tokens.end(), tokens.begin(), tokens.end());
            b.segments.push_back({ c, 0, T - h });
            b.segments.push_back({ a, T - h, T });
            for (long i = 0; i < static_cast<long>(b.tokens.size()); ++i) b.logit_rows.push_back(i);
            std::vector<float> logits;
            rt.forward(b, logits);
            const stats d1 = compare(alone.data(), logits.data(), T - h, V);
            const stats d2 = compare(whole.data(), logits.data() + (T - h) * V, T, V);
            report("batched, short sequence", d1);
            report("batched, long sequence", d2);
            expect(d1.max_abs <= 1e-3 * std::max(1.0, d1.scale), "batched short sequence");
            expect(d2.max_abs <= 1e-3 * std::max(1.0, d2.scale), "batched long sequence");
            rt.release_sequence(a);
            rt.release_sequence(c);
            expect(rt.kv_bytes_used() == 0, "every block returned");
        }

        // 5. A sequence that starts with the positions of another: the full blocks are shared,
        //    the last one copied, and a sequence that writes in a shared block copies it first.
        {
            const long B = 16;
            const long h = std::min(T - 1, B + 1 + T / 4);
            // Passes of fewer tokens go through the integer kernels: they agree with the whole
            // pass as distributions.
            auto agree = [&](const stats& d, long batch_tokens) {
                if (exact || batch_tokens >= qk_float_product_tokens) return d.max_abs <= 1e-3 * std::max(1.0, d.scale);
                return d.mean_kl < 0.05 && d.top1 >= 0.85;
            };
            std::vector<float> logits;
            const int a = rt.create_sequence();
            expect(rt.reserve_sequence(a, h), "reserve before sharing");
            forward_batch b;
            b.tokens.assign(tokens.begin(), tokens.begin() + h);
            b.segments.push_back({ a, 0, h });
            rt.forward(b, logits);
            const size_t before = rt.kv_bytes_used();
            const int c = rt.create_sequence();
            expect(rt.copy_sequence(a, c, h), "share a prefix");
            expect(rt.sequence_length(c) == h, "length of the shared prefix");
            const size_t copied = static_cast<size_t>(h % B != 0 ? B : 0) * rt.kv_bytes_per_token();
            expect(rt.kv_bytes_used() - before == copied, "full blocks held once");

            // Both sequences go on from the shared prefix, in one batch.
            expect(rt.reserve_sequence(a, T) && rt.reserve_sequence(c, T), "reserve after sharing");
            b.clear();
            b.tokens.assign(tokens.begin() + h, tokens.end());
            b.tokens.insert(b.tokens.end(), tokens.begin() + h, tokens.end());
            b.segments.push_back({ a, 0, T - h });
            b.segments.push_back({ c, T - h, T - h });
            for (long i = 0; i < 2 * (T - h); ++i) b.logit_rows.push_back(i);
            rt.forward(b, logits);
            const stats d1 = compare(whole.data() + h * V, logits.data(), T - h, V);
            const stats d2 = compare(whole.data() + h * V, logits.data() + (T - h) * V, T - h, V);
            report("shared prefix, first sequence", d1);
            report("shared prefix, second sequence", d2);
            expect(agree(d1, 2 * (T - h)), "first sequence after sharing");
            expect(agree(d2, 2 * (T - h)), "second sequence after sharing");

            // The first sequence rewrites a shared block with other tokens; the second one keeps
            // its positions.
            const long cut = rt.restorable_length(a, B / 2);
            rt.truncate_sequence(a, cut);
            expect(rt.reserve_sequence(a, T), "reserve a shared block for writing");
            b.clear();
            b.tokens.assign(static_cast<size_t>(T - cut), tokens[0]);
            b.segments.push_back({ a, 0, T - cut });
            rt.forward(b, logits);
            // The second sequence reads its last token again, after the tokens that follow the state it goes back to.
            const long back = rt.restorable_length(c, T - 1);
            expect(cfg.hybrid() ? back == h : back == T - 1, "length the second sequence goes back to");
            rt.truncate_sequence(c, back);
            expect(rt.reserve_sequence(c, T), "reserve the last position again");
            b.clear();
            b.tokens.assign(tokens.begin() + back, tokens.end());
            b.segments.push_back({ c, 0, T - back });
            b.logit_rows.push_back(T - back - 1);
            rt.forward(b, logits);
            const stats d3 = compare(whole.data() + (T - 1) * V, logits.data(), 1, V);
            report("shared prefix after a write of the other sequence", d3);
            expect(agree(d3, T - back), "positions of a shared block kept");
            rt.release_sequence(a);
            rt.release_sequence(c);
            expect(rt.kv_bytes_used() == 0, "every shared block returned");
        }
    }
}

namespace
{
    // The tokens of the checks of the tiny hybrid decoder: the identifiers 1 to hybrid_tokens.
    const long hybrid_tokens = 24;

    int synthetic_hybrid(const std::string& folder, const std::string& golden)
    {
        const std::string path = folder + "test_runtime_hybrid.gguf";
        const albireo_test::tiny_gguf model = albireo_test::tiny_gguf_writer().build_hybrid();
        if (!model.save(path, model.bytes))
        {
            std::printf("cannot write %s\n", path.c_str());
            return 2;
        }
        {
            auto file = std::make_shared<model_file>(path);
            const model_config cfg = read_model_config(*file);
            std::printf("%s\n", describe(cfg).c_str());
            const long T = hybrid_tokens, V = cfg.vocab;
            std::vector<int> tokens(static_cast<size_t>(T));
            for (long i = 0; i < T; ++i) tokens[static_cast<size_t>(i)] = static_cast<int>(i + 1);

            // The products on floats, so that the comparisons bear on the layers themselves.
            qk_set_exact_products(true);
            thread_pool narrow(2), wide(12);
            cpu_runtime rt(file, cfg, narrow, size_t(64) << 20, 16);
            expect(rt.kv_bytes_per_token() == 2 * 2 * 2 * 64, "bytes of the keys and values of a token");
            const std::vector<float> whole = run_whole(rt, tokens);
            if (!golden.empty())
            {
                std::vector<float> ref(static_cast<size_t>(T * V));
                std::ifstream in(golden.c_str(), std::ios::binary);
                in.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(ref.size() * sizeof(float)));
                if (!in)
                {
                    std::printf("cannot read %ld x %ld logits from %s\n", T, V, golden.c_str());
                    return 2;
                }
                const stats s = compare(ref.data(), whole.data(), T, V);
                report("hybrid decoder, reference", s);
                expect(s.max_abs <= 1e-3 * std::max(1.0, s.scale) && s.mean_kl < 1e-6,
                    "hybrid decoder against its reference");
            }
            consistency(rt, cfg, tokens, whole, true);

            /*
                The states a sequence saves along its prompts: the state of a chunk replaces the one of
                the chunk before it, a lone token of the prompt between two chunks included, and the
                prompt that follows generated tokens saves a state of its own.
            */
            {
                const int seq = rt.create_sequence();
                auto pass = [&](long from, long count, bool prompt) {
                    forward_batch b;
                    b.tokens.assign(tokens.begin() + from, tokens.begin() + from + count);
                    b.segments.push_back({ seq, 0, count, prompt });
                    std::vector<float> logits;
                    expect(rt.reserve_sequence(seq, from + count), "reserve a pass");
                    rt.forward(b, logits);
                };
                pass(0, 6, true);
                pass(6, 4, true);
                expect(rt.restorable_length(seq, 9) == 0 && rt.restorable_length(seq, 10) == 10,
                    "the state of a chunk replaces the one of the chunk before");
                pass(10, 1, true);
                pass(11, 5, true);
                expect(rt.restorable_length(seq, 15) == 0 && rt.restorable_length(seq, 16) == 16,
                    "a lone token of a prompt goes on with its prompt");
                pass(16, 1, false);
                pass(17, 4, true);
                expect(rt.restorable_length(seq, 20) == 16 && rt.restorable_length(seq, 21) == 21,
                    "the prompt after a generated token saves a state of its own");
                pass(21, 1, false);
                pass(22, 2, true);
                expect(rt.restorable_length(seq, 20) == 0 && rt.restorable_length(seq, 23) == 21
                    && rt.restorable_length(seq, 24) == 24, "a sequence keeps the states of its last two prompts");
                // A copy goes back to the length it shares.
                const int twin = rt.create_sequence();
                expect(rt.copy_sequence(seq, twin, 21) && rt.restorable_length(twin, 23) == 21,
                    "copy at a saved length");
                rt.release_sequence(twin);
                rt.release_sequence(seq);
                expect(rt.kv_bytes_used() == 0, "every block of the saved states returned");
            }

            // The heads of the Mamba-3 layers and the tiles of the attention on twelve threads.
            cpu_runtime many(file, cfg, wide, size_t(64) << 20, 16);
            const stats w = compare(whole.data(), run_whole(many, tokens).data(), T, V);
            report("hybrid decoder, twelve threads", w);
            expect(w.max_abs <= 1e-4 * std::max(1.0, w.scale), "twelve threads against two");

            cpu_runtime rt8(file, cfg, narrow, size_t(64) << 20, 16, kv_format::q8);
            const stats q = compare(whole.data(), run_whole(rt8, tokens).data(), T, V);
            report("hybrid decoder, 8-bit keys", q);
            expect(q.mean_kl < 1e-3, "8-bit keys and values of the hybrid decoder");
            qk_set_exact_products(false);
            grouped_products(many, tokens);
        }
        std::remove(path.c_str());
        return 0;
    }

    /*
        The tokens of the checks of the tiny Qwen4: 48 bytes drawn from a fixed sequence, with
        ends of text at positions 20 and 33, which the per-layer embeddings read as the starts of
        new n-grams.  The positions from 19 on read the groups their indexers select.
    */
    std::vector<int> qwen4_tokens()
    {
        std::vector<int> tokens(48);
        uint32_t state = 7;
        for (auto& t : tokens)
        {
            state = state * 1664525u + 1013904223u;
            t = static_cast<int>((state >> 8) % 256);
        }
        tokens[20] = 256;
        tokens[33] = 256;
        return tokens;
    }

    // The path of part k of a model in parts, named as llama.cpp names them.
    std::string part_path(const std::string& folder, int k)
    {
        return folder + "test_runtime_qwen4-0000" + std::to_string(k) + "-of-00003.gguf";
    }

    int synthetic_qwen4(const std::string& folder, const std::string& golden)
    {
        const std::string path = folder + "test_runtime_qwen4.gguf";
        const std::string joined = folder + "test_runtime_qwen4_joined.gguf";
        const std::string cut = folder + "test_runtime_qwen4_cut.gguf";
        albireo_test::tiny_gguf_writer writer;
        const albireo_test::tiny_gguf model = writer.build_qwen4();
        const std::vector<albireo_test::tiny_gguf> parts = writer.build_qwen4_parts();
        std::vector<unsigned char> all;
        for (const auto& part : parts) all.insert(all.end(), part.bytes.begin(), part.bytes.end());
        const std::vector<unsigned char> short_of_one(all.begin(), all.end() - parts.back().bytes.size());
        bool saved = model.save(path, model.bytes) && model.save(joined, all) && model.save(cut, short_of_one);
        for (int k = 0; k < 3; ++k)
            saved = saved && model.save(part_path(folder, k + 1), parts[static_cast<size_t>(k)].bytes);
        if (!saved)
        {
            std::printf("cannot write the tiny Qwen4 in %s\n", folder.empty() ? "." : folder.c_str());
            return 2;
        }
        {
            auto file = std::make_shared<model_file>(path);
            const model_config cfg = read_model_config(*file);
            std::printf("%s\n", describe(cfg).c_str());
            const std::vector<int> tokens = qwen4_tokens();
            const long T = static_cast<long>(tokens.size()), V = cfg.vocab;
            expect(cfg.qwen4() && cfg.hybrid() && cfg.attention_layers() == 2 && cfg.layer_types == "GAGA",
                "layers of the tiny Qwen4");

            // The products on floats, so that the comparisons bear on the layers themselves.
            qk_set_exact_products(true);
            thread_pool narrow(2), wide(12);
            cpu_runtime rt(file, cfg, narrow, size_t(64) << 20, 16);
            expect(rt.kv_bytes_per_token() == 2 * 2 * 2 * 32 * 2, "bytes of the keys and values of a token");
            const std::vector<float> whole = run_whole(rt, tokens);
            if (!golden.empty())
            {
                std::vector<float> ref(static_cast<size_t>(T * V));
                std::ifstream in(golden.c_str(), std::ios::binary);
                in.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(ref.size() * sizeof(float)));
                if (!in)
                {
                    std::printf("cannot read %ld x %ld logits from %s\n", T, V, golden.c_str());
                    return 2;
                }
                const stats s = compare(ref.data(), whole.data(), T, V);
                report("Qwen4, reference", s);
                expect(s.max_abs <= 1e-3 * std::max(1.0, s.scale) && s.mean_kl < 1e-6, "Qwen4 against its reference");
                // The positions that read every position before them, and those that read the selected groups.
                const stats dense = compare(ref.data(), whole.data(), 19, V);
                report("Qwen4, positions read whole", dense);
            }
            consistency(rt, cfg, tokens, whole, true);

            // The heads of the delta nets, the tiles of the attention and the selections on twelve threads.
            cpu_runtime many(file, cfg, wide, size_t(64) << 20, 16);
            const stats w = compare(whole.data(), run_whole(many, tokens).data(), T, V);
            report("Qwen4, twelve threads", w);
            expect(w.max_abs <= 1e-4 * std::max(1.0, w.scale), "twelve threads against two");

            // Blocks of keys and values of another size, whose runs of selected positions cross them otherwise.
            cpu_runtime wide_blocks(file, cfg, narrow, size_t(64) << 20, 64);
            const stats b = compare(whole.data(), run_whole(wide_blocks, tokens).data(), T, V);
            report("Qwen4, blocks of 64 positions", b);
            expect(b.max_abs <= 1e-4 * std::max(1.0, b.scale), "blocks of 64 positions against blocks of 16");

            cpu_runtime rt8(file, cfg, narrow, size_t(64) << 20, 16, kv_format::q8);
            const stats q = compare(whole.data(), run_whole(rt8, tokens).data(), T, V);
            report("Qwen4, 8-bit keys", q);
            expect(q.mean_kl < 1e-3, "8-bit keys and values of Qwen4");

            // The model in three parts, in three files and in one, computes what the whole file computes.
            for (const std::string& first : { part_path(folder, 1), joined })
            {
                auto split = std::make_shared<model_file>(first);
                expect(split->parts() == 3 && split->tensors().size() == file->tensors().size(),
                    "the tensors of the parts of a model");
                expect(split->size() == all.size(), "the bytes of the parts of a model");
                const model_config split_cfg = read_model_config(*split);
                cpu_runtime parted(split, split_cfg, narrow, size_t(64) << 20, 16);
                const stats e = compare(whole.data(), run_whole(parted, tokens).data(), T, V);
                report(first == joined ? "Qwen4 in parts of one file" : "Qwen4 in parts of three files", e);
                expect(e.max_abs == 0.0, "a model in parts against the whole file");
            }
            bool refused = false;
            try { model_file lacking(cut); }
            catch (const std::exception&) { refused = true; }
            expect(refused, "a file that lacks the last part of its model");
            std::remove(part_path(folder, 3).c_str());
            refused = false;
            try { model_file lacking(part_path(folder, 1)); }
            catch (const std::exception&) { refused = true; }
            expect(refused, "a first part whose other parts are missing");
            qk_set_exact_products(false);
            grouped_products(many, tokens);
        }
        for (const std::string& f : { path, joined, cut, part_path(folder, 1), part_path(folder, 2) })
            std::remove(f.c_str());
        return 0;
    }

    // The tiny mixture of experts: 8 experts per layer, of which 3 answer a token.
    int synthetic_moe(const std::string& folder)
    {
        const std::string path = folder + "test_runtime_moe.gguf";
        const albireo_test::tiny_gguf model = albireo_test::tiny_gguf_writer().experts(8, 3).build();
        if (!model.save(path, model.bytes))
        {
            std::printf("cannot write %s\n", path.c_str());
            return 2;
        }
        {
            auto file = std::make_shared<model_file>(path);
            const model_config cfg = read_model_config(*file);
            std::printf("%s\n", describe(cfg).c_str());
            std::vector<int> tokens(40);
            uint32_t state = 11;
            for (auto& t : tokens)
            {
                state = state * 1664525u + 1013904223u;
                t = static_cast<int>((state >> 8) % 256);
            }
            thread_pool wide(12);
            cpu_runtime rt(file, cfg, wide, size_t(64) << 20, 16);
            // The products on floats, so that the comparisons bear on the layers themselves.
            qk_set_exact_products(true);
            consistency(rt, cfg, tokens, run_whole(rt, tokens), true);
            qk_set_exact_products(false);
            grouped_products(rt, tokens);
            expect(rt.kv_bytes_used() == 0, "every block of the mixture returned");
        }
        std::remove(path.c_str());
        return 0;
    }
}

int main(int argc, char** argv)
{
    if (argc >= 3 && std::string(argv[1]) == "qwen4-model")
    {
        const albireo_test::tiny_gguf model = albireo_test::tiny_gguf_writer().build_qwen4();
        if (!model.save(argv[2], model.bytes))
        {
            std::printf("cannot write %s\n", argv[2]);
            return 2;
        }
        for (int t : qwen4_tokens()) std::printf("%d ", t);
        std::printf("\n");
        return 0;
    }
    if (argc >= 3 && std::string(argv[1]) == "hybrid-model")
    {
        const albireo_test::tiny_gguf model = albireo_test::tiny_gguf_writer().build_hybrid();
        if (model.save(argv[2], model.bytes)) return 0;
        std::printf("cannot write %s\n", argv[2]);
        return 2;
    }
    if (argc >= 2 && std::string(argv[1]) == "synthetic")
    {
        const std::string folder = argc > 2 ? std::string(argv[2]) + "/" : std::string();
        int status = synthetic(folder);
        const std::string hybrid_golden = argc > 3 ? argv[3] : "";
        if (status == 0) status = synthetic_hybrid(folder, hybrid_golden);
        // The logits of the reference of the tiny Qwen4 lie beside those of the hybrid decoder.
        const size_t slash = hybrid_golden.find_last_of("/\\");
        const std::string qwen4_golden = hybrid_golden.empty() ? std::string()
            : hybrid_golden.substr(0, slash == std::string::npos ? 0 : slash + 1) + "qwen4.golden";
        if (status == 0) status = synthetic_qwen4(folder, qwen4_golden);
        if (status == 0) status = synthetic_moe(folder);
        if (status != 0) return status;
        if (failures)
        {
            std::printf("%d checks FAILED\n", failures);
            return 1;
        }
        std::printf("all checks passed\n");
        return 0;
    }
    if (argc < 4)
    {
        std::printf("usage: test_runtime model.gguf reference.bin [exact] id...\n");
        return 2;
    }
    int arg = 3;
    bool exact = false;
    if (std::string(argv[arg]) == "exact")
    {
        exact = true;
        ++arg;
    }
    std::vector<int> tokens;
    for (; arg < argc; ++arg) tokens.push_back(std::atoi(argv[arg]));
    const long T = static_cast<long>(tokens.size());
    // The checks cut the sequence into passes and steps, and share a block of 16 positions that a token follows.
    if (T < 17)
    {
        std::printf("test_runtime: the checks need 17 token ids at least\n");
        return 2;
    }

    auto file = std::make_shared<model_file>(argv[1]);
    const model_config cfg = read_model_config(*file);
    std::printf("%s\n", describe(cfg).c_str());
    const long V = cfg.vocab;

    std::vector<float> ref(static_cast<size_t>(T * V));
    {
        std::ifstream in(argv[2], std::ios::binary);
        in.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(ref.size() * sizeof(float)));
        if (!in)
        {
            std::printf("cannot read %ld x %ld logits from %s\n", T, V, argv[2]);
            return 2;
        }
    }

    thread_pool pool(2);
    // Small blocks, so that every sequence spans several of them.
    cpu_runtime rt(file, cfg, pool, size_t(512) << 20, 16);
    std::printf("%s\n", rt.description().c_str());
    qk_set_exact_products(exact);

    // 1. The whole sequence in one pass, against the reference.
    auto t0 = std::chrono::steady_clock::now();
    const std::vector<float> whole = run_whole(rt, tokens);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const stats s = compare(ref.data(), whole.data(), T, V);
    report(exact ? "reference (exact products)" : "reference (quantized activations)", s);
    std::printf("  one pass of %ld tokens: %.1f ms\n", T, ms);
    if (exact)
    {
        // Keys and values are stored in half precision, the only rounding left.
        expect(s.mean_kl < 1e-4, "exact distribution");
        expect(s.max_abs <= 0.1 * std::max(1.0, s.scale / 10), "exact logits");
        expect(s.top1 >= 0.99, "exact argmax");
    }
    else
    {
        // 8-bit activations, as every integer kernel of the GGUF ecosystem uses them.
        expect(s.mean_kl < 0.05, "distribution against the reference");
        expect(s.top1 >= 0.85, "argmax against the reference");
    }

    consistency(rt, cfg, tokens, whole, exact);
    // The exact products take one section each whatever the groups.
    if (!exact) grouped_products(rt, tokens);

    /*
        6. The keys and values in 8 bits against those in half precision, over the whole
           sequence: their differences stay below those of the integer products of the single
           steps (2), a few thousandths of KL on the models of the catalog.  The attentions of a
           hybrid decoder subtract the output of a head from those of the others, and their
           rounding weighs more on the result (0.007 on Olala 1.0 mini 7A1B in Q5_K_M): its bound
           is wider, and the engine keeps its keys and values in half precision by default.
    */
    if (cfg.head_dim % kv_q8_group == 0)
    {
        cpu_runtime rt8(file, cfg, pool, size_t(512) << 20, 16, kv_format::q8);
        const std::vector<float> q8 = run_whole(rt8, tokens);
        const stats d = compare(whole.data(), q8.data(), T, V);
        report("8-bit keys and values", d);
        expect(d.mean_kl < (cfg.hybrid() ? 0.02 : 0.005), "8-bit keys and values as a distribution");
        expect(d.top1 >= 0.9, "8-bit keys and values, argmax");
        expect(rt8.kv_bytes_used() == 0, "every 8-bit block returned");
    }

    if (failures)
    {
        std::printf("%d checks FAILED\n", failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
