// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the training of a session split between the service and its worker:
        test_compute <worker program> [scratch folder]
    The worker runs as a child process, its pipes the only link, as the service starts it. It
    refuses a text before the tokenizer and a tokenizer it cannot read, builds the form of the tests
    on the texts it is sent with the layout of a model built in this process, gives back a state set
    through its pipe to the last bit and the held-out loss of that state, lowers that loss as it
    trains and gives the squares of the gradients. A model that trains its parameters together
    refuses a selection of its blocks. A state the worker holds already is not sent again, a pause
    holds a request until the worker may compute again, a cancelled request fails and the next one
    succeeds, and a worker killed during a request fails it as a transient failure. A master and
    three students whose models three workers compute then run a session in memory: the loss goes
    down and every student ends with the state of the master to the last bit. The adapters of a
    container written in the scratch folder, trained through the trainable of a runner, move the
    blocks selected alone, on a worker started anew too, and the container is removed once checked.
    A command out of the protocol ends a worker with the code 2.
*/

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include <sstream>
#include <dlib/data_io/distillation_traces.h>
#include <dlib/tokenizer/bpe_tokenizer.h>

#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "../../albireo/common/platform.h"
#include "../core/channel.h"
#include "../core/dialogue.h"
#include "../core/compute.h"
#include "../core/engine_loader.h"
#include "small_container.h"
#include "../core/model.h"
#include "../core/keys.h"
#include "../core/round.h"
#include "../core/schema.h"
#include "../core/session_runner.h"
#include "../core/journal.h"
#include "../core/student_corpus.h"
#include "../core/wire.h"
#include "../core/workspace.h"
#include "worker_process.h"

using namespace albireo;
using namespace albireo::training;
using test_support::worker_process;

namespace
{
    int failures = 0;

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

    void wait_ms(int ms)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    }

    // Whether holds comes true within ms, read every 10 ms: a test waits for what the worker does, on a computer that
    // may be slow or loaded, never for a delay fixed beforehand.
    bool eventually(const std::function<bool()>& holds, int ms = 20000)
    {
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
        while (!holds())
        {
            if (std::chrono::steady_clock::now() >= until)
                return false;
            wait_ms(10);
        }
        return true;
    }

    std::string repeated(const std::string& sentence, int times)
    {
        std::string text;
        for (int k = 0; k < times; ++k)
            text += sentence;
        return text;
    }

    void one_worker(const std::string& program)
    {
        worker_process w(program);
        worker_client& c = w.client();
        w.command("run");
        const std::string text = repeated(
            "Shall I compare thee to a summer's day? Thou art more lovely and more temperate. ", 30);

        // A text before the tokenizer is what a worker started anew sees: a failure to try again once the
        // worker has the session; a tokenizer it cannot read fails for good.
        bool before_tokenizer = false;
        try { send_text(c, text); }
        catch (const worker_failure& e) { before_tokenizer = e.transient(); }
        bool unreadable = false;
        try { send_tokenizer(c, "bpe", "not a tokenizer"); }
        catch (const worker_failure& e) { unreadable = !e.transient(); }
        check(before_tokenizer && unreadable, "a text before the tokenizer and a tokenizer it cannot read are refused");
        // A tokenizer whose size claims other tokens than its merges make is refused for good: one forged with more
        // merges than it claims would only slow the encoding.
        {
            dlib::bpe_tokenizer bpe;
            bpe.train(text, 400, 0, false);
            std::ostringstream real, head;
            serialize(bpe, real);
            dlib::serialize("bpe_tokenizer_", head);
            dlib::serialize(bpe.get_vocab_size(), head);
            const std::string merges = real.str().substr(head.str().size());
            bool refused = true;
            for (const size_t claimed : {size_t(0), bpe.get_vocab_size() - 1})
            {
                std::ostringstream forged;
                dlib::serialize("bpe_tokenizer_", forged);
                dlib::serialize(claimed, forged);
                bool failed = false;
                try { send_tokenizer(c, "bpe", forged.str() + merges); }
                catch (const worker_failure& e) { failed = !e.transient(); }
                refused = refused && failed;
            }
            check(refused, "a tokenizer whose size differs from the tokens it holds is refused");
        }

        // A dialogue takes, with the tokenizer of a session, the marks of the template of the Cygnus models around
        // its turns: its role, then the text between <text> and </text>.
        {
            dlib::bpe_tokenizer bpe;
            bpe.train(text, 300, 0, false);
            std::ostringstream out;
            serialize(bpe, out);
            send_tokenizer(c, "bpe", out.str());
            const std::vector<dialogue_turn> turns = {{"question", "Shall I compare thee?"},
                {"answer", "Thou art more lovely."}};
            const long long tokens = send_text(c, encode_dialogue(turns));
            // Three marks a turn: its role, <text> and </text>.
            const long long expected = 6 + static_cast<long long>(bpe.encode(turns[0].text).size() +
                bpe.encode(turns[1].text).size());
            check(tokens == expected, "a dialogue takes the marks of the template of the Cygnus models around its "
                "turns (" + std::to_string(tokens) + " tokens, " + std::to_string(expected) + " expected)");
        }
        /*
            The probabilities of a teacher on the answers of a dialogue (0.17.0): the worker aligns them with the
            tokens of the session into chunks, the dialogue taking the tokens it takes without them; scores that do
            not write their answer give no chunk, the dialogue kept all the same. A session of bytes, which learns
            the examples, holds chunks as well, and a model trains on the chunks of its windows.
        */
        {
            dlib::bpe_tokenizer bpe;
            bpe.train(text, 300, 0, false);
            std::ostringstream out;
            serialize(bpe, out);
            send_tokenizer(c, "bpe", out.str());
            const std::string question = "Shall I compare thee to a summer's day?";
            const std::string answer = "Thou art more lovely and more temperate, rough winds do shake the buds.";
            // The teacher writes the answer in pieces of three bytes, the last one shorter.
            std::vector<int> bytes;
            std::vector<float> values;
            for (size_t at = 0; at < answer.size(); at += 3)
            {
                bytes.push_back(static_cast<int>(std::min<size_t>(3, answer.size() - at)));
                values.push_back(-0.2f);
            }
            dialogue_turn q{"question", question}, a{"answer", answer};
            const long long plain = send_text(c, encode_dialogue({q, a}));
            a.scores = encode_teacher_scores(bytes, values);
            long long chunks = -1;
            const long long scored = send_text(c, encode_dialogue({q, a}), nullptr, &chunks);
            check(scored - plain == plain && chunks > 0, "the scores of an answer give chunks, and no token (" +
                std::to_string(chunks) + " chunks, " + std::to_string(scored - plain) + " tokens for " +
                std::to_string(plain) + ")");
            std::vector<int> longer = bytes;
            longer.back() += 1;
            a.scores = encode_teacher_scores(longer, values);
            long long after = -1;
            const long long kept = send_text(c, encode_dialogue({q, a}), nullptr, &after);
            check(kept - scored == plain && after == chunks, "scores that do not write their answer give no chunk, "
                "and the dialogue is kept");

            send_tokenizer(c, "bytes", "", true);
            a.scores = encode_teacher_scores(bytes, values);
            long long held = 0;
            for (int k = 0; k < 8; ++k)
            {
                dialogue_turn qk{"question", question + " Case " + std::to_string(k) + "."};
                send_text(c, encode_dialogue({qk, a}), nullptr, &held);
            }
            training_options to;
            to.held_out = 0.25;
            remote_trainable with_chunks(c, "cygnus-test", to);
            const double first = with_chunks.train_steps(4, 4, nullptr);
            check(held > 0 && std::isfinite(first), "the examples of a session of bytes hold chunks, which a model "
                "trains on (" + std::to_string(held) + " chunks, loss " + std::to_string(first) + ")");

            /*
                The chunks of each form, against those dlib::align_token_chunks() gives on the answer alone: a document
                of bytes holds the chunks of each scored answer of a conversation behind the marks of its turns, as an
                example of bytes and of the tokenizer of the session holds those of its answer.
            */
            std::vector<long> teacher_ends;
            long at = 0;
            for (int b : bytes)
                teacher_ends.push_back(at += b);
            const auto expected_chunks = [&](const std::vector<long>& session_ends) {
                return static_cast<long long>(dlib::align_token_chunks(answer, teacher_ends, session_ends).size());
            };
            std::vector<long> byte_ends;
            for (size_t k = 1; k <= answer.size(); ++k)
                byte_ends.push_back(static_cast<long>(k));
            std::vector<long> bpe_ends;
            long bpe_at = 0;
            for (int t : bpe.encode(answer))
                bpe_ends.push_back(bpe_at += static_cast<long>(bpe.decode(t, true).size()));
            const dialogue_turn follow{"question", "And then?"};
            const std::vector<dialogue_turn> conversation = {q, a, follow, a};

            send_tokenizer(c, "bytes", "", false);
            long long held_bytes = -1;
            send_text(c, encode_dialogue(conversation), nullptr, &held_bytes);
            check(held_bytes == 2 * expected_chunks(byte_ends), "a document of bytes holds the chunks of each scored "
                "answer of a conversation (" + std::to_string(held_bytes) + " for " +
                std::to_string(2 * expected_chunks(byte_ends)) + ")");

            send_tokenizer(c, "bpe", out.str(), false);
            long long held_bpe = -1;
            send_text(c, encode_dialogue(conversation), nullptr, &held_bpe);
            check(held_bpe == 2 * expected_chunks(bpe_ends), "a document of the tokenizer of the session holds the "
                "chunks of each scored answer of a conversation (" + std::to_string(held_bpe) + " for " +
                std::to_string(2 * expected_chunks(bpe_ends)) + ")");

            send_tokenizer(c, "bpe", out.str(), true);
            long long held_example = -1;
            send_text(c, encode_dialogue({q, a}), nullptr, &held_example);
            check(held_example == expected_chunks(bpe_ends), "an example of the tokenizer of the session holds the "
                "chunks of its answer (" + std::to_string(held_example) + " for " +
                std::to_string(expected_chunks(bpe_ends)) + ")");

            /*
                The bound of the tokens of the worker counts the five bytes a token of a stream that holds chunks, two
                and a half tokens more of 16 bits: in a bound of three dialogues of bytes, three scored dialogues are
                kept without their chunks, which would not fit; in a bound of four, the first one keeps them, and
                the second one, which would take seven, finds the stream full.
            */
            dialogue_turn bare = a;
            bare.scores.clear();
            const long long one = static_cast<long long>(encode_dialogue({q, bare}).size());
            send_tokenizer(c, "bytes", "", false, 3 * one + 2);
            bool full = false;
            int kept_without = 0;
            long long chunks_without = -1;
            for (int k = 0; k < 3; ++k)
            {
                send_text(c, encode_dialogue({q, a}), &full, &chunks_without);
                kept_without += full ? 0 : 1;
            }
            send_tokenizer(c, "bytes", "", false, 4 * one);
            long long chunks_with = -1;
            bool first_full = true, second_full = false;
            send_text(c, encode_dialogue({q, a}), &first_full, &chunks_with);
            send_text(c, encode_dialogue({q, a}), &second_full);
            check(kept_without == 3 && chunks_without == 0 && !first_full && chunks_with > 0 && second_full,
                "the bound of the tokens of the worker counts the bytes of the chunks (" +
                std::to_string(kept_without) + " dialogues kept without chunks, then " + std::to_string(chunks_with) +
                " chunks and a full stream)");
        }
        /*
            A dialogue of one exchange, in a session that learns examples (D30), is an example of the template of
            the Cygnus models whose question the loss leaves out, as the trainable built here on the same example
            has it; a dialogue of another form teaches nothing there.
        */
        {
            send_tokenizer(c, "bytes", "", true);
            std::vector<supervised_tokens> examples;
            long long tokens = 0;
            for (int k = 0; k < 6; ++k)
            {
                const std::string q = "Shall I compare thee, case " + std::to_string(k) + "?", a = "Thou art lovely.";
                tokens = send_text(c, encode_dialogue({{"question", q}, {"answer", a}}));
                supervised_tokens e;
                const std::string head = std::string(1, dialogue_record) + "question" + dialogue_unit + q +
                    dialogue_record + "answer" + dialogue_unit;
                for (char ch : head)
                    e.prompt.push_back(static_cast<int>(static_cast<unsigned char>(ch)));
                for (char ch : a)
                    e.response.push_back(static_cast<int>(static_cast<unsigned char>(ch)));
                e.response.push_back(static_cast<int>(static_cast<unsigned char>(dialogue_record)));
                examples.push_back(e);
            }
            const long long more = send_text(c, encode_dialogue({{"question", "One?"}, {"answer", "Two."},
                {"question", "Three?"}}));
            training_options eo;
            eo.held_out = 0.3;
            remote_trainable remote_examples(c, "cygnus-test", eo);
            std::unique_ptr<trainable> local_examples = make_trainable("cygnus-test", std::vector<std::vector<int>>(),
                eo, examples);
            std::vector<float> start;
            local_examples->get_parameters(start);
            remote_examples.set_parameters(start);
            const double remote_loss = remote_examples.evaluation_loss();
            const double local_loss = local_examples->evaluation_loss();
            check(more == tokens && std::isfinite(local_loss) && std::abs(remote_loss - local_loss) < 1e-6,
                "a dialogue of one exchange is an example whose question the loss leaves out, and a dialogue of "
                "another form teaches nothing (" + std::to_string(remote_loss) + " in the worker, " +
                std::to_string(local_loss) + " here)");
            // Answers longer than the window of the architecture are learned across the windows they span.
            std::vector<supervised_tokens> long_answers = examples;
            for (supervised_tokens& e : long_answers)
            {
                const std::vector<int> once = e.response;
                for (int k = 0; k < 3; ++k)
                    e.response.insert(e.response.end(), once.begin(), once.end());
            }
            double long_loss = std::numeric_limits<double>::quiet_NaN();
            try
            {
                long_loss = make_trainable("cygnus-test", std::vector<std::vector<int>>(), eo,
                    long_answers)->evaluation_loss();
            }
            catch (const std::exception& e)
            {
                std::printf("     %s\n", e.what());
            }
            check(std::isfinite(long_loss), "answers longer than the window of the architecture are learned across "
                "the windows they span");
            /*
                A conversation of two exchanges (D18) is an example of its last answer, the turns before it in the
                prompt behind their marks, as the trainable built here on the same example has it.
            */
            send_tokenizer(c, "bytes", "", true);
            std::vector<supervised_tokens> conversations;
            for (int k = 0; k < 6; ++k)
            {
                const std::string q = "Shall I compare thee, case " + std::to_string(k) + "?", a = "Thou art lovely.",
                    follow = "And what else?", last = "More temperate.";
                send_text(c, encode_dialogue({{"question", q}, {"answer", a}, {"question", follow}, {"answer", last}}));
                supervised_tokens e;
                const std::string head = std::string(1, dialogue_record) + "question" + dialogue_unit + q +
                    dialogue_record + "answer" + dialogue_unit + a + dialogue_record + "question" + dialogue_unit +
                    follow + dialogue_record + "answer" + dialogue_unit;
                for (char ch : head)
                    e.prompt.push_back(static_cast<int>(static_cast<unsigned char>(ch)));
                for (char ch : last)
                    e.response.push_back(static_cast<int>(static_cast<unsigned char>(ch)));
                e.response.push_back(static_cast<int>(static_cast<unsigned char>(dialogue_record)));
                conversations.push_back(e);
            }
            remote_trainable remote_conversations(c, "cygnus-test", eo);
            std::unique_ptr<trainable> local_conversations = make_trainable("cygnus-test",
                std::vector<std::vector<int>>(), eo, conversations);
            std::vector<float> from;
            local_conversations->get_parameters(from);
            remote_conversations.set_parameters(from);
            const double remote_conversation = remote_conversations.evaluation_loss();
            const double local_conversation = local_conversations->evaluation_loss();
            check(std::isfinite(local_conversation) && std::abs(remote_conversation - local_conversation) < 1e-6,
                "a conversation of two exchanges is an example of its last answer, the turns before it in the prompt "
                "(" + std::to_string(remote_conversation) + " in the worker, " + std::to_string(local_conversation) +
                " here)");
        }
        send_tokenizer(c, "bytes", "");
        check(send_text(c, text) == static_cast<long long>(text.size()), "the worker keeps a token per byte of a text");
        training_options o;
        o.learning_rate = 3e-3;
        remote_trainable remote(c, "cygnus-test", o);
        auto local = make_trainable("cygnus-test", std::vector<std::vector<int>>(1, bytes_of(text)), o);
        check(remote.layout() == local->layout() && remote.tokens_per_step() == local->tokens_per_step(),
            "the worker builds the layout of a model built here");

        std::vector<float> state, back;
        local->get_parameters(state);
        remote.set_parameters(state);
        remote.get_parameters(back);
        check(back == state, "a state set through the pipe comes back to the last bit");
        const double before = remote.evaluation_loss();
        const double here = local->evaluation_loss();
        /*
            The engine for every processor computes with the functions of dlib for every processor, where this program
            takes those of its library for AVX2 on a processor that has them (avx2::is_available()): the two losses
            differ by the rounding of those functions.
        */
        std::printf("     held-out loss %.6f in the worker, %.6f here\n", before, here);
        check(std::abs(before - here) < 1e-5 * std::max(1.0, std::abs(here)),
            "the worker gives the held-out loss of that state");

        const unsigned long long sent = w.sent();
        remote.set_parameters(back);
        check(w.sent() == sent, "a state the worker holds already is not sent again");

        std::vector<float> squares(state.size(), 0.0f);
        const double last = remote.train_steps(60, 20, &squares);
        const double after = remote.evaluation_loss();
        double total = 0;
        for (float v : squares)
            total += v;
        std::printf("     held-out loss %.4f -> %.4f, last training loss %.4f\n", before, after, last);
        check(std::isfinite(last) && after < 0.7 * before, "the held-out loss goes down as the worker trains");
        check(total > 0, "the worker gives the squares of the gradients of its steps");
        // A selection of blocks reaches the worker with every training: a model that trains its parameters together
        // refuses one that leaves a block out, and the worker trains on (selected_blocks() checks the adapters).
        {
            std::vector<bool> some(remote.layout().num_blocks(), true);
            some[0] = false;
            bool refused = false;
            try
            {
                remote.select_blocks(some);
                remote.train_steps(1, 1, nullptr);
            }
            catch (const std::exception&) { refused = true; }
            remote.select_blocks(std::vector<bool>());
            const double again = remote.train_steps(1, 1, nullptr);
            check(refused && std::isfinite(again), "a model that trains its parameters together refuses a selection "
                "of its blocks, and its worker trains on");
        }

        /*
            At a lower intensity, the worker pauses between its steps, three times as long as a step took at a
            quarter of its intensity. A processor that lowers its frequency while the worker rests lengthens the
            steps that follow, by half or more on a laptop: the bounds hold the pause, from two and a half to
            sixteen times the time at full intensity, rather than the length of a step.
        */
        const auto timed = [&](double intensity) {
            json m = json::object();
            m["type"] = "run";
            m["intensity"] = intensity;
            w.send(std::vector<std::string>(1, m.dump()));
            const auto t0 = std::chrono::steady_clock::now();
            remote.train_steps(20, 20, nullptr);
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        const double full = timed(1.0);
        const double quarter = timed(0.25);
        timed(1.0);
        std::printf("     20 steps in %.3f s at full intensity, %.3f s at a quarter\n", full, quarter);
        check(quarter > 2.5 * full && quarter < 16 * full + 1,
            "at a quarter of its intensity the worker pauses three times as long as its steps take");

        // A pause holds the request in progress until the worker may compute again.
        w.command("pause");
        std::atomic<bool> done(false);
        std::thread held([&] { remote.train_steps(1, 1, nullptr); done = true; });
        wait_ms(1500);
        const bool waited = !done;
        w.command("run");
        held.join();
        check(waited && done, "a pause holds a request until the worker may compute again");

        // A cancelled request fails as a transient failure, and the next one succeeds. The request reaches the worker,
        // where the pause holds it, before its client acts on it.
        w.command("pause");
        std::atomic<bool> cancelled(false);
        unsigned long long sent_before = w.sent();
        std::thread stopped([&] {
            try { remote.train_steps(1, 1, nullptr); }
            catch (const worker_failure& e) { cancelled = e.transient(); }
        });
        eventually([&] { return w.sent() > sent_before; });
        wait_ms(200);
        c.cancel();
        stopped.join();
        w.command("run");
        bool next = false;
        try { next = std::isfinite(remote.train_steps(1, 1, nullptr)); }
        catch (const std::exception&) {}
        check(cancelled && next, "a cancelled request fails and the next one succeeds");

        // A request received while another one runs is refused for a retry, and the worker serves the next.
        w.command("pause");
        sent_before = w.sent();
        std::thread running([&] {
            try { remote.train_steps(1, 1, nullptr); }
            catch (const worker_failure&) {}
        });
        eventually([&] { return w.sent() > sent_before; });
        wait_ms(200);
        json extra = json::object();
        extra["type"] = "evaluate";
        extra["id"] = 999999;
        w.send(std::vector<std::string>(1, extra.dump()));
        const bool busy = eventually([&] { return w.stray("busy"); });
        c.cancel();
        running.join();
        w.command("run");
        bool served = false;
        try { served = std::isfinite(remote.evaluation_loss()); }
        catch (const std::exception&) {}
        check(busy && served,
            "a request received while another runs is refused for a retry and the worker serves the next");

        // A request its client abandons is cancelled in the worker, which answers it to no one and serves the next.
        w.command("pause");
        std::atomic<bool> abandoned(false);
        const size_t cancelled_before = w.strays("cancelled");
        sent_before = w.sent();
        std::thread left([&] {
            try { remote.train_steps(1, 1, nullptr); }
            catch (const worker_failure& e) { abandoned = e.transient(); }
        });
        eventually([&] { return w.sent() > sent_before; });
        wait_ms(200);
        c.abandon("abandoned by the test");
        left.join();
        const bool cancelled_there = eventually([&] { return w.strays("cancelled") > cancelled_before; });
        c.reset();
        w.command("run");
        // A request refused while the worker ends the one it cancelled is tried again, 20 s at most.
        bool next_served = false;
        const auto serve_until = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (!next_served && std::chrono::steady_clock::now() < serve_until)
        {
            try { next_served = std::isfinite(remote.evaluation_loss()); }
            catch (const worker_failure& e)
            {
                if (!e.transient())
                    break;
                wait_ms(50);
            }
        }
        check(abandoned && cancelled_there && next_served,
            "an abandoned request is cancelled in the worker, which serves the next (abandoned " +
            std::to_string(abandoned ? 1 : 0) + ", cancelled " + std::to_string(cancelled_there ? 1 : 0) +
            ", served " + std::to_string(next_served ? 1 : 0) + ")");

        // A worker killed during a request fails it as a transient failure.
        w.command("pause");
        std::atomic<bool> lost(false);
        std::thread killed([&] {
            try { remote.train_steps(1, 1, nullptr); }
            catch (const worker_failure& e) { lost = e.transient(); }
        });
        wait_ms(500);
        w.kill_now();
        killed.join();
        bool later = false;
        try { remote.evaluation_loss(); }
        catch (const worker_failure& e) { later = e.transient(); }
        check(lost && later && w.wait() == -1,
            "a worker killed during a request fails it and the next as transient failures");
    }

    // The tokenizer a master trains at the vocabulary of the dense form of Cygnus, on dialogues of a distillation
    // and a text: the worker loads that form with it and trains one step, whose loss and held-out loss are finite.
    void tokenizer_of_a_session(const std::string& program)
    {
        worker_process w(program);
        worker_client& c = w.client();
        w.command("run");
        // Words drawn in a varied order, so that the tokenizer cannot fold the text into a few tokens.
        const char* const words[] = {"summer", "day", "lovely", "temperate", "rough", "winds", "shake", "darling",
            "buds", "May", "lease", "short", "date", "eye", "heaven", "shines", "gold", "complexion", "dimmed",
            "fair", "declines", "chance", "nature", "course", "untrimmed", "eternal", "fade", "possession", "death",
            "brag", "wanderest", "shade", "lines", "time", "growest", "men", "breathe", "eyes", "see", "lives",
            "gives", "life", "thee", "compare", "art", "more", "and", "the", "of", "to"};
        std::mt19937 draw(5);
        std::string text;
        while (text.size() < (24u << 10))
        {
            text += words[draw() % (sizeof(words) / sizeof(words[0]))];
            text += draw() % 9 == 0 ? ".\n" : " ";
        }
        std::vector<std::string> documents;
        for (int k = 0; k < 24; ++k)
            documents.push_back(encode_dialogue({{"question", "What does the poem say, part " + std::to_string(k) +
                "?"}, {"answer", text.substr(static_cast<size_t>(k) * 97, 600)}}));
        documents.push_back(text);
        std::string all;
        for (const std::string& d : documents)
            all += plain_text(d) + "\n";
        const architecture* dense = find_architecture("cygnus-s");
        dlib::bpe_tokenizer bpe;
        bpe.train(all, static_cast<size_t>(dense->vocabulary), 0, false);
        std::ostringstream out;
        serialize(bpe, out);
        send_tokenizer(c, "bpe", out.str());
        long long tokens = 0;
        for (const std::string& d : documents)
            tokens = send_text(c, d);
        training_options o;
        o.batch = 1;
        o.learning_rate = 1e-3;
        remote_trainable remote(c, "cygnus-s", o);
        const double loss = remote.train_step(nullptr);
        const double held = remote.evaluation_loss();
        check(tokens > 2 * dense->window && std::isfinite(loss) && loss > 0 && std::isfinite(held) && held > 0 &&
              remote.layout().size() == parameter_count("cygnus-s"),
            "the worker trains the dense form of Cygnus with the tokenizer of a session on dialogues (" +
            std::to_string(tokens) + " tokens, loss " + std::to_string(loss) + ")");
    }

    void session(const std::string& program)
    {
        const char* const sentences[3] = {
            "Shall I compare thee to a summer's day? Thou art more lovely and more temperate. ",
            "Let me not to the marriage of true minds admit impediments. Love is not love which alters. ",
            "My mistress' eyes are nothing like the sun; coral is far more red than her lips' red. "
        };
        training_options o;
        o.learning_rate = 3e-3;
        std::vector<std::unique_ptr<worker_process>> workers;
        std::vector<std::unique_ptr<remote_trainable>> models;
        for (int k = 0; k < 3; ++k)
        {
            workers.emplace_back(new worker_process(program));
            workers.back()->command("run");
            send_tokenizer(workers.back()->client(), "bytes", "");
            send_text(workers.back()->client(), repeated(sentences[k], 30));
            o.seed = 11 + k;
            models.emplace_back(new remote_trainable(workers.back()->client(), "cygnus-test", o));
        }
        std::vector<float> initial;
        o.seed = 99;
        auto seed_model = make_trainable("cygnus-test",
            std::vector<std::vector<int>>(1, bytes_of(repeated(sentences[0], 30))), o);
        seed_model->get_parameters(initial);

        memory_relay relay;
        const std::string id = new_identifier();
        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 6;
        settings.rounds = 8;
        // The session runs its rounds to the end.
        settings.stop.plateau_rounds = 0;
        settings.stop.rejected_rounds = 0;
        settings.stop.divergence_rounds = 0;
        settings.stop.empty_days = 0;
        settings.stop.quorum_days = 0;
        student_privacy privacy;
        privacy.local_data = false;
        master_engine master(relay, id, seed_model->layout(), initial, settings);
        std::vector<std::unique_ptr<student_engine>> students;
        for (int k = 0; k < 3; ++k)
        {
            students.emplace_back(new student_engine(relay, id, master.sign_public(), master.agree_public(),
                *models[static_cast<size_t>(k)], settings, privacy, 5 + k));
            master.admit(students.back()->sign_public(), students.back()->agree_public());
        }
        long long now = 1000;
        for (int iteration = 0; iteration < 100000 && !master.finished(); ++iteration)
        {
            bool moved = master.step(now);
            for (auto& s : students)
                moved = s->step(now) || moved;
            if (!moved)
                now += 60;
        }
        check(master.finished(), "a session whose students the workers compute reaches its last round");
        bool same = true;
        size_t refused = master.refusals().size();
        for (auto& s : students)
        {
            same = same && s->state() == master.state();
            refused += s->refusals().size();
        }
        const auto& h = master.history();
        const double first = h.empty() ? 0 : h.front().loss;
        const double last = h.empty() ? 0 : h.back().loss;
        std::printf("     loss at the state of the rounds %.4f -> %.4f, %zu refusals\n", first, last, refused);
        check(same && refused == 0, "every student ends with the state of the master to the last bit");
        check(h.size() == static_cast<size_t>(settings.rounds) && last < first, "the loss goes down over the rounds");
    }

    // A worker the test can kill and start again, as the service does, with one client and the
    // generation the session sees.
    struct restartable_worker
    {
        explicit restartable_worker(const std::string& p)
            : program(p), client([this](const std::vector<std::string>& frames) {
                  std::lock_guard<std::mutex> lock(m);
                  return process != nullptr && process->send(frames);
              })
        {
        }

        ~restartable_worker()
        {
            std::lock_guard<std::mutex> lock(m);
            process.reset();
        }

        void start()
        {
            std::lock_guard<std::mutex> lock(m);
            process.reset(new worker_process(program, &client));
            process->command("run");
            client.reset();
            ++generation;
        }

        // The reader of the killed process has abandoned the client once this returns.
        void kill()
        {
            worker_process* p = nullptr;
            {
                std::lock_guard<std::mutex> lock(m);
                p = process.get();
            }
            p->kill_now();
            p->wait();
        }

        // The client outlives the process, whose reader still hands it over the end of the worker.
        std::string program;
        std::mutex m;
        worker_client client;
        std::unique_ptr<worker_process> process;
        std::atomic<unsigned long> generation{0};
    };

    void reload_between_requests(const std::string& program)
    {
        // A worker started anew between two requests of a round holds a model of its own: the call that
        // needs the parameters fails for a retry until they are set again.
        restartable_worker w(program);
        w.start();
        const std::string text = repeated(
            "Shall I compare thee to a summer's day? Thou art more lovely and more temperate. ", 30);
        training_options o;
        worker_trainable t(w.client, w.generation, [text](worker_client& c) {
            send_tokenizer(c, "bytes", std::string());
            send_text(c, text);
        }, "cygnus-test", o);
        auto local = make_trainable("cygnus-test", std::vector<std::vector<int>>(1, bytes_of(text)), o);
        std::vector<float> state;
        local->get_parameters(state);
        t.set_parameters(state);
        t.train_steps(2, 1, nullptr);
        w.kill();
        w.start();
        bool refused = false;
        std::vector<float> after;
        try { t.get_parameters(after); }
        catch (const worker_failure& e) { refused = e.transient(); }
        t.set_parameters(state);
        std::vector<float> back;
        t.get_parameters(back);
        check(refused && back == state,
            "a worker started anew between two requests gives no parameters before they are set again");
    }

    void additions_between_rounds(const std::string& program)
    {
        /*
            The texts added to the corpus while a round computes reach the worker before the next round (0.11.0),
            the round under way keeping its own, and a text that leaves the corpus feeds the worker again at the next
            call, the round taken again from its state.
        */
        restartable_worker w(program);
        w.start();
        const std::string text = repeated(
            "Shall I compare thee to a summer's day? Thou art more lovely and more temperate. ", 30);
        std::atomic<unsigned long> revision{0}, additions{0};
        std::atomic<int> feeds{0};
        training_options o;
        worker_trainable t(w.client, w.generation, [text, &feeds](worker_client& c) {
            send_tokenizer(c, "bytes", std::string());
            send_text(c, text);
            ++feeds;
        }, "cygnus-test", o, [&revision] { return revision.load(); }, nullptr,
            [&additions] { return additions.load(); });
        auto local = make_trainable("cygnus-test", std::vector<std::vector<int>>(1, bytes_of(text)), o);
        std::vector<float> state;
        local->get_parameters(state);
        t.begin_computation();
        t.set_parameters(state);
        t.train_steps(2, 1, nullptr);
        ++additions;
        std::vector<float> trained;
        t.get_parameters(trained);
        const bool kept = feeds == 1 && trained != state;
        t.begin_computation();
        t.set_parameters(state);
        const bool taken = feeds == 2;
        t.begin_computation();
        t.set_parameters(state);
        const bool once = feeds == 2;
        t.train_steps(1, 1, nullptr);
        ++revision;
        bool refused = false;
        std::vector<float> after;
        try { t.get_parameters(after); }
        catch (const worker_failure& e) { refused = e.transient(); }
        check(kept && taken && once && refused && feeds == 3,
            "texts added during a round reach the worker before the next round alone, and a text that leaves feeds it "
            "at the next call (" + std::to_string(feeds.load()) + " feeds)");
    }

    void appends_and_slices(const std::string& program)
    {
        /*
            The bound of the tokens of the worker (0.15.0): a text beyond it is not kept and the answer says so; the
            texts an inventory adds reach a model of the component without feeding it anew, and a corpus beyond the
            bound comes a slice at a time: the steps tell the tokens they train, and the runner moves to the next
            slice once the corpus says the count reached it.
        */
        restartable_worker w(program);
        w.start();
        const std::string text = repeated("Shall I compare thee to a summer's day? ", 25);
        bool full_first = true, full_fourth = false;
        long long held = 0;
        {
            worker_client& c = w.client;
            send_tokenizer(c, "bytes", std::string(), false, 3 * static_cast<long long>(text.size()));
            for (int k = 0; k < 3; ++k)
                held = send_text(c, text, &full_first);
            send_text(c, text, &full_fourth);
        }
        check(!full_first && full_fourth && held == 3 * static_cast<long long>(text.size()),
            "a text beyond the bound of the tokens of the worker is not kept, and its answer says so");
        std::atomic<unsigned long> additions{0};
        std::atomic<int> feeds{0}, appends{0}, nexts{0};
        std::atomic<bool> done{false};
        double told = 0;
        training_options o;
        worker_trainable t(w.client, w.generation, [text, &feeds](worker_client& c) {
            send_tokenizer(c, "bytes", std::string());
            send_text(c, text);
            ++feeds;
        }, "cygnus-test", o, nullptr, nullptr, [&additions] { return additions.load(); },
            [text, &appends](worker_client& c) {
                send_text(c, repeated("But thy eternal summer shall not fade. ", 20));
                ++appends;
                return true;
            }, [&done] { return done.load(); }, [&nexts, &done] { ++nexts; done = false; },
            [&told](double tokens) { told += tokens; });
        auto local = make_trainable("cygnus-test", std::vector<std::vector<int>>(1, bytes_of(text)), o);
        std::vector<float> state;
        local->get_parameters(state);
        t.begin_computation();
        t.set_parameters(state);
        t.train_steps(2, 1, nullptr);
        ++additions;
        t.begin_computation();
        std::vector<float> trained;
        t.get_parameters(trained);
        t.train_steps(1, 1, nullptr);
        const bool appended = feeds == 1 && appends == 1 && trained != state;
        // Three steps of a window each told; a slice the rounds trained over: the next round feeds the next one.
        const bool counted = told == 3 * t.tokens_per_step() && nexts == 0;
        done = true;
        t.begin_computation();
        t.set_parameters(state);
        check(appended && counted && nexts == 1 && feeds == 2, "the texts an inventory adds grow the corpus of the "
            "model of the worker without a new feed, and a slice the rounds trained over gives way to the next (" +
            std::to_string(feeds.load()) + " feeds, " + std::to_string(appends.load()) + " appends)");
    }

    void write_bytes(const std::string& path, const std::string& data)
    {
        std::ofstream out(path, std::ios::binary);
        out << data;
    }

    void corpus_slices(const std::string& program, const std::string& work)
    {
        /*
            The slices of a corpus beyond the bound of the worker (0.15.0): a feed gives the documents in the order of
            their names from the first one of the current slice, the same slice again until the rounds move on, the
            next slice beginning where the last feed stopped, which the journal keeps for a start of the service; a
            first document that the bound alone cannot hold is passed by, and a document read again since it was
            given feeds the worker anew.
        */
        const std::string root = join_path(work, "slices"), wsroot = join_path(work, "slices-ws");
        make_dirs(root);
        const auto text_of = [](int n, size_t bytes) {
            std::string t;
            while (t.size() < bytes)
                t += "Document " + std::to_string(n) + " tells something of its own, line after line.\n";
            return t;
        };
        // Six documents of about 300 to 800 bytes; a byte is a token for cygnus-test.
        for (int n = 0; n < 6; ++n)
            write_bytes(join_path(root, "d" + std::to_string(n) + ".txt"),
                text_of(n, 300 + 100 * static_cast<size_t>(n)));
        const std::string install = to_hex(random_bytes(16));
        workspace::create(wsroot, install);
        journal j(join_path(work, "slices-state/training.db"));
        workspace ws(wsroot, install, j, 64 << 20);
        const std::string session = new_identifier(), secret = random_bytes(32);
        local_policy local;
        local.pseudonymize = false;
        const master_rules rules;
        const effective_policy policy = intersect(local, rules);
        const auto walk = [&](const corpus_builder::visitor& visit) {
            inventory_scope scope;
            scope.roots = {root};
            walk_inventory(scope, policy, now_unix(), visit);
        };
        const corpus_builder::reader read = [](const file_facts& f) {
            std::string bytes;
            read_file(f.path, bytes);
            return extract_text(bytes, family_of(f.path));
        };
        std::unique_ptr<student_corpus> corpus(new student_corpus(j, ws, session, secret, local, rules));
        corpus->update(walk, now_unix(), read, nullptr);
        restartable_worker w(program);
        w.start();
        // The corpus files in the order of their names, and the run of them that each slice gives from a start.
        std::vector<std::string> files = corpus->corpus_files();
        std::sort(files.begin(), files.end());
        const auto starts_at = [&](const std::vector<std::string>& given) {
            // The first file of a slice: the file of the run whose predecessor in the cycle is not given.
            for (size_t k = 0; k < files.size(); ++k)
                if (std::binary_search(given.begin(), given.end(), files[k]) &&
                        !std::binary_search(given.begin(), given.end(), files[(k + files.size() - 1) % files.size()]))
                    return k;
            return files.size();
        };
        // A bound of about two documents of the six.
        corpus->set_token_budget(1200);
        corpus->feed(w.client, "cygnus-test");
        const std::vector<std::string> first = corpus->given_files();
        corpus->feed(w.client, "cygnus-test");
        const bool same = corpus->sliced() && !first.empty() && corpus->given_files() == first &&
            starts_at(first) == 0;
        // Each next slice begins at the file after the last one the slice before gave, round the corpus.
        std::vector<std::string> before = first;
        std::set<std::string> covered(first.begin(), first.end());
        bool follows = true;
        for (int k = 0; k < 6; ++k)
        {
            const size_t end = (starts_at(before) + before.size()) % files.size();
            corpus->next_slice();
            corpus->feed(w.client, "cygnus-test");
            const std::vector<std::string> now = corpus->given_files();
            follows = follows && !now.empty() && starts_at(now) == end;
            covered.insert(now.begin(), now.end());
            before = now;
        }
        // The tokens the rounds train count for the slice the worker holds, a count the journal keeps.
        corpus->count_trained(300);
        corpus->count_trained(200);
        bool counted = corpus->slice_trained() == 500 && !corpus->slice_done();
        // A start of the service takes the slice it left, with the count of its tokens.
        corpus.reset(new student_corpus(j, ws, session, secret, local, rules));
        corpus->update(walk, now_unix(), read, nullptr);
        corpus->set_token_budget(1200);
        corpus->feed(w.client, "cygnus-test");
        const bool kept = corpus->given_files() == before;
        counted = counted && corpus->slice_trained() == 500;
        corpus->count_trained(static_cast<double>(corpus->slice_tokens()));
        counted = counted && corpus->slice_done();
        corpus->next_slice();
        counted = counted && corpus->slice_trained() == 0 && !corpus->slice_done();
        check(same && follows && covered.size() == files.size() && kept, "a corpus beyond the bound of the worker "
            "comes a slice at a time, the same one until the rounds move on, each next one from where the last "
            "stopped, round the corpus, and a start of the service takes the slice it left");
        // A first document that the bound alone cannot hold is passed by.
        write_bytes(join_path(root, "a-large.txt"), text_of(9, 5000));
        corpus->update(walk, now_unix(), read, nullptr);
        files = corpus->corpus_files();
        std::sort(files.begin(), files.end());
        corpus->set_token_budget(1200);
        bool passed_by = true;
        for (size_t k = 0; k < files.size() && passed_by; ++k)
        {
            corpus->next_slice();
            corpus->feed(w.client, "cygnus-test");
            const std::vector<std::string> now = corpus->given_files();
            passed_by = !now.empty() && corpus->slice_tokens() <= 1200;
        }
        corpus->count_trained(250);
        bool anew = corpus->slice_trained() == 250;
        std::remove(join_path(root, "a-large.txt").c_str());
        // Without bound: a document added goes by an append, a document read again since it was given does not.
        corpus->update(walk, now_unix(), read, nullptr);
        corpus->set_token_budget(0);
        corpus->feed(w.client, "cygnus-test");
        // A corpus that fits the bound counts no token for a slice, and its feed sets the count back to 0.
        anew = anew && corpus->slice_trained() == 0;
        corpus->count_trained(100);
        anew = anew && corpus->slice_trained() == 0 && !corpus->slice_done();
        check(counted && anew, "the tokens the rounds train count for the slice the worker holds, across a start of "
            "the service, anew at the next slice and once the corpus fits the bound");
        write_bytes(join_path(root, "e-added.txt"), text_of(7, 400));
        corpus->update(walk, now_unix(), read, nullptr);
        const size_t held_before = corpus->given_files().size();
        const bool appended = corpus->append(w.client) && corpus->given_files().size() == held_before + 1 &&
            !corpus->sliced();
        // Another size, the walk telling the change within the second of the former writing.
        write_bytes(join_path(root, "d2.txt"), text_of(8, 900));
        corpus->update(walk, now_unix(), read, nullptr);
        const bool changed = !corpus->append(w.client);
        check(passed_by && appended && changed, std::string("a document larger than the bound is passed by, and a "
            "document read again since it was given feeds the worker anew rather than by an append") +
            (passed_by && appended && changed ? "" : std::string(" (failed:") + (passed_by ? "" : " passed by") +
            (appended ? "" : " appended") + (changed ? "" : " changed") + ")"));
        /*
            A document passed by stays out of the appends, which add the documents after it all the same: the other
            documents, about 4,500 bytes with the one added, fit a bound of 6,000 once the slice begins at the
            document of 9,000 bytes, passed by.
        */
        write_bytes(join_path(root, "a-huge.txt"), text_of(11, 9000));
        corpus->update(walk, now_unix(), read, nullptr);
        corpus->set_token_budget(6000);
        corpus->feed(w.client, "cygnus-test");
        for (int k = 0; k < 3 && corpus->sliced(); ++k)
        {
            corpus->next_slice();
            corpus->feed(w.client, "cygnus-test");
        }
        const bool whole = !corpus->sliced();
        write_bytes(join_path(root, "e-second.txt"), text_of(10, 300));
        corpus->update(walk, now_unix(), read, nullptr);
        const size_t held = corpus->given_files().size();
        const bool after = corpus->append(w.client) && corpus->given_files().size() == held + 1 && !corpus->sliced();
        /*
            A feed that fails tells nothing of a former feed as held, and keeps the count of the slice it gives
            again: before it reaches the worker, and at its first request to a worker killed between two feeds in
            slices.
        */
        corpus->set_token_budget(1200);
        corpus->feed(w.client, "cygnus-test");
        corpus->count_trained(400);
        bool forgotten = corpus->sliced() && corpus->slice_tokens() > 0 && !corpus->given_files().empty();
        // A feed that fails before it reaches the worker forgets the former one all the same.
        bool early = false;
        try
        {
            corpus->feed(w.client, "no-such-architecture");
        }
        catch (const worker_failure&)
        {
            early = corpus->given_files().empty() && !corpus->sliced() && !corpus->slice_done() &&
                corpus->slice_trained() == 400;
        }
        corpus->feed(w.client, "cygnus-test");
        forgotten = forgotten && early && corpus->sliced();
        w.kill();
        try
        {
            corpus->feed(w.client, "cygnus-test");
            forgotten = false;
        }
        catch (const worker_failure&)
        {
        }
        forgotten = forgotten && corpus->given_files().empty() && !corpus->sliced() && corpus->slice_tokens() == 0 &&
            !corpus->append(w.client) && corpus->slice_trained() == 400 && !corpus->slice_done();
        w.start();
        // A corpus whose every document passes the bound trains nothing, and the feed says why.
        corpus->set_token_budget(100);
        bool refused = false;
        try
        {
            corpus->feed(w.client, "cygnus-test");
        }
        catch (const worker_failure& e)
        {
            refused = std::string(e.what()).find("every document") != std::string::npos;
        }
        // Nothing of the former feed stays told as held, and no append follows a refused feed.
        refused = refused && corpus->given_files().empty() && !corpus->sliced() && corpus->slice_tokens() == 0 &&
            !corpus->append(w.client);
        check(whole && after && forgotten && refused, std::string("a document passed by stays out of the appends, "
            "which add the documents after it, a feed that fails tells nothing of a former one as held and keeps the "
            "count of its slice, and a corpus whose every document passes the bound feeds nothing") +
            (whole && after && forgotten && refused ? "" : std::string(" (failed:") + (whole ? "" : " whole") +
            (after ? "" : " after") +
            (forgotten ? "" : " forgotten") + (refused ? "" : " refused") + ")"));
    }

    void corpus_chunks(const std::string& program, const std::string& work)
    {
        /*
            The chunks of the probabilities of the teachers the worker holds once a feed of the dialogues of a student
            or of the share of its master went whole (0.18.0), which the events of the student tell: none for
            dialogues without scores, and none once a later feed fails, the count going to 0 as each feed starts.
        */
        const std::string wsroot = join_path(work, "chunks-ws");
        const std::string install = to_hex(random_bytes(16));
        workspace::create(wsroot, install);
        journal j(join_path(work, "chunks-state/training.db"));
        workspace ws(wsroot, install, j, 64 << 20);
        master_rules rules;
        rules.generated = true;
        const std::string answer = "Thou art more lovely and more temperate: rough winds do shake the darling buds.";
        std::vector<int> bytes;
        std::vector<float> values;
        for (size_t at = 0; at < answer.size(); at += 4)
        {
            bytes.push_back(static_cast<int>(std::min<size_t>(4, answer.size() - at)));
            values.push_back(-0.5f);
        }
        long long after_failure = -1;
        const auto fed_chunks = [&](bool scored, bool share) {
            master_rules these = rules;
            these.master_data = share;
            std::unique_ptr<student_corpus> corpus(new student_corpus(j, ws, new_identifier(), random_bytes(32),
                local_policy(), these));
            std::vector<std::string> dialogues;
            for (int k = 0; k < 3; ++k)
            {
                dialogue_turn q{"question", "Shall I compare thee to a summer's day, case " + std::to_string(k) + "?"};
                dialogue_turn a{"answer", answer};
                if (scored)
                    a.scores = encode_teacher_scores(bytes, values);
                dialogues.push_back(encode_dialogue({q, a}));
            }
            if (share)
                corpus->set_master_data(std::make_shared<const std::vector<std::string>>(dialogues));
            else
                corpus->dialogues()->add(dialogues, "0123456789abcdef");
            restartable_worker w(program);
            w.start();
            corpus->feed(w.client, "cygnus-test");
            const long long held = corpus->fed_chunks();
            if (scored && !share)
            {
                try
                {
                    corpus->feed(w.client, "no-such-architecture");
                }
                catch (const worker_failure&)
                {
                    after_failure = corpus->fed_chunks();
                }
            }
            return held;
        };
        const long long with = fed_chunks(true, false), without = fed_chunks(false, false),
            shared = fed_chunks(true, true);
        check(with > 0 && without == 0 && shared == with && after_failure == 0, "a feed of the dialogues of a student "
            "or of the share of its master keeps the chunks its worker holds (" + std::to_string(with) + " for three "
            "scored answers, " + std::to_string(shared) + " from a share, " + std::to_string(without) +
            " without scores, " + std::to_string(after_failure) + " after a feed that fails at its start)");
    }

    void runners(const std::string& program)
    {
        const char* const sentences[2] = {
            "Shall I compare thee to a summer's day? Thou art more lovely and more temperate. ",
            "Let me not to the marriage of true minds admit impediments. Love is not love which alters. "
        };
        memory_relay relay;
        const std::string id = new_identifier();
        session_settings settings;
        settings.uplink.bits = 8;
        settings.uplink.keep_fraction = 1;
        settings.downlink.bits = 8;
        settings.downlink.keep_fraction = 1;
        settings.inner_steps = 4;
        settings.rounds = 6;
        settings.min_students = 2;
        // The clock of the session runs 1500 times faster than the computation: rounds of six hours of that
        // clock leave a worker slowed down (sanitizers, a loaded computer) the time of its steps, and the
        // session ends on its rounds alone.
        settings.round_seconds = 6 * 3600;
        settings.stop.plateau_rounds = 0;
        settings.stop.rejected_rounds = 0;
        settings.stop.divergence_rounds = 0;
        settings.stop.empty_days = 0;
        settings.stop.quorum_days = 0;
        training_options o;
        o.learning_rate = 3e-3;
        auto seed_model = make_trainable("cygnus-test",
            std::vector<std::vector<int>>(1, bytes_of(repeated(sentences[0], 30))), o);
        std::vector<float> initial;
        seed_model->get_parameters(initial);
        master_engine master(relay, id, seed_model->layout(), initial, settings);
        std::atomic<long long> now(1000);

        std::vector<std::unique_ptr<restartable_worker>> workers;
        std::vector<std::unique_ptr<student_runner>> students;
        std::atomic<int> feeds(0);
        for (int k = 0; k < 2; ++k)
        {
            workers.emplace_back(new restartable_worker(program));
            workers.back()->start();
            student_session s;
            s.session = id;
            s.master_sign_der = master.sign_public();
            s.master_agree_der = master.agree_public();
            s.settings = settings;
            s.privacy.local_data = false;
            s.architecture = "cygnus-test";
            s.training = o;
            s.training.seed = 21 + k;
            s.seed = 31 + k;
            s.poll_seconds = 0.02;
            s.retry_seconds = 0.05;
            const std::string text = repeated(sentences[k], 30);
            students.emplace_back(new student_runner(relay, workers.back()->client, workers.back()->generation,
                [text, &feeds](worker_client& c) {
                    send_tokenizer(c, "bytes", std::string());
                    send_text(c, text);
                    ++feeds;
                },
                s, [&now] { return now.load(); }));
            students.back()->start();
        }
        bool killed = false;
        const auto t0 = std::chrono::steady_clock::now();
        while (!master.finished() && std::chrono::steady_clock::now() - t0 < std::chrono::minutes(10))
        {
            const bool moved = master.step(now);
            if (!killed && master.history().size() >= 2)
            {
                // The worker of the first student dies during the session, and the service starts another.
                workers[0]->kill();
                wait_ms(200);
                workers[0]->start();
                killed = true;
            }
            if (!moved)
            {
                now += 30;
                wait_ms(20);
            }
        }
        // The clock of the session goes on while the members read the close, at the pause the master gave.
        for (int i = 0; i < 500; ++i)
        {
            if (students[0]->snapshot().finished && students[1]->snapshot().finished)
                break;
            now += 30;
            wait_ms(20);
        }
        bool same = true;
        for (auto& s : students)
        {
            const student_runner::status st = s->snapshot();
            same = same && st.finished && st.end_reason == "objective_reached" && st.digest == master.digest();
            std::printf("     runner: finished %d, reason %s, round %lld, error \"%s\"\n", st.finished,
                st.end_reason.c_str(), st.round, st.last_error.c_str());
        }
        size_t updates = 0;
        for (const round_record& r : master.history())
            updates += r.updates;
        std::printf("     %zu rounds, %zu updates, %d feeds of a worker\n", master.history().size(), updates,
            feeds.load());
        check(master.finished() && same && feeds.load() == 3,
            "students run by their threads survive the death of a worker and end with the state of the master");
        for (auto& s : students)
            s->stop();
    }
    /*
        The adapters of a container, trained through the trainable of a runner on a worker of their own, move the
        blocks selected alone, the others staying as they are, and so do they once a worker started anew takes them
        over; the container lives in scratch while the check runs.
    */
    void selected_blocks(const std::string& program, const std::string& scratch)
    {
        const std::string container = scratch + "/adapters.gguf";
        test_support::write_container(container, 400);
        bool alone = false, moved = false, again = false;
        try
        {
            restartable_worker w(program);
            w.start();
            const std::string text = repeated(
                "Shall I compare thee to a summer's day? Thou art more lovely and more temperate. ", 30);
            training_options o;
            o.learning_rate = 3e-3;
            std::shared_ptr<adapter_settings> plan = std::make_shared<adapter_settings>();
            plan->rank = 4;
            worker_trainable adapters(w.client, w.generation, [container, text](worker_client& c) {
                send_tokenizer(c, "model", container);
                send_text(c, text);
            }, "adapters", o, nullptr, plan);
            const dlib::parameter_layout layout = adapters.layout();
            std::vector<bool> factor(layout.num_blocks(), false);
            for (size_t b = 1; b < factor.size(); b += 2)
                factor[b] = true;
            // Values away from zero in every block, so that the steps would move both factors if both trained.
            std::vector<float> start(layout.size());
            dlib::rand rnd(5);
            for (float& v : start)
                v = static_cast<float>(0.05 * rnd.get_random_gaussian());
            adapters.select_blocks(factor);
            // Trains from start: true when no block outside the selection moved, any telling whether one in it did.
            const auto selected_alone = [&](bool& any) {
                std::vector<float> end;
                adapters.set_parameters(start);
                adapters.train_steps(6, 1, nullptr);
                adapters.get_parameters(end);
                bool kept = true;
                any = false;
                for (size_t b = 0; b < factor.size(); ++b)
                {
                    const dlib::parameter_block& block = layout.blocks()[b];
                    for (size_t i = block.offset; i < block.offset + block.size; ++i)
                        if (end[i] != start[i])
                            (factor[b] ? any : kept) = factor[b];
                }
                return kept;
            };
            alone = selected_alone(moved);
            w.kill();
            w.start();
            bool moved_again = false;
            again = selected_alone(moved_again) && moved_again;
        }
        catch (...)
        {
            std::remove(container.c_str());
            throw;
        }
        std::remove(container.c_str());
        check(alone && moved && again, "the adapters trained through a runner move the blocks selected alone, the "
            "others staying as they are, and so do they on a worker started anew");
    }

    /*
        The dialogues of a student fed to a worker for a container (D30): each of one question and its answer
        becomes an example of the chat template of the container, its prompt left out of the loss, so that a feed
        of dialogues alone builds the model and its steps bring the loss of the answers down.
    */
    void dialogue_examples(const std::string& program, const std::string& scratch)
    {
        const std::string container = scratch + "/examples.gguf";
        test_support::write_container(container, 40);
        bool built = false, learned = false;
        double before = 0, after = 0;
        try
        {
            restartable_worker w(program);
            w.start();
            std::vector<std::string> dialogues;
            for (int k = 0; k < 8; ++k)
                dialogues.push_back(encode_dialogue({{"question", "What stays, note " + std::to_string(k) + "?"},
                    {"answer", "Love stays."}}));
            training_options o;
            o.learning_rate = 1e-2;
            o.held_out = 0.25;
            std::shared_ptr<adapter_settings> plan = std::make_shared<adapter_settings>();
            plan->rank = 4;
            worker_trainable adapters(w.client, w.generation, [container, dialogues](worker_client& c) {
                send_tokenizer(c, "model", container);
                for (const std::string& d : dialogues)
                    send_text(c, d);
            }, "adapters", o, nullptr, plan);
            // The adapters as a session starts them, set on the model the worker built from the dialogues alone.
            dlib::parameter_layout layout;
            std::vector<float> initial;
            initial_adapters(container, *plan, 1, layout, initial);
            built = adapters.layout() == layout;
            adapters.set_parameters(initial);
            before = adapters.evaluation_loss();
            adapters.train_steps(40, 1, nullptr);
            after = adapters.evaluation_loss();
            learned = std::isfinite(before) && std::isfinite(after) && after < before;
        }
        catch (const std::exception& e)
        {
            std::printf("     %s\n", e.what());
        }
        std::remove(container.c_str());
        check(built && learned, "dialogues fed for a container become examples of its chat template, whose steps "
            "bring the loss of the answers down (" + std::to_string(before) + " to " + std::to_string(after) + ")");
        // Conversations of two exchanges (D18) become examples of the chat template too, on their last answer.
        test_support::write_container(container, 40);
        built = learned = false;
        try
        {
            restartable_worker w(program);
            w.start();
            std::vector<std::string> conversations;
            for (int k = 0; k < 8; ++k)
                conversations.push_back(encode_dialogue({{"question", "What stays, note " + std::to_string(k) + "?"},
                    {"answer", "Love stays."}, {"question", "And after it?"}, {"answer", "Hope stays."}}));
            training_options o;
            o.learning_rate = 1e-2;
            o.held_out = 0.25;
            std::shared_ptr<adapter_settings> plan = std::make_shared<adapter_settings>();
            plan->rank = 4;
            worker_trainable adapters(w.client, w.generation, [container, conversations](worker_client& c) {
                send_tokenizer(c, "model", container);
                for (const std::string& d : conversations)
                    send_text(c, d);
            }, "adapters", o, nullptr, plan);
            dlib::parameter_layout layout;
            std::vector<float> initial;
            initial_adapters(container, *plan, 1, layout, initial);
            built = adapters.layout() == layout;
            adapters.set_parameters(initial);
            before = adapters.evaluation_loss();
            adapters.train_steps(40, 1, nullptr);
            after = adapters.evaluation_loss();
            learned = std::isfinite(before) && std::isfinite(after) && after < before;
        }
        catch (const std::exception& e)
        {
            std::printf("     %s\n", e.what());
        }
        std::remove(container.c_str());
        check(built && learned, "conversations fed for a container become examples of its chat template on their "
            "last answer, whose steps bring its loss down (" + std::to_string(before) + " to " +
            std::to_string(after) + ")");
    }

    /*
        The engines of the worker (core/engine_api.h): the one asked, or without an argument the most capable one the
        processor runs, and what the worker refuses to load, each refusal reported before it ends with the code 3: a
        processor without the instructions of the engine (DLIB_DISABLE_CPU_FEATURES plays one), a variant it does not
        know, a missing library, the library of another variant under the name of an engine and an engine of another
        build, its stamp changed in a copy of its bytes.
    */
    void engines(const std::string& program, const std::string& scratch)
    {
        const bool avx2 = processor_runs("cpu-avx2");
        {
            worker_process w(program, nullptr, std::string());
            const std::string e = w.engine();
            check(e == (avx2 ? "cpu-avx2" : "cpu"), "without an argument the worker loads the most capable engine the "
                "processor runs (" + e + ")");
        }
        {
            worker_process w(program, nullptr, "cpu");
            check(w.engine() == "cpu", "the worker loads the engine it is asked for");
        }
        setenv("DLIB_DISABLE_CPU_FEATURES", "avx2", 1);
        {
            worker_process w(program, nullptr, "cpu-avx2");
            const std::string e = w.engine();
            check(e == "error:processor" && w.wait() == 3, "a processor without AVX2 refuses the engine for AVX2 "
                "before any of its code runs, and the worker ends with the code 3 (" + e + ")");
        }
        {
            worker_process w(program, nullptr, std::string());
            check(w.engine() == "cpu", "on a processor without AVX2 the worker chooses the engine for every processor");
        }
        unsetenv("DLIB_DISABLE_CPU_FEATURES");
        {
            worker_process w(program, nullptr, "gpu");
            check(w.engine() == "error:variant" && w.wait() == 3, "an engine of no variant is refused");
        }
        const std::string folder = join_path(scratch, "engines");
        remove_tree(folder);
        make_dirs(folder);
        const std::string copy = join_path(folder, "albireo-training-worker");
        const bool copied = copy_file(program, copy) && ::chmod(copy.c_str(), 0755) == 0;
        check(copied, "the worker is copied alone into a folder of the test");
        {
            worker_process w(copy, nullptr, "cpu");
            check(w.engine() == "error:missing" && w.wait() == 3, "a worker without its engines refuses to start");
        }
        std::string bytes;
        check(read_file(join_path(parent_path(program), engine_file_name("cpu")), bytes, 1ull << 30),
            "the engine for every processor is read");
        if (avx2)
        {
            write_file_atomic(join_path(folder, engine_file_name("cpu-avx2")), bytes);
            worker_process w(copy, nullptr, "cpu-avx2");
            check(w.engine() == "error:interface", "the library of another variant under the name of an engine is "
                "refused");
        }
        const std::string build = engine_build();
        const size_t at = bytes.find(build);
        check(at != std::string::npos, "the engine holds the build of the worker (" + build + ")");
        if (at != std::string::npos)
        {
            char& last = bytes[at + build.size() - 1];
            last = last == '0' ? '1' : '0';
            write_file_atomic(join_path(folder, engine_file_name("cpu")), bytes);
            worker_process w(copy, nullptr, "cpu");
            check(w.engine() == "error:build" && w.wait() == 3, "an engine of another build is refused");
        }
        remove_tree(folder);
    }

    /*
        Two engines compute alike, their products in another order: the held-out loss of one state within the rounding
        of single precision, and a training that brings it down alike, within 5 %, two trainings of one engine already
        differing from one run to the next by the order of their sums.
    */
    void compare_engines(const std::string& program, const char* first, const char* second)
    {
        const std::string text = repeated(
            "Shall I compare thee to a summer's day? Thou art more lovely and more temperate. ", 30);
        training_options o;
        o.learning_rate = 3e-3;
        auto local = make_trainable("cygnus-test", std::vector<std::vector<int>>(1, bytes_of(text)), o);
        std::vector<float> state;
        local->get_parameters(state);
        const char* const variants[2] = {first, second};
        double held[2] = {0, 0}, trained[2] = {0, 0};
        for (int k = 0; k < 2; ++k)
        {
            worker_process w(program, nullptr, variants[k]);
            check(w.engine() == variants[k], std::string("the worker computes with the engine ") + variants[k]);
            worker_client& c = w.client();
            w.command("run");
            send_tokenizer(c, "bytes", std::string());
            send_text(c, text);
            remote_trainable remote(c, "cygnus-test", o);
            remote.set_parameters(state);
            held[k] = remote.evaluation_loss();
            remote.train_steps(20, 20, nullptr);
            trained[k] = remote.evaluation_loss();
        }
        std::printf("     held-out loss %.7f with %s, %.7f with %s; after 20 steps %.5f and %.5f\n", held[0], first,
            held[1], second, trained[0], trained[1]);
        const std::string both = std::string(first) + " and " + second;
        check(std::abs(held[0] - held[1]) <= 1e-4 * std::max(1.0, std::abs(held[0])),
            both + " give the held-out loss of a state within the rounding of their products");
        check(trained[0] < 0.7 * held[0] && trained[1] < 0.7 * held[1] &&
            std::abs(trained[0] - trained[1]) <= 0.05 * std::abs(trained[0]), both + " train alike");
    }

    // The engine for AVX2 computes what the engine for every processor computes.
    void engines_agree(const std::string& program)
    {
        if (!processor_runs("cpu-avx2"))
        {
            std::printf("     the processor lacks the instructions of the engine for AVX2, which is not compared\n");
            return;
        }
        compare_engines(program, "cpu", "cpu-avx2");
    }

    /*
        The engines of the devices (D17), when the build brought them beside the worker (engines/<variant>): without
        its library the engine is missing; with it, a device the worker cannot use is refused before any session,
        the worker ending with the code 3, and the engine openvino on the plugin of OpenVINO for the processor
        (DLIB_NPU_DEVICE=CPU), which plays its device here, computes what the engine for AVX2 computes.
    */
    void device_engines(const std::string& program)
    {
        const std::string folder = parent_path(program);
        if (!file_exists(engine_path(folder, "cuda")))
        {
            // The processor comes first: without the instructions of cpu-avx2 the engine cuda is refused for them.
            const std::string expected = processor_runs("cuda") ? "error:missing" : "error:processor";
            worker_process w(program, nullptr, "cuda");
            check(w.engine() == expected && w.wait() == 3, "without its library, or without the instructions it "
                "needs, the engine cuda is refused (" + expected + ")");
        }
        if (!file_exists(engine_path(folder, "openvino")) || !processor_runs("openvino"))
        {
            std::printf("     no engine openvino beside the worker, or a processor without AVX2: its device is not "
                "compared\n");
            return;
        }
        setenv("DLIB_NPU", "0", 1);
        {
            worker_process w(program, nullptr, "openvino");
            const std::string e = w.engine();
            check(e == "error:device" && w.wait() == 3, "an engine openvino without a device it may use is refused "
                "before any session, and the worker ends with the code 3 (" + e + ")");
        }
        unsetenv("DLIB_NPU");
        setenv("DLIB_NPU_DEVICE", "CPU", 1);
        compare_engines(program, "cpu-avx2", "openvino");
        unsetenv("DLIB_NPU_DEVICE");
    }

    /*
        A device that fails in a request ends the worker at once with the code 4, the request left unanswered, which
        the service reads to set the engine aside: the engine of the tests (stub_engine.cpp), under the name of the
        engine openvino in a copy of the worker, fails every request so.
    */
    void device_failure(const std::string& program, const std::string& scratch)
    {
        if (!processor_runs("openvino"))
        {
            std::printf("     a processor without AVX2: the failure of a device is not played\n");
            return;
        }
        const std::string folder = join_path(scratch, "device-failure");
        const std::string engines = join_path(join_path(folder, "engines"), "openvino");
        remove_tree(folder);
        make_dirs(engines);
        const std::string copy = join_path(folder, "albireo-training-worker");
        const bool copied = copy_file(program, copy) && ::chmod(copy.c_str(), 0755) == 0 &&
            copy_file(TRAINING_STUB_ENGINE, engine_path(folder, "openvino"));
        check(copied, "the worker and the engine of the tests are copied into a folder of the test");
        {
            worker_process w(copy, nullptr, "openvino");
            check(w.engine() == "openvino", "the worker loads the engine of the tests under the name of openvino");
            w.command("run");
            json request = json::object();
            request["type"] = "unload";
            request["id"] = 1;
            const auto started = std::chrono::steady_clock::now();
            w.send(std::vector<std::string>(1, request.dump()));
            // The pipe of the commands stays open, as the service holds it: the worker must end by itself.
            const int code = w.wait_end(10);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            if (code == -2)
                w.kill_now();
            check(code == 4, "a device that fails in a request ends the worker at once with the code 4 (code " +
                std::to_string(code) + " after " + std::to_string(seconds) + " s)");
        }
        remove_tree(folder);
    }
}


int main(int argc, char** argv)
{
    std::signal(SIGPIPE, SIG_IGN);
    const std::string program = argc > 1 ? argv[1] : "./albireo-training-worker";
    // A folder for the container of the adapters, the second argument or the current folder.
    const std::string scratch = argc > 2 ? argv[2] : ".";
    try
    {
        // The checks that compare the worker with the computation of this program take the engine for every
        // processor, as its library is built; engines_agree() compares the engine for AVX2 with it.
        test_support::worker_engine() = "cpu";
        engines(program, scratch);
        engines_agree(program);
        device_engines(program);
        device_failure(program, scratch);
        one_worker(program);
        tokenizer_of_a_session(program);
        session(program);
        reload_between_requests(program);
        additions_between_rounds(program);
        appends_and_slices(program);
        {
            const std::string work = join_path(scratch, "corpus-slices-" + to_hex(random_bytes(4)));
            make_dirs(work);
            corpus_slices(program, work);
            remove_tree(work);
        }
        {
            const std::string work = join_path(scratch, "corpus-chunks-" + to_hex(random_bytes(4)));
            make_dirs(work);
            corpus_chunks(program, work);
            remove_tree(work);
        }
        runners(program);
        selected_blocks(program, scratch);
        dialogue_examples(program, scratch);
        {
            worker_process w(program);
            w.send(std::vector<std::string>(1, "not a command"));
            check(w.wait() == 2, "a command out of the protocol ends the worker with the code 2");
        }
    }
    catch (const std::exception& e)
    {
        check(false, std::string("exception: ") + e.what());
    }
    std::printf("%s\n", failures ? "FAILED" : "all checks passed");
    return failures ? 1 : 0;
}
