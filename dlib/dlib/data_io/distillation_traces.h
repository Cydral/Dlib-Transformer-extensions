// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
// Distillation traces: what a teacher predicted, recorded once and reused.
//
// A teacher is asked what it would predict at every position of a corpus, and the answer
// is kept. Training a student then costs nothing more than reading a file, and several
// students of different shapes can be raised on the same recording without the teacher
// ever running again. That reuse is the whole reason the traces are a file rather than a
// call: on a model of a few billion parameters the recording pass takes hours, and paying
// it once per corpus instead of once per student is what makes a model factory practical.
//
// WHAT IS KEPT, AND WHAT IS DROPPED
//
// The full distribution is out of reach: fifty thousand floats per position is a hundred
// megabytes for a single window. Only the highest scoring entries are kept, sixty-four or
// so, which hold nearly all of the mass a trained model puts anywhere. Their raw logits
// are stored rather than probabilities, so that a temperature can still be chosen at
// training time; probabilities would have frozen that choice at recording time.
//
// The token ids are kept too, and the hard targets beside them, so that training needs the
// traces and nothing else. The corpus, the tokenizer and the teacher are all upstream of
// this file and none of them is required again once it exists.
//
// THE TOKENIZER FINGERPRINT
//
// Distillation compares distributions position by position, which only means something if
// both models number their tokens identically. A student built on another tokenizer would
// read the recorded ids as perfectly valid integers standing for other words, and would
// train on nonsense without a single error being raised. The fingerprint below makes that
// disagreement impossible to miss rather than impossible to detect.

#ifndef DLIB_DISTILLATION_TRACES_H_
#define DLIB_DISTILLATION_TRACES_H_

#include "distillation_traces_abstract.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../dnn.h"
#include "../tokenizer/hf_tokenizer.h"

namespace dlib
{

// ----------------------------------------------------------------------------------------

    inline std::string tokenizer_fingerprint(const hf_tokenizer& tok)
    {
        /* FNV-1a over the vocabulary, which is what has to match: two tokenizers agreeing
           on their size while disagreeing on one entry would otherwise pass. */
        std::uint64_t h = 1469598103934665603ULL;
        auto mix = [&h](const void* data, size_t n)
        {
            const unsigned char* p = static_cast<const unsigned char*>(data);
            for (size_t i = 0; i < n; ++i)
            {
                h ^= p[i];
                h *= 1099511628211ULL;
            }
        };
        const std::uint64_t n = tok.size();
        mix(&n, sizeof(n));
        for (std::uint64_t i = 0; i < n; ++i)
        {
            const std::string& s = tok.id_to_token(static_cast<int>(i));
            mix(s.data(), s.size());
            mix("\0", 1);
        }

        static const char* digits = "0123456789abcdef";
        std::string out(16, '0');
        for (int i = 15; i >= 0; --i, h >>= 4) out[static_cast<size_t>(i)] = digits[h & 0xF];
        return out;
    }

// ----------------------------------------------------------------------------------------

    struct distillation_header
    {
        std::string tokenizer_id;    // fingerprint of the tokenizer both models share
        std::string teacher_name;    // recorded for the report, never checked
        long vocab_size = 0;
        long top_k = 0;
        long window_len = 0;
        long windows = 0;
    };

    /* One window: the tokens the teacher read, the hard target of every position, and the
       teacher's highest scoring entries there.

       ids and logits are laid out window_len rows by top_k columns, so row t holds what the
       teacher would have predicted at position t. A row whose hard target is the ignore
       label carries no useful soft target either, and the writer leaves it zeroed. */
    struct distillation_window
    {
        matrix<int, 0, 1> tokens;
        matrix<unsigned long, 0, 1> hard;
        matrix<unsigned long> ids;
        matrix<float> logits;
    };

    inline const std::string& distillation_magic()
    {
        static const std::string m = "dlib_distillation_traces";
        return m;
    }

// ----------------------------------------------------------------------------------------

    class distillation_writer
    {
        /*!
            Streams windows to disk as they are produced, so that a recording pass over a
            large corpus never holds more than one window in memory. The header carries a
            window count that is only known at the end, so it is written last and the file
            is closed by finish(); a file whose writer was destroyed without it is
            incomplete and the reader says so.
        !*/

    public:

        distillation_writer(const std::string& path, const distillation_header& head)
            : path_(path), head_(head), written_(0)
        {
            out_.open(path, std::ios::binary);
            if (!out_) throw std::runtime_error("cannot write " + path);
            serialize(distillation_magic(), out_);
            serialize(head_.tokenizer_id, out_);
            serialize(head_.teacher_name, out_);
            serialize(head_.vocab_size, out_);
            serialize(head_.top_k, out_);
            serialize(head_.window_len, out_);
        }

        void write(const distillation_window& w)
        {
            DLIB_CASSERT(w.tokens.nr() == head_.window_len,
                "A window must be " << head_.window_len << " tokens long, got " << w.tokens.nr());
            DLIB_CASSERT(w.ids.nr() == head_.window_len && w.ids.nc() == head_.top_k,
                "The teacher entries must be " << head_.window_len << " by " << head_.top_k);
            DLIB_CASSERT(w.logits.nr() == w.ids.nr() && w.logits.nc() == w.ids.nc(),
                "Every recorded id must carry a logit");
            /* A flag ahead of every window, and a cleared one to close the file. Nothing
               in the payload can be mistaken for an end marker this way, and a reader knows
               whether a window follows before trying to parse one. */
            serialize(true, out_);
            serialize(w.tokens, out_);
            serialize(w.hard, out_);
            serialize(w.ids, out_);
            serialize(w.logits, out_);
            ++written_;
        }

        long finish()
        {
            /* The count closes the file rather than opening it: a recording pass does not
               know how many windows a corpus yields until it has read it all, and a header
               rewritten in place would leave a truncated run looking complete. */
            serialize(false, out_);
            serialize(written_, out_);
            out_.close();
            return written_;
        }

        long count() const { return written_; }

    private:
        std::string path_;
        distillation_header head_;
        std::ofstream out_;
        long written_;
    };

// ----------------------------------------------------------------------------------------

    class distillation_reader
    {
    public:

        explicit distillation_reader(const std::string& path) : path_(path)
        {
            in_.open(path, std::ios::binary);
            if (!in_) throw std::runtime_error("cannot open " + path);

            std::string magic;
            deserialize(magic, in_);
            if (magic != distillation_magic())
                throw std::runtime_error("'" + path + "' is not a distillation trace file");

            deserialize(head_.tokenizer_id, in_);
            deserialize(head_.teacher_name, in_);
            deserialize(head_.vocab_size, in_);
            deserialize(head_.top_k, in_);
            deserialize(head_.window_len, in_);
            body_ = in_.tellg();

            /* How many windows the file holds, measured rather than declared.

               Every window occupies the same number of bytes, the shapes being fixed by the
               header, so reading one and dividing the rest of the file by its size gives an
               exact count. The count written by finish() sits at the very end and would
               need a seek there anyway; this way an interrupted recording, which has no
               trailer at all, is counted just as well.

               A caller needs this to mix several recordings evenly. Without it the only
               possible schedule is strict alternation, which runs out when the shorter file
               does and leaves the tail of every epoch made of one corpus alone. That tail
               shifts the running loss, and a plateau detector reads the shift as
               divergence. */
            bool more = false;
            try { deserialize(more, in_); }
            catch (const serialization_error&) { more = false; }
            if (more)
            {
                distillation_window probe;
                deserialize(probe.tokens, in_);
                deserialize(probe.hard, in_);
                deserialize(probe.ids, in_);
                deserialize(probe.logits, in_);
                const std::streamoff record = in_.tellg() - body_;
                in_.seekg(0, std::ios::end);
                const std::streamoff bytes = in_.tellg() - body_;
                if (record > 0) head_.windows = static_cast<long>(bytes / record);
            }
            in_.clear();
            in_.seekg(body_);
        }

        const distillation_header& header() const { return head_; }

        void check_tokenizer(const hf_tokenizer& tok) const
        {
            const std::string mine = tokenizer_fingerprint(tok);
            if (mine != head_.tokenizer_id)
                throw std::runtime_error(
                    "'" + path_ + "' was recorded against another tokenizer (" +
                    head_.tokenizer_id + " against " + mine + "). Distillation compares "
                    "distributions position by position, so the two models must number "
                    "their tokens identically; recorded ids would otherwise stand for other "
                    "words while remaining perfectly valid integers.");
        }

        /* Reads up to n windows from the current position, returning how many were read.
           Zero means the file is exhausted, which is how a caller loops over a recording
           larger than memory. */
        long read(long n, std::vector<distillation_window>& out)
        {
            out.clear();
            for (long i = 0; i < n; ++i)
            {
                bool more = false;
                try { deserialize(more, in_); }
                catch (const serialization_error&) { break; }
                if (!more) break;

                distillation_window w;
                try
                {
                    deserialize(w.tokens, in_);
                    deserialize(w.hard, in_);
                    deserialize(w.ids, in_);
                    deserialize(w.logits, in_);
                }
                catch (const serialization_error& e)
                {
                    throw std::runtime_error("'" + path_ + "' stops in the middle of a "
                        "window: the recording pass did not finish. " + e.what());
                }
                out.push_back(std::move(w));
            }
            delivered_ += static_cast<long>(out.size());
            return static_cast<long>(out.size());
        }

        void rewind()
        {
            in_.clear();
            in_.seekg(body_);
            delivered_ = 0;
        }

        /* Windows not yet handed over in this pass, so that a caller mixing several
           recordings can always draw from whichever is furthest from being finished. */
        long remaining() const { return head_.windows - delivered_; }

    private:
        std::string path_;
        std::ifstream in_;
        distillation_header head_;
        std::streampos body_;
        long delivered_ = 0;
    };

// ----------------------------------------------------------------------------------------

    /* Records what a teacher predicts over a prepared dataset.

       Takes the windows and hard targets a dataset builder already produced, whether the
       plain causal one or the masked supervised one, and adds the only thing the teacher
       can contribute: its highest scoring entries at every position. The emitter is
       therefore indifferent to how the corpus was cut, which is what lets one recording
       serve a knowledge corpus and a question-and-answer set alike.

       Positions the dataset marks as ignored are written zeroed rather than sorted. The
       loss skips them, and on a supervised set that is two thirds of the file: sorting a
       vocabulary of fifty thousand entries there would triple the recording pass for
       nothing.

       The engine is named by type rather than by class, and only three of its members are
       used, the same three the chat service asks for: set_context, forward_prefill, and the
       shape of what the second returns. Any engine of this library qualifies. */
    template <typename engine_type>
    long record_distillation_traces(
        engine_type& teacher,
        const std::vector<matrix<int, 0, 1>>& X,
        const std::vector<matrix<unsigned long, 0, 1>>& Y,
        long top_k,
        unsigned long ignore_label,
        distillation_writer& out,
        const std::function<void(long, long)>& progress = std::function<void(long, long)>(),
        const std::function<bool()>& is_cancelled = std::function<bool()>())
    {
        DLIB_CASSERT(X.size() == Y.size(),
            "Every window must carry its hard targets: " << X.size() << " against " << Y.size());
        DLIB_CASSERT(top_k > 0, "top_k must be positive");

        const long windows = static_cast<long>(X.size());
        std::vector<int> ids;
        std::vector<long> order;

        for (long w = 0; w < windows; ++w)
        {
            const matrix<int, 0, 1>& tokens = X[static_cast<size_t>(w)];
            const matrix<unsigned long, 0, 1>& hard = Y[static_cast<size_t>(w)];
            const long len = tokens.nr();
            DLIB_CASSERT(hard.nr() == len,
                "A window of " << len << " tokens needs as many targets, got " << hard.nr());

            ids.assign(len, 0);
            for (long t = 0; t < len; ++t) ids[static_cast<size_t>(t)] = tokens(t);

            /* One window at a time from a clean cache: the teacher must see each window on
               its own, exactly as the student will. */
            teacher.set_context(len, 0);
            const tensor& logits = teacher.forward_prefill(ids);
            DLIB_CASSERT(logits.nr() == len,
                "The teacher returned " << logits.nr() << " positions for a window of " << len);
            const long vocab = logits.nc();
            DLIB_CASSERT(top_k <= vocab, "top_k exceeds the vocabulary");

            distillation_window rec;
            rec.tokens = tokens;
            rec.hard = hard;
            rec.ids.set_size(len, top_k);
            rec.logits.set_size(len, top_k);
            rec.ids = 0;
            rec.logits = 0.0f;

            const float* row = logits.host();
            for (long t = 0; t < len; ++t)
            {
                if (hard(t) == ignore_label) continue;

                const size_t base = tensor_index(logits, 0, 0, t, 0);
                order.resize(static_cast<size_t>(vocab));
                for (long c = 0; c < vocab; ++c) order[static_cast<size_t>(c)] = c;

                std::nth_element(order.begin(), order.begin() + top_k, order.end(),
                    [&](long a, long b) { return row[base + a] > row[base + b]; });
                std::sort(order.begin(), order.begin() + top_k,
                    [&](long a, long b) { return row[base + a] > row[base + b]; });

                for (long k = 0; k < top_k; ++k)
                {
                    rec.ids(t, k) = static_cast<unsigned long>(order[static_cast<size_t>(k)]);
                    rec.logits(t, k) = row[base + order[static_cast<size_t>(k)]];
                }
            }

            out.write(rec);
            if (progress) progress(w + 1, windows);
            /* Asked after the window is written, so an interrupted pass leaves a file whose
               last window is whole. Hours of recording are worth keeping. */
            if (is_cancelled && is_cancelled()) break;
        }
        return out.count();
    }

// ----------------------------------------------------------------------------------------

    /* Bytes one window of traces occupies, for a report that has to warn before a corpus
       turns into a file nobody expected. */
    inline double distillation_bytes_per_window(long window_len, long top_k)
    {
        const double per_entry = sizeof(std::uint32_t) + sizeof(float);
        return window_len * (top_k * per_entry + sizeof(int) + sizeof(std::uint32_t));
    }

// ----------------------------------------------------------------------------------------
//
// DISTILLATION BETWEEN MODELS THAT DO NOT SHARE A TOKENIZER
//
// The traces above compare distributions over one vocabulary. A teacher of another tokenizer
// is compared on the text instead, on the chunks where both tokenizations agree, by
// approximate likelihood matching (see the abstract).

    struct token_chunk
    {
        long teacher_begin = 0;
        long teacher_end = 0;
        long student_begin = 0;
        long student_end = 0;
    };

    struct chunk_target
    {
        long begin = 0;
        long end = 0;
        float teacher_log_prob = 0;
    };

    struct cross_tokenizer_target
    {
        matrix<unsigned long, 0, 1> hard;
        std::vector<chunk_target> chunks;
    };

// ----------------------------------------------------------------------------------------

    namespace cross_tokenizer_impl
    {
        // A space, a line end or an ASCII punctuation mark.
        inline bool boundary_byte (unsigned char c)
        {
            return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v' ||
                (c >= 0x21 && c <= 0x2f) || (c >= 0x3a && c <= 0x40) || (c >= 0x5b && c <= 0x60) ||
                (c >= 0x7b && c <= 0x7e);
        }

        /*
            Whether the offset at of text ends a word: a boundary byte on either side, or the end of the text when
            nothing follows it (next_byte -1) or a boundary byte does.
        */
        inline bool ends_word (const std::string& text, long at, int next_byte = -1)
        {
            const long n = static_cast<long>(text.size());
            const bool after = at >= n ? next_byte < 0 || boundary_byte(static_cast<unsigned char>(next_byte)) :
                boundary_byte(static_cast<unsigned char>(text[static_cast<size_t>(at)]));
            return after || (at > 0 && boundary_byte(static_cast<unsigned char>(text[static_cast<size_t>(at - 1)])));
        }

        // log(1 - exp(x)) for x < 0, accurate close to 0 and far from it.
        inline double log1mexp (double x)
        {
            return x > -0.6931471805599453 ? std::log(-std::expm1(x)) : std::log1p(-std::exp(x));
        }

        /*
            The rows of a batch a loss reads, a row being one position of one sample with its
            target. Each position has one row at most, so that the gradient of a row is written
            by one thread, and the log-sum-exp of its logits is computed once for every term
            that reads it.
        */
        class batch_rows
        {
        public:
            batch_rows (long samples, long positions) :
                positions_(positions), index_(static_cast<size_t>(samples * positions), -1) {}

            // The row of a position, added with its target when the position has none yet.
            long add (long sample, long position, unsigned long target)
            {
                long& r = index_[static_cast<size_t>(sample * positions_ + position)];
                if (r < 0)
                {
                    r = static_cast<long>(target_.size());
                    rows_.push_back(sample * positions_ + position);
                    target_.push_back(target);
                }
                return r;
            }

            long find (long sample, long position) const
            {
                return index_[static_cast<size_t>(sample * positions_ + position)];
            }

            long size () const { return static_cast<long>(target_.size()); }

            /*
                The log-sum-exp of the logits of every row and the log probability of its target,
                where the logits live (tt::log_softmax_rows()): a row of logits laid out as
                (samples, 1, positions, vocabulary) is row sample*positions + position.
            */
            void compute_lse (const tensor& logits)
            {
                tt::log_softmax_rows(lse_, log_prob_, logits, rows_, target_);
            }

            // The log probability the logits of row r give its target, once compute_lse() ran.
            double log_prob (long r) const { return log_prob_[static_cast<size_t>(r)]; }

            // Adds coefficient[r] times the softmax of row r minus its one-hot target to the gradient.
            void add_gradient (const tensor& logits, const std::vector<float>& coefficient, tensor& gradient) const
            {
                tt::add_softmax_rows_gradient(gradient, logits, rows_, target_, lse_, coefficient);
            }

        private:
            long positions_;
            std::vector<long> index_;
            std::vector<long> rows_;
            std::vector<unsigned long> target_;
            std::vector<float> lse_;
            std::vector<float> log_prob_;
        };

        // A chunk of a batch that every one of its positions scores.
        struct kept_chunk
        {
            long sample;
            long begin;
            long end;
            double teacher;
        };

        /*
            The chunks of a batch whose teacher log probability is finite and whose positions
            all hold a target other than the ignore index, a negative ignore index ignoring
            none; positive teacher log probabilities count as 0.
        */
        template <typename const_label_iterator>
        std::vector<kept_chunk> select_chunks (
            const_label_iterator truth,
            long samples,
            long positions,
            long vocab,
            long ignore_index
        )
        {
            std::vector<kept_chunk> kept;
            const_label_iterator it = truth;
            for (long i = 0; i < samples; ++i, ++it)
            {
                const cross_tokenizer_target& t = *it;
                DLIB_CASSERT(t.hard.size() == positions, "The hard targets must have one entry per position: got "
                    << t.hard.size() << " for " << positions << " positions");
                for (const chunk_target& c : t.chunks)
                {
                    DLIB_CASSERT(0 <= c.begin && c.begin < c.end && c.end <= positions,
                        "A chunk [" << c.begin << ", " << c.end << ") out of a window of " << positions
                        << " positions");
                    bool scored = std::isfinite(c.teacher_log_prob);
                    for (long p = c.begin; p < c.end && scored; ++p)
                    {
                        const unsigned long y = t.hard(p);
                        if (ignore_index >= 0 && static_cast<long>(y) == ignore_index)
                            scored = false;
                        else
                            DLIB_CASSERT(y < static_cast<unsigned long>(vocab),
                                "Target class " << y << " >= vocab_size " << vocab);
                    }
                    if (scored)
                        kept.push_back({i, c.begin, c.end, std::min<double>(c.teacher_log_prob, 0.0)});
                }
            }
            return kept;
        }

        /*
            The sum of the chunk terms of the chunks kept, every position of which has a row
            whose log-sum-exp is known. The weight of each chunk in the gradient, the derivative
            of its term with respect to the log probability of the student, (b - a) / (1 - b) with
            a and b the probabilities of the teacher and the student raised to 1/temperature, is
            bounded, multiplied by weight / kept.size() and subtracted from the coefficient of
            each of its rows: the gradient of the log probability of a chunk with respect to the
            logits of one of its positions is the one-hot target minus the softmax of the
            position. Both probabilities are kept below 1, so that 1 - b never vanishes.
        */
        inline double chunk_terms (
            const std::vector<kept_chunk>& kept,
            const batch_rows& rows,
            double temperature,
            double weight,
            double weight_bound,
            std::vector<float>& coefficient
        )
        {
            const double tau = temperature;
            const double count = static_cast<double>(kept.size());
            double loss = 0;
            for (const kept_chunk& c : kept)
            {
                double student = 0;
                for (long p = c.begin; p < c.end; ++p)
                    student += rows.log_prob(rows.find(c.sample, p));
                const double log_a = std::min(c.teacher / tau, -1e-7);
                const double log_b = std::min(student / tau, -1e-7);
                const double a = std::exp(log_a), b = std::exp(log_b);
                const double log_1a = log1mexp(log_a);
                const double log_1b = log1mexp(log_b);
                loss += tau * (a * (log_a - log_b) + (1 - a) * (log_1a - log_1b));
                const double d = std::max(-weight_bound, std::min(weight_bound, (b - a) / std::exp(log_1b)));
                const float f = static_cast<float>(weight * d / count);
                for (long p = c.begin; p < c.end; ++p)
                    coefficient[static_cast<size_t>(rows.find(c.sample, p))] -= f;
            }
            return loss;
        }
    }

// ----------------------------------------------------------------------------------------

    inline std::vector<token_chunk> align_token_chunks (
        const std::string& text,
        const std::vector<long>& teacher_ends,
        const std::vector<long>& student_ends,
        bool whole_words = true,
        int next_byte = -1
    )
    {
        DLIB_CASSERT(next_byte >= -1 && next_byte <= 255, "next_byte is a byte or -1, got " << next_byte);
        const long size = static_cast<long>(text.size());
        // The ends often come from another program, which may have tokenized another text: refused, not asserted.
        const auto check = [size](const std::vector<long>& ends, const char* who) {
            for (size_t k = 0; k < ends.size(); ++k)
                if (ends[k] < (k == 0 ? 0 : ends[k - 1]) || ends[k] > size)
                {
                    std::ostringstream sout;
                    sout << "The ends of the tokens of the " << who << " must grow within the text, got "
                         << ends[k] << " at token " << k << " of a text of " << size << " bytes";
                    throw error(sout.str());
                }
        };
        check(teacher_ends, "teacher");
        check(student_ends, "student");

        std::vector<token_chunk> out;
        const long nt = static_cast<long>(teacher_ends.size());
        const long ns = static_cast<long>(student_ends.size());
        long i = 0, j = 0;              // the next token of each tokenization
        long first_t = 0, first_s = 0;  // the first token of each in the chunk under way
        long t_end = 0, s_end = 0;      // where the last token taken by each ended
        bool empty = false;             // whether the chunk under way holds a token of zero bytes
        while (i < nt && j < ns)
        {
            const long te = teacher_ends[static_cast<size_t>(i)];
            const long se = student_ends[static_cast<size_t>(j)];
            if (te < se)
            {
                empty = empty || te == t_end;
                t_end = te;
                ++i;
                continue;
            }
            if (se < te)
            {
                empty = empty || se == s_end;
                s_end = se;
                ++j;
                continue;
            }
            // A token of each ends at this byte: a boundary both tokenizations share.
            empty = empty || te == t_end || se == s_end;
            t_end = te;
            s_end = se;
            ++i;
            ++j;
            if (whole_words && !cross_tokenizer_impl::ends_word(text, te, next_byte))
                continue;
            if (!empty)
            {
                token_chunk c;
                c.teacher_begin = first_t;
                c.teacher_end = i;
                c.student_begin = first_s;
                c.student_end = j;
                out.push_back(c);
            }
            first_t = i;
            first_s = j;
            empty = false;
        }
        return out;
    }

// ----------------------------------------------------------------------------------------

    inline void serialize (const chunk_target& item, std::ostream& out)
    {
        serialize(1, out);
        serialize(item.begin, out);
        serialize(item.end, out);
        serialize(item.teacher_log_prob, out);
    }

    inline void deserialize (chunk_target& item, std::istream& in)
    {
        int version = 0;
        deserialize(version, in);
        if (version != 1)
            throw serialization_error("Unexpected version found while deserializing dlib::chunk_target.");
        deserialize(item.begin, in);
        deserialize(item.end, in);
        deserialize(item.teacher_log_prob, in);
    }

    inline void serialize (const cross_tokenizer_target& item, std::ostream& out)
    {
        serialize(1, out);
        serialize(item.hard, out);
        serialize(item.chunks, out);
    }

    inline void deserialize (cross_tokenizer_target& item, std::istream& in)
    {
        int version = 0;
        deserialize(version, in);
        if (version != 1)
            throw serialization_error("Unexpected version found while deserializing dlib::cross_tokenizer_target.");
        deserialize(item.hard, in);
        deserialize(item.chunks, in);
    }

// ----------------------------------------------------------------------------------------

    template <typename const_label_iterator>
    double add_chunk_likelihood_gradient (
        const tensor& logits,
        const_label_iterator truth,
        double temperature,
        double weight,
        double weight_bound,
        long ignore_index,
        tensor& gradient,
        long* scored = nullptr
    )
    {
        DLIB_CASSERT(logits.k() == 1, "The logits must be laid out as (samples, 1, positions, vocabulary)");
        DLIB_CASSERT(have_same_dimensions(logits, gradient), "The gradient must have the shape of the logits");
        DLIB_CASSERT(temperature > 0 && weight >= 0 && weight_bound > 0,
            "temperature " << temperature << ", weight " << weight << ", weight bound " << weight_bound);

        const long samples = logits.num_samples();
        const long positions = logits.nr();
        const std::vector<cross_tokenizer_impl::kept_chunk> kept =
            cross_tokenizer_impl::select_chunks(truth, samples, positions, logits.nc(), ignore_index);
        if (scored)
            *scored = static_cast<long>(kept.size());
        if (kept.empty())
            return 0;

        // One row for each position of a chunk, chunks that overlap sharing their rows.
        cross_tokenizer_impl::batch_rows rows(samples, positions);
        const_label_iterator it = truth;
        long sample = 0;
        for (const cross_tokenizer_impl::kept_chunk& c : kept)
        {
            for (; sample < c.sample; ++sample)
                ++it;
            const cross_tokenizer_target& t = *it;
            for (long p = c.begin; p < c.end; ++p)
                rows.add(c.sample, p, t.hard(p));
        }
        rows.compute_lse(logits);
        std::vector<float> coefficient(static_cast<size_t>(rows.size()), 0.0f);
        const double loss = cross_tokenizer_impl::chunk_terms(kept, rows, temperature, weight, weight_bound,
            coefficient);
        rows.add_gradient(logits, coefficient, gradient);
        return loss / static_cast<double>(kept.size());
    }

// ----------------------------------------------------------------------------------------

    class loss_cross_tokenizer_distillation_
    {
    public:

        typedef cross_tokenizer_target training_label_type;
        typedef unsigned long output_label_type;

        loss_cross_tokenizer_distillation_() = default;

        void set_ignore_index(long idx) { ignore_index_ = idx; }
        long get_ignore_index() const { return ignore_index_; }

        void set_temperature(double t)
        {
            DLIB_CASSERT(t > 0.0, "The temperature must be positive, got " << t);
            temperature_ = t;
        }
        double get_temperature() const { return temperature_; }

        void set_alpha(double a)
        {
            DLIB_CASSERT(0.0 <= a && a <= 1.0, "alpha must lie in [0,1], got " << a);
            alpha_ = a;
        }
        double get_alpha() const { return alpha_; }

        void set_weight_bound(double b)
        {
            DLIB_CASSERT(b > 0.0, "The weight bound must be positive, got " << b);
            weight_bound_ = b;
        }
        double get_weight_bound() const { return weight_bound_; }

        template <typename SUB_TYPE, typename label_iterator>
        void to_label (
            const tensor& input_tensor,
            const SUB_TYPE& sub,
            label_iterator iter
        ) const
        {
            const tensor& output = sub.get_output();
            DLIB_CASSERT(output.k() == 1);
            DLIB_CASSERT(input_tensor.num_samples() == output.num_samples());
            const long positions = output.nr();
            const long vocab = output.nc();
            const float* out_data = output.host();
            for (long i = 0; i < output.num_samples(); ++i, ++iter)
            {
                const size_t base = tensor_index(output, i, 0, positions - 1, 0);
                long best = 0;
                for (long c = 1; c < vocab; ++c)
                    if (out_data[base + c] > out_data[base + best])
                        best = c;
                *iter = static_cast<unsigned long>(best);
            }
        }

        template <typename const_label_iterator, typename SUBNET>
        double compute_loss_value_and_gradient (
            const tensor& input_tensor,
            const_label_iterator truth,
            SUBNET& sub
        ) const
        {
            const tensor& output = sub.get_output();
            tensor& grad = sub.get_gradient_input();
            DLIB_CASSERT(sub.sample_expansion_factor() == 1);
            DLIB_CASSERT(output.k() == 1, "The logits must be laid out as (samples, 1, positions, vocabulary)");
            DLIB_CASSERT(input_tensor.num_samples() == output.num_samples());
            DLIB_CASSERT(have_same_dimensions(output, grad));

            grad = 0;
            const long samples = output.num_samples();
            const long positions = output.nr();
            const long vocab = output.nc();

            /* Both terms read the softmax of the same rows: each row is read once for its
               log-sum-exp and once for its gradient, which carries both terms. */
            cross_tokenizer_impl::batch_rows rows(samples, positions);
            if (alpha_ < 1)
            {
                // The cross-entropy over the positions whose target is not ignored.
                const_label_iterator it = truth;
                for (long i = 0; i < samples; ++i, ++it)
                {
                    const cross_tokenizer_target& t = *it;
                    DLIB_CASSERT(t.hard.size() == positions, "The hard targets must have one entry per position: "
                        "got " << t.hard.size() << " for " << positions << " positions");
                    for (long p = 0; p < positions; ++p)
                    {
                        const unsigned long y = t.hard(p);
                        if (ignore_index_ >= 0 && static_cast<long>(y) == ignore_index_)
                            continue;
                        DLIB_CASSERT(y < static_cast<unsigned long>(vocab),
                            "Target class " << y << " >= vocab_size " << vocab);
                        rows.add(i, p, y);
                    }
                }
            }
            const long hard_rows = rows.size();
            std::vector<cross_tokenizer_impl::kept_chunk> kept;
            if (alpha_ > 0)
            {
                kept = cross_tokenizer_impl::select_chunks(truth, samples, positions, vocab, ignore_index_);
                const_label_iterator it = truth;
                long sample = 0;
                for (const cross_tokenizer_impl::kept_chunk& c : kept)
                {
                    for (; sample < c.sample; ++sample)
                        ++it;
                    for (long p = c.begin; p < c.end; ++p)
                        rows.add(c.sample, p, (*it).hard(p));
                }
            }
            if (rows.size() == 0)
                return 0;
            rows.compute_lse(output);

            double loss = 0;
            std::vector<float> coefficient(static_cast<size_t>(rows.size()), 0.0f);
            if (hard_rows > 0)
            {
                double lost = 0;
                for (long r = 0; r < hard_rows; ++r)
                    lost -= rows.log_prob(r);
                loss += (1 - alpha_) * lost / hard_rows;
                std::fill(coefficient.begin(), coefficient.begin() + hard_rows,
                    static_cast<float>((1 - alpha_) / hard_rows));
            }
            if (!kept.empty())
                loss += alpha_ * cross_tokenizer_impl::chunk_terms(kept, rows, temperature_, alpha_,
                    weight_bound_, coefficient) / static_cast<double>(kept.size());
            rows.add_gradient(output, coefficient, grad);
            return loss;
        }

        friend void serialize(const loss_cross_tokenizer_distillation_& item, std::ostream& out)
        {
            serialize("loss_cross_tokenizer_distillation_", out);
            serialize(item.ignore_index_, out);
            serialize(item.temperature_, out);
            serialize(item.alpha_, out);
            serialize(item.weight_bound_, out);
        }

        friend void deserialize(loss_cross_tokenizer_distillation_& item, std::istream& in)
        {
            std::string version;
            deserialize(version, in);
            if (version != "loss_cross_tokenizer_distillation_")
                throw serialization_error("Unexpected version found while deserializing "
                    "dlib::loss_cross_tokenizer_distillation_.");
            deserialize(item.ignore_index_, in);
            deserialize(item.temperature_, in);
            deserialize(item.alpha_, in);
            deserialize(item.weight_bound_, in);
        }

        friend std::ostream& operator<<(std::ostream& out, const loss_cross_tokenizer_distillation_& item)
        {
            out << "loss_cross_tokenizer_distillation (ignore_index=" << item.ignore_index_
                << ", temperature=" << item.temperature_ << ", alpha=" << item.alpha_
                << ", weight_bound=" << item.weight_bound_ << ")";
            return out;
        }

        friend void to_xml(const loss_cross_tokenizer_distillation_& item, std::ostream& out)
        {
            out << "<loss_cross_tokenizer_distillation ignore_index='" << item.ignore_index_
                << "' temperature='" << item.temperature_ << "' alpha='" << item.alpha_
                << "' weight_bound='" << item.weight_bound_ << "'/>\n";
        }

    private:
        long ignore_index_ = -1;
        double temperature_ = 100;
        double alpha_ = 0.5;
        double weight_bound_ = 8;
    };

    template <typename SUBNET>
    using loss_cross_tokenizer_distillation = add_loss_layer<loss_cross_tokenizer_distillation_, SUBNET>;

// ----------------------------------------------------------------------------------------

    template <typename engine_type>
    void score_text_tokens (
        engine_type& teacher,
        const std::vector<int>& ids,
        long window,
        std::vector<float>& log_probs,
        bool keep_first = false
    )
    {
        const long lead = keep_first ? 1 : 0;
        DLIB_CASSERT(window >= 2 + lead, "A window scores a token after one token of its own at least, got "
            << window << (keep_first ? " with the first token kept" : ""));
        const long n = static_cast<long>(ids.size());
        log_probs.assign(ids.size(), std::numeric_limits<float>::quiet_NaN());
        if (n < 2)
            return;
        /* The text is read in runs of body tokens that overlap by half, every window after the
           first starting with the first token of the text when it is kept. A token takes its
           score from the earliest run that holds it after the run before has passed it by: the
           run that gives it the longest context. */
        const long body = window - lead;
        const long half = std::max(1L, body / 2);
        std::vector<int> part;
        std::vector<long> rows;
        std::vector<unsigned long> targets;
        std::vector<float> lse, scores;
        for (long start = lead; ; start += half)
        {
            const long first = start == lead ? 0 : start;
            const long end = std::min(n, start + body);
            part.clear();
            if (first != 0)
                part.insert(part.end(), ids.begin(), ids.begin() + lead);
            part.insert(part.end(), ids.begin() + first, ids.begin() + end);
            const long len = static_cast<long>(part.size());
            // The index in ids of the token at position 0 of part, the kept token aside.
            const long offset = first != 0 ? first - lead : 0;
            teacher.set_context(len, 0);
            const tensor& logits = teacher.forward_prefill(part);
            DLIB_CASSERT(logits.num_samples() == 1 && logits.k() == 1 && logits.nr() == len,
                "The teacher returned " << logits.nr() << " positions for a window of " << len);
            const long vocab = logits.nc();
            const long from = first == 0 ? 0 : lead + body - half - 1;
            // The rows of the positions scored, read where the logits live (tt::log_softmax_rows()).
            rows.clear();
            targets.clear();
            for (long t = from; t + 1 < len; ++t)
            {
                const int target = part[static_cast<size_t>(t + 1)];
                DLIB_CASSERT(target >= 0 && target < vocab, "Token " << target << " out of the vocabulary");
                rows.push_back(t);
                targets.push_back(static_cast<unsigned long>(target));
            }
            tt::log_softmax_rows(lse, scores, logits, rows, targets);
            for (long t = from; t + 1 < len; ++t)
                log_probs[static_cast<size_t>(offset + t + 1)] = scores[static_cast<size_t>(t - from)];
            if (end == n)
                break;
        }
    }

// ----------------------------------------------------------------------------------------

}

#endif // DLIB_DISTILLATION_TRACES_H_
