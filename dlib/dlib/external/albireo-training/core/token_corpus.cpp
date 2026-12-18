// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "token_corpus.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace albireo
{
namespace training
{
    token_corpus::token_corpus(long vocabulary)
        : vocabulary_(vocabulary), wide_(vocabulary <= 0 || vocabulary > 65536)
    {
    }

    namespace
    {
        void check_tokens(const std::vector<int>& tokens, long vocabulary)
        {
            for (int t : tokens)
                if (t < 0 || (vocabulary > 0 && t >= vocabulary))
                    throw std::invalid_argument("token_corpus: a token out of the vocabulary");
        }

        // The tokens of a text at the end of a stream, which grow() made room for.
        template <typename T>
        void append(std::vector<T>& to, const std::vector<int>& tokens)
        {
            for (int t : tokens)
                to.push_back(static_cast<T>(t));
        }
    }

    void token_corpus::set_capacity_bound(long long tokens)
    {
        capacity_bound_ = tokens > 0 ? static_cast<size_t>(tokens) : 0;
    }

    double token_corpus::weight(bool chunked) const
    {
        return chunked ? 1.0 + 5.0 / (wide_ ? 4.0 : 2.0) : 1.0;
    }

    size_t token_corpus::room(bool examples, bool chunked) const
    {
        if (capacity_bound_ == 0)
            return static_cast<size_t>(-1);
        // The other stream counts for its capacity: the tokens it reserved take their memory as its tokens do.
        const bool other_chunked = examples ? !document_chunk_lengths_.empty() : !example_chunk_lengths_.empty();
        const double other = weight(other_chunked) * static_cast<double>(capacity_of(!examples));
        const double bound = static_cast<double>(capacity_bound_);
        return other >= bound ? 0 : static_cast<size_t>((bound - other) / weight(chunked));
    }

    long long token_corpus::bound_tokens(bool examples, size_t more, bool chunked) const
    {
        size_t docs = document_tokens(), exs = example_tokens();
        bool docs_chunked = !document_chunk_lengths_.empty(), exs_chunked = !example_chunk_lengths_.empty();
        if (examples)
        {
            exs += more;
            exs_chunked = exs_chunked || chunked;
        }
        else
        {
            docs += more;
            docs_chunked = docs_chunked || chunked;
        }
        return static_cast<long long>(std::ceil(weight(docs_chunked) * static_cast<double>(docs) +
            weight(exs_chunked) * static_cast<double>(exs)));
    }

    long long token_corpus::reserved_tokens() const
    {
        return static_cast<long long>(std::ceil(weight(!document_chunk_lengths_.empty()) *
            static_cast<double>(capacity_of(false)) + weight(!example_chunk_lengths_.empty()) *
            static_cast<double>(capacity_of(true))));
    }

    namespace
    {
        // Whether a chunk of a text of count tokens may be kept, before the rules of order (keep_chunks()).
        bool chunk_in(const text_chunk& c, size_t count)
        {
            return c.begin < c.end && c.end <= count;
        }

        bool any_chunk(const std::vector<text_chunk>& chunks, size_t count)
        {
            for (const text_chunk& c : chunks)
                if (chunk_in(c, count))
                    return true;
            return false;
        }
    }

    void token_corpus::grow(bool examples, size_t needed, bool chunked)
    {
        /*
            The stream grows geometrically, as push_back() grows it: a reserve() of the exact size at each text would
            copy the whole stream each time. Under a bound, it reserves no more than the room the bound leaves beside
            the capacity of the other stream, unless the text itself needs more: the other stream then gives back
            the room it reserved beyond its tokens first. Beside a stream that holds tokens, it takes half of the
            room left free at most, so that the other one grows in the other half without such a copy at each text.
        */
        const size_t capacity = capacity_of(examples);
        if (capacity >= needed)
            return;
        size_t limit = room(examples, chunked);
        if (capacity_bound_ > 0)
        {
            const bool other = !examples;
            const size_t other_size = other ? example_tokens() : document_tokens();
            if (needed > limit && capacity_of(other) > other_size)
            {
                fit_capacity(other, other_size);
                limit = room(examples, chunked);
            }
            if (other_size > 0 && limit > needed)
                limit = needed + (limit - needed) / 2;
        }
        const size_t target = std::max(needed, std::min(2 * capacity, limit));
        if (wide_)
            (examples ? examples_wide_ : documents_wide_).reserve(target);
        else
            (examples ? examples_ : documents_).reserve(target);
    }

    namespace
    {
        // Room for one more value in v, doubling from 1, so that the push_back() that follows cannot throw.
        template <typename T>
        void room_for_one(std::vector<T>& v)
        {
            if (v.size() == v.capacity())
                v.reserve(std::max<size_t>(1, 2 * v.size()));
        }
    }

    void token_corpus::add_document(const std::vector<int>& tokens, const std::vector<text_chunk>& chunks)
    {
        check_tokens(tokens, vocabulary_);
        if (tokens.empty())
            return;
        const size_t first = document_tokens(), needed = first + tokens.size();
        const bool chunked_text = any_chunk(chunks, tokens.size());
        /*
            Every allocation before the first change (0.18.0): a failure leaves the texts, the tokens and the chunks
            of the corpus as they were, and gives back the arrays reserved for the first chunk of the text that failed.
        */
        try
        {
            grow(false, needed, !document_chunk_lengths_.empty() || chunked_text);
            reserve_chunks(false, needed, chunked_text);
            room_for_one(document_ends_);
        }
        catch (...)
        {
            release_empty_chunks(false);
            throw;
        }
        if (wide_)
            append(documents_wide_, tokens);
        else
            append(documents_, tokens);
        document_ends_.push_back(document_tokens());
        ++document_count_;
        keep_chunks(false, first, tokens.size(), chunks);
    }

    void token_corpus::add_example(const std::vector<int>& prompt, const std::vector<int>& response,
        const std::vector<text_chunk>& chunks)
    {
        check_tokens(prompt, vocabulary_);
        check_tokens(response, vocabulary_);
        const size_t start = example_tokens(), first = start + prompt.size(), needed = first + response.size();
        const bool chunked_text = any_chunk(chunks, response.size());
        try
        {
            grow(true, needed, !example_chunk_lengths_.empty() || chunked_text);
            reserve_chunks(true, needed, chunked_text);
            room_for_one(example_starts_);
            room_for_one(response_starts_);
            if (scored_.capacity() < needed)
                scored_.reserve(std::max(needed, 2 * scored_.capacity()));
        }
        catch (...)
        {
            release_empty_chunks(true);
            throw;
        }
        example_starts_.push_back(start);
        response_starts_.push_back(first);
        if (wide_)
        {
            append(examples_wide_, prompt);
            append(examples_wide_, response);
        }
        else
        {
            append(examples_, prompt);
            append(examples_, response);
        }
        scored_.insert(scored_.end(), prompt.size(), false);
        scored_.insert(scored_.end(), response.size(), true);
        ++example_count_;
        keep_chunks(true, first, response.size(), chunks);
    }

    void token_corpus::reserve_chunks(bool examples, size_t needed, bool chunked_text)
    {
        std::vector<uint8_t>& lengths = examples ? example_chunk_lengths_ : document_chunk_lengths_;
        std::vector<float>& values = examples ? example_chunk_log_probs_ : document_chunk_log_probs_;
        // A stream without chunks keeps none of its five bytes a token, and the text of a stream that holds some
        // takes them whatever its own.
        if (!chunked_text && lengths.empty())
            return;
        /*
            The arrays follow the capacity of their stream rather than a growth of their own. At the first chunk of a
            stream, which grew as a stream without chunks, that capacity is brought within the room the bound leaves
            a stream with chunks, the other stream giving back the room it reserved beyond its tokens when the tokens
            of this one need it, so that the streams and the arrays stay within the bound together.
        */
        if (lengths.empty())
        {
            size_t limit = room(examples, true);
            const bool other = !examples;
            const size_t other_size = other ? example_tokens() : document_tokens();
            if (limit < needed && capacity_of(other) > other_size)
            {
                fit_capacity(other, other_size);
                limit = room(examples, true);
            }
            limit = std::max(needed, std::min(limit, capacity_of(examples)));
            if (capacity_of(examples) > limit)
                fit_capacity(examples, limit);
        }
        // Each array on its own: after a failure between the two, the next text reserves the one left short.
        const size_t capacity = std::max(needed, capacity_of(examples));
        if (lengths.capacity() < needed)
            lengths.reserve(capacity);
        if (values.capacity() < needed)
            values.reserve(capacity);
    }

    void token_corpus::release_empty_chunks(bool examples)
    {
        std::vector<uint8_t>& lengths = examples ? example_chunk_lengths_ : document_chunk_lengths_;
        std::vector<float>& values = examples ? example_chunk_log_probs_ : document_chunk_log_probs_;
        if (lengths.empty())
        {
            std::vector<uint8_t>().swap(lengths);
            std::vector<float>().swap(values);
        }
    }

    void token_corpus::keep_chunks(bool examples, size_t first, size_t count, const std::vector<text_chunk>& chunks)
    {
        std::vector<uint8_t>& lengths = examples ? example_chunk_lengths_ : document_chunk_lengths_;
        std::vector<float>& values = examples ? example_chunk_log_probs_ : document_chunk_log_probs_;
        if (!any_chunk(chunks, count) && lengths.empty())
            return;
        // Within the capacity reserve_chunks() gave the arrays: nothing here allocates.
        const size_t size = examples ? example_tokens() : document_tokens();
        lengths.resize(size, 0);
        values.resize(size, 0.0f);
        size_t end_of_last = 0;
        for (const text_chunk& c : chunks)
        {
            const float lp = c.log_prob;
            if (!chunk_in(c, count) || c.begin < end_of_last || c.end - c.begin > max_chunk_tokens ||
                    !(lp <= 0.0f && lp > -1e30f))
                continue;
            const size_t last = first + c.end - 1;
            lengths[last] = static_cast<uint8_t>(c.end - c.begin);
            values[last] = lp;
            end_of_last = c.end;
            ++chunk_count_;
        }
    }

    size_t token_corpus::capacity_of(bool examples) const
    {
        return examples ? (wide_ ? examples_wide_.capacity() : examples_.capacity()) :
            (wide_ ? documents_wide_.capacity() : documents_.capacity());
    }

    namespace
    {
        // A copy of v with the capacity given, at least its size.
        template <typename T>
        std::vector<T> copy_with_capacity(const std::vector<T>& v, size_t capacity)
        {
            std::vector<T> fitted;
            fitted.reserve(std::max(capacity, v.size()));
            fitted.assign(v.begin(), v.end());
            return fitted;
        }
    }

    void token_corpus::fit_capacity(bool examples, size_t capacity)
    {
        /*
            The copies first, then the swaps, which cannot throw (0.18.0): a failure leaves the stream and the
            arrays of its chunks as they were. The arrays of the chunks follow the capacity of their stream.
        */
        std::vector<uint8_t>& lengths = examples ? example_chunk_lengths_ : document_chunk_lengths_;
        std::vector<float>& values = examples ? example_chunk_log_probs_ : document_chunk_log_probs_;
        std::vector<uint8_t> fitted_lengths;
        std::vector<float> fitted_values;
        if (!lengths.empty())
        {
            fitted_lengths = copy_with_capacity(lengths, capacity);
            fitted_values = copy_with_capacity(values, capacity);
        }
        if (wide_)
        {
            std::vector<int32_t>& stream = examples ? examples_wide_ : documents_wide_;
            std::vector<int32_t> fitted = copy_with_capacity(stream, capacity);
            stream.swap(fitted);
        }
        else
        {
            std::vector<uint16_t>& stream = examples ? examples_ : documents_;
            std::vector<uint16_t> fitted = copy_with_capacity(stream, capacity);
            stream.swap(fitted);
        }
        if (!lengths.empty())
        {
            lengths.swap(fitted_lengths);
            values.swap(fitted_values);
        }
        else
            release_empty_chunks(examples);
    }

    size_t token_corpus::chunk_length(bool examples, size_t at) const
    {
        const std::vector<uint8_t>& lengths = examples ? example_chunk_lengths_ : document_chunk_lengths_;
        return at < lengths.size() ? lengths[at] : 0;
    }

    float token_corpus::chunk_log_prob(bool examples, size_t at) const
    {
        const std::vector<float>& values = examples ? example_chunk_log_probs_ : document_chunk_log_probs_;
        return at < values.size() ? values[at] : 0.0f;
    }

    size_t token_corpus::bytes() const
    {
        return documents_.capacity() * sizeof(uint16_t) + examples_.capacity() * sizeof(uint16_t) +
            documents_wide_.capacity() * sizeof(int32_t) + examples_wide_.capacity() * sizeof(int32_t) +
            scored_.capacity() / 8 + (document_ends_.capacity() + example_starts_.capacity() +
            response_starts_.capacity()) * sizeof(size_t) + document_chunk_lengths_.capacity() +
            example_chunk_lengths_.capacity() + (document_chunk_log_probs_.capacity() +
            example_chunk_log_probs_.capacity()) * sizeof(float);
    }

    void token_corpus::example_sequences(size_t k, std::vector<int>& prompt, std::vector<int>& response) const
    {
        const size_t begin = example_starts_[k], middle = response_starts_[k];
        const size_t end = k + 1 < example_starts_.size() ? example_starts_[k + 1] : example_tokens();
        prompt.clear();
        response.clear();
        for (size_t at = begin; at < middle; ++at)
            prompt.push_back(example_token(at));
        for (size_t at = middle; at < end; ++at)
            response.push_back(example_token(at));
    }

    std::vector<std::vector<int>> token_corpus::document_sequences() const
    {
        std::vector<std::vector<int>> out;
        out.reserve(document_ends_.size());
        size_t from = 0;
        for (size_t end : document_ends_)
        {
            std::vector<int> d;
            d.reserve(end - from);
            for (size_t at = from; at < end; ++at)
                d.push_back(document_token(at));
            out.push_back(std::move(d));
            from = end;
        }
        return out;
    }

    void token_corpus::clear()
    {
        std::vector<uint16_t>().swap(documents_);
        std::vector<uint16_t>().swap(examples_);
        std::vector<int32_t>().swap(documents_wide_);
        std::vector<int32_t>().swap(examples_wide_);
        std::vector<bool>().swap(scored_);
        std::vector<size_t>().swap(document_ends_);
        std::vector<size_t>().swap(example_starts_);
        std::vector<size_t>().swap(response_starts_);
        std::vector<uint8_t>().swap(document_chunk_lengths_);
        std::vector<uint8_t>().swap(example_chunk_lengths_);
        std::vector<float>().swap(document_chunk_log_probs_);
        std::vector<float>().swap(example_chunk_log_probs_);
        document_count_ = 0;
        example_count_ = 0;
        chunk_count_ = 0;
    }

    size_t document_windows(const token_corpus& c, long window, size_t from, std::vector<token_window>& windows)
    {
        const size_t len = c.document_tokens(), w = static_cast<size_t>(window);
        size_t start = from;
        for (; start + 1 < len; start += w)
        {
            token_window one;
            one.start = start;
            windows.push_back(one);
            if (start + w >= len)
                return start + w;
        }
        return start;
    }

    size_t example_windows(const token_corpus& c, long window, size_t from, std::vector<token_window>& windows)
    {
        const size_t len = c.example_tokens(), w = static_cast<size_t>(window);
        size_t start = from;
        for (; start + 1 < len; start += w)
        {
            bool scores = false;
            for (size_t at = start; at < start + w && at + 1 < len && !scores; ++at)
                scores = c.example_scored(at + 1);
            // A window that scores nothing is left out; the last one, which tokens appended later may complete,
            // is considered again then.
            if (scores)
            {
                token_window one;
                one.start = start;
                one.examples = true;
                windows.push_back(one);
            }
            else if (start + w >= len)
                return start;
        }
        return start;
    }

    void read_window(const token_corpus& c, const token_window& w, long window, unsigned long ignored,
        dlib::matrix<int, 0, 1>& x, dlib::matrix<unsigned long, 0, 1>& y, std::vector<window_chunk>* chunks)
    {
        x.set_size(window);
        y.set_size(window);
        if (chunks)
            chunks->clear();
        const size_t len = std::min(w.end, w.examples ? c.example_tokens() : c.document_tokens());
        for (long t = 0; t < window; ++t)
        {
            const size_t at = w.start + static_cast<size_t>(t);
            x(t) = at < len ? (w.examples ? c.example_token(at) : c.document_token(at)) : 0;
            const bool scores = at + 1 < len && (!w.examples || c.example_scored(at + 1));
            y(t) = scores ? static_cast<unsigned long>(w.examples ? c.example_token(at + 1) :
                c.document_token(at + 1)) : ignored;
            /*
                The chunk the target of the position ends, when the window holds it whole: its tokens
                [at + 2 - length, at + 2) take the positions [t + 1 - length, t + 1).
            */
            if (!chunks || !scores)
                continue;
            const long length = static_cast<long>(c.chunk_length(w.examples, at + 1));
            if (length == 0 || t + 1 - length < 0)
                continue;
            bool whole = true;
            for (long p = t + 1 - length; p < t && whole && w.examples; ++p)
                whole = c.example_scored(w.start + static_cast<size_t>(p) + 1);
            if (!whole)
                continue;
            window_chunk one;
            one.begin = t + 1 - length;
            one.end = t + 1;
            one.log_prob = c.chunk_log_prob(w.examples, at + 1);
            chunks->push_back(one);
        }
    }
}
}
