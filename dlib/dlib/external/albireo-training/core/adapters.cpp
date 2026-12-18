// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "adapters.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <sys/stat.h>

#include <dlib/data_io/gguf_weight_loader.h>
#include <dlib/data_io/language_model_data.h>
#include <dlib/dnn.h>
#include <dlib/dnn/finetuning_data.h>
#include <dlib/tokenizer/hf_tokenizer.h>

#include "../../albireo/common/platform.h"
#include "../../albireo/host/crypto.h"
#include "round.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace albireo
{
namespace training
{
    namespace
    {
        dlib::adapter_method method_of(const std::string& name)
        {
            if (name == "lora") return dlib::adapter_method::lora;
            if (name == "dora") return dlib::adapter_method::dora;
            throw std::invalid_argument("adapters: an unknown method, " + name);
        }

        dlib::adapter_plan plan_of(const adapter_settings& s)
        {
            if (s.rank < 1 || s.rank > 256)
                throw std::invalid_argument("adapters: a rank out of its bounds");
            if (s.alpha < 0 || s.alpha > 4096)
                throw std::invalid_argument("adapters: a scale out of its bounds");
            if (s.max_width < 0)
                throw std::invalid_argument("adapters: a width out of its bounds");
            dlib::adapter_plan plan;
            plan.rank = s.rank;
            plan.method = method_of(s.method);
            plan.alpha = s.alpha > 0 ? s.alpha : static_cast<double>(s.rank);
            plan.attention_query = true;
            plan.attention_value = true;
            plan.projection = s.feed_forward;
            plan.max_width = s.max_width;
            return plan;
        }

        // The container at path, read as a file of this computer and not through a link.
        void open_container(const std::string& path, std::unique_ptr<dlib::gguf_reader>& reader,
            dlib::model_spec& spec)
        {
            if (path.empty())
                throw std::invalid_argument("adapters: no container given");
            if (is_link(path))
                throw std::invalid_argument("adapters: the container is a link");
            try
            {
                reader.reset(new dlib::gguf_reader(path));
            }
            catch (const std::exception& e)
            {
                throw std::invalid_argument(std::string("adapters: the container cannot be read, ") + e.what());
            }
            spec = dlib::detect_model(*reader);
            const dlib::compat_result c = dlib::check_compatibility(spec, false);
            if (!c.blockers.empty())
                throw std::invalid_argument("adapters: the engine cannot run this model, " + c.blockers.front());
            if (spec.hybrid() || spec.n_experts > 0)
                throw std::invalid_argument("adapters: a dense decoder is needed to train adapters");
            if (spec.embedding_model)
                throw std::invalid_argument("adapters: this container holds no decoder");
            if (spec.vocab_size <= 0)
                throw std::invalid_argument("adapters: this container declares no vocabulary");
        }

        // The container loaded into an engine, its weights left as the file stores them.
        void load_engine(dlib::runtime_transformer& rt, dlib::gguf_reader& reader, const dlib::model_spec& spec)
        {
            dlib::gguf_load_options options;
            options.verbose = false;
            rt.set_quantized_at_rest(true);
            rt.load(reader, spec, options);
            rt.set_context(0);
        }

        /* The precision a merged container is written in: that of a container of floats, which keeps
           the adapted weights as the engine computed them, and eight bits for a quantized one. */
        dlib::ggml_type merged_type(const dlib::gguf_reader& reader)
        {
            const dlib::gguf_tensor_info* t = reader.find_tensor("blk.0.attn_q.weight");
            if (t != nullptr && (t->type == dlib::ggml_type::F32 || t->type == dlib::ggml_type::F16 ||
                t->type == dlib::ggml_type::BF16))
                return t->type;
            return dlib::ggml_type::Q8_0;
        }

        size_t configure(dlib::runtime_transformer& rt, const adapter_settings& settings, unsigned long seed)
        {
            const size_t count = rt.configure_adapters(plan_of(settings), seed);
            if (count == 0)
                throw std::invalid_argument("adapters: the plan adapts no projection of this model");
            return count;
        }

        /*
            The adapters of a container, trained on the windows of a corpus: the parameters of the
            trainable are the packed matrices of the adapters, and the weights of the model stay as
            its container holds them, quantized when it stores them so.
        */
        class adapter_trainable : public trainable
        {
        public:
            adapter_trainable(const std::string& path, const adapter_settings& settings,
                const std::vector<std::vector<int>>& documents, const std::vector<supervised_tokens>& examples,
                const training_options& o)
                : path_(path), settings_(settings), options_(o), rnd_(o.seed)
            {
                std::unique_ptr<dlib::gguf_reader> reader;
                dlib::model_spec spec;
                open_container(path, reader, spec);
                const auto in_vocabulary = [&](const std::vector<int>& tokens) {
                    for (int t : tokens)
                        if (t < 0 || t >= spec.vocab_size)
                            throw std::invalid_argument("adapters: a token out of the vocabulary of the model");
                };
                for (const std::vector<int>& d : documents)
                    in_vocabulary(d);
                const long window = o.window > 0 ? o.window : 256;
                const long example_window = o.window > 0 ? o.window : 1024;
                // An answer that the window of the examples cannot hold with one token of its question is learned as
                // a text of its own, its question left out all the same (D30).
                std::vector<std::vector<int>> texts;
                for (const supervised_tokens& e : examples)
                    if (static_cast<long>(e.response.size()) > example_window)
                    {
                        in_vocabulary(e.response);
                        texts.push_back(e.response);
                    }
                std::vector<dlib::matrix<int, 0, 1>> x;
                std::vector<dlib::matrix<unsigned long, 0, 1>> y;
                const unsigned long ignored = static_cast<unsigned long>(spec.vocab_size);
                if (!texts.empty())
                {
                    texts.insert(texts.begin(), documents.begin(), documents.end());
                    dlib::build_causal_lm_dataset(texts, window, window, 0, ignored, true, x, y);
                }
                else if (!documents.empty())
                    dlib::build_causal_lm_dataset(documents, window, window, 0, ignored, true, x, y);
                /*
                    The examples, one window each, the prompt left out of the loss so that the model learns the
                    answers and never the questions; the head of a prompt longer than the window goes, the answer
                    and the recent context staying (D30). Their window holds 1024 tokens unless the options give
                    one, a passage, its task and an answer within the bounds of a request of a master fitting in it.
                */
                if (!examples.empty())
                {
                    std::vector<dlib::supervised_example> supervised;
                    for (const supervised_tokens& e : examples)
                    {
                        in_vocabulary(e.prompt);
                        in_vocabulary(e.response);
                        if (static_cast<long>(e.response.size()) > example_window)
                            continue;
                        dlib::supervised_example one;
                        one.prompt = e.prompt;
                        one.response = e.response;
                        supervised.push_back(std::move(one));
                    }
                    std::vector<dlib::matrix<int, 0, 1>> sx;
                    std::vector<dlib::matrix<unsigned long, 0, 1>> sy;
                    dlib::build_supervised_finetuning_dataset(supervised, example_window, 0, ignored,
                        dlib::sequence_overflow_policy::truncate_prompt_head, sx, sy);
                    for (size_t k = 0; k < sx.size(); ++k)
                    {
                        // The positions after the last one scored change nothing before them, the attention being
                        // causal, and score nothing: the window ends there, its padding never computed.
                        long last = sx[k].size() - 1;
                        while (last > 0 && sy[k](last) == ignored)
                            --last;
                        dlib::matrix<int, 0, 1> ex(last + 1);
                        dlib::matrix<unsigned long, 0, 1> ey(last + 1);
                        for (long t = 0; t <= last; ++t)
                        {
                            ex(t) = sx[k](t);
                            ey(t) = sy[k](t);
                        }
                        x.push_back(std::move(ex));
                        y.push_back(std::move(ey));
                    }
                }
                std::vector<dlib::matrix<int, 0, 1>> train_x, eval_x;
                std::vector<dlib::matrix<unsigned long, 0, 1>> train_y, eval_y;
                dlib::split_training_dataset(x, y, o.held_out, o.seed, train_x, train_y, eval_x, eval_y);
                // A small corpus keeps one window to evaluate on, as soon as it gives two.
                if (eval_x.empty() && train_x.size() >= 2)
                {
                    eval_x.push_back(std::move(train_x.back()));
                    eval_y.push_back(std::move(train_y.back()));
                    train_x.pop_back();
                    train_y.pop_back();
                }
                if (train_x.empty() || eval_x.empty())
                    throw std::invalid_argument("adapters: a corpus too short for one window to train on and one "
                        "to evaluate");
                if (eval_x.size() > o.max_evaluation_windows)
                {
                    eval_x.resize(o.max_evaluation_windows);
                    eval_y.resize(o.max_evaluation_windows);
                }
                for (size_t k = 0; k < train_x.size(); ++k)
                    training_.push_back(sequence_of(train_x[k], train_y[k], ignored));
                for (size_t k = 0; k < eval_x.size(); ++k)
                    evaluation_.push_back(sequence_of(eval_x[k], eval_y[k], ignored));
                load_engine(rt_, *reader, spec);
                configure(rt_, settings_, o.seed);
                moment_.copy_size(rt_.adapter_parameters());
                moment_ = 0;
                variance_.copy_size(moment_);
                variance_ = 0;
                update_.copy_size(moment_);
                update_ = 0;
                layout_ = rt_.adapter_layout();
                block_steps_.assign(layout_.num_blocks(), 0);
            }

            dlib::parameter_layout layout() override { return layout_; }

            void get_parameters(std::vector<float>& out) override
            {
                const dlib::tensor& t = rt_.adapter_parameters();
                out.assign(t.host(), t.host() + t.size());
            }

            void set_parameters(const std::vector<float>& in) override
            {
                dlib::tensor& t = rt_.adapter_parameters();
                if (in.size() != t.size())
                    throw std::invalid_argument("adapters: parameters of another geometry");
                std::copy(in.begin(), in.end(), t.host_write_only());
            }

            double tokens_per_step() override
            {
                // The windows of documents and of examples differ in length: their mean.
                double tokens = 0;
                for (const window& w : training_)
                    tokens += static_cast<double>(w.tokens.size());
                return static_cast<double>(options_.batch) * tokens / static_cast<double>(training_.size());
            }

            void select_blocks(const std::vector<bool>& trained) override
            {
                if (!trained.empty() && trained.size() != layout_.num_blocks())
                    throw std::invalid_argument("adapters: a selection of another number of blocks than the layout");
                if (!trained.empty() && std::find(trained.begin(), trained.end(), true) == trained.end())
                    throw std::invalid_argument("adapters: a selection that trains no block");
                trained_ = trained;
            }

            double train_step(std::vector<float>* squares) override
            {
                std::vector<const window*> batch;
                long supervised = 0;
                for (long b = 0; b < options_.batch; ++b)
                {
                    const size_t k = static_cast<size_t>(rnd_.get_random_64bit_number() % training_.size());
                    batch.push_back(&training_[k]);
                    supervised += training_[k].supervised;
                }
                rt_.zero_adapter_gradients();
                const double scale = 1.0 / std::max<long>(1, supervised);
                double loss = 0;
                for (const window* w : batch)
                {
                    long counted = 0;
                    loss += rt_.accumulate_adapter_gradients(w->tokens, w->targets, counted, scale);
                }
                /*
                    AdamW on the adapters alone, the gradient bounded by its norm as the engine does. A selection
                    of blocks restricts the step to them, the norm and the squares included: the other blocks,
                    their moments and their decay stay as they are. Each block counts its own steps, which the
                    correction of the moments of Adam reads, so that a factor that waited a round starts again
                    where it stopped.
                */
                dlib::tensor& parameters = rt_.adapter_parameters();
                const dlib::tensor& gradients = rt_.adapter_gradients();
                std::vector<std::pair<size_t, size_t>> ranges;     // consecutive blocks of the same count joined
                std::vector<long long> counts;
                for (size_t b = 0; b < layout_.num_blocks(); ++b)
                {
                    if (!trained_.empty() && !trained_[b])
                        continue;
                    const dlib::parameter_block& block = layout_.blocks()[b];
                    const long long count = ++block_steps_[b];
                    if (!ranges.empty() && ranges.back().second == block.offset && counts.back() == count)
                        ranges.back().second = block.offset + block.size;
                    else
                    {
                        ranges.push_back(std::make_pair(block.offset, block.offset + block.size));
                        counts.push_back(count);
                    }
                }
                const float* g = gradients.host();
                double norm = 0;
                for (const auto& r : ranges)
                    for (size_t i = r.first; i < r.second; ++i)
                        norm += static_cast<double>(g[i]) * static_cast<double>(g[i]);
                norm = std::sqrt(norm);
                bounded_.copy_size(gradients);
                dlib::tt::affine_transform(bounded_, gradients,
                    norm > 1.0 ? static_cast<float>(1.0 / norm) : 1.0f, 0.0f);
                if (squares)
                {
                    const float* b = bounded_.host();
                    if (squares->size() != bounded_.size())
                        squares->assign(bounded_.size(), 0.0f);
                    for (const auto& r : ranges)
                        for (size_t i = r.first; i < r.second; ++i)
                            (*squares)[i] += b[i] * b[i];
                }
                update_ = 0;
                for (size_t k = 0; k < ranges.size(); ++k)
                    dlib::tt::compute_adam_update(ranges[k].first, ranges[k].second, update_, moment_, variance_,
                        static_cast<float>(counts[k]), static_cast<float>(options_.learning_rate),
                        static_cast<float>(options_.weight_decay), 0.9f, 0.99f, parameters, bounded_);
                dlib::tt::add(parameters, parameters, update_);
                return loss * scale;
            }

            double evaluation_loss() override
            {
                double total = 0;
                long count = 0;
                for (const window& w : evaluation_)
                {
                    long counted = 0;
                    total += rt_.evaluate_loss(w.tokens, w.targets, counted);
                    count += counted;
                }
                return count > 0 ? total / static_cast<double>(count) : 0;
            }

        private:
            // A window as the engine takes it: its tokens, and -1 at every position left out of the loss.
            struct window
            {
                std::vector<int> tokens, targets;
                long supervised = 0;
            };

            static window sequence_of(const dlib::matrix<int, 0, 1>& x, const dlib::matrix<unsigned long, 0, 1>& y,
                unsigned long ignored)
            {
                window w;
                for (long t = 0; t < x.size(); ++t)
                {
                    w.tokens.push_back(x(t));
                    const bool scored = y(t) != ignored;
                    w.targets.push_back(scored ? static_cast<int>(y(t)) : -1);
                    if (scored)
                        ++w.supervised;
                }
                return w;
            }

            std::string path_;
            adapter_settings settings_;
            training_options options_;
            dlib::rand rnd_;
            dlib::runtime_transformer rt_;
            dlib::resizable_tensor moment_, variance_, update_, bounded_;
            dlib::parameter_layout layout_;
            std::vector<long long> block_steps_;    // the steps of each block, for the correction of Adam
            std::vector<bool> trained_;             // the blocks trained; empty for all of them
            std::vector<window> training_, evaluation_;
        };
    }

    base_model read_base_model(const std::string& path)
    {
        std::unique_ptr<dlib::gguf_reader> reader;
        dlib::model_spec spec;
        open_container(path, reader, spec);
        base_model out;
        out.name = spec.model_name;
        out.vocabulary = spec.vocab_size;
        out.bytes = static_cast<long long>(file_size(path));
        out.digest = sha256_file(path);
        if (out.digest.empty())
            throw std::invalid_argument("adapters: the container cannot be read whole");
        return out;
    }

    long long base_model_written(const std::string& path)
    {
#if defined(_WIN32)
        WIN32_FILE_ATTRIBUTE_DATA data;
        if (!GetFileAttributesExW(widen(path).c_str(), GetFileExInfoStandard, &data))
            return -1;
        return static_cast<long long>((static_cast<unsigned long long>(data.ftLastWriteTime.dwHighDateTime) << 32) |
            data.ftLastWriteTime.dwLowDateTime);
#else
        struct stat st;
        if (stat(path.c_str(), &st) != 0)
            return -1;
#if defined(__APPLE__)
        return static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
#else
        return static_cast<long long>(st.st_mtim.tv_sec) * 1000000000LL + st.st_mtim.tv_nsec;
#endif
#endif
    }

    unsigned long long merged_model_bound(const std::string& path, const adapter_settings& settings)
    {
        const dlib::adapter_plan plan = plan_of(settings);
        if (path.empty() || is_link(path))
            throw std::invalid_argument("adapters: the container is no file of this computer");
        std::unique_ptr<dlib::gguf_reader> reader;
        try
        {
            reader.reset(new dlib::gguf_reader(path));
        }
        catch (const std::exception& e)
        {
            throw std::invalid_argument(std::string("adapters: the container cannot be read: ") + e.what());
        }
        const dlib::ggml_type as = merged_type(*reader);
        // The container as it is, then what each projection the plan adapts may take more once merged (the query
        // and the value, the other projections with the feed-forward ones, none wider than the plan takes): its
        // values in the type of the merge, in F16 when its rows cannot hold whole blocks of Q8_0, and the alignment
        // of each tensor. The other tensors are copied as they are.
        static const char* const always[] = { ".attn_q.weight", ".attn_v.weight" };
        static const char* const plain[] = { ".attn_k.weight", ".attn_output.weight", ".ffn_gate.weight",
            ".ffn_up.weight", ".ffn_down.weight" };
        const auto ends_with = [](const std::string& name, const char* suffix) {
            const size_t n = std::strlen(suffix);
            return name.size() > n && name.compare(name.size() - n, n, suffix) == 0;
        };
        unsigned long long bound = file_size(path);
        for (const dlib::gguf_tensor_info& t : reader->tensors())
        {
            bound += 64;
            if (t.dims.size() < 2 || t.name.compare(0, 4, "blk.") != 0)
                continue;
            bool adapted = false;
            for (const char* suffix : always)
                adapted = adapted || ends_with(t.name, suffix);
            for (const char* suffix : plain)
                adapted = adapted || (plan.projection && ends_with(t.name, suffix));
            if (!adapted || (plan.max_width > 0 && static_cast<long long>(t.dims[1]) > plan.max_width))
                continue;
            const unsigned long long n = t.n_elements();
            unsigned long long merged = 2 * n;
            if (as == dlib::ggml_type::F32)
                merged = 4 * n;
            else if (as == dlib::ggml_type::Q8_0 && t.dims[0] % 32 == 0)
                merged = n / 32 * 34;
            if (merged > t.nbytes)
                bound += merged - t.nbytes;
        }
        return bound;
    }

    container_hold::container_hold(const std::string& path)
    {
#if defined(_WIN32)
        const HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE)
            throw std::runtime_error(GetLastError() == ERROR_SHARING_VIOLATION ?
                "the model of Albireo is being written: export again once Albireo is done with it" :
                "the model of Albireo cannot be opened (error " + std::to_string(GetLastError()) + ")");
        handle_ = h;
#else
        (void)path;
#endif
    }

    container_hold::~container_hold()
    {
#if defined(_WIN32)
        if (handle_)
            CloseHandle(static_cast<HANDLE>(handle_));
#endif
    }

    bool base_model_matches(const std::string& path, const base_model& named)
    {
        if (named.digest.size() != 64 || is_link(path) || !file_exists(path))
            return false;
        if (named.bytes > 0 && static_cast<long long>(file_size(path)) != named.bytes)
            return false;
        // A runner told to stop waits for no hash of gigabytes (0.10.0): the hash ends, and the check comes again at
        // the next start of the runner.
        const std::atomic<bool>* stop = thread_stop_flag();
        const std::string digest = sha256_file(path, nullptr, stop);
        if (digest.empty() && stop && stop->load())
            throw unavailable("the runner stops");
        return digest == named.digest;
    }

    void initial_adapters(const std::string& path, const adapter_settings& settings, unsigned long seed,
        dlib::parameter_layout& layout, std::vector<float>& parameters)
    {
        std::unique_ptr<dlib::gguf_reader> reader;
        dlib::model_spec spec;
        open_container(path, reader, spec);
        dlib::runtime_transformer rt;
        load_engine(rt, *reader, spec);
        configure(rt, settings, seed);
        layout = rt.adapter_layout();
        const dlib::tensor& t = rt.adapter_parameters();
        parameters.assign(t.host(), t.host() + t.size());
    }

    std::unique_ptr<trainable> make_adapter_trainable(const std::string& path, const adapter_settings& settings,
        const std::vector<std::vector<int>>& documents, const training_options& options,
        const std::vector<supervised_tokens>& examples)
    {
        if (options.batch < 1 || options.batch > 1024 || options.held_out <= 0 || options.held_out >= 1 ||
            options.learning_rate <= 0 || options.learning_rate > 1 || options.weight_decay < 0 ||
            options.weight_decay > 1 || options.max_evaluation_windows == 0)
            throw std::invalid_argument("adapters: options out of range");
        return std::unique_ptr<trainable>(new adapter_trainable(path, settings, documents, examples, options));
    }

    std::unique_ptr<trainable> make_adapter_trainable(const std::string& path, const adapter_settings& settings,
        const token_corpus& corpus, const training_options& options)
    {
        std::vector<supervised_tokens> examples(corpus.examples());
        for (size_t k = 0; k < examples.size(); ++k)
            corpus.example_sequences(k, examples[k].prompt, examples[k].response);
        return make_adapter_trainable(path, settings, corpus.document_sequences(), options, examples);
    }

    void write_merged_model(const std::string& base_path, const adapter_settings& settings,
        const std::vector<float>& parameters, const std::string& path_out)
    {
        std::unique_ptr<dlib::gguf_reader> reader;
        dlib::model_spec spec;
        open_container(base_path, reader, spec);
        dlib::runtime_transformer rt;
        load_engine(rt, *reader, spec);
        configure(rt, settings, 1);
        dlib::tensor& t = rt.adapter_parameters();
        if (parameters.size() != t.size())
            throw std::invalid_argument("adapters: parameters of another geometry");
        std::copy(parameters.begin(), parameters.end(), t.host_write_only());
        rt.merge_adapters();
        rt.write_merged_gguf(*reader, path_out, merged_type(*reader));
    }

    struct base_tokenizer::impl
    {
        dlib::hf_tokenizer tokenizer;
        std::unique_ptr<dlib::chat_template_formatter> format;
        long vocabulary = 0;
        /*
            The pieces an encoding that reads special pieces would turn into marks of the template: the marks of
            control, of the start, of the end and of the padding, and the pieces the users of the vocabulary defined
            that the chat template writes; never the marks of a call of a tool. By their first byte, the longest
            first.
        */
        std::vector<std::vector<std::string>> marks = std::vector<std::vector<std::string>>(256);
    };

    namespace
    {
        const char* const call_marks[2] = {"<tool_call>", "</tool_call>"};

        // The text without the marks given, read again until none is left, so that a mark removed never joins the
        // two halves of another.
        std::string without_marks(const std::string& text, const std::vector<std::vector<std::string>>& marks)
        {
            std::string in = text, out;
            for (bool removed = true; removed;)
            {
                removed = false;
                out.clear();
                out.reserve(in.size());
                for (size_t at = 0; at < in.size();)
                {
                    size_t length = 0;
                    for (const std::string& mark : marks[static_cast<unsigned char>(in[at])])
                        if (in.compare(at, mark.size(), mark) == 0)
                        {
                            length = mark.size();
                            break;
                        }
                    if (length > 0)
                    {
                        at += length;
                        removed = true;
                    }
                    else
                        out += in[at++];
                }
                in.swap(out);
            }
            return in;
        }
    }

    base_tokenizer::base_tokenizer(const std::string& path) : p_(new impl())
    {
        std::unique_ptr<dlib::gguf_reader> reader;
        dlib::model_spec spec;
        open_container(path, reader, spec);
        try
        {
            p_->tokenizer.load_from_gguf(*reader);
        }
        catch (const std::exception& e)
        {
            throw std::invalid_argument(std::string("adapters: this container holds no tokenizer the engine "
                "reads, ") + e.what());
        }
        p_->vocabulary = spec.vocab_size;
        // The chat template the tokenizer declares, which the model was fine tuned on and answers with.
        p_->format.reset(new dlib::chat_template_formatter(
            dlib::chat_template_formatter::for_tokenizer(p_->tokenizer, spec.model_name)));
        // What the chat template writes around two turns, which tells the pieces of the users that it uses.
        const std::string rendered = p_->format->first_turn("system", "user") + p_->format->next_turn("user");
        for (size_t i = 0; i < p_->tokenizer.size(); ++i)
        {
            const int id = static_cast<int>(i);
            const int type = p_->tokenizer.token_type(id);
            const std::string& piece = p_->tokenizer.id_to_token(id);
            if (piece.empty() || piece == call_marks[0] || piece == call_marks[1])
                continue;
            const bool marked = id == p_->tokenizer.bos_id() || id == p_->tokenizer.eos_id() ||
                id == p_->tokenizer.pad_id() || type == dlib::hf_tokenizer::TT_CONTROL;
            const bool written = type == dlib::hf_tokenizer::TT_USER_DEFINED &&
                rendered.find(piece) != std::string::npos;
            if (marked || written)
                p_->marks[static_cast<unsigned char>(piece[0])].push_back(piece);
        }
        for (std::vector<std::string>& bucket : p_->marks)
            std::sort(bucket.begin(), bucket.end(), [](const std::string& a, const std::string& b) {
                return a.size() > b.size();
            });
    }

    base_tokenizer::~base_tokenizer()
    {
    }

    std::vector<int> base_tokenizer::tokens_of(const std::string& text) const
    {
        // A document without the marks of the template it quotes, its other special pieces read as the model reads
        // them.
        std::vector<int> tokens = p_->tokenizer.encode(without_marks(text, p_->marks),
            p_->tokenizer.add_bos_default(), p_->tokenizer.add_eos_default(), true);
        // A token the model has no row for would stop the training: a forged container is refused here.
        for (int t : tokens)
            if (t < 0 || t >= p_->vocabulary)
                throw std::invalid_argument("adapters: the tokenizer of the container gave a token out of its "
                    "vocabulary");
        return tokens;
    }

    bool base_tokenizer::example_of(const std::string& question, const std::string& answer,
        supervised_tokens& out) const
    {
        const dlib::hf_tokenizer& tok = p_->tokenizer;
        /*
            The prompt as the chat template renders the first turn, and the answer then the end of the sequence,
            each without the marks of the template it quotes, so that a passage never turns into one; their other
            special pieces, the marks of a call of a tool among them, are read as the model reads them.
        */
        out.prompt = dlib::encode_turn(tok, *p_->format, std::string(), without_marks(question, p_->marks), true);
        out.response = tok.encode(without_marks(answer, p_->marks), false, false, true, false);
        if (!out.response.empty() && tok.eos_id() >= 0)
            out.response.push_back(tok.eos_id());
        for (const std::vector<int>* part : {&out.prompt, &out.response})
            for (int t : *part)
                if (t < 0 || t >= p_->vocabulary)
                    throw std::invalid_argument("adapters: the tokenizer of the container gave a token out of its "
                        "vocabulary");
        return !out.prompt.empty() && !out.response.empty();
    }

    bool base_tokenizer::example_of(const std::vector<std::string>& texts, supervised_tokens& out) const
    {
        if (texts.size() < 2 || texts.size() % 2 != 0)
            return false;
        if (texts.size() == 2)
            return example_of(texts[0], texts[1], out);
        const dlib::hf_tokenizer& tok = p_->tokenizer;
        std::vector<dlib::chat_turn> turns;
        for (size_t k = 0; k + 1 < texts.size(); k += 2)
        {
            dlib::chat_turn t;
            t.user = without_marks(texts[k], p_->marks);
            // The answer of the last turn is the response, which the prompt leaves out.
            if (k + 2 < texts.size())
                t.assistant = without_marks(texts[k + 1], p_->marks);
            turns.push_back(t);
        }
        out.prompt = dlib::encode_conversation(tok, *p_->format, std::string(), turns);
        out.response = tok.encode(without_marks(texts.back(), p_->marks), false, false, true, false);
        if (!out.response.empty() && tok.eos_id() >= 0)
            out.response.push_back(tok.eos_id());
        for (const std::vector<int>* part : {&out.prompt, &out.response})
            for (int t : *part)
                if (t < 0 || t >= p_->vocabulary)
                    throw std::invalid_argument("adapters: the tokenizer of the container gave a token out of its "
                        "vocabulary");
        return !out.prompt.empty() && !out.response.empty();
    }

    long base_tokenizer::vocabulary() const { return p_->vocabulary; }
}
}
