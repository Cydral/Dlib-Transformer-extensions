// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "engine.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <list>
#include <memory>
#include <new>
#include <stdexcept>
#include <unordered_map>

#include "../common/engine_api.h"
#include "../common/system_info.h"
#include "../common/version.h"
#include "chat_format.h"
#include "qkernels.h"
#include "cpu_runtime.h"
#include "image_input.h"
#include "sampler.h"
#include "thread_pool.h"
#include "vision_encoder.h"
#ifdef ALBIREO_TENSOR_BACKEND
#include "tensor_backend.h"
#endif
#ifdef ALBIREO_OV_GRAPH
#include "ov_graph.h"
#endif

#ifndef ALBIREO_ENGINE_VARIANT
#if defined(__AVX2__)
#define ALBIREO_ENGINE_VARIANT "cpu-avx2"
#else
#define ALBIREO_ENGINE_VARIANT "cpu"
#endif
#endif

namespace albireo
{
    typedef std::chrono::steady_clock clock_type;

    namespace
    {
        double seconds_since(clock_type::time_point a, clock_type::time_point b)
        {
            return std::chrono::duration<double>(b - a).count();
        }

        double now_seconds()
        {
            return std::chrono::duration<double>(clock_type::now().time_since_epoch()).count();
        }

        // An integer of a request within [lo, hi], read before any narrowing to a smaller type.
        long long bounded(const json& v, long long def, long long lo, long long hi)
        {
            const long long x = v.as_int(def);
            return x < lo ? lo : x > hi ? hi : x;
        }

#ifdef ALBIREO_OV_GRAPH
        /*
            The device of OpenVINO that computes the graphs of the models (ov_graph.h) for the device
            setting of the engine: the processor for "CPU", the graphics processor of "GPU", "GPU.1" or of
            a list that names one ("NPU,GPU"), the graphics processor too when the setting is empty, as the
            NPU and the graphics processor are then used together; none for the NPU alone, whose compiler
            takes graphs of fixed shapes, the products of the models then going to it one by one.
        */
        std::string graph_device(const std::string& setting)
        {
            std::string all;
            for (char ch : setting)
                if (ch != ' ') all += static_cast<char>(ch >= 'a' && ch <= 'z' ? ch - 'a' + 'A' : ch);
            if (all.empty()) return "GPU";
            if (all == "CPU") return "CPU";
            size_t start = 0;
            while (start <= all.size())
            {
                const size_t comma = std::min(all.find(',', start), all.size());
                const std::string one = all.substr(start, comma - start);
                if (one.compare(0, 3, "GPU") == 0) return one;
                start = comma + 1;
            }
            return std::string();
        }
#endif

        // Bytes of text that end on a complete UTF-8 character; an incomplete sequence at
        // the end waits for the token that completes it.
        size_t complete_utf8(const std::string& s)
        {
            const size_t n = s.size();
            size_t i = n;
            // Walk back over at most three continuation bytes to the lead byte.
            size_t back = 0;
            while (i > 0 && back < 4 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80)
            {
                --i;
                ++back;
            }
            if (i == 0) return back == n ? n : 0;
            const unsigned char lead = static_cast<unsigned char>(s[i - 1]);
            size_t need = 1;
            if ((lead & 0xE0) == 0xC0) need = 2;
            else if ((lead & 0xF0) == 0xE0) need = 3;
            else if ((lead & 0xF8) == 0xF0) need = 4;
            else return n;   // ASCII or an invalid byte: nothing to wait for
            return back + 1 >= need ? n : i - 1;
        }

        // The base64 form of the bytes of an array of floats, as the embeddings travel.
        std::string base64_floats(const std::vector<float>& v)
        {
            static const char table[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            const size_t n = v.size() * sizeof(float);
            std::vector<unsigned char> bytes(n);
            if (n) std::memcpy(bytes.data(), v.data(), n);
            std::string out;
            out.reserve((n + 2) / 3 * 4);
            for (size_t i = 0; i < n; i += 3)
            {
                const unsigned b0 = bytes[i];
                const unsigned b1 = i + 1 < n ? bytes[i + 1] : 0;
                const unsigned b2 = i + 2 < n ? bytes[i + 2] : 0;
                out += table[b0 >> 2];
                out += table[((b0 & 3) << 4) | (b1 >> 4)];
                out += i + 1 < n ? table[((b1 & 15) << 2) | (b2 >> 6)] : '=';
                out += i + 2 < n ? table[b2 & 63] : '=';
            }
            return out;
        }

        long common_prefix(const std::vector<int>& a, const std::vector<int>& b)
        {
            const size_t n = std::min(a.size(), b.size());
            size_t i = 0;
            while (i < n && a[i] == b[i]) ++i;
            return static_cast<long>(i);
        }

        /*
            The images of a request, in the order of their parts: the content of a message
            holds, at the place of each image, a mark made of two private-use characters around
            the index of the image, which the prompt builder turns into the tokens of the image.
            Every string of the request that a chat format can render (contents, reasoning,
            names, identifiers and arguments of the tool calls, tool definitions) loses these
            two characters beforehand, so that no text can pose as an image.
        */
        struct image_part
        {
            std::string url;
            std::string detail;
        };

        const char* const mark_open = "\xEE\x80\x80";     // U+E000
        const char* const mark_close = "\xEE\x80\x81";    // U+E001

        std::string without_marks(const std::string& text)
        {
            if (text.find("\xEE\x80") == std::string::npos) return text;
            std::string out;
            out.reserve(text.size());
            for (size_t i = 0; i < text.size(); ++i)
            {
                if (text.compare(i, 3, mark_open) == 0 || text.compare(i, 3, mark_close) == 0)
                {
                    out += "\xEF\xBF\xBD";
                    i += 2;
                    continue;
                }
                out += text[i];
            }
            return out;
        }

        // The strings of a JSON value, the keys of its objects included, without the marks of images.
        void strip_marks(json& v)
        {
            if (v.is_string())
            {
                if (v.as_string().find("\xEE\x80") != std::string::npos) v = json(without_marks(v.as_string()));
            }
            else if (v.is_array())
            {
                for (auto& e : v.elements()) strip_marks(e);
            }
            else if (v.is_object())
            {
                for (auto& kv : v.items())
                {
                    kv.first = without_marks(kv.first);
                    strip_marks(kv.second);
                }
            }
        }

        /*
            The text of a message content: a string, or the parts of a list, text parts as
            they are and image parts as marks when images receives them; a model that reads
            text only (images null) refuses the image and audio parts.
        */
        std::string content_text(const json& c, std::vector<image_part>* images)
        {
            if (c.is_string()) return images ? without_marks(c.as_string()) : c.as_string();
            std::string out;
            for (const auto& part : c.elements())
            {
                const std::string type = part["type"].as_string();
                if (part.is_string()) out += images ? without_marks(part.as_string()) : part.as_string();
                else if (type == "text")
                    out += images ? without_marks(part["text"].as_string()) : part["text"].as_string();
                else if (type == "image_url" && images)
                {
                    const json& u = part["image_url"];
                    image_part ip;
                    ip.url = u.is_string() ? u.as_string() : u["url"].as_string();
                    ip.detail = u.is_string() ? std::string() : u["detail"].as_string();
                    if (ip.url.empty()) throw std::invalid_argument("an image part has no url");
                    out += mark_open + std::to_string(images->size()) + mark_close;
                    images->push_back(ip);
                }
                else if (type == "image_url" || type == "input_audio")
                {
                    throw std::invalid_argument(type == "image_url"
                        ? "this model reads text only; images are not supported"
                        : "this model reads text and images only; audio is not supported");
                }
            }
            return out;
        }

        std::vector<chat_message> parse_messages(const json& list, std::vector<image_part>* images = nullptr)
        {
            if (!list.is_array() || list.empty()) throw std::invalid_argument("messages must be a non-empty array");
            // The strings a format renders as text, without the marks of images for a model that reads them.
            auto text = [&](const std::string& s) { return images ? without_marks(s) : s; };
            std::vector<chat_message> out;
            for (const auto& m : list.elements())
            {
                chat_message c;
                c.role = m["role"].as_string();
                if (c.role == "developer") c.role = "system";
                if (c.role != "system" && c.role != "user" && c.role != "assistant" && c.role != "tool")
                    throw std::invalid_argument("unknown message role '" + c.role + "'");
                c.content = content_text(m["content"], images);
                c.reasoning = text(m.contains("reasoning_content") ? m["reasoning_content"].as_string()
                    : m["reasoning"].as_string());
                c.tool_call_id = text(m["tool_call_id"].as_string());
                c.name = text(m["name"].as_string());
                for (const auto& t : m["tool_calls"].elements())
                {
                    tool_call_data d;
                    d.id = text(t["id"].as_string());
                    const json& f = t["function"];
                    d.name = text(f["name"].as_string());
                    // An object is written as the templates write it, with a space after each separator.
                    d.arguments = text(f["arguments"].is_string() ? f["arguments"].as_string()
                        : f["arguments"].is_null() ? std::string("{}") : f["arguments"].dump_formatted());
                    c.tool_calls.push_back(d);
                }
                out.push_back(c);
            }
            return out;
        }
    }

    struct cache_entry
    {
        int seq = -1;
        std::vector<int> tokens;    // the keys of the tokens of the sequence (request_state::keys)
        uint64_t stamp = 0;
    };

    // The encoding of an image, kept by the digest of its pixels.
    struct image_encoding
    {
        std::array<uint8_t, 32> digest{};
        std::shared_ptr<const std::vector<float>> features;
    };

    // An image of a request: its size in merged tokens, its pixels until they are encoded, then its encoding.
    struct request_image
    {
        std::array<uint8_t, 32> digest{};
        long grid_w = 0, grid_h = 0, tokens = 0;
        long start = 0;             // index of its first token in the prompt
        vision_encoder::image_plan plan;
        rgb_image pixels;
        std::shared_ptr<const std::vector<float>> features;
    };

    struct loaded_model
    {
        std::string id;
        std::string path;
        std::shared_ptr<model_file> file;
        model_config cfg;
        dlib::hf_tokenizer tok;
        std::unique_ptr<chat_format> format;
        std::unique_ptr<model_runtime> runtime;
        // processor, or openvino-graph: and the device of the graph of OpenVINO (ov_graph.h).
        std::string runtime_name = "processor";
        long context = 0;
        long max_sequences = 8;
        long batch_tokens = 512;
        // The tokens of a draft a step verifies at most for an answer, 0 for none (draft_tokens).
        long draft_tokens = 0;
        kv_format kv_type = kv_format::f16;
        std::vector<int> stops;
        std::vector<cache_entry> idle;
        std::vector<std::shared_ptr<request_state>> active;
        std::deque<std::shared_ptr<request_state>> waiting;
        std::atomic<bool> unloading{false};
        uint64_t stamp = 0;
        /*
            The speeds measured on the answers of the model, in tokens per second: its reading of
            the prompts that computed 64 tokens or more, and its writing of the answers of 8
            tokens or more, each an exponential average of the latest answers (model_info).
        */
        std::atomic<double> prompt_rate{0.0};
        std::atomic<double> generation_rate{0.0};
        // When the model last computed, and whether the memory of its free blocks went back
        // to the system since (engine::trim_idle).
        clock_type::time_point last_step;
        bool trimmed = true;
        // The steps run so far, which give the prompt being read that takes the budget of a pass first.
        size_t prefill_turn = 0;
        forward_batch batch;
        std::vector<float> logits;
        uint64_t parameters = 0;
        uint64_t bytes = 0;
        std::string quantization;
        // The image encoder of a model that reads images, its tokens and its encodings.
        std::shared_ptr<model_file> projector;
        std::unique_ptr<vision_encoder> vision;
        int vision_start = -1, image_pad = -1, vision_end = -1;
        std::list<image_encoding> encodings;            // most recently used first
        size_t encoding_bytes = 0;
        // The decoded pixels the images of the active and waiting requests hold, freed as each
        // image is encoded or its request ends; submit refuses a request that would exceed the budget.
        std::atomic<size_t> queued_pixels{0};
        std::unique_ptr<vision_encoder::job> vision_job;
        uint64_t vision_owner = 0;                      // the request whose image is being encoded
        size_t vision_image = 0;
        std::atomic<long> n_active{0};
        std::atomic<long> n_idle{0};
        std::atomic<uint64_t> generated{0};
        std::atomic<uint64_t> prompted{0};
        // The tokens the warm-ups of the histories read, a part of prompted, and the warm-ups
        // active or waiting, which n_active and the waiting requests of the statistics leave out.
        std::atomic<uint64_t> warmed{0};
        std::atomic<long> n_warming{0};
        // The tokens of the drafts the steps verified, and those the model kept.
        std::atomic<uint64_t> drafted{0};
        std::atomic<uint64_t> draft_kept{0};
        // The prompts being read that gave their memory to the answers being written (preempt()).
        std::atomic<uint64_t> preempted{0};
    };

    // A request of an embedding model: one vector per input, every input computed as a
    // part of its own, a request_state that holds the job.
    struct embedding_job
    {
        uint64_t id = 0;
        event_sink sink;
        std::vector<std::vector<float>> vectors;
        long remaining = 0;
        long tokens = 0;
        long dimensions = 0;    // 0: the width of the model
        std::atomic<bool> cancelled{false};
        bool ended = false;
        clock_type::time_point submitted, started;
    };

    struct request_state
    {
        enum class phase { waiting, prefill, decode, done };

        uint64_t id = 0;
        std::string model_id;
        event_sink sink;
        std::vector<int> prompt;
        /*
            keys holds the prompt with the tokens of each image made distinct by the digest of
            the image, which the reuse of cached sequences compares; kv_tokens holds the keys of
            the tokens in the keys and values of the sequence.
        */
        std::vector<int> keys;
        std::vector<int> kv_tokens;
        std::vector<request_image> images;
        // Rotary positions of the prompt, three per token, for the models with multimodal positions,
        // and the position of the first token after the prompt.
        std::vector<long> positions;
        long next_position = 0;
        int seq = -1;
        long cached = 0;
        std::unique_ptr<sampler> smp;
        std::unique_ptr<output_parser> parser;
        long max_tokens = 0;
        // Work in the background (titles, memory, summaries): its answers never slow the prompts of the users.
        bool background = false;
        std::vector<std::string> stops;
        std::string pending_bytes;
        std::string held;
        long generated = 0;
        int next_token = -1;
        int tool_calls = 0;
        std::atomic<bool> cancelled{false};
        phase ph = phase::waiting;
        clock_type::time_point submitted, started, prompt_end, finished;
        bool prompt_done = false;
        // The embedding job this request computes one input of, and the index of the input.
        std::shared_ptr<embedding_job> job;
        long job_index = -1;
        /*
            A request that scores a text instead of answering it ("score"): the tokens of the text begin at
            score_text in the prompt, and the log probabilities of those from score_from on come from the rows of
            the passes that read the tokens before them, each at the place of its token (score_logprobs, NaN
            until its row is read); score_bytes holds the bytes each token of the text writes. The request ends
            once its prompt is read, with no answer.
        */
        bool score = false;
        long score_text = 0;
        long score_from = 0;
        std::vector<float> score_logprobs;
        std::vector<int> score_bytes;
        /*
            The messages and the options a chat request was rendered with, and the answer and the
            reasoning it delivered: engine::warm_history() renders them again as the next request
            of the conversation will.  warm marks a request that reads such a history ahead of
            that request, without a client: it ends once its prompt is read, its keys and values
            joining the cached sequences.
        */
        std::vector<chat_message> messages;
        render_options options;
        std::string answer, thought;
        bool warm = false;
        /*
            The reasoning of the answer: the tokens it may take before the engine ends it (-1
            without bound), the tokens it took, the tokens of the end the engine writes in place
            of the model (closing), those of that end still to write, one per step (forced), and
            whether the token being handled is one of them (forcing), which the client does not
            receive as reasoning.  brief marks the reasoning of a model that always reasons, for a
            request that asked for none, which the engine ends at once unless the request gives
            a budget; its answer then receives answer_tokens tokens once the reasoning ends (-1
            without a limit of its own).
        */
        long reasoning_budget = -1;
        long reasoning_tokens = 0;
        std::vector<int> closing;
        std::deque<int> forced;
        bool forcing = false;
        bool brief = false;
        long answer_tokens = -1;
        /*
            The repetition of the part being written, the reasoning or the answer (loops()): its
            last tokens, the times each window of them was written, whether each of the last
            tokens ended a window written twice before, and how many of them did; in_reasoning
            tells which part it is.  repetition marks an answer stopped because it looped.
        */
        std::deque<int> written;
        std::unordered_map<uint64_t, unsigned char> windows;
        std::deque<char> repeats;
        long repeated = 0;
        bool in_reasoning = false;
        bool repetition = false;
        /*
            The verification of drafts (propose_draft()): the tokens proposed after next_token,
            which the step computes with it, the tokens drawn from their logits (the drafts the
            model keeps, then the token that follows them), the tokens the next draft may hold,
            the steps that propose none after drafts the model refused, and the verifications in
            a row that kept nothing.
        */
        std::vector<int> draft;
        std::vector<int> drawn;
        long draft_room = 0;
        long draft_pause = 0;
        long draft_misses = 0;

        bool is_cancelled() const { return cancelled || (job && job->cancelled); }
    };

    namespace
    {
        bool request_done(const std::shared_ptr<request_state>& r)
        {
            return r->ph == request_state::phase::done;
        }

        /*
            Whether the request of a client takes over a warm-up: it starts with most of the
            history the warm-up reads, or, once the warm-up holds a sequence, with all the tokens
            the warm-up found cached, as a request that writes the same answer again does.
        */
        bool takes_over(const request_state& client, const request_state& warm)
        {
            const long shared = common_prefix(client.keys, warm.keys);
            return shared > 0 && (2 * shared >= static_cast<long>(warm.keys.size())
                || (warm.seq >= 0 && shared >= warm.cached));
        }

        /*
            The tokens of the short reasoning of a request that asks for a low effort: an answer of
            a user, and a work in the background (titles, summaries, memory), which waits for less.
        */
        const long low_effort_budget = 512;
        const long background_low_effort_budget = 256;
        /*
            The reasoning of a request that gives no budget and no high effort takes half of the
            tokens of its answer at most, and reasoning_most at most, the length of answer the
            authors of Qwen3 advise for most questions, so that the answer keeps its room after a
            reasoning that goes on.
        */
        const long reasoning_most = 32768;

        /*
            The sampling the authors of a family of models advise on the cards of their models,
            for the requests that give none, reasoning telling whether the model reasons before
            its answer and images whether the request holds images:
                - Qwen3-VL Thinking: temperature 1, top-p 0.95, top-k 20, and a presence penalty
                  of 1.5 over the whole answer for a request of text alone; the reasoning ended
                  at once, the model answers as a model without reasoning, with the values the
                  authors of Qwen3 advise for that mode, temperature 0.7, top-p 0.8 and top-k 20,
                  and the presence penalty of 1.5 they give against repetitions;
                - Qwen3-VL Instruct: temperature 0.7, top-p 0.8, top-k 20 and a presence penalty
                  of 1.5 over the whole answer with images, temperature 1, top-p 1, top-k 40 and a
                  presence penalty of 2 for text alone;
                - CyberSecQwen-4B: temperature 0.3, that of the use and of the evaluations its
                  card describes, top-p 0.8 and top-k 20;
                - Qwen3: temperature 0.6, top-p 0.95, top-k 20 with reasoning, 0.7, 0.8 and 20
                  without;
                - Qwen2.5: temperature 0.7, top-p 0.8, top-k 20 and a repetition penalty of 1.05;
                - Foundation-Sec-8B-Reasoning and Foundation-Sec 1.1 8B Instruct: temperature 0.3,
                  the setting of the evaluations of their authors, top-p 0.95 and top-k 20;
                - Granite 4.2: temperature 1 and top-p 0.95 for every task, with and without
                  reasoning, without top-k;
                - the distilled DeepSeek-R1 models: temperature 0.6, in the range of 0.5 to 0.7
                  their authors advise against repetitions and incoherent answers, and top-p
                  0.95, without top-k;
                - Ministral 3: temperature 0.1; Devstral and the other Mistral models without
                  reasoning: temperature 0.15; without top-p or top-k;
                - Olala: temperature 0.8, top-p 0.9 and top-k 40, the sampling of the card of the model,
                  with which its authors measured its scores;
                - the other models: temperature 0.6, top-p 0.95 and top-k 20 when they reason,
                  0.7, 0.9 and 40 otherwise.
            None of them selects by min-p.
        */
        sampling_params advised_sampling(const loaded_model& m, bool reasoning, bool images)
        {
            sampling_params p;
            p.min_p = 0.0f;
            const std::string& arch = m.cfg.arch;
            const std::string format = m.format->name();
            const bool chatml = format == "chatml";
            const bool qwen3vl = arch == "qwen3vl" || arch == "qwen3vlmoe";
            std::string name = m.cfg.name;
            for (char& c : name)
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (chatml && qwen3vl && m.format->always_reasons() && reasoning)
            {
                p.temperature = 1.0f;
                p.top_p = 0.95f;
                p.top_k = 20;
                if (!images)
                {
                    p.presence_penalty = 1.5f;
                    p.repeat_last_n = -1;
                }
            }
            else if (chatml && qwen3vl && m.format->always_reasons())
            {
                p.temperature = 0.7f;
                p.top_p = 0.8f;
                p.top_k = 20;
                p.presence_penalty = 1.5f;
                p.repeat_last_n = -1;
            }
            else if (chatml && qwen3vl)
            {
                p.temperature = images ? 0.7f : 1.0f;
                p.top_p = images ? 0.8f : 1.0f;
                p.top_k = images ? 20 : 40;
                p.presence_penalty = images ? 1.5f : 2.0f;
                p.repeat_last_n = -1;
            }
            else if (chatml && name.find("cybersecqwen") != std::string::npos)
            {
                p.temperature = 0.3f;
                p.top_p = 0.8f;
                p.top_k = 20;
            }
            else if (chatml && (arch == "qwen3" || arch == "qwen3moe") && !reasoning)
            {
                p.temperature = 0.7f;
                p.top_p = 0.8f;
                p.top_k = 20;
            }
            else if (chatml && arch == "qwen2")
            {
                p.temperature = 0.7f;
                p.top_p = 0.8f;
                p.top_k = 20;
                p.repeat_penalty = 1.05f;
            }
            else if (format == "foundation-sec" || format == "role-tags")
            {
                p.temperature = 0.3f;
                p.top_p = 0.95f;
                p.top_k = 20;
            }
            else if (format == "granite4")
            {
                p.temperature = 1.0f;
                p.top_p = 0.95f;
                p.top_k = 0;
            }
            else if (format == "deepseek")
            {
                p.temperature = 0.6f;
                p.top_p = 0.95f;
                p.top_k = 0;
            }
            else if (format == "mistral" && !m.format->supports_reasoning())
            {
                p.temperature = name.find("ministral") != std::string::npos ? 0.1f : 0.15f;
                p.top_p = 1.0f;
                p.top_k = 0;
            }
            else if (format == "channels")
            {
                p.temperature = 0.8f;
                p.top_p = 0.9f;
                p.top_k = 40;
            }
            else if (reasoning)
            {
                p.temperature = 0.6f;
                p.top_p = 0.95f;
                p.top_k = 20;
            }
            else
            {
                p.temperature = 0.7f;
                p.top_p = 0.9f;
                p.top_k = 40;
            }
            return p;
        }

        // The tokens of a window whose repetition the guard against loops counts, and the last tokens it reads.
        const size_t repeat_window = 16;
        const size_t repeat_span = 384;

        // Forgets the repetitions of the part being written.
        void reset_loops(request_state& r)
        {
            r.written.clear();
            r.windows.clear();
            r.repeats.clear();
            r.repeated = 0;
        }

        /*
            Records a token of the reasoning or of the answer, in_reasoning telling which, and tells
            whether that part loops: nine tenths of its last repeat_span tokens end a window of
            repeat_window tokens that the part wrote twice before, which a reasoning or an answer
            that goes on does not do.  A passage written again once, a code given before and after
            its correction, does not count; nor do the windows of the prompt, so that an answer
            that takes up a document or code given to it is not concerned, nor those of the
            reasoning for the answer, which may take up its draft.
        */
        bool loops(request_state& r, int token, bool in_reasoning)
        {
            if (in_reasoning != r.in_reasoning)
            {
                reset_loops(r);
                r.in_reasoning = in_reasoning;
            }
            r.written.push_back(token);
            if (r.written.size() > repeat_window) r.written.pop_front();
            if (r.written.size() < repeat_window) return false;
            // FNV-1a over the identifiers of the tokens of the window.
            uint64_t h = 14695981039346656037ull;
            for (int t : r.written) h = (h ^ static_cast<uint32_t>(t)) * 1099511628211ull;
            unsigned char& times = r.windows[h];
            if (times < 255) ++times;
            const char seen = times >= 3 ? 1 : 0;
            r.repeats.push_back(seen);
            r.repeated += seen;
            if (r.repeats.size() > repeat_span)
            {
                r.repeated -= r.repeats.front();
                r.repeats.pop_front();
            }
            return r.repeats.size() == repeat_span
                && static_cast<size_t>(r.repeated) * 10 >= static_cast<size_t>(repeat_span) * 9;
        }

        // The images of one request, at most.
        const size_t max_request_images = 16;
        // The memory the encodings of the images a model keeps for the following requests may take.
        const size_t encoding_budget = size_t(256) << 20;
        // The tokens of prompts a pass reads at most while answers are being written, in any model.
        const long prefill_while_answering = 64;
        /*
            The rows of logits the texts being scored take in one pass, all of them together: each token scored needs
            the logits of the token before it, a row of the vocabulary of the model, 39 MB for 64 rows of a
            vocabulary of 152,000 tokens.  The tokens before the first one scored need none, and a pass reads them
            as the tokens of any prompt.
        */
        const long score_rows_per_pass = 64;
        // The tokens a scored request holds at most, its messages included.
        const size_t max_scored_tokens = size_t(1) << 18;

        /*
            The drafts of the answers (speculative decoding): a step computes, after the next
            token of an answer, the tokens a lookup of its context proposes to follow it, and
            keeps those the model would have drawn itself, which writes several tokens for the
            reading of the weights of one step.  The lookup takes the tokens that followed the
            latest earlier occurrence of the last tokens of the context (prompt lookup
            decoding): an answer that takes up a document, a code or a list given to it, or its
            own text, finds whole runs of tokens there.
                - draft_match: the length of the occurrence looked for, at most; the longest one
                  wins, the latest among equals.
                - draft_min_match: the length below which an occurrence proposes nothing.
                - draft_span: the last tokens of the context the lookup reads.
                - draft_pass_tokens: the tokens of the answers a pass computes at most with their
                  drafts, shared by its answers: below qk_float_product_tokens, the integer
                  kernels of the generation compute each token as a step of its own does, and
                  the pass stays within the attention of the devices (8 tokens).
                - draft_misses_pause: the verifications in a row that keep nothing after which an
                  answer proposes no draft for draft_pause_steps steps, doubled at each such pause
                  up to draft_pause_most.
        */
        const long draft_match = 4;
        const long draft_min_match = 2;
        const long draft_span = 65536;
        const long draft_pass_tokens = qk_float_product_tokens - 1;
        const long draft_misses_pause = 2;
        const long draft_pause_steps = 4;
        const long draft_pause_most = 64;

        /*
            Writes to draft the tokens, most at most, that followed the latest longest earlier
            occurrence of the last tokens of the context, keys followed by next: none when no
            occurrence reaches draft_min_match tokens.  A draft stops before a key of an image,
            which is no token of the vocabulary.
        */
        void propose_draft(const std::vector<int>& keys, int next, long most, long vocab, std::vector<int>& draft)
        {
            draft.clear();
            const long n = static_cast<long>(keys.size());
            if (most <= 0 || n < draft_min_match) return;
            // Token i of the context, next being token n.
            auto token = [&](long i) { return i == n ? next : keys[static_cast<size_t>(i)]; };
            long best = -1, best_length = 0;
            const long first = std::max<long>(0, n - draft_span);
            for (long j = n - 1; j >= first; --j)
            {
                if (keys[static_cast<size_t>(j)] != next) continue;
                long length = 1;
                while (length < draft_match && j - length >= 0
                    && keys[static_cast<size_t>(j - length)] == token(n - length))
                    ++length;
                if (length > best_length)
                {
                    best_length = length;
                    best = j;
                    if (length == draft_match) break;
                }
            }
            if (best < 0 || best_length < draft_min_match) return;
            for (long i = best + 1; i <= n && static_cast<long>(draft.size()) < most; ++i)
            {
                const int t = token(i);
                if (t < 0 || t >= vocab) break;
                draft.push_back(t);
            }
        }

        // The decoded image pixels the requests of one model may hold at once, waiting to be encoded.
        const size_t queued_pixels_budget = size_t(1) << 30;
        // The tokens a history must leave to compute for a warm-up to read it ahead.
        const long min_warm_tokens = 16;

        // Frees the decoded pixels of an image and takes them off the budget of its model.
        void drop_pixels(loaded_model& m, request_image& im)
        {
            const size_t bytes = im.pixels.pixels.size();
            if (bytes == 0) return;
            m.queued_pixels.fetch_sub(bytes, std::memory_order_relaxed);
            im.pixels.clear();
        }

        // Frees the pixels an ending request still holds, so that its budget returns to the model.
        void drop_request_pixels(loaded_model& m, request_state& r)
        {
            for (request_image& im : r.images) drop_pixels(m, im);
        }

        uint64_t mix64(uint64_t z)
        {
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            return z ^ (z >> 31);
        }

        /*
            The key of token j of an image in the cache of the prompts, a negative value apart
            from the identifiers of the vocabulary.  The first nine tokens of an image carry the
            256 bits of the digest of its pixels, 31 at a time, so that two images whose keys
            agree on them hold the same pixels; the following tokens carry a hash of the whole
            digest and of their index.
        */
        int image_key(const std::array<uint8_t, 32>& d, long j)
        {
            uint32_t x = 0;
            if (j < 9)
            {
                const long end = std::min<long>(31 * j + 31, 256);
                for (long bit = 31 * j; bit < end; ++bit)
                    x = (x << 1) | ((d[static_cast<size_t>(bit / 8)] >> (7 - bit % 8)) & 1u);
            }
            else
            {
                uint64_t h = static_cast<uint64_t>(j) * 0x9e3779b97f4a7c15ull;
                for (size_t w = 0; w < 4; ++w)
                {
                    uint64_t v = 0;
                    for (size_t b = 0; b < 8; ++b) v = (v << 8) | d[8 * w + b];
                    h = mix64(h ^ v);
                }
                x = static_cast<uint32_t>(h >> 33);
            }
            return -1 - static_cast<int>(x & 0x7fffffffu);
        }

        // The code and the message that end a request whose image could not be encoded.
        void encoding_error(const std::exception& e, std::string& code, std::string& message)
        {
            if (dynamic_cast<const std::bad_alloc*>(&e))
            {
                code = "out_of_memory";
                message = "the system has no memory left to encode an image of this request";
            }
            else
            {
                code = "internal";
                message = std::string("the encoding of an image of this request failed: ") + e.what();
            }
        }

        /*
            Reads the images of parts for the encoder of m: their bytes, their size, how the
            encoder reads them with the detail of the part (vision_encoder::plan()) and, with
            decode, their pixels at the size of the plan and the digest of these pixels, which
            for LLaVA-NeXT also names the tiles the image is read by.
        */
        void prepare_images(const loaded_model& m, const std::vector<image_part>& parts, bool decode,
            std::vector<request_image>& out)
        {
            if (parts.size() > max_request_images)
                throw std::invalid_argument("a request holds " + std::to_string(parts.size())
                    + " images; the engine reads at most " + std::to_string(max_request_images));
            const image_limits limits;
            for (const auto& part : parts)
            {
                const std::string bytes = decode_image_data_url(part.url, limits.max_bytes);
                const image_header header = read_image_header(bytes, limits);
                request_image im;
                im.plan = m.vision->plan(header.width, header.height, part.detail);
                im.grid_w = im.plan.grid_w;
                im.grid_h = im.plan.grid_h;
                im.tokens = im.plan.tokens;
                if (decode)
                {
                    im.pixels = decode_image(bytes, limits, im.plan.width, im.plan.height);
                    im.digest = image_digest(im.pixels);
                    if (m.vision->kind() == vision_encoder::family::llava_next)
                    {
                        std::array<uint8_t, 48> named{};
                        std::copy(im.digest.begin(), im.digest.end(), named.begin());
                        for (int b = 0; b < 8; ++b)
                        {
                            named[static_cast<size_t>(32 + b)] = static_cast<uint8_t>(im.plan.tiles_w >> (8 * b));
                            named[static_cast<size_t>(40 + b)] = static_cast<uint8_t>(im.plan.tiles_h >> (8 * b));
                        }
                        im.digest = sha256(named.data(), named.size());
                    }
                }
                out.push_back(std::move(im));
            }
        }

        /*
            The messages of a LLaVA-NeXT model place their images before their text, each one
            followed by a line break, as its chat template writes them.
        */
        void images_first(std::vector<chat_message>& messages)
        {
            for (auto& msg : messages)
            {
                if (msg.content.find(mark_open) == std::string::npos) continue;
                std::string marks, text;
                size_t at = 0;
                for (;;)
                {
                    const size_t open = msg.content.find(mark_open, at);
                    const size_t close = open == std::string::npos ? open : msg.content.find(mark_close, open + 3);
                    if (close == std::string::npos)
                    {
                        text += msg.content.substr(at);
                        break;
                    }
                    text += msg.content.substr(at, open - at);
                    marks += msg.content.substr(open, close + 3 - open) + "\n";
                    at = close + 3;
                }
                msg.content = marks + text;
            }
        }

        /*
            The image of a message of text followed by one image comes first, as mistral-common, the
            reference encoding of the Mistral models, puts it from version 3 of their tokenizers on,
            and as the chat templates of Ministral 3 and Devstral Small 2 put it by sorting the two
            parts of such a message by their type; the other messages keep the order of their parts.
        */
        void mistral_images(std::vector<chat_message>& messages)
        {
            for (auto& msg : messages)
            {
                const size_t open = msg.content.find(mark_open);
                if (open == std::string::npos || open == 0) continue;
                const size_t close = msg.content.find(mark_close, open + 3);
                if (close == std::string::npos || close + 3 != msg.content.size()) continue;
                if (msg.content.find(mark_open, close + 3) != std::string::npos) continue;
                msg.content = msg.content.substr(open) + msg.content.substr(0, open);
            }
        }

        /*
            The tokens of a rendered prompt.  A mark of image in the text of a message becomes
            the markup <|vision_start|><|image_pad|><|vision_end|> (Qwen3-VL), <image>
            (LLaVA-NeXT) or [IMG][IMG_END] (Pixtral), so that the text around it is encoded
            apart, as the reference tokenizer splits on these tokens; the image token is then
            repeated for each token of the image, and images[i].start receives the index of its
            first token.
        */
        std::vector<int> prompt_tokens(const loaded_model& m, const std::vector<prompt_piece>& pieces,
            std::vector<request_image>& images)
        {
            if (images.empty()) return chat_format::tokenize(m.tok, pieces);
            std::vector<prompt_piece> parts;
            std::vector<size_t> order;
            // Each image takes one place: a second mark of an image is refused.
            std::vector<bool> placed(images.size(), false);
            for (const auto& p : pieces)
            {
                if (p.markup || p.text.find(mark_open) == std::string::npos)
                {
                    parts.push_back(p);
                    continue;
                }
                size_t at = 0;
                for (;;)
                {
                    const size_t open = p.text.find(mark_open, at);
                    const size_t close = open == std::string::npos ? open : p.text.find(mark_close, open + 3);
                    prompt_piece text;
                    if (close == std::string::npos)
                    {
                        text.text = p.text.substr(at);
                        if (!text.text.empty()) parts.push_back(text);
                        break;
                    }
                    text.text = p.text.substr(at, open - at);
                    if (!text.text.empty()) parts.push_back(text);
                    const std::string index = p.text.substr(open + 3, close - open - 3);
                    if (index.empty() || index.size() > 3 || index.find_first_not_of("0123456789") != std::string::npos)
                        throw std::invalid_argument("a mark of image names no image of the request");
                    const size_t i = std::stoul(index);
                    if (i >= images.size() || placed[i])
                        throw std::invalid_argument("a mark of image names no image of the request, or one already "
                            "placed");
                    placed[i] = true;
                    prompt_piece mark;
                    const vision_encoder::family kind = m.vision->kind();
                    mark.text = kind == vision_encoder::family::llava_next ? "<image>"
                        : kind == vision_encoder::family::pixtral ? "[IMG][IMG_END]"
                        : "<|vision_start|><|image_pad|><|vision_end|>";
                    mark.markup = true;
                    parts.push_back(mark);
                    order.push_back(i);
                    at = close + 3;
                }
            }
            if (order.size() != images.size())
                throw std::invalid_argument("the chat format of the model gives no place to an image of this request");
            const std::vector<int> ids = chat_format::tokenize(m.tok, parts);
            std::vector<int> out;
            out.reserve(ids.size());
            size_t k = 0;
            for (int id : ids)
            {
                if (id != m.image_pad)
                {
                    out.push_back(id);
                    continue;
                }
                if (k >= order.size()) throw std::invalid_argument("the prompt holds more image tokens than images");
                request_image& im = images[order[k++]];
                im.start = static_cast<long>(out.size());
                out.insert(out.end(), static_cast<size_t>(im.tokens), m.image_pad);
            }
            if (k != order.size()) throw std::invalid_argument("an image of the prompt lost its tokens");
            return out;
        }

        /*
            The tokens of a text read as plain text, as an answer the model writes continues its prompt: no mark of the
            format, no space before it; bytes receives the bytes each token writes. Throws when the tokens do not
            write the text back, as a tokenizer that normalizes its text would, since the bytes would then name no
            part of it.
        */
        std::vector<int> text_tokens(const loaded_model& m, const std::string& text, std::vector<int>& bytes)
        {
            const std::vector<int> ids = m.tok.encode(text, false, false, false, false);
            std::string back;
            back.reserve(text.size());
            bytes.clear();
            bytes.reserve(ids.size());
            for (int id : ids)
            {
                const size_t before = back.size();
                back += m.tok.token_bytes(id);
                bytes.push_back(static_cast<int>(back.size() - before));
            }
            if (back != text)
                throw std::invalid_argument("the tokens of the model do not write the text to score back");
            return ids;
        }

        /*
            The keys of the prompt of r, and, for a model with multimodal rotary positions, the
            positions of its tokens (the rule of the reference implementation of Qwen3-VL): a
            text token takes the next position in its three components; the token at row y and
            column x of an image starting at position p takes (p, p + y, p + x), and the text
            after the image starts at p plus the larger side of its grid.
        */
        void finish_prompt(const loaded_model& m, request_state& r)
        {
            r.keys = r.prompt;
            const long n = static_cast<long>(r.prompt.size());
            for (const request_image& im : r.images)
            {
                // The tokens of each image lie in the prompt, and the grid of its positions within them.
                if (im.start < 0 || im.tokens <= 0 || im.tokens > n - im.start || im.grid_w < 0 || im.grid_h < 0
                    || im.grid_w * im.grid_h > im.tokens)
                    throw std::invalid_argument("an image of the request lies outside its prompt");
                for (long j = 0; j < im.tokens; ++j)
                    r.keys[static_cast<size_t>(im.start + j)] = image_key(im.digest, j);
            }
            r.positions.clear();
            if (!m.cfg.multimodal_rope()) return;
            r.positions.assign(static_cast<size_t>(3 * n), 0);
            std::vector<const request_image*> by_start;
            for (const request_image& im : r.images) by_start.push_back(&im);
            std::sort(by_start.begin(), by_start.end(),
                [](const request_image* a, const request_image* b) { return a->start < b->start; });
            long p = 0, t = 0;
            size_t next = 0;
            while (t < n)
            {
                if (next < by_start.size() && by_start[next]->start == t)
                {
                    const request_image& im = *by_start[next++];
                    for (long y = 0; y < im.grid_h; ++y)
                        for (long x = 0; x < im.grid_w; ++x)
                        {
                            long* q = &r.positions[static_cast<size_t>(3 * (t + y * im.grid_w + x))];
                            q[0] = p;
                            q[1] = p + y;
                            q[2] = p + x;
                        }
                    t += im.tokens;
                    p += std::max(im.grid_h, im.grid_w);
                    continue;
                }
                long* q = &r.positions[static_cast<size_t>(3 * t)];
                q[0] = q[1] = q[2] = p;
                ++p;
                ++t;
            }
            r.next_position = p;
        }

        // The encoding of the image of digest d that m keeps, made the most recently used, or null.
        std::shared_ptr<const std::vector<float>> kept_encoding(loaded_model& m, const std::array<uint8_t, 32>& d)
        {
            for (auto it = m.encodings.begin(); it != m.encodings.end(); ++it)
                if (it->digest == d)
                {
                    m.encodings.splice(m.encodings.begin(), m.encodings, it);
                    return m.encodings.front().features;
                }
            return nullptr;
        }

        void keep_encoding(loaded_model& m, const std::array<uint8_t, 32>& d,
            const std::shared_ptr<const std::vector<float>>& features)
        {
            image_encoding e;
            e.digest = d;
            e.features = features;
            m.encodings.push_front(e);
            m.encoding_bytes += features->size() * sizeof(float);
            while (m.encoding_bytes > encoding_budget && m.encodings.size() > 1)
            {
                m.encoding_bytes -= m.encodings.back().features->size() * sizeof(float);
                m.encodings.pop_back();
            }
        }
    }

    engine::engine(const json& config, log_sink sink) : settings_(config), log_(std::move(sink))
    {
        const cpu_info cpu = read_cpu_info();
        threads_ = static_cast<int>(settings_["threads"].as_int(0));
        if (threads_ <= 0) threads_ = cpu.physical_cores;
        threads_ = std::max(1, std::min(threads_, cpu.logical_cores));
        pool_.reset(new thread_pool(threads_));
        // A spin of a tenth of a second at most, since a longer one keeps the processor busy between passes.
        pool_->set_spin_time(std::chrono::microseconds(bounded(settings_["spin_us"], 2000, 0, 100000)));
        warm_history_ = settings_["warm_history"].as_bool(true);
        // The products of the prompts on 8-bit integers (qk_integer_prompt()), on by default.
        qk_set_integer_prompt(settings_["integer_prompt"].as_bool(true));
        log(ALBIREO_LOG_INFO, std::string("engine ") + ALBIREO_ENGINE_VARIANT + " " + ALBIREO_VERSION + ", "
            + std::to_string(threads_) + " threads, kernels " + qk_isa());
#ifdef ALBIREO_TENSOR_BACKEND
#ifdef ALBIREO_OV_GRAPH
        // The graphs of the processor run the models without the products of a device of dlib.
        if (graph_device(settings_["device"].str()) != "CPU")
#endif
            device_.reset(new tensor_device(settings_, *pool_,
                [this](int level, const std::string& m) { log(level, m); }));
#endif
        worker_ = std::thread([this]() { run(); });
    }

    engine::~engine()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
            for (auto& r : requests_) r.second->cancelled = true;
        }
        wake_.notify_all();
        if (worker_.joinable()) worker_.join();
        // Requests the worker had no step left to finish.  The destructor throws nothing: an
        // event that cannot be written for lack of memory is dropped.
        try
        {
            std::vector<std::shared_ptr<request_state>> left;
            for (auto& r : requests_) left.push_back(r.second);
            for (auto& r : left)
                if (r->ph != request_state::phase::done) fail(*r, "cancelled", "the engine stopped");
            requests_.clear();
            std::vector<std::shared_ptr<embedding_job>> jobs;
            for (auto& j : jobs_) jobs.push_back(j.second);
            for (auto& j : jobs) end_job(*j, "cancelled", "the engine stopped");
        }
        catch (...)
        {
        }
        models_.clear();
    }

    void engine::log(int level, const std::string& message)
    {
        if (log_) log_(level, message);
    }

    json engine::describe()
    {
        const cpu_info cpu = read_cpu_info();
        const memory_info mem = read_memory_info();
        json d = json::object();
        d["variant"] = ALBIREO_ENGINE_VARIANT;
        d["version"] = ALBIREO_VERSION;
        d["backend"] = "processor";
        d["abi"] = static_cast<long long>(ALBIREO_ENGINE_ABI_VERSION);
#if defined(_MSC_VER)
        d["build"] = "MSVC " + std::to_string(_MSC_VER) + ", " + __DATE__;
#elif defined(__clang__)
        d["build"] = std::string("Clang ") + __clang_version__ + ", " + __DATE__;
#elif defined(__GNUC__)
        d["build"] = std::string("GCC ") + __VERSION__ + ", " + __DATE__;
#endif
        d["kernels"] = qk_isa();
        json dev = json::object();
        dev["type"] = "cpu";
        dev["name"] = cpu.brand.empty() ? cpu.vendor : cpu.brand;
        dev["cores"] = cpu.physical_cores;
        dev["threads"] = cpu.logical_cores;
        dev["memory"] = static_cast<unsigned long long>(mem.total);
        json features = json::array();
        if (cpu.avx2) features.push_back("AVX2");
        if (cpu.fma) features.push_back("FMA");
        if (cpu.f16c) features.push_back("F16C");
        if (cpu.avx_vnni) features.push_back("AVX-VNNI");
        if (cpu.avx512f) features.push_back("AVX-512");
        if (cpu.avx512vnni) features.push_back("AVX-512 VNNI");
        if (cpu.amx) features.push_back("AMX");
        dev["features"] = features;
        json devices = json::array();
        devices.push_back(dev);
        bool usable = true;
        std::string reason;
        // The kernels of the variant: the rest of the library uses AVX2 at most, so that
        // this description runs on the processors that lack the instructions of the kernels.
#if defined(__AVX2__)
        const unsigned lacks = qk_missing_isa(cpu, qk_isa_avx2);
#else
        const unsigned lacks = qk_missing_isa(cpu);
#endif
        // The reasons carry a code, with which the windows explain them in the language of
        // the user.
        std::string reason_code;
        json reason_args = json::object();
        if (lacks)
        {
            usable = false;
            reason = std::string("the processor or the system lacks ") + qk_isa_text(lacks);
            reason_code = qk_isa_code(lacks);
        }
#ifdef ALBIREO_TENSOR_BACKEND
        // The devices of dlib take the products; the library stays loaded once started,
        // since the runtimes of the devices keep threads in the process.  An engine whose
        // kernels cannot run here leaves its devices alone: their runtimes take seconds to
        // start.
        d["backend"] = tensor_device::backend_name();
        d["pinned"] = true;
        if (usable)
        {
            std::string backend, runtime, why, why_code;
            json why_args = json::object();
            const json accelerators = tensor_device::describe(backend, runtime, why, why_code, why_args);
            if (!runtime.empty()) d["runtime"] = runtime;
            for (const auto& a : accelerators.elements()) devices.push_back(a);
            bool graph_processor = false;
#ifdef ALBIREO_OV_GRAPH
            // The plugin of the processor of OpenVINO runs the graphs of the models on any machine.
            std::string processor_name;
            if (ov_graph_processor(processor_name))
            {
                bool listed = false;
                for (const auto& a : accelerators.elements())
                    listed = listed || (a["type"].as_string() == "cpu" && a["id"].as_string() == "CPU");
                if (!listed)
                {
                    json g = json::object();
                    g["type"] = "cpu";
                    g["id"] = "CPU";
                    g["name"] = processor_name;
                    g["graph"] = true;
                    devices.push_back(g);
                }
                graph_processor = true;
                if (runtime.empty()) d["runtime"] = "OpenVINO " + ov_graph_version();
            }
#endif
            if (accelerators.empty() && backend != "dlib" && !graph_processor)
            {
                usable = false;
                reason = why;
                reason_code = why_code;
                reason_args = why_args;
            }
            else if (!why.empty())
            {
                d["missing"] = why;
            }
        }
#endif
        d["devices"] = devices;
        d["usable"] = usable;
        if (!reason.empty()) d["reason"] = reason;
        if (!reason_code.empty())
        {
            d["reason_code"] = reason_code;
            if (reason_args.size() > 0) d["reason_args"] = reason_args;
        }
        return d;
    }

    // Models

    void engine::load_model(const std::string& id, const std::string& path, const json& options)
    {
        if (id.empty()) throw std::invalid_argument("a model needs an identifier");
        // One load at a time: two loads of the same identifier would otherwise both replace
        // the model, the requests of the first one never ending.
        std::lock_guard<std::mutex> serial(loading_);
        auto m = std::make_shared<loaded_model>();
        m->id = id;
        m->path = path;
        m->file = std::make_shared<model_file>(path);
        m->cfg = read_model_config(*m->file);
        m->tok.load_from_gguf(m->file->reader());
        if (static_cast<long>(m->tok.size()) != m->cfg.vocab)
            throw std::runtime_error("the vocabulary and the output layer of the model disagree");
        // The tokens the engine adds or stops on must be tokens of the vocabulary.
        if (m->tok.bos_id() >= m->cfg.vocab || m->tok.eos_id() >= m->cfg.vocab)
            throw std::runtime_error("the tokenizer of the model names a special token outside its vocabulary");
        // A file published without its template takes the template of the repository of its model.
        if (m->cfg.chat_template.empty()) m->cfg.chat_template = published_template(m->cfg.name);
        m->format = chat_format::detect(m->tok, m->cfg.chat_template);

        // The image encoder: the projector file of the options, or the vision tensors of the model file.
        const std::string projector = options["projector"].as_string();
        if (!projector.empty())
        {
            m->projector = std::make_shared<model_file>(projector);
            if (!vision_encoder::present(*m->projector))
                throw std::invalid_argument("the projector file holds no image encoder");
        }
        else if (vision_encoder::present(*m->file))
        {
            m->projector = m->file;
        }
        if (m->projector)
        {
            m->vision.reset(new vision_encoder(m->projector, *pool_));
#ifdef ALBIREO_TENSOR_BACKEND
            // The products of the encoder go to the device as those of the model do, by measure.
            if (device_) m->vision->set_offload(device_->make_offload(id + " (images)"));
#endif
            // Qwen3-VL places the tokens of an image by multimodal rotary positions, a LLaVA-NeXT
            // or a Pixtral decoder by their order.
            const vision_encoder::family kind = m->vision->kind();
            const bool llava = kind == vision_encoder::family::llava_next;
            const bool pixtral = kind == vision_encoder::family::pixtral;
            if ((kind == vision_encoder::family::qwen3vl) != m->cfg.multimodal_rope())
                throw std::invalid_argument(m->cfg.multimodal_rope() || m->cfg.n_deepstack > 0
                    ? "the projector is not the image encoder of this model"
                    : "this model reads text only and takes no projector");
            if (m->vision->output_width() != m->cfg.input_width())
                throw std::invalid_argument("the projector gives " + std::to_string(m->vision->output_width())
                    + " values per image token and the model reads " + std::to_string(m->cfg.input_width())
                    + ": they do not go together");
            if (llava)
            {
                m->image_pad = m->tok.token_id("<image>");
                if (m->image_pad < 0)
                    throw std::invalid_argument("the vocabulary of the model lacks the token <image>");
            }
            else if (pixtral)
            {
                // [IMG] stands for each token of the image, [IMG_END] follows them.
                m->image_pad = m->tok.token_id("[IMG]");
                m->vision_end = m->tok.token_id("[IMG_END]");
                if (m->image_pad < 0 || m->vision_end < 0)
                    throw std::invalid_argument("the vocabulary of the model lacks the tokens [IMG] and [IMG_END]");
            }
            else
            {
                m->vision_start = m->tok.token_id("<|vision_start|>");
                m->image_pad = m->tok.token_id("<|image_pad|>");
                m->vision_end = m->tok.token_id("<|vision_end|>");
                if (m->vision_start < 0 || m->image_pad < 0 || m->vision_end < 0)
                    throw std::invalid_argument("the vocabulary of the model lacks the tokens of the images");
            }
        }

        // An embedding model reads passages and questions of a few hundred tokens, many
        // at a time, and keeps nothing of them: its defaults are its own, and its keys and
        // values come in small blocks, given back as soon as each input is read.
        const bool embedding = m->cfg.is_embedding();
        if (embedding && m->cfg.pooling != 3)
            throw std::runtime_error("this embedding model pools its hidden states by a method the engine does not "
                "implement (the engine takes the state of the last token)");
        /*
            The settings of the model, its options or those of the engine, within bounds read
            before any narrowing (long has 32 bits on Windows), which are a context of 2^26
            positions, 256 sequences, passes of 65536 tokens and 2^24 MB of keys and values.
        */
        auto setting = [&](const char* key, long long def, long long lo, long long hi) {
            const json& v = options.contains(key) ? options[key] : settings_[key];
            if (v.is_null()) return def;
            if (!v.is_number()) throw std::invalid_argument(std::string("the setting ") + key + " must be a number");
            const double x = v.as_double();
            if (!(x >= static_cast<double>(lo) && x <= static_cast<double>(hi)))
                throw std::invalid_argument(std::string("the setting ") + key + " must lie between "
                    + std::to_string(lo) + " and " + std::to_string(hi));
            return v.as_int(def);
        };
        long ctx = embedding && !options.contains("context") ? 0
            : static_cast<long>(setting("context", 0, 0, 1 << 26));
        const bool chosen_context = ctx > 0;
        /*
            By default, the context the model was trained for, which the memory of the system
            may reduce below; an embedding model reads inputs of 8192 tokens at most.
        */
        if (ctx <= 0 && m->cfg.ctx_train > 0)
            ctx = embedding ? std::min<long>(m->cfg.ctx_train, 8192) : m->cfg.ctx_train;
        if (ctx <= 0) ctx = 4096;
        const long limit = m->cfg.ctx_train > 0 ? std::max<long>(m->cfg.ctx_train, 256) : ctx;
        m->context = std::max<long>(256, std::min<long>(ctx, limit));
        m->max_sequences = embedding && !options.contains("max_sequences") ? 8
            : std::max<long>(1, static_cast<long>(setting("max_sequences", 8, 0, 256)));
        m->batch_tokens = embedding && !options.contains("batch_tokens") ? 256
            : std::max<long>(16, static_cast<long>(setting("batch_tokens", 512, 0, 65536)));
        /*
            The drafts of the answers (propose_draft()): 4 tokens by default, 0 for none, 6 at most.
            None for a hybrid decoder, whose recurrent states cannot give back the tokens of a draft
            the model refuses.
        */
        const bool hybrid = m->cfg.hybrid();
        m->draft_tokens = embedding || hybrid ? 0
            : static_cast<long>(setting("draft_tokens", 4, 0, draft_pass_tokens - 1));

        /*
            The storage of the keys and values (kv_format): auto takes the 8-bit integers for a
            language model whose heads hold whole groups of them, and half precision for an
            embedding model, whose vectors then keep the values of its reference implementation,
            and for a hybrid decoder, whose few attention layers subtract the outputs of their
            heads from one another, which doubles what the rounding to 8 bits costs.
        */
        const json none;
        const json& kv_type_value = options.contains("kv_type") ? options["kv_type"]
            : embedding ? none : settings_["kv_type"];
        const std::string kv_type = kv_type_value.is_string() ? kv_type_value.as_string() : "auto";
        if ((!kv_type_value.is_null() && !kv_type_value.is_string())
            || (kv_type != "auto" && kv_type != "q8" && kv_type != "f16"))
            throw std::invalid_argument("the setting kv_type must be auto, q8 or f16");
        const bool whole_groups = m->cfg.head_dim % kv_q8_group == 0;
        m->kv_type = whole_groups && (kv_type == "q8" || (kv_type == "auto" && !embedding && !hybrid))
            ? kv_format::q8 : kv_format::f16;
        if (kv_type == "q8" && !whole_groups)
            log(ALBIREO_LOG_WARNING, "model '" + id + "': heads of " + std::to_string(m->cfg.head_dim) + " values "
                "hold no whole groups of 8-bit keys and values, which stay in half precision");

        size_t per_token = 2 * static_cast<size_t>(m->cfg.attention_layers()) * static_cast<size_t>(m->cfg.n_kv_heads)
            * kv_row_bytes(m->kv_type, m->cfg.head_dim);
#ifdef ALBIREO_OV_GRAPH
        /*
            The graph of OpenVINO (ov_graph.h) on the device of the engine: the processor of the choice
            openvino:cpu, else the graphics processor.  graph off, the default, leaves the models to the
            processor runtime and their products to the devices: on the processors without AVX-512 nor
            AMX, the graph reads the passes that follow another one and writes the answers more slowly
            than the processor runtime, whose weights stay mapped from their file rather than copied by
            the plugin (README.md).  auto takes the graph when it computes the model and falls back to
            the processor runtime when it cannot be compiled, on requires it.  Its keys and values stay
            in half precision unless kv_type asks for 8 bits on the processor: the 8-bit format of its
            plugin, by position and head, departs from the logits of the processor runtime ten times
            more than the groups of 32 values of kv_format::q8 (tests/test_ov_graph.cpp).
        */
        const json& graph_value = options.contains("graph") ? options["graph"] : settings_["graph"];
        const std::string graph_mode = graph_value.is_string() ? graph_value.as_string() : "off";
        if ((!graph_value.is_null() && !graph_value.is_string())
            || (graph_mode != "auto" && graph_mode != "on" && graph_mode != "off"))
            throw std::invalid_argument("the setting graph must be auto, on or off");
        const std::string graph_on = graph_mode == "off" ? std::string() : graph_device(settings_["device"].str());
        const std::string graph_why = graph_mode == "off" ? std::string("graph off")
            : graph_on.empty() ? std::string("the NPU alone computes no graph")
            : ov_graph_unsupported(m->cfg, *m->file);
        if (graph_mode == "on" && !graph_why.empty())
            throw std::invalid_argument("the graph of OpenVINO cannot compute this model: " + graph_why);
        const bool graph_half = kv_type != "q8" || graph_on != "CPU";
        // The buffers of the cache of a sequence of the graph hold up to twice its positions (ov_graph.h).
        const size_t graph_per_token = 2 * 2 * static_cast<size_t>(m->cfg.n_layers)
            * static_cast<size_t>(m->cfg.n_kv_heads) * static_cast<size_t>(graph_half ? 2 * m->cfg.head_dim
            : m->cfg.head_dim + 8);
#endif
        const memory_info mem = read_memory_info();
        /*
            The memory the keys and values leave to the system and to the other programs (margin), and
            to the weights of the model, which a generation reads at every token and which have to stay
            in the physical memory.
        */
        const uint64_t weights = static_cast<uint64_t>(m->file->size())
            + (m->projector && m->projector != m->file ? static_cast<uint64_t>(m->projector->size()) : 0);
        const uint64_t margin = std::max<uint64_t>(uint64_t(1) << 30, mem.total / 8);
        const uint64_t reserve = margin + weights;
        // The memory the keys and values can take, when the system tells it.
        const bool known = mem.commit_total > 0;
        const uint64_t room_bytes = mem.commit_total > reserve ? mem.commit_total - reserve : 0;
        // The bytes of the keys and values of positions, in whole blocks.
        const long block_positions = embedding ? 64 : 256;
        auto bytes_for = [&](size_t per, long positions) {
            const long blocks = (positions + block_positions - 1) / block_positions;
            return per * static_cast<size_t>(blocks * block_positions);
        };
        const size_t kv_mb = (embedding && !options.contains("kv_mb") ? size_t(0)
            : static_cast<size_t>(setting("kv_mb", 0, 0, 1 << 24))) << 20;
        auto kv_budget = [&](size_t per) {
            size_t kv = kv_mb;
            if (kv == 0 && embedding)
            {
                // One input of the whole context.
                kv = bytes_for(per, m->context);
            }
            else if (kv == 0)
            {
                /*
                    Two full contexts, within the memory the system can commit, its physical memory
                    and its paging file or swap together, less the reserve.  The blocks are
                    allocated as the sequences grow, and the guard below refuses a new block when
                    the memory the system has left comes down to the reserve: this budget is a
                    bound that only sequences of that length reach, the paging file or the swap
                    then holding what the physical memory does not.  The context of the model comes
                    down to what this memory can hold, unless a setting chose it.
                */
                kv = 2 * bytes_for(per, m->context);
                if (known) kv = std::min<size_t>(kv, static_cast<size_t>(room_bytes));
                if (chosen_context) kv = std::max<size_t>(kv, bytes_for(per, m->context));
                kv = std::max<size_t>(kv, bytes_for(per, std::min<long>(m->context, 4096)));
                if (chosen_context && known && bytes_for(per, m->context) > room_bytes)
                    log(ALBIREO_LOG_WARNING, "model '" + id + "': the keys and values of a context of "
                        + std::to_string(m->context) + " tokens take "
                        + std::to_string(bytes_for(per, m->context) >> 20) + " MB, beyond the "
                        + std::to_string(room_bytes >> 20) + " MB the system can commit for them");
            }
            return kv;
        };
        std::unique_ptr<model_runtime> runtime;
        cpu_runtime* processor = nullptr;
#ifdef ALBIREO_OV_GRAPH
        ov_graph_runtime* graph = nullptr;
        if (graph_why.empty())
        {
            try
            {
                ov_graph_settings gs;
                gs.device = graph_on;
                gs.kv_half = graph_half;
                // The threads the settings give, else the choice of the plugin, which knows the cores of a
                // hybrid processor.
                gs.threads = settings_["threads"].as_int(0) > 0 ? threads_ : 0;
                // The file of the weights the graph keeps mapped, in the folder of the engine for its caches.
                const std::string cache = settings_["cache_dir"].str();
                if (!cache.empty()) gs.weights_dir = cache + "/graphs";
                std::unique_ptr<ov_graph_runtime> g = make_ov_graph_runtime(m->file, m->cfg, gs,
                    kv_budget(graph_per_token));
                graph = g.get();
                per_token = graph_per_token;
                m->kv_type = graph_half ? kv_format::f16 : kv_format::q8;
                m->runtime_name = "openvino-graph:" + graph_on;
                runtime = std::move(g);
                log(ALBIREO_LOG_INFO, "model '" + id + "': graph of OpenVINO on " + graph_on + " built and compiled in "
                    + std::to_string(static_cast<long>(1000 * graph->build_seconds())) + " ms");
            }
            catch (const std::exception& e)
            {
                if (graph_mode == "on") throw;
                log(ALBIREO_LOG_WARNING, "model '" + id + "': the graph of OpenVINO on " + graph_on + " could not be "
                    "compiled (" + e.what() + "), the processor runtime computes the model");
            }
        }
#endif
        if (!runtime)
        {
            std::unique_ptr<cpu_runtime> r(new cpu_runtime(m->file, m->cfg, *pool_, kv_budget(per_token),
                block_positions, m->kv_type));
            processor = r.get();
#ifdef ALBIREO_TENSOR_BACKEND
            if (device_) r->set_offload(device_->make_offload(id));
#endif
            runtime = std::move(r);
        }
        /*
            A new block of keys and values, beyond the blocks of the first 4096 positions, which the
            model always has, leaves in the memory the system can still commit the margin of the system
            and of the other programs and the weights the processor reads.  The weights, mapped
            read-only from their file, take no commit charge, so that the memory their pages hold
            counts in the commit left on Windows (the commit limit less the charge) as in the memory
            Linux can give back (MemAvailable).  The weights whose products the device computes from
            its copies are left out, since the processor no longer reads their pages.  Windows also
            charges the copies of a card to the commit, as the backing of allocations it may move to
            the memory of the host, though they take none of it while the card holds them; the first
            large copy measures it (matmul_offload::charged_bytes()), and the copies then count as
            room as long as the commit left keeps the margin.  A prompt of 6,000 tokens of Mistral
            Small 3.2 24B was refused at 4,096 positions on a card of 12 GB that held 8.7 GB of copies
            of its 14.3 GB.  The copies come and go with the passes, so that the guard reads them at
            each block; the budget above still leaves room to all the weights, the copies being made
            after it.  The first refusal after a block given writes the figures of the guard in the log.
            The graph of OpenVINO holds its weights in the memory of the process, already committed: it
            reads none from the file.
        */
        const size_t floor_bytes = bytes_for(per_token, std::min<long>(m->context, 4096));
        const std::shared_ptr<std::atomic<bool>> refusing = std::make_shared<std::atomic<bool>>(false);
        std::function<bool(size_t, size_t)> guard = [this, id, margin, weights, floor_bytes, processor, refusing](
            size_t bytes, size_t allocated) {
            if (allocated + bytes <= floor_bytes) return true;
            const memory_info now = read_memory_info();
            if (now.commit_available == 0) return true;
            const uint64_t read = processor ? weights - std::min<uint64_t>(weights, processor->offloaded_bytes()) : 0;
            const uint64_t charged = processor ? processor->charged_bytes() : 0;
            uint64_t left = now.commit_available;
            if (charged > 0 && now.commit_left >= bytes + margin)
                left = std::max<uint64_t>(left, now.commit_left + charged);
            if (left >= bytes + margin + read)
            {
                refusing->store(false, std::memory_order_relaxed);
                return true;
            }
            if (!refusing->exchange(true, std::memory_order_relaxed))
                log(ALBIREO_LOG_WARNING, "model '" + id + "': no new block of keys and values, the system can still "
                    "commit " + std::to_string(now.commit_left >> 20) + " MB, with "
                    + std::to_string(now.available >> 20) + " MB of physical memory available, and the engine leaves "
                    + std::to_string(margin >> 20) + " MB to the system and the other programs and "
                    + std::to_string(read >> 20) + " MB to the weights the processor reads"
                    + (charged > 0 ? ", the copies of the card counting for " + std::to_string(charged >> 20) + " MB"
                    : std::string()));
            return false;
        };
        if (processor) processor->set_kv_guard(guard);
#ifdef ALBIREO_OV_GRAPH
        if (graph)
        {
            graph->set_kv_guard(guard);
            // A sequence cut after the drafts of each step would read and write its whole cache again.
            m->draft_tokens = 0;
            /*
                Passes of 2048 tokens: the plugin of the processor attends to the tokens of a pass that
                follows another one at a time, about a third slower than in the first pass of a prompt.
            */
            if (!embedding && !options.contains("batch_tokens") && settings_["batch_tokens"].is_null())
                m->batch_tokens = 2048;
        }
#endif
        m->runtime = std::move(runtime);

        // The context never exceeds what the keys and values can hold: a prompt the engine
        // accepts can then always be read to its end, and a longer one is refused at once.
        const long room = static_cast<long>(m->runtime->kv_bytes_budget() / m->runtime->kv_bytes_per_token());
        if (room < m->context)
        {
            log(ALBIREO_LOG_INFO, "model '" + id + "': context reduced from " + std::to_string(m->context) + " to "
                + std::to_string(room) + " tokens, the positions its keys and values can hold in the memory given "
                "to them");
            m->context = room;
        }
        // The rotary divisors of a model with LongRoPE follow the context of its sequences.
        if (processor) processor->set_context(m->context);
#ifdef ALBIREO_OV_GRAPH
        if (graph) graph->set_context(m->context);
#endif
        select_rope_factors(m->cfg, m->context);

        if (m->tok.eos_id() >= 0) m->stops.push_back(m->tok.eos_id());
        for (int s : m->format->stop_tokens()) m->stops.push_back(s);
        std::sort(m->stops.begin(), m->stops.end());
        m->stops.erase(std::unique(m->stops.begin(), m->stops.end()), m->stops.end());

        // Size of the weights and the format the file is known by.
        for (const auto& t : m->file->tensors()) m->parameters += t.elements();
        m->bytes = m->file->size();
        m->quantization = dlib::gguf_quantization_name(m->file->reader());

        // The graph of OpenVINO read the weights it holds while it was built.
        if (processor && settings_["warm_up"].as_bool(true)) m->file->warm_up(true);

        const std::string use = embedding ? "vectors of " + std::to_string(m->cfg.d_model) + " dimensions"
            : std::string("chat format ") + m->format->name();
        if (m->vision) log(ALBIREO_LOG_INFO, "model '" + id + "': images read by " + m->vision->description());
        log(ALBIREO_LOG_INFO, "model '" + id + "': " + m->runtime->description() + ", " + use
            + ", context " + std::to_string(m->context) + ", keys and values in "
            + (m->kv_type == kv_format::q8 ? "8 bits" : "half precision") + " up to "
            + std::to_string(m->runtime->kv_bytes_budget() >> 20) + " MB"
            + (m->tok.exact_pretokenizer() ? "" : ", pre-tokenizer '" + m->tok.pretokenizer() + "' approximated"));

        unload_model(id);
        std::lock_guard<std::mutex> lock(mutex_);
        models_[id] = m;
    }

    void engine::unload_model(const std::string& id)
    {
        std::weak_ptr<loaded_model> held;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            auto it = models_.find(id);
            if (it == models_.end())
            {
                // A model that the scheduler is destroying ends its unloading with that destruction.
                if (leaving_.count(id) == 0) return;
                const uint64_t before = left_[id];
                unloaded_.wait(lock, [&]() { return left_[id] != before || stop_; });
                return;
            }
            held = it->second;
            const uint64_t before = left_[id];
            it->second->unloading = true;
            wake_.notify_all();
            unloaded_.wait(lock, [&]() { return left_[id] != before || stop_; });
            if (stop_) return;
        }
        /*
            The scheduler destroyed the model, which closed its files, unless a query that read it
            then holds it a moment longer: its end is awaited, 30 seconds at most, so that the
            files of the model may be deleted or replaced once this returns.
        */
        for (int i = 0; i < 3000 && !held.expired(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    json engine::model_info(const loaded_model& m) const
    {
        json j = json::object();
        j["id"] = m.id;
        j["name"] = m.cfg.name;
        j["arch"] = m.cfg.arch;
        j["path"] = m.path;
        j["context"] = m.context;
        j["trained_context"] = m.cfg.ctx_train;
        j["format"] = m.format->name();
        j["tools"] = !m.cfg.is_embedding() && m.format->supports_tools();
        j["reasoning"] = !m.cfg.is_embedding() && m.format->supports_reasoning();
        // A model that reasons before every answer, the reasoning of a request that asks for none being short.
        j["reasoning_always"] = !m.cfg.is_embedding() && m.format->always_reasons();
        j["parameters"] = static_cast<unsigned long long>(m.parameters);
        j["quantization"] = m.quantization;
        j["bytes"] = static_cast<unsigned long long>(m.bytes);
        j["kv_bytes_per_token"] = static_cast<unsigned long long>(m.runtime->kv_bytes_per_token());
        j["kv_type"] = m.kv_type == kv_format::q8 ? "q8" : "f16";
        j["runtime"] = m.runtime_name;
        // The measured speeds, 0 until the model answered (loaded_model::prompt_rate).
        j["prompt_tokens_per_second"] = std::round(10.0 * m.prompt_rate.load(std::memory_order_relaxed)) / 10.0;
        j["generation_tokens_per_second"] = std::round(10.0 * m.generation_rate.load(std::memory_order_relaxed)) / 10.0;
        j["experts"] = m.cfg.n_experts;
        j["embedding"] = m.cfg.is_embedding();
        if (m.cfg.is_embedding()) j["dimensions"] = m.cfg.d_model;
        j["description"] = albireo::describe(m.cfg);
        json inputs = json::array();
        inputs.push_back("text");
        if (m.vision)
        {
            inputs.push_back("image");
            json t = json::object();
            for (const char* level : { "min", "low", "auto", "high" }) t[level] = m.vision->most_tokens(level);
            j["image_tokens"] = t;
            j["images_per_request"] = static_cast<long>(max_request_images);
            j["projector_bytes"] = static_cast<unsigned long long>(m.projector == m.file ? 0 : m.projector->size());
        }
        j["inputs"] = inputs;
        return j;
    }

    // Requests

    uint64_t engine::submit(const json& req, event_sink sink)
    {
        const std::string model_id = req["model"].as_string();
        std::shared_ptr<loaded_model> m;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = models_.find(model_id);
            if (it == models_.end() || it->second->unloading)
                throw std::invalid_argument("the model '" + model_id + "' is not loaded");
            m = it->second;
        }
        if (req.contains("input"))
        {
            if (!m->cfg.is_embedding())
                throw std::invalid_argument("the model '" + model_id + "' writes text; vectors come from an embedding "
                    "model");
            return submit_embeddings(m, req, std::move(sink));
        }
        if (m->cfg.is_embedding())
            throw std::invalid_argument("the model '" + model_id + "' computes vectors: its requests give their texts "
                "in \"input\"");

        auto r = std::make_shared<request_state>();
        r->model_id = model_id;
        r->sink = std::move(sink);
        r->submitted = clock_type::now();
        // A request that scores the tokens of a text instead of answering it.
        const bool scoring = req["score"].as_bool(false);
        if (req.contains("score") && !req["score"].is_bool())
            throw std::invalid_argument("score must be true or false");
        r->score = scoring;

        render_options opt;
        current_dates(opt);
        // The effort of the reasoning, which the cards of some models give among the arguments of their template.
        std::string effort = req["reasoning_effort"].as_string();
        if (effort.empty()) effort = req["chat_template_kwargs"]["reasoning_effort"].as_string();
        // The names of the efforts are read whatever their case.
        for (char& c : effort) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        bool reasoning = m->format->supports_reasoning();
        if (req.contains("reasoning")) reasoning = req["reasoning"].as_bool(reasoning);
        if (!effort.empty())
            reasoning = effort != "none" && effort != "minimal" && effort != "disabled" && effort != "off";
        if (req["chat_template_kwargs"].contains("enable_thinking"))
            reasoning = req["chat_template_kwargs"]["enable_thinking"].as_bool(reasoning);
        opt.reasoning = reasoning && m->format->supports_reasoning();
        opt.effort = effort;
        /*
            The budget of the reasoning: the tokens it may take before the engine ends it.  The
            template of a model that always reasons opens its reasoning whatever the request asks:
            for a request that asks for no reasoning, the engine ends it at once with the sentence
            its authors give for a budget, so that the model answers without reasoning and without
            a prompt outside what it learned, the tokens of that end not taking from those of the
            answer; a request that asks for a low effort receives a short reasoning, within its
            max_tokens.  Without a budget, the reasoning takes half of the tokens of the answer at
            most (reasoning_most), unless the effort is high; a budget given as null, as -1, sets no
            bound.
        */
        const bool budget_given = req["reasoning_budget"].is_number();
        const bool unbounded = req.contains("reasoning_budget") && !budget_given;
        long budget = budget_given ? static_cast<long>(bounded(req["reasoning_budget"], -1, -1, 1 << 24)) : -1;
        bool brief = false;
        /*
            An answer is scored as the model writes it without a reasoning: the end of the reasoning a template opens
            before every answer then comes before it, as the engine writes that end at once for an answer, and so
            does what the model writes before an answer once the prompt asks for no reasoning (answer_open()).
        */
        if (scoring) opt.reasoning = false;
        if (m->format->always_reasons() && !opt.reasoning)
        {
            opt.reasoning = true;
            brief = true;
        }
        if (!budget_given && brief) budget = 0;
        else if (!budget_given && effort == "low")
            budget = req["priority"].as_string() == "background" ? background_low_effort_budget : low_effort_budget;
        if (!opt.reasoning) budget = -1;
        if (req["tool_choice"].as_string() != "none" && req["tools"].is_array() && !req["tools"].empty())
        {
            if (!m->format->supports_tools()) throw std::invalid_argument("this model does not support tools");
            opt.tools = req["tools"];
            if (m->vision) strip_marks(opt.tools);
        }

        if (req.contains("messages"))
        {
            std::vector<image_part> parts;
            std::vector<chat_message> messages = parse_messages(req["messages"], m->vision ? &parts : nullptr);
            /*
                The answer a request scores: its last message, of the assistant, after another message; the messages
                before it are rendered as for a request that asks for that answer, and the answer follows the prompt
                as the tokens the model would write.
            */
            std::string scored;
            if (scoring)
            {
                if (!parts.empty()) throw std::invalid_argument("a request that scores a text reads no image");
                if (messages.size() < 2 || messages.back().role != "assistant" || messages.back().content.empty()
                    || !messages.back().tool_calls.empty() || !messages.back().reasoning.empty())
                    throw std::invalid_argument("a request that scores an answer ends with it, a message of the "
                        "assistant with a text and nothing else, after another message");
                scored.swap(messages.back().content);
                messages.pop_back();
            }
            if (!parts.empty() && m->vision->kind() == vision_encoder::family::llava_next) images_first(messages);
            if (!parts.empty() && m->vision->kind() == vision_encoder::family::pixtral) mistral_images(messages);
            std::vector<prompt_piece> pieces;
            m->format->render(messages, opt, pieces);
            if (!parts.empty()) prepare_images(*m, parts, true, r->images);
            r->prompt = prompt_tokens(*m, pieces, r->images);
            r->parser = m->format->make_parser(opt);
            if (scoring)
            {
                const bool reasoning_open = r->parser->in_reasoning();
                const std::vector<int> before = chat_format::tokenize(m->tok,
                    reasoning_open ? m->format->reasoning_close() : m->format->answer_open());
                if (reasoning_open && before.empty())
                    throw std::invalid_argument("this model reasons before every answer without a way to end "
                        "it: its answers cannot be scored");
                r->prompt.insert(r->prompt.end(), before.begin(), before.end());
                r->score_text = static_cast<long>(r->prompt.size());
                r->score_from = r->score_text;
                const std::vector<int> answer = text_tokens(*m, scored, r->score_bytes);
                if (answer.empty()) throw std::invalid_argument("the answer to score holds no token");
                r->prompt.insert(r->prompt.end(), answer.begin(), answer.end());
            }
            // The conversation of a client, whose history the end of its answer reads ahead.
            else if (warm_history_ && req["priority"].as_string() != "background")
            {
                r->messages.swap(messages);
                r->options = opt;
            }
        }
        else if (req["prompt"].is_string() && scoring)
        {
            /*
                A text scored as it reads, behind the opening token of the model when it has one: the first token
                of a text without one has no context, and no score.
            */
            const std::vector<int> text = text_tokens(*m, req["prompt"].as_string(), r->score_bytes);
            if (text.empty()) throw std::invalid_argument("the text to score holds no token");
            if (m->tok.add_bos_default() && m->tok.bos_id() >= 0) r->prompt.push_back(m->tok.bos_id());
            r->score_text = static_cast<long>(r->prompt.size());
            r->score_from = std::max<long>(1, r->score_text);
            r->prompt.insert(r->prompt.end(), text.begin(), text.end());
            struct silent : output_parser
            {
                void feed(const std::string&, std::vector<output_event>&) override {}
                void finish(std::vector<output_event>&) override {}
            };
            r->parser.reset(new silent());
        }
        else if (req["prompt"].is_string())
        {
            r->prompt = m->tok.encode(req["prompt"].as_string(), m->tok.add_bos_default(), false, true);
            // A raw completion is plain text: no markers to interpret.
            struct passthrough : output_parser
            {
                void feed(const std::string& t, std::vector<output_event>& e) override
                {
                    output_event ev;
                    ev.text = t;
                    e.push_back(ev);
                }
                void finish(std::vector<output_event>&) override {}
            };
            r->parser.reset(new passthrough());
        }
        else
        {
            throw std::invalid_argument("a request needs messages or a prompt");
        }
        if (r->prompt.empty()) throw std::invalid_argument("the prompt is empty");
        // A scored text gives two values a token, which the host reads within its bound of 2^20 values.
        if (scoring && r->prompt.size() > max_scored_tokens)
            throw std::invalid_argument("a text to score holds " + std::to_string(max_scored_tokens) +
                " tokens at most");
        // The scores of a text being scored, one place a token from score_from on, NaN until its row is read.
        if (scoring)
            r->score_logprobs.assign(r->prompt.size() - static_cast<size_t>(r->score_from),
                std::numeric_limits<float>::quiet_NaN());
        finish_prompt(*m, *r);
        if (static_cast<long>(r->prompt.size()) >= m->context)
            throw std::invalid_argument("the prompt holds " + std::to_string(r->prompt.size())
                + " tokens, beyond the context of " + std::to_string(m->context) + " tokens of the model");

        /*
            Sampling: the values of the request, or those the authors of the model advise for an
            answer with or without a reasoning of the model, a reasoning ended at once counting as
            none.
        */
        const sampling_params advised = advised_sampling(*m, opt.reasoning && budget != 0, !r->images.empty());
        sampling_params sp;
        sp.temperature = static_cast<float>(req["temperature"].as_double(advised.temperature));
        sp.top_p = static_cast<float>(req["top_p"].as_double(advised.top_p));
        // The candidates are selected in a heap: more than 1024 of them would cost time at every
        // token for a mass that temperature and top-p leave aside.
        sp.top_k = static_cast<int>(bounded(req["top_k"], advised.top_k, 0, 1024));
        sp.min_p = static_cast<float>(req["min_p"].as_double(advised.min_p));
        const double repeat_penalty = req["repeat_penalty"].as_double(req["repetition_penalty"].as_double(
            advised.repeat_penalty));
        sp.repeat_penalty = static_cast<float>(repeat_penalty);
        sp.repeat_last_n = static_cast<int>(bounded(req["repeat_last_n"], advised.repeat_last_n, -1, 1 << 20));
        const double presence = req["presence_penalty"].as_double(advised.presence_penalty);
        const double frequency = req["frequency_penalty"].as_double(0.0);
        sp.presence_penalty = static_cast<float>(presence);
        sp.frequency_penalty = static_cast<float>(frequency);
        sp.seed = static_cast<uint64_t>(req["seed"].as_int(0));
        for (const auto& b : req["logit_bias"].items())
        {
            char* end = nullptr;
            const long long token = std::strtoll(b.first.c_str(), &end, 10);
            if (end == b.first.c_str() || *end != '\0' || token < 0 || token >= m->cfg.vocab)
                throw std::invalid_argument("logit_bias holds an invalid token identifier");
            // The range of the OpenAI interface, -100 (banned) to 100 (forced).
            const double bias = b.second.as_double(0.0);
            if (!b.second.is_number() || !(bias >= -100.0 && bias <= 100.0))
                throw std::invalid_argument("logit_bias values must be numbers between -100 and 100");
            sp.logit_bias[static_cast<int>(token)] = static_cast<float>(bias);
        }
        /*
            The JSON numbers may be infinite, so every parameter is checked against a finite
            range, which keeps the logits finite.
        */
        if (!(sp.temperature >= 0 && sp.temperature <= 1e4) || !(sp.top_p >= 0 && sp.top_p <= 1)
            || !(sp.min_p >= 0 && sp.min_p <= 1) || !(repeat_penalty > 0 && repeat_penalty <= 100)
            || !(presence >= -100 && presence <= 100) || !(frequency >= -100 && frequency <= 100))
            throw std::invalid_argument("sampling parameters out of range");
        r->smp.reset(new sampler(sp));
        r->draft_room = m->draft_tokens;

        const long room = m->context - static_cast<long>(r->prompt.size());
        // Compared before any narrowing: long has 32 bits on Windows.
        const long long asked = req["max_completion_tokens"].as_int(req["max_tokens"].as_int(0));
        r->max_tokens = asked <= 0 || asked > room ? room : static_cast<long>(asked);
        r->background = req["priority"].as_string() == "background";
        /*
            The end of a reasoning the engine may write: at the budget, and in place of a reasoning
            that goes round in circles (loops()).
        */
        r->brief = brief;
        if (opt.reasoning && req.contains("messages"))
        {
            r->closing = chat_format::tokenize(m->tok, m->format->reasoning_close());
            if (!r->closing.empty())
            {
                if (budget < 0 && !budget_given && !unbounded && effort != "high")
                    budget = std::min<long>(reasoning_most, r->max_tokens / 2);
                r->reasoning_budget = budget;
                // The short reasoning of a request that asked for none comes on top of its answer.
                if (brief && asked > 0 && budget >= 0)
                {
                    r->max_tokens = static_cast<long>(std::min<long long>(room,
                        static_cast<long long>(r->max_tokens) + budget + static_cast<long long>(r->closing.size())));
                    r->answer_tokens = static_cast<long>(std::min<long long>(asked, room));
                }
                // A budget of 0 ends at once the reasoning the prompt opens.
                if (budget == 0 && r->parser->in_reasoning())
                {
                    r->forced.assign(r->closing.begin(), r->closing.end());
                    r->closing.clear();
                }
            }
        }

        if (req["stop"].is_string() && !req["stop"].as_string().empty()) r->stops.push_back(req["stop"].as_string());
        for (const auto& s : req["stop"].elements())
            if (s.is_string() && !s.as_string().empty()) r->stops.push_back(s.as_string());
        if (r->stops.size() > 16) throw std::invalid_argument("at most 16 stop sequences");
        // Each token compares the end of the answer with the stop sequences, whose length is bounded for that.
        for (const auto& s : r->stops)
            if (s.size() > 1024) throw std::invalid_argument("a stop sequence holds 1024 bytes at most");
        // The markers of a format written as plain text end the turn of the model too.
        if (req.contains("messages"))
            for (const auto& s : m->format->stop_strings())
                if (std::find(r->stops.begin(), r->stops.end(), s) == r->stops.end()) r->stops.push_back(s);

        // The decoded pixels this request holds, counted against the budget of its model below.
        size_t pixels = 0;
        for (const request_image& im : r->images) pixels += im.pixels.pixels.size();

        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_) throw std::runtime_error("the engine is stopping");
        // The model may have been unloaded while the prompt was prepared: its queue is no
        // longer read.
        if (m->unloading) throw std::invalid_argument("the model '" + model_id + "' is not loaded");
        /*
            The images of the queued requests hold their pixels until they are encoded.  A
            request that would carry the model beyond its budget is refused, so that a burst
            of large images cannot exhaust the memory of the host.
        */
        if (pixels > 0 && m->queued_pixels.load(std::memory_order_relaxed) + pixels > queued_pixels_budget)
            throw engine_busy("the images already queued for the model '" + model_id
                + "' hold the memory kept for them; submit this request again shortly");
        m->queued_pixels.fetch_add(pixels, std::memory_order_relaxed);
        r->id = next_id_++;
        requests_[r->id] = r;
        m->waiting.push_back(r);
        ++total_requests_;
        wake_.notify_all();
        return r->id;
    }

    uint64_t engine::submit_embeddings(const std::shared_ptr<loaded_model>& m, const json& req, event_sink sink)
    {
        // The inputs: a text, a list of texts, a list of token identifiers, or a list of
        // such lists.  A text receives the tokens the model adds around its inputs (the
        // final token whose state becomes the vector, for the decoders); token lists are
        // taken as they are.
        std::vector<std::vector<int>> inputs;
        const json& in = req["input"];
        auto input_tokens = [&](const std::string& text) {
            return m->tok.encode(text, m->tok.add_bos_default(), m->tok.add_eos_default(), false);
        };
        auto token_list = [&](const json& list) {
            std::vector<int> ids;
            for (const auto& t : list.elements())
            {
                if (!t.is_integer() || t.as_int() < 0 || t.as_int() >= m->cfg.vocab)
                    throw std::invalid_argument("input holds an invalid token identifier");
                ids.push_back(static_cast<int>(t.as_int()));
            }
            return ids;
        };
        if (in.is_string()) inputs.push_back(input_tokens(in.as_string()));
        else if (in.is_array() && !in.empty() && in[0].is_integer()) inputs.push_back(token_list(in));
        else if (in.is_array())
        {
            for (const auto& e : in.elements())
            {
                if (e.is_string()) inputs.push_back(input_tokens(e.as_string()));
                else if (e.is_array()) inputs.push_back(token_list(e));
                else throw std::invalid_argument("input must hold texts or lists of token identifiers");
            }
        }
        if (inputs.empty()) throw std::invalid_argument("input is empty");
        if (inputs.size() > 2048) throw std::invalid_argument("at most 2048 inputs per request");
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            if (inputs[i].empty()) throw std::invalid_argument("input " + std::to_string(i) + " is empty");
            if (static_cast<long>(inputs[i].size()) > m->context)
                throw std::invalid_argument("input " + std::to_string(i) + " holds " + std::to_string(inputs[i].size())
                    + " tokens, beyond the " + std::to_string(m->context) + " tokens the model reads at once");
        }
        const long long dimensions = req["dimensions"].as_int(0);
        if (dimensions < 0 || dimensions > m->cfg.d_model)
            throw std::invalid_argument("dimensions must lie between 1 and " + std::to_string(m->cfg.d_model));

        auto job = std::make_shared<embedding_job>();
        job->sink = std::move(sink);
        job->vectors.resize(inputs.size());
        job->remaining = static_cast<long>(inputs.size());
        job->dimensions = static_cast<long>(dimensions);
        job->submitted = clock_type::now();
        std::vector<std::shared_ptr<request_state>> parts;
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            auto r = std::make_shared<request_state>();
            r->model_id = m->id;
            r->job = job;
            r->job_index = static_cast<long>(i);
            r->submitted = job->submitted;
            job->tokens += static_cast<long>(inputs[i].size());
            r->prompt.swap(inputs[i]);
            r->keys = r->prompt;
            parts.push_back(r);
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_) throw std::runtime_error("the engine is stopping");
        if (m->unloading) throw std::invalid_argument("the model '" + m->id + "' is not loaded");
        job->id = next_id_++;
        jobs_[job->id] = job;
        for (auto& r : parts)
        {
            r->id = next_id_++;
            m->waiting.push_back(r);
        }
        ++total_requests_;
        wake_.notify_all();
        return job->id;
    }

    void engine::complete_part(loaded_model& m, request_state& r, const float* hidden)
    {
        // The state of the last token, cut to the dimensions asked (the leading ones, for
        // the models trained to keep their meaning when shortened), at unit length.
        embedding_job& job = *r.job;
        const long n = job.dimensions > 0 ? job.dimensions : m.cfg.d_model;
        std::vector<float> v(hidden, hidden + n);
        double norm = 0;
        for (float x : v) norm += static_cast<double>(x) * x;
        const float scale = norm > 0 ? static_cast<float>(1.0 / std::sqrt(norm)) : 0.0f;
        for (float& x : v) x *= scale;
        job.vectors[static_cast<size_t>(r.job_index)].swap(v);
        r.ph = request_state::phase::done;
        r.finished = clock_type::now();
        if (r.seq >= 0) m.runtime->release_sequence(r.seq);
        r.seq = -1;
        if (job.started.time_since_epoch().count() == 0 || r.started < job.started) job.started = r.started;
        if (--job.remaining > 0 || job.ended) return;

        job.ended = true;
        json data = json::array();
        for (size_t i = 0; i < job.vectors.size(); ++i)
        {
            json e = json::object();
            e["index"] = static_cast<long long>(i);
            e["embedding"] = base64_floats(job.vectors[i]);
            data.push_back(e);
        }
        json done = json::object();
        done["data"] = data;
        done["dimensions"] = n;
        json usage = json::object();
        usage["prompt_tokens"] = job.tokens;
        usage["total_tokens"] = job.tokens;
        done["usage"] = usage;
        json timings = json::object();
        const clock_type::time_point end = clock_type::now();
        const double compute = seconds_since(job.started, end);
        timings["queued_ms"] = 1000.0 * seconds_since(job.submitted, job.started);
        timings["prompt_ms"] = 1000.0 * compute;
        timings["prompt_per_second"] = compute > 0 ? job.tokens / compute : 0.0;
        done["timings"] = timings;
        job.sink(ALBIREO_EVENT_DONE, done.dump());
        std::lock_guard<std::mutex> lock(mutex_);
        jobs_.erase(job.id);
    }

    void engine::end_job(embedding_job& job, const std::string& code, const std::string& message)
    {
        // The first failure or cancellation of an input ends the whole request; its other
        // inputs see the cancellation and stop.
        job.cancelled = true;
        if (job.ended) return;
        job.ended = true;
        json e = json::object();
        e["code"] = code;
        e["message"] = message;
        if (job.sink) job.sink(ALBIREO_EVENT_ERROR, e.dump());
        std::lock_guard<std::mutex> lock(mutex_);
        jobs_.erase(job.id);
    }

    void engine::cancel_job(embedding_job& job)
    {
        // The parts of the request that remain see the cancellation and stop without an event.
        job.cancelled = true;
        if (job.ended) return;
        job.ended = true;
        json done = json::object();
        done["finish_reason"] = "cancelled";
        json usage = json::object();
        usage["prompt_tokens"] = job.tokens;
        usage["total_tokens"] = job.tokens;
        done["usage"] = usage;
        if (job.sink) job.sink(ALBIREO_EVENT_DONE, done.dump());
        std::lock_guard<std::mutex> lock(mutex_);
        jobs_.erase(job.id);
    }

    void engine::cancel(uint64_t id)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = requests_.find(id);
        if (it != requests_.end()) it->second->cancelled = true;
        auto j = jobs_.find(id);
        if (j != jobs_.end()) j->second->cancelled = true;
        wake_.notify_all();
    }

    // Scheduler

    void engine::run()
    {
#ifdef ALBIREO_TENSOR_BACKEND
        // CUDA keeps one current device per thread: this thread computes on the card of the
        // engine.
        if (device_ && !device_->bind_thread())
            log(ALBIREO_LOG_WARNING, "device: the card of the engine cannot be selected");
#endif
        for (;;)
        {
            std::vector<std::shared_ptr<loaded_model>> models;
            // Whether a language model has requests: the embedding models then compute
            // short passes, the answers being what the users wait for.
            bool answering = false;
            std::vector<bool> busy;
            bool woken = false;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                // Without requests, the thread still wakes now and then to give the memory of
                // the idle models back (trim_idle).
                woken = wake_.wait_for(lock, std::chrono::seconds(5), [&]() {
                    if (stop_) return true;
                    for (const auto& m : models_)
                        if (m.second->unloading || !m.second->waiting.empty() || !m.second->active.empty()) return true;
                    return false;
                });
                if (stop_) break;
                for (const auto& m : models_)
                {
                    models.push_back(m.second);
                    const bool has_requests = !m.second->waiting.empty() || !m.second->active.empty();
                    busy.push_back(has_requests);
                    // The warm-ups of the histories leave the embedding models their whole passes.
                    bool clients = false;
                    for (const auto& r : m.second->waiting) clients = clients || !r->warm;
                    for (const auto& r : m.second->active) clients = clients || !r->warm;
                    if (!m.second->cfg.is_embedding() && clients) answering = true;
                }
            }
            if (!woken)
            {
                trim_idle(models);
                continue;
            }
            /*
                Whether an answer to a user is being written in any model: the passes then read
                few tokens of prompts.  The answers of the work in the background leave the
                prompts their whole budget.
            */
            bool decoding = false;
            for (const auto& m : models)
                for (const auto& r : m->active)
                    if (r->ph == request_state::phase::decode && !r->background) decoding = true;
            // The device keeps the copies of the models with requests, and may give the
            // room of the others to them (tensor_backend.h).
            for (size_t i = 0; i < models.size(); ++i) models[i]->runtime->set_busy(busy[i]);
            for (auto& m : models)
            {
                if (m->unloading)
                {
                    // Finish what the model still holds, then let it go.
                    std::deque<std::shared_ptr<request_state>> waiting;
                    {
                        std::lock_guard<std::mutex> lock(mutex_);
                        waiting.swap(m->waiting);
                    }
                    for (auto& r : waiting)
                    {
                        try
                        {
                            fail(*r, "unloaded", "the model was unloaded");
                        }
                        catch (...)
                        {
                            // Out of memory while the event was written: the request ends without it.
                        }
                    }
                    abandon(*m, "unloaded", "the model was unloaded");
                    const std::string id = m->id;
                    {
                        std::lock_guard<std::mutex> lock(mutex_);
                        models_.erase(id);
                        leaving_.insert(id);
                    }
                    /*
                        The last reference destroys the model here, on the thread of its card,
                        which closes its files before unload_model() returns, since Windows
                        deletes no file that a process holds open.
                    */
                    m.reset();
                    std::lock_guard<std::mutex> lock(mutex_);
                    leaving_.erase(id);
                    ++left_[id];
                    unloaded_.notify_all();
                    continue;
                }
                try
                {
                    const bool short_pass = m->cfg.is_embedding() && answering;
                    step(m, short_pass ? std::min<long>(m->batch_tokens, 16) : m->batch_tokens, decoding);
                    // An embedding model keeps nothing between its requests: once idle, the
                    // memory of the inputs it read goes back to the system.
                    if (m->cfg.is_embedding() && m->active.empty())
                    {
                        bool idle = false;
                        {
                            std::lock_guard<std::mutex> lock(mutex_);
                            idle = m->waiting.empty();
                        }
                        if (idle) m->runtime->trim_memory();
                    }
                }
                catch (const std::bad_alloc&)
                {
                    /*
                        The system ran out of memory during the pass.  Its requests end with the
                        code of a full memory of keys and values, and the free blocks go back to
                        the system, so that the next requests find room.
                    */
                    abandon(*m, "out_of_memory", "the system has no memory left for this request");
                    trim_after_failure(*m);
                }
                catch (const std::exception& e)
                {
                    try
                    {
                        log(ALBIREO_LOG_ERROR, "model '" + m->id + "': " + e.what());
                    }
                    catch (...)
                    {
                    }
                    abandon(*m, "internal", e.what());
                }
                catch (...)
                {
                    abandon(*m, "internal", "unknown error");
                }
            }
            // The models without requests for a while give back their free blocks, whatever the others compute.
            models.erase(std::remove(models.begin(), models.end(), nullptr), models.end());
            trim_idle(models);
        }
    }

    void engine::trim_after_failure(loaded_model& m)
    {
        try
        {
            m.runtime->trim_memory();
        }
        catch (...)
        {
        }
    }

    void engine::abandon(loaded_model& m, const std::string& code, const std::string& message)
    {
        /*
            Ends every request the model computes with an error and gives their sequences
            back.  Writing an event may run out of memory: that request then ends without
            its event, and the others still end.
        */
        for (auto& r : m.active)
        {
            try
            {
                if (r->ph != request_state::phase::done) fail(*r, code, message);
            }
            catch (...)
            {
                r->ph = request_state::phase::done;
            }
            try
            {
                if (r->seq >= 0) m.runtime->release_sequence(r->seq);
            }
            catch (...)
            {
            }
            r->seq = -1;
        }
        m.active.clear();
    }

    void engine::trim_idle(const std::vector<std::shared_ptr<loaded_model>>& models)
    {
        // The free blocks of a language model without requests for a while go back to the
        // system; its cached conversations stay.
        const auto now = clock_type::now();
        for (const auto& m : models)
        {
            if (m->trimmed || m->unloading || !m->active.empty()) continue;
            if (seconds_since(m->last_step, now) < 30) continue;
            m->runtime->trim_memory();
            m->trimmed = true;
        }
    }

    void engine::drop_cancelled(loaded_model& m)
    {
        // The cancelled requests leave the queue at once, whether a slot is free or not.
        std::vector<std::shared_ptr<request_state>> dropped;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto it = m.waiting.begin(); it != m.waiting.end();)
            {
                if ((*it)->is_cancelled())
                {
                    dropped.push_back(*it);
                    it = m.waiting.erase(it);
                }
                else
                {
                    ++it;
                }
            }
        }
        for (auto& r : dropped) finish(m, *r, "cancelled");
    }

    bool engine::preempt(loaded_model& m, const request_state* keep)
    {
        /*
            Gives the memory of a request reading its prompt to the answers being written,
            the request admitted last first: it goes back to the front of the queue
            (requeue_preempted) and reads its prompt again once there is room.  A warm-up of a
            history gives its memory first: it ends, its keys and values joining the cached
            sequences, which reserve() gives back.
        */
        for (const auto& w : m.active)
            if (w.get() != keep && w->warm && w->ph == request_state::phase::prefill)
            {
                finish(m, *w, "replaced");
                return true;
            }
        for (auto it = m.active.rbegin(); it != m.active.rend(); ++it)
        {
            request_state& r = **it;
            if (&r == keep || r.ph != request_state::phase::prefill || r.job || r.seq < 0) continue;
            if (m.runtime->sequence_length(r.seq) == 0) continue;
            m.runtime->release_sequence(r.seq);
            r.seq = -1;
            r.kv_tokens.clear();
            r.cached = 0;
            r.ph = request_state::phase::waiting;
            ++m.preempted;
            log(ALBIREO_LOG_DEBUG, "model '" + m.id + "': a prompt being read gave its memory to the answers being "
                "written, and will be read again");
            return true;
        }
        return false;
    }

    void engine::requeue_preempted(loaded_model& m)
    {
        std::vector<std::shared_ptr<request_state>> back;
        for (const auto& r : m.active)
            if (r->ph == request_state::phase::waiting) back.push_back(r);
        if (back.empty()) return;
        // Back in the queue before they leave the active requests, so that a failure of the
        // insertion leaves them where abandon() finds them.
        {
            std::lock_guard<std::mutex> lock(mutex_);
            m.waiting.insert(m.waiting.begin(), back.begin(), back.end());
        }
        m.active.erase(std::remove_if(m.active.begin(), m.active.end(),
            [](const std::shared_ptr<request_state>& r) { return r->ph == request_state::phase::waiting; }),
            m.active.end());
    }

    void engine::admit(loaded_model& m)
    {
        yield_warm_ups(m);
        for (;;)
        {
            std::shared_ptr<request_state> r;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (m.waiting.empty() || static_cast<long>(m.active.size()) >= m.max_sequences) return;
                // Room for the request among the active ones before it leaves the queue, so that
                // an exception from here on ends it with the others (abandon).
                m.active.reserve(m.active.size() + 1);
                // The requests of the clients in their order, the warm-ups of the histories after them.
                auto next = m.waiting.begin();
                while (next != m.waiting.end() && (*next)->warm) ++next;
                if (next == m.waiting.end()) next = m.waiting.begin();
                r = *next;
                m.waiting.erase(next);
            }
            m.active.push_back(r);
            if (r->is_cancelled())
            {
                finish(m, *r, "cancelled");
                m.active.pop_back();
                continue;
            }
            r->started = clock_type::now();
            /*
                A request that joined the queue after yield_warm_ups() read it may leave it, in this
                call, right after the warm-up of its own conversation, which then holds the sequence
                the two share: the warm-up ends here as it does there, and the request finds its keys
                and values among the cached sequences instead of reading its whole prompt again.
            */
            if (!r->warm) end_warm_ups(m, *r);
            if (!assign_sequence(m, *r))
            {
                fail(*r, "out_of_memory", "no memory left for the keys and values of this request");
                m.active.pop_back();
                continue;
            }
            r->ph = request_state::phase::prefill;
            // A warm-up whose answer left the cached sequences meanwhile would read its whole history: it ends.
            if (r->warm && static_cast<long>(r->prompt.size()) - r->cached > 2 * r->max_tokens)
            {
                finish(m, *r, "replaced");
                m.active.pop_back();
                continue;
            }
            // A text being scored receives its scores alone.
            if (r->cached > 0 && !r->score)
            {
                json p = json::object();
                p["prompt_done"] = r->cached;
                p["prompt_total"] = static_cast<long>(r->prompt.size());
                p["cached"] = r->cached;
                r->sink(ALBIREO_EVENT_PROGRESS, p.dump());
            }
        }
    }

    bool engine::assign_sequence(loaded_model& m, request_state& r)
    {
        // The cached sequence sharing the longest prefix with the prompt, one prompt token
        // at least being left to compute: its logits begin the answer.  A text being scored
        // computes the row of the token before its first score.
        const long limit = r.score ? std::max<long>(0, r.score_from - 1) : static_cast<long>(r.prompt.size()) - 1;
        long best_len = 0;
        size_t best = m.idle.size();
        for (size_t i = 0; i < m.idle.size(); ++i)
        {
            const long n = std::min(limit, common_prefix(m.idle[i].tokens, r.keys));
            if (n > best_len)
            {
                best_len = n;
                best = i;
            }
        }
        if (best < m.idle.size())
        {
            cache_entry& e = m.idle[best];
            const bool take = best_len * 2 >= static_cast<long>(e.tokens.size());
            // A runtime with recurrent states goes back to the lengths it saved: the tokens after them are read again.
            best_len = m.runtime->restorable_length(e.seq, best_len);
            /*
                The request owns its sequence before a truncation or a copy, which may throw with the graph of
                OpenVINO: the error then releases it with the request, and no entry of the cache names it.
            */
            if (take)
            {
                // The rest of the cached sequence is of no further use: take it over.
                r.seq = e.seq;
                m.idle.erase(m.idle.begin() + static_cast<std::ptrdiff_t>(best));
                m.runtime->truncate_sequence(r.seq, best_len);
            }
            else
            {
                // Another conversation may still need it: copy the shared prefix.
                r.seq = m.runtime->create_sequence();
                bool copied = m.runtime->copy_sequence(e.seq, r.seq, best_len);
                while (!copied && m.idle.size() > 1)
                {
                    // Free the least recently used other sequence and try again.
                    size_t lru = m.idle.size();
                    for (size_t i = 0; i < m.idle.size(); ++i)
                        if (i != best && (lru == m.idle.size() || m.idle[i].stamp < m.idle[lru].stamp)) lru = i;
                    m.runtime->release_sequence(m.idle[lru].seq);
                    m.idle.erase(m.idle.begin() + static_cast<std::ptrdiff_t>(lru));
                    if (lru < best) --best;
                    copied = m.runtime->copy_sequence(m.idle[best].seq, r.seq, best_len);
                }
                if (!copied)
                {
                    m.runtime->release_sequence(r.seq);
                    r.seq = m.idle[best].seq;
                    m.idle.erase(m.idle.begin() + static_cast<std::ptrdiff_t>(best));
                    m.runtime->truncate_sequence(r.seq, best_len);
                }
                else
                {
                    m.idle[best].stamp = ++m.stamp;
                }
            }
            r.cached = best_len;
        }
        else
        {
            r.seq = m.runtime->create_sequence();
            r.cached = 0;
        }
        r.kv_tokens.assign(r.keys.begin(), r.keys.begin() + r.cached);
        return true;
    }

    bool engine::reserve(loaded_model& m, int seq, long length)
    {
        while (!m.runtime->reserve_sequence(seq, length))
        {
            if (m.idle.empty()) return false;
            size_t lru = 0;
            for (size_t i = 1; i < m.idle.size(); ++i)
                if (m.idle[i].stamp < m.idle[lru].stamp) lru = i;
            m.runtime->release_sequence(m.idle[lru].seq);
            m.idle.erase(m.idle.begin() + static_cast<std::ptrdiff_t>(lru));
        }
        return true;
    }

    void engine::advance_encoding(loaded_model& m)
    {
        // The request whose image is being encoded: the encoding stops when it has left.
        request_state* owner = nullptr;
        bool answering = false;
        for (const auto& rp : m.active)
        {
            if (rp->id == m.vision_owner && rp->ph == request_state::phase::prefill) owner = rp.get();
            if (rp->ph == request_state::phase::decode) answering = true;
        }
        if (!owner || m.vision_image >= owner->images.size())
        {
            m.vision_job.reset();
            m.vision->release_work();
            return;
        }
        const request_image& image = owner->images[m.vision_image];
        const std::array<uint8_t, 32> digest = image.digest;
        try
        {
            // A short slice while answers are being written, so that their tokens keep coming.
            if (!m.vision->advance(*m.vision_job, answering ? 0.1 : 0.5)) return;
            const std::shared_ptr<std::vector<float>> out = std::make_shared<std::vector<float>>();
            out->swap(m.vision_job->output());
            const std::shared_ptr<const std::vector<float>> features = out;
            log(ALBIREO_LOG_DEBUG, "model '" + m.id + "': image of " + std::to_string(image.grid_w) + "x"
                + std::to_string(image.grid_h) + " tokens encoded in "
                + std::to_string(static_cast<long>(1000 * m.vision_job->seconds())) + " ms");
            keep_encoding(m, digest, features);
            for (const auto& rp : m.active)
                for (request_image& im : rp->images)
                    if (!im.features && im.digest == digest)
                    {
                        im.features = features;
                        drop_pixels(m, im);
                    }
        }
        catch (const std::exception& e)
        {
            /*
                The requests that wait for this image end with the error of its encoding, before
                this pass is built; the other requests of the model go on.
            */
            std::string code, message;
            encoding_error(e, code, message);
            m.vision_job.reset();
            m.vision->release_work();
            try
            {
                log(ALBIREO_LOG_WARNING, "model '" + m.id + "': " + message);
            }
            catch (...)
            {
            }
            for (const auto& rp : m.active)
            {
                if (rp->ph == request_state::phase::done) continue;
                for (const request_image& im : rp->images)
                    if (!im.features && im.digest == digest)
                    {
                        fail(*rp, code, message);
                        break;
                    }
            }
            if (code == "out_of_memory") trim_after_failure(m);
            return;
        }
        m.vision_job.reset();
        m.vision->release_work();
    }

    bool engine::step(const std::shared_ptr<loaded_model>& mp, long budget_tokens, bool answering)
    {
        loaded_model& m = *mp;
        for (auto& r : m.active)
            if (r->is_cancelled() && r->ph != request_state::phase::done) finish(m, *r, "cancelled");
        m.active.erase(std::remove_if(m.active.begin(), m.active.end(), request_done), m.active.end());
        drop_cancelled(m);
        admit(m);
        if (m.active.empty())
        {
            m.n_active = 0;
            m.n_warming = 0;
            return false;
        }
        if (m.vision_job) advance_encoding(m);

        /*
            The next token of every request being generated, with its draft, then slices of the
            prompts.  A row of an answer holds its next token and its draft, with the logits of
            each of them.
        */
        struct row { request_state* r; long count; bool logits; long logit_count; };
        std::vector<row> rows;
        forward_batch& b = m.batch;
        b.clear();
        b.hidden_only = m.cfg.is_embedding();
        const bool multimodal = m.cfg.multimodal_rope();
        long budget = budget_tokens;
        // The answers whose next token the pass computes, each with the memory of that token.
        std::vector<request_state*> answers;
        for (auto& rp : m.active)
        {
            request_state& r = *rp;
            if (r.ph != request_state::phase::decode) continue;
            r.draft.clear();
            const long len = m.runtime->sequence_length(r.seq);
            if (len + 1 > m.context)
            {
                finish(m, r, "length");
                continue;
            }
            bool reserved = reserve(m, r.seq, len + 1);
            while (!reserved && preempt(m)) reserved = reserve(m, r.seq, len + 1);
            if (!reserved)
            {
                // The answers being written hold the whole memory of the keys and values.
                fail(r, "out_of_memory", "no memory left for the keys and values of this answer");
                continue;
            }
            answers.push_back(&r);
        }
        // The tokens of drafts each answer may add to the pass.
        const long n_answers = static_cast<long>(answers.size());
        const long draft_share = n_answers > 0 ? std::max<long>(0, draft_pass_tokens - n_answers) / n_answers : 0;
        for (request_state* rp : answers)
        {
            request_state& r = *rp;
            const long len = m.runtime->sequence_length(r.seq);
            /*
                A draft, within the context, and within the memory the pool has left once every
                answer holds the place of its next token: a draft takes no block from a cached
                sequence or from a prompt being read.  None while the engine writes the end of
                a reasoning.
            */
            const long most = std::min(std::min(draft_share, r.draft_room), m.context - len - 1);
            if (r.draft_pause > 0)
            {
                --r.draft_pause;
            }
            else if (most > 0 && r.forced.empty())
            {
                propose_draft(r.kv_tokens, r.next_token, most, m.cfg.vocab, r.draft);
                if (!r.draft.empty()
                    && !m.runtime->reserve_sequence(r.seq, len + 1 + static_cast<long>(r.draft.size())))
                    r.draft.clear();
            }
            const long count = 1 + static_cast<long>(r.draft.size());
            const long row0 = static_cast<long>(b.tokens.size());
            b.segments.push_back({ r.seq, row0, count });
            for (long i = 0; i < count; ++i) b.logit_rows.push_back(row0 + i);
            b.tokens.push_back(r.next_token);
            b.tokens.insert(b.tokens.end(), r.draft.begin(), r.draft.end());
            if (multimodal)
            {
                // A generated token follows the last position of the prompt.
                const long p = r.next_position + len - static_cast<long>(r.prompt.size());
                for (long i = 0; i < count; ++i) b.positions.insert(b.positions.end(), { p + i, p + i, p + i });
            }
            rows.push_back({ &r, count, true, count });
            budget -= count;
        }
        requeue_preempted(m);
        // While answers to users are being written, in this model or another, a pass reads few tokens of prompts.
        bool users = answering;
        for (const row& w : rows) users = users || !w.r->background;
        if (users) budget = std::min(budget, prefill_while_answering);

        // The tokens of the prompt of r the pass can read, up to most: none while it waits for an image.
        auto slice = [&](request_state& r, long most) -> long {
            const long done = static_cast<long>(r.kv_tokens.size());
            long n = std::min<long>(static_cast<long>(r.prompt.size()) - done, most);
            /*
                A hybrid decoder reads the last token of a prompt in a pass of its own: the state its
                runtime saves at the end of the pass before is then the one a request with the same
                prompt goes back to, since one token of a prompt is always left to compute.
            */
            if (m.cfg.hybrid() && n > 1 && done + n == static_cast<long>(r.prompt.size())) --n;
            // The slice stops before the first image it reads that is not encoded yet.
            for (size_t i = 0; i < r.images.size(); ++i)
            {
                request_image& im = r.images[i];
                if (im.features || im.start + im.tokens <= done || im.start >= done + n) continue;
                im.features = kept_encoding(m, im.digest);
                if (im.features)
                {
                    drop_pixels(m, im);
                    continue;
                }
                if (!m.vision_job)
                {
                    try
                    {
                        m.vision_job = m.vision->start(im.pixels, im.plan);
                    }
                    catch (const std::exception& e)
                    {
                        // This request ends with the error of its image; the others go on.
                        std::string code, message;
                        encoding_error(e, code, message);
                        m.vision->release_work();
                        fail(r, code, message);
                        if (code == "out_of_memory") trim_after_failure(m);
                        return 0L;
                    }
                    m.vision_owner = r.id;
                    m.vision_image = i;
                }
                n = std::min<long>(n, std::max<long>(0, im.start - done));
            }
            return n;
        };
        // The rows the texts being scored may still take in this pass.
        long score_rows_left = score_rows_per_pass;
        // Adds n tokens of the prompt of r to the pass.
        auto read = [&](request_state& r, long n) {
            const long done = static_cast<long>(r.kv_tokens.size());
            // A warm-up needs no logits: it ends with its prompt.  A text being scored needs those of each
            // token before a token it scores, and never those of its last token.
            const bool last = done + n == static_cast<long>(r.prompt.size()) && !r.warm && !r.score;
            const long row0 = static_cast<long>(b.tokens.size());
            b.segments.push_back({ r.seq, row0, n, true });
            if (last) b.logit_rows.push_back(row0 + n - 1);
            long scored_rows = 0;
            if (r.score)
            {
                const long first = std::max(done, r.score_from - 1);
                const long end = std::min(done + n, static_cast<long>(r.prompt.size()) - 1);
                for (long t = first; t < end; ++t) b.logit_rows.push_back(row0 + t - done);
                scored_rows = std::max<long>(0, end - first);
                score_rows_left -= scored_rows;
            }
            b.tokens.insert(b.tokens.end(), r.prompt.begin() + done, r.prompt.begin() + done + n);
            if (multimodal)
                b.positions.insert(b.positions.end(), r.positions.begin() + 3 * done,
                    r.positions.begin() + 3 * (done + n));
            // The tokens of the images read their encodings: a row of input_width() values each.
            for (const request_image& im : r.images)
            {
                const long from = std::max(im.start, done), to = std::min(im.start + im.tokens, done + n);
                if (from >= to) continue;
                const size_t width = static_cast<size_t>(m.cfg.input_width());
                for (long t = from; t < to; ++t)
                {
                    b.embedding_rows.push_back(row0 + t - done);
                    const float* row = im.features->data() + static_cast<size_t>(t - im.start) * width;
                    b.embeddings.insert(b.embeddings.end(), row, row + width);
                }
            }
            rows.push_back({ &r, n, last || scored_rows > 0, last ? 1 : scored_rows });
            budget -= n;
        };

        /*
            The prompts being read take the budget in turn, the first one changing at each step,
            so that a short prompt does not wait for the whole of a long one.  A prompt without
            room waits while another request computes in the pass.  When none does, the prompt
            admitted first among those without room takes the memory of the prompts admitted
            after it, or ends when that is not enough, so that two prompts never wait for each
            other.  The warm-ups of the histories read with the budget the prompts of the requests
            leave, and not while an answer to a user is being written; one without room ends.
        */
        std::vector<request_state*> reading;    // in the order of admission, the warm-ups last
        for (auto& rp : m.active)
            if (rp->ph == request_state::phase::prefill && !rp->warm) reading.push_back(rp.get());
        const size_t requests = reading.size();
        if (!users)
            for (auto& rp : m.active)
                if (rp->ph == request_state::phase::prefill && rp->warm) reading.push_back(rp.get());
        const size_t first = requests == 0 ? 0 : m.prefill_turn++ % requests;
        request_state* blocked = nullptr;
        size_t blocked_at = 0;
        long blocked_n = 0;
        for (size_t k = 0; k < reading.size() && budget > 0; ++k)
        {
            const size_t at = k < requests ? (first + k) % requests : k;
            request_state& r = *reading[at];
            if (r.ph != request_state::phase::prefill) continue;
            /*
                A text being scored reads its tokens before the first score with the budget of any prompt, then as
                many as the rows left to the texts being scored in this pass, its last token, which needs no row,
                with the others when they all fit.
            */
            long cap = budget;
            if (r.score)
            {
                const long done = static_cast<long>(r.kv_tokens.size());
                const long rest = static_cast<long>(r.prompt.size()) - done;
                const long before = std::max<long>(0, r.score_from - 1 - done);
                const long rows_to_end = std::max<long>(0, rest - before - 1);
                cap = std::min(budget, rows_to_end <= score_rows_left ? rest : before + score_rows_left);
            }
            const long n = slice(r, cap);
            if (n <= 0) continue;
            if (!reserve(m, r.seq, static_cast<long>(r.kv_tokens.size()) + n))
            {
                if (r.warm)
                {
                    finish(m, r, "replaced");
                    continue;
                }
                if (!blocked || at < blocked_at)
                {
                    blocked = &r;
                    blocked_at = at;
                    blocked_n = n;
                }
                continue;
            }
            read(r, n);
        }
        if (rows.empty() && blocked)
        {
            request_state& r = *blocked;
            const long end = static_cast<long>(r.kv_tokens.size()) + blocked_n;
            bool reserved = false;
            while (!reserved && preempt(m, &r)) reserved = reserve(m, r.seq, end);
            if (reserved) read(r, blocked_n);
            else fail(r, "out_of_memory", "the keys and values of this prompt do not fit in memory");
        }
        requeue_preempted(m);
        if (rows.empty())
        {
            m.active.erase(std::remove_if(m.active.begin(), m.active.end(), request_done), m.active.end());
            return false;
        }

        m.runtime->forward(b, m.logits);
        m.last_step = clock_type::now();
        m.trimmed = false;

        long prompt_tokens = 0, generated = 0;
        size_t logit_row = 0;
        const long V = m.cfg.vocab;
        // The rows whose next token is drawn: each request has a sampler of its own, so the
        // draws run in parallel and the tokens are then handled in order.
        struct draw { request_state* r; float* logits; int token; };
        std::vector<draw> draws;
        for (const row& w : rows)
        {
            request_state& r = *w.r;
            if (r.ph == request_state::phase::decode)
            {
                r.kv_tokens.push_back(r.next_token);
            }
            else
            {
                const long done = static_cast<long>(r.kv_tokens.size());
                r.kv_tokens.insert(r.kv_tokens.end(), r.keys.begin() + done, r.keys.begin() + done + w.count);
                prompt_tokens += w.count;
                if (r.warm)
                {
                    m.warmed += static_cast<uint64_t>(w.count);
                    // The history read whole: its keys and values join the cached sequences.
                    if (r.kv_tokens.size() == r.prompt.size()) finish(m, r, "read");
                    continue;
                }
                if (!r.job && !r.score)
                {
                    json p = json::object();
                    p["prompt_done"] = static_cast<long>(r.kv_tokens.size());
                    p["prompt_total"] = static_cast<long>(r.prompt.size());
                    p["cached"] = r.cached;
                    r.sink(ALBIREO_EVENT_PROGRESS, p.dump());
                }
                if (r.score)
                {
                    /*
                        The rows of a text being scored: the log probability of the token each one precedes, through
                        the vector kernels of the runtime, which overwrite the row with its exponentials once its
                        target is read. Each score goes to the place of its token: a prompt that gave its memory to
                        the answers being written (preempt()) is read again, and its rows then write the same places
                        again.
                    */
                    const long from = std::max(static_cast<long>(r.kv_tokens.size()) - w.count, r.score_from - 1);
                    float* rows0 = m.logits.data() + logit_row * static_cast<size_t>(V);
                    pool_->parallel_for(w.logit_count, [&](long i, int) {
                        float* lg = rows0 + static_cast<size_t>(i) * static_cast<size_t>(V);
                        const int target = r.prompt[static_cast<size_t>(from + i + 1)];
                        const float picked = lg[target];
                        const float top = qk_max(lg, V);
                        const float sum = qk_exp_shift_sum(lg, top, V);
                        r.score_logprobs[static_cast<size_t>(from + i + 1 - r.score_from)] =
                            static_cast<float>(static_cast<double>(picked - top) - std::log(static_cast<double>(sum)));
                    });
                    logit_row += static_cast<size_t>(w.logit_count);
                    if (r.kv_tokens.size() == r.prompt.size())
                    {
                        r.prompt_end = clock_type::now();
                        finish(m, r, r.cancelled ? "cancelled" : "stop");
                    }
                    else if (r.cancelled)
                    {
                        finish(m, r, "cancelled");
                    }
                    continue;
                }
            }
            if (!w.logits) continue;
            const long this_row = static_cast<long>(logit_row);
            // The row of an answer holds the logits of its next token and of its draft.
            logit_row += static_cast<size_t>(w.logit_count);
            if (r.job)
            {
                // An input of an embedding request, read to its end.
                complete_part(m, r, m.runtime->hidden().data() + this_row * m.cfg.d_model);
                continue;
            }
            float* lg = m.logits.data() + this_row * V;
            if (r.ph == request_state::phase::prefill)
            {
                r.prompt_end = clock_type::now();
                /*
                    The penalties over the last tokens see the end of the prompt as the reference
                    servers do; those over the whole answer read the answer alone, as the servers
                    whose values the authors of the models give.
                */
                if (r.smp->params().repeat_last_n >= 0)
                {
                    const size_t tail = std::min<size_t>(r.prompt.size(), 64);
                    for (size_t i = r.prompt.size() - tail; i < r.prompt.size(); ++i) r.smp->accept(r.prompt[i]);
                }
                r.ph = request_state::phase::decode;
            }
            if (r.cancelled)
            {
                finish(m, r, "cancelled");
                continue;
            }
            draws.push_back({ &r, lg, -1 });
        }
        /*
            The draw of an answer with a draft goes through its logits in order: each token of the
            draft drawn again is kept, and the first one the draw refuses ends the verification,
            with the token drawn in its place; a draft kept whole gains the token its last logits
            draw.  The penalties of each draw count the tokens drawn before it.
        */
        auto sample = [&](draw& d) {
            request_state& r = *d.r;
            if (r.draft.empty())
            {
                d.token = r.smp->sample(d.logits, V);
                return;
            }
            r.drawn.clear();
            for (size_t i = 0; i <= r.draft.size(); ++i)
            {
                const int proposed = i < r.draft.size() ? r.draft[i] : -1;
                const int t = r.smp->sample(d.logits + static_cast<long>(i) * V, V, proposed, r.drawn.data(),
                    r.drawn.size());
                r.drawn.push_back(t);
                if (t != proposed) break;
            }
            d.token = r.drawn.front();
        };
        if (draws.size() == 1)
            sample(draws[0]);
        else if (draws.size() > 1)
            pool_->parallel_for(static_cast<long>(draws.size()),
                [&](long i, int) { sample(draws[static_cast<size_t>(i)]); });
        for (const draw& d : draws)
        {
            request_state& r = *d.r;
            if (!r.draft.empty())
            {
                generated += verify_draft(m, r);
                continue;
            }
            ++generated;
            int token = d.token;
            // The end of a reasoning that reached its budget takes the place of the tokens drawn.
            r.forcing = !r.forced.empty();
            if (r.forcing)
            {
                token = r.forced.front();
                r.forced.pop_front();
            }
            handle_token(m, r, token);
        }

        m.prompted += static_cast<uint64_t>(prompt_tokens);
        m.generated += static_cast<uint64_t>(generated);
        {
            std::lock_guard<std::mutex> lock(stats_mutex_);
            const double t = now_seconds();
            if (generated) generated_window_.emplace_back(t, generated);
            if (prompt_tokens) prompt_window_.emplace_back(t, prompt_tokens);
            total_generated_ += static_cast<uint64_t>(generated);
            total_prompt_ += static_cast<uint64_t>(prompt_tokens);
            while (!generated_window_.empty() && generated_window_.front().first < t - 5) generated_window_.pop_front();
            while (!prompt_window_.empty() && prompt_window_.front().first < t - 5) prompt_window_.pop_front();
        }

        m.active.erase(std::remove_if(m.active.begin(), m.active.end(), request_done), m.active.end());
        long warming = 0;
        for (const auto& r : m.active) warming += r->warm ? 1 : 0;
        m.n_active = static_cast<long>(m.active.size()) - warming;
        m.n_warming = warming;
        m.n_idle = static_cast<long>(m.idle.size());
        return true;
    }

    long engine::verify_draft(loaded_model& m, request_state& r)
    {
        /*
            The keys and values of the step: the next token, then the draft.  The model keeps the
            first drawn - 1 tokens of the draft, the last token drawn following them; the keys and
            values of the tokens of the draft it refused go back to the pool.
        */
        const long proposed = static_cast<long>(r.draft.size());
        const long kept = static_cast<long>(r.drawn.size()) - 1;
        const long base = m.runtime->sequence_length(r.seq) - proposed;
        m.drafted += static_cast<uint64_t>(proposed);
        m.draft_kept += static_cast<uint64_t>(kept);
        if (kept < proposed) m.runtime->truncate_sequence(r.seq, base + kept);
        long handled = 0;
        for (long i = 0; i <= kept; ++i)
        {
            if (i > 0) r.kv_tokens.push_back(r.draft[static_cast<size_t>(i - 1)]);
            ++handled;
            r.forcing = false;
            handle_token(m, r, r.drawn[static_cast<size_t>(i)], base + i);
            if (r.ph == request_state::phase::done) break;
            if (!r.forced.empty() && i < kept)
            {
                // The engine writes the end of the reasoning from here: the draft after this token goes.
                m.runtime->truncate_sequence(r.seq, base + i);
                break;
            }
        }
        /*
            The next draft holds one token more than this one kept; verifications in a row that
            keep nothing pause the drafts, longer at each pause.
        */
        r.draft_room = std::min(m.draft_tokens, std::max<long>(1, kept + 1));
        if (kept > 0)
        {
            r.draft_misses = 0;
        }
        else if (++r.draft_misses % draft_misses_pause == 0)
        {
            const long pauses = std::min<long>(r.draft_misses / draft_misses_pause - 1, 4);
            r.draft_pause = std::min(draft_pause_most, draft_pause_steps << pauses);
        }
        r.draft.clear();
        return handled;
    }

    void engine::handle_token(loaded_model& m, request_state& r, int token, long length)
    {
        if (std::binary_search(m.stops.begin(), m.stops.end(), token))
        {
            finish(m, r, "stop");
            return;
        }
        ++r.generated;
        // The end of a reasoning the engine writes is not a text of the model for its penalties.
        if (!r.forcing) r.smp->accept(token);
        // Control tokens are not text, except the markers the output parser reads.
        if (m.tok.token_type(token) != dlib::hf_tokenizer::TT_CONTROL
            || std::binary_search(m.format->marker_tokens().begin(), m.format->marker_tokens().end(), token))
            r.pending_bytes += m.tok.token_bytes(token);
        const size_t n = complete_utf8(r.pending_bytes);
        if (n > 0)
        {
            /*
                A NUL byte the model writes is no text: it goes out as U+FFFD (1.1.9), so that an answer
                sent back with the history of its conversation passes the check of the bodies.
            */
            const std::string text = json::without_nul(r.pending_bytes.substr(0, n));
            r.pending_bytes.erase(0, n);
            emit_text(m, r, text);
            if (r.ph == request_state::phase::done) return;
        }
        // An answer its format reads as complete ends here, as at the end token of its turn.
        if (r.parser && r.parser->complete())
        {
            finish(m, r, "stop");
            return;
        }
        const bool reasoning = r.parser && r.parser->in_reasoning();
        /*
            The end of a short reasoning: the answer receives the tokens the request gave it, after
            the separation the engine still writes when it ends the reasoning itself.
        */
        if (r.in_reasoning && !reasoning && r.answer_tokens >= 0)
        {
            r.max_tokens = std::min(r.max_tokens, r.generated + static_cast<long>(r.forced.size()) + r.answer_tokens);
            r.answer_tokens = -1;
        }
        // The end of a reasoning the engine writes takes no part in the repetitions of the model.
        if (!r.forcing && loops(r, token, reasoning))
        {
            if (reasoning && !r.closing.empty())
            {
                // A reasoning that goes round in circles ends as a reasoning that reached its budget.
                r.forced.assign(r.closing.begin(), r.closing.end());
                r.closing.clear();
                reset_loops(r);
                log(ALBIREO_LOG_INFO, "engine: model '" + r.model_id + "': a reasoning that repeated itself was "
                    "ended after " + std::to_string(r.generated) + " tokens");
            }
            else
            {
                r.repetition = true;
                log(ALBIREO_LOG_WARNING, "engine: model '" + r.model_id + "': an answer that repeated itself was "
                    "stopped after " + std::to_string(r.generated) + " tokens");
                finish(m, r, "length");
                return;
            }
        }
        // A reasoning that reached its budget: the engine writes its end, one token per step.
        if (r.reasoning_budget >= 0 && r.forced.empty() && !r.closing.empty() && r.parser->in_reasoning()
            && ++r.reasoning_tokens >= r.reasoning_budget)
        {
            r.forced.assign(r.closing.begin(), r.closing.end());
            r.closing.clear();
        }
        if (r.generated >= r.max_tokens || (length >= 0 ? length : m.runtime->sequence_length(r.seq)) + 1 >= m.context)
        {
            finish(m, r, "length");
            return;
        }
        r.next_token = token;
    }

    namespace
    {
        void deliver(request_state& r, std::vector<output_event>& events)
        {
            // The texts of an answer whose history will be read ahead (engine::warm_history()).
            const bool kept = !r.messages.empty();
            for (auto& e : events)
            {
                if (e.kind == output_kind::content)
                {
                    if (kept) r.answer += e.text;
                    r.sink(ALBIREO_EVENT_CONTENT, e.text);
                }
                else if (e.kind == output_kind::reasoning)
                {
                    if (kept) r.thought += e.text;
                    r.sink(ALBIREO_EVENT_REASONING, e.text);
                }
                else
                {
                    json c = json::object();
                    c["index"] = r.tool_calls++;
                    c["id"] = e.call.id;
                    c["name"] = e.call.name;
                    c["arguments"] = e.call.arguments;
                    r.sink(ALBIREO_EVENT_TOOL_CALL, c.dump());
                }
            }
            events.clear();
        }
    }

    void engine::emit_text(loaded_model& m, request_state& r, const std::string& text)
    {
        std::vector<output_event> events;
        /*
            The stop sequences apply to the text the model writes for the request: neither to the
            end of a reasoning the engine writes, nor to the short reasoning of a request that
            asked for none.
        */
        if (r.forcing)
        {
            /*
                The end of a reasoning the engine writes in place of the model is not shown as its
                reasoning; the text of the model held back for the stop sequences goes first.
            */
            if (!r.held.empty())
            {
                r.parser->feed(r.held, events);
                r.held.clear();
                deliver(r, events);
            }
            r.parser->feed(text, events);
            events.erase(std::remove_if(events.begin(), events.end(),
                [](const output_event& e) { return e.kind == output_kind::reasoning; }), events.end());
            deliver(r, events);
            return;
        }
        if (r.stops.empty() || (r.brief && r.parser->in_reasoning()))
        {
            r.parser->feed(r.held + text, events);
            r.held.clear();
            deliver(r, events);
            return;
        }
        r.held += text;
        size_t at = std::string::npos;
        for (const auto& s : r.stops)
        {
            const size_t p = r.held.find(s);
            if (p < at) at = p;
        }
        if (at != std::string::npos)
        {
            r.parser->feed(r.held.substr(0, at), events);
            r.held.clear();
            deliver(r, events);
            finish(m, r, "stop");
            return;
        }
        // Hold back what could begin a stop sequence.
        size_t keep = 0;
        for (const auto& s : r.stops)
            for (size_t len = std::min(s.size() - 1, r.held.size()); len > keep; --len)
                if (r.held.compare(r.held.size() - len, len, s, 0, len) == 0)
                {
                    keep = len;
                    break;
                }
        r.parser->feed(r.held.substr(0, r.held.size() - keep), events);
        r.held.erase(0, r.held.size() - keep);
        deliver(r, events);
    }

    void engine::finish(loaded_model& m, request_state& r, const std::string& reason, bool keep_cache)
    {
        if (r.ph == request_state::phase::done) return;
        drop_request_pixels(m, r);
        if (r.job)
        {
            r.ph = request_state::phase::done;
            if (r.seq >= 0) m.runtime->release_sequence(r.seq);
            r.seq = -1;
            if (reason == "cancelled") cancel_job(*r.job);
            else end_job(*r.job, reason, "the request was " + reason);
            return;
        }
        std::vector<output_event> events;
        if (r.parser)
        {
            if (!r.held.empty()) r.parser->feed(r.held, events);
            r.held.clear();
            r.parser->finish(events);
            deliver(r, events);
        }
        r.ph = request_state::phase::done;
        r.finished = clock_type::now();

        json done = json::object();
        done["finish_reason"] = reason == "stop" && r.tool_calls > 0 ? std::string("tool_calls") : reason;
        if (r.repetition) done["repetition"] = true;
        if (r.score)
        {
            // The bytes of each token of the text scored, and its log probability, null before the first score.
            json bytes = json::array(), logprobs = json::array();
            for (size_t k = 0; k < r.score_bytes.size(); ++k)
            {
                bytes.push_back(r.score_bytes[k]);
                const long at = r.score_text + static_cast<long>(k) - r.score_from;
                const float v = at >= 0 && at < static_cast<long>(r.score_logprobs.size())
                    ? r.score_logprobs[static_cast<size_t>(at)] : std::numeric_limits<float>::quiet_NaN();
                if (std::isfinite(v))
                    logprobs.push_back(static_cast<double>(v));
                else
                    logprobs.push_back(json());
            }
            done["bytes"] = std::move(bytes);
            done["logprobs"] = std::move(logprobs);
        }
        json usage = json::object();
        usage["prompt_tokens"] = static_cast<long>(r.prompt.size());
        usage["completion_tokens"] = r.generated;
        usage["total_tokens"] = static_cast<long>(r.prompt.size()) + r.generated;
        usage["cached_tokens"] = r.cached;
        done["usage"] = usage;
        json timings = json::object();
        const bool started = r.started.time_since_epoch().count() != 0;
        const bool prompted = r.prompt_end.time_since_epoch().count() != 0;
        timings["queued_ms"] = started ? 1000.0 * seconds_since(r.submitted, r.started) : 0.0;
        if (prompted)
        {
            const double pt = seconds_since(r.started, r.prompt_end);
            const double gt = seconds_since(r.prompt_end, r.finished);
            const long computed = static_cast<long>(r.prompt.size()) - r.cached;
            timings["prompt_ms"] = 1000.0 * pt;
            timings["generation_ms"] = 1000.0 * gt;
            timings["prompt_per_second"] = pt > 0 ? computed / pt : 0.0;
            timings["generation_per_second"] = gt > 0 && r.generated > 1 ? (r.generated - 1) / gt : 0.0;
            auto average = [](std::atomic<double>& rate, double sample) {
                const double old = rate.load(std::memory_order_relaxed);
                rate.store(old > 0 ? 0.7 * old + 0.3 * sample : sample, std::memory_order_relaxed);
            };
            // A text being scored reads its rows of logits besides its tokens: it measures no prompt.
            if (computed >= 64 && pt > 0 && !r.score) average(m.prompt_rate, computed / pt);
            if (r.generated >= 8 && gt > 0) average(m.generation_rate, (r.generated - 1) / gt);
        }
        done["timings"] = timings;
        r.sink(ALBIREO_EVENT_DONE, done.dump());

        // Whether the sequence of the request joined the cached ones, as the last of them.
        bool cached = false;
        if (r.seq >= 0)
        {
            if (keep_cache && !r.kv_tokens.empty())
            {
                // The keys and values of a draft beyond the tokens kept go back to the pool.
                const long kept = static_cast<long>(r.kv_tokens.size());
                if (m.runtime->sequence_length(r.seq) > kept) m.runtime->truncate_sequence(r.seq, kept);
                cache_entry e;
                e.seq = r.seq;
                e.tokens.swap(r.kv_tokens);
                e.stamp = ++m.stamp;
                m.idle.push_back(std::move(e));
                cached = true;
                // A bounded number of cached sequences, the least recently used dropped: fewer for a
                // hybrid decoder, whose sequences keep the states of their layers, saved ones included.
                const size_t limit = m.cfg.hybrid() ? 4 : static_cast<size_t>(std::max<long>(4, 2 * m.max_sequences));
                while (m.idle.size() > limit)
                {
                    size_t lru = 0;
                    for (size_t i = 1; i < m.idle.size(); ++i)
                        if (m.idle[i].stamp < m.idle[lru].stamp) lru = i;
                    m.runtime->release_sequence(m.idle[lru].seq);
                    m.idle.erase(m.idle.begin() + static_cast<std::ptrdiff_t>(lru));
                }
            }
            else
            {
                m.runtime->release_sequence(r.seq);
            }
            r.seq = -1;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            requests_.erase(r.id);
        }
        /*
            An answer the client keeps, whole or cut at its length: its history is read ahead of
            the next question.  The cached sequence is the last one, the least recently used
            others leaving before it.
        */
        if (cached && (reason == "stop" || reason == "length") && !r.messages.empty() && r.tool_calls == 0)
            warm_history(m, r, m.idle.back().tokens);
    }

    void engine::warm_history(loaded_model& m, const request_state& r, const std::vector<int>& cached)
    {
        /*
            The next request of the conversation renders this answer as a turn of its history,
            which the formats write otherwise than the tokens the model generated: the templates
            of the reasoning models drop the reasoning of the earlier turns, those of Qwen 3 the
            empty reasoning that opens an answer without reasoning, and the text of the answer
            is tokenized again.  The cached sequence of the request then matches the next prompt
            up to the start of the answer only, and the next request would read the whole answer
            again before its first token.  The history is rendered here as that request will
            render it, with a question of one letter, twice, so that the tokens the two renderings
            share end where the text of the question begins; a request of its own, in the
            background and without a client, reads them now, while the user reads the answer.
            Its keys and values then join the cached sequences, and the next request computes its
            question only.  A request of a client that starts with this history takes over what
            the warm-up has read when it arrives (yield_warm_ups()).
        */
        if (m.unloading) return;
        auto w = std::make_shared<request_state>();
        try
        {
            std::vector<chat_message> history = r.messages;
            chat_message answer;
            answer.role = "assistant";
            answer.content = r.answer;
            answer.reasoning = r.thought;
            history.push_back(answer);
            std::vector<int> renderings[2];
            std::vector<request_image> placed;
            for (int k = 0; k < 2; ++k)
            {
                std::vector<chat_message> next = history;
                chat_message question;
                question.role = "user";
                question.content = k == 0 ? "A" : "B";
                next.push_back(question);
                std::vector<prompt_piece> pieces;
                m.format->render(next, r.options, pieces);
                std::vector<request_image> images;
                for (const request_image& im : r.images)
                {
                    // The encodings of the images, without their pixels, which the request gave back.
                    if (!im.features) return;
                    request_image copy;
                    copy.digest = im.digest;
                    copy.grid_w = im.grid_w;
                    copy.grid_h = im.grid_h;
                    copy.tokens = im.tokens;
                    copy.plan = im.plan;
                    copy.features = im.features;
                    images.push_back(copy);
                }
                renderings[k] = prompt_tokens(m, pieces, images);
                if (k == 0) placed.swap(images);
            }
            const long n = common_prefix(renderings[0], renderings[1]);
            if (n <= 0 || n >= m.context) return;
            w->prompt.assign(renderings[0].begin(), renderings[0].begin() + n);
            for (request_image& im : placed)
            {
                if (im.start + im.tokens > n) return;
                w->images.push_back(im);
            }
            finish_prompt(m, *w);
        }
        catch (const std::exception&)
        {
            // A history the format cannot render again: the next request reads it as it comes.
            return;
        }
        const long known = common_prefix(cached, w->keys);
        if (static_cast<long>(w->keys.size()) - known < min_warm_tokens) return;
        w->model_id = m.id;
        // The tokens the warm-up expects to read, which admit() compares with those it finds cached.
        w->max_tokens = static_cast<long>(w->keys.size()) - known;
        w->warm = true;
        w->background = true;
        w->submitted = clock_type::now();
        w->sink = [](int, const std::string&) {};
        log(ALBIREO_LOG_DEBUG, "model '" + m.id + "': the history of an answer is read ahead of the next question ("
            + std::to_string(w->keys.size() - known) + " tokens)");
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_ || m.unloading) return;
        w->id = next_id_++;
        requests_[w->id] = w;
        m.waiting.push_back(w);
    }

    void engine::yield_warm_ups(loaded_model& m)
    {
        /*
            A warm-up gives way to a request of a client that starts with the history it reads,
            the next question of its conversation: a warm-up being read ends where it is, its keys
            and values joining the cached sequences, and a waiting one leaves the queue, so that
            the request takes over the history at its admission.  The other requests, such as the
            work in the background of the client, compute beside the warm-ups, which also give
            their places among the active requests to the requests waiting for one.
        */
        std::vector<std::shared_ptr<request_state>> dropped;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            bool warming = false;
            long clients = 0;
            for (const auto& w : m.waiting)
            {
                warming = warming || w->warm;
                clients += w->warm ? 0 : 1;
            }
            for (const auto& a : m.active) warming = warming || a->warm;
            if (!warming || clients == 0) return;
            long places = m.max_sequences - static_cast<long>(m.active.size());
            // Whether a waiting request of a client takes over the warm-up (takes_over()).
            auto taken_over = [&](const request_state& warm) {
                for (const auto& c : m.waiting)
                    if (!c->warm && takes_over(*c, warm)) return true;
                return false;
            };
            for (auto it = m.waiting.begin(); it != m.waiting.end();)
            {
                if ((*it)->warm && taken_over(**it))
                {
                    dropped.push_back(*it);
                    it = m.waiting.erase(it);
                }
                else
                {
                    ++it;
                }
            }
            for (const auto& a : m.active)
            {
                if (!a->warm || a->ph != request_state::phase::prefill) continue;
                if (taken_over(*a) || places < clients)
                {
                    dropped.push_back(a);
                    ++places;
                }
            }
        }
        for (const auto& w : dropped) finish(m, *w, "replaced");
        m.active.erase(std::remove_if(m.active.begin(), m.active.end(), request_done), m.active.end());
    }

    void engine::end_warm_ups(loaded_model& m, const request_state& client)
    {
        // The requests keep their order: the one being admitted stays the last of the active ones.
        bool ended = false;
        for (const auto& a : m.active)
        {
            if (!a->warm || a->ph != request_state::phase::prefill || !takes_over(client, *a)) continue;
            finish(m, *a, "replaced");
            ended = true;
        }
        if (ended) m.active.erase(std::remove_if(m.active.begin(), m.active.end(), request_done), m.active.end());
    }

    void engine::fail(request_state& r, const std::string& code, const std::string& message)
    {
        if (r.ph == request_state::phase::done) return;
        r.ph = request_state::phase::done;
        json e = json::object();
        e["code"] = code;
        e["message"] = message;
        if (r.job) end_job(*r.job, code, message);
        else if (r.sink) r.sink(ALBIREO_EVENT_ERROR, e.dump());
        std::shared_ptr<loaded_model> m;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = models_.find(r.model_id);
            if (it != models_.end()) m = it->second;
        }
        // The decoded pixels the request still holds return to the budget of its model.
        if (m) drop_request_pixels(*m, r);
        if (r.seq >= 0)
        {
            if (m) m->runtime->release_sequence(r.seq);
            r.seq = -1;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        requests_.erase(r.id);
    }

    // Queries

    json engine::stats()
    {
        json s = json::object();
        s["variant"] = ALBIREO_ENGINE_VARIANT;
        s["version"] = ALBIREO_VERSION;
        s["threads"] = threads_;
        {
            std::lock_guard<std::mutex> lock(stats_mutex_);
            const double t = now_seconds();
            // The tokens of the last five seconds: none once the engine waits, rather than a
            // rate that falls slowly after the last pass.
            auto rate = [&](const std::deque<std::pair<double, long>>& w) {
                long total = 0;
                double first = t;
                for (const auto& e : w)
                {
                    if (e.first < t - 5) continue;
                    total += e.second;
                    first = std::min(first, e.first);
                }
                return total > 0 ? total / std::max(1.0, t - first) : 0.0;
            };
            s["generation_tokens_per_second"] = rate(generated_window_);
            s["prompt_tokens_per_second"] = rate(prompt_window_);
            s["generated_total"] = static_cast<unsigned long long>(total_generated_);
            s["prompt_total"] = static_cast<unsigned long long>(total_prompt_);
        }
        json models = json::array();
        long active = 0, waiting = 0;
        std::lock_guard<std::mutex> lock(mutex_);
        s["requests_total"] = static_cast<unsigned long long>(total_requests_);
        for (const auto& kv : models_)
        {
            const loaded_model& m = *kv.second;
            // The requests of the clients; the warm-ups of the histories apart.
            long queued = 0, warming = m.n_warming.load();
            for (const auto& r : m.waiting)
            {
                if (r->warm) ++warming;
                else ++queued;
            }
            json j = json::object();
            j["id"] = m.id;
            j["active"] = m.n_active.load();
            j["waiting"] = queued;
            j["warming"] = warming;
            j["cached_sequences"] = m.n_idle.load();
            j["kv_used"] = static_cast<unsigned long long>(m.runtime->kv_bytes_used());
            j["kv_budget"] = static_cast<unsigned long long>(m.runtime->kv_bytes_budget());
            j["generated_total"] = static_cast<unsigned long long>(m.generated.load());
            j["prompt_total"] = static_cast<unsigned long long>(m.prompted.load());
            j["warmed_total"] = static_cast<unsigned long long>(m.warmed.load());
            j["drafted_total"] = static_cast<unsigned long long>(m.drafted.load());
            j["draft_kept_total"] = static_cast<unsigned long long>(m.draft_kept.load());
            j["preempted_total"] = static_cast<unsigned long long>(m.preempted.load());
            active += m.n_active.load();
            waiting += queued;
            models.push_back(j);
        }
        s["active"] = active;
        s["waiting"] = waiting;
        s["models"] = models;
#ifdef ALBIREO_TENSOR_BACKEND
        if (device_)
        {
            s["device"] = device_->stats();
            const json memory = device_->memory();
            if (!memory.is_null()) s["memory"] = memory;
        }
#endif
        return s;
    }

    json engine::query(const json& req)
    {
        const std::string op = req["op"].as_string();
        if (op == "stats") return stats();
        if (op == "describe") return describe();
        if (op == "models")
        {
            json list = json::array();
            std::lock_guard<std::mutex> lock(mutex_);
            for (const auto& kv : models_) list.push_back(model_info(*kv.second));
            json out = json::object();
            out["models"] = list;
            return out;
        }

        std::shared_ptr<loaded_model> m;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = models_.find(req["model"].as_string());
            if (it == models_.end())
                throw std::invalid_argument("the model '" + req["model"].as_string() + "' is not loaded");
            m = it->second;
        }
        json out = json::object();
        if (op == "tokenize")
        {
            const std::vector<int> ids = m->tok.encode(req["text"].as_string(), false, false,
                req["special"].as_bool(false));
            json t = json::array();
            for (int id : ids) t.push_back(id);
            out["tokens"] = t;
            return out;
        }
        if (op == "detokenize")
        {
            std::string text;
            for (const auto& t : req["tokens"].elements())
            {
                const long long id = t.as_int(-1);
                if (!t.is_integer() || id < 0 || id >= m->cfg.vocab)
                    throw std::invalid_argument("tokens holds an invalid token identifier");
                text += m->tok.token_bytes(static_cast<int>(id));
            }
            out["text"] = text;
            return out;
        }
        if (op == "count" || op == "render")
        {
            render_options opt;
            current_dates(opt);
            // As a request to answer renders it: a model that always reasons opens its reasoning.
            opt.reasoning = req["reasoning"].as_bool(m->format->supports_reasoning()) || m->format->always_reasons();
            if (req["tools"].is_array()) opt.tools = req["tools"];
            if (m->vision) strip_marks(opt.tools);
            std::vector<image_part> parts;
            std::vector<chat_message> messages = parse_messages(req["messages"], m->vision ? &parts : nullptr);
            if (!parts.empty() && m->vision->kind() == vision_encoder::family::llava_next) images_first(messages);
            if (!parts.empty() && m->vision->kind() == vision_encoder::family::pixtral) mistral_images(messages);
            std::vector<prompt_piece> pieces;
            m->format->render(messages, opt, pieces);
            // The images count by their size, read from their headers, without being decoded.
            std::vector<request_image> images;
            if (!parts.empty()) prepare_images(*m, parts, false, images);
            const std::vector<int> ids = prompt_tokens(*m, pieces, images);
            out["tokens"] = static_cast<long>(ids.size());
            out["context"] = m->context;
            if (op == "render")
            {
                std::string text;
                for (const auto& p : pieces) text += p.text;
                out["prompt"] = text;
            }
            return out;
        }
        throw std::invalid_argument("unknown query '" + op + "'");
    }

}
