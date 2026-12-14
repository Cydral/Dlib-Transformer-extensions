// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_ENGINE_ENGINE_H_
#define ALBIREO_ENGINE_ENGINE_H_

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../common/json.h"

namespace albireo
{
    class thread_pool;
    class tensor_device;
    struct loaded_model;
    struct request_state;
    struct embedding_job;

    // Receives the events of a request: a kind of engine_api.h and its data.
    typedef std::function<void(int kind, const std::string& data)> event_sink;

    // Receives the messages of the engine: a severity of engine_api.h and a text.
    typedef std::function<void(int level, const std::string& message)> log_sink;

    // A request refused for a while, the engine holding what it may hold: ALBIREO_E_BUSY.
    struct engine_busy : std::runtime_error
    {
        explicit engine_busy(const std::string& what) : std::runtime_error(what) {}
    };

    class engine
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                An inference engine: the models it loaded, the requests submitted against
                them and the thread that computes them.

                One scheduler thread drives every model.  At each step it takes, for one
                model, the next token of every request being generated and a slice of the
                prompts being read, up to a number of tokens per pass, and computes them in
                a single forward pass: the weights are read once for all the requests, so
                that serving several conversations costs little more than serving one.  The
                prompts take the slices in turn, and while answers are being written, in
                any model, a pass reads 64 tokens of prompts at most, so that a long prompt
                delays the tokens of the answers by the time of a short pass.

                The keys and values of a finished request stay in memory with its tokens.
                A new request that starts with the same tokens, as the next turn of a
                conversation does, or as two requests sharing a system prompt do, takes
                them over or copies them instead of computing them again.  The cached
                sequences are dropped, least recently used first, when memory runs short.

                The next turn renders the answer of a chat request otherwise than the
                tokens the model generated: the formats of the reasoning models drop the
                reasoning of the earlier turns, and the text of the answer is tokenized
                again.  Once an answer ends, its history is therefore rendered as the next
                request will render it and read in the background, while the user reads
                the answer, so that the next request computes its question only.  The
                setting "warm_history" (true by default) turns this off.

                An embedding model answers requests whose "input" lists texts: each text
                is read as a prompt of its own, the texts of every request sharing the
                passes, and the normalized hidden state of its last token becomes its
                vector.  While a language model answers, the passes of the embedding
                models stay short, so that indexing documents never stalls a conversation.

            THREAD SAFETY
                Every member function may be called from any thread.  Event sinks run on
                the scheduler thread and must return quickly.
        !*/
    public:
        engine(const json& config, log_sink sink);
        ~engine();

        engine(const engine&) = delete;
        engine& operator=(const engine&) = delete;

        // Describes this build and the devices it would use (see engine_api.h).
        static json describe();

        void load_model(const std::string& id, const std::string& path, const json& options);
        void unload_model(const std::string& id);

        json query(const json& request);

        // Validates and queues a request; throws std::invalid_argument for a bad one.
        uint64_t submit(const json& request, event_sink sink);
        void cancel(uint64_t id);

    private:
        void run();
        // One pass of m; answering tells whether a model writes answers, which caps the prompt tokens of the pass.
        bool step(const std::shared_ptr<loaded_model>& m, long budget, bool answering);
        // Runs a slice of the encoding of the image a prompt of m waits for.
        void advance_encoding(loaded_model& m);
        uint64_t submit_embeddings(const std::shared_ptr<loaded_model>& m, const json& request, event_sink sink);
        void complete_part(loaded_model& m, request_state& r, const float* hidden);
        void end_job(embedding_job& job, const std::string& code, const std::string& message);
        // Ends an embedding request its client cancelled: DONE with the reason "cancelled".
        void cancel_job(embedding_job& job);
        void admit(loaded_model& m);
        bool assign_sequence(loaded_model& m, request_state& r);
        bool reserve(loaded_model& m, int seq, long length);
        bool preempt(loaded_model& m, const request_state* keep = nullptr);
        void requeue_preempted(loaded_model& m);
        void drop_cancelled(loaded_model& m);
        void abandon(loaded_model& m, const std::string& code, const std::string& message);
        void trim_after_failure(loaded_model& m);
        void trim_idle(const std::vector<std::shared_ptr<loaded_model>>& models);
        /*
            Handles a token of an answer.  length, when given, stands for the length of its
            sequence, the positions before the token: the keys and values of a draft beyond them
            stay until the end of its verification.
        */
        void handle_token(loaded_model& m, request_state& r, int token, long length = -1);
        // Handles the tokens of the verification of the draft of r, returns their number (step()).
        long verify_draft(loaded_model& m, request_state& r);
        void emit_text(loaded_model& m, request_state& r, const std::string& text);
        void finish(loaded_model& m, request_state& r, const std::string& reason, bool keep_cache = true);
        // Queues the reading of the history of the answer of r, whose sequence holds the tokens cached.
        void warm_history(loaded_model& m, const request_state& r, const std::vector<int>& cached);
        // Ends the warm-ups whose history a waiting request of a client starts with.
        void yield_warm_ups(loaded_model& m);
        // Ends the warm-ups being read whose history the request of a client, being admitted, starts with.
        void end_warm_ups(loaded_model& m, const request_state& client);
        void fail(request_state& r, const std::string& code, const std::string& message);
        void log(int level, const std::string& message);
        json model_info(const loaded_model& m) const;
        json stats();

        // Read only: the const accessors of json never insert the keys they look for.
        const json settings_;
        log_sink log_;
        std::unique_ptr<thread_pool> pool_;
#ifdef ALBIREO_TENSOR_BACKEND
        // The device of the engines built on the tensors of dlib, shared by the models.
        std::unique_ptr<tensor_device> device_;
#endif
        int threads_ = 1;
        // Whether the histories of the answers are read ahead of the next questions.
        bool warm_history_ = true;

        // Serializes the loading of models.
        std::mutex loading_;
        std::mutex mutex_;
        std::condition_variable wake_;
        std::condition_variable unloaded_;
        std::map<std::string, std::shared_ptr<loaded_model>> models_;
        /*
            The unloads of each model the scheduler completed, the model destroyed and its files
            closed: unload_model() returns once this count grows.
        */
        std::map<std::string, uint64_t> left_;
        // The models the scheduler took out of models_ and destroys, until left_ counts them.
        std::set<std::string> leaving_;
        std::map<uint64_t, std::shared_ptr<request_state>> requests_;
        std::map<uint64_t, std::shared_ptr<embedding_job>> jobs_;
        uint64_t next_id_ = 1;
        bool stop_ = false;
        std::thread worker_;

        // Throughput over the recent past, for the statistics.
        std::deque<std::pair<double, long>> generated_window_;
        std::deque<std::pair<double, long>> prompt_window_;
        std::mutex stats_mutex_;
        uint64_t total_generated_ = 0;
        uint64_t total_prompt_ = 0;
        uint64_t total_requests_ = 0;
    };

}

#endif // ALBIREO_ENGINE_ENGINE_H_
