// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_COMPUTE_H_
#define ALBIREO_TRAINING_CORE_COMPUTE_H_

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <dlib/uintn.h>

#include "channel.h"
#include "adapters.h"
#include "model.h"

/*
    The training of a session split between the service, which holds the keys and talks with the
    relay, and the worker, which computes without network: the student engine of the service
    trains a remote_trainable, whose calls become requests on the pipe of the worker, and the
    worker answers them with a compute_session.

    A request is a frame of canonical JSON with a type and an identifier, followed by the data
    frames it announces ("frames"); its answer is a frame "done" or "failed" with the same
    identifier, followed by the data frames it announces. A data frame holds at most
    data_frame_bytes bytes of a text, of a tokenizer or of a vector of floats in the order of
    memory, both ends running on the same computer.

        tokenizer   "kind": "bytes", each byte of the text a token, for the architectures of 256
                    tokens, or "bpe" with the frames of a dlib::bpe_tokenizer that the master of
                    the session serialized; a new tokenizer forgets the documents kept; "max_tokens",
                    when given, bounds the tokens the worker keeps (0.15.0);
        text        the frames of a document of the corpus, pseudonymized already: the worker
                    tokenizes it and keeps its tokens in its token_corpus (token_corpus.h), and the
                    answer gives the tokens kept, with "full": true when the text would pass the
                    bound and is not kept; a dialogue (dialogue.h) takes, with a tokenizer "bpe",
                    the special tokens of the template of the Cygnus models around its turns, and
                    keeps its bytes otherwise; after the load, a text grows the corpus that the
                    model reads, for its next steps (0.15.0), and is refused for a model that
                    copied its windows (the adapters of a container);
        load        the architecture and the training options: the worker builds the trainable on
                    the documents kept, which an architecture of the component reads as it builds
                    its batches and the adapters of a container copy, the corpus forgotten then;
                    the answer gives the shapes of the blocks of the layout and the tokens of a
                    step;
        set         the parameters ("count" floats);
        get         the parameters, in the frames of the answer;
        train       "steps" steps, the squares of the gradients added at the steps whose index is
                    a multiple of "curvature_every" when "squares" is true; the answer gives the
                    loss of the last step and, with "squares", the squares in its frames;
        evaluate    the held-out loss;
        unload      forgets the trainable, the documents and the tokenizer.
    A loss that is not finite is left out of its answer. A step, a load or an evaluation starts
    only while the service lets the worker compute ("run", "pause"), and {"type":"cancel","id":n}
    makes the worker answer the request n "failed" before its next step.
*/

namespace albireo
{
namespace training
{
    // A failure of the worker: transient() when it ended, its pipe broke or the request was cancelled,
    // so that the engine reads its message again once a worker computes anew.
    class worker_failure : public unavailable
    {
    public:
        explicit worker_failure(const std::string& what) : unavailable(what) {}
    };

    // The data frames that hold n bytes, and the bytes cut into them.
    size_t frames_for(size_t n);
    std::vector<std::string> split_data(const char* data, size_t n);

    class worker_client
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The service end of the requests of a session. request() writes a request through
                the sender given, which writes all its frames on the pipe of the worker in one
                go, under the lock the writers of that pipe share, and waits for the answer that
                the reader of the pipe hands over with deliver(). One request is in progress at
                a time; the object is safe to share between the thread that asks and the one
                that reads.
        !*/
    public:
        using sender = std::function<bool(const std::vector<std::string>& frames)>;
        /*
            try_send, when given, writes as send does but returns false at once when another writer holds the pipe
            (0.10.0): cancel() then never waits for the frames of a request being written, its cancellation leaving
            once they are.
        */
        explicit worker_client(sender send, sender try_send = sender());

        // Hands over an answer and its data frames; false when no request waits for it.
        bool deliver(const json& answer, std::vector<std::string> data);

        // Fails the request in progress and every later one until reset(): the worker ended or
        // the session stops. The request in progress gets a cancellation through the sender, so
        // that a worker still running stops it: the caller holds no lock that the sender takes.
        void abandon(const std::string& why);
        void reset();

        // Sends {"type":"cancel"} for the request in progress, if any; with try_send, without waiting for the pipe.
        void cancel();
        /*
            Fails the request in progress at once, its cancellation sent as cancel() does, without failing the
            later ones (0.10.0): a session that stops leaves a worker whose computation does not end; its answer, if
            it ever comes, names a request no one waits for and goes.
        */
        void release(const std::string& why);

        /*!
            ensures
                - Sends head, given its type and its other members, with an identifier and the
                  number of data frames, then data; waits for the answer and returns it, its data
                  frames moved into answer_data when it is given.
                - The answer may carry max_answer_bytes of data at most: answer_frames() tells the
                  reader of the pipe how many frames it may take for the request sent last, so
                  that a worker that announces more is taken for broken.
                - Throws worker_failure on an answer "failed", when the frames cannot be written
                  and once abandoned.
        !*/
        json request(json head, const std::vector<std::string>& data = std::vector<std::string>(),
            std::vector<std::string>* answer_data = nullptr, long long max_answer_bytes = 0);
        // The data frames of frame_bytes each that an answer to the request sent last may carry.
        long long answer_frames(size_t frame_bytes);

    private:
        sender send_, try_send_;
        // The request whose cancellation waits for the end of the writing of its frames (cancel()).
        long long pending_cancel_ = 0;
        std::mutex m_;
        std::condition_variable cv_;
        long long next_id_ = 1;
        long long waiting_ = 0;
        bool answered_ = false;
        json answer_;
        std::vector<std::string> answer_data_;
        std::string abandoned_;                // why, until reset()
        std::string last_abandon_;
        unsigned long abandons_ = 0;           // abandon() calls so far
        long long answer_bytes_ = 0;           // what the answer to the request sent last may carry
    };

    /*
        The tokenizer of the session ("bytes", "bpe" with its serialization, or "model" with the path of the
        container of a session of adapters), then each document of the corpus; send_text() returns the tokens
        the worker keeps. examples: the dialogues of one exchange are examples whose questions the loss leaves
        out (D30), as they always are for a container, and any other dialogue is left out.
    */
    void send_tokenizer(worker_client& client, const std::string& kind, const std::string& serialized,
        bool examples = false, long long max_tokens = 0);
    /*
        full, when given, receives whether the worker kept no more of the text, the tokens it holds reaching the bound
        that the tokenizer gave it (0.15.0): the text is then not kept, and the tokens returned are those held. chunks,
        when given, receives the chunks of the teachers the worker holds (0.17.0), aligned from the scores of the
        answers of the dialogues on the tokens of the session.
    */
    long long send_text(worker_client& client, const std::string& text, bool* full = nullptr,
        long long* chunks = nullptr);

    class remote_trainable : public trainable
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A trainable that the worker computes: the constructor has it built on the
                documents sent so far. The object remembers a digest of 128 bits of the parameters
                the worker holds once it sent or read them, which spares a second copy of the
                model, and does not send the same ones again. Every call throws worker_failure
                when the worker fails or the client is abandoned.
        !*/
    public:
        remote_trainable(worker_client& client, const std::string& architecture_id, const training_options& options);
        // The adapters of the container the session took up, which send_tokenizer() named ("model").
        remote_trainable(worker_client& client, const adapter_settings& adapters, const training_options& options);

        dlib::parameter_layout layout() override { return layout_; }
        void get_parameters(std::vector<float>& out) override;
        void set_parameters(const std::vector<float>& in) override;
        double train_step(std::vector<float>* squares) override;
        double train_steps(long long count, long long curvature_every, std::vector<float>* squares) override;
        double evaluation_loss() override;
        double tokens_per_step() override { return tokens_per_step_; }
        // Kept here and sent with every training, so that a worker started again trains the same blocks.
        void select_blocks(const std::vector<bool>& trained) override;

    private:
        remote_trainable(worker_client& client, const std::string& architecture_id,
            const adapter_settings* adapters, const training_options& options);
        std::vector<float> read_vector(const json& answer, std::vector<std::string>& data) const;

        worker_client& client_;
        dlib::parameter_layout layout_;
        std::vector<bool> trained_;     // the blocks the trainings train; empty for all of them
        double tokens_per_step_ = 0;
        std::pair<dlib::uint64, dlib::uint64> held_;   // the digest of the parameters the worker holds
        dlib::uint64 seed_ = 0;                        // of that digest, drawn by the object
        bool known_ = false;
    };

    // A data frame of a request as the worker holds it while an engine computes the request: size bytes at data.
    struct frame_view
    {
        const char* data = nullptr;
        size_t size = 0;
    };

    class compute_session
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The worker end of the requests of a session, which an engine of the worker holds
                (engine_api.h). handle() computes one request and returns the frames of its
                answer; may_compute() is called before each load, step and evaluation, waits
                while the service holds the worker paused, and returns false when the request
                is to be abandoned.
        !*/
    public:
        compute_session();
        ~compute_session();

        // The data frames a request announces; throws schema_error for a request out of the
        // protocol, after which the worker ends.
        static size_t announced_frames(const json& request);

        // Throws schema_error for a request out of the protocol.
        std::vector<std::string> handle(const json& request, const std::vector<frame_view>& data,
            const std::function<bool()>& may_compute);

        /*!
            ensures
                - Returns the answer "failed" to a request received while another one is computed,
                  which its client may send again once the worker is free: a request abandoned by
                  its client goes on until its next pause.
                - Throws schema_error for a request without a valid identifier.
        !*/
        static std::vector<std::string> busy(const json& request);

        // The steps trained so far, readable from another thread.
        unsigned long long steps() const { return steps_; }

    private:
        struct state;
        std::unique_ptr<state> s_;
        std::atomic<unsigned long long> steps_;
    };
}
}

#endif // ALBIREO_TRAINING_CORE_COMPUTE_H_
