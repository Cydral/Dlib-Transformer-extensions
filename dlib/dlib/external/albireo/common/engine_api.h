// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_ENGINE_API_H_
#define ALBIREO_ENGINE_API_H_

/*
    C interface between the Albireo host and its inference engines.

    An engine is a shared library built from the sources of engine/ for one class of
    machine: plain x86-64, x86-64 with AVX2 and FMA, Intel NPU and GPU through OpenVINO,
    or NVIDIA GPU through CUDA.  Every variant exports the functions below with the same
    signatures, so the host loads whichever suits the machine and talks to it through this
    single entry point; replacing an engine never requires rebuilding the host.

    Conventions
      - Only C types cross the boundary.  Structured data travels as UTF-8 JSON, either
        in a buffer owned by the caller (functions taking json, capacity and needed), or
        as a pointer and a size valid only during a callback.
      - A function writing JSON into a caller buffer returns ALBIREO_E_BUFFER_TOO_SMALL
        when the document does not fit, and sets *needed to the size required, null
        terminator included, so that the caller can retry with a larger buffer.
      - Error messages are written NUL-terminated into the caller's error buffer, truncated
        when it is too small.
      - Every function is thread-safe.  Event callbacks run on threads of the engine, must
        return quickly and may call albireo_engine_cancel(), and no other function, on the
        engine that invoked them.

    Lifetime
      albireo_engine_create() starts the engine with the configuration of the host;
      models are then loaded and unloaded by identifier; requests are submitted against a
      loaded model and report their progress through events until a single
      ALBIREO_EVENT_DONE or ALBIREO_EVENT_ERROR, after which the callback is never invoked
      again for that request.  albireo_engine_destroy() cancels the requests still running,
      waits for their final event and releases everything.
*/

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(ALBIREO_ENGINE_BUILD)
#    define ALBIREO_ENGINE_EXPORT __declspec(dllexport)
#  else
#    define ALBIREO_ENGINE_EXPORT
#  endif
#  define ALBIREO_ENGINE_CALL __cdecl
#else
#  define ALBIREO_ENGINE_EXPORT __attribute__((visibility("default")))
#  define ALBIREO_ENGINE_CALL
#endif

#define ALBIREO_ENGINE_ABI_VERSION 1u

#ifdef __cplusplus
extern "C" {
#endif

typedef struct albireo_engine albireo_engine;

/* Return codes. */
enum
{
    ALBIREO_OK = 0,
    ALBIREO_E_INVALID_ARGUMENT = 1,
    ALBIREO_E_NOT_FOUND = 2,
    ALBIREO_E_BUSY = 3,
    ALBIREO_E_OUT_OF_MEMORY = 4,
    ALBIREO_E_UNSUPPORTED = 5,
    ALBIREO_E_INTERNAL = 6,
    ALBIREO_E_BUFFER_TOO_SMALL = 7,
    ALBIREO_E_CONTEXT_OVERFLOW = 8
};

/* Kinds of the events delivered to a request callback. */
enum
{
    ALBIREO_EVENT_CONTENT = 1,    /* UTF-8 text appended to the answer */
    ALBIREO_EVENT_REASONING = 2,  /* UTF-8 text appended to the reasoning trace */
    ALBIREO_EVENT_TOOL_CALL = 3,  /* JSON {"index","id","name","arguments"} of a complete call */
    ALBIREO_EVENT_PROGRESS = 4,   /* JSON {"prompt_done","prompt_total","cached"} while reading */
    ALBIREO_EVENT_DONE = 5,       /* JSON {"finish_reason","usage","timings"}, final event; see submit */
    ALBIREO_EVENT_ERROR = 6       /* JSON {"code","message"}, final event */
};

/* Severities passed to the log callback. */
enum
{
    ALBIREO_LOG_DEBUG = 0,
    ALBIREO_LOG_INFO = 1,
    ALBIREO_LOG_WARNING = 2,
    ALBIREO_LOG_ERROR = 3
};

typedef void (ALBIREO_ENGINE_CALL *albireo_event_callback)(void* user, int kind, const char* data, size_t size);
typedef void (ALBIREO_ENGINE_CALL *albireo_log_callback)(void* user, int level, const char* message);

/* ABI version the library implements, ALBIREO_ENGINE_ABI_VERSION when it matches the
   host.  The host checks it before calling anything else. */
ALBIREO_ENGINE_EXPORT uint32_t ALBIREO_ENGINE_CALL albireo_engine_abi_version(void);

/* JSON description of the engine and of the devices it found on this machine:
   {"variant","version","backend","build","kernels","devices":[...],"usable":true|false,
   "reason","reason_code","reason_args","missing"}.  An engine that cannot run here gives the
   reason in English, and a code with its values for the windows, which explain it in the
   language of the user: isa_avx2, isa_avx_vnni (the processor lacks the instructions of
   the kernels), no_nvidia_driver, old_nvidia_driver {driver, runtime},
   no_nvidia_card, old_nvidia_card {card, cc}, no_intel_device, intel_device_unusable
   {detail} (the message of each plugin of OpenVINO).  An engine that runs gives in missing
   why the other devices it looks for were left out, as their runtime reports it.
   Safe to call before albireo_engine_create(); the host runs it in a child process to
   rank the engines without risking its own process. */
ALBIREO_ENGINE_EXPORT int ALBIREO_ENGINE_CALL albireo_engine_describe(char* json, size_t capacity, size_t* needed);

/* Starts an engine.  config_json holds the settings of the host (threads, context length,
   number of sequences, memory budgets, devices); missing members take their defaults.
   "warm_history" (true by default) reads the history of each answer of a chat request in the
   background once the answer ends, as the next request of the conversation renders it, so that
   this request computes its new message only; the "stats" query counts these tokens per model
   in "warmed_total", and the reads in progress in "warming".
   "integer_prompt" (true by default) computes the products of the prompts on 8-bit integers for
   the weights in Q4_0, Q4_K, Q5_K, Q6_K and Q8_0 (qk_integer_prompt()), false on floats; it is a
   setting of the library in the process, which the engine created last gives.
   "draft_tokens" (4 by default, 0 to 6), also an option of albireo_engine_load_model(): the tokens
   of the drafts of the answers a step verifies at most, the tokens that followed the last ones
   in the context, which the answer keeps when the model would have drawn them itself; the
   "stats" query counts per model the tokens of the drafts in "drafted_total" and those kept in
   "draft_kept_total".
   Returns NULL on failure, with the reason in error. */
ALBIREO_ENGINE_EXPORT albireo_engine* ALBIREO_ENGINE_CALL albireo_engine_create(const char* config_json,
    albireo_log_callback log, void* log_user, char* error, size_t error_capacity);

ALBIREO_ENGINE_EXPORT void ALBIREO_ENGINE_CALL albireo_engine_destroy(albireo_engine* engine);

/* Loads the GGUF model at path (UTF-8) under the identifier model_id.  options_json may
   override the context length and other settings for this model.  The context never exceeds
   the positions the memory of the keys and values holds ("kv_mb", or the automatic budget);
   the "models" query gives the context in force.  "projector" names the GGUF file of the
   image encoder of a model that reads images (an mmproj file of Qwen3-VL, of LLaVA-NeXT or of
   Pixtral, the encoder of Ministral 3 and Devstral Small 2); a model file that holds its
   vision tensors needs none.  The "models" query then gives
   "inputs" ["text","image"], "image_tokens" {"min","low","auto","high"} (the tokens an image
   takes at most with each detail), "images_per_request" and "projector_bytes". */
ALBIREO_ENGINE_EXPORT int ALBIREO_ENGINE_CALL albireo_engine_load_model(albireo_engine* engine,
    const char* model_id, const char* path, const char* options_json, char* error, size_t error_capacity);

ALBIREO_ENGINE_EXPORT int ALBIREO_ENGINE_CALL albireo_engine_unload_model(albireo_engine* engine, const char* model_id);

/* Synchronous queries, request_json naming the operation in "op":
     {"op":"stats"}                                   activity, throughput and memory; per model,
                                                      "preempted_total" counts the prompts being read
                                                      that gave their memory to the answers being
                                                      written or to a prompt admitted before them,
                                                      read again later
     {"op":"models"}                                  loaded models and their properties
     {"op":"tokenize","model":id,"text":s}            token identifiers of a text
     {"op":"count","model":id,"messages":[...],...}   tokens of a rendered conversation */
ALBIREO_ENGINE_EXPORT int ALBIREO_ENGINE_CALL albireo_engine_query(albireo_engine* engine,
    const char* request_json, char* json, size_t capacity, size_t* needed);

/* Submits a request and returns at once with its identifier.  Events reach callback,
   invoked with user, until the final one.

   A language model takes the members of an OpenAI chat completion request:
     "model", "messages" (or "prompt", a text read as it is), "tools", "tool_choice",
     "reasoning" (true or false) or "reasoning_effort" or
     "chat_template_kwargs":{"enable_thinking","reasoning_effort"}, "reasoning_budget",
     "max_tokens" or "max_completion_tokens", "temperature", "top_p", "top_k", "min_p",
     "presence_penalty", "frequency_penalty", "repeat_penalty", "repeat_last_n", "seed", "stop",
     "logit_bias".
   "top_k" is limited to 1024, and the keys of "logit_bias" must be token identifiers of the
   vocabulary.  The sampling settings a request leaves out take the values the authors of the
   family of the model advise.  The engine ends a reasoning after "reasoning_budget" tokens
   (-1 or null without limit) with a sentence that asks for the answer; without that member,
   the reasoning takes half of "max_tokens" at most (half of the room the context leaves to
   the answer without it), 32768 tokens at most, the effort "high" setting no limit and the
   effort "low" giving it 512 tokens, 256 with "priority":"background".  A model
   whose template opens the reasoning of every answer ("reasoning_always" in the "models"
   query) reasons whatever the request asks, with that short reasoning when the request asks
   for none; its answer then receives the "max_tokens" of the request once the reasoning
   ends, and the stop sequences apply to that answer alone.  When nine tenths of the last 384
   tokens of a reasoning repeat passages of 16 tokens it wrote twice before, the engine ends
   the reasoning in the same way; an answer that repeats itself so ends with the finish reason
   "length" and "repetition":true in the JSON of DONE.  A model loaded with its projector
   reads the parts "image_url" of the messages,
   {"url": a data URL of a PNG or JPEG file, "detail": "low", "auto" or "high"}, 16 at most;
   another model refuses them.  Its events are CONTENT, REASONING, TOOL_CALL and PROGRESS, then
   DONE, or ERROR with the code "out_of_memory" when the answers being written fill the memory
   of the keys and values or when the memory lacks for the encoding of one of its images (the
   other requests go on).

   A language model scores a text instead of answering it with "score": true: the log
   probability of each token of the answer that ends "messages", a message of the assistant after
   the others, which are rendered as for a request that asks for that answer, without a
   reasoning, the answer following what the model writes before an answer; or of each token of
   "prompt", a text read as it is, behind the opening token of the model when it has one.  The
   text is tokenized as plain text, as the model writes it, and its tokens must write it back.
   The only event is DONE, whose JSON holds "bytes", the bytes each token of the text writes,
   and "logprobs", the natural log of the probability of each token after the ones before it,
   null for the first token of a text without an opening token and for a value that is not
   finite; or ERROR.  A request cancelled before its end gives the finish reason "cancelled",
   its "logprobs" null for the tokens not yet read.  A scored request holds 262,144 tokens at
   most, its messages included.  The scores of a model in floats do not depend on the requests
   read beside it; those of a model whose weights are quantized, or of Qwen4, may vary with the
   passes that read the text, as its answers do: mostly in their last digits, more where a
   choice of experts or of positions that nearly tie changes.

   An embedding model takes "model", "input" (a text, a list of texts, a list of token
   identifiers or a list of such lists, 2048 inputs at most) and "dimensions" (0 or absent
   for the width of the model; otherwise the leading dimensions, normalized again).  Its
   only event is DONE, whose JSON holds "data":[{"index","embedding"}] with each vector as
   the base64 form of its little-endian float32 values at unit length, "dimensions",
   "usage" and "timings"; or ERROR when any input fails.  A request cancelled with
   albireo_engine_cancel() ends, as any other, with DONE and the finish reason "cancelled".

   Returns ALBIREO_E_BUSY for a request the engine refuses for a while: its images would
   carry the decoded pixels the queued requests of the model hold beyond 1 GiB.  The same
   request succeeds once these requests are encoded. */
ALBIREO_ENGINE_EXPORT int ALBIREO_ENGINE_CALL albireo_engine_submit(albireo_engine* engine,
    const char* request_json, albireo_event_callback callback, void* user, uint64_t* request_id,
    char* error, size_t error_capacity);

/* Asks a request to stop.  Its final event, ALBIREO_EVENT_DONE with the finish reason
   "cancelled", follows shortly.  Unknown or finished identifiers are ignored. */
ALBIREO_ENGINE_EXPORT int ALBIREO_ENGINE_CALL albireo_engine_cancel(albireo_engine* engine, uint64_t request_id);

#ifdef __cplusplus
}
#endif

#endif /* ALBIREO_ENGINE_API_H_ */
