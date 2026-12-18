// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_ENGINE_API_H_
#define ALBIREO_TRAINING_CORE_ENGINE_API_H_

/*
    The interface of the engines of the worker: albireo-training-engine-cpu.dll, built for every x64 processor
    with SSE2, and albireo-training-engine-cpu-avx2.dll, built for the processors with AVX2, FMA and F16C, with
    POPCNT, BMI1, BMI2, LZCNT and MOVBE, whose matrix products are those of dlib/cuda/avx2_dlib.h (DLIB_AVX2_GEMM);
    and, in folders of their own with the runtimes of their devices, engines/cuda/albireo-training-engine-cuda.dll,
    whose dlib computes on a graphics processor of NVIDIA (DLIB_USE_CUDA), and
    engines/openvino/albireo-training-engine-openvino.dll, whose dlib sends its operations to the NPU or the
    graphics processor of Intel through OpenVINO when the device computes them faster (DLIB_USE_NPU), both
    compiled for the processors of cpu-avx2; libalbireo-training-engine-<variant>.so outside Windows. An engine
    computes the requests of a session (compute_session of compute.h) and holds dlib, compiled with the
    instructions of its processors. The worker keeps the pipe, the commands, the pace and the confinement, and
    loads one engine at its start (engine_loader.h): the same C functions in every engine, so that the worker
    depends neither on the compiler nor on the options of an engine.

    A request reaches an engine as its frame of canonical JSON and its data frames, which the worker holds while
    the engine computes; the answer leaves it frame by frame through a sink of the worker, in their order. No
    exception crosses the interface: each function catches what the computation throws and returns a code.
*/

#include <stddef.h>

#if defined(_WIN32)
#if defined(ALBIREO_TRAINING_ENGINE_BUILD)
#define ALBIREO_TRAINING_ENGINE_API __declspec(dllexport)
#else
#define ALBIREO_TRAINING_ENGINE_API
#endif
#define ALBIREO_TRAINING_ENGINE_CALL __cdecl
#else
#define ALBIREO_TRAINING_ENGINE_API __attribute__((visibility("default")))
#define ALBIREO_TRAINING_ENGINE_CALL
#endif

#define ALBIREO_TRAINING_ENGINE_API_VERSION 3

// What albireo_training_engine_handle() and albireo_training_engine_busy() return.
#define ALBIREO_TRAINING_ENGINE_DONE 0      // the answer went to the sink
#define ALBIREO_TRAINING_ENGINE_INVALID 1   // a request out of the protocol or a failure of the engine: the worker ends
#define ALBIREO_TRAINING_ENGINE_UNSENT 2    // the sink refused a frame: the pipe of the worker broke
#define ALBIREO_TRAINING_ENGINE_DEVICE_FAILED 3   // the device failed in the request, left unanswered: the worker ends

// What albireo_training_engine_open_device() returns.
#define ALBIREO_TRAINING_ENGINE_DEVICE_READY 0     // the engine computes on its device
#define ALBIREO_TRAINING_ENGINE_DEVICE_NONE 1      // no device of the engine that this process may use
#define ALBIREO_TRAINING_ENGINE_DEVICE_MEMORY 2    // the device has too little free memory for a session
#define ALBIREO_TRAINING_ENGINE_DEVICE_RUNTIME 3   // the runtime of the device did not start (driver, libraries)

#ifdef __cplusplus
extern "C" {
#endif

typedef struct albireo_training_engine albireo_training_engine;

// Called before each load, step and evaluation of a request: 1 to go on, 0 to abandon the request.
typedef int (ALBIREO_TRAINING_ENGINE_CALL* albireo_training_may_compute)(void* context);
// Receives a frame of an answer, size bytes at bytes: 1 when it took it, 0 otherwise.
typedef int (ALBIREO_TRAINING_ENGINE_CALL* albireo_training_sink)(void* context, const char* bytes, size_t size);

ALBIREO_TRAINING_ENGINE_API int ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_api_version(void);
/*!
    ensures
        - returns ALBIREO_TRAINING_ENGINE_API_VERSION, the interface the engine gives.
!*/

ALBIREO_TRAINING_ENGINE_API const char* ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_variant(void);
/*!
    ensures
        - returns the variant of the engine, "cpu", "cpu-avx2", "cuda" or "openvino", a text that lives as long as
          the library.
!*/

ALBIREO_TRAINING_ENGINE_API int ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_open_device(void);
/*!
    ensures
        - Opens the device the engine computes on, which the worker asks before albireo_training_engine_create(), and
          returns ALBIREO_TRAINING_ENGINE_DEVICE_READY when the engine computes: the processor for "cpu" and "cpu-avx2";
          for "cuda", the graphics processor of NVIDIA with the most free memory among those that the kernels of the
          engine cover, when it has 1 GiB free at least and runs a softmax of cuDNN, a transform of dlib and a product
          of cuBLAS, the cards the choice opened and left giving their memory back: DEVICE_MEMORY with less memory free,
          or when the card runs out of it in that check, DEVICE_NONE without such a processor or when the card runs none
          of the kernels of the build, DEVICE_RUNTIME when the runtime of CUDA does not start, under a driver older than
          it for instance, or a library of cuDNN or cuBLAS fails otherwise; for "openvino", the NPU or the graphics
          processor of Intel that OpenVINO finds (DLIB_NPU_DEVICE, "NPU,GPU" by default), DEVICE_NONE without one. The
          engine "openvino" keeps no cache of its compiled graphs, the worker writing no file, unless DLIB_NPU_CACHE_DIR
          names one.
        - A later call returns the same code without opening the device again.
!*/

ALBIREO_TRAINING_ENGINE_API long long ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_device_memory(void);
/*!
    ensures
        - returns the bytes of the card that the extended memory of dlib (dlib/cuda/extended_memory.h, V2RAM) manages
          for the engine "cuda" once albireo_training_engine_open_device() opened its card, 0 for the other engines,
          before the device opens and when the subsystem did not start (version 3 of the interface, 0.15.0). The
          engine "cuda" starts it as its card opens, before any block of the card: the tensors of a session take
          the card up to 85 % of its free memory, the others waiting in pinned memory of the computer, an eighth of
          the memory of the computer at most, so that a model larger than the card trains on it. It keeps no store
          on disk, the worker writing no file, and a worker that loaded the engine "cuda" ends at once once its
          frames are written (host/worker.cpp), whatever its device answered, the thread of the subsystem never left
          to the end of the process.
!*/

ALBIREO_TRAINING_ENGINE_API const char* ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_build(void);
/*!
    ensures
        - returns the version and the build of the engine, "0.2.0+20261205120000-0123abcd", a text that lives as
          long as the library: the worker takes only the engine of its own build, which the installer placed beside
          it.
!*/

ALBIREO_TRAINING_ENGINE_API albireo_training_engine* ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_create(
    void);
/*!
    ensures
        - returns a session without tokenizer, model nor documents, which albireo_training_engine_destroy()
          releases, or null when the memory lacks.
!*/

ALBIREO_TRAINING_ENGINE_API void ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_destroy(
    albireo_training_engine* engine);
/*!
    requires
        - engine is null or a session of albireo_training_engine_create() that no call uses any more.
    ensures
        - releases the session and its memory.
!*/

ALBIREO_TRAINING_ENGINE_API unsigned long long ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_steps(
    const albireo_training_engine* engine);
/*!
    requires
        - engine is null or a session of albireo_training_engine_create().
    ensures
        - returns the steps the session trained so far, 0 for null; may be called from any thread while the
          session computes.
!*/

ALBIREO_TRAINING_ENGINE_API long long ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_announced(
    const char* request, size_t size);
/*!
    requires
        - request points to size bytes, or is null.
    ensures
        - returns the data frames that the request announces (compute_session::announced_frames()), which the
          worker reads before any other command, or -1 for a request out of the protocol, after which the worker
          ends.
!*/

ALBIREO_TRAINING_ENGINE_API int ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_busy(const char* request,
    size_t size, albireo_training_sink sink, void* sink_context);
/*!
    requires
        - request points to size bytes, or is null.
    ensures
        - Gives sink, with sink_context, the answer "failed" with "busy" to a request received while another one
          computes, which its client may send again once the session is free (compute_session::busy()).
        - returns ALBIREO_TRAINING_ENGINE_DONE once sink took the answer, ALBIREO_TRAINING_ENGINE_UNSENT when sink
          refused it, ALBIREO_TRAINING_ENGINE_INVALID for a request without a valid identifier or a null sink.
!*/

ALBIREO_TRAINING_ENGINE_API int ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_handle(
    albireo_training_engine* engine, const char* request, size_t size, const char* const* frames,
    const size_t* sizes, size_t count, albireo_training_may_compute may_compute, void* may_context,
    albireo_training_sink sink, void* sink_context);
/*!
    requires
        - engine is a session of albireo_training_engine_create() that no other call of this function uses.
        - request points to size bytes; frames[i] points to sizes[i] bytes for i < count, the data frames the
          request announced, which stay unchanged until the function returns.
    ensures
        - Computes the request (compute_session::handle()): may_compute, with may_context, is called on the calling
          thread before each load, step and evaluation, may wait, and returns 0 to abandon the request.
        - Gives sink, with sink_context, the frames of the answer in their order, once all of them are computed.
        - returns ALBIREO_TRAINING_ENGINE_DONE once sink took every frame, ALBIREO_TRAINING_ENGINE_UNSENT when sink
          refused one, the frames after it left unsent, ALBIREO_TRAINING_ENGINE_DEVICE_FAILED when the device of the
          engine failed (a dlib::cuda_error: its memory taken meanwhile, a reset of its driver), and
          ALBIREO_TRAINING_ENGINE_INVALID for a request out of the protocol, another failure of the engine or
          arguments out of these requirements, sink then given nothing.
!*/

#ifdef __cplusplus
}
#endif

#endif // ALBIREO_TRAINING_CORE_ENGINE_API_H_
