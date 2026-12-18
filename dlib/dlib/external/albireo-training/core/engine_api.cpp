// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

// The functions of engine_api.h, compiled into each engine with the instructions of its processors.

#include "engine_api.h"

#include <cstdlib>
#include <exception>
#include <new>
#include <string>
#include <vector>

#include "channel.h"
#include "compute.h"
#include "schema.h"
#include "../common/version.h"
#include "training_build_stamp.h"

#if !defined(ALBIREO_TRAINING_ENGINE_VARIANT)
#error "an engine is built with ALBIREO_TRAINING_ENGINE_VARIANT, the name of its variant"
#endif

#include <dlib/cuda/cuda_errors.h>

#if defined(DLIB_USE_CUDA)
#include <cmath>
#include <cuda_runtime.h>
#include <dlib/cuda/extended_memory.h>
#include <dlib/cuda/tensor_tools.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif
#if !defined(ALBIREO_TRAINING_CUDA_MIN_CC)
#error "the engine cuda is built with ALBIREO_TRAINING_CUDA_MIN_CC, the oldest compute capability of its kernels"
#endif
#endif
#if defined(DLIB_USE_NPU)
#include <dlib/cuda/npu_dlib.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#endif

using namespace albireo;
using namespace albireo::training;

struct albireo_training_engine
{
    compute_session session;
};

namespace
{
    // A request as the worker reads its commands: canonical JSON within the bounds of a command.
    json read_request(const char* request, size_t size)
    {
        if (!request || size > control_frame_bytes)
            throw schema_error("a command longer than its bound");
        return parse_canonical(std::string(request, size), control_frame_bytes, 4, 256);
    }

    int give(const std::vector<std::string>& frames, albireo_training_sink sink, void* context)
    {
        for (const std::string& f : frames)
            if (sink(context, f.data(), f.size()) != 1)
                return ALBIREO_TRAINING_ENGINE_UNSENT;
        return ALBIREO_TRAINING_ENGINE_DONE;
    }

#if defined(DLIB_USE_CUDA)
    // The graphics processor open_device() chose, which each thread that computes takes as its own.
    int cuda_device = 0;

    void use_device()
    {
        cudaSetDevice(cuda_device);
    }

    // The memory of the computer, 0 when the system does not tell it.
    unsigned long long physical_memory()
    {
#if defined(_WIN32)
        MEMORYSTATUSEX m = {};
        m.dwLength = sizeof(m);
        return GlobalMemoryStatusEx(&m) ? m.ullTotalPhys : 0;
#else
        const long pages = sysconf(_SC_PHYS_PAGES), size = sysconf(_SC_PAGE_SIZE);
        return pages > 0 && size > 0 ? static_cast<unsigned long long>(pages) * static_cast<unsigned long long>(size) :
            0;
#endif
    }

    /*
        Memory that another program took since the count of the free memory may pass: the runtime of CUDA tells it
        "out of memory", cuBLAS and cuDNN "could not be allocated" (dlib/cuda/cublas_dlibapi.cpp, cudnn_dlibapi.cpp).
    */
    bool memory_lacked(const dlib::cuda_error& e)
    {
        const std::string what = e.what();
        return what.find("out of memory") != std::string::npos ||
            what.find("could not be allocated") != std::string::npos;
    }

    int open_cuda()
    {
        // The free memory a session needs at least: its model, its gradients and its moments, with room to work.
        const size_t floor = size_t(1) << 30;
        int count = 0;
        const cudaError_t e = cudaGetDeviceCount(&count);
        if (e == cudaErrorNoDevice || (e == cudaSuccess && count == 0))
            return ALBIREO_TRAINING_ENGINE_DEVICE_NONE;
        if (e != cudaSuccess)
            return ALBIREO_TRAINING_ENGINE_DEVICE_RUNTIME;
        int best = -1;
        size_t best_free = 0;
        std::vector<int> opened;
        for (int d = 0; d < count; ++d)
        {
            cudaDeviceProp p;
            if (cudaGetDeviceProperties(&p, d) != cudaSuccess || p.major * 10 + p.minor < ALBIREO_TRAINING_CUDA_MIN_CC)
                continue;
            if (cudaSetDevice(d) != cudaSuccess)
                continue;
            opened.push_back(d);
            size_t free_bytes = 0, total = 0;
            if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess)
                continue;
            if (best < 0 || free_bytes > best_free)
            {
                best = d;
                best_free = free_bytes;
            }
        }
        // The cards that the choice opened and leaves give back the memory of their contexts.
        for (const int d : opened)
            if (d != best && cudaSetDevice(d) == cudaSuccess)
                cudaDeviceReset();
        if (best < 0)
            return ALBIREO_TRAINING_ENGINE_DEVICE_NONE;
        if (best_free < floor)
            return ALBIREO_TRAINING_ENGINE_DEVICE_MEMORY;
        cuda_device = best;
        if (cudaSetDevice(best) != cudaSuccess)
            return ALBIREO_TRAINING_ENGINE_DEVICE_RUNTIME;
        // A thread that waits for the card sleeps instead of spinning on a core, which the cap of the job counts.
        cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
        /*
            The extended memory of the card (V2RAM, 0.15.0), started before the first block of the card, which it
            refuses after: the tensors of a session take the card up to 85 % of its free memory, the others waiting
            in pinned memory of the computer, an eighth of the memory of the computer at most, so that a model
            larger than the card trains on it and the job of the worker, half the memory of the computer, keeps room
            for its corpus, a sixteenth at most, and for the rest. No store on disk, the worker writing no file. The
            window of pointers held live covers the threads of the worker that compute on the card. A subsystem that
            does not start leaves the card as dlib uses it.
        */
        try
        {
            dlib::extended_memory_options x;
            x.vram_budget_fraction = 0.85;
            x.hot_window = 128;
            x.max_pinned_bytes = static_cast<std::size_t>(physical_memory() / 8);
            dlib::enable_extended_memory(x);
        }
        catch (...)
        {
        }
        /*
            A softmax of cuDNN, a transform of dlib and a product of cuBLAS on the card: its compute capability may
            pass the oldest architecture of the build without any of its kernels covering it (6.0, 8.0 or 9.0), and a
            library of the runtime may fail to start. A kernel that the card cannot run is a device the engine cannot
            use, a library that fails a runtime that does not start.
        */
        try
        {
            dlib::resizable_tensor ones(2, 8), soft, product(2, 2);
            ones = 1;
            soft.copy_size(ones);
            dlib::tt::softmax(soft, ones);
            dlib::tt::affine_transform(soft, soft, 2, 1);
            dlib::tt::gemm(0, product, 1, ones, false, ones, true);
            if (std::abs(soft.host()[0] - 1.25f) > 1e-3f || std::abs(product.host()[0] - 8.0f) > 1e-3f)
                return ALBIREO_TRAINING_ENGINE_DEVICE_NONE;
        }
        catch (const dlib::cudnn_error& e)
        {
            return memory_lacked(e) ? ALBIREO_TRAINING_ENGINE_DEVICE_MEMORY : ALBIREO_TRAINING_ENGINE_DEVICE_RUNTIME;
        }
        catch (const dlib::cublas_error& e)
        {
            return memory_lacked(e) ? ALBIREO_TRAINING_ENGINE_DEVICE_MEMORY : ALBIREO_TRAINING_ENGINE_DEVICE_RUNTIME;
        }
        catch (const dlib::cuda_error& e)
        {
            return memory_lacked(e) ? ALBIREO_TRAINING_ENGINE_DEVICE_MEMORY : ALBIREO_TRAINING_ENGINE_DEVICE_NONE;
        }
        catch (...)
        {
            return ALBIREO_TRAINING_ENGINE_DEVICE_NONE;
        }
        return ALBIREO_TRAINING_ENGINE_DEVICE_READY;
    }
#else
    void use_device()
    {
    }
#endif

#if defined(DLIB_USE_NPU)
    int open_openvino()
    {
        // The worker writes no file: without a folder named for it, OpenVINO keeps no cache of its graphs.
#if defined(_WIN32)
        if (GetEnvironmentVariableW(L"DLIB_NPU_CACHE_DIR", nullptr, 0) == 0 && GetLastError() ==
                ERROR_ENVVAR_NOT_FOUND)
            SetEnvironmentVariableW(L"DLIB_NPU_CACHE_DIR", L"");
#else
        setenv("DLIB_NPU_CACHE_DIR", "", 0);
#endif
        return dlib::npu::is_available() ? ALBIREO_TRAINING_ENGINE_DEVICE_READY : ALBIREO_TRAINING_ENGINE_DEVICE_NONE;
    }
#endif

    int open_device_once()
    {
        try
        {
#if defined(DLIB_USE_CUDA)
            return open_cuda();
#elif defined(DLIB_USE_NPU)
            return open_openvino();
#else
            return ALBIREO_TRAINING_ENGINE_DEVICE_READY;
#endif
        }
        catch (...)
        {
            return ALBIREO_TRAINING_ENGINE_DEVICE_RUNTIME;
        }
    }
}

extern "C"
{
    ALBIREO_TRAINING_ENGINE_API int ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_api_version(void)
    {
        return ALBIREO_TRAINING_ENGINE_API_VERSION;
    }

    ALBIREO_TRAINING_ENGINE_API const char* ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_variant(void)
    {
        return ALBIREO_TRAINING_ENGINE_VARIANT;
    }

    ALBIREO_TRAINING_ENGINE_API long long ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_device_memory(void)
    {
#if defined(DLIB_USE_CUDA)
        try
        {
            // The card the engine chose, whatever thread asks.
            use_device();
            const dlib::extended_memory_stats st = dlib::get_extended_memory_stats();
            return st.enabled ? static_cast<long long>(st.vram_budget) : 0;
        }
        catch (...)
        {
            return 0;
        }
#else
        return 0;
#endif
    }

    ALBIREO_TRAINING_ENGINE_API const char* ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_build(void)
    {
        return ALBIREO_TRAINING_VERSION "+" ALBIREO_TRAINING_BUILD_STAMP;
    }

    ALBIREO_TRAINING_ENGINE_API int ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_open_device(void)
    {
        // A static of a function starts once, whichever thread comes first.
        static const int code = open_device_once();
        return code;
    }

    ALBIREO_TRAINING_ENGINE_API albireo_training_engine* ALBIREO_TRAINING_ENGINE_CALL
        albireo_training_engine_create(void)
    {
        try
        {
            use_device();
            return new albireo_training_engine();
        }
        catch (...)
        {
            return nullptr;
        }
    }

    ALBIREO_TRAINING_ENGINE_API void ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_destroy(
        albireo_training_engine* engine)
    {
        try
        {
            delete engine;
        }
        catch (...)
        {
        }
    }

    ALBIREO_TRAINING_ENGINE_API unsigned long long ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_steps(
        const albireo_training_engine* engine)
    {
        return engine ? engine->session.steps() : 0;
    }

    ALBIREO_TRAINING_ENGINE_API long long ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_announced(
        const char* request, size_t size)
    {
        try
        {
            return static_cast<long long>(compute_session::announced_frames(read_request(request, size)));
        }
        catch (...)
        {
            return -1;
        }
    }

    ALBIREO_TRAINING_ENGINE_API int ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_busy(const char* request,
        size_t size, albireo_training_sink sink, void* sink_context)
    {
        try
        {
            if (!sink)
                return ALBIREO_TRAINING_ENGINE_INVALID;
            return give(compute_session::busy(read_request(request, size)), sink, sink_context);
        }
        catch (...)
        {
            return ALBIREO_TRAINING_ENGINE_INVALID;
        }
    }

    ALBIREO_TRAINING_ENGINE_API int ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_handle(
        albireo_training_engine* engine, const char* request, size_t size, const char* const* frames,
        const size_t* sizes, size_t count, albireo_training_may_compute may_compute, void* may_context,
        albireo_training_sink sink, void* sink_context)
    {
        try
        {
            if (!engine || !may_compute || !sink || (count != 0 && (!frames || !sizes)))
                return ALBIREO_TRAINING_ENGINE_INVALID;
            // The thread of the worker that computes takes the device of the engine.
            use_device();
            std::vector<frame_view> data(count);
            for (size_t k = 0; k < count; ++k)
            {
                data[k].data = frames[k];
                data[k].size = sizes[k];
            }
            const std::vector<std::string> answer = engine->session.handle(read_request(request, size), data,
                [may_compute, may_context]() { return may_compute(may_context) == 1; });
            return give(answer, sink, sink_context);
        }
        catch (const dlib::cuda_error&)
        {
            return ALBIREO_TRAINING_ENGINE_DEVICE_FAILED;
        }
        catch (...)
        {
            return ALBIREO_TRAINING_ENGINE_INVALID;
        }
    }
}
