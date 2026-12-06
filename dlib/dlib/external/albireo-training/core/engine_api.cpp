// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.

// The functions of engine_api.h, compiled into each engine with the instructions of its processors.

#include "engine_api.h"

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

    ALBIREO_TRAINING_ENGINE_API const char* ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_build(void)
    {
        return ALBIREO_TRAINING_VERSION "+" ALBIREO_TRAINING_BUILD_STAMP;
    }

    ALBIREO_TRAINING_ENGINE_API albireo_training_engine* ALBIREO_TRAINING_ENGINE_CALL
        albireo_training_engine_create(void)
    {
        try
        {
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
        catch (...)
        {
            return ALBIREO_TRAINING_ENGINE_INVALID;
        }
    }
}
