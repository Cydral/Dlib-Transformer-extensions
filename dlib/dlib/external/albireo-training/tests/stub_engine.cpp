// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

/*
    An engine of the tests (tests/test_compute.cpp), of this build and of the variant ALBIREO_TRAINING_ENGINE_VARIANT
    names: its device opens, and every request it computes fails as a device that failed
    (ALBIREO_TRAINING_ENGINE_DEVICE_FAILED), so that the test sees what the worker does then.
*/

#include "../core/engine_api.h"
#include "../common/version.h"
#include "training_build_stamp.h"

struct albireo_training_engine
{
    unsigned long long steps = 0;
};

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

    ALBIREO_TRAINING_ENGINE_API int ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_open_device(void)
    {
        return ALBIREO_TRAINING_ENGINE_DEVICE_READY;
    }

    // No extended memory of a card in the engine of the tests (0.15.0).
    ALBIREO_TRAINING_ENGINE_API long long ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_device_memory(void)
    {
        return 0;
    }

    ALBIREO_TRAINING_ENGINE_API const char* ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_build(void)
    {
        return ALBIREO_TRAINING_VERSION "+" ALBIREO_TRAINING_BUILD_STAMP;
    }

    ALBIREO_TRAINING_ENGINE_API albireo_training_engine* ALBIREO_TRAINING_ENGINE_CALL
        albireo_training_engine_create(void)
    {
        return new albireo_training_engine();
    }

    ALBIREO_TRAINING_ENGINE_API void ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_destroy(
        albireo_training_engine* engine)
    {
        delete engine;
    }

    ALBIREO_TRAINING_ENGINE_API unsigned long long ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_steps(
        const albireo_training_engine* engine)
    {
        return engine ? engine->steps : 0;
    }

    // The requests of the test announce no data frame.
    ALBIREO_TRAINING_ENGINE_API long long ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_announced(
        const char* request, size_t size)
    {
        return request && size > 0 ? 0 : -1;
    }

    ALBIREO_TRAINING_ENGINE_API int ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_busy(const char* request,
        size_t size, albireo_training_sink sink, void* sink_context)
    {
        return ALBIREO_TRAINING_ENGINE_INVALID;
    }

    ALBIREO_TRAINING_ENGINE_API int ALBIREO_TRAINING_ENGINE_CALL albireo_training_engine_handle(
        albireo_training_engine* engine, const char* request, size_t size, const char* const* frames,
        const size_t* sizes, size_t count, albireo_training_may_compute may_compute, void* may_context,
        albireo_training_sink sink, void* sink_context)
    {
        return ALBIREO_TRAINING_ENGINE_DEVICE_FAILED;
    }
}
