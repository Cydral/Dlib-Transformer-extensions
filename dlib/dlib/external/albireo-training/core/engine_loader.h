// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_ENGINE_LOADER_H_
#define ALBIREO_TRAINING_CORE_ENGINE_LOADER_H_

#include <string>
#include <vector>

#include "engine_api.h"

namespace albireo
{
namespace training
{
    const std::vector<std::string>& engine_variants();
    /*!
        ensures
            - returns the variants of the engines of the worker (engine_api.h), from the most capable to the one
              every x64 processor runs: "cpu-avx2", for AVX2, FMA and F16C with POPCNT, BMI1, BMI2, LZCNT and
              MOVBE, then "cpu", for SSE2.
    !*/

    bool processor_runs(const std::string& variant);
    /*!
        ensures
            - Returns whether variant is one of engine_variants() and the processor runs its instructions, as its
              system saves their registers (dlib::get_cpu_features(), which the environment variable
              DLIB_DISABLE_CPU_FEATURES narrows: "avx2" there leaves "cpu" alone). "cpu-avx2" asks for AVX2, FMA
              and F16C, and for POPCNT, BMI1, BMI2, LZCNT and MOVBE as well, which Visual Studio or clang-cl may
              emit with /arch:AVX2.
    !*/

    std::string engine_file_name(const std::string& variant);
    /*!
        ensures
            - returns the name of the file of the engine variant beside the programs:
              "albireo-training-engine-cpu-avx2.dll" under Windows, "libalbireo-training-engine-cpu-avx2.so"
              elsewhere.
    !*/

    std::string engine_build();
    /*!
        ensures
            - returns the version and the build of the programs and of the engines of this build tree,
              "0.2.0+20261205120000-0123abcd", which albireo_training_engine_build() of their engines returns.
    !*/

    class engine_library
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The engine of the worker, loaded at its start. load() takes the engine of a variant from the
                folder of the programs, by its full path, and Windows the libraries it imports from that folder
                and from System32 alone; the engine is taken only when the processor runs its instructions,
                which load() asks before any code of the engine runs, and when it is of the build and of the
                variant asked, which load() reads under Windows in the resources of the library before it runs
                any of its code, then asks the engine itself. The library stays loaded until the process ends,
                whatever becomes of the object: the threads of dlib that an engine starts are joined by the
                unloading of its library, which Windows runs under a lock that the ending threads need.
        !*/
    public:
        engine_library() {}
        engine_library(const engine_library&) = delete;
        engine_library& operator=(const engine_library&) = delete;

        /*!
            ensures
                - Loads the engine variant of folder and returns true; otherwise returns false with code and
                  error: "variant" (not one of engine_variants()), "processor" (the processor does not run its
                  instructions), "missing" (no file), "build" (an engine of another build), "load" (the system
                  could not map or load the library, which may pass) or "interface" (not an engine of this
                  interface, or of another variant).
        !*/
        bool load(const std::string& folder, const std::string& variant, std::string& code, std::string& error);

        bool loaded() const { return module_ != nullptr; }
        const std::string& variant() const { return variant_; }

        /*
            The functions of engine_api.h, with their contracts there: set by a load() that succeeds, null
            otherwise. handle_request is albireo_training_engine_handle(), engine_variant
            albireo_training_engine_variant().
        */
        int (ALBIREO_TRAINING_ENGINE_CALL* api_version)(void) = nullptr;
        const char* (ALBIREO_TRAINING_ENGINE_CALL* engine_variant)(void) = nullptr;
        const char* (ALBIREO_TRAINING_ENGINE_CALL* build)(void) = nullptr;
        albireo_training_engine* (ALBIREO_TRAINING_ENGINE_CALL* create)(void) = nullptr;
        void (ALBIREO_TRAINING_ENGINE_CALL* destroy)(albireo_training_engine*) = nullptr;
        unsigned long long (ALBIREO_TRAINING_ENGINE_CALL* steps)(const albireo_training_engine*) = nullptr;
        long long (ALBIREO_TRAINING_ENGINE_CALL* announced)(const char*, size_t) = nullptr;
        int (ALBIREO_TRAINING_ENGINE_CALL* busy)(const char*, size_t, albireo_training_sink, void*) = nullptr;
        int (ALBIREO_TRAINING_ENGINE_CALL* handle_request)(albireo_training_engine*, const char*, size_t,
            const char* const*, const size_t*, size_t, albireo_training_may_compute, void*, albireo_training_sink,
            void*) = nullptr;

    private:
        void* module_ = nullptr;
        std::string variant_;
    };
}
}

#endif // ALBIREO_TRAINING_CORE_ENGINE_LOADER_H_
