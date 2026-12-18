// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "engine_loader.h"

#include <algorithm>
#include <dlib/simd/cpu_features.h>

#include "../../albireo/common/platform.h"
#include "../common/version.h"
#include "training_build_stamp.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace albireo
{
namespace training
{
    namespace
    {
#if defined(_WIN32)
        /*
            The build and the variant that a library of an engine holds in its resources, "<stamp> <variant>", read
            without running any of its code: the library mapped as a file of data and of images, which Windows neither
            relocates nor initializes. False when the file cannot be mapped, a sharing that may pass; out empty when it
            holds no such resource.
        */
        bool resource_build(const std::wstring& path, std::string& out)
        {
            out.clear();
            const HMODULE m = LoadLibraryExW(path.c_str(), nullptr,
                LOAD_LIBRARY_AS_DATAFILE_EXCLUSIVE | LOAD_LIBRARY_AS_IMAGE_RESOURCE);
            if (!m)
                return false;
            const HRSRC r = FindResourceW(m, L"ALBIREO_TRAINING_BUILD", MAKEINTRESOURCEW(10));
            const HGLOBAL g = r ? LoadResource(m, r) : nullptr;
            const char* data = g ? static_cast<const char*>(LockResource(g)) : nullptr;
            const DWORD size = r ? SizeofResource(m, r) : 0;
            if (data && size > 0 && size < 256)
                out.assign(data, size);
            FreeLibrary(m);
            while (!out.empty() && out.back() == '\0')
                out.pop_back();
            return true;
        }
#endif

        void* symbol(void* module, const char* name)
        {
#if defined(_WIN32)
            return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(module), name));
#else
            return dlsym(module, name);
#endif
        }

        template <typename F>
        bool resolve(void* module, const char* name, F& f)
        {
            f = reinterpret_cast<F>(symbol(module, name));
            return f != nullptr;
        }
    }

    const std::vector<std::string>& engine_variants()
    {
        static const std::vector<std::string> variants = {"cuda", "openvino", "cpu-avx2", "cpu"};
        return variants;
    }

    const std::vector<std::string>& automatic_variants()
    {
        static const std::vector<std::string> variants = {"cuda", "cpu-avx2", "cpu"};
        return variants;
    }

    const std::vector<std::string>& processor_variants()
    {
        static const std::vector<std::string> variants = {"cpu-avx2", "cpu"};
        return variants;
    }

    bool device_variant(const std::string& variant)
    {
        return variant == "cuda" || variant == "openvino";
    }

    bool processor_runs(const std::string& variant)
    {
        if (variant == "cpu")
            return true;
        if (variant == "cpu-avx2" || device_variant(variant))
        {
            // POPCNT, BMI1, BMI2, LZCNT and MOVBE go with AVX2: Visual Studio or clang-cl may emit them with
            // /arch:AVX2.
            const dlib::cpu_features& f = dlib::get_cpu_features();
            return f.avx2 && f.fma && f.f16c && f.popcnt && f.bmi1 && f.bmi2 && f.lzcnt && f.movbe;
        }
        return false;
    }

    std::string engine_file_name(const std::string& variant)
    {
#if defined(_WIN32)
        return "albireo-training-engine-" + variant + ".dll";
#else
        return "libalbireo-training-engine-" + variant + ".so";
#endif
    }

    std::string engine_path(const std::string& folder, const std::string& variant)
    {
        if (!device_variant(variant))
            return join_path(folder, engine_file_name(variant));
        return join_path(join_path(join_path(folder, "engines"), variant), engine_file_name(variant));
    }

    std::string engine_build()
    {
        return ALBIREO_TRAINING_VERSION "+" ALBIREO_TRAINING_BUILD_STAMP;
    }

    bool engine_library::load(const std::string& folder, const std::string& variant, std::string& code,
        std::string& error)
    {
        code.clear();
        error.clear();
        if (module_)
        {
            code = "load";
            error = "an engine is already loaded";
            return false;
        }
        const std::vector<std::string>& known = engine_variants();
        if (std::find(known.begin(), known.end(), variant) == known.end())
        {
            code = "variant";
            error = "no engine of the variant " + variant;
            return false;
        }
        // The processor first: no code of an engine runs on a processor without its instructions.
        if (!processor_runs(variant))
        {
            code = "processor";
            error = "the processor does not run the instructions of the engine " + variant;
            return false;
        }
        const std::string path = engine_path(folder, variant);
        if (!file_exists(path))
        {
            code = "missing";
            error = "no engine " + variant + " in the folder of the worker";
            return false;
        }
#if defined(_WIN32)
        const std::wstring wide = widen(path);
        // The build and the variant next, in the resources: a library of another build or variant never runs here.
        std::string stamp;
        if (!resource_build(wide, stamp))
        {
            code = "load";
            error = "Windows could not map the engine " + variant + " (error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        const std::string own = ALBIREO_TRAINING_BUILD_STAMP;
        if (stamp.compare(0, own.size() + 1, own + " ") != 0)
        {
            code = "build";
            error = "the engine " + variant + " belongs to another build (" + (stamp.empty() ? "none" : stamp) +
                ", the worker " + own + ")";
            return false;
        }
        if (stamp.substr(own.size() + 1) != variant)
        {
            code = "interface";
            error = "the library " + engine_file_name(variant) + " is the engine of another variant";
            return false;
        }
        if (device_variant(variant))
        {
            /*
                The runtime of a device loads more libraries by their name, the parts of cuDNN and the plugins of
                OpenVINO with what they import: the folder of the engine joins System32 for the whole process, and
                the parts of cuDNN of that folder are loaded by their full paths first, so that their names lead to
                these copies.
            */
            const std::wstring dir = widen(join_path(join_path(folder, "engines"), variant));
            if (!AddDllDirectory(dir.c_str()) ||
                    !SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_USER_DIRS))
            {
                code = "load";
                error = "Windows refused the folder of the engine " + variant + " (error " +
                    std::to_string(GetLastError()) + ")";
                return false;
            }
            if (variant == "cuda")
            {
                WIN32_FIND_DATAW f;
                const HANDLE h = FindFirstFileW((dir + L"\\cudnn_*64_*.dll").c_str(), &f);
                for (BOOL more = h != INVALID_HANDLE_VALUE; more; more = FindNextFileW(h, &f))
                    if (!(f.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
                        LoadLibraryExW((dir + L"\\" + f.cFileName).c_str(), nullptr,
                            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
                if (h != INVALID_HANDLE_VALUE)
                    FindClose(h);
            }
        }
        void* m = LoadLibraryExW(wide.c_str(), nullptr,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!m)
        {
            code = "load";
            error = "Windows refused the engine " + variant + " (error " + std::to_string(GetLastError()) + ")";
            return false;
        }
#else
        void* m = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!m)
        {
            const char* why = dlerror();
            code = "load";
            error = "the system refused the engine " + variant + ": " + (why ? why : "no reason given");
            return false;
        }
#endif
        const bool complete = resolve(m, "albireo_training_engine_api_version", api_version) &&
            resolve(m, "albireo_training_engine_variant", engine_variant) &&
            resolve(m, "albireo_training_engine_open_device", open_device) &&
            resolve(m, "albireo_training_engine_device_memory", device_memory) &&
            resolve(m, "albireo_training_engine_build", build) &&
            resolve(m, "albireo_training_engine_create", create) &&
            resolve(m, "albireo_training_engine_destroy", destroy) &&
            resolve(m, "albireo_training_engine_steps", steps) &&
            resolve(m, "albireo_training_engine_announced", announced) &&
            resolve(m, "albireo_training_engine_busy", busy) &&
            resolve(m, "albireo_training_engine_handle", handle_request);
        // The library stays loaded whatever the outcome (engine_loader.h): the functions are forgotten.
        const auto refuse = [this, &code, &error](const std::string& c, const std::string& why) {
            api_version = nullptr;
            engine_variant = nullptr;
            open_device = nullptr;
            device_memory = nullptr;
            build = nullptr;
            create = nullptr;
            destroy = nullptr;
            steps = nullptr;
            announced = nullptr;
            busy = nullptr;
            handle_request = nullptr;
            code = c;
            error = why;
            return false;
        };
        if (!complete || api_version() != ALBIREO_TRAINING_ENGINE_API_VERSION)
            return refuse("interface", "the library " + engine_file_name(variant) + " is no engine of this interface");
        const char* theirs = engine_variant();
        if (!theirs || variant != theirs)
            return refuse("interface", "the library " + engine_file_name(variant) +
                " is the engine of another variant");
        const char* their_build = build();
        if (!their_build || engine_build() != their_build)
            return refuse("build", "the engine " + variant + " belongs to another build (" +
                (their_build ? std::string(their_build) : std::string("none")) + ", the worker " + engine_build() +
                ")");
        module_ = m;
        variant_ = variant;
        return true;
    }
}
}
