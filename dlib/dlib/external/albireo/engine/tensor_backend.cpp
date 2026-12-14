// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "tensor_backend.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <direct.h>
#else
#include <sys/stat.h>
#endif

#include <dlib/cuda/extended_memory.h>
#include <dlib/cuda/gguf_blocks.h>
#include <dlib/cuda/kv_pages.h>
#include <dlib/cuda/tensor_tools.h>
#ifdef DLIB_USE_CUDA
#include <cuda_runtime_api.h>
#endif

/*
    The oldest cards the CUDA engine runs on, as ten times the major version of the compute
    capability plus its minor version, set by the build from the architectures of the kernels
    and the version of cuDNN; 0 accepts every card.
*/
#ifndef ALBIREO_CUDA_MIN_CC
#define ALBIREO_CUDA_MIN_CC 0
#endif

#include "../common/engine_api.h"
#include "../common/system_info.h"
#include "kv_cache.h"
#include "thread_pool.h"

namespace albireo
{
    namespace
    {
        typedef std::chrono::steady_clock clock_type;

        double seconds_since(clock_type::time_point t)
        {
            return std::chrono::duration<double>(clock_type::now() - t).count();
        }

        std::string megabytes(size_t bytes)
        {
            return std::to_string(bytes >> 20) + " MB";
        }

#if defined(DLIB_USE_CUDA) || defined(DLIB_USE_NPU)
#if defined(_WIN32)
        std::wstring widen(const std::string& s)
        {
            if (s.empty()) return std::wstring();
            const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
            std::wstring w(static_cast<size_t>(n), L'\0');
            MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), &w[0], n);
            return w;
        }
#endif

        /*
            Sets a variable of the environment.  On Windows, dlib reads the variables of its devices
            from the environment block of the process, which every module shares, and the runtime of C
            of this library keeps a copy of its own: both take the value.
        */
        void set_environment(const char* name, const std::string& value)
        {
#if defined(_WIN32)
            const std::wstring wname = widen(name);
            const std::wstring wvalue = widen(value);
            _wputenv_s(wname.c_str(), wvalue.c_str());
            SetEnvironmentVariableW(wname.c_str(), wvalue.c_str());
#else
            setenv(name, value.c_str(), 1);
#endif
        }

        // Sets a variable of the environment, unless it is already set: the variables
        // of the user take precedence over the configuration.
        void default_environment(const char* name, const std::string& value)
        {
#if defined(_WIN32)
            if (GetEnvironmentVariableW(widen(name).c_str(), nullptr, 0) > 0) return;
            set_environment(name, value);
#else
            setenv(name, value.c_str(), 0);
#endif
        }

        std::string join(const std::string& dir, const std::string& name)
        {
            if (dir.empty()) return name;
            const char last = dir.back();
            if (last == '/' || last == '\\') return dir + name;
#if defined(_WIN32)
            return dir + "\\" + name;
#else
            return dir + "/" + name;
#endif
        }

        // Creates a folder and its parents; true when it exists afterwards.
        bool make_folder(const std::string& path)
        {
            if (path.empty()) return false;
            for (size_t i = 1; i <= path.size(); ++i)
            {
                if (i < path.size() && path[i] != '/' && path[i] != '\\') continue;
                const std::string part = path.substr(0, i);
                if (part.size() == 2 && part[1] == ':') continue;
#if defined(_WIN32)
                if (_wmkdir(widen(part).c_str()) != 0 && errno != EEXIST) return false;
#else
                if (mkdir(part.c_str(), 0755) != 0 && errno != EEXIST) return false;
#endif
            }
            return true;
        }

#ifdef DLIB_USE_CUDA
        // Throws the error of a call to the runtime of CUDA, after what the call did.
        void cuda_check(cudaError_t e, const char* what)
        {
            if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
        }

        int capability_of(const cudaDeviceProp& p)
        {
            return 10 * p.major + p.minor;
        }

        std::string card_text(const cudaDeviceProp& p)
        {
            return std::string(p.name) + " (compute capability " + std::to_string(p.major) + "."
                + std::to_string(p.minor) + ")";
        }

        std::string too_old(const std::string& card)
        {
            return card + " predates the cards this engine was built for, of compute capability "
                + std::to_string(ALBIREO_CUDA_MIN_CC / 10) + "." + std::to_string(ALBIREO_CUDA_MIN_CC % 10)
                + " and later";
        }

        // The cards this engine runs on; the first older one is described in older.
        std::vector<int> usable_cards(std::string& older)
        {
            std::vector<int> cards;
            int count = 0;
            if (cudaGetDeviceCount(&count) != cudaSuccess) count = 0;
            for (int i = 0; i < count; ++i)
            {
                cudaDeviceProp p;
                if (cudaGetDeviceProperties(&p, i) != cudaSuccess) continue;
                if (capability_of(p) >= ALBIREO_CUDA_MIN_CC) cards.push_back(i);
                else if (older.empty()) older = card_text(p);
            }
            return cards;
        }

        /*
            Host memory that the driver of CUDA keeps in place: the copies between the device and
            this memory run asynchronously, in the order of their stream, at the full rate of the
            bus.
        */
        class pinned_floats
        {
        public:
            pinned_floats() {}
            ~pinned_floats()
            {
                if (!p_) return;
                // A copy of the default stream may still read or write the buffer.
                cudaStreamSynchronize(0);
                cudaFreeHost(p_);
            }
            pinned_floats(const pinned_floats&) = delete;
            pinned_floats& operator=(const pinned_floats&) = delete;

            // Room for n floats, by half of the size held more at least.
            float* reserve(size_t n)
            {
                if (n <= size_) return p_;
                // The copies of the default stream that use the buffer end before it is freed.
                cuda_check(cudaStreamSynchronize(0), "synchronization with the device");
                if (p_) cudaFreeHost(p_);
                p_ = nullptr;
                const size_t grown = std::max(n, size_ + size_ / 2);
                size_ = 0;
                void* p = nullptr;
                cuda_check(cudaMallocHost(&p, sizeof(float) * grown), "allocation of pinned host memory");
                p_ = static_cast<float*>(p);
                size_ = grown;
                return p_;
            }

        private:
            float* p_ = nullptr;
            size_t size_ = 0;
        };
#endif
#endif

        // Number of tokens of a product, by classes whose costs differ.
        int token_class(long n)
        {
            if (n <= 1) return 0;
            if (n <= 4) return 1;
            if (n <= 16) return 2;
            if (n <= 64) return 3;
            if (n <= 256) return 4;
            return 5;
        }

        const char* token_class_name(int c)
        {
            static const char* names[] = { "1", "2-4", "5-16", "17-64", "65-256", "257+" };
            return names[std::max(0, std::min(5, c))];
        }

        // Averages the first samples, then follows the recent ones.
        void add_sample(double& average, int& count, double value)
        {
            count = std::min(count + 1, 8);
            average += (value - average) / count;
        }

        // A matrix larger than this never crosses the bus at each product: its copy is kept, or
        // the processor computes it.
        const size_t max_staged_bytes = size_t(512) << 20;

        /*
            The tokens of a product from which a matrix without a copy on the device crosses the
            bus for that product alone: below, the processor computes it from the quantized weights
            faster than the matrix crosses the bus.
        */
        const long staged_min_tokens = 128;

#if defined(DLIB_USE_CUDA)
        // The bytes of a matrix in single precision that cross the bus at a time when its copy is made.
        const size_t upload_block_bytes = size_t(64) << 20;
#endif

        /*
            The tokens of a product from which the device expands a matrix kept in its GGUF format,
            a tile of rows at a time, and multiplies the tiles with cuBLAS: below, it reads the
            blocks in place, the weights of a row decoded once for up to eight tokens.
        */
        const long expanded_product_tokens = 64;

        // The bytes of a tile of a matrix expanded to single precision for a product.
        const size_t expanded_tile_bytes = size_t(64) << 20;

        /*
            The rows of zeros with which a device times the arithmetics of the products of its
            longer passes (tensor_offload::choose_precision()), the products it times in each
            arithmetic after one that settles the kernels, and the bytes the work of the
            attention of such a pass takes at most on the device, its keys and values expanded
            and the scores of a run of its tokens (dlib::tt::paged_attention_rows()).
        */
        const long precision_probe_tokens = 256;
        const int precision_timed_runs = 3;

        /*
            The tokens a dense pass lets go by before it times a way of computing the layers of a
            token (tensor_layer_pass::token_done()), the first of them recording the graphs, and
            the tokens it then times in that way; the share of the time of the other way that a
            way must stay under to be kept; and the seconds between the starts of two tokens
            beyond which they belong to two answers.
        */
        const int launch_settle_tokens = 3;
        const int launch_timed_tokens = 12;
        const double launch_graph_gain = 0.97;
        const double token_interval_limit = 1.0;
        const size_t attention_work_bytes = size_t(384) << 20;

        // The pages of keys and values a first growth of the copies of a layer pass makes at least.
        const long min_kv_pages = 8;

        /*
            The rows of a new copy in a GGUF format that the device multiplies with probe
            activations, against the same products of the processor, before the copy serves: a
            format the device would decode wrongly then keeps its matrices in single precision.
        */
        const long verified_rows = 64;

        // The memory of the card the copies leave to the products, the staged matrices and cuBLAS.
        const size_t card_reserve_bytes = size_t(1) << 30;

        /*
            The nanoseconds, at least, between two readings of the memory of the card that the driver
            reports free while a model computes (tensor_offload::check_card()).
        */
        const long long card_check_ns = 250000000;

        /*
            The nanoseconds between two readings of the card, by any model, beyond which the second one
            follows a pause of the models and ends no period of a rise of the ceiling of the copies: the
            buffers of the pass it precedes are not made yet (tensor_device::impl::raise_card_cap()).
        */
        const long long card_gap_ns = 1000000000;

        /*
            After copies left a card short of memory, the least bytes by which the ceiling of the
            copies rises, and the milliseconds during which the readings of the card must find
            card_reserve_bytes free beside those bytes more before each rise
            (tensor_device::impl::raise_card_cap()): 30 seconds, or the milliseconds, a day at most,
            the variable ALBIREO_TEST_CARD_RAISE_MS of the tests gives.
        */
        const size_t card_cap_step = size_t(256) << 20;

        /*
            The period of the rises of the ceiling doubles at the first release that follows a rise within
            it, up to card_period_growth times card_raise_ms(); after card_forget_periods times card_raise_ms()
            without a release, the copies the card lacked memory with after a rise and that period are
            forgotten (tensor_device::impl::raise_card_cap()).
        */
        const long long card_period_growth = 20;
        const long long card_forget_periods = 60;

        long long card_raise_ms()
        {
            const char* test = std::getenv("ALBIREO_TEST_CARD_RAISE_MS");
            if (test && *test) return std::max(0LL, std::min(std::atoll(test), 86400000LL));
            return 30000;
        }

        // A duration of ms milliseconds, in seconds when it holds whole seconds.
        std::string duration_text(long long ms)
        {
            return ms % 1000 == 0 ? std::to_string(ms / 1000) + " s" : std::to_string(ms) + " ms";
        }

#if defined(DLIB_USE_CUDA) && defined(_WIN32)
        /*
            The bytes of the first copy of an engine from which it measures whether the system charges
            the memory of the card to its commit (tensor_offload::charged_bytes()).
        */
        const size_t commit_probe_bytes = size_t(64) << 20;
#endif

        // Samples of each place before the first choice of a shape.
        const int samples_per_place = 2;

        // Thrown for a matrix whose copy does not fit and which is too large to expand at
        // each product: the processor computes its products.
        struct beyond_budget {};

        /*
            Failures of a shape for lack of device memory after which it stays on the processor,
            and the products of the shape it waits before the first new attempt, a number that
            doubles at each failure in a row.
        */
        const int max_memory_failures = 4;
        const unsigned long long memory_retry_calls = 256;

        /*
            Whether a failure of the device comes from a lack of memory, which the end of
            another program or the copies another model gives back may end: an allocation
            refused by the runtime of CUDA ("out of memory"), by cuBLAS ("could not be
            allocated") or by the extended memory ("cannot place a block").
        */
        bool lack_of_memory(const std::exception& e)
        {
            if (dynamic_cast<const std::bad_alloc*>(&e)) return true;
            const std::string what = e.what();
            for (const char* sign : { "out of memory", "could not be allocated", "cannot place a block" })
                if (what.find(sign) != std::string::npos) return true;
            return false;
        }

#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
        /*
            Whether the reason the OpenVINO runtime gives for using no device says only that
            none of the devices it looked for is present, as in "no device found among NPU,GPU
            (no NPU device; no GPU device)", rather than that a runtime or a device failed.
        */
        bool no_device_present(const std::string& why)
        {
            static const std::string head = "no device found among ";
            if (why.compare(0, head.size(), head) != 0) return false;
            const size_t open = why.find(" (");
            if (open == std::string::npos) return true;
            if (why.back() != ')') return false;
            const std::string list = why.substr(open + 2, why.size() - open - 3);
            for (size_t at = 0; at < list.size();)
            {
                size_t end = list.find("; ", at);
                if (end == std::string::npos) end = list.size();
                if (list.compare(at, 3, "no ") != 0) return false;
                at = end + 2;
            }
            return true;
        }
#endif

        // The name of a weight format of gguf_blocks.h, for the messages.
        std::string format_name(int type)
        {
            namespace gb = dlib::gguf_blocks;
            switch (type)
            {
            case gb::f32: return "F32";
            case gb::f16: return "F16";
            case gb::bf16: return "BF16";
            case gb::q4_0: return "Q4_0";
            case gb::q4_1: return "Q4_1";
            case gb::q5_0: return "Q5_0";
            case gb::q5_1: return "Q5_1";
            case gb::q8_0: return "Q8_0";
            case gb::iq4_nl: return "IQ4_NL";
            case gb::q4_K: return "Q4_K";
            case gb::q5_K: return "Q5_K";
            case gb::q6_K: return "Q6_K";
            default: return "the format " + std::to_string(type);
            }
        }

        long long now_ns()
        {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                clock_type::now().time_since_epoch()).count();
        }

        /*
            The failure the variable ALBIREO_TEST_HYBRID_FAILURE of the tests asks of a hybrid pass:
            "N" makes the N-th layer the passes compute from then on fail as a device does,
            "memory:N" as a device that lacks memory does, and "lost:N" as a device that cannot
            give back the states it holds.  Empty without the variable.
        */
        std::string test_hybrid_failure()
        {
            const char* v = std::getenv("ALBIREO_TEST_HYBRID_FAILURE");
            return v ? std::string(v) : std::string();
        }
    }

    class tensor_offload;
    class tensor_layer_pass;
    class tensor_hybrid_pass;

    struct tensor_device::impl
    {
        impl(const json& c, thread_pool& p, log_function l) : config(c), pool(p), log(std::move(l)) {}

        json config;
        thread_pool& pool;
        log_function log;

        std::string backend;
        std::string name;
        bool v2ram = false;
        long min_tokens = 1;
        size_t budget = 0;
        // 1: every product goes to the device, -1: none does, 0: measured.
        int forced = 0;
        // Whether the runtime times the passes of the layers against the processor.
        bool timed_passes = true;
        /*
            The arithmetic of the products of the longer passes (dlib::gguf_precision), -1 until
            the first of them times those the device computes with: the fastest one, and the
            fastest one of floats for the products whose values may lie beyond the halves.
            forced_precision is the arithmetic the configuration imposes, -1 for none.
        */
        std::atomic<int> precision{-1};
        std::atomic<int> float_precision{-1};
        int forced_precision = -1;

        std::atomic<size_t> resident{0};
        /*
            The offloads of the loaded models.  A model that needs room for a copy takes
            it from the models without requests, the least recently used first.  The
            generation counts the events that may give room, a release of copies or a
            model that has no more requests; a matrix refused for lack of room is offered
            again after one of them.
        */
        std::mutex registry_m;
        std::vector<tensor_offload*> offloads;
        std::atomic<unsigned long long> generation{0};
        std::atomic<unsigned long long> evictions{0};
        std::atomic<unsigned long long> evicted_bytes{0};
        std::atomic<unsigned long long> device_products{0};
        std::atomic<unsigned long long> host_products{0};
        std::atomic<unsigned long long> device_us{0};
        std::atomic<unsigned long long> host_us{0};
        std::atomic<unsigned long long> failures{0};
        std::atomic<unsigned long long> layer_passes{0};
        std::atomic<unsigned long long> layer_pass_tokens{0};
        // The passes the device attended itself, and the bytes of the budget its copies of keys and values hold.
        std::atomic<unsigned long long> attention_passes{0};
        std::atomic<size_t> kv_page_bytes{0};
        std::atomic<bool> disabled{false};
        // The GGUF formats, as bits 1 << type, whose products on the device differed from those of
        // the processor, whose matrices are copied in single precision, and those that agreed.
        std::atomic<unsigned> faulty_formats{0};
        std::atomic<unsigned> verified_formats{0};
        // The formats whose products in whole numbers the device computes as the processor, or wrongly.
        std::atomic<unsigned> verified_integer{0};
        std::atomic<unsigned> faulty_integer{0};
        // The card of the engine (CUDA), -1 for the other backends.
        int cuda_device = -1;
        // The bytes of copies the memory of the card holds; beyond, the extended memory moves them over the bus.
        size_t card_bytes = std::numeric_limits<size_t>::max();
        /*
            Whether the system charges the memory of the card to the commit of the engine, as the
            first copy of commit_probe_bytes at least showed: 1 when it does, 0 when it does not, -1
            before that copy.
        */
        std::atomic<int> commit_charged{-1};
        // The copies given back while the card lacked memory, and their bytes (relieve_card()).
        std::atomic<unsigned long long> card_releases{0};
        std::atomic<unsigned long long> card_released_bytes{0};
        /*
            The smallest copy the card refused for lack of memory since it last had room for it, the
            largest size when none (tensor_offload::check_card()), and whether the last reading of the
            card found less than half of card_reserve_bytes free.
        */
        std::atomic<size_t> card_refused{std::numeric_limits<size_t>::max()};
        std::atomic<bool> card_low{false};
        /*
            The ceiling of the copies since copies left a card short of memory (relieve_card()), the
            largest size while the budget alone bounds them.  The driver may report the memory of the
            copies free again at once, and the card lacks it again as soon as they are made again: the
            copies keep to what stayed after the release until the readings of the card have found room
            for card_cap_step more during card_raise_ms(), from the time card_roomy_since gives, 0 when
            the last reading lacked that room, the least of that room in card_roomy_least, and a copy
            has met the ceiling with room in the budget and on the card since the ceiling last moved
            (card_cap_met; raise_card_cap()).
        */
        std::atomic<size_t> card_cap{std::numeric_limits<size_t>::max()};
        std::atomic<long long> card_roomy_since{0};
        std::atomic<size_t> card_roomy_least{0};
        std::atomic<bool> card_cap_met{false};
        // The time of the last reading of the card by any model (tensor_offload::check_card()).
        std::atomic<long long> card_read_at{0};
        /*
            The bytes of the copies when the card last lacked memory within the period of a rise, the
            largest size when none, which the ceiling then stays card_cap_step below; the period of the
            rises in milliseconds, 0 for card_raise_ms(); the times of the last rise and of the last
            release; whether no release has followed the last rise yet, so that the period doubles once
            per rise (relieve_card(), raise_card_cap()).
        */
        std::atomic<size_t> card_short_level{std::numeric_limits<size_t>::max()};
        std::atomic<long long> card_period_ms{0};
        std::atomic<long long> card_raised_at{0};
        std::atomic<long long> card_released_at{0};
        std::atomic<bool> card_rise_unreleased{false};

        mutable std::mutex m;
        std::map<std::string, json> routes;   // the choices made, for the statistics

        void message(int level, const std::string& text) const
        {
            if (log) log(level, text);
        }

        /*
            Makes the card of the engine the current device of the calling thread, CUDA
            keeping one current device per thread; false when the runtime refuses it.
        */
        bool bind_thread() const
        {
#if defined(DLIB_USE_CUDA)
            static thread_local int bound = -1;
            if (cuda_device < 0 || bound == cuda_device) return true;
            try
            {
                dlib::cuda::set_device(cuda_device);
            }
            catch (const std::exception&)
            {
                return false;
            }
            bound = cuda_device;
#endif
            return true;
        }

        /*
            The memory the driver of the card reports free, the largest size without a card.  The
            variable ALBIREO_TEST_CARD_FREE_MB of the tests gives a card of that many megabytes less
            the copies, with the host code of dlib as with CUDA.
        */
        size_t card_free() const
        {
            const char* simulated = std::getenv("ALBIREO_TEST_CARD_FREE_MB");
            if (simulated && *simulated)
            {
                const size_t card = static_cast<size_t>(std::max(0LL, std::atoll(simulated))) << 20;
                const size_t used = resident.load(std::memory_order_relaxed);
                return card > used ? card - used : 0;
            }
#if defined(DLIB_USE_CUDA)
            size_t free_bytes = 0, total_bytes = 0;
            if (cuda_device >= 0 && cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) return free_bytes;
#endif
            return std::numeric_limits<size_t>::max();
        }

        // The bytes the card lacks to keep card_reserve_bytes free beside bytes more; 0 when it has them.
        size_t card_shortfall(size_t bytes) const
        {
            const size_t free_bytes = card_free();
            if (free_bytes == std::numeric_limits<size_t>::max()) return 0;
            const size_t wanted = bytes + card_reserve_bytes;
            return free_bytes < wanted ? wanted - free_bytes : 0;
        }

        /*
            The copies on the card when the system charges them to the commit of the engine
            (commit_charged), as Windows does; their excess over the memory of the card, which the
            extended memory keeps in its file, counts none, and none count while the card lacks
            memory (card_low), the driver of Windows then keeping part of them in the memory of the
            host.
        */
        size_t charged_bytes() const
        {
            if (commit_charged.load(std::memory_order_relaxed) != 1 || card_low.load(std::memory_order_relaxed))
                return 0;
            return std::min(resident.load(std::memory_order_relaxed), card_bytes);
        }

        // The bytes the copies may hold: the budget, or the ceiling a card short of memory left when lower.
        size_t ceiling() const
        {
            return std::min(budget, card_cap.load());
        }

        /*
            Takes bytes of the budget of the copies; false when they do not fit under ceiling(), or
            when the card would keep less than card_reserve_bytes free beside them: the memory the
            driver reports free follows the other programs and the libraries, which the budget, set
            at the start, does not.
        */
        bool reserve(size_t bytes)
        {
            if (card_shortfall(bytes) > 0)
            {
                size_t smallest = card_refused.load();
                while (bytes < smallest && !card_refused.compare_exchange_weak(smallest, bytes)) {}
                return false;
            }
            const size_t limit = ceiling();
            size_t current = resident.load();
            do
            {
                if (current + bytes > limit)
                {
                    if (current + bytes <= budget) card_cap_met = true;
                    return false;
                }
            } while (!resident.compare_exchange_weak(current, current + bytes));
            return true;
        }

        void release(size_t bytes)
        {
            resident -= bytes;
            ++generation;
        }

        /*
            Frees copies of the models without requests, the least recently used model
            first, until bytes fit under ceiling(), and a sixteenth of it more so that the
            next matrices of the requester find room too; true when bytes fit.  A model
            keeps the copies it does not have to give.
        */
        bool make_room(size_t bytes, const tensor_offload* requester);

        /*
            Gives back the copies that make up the memory the card lacks to keep card_reserve_bytes
            free: those of the models without requests first, the least recently used model first,
            then those of requester, the last made first, then its copies of keys and values.  The
            lack is read once: the pool of the extended memory keeps part of the buffers it receives,
            and the driver may report the memory freed late, so that the next reading of the card
            gives back more if it still lacks memory.  The copies that stay set the ceiling of the
            copies (card_cap).  Returns the bytes given back.  Runs between two passes of requester, on
            the thread of the forward passes.
        */
        size_t relieve_card(tensor_offload& requester);

        /*
            Raises the ceiling of the copies once the readings of the card have found card_reserve_bytes
            free beside card_cap_step more during the period of the rises and a copy has met the
            ceiling: by half the least room those readings found beside the reserve, card_cap_step at
            least, the buffers the pool of the extended memory keeps counting as room up to half the
            reserve, and lifts it at the budget.  The readings, taken between the passes, miss what the
            passes and the driver take during them: once the card lacked memory within the period of a
            rise, the ceiling stays card_cap_step below the copies it lacked memory with, and is not
            lifted while that level is known.  The matrices refused may then come back (the generation
            moves).  Called at each reading that found the card with half of its reserve free at least,
            at the time now; after_gap tells a reading that follows a pause of the models (card_gap_ns).
        */
        void raise_card_cap(long long now, bool after_gap);

        // Lifts the ceiling of the copies, and forgets the level the card lacked memory at and the period of the rises.
        void lift_card_cap()
        {
            card_cap = std::numeric_limits<size_t>::max();
            card_short_level = std::numeric_limits<size_t>::max();
            card_period_ms = 0;
            card_raised_at = 0;
            card_released_at = 0;
            card_rise_unreleased = false;
        }

        void note_route(const std::string& key, const json& value)
        {
            std::lock_guard<std::mutex> lock(m);
            routes[key] = value;
        }
    };

    class tensor_offload : public matmul_offload
    {
    public:
        tensor_offload(tensor_device::impl& d, const std::string& model) : d_(d), model_(model)
        {
            saturated_.set_size(1);
            saturated_ = 0;
            std::lock_guard<std::mutex> lock(d_.registry_m);
            d_.offloads.push_back(this);
        }

        ~tensor_offload() override
        {
            std::lock_guard<std::mutex> lock(d_.registry_m);
            d_.offloads.erase(std::remove(d_.offloads.begin(), d_.offloads.end(), this), d_.offloads.end());
            evict_copies(std::numeric_limits<size_t>::max());
            // The ceiling a card short of memory set came from the passes of the models: without a copy left, it goes.
            if (d_.resident.load() == 0) d_.lift_card_cap();
        }

        void set_busy(bool busy) override
        {
            // A model whose requests are all served may give its room.
            if (busy_.exchange(busy) && !busy) ++d_.generation;
        }

        bool busy() const { return busy_.load(); }
        long long last_use() const { return last_use_.load(); }
        const std::string& model() const { return model_; }

        // Whether the copies this model gave since its last product were already
        // reported, so that a model giving its room in several steps is reported once.
        bool reported_eviction()
        {
            const long long use = last_use_.load();
            if (reported_use_ == use) return true;
            reported_use_ = use;
            return false;
        }

        size_t copy_bytes() const
        {
            size_t total = pass_room();
            for (const auto& kv : weights_) total += kv.second.bytes;
            return total;
        }

        /*
            Frees copies of this model until wanted bytes are freed or none is left,
            under the lock of the registry, and returns the bytes freed.  The forward
            passes of every model run on the thread of the scheduler of the engine, the
            one that asks for room: no product of this model runs meanwhile.  A freed
            copy is made again when the model needs the matrix.
        */
        size_t evict_copies(size_t wanted)
        {
            size_t freed = 0;
            for (auto it = weights_.begin(); it != weights_.end() && freed < wanted;)
            {
                freed += it->second.bytes;
                it = weights_.erase(it);
                ++copies_erased_;
            }
            if (freed > 0) d_.release(freed);
            // The copies of the keys and values go last: the next pass of the model copies its blocks again.
            if (freed < wanted) freed += release_pass_pages();
            return freed;
        }

        /*
            Frees the copy of a matrix of this model made last, or its copies of keys and values once
            no copy of a matrix is left, and returns the bytes freed, 0 when nothing is left; under the
            lock of the registry (relieve_card()).  The bytes of a matrix leave the budget without
            moving its generation: the card lacking memory, they give no room to the matrices refused.
        */
        size_t drop_last_copy()
        {
            auto last = weights_.end();
            for (auto it = weights_.begin(); it != weights_.end(); ++it)
                if (last == weights_.end() || it->second.order > last->second.order) last = it;
            if (last == weights_.end()) return release_pass_pages();
            const size_t bytes = last->second.bytes;
            weights_.erase(last);
            ++copies_erased_;
            d_.resident -= bytes;
            return bytes;
        }

        /*
            Reads the memory the driver of the card reports free, at most every card_check_ns, and
            gives copies back when the card keeps less than half of card_reserve_bytes beside them
            (relieve_card()).  Other programs, the libraries or the buffers of the passes took the
            memory of the card after the copies were made; the driver of Windows then moves
            allocations of the card to the memory of the host, where the card reads them over the bus
            more slowly than the processor computes their products.  Once the card has the reserve free
            beside the smallest copy it refused, the matrices refused may come back (the generation of
            the device moves): those that the ceiling of the copies then refuses, when no model without
            requests gives room under it, wait for the ceiling to rise while the card keeps room
            (raise_card_cap()).  Runs between two passes of this model, on the thread of its forward
            passes.
        */
        void check_card()
        {
            const long long now = now_ns();
            if (now - card_checked_ < card_check_ns) return;
            card_checked_ = now;
            const bool after_gap = now - d_.card_read_at.exchange(now) > card_gap_ns;
            const bool low = d_.card_shortfall(0) > card_reserve_bytes / 2;
            d_.card_low = low;
            if (low)
            {
                d_.card_roomy_since = 0;
                if (d_.resident.load(std::memory_order_relaxed) > 0) d_.relieve_card(*this);
                return;
            }
            d_.raise_card_cap(now, after_gap);
            size_t refused = d_.card_refused.load();
            if (refused != std::numeric_limits<size_t>::max() && d_.card_shortfall(refused) == 0
                && d_.card_refused.compare_exchange_strong(refused, std::numeric_limits<size_t>::max()))
                ++d_.generation;
        }

        void matmul(const weight_matrix& W, const float* X, long n, long x_stride, float* Y, long y_stride,
            const std::function<void()>& host) override
        {
            last_use_ = now_ns();
            if (n < d_.min_tokens || d_.disabled.load(std::memory_order_relaxed) || !d_.bind_thread())
            {
                host_product(host);
                return;
            }
            check_card();
            /*
                Once the copies exceed the memory of the card, the extended memory brings part of
                them over the bus for each pass.  A product of a few tokens, as a generated token
                is, then waits for its matrix longer than the processor takes to compute it from
                the quantized weights, whatever the measures of the matrices the card holds say.
            */
            if (n < qk_float_product_tokens && d_.resident.load(std::memory_order_relaxed) > d_.card_bytes)
            {
                host_product(host);
                return;
            }
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
            routed_by_dlib(W, X, n, x_stride, Y, y_stride, host);
#else
            routed_here(W, X, n, x_stride, Y, y_stride, host);
#endif
        }

        bool matmul_group(const qk_product* items, long count, const std::function<void()>& host) override
        {
            last_use_ = now_ns();
            bool offered = false;
            for (long i = 0; i < count; ++i) offered = offered || items[i].n_tokens >= d_.min_tokens;
            bool settled = !offered || d_.disabled.load(std::memory_order_relaxed) || !d_.bind_thread();
            if (!settled)
            {
                check_card();
                // As in matmul(), for products of few tokens once the copies exceed the memory of the card.
                settled = d_.resident.load(std::memory_order_relaxed) > d_.card_bytes;
            }
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
            // The routing of dlib measures every product it is offered.
            if (!settled) return false;
#else
            if (!settled)
            {
                for (long i = 0; i < count; ++i)
                    if (items[i].n_tokens >= d_.min_tokens && !left_to_host(items[i], count)) return false;
                // The products count for their shapes, whose next checks come as they would one by one.
                for (long i = 0; i < count; ++i)
                    if (items[i].n_tokens >= d_.min_tokens) ++routes_[route_key(items[i])].calls;
            }
#endif
            const clock_type::time_point t0 = clock_type::now();
            host();
            d_.host_products += static_cast<unsigned long long>(count);
            d_.host_us += static_cast<unsigned long long>(seconds_since(t0) * 1e6);
            return true;
        }

        std::string description() const override
        {
            return d_.name;
        }

        /*
            The bytes of the file of the model whose matrices the device holds and computes for the
            products of few tokens, as those of a generated token, so that the processor no longer
            reads their pages; it reads those of the others at every token.  A device disabled, a
            routing that keeps the products on the processor, products of a single token left to it
            (offload_min_tokens) or copies beyond the memory of the card, whose products of few tokens
            the processor computes, count none, and nor does a shape whose products of one token or of
            two to four the processor computes.  The copies of the other backends live in the memory
            of the host, and their products of few tokens mostly stay on the processor, so that none
            count.
            Read on the thread of the forward passes, which makes and frees the copies and settles the
            routes.
        */
        size_t mapped_bytes() const override
        {
#if defined(DLIB_USE_CUDA)
            if (d_.disabled.load(std::memory_order_relaxed) || d_.forced < 0 || d_.min_tokens > 1
                || d_.resident.load(std::memory_order_relaxed) > d_.card_bytes)
                return 0;
            size_t total = 0;
            for (const auto& kv : weights_)
            {
                const copy& c = kv.second;
                if (serves_few(c.rows, c.cols, 0) && serves_few(c.rows, c.cols, 1)) total += c.mapped;
            }
            return total;
#else
            return 0;
#endif
        }

        /*
            Called by the guard of the keys and values, on the thread of the forward passes: a card
            found short at its last reading is read again, the engine having perhaps been idle since.
        */
        size_t charged_bytes() const override
        {
            if (d_.card_low.load(std::memory_order_relaxed) && d_.bind_thread())
                d_.card_low = d_.card_shortfall(0) > card_reserve_bytes / 2;
            return d_.charged_bytes();
        }

        std::unique_ptr<layer_pass> make_layer_pass(const dense_model& model) override;
        std::unique_ptr<hybrid_pass> make_hybrid_pass(const hybrid_model& model) override;

    private:
        friend class tensor_layer_pass;
        friend class tensor_hybrid_pass;

        /*
            The bytes of the budget the pages of the layer pass hold, or the states of the sequences
            of the hybrid pass, and their release: the pages, and the states the host holds too.
        */
        size_t pass_room() const;
        size_t release_pass_pages();

        struct copy
        {
            std::unique_ptr<dlib::resizable_tensor> t;
            size_t bytes = 0;
            // The bytes of the matrix in the file of the model, and its shape (mapped_bytes()).
            size_t mapped = 0;
            long rows = 0;
            long cols = 0;
            // The blocks of the GGUF format of the matrix, which the kernels of dlib read in
            // place, or false for a copy in single precision.
            bool quantized = false;
            // The rank of the copy among those of the model: the last made leaves first when the card lacks memory.
            unsigned long long order = 0;
        };

        struct route
        {
            double device = 0;
            double host = 0;
            int device_n = 0;
            int host_n = 0;
            bool decided = false;
            bool on_device = false;
            bool failed = false;
            /*
                No room for the copies of the shape, until the generation of the device moves or,
                after a lack of device memory, until the products of the shape reach retry_at.
            */
            bool no_room = false;
            unsigned long long room_generation = 0;
            unsigned long long retry_at = std::numeric_limits<unsigned long long>::max();
            // Failures for lack of device memory in a row.
            int memory_failures = 0;
            unsigned long long calls = 0;
            unsigned long long next_check = 0;
            unsigned long long interval = 64;

            // The matrices of the shape on which the device is measured, so that the
            // measures copy two matrices instead of all of them.
            const uint8_t* probes[2] = { nullptr, nullptr };

            bool known_probe(const uint8_t* p) const { return p == probes[0] || p == probes[1]; }

            bool probe(const uint8_t* p)
            {
                if (known_probe(p)) return true;
                for (auto& slot : probes)
                    if (!slot)
                    {
                        slot = p;
                        return true;
                    }
                return false;
            }
        };

        void host_product(const std::function<void()>& host)
        {
            const clock_type::time_point t0 = clock_type::now();
            host();
            d_.host_products++;
            d_.host_us += static_cast<unsigned long long>(seconds_since(t0) * 1e6);
        }

        void count_device(double seconds)
        {
            d_.device_products++;
            d_.device_us += static_cast<unsigned long long>(seconds * 1e6);
        }

        // Expands the rows [first, first + count) of W to single precision floats, with the threads of the engine.
        void expand_rows(const weight_matrix& W, long first, long count, float* dst)
        {
            const long cols = W.cols;
            const long rows_per_task = std::max<long>(1, 262144 / std::max<long>(1, cols));
            const long tasks = (count + rows_per_task - 1) / rows_per_task;
            d_.pool.parallel_for(tasks, [&](long task, int) {
                const long a = task * rows_per_task;
                const long b = std::min(count, a + rows_per_task);
                for (long r = a; r < b; ++r)
                    qk_dequantize_row(W.type, W.data + static_cast<size_t>(first + r) * W.row_bytes, dst + r * cols,
                        cols);
            });
        }

        // Expands the rows of W to single precision floats, with the threads of the engine.
        void expand(const weight_matrix& W, float* dst)
        {
            expand_rows(W, 0, W.rows, dst);
        }

#if defined(DLIB_USE_CUDA)
        /*
            Expands W into the memory of the card at dst, by blocks of rows of upload_block_bytes at
            most that a buffer of the host holds in turn: the copy has no image in the memory of the
            host, and the extended memory gives the block of its tensor a place on the card alone.
        */
        void upload_expanded(const weight_matrix& W, float* dst)
        {
            const long cols = W.cols;
            const size_t row_bytes = sizeof(float) * static_cast<size_t>(std::max<long>(1, cols));
            const long block = std::max<long>(1,
                std::min<long>(W.rows, static_cast<long>(upload_block_bytes / row_bytes)));
            const size_t values = static_cast<size_t>(block) * static_cast<size_t>(cols);
            if (expanded_.size() < values) expanded_.resize(values);
            for (long first = 0; first < W.rows; first += block)
            {
                const long count = std::min(block, W.rows - first);
                expand_rows(W, first, count, expanded_.data());
                cuda_check(cudaMemcpy(dst + static_cast<size_t>(first) * cols, expanded_.data(),
                    sizeof(float) * static_cast<size_t>(count) * cols, cudaMemcpyHostToDevice),
                    "copy of a matrix to the device");
            }
            // The buffer of a large matrix goes back to the system.
            if (expanded_.size() * sizeof(float) > upload_block_bytes) std::vector<float>().swap(expanded_);
        }
#endif

        /*
            Whether the device keeps W in its GGUF format: a format of gguf_blocks.h, in rows of
            whole blocks, that the device was not found to decode wrongly.  The routing of dlib
            (OpenVINO) multiplies matrices of floats only.
        */
        bool quantizable(const weight_matrix& W) const
        {
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
            (void)W;
            return false;
#else
            const int type = static_cast<int>(W.type);
            return dlib::gguf_blocks::known_format(type) && type < 32
                && dlib::gguf_blocks::row_bytes(type, W.cols) == W.row_bytes
                && (d_.faulty_formats.load() & (1u << type)) == 0;
#endif
        }

        // Keeps the matrices of a GGUF format that the device decodes wrongly in single precision.
        void faulty_format(int type)
        {
            if ((d_.faulty_formats.fetch_or(1u << type) & (1u << type)) == 0)
                d_.message(ALBIREO_LOG_WARNING, "device: the products of the weights in " + format_name(type)
                    + " on the device differ from those of the processor; the device keeps the matrices of this "
                    "format in single precision");
        }

        // The bytes the device holds W in: its blocks, a whole number of floats, or single precision.
        static size_t copy_size(const weight_matrix& W, bool quantized)
        {
            if (quantized) return (static_cast<size_t>(W.rows) * W.row_bytes + sizeof(float) - 1) / sizeof(float)
                * sizeof(float);
            return static_cast<size_t>(W.rows) * static_cast<size_t>(W.cols) * sizeof(float);
        }

        // Writes the blocks of W, as the file holds them, at the start of t.
        static void upload_blocks(const weight_matrix& W, dlib::tensor& t)
        {
            const size_t total = static_cast<size_t>(W.rows) * W.row_bytes;
#if defined(DLIB_USE_CUDA)
            cuda_check(cudaMemcpy(t.device_write_only(), W.data, total, cudaMemcpyHostToDevice),
                "copy of a matrix to the device");
#else
            std::memcpy(t.host_write_only(), W.data, total);
#endif
        }

        /*
            Multiplies the first rows of a copy of W in its GGUF format with probe activations on
            the device and on the processor, and tells whether they agree: a format the device
            decodes wrongly shows in every row.
        */
        static bool verify_copy(const weight_matrix& W, const dlib::tensor& t)
        {
            const long rows = std::min(W.rows, verified_rows);
            const long n = 3;
            dlib::resizable_tensor x(n, W.cols), y(n, rows);
            float* xp = x.host_write_only();
            uint32_t s = 2463534242u;
            for (size_t i = 0; i < x.size(); ++i)
            {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                xp[i] = static_cast<float>(s >> 8) * (2.0f / 16777216.0f) - 1.0f;
            }
            dlib::tt::gguf_matvec(y, x, t, static_cast<int>(W.type), rows, W.cols, W.row_bytes);
            // The expansion of the same rows, which the products of 64 tokens and more read.
            dlib::resizable_tensor expanded(rows, W.cols);
            dlib::tt::gguf_dequantize(expanded, t, static_cast<int>(W.type), 0, rows, W.cols, W.row_bytes);
            const float* got = y.host();
            const float* values = expanded.host();
            const float* probe = x.host();
            std::vector<float> row(static_cast<size_t>(W.cols));
            for (long r = 0; r < rows; ++r)
            {
                qk_dequantize_row(W.type, W.data + static_cast<size_t>(r) * W.row_bytes, row.data(), W.cols);
                for (long i = 0; i < W.cols; ++i)
                {
                    const float a = row[static_cast<size_t>(i)];
                    const float b = values[r * W.cols + i];
                    if (!(std::fabs(b - a) <= 1e-5f * std::max(1.0f, std::fabs(a)))) return false;
                }
                for (long j = 0; j < n; ++j)
                {
                    double sum = 0, magnitude = 0;
                    for (long i = 0; i < W.cols; ++i)
                    {
                        const double term = static_cast<double>(row[static_cast<size_t>(i)]) * probe[j * W.cols + i];
                        sum += term;
                        magnitude += std::fabs(term);
                    }
                    // Written so that a value that is not a number fails.
                    if (!(std::fabs(got[j * rows + r] - sum) <= 1e-3 * magnitude + 1e-6)) return false;
                }
            }
            return true;
        }

        /*
            Multiplies the first rows of a copy of W with a probe row in whole numbers on the
            device, the row in its 8-bit form, and tells whether the products agree with the same
            whole numbers multiplied on the processor from the form the device wrote, and the
            form with the row: a kernel that multiplies wrongly shows in every row, whatever the
            rounding of the activations.
        */
        static bool verify_integer(const weight_matrix& W, const dlib::tensor& t)
        {
            const int type = static_cast<int>(W.type);
            const long rows = std::min(W.rows, verified_rows);
            const long groups = W.cols / 32;
            dlib::resizable_tensor x(1, W.cols), y(1, rows);
            dlib::resizable_tensor form(1, static_cast<long>(dlib::gguf_blocks::quantized_floats(W.cols)));
            float* xp = x.host_write_only();
            uint32_t s = 88172645u;
            for (size_t i = 0; i < x.size(); ++i)
            {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                xp[i] = static_cast<float>(s >> 8) * (2.0f / 16777216.0f) - 1.0f;
            }
            dlib::tt::gguf_quantize_rows(form, x, W.cols);
            dlib::tt::gguf_matvec(y, x, t, type, rows, W.cols, W.row_bytes, &form);
            const float* got = y.host();
            const float* f = form.host();
            const float* probe = x.host();
            const int8_t* q = reinterpret_cast<const int8_t*>(f);
            const float* scales = f + W.cols / 4;
            for (long g = 0; g < groups; ++g)
            {
                const float d = scales[g];
                // Written so that a scale that is not a number fails.
                if (!(d >= 0)) return false;
                for (int i = 0; i < 32; ++i)
                    if (!(std::fabs(probe[g * 32 + i] - d * static_cast<float>(q[g * 32 + i])) <= 0.51f * d + 1e-12f))
                        return false;
            }
            for (long r = 0; r < rows; ++r)
            {
                const uint8_t* row = W.data + static_cast<size_t>(r) * W.row_bytes;
                double sum = 0, magnitude = 0;
                for (long g = 0; g < groups; ++g)
                {
                    const double term = dlib::gguf_blocks::group_product(type, row, g, f, W.cols);
                    sum += term;
                    magnitude += std::fabs(term);
                }
                if (!(std::fabs(got[r] - sum) <= 1e-4 * magnitude + 1e-6)) return false;
            }
            return true;
        }

        /*
            Whether the device multiplies the format of W in whole numbers as the processor does,
            checked once for each format with the copy t of W on the device (verify_integer()).
            A format that fails keeps its products in floats on this device.
        */
        bool integer_verified(const weight_matrix& W, const dlib::tensor& t)
        {
            const unsigned bit = 1u << static_cast<int>(W.type);
            if ((d_.faulty_integer.load() & bit) != 0) return false;
            if ((d_.verified_integer.load() & bit) != 0) return true;
            bool ok = false;
            try
            {
                ok = verify_integer(W, t);
            }
            catch (const std::exception&)
            {
                ok = false;
            }
            if (ok)
            {
                d_.verified_integer |= bit;
                return true;
            }
            if ((d_.faulty_integer.fetch_or(bit) & bit) == 0)
                d_.message(ALBIREO_LOG_WARNING, "device: the products in whole numbers of the weights in "
                    + format_name(static_cast<int>(W.type)) + " on the device differ from those of the processor; "
                    "the tokens of the models keep their products in floats");
            return false;
        }

#if defined(DLIB_USE_CUDA) && defined(_WIN32)
        /*
            Records whether the commit of the engine grew by half of the bytes of a copy at least while
            the copy was made, beside its mirror in pinned memory of the host that a tensor has without
            the extended memory: Windows then charges the memory of the card to the commit, as the
            backing of allocations it may move to the memory of the host (charged_bytes()).
        */
        void note_commit(uint64_t before, uint64_t after, size_t bytes)
        {
            const uint64_t grown = after > before ? after - before : 0;
            const bool charged = grown >= bytes / 2 + (d_.v2ram ? 0 : bytes);
            int unknown = -1;
            if (!d_.commit_charged.compare_exchange_strong(unknown, charged ? 1 : 0)) return;
            d_.message(ALBIREO_LOG_INFO, "device: the commit of the engine grew by " + megabytes(grown)
                + " for a copy of " + megabytes(bytes) + (charged ? " on the card: the system charges the memory of "
                "the card to the commit, and the guard of the keys and values counts the copies as room"
                : " on the card: the system does not charge the memory of the card to the commit"));
        }
#endif

        // The copy of W, made when it fits in the budget; null otherwise.  created tells
        // whether this call made it.
        const copy* resident_copy(const weight_matrix& W, bool& created)
        {
            created = false;
            auto it = weights_.find(W.data);
            if (it != weights_.end()) return &it->second;
            const unsigned long long generation = d_.generation.load();
            auto refused = refused_.find(W.data);
            if (refused != refused_.end())
            {
                if (refused->second == generation) return nullptr;
                refused_.erase(refused);
            }
            const bool quantized = quantizable(W);
            const size_t bytes = copy_size(W, quantized);
            if (!d_.reserve(bytes) && !(d_.make_room(bytes, this) && d_.reserve(bytes)))
            {
                refused_[W.data] = d_.generation.load();
                return nullptr;
            }
            copy c;
            c.bytes = bytes;
            c.mapped = static_cast<size_t>(W.rows) * W.row_bytes;
            c.rows = W.rows;
            c.cols = W.cols;
            c.quantized = quantized;
            c.order = ++copies_made_;
            bool same = true;
#if defined(DLIB_USE_CUDA) && defined(_WIN32)
            /*
                The first large copy in a GGUF format shows whether the system charges the memory of the
                card to the commit of the engine, from its allocation and its upload alone: the blocks
                cross the bus from the mapping of the file, without a buffer of the host.
            */
            const bool measured = quantized && bytes >= commit_probe_bytes && d_.commit_charged.load() < 0;
            const uint64_t commit_before = measured ? process_commit_bytes() : 0;
            uint64_t commit_after = 0;
#endif
            try
            {
                c.t.reset(new dlib::resizable_tensor());
                if (quantized)
                {
                    c.t->set_size(static_cast<long long>(bytes / sizeof(float)));
                    upload_blocks(W, *c.t);
#if defined(DLIB_USE_CUDA) && defined(_WIN32)
                    if (measured) commit_after = process_commit_bytes();
#endif
                    same = verify_copy(W, *c.t);
                }
                else
                {
                    c.t->set_size(W.rows, W.cols);
#if defined(DLIB_USE_CUDA)
                    upload_expanded(W, c.t->device_write_only());
#else
                    expand(W, c.t->host_write_only());
#endif
                }
            }
            catch (...)
            {
                d_.release(bytes);
                refused_[W.data] = d_.generation.load();
                throw;
            }
#if defined(DLIB_USE_CUDA) && defined(_WIN32)
            if (measured && commit_before > 0 && commit_after > 0) note_commit(commit_before, commit_after, bytes);
#endif
            if (!same)
            {
                // The matrices of this format, this one included, are copied in single precision.
                faulty_format(static_cast<int>(W.type));
                c.t.reset();
                d_.release(bytes);
                return resident_copy(W, created);
            }
            if (quantized) d_.verified_formats |= 1u << static_cast<int>(W.type);
            copy& stored = weights_[W.data];
            stored = std::move(c);
            created = true;
            return &stored;
        }

        /*
            Gives b room for values floats, by half of its size more at least, so that products
            of growing sizes reallocate it a few times only, but beyond the size asked by no more
            than the largest matrix expanded at each product.
        */
        static void reserve_buffer(dlib::resizable_tensor& b, size_t values)
        {
            if (b.size() >= values) return;
            const size_t limit = std::max(values, max_staged_bytes / sizeof(float));
            const size_t grown = std::min(limit, std::max(values, b.size() + b.size() / 2));
            try
            {
                b.set_size(static_cast<long long>(grown));
            }
            catch (...)
            {
                // A tensor whose memory was refused keeps the size asked: it is emptied, so that
                // the next product asks again instead of writing through no memory.
                b.clear();
                throw;
            }
        }

        /*
            y = x W^T on the device, x holding n rows of W.cols floats and y n rows of W.rows
            floats, w being the weights of W in their GGUF format (quantized) or in single
            precision.  A product of fewer than expanded_product_tokens tokens reads the blocks
            in place; a larger one expands them by tiles of rows that cuBLAS multiplies
            (dlib::tt::gguf_gemm()), in the arithmetic the device computes fastest
            (choose_precision()).  halves tells whether the values of x are known to hold in
            half precision or are checked after the pass (take_saturation()): the products of
            the other passes keep to the arithmetics of floats.
        */
        void product_on_device(const weight_matrix& W, const dlib::tensor& w, bool quantized, const dlib::tensor& x,
            dlib::tensor& y, bool halves = false, const dlib::tensor* form = nullptr)
        {
            if (!quantized)
            {
                dlib::tt::gemm(0, y, 1, x, false, w, true);
                return;
            }
            const int type = static_cast<int>(W.type);
            const long n = x.num_samples();
            if (n < expanded_product_tokens)
            {
                dlib::tt::gguf_matvec(y, x, w, type, W.rows, W.cols, W.row_bytes, n == 1 ? form : nullptr);
                return;
            }
            if (d_.precision.load(std::memory_order_relaxed) < 0) choose_precision(W, w);
            const dlib::gguf_precision precision = precision_of(halves);
            reserve_buffer(tile_, tile_values(W, n, precision));
            if (precision == dlib::gguf_precision::half) halves_used_ = true;
            dlib::tt::gguf_gemm(y, x, w, type, W.rows, W.cols, W.row_bytes, tile_, precision, saturated_);
        }

        // The matrices a launch of the device multiplies together (dlib::tt::gguf_matvec_group()).
        static const int grouped_products = 3;

        /*
            The products of the rows of x with count matrices, y[i] taking the one with W[i],
            whose copy is c[i].  For a pass of a few tokens, the matrices kept in one GGUF format
            and of one width go to the device together, up to grouped_products of them in a
            launch (dlib::tt::gguf_matvec_group()): the time of a token on the device counts its
            launches as well as the bytes it reads.  The other products go one by one
            (product_on_device()).  biases, when given, holds for each matrix the bias its product
            takes or null: the launch of a group adds it, a sum follows the other products.  form,
            when given, is the 8-bit form of the single row of x (dlib::tt::gguf_quantize_rows()),
            which the matrices of the formats with integer products read in place of x.
        */
        void products_on_device(const weight_matrix* const* W, const copy* const* c, dlib::tensor* const* y, int count,
            const dlib::tensor& x, bool halves = false, const dlib::tensor* const* biases = nullptr,
            const dlib::tensor* form = nullptr)
        {
            const long n = x.num_samples();
            std::vector<bool>& done = grouped_done_;
            done.assign(static_cast<size_t>(count), false);
            for (int i = 0; i < count; ++i)
            {
                if (done[static_cast<size_t>(i)]) continue;
                done[static_cast<size_t>(i)] = true;
                if (n >= expanded_product_tokens || !c[i]->quantized)
                {
                    product_on_device(*W[i], *c[i]->t, c[i]->quantized, x, *y[i], halves, form);
                    if (biases && biases[i]) dlib::tt::add(1, *y[i], 1, *biases[i]);
                    continue;
                }
                dlib::tensor* dests[grouped_products] = { y[i] };
                const dlib::tensor* weights[grouped_products] = { c[i]->t.get() };
                const dlib::tensor* added[grouped_products] = { biases ? biases[i] : nullptr };
                long rows[grouped_products] = { W[i]->rows };
                int members = 1;
                for (int j = i + 1; j < count && members < grouped_products; ++j)
                {
                    if (done[static_cast<size_t>(j)] || !c[j]->quantized || W[j]->type != W[i]->type
                        || W[j]->cols != W[i]->cols || W[j]->row_bytes != W[i]->row_bytes)
                        continue;
                    done[static_cast<size_t>(j)] = true;
                    dests[members] = y[j];
                    weights[members] = c[j]->t.get();
                    added[members] = biases ? biases[j] : nullptr;
                    rows[members] = W[j]->rows;
                    ++members;
                }
                dlib::tt::gguf_matvec_group(dests, x, weights, members, static_cast<int>(W[i]->type), rows, W[i]->cols,
                    W[i]->row_bytes, biases ? added : nullptr, n == 1 ? form : nullptr);
            }
        }

        /*
            gate = silu(x Wg^T) * (x Wu^T), the gated values of a SwiGLU block, up serving as work.
            For a pass of a few tokens whose two matrices share their GGUF format, the device
            computes them in one launch for a token (dlib::tt::gguf_matvec_swiglu()); otherwise
            the two products and their gate follow one another.
        */
        void gated_product_on_device(const weight_matrix& Wg, const copy& cg, const weight_matrix& Wu, const copy& cu,
            const dlib::tensor& x, dlib::tensor& gate, dlib::tensor& up, bool halves = false,
            const dlib::tensor* form = nullptr)
        {
            if (x.num_samples() < expanded_product_tokens && cg.quantized && cu.quantized && Wg.type == Wu.type
                && Wg.rows == Wu.rows && Wg.cols == Wu.cols && Wg.row_bytes == Wu.row_bytes)
            {
                dlib::tt::gguf_matvec_swiglu(gate, up, x, *cg.t, *cu.t, static_cast<int>(Wg.type), Wg.rows, Wg.cols,
                    Wg.row_bytes, x.num_samples() == 1 ? form : nullptr);
                return;
            }
            product_on_device(Wg, *cg.t, cg.quantized, x, gate, halves, form);
            product_on_device(Wu, *cu.t, cu.quantized, x, up, halves, form);
            dlib::tt::silu_multiply(gate, up);
        }

        // Whether the product of a single row with the copy c of W reads the 8-bit form of the row.
        static bool reads_form(const weight_matrix& W, const copy& c)
        {
            return c.quantized && W.cols % 32 == 0 && dlib::gguf_blocks::integer_format(static_cast<int>(W.type));
        }

        /*
            The arithmetic of a product of the longer passes of the model: the fastest one of the
            device, or the fastest one of floats when the values of the product may lie beyond
            the halves (halves false) or when the model left the halves, and single precision
            once the model gave up the others (retreat_precision()).
        */
        dlib::gguf_precision precision_of(bool halves) const
        {
            if (single_only_) return dlib::gguf_precision::single;
            return static_cast<dlib::gguf_precision>(
                (halves && !no_halves_ ? d_.precision : d_.float_precision).load(std::memory_order_relaxed));
        }

        /*
            Lets a pass of n tokens choose the arithmetic of the products of the longer passes on
            the quantized matrix of most weights among those given, before its first product
            through tiles.  The widest products of a layer decide the time of a pass, and the
            arithmetics differ on them by more than the measure varies, which a narrow matrix
            does not ensure.
        */
        void choose_precision_among(long n, std::initializer_list<std::pair<const weight_matrix*, const copy*>> given)
        {
            if (n < expanded_product_tokens || d_.precision.load(std::memory_order_relaxed) >= 0) return;
            const weight_matrix* W = nullptr;
            const copy* c = nullptr;
            size_t most = 0;
            for (const auto& m : given)
            {
                if (!m.first || !m.second || !m.second->quantized) continue;
                const size_t weights = static_cast<size_t>(m.first->rows) * static_cast<size_t>(m.first->cols);
                if (weights <= most) continue;
                most = weights;
                W = m.first;
                c = m.second;
            }
            if (W) choose_precision(*W, *c->t);
        }

        /*
            Chooses the arithmetic of the products of the longer passes: the one the configuration
            imposes ("gemm_precision"), or the fastest of those the device computes with, timed on
            rows of zeros with the matrix W, which a pass gives (choose_precision_among()) or
            which is the one of the first of these products.  A first product in each arithmetic
            settles the kernels of cuBLAS, precision_timed_runs others are timed, the device
            waited for, and the shortest one counts; an arithmetic that fails is left out, and a
            failure of the measure itself leaves the products in single precision.
        */
        void choose_precision(const weight_matrix& W, const dlib::tensor& w)
        {
            using dlib::gguf_precision;
            const int single = static_cast<int>(gguf_precision::single);
            const int half = static_cast<int>(gguf_precision::half);
            auto computes = [](gguf_precision p) {
                try
                {
                    return dlib::tt::gguf_gemm_computes(p);
                }
                catch (const std::exception&)
                {
                    return false;
                }
            };
            if (d_.forced_precision >= 0)
            {
                const gguf_precision forced = static_cast<gguf_precision>(d_.forced_precision);
                const int kept = computes(forced) ? d_.forced_precision : single;
                d_.float_precision = kept == half ? single : kept;
                d_.precision = kept;
                d_.message(ALBIREO_LOG_INFO, std::string("device: the products of the longer passes run in ")
                    + precision_name(static_cast<gguf_precision>(kept)) + ", which the configuration "
                    + (kept == d_.forced_precision ? "asks for" : "leaves in place of the one it asks for, which the "
                        "device lacks"));
                return;
            }
            int best = single, best_floats = single;
#if defined(DLIB_USE_CUDA)
            if (computes(gguf_precision::tf32) || computes(gguf_precision::half))
            {
                std::string detail;
                try
                {
                    const long n = precision_probe_tokens;
                    const int type = static_cast<int>(W.type);
                    dlib::resizable_tensor x, y, work, flag;
                    x.set_size(n, W.cols);
                    x = 0;
                    y.set_size(n, W.rows);
                    work.set_size(static_cast<long long>(tile_values(W, n)));
                    flag.set_size(1);
                    flag = 0;
                    dlib::device_scope pin({ &x, &y, &work, &flag });
                    double best_seconds = -1, best_floats_seconds = -1;
                    for (gguf_precision p : { gguf_precision::single, gguf_precision::tf32, gguf_precision::half })
                    {
                        if (!computes(p)) continue;
                        double seconds = -1;
                        try
                        {
                            for (int run = 0; run <= precision_timed_runs; ++run)
                            {
                                cuda_check(cudaStreamSynchronize(0), "wait for the device");
                                const auto start = std::chrono::steady_clock::now();
                                dlib::tt::gguf_gemm(y, x, w, type, W.rows, W.cols, W.row_bytes, work, p, flag);
                                cuda_check(cudaStreamSynchronize(0), "product of the tiles of a matrix on the device");
                                const double taken = std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - start).count();
                                // The first product settles the kernels: the shortest of the others counts.
                                if (run > 0 && (seconds < 0 || taken < seconds)) seconds = taken;
                            }
                        }
                        catch (const std::exception&)
                        {
                            // Single precision served every pass so far: its failure is one of the device.
                            cudaStreamSynchronize(0);
                            if (p == gguf_precision::single) throw;
                            seconds = -1;
                        }
                        char text[96];
                        const char* separator = detail.empty() ? "" : ", ";
                        if (seconds < 0)
                            std::snprintf(text, sizeof(text), "%s%s failed", separator, precision_name(p));
                        else
                            std::snprintf(text, sizeof(text), "%s%s %.3f ms", separator, precision_name(p),
                                seconds * 1e3);
                        detail += text;
                        if (seconds < 0) continue;
                        if (best_seconds < 0 || seconds < best_seconds)
                        {
                            best_seconds = seconds;
                            best = static_cast<int>(p);
                        }
                        if (p != gguf_precision::half && (best_floats_seconds < 0 || seconds < best_floats_seconds))
                        {
                            best_floats_seconds = seconds;
                            best_floats = static_cast<int>(p);
                        }
                    }
                    d_.message(ALBIREO_LOG_INFO, std::string("device: the products of the longer passes run in ")
                        + precision_name(static_cast<gguf_precision>(best)) + (best == best_floats ? std::string()
                            : std::string(", or in ") + precision_name(static_cast<gguf_precision>(best_floats))
                                + " when their values may lie beyond the halves")
                        + ", the fastest for a matrix of " + std::to_string(W.rows) + " x " + std::to_string(W.cols)
                        + " and " + std::to_string(n) + " tokens (" + detail + ")");
                }
                catch (const std::exception& e)
                {
                    cudaStreamSynchronize(0);
                    best = single;
                    best_floats = single;
                    d_.message(ALBIREO_LOG_WARNING, std::string("device: the arithmetics of the products of the longer "
                        "passes could not be timed (") + e.what() + "), which stay in single precision");
                }
            }
#else
            (void)W;
            (void)w;
#endif
            d_.float_precision = best_floats;
            d_.precision = best;
        }

        // The rows of W that a tile of its expansion holds.
        static long tile_rows(const weight_matrix& W)
        {
            const size_t row = sizeof(float) * static_cast<size_t>(std::max<long>(1, W.cols));
            return std::max<long>(1, std::min<long>(W.rows, static_cast<long>(expanded_tile_bytes / row)));
        }

        /*
            The floats of the work of a product of n tokens with W in an arithmetic: a tile of
            tile_rows() rows of floats, or, in half precision, the n rows of the activations
            followed by such a tile, both in halves (dlib::tt::gguf_gemm()).
        */
        static size_t tile_values(const weight_matrix& W, long n, dlib::gguf_precision precision)
        {
            const size_t cols = static_cast<size_t>(W.cols);
            const size_t rows = static_cast<size_t>(tile_rows(W));
            if (precision != dlib::gguf_precision::half) return rows * cols;
            const size_t activations = (static_cast<size_t>(n) * cols * sizeof(uint16_t) + 15) / 16 * 16;
            return (activations + rows * cols * sizeof(uint16_t) + sizeof(float) - 1) / sizeof(float);
        }

        // The floats of the work of a product of n tokens with W in whichever arithmetic the device takes.
        static size_t tile_values(const weight_matrix& W, long n)
        {
            return std::max(tile_values(W, n, dlib::gguf_precision::single),
                tile_values(W, n, dlib::gguf_precision::half));
        }

        /*
            Whether a product in half precision met a value beyond the halves since the last
            call, which waits for the device when products ran in that arithmetic.
        */
        bool take_saturation()
        {
            if (!halves_used_) return false;
            halves_used_ = false;
            if (saturated_.host()[0] == 0.0f) return false;
            saturated_ = 0;
            return true;
        }

        /*
            Gives up, for the products of the longer passes of the model to come, the arithmetic
            of lowest precision they use: the halves first for a pass that computes with them
            (halves), then the arithmetic of the tensor cores.  False when these products already
            run in single precision.  The other models keep the arithmetics the device computes
            fastest.
        */
        bool retreat_precision(const std::string& why, bool halves)
        {
            if (d_.precision.load() < 0) return false;
            const dlib::gguf_precision before = precision_of(halves);
            if (before == dlib::gguf_precision::single) return false;
            if (before == dlib::gguf_precision::half) no_halves_ = true;
            else single_only_ = true;
            d_.message(ALBIREO_LOG_WARNING, std::string("device: the products of the longer passes go on in ")
                + precision_name(precision_of(halves)) + " (" + why + ")");
            return true;
        }

        /*
            Keeps the products in half precision out of the passes of the model to come, a value
            of a pass having exceeded the halves: they go on in the fastest arithmetic of floats.
        */
        void leave_halves()
        {
            if (no_halves_ || precision_of(true) != dlib::gguf_precision::half) return;
            no_halves_ = true;
            d_.message(ALBIREO_LOG_INFO, "device: a value of a pass of '" + model_ + "' lies beyond the half "
                "precision: the products of its longer passes go on in " + precision_name(precision_of(true)));
        }

        static const char* precision_name(dlib::gguf_precision p)
        {
            return p == dlib::gguf_precision::half ? "half precision"
                : p == dlib::gguf_precision::tf32 ? "the single precision of the tensor cores (TF32)"
                : "single precision";
        }

        // Copies n rows of cols floats of the host, x_stride floats apart, to the view x of the device.
        static void rows_to_device(const float* X, long n, long cols, long x_stride, dlib::tensor& x)
        {
#if defined(DLIB_USE_CUDA)
            cuda_check(cudaMemcpy2D(x.device(), sizeof(float) * cols, X, sizeof(float) * x_stride, sizeof(float) * cols,
                static_cast<size_t>(n), cudaMemcpyHostToDevice), "copy of the activations to the device");
#else
            float* xp = x.host();
            if (x_stride == cols)
                std::memcpy(xp, X, sizeof(float) * static_cast<size_t>(n) * cols);
            else
                for (long t = 0; t < n; ++t) std::memcpy(xp + t * cols, X + t * x_stride, sizeof(float) * cols);
#endif
        }

        // Copies the n rows of rows floats of the view y of the device to the host, y_stride floats apart.
        static void rows_to_host(const dlib::tensor& y, long n, long rows, float* Y, long y_stride)
        {
#if defined(DLIB_USE_CUDA)
            cuda_check(cudaMemcpy2D(Y, sizeof(float) * y_stride, y.device(), sizeof(float) * rows, sizeof(float) * rows,
                static_cast<size_t>(n), cudaMemcpyDeviceToHost), "copy of the products from the device");
#else
            const float* yp = y.host();
            if (y_stride == rows)
                std::memcpy(Y, yp, sizeof(float) * static_cast<size_t>(n) * rows);
            else
                for (long t = 0; t < n; ++t) std::memcpy(Y + t * y_stride, yp + t * rows, sizeof(float) * rows);
#endif
        }

        /*
            Y = X W^T with the device, w being the weights of W in their GGUF format (quantized) or
            in single precision.

            The staging tensors keep the size of the largest product, and dlib moves whole blocks:
            through the views of a product, each one would cross the bus twice, in both directions,
            as the host or the device writes it.  The rows of the product are written and read here
            through the device pointers of the views instead, and nothing else crosses the bus.  The
            copies and the product share the default stream of CUDA, which orders them.
        */
        void device_gemm(const weight_matrix& W, const dlib::tensor& w, bool quantized, const float* X, long n,
            long x_stride, float* Y, long y_stride)
        {
            reserve_buffer(x_, static_cast<size_t>(n) * W.cols);
            reserve_buffer(y_, static_cast<size_t>(n) * W.rows);
            dlib::alias_tensor xa(n, W.cols), ya(n, W.rows);
            dlib::alias_tensor_instance x = xa(x_);
            dlib::alias_tensor_instance y = ya(y_);
            rows_to_device(X, n, W.cols, x_stride, x);
            // The product of a token of a model whose tokens multiply in whole numbers, as its layers do.
            const dlib::tensor* form = nullptr;
            if (n == 1 && integer_tokens_ && quantized && W.cols % 32 == 0
                && dlib::gguf_blocks::integer_format(static_cast<int>(W.type)) && integer_verified(W, w))
            {
                reserve_buffer(form_, dlib::gguf_blocks::quantized_floats(W.cols));
                dlib::tt::gguf_quantize_rows(form_, x, W.cols);
                form = &form_;
            }
            product_on_device(W, w, quantized, x, y, false, form);
            rows_to_host(y, n, W.rows, Y, y_stride);
        }

        // The outcome of device_product().
        enum class placed
        {
            steady,     // computed on the device, in a time that reflects the products to come
            created,    // computed on the device after the copy of the matrix was made
            declined    // left to the processor: a matrix without a copy, for a product of few tokens
        };

        /*
            The product on the device.  A matrix without a copy, whose copy does not fit, crosses
            the bus for this product alone when it has staged_min_tokens tokens at least, and is
            declined otherwise.  Throws when the matrix cannot go to the device at all.
        */
        placed device_product(const weight_matrix& W, const float* X, long n, long x_stride, float* Y,
            long y_stride)
        {
            bool created = false;
            const copy* c = resident_copy(W, created);
            if (c)
            {
                device_gemm(W, *c->t, c->quantized, X, n, x_stride, Y, y_stride);
                return created ? placed::created : placed::steady;
            }
            if (n < staged_min_tokens) return placed::declined;
            // The matrix alone crosses the bus, in its GGUF format when the device reads it, as the
            // rows of the products do (device_gemm()).
            bool quantized = quantizable(W);
            if (copy_size(W, quantized) > max_staged_bytes) throw beyond_budget();
            if (quantized)
            {
                reserve_buffer(w_, copy_size(W, true) / sizeof(float));
                upload_blocks(W, w_);
                const int type = static_cast<int>(W.type);
                if ((d_.verified_formats.load() & (1u << type)) == 0)
                {
                    if (verify_copy(W, w_))
                        d_.verified_formats |= 1u << type;
                    else
                    {
                        faulty_format(type);
                        quantized = false;
                    }
                }
                if (quantized)
                {
                    device_gemm(W, w_, true, X, n, x_stride, Y, y_stride);
                    return placed::steady;
                }
            }
            const size_t values = static_cast<size_t>(W.rows) * static_cast<size_t>(W.cols);
            if (values * sizeof(float) > max_staged_bytes) throw beyond_budget();
            reserve_buffer(w_, values);
            dlib::alias_tensor wa(W.rows, W.cols);
            dlib::alias_tensor_instance staged = wa(w_);
#if defined(DLIB_USE_CUDA)
            if (expanded_.size() < values) expanded_.resize(values);
            expand(W, expanded_.data());
            cuda_check(cudaMemcpy(w_.device_write_only(), expanded_.data(), sizeof(float) * values,
                cudaMemcpyHostToDevice), "copy of a matrix to the device");
            // The buffer of a large matrix goes back to the system, as after a copy.
            if (expanded_.size() * sizeof(float) > upload_block_bytes) std::vector<float>().swap(expanded_);
#else
            expand(W, staged.host());
#endif
            device_gemm(W, staged, false, X, n, x_stride, Y, y_stride);
            return placed::steady;
        }

        // Whether the device computes, or still measures, the products of a shape for a class of tokens.
        bool serves_few(long rows, long cols, int tokens) const
        {
            const auto it = routes_.find(std::make_tuple(rows, cols, tokens));
            if (it == routes_.end()) return true;
            const route& r = it->second;
            return !r.failed && !r.no_room && (!r.decided || r.on_device);
        }

        static std::tuple<long, long, int> route_key(const qk_product& p)
        {
            return std::make_tuple(p.W->rows, p.W->cols, token_class(p.n_tokens));
        }

        /*
            Whether routed_here() would compute a product on the processor without measuring the
            device, were the count products of a group to reach it one by one: a shape that failed
            or lacks room on the device, or one the processor keeps, until its next check, which
            waits for a matrix the device holds.
        */
        bool left_to_host(const qk_product& p, long count) const
        {
            if (d_.forced != 0) return d_.forced < 0;
            const auto it = routes_.find(route_key(p));
            if (it == routes_.end()) return false;
            const route& r = it->second;
            const unsigned long long calls = r.calls + static_cast<unsigned long long>(count);
            if (r.failed) return true;
            if (r.no_room) return r.room_generation == d_.generation.load() && calls < r.retry_at;
            if (!r.decided || r.on_device) return false;
            return calls < r.next_check || !r.known_probe(p.W->data);
        }

        void decide(route& r, const std::tuple<long, long, int>& key)
        {
            r.decided = true;
            r.on_device = r.device < r.host;
            r.next_check = r.calls + r.interval;
            json j = json::object();
            j["rows"] = std::get<0>(key);
            j["cols"] = std::get<1>(key);
            j["tokens"] = token_class_name(std::get<2>(key));
            j["device_ms"] = r.device * 1e3;
            j["host_ms"] = r.host * 1e3;
            j["on_device"] = r.on_device;
            d_.note_route(std::to_string(std::get<0>(key)) + "x" + std::to_string(std::get<1>(key)) + "/"
                + token_class_name(std::get<2>(key)), j);
        }

        /*
            Products routed by this object (CUDA, and the host code of dlib).  Each shape is
            measured on both places: the device on two of its matrices, the processor on the
            others, or on the same ones once the device has its samples.  The shape then runs
            where it was faster, and the choice is checked again after 64 products of the
            shape, then after twice as many products at each check, up to every 65536.
        */
        void routed_here(const weight_matrix& W, const float* X, long n, long x_stride, float* Y, long y_stride,
            const std::function<void()>& host)
        {
            const std::tuple<long, long, int> key(W.rows, W.cols, token_class(n));
            route& r = routes_[key];
            ++r.calls;
            if (r.no_room && (r.room_generation != d_.generation.load() || r.calls >= r.retry_at)) r.no_room = false;
            bool on_device = false;
            bool check = false;
            if (r.failed || r.no_room || d_.forced < 0)
                on_device = false;
            else if (d_.forced > 0)
                on_device = true;
            else if (!r.decided)
                on_device = r.probe(W.data) && !(r.device_n >= samples_per_place && r.host_n < samples_per_place);
            else if (r.calls >= r.next_check && (r.on_device || r.known_probe(W.data)))
            {
                // A check of the device waits for a matrix it already holds.
                on_device = !r.on_device;
                check = true;
            }
            else
                on_device = r.on_device;

            double seconds = 0;
            bool steady = true;
            if (on_device)
            {
                const clock_type::time_point t0 = clock_type::now();
                try
                {
                    const placed p = device_product(W, X, n, x_stride, Y, y_stride);
                    if (p == placed::declined)
                    {
                        // A matrix the card does not hold, for a few tokens: the processor computes
                        // it, and the measures of the shape, which the matrices it holds give, stay.
                        host_product(host);
                        return;
                    }
                    steady = p == placed::steady;
                    r.memory_failures = 0;
                }
                catch (const beyond_budget&)
                {
                    // No room for now: the processor computes the shape until copies leave
                    // the device or a model has no more requests.
                    r.no_room = true;
                    r.room_generation = d_.generation.load();
                    r.retry_at = std::numeric_limits<unsigned long long>::max();
                    host_product(host);
                    return;
                }
                catch (const std::exception& e)
                {
                    if (lack_of_memory(e) && r.memory_failures < max_memory_failures)
                        memory_failure(r, W, e.what());
                    else
                        device_failure(r, W, e.what());
                    host_product(host);
                    return;
                }
                seconds = seconds_since(t0);
                count_device(seconds);
            }
            else
            {
                const clock_type::time_point t0 = clock_type::now();
                host();
                seconds = seconds_since(t0);
                d_.host_products++;
                d_.host_us += static_cast<unsigned long long>(seconds * 1e6);
            }

            if (r.failed || r.no_room || d_.forced != 0) return;
            if (!r.decided)
            {
                if (!on_device) add_sample(r.host, r.host_n, seconds);
                else if (steady) add_sample(r.device, r.device_n, seconds);
                if (r.device_n >= samples_per_place && r.host_n >= samples_per_place) decide(r, key);
            }
            else if (check)
            {
                if (on_device && !steady)
                {
                    r.next_check = r.calls + 1;
                    return;
                }
                const double current = r.on_device ? r.device : r.host;
                if (seconds < 0.9 * current)
                {
                    // The other place looks faster now: both are measured again.
                    r.decided = false;
                    r.device_n = r.host_n = 0;
                    r.device = r.host = 0;
                }
                else
                {
                    if (on_device) add_sample(r.device, r.device_n, seconds);
                    else add_sample(r.host, r.host_n, seconds);
                    r.interval = std::min<unsigned long long>(r.interval * 2, 65536);
                    r.next_check = r.calls + r.interval;
                }
            }
            else if (!on_device || steady)
            {
                if (on_device) add_sample(r.device, r.device_n, seconds);
                else add_sample(r.host, r.host_n, seconds);
            }
        }

        /*
            A product the device could not place for lack of memory: the processor computes the
            shape until copies leave the device, a model has no more requests, or the products
            of the shape reach a number that doubles at each such failure in a row.
        */
        void memory_failure(route& r, const weight_matrix& W, const std::string& what)
        {
            ++r.memory_failures;
            r.no_room = true;
            r.room_generation = d_.generation.load();
            r.retry_at = r.calls + (memory_retry_calls << r.memory_failures);
            d_.message(ALBIREO_LOG_INFO, "device: no memory for a product of " + std::to_string(W.rows) + "x"
                + std::to_string(W.cols) + ", the processor computes it for now (" + what + ")");
        }

        void device_failure(route& r, const weight_matrix& W, const std::string& what)
        {
            r.failed = true;
            const unsigned long long n = ++d_.failures;
            d_.message(ALBIREO_LOG_WARNING, "device: a product of " + std::to_string(W.rows) + "x"
                + std::to_string(W.cols) + " stays on the processor (" + what + ")");
            if (n >= 8 && !d_.disabled.exchange(true))
                d_.message(ALBIREO_LOG_ERROR, "device: too many failures, every product stays on the processor");
        }

#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
        /*
            Products routed by dlib: the routing of the NPU module receives each product,
            computes it on a device when it measured one faster for its shape, and otherwise
            times the processor kernels of the engine, which then run under a cpu_measure.
            Only the matrices whose copy fits in the budget are offered.
        */
        void routed_by_dlib(const weight_matrix& W, const float* X, long n, long x_stride, float* Y, long y_stride,
            const std::function<void()>& host)
        {
            const copy* c = nullptr;
            try
            {
                bool created = false;
                c = resident_copy(W, created);
            }
            catch (const std::exception& e)
            {
                d_.message(ALBIREO_LOG_WARNING, std::string("device: no copy of a matrix (") + e.what() + ")");
            }
            if (!c)
            {
                host_product(host);
                return;
            }
            const clock_type::time_point t0 = clock_type::now();
            reserve_buffer(x_, static_cast<size_t>(n) * W.cols);
            reserve_buffer(y_, static_cast<size_t>(n) * W.rows);
            dlib::alias_tensor xa(n, W.cols), ya(n, W.rows);
            dlib::alias_tensor_instance x = xa(x_);
            dlib::alias_tensor_instance y = ya(y_);
            float* xp = x.host_write_only();
            if (x_stride == W.cols)
                std::memcpy(xp, X, sizeof(float) * static_cast<size_t>(n) * W.cols);
            else
                for (long t = 0; t < n; ++t) std::memcpy(xp + t * W.cols, X + t * x_stride, sizeof(float) * W.cols);
            if (dlib::npu::gemm(0, y, 1, x, false, *c->t, true, dlib::operation_mode::CHANNEL_WISE))
            {
                rows_to_host(y, n, W.rows, Y, y_stride);
                count_device(seconds_since(t0));
                return;
            }
            dlib::npu::cpu_measure measure;
            host_product(host);
        }
#endif

        tensor_device::impl& d_;
        std::string model_;
        std::atomic<bool> busy_{false};
        std::atomic<long long> last_use_{0};
        long long reported_use_ = -1;
        // The copies made so far, which rank them, and the time of the last reading of the memory of the card.
        unsigned long long copies_made_ = 0;
        long long card_checked_ = 0;
        std::unordered_map<const uint8_t*, copy> weights_;
        // The matrices refused for lack of room, with the generation of the refusal.
        std::unordered_map<const uint8_t*, unsigned long long> refused_;
        std::map<std::tuple<long, long, int>, route> routes_;
        dlib::resizable_tensor x_, y_, w_;
        /*
            The work of the products of the longer passes on the device, the tiles of a matrix
            expanded (dlib::tt::gguf_gemm()); the float such a product in half precision sets when
            a value lies beyond the halves, and whether products ran in that arithmetic since
            take_saturation().
        */
        dlib::resizable_tensor tile_, saturated_;
        bool halves_used_ = false;
        /*
            The arithmetics the products of the longer passes of the model gave up: the halves,
            after a value beyond them or a pass that differed from the processor, and every
            arithmetic but single precision, after a pass that still differed.
        */
        bool no_halves_ = false;
        bool single_only_ = false;
        // The matrices of a call of products_on_device() whose product is launched.
        std::vector<bool> grouped_done_;
        /*
            Whether the products of a single token outside the layers, the one of the logits
            first, read the 8-bit form of their activations, as the layers of the token do
            (tensor_layer_pass), and that form.
        */
        bool integer_tokens_ = false;
        dlib::resizable_tensor form_;
        // The matrix expanded on the host before it goes to w_ (CUDA).
        std::vector<float> expanded_;
        // The layer pass of the model, which keeps copies of its keys and values.
        tensor_layer_pass* pass_ = nullptr;
        // The hybrid pass of the model, which keeps the states of its sequences.
        tensor_hybrid_pass* hybrid_ = nullptr;
        // The copies of matrices that left the device so far: a pass gathers its copies again once it moves.
        unsigned long long copies_erased_ = 0;
    };

    /*
        The layers of a dense decoder on the device of a tensor_offload (layer_pass).  The hidden
        states of the tokens of a pass stay in a tensor of the device from the first layer to the
        last, and each layer exchanges with the processor the queries, keys and values of the
        tokens and the outputs of their attention, through pinned host memory that the copies
        read and write asynchronously, in the order of the default stream of CUDA: a layer waits
        for the device once, when its queries, keys and values arrive.  The matrices are the
        copies of the offload, which the first pass makes and which stay while the model has
        requests; the norms are copied to the device at the first pass.

        The device also attends the passes the runtime gives it (begin_attention()).  It keeps
        copies of the blocks of keys and values of the pool of the runtime in pages, a page per
        block in the layout of the pool (dlib::kv_page_layout), and knows of each copy the epoch
        of its block and the rows it holds.  Before a pass, a block the pass reads whose copy
        lacks rows crosses whole from the pool; the layers of the pass then run without an
        exchange with the processor, their keys and values going into the pages; at the end of
        the pass, the rows of its tokens cross to the host in one copy and go into the blocks of
        the pool.  The pages take room in the budget of the copies and grow as the passes need
        them, the page of the block least recently read going to another block; an idle model
        gives them back with its matrices.
    */
    class tensor_layer_pass : public layer_pass
    {
    public:
        tensor_layer_pass(tensor_offload& o, const dense_model& m) : o_(o), m_(m)
        {
            const long hd = m.head_dim;
            attends_ = m.attention && m.n_heads > 0 && m.n_kv_heads > 0 && m.n_heads % m.n_kv_heads == 0
                && (hd == 32 || hd == 64 || hd == 96 || hd == 128 || hd == 256)
                && m.q_dim == m.n_heads * hd && m.kv_dim == m.n_kv_heads * hd
                && m.rope_dims > 0 && m.rope_dims <= hd && m.rope_dims % 2 == 0;
            // make_room() reaches the pages of an idle model through its offload, under this lock.
            std::lock_guard<std::mutex> lock(o_.d_.registry_m);
            o_.pass_ = this;
        }

        ~tensor_layer_pass() override
        {
            std::lock_guard<std::mutex> lock(o_.d_.registry_m);
            o_.pass_ = nullptr;
            // The pages go with their tensor; their room returns to the budget.
            if (reserved_ > 0) release_room();
        }

        bool begin(const float* x, long n) override
        {
            auto& d = o_.d_;
            o_.last_use_ = now_ns();
            attending_ = false;
            if (n <= 0 || n < d.min_tokens || d.disabled.load() || !d.bind_thread()) return false;
            // The copies of the previous pass may leave the card before gather_copies() takes them again.
            o_.check_card();
            // Once the copies exceed the card, a generated token waits for the extended memory.
            if (n < qk_float_product_tokens && d.resident.load(std::memory_order_relaxed) > d.card_bytes) return false;
            try
            {
                if (!gather_copies()) return false;
                if (norms_.empty()) copy_norms();
                const long d_model = m_.d_model;
                const size_t rows = static_cast<size_t>(n);
                tensor_offload::reserve_buffer(x_, rows * d_model);
                tensor_offload::reserve_buffer(xn_, rows * d_model);
                tensor_offload::reserve_buffer(tmp_, rows * d_model);
                tensor_offload::reserve_buffer(qkv_, rows * (m_.q_dim + 2 * m_.kv_dim));
                tensor_offload::reserve_buffer(ctx_, rows * m_.q_dim);
                tensor_offload::reserve_buffer(gate_, rows * m_.d_ffn);
                tensor_offload::reserve_buffer(up_, rows * m_.d_ffn);
                // The 8-bit form of the widest row a token gives to its products.
                if (n == 1)
                    tensor_offload::reserve_buffer(form_, dlib::gguf_blocks::quantized_floats(
                        std::max(d_model, std::max(m_.q_dim, m_.d_ffn))));
                // The tiles of the expansions of the larger passes, so that no layer allocates.
                if (n >= expanded_product_tokens)
                {
                    size_t tile_values = 0;
                    for (const dense_layer& L : m_.layers)
                        for (const weight_matrix* W : { &L.wq, &L.wk, &L.wv, &L.wo, &L.w_gate, &L.w_up, &L.w_down })
                            tile_values = std::max(tile_values, tensor_offload::tile_values(*W, n));
                    tensor_offload::reserve_buffer(o_.tile_, tile_values);
                    if (!m_.layers.empty())
                    {
                        const dense_layer& L = m_.layers[0];
                        o_.choose_precision_among(n, { { &L.wq, copies_[0] }, { &L.wk, copies_[1] },
                            { &L.wv, copies_[2] }, { &L.wo, copies_[3] }, { &L.w_gate, copies_[4] },
                            { &L.w_up, copies_[5] }, { &L.w_down, copies_[6] } });
                    }
                }
                n_ = n;
                pending_ = false;
                rows_ = false;
                token_timed_ = false;
                token_start_ = std::chrono::steady_clock::now();
                dlib::device_scope pin({ &x_ });
                dlib::alias_tensor_instance states = view(x_, n_, d_model);
                upload(states, x, rows * d_model);
            }
            catch (const std::exception& e)
            {
                settle();
                // No room on the device for now: the processor computes the pass.
                if (lack_of_memory(e)) return false;
                throw device_failure(e.what(), false);
            }
            ++d.layer_passes;
            d.layer_pass_tokens += static_cast<unsigned long long>(n);
            return true;
        }

        void attention_inputs(long layer, float* q, float* k, float* v) override
        {
            guarded([&]() {
                const long qd = m_.q_dim, kvd = m_.kv_dim;
                dlib::device_scope pin({ &x_, &xn_, &tmp_, &qkv_, &o_.tile_, &o_.saturated_ });
                // The processor attends: it adds the biases of the model itself.
                project(layer, pending_, false, false);
                pending_ = false;
                const size_t qn = static_cast<size_t>(n_ * qd), kn = static_cast<size_t>(n_ * kvd);
                const float* all = download(view(qkv_, n_, qd + 2 * kvd), qn + 2 * kn);
                std::memcpy(q, all, sizeof(float) * qn);
                std::memcpy(k, all + qn, sizeof(float) * kn);
                std::memcpy(v, all + qn + kn, sizeof(float) * kn);
            });
        }

        void attention_output(long layer, const float* ctx) override
        {
            guarded([&]() {
                dlib::device_scope pin({ &x_, &xn_, &ctx_, &tmp_, &gate_, &up_, &o_.tile_, &o_.saturated_ });
                dlib::alias_tensor_instance attended = view(ctx_, n_, m_.q_dim);
                upload(attended, ctx, static_cast<size_t>(n_ * m_.q_dim));
                finish(layer, false);
                pending_ = true;
            });
        }

        bool attends() const override
        {
            return attends_ && allowed_;
        }

        void allow_attention(bool on) override
        {
            allowed_ = on;
            if (on) long_allowed_ = true;
            // The copies of the keys and values serve the attention of the device alone.
            if (!on) release_pages();
        }

        bool attends_many() const override
        {
            return attends_ && allowed_ && long_allowed_;
        }

        void allow_long_attention(bool on) override
        {
            long_allowed_ = on;
            if (!on)
            {
                // The work of that attention goes without waiting for the device, which no pass uses now.
                dlib::resizable_tensor gone;
                attention_work_.swap(gone);
            }
        }

        bool retreat() override
        {
            return o_.retreat_precision("a pass of '" + o_.model() + "' differed from the processor", true);
        }

        void probing(bool on) override
        {
            probing_ = on;
            // The tokens of a probe belong to no answer.
            previous_timed_ = false;
        }

        bool integer_tokens() const override
        {
            return !options_tried_ ? integer_wanted() : way_.integer;
        }

        bool leave_token_option(std::string& left) override
        {
            if (!options_tried_) return false;
            if (way_.integer)
            {
                set_integer(false);
                integer_settled_ = true;
                left = "the products of a token reading floats again";
                o_.d_.message(ALBIREO_LOG_WARNING, "device: the products of a token of '" + o_.model()
                    + "' read floats again (its tokens differed from the processor)");
            }
            else if (way_.graphs)
            {
                leave_graphs("its tokens differed from the processor", ALBIREO_LOG_WARNING);
                left = "the launches of a token going one by one again";
            }
            else
            {
                return false;
            }
            restart_trial();
            return true;
        }

        bool begin_attention(const attention_plan& plan) override
        {
            attending_ = false;
            rows_ = false;
            if (!attends() || n_ <= 0 || !plan.pool) return false;
            // A longer pass is attended over the consecutive tokens of one sequence.
            const bool together = n_ > few_attention_tokens;
            if (together && (!attends_many() || plan.segments.size() != 1)) return false;
            const kv_pool& pool = *plan.pool;
            if (pool.layers() != static_cast<long>(m_.layers.size()) || pool.kv_heads() != m_.n_kv_heads
                || pool.head_dim() != m_.head_dim || static_cast<long>(plan.positions.size()) != n_)
                return false;
            dlib::kv_page_layout layout;
            layout.layers = pool.layers();
            layout.heads = pool.kv_heads();
            layout.head_dim = pool.head_dim();
            layout.block_positions = pool.block_positions();
            layout.q8 = pool.format() == kv_format::q8;
            if (!layout.valid() || layout.page_bytes() != pool.block_bytes()) return false;
            bool taken = false;
            try
            {
                taken = (!together || plan_rows(plan, layout)) && prepare(plan, layout);
            }
            catch (const std::exception& e)
            {
                settle();
                if (lack_of_memory(e)) return false;
                throw device_failure(e.what(), false);
            }
            if (!taken) return false;
            attending_ = true;
            rows_ = together;
            ++o_.d_.attention_passes;
            return true;
        }

        void attend(long layer) override
        {
            guarded([&]() {
                const long qd = m_.q_dim, kvd = m_.kv_dim, H = m_.n_heads, KVH = m_.n_kv_heads, hd = m_.head_dim;
                const dense_layer& L = m_.layers[static_cast<size_t>(layer)];
                dlib::device_scope pin({ &x_, &xn_, &qkv_, &ctx_, &tmp_, &gate_, &up_, &o_.tile_, &o_.saturated_ });
                dlib::device_scope pin_pages({ &pages_, &plan_, &attention_work_, &form_ });
                dlib::alias_tensor_instance q = view(qkv_, n_, qd);
                dlib::alias_tensor_instance k = view(qkv_, n_, kvd, n_ * qd);
                dlib::alias_tensor_instance v = view(qkv_, n_, kvd, n_ * (qd + kvd));
                const size_t at = 5 * static_cast<size_t>(layer);
                const long T = n_;
                dlib::alias_tensor_instance slots = view(plan_, T, 1);
                dlib::alias_tensor_instance tokens = view(plan_, 2 * T, 1, T);
                dlib::alias_tensor_instance angles = view(plan_, T, m_.rope_dims, 3 * T);
                dlib::alias_tensor_instance tables = view(plan_, table_entries_, 1, 3 * T + T * m_.rope_dims);
                dlib::alias_tensor_instance attended = view(ctx_, n_, qd);
                /*
                    The layer in three sequences of launches.  The first and the last pass the same
                    arguments from a token to the next, and a graph of the device replays each of
                    them for a single token (launch_graphs()); the attention reads more positions at
                    every token and is launched between them.  The sequences change nothing but
                    tensors: the state of the pass changes around them.
                */
                const bool sum = pending_;
                // A single token multiplies in whole numbers when the model does (way_).
                const bool integer = single_token() && way_.integer;
                auto first = [&]() {
                    project(layer, sum, true, integer);
                    if (L.q_norm)
                    {
                        dlib::tt::rms_norm_rows(q, q, extras_[at + 3], m_.rms_eps);
                        dlib::tt::rms_norm_rows(k, k, extras_[at + 4], m_.rms_eps);
                    }
                    dlib::tt::rope_rows(q, H, k, KVH, angles, hd, m_.rope_dims, m_.neox);
                    dlib::tt::paged_kv_store(pages_, layout_, layer, k, v, slots);
                };
                auto attention = [&]() {
                    if (rows_)
                    {
                        dlib::alias_tensor_instance work = view(attention_work_, static_cast<long>(work_values_), 1);
                        dlib::tt::paged_attention_rows(attended, q, H, m_.attention_scale, pages_, layout_, layer,
                            tables, first_entry_, first_position_, work);
                    }
                    else
                    {
                        dlib::tt::paged_attention(attended, q, H, m_.attention_scale, pages_, layout_, layer, tokens,
                            tables, span_);
                    }
                };
                auto last = [&]() { finish(layer, integer); };
                if (launch_graphs(layer))
                {
                    graphs_.run(2 * static_cast<size_t>(layer), first_signature(layer, sum, integer), first);
                    graphs_.direct(attention);
                    graphs_.run(2 * static_cast<size_t>(layer) + 1, last_signature(layer, integer), last);
                }
                else
                {
                    first();
                    attention();
                    last();
                }
                pending_ = true;
            });
        }

        void truncated(const kv_pool& pool, int block, long row) override
        {
            if (pool.id() != mirrored_pool_) return;
            auto it = entries_.find(block);
            if (it != entries_.end()) it->second.rows = std::min(it->second.rows, std::max(0L, row));
        }

        void end(const std::vector<long>& rows, float* x) override
        {
            guarded([&]() {
                const long d = m_.d_model;
                dlib::device_scope pin({ &x_, &tmp_, &pages_, &plan_, &gathered_ });
                if (pending_)
                {
                    // The sum that ends the last layer, which no normalization follows on the device.
                    dlib::alias_tensor_instance states = view(x_, n_, d);
                    dlib::alias_tensor_instance last = view(tmp_, n_, d);
                    dlib::tt::add(1, states, m_.residual_scale, last);
                    pending_ = false;
                }
                const uint8_t* written = attending_ ? gather_written() : nullptr;
                if (rows.size() == 1)
                {
                    // The row of the next token of a single sequence, the usual case.
                    const long r = rows[0];
                    const float* row = download(view(x_, 1, d, r * d), static_cast<size_t>(d));
                    std::memcpy(x + r * d, row, sizeof(float) * static_cast<size_t>(d));
                }
                else if (!rows.empty())
                {
                    const float* all = download(view(x_, n_, d), static_cast<size_t>(n_ * d));
                    for (long r : rows) std::memcpy(x + r * d, all + r * d, sizeof(float) * static_cast<size_t>(d));
                }
#if defined(DLIB_USE_CUDA)
                else
                {
                    // A pass without logits, a part of a prompt, ends once the device has computed it,
                    // so that a failure of the device belongs to the pass that met it.
                    if (graphs_.enabled()) graphs_.wait();
                    cuda_check(cudaStreamSynchronize(0), "computation of a layer on the device");
                }
#endif
                /*
                    A value beyond the halves leaves the products of the pass without meaning: the
                    processor computes the pass again, and the passes to come leave the halves.
                */
                if (o_.take_saturation())
                {
                    o_.leave_halves();
                    throw device_failure("a value of the pass lies beyond the half precision of its products", false,
                        true);
                }
                // The copies of the rows crossed with the hidden states, which the device waited for.
                if (written) scatter_written(written);
            });
            // A pass of another kind, or a probe, separates the tokens of two answers.
            if (token_timed_ && !probing_) token_done();
            else previous_timed_ = false;
            attending_ = false;
            n_ = 0;
        }

        long min_tokens() const override
        {
            return std::max<long>(1, o_.d_.min_tokens);
        }

        long tiled_tokens() const override
        {
            return expanded_product_tokens;
        }

        bool timed() const override
        {
            return o_.d_.forced == 0 && o_.d_.timed_passes;
        }

        void report(bool ok, const std::string& detail) override
        {
            if (ok && attends_many())
                o_.d_.message(ALBIREO_LOG_INFO, "device: the layers of '" + o_.model() + "' run on the device, which "
                    "attends the tokens of every pass itself, from its copies of the keys and values: those of the "
                    "generation one by one, those of the longer passes together (" + detail + ")");
            else if (ok && attends())
                o_.d_.message(ALBIREO_LOG_INFO, "device: the layers of '" + o_.model() + "' run on the device, which "
                    "attends the tokens of the generation itself, from its copies of the keys and values, and "
                    "exchanges the inputs and outputs of the attention of the longer passes with the processor once "
                    "per layer (" + detail + ")");
            else if (ok)
                o_.d_.message(ALBIREO_LOG_INFO, "device: the layers of '" + o_.model() + "' run on the device, which "
                    "exchanges the inputs and outputs of the attention with the processor once per layer (" + detail
                    + ")");
            else
                o_.d_.message(ALBIREO_LOG_WARNING, "device: the layers of '" + o_.model() + "' return to the "
                    "processor, which hands their products to the device one by one (" + detail + ")");
        }

        // The bytes of the budget the pages hold.
        size_t page_room() const
        {
            return reserved_;
        }

        // Frees the pages and returns the bytes of the budget they held; the copies of the blocks are forgotten.
        size_t release_pages()
        {
            const size_t freed = reserved_;
            {
                // The tensor goes without waiting for the device, which no pass uses between two passes.
                dlib::resizable_tensor gone;
                pages_.swap(gone);
            }
            capacity_ = 0;
            entries_.clear();
            free_pages_.clear();
            mirrored_pool_ = 0;
            if (freed > 0) release_room();
            return freed;
        }

    private:
        /*
            The copies of the seven matrices of every layer, made when they are missing; false when
            one of them lacks room.  The copies of a model leave the device between two passes only,
            for another model or for a card that lacks memory (tensor_offload::check_card(), which
            begin() calls before this function), and never for the copies of their own model:
            gathered again at each pass, the pointers stay valid for the pass.
        */
        bool gather_copies()
        {
            copies_.clear();
            for (const dense_layer& L : m_.layers)
                for (const weight_matrix* W : { &L.wq, &L.wk, &L.wv, &L.wo, &L.w_gate, &L.w_up, &L.w_down })
                {
                    bool created = false;
                    const tensor_offload::copy* c = o_.resident_copy(*W, created);
                    if (!c) return false;
                    copies_.push_back(c);
                }
            return true;
        }

        // Copies a vector of the model to a tensor of one row, or leaves the tensor empty without one.
        static void copy_vector(dlib::resizable_tensor& t, const float* values, long count)
        {
            if (!values) return;
            t.set_size(1, count);
            std::memcpy(t.host_write_only(), values, sizeof(float) * static_cast<size_t>(count));
        }

        /*
            The norms of the blocks, and for the attention of the device the biases of the
            queries, keys and values and the norms of the queries and keys, five tensors per
            layer, empty when the model lacks them.
        */
        void copy_norms()
        {
            const long d = m_.d_model;
            std::vector<dlib::resizable_tensor> norms(2 * m_.layers.size());
            std::vector<dlib::resizable_tensor> extras(5 * m_.layers.size());
            for (size_t i = 0; i < m_.layers.size(); ++i)
            {
                const dense_layer& L = m_.layers[i];
                copy_vector(norms[2 * i], L.attn_norm, d);
                copy_vector(norms[2 * i + 1], L.ffn_norm, d);
                if (!attends_) continue;
                copy_vector(extras[5 * i], L.bq, m_.q_dim);
                copy_vector(extras[5 * i + 1], L.bk, m_.kv_dim);
                copy_vector(extras[5 * i + 2], L.bv, m_.kv_dim);
                copy_vector(extras[5 * i + 3], L.q_norm, m_.head_dim);
                copy_vector(extras[5 * i + 4], L.k_norm, m_.head_dim);
            }
            norms_.swap(norms);
            extras_.swap(extras);
        }

        /*
            The queries, keys and values of the tokens of the pass for layer, into qkv_.  sum tells
            that the output of the previous layer still joins the hidden states (pending_, which
            the caller clears), biased that the products take the biases of the model, integer
            that the single token of the pass multiplies in whole numbers over the 8-bit form of
            its normalized state.
        */
        void project(long layer, bool sum, bool biased, bool integer)
        {
            const long d = m_.d_model, qd = m_.q_dim, kvd = m_.kv_dim;
            const dense_layer& L = m_.layers[static_cast<size_t>(layer)];
            const tensor_offload::copy* const* c = &copies_[static_cast<size_t>(layer) * 7];
            dlib::alias_tensor_instance x = view(x_, n_, d);
            dlib::alias_tensor_instance xn = view(xn_, n_, d);
            const dlib::tensor& norm = norms_[2 * static_cast<size_t>(layer)];
            if (sum)
            {
                // The sum that ends the previous layer, with the normalization that starts this one.
                dlib::alias_tensor_instance last = view(tmp_, n_, d);
                dlib::tt::add_rms_norm_rows(xn, x, last, m_.residual_scale, norm, m_.rms_eps);
            }
            else
            {
                dlib::tt::rms_norm_rows(xn, x, norm, m_.rms_eps);
            }
            dlib::alias_tensor_instance qv = view(qkv_, n_, qd);
            dlib::alias_tensor_instance kv = view(qkv_, n_, kvd, n_ * qd);
            dlib::alias_tensor_instance vv = view(qkv_, n_, kvd, n_ * (qd + kvd));
            const weight_matrix* matrices[3] = { &L.wq, &L.wk, &L.wv };
            dlib::tensor* products[3] = { &qv, &kv, &vv };
            const size_t at = 5 * static_cast<size_t>(layer);
            const dlib::tensor* biases[3] = { &extras_[at], &extras_[at + 1], &extras_[at + 2] };
            const bool reads = integer && (tensor_offload::reads_form(L.wq, *c[0])
                || tensor_offload::reads_form(L.wk, *c[1]) || tensor_offload::reads_form(L.wv, *c[2]));
            o_.products_on_device(matrices, c, products, 3, xn, true, biased && L.bq ? biases : nullptr,
                reads ? form_of(xn, d) : nullptr);
        }

        // The 8-bit form of the single row x of cols values, in form_ (dlib::tt::gguf_quantize_rows()).
        const dlib::tensor* form_of(const dlib::tensor& x, long cols)
        {
            dlib::tt::gguf_quantize_rows(form_, x, cols);
            return &form_;
        }

        /*
            True for a pass of a single token that the device attends: the token of a generation,
            whose layers take the way of the model (way_), which the first such token sets
            (try_options()), and whose time the trial of the ways counts (token_done()).
        */
        bool single_token()
        {
            if (n_ != 1 || rows_ || !attending_) return false;
            token_timed_ = true;
            if (!options_tried_) try_options();
            return true;
        }

        /*
            True when the layer of the single token of the pass goes to the device as graphs of
            launches: the model uses them, and every matrix of the layer keeps its GGUF format,
            so that each launch of the layer is one a graph records (dlib::tt::gguf_launch_graphs).
        */
        bool launch_graphs(long layer)
        {
            if (!single_token() || !way_.graphs || !graphs_.enabled()) return false;
            const tensor_offload::copy* const* c = &copies_[static_cast<size_t>(layer) * 7];
            for (int i = 0; i < 7; ++i)
                if (!c[i]->quantized) return false;
            return true;
        }

        static std::string setting(const char* name)
        {
            const char* asked = std::getenv(name);
            return asked ? asked : "";
        }

        /*
            Whether the tokens of the model may multiply in whole numbers: unless
            ALBIREO_INTEGER_PRODUCTS is "off", on a card of CUDA, whose kernels multiply them, and
            through the host code of dlib, which the tests compare with them.  The engine of
            OpenVINO multiplies the tokens on the processor, in floats.
        */
        static bool integer_wanted()
        {
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
            return false;
#else
            return setting("ALBIREO_INTEGER_PRODUCTS") != "off";
#endif
        }

        void set_integer(bool on)
        {
            way_.integer = on;
            // The product of the logits of a token follows its layers.
            o_.integer_tokens_ = on;
        }

        /*
            Sets the way of the tokens the device attends, at the first of them: their launches
            replayed as graphs unless ALBIREO_LAUNCH_GRAPHS is "off" or the device records none,
            their products in whole numbers over activations in 8 bits unless
            ALBIREO_INTEGER_PRODUCTS is "off" or no matrix of the layers has such products.  "on"
            keeps an option without timing it against the other way.
        */
        void try_options()
        {
            options_tried_ = true;
            const std::string graphs = setting("ALBIREO_LAUNCH_GRAPHS");
            way_.graphs = false;
            if (graphs != "off")
            {
                graphs_.set_slots(2 * m_.layers.size());
                graphs_.enable(true);
                way_.graphs = graphs_.enabled();
                const std::string why = graphs_.failure();
                if (!way_.graphs && !why.empty())
                    o_.d_.message(ALBIREO_LOG_INFO, "device: the launches of a token of '" + o_.model()
                        + "' go one by one (" + why + ")");
            }
            graphs_settled_ = !way_.graphs || graphs == "on";
            /*
                The products in whole numbers: some matrix of the layers must have them, and the
                device must compute each of their formats as the processor does.
            */
            bool integer = false, verified = true;
            if (integer_wanted())
                for (size_t i = 0; i < m_.layers.size() && verified; ++i)
                {
                    const dense_layer& L = m_.layers[i];
                    const weight_matrix* W[7] = { &L.wq, &L.wk, &L.wv, &L.wo, &L.w_gate, &L.w_up, &L.w_down };
                    for (int j = 0; j < 7 && verified; ++j)
                    {
                        const tensor_offload::copy& c = *copies_[7 * i + static_cast<size_t>(j)];
                        if (!tensor_offload::reads_form(*W[j], c)) continue;
                        integer = true;
                        verified = o_.integer_verified(*W[j], *c.t);
                    }
                }
            integer = integer && verified;
            set_integer(integer);
            integer_settled_ = !integer || setting("ALBIREO_INTEGER_PRODUCTS") == "on";
            restart_trial();
        }

        void leave_graphs(const std::string& why, int level)
        {
            way_.graphs = false;
            graphs_settled_ = true;
            graphs_.enable(false);
            o_.d_.message(level, "device: the launches of a token of '" + o_.model() + "' go one by one again ("
                + why + ")");
        }

        void restart_trial()
        {
            trial_ = trial_stage::waiting;
            samples_.clear();
            trial_tokens_ = 0;
            previous_timed_ = false;
            compared_products_ = compared_launches_ = false;
        }

        /*
            Counts a token the device attended in the trial of the ways of computing a token.  A
            sample is the time from the start of the previous token to the start of this one,
            within one answer: the layers, the logits and everything else a token costs.  Each
            way lets launch_settle_tokens tokens go by, then keeps the median of
            launch_timed_tokens samples.  The products come first: in whole numbers, then in
            floats, the faster ones staying.  The launches follow: replayed as graphs, which the
            products were timed with, then one by one.  The products in whole numbers must take
            less than launch_graph_gain of the time of the floats to be kept, and the launches one
            by one less than launch_graph_gain of the time of the graphs: the floats and the graphs
            are the ways that need no proof, the graphs sparing the launches of every operation.
        */
        void token_done()
        {
            const std::string failure = graphs_.failure();
            if (!failure.empty() && way_.graphs)
            {
                leave_graphs(failure, ALBIREO_LOG_WARNING);
                restart_trial();
            }
            if (trial_ == trial_stage::done) return;
            if (trial_ == trial_stage::waiting)
            {
                if (way_.integer && !integer_settled_) trial_ = trial_stage::integer;
                else if (way_.graphs && !graphs_settled_) trial_ = trial_stage::graphs;
                else
                {
                    conclude();
                    return;
                }
            }
            const bool follows = previous_timed_;
            const double seconds = std::chrono::duration<double>(token_start_ - previous_start_).count();
            previous_timed_ = true;
            previous_start_ = token_start_;
            if (!follows || seconds > token_interval_limit) return;
            if (++trial_tokens_ <= launch_settle_tokens) return;
            samples_.push_back(seconds);
            if (static_cast<int>(samples_.size()) < launch_timed_tokens) return;
            std::sort(samples_.begin(), samples_.end());
            const double median = samples_[samples_.size() / 2];
            samples_.clear();
            trial_tokens_ = 0;
            switch (trial_)
            {
            case trial_stage::integer:
                integer_seconds_ = median;
                set_integer(false);
                trial_ = trial_stage::floats;
                break;
            case trial_stage::floats:
                float_seconds_ = median;
                compared_products_ = true;
                set_integer(integer_seconds_ < launch_graph_gain * float_seconds_);
                integer_settled_ = true;
                if (way_.graphs && !graphs_settled_)
                {
                    // The graphs replayed the tokens of both products: their time is the one of the products kept.
                    graph_seconds_ = way_.integer ? integer_seconds_ : float_seconds_;
                    way_.graphs = false;
                    trial_ = trial_stage::direct;
                }
                else
                {
                    conclude();
                }
                break;
            case trial_stage::graphs:
                graph_seconds_ = median;
                // The graphs stay recorded while the launches one by one are timed.
                way_.graphs = false;
                trial_ = trial_stage::direct;
                break;
            case trial_stage::direct:
                direct_seconds_ = median;
                compared_launches_ = true;
                graphs_settled_ = true;
                way_.graphs = !(direct_seconds_ < launch_graph_gain * graph_seconds_);
                if (!way_.graphs) graphs_.enable(false);
                conclude();
                break;
            default:
                break;
            }
        }

        // Ends the trial and tells the way kept, with the times of the ways it was compared with.
        void conclude()
        {
            trial_ = trial_stage::done;
            auto ms = [](double seconds) {
                char text[32];
                std::snprintf(text, sizeof(text), "%.2f ms", seconds * 1e3);
                return std::string(text);
            };
            std::string text = "device: the layers of a token of '" + o_.model() + "' multiply "
                + (way_.integer ? "in whole numbers over activations in 8 bits" : "in floats") + " and are launched "
                + (way_.graphs ? "as graphs of the device" : "one by one");
            if (compared_products_ || compared_launches_)
            {
                double kept = compared_launches_ ? (way_.graphs ? graph_seconds_ : direct_seconds_)
                    : (way_.integer ? integer_seconds_ : float_seconds_);
                text += ": a token every " + ms(kept);
                std::string others;
                if (compared_products_)
                    others = ms(way_.integer ? float_seconds_ : integer_seconds_) + " with "
                        + (way_.integer ? "the products of floats" : "the products in whole numbers");
                if (compared_launches_)
                    others += (others.empty() ? "" : " and ") + ms(way_.graphs ? direct_seconds_ : graph_seconds_)
                        + " with " + (way_.graphs ? "the launches one by one" : "the graphs of the device");
                text += ", against " + others;
            }
            o_.d_.message(ALBIREO_LOG_INFO, text);
        }

        static void mix(unsigned long long& h, unsigned long long v)
        {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }

        /*
            The signatures of the two sequences of a layer that graphs replay: the addresses on
            the device of the tensors they use and the numbers they pass.  A buffer that grew, a
            copy of a matrix that left the card and returned, or other pages give other
            signatures, and the sequences are recorded again.
        */
        unsigned long long first_signature(long layer, bool sum, bool integer)
        {
#if defined(DLIB_USE_CUDA)
            unsigned long long h = sum ? 1 : 2;
            mix(h, integer ? reinterpret_cast<uintptr_t>(form_.device()) : 0);
            mix(h, static_cast<unsigned long long>(n_));
            mix(h, static_cast<unsigned long long>(layer));
            for (dlib::resizable_tensor* t : { &x_, &xn_, &tmp_, &qkv_, &plan_, &pages_ })
                mix(h, reinterpret_cast<uintptr_t>(t->device()));
            const dlib::tensor& norm = norms_[2 * static_cast<size_t>(layer)];
            mix(h, reinterpret_cast<uintptr_t>(norm.device()));
            for (size_t i = 0; i < 5; ++i)
            {
                const dlib::tensor& e = extras_[5 * static_cast<size_t>(layer) + i];
                mix(h, e.size() ? reinterpret_cast<uintptr_t>(e.device()) : 0);
            }
            const tensor_offload::copy* const* c = &copies_[static_cast<size_t>(layer) * 7];
            for (int i = 0; i < 3; ++i)
                mix(h, reinterpret_cast<uintptr_t>(static_cast<const dlib::tensor&>(*c[i]->t).device()));
            mix(h, mirrored_pool_);
            mix(h, layout_.q8 ? 1 : 0);
            mix(h, static_cast<unsigned long long>(layout_.block_positions));
            return h;
#else
            (void)layer;
            return (sum ? 1 : 2) + (integer ? 4 : 0);
#endif
        }

        unsigned long long last_signature(long layer, bool integer)
        {
#if defined(DLIB_USE_CUDA)
            unsigned long long h = 3;
            mix(h, integer ? reinterpret_cast<uintptr_t>(form_.device()) : 0);
            mix(h, static_cast<unsigned long long>(n_));
            mix(h, static_cast<unsigned long long>(layer));
            for (dlib::resizable_tensor* t : { &x_, &xn_, &tmp_, &ctx_, &gate_, &up_ })
                mix(h, reinterpret_cast<uintptr_t>(t->device()));
            const dlib::tensor& norm = norms_[2 * static_cast<size_t>(layer) + 1];
            mix(h, reinterpret_cast<uintptr_t>(norm.device()));
            const tensor_offload::copy* const* c = &copies_[static_cast<size_t>(layer) * 7];
            for (int i = 3; i < 7; ++i)
                mix(h, reinterpret_cast<uintptr_t>(static_cast<const dlib::tensor&>(*c[i]->t).device()));
            return h;
#else
            (void)layer;
            return integer ? 7 : 3;
#endif
        }

        /*
            The projection of the outputs of the attention in ctx_ with its residual sum, then the
            feed-forward block, whose output stays in tmp_ for the sum that the next normalization
            or the end of the pass makes (pending_, which the caller sets).  With integer, the
            products of the single token of the pass read the 8-bit forms of their rows.
        */
        void finish(long layer, bool integer)
        {
            const long d = m_.d_model, qd = m_.q_dim, df = m_.d_ffn;
            const dense_layer& L = m_.layers[static_cast<size_t>(layer)];
            const tensor_offload::copy* const* c = &copies_[static_cast<size_t>(layer) * 7];
            dlib::alias_tensor_instance x = view(x_, n_, d);
            dlib::alias_tensor_instance xn = view(xn_, n_, d);
            dlib::alias_tensor_instance tmp = view(tmp_, n_, d);
            dlib::alias_tensor_instance attended = view(ctx_, n_, qd);
            o_.product_on_device(L.wo, *c[3]->t, c[3]->quantized, attended, tmp, true,
                integer && tensor_offload::reads_form(L.wo, *c[3]) ? form_of(attended, qd) : nullptr);
            dlib::tt::add_rms_norm_rows(xn, x, tmp, m_.residual_scale, norms_[2 * static_cast<size_t>(layer) + 1],
                m_.rms_eps);
            dlib::alias_tensor_instance gate = view(gate_, n_, df);
            dlib::alias_tensor_instance up = view(up_, n_, df);
            const bool gated = integer && (tensor_offload::reads_form(L.w_gate, *c[4])
                || tensor_offload::reads_form(L.w_up, *c[5]));
            o_.gated_product_on_device(L.w_gate, *c[4], L.w_up, *c[5], xn, gate, up, true,
                gated ? form_of(xn, d) : nullptr);
            o_.product_on_device(L.w_down, *c[6]->t, c[6]->quantized, gate, tmp, true,
                integer && tensor_offload::reads_form(L.w_down, *c[6]) ? form_of(gate, df) : nullptr);
        }

        /*
            The work of the attention of a longer pass, whose tokens must be consecutive positions
            of one sequence: room for the keys and values of the positions the pass attends and
            for the queries, outputs and scores of a run of its tokens, as many as
            attention_work_bytes holds (dlib::tt::paged_attention_rows()); false when the tokens
            do not follow one another or when that room does not hold one of them.
        */
        bool plan_rows(const attention_plan& plan, const dlib::kv_page_layout& layout)
        {
            const long T = n_;
            if (static_cast<long>(plan.positions.size()) != T || static_cast<long>(plan.firsts.size()) != T || T < 2)
                return false;
            const long first = plan.positions[0];
            for (long t = 0; t < T; ++t)
                if (plan.positions[static_cast<size_t>(t)] != first + t
                    || plan.firsts[static_cast<size_t>(t)] != plan.firsts[0])
                    return false;
            if (first < 0 || plan.firsts[0] < 0) return false;
            const size_t limit = attention_work_bytes / sizeof(float);
            const size_t least = dlib::tt::paged_attention_rows_scratch(T, m_.n_heads, layout, first, 1);
            const size_t per_token = dlib::tt::paged_attention_rows_scratch(T, m_.n_heads, layout, first, 2) - least;
            if (least > limit)
            {
                if (!told_work_)
                    o_.d_.message(ALBIREO_LOG_INFO, "device: the keys and values of the " + std::to_string(first + T)
                        + " positions a pass of '" + o_.model() + "' attends take more than the "
                        + megabytes(attention_work_bytes) + " of the work of the attention of the device: the "
                        "processor attends the longer passes at these positions");
                told_work_ = true;
                return false;
            }
            const long run = static_cast<long>(std::min<size_t>(static_cast<size_t>(T),
                1 + (limit - least) / per_token));
            work_values_ = least + static_cast<size_t>(run - 1) * per_token;
            tensor_offload::reserve_buffer(attention_work_, work_values_);
            first_entry_ = plan.firsts[0];
            first_position_ = first;
            return true;
        }

        /*
            Gives the blocks of the pass their pages, copies the blocks whose pages lack rows the
            pass reads, and the tokens of the pass to the device; false when the pages cannot hold
            the blocks of the pass.
        */
        bool prepare(const attention_plan& plan, const dlib::kv_page_layout& layout)
        {
            const kv_pool& pool = *plan.pool;
            const long B = layout.block_positions;
            const long T = n_;
            const long R = m_.rope_dims;
            if (static_cast<long>(plan.firsts.size()) != T || static_cast<long>(plan.angles.size()) != T * R
                || plan.blocks.empty())
                return false;
            if (pool.id() != mirrored_pool_ || layout.q8 != layout_.q8 || layout.page_bytes() != layout_.page_bytes()
                || B != layout_.block_positions)
            {
                // Another pool: its blocks have other numbers, and pages of another size are made again.
                if (layout.page_bytes() != layout_.page_bytes()) release_pages();
                entries_.clear();
                free_pages_.clear();
                for (long p = capacity_; p-- > 0;) free_pages_.push_back(p);
                mirrored_pool_ = pool.id();
                layout_ = layout;
            }
            ++clock_;

            // The rows each block of the pass must hold before the pass, a block shared by
            // segments needing the most of them.
            needed_.clear();
            for (const attention_plan::segment& s : plan.segments)
            {
                const long blocks = (s.length + s.count + B - 1) / B;
                if (s.first < 0 || s.first + blocks > static_cast<long>(plan.blocks.size())) return false;
                for (long i = 0; i < blocks; ++i)
                    needed_.push_back(std::make_pair(plan.blocks[static_cast<size_t>(s.first + i)],
                        std::max(0L, std::min(B, s.length - i * B))));
            }
            std::sort(needed_.begin(), needed_.end());
            size_t kept = 0;
            for (size_t i = 0; i < needed_.size(); ++i)
            {
                if (kept > 0 && needed_[kept - 1].first == needed_[i].first)
                    needed_[kept - 1].second = std::max(needed_[kept - 1].second, needed_[i].second);
                else
                    needed_[kept++] = needed_[i];
            }
            needed_.resize(kept);

            // The copies of the blocks of the pass whose blocks changed since leave their pages.
            size_t missing = 0;
            for (const auto& b : needed_)
            {
                auto it = entries_.find(b.first);
                if (it != entries_.end() && it->second.epoch == pool.epoch(b.first))
                {
                    it->second.used = clock_;
                    continue;
                }
                if (it != entries_.end())
                {
                    free_pages_.push_back(it->second.page);
                    entries_.erase(it);
                }
                ++missing;
            }
            if (missing > free_pages_.size())
            {
                // The pages of the blocks the pass does not read can go to its blocks.
                size_t idle = 0;
                for (const auto& e : entries_)
                    if (e.second.used != clock_) ++idle;
                if (missing > free_pages_.size() + idle && !grow(capacity_ + static_cast<long>(missing
                    - free_pages_.size() - idle), pool))
                {
                    const long wanted = capacity_ + static_cast<long>(missing - free_pages_.size() - idle);
                    if (!told_room_)
                        o_.d_.message(ALBIREO_LOG_INFO, "device: the copies of the keys and values of '" + o_.model()
                            + "' found no room for " + std::to_string(wanted) + (wanted == 1 ? " block" : " blocks")
                            + " of " + megabytes(layout.page_bytes()) + ": the processor attends the passes that read "
                            "more blocks than the device holds");
                    told_room_ = true;
                    return false;
                }
            }
            while (free_pages_.size() < missing)
            {
                auto oldest = entries_.end();
                for (auto it = entries_.begin(); it != entries_.end(); ++it)
                    if (it->second.used != clock_
                        && (oldest == entries_.end() || it->second.used < oldest->second.used))
                        oldest = it;
                if (oldest == entries_.end()) return false;
                free_pages_.push_back(oldest->second.page);
                entries_.erase(oldest);
            }

            /*
                The buffers of the tokens and of the rows they write take their size before the
                pins: a tensor of the extended memory that grows leaves its record, which a pin
                would still hold.
            */
            table_entries_ = static_cast<long>(plan.blocks.size());
            const size_t words = static_cast<size_t>(3 * T + table_entries_ + T * R);
            tensor_offload::reserve_buffer(plan_, words);
            tensor_offload::reserve_buffer(gathered_, (static_cast<size_t>(T) * token_kv_bytes() + sizeof(float) - 1)
                / sizeof(float));

            dlib::device_scope pin({ &pages_, &plan_ });
            for (const auto& b : needed_)
            {
                auto it = entries_.find(b.first);
                if (it == entries_.end())
                {
                    page_entry e;
                    e.page = free_pages_.back();
                    e.epoch = pool.epoch(b.first);
                    e.used = clock_;
                    free_pages_.pop_back();
                    it = entries_.emplace(b.first, e).first;
                }
                if (it->second.rows < b.second)
                {
                    upload_block(pool, b.first, it->second.page);
                    it->second.rows = b.second;
                }
            }

            // The tokens: their slots, their positions and first entries, their angles, the pages of the blocks.
            plan_host_.resize(words);
            written_.resize(static_cast<size_t>(T));
            long span = 0;
            for (long t = 0; t < T; ++t)
            {
                const long p = plan.positions[static_cast<size_t>(t)];
                const long f = plan.firsts[static_cast<size_t>(t)];
                if (p < 0 || f < 0 || f + p / B >= table_entries_ || p >= std::numeric_limits<int32_t>::max())
                    return false;
                const int block = plan.blocks[static_cast<size_t>(f + p / B)];
                const page_entry& e = entries_.at(block);
                put_integer(static_cast<size_t>(t), static_cast<int32_t>(e.page * B + p % B));
                put_integer(static_cast<size_t>(T + 2 * t), static_cast<int32_t>(p));
                put_integer(static_cast<size_t>(T + 2 * t + 1), static_cast<int32_t>(f));
                written_[static_cast<size_t>(t)] = std::make_pair(block, p % B);
                span = std::max(span, p + 1);
            }
            std::memcpy(plan_host_.data() + 3 * T, plan.angles.data(), sizeof(float) * static_cast<size_t>(T * R));
            for (long i = 0; i < table_entries_; ++i)
                put_integer(static_cast<size_t>(3 * T + T * R + i),
                    static_cast<int32_t>(entries_.at(plan.blocks[static_cast<size_t>(i)]).page));
            span_ = span;
            pool_ = plan.pool;
            upload_plan(words);
            return true;
        }

        void put_integer(size_t at, int32_t value)
        {
            std::memcpy(&plan_host_[at], &value, sizeof(value));
        }

        /*
            Gives the pages room for wanted pages at least, twice as many as they had if the budget
            allows, within the blocks the pool can ever hold; false when the budget lacks room.
            The pages keep their contents.
        */
        bool grow(long wanted, const kv_pool& pool)
        {
            const long limit = static_cast<long>(pool.max_blocks());
            if (wanted > limit) return false;
            const size_t page = layout_.page_bytes();
            auto& d = o_.d_;
            for (long target : { std::min(limit, std::max(wanted, std::max(2 * capacity_, min_kv_pages))), wanted })
            {
                if (target < wanted) continue;
                const size_t extra = static_cast<size_t>(target - capacity_) * page;
                /*
                    Without the extended memory, every tensor of dlib has a copy in the memory of the
                    host: the pages then keep to an eighth of the budget.
                */
                if (!d.v2ram && reserved_ + extra > d.budget / 8) continue;
                /*
                    Beyond the memory of the card, the passes of a few tokens stay on the processor
                    (begin()): the pages keep within it.
                */
                if (d.card_bytes != std::numeric_limits<size_t>::max()
                    && d.resident.load(std::memory_order_relaxed) + extra > d.card_bytes)
                    continue;
                if (!d.reserve(extra) && !(d.make_room(extra, &o_) && d.reserve(extra))) continue;
                try
                {
                    dlib::resizable_tensor bigger;
                    bigger.set_size(static_cast<long long>((static_cast<size_t>(target) * page + sizeof(float) - 1)
                        / sizeof(float)));
                    if (capacity_ > 0)
                    {
                        dlib::device_scope pin({ &pages_, &bigger });
                        const size_t bytes = static_cast<size_t>(capacity_) * page;
#if defined(DLIB_USE_CUDA)
                        cuda_check(cudaMemcpy(bigger.device(), pages_.device(), bytes, cudaMemcpyDeviceToDevice),
                            "copy of keys and values on the device");
#else
                        std::memcpy(bigger.host(), pages_.host(), bytes);
#endif
                    }
                    pages_.swap(bigger);
                }
                catch (const std::exception& e)
                {
                    d.release(extra);
                    if (lack_of_memory(e)) continue;
                    throw;
                }
                reserved_ += extra;
                d.kv_page_bytes += extra;
                for (long p = target; p-- > capacity_;) free_pages_.push_back(p);
                capacity_ = target;
                return true;
            }
            return false;
        }

        void release_room()
        {
            o_.d_.release(reserved_);
            o_.d_.kv_page_bytes -= reserved_;
            reserved_ = 0;
        }

        // Copies block b of the pool, whole, into a page.
        void upload_block(const kv_pool& pool, int b, long page)
        {
            const size_t bytes = layout_.page_bytes();
#if defined(DLIB_USE_CUDA)
            uint8_t* dst = reinterpret_cast<uint8_t*>(pages_.device()) + static_cast<size_t>(page) * bytes;
            cuda_check(cudaMemcpy(dst, pool.block_memory(b), bytes, cudaMemcpyHostToDevice),
                "copy of keys and values to the device");
#else
            std::memcpy(reinterpret_cast<uint8_t*>(pages_.host()) + static_cast<size_t>(page) * bytes,
                pool.block_memory(b), bytes);
#endif
        }

        // Copies the first words of plan_host_ to plan_.
        void upload_plan(size_t words)
        {
#if defined(DLIB_USE_CUDA)
            // The pinned buffer is free: the previous pass waited for the device at its end.
            float* staging = plan_staging_.reserve(words);
            std::memcpy(staging, plan_host_.data(), sizeof(float) * words);
            cuda_check(cudaMemcpyAsync(plan_.device(), staging, sizeof(float) * words, cudaMemcpyHostToDevice, 0),
                "copy of the tokens of a pass to the device");
#else
            std::memcpy(plan_.host(), plan_host_.data(), sizeof(float) * words);
#endif
        }

        // The bytes of the keys and values of a token in the order of dlib::tt::paged_kv_gather().
        size_t token_kv_bytes() const
        {
            return 2 * static_cast<size_t>(layout_.layers) * static_cast<size_t>(layout_.heads) * layout_.row_bytes();
        }

        /*
            Gathers the rows the tokens of the pass wrote in the pages and starts their copy to the
            host: the returned bytes are complete once the device has been waited for.  prepare()
            gave gathered_ its size.
        */
        const uint8_t* gather_written()
        {
            const size_t bytes = static_cast<size_t>(n_) * token_kv_bytes();
            const size_t values = (bytes + sizeof(float) - 1) / sizeof(float);
            dlib::alias_tensor_instance gathered = view(gathered_, static_cast<long>(values), 1);
            dlib::alias_tensor_instance slots = view(plan_, n_, 1);
            dlib::tt::paged_kv_gather(gathered, pages_, layout_, slots);
#if defined(DLIB_USE_CUDA)
            float* staging = kv_from_device_.reserve(values);
            cuda_check(cudaMemcpyAsync(staging, gathered_.device(), bytes, cudaMemcpyDeviceToHost, 0),
                "copy of keys and values from the device");
            return reinterpret_cast<const uint8_t*>(staging);
#else
            return reinterpret_cast<const uint8_t*>(gathered_.host());
#endif
        }

        // Writes the rows of the tokens of the pass into their blocks of the pool, which the pages now hold too.
        void scatter_written(const uint8_t* src)
        {
            kv_pool& pool = *pool_;
            const size_t data = layout_.data_bytes();
            const size_t scales = layout_.scale_bytes();
            const size_t at_scales = static_cast<size_t>(layout_.block_positions) * data;
            for (const auto& w : written_)
            {
                uint8_t* block = pool.block_memory(w.first);
                const size_t r = static_cast<size_t>(w.second);
                for (long kind = 0; kind < 2; ++kind)
                    for (long l = 0; l < layout_.layers; ++l)
                        for (long h = 0; h < layout_.heads; ++h)
                        {
                            uint8_t* slab = block + layout_.slab_offset(kind, l, h);
                            std::memcpy(slab + r * data, src, data);
                            src += data;
                            if (scales == 0) continue;
                            std::memcpy(slab + at_scales + r * scales, src, scales);
                            src += scales;
                        }
                auto it = entries_.find(w.first);
                if (it != entries_.end()) it->second.rows = std::max(it->second.rows, w.second + 1);
            }
        }

        // The n rows of cols floats of a buffer that start first floats in, as a tensor.
        static dlib::alias_tensor_instance view(dlib::resizable_tensor& buffer, long n, long cols, long first = 0)
        {
            dlib::alias_tensor a(n, cols);
            return a(buffer, static_cast<size_t>(first));
        }

        // Copies count floats of the host to the start of the view dst of the device.
        void upload(dlib::tensor& dst, const float* src, size_t count)
        {
#if defined(DLIB_USE_CUDA)
            // A copy of the buffer is still running only before the wait of the layer that follows.
            float* staging = to_device_.reserve(count);
            std::memcpy(staging, src, sizeof(float) * count);
            cuda_check(cudaMemcpyAsync(dst.device(), staging, sizeof(float) * count, cudaMemcpyHostToDevice, 0),
                "copy of the activations to the device");
#else
            std::memcpy(dst.host(), src, sizeof(float) * count);
#endif
        }

        // The first count floats of the view src of the device, once the device has computed them.
        const float* download(const dlib::tensor& src, size_t count)
        {
#if defined(DLIB_USE_CUDA)
            float* staging = from_device_.reserve(count);
            cuda_check(cudaMemcpyAsync(staging, src.device(), sizeof(float) * count, cudaMemcpyDeviceToHost, 0),
                "copy of the activations from the device");
            cuda_check(cudaStreamSynchronize(0), "computation of a layer on the device");
            return staging;
#else
            (void)count;
            return src.host();
#endif
        }

        // Runs f, a failure of the device becoming a device_failure.
        template <typename F>
        void guarded(F&& f)
        {
            try
            {
                f();
            }
            catch (const device_failure&)
            {
                settle();
                throw;
            }
            catch (const std::exception& e)
            {
                settle();
                throw device_failure(e.what(), lack_of_memory(e));
            }
        }

        /*
            Waits for the copies and the kernels a failed pass left queued, so that the pinned
            buffers are free for the next pass; the error of a failed device stays with the call
            that met it.
        */
        static void settle()
        {
#if defined(DLIB_USE_CUDA)
            cudaStreamSynchronize(0);
#endif
        }

        struct page_entry
        {
            long page = 0;
            uint32_t epoch = 0;
            // The rows of the block the page holds as the pool does, from the first.
            long rows = 0;
            // The last pass that read the block.
            unsigned long long used = 0;
        };

        tensor_offload& o_;
        const dense_model m_;
        long n_ = 0;
        std::vector<const tensor_offload::copy*> copies_;
        // The norms of the attention and of the feed-forward block of each layer, in turn.
        std::vector<dlib::resizable_tensor> norms_;
        // The biases and norms of the queries and keys of each layer (copy_norms()).
        std::vector<dlib::resizable_tensor> extras_;
        dlib::resizable_tensor x_, xn_, tmp_, qkv_, ctx_, gate_, up_;
        // Whether tmp_ holds the output of a feed-forward block that the hidden states have not received yet.
        bool pending_ = false;

        // The attention of the device: whether the model and the runtime allow it, and the pass takes it.
        bool attends_ = false;
        bool allowed_ = true;
        bool attending_ = false;
        // Whether the log told that the pages found no room.
        bool told_room_ = false;
        /*
            The attention of the longer passes, over all their tokens together: whether the runtime
            allows it and the pass takes it, its work with the floats the pass uses of it
            (plan_rows()), the entry of the first block of the sequence among the pages of the
            plan, the position of the first token, and whether the log told that the work found no
            room.
        */
        bool long_allowed_ = true;
        bool rows_ = false;
        dlib::resizable_tensor attention_work_;
        size_t work_values_ = 0;
        long first_entry_ = 0;
        long first_position_ = 0;
        bool told_work_ = false;
        // The pages, capacity_ of them, the bytes of the budget they hold, and the pages without a block.
        dlib::kv_page_layout layout_;
        dlib::resizable_tensor pages_;
        long capacity_ = 0;
        size_t reserved_ = 0;
        std::vector<long> free_pages_;
        // The copies of the blocks of the pool whose id is mirrored_pool_, by block.
        std::unordered_map<int, page_entry> entries_;
        unsigned long long mirrored_pool_ = 0;
        unsigned long long clock_ = 0;
        std::vector<std::pair<int, long>> needed_;
        /*
            The tokens of the pass on the device, as dlib::tt::paged_attention() reads them: their
            slots, their positions with their first entries, as integers, their angles, then the
            pages of the blocks of the plan (table_entries_ of them), as integers.  The angles keep
            their address when the plan gains a block, which the graphs of the launches rely on.
        */
        dlib::resizable_tensor plan_;
        std::vector<float> plan_host_;
        long table_entries_ = 0;
        long span_ = 0;
        // The block and the row of each token of the pass, in the pool the pass writes.
        std::vector<std::pair<int, long>> written_;
        kv_pool* pool_ = nullptr;
        dlib::resizable_tensor gathered_;
        /*
            The way of computing the layers of a token that the device attends: its launches
            replayed as graphs of the device, two sequences per layer (attend()), or one by one;
            its products in whole numbers over the 8-bit forms of their rows, which form_ holds
            one after the other, or in floats.  The first such token sets the way
            (try_options()), the probes of the runtime compare it with the processor
            (leave_token_option()), and the tokens of the answers then time its options against
            the other ways, the faster one staying (token_done()).  An option is settled once
            nothing can change it: imposed, refused, left by a probe or timed.
        */
        struct token_way
        {
            bool graphs = false;
            bool integer = false;
        };
        enum class trial_stage { waiting, integer, floats, graphs, direct, done };
        dlib::tt::gguf_launch_graphs graphs_;
        dlib::resizable_tensor form_;
        token_way way_;
        bool options_tried_ = false;
        bool graphs_settled_ = false;
        bool integer_settled_ = false;
        bool probing_ = false;
        trial_stage trial_ = trial_stage::waiting;
        std::vector<double> samples_;
        int trial_tokens_ = 0;
        bool compared_products_ = false;
        bool compared_launches_ = false;
        double integer_seconds_ = 0;
        double float_seconds_ = 0;
        double graph_seconds_ = 0;
        double direct_seconds_ = 0;
        // Whether the pass is a token of the trial, and whether the previous pass was one, with their starts.
        bool token_timed_ = false;
        bool previous_timed_ = false;
        std::chrono::steady_clock::time_point token_start_;
        std::chrono::steady_clock::time_point previous_start_;
#if defined(DLIB_USE_CUDA)
        // The rows that cross the bus, each way, the tokens of a pass, and the keys and values they wrote.
        pinned_floats to_device_, from_device_, plan_staging_, kv_from_device_;
#endif
    };

    /*
        The layers of a hybrid decoder on the device of a tensor_offload (hybrid_pass).  The
        hidden states of the tokens of a pass stay in a tensor of the device, with the products
        of the layers, which read the copies of the offload, the steps of the Mamba-3 layers
        (tt::mamba3_step()), the experts (tt::expert_routes(), tt::gguf_matvec_picked(),
        tt::squared_relu(), tt::mix_rows()) and the geodesic updates (tt::geodesic_update()).
        An attention layer sends the processor its products that read the hidden states in one
        copy and receives the gated outputs of the attention, through pinned host memory, the
        device being waited for once per attention layer.

        The states of the Mamba-3 layers of a sequence live in one tensor of the device, in the
        layout of the runtime, with a second tensor that holds what they were before the pass
        under way.  A state takes room in the budget of the copies; the states the host holds
        too (after fetch()) leave first when room lacks, and with the copies of an idle model.
    */
    class tensor_hybrid_pass : public hybrid_pass
    {
    public:
        tensor_hybrid_pass(tensor_offload& o, const hybrid_model& m) : o_(o), m_(m)
        {
            const long H = m.ssm_heads, P = m.ssm_head_dim, N = m.ssm_state, R = m.ssm_rank, S = m.ssm_angles;
            layer_state_ = H * S + H * P * N + H * R * N + H * P;
            for (const hybrid_layer& L : m_.layers)
            {
                if (L.mamba)
                {
                    in_width_ = std::max(in_width_, L.ssm_in.rows);
                    dyn_width_ = std::max(dyn_width_, L.ssm_dyn.rows);
                }
                else
                {
                    attention_width_ = std::max(attention_width_, attention_row(L));
                }
                inner_width_ = std::max(inner_width_, L.wo.cols);
                shared_width_ = std::max(shared_width_, L.shared_up.rows);
            }
            // make_room() reaches the states of an idle model through its offload, under this lock.
            std::lock_guard<std::mutex> lock(o_.d_.registry_m);
            o_.hybrid_ = this;
        }

        ~tensor_hybrid_pass() override
        {
            std::lock_guard<std::mutex> lock(o_.d_.registry_m);
            o_.hybrid_ = nullptr;
            states_.clear();
            if (reserved_ > 0) o_.d_.release(reserved_);
            reserved_ = 0;
        }

        /*
            Whether the device can compute the layers of m: Mamba-3 layers within the bounds of the
            kernels of dlib, and experts whose matrices lie one after the other in formats that
            the device reads in place.
        */
        static bool computes(const tensor_offload& o, const hybrid_model& m, std::string& why)
        {
            if (m.layers.empty() || m.n_experts <= 0 || m.n_experts > 1024 || m.n_experts_used <= 0
                || m.n_experts_used > 64 || m.n_experts_used > m.n_experts)
            {
                why = "a mixture of experts beyond those the device chooses";
                return false;
            }
            // The bounds of tt::mamba3_step() on a device.
            if (m.ssm_rank > 8 || m.ssm_angles > 256 || m.ssm_state % 2 != 0 || m.ssm_head_dim > 1024
                || 2 * m.ssm_rank + 2 * m.ssm_angles + 3 * m.ssm_rank * m.ssm_state > 11264)
            {
                why = "Mamba-3 layers beyond those the kernels of the device hold";
                return false;
            }
            for (const hybrid_layer& L : m.layers)
            {
                for (const weight_matrix* W : { &L.experts_up, &L.experts_down })
                    if (!o.quantizable(*W) || W->rows % m.n_experts != 0)
                    {
                        why = "experts in a format the device does not read in place";
                        return false;
                    }
                if (L.experts_up.cols != L.experts_down.rows / m.n_experts
                    || L.experts_down.cols != L.experts_up.rows / m.n_experts)
                {
                    why = "experts whose two matrices do not fit each other";
                    return false;
                }
            }
            return true;
        }

        bool begin(const float* x, long n, const std::vector<segment>& segments) override
        {
            auto& d = o_.d_;
            o_.last_use_ = now_ns();
            n_ = 0;
            if (broken_ || n <= 0 || n < d.min_tokens || d.disabled.load() || !d.bind_thread()) return false;
            // The copies of the previous pass may leave the card before gather_copies() takes them again.
            o_.check_card();
            // Once the copies exceed the card, a generated token waits for the extended memory.
            if (n < qk_float_product_tokens && d.resident.load(std::memory_order_relaxed) > d.card_bytes) return false;
            read_test_failure();
            try
            {
                if (!gather_copies()) return false;
                if (constants_.empty()) copy_constants();
                if (!copies_.empty())
                {
                    // The widest of the matrices of the first layer whose products go through tiles.
                    const hybrid_layer& L = m_.layers[0];
                    const layer_copies& c = copies_[0];
                    o_.choose_precision_among(n, { { L.mamba ? &L.ssm_in : &L.wq, c.a }, { &L.wo, c.wo },
                        { &L.latent_down, c.latent_down }, { &L.latent_up, c.latent_up },
                        { &L.shared_up, c.shared_up }, { &L.shared_down, c.shared_down } });
                }
                ++clock_;
                for (const segment& s : segments)
                {
                    auto it = states_.find(s.sequence);
                    if (it != states_.end() && s.current && !it->second.synced)
                    {
                        // The host changed the states the device held: its own are the ones that count.
                        drop(it);
                        it = states_.end();
                    }
                    if (it == states_.end())
                    {
                        if (!s.current)
                            throw std::logic_error("hybrid pass: the states of a sequence are neither on the host nor "
                                "on the device");
                        if (!make_state(s.sequence)) return false;
                        it = states_.find(s.sequence);
                        dlib::device_scope pin({ &it->second.values });
                        upload_state(it->second.values, s.state);
                    }
                    it->second.used = clock_;
                }
                const size_t rows = static_cast<size_t>(n);
                const size_t d_model = static_cast<size_t>(m_.d_model);
                const size_t picks = rows * static_cast<size_t>(m_.n_experts_used);
                const hybrid_layer& first = m_.layers.front();
                tensor_offload::reserve_buffer(x_, rows * d_model);
                tensor_offload::reserve_buffer(g_, rows * d_model);
                tensor_offload::reserve_buffer(up_, rows * d_model);
                tensor_offload::reserve_buffer(proj_, rows * static_cast<size_t>(in_width_));
                tensor_offload::reserve_buffer(dyn_, rows * static_cast<size_t>(dyn_width_));
                tensor_offload::reserve_buffer(inner_, rows * static_cast<size_t>(inner_width_));
                tensor_offload::reserve_buffer(attention_, rows * static_cast<size_t>(attention_width_));
                tensor_offload::reserve_buffer(router_, rows * static_cast<size_t>(m_.n_experts));
                tensor_offload::reserve_buffer(picks_, picks);
                tensor_offload::reserve_buffer(weights_, picks);
                tensor_offload::reserve_buffer(latent_, rows * static_cast<size_t>(first.experts_up.cols));
                tensor_offload::reserve_buffer(expert_up_, picks * static_cast<size_t>(first.experts_down.cols));
                tensor_offload::reserve_buffer(expert_out_, picks * static_cast<size_t>(first.experts_up.cols));
                tensor_offload::reserve_buffer(routed_, rows * static_cast<size_t>(first.experts_up.cols));
                tensor_offload::reserve_buffer(shared_, rows * static_cast<size_t>(shared_width_));
                // The tiles of the expansions of the larger passes, so that no layer allocates.
                if (n >= expanded_product_tokens) reserve_tiles();

                /*
                    What the states were before the pass, for the sequences whose states the host
                    does not hold: a pass the device fails then goes back to the processor.
                */
                for (const segment& s : segments)
                {
                    device_state& st = states_.at(s.sequence);
                    st.on_host = s.current;
                    st.has_before = false;
                    if (!s.current)
                    {
                        dlib::device_scope pin({ &st.values, &st.before });
                        copy_state(st.before, st.values);
                        st.has_before = true;
                    }
                    st.synced = false;
                }
                segments_ = segments;
                n_ = n;
                dlib::device_scope pin({ &x_ });
                dlib::alias_tensor_instance states = rows_of(x_, n_, m_.d_model);
                upload(states, x, rows * d_model);
            }
            catch (const std::logic_error&)
            {
                settle();
                throw;
            }
            catch (const std::exception& e)
            {
                settle();
                n_ = 0;
                // No room on the device for now: the processor computes the pass.
                if (lack_of_memory(e)) return false;
                throw device_failure(e.what(), false);
            }
            ++d.layer_passes;
            d.layer_pass_tokens += static_cast<unsigned long long>(n);
            return true;
        }

        void mixer(long layer) override
        {
            guarded([&]() {
                const hybrid_layer& L = m_.layers[static_cast<size_t>(layer)];
                const layer_copies& c = copies_[static_cast<size_t>(layer)];
                const mamba_constants& k = constants_[static_cast<size_t>(layer)];
                const long d = m_.d_model, in_w = L.ssm_in.rows, dyn_w = L.ssm_dyn.rows, inner = L.wo.cols;
                dlib::device_scope pin({ &x_, &g_, &proj_, &dyn_, &inner_, &o_.tile_, &o_.saturated_ });
                dlib::alias_tensor_instance x = rows_of(x_, n_, d);
                dlib::alias_tensor_instance proj = view(proj_, n_, in_w);
                dlib::alias_tensor_instance dyn = view(dyn_, n_, dyn_w);
                o_.product_on_device(L.ssm_in, *c.a->t, c.a->quantized, x, proj);
                o_.product_on_device(L.ssm_dyn, *c.b->t, c.b->quantized, x, dyn);
                // The tokens of a sequence in their order through the states of the layer, in one call.
                for (const segment& s : segments_)
                {
                    if (s.count <= 0) continue;
                    device_state& st = states_.at(s.sequence);
                    dlib::device_scope pin_state({ &st.values });
                    dlib::alias_tensor_instance state = view(st.values, 1, layer_state_,
                        static_cast<long>(L.state_offset));
                    dlib::alias_tensor_instance in = view(proj_, s.count, in_w, s.start * in_w);
                    dlib::alias_tensor_instance turns = view(dyn_, s.count, dyn_w, s.start * dyn_w);
                    dlib::alias_tensor_instance out = view(inner_, s.count, inner, s.start * inner);
                    dlib::tt::mamba3_step(out, state, in, turns, k.norms, k.bias, k.misc, k.mxz, k.mo, m_.rms_eps);
                }
                dlib::alias_tensor_instance mixed = view(inner_, n_, inner);
                dlib::alias_tensor_instance g = rows_of(g_, n_, d);
                o_.product_on_device(L.wo, *c.wo->t, c.wo->quantized, mixed, g);
                dlib::tt::geodesic_update(x, g, L.mixer_scale, L.mixer_bias, layer + 1);
            });
        }

        void attention_inputs(long layer, float* q, float* factors_a, float* factors_b, float* shift, float* noise,
            float* gate) override
        {
            guarded([&]() {
                const hybrid_layer& L = m_.layers[static_cast<size_t>(layer)];
                const layer_copies& c = copies_[static_cast<size_t>(layer)];
                const long d = m_.d_model;
                dlib::device_scope pin({ &x_, &attention_, &o_.tile_, &o_.saturated_ });
                dlib::alias_tensor_instance x = rows_of(x_, n_, d);
                // The products one after the other in one buffer, which crosses to the host in one copy.
                const weight_matrix* matrices[9] = { &L.wq, &L.wa_k, &L.wa_v, &L.wb_k, &L.wb_v, &L.shift_k, &L.shift_v,
                    &L.noise, &L.gate };
                const tensor_offload::copy* copies[9] = { c.a, c.b, c.wa_v, c.wb_k, c.wb_v, c.shift_k, c.shift_v,
                    c.noise, c.gate };
                long at = 0;
                std::vector<dlib::alias_tensor_instance> views;
                views.reserve(9);
                dlib::tensor* products[9];
                for (int i = 0; i < 9; ++i)
                {
                    views.push_back(view(attention_, n_, matrices[i]->rows, at));
                    at += n_ * matrices[i]->rows;
                }
                for (int i = 0; i < 9; ++i) products[i] = &views[static_cast<size_t>(i)];
                o_.products_on_device(matrices, copies, products, 9, x);
                const float* all = download(view(attention_, at, 1), static_cast<size_t>(at));
                const size_t n = static_cast<size_t>(n_);
                const size_t qd = static_cast<size_t>(L.wq.rows), fa = static_cast<size_t>(L.wa_k.rows);
                const size_t fb = static_cast<size_t>(L.wb_k.rows), kv = static_cast<size_t>(L.shift_k.rows);
                std::memcpy(q, all, sizeof(float) * n * qd);
                all += n * qd;
                std::memcpy(factors_a, all, sizeof(float) * 2 * n * fa);
                all += 2 * n * fa;
                std::memcpy(factors_b, all, sizeof(float) * 2 * n * fb);
                all += 2 * n * fb;
                // The shifts of the keys then of the values of each token.
                for (size_t t = 0; t < n; ++t)
                {
                    std::memcpy(shift + t * 2 * kv, all + t * kv, sizeof(float) * kv);
                    std::memcpy(shift + t * 2 * kv + kv, all + (n + t) * kv, sizeof(float) * kv);
                }
                all += 2 * n * kv;
                std::memcpy(noise, all, sizeof(float) * n * static_cast<size_t>(L.noise.rows));
                all += n * static_cast<size_t>(L.noise.rows);
                std::memcpy(gate, all, sizeof(float) * n * static_cast<size_t>(L.gate.rows));
            });
        }

        void attention_output(long layer, const float* gated) override
        {
            guarded([&]() {
                const hybrid_layer& L = m_.layers[static_cast<size_t>(layer)];
                const layer_copies& c = copies_[static_cast<size_t>(layer)];
                const long d = m_.d_model, width = L.wo.cols;
                dlib::device_scope pin({ &x_, &g_, &inner_, &o_.tile_, &o_.saturated_ });
                dlib::alias_tensor_instance attended = view(inner_, n_, width);
                upload(attended, gated, static_cast<size_t>(n_ * width));
                dlib::alias_tensor_instance x = rows_of(x_, n_, d);
                dlib::alias_tensor_instance g = rows_of(g_, n_, d);
                o_.product_on_device(L.wo, *c.wo->t, c.wo->quantized, attended, g);
                dlib::tt::geodesic_update(x, g, L.mixer_scale, L.mixer_bias, layer + 1);
            });
        }

        void experts(long layer) override
        {
            guarded([&]() {
                const hybrid_layer& L = m_.layers[static_cast<size_t>(layer)];
                const layer_copies& c = copies_[static_cast<size_t>(layer)];
                const long d = m_.d_model, E = m_.n_experts, K = m_.n_experts_used;
                const long dl = L.experts_up.cols, df = L.experts_down.cols, ds = L.shared_up.rows;
                dlib::device_scope pin({ &x_, &g_, &up_, &router_, &picks_, &weights_, &latent_, &expert_up_,
                    &expert_out_, &routed_, &shared_, &o_.tile_, &o_.saturated_ });
                dlib::alias_tensor_instance x = rows_of(x_, n_, d);
                dlib::alias_tensor_instance g = rows_of(g_, n_, d);
                dlib::alias_tensor_instance up = rows_of(up_, n_, d);
                // The router, the entry of the latent space and the shared expert read the hidden states.
                dlib::alias_tensor_instance scores = view(router_, n_, E);
                dlib::alias_tensor_instance latent = view(latent_, n_, dl);
                dlib::alias_tensor_instance shared = view(shared_, n_, ds);
                o_.product_on_device(L.router, *c.router->t, c.router->quantized, x, scores);
                o_.product_on_device(L.latent_down, *c.latent_down->t, c.latent_down->quantized, x, latent);
                o_.product_on_device(L.shared_up, *c.shared_up->t, c.shared_up->quantized, x, shared);
                // The experts of each token, their two products and their weighted sum.
                dlib::alias_tensor_instance picks = view(picks_, n_, K);
                dlib::alias_tensor_instance weights = view(weights_, n_, K);
                dlib::tt::expert_routes(picks, weights, scores, expert_bias_[static_cast<size_t>(layer)], K,
                    m_.expert_weights_norm, m_.expert_weights_scale);
                dlib::alias_tensor_instance raised = view(expert_up_, n_ * K, df);
                dlib::alias_tensor_instance lowered = view(expert_out_, n_ * K, dl);
                dlib::alias_tensor_instance routed = view(routed_, n_, dl);
                dlib::tt::gguf_matvec_picked(raised, latent, *c.experts_up->t, static_cast<int>(L.experts_up.type), df,
                    dl, L.experts_up.row_bytes, picks, K);
                dlib::tt::squared_relu(raised);
                dlib::tt::gguf_matvec_picked(lowered, raised, *c.experts_down->t,
                    static_cast<int>(L.experts_down.type), dl, df, L.experts_down.row_bytes, picks, 1);
                dlib::tt::mix_rows(routed, lowered, weights, K);
                // The exit of the latent space, and the shared expert.
                o_.product_on_device(L.latent_up, *c.latent_up->t, c.latent_up->quantized, routed, g);
                dlib::tt::squared_relu(shared);
                o_.product_on_device(L.shared_down, *c.shared_down->t, c.shared_down->quantized, shared, up);
                dlib::tt::add(1, g, 1, up);
                dlib::tt::geodesic_update(x, g, L.ffn_scale, L.ffn_bias, layer + 1);
            });
        }

        bool end(const std::vector<long>& rows, float* x, float* logits) override
        {
            bool wrote = false;
            guarded([&]() {
                const long d = m_.d_model, V = m_.output.rows;
                const long R = static_cast<long>(rows.size());
                // The logits of the rows, from the hidden states the device still holds.
                const bool with_logits = R > 0 && logits && output_ && static_cast<size_t>(R) * static_cast<size_t>(V)
                    * sizeof(float) <= max_staged_bytes;
                // Their buffer takes its size before the pins, as the buffers of begin().
                if (with_logits)
                    tensor_offload::reserve_buffer(logits_, static_cast<size_t>(R) * static_cast<size_t>(V));
                dlib::device_scope pin({ &x_, &g_, &logits_, &o_.tile_, &o_.saturated_ });
                if (R == 0)
                {
#if defined(DLIB_USE_CUDA)
                    /*
                        A pass without logits, a part of a prompt, ends once the device has computed
                        it, so that a failure of the device belongs to the pass that met it.
                    */
                    cuda_check(cudaStreamSynchronize(0), "computation of a layer on the device");
#endif
                    return;
                }
                if (with_logits)
                {
                    dlib::alias_tensor_instance out = view(logits_, R, V);
                    bool whole = R == n_;
                    for (long r = 0; r < R && whole; ++r) whole = rows[static_cast<size_t>(r)] == r;
                    if (whole)
                    {
                        dlib::alias_tensor_instance all = rows_of(x_, n_, d);
                        o_.product_on_device(m_.output, *output_->t, output_->quantized, all, out);
                    }
                    else
                    {
                        // The rows asked, one after the other in the buffer of the outputs of the blocks.
                        for (long r = 0; r < R; ++r)
                            copy_row(g_, r * d, x_, rows[static_cast<size_t>(r)] * d, d);
                        dlib::alias_tensor_instance some = rows_of(g_, R, d);
                        o_.product_on_device(m_.output, *output_->t, output_->quantized, some, out);
                    }
                }
                const size_t hidden = static_cast<size_t>(R == 1 ? d : n_ * d);
                const size_t scores = with_logits ? static_cast<size_t>(R) * static_cast<size_t>(V) : 0;
                const long first = R == 1 ? rows[0] * d : 0;
                const float* all = download_two(view(x_, static_cast<long>(hidden), 1, first), hidden,
                    with_logits ? &logits_ : nullptr, scores);
                if (R == 1)
                    std::memcpy(x + rows[0] * d, all, sizeof(float) * static_cast<size_t>(d));
                else
                    for (long r : rows) std::memcpy(x + r * d, all + r * d, sizeof(float) * static_cast<size_t>(d));
                if (with_logits)
                {
                    std::memcpy(logits, all + hidden, sizeof(float) * scores);
                    wrote = true;
                }
            });
            n_ = 0;
            return wrote;
        }

        bool holds(int sequence) const override
        {
            return states_.find(sequence) != states_.end();
        }

        void fetch(int sequence, float* state) override
        {
            auto it = states_.find(sequence);
            if (it == states_.end()) throw std::logic_error("hybrid pass: the device holds no state of the sequence");
            try
            {
                if (!o_.d_.bind_thread()) throw std::runtime_error("the device refused the thread");
                dlib::device_scope pin({ &it->second.values });
                download_state(it->second.values, state);
            }
            catch (const std::exception& e)
            {
                settle();
                drop(it);
                throw device_failure(e.what(), false);
            }
            it->second.synced = true;
        }

        bool recover(int sequence, float* state) override
        {
            n_ = 0;
            auto it = states_.find(sequence);
            // A sequence without states on the device had them on the host when its pass began.
            if (it == states_.end()) return true;
            bool ok = true;
            if (!it->second.on_host)
            {
                try
                {
                    if (test_loses_) throw std::runtime_error("failure of the tests");
                    if (!o_.d_.bind_thread()) throw std::runtime_error("the device refused the thread");
                    dlib::resizable_tensor& from = it->second.has_before ? it->second.before : it->second.values;
                    dlib::device_scope pin({ &from });
                    download_state(from, state);
                }
                catch (const std::exception&)
                {
                    settle();
                    ok = false;
                }
            }
            drop(it);
            return ok;
        }

        void forget(int sequence) override
        {
            auto it = states_.find(sequence);
            if (it != states_.end()) drop(it);
        }

        long min_tokens() const override
        {
            return std::max<long>(1, o_.d_.min_tokens);
        }

        long tiled_tokens() const override
        {
            return expanded_product_tokens;
        }

        bool timed() const override
        {
            return o_.d_.forced == 0 && o_.d_.timed_passes;
        }

        bool retreat() override
        {
            return o_.retreat_precision("a pass of '" + o_.model() + "' differed from the processor", false);
        }

        void report(bool ok, const std::string& detail) override
        {
            if (ok)
                o_.d_.message(ALBIREO_LOG_INFO, "device: the layers of '" + o_.model() + "' run on the device, with "
                    "the states of the Mamba-3 layers of its sequences, and exchange the inputs and outputs of the "
                    "attention with the processor once per attention layer (" + detail + ")");
            else
                o_.d_.message(ALBIREO_LOG_WARNING, "device: the layers of '" + o_.model() + "' return to the "
                    "processor, which hands their products to the device one by one (" + detail + ")");
        }

        // The bytes of the budget the states hold.
        size_t state_room() const
        {
            return reserved_;
        }

        /*
            Frees the states the host holds too, and returns the bytes of the budget they held, which
            the caller gives back; the states the device alone holds stay.
        */
        size_t release_states()
        {
            size_t freed = 0;
            for (auto it = states_.begin(); it != states_.end();)
            {
                if (!it->second.synced)
                {
                    ++it;
                    continue;
                }
                freed += state_bytes();
                it = states_.erase(it);
            }
            reserved_ -= freed;
            return freed;
        }

    private:
        // The copies of the matrices of a layer; a and b are ssm_in and ssm_dyn, or wq and wa_k.
        struct layer_copies
        {
            const tensor_offload::copy* a = nullptr;
            const tensor_offload::copy* b = nullptr;
            const tensor_offload::copy* wa_v = nullptr;
            const tensor_offload::copy* wb_k = nullptr;
            const tensor_offload::copy* wb_v = nullptr;
            const tensor_offload::copy* shift_k = nullptr;
            const tensor_offload::copy* shift_v = nullptr;
            const tensor_offload::copy* noise = nullptr;
            const tensor_offload::copy* gate = nullptr;
            const tensor_offload::copy* wo = nullptr;
            const tensor_offload::copy* router = nullptr;
            const tensor_offload::copy* latent_down = nullptr;
            const tensor_offload::copy* latent_up = nullptr;
            const tensor_offload::copy* experts_up = nullptr;
            const tensor_offload::copy* experts_down = nullptr;
            const tensor_offload::copy* shared_up = nullptr;
            const tensor_offload::copy* shared_down = nullptr;
        };

        // The constants of a Mamba-3 layer, packed as tt::mamba3_step() takes them.
        struct mamba_constants
        {
            dlib::resizable_tensor norms, bias, misc, mxz, mo;
        };

        // The states of the Mamba-3 layers of a sequence on the device.
        struct device_state
        {
            dlib::resizable_tensor values;
            // What values held before the pass under way, when has_before.
            dlib::resizable_tensor before;
            bool has_before = false;
            // Whether the host held the states when the last pass of the sequence began.
            bool on_host = false;
            // Whether the host holds what values holds: after fetch(), until the next pass.
            bool synced = false;
            unsigned long long used = 0;
        };

        typedef std::unordered_map<int, device_state>::iterator state_iterator;

        // The floats of a token in the buffer of the products of an attention layer.
        static long attention_row(const hybrid_layer& L)
        {
            return L.wq.rows + L.wa_k.rows + L.wa_v.rows + L.wb_k.rows + L.wb_v.rows + L.shift_k.rows + L.shift_v.rows
                + L.noise.rows + L.gate.rows;
        }

        size_t state_bytes() const
        {
            return 2 * m_.state_floats * sizeof(float);
        }

        void drop(state_iterator it)
        {
            states_.erase(it);
            o_.d_.release(state_bytes());
            reserved_ -= state_bytes();
        }

        /*
            Room and tensors for the states of a sequence; false when the budget lacks room once
            the states the host holds too, of the sequences outside the pass, have left.
        */
        bool make_state(int sequence)
        {
            auto& d = o_.d_;
            const size_t bytes = state_bytes();
            if (!d.reserve(bytes) && !(d.make_room(bytes, &o_) && d.reserve(bytes)))
            {
                for (auto it = states_.begin(); it != states_.end();)
                {
                    if (it->second.synced && it->second.used != clock_)
                    {
                        it = states_.erase(it);
                        d.release(bytes);
                        reserved_ -= bytes;
                    }
                    else
                    {
                        ++it;
                    }
                }
                if (!d.reserve(bytes)) return false;
            }
            reserved_ += bytes;
            try
            {
                device_state& st = states_[sequence];
                st.values.set_size(static_cast<long long>(m_.state_floats));
                st.before.set_size(static_cast<long long>(m_.state_floats));
            }
            catch (...)
            {
                states_.erase(sequence);
                d.release(bytes);
                reserved_ -= bytes;
                throw;
            }
            return true;
        }

        // The states of the layers of a sequence, as the host holds them, to a tensor of the device.
        void upload_state(dlib::resizable_tensor& to, const float* state)
        {
#if defined(DLIB_USE_CUDA)
            cuda_check(cudaMemcpy(to.device_write_only(), state, sizeof(float) * m_.state_floats,
                cudaMemcpyHostToDevice), "copy of the states of a sequence to the device");
#else
            std::memcpy(to.host_write_only(), state, sizeof(float) * m_.state_floats);
#endif
        }

        // The states of the Mamba-3 layers a tensor of the device holds, each to its place on the host.
        void download_state(const dlib::resizable_tensor& from, float* state)
        {
            const size_t bytes = sizeof(float) * static_cast<size_t>(layer_state_);
            for (const hybrid_layer& L : m_.layers)
            {
                if (!L.mamba) continue;
#if defined(DLIB_USE_CUDA)
                cuda_check(cudaMemcpy(state + L.state_offset, from.device() + L.state_offset, bytes,
                    cudaMemcpyDeviceToHost), "copy of the states of a sequence from the device");
#else
                std::memcpy(state + L.state_offset, from.host() + L.state_offset, bytes);
#endif
            }
        }

        // to = from on the device, in the order of the default stream.
        void copy_state(dlib::resizable_tensor& to, const dlib::resizable_tensor& from)
        {
#if defined(DLIB_USE_CUDA)
            cuda_check(cudaMemcpyAsync(to.device_write_only(), from.device(), sizeof(float) * m_.state_floats,
                cudaMemcpyDeviceToDevice, 0), "copy of the states of a sequence on the device");
#else
            std::memcpy(to.host_write_only(), from.host(), sizeof(float) * m_.state_floats);
#endif
        }

        // Copies count floats of from, first_from floats in, to to, first_to floats in, on the device.
        static void copy_row(dlib::resizable_tensor& to, long first_to, const dlib::resizable_tensor& from,
            long first_from, long count)
        {
#if defined(DLIB_USE_CUDA)
            cuda_check(cudaMemcpyAsync(to.device() + first_to, from.device() + first_from,
                sizeof(float) * static_cast<size_t>(count), cudaMemcpyDeviceToDevice, 0),
                "copy of hidden states on the device");
#else
            std::memcpy(to.host() + first_to, from.host() + first_from, sizeof(float) * static_cast<size_t>(count));
#endif
        }

        /*
            The copies of the matrices of every layer, and of the matrix of the logits when it finds
            room, made when they are missing; false when one of the layers lacks room.  They are
            gathered again once a copy of the model has left the device.
        */
        bool gather_copies()
        {
            if (gathered_ && erased_ == o_.copies_erased_) return true;
            gathered_ = false;
            copies_.assign(m_.layers.size(), layer_copies());
            auto copy_of = [&](const weight_matrix& W) {
                bool created = false;
                return o_.resident_copy(W, created);
            };
            for (size_t i = 0; i < m_.layers.size(); ++i)
            {
                const hybrid_layer& L = m_.layers[i];
                layer_copies& c = copies_[i];
                if (L.mamba)
                {
                    c.a = copy_of(L.ssm_in);
                    c.b = copy_of(L.ssm_dyn);
                    if (!c.a || !c.b) return false;
                }
                else
                {
                    c.a = copy_of(L.wq);
                    c.b = copy_of(L.wa_k);
                    c.wa_v = copy_of(L.wa_v);
                    c.wb_k = copy_of(L.wb_k);
                    c.wb_v = copy_of(L.wb_v);
                    c.shift_k = copy_of(L.shift_k);
                    c.shift_v = copy_of(L.shift_v);
                    c.noise = copy_of(L.noise);
                    c.gate = copy_of(L.gate);
                    if (!c.a || !c.b || !c.wa_v || !c.wb_k || !c.wb_v || !c.shift_k || !c.shift_v || !c.noise
                        || !c.gate)
                        return false;
                }
                c.wo = copy_of(L.wo);
                c.router = copy_of(L.router);
                c.latent_down = copy_of(L.latent_down);
                c.latent_up = copy_of(L.latent_up);
                c.experts_up = copy_of(L.experts_up);
                c.experts_down = copy_of(L.experts_down);
                c.shared_up = copy_of(L.shared_up);
                c.shared_down = copy_of(L.shared_down);
                if (!c.wo || !c.router || !c.latent_down || !c.latent_up || !c.experts_up || !c.experts_down
                    || !c.shared_up || !c.shared_down)
                    return false;
                if (!c.experts_up->quantized || !c.experts_down->quantized)
                {
                    // A format the device was found to decode wrongly: its experts stay with the processor.
                    broken_ = true;
                    report(false, "the device keeps the matrices of the experts in single precision");
                    return false;
                }
            }
            // The matrix of the logits comes last: without room for it, the processor computes them.
            output_ = copy_of(m_.output);
            erased_ = o_.copies_erased_;
            gathered_ = true;
            return true;
        }

        // Copies count floats of the host to a tensor of one row on the device.
        static void copy_floats(dlib::resizable_tensor& t, const std::vector<float>& values)
        {
            t.set_size(1, static_cast<long long>(values.size()));
            std::memcpy(t.host_write_only(), values.data(), sizeof(float) * values.size());
        }

        // The constants of the Mamba-3 layers and the biases of the experts, to the device.
        void copy_constants()
        {
            const size_t H = static_cast<size_t>(m_.ssm_heads), P = static_cast<size_t>(m_.ssm_head_dim);
            const size_t N = static_cast<size_t>(m_.ssm_state), R = static_cast<size_t>(m_.ssm_rank);
            std::vector<mamba_constants> constants(m_.layers.size());
            std::vector<dlib::resizable_tensor> biases(m_.layers.size());
            std::vector<float> packed;
            for (size_t i = 0; i < m_.layers.size(); ++i)
            {
                const hybrid_layer& L = m_.layers[i];
                packed.assign(L.expert_bias, L.expert_bias + m_.n_experts);
                copy_floats(biases[i], packed);
                if (!L.mamba) continue;
                mamba_constants& k = constants[i];
                packed.assign(L.b_norm, L.b_norm + N);
                packed.insert(packed.end(), L.c_norm, L.c_norm + N);
                copy_floats(k.norms, packed);
                // The biases of the inputs then of the outputs of each head, as its factors below.
                packed.clear();
                for (size_t h = 0; h < H; ++h)
                {
                    packed.insert(packed.end(), L.b_bias + h * R * N, L.b_bias + (h + 1) * R * N);
                    packed.insert(packed.end(), L.c_bias + h * R * N, L.c_bias + (h + 1) * R * N);
                }
                copy_floats(k.bias, packed);
                packed.assign(L.dt_bias, L.dt_bias + H);
                packed.insert(packed.end(), L.skip, L.skip + H);
                copy_floats(k.misc, packed);
                packed.clear();
                for (size_t h = 0; h < H; ++h)
                {
                    packed.insert(packed.end(), L.mimo_x + h * R * P, L.mimo_x + (h + 1) * R * P);
                    packed.insert(packed.end(), L.mimo_z + h * R * P, L.mimo_z + (h + 1) * R * P);
                }
                copy_floats(k.mxz, packed);
                packed.assign(L.mimo_o, L.mimo_o + H * R * P);
                copy_floats(k.mo, packed);
            }
            constants_.swap(constants);
            expert_bias_.swap(biases);
        }

        /*
            The tiles of the expansions of the products of a longer pass, for every matrix a layer
            expands: tiles of floats, the values of a hybrid decoder reaching beyond the halves.
        */
        void reserve_tiles()
        {
            size_t tile_values = 0;
            auto count = [&](const weight_matrix& W) {
                if (!W.valid()) return;
                tile_values = std::max(tile_values, tensor_offload::tile_values(W, 1, dlib::gguf_precision::single));
            };
            for (const hybrid_layer& L : m_.layers)
                for (const weight_matrix* W : { &L.ssm_in, &L.ssm_dyn, &L.wq, &L.wa_k, &L.wb_k, &L.wa_v, &L.wb_v,
                    &L.shift_k, &L.shift_v, &L.noise, &L.gate, &L.wo, &L.router, &L.latent_down, &L.latent_up,
                    &L.shared_up, &L.shared_down })
                    count(*W);
            // The logits of the rows of a pass that asks for all of them.
            count(m_.output);
            tensor_offload::reserve_buffer(o_.tile_, tile_values);
        }

        // The n rows of cols floats of a buffer that start first floats in, as a tensor.
        static dlib::alias_tensor_instance view(dlib::resizable_tensor& buffer, long n, long cols, long first = 0)
        {
            dlib::alias_tensor a(n, cols);
            return a(buffer, static_cast<size_t>(first));
        }

        // The same rows as a tensor whose rows are its rows of nc() values, which tt::geodesic_update() turns.
        static dlib::alias_tensor_instance rows_of(dlib::resizable_tensor& buffer, long n, long cols, long first = 0)
        {
            dlib::alias_tensor a(n, 1, 1, cols);
            return a(buffer, static_cast<size_t>(first));
        }

        // Copies count floats of the host to the start of the view dst of the device.
        void upload(dlib::tensor& dst, const float* src, size_t count)
        {
#if defined(DLIB_USE_CUDA)
            // A copy of the buffer is still running only before the wait of the layer that follows.
            float* staging = to_device_.reserve(count);
            std::memcpy(staging, src, sizeof(float) * count);
            cuda_check(cudaMemcpyAsync(dst.device(), staging, sizeof(float) * count, cudaMemcpyHostToDevice, 0),
                "copy of the activations to the device");
#else
            std::memcpy(dst.host(), src, sizeof(float) * count);
#endif
        }

        // The first count floats of the view src of the device, once the device has computed them.
        const float* download(const dlib::tensor& src, size_t count)
        {
#if defined(DLIB_USE_CUDA)
            float* staging = from_device_.reserve(count);
            cuda_check(cudaMemcpyAsync(staging, src.device(), sizeof(float) * count, cudaMemcpyDeviceToHost, 0),
                "copy of the activations from the device");
            cuda_check(cudaStreamSynchronize(0), "computation of a layer on the device");
            return staging;
#else
            (void)count;
            return src.host();
#endif
        }

        /*
            The first count floats of a, followed by the first more floats of b when b is not null,
            in one buffer of the host, the device being waited for once.
        */
        const float* download_two(const dlib::tensor& a, size_t count, const dlib::tensor* b, size_t more)
        {
            if (!b) more = 0;
#if defined(DLIB_USE_CUDA)
            float* staging = from_device_.reserve(count + more);
            cuda_check(cudaMemcpyAsync(staging, a.device(), sizeof(float) * count, cudaMemcpyDeviceToHost, 0),
                "copy of the activations from the device");
            if (more > 0)
                cuda_check(cudaMemcpyAsync(staging + count, b->device(), sizeof(float) * more, cudaMemcpyDeviceToHost,
                    0), "copy of the logits from the device");
            cuda_check(cudaStreamSynchronize(0), "computation of a layer on the device");
            return staging;
#else
            joined_.resize(count + more);
            std::memcpy(joined_.data(), a.host(), sizeof(float) * count);
            if (more > 0) std::memcpy(joined_.data() + count, b->host(), sizeof(float) * more);
            return joined_.data();
#endif
        }

        // Runs f, a failure of the device becoming a device_failure.
        template <typename F>
        void guarded(F&& f)
        {
            try
            {
                if (test_fails_at_ > 0 && ++test_calls_ == test_fails_at_)
                {
                    test_fails_at_ = 0;
                    throw std::runtime_error(test_memory_ ? "out of memory, failure of the tests"
                        : "failure of the tests");
                }
                f();
            }
            catch (const device_failure&)
            {
                settle();
                throw;
            }
            catch (const std::exception& e)
            {
                settle();
                throw device_failure(e.what(), lack_of_memory(e));
            }
        }

        // Reads the failure the tests ask for (test_hybrid_failure()), once each time they ask.
        void read_test_failure()
        {
            const std::string asked = test_hybrid_failure();
            if (asked == test_asked_) return;
            test_asked_ = asked;
            test_calls_ = 0;
            test_loses_ = asked.compare(0, 5, "lost:") == 0;
            test_memory_ = asked.compare(0, 7, "memory:") == 0;
            const size_t colon = asked.find(':');
            test_fails_at_ = std::max(0L, std::atol(asked.c_str() + (colon == std::string::npos ? 0 : colon + 1)));
        }

        // As tensor_layer_pass::settle().
        static void settle()
        {
#if defined(DLIB_USE_CUDA)
            cudaStreamSynchronize(0);
#endif
        }

        tensor_offload& o_;
        const hybrid_model m_;
        long n_ = 0;
        std::vector<segment> segments_;
        // The floats of the state of a Mamba-3 layer, and the widths of the widest rows of the buffers.
        long layer_state_ = 0;
        long in_width_ = 1, dyn_width_ = 1, inner_width_ = 1, attention_width_ = 1, shared_width_ = 1;
        std::vector<layer_copies> copies_;
        const tensor_offload::copy* output_ = nullptr;
        bool gathered_ = false;
        unsigned long long erased_ = 0;
        // The experts of the device cannot serve: the passes stay with the processor.
        bool broken_ = false;
        std::vector<mamba_constants> constants_;
        std::vector<dlib::resizable_tensor> expert_bias_;
        // The hidden states, the outputs of the blocks, and the buffers of the layers.
        dlib::resizable_tensor x_, g_, up_, proj_, dyn_, inner_, attention_;
        dlib::resizable_tensor router_, picks_, weights_, latent_, expert_up_, expert_out_, routed_, shared_, logits_;
        std::unordered_map<int, device_state> states_;
        size_t reserved_ = 0;
        unsigned long long clock_ = 0;
        // The failure the tests ask for: its text, the layer that fails, the layers computed since, its kind.
        std::string test_asked_;
        long test_fails_at_ = 0;
        long test_calls_ = 0;
        bool test_memory_ = false;
        bool test_loses_ = false;
#if defined(DLIB_USE_CUDA)
        // The rows that cross the bus, each way.
        pinned_floats to_device_, from_device_;
#else
        std::vector<float> joined_;
#endif
    };

    size_t tensor_offload::pass_room() const
    {
        return (pass_ ? pass_->page_room() : 0) + (hybrid_ ? hybrid_->state_room() : 0);
    }

    size_t tensor_offload::release_pass_pages()
    {
        size_t freed = pass_ ? pass_->release_pages() : 0;
        if (hybrid_)
        {
            const size_t states = hybrid_->release_states();
            if (states > 0) d_.release(states);
            freed += states;
        }
        return freed;
    }

    std::unique_ptr<layer_pass> tensor_offload::make_layer_pass(const dense_model& model)
    {
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
        // The routing of dlib takes products only.
        (void)model;
        return std::unique_ptr<layer_pass>();
#else
        if (d_.forced < 0 || model.layers.empty()) return std::unique_ptr<layer_pass>();
        return std::unique_ptr<layer_pass>(new tensor_layer_pass(*this, model));
#endif
    }

    std::unique_ptr<hybrid_pass> tensor_offload::make_hybrid_pass(const hybrid_model& model)
    {
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
        // The routing of dlib takes products only.
        (void)model;
        return std::unique_ptr<hybrid_pass>();
#else
        if (d_.forced < 0) return std::unique_ptr<hybrid_pass>();
        std::string why;
        if (!tensor_hybrid_pass::computes(*this, model, why))
        {
            d_.message(ALBIREO_LOG_INFO, "device: the layers of '" + model_ + "' stay with the processor, which "
                "hands their products to the device one by one (" + why + ")");
            return std::unique_ptr<hybrid_pass>();
        }
        return std::unique_ptr<hybrid_pass>(new tensor_hybrid_pass(*this, model));
#endif
    }

    bool tensor_device::impl::make_room(size_t bytes, const tensor_offload* requester)
    {
        // A matrix larger than the budget, or than the ceiling a card short of memory left, does not fit.
        const size_t limit = ceiling();
        if (bytes > limit) return false;
        std::lock_guard<std::mutex> lock(registry_m);
        std::vector<tensor_offload*> idle;
        for (tensor_offload* o : offloads)
            if (o != requester && !o->busy() && o->copy_bytes() > 0) idle.push_back(o);
        std::sort(idle.begin(), idle.end(),
            [](const tensor_offload* a, const tensor_offload* b) { return a->last_use() < b->last_use(); });
        const size_t room = limit - bytes;
        const size_t target = room - std::min(room, limit / 16);
        for (tensor_offload* o : idle)
        {
            const size_t current = resident.load();
            // The copies beyond the target under the ceiling, or the memory the card lacks beside bytes more.
            const size_t over = std::max(current > target ? current - target : size_t(0), card_shortfall(bytes));
            if (over == 0) break;
            const size_t freed = o->evict_copies(over);
            ++evictions;
            evicted_bytes += freed;
            message(o->reported_eviction() ? ALBIREO_LOG_DEBUG : ALBIREO_LOG_INFO, "device: copies of '"
                + o->model() + "', without requests, leave the device for '" + requester->model() + "' ("
                + megabytes(freed) + ", " + megabytes(o->copy_bytes()) + " stay)");
        }
        return resident.load() + bytes <= ceiling() && card_shortfall(bytes) == 0;
    }

    size_t tensor_device::impl::relieve_card(tensor_offload& requester)
    {
        std::lock_guard<std::mutex> lock(registry_m);
        const size_t free_before = card_free();
        const size_t wanted = card_shortfall(0);
        if (wanted <= card_reserve_bytes / 2) card_low = false;
        if (wanted == 0) return 0;
        const size_t level = resident.load();
        // What the extended memory held on the card when it lacked memory, beside the copies.
        std::string held;
#if defined(DLIB_USE_CUDA)
        if (v2ram)
        {
            const dlib::extended_memory_stats st = dlib::get_extended_memory_stats();
            held = "; the extended memory held " + megabytes(st.device_bytes) + " of tensors, "
                + megabytes(st.scratch_bytes) + " of workspaces and " + megabytes(st.pooled_bytes) + " in its pool";
        }
#endif
        std::vector<tensor_offload*> idle;
        for (tensor_offload* o : offloads)
            if (o != &requester && !o->busy() && o->copy_bytes() > 0) idle.push_back(o);
        std::sort(idle.begin(), idle.end(),
            [](const tensor_offload* a, const tensor_offload* b) { return a->last_use() < b->last_use(); });
        size_t others = 0;
        for (tensor_offload* o : idle)
        {
            if (others >= wanted) break;
            others += o->evict_copies(wanted - others);
        }
        size_t own = 0;
        while (others + own < wanted)
        {
            const size_t freed = requester.drop_last_copy();
            if (freed == 0) break;
            own += freed;
        }
        const size_t freed = others + own;
        // The copies count as room again (charged_bytes()) as soon as the driver reports the card relieved.
        card_low = card_shortfall(0) > card_reserve_bytes / 2;
        if (freed == 0) return 0;
        const size_t cap = resident.load();
        card_cap = cap;
        card_cap_met = false;
        card_roomy_since = 0;
        ++card_releases;
        card_released_bytes += freed;
        /*
            A release within the period of the last rise: the readings found more room than the passes
            left.  Its level then bounds the next rises, the level of the last of the releases that
            follow one another, and their period doubles at the first of them.
        */
        const long long now = now_ns();
        const long long base = card_raise_ms();
        long long period = std::max(card_period_ms.load(), base);
        const long long raised_at = card_raised_at.load();
        if (raised_at > 0 && now - raised_at < period * 1000000LL)
        {
            if (card_rise_unreleased.exchange(false))
            {
                period = std::min(period * 2, std::max(base, base * card_period_growth));
                card_period_ms = period;
            }
            card_short_level = level;
        }
        card_released_at = now;
        const size_t bound = card_short_level.load();
        message(ALBIREO_LOG_INFO, "device: the card had " + megabytes(free_before) + " free, less than half of the "
            + megabytes(card_reserve_bytes) + " the copies leave to the passes, the libraries and the other programs, "
            "with " + megabytes(level) + " of copies" + held + "; " + megabytes(freed) + " of copies leave it ("
            + megabytes(own) + " of '" + requester.model() + "', which keeps " + megabytes(requester.copy_bytes())
            + ", and " + megabytes(others) + " of the models without requests); the copies keep to " + megabytes(cap)
            + " until the card has kept room for more during " + duration_text(period)
            + (bound == std::numeric_limits<size_t>::max() ? std::string() : ", and then stay "
            + megabytes(card_cap_step) + " below the " + megabytes(bound) + " of copies of a release after a rise"));
        return freed;
    }

    void tensor_device::impl::raise_card_cap(long long now, bool after_gap)
    {
        size_t cap = card_cap.load();
        if (cap == std::numeric_limits<size_t>::max()) return;
        /*
            The memory free beside the reserve, with the buffers the pool of the extended memory keeps
            for the copies and the passes, up to half the reserve: the other programs cannot take them.
        */
        size_t free_bytes = card_free();
#if defined(DLIB_USE_CUDA)
        if (v2ram && free_bytes != std::numeric_limits<size_t>::max())
            free_bytes += std::min(dlib::get_extended_memory_stats().pooled_bytes, card_reserve_bytes / 2);
#endif
        const size_t room = free_bytes > card_reserve_bytes ? free_bytes - card_reserve_bytes : 0;
        if (room < card_cap_step)
        {
            card_roomy_since = 0;
            return;
        }
        const long long since = card_roomy_since.load();
        if (since == 0)
        {
            card_roomy_since = now;
            card_roomy_least = room;
            return;
        }
        const size_t least = std::min(card_roomy_least.load(), room);
        card_roomy_least = least;
        const long long base = card_raise_ms();
        // A card that kept its copies for card_forget_periods periods since its last release: its level and period go.
        size_t level = card_short_level.load();
        const long long released_at = card_released_at.load();
        if (level != std::numeric_limits<size_t>::max() && now - released_at > base * card_forget_periods * 1000000LL)
        {
            card_short_level = std::numeric_limits<size_t>::max();
            card_period_ms = 0;
            level = std::numeric_limits<size_t>::max();
        }
        // The ceiling moves only for a copy that waits for it, by half the least room the readings found.
        const long long period = std::max(card_period_ms.load(), base);
        if (after_gap || now - since < period * 1000000LL || !card_cap_met.load()) return;
        size_t step = std::max(card_cap_step, least / 2);
        // Below the copies the card last lacked memory with, by card_cap_step.
        const bool bounded = level != std::numeric_limits<size_t>::max();
        if (bounded)
        {
            const size_t limit = level > card_cap_step ? level - card_cap_step : 0;
            if (limit <= cap)
            {
                card_roomy_since = now;
                card_roomy_least = room;
                return;
            }
            step = std::min(step, limit - cap);
        }
        const bool lifted = !bounded && budget - std::min(budget, cap) <= step;
        const size_t raised = lifted ? std::numeric_limits<size_t>::max() : cap + step;
        if (!card_cap.compare_exchange_strong(cap, raised)) return;
        card_cap_met = false;
        card_roomy_since = now;
        card_roomy_least = room;
        card_raised_at = now;
        card_rise_unreleased = true;
        ++generation;
        message(ALBIREO_LOG_INFO, "device: the card kept " + megabytes(least) + " of room at least beside the "
            + megabytes(card_reserve_bytes) + " of its reserve during " + duration_text(period) + "; the copies may "
            "take " + (lifted ? "their whole budget again, " + megabytes(budget) : "up to " + megabytes(raised))
            + (bounded ? ", " + megabytes(card_cap_step) + " below the " + megabytes(level) + " of copies the card "
            "lacked memory with" : ""));
    }

    tensor_device::tensor_device(const json& config, thread_pool& pool, log_function log)
        : impl_(new impl(config, pool, std::move(log)))
    {
        impl& d = *impl_;
        const memory_info mem = read_memory_info();
        const size_t available = static_cast<size_t>(mem.available);
        const size_t requested = static_cast<size_t>(std::max<long long>(0, config["offload_mb"].as_int(0))) << 20;
        const std::string cache_dir = config["cache_dir"].str();
        const std::string device = config["device"].str();
        d.min_tokens = std::max<long>(1, static_cast<long>(config["offload_min_tokens"].as_int(1)));
        const std::string routing = config["routing"].str("auto");
        d.forced = routing == "device" ? 1 : routing == "host" ? -1 : 0;
        d.timed_passes = config["timed_passes"].as_bool(true);
        const std::string precision = config["gemm_precision"].str("auto");
        d.forced_precision = precision == "single" ? static_cast<int>(dlib::gguf_precision::single)
            : precision == "tf32" ? static_cast<int>(dlib::gguf_precision::tf32)
            : precision == "half" ? static_cast<int>(dlib::gguf_precision::half) : -1;

#if defined(DLIB_USE_CUDA)
        d.backend = "cuda";
        std::string older;
        const std::vector<int> cards = usable_cards(older);
        int dev = -1;
        if (!device.empty())
        {
            dev = std::atoi(device.c_str());
            if (std::find(cards.begin(), cards.end(), dev) == cards.end())
            {
                cudaDeviceProp p;
                if (dev >= 0 && cudaGetDeviceProperties(&p, dev) == cudaSuccess)
                    throw std::runtime_error(too_old(card_text(p)));
                throw std::runtime_error("there is no graphics processor " + device);
            }
        }
        else
        {
            // The card with the most memory.
            size_t most = 0;
            for (int i : cards)
            {
                cudaDeviceProp p;
                if (cudaGetDeviceProperties(&p, i) == cudaSuccess && (dev < 0 || p.totalGlobalMem > most))
                {
                    most = p.totalGlobalMem;
                    dev = i;
                }
            }
            if (dev < 0)
                throw std::runtime_error(older.empty() ? "no NVIDIA graphics processor was found" : too_old(older));
        }
        dlib::cuda::set_device(dev);
        d.cuda_device = dev;
        d.name = dlib::cuda::get_device_name(dev);

        if (config["v2ram"].as_bool(true) && !dlib::extended_memory_enabled())
        {
            dlib::extended_memory_options o;
            if (!cache_dir.empty())
            {
                const std::string store = join(cache_dir, "v2ram");
                if (make_folder(store)) o.store_path = store;
            }
            if (o.store_path.empty()) o.store_path = dlib::default_extended_memory_store_path();
            o.store_bytes = static_cast<size_t>(std::max<long long>(0, config["v2ram_max_mb"].as_int(0))) << 20;
            /*
                The memory of the card is not given back while the engine is idle.  The idle
                release of the extended memory evicts blocks on its observation thread, while
                the scheduler takes the device pointers of the same blocks without its lock: a
                request that arrives during a release could compute with a buffer already given
                back.  idle_release_ms stays at 0 until the release runs on the thread that
                computes.
            */
            o.idle_release_ms = 0;
            try
            {
                d.v2ram = dlib::enable_extended_memory(o);
                if (!d.v2ram)
                    d.message(ALBIREO_LOG_WARNING, "device: the extended memory did not start (the folder of its file "
                        "is too slow); the models use the memory of the card only");
            }
            catch (const std::exception& e)
            {
                d.message(ALBIREO_LOG_WARNING, std::string("device: the extended memory did not start: ") + e.what());
            }
        }
        else
        {
            d.v2ram = dlib::extended_memory_enabled();
        }

        if (requested > 0)
            d.budget = requested;
        else if (d.v2ram)
        {
            const dlib::extended_memory_stats s = dlib::get_extended_memory_stats();
            /*
                The copies stay within the memory of the card, less what the products, the matrices
                that cross the bus for a long prompt and cuBLAS take: beyond it, the extended memory
                would bring them over the bus and through its file at each pass, which a generated
                token then waits for, and the matrices left out run on the processor from their
                quantized weights.  A size given to the file of the extended memory (v2ram_max_mb)
                lets the copies go beyond the card into it.
            */
            const size_t reserve = std::min(card_reserve_bytes, s.vram_budget / 4);
            d.budget = s.vram_budget - reserve;
            if (config["v2ram_max_mb"].as_int(0) > 0) d.budget += s.store_capacity;
        }
        else
        {
            size_t free_bytes = 0, total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) free_bytes = 0;
            // Every tensor also has a copy in the memory of the host.
            d.budget = std::min(static_cast<size_t>(free_bytes * 0.8), available / 2);
        }
        if (d.v2ram) d.card_bytes = dlib::get_extended_memory_stats().vram_budget;
        d.message(ALBIREO_LOG_INFO, "device: " + d.name + " through CUDA, " + (d.v2ram ? "extended memory on, " : "")
            + "weights in their GGUF formats up to " + megabytes(d.budget));
        d.name += d.v2ram ? " (CUDA, V\xC2\xB2" "RAM)" : " (CUDA)";
#elif defined(DLIB_USE_NPU)
        d.backend = "openvino";
        if (!device.empty()) set_environment("DLIB_NPU_DEVICE", device);
        if (!cache_dir.empty())
        {
            const std::string graphs = join(cache_dir, "openvino");
            if (make_folder(graphs)) default_environment("DLIB_NPU_CACHE_DIR", graphs);
        }
        // The copies of the weights in single precision on the host, and their copies in
        // half precision for the devices, which share the memory of the host.
        d.budget = requested > 0 ? requested : available / 4;
        default_environment("DLIB_NPU_RESIDENT_MB", std::to_string((d.budget >> 21) + 256));
        // Measures and tests need the graphs before the products they time.
        dlib::npu::set_synchronous_compilation(config["benchmark"].as_bool(false) || d.forced > 0);
        dlib::npu::set_routing(d.forced > 0 ? dlib::npu::routing::always
            : d.forced < 0 ? dlib::npu::routing::never : dlib::npu::routing::automatic);
        if (!dlib::npu::is_available())
            throw std::runtime_error("no NPU or Intel graphics processor was found"
                + (device.empty() ? std::string() : " for '" + device + "'") + ": " + dlib::npu::unavailable_reason());
        d.name = dlib::npu::device_name() + " (OpenVINO " + dlib::npu::runtime_version() + ")";
        d.message(ALBIREO_LOG_INFO, "device: " + d.name + ", weights in single precision up to " + megabytes(d.budget));
#else
        d.backend = "dlib";
        d.budget = requested > 0 ? requested : available / 4;
        d.name = "the host code of dlib";
        d.message(ALBIREO_LOG_INFO, "device: host code of dlib, weights in their GGUF formats up to "
            + megabytes(d.budget));
#endif
    }

    tensor_device::~tensor_device()
    {
    }

    std::unique_ptr<matmul_offload> tensor_device::make_offload(const std::string& model)
    {
        return std::unique_ptr<matmul_offload>(new tensor_offload(*impl_, model));
    }

    bool tensor_device::bind_thread()
    {
        return impl_->bind_thread();
    }

    json tensor_device::stats() const
    {
        const impl& d = *impl_;
        json s = json::object();
        s["backend"] = d.backend;
        s["name"] = d.name;
        s["weights_bytes"] = static_cast<unsigned long long>(d.resident.load());
        s["weights_budget"] = static_cast<unsigned long long>(d.budget);
        // Beyond these bytes of copies, the products of fewer than 8 tokens stay on the processor.
        if (d.card_bytes != std::numeric_limits<size_t>::max())
            s["card_bytes"] = static_cast<unsigned long long>(d.card_bytes);
        s["device_products"] = d.device_products.load();
        s["host_products"] = d.host_products.load();
        s["device_seconds"] = d.device_us.load() / 1e6;
        s["host_seconds"] = d.host_us.load() / 1e6;
        s["failures"] = d.failures.load();
        // The passes whose layers ran on the device (layer_pass), and their tokens.
        s["layer_passes"] = d.layer_passes.load();
        s["layer_pass_tokens"] = d.layer_pass_tokens.load();
        // The passes the device attended itself, and the bytes of its copies of keys and values.
        s["attention_passes"] = d.attention_passes.load();
        s["kv_bytes"] = static_cast<unsigned long long>(d.kv_page_bytes.load());
        s["disabled"] = d.disabled.load();
        s["evictions"] = d.evictions.load();
        s["evicted_bytes"] = d.evicted_bytes.load();
        // The copies given back while the card kept less than half of its reserve free (relieve_card()).
        s["card_releases"] = d.card_releases.load();
        s["card_released_bytes"] = d.card_released_bytes.load();
        // The ceiling of the copies since such a release, null while the budget alone bounds them.
        const size_t cap = d.card_cap.load();
        s["card_cap_bytes"] = cap == std::numeric_limits<size_t>::max() ? json()
            : json(static_cast<unsigned long long>(cap));
        // The copies the card last lacked memory with, which bound the ceiling, and the period of its rises.
        const size_t level = d.card_short_level.load();
        s["card_short_bytes"] = level == std::numeric_limits<size_t>::max() ? json()
            : json(static_cast<unsigned long long>(level));
        s["card_raise_ms"] = std::max(d.card_period_ms.load(), card_raise_ms());
        // The copies charged to the commit of the engine, which the guard of the keys and values counts as room.
        s["commit_charged_bytes"] = static_cast<unsigned long long>(d.charged_bytes());
#if defined(DLIB_USE_NPU) && !defined(DLIB_USE_CUDA)
        for (const auto& op : dlib::npu::get_statistics())
        {
            if (op.name != "gemm") continue;
            json g = json::object();
            g["device_calls"] = op.device_calls;
            g["host_calls"] = op.host_calls;
            g["graphs"] = op.graphs;
            g["compile_failures"] = op.compile_failures;
            g["rejected"] = op.rejected;
            g["device_seconds"] = op.device_seconds;
            g["compile_seconds"] = op.compile_seconds;
            const std::vector<std::string> names = dlib::npu::device_names();
            json by = json::object();
            const size_t n = std::min(names.size(), op.calls_by_device.size());
            for (size_t i = 0; i < n; ++i) by[names[i]] = op.calls_by_device[i];
            g["calls_by_device"] = by;
            s["routing"] = g;
        }
#else
        json routes = json::array();
        {
            std::lock_guard<std::mutex> lock(d.m);
            for (const auto& kv : d.routes) routes.push_back(kv.second);
        }
        s["routes"] = routes;
#endif
        return s;
    }

    json tensor_device::memory() const
    {
#if defined(DLIB_USE_CUDA)
        if (!dlib::extended_memory_enabled()) return json();
        const dlib::extended_memory_stats s = dlib::get_extended_memory_stats();
        json m = json::object();
        m["vram_budget"] = static_cast<unsigned long long>(s.vram_budget);
        m["device_bytes"] = static_cast<unsigned long long>(s.device_bytes);
        m["device_peak_bytes"] = static_cast<unsigned long long>(s.device_peak_bytes);
        m["scratch_bytes"] = static_cast<unsigned long long>(s.scratch_bytes);
        m["pinned_bytes"] = static_cast<unsigned long long>(s.pinned_bytes);
        m["store_bytes"] = static_cast<unsigned long long>(s.store_bytes);
        m["store_capacity"] = static_cast<unsigned long long>(s.store_capacity);
        m["pooled_bytes"] = static_cast<unsigned long long>(s.pooled_bytes);
        m["device_free_bytes"] = static_cast<unsigned long long>(s.device_free_bytes);
        m["managed_blocks"] = static_cast<unsigned long long>(s.managed_blocks);
        m["evictions"] = static_cast<unsigned long long>(s.evictions);
        m["restores"] = static_cast<unsigned long long>(s.restores);
        m["prefetch_hits"] = static_cast<unsigned long long>(s.prefetch_hits);
        m["h2d_bytes"] = s.h2d_bytes;
        m["d2h_bytes"] = s.d2h_bytes;
        m["cycle_locked"] = s.cycle_locked;
        return m;
#else
        return json();
#endif
    }

    const char* tensor_device::backend_name()
    {
#if defined(DLIB_USE_CUDA)
        return "cuda";
#elif defined(DLIB_USE_NPU)
        return "openvino";
#else
        return "dlib";
#endif
    }

    json tensor_device::describe(std::string& backend, std::string& runtime, std::string& reason, std::string& code,
        json& args)
    {
        json devices = json::array();
#if defined(DLIB_USE_CUDA)
        backend = "cuda";
        int version = 0;
        if (cudaRuntimeGetVersion(&version) == cudaSuccess)
            runtime = "CUDA " + std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
        int driver = 0;
        if (cudaDriverGetVersion(&driver) != cudaSuccess || driver == 0)
        {
            reason = "no NVIDIA driver is installed";
            code = "no_nvidia_driver";
            return devices;
        }
        if (driver < version)
        {
            const std::string supported = std::to_string(driver / 1000) + "." + std::to_string((driver % 1000) / 10);
            reason = "the NVIDIA driver supports CUDA " + supported + ", this engine needs " + runtime
                + "; update the driver";
            code = "old_nvidia_driver";
            args["driver"] = "CUDA " + supported;
            args["runtime"] = runtime;
            return devices;
        }
        std::string older;
        for (int i : usable_cards(older))
        {
            cudaDeviceProp p;
            if (cudaGetDeviceProperties(&p, i) != cudaSuccess) continue;
            json d = json::object();
            d["type"] = "gpu";
            d["id"] = std::to_string(i);
            d["name"] = std::string(p.name);
            d["memory"] = static_cast<unsigned long long>(p.totalGlobalMem);
            d["compute_capability"] = std::to_string(p.major) + "." + std::to_string(p.minor);
            devices.push_back(d);
        }
        if (devices.empty() && older.empty())
        {
            reason = "no NVIDIA graphics processor was found";
            code = "no_nvidia_card";
        }
        else if (devices.empty())
        {
            reason = too_old(older);
            code = "old_nvidia_card";
            args["card"] = older;
            args["cc"] = std::to_string(ALBIREO_CUDA_MIN_CC / 10) + "." + std::to_string(ALBIREO_CUDA_MIN_CC % 10);
        }
#elif defined(DLIB_USE_NPU)
        backend = "openvino";
        runtime = "OpenVINO " + dlib::npu::runtime_version();
        // Why the plugins of OpenVINO left a device out, as they report it: the reason of an
        // engine that cannot run, else the devices missing beside those found.
        const std::string why = dlib::npu::unavailable_reason();
        if (!dlib::npu::is_available())
        {
            // A machine without the devices gets no_intel_device; a runtime or a plugin that
            // failed, or the routing disabled by DLIB_NPU, gets the detail of the failure.
            if (why.empty() || no_device_present(why))
            {
                reason = "no NPU or Intel graphics processor was found" + (why.empty() ? std::string() : ": " + why);
                code = "no_intel_device";
            }
            else
            {
                reason = "no NPU or Intel graphics processor could be used: " + why;
                code = "intel_device_unusable";
                args["detail"] = why;
            }
            return devices;
        }
        reason = why;
        // "NPU, Intel(R) AI Boost + GPU, Intel(R) Graphics"
        const std::string all = dlib::npu::device_name();
        size_t start = 0;
        while (start < all.size())
        {
            size_t end = all.find(" + ", start);
            if (end == std::string::npos) end = all.size();
            const std::string one = all.substr(start, end - start);
            start = end + 3;
            const size_t comma = one.find(", ");
            const std::string id = one.substr(0, comma);
            const std::string full = comma == std::string::npos ? id : one.substr(comma + 2);
            json d = json::object();
            const std::string kind = id.substr(0, 3);
            d["type"] = kind == "NPU" ? "npu" : kind == "GPU" ? "gpu" : "cpu";
            d["id"] = id;
            d["name"] = full;
            devices.push_back(d);
        }
        if (devices.empty())
        {
            reason = "no NPU or Intel graphics processor was found";
            code = "no_intel_device";
        }
#else
        backend = "dlib";
        runtime = "dlib host code";
        (void)reason;
        (void)code;
        (void)args;
#endif
        return devices;
    }

}
