// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "sensors.h"

#include <dxgi.h>
#include <netlistmgr.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace albireo
{
namespace training
{
namespace win
{
    host_profile read_host_profile(const std::wstring& folder)
    {
        host_profile h;
        const DWORD processors = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
        if (processors > 0)
            h.logical_processors = static_cast<int>(processors);
        MEMORYSTATUSEX memory = {};
        memory.dwLength = sizeof(memory);
        if (GlobalMemoryStatusEx(&memory))
            h.memory_gib = static_cast<double>(memory.ullTotalPhys) / 1073741824.0;
        // 128: no battery; 255: the state is unknown.
        SYSTEM_POWER_STATUS power = {};
        h.battery = GetSystemPowerStatus(&power) && power.BatteryFlag != 128 && power.BatteryFlag != 255;
        ULARGE_INTEGER free_bytes = {}, total = {}, free_total = {};
        if (!folder.empty() && GetDiskFreeSpaceExW(folder.c_str(), &free_bytes, &total, &free_total))
            h.volume_gib = static_cast<double>(total.QuadPart) / 1073741824.0;
        // The cards that DXGI gives, the adapter of the software renderer of Windows aside, and their makers.
        typedef HRESULT (WINAPI* create_factory)(REFIID, void**);
        const HMODULE dxgi = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        const create_factory create = dxgi ? reinterpret_cast<create_factory>(
            reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory1"))) : nullptr;
        IDXGIFactory1* factory = nullptr;
        if (create && SUCCEEDED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) && factory)
        {
            double largest = 0;
            IDXGIAdapter1* adapter = nullptr;
            for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i)
            {
                if (!adapter)
                    break;
                DXGI_ADAPTER_DESC1 d = {};
                if (SUCCEEDED(adapter->GetDesc1(&d)) && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE))
                {
                    largest = std::max(largest, static_cast<double>(d.DedicatedVideoMemory) / 1073741824.0);
                    if (d.VendorId == 0x10DE)
                        h.nvidia = true;
                    else if (d.VendorId == 0x8086)
                        h.intel_graphics = true;
                }
                adapter->Release();
                adapter = nullptr;
            }
            factory->Release();
            h.card_memory_gib = largest;
        }
        return h;
    }

    namespace
    {
        typedef int(__cdecl* nvml_void_fn)();
        typedef int(__cdecl* nvml_count_fn)(unsigned int*);
        typedef int(__cdecl* nvml_handle_fn)(unsigned int, void**);
        struct nvml_utilization { unsigned int gpu, memory; };
        typedef int(__cdecl* nvml_utilization_fn)(void*, nvml_utilization*);
        typedef int(__cdecl* nvml_uint_fn)(void*, int, unsigned int*);
        struct nvml_margin { unsigned int version; int margin; };
        typedef int(__cdecl* nvml_margin_fn)(void*, nvml_margin*);
        typedef int(__cdecl* nvml_reasons_fn)(void*, unsigned long long*);

        unsigned long long ticks(const FILETIME& t)
        {
            return (static_cast<unsigned long long>(t.dwHighDateTime) << 32) | t.dwLowDateTime;
        }

        // The network list manager and its cost interface, as Windows declares them.
        const CLSID clsid_network_list = {0xDCB00C01, 0x570F, 0x4A9B, {0x8D, 0x69, 0x19, 0x9F, 0xDB, 0xA5, 0x72, 0x3B}};
        const IID iid_network_cost = {0xDCB00008, 0x570F, 0x4A9B, {0x8D, 0x69, 0x19, 0x9F, 0xDB, 0xA5, 0x72, 0x3B}};

        /*
            The cards DXGI lists, the adapter of the software renderer of Windows aside, by their name in the counters
            GPU Engine (luid_<high>_<low>, in small letters), with the identifier of their maker: 0x10DE for NVIDIA,
            0x8086 for Intel. A device of computation alone, as an NPU, is a card of the counters that DXGI does not
            list.
        */
        std::vector<std::pair<std::string, unsigned int>> card_makers()
        {
            std::vector<std::pair<std::string, unsigned int>> out;
            typedef HRESULT (WINAPI* create_factory)(REFIID, void**);
            // Loaded once for the life of the process, which reads the list again now and then.
            static const HMODULE dxgi = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            const create_factory create = dxgi ? reinterpret_cast<create_factory>(
                reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory1"))) : nullptr;
            IDXGIFactory1* factory = nullptr;
            if (!create || FAILED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) || !factory)
                return out;
            IDXGIAdapter1* adapter = nullptr;
            for (UINT i = 0; i < 16 && factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i)
            {
                if (!adapter)
                    break;
                DXGI_ADAPTER_DESC1 d = {};
                if (SUCCEEDED(adapter->GetDesc1(&d)) && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE))
                {
                    char name[48];
                    std::snprintf(name, sizeof(name), "luid_0x%08lx_0x%08lx",
                        static_cast<unsigned long>(d.AdapterLuid.HighPart),
                        static_cast<unsigned long>(d.AdapterLuid.LowPart));
                    out.push_back(std::make_pair(std::string(name), static_cast<unsigned int>(d.VendorId)));
                }
                adapter->Release();
                adapter = nullptr;
            }
            factory->Release();
            return out;
        }

        bool metered_connection()
        {
            INetworkCostManager* manager = nullptr;
            if (FAILED(CoCreateInstance(clsid_network_list, nullptr, CLSCTX_ALL, iid_network_cost,
                    reinterpret_cast<void**>(&manager))) || !manager)
                return false;
            DWORD cost = 0;
            const bool ok = SUCCEEDED(manager->GetCost(&cost, nullptr));
            manager->Release();
            return ok && cost != NLM_CONNECTION_COST_UNKNOWN && !(cost & NLM_CONNECTION_COST_UNRESTRICTED);
        }
    }

    host_sensors::host_sensors(const std::wstring& workspace_folder) : folder_(workspace_folder)
    {
        open_nvml();
        open_counters();
        ULARGE_INTEGER free_bytes = {}, total_bytes = {}, free_total = {};
        if (GetDiskFreeSpaceExW(folder_.c_str(), &free_bytes, &total_bytes, &free_total))
        {
            disk_free_ = static_cast<double>(free_bytes.QuadPart);
            disk_total_ = static_cast<double>(total_bytes.QuadPart);
        }
        wake_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        slow_ = std::thread([this] { measure_slow(); });
        // The counters of the engines opened once, so that the start of the service names them; their thread opens
        // them again while the component is on.
        if (open_card_counters())
            close_card_counters();
        card_makers_ = card_makers();
        cards_wake_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        cards_ = std::thread([this] { sample_cards(); });
    }

    void host_sensors::measure_slow()
    {
        CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        while (!stop_slow_)
        {
            metered_ = metered_connection();
            ULARGE_INTEGER free_bytes = {}, total_bytes = {}, free_total = {};
            if (GetDiskFreeSpaceExW(folder_.c_str(), &free_bytes, &total_bytes, &free_total))
            {
                disk_free_ = static_cast<double>(free_bytes.QuadPart);
                disk_total_ = static_cast<double>(total_bytes.QuadPart);
            }
            if (wake_) WaitForSingleObject(wake_, 10000);
            else Sleep(10000);
        }
        CoUninitialize();
    }

    host_sensors::~host_sensors()
    {
        stop_slow_ = true;
        if (wake_) SetEvent(wake_);
        if (cards_wake_) SetEvent(cards_wake_);
        if (slow_.joinable()) slow_.join();
        if (cards_.joinable()) cards_.join();
        if (wake_) CloseHandle(wake_);
        if (cards_wake_) CloseHandle(cards_wake_);
        if (query_) PdhCloseQuery(static_cast<PDH_HQUERY>(query_));
        if (nvml_)
        {
            const auto shutdown = reinterpret_cast<nvml_void_fn>(reinterpret_cast<void*>(
                GetProcAddress(nvml_, "nvmlShutdown")));
            if (shutdown) shutdown();
            FreeLibrary(nvml_);
        }
    }

    void host_sensors::open_nvml()
    {
        // The driver installs nvml.dll in System32; nothing is loaded from elsewhere.
        nvml_ = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!nvml_)
            return;
        auto proc = [this](const char* name) {
            return reinterpret_cast<void*>(GetProcAddress(nvml_, name));
        };
        const auto init = reinterpret_cast<nvml_void_fn>(proc("nvmlInit_v2"));
        const auto count = reinterpret_cast<nvml_count_fn>(proc("nvmlDeviceGetCount_v2"));
        const auto handle = reinterpret_cast<nvml_handle_fn>(proc("nvmlDeviceGetHandleByIndex_v2"));
        unsigned int n = 0;
        if (!init || !count || !handle || init() != 0 || count(&n) != 0 || n == 0 || handle(0, &device_) != 0)
        {
            FreeLibrary(nvml_);
            nvml_ = nullptr;
            device_ = nullptr;
            return;
        }
        get_utilization_ = proc("nvmlDeviceGetUtilizationRates");
        get_temperature_ = proc("nvmlDeviceGetTemperature");
        get_threshold_ = proc("nvmlDeviceGetTemperatureThreshold");
        get_margin_ = proc("nvmlDeviceGetMarginTemperature");
        get_reasons_ = proc("nvmlDeviceGetCurrentClocksEventReasons");
        if (!get_reasons_) get_reasons_ = proc("nvmlDeviceGetCurrentClocksThrottleReasons");
    }

    void host_sensors::open_counters()
    {
        PDH_HQUERY query = nullptr;
        if (PdhOpenQueryW(nullptr, 0, &query) != ERROR_SUCCESS)
            return;
        query_ = query;
        PDH_HCOUNTER thermal = nullptr, performance = nullptr;
        if (PdhAddEnglishCounterW(query, L"\\Thermal Zone Information(*)\\Temperature", 0, &thermal) == ERROR_SUCCESS)
            thermal_ = thermal;
        if (PdhAddEnglishCounterW(query, L"\\Processor Information(_Total)\\% Processor Performance", 0,
                &performance) == ERROR_SUCCESS)
            performance_ = performance;
        PdhCollectQueryData(query);
    }

    bool host_sensors::open_card_counters()
    {
        // The engines of the cards, in a query of their own: their instances, one for each engine of each card and
        // each process that uses it, may count in hundreds.
        PDH_HQUERY gpu = nullptr;
        if (PdhOpenQueryW(nullptr, 0, &gpu) != ERROR_SUCCESS)
            return false;
        PDH_HCOUNTER engines = nullptr;
        if (PdhAddEnglishCounterW(gpu, L"\\GPU Engine(*)\\Utilization Percentage", 0, &engines) != ERROR_SUCCESS)
        {
            PdhCloseQuery(gpu);
            return false;
        }
        gpu_query_ = gpu;
        gpu_engines_ = engines;
        cards_found_ = true;
        // A rate: the first collection gives the reference of the next one.
        PdhCollectQueryData(gpu);
        return true;
    }

    void host_sensors::close_card_counters()
    {
        if (gpu_query_)
            PdhCloseQuery(static_cast<PDH_HQUERY>(gpu_query_));
        gpu_query_ = nullptr;
        gpu_engines_ = nullptr;
    }

    void host_sensors::sample_cards()
    {
        typedef std::chrono::steady_clock clock;
        // A rate needs a second between two collections: the one that opens the query is the reference of the
        // next one, which a wake of the thread may not hasten.
        clock::time_point opened, collected, next_open = clock::now();
        /*
            A card that the list of DXGI does not name, a driver installed again or a card plugged in since, has the
            list read again, once a minute at most (0.9.0); a card it still does not name is a device of computation
            alone, as an NPU, which has it read again once an hour.
        */
        clock::time_point next_makers = clock::now(), unlisted_at = clock::now();
        std::set<std::string> unlisted;
        while (!stop_slow_)
        {
            bool on = false;
            std::vector<unsigned long> own;
            {
                std::lock_guard<std::mutex> lock(cards_m_);
                on = cards_on_;
                own = own_;
            }
            const clock::time_point t = clock::now();
            // A query of wildcards opened for an hour opens again, which drops the instances of the processes gone;
            // a computer without these counters is asked again once a minute.
            if (gpu_query_ && (!on || t - opened > std::chrono::hours(1)))
                close_card_counters();
            if (on && !gpu_query_ && t >= next_open)
            {
                next_open = t + std::chrono::minutes(1);
                if (open_card_counters())
                    opened = collected = t;
            }
            double use = -1;
            device_loads loads = {0, -1, -1, -1};
            if (on && gpu_query_ && t - collected >= std::chrono::milliseconds(900))
            {
                std::vector<std::pair<std::wstring, double>> instances;
                if (engine_instances(instances))
                {
                    use = busiest_gpu_engine(instances, own);
                    const std::map<std::string, double> cards = busiest_engine_by_card(instances);
                    const auto listed = [this](const std::string& luid) {
                        for (const auto& m : card_makers_)
                            if (m.first == luid)
                                return true;
                        return false;
                    };
                    if (t - unlisted_at > std::chrono::hours(1))
                    {
                        unlisted.clear();
                        unlisted_at = t;
                    }
                    bool unknown = false;
                    for (const auto& card : cards)
                        unknown = unknown || (!listed(card.first) && unlisted.count(card.first) == 0);
                    if (unknown && t >= next_makers)
                    {
                        next_makers = t + std::chrono::minutes(1);
                        // A list DXGI cannot give keeps the former one.
                        std::vector<std::pair<std::string, unsigned int>> fresh = card_makers();
                        if (!fresh.empty())
                            card_makers_.swap(fresh);
                        for (const auto& card : cards)
                            if (!listed(card.first))
                                unlisted.insert(card.first);
                    }
                    // Each card by its maker, and a card DXGI does not list as the NPU.
                    for (const auto& card : cards)
                    {
                        unsigned int maker = 0;
                        for (const auto& m : card_makers_)
                            if (m.first == card.first)
                                maker = m.second;
                        double* load = maker == 0x10DE ? &loads.nvidia : maker == 0x8086 ? &loads.intel :
                            maker == 0 ? &loads.npu : nullptr;
                        if (load)
                            *load = std::max(*load, card.second);
                    }
                }
                collected = t;
            }
            {
                std::lock_guard<std::mutex> lock(cards_m_);
                const double now = std::chrono::duration<double>(t.time_since_epoch()).count();
                if (!on)
                {
                    other_gpu_window_.clear();
                    loads_window_.clear();
                }
                else if (use >= 0)
                {
                    other_gpu_window_.push_back(std::make_pair(now, use));
                    loads.time = now;
                    loads_window_.push_back(loads);
                }
                while (!other_gpu_window_.empty() && now - other_gpu_window_.front().first > 60)
                    other_gpu_window_.pop_front();
                while (!loads_window_.empty() && now - loads_window_.front().time > 5)
                    loads_window_.pop_front();
            }
            if (cards_wake_) WaitForSingleObject(cards_wake_, 1000);
            else Sleep(1000);
        }
        close_card_counters();
    }

    void host_sensors::watch_cards(bool on, const std::vector<unsigned long>& own)
    {
        bool woken = false;
        {
            std::lock_guard<std::mutex> lock(cards_m_);
            woken = on && !cards_on_;
            cards_on_ = on;
            own_ = own;
        }
        if (woken && cards_wake_)
            SetEvent(cards_wake_);
    }

    bool host_sensors::engine_instances(std::vector<std::pair<std::wstring, double>>& instances)
    {
        instances.clear();
        if (PdhCollectQueryData(static_cast<PDH_HQUERY>(gpu_query_)) != ERROR_SUCCESS)
            return false;
        const PDH_HCOUNTER c = static_cast<PDH_HCOUNTER>(gpu_engines_);
        const DWORD format = PDH_FMT_DOUBLE | PDH_FMT_NOCAP100;
        DWORD size = 0, count = 0;
        const PDH_STATUS first = PdhGetFormattedCounterArrayW(c, format, &size, &count, nullptr);
        // No instance at all: no engine works, which is a reading of nothing used.
        if (first == ERROR_SUCCESS && count == 0)
            return true;
        if (static_cast<DWORD>(first) != PDH_MORE_DATA)
            return false;
        std::vector<unsigned char> buffer(size);
        auto items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buffer.data());
        if (PdhGetFormattedCounterArrayW(c, format, &size, &count, items) != ERROR_SUCCESS)
            return false;
        // An instance new since the last collection has no value yet; the others sum by engine (busiest_gpu_engine()),
        // and a collection without any valid value is no reading.
        instances.reserve(count);
        for (DWORD k = 0; k < count; ++k)
        {
            const PDH_FMT_COUNTERVALUE& v = items[k].FmtValue;
            if ((v.CStatus == PDH_CSTATUS_VALID_DATA || v.CStatus == PDH_CSTATUS_NEW_DATA) && items[k].szName)
                instances.push_back(std::make_pair(std::wstring(items[k].szName), v.doubleValue));
        }
        return !instances.empty();
    }

    std::string host_sensors::description() const
    {
        std::string d;
        if (device_) d += "nvml";
        if (thermal_) d += d.empty() ? "thermal zones" : ", thermal zones";
        if (performance_) d += d.empty() ? "performance counter" : ", performance counter";
        if (cards_found_) d += d.empty() ? "gpu engines" : ", gpu engines";
        return d;
    }

    void host_sensors::read(host_readings& r, double now, unsigned long long job_cpu)
    {
        SYSTEM_POWER_STATUS power = {};
        if (GetSystemPowerStatus(&power))
        {
            r.on_battery = power.ACLineStatus == 0;
            r.battery_percent = power.BatteryLifePercent <= 100 ? power.BatteryLifePercent : -1;
            r.battery_saver = (power.SystemStatusFlag & 1) != 0;
        }

        MEMORYSTATUSEX memory = {};
        memory.dwLength = sizeof(memory);
        if (GlobalMemoryStatusEx(&memory) && memory.ullTotalPhys)
            r.memory_available_share = static_cast<double>(memory.ullAvailPhys) / memory.ullTotalPhys;

        // The processor time outside the job over the last minute and the last 5 s, and the share the
        // service takes of it, the work of a master on this computer.
        FILETIME idle, kernel, user, created, ended, service_kernel, service_user;
        if (GetSystemTimes(&idle, &kernel, &user))
        {
            const unsigned long long i = ticks(idle), k = ticks(kernel), u = ticks(user);
            unsigned long long service = last_service_;
            if (GetProcessTimes(GetCurrentProcess(), &created, &ended, &service_kernel, &service_user))
                service = ticks(service_kernel) + ticks(service_user);
            if (have_times_)
            {
                cpu_sample sample;
                sample.time = now;
                sample.total = static_cast<double>((k - last_kernel_) + (u - last_user_));
                const double busy = sample.total - static_cast<double>(i - last_idle_);
                sample.busy = std::max(0.0, busy);
                const double job = static_cast<double>(job_cpu >= last_job_ ? job_cpu - last_job_ : 0);
                sample.other = std::max(0.0, busy - job);
                sample.service = std::min(sample.other,
                    static_cast<double>(service >= last_service_ ? service - last_service_ : 0));
                cpu_window_.push_back(sample);
            }
            last_idle_ = i;
            last_kernel_ = k;
            last_user_ = u;
            last_job_ = job_cpu;
            last_service_ = service;
            have_times_ = true;
            while (!cpu_window_.empty() && now - cpu_window_.front().time > 60)
                cpu_window_.pop_front();
            double other = 0, service_time = 0, total = 0, other_recent = 0, service_recent = 0, total_recent = 0,
                busy_recent = 0;
            for (const auto& s : cpu_window_)
            {
                other += s.other;
                service_time += s.service;
                total += s.total;
                if (now - s.time <= 5)
                {
                    other_recent += s.other;
                    service_recent += s.service;
                    total_recent += s.total;
                    busy_recent += s.busy;
                }
            }
            if (total > 0)
            {
                r.other_cpu_share = other / total;
                r.host_work_minute = service_time / total;
            }
            if (total_recent > 0)
            {
                r.other_cpu_recent = other_recent / total_recent;
                r.host_work_share = service_recent / total_recent;
                r.cpu_load = std::min(1.0, busy_recent / total_recent);
            }
        }

        if (disk_free_ >= 0)
        {
            r.disk_free_bytes = disk_free_;
            r.disk_total_bytes = disk_total_;
        }

        if (device_)
        {
            nvml_utilization u = {};
            if (get_utilization_ && reinterpret_cast<nvml_utilization_fn>(get_utilization_)(device_, &u) == 0)
            {
                // The load of the card as its driver measures it, computations of CUDA included: the mean of the
                // last 5 seconds for the page Resources, of the last minute for the rules.
                gpu_window_.push_back(std::make_pair(now, u.gpu / 100.0));
                while (!gpu_window_.empty() && now - gpu_window_.front().first > 60)
                    gpu_window_.pop_front();
                double sum = 0, recent = 0;
                size_t recent_count = 0;
                for (const auto& g : gpu_window_)
                {
                    sum += g.second;
                    if (now - g.first <= 5)
                    {
                        recent += g.second;
                        ++recent_count;
                    }
                }
                r.gpu_utilization = sum / gpu_window_.size();
                r.nvidia_load = std::min(1.0, recent_count ? recent / recent_count : u.gpu / 100.0);
            }
            nvml_margin margin = {};
            margin.version = static_cast<unsigned int>(sizeof(nvml_margin) | (1u << 24));
            if (get_margin_ && reinterpret_cast<nvml_margin_fn>(get_margin_)(device_, &margin) == 0)
                r.gpu_margin_celsius = margin.margin;
            unsigned int t = 0, threshold = 0;
            if (get_temperature_ && reinterpret_cast<nvml_uint_fn>(get_temperature_)(device_, 0, &t) == 0)
                r.gpu_celsius = t;
            if (get_threshold_ && reinterpret_cast<nvml_uint_fn>(get_threshold_)(device_, 1, &threshold) == 0)
                r.gpu_slowdown_celsius = threshold;
            unsigned long long reasons = 0;
            if (get_reasons_ && reinterpret_cast<nvml_reasons_fn>(get_reasons_)(device_, &reasons) == 0)
                r.gpu_thermal_throttle = (reasons & (0x20ull | 0x40ull)) != 0;
        }

        if (query_ && PdhCollectQueryData(static_cast<PDH_HQUERY>(query_)) == ERROR_SUCCESS)
        {
            if (thermal_)
            {
                DWORD size = 0, count = 0;
                const PDH_HCOUNTER c = static_cast<PDH_HCOUNTER>(thermal_);
                const PDH_STATUS first = PdhGetFormattedCounterArrayW(c, PDH_FMT_DOUBLE, &size, &count, nullptr);
                if (static_cast<DWORD>(first) == PDH_MORE_DATA)
                {
                    std::vector<unsigned char> buffer(size);
                    auto items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buffer.data());
                    if (PdhGetFormattedCounterArrayW(c, PDH_FMT_DOUBLE, &size, &count, items) == ERROR_SUCCESS)
                    {
                        double hottest = -1;
                        for (DWORD k = 0; k < count; ++k)
                            if (items[k].FmtValue.CStatus == ERROR_SUCCESS)
                                hottest = std::max(hottest, items[k].FmtValue.doubleValue - 273.15);
                        if (hottest > 0)
                            r.cpu_celsius = hottest;
                    }
                }
            }
            if (performance_)
            {
                PDH_FMT_COUNTERVALUE v = {};
                if (PdhGetFormattedCounterValue(static_cast<PDH_HCOUNTER>(performance_), PDH_FMT_DOUBLE, nullptr, &v) ==
                        ERROR_SUCCESS && v.CStatus == ERROR_SUCCESS && v.doubleValue > 0)
                    r.cpu_performance_share = v.doubleValue / 100.0;
            }
        }

        // The cards as other programs use them, which their thread samples once a second, averaged over the last
        // minute and the last 5 s: no sample within 5 s leaves them unread.
        {
            std::lock_guard<std::mutex> lock(cards_m_);
            const double t = std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            double minute = 0, recent = 0;
            size_t minute_count = 0, recent_count = 0;
            for (const auto& g : other_gpu_window_)
            {
                if (t - g.first > 60)
                    continue;
                minute += g.second;
                ++minute_count;
                if (t - g.first <= 5)
                {
                    recent += g.second;
                    ++recent_count;
                }
            }
            r.other_gpu_share = minute_count ? minute / minute_count : -1;
            r.other_gpu_recent = recent_count ? recent / recent_count : -1;
            // The loads of the devices over the last 5 s, averaged on the samples that hold each; NVML first.
            double sums[3] = {0, 0, 0};
            size_t counts[3] = {0, 0, 0};
            for (const device_loads& d : loads_window_)
            {
                if (t - d.time > 5)
                    continue;
                const double values[3] = {d.nvidia, d.intel, d.npu};
                for (int k = 0; k < 3; ++k)
                    if (values[k] >= 0)
                    {
                        sums[k] += values[k];
                        ++counts[k];
                    }
            }
            if (r.nvidia_load < 0 && counts[0])
                r.nvidia_load = sums[0] / counts[0];
            if (counts[1])
                r.intel_gpu_load = sums[1] / counts[1];
            if (counts[2])
                r.npu_load = sums[2] / counts[2];
        }

        r.network_metered = metered_;
    }
}
}
}
