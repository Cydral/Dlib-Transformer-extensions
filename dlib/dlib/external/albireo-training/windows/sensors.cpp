// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "sensors.h"

#include <netlistmgr.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <algorithm>
#include <vector>

namespace albireo
{
namespace training
{
namespace win
{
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
        if (slow_.joinable()) slow_.join();
        if (wake_) CloseHandle(wake_);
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

    std::string host_sensors::description() const
    {
        std::string d;
        if (device_) d += "nvml";
        if (thermal_) d += d.empty() ? "thermal zones" : ", thermal zones";
        if (performance_) d += d.empty() ? "performance counter" : ", performance counter";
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
            double other = 0, service_time = 0, total = 0, other_recent = 0, service_recent = 0, total_recent = 0;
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
                gpu_window_.push_back(std::make_pair(now, u.gpu / 100.0));
                while (!gpu_window_.empty() && now - gpu_window_.front().first > 60)
                    gpu_window_.pop_front();
                double sum = 0;
                for (const auto& g : gpu_window_)
                    sum += g.second;
                r.gpu_utilization = sum / gpu_window_.size();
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

        r.network_metered = metered_;
    }
}
}
}
