// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_SENSORS_H_
#define ALBIREO_TRAINING_WINDOWS_SENSORS_H_

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <atomic>
#include <deque>
#include <string>
#include <thread>
#include <utility>
#include "../core/protection.h"

/*
    The sensors of the host, without any driver: the power and the battery saver
    (GetSystemPowerStatus), the memory (GlobalMemoryStatusEx), the processor time spent outside the
    job of the worker over the last minute and the last 5 s (GetSystemTimes and the accounting of the
    job), with the share of it the service itself takes for the work of a master (GetProcessTimes), the free
    space of the volume of the workspace, the card through NVML when the driver installs it
    (utilization over a minute, thermal margin or temperature against the slowdown threshold,
    thermal causes of slowdown), the ACPI thermal zones and the effective frequency of the
    processor through the performance counters, and the cost of the connection. A sensor that
    gives nothing leaves its reading unavailable, which the protection engine reports.
    The input of the users, the full screen and Albireo come from elsewhere: the agents of the
    sessions and the local interface of Albireo.
    The free space and the cost of the connection, whose calls may wait, are measured every 10 s by
    a thread of the sensors, so that read() never waits for them.
*/

namespace albireo
{
namespace training
{
namespace win
{
    class host_sensors
    {
    public:
        explicit host_sensors(const std::wstring& workspace_folder);
        ~host_sensors();
        host_sensors(const host_sensors&) = delete;
        host_sensors& operator=(const host_sensors&) = delete;

        // Fills the readings of the system at time now; job_cpu is the processor time of the job of
        // the worker, in units of 100 ns.
        void read(host_readings& r, double now, unsigned long long job_cpu);

        // What the sensors found at their start: "nvml", "thermal zones", "performance counter".
        std::string description() const;

    private:
        void open_nvml();
        void open_counters();
        void measure_slow();

        std::wstring folder_;
        std::thread slow_;
        HANDLE wake_ = nullptr;
        std::atomic<bool> stop_slow_{false};
        std::atomic<bool> metered_{false};
        std::atomic<double> disk_free_{-1}, disk_total_{-1};
        unsigned long long last_idle_ = 0, last_kernel_ = 0, last_user_ = 0, last_job_ = 0, last_service_ = 0;
        bool have_times_ = false;
        struct cpu_sample
        {
            double time, other, service, total;
        };
        std::deque<cpu_sample> cpu_window_;
        std::deque<std::pair<double, double>> gpu_window_;                      // time, utilization
        HMODULE nvml_ = nullptr;
        void* device_ = nullptr;
        void* get_utilization_ = nullptr;
        void* get_temperature_ = nullptr;
        void* get_threshold_ = nullptr;
        void* get_margin_ = nullptr;
        void* get_reasons_ = nullptr;
        void* query_ = nullptr;
        void* thermal_ = nullptr;
        void* performance_ = nullptr;
    };
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_SENSORS_H_
