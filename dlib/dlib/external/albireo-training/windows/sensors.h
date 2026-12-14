// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_SENSORS_H_
#define ALBIREO_TRAINING_WINDOWS_SENSORS_H_

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <atomic>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "../core/protection.h"

/*
    The sensors of the host, without any driver: the power and the battery saver
    (GetSystemPowerStatus), the memory (GlobalMemoryStatusEx), the processor time spent outside the
    job of the worker over the last minute and the last 5 s (GetSystemTimes and the accounting of the
    job), with the share of it the service itself takes for the work of a master (GetProcessTimes), the free
    space of the volume of the workspace, the card through NVML when the driver installs it
    (utilization over a minute, thermal margin or temperature against the slowdown threshold,
    thermal causes of slowdown), the ACPI thermal zones and the effective frequency of the
    processor through the performance counters, the use of each engine of each card by each
    process (the counters GPU Engine, which Windows gives from its version 1709 for the cards of a
    WDDM 2 driver, read once a second by a thread of their own while the component is on, so that
    a slow provider never holds the loop of the protection, their query opened again every hour),
    and the cost of the connection. The same counters give the load of each card by every process, which the page
    Resources shows beside that of the processors (0.9.0): the cards DXGI lists by their maker, and the NPU as a device
    of computation that DXGI does not list. A sensor that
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
    /*!
        ensures
            - Returns the profile of this computer (core/protection.h): its logical processors, its physical memory,
              whether it has a battery (GetSystemPowerStatus()), the memory of its own of its largest graphics card
              through DXGI, loaded from System32, and the size of the volume of folder; what Windows does not give
              stays unknown.
    !*/
    host_profile read_host_profile(const std::wstring& folder);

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

        // Whether the cards are read, while the component is on alone, their readings unavailable otherwise, and
        // the processes whose use of the cards is the work of the component, which the use by other programs
        // leaves out: given before the thread of the cards wakes, so that its first sample leaves them out too.
        void watch_cards(bool on, const std::vector<unsigned long>& own);

        // What the sensors found at their start: "nvml", "thermal zones", "performance counter", "gpu engines".
        std::string description() const;

    private:
        void open_nvml();
        void open_counters();
        // The query of the engines of the cards, which the thread of the cards alone opens, reads and closes.
        bool open_card_counters();
        void close_card_counters();
        // The instances of the engines of the cards and their use in percent, false when the counters give no valid
        // value.
        bool engine_instances(std::vector<std::pair<std::wstring, double>>& instances);
        void sample_cards();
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
            double time, other, service, total, busy;
        };
        std::deque<cpu_sample> cpu_window_;
        std::deque<std::pair<double, double>> gpu_window_;                      // time, utilization
        // The cards as other programs use them: the thread that reads them and what it shares with read().
        std::thread cards_;
        HANDLE cards_wake_ = nullptr;
        std::atomic<bool> cards_found_{false};      // the counters of the engines opened once at least
        std::mutex cards_m_;                        // the members below
        std::vector<unsigned long> own_;
        bool cards_on_ = false;
        std::deque<std::pair<double, double>> other_gpu_window_;                // steady seconds, use by others
        // The loads of the graphics card of NVIDIA, of the graphics processor of Intel and of the NPU by every process
        // (0.9.0), below 0 for a device without engines in the sample, by steady seconds.
        struct device_loads
        {
            double time, nvidia, intel, npu;
        };
        std::deque<device_loads> loads_window_;
        // The cards DXGI lists, by their name in the counters (busiest_engine_by_card()), with the identifier of
        // their maker; written before the thread of the cards starts, then read and read again by it alone.
        std::vector<std::pair<std::string, unsigned int>> card_makers_;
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
        void* gpu_query_ = nullptr;
        void* gpu_engines_ = nullptr;
    };
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_SENSORS_H_
