// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_PROTECTION_H_
#define ALBIREO_TRAINING_CORE_PROTECTION_H_

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>
#include "../../albireo/common/json.h"

/*
    The protection of the host (section 7 of the specification): the rules that let the
    component compute only on an idle computer, on mains power and within its thermal limits.
    The engine is a pure state machine: the service feeds it the readings of its sensors every
    500 ms and applies what it decides to the job objects and to the worker. Nothing here reads
    a sensor, so every rule is checked by a test with readings made up for it.
    A computer may carry the roles of master and student at once: the work of the master, which the
    service does, is no activity of the user. A card that other programs use is an activity of the
    computer, as an input is: a game played with a pad, a rendering, another computation. The rules
    that hold the student back for good (input of the user, a card in use, full screen, battery,
    Albireo, heat and memory at their limits) pause it, the input and a short use of a card aside
    when the settings do not wait for the idle computer (wait_idle); the load of other programs and
    of the work of the master, a processor or a card getting warm and memory getting short lower its
    intensity, the share of its cap it uses, which the worker applies by pauses between its steps;
    only a load of other programs above other_cpu_pause on average over the last minute pauses it.
*/

namespace albireo
{
namespace training
{
    // What the sensors read at one moment. A reading below 0 is unavailable: its rule falls back
    // to the next measure it has, or holds nothing back, and unavailable() names it.
    struct host_readings
    {
        double time = 0;                     // seconds of a monotonic clock
        int weekday = 0;                     // local day, 0 for Monday
        int minute = 0;                      // local minute of the day, 0 to 1439
        double idle_seconds = -1;            // since the last input of any open session
        bool busy_display = false;           // full screen, presentation or busy state in a session
        bool agent_missing = false;          // an open session whose agent gave no report: input and display unknown
        bool on_battery = false;
        double battery_percent = -1;
        bool battery_saver = false;
        bool albireo_present = false;
        double albireo_idle_seconds = -1;    // since the last request Albireo served
        double other_cpu_share = -1;         // processor time outside the job over the last minute, 0 to 1
        double other_cpu_recent = -1;        // the same over the last 5 s
        double host_work_share = -1;         // processor time of the work of the service (the master) over 5 s
        double host_work_minute = -1;        // the same over the last minute, the window of other_cpu_share
        double memory_available_share = -1;  // available physical memory over the total
        double gpu_utilization = -1;         // moving average over one minute, 0 to 1
        // The busiest engine of the cards of the computer, by what the programs other than those of the component take
        // of it, as the manager of tasks of Windows counts it: over the last minute and over the last 5 s, 0 to 1.
        double other_gpu_share = -1;
        double other_gpu_recent = -1;
        double gpu_margin_celsius = -1000;   // thermal margin of the card; below -999: unavailable
        double gpu_celsius = -1;             // temperature, used when the margin is unavailable
        double gpu_slowdown_celsius = -1;    // slowdown threshold of the card
        bool gpu_thermal_throttle = false;   // a thermal cause of slowdown is active
        double cpu_celsius = -1;             // hottest ACPI thermal zone
        /*
            The load of each processor of the computer over the last 5 s, 0 to 1, which the page Resources shows and
            no rule reads (0.9.0): every logical processor (GetSystemTimes), the graphics card of NVIDIA (NVML, or its
            busiest engine), the graphics processor of Intel and the NPU, a device of computation that DXGI does not
            list (their busiest engine, busiest_engine_by_card()).
        */
        double cpu_load = -1;
        double nvidia_load = -1;
        double intel_gpu_load = -1;
        double npu_load = -1;
        double cpu_performance_share = -1;   // effective frequency over nominal frequency, under load
        double disk_free_bytes = -1;         // free space of the volume of the workspace
        double disk_total_bytes = -1;
        bool network_metered = false;
    };

    struct schedule_window
    {
        int weekday_mask = 0x7F;             // bit 0 for Monday
        int begin_minute = 0;                // local minute of the day
        int end_minute = 1440;               // excluded; below begin_minute: the window crosses midnight
    };

    struct resource_settings
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The settings of the activity (the page Settings, Activity of the window), with the defaults of the
                specification, those of a computer of heavy computation since 0.9.0.
        !*/
        bool enabled = true;
        // Whether the computation waits until the computer is idle; off, an input of the user pauses nothing and a
        // card pauses the computation only while other programs use it beyond other_gpu_active over the last minute,
        // every other rule holding (full screen, battery, Albireo, load, memory, temperatures, rest, disk reserve,
        // schedule).
        bool wait_idle = true;
        // Minutes without an input before the computation starts, 0 for none (0.11.0): a card that other programs
        // use then pauses the computation while they use it, as without waiting for the idle computer.
        double idle_minutes = 5;
        bool pause_on_busy_display = true;
        bool battery_above_80 = false;       // computes on battery above 80 % when set
        double albireo_quiet_seconds = 60;
        double other_cpu_limit = 0.30;       // load of others and of the master the student keeps its cap under
        double other_cpu_pause = 0.85;       // load of other programs over a minute that pauses the student
        double other_gpu_active = 0.30;      // use of a card by other programs over 5 s that is an activity
        double headroom_margin = 0.08;       // share of the processor kept free beyond that load
        double min_intensity = 0.15;
        double memory_floor = 0.15;
        double memory_margin = 0.10;         // above the floor, where the intensity lowers
        int cpu_cap_percent = 90;            // hard cap of the job object
        int gpu_cap_percent = 80;
        double gpu_pause_margin = 5;
        double gpu_resume_margin = 15;
        double cpu_max_celsius = 92;
        double cpu_warm_margin = 8;          // below the maximum, where the intensity lowers
        double cpu_min_performance = 0.70;
        double cpu_heat_pause_minutes = 10;
        double work_minutes = 55;
        double rest_minutes = 5;
        double resume_hold_seconds = 60;
        double keep_worker_seconds = 30;
        double upload_bytes_per_second = 4e6;
        double download_bytes_per_second = 16e6;
        // Minutes between two inventories of the documents of a subscription (0.10.0), whose collection runs in the
        // background (0.11.0).
        double inventory_minutes = 30;
        // The cap of the processors of the collector of the documents while the computation does not run (0.11.0);
        // while it runs, the collector takes the cap of the computation.
        int collection_cpu_percent = 25;
        std::vector<schedule_window> schedule;   // empty: every hour

        static resource_settings from_json(const json& value);
        json to_json() const;
    };

    struct host_profile
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                What the settings of the activity of a computer take from it by default (D16): its logical
                processors, its physical memory, whether it runs on a battery (a laptop), the memory of its own of
                its largest graphics card, 0 without a card, and the size of the volume of its data. A value below 0
                is unknown. Whether it holds a graphics processor of NVIDIA and one of Intel, which the device
                engines need (D17).
        !*/
        int logical_processors = -1;
        double memory_gib = -1;
        bool battery = false;
        double card_memory_gib = -1;
        double volume_gib = -1;
        bool nvidia = false;
        bool intel_graphics = false;

        json to_json() const;
    };

    /*!
        ensures
            - Returns the settings of the activity of a computer of this profile, those of resource_settings() but:
                - cpu_cap_percent: the share of its logical processors past the one the user keeps, between 50 and
                  90 percent (2 processors 50, 4 processors 75, 10 and more 90);
                - memory_floor: 25 % of its memory under 12 GiB, 15 % under 24 GiB, 12 % from there;
                - cpu_max_celsius: 87 on a computer with a battery, whose cooling is smaller, 92 otherwise;
                - gpu_cap_percent: 80 with a card of 1 GiB or more of its own memory, 60 otherwise, such a card
                  sharing the memory and the heat of the processor;
              an unknown value leaving its setting at the value of resource_settings().
            - The workspace takes its budget of the size and of the free space of its volume
              (automatic_disk_budget()), whatever these settings.
    !*/
    resource_settings host_defaults(const host_profile& h);

    /*!
        ensures
            - Returns stored, settings of the activity written before 0.9.0 on a computer of profile h, where each
              threshold that still holds a default of that time takes the default of now (host_defaults(h)): a
              default of that time is the value of the former resource_settings() or the one the former
              host_defaults() drew from h. The thresholds raised in 0.9.0 for a computer of heavy computation are
              other_cpu_limit (0.25), other_cpu_pause (0.80), other_gpu_active (0.25), headroom_margin (0.10),
              min_intensity (0.10), memory_floor (0.20; 0.30, 0.20 or 0.15 drawn), cpu_cap_percent (60; 25 to 60
              drawn), gpu_cap_percent (70; 50 drawn), cpu_max_celsius (90; 85 drawn), work_minutes (50) and
              rest_minutes (10); a threshold its administrator changed keeps its value, and so does every other
              setting.
    !*/
    resource_settings raise_former_defaults(const resource_settings& stored, const host_profile& h);

    struct disk_budget
    {
        uint64_t budget = 0;    // bytes the workspace may hold
        uint64_t reserve = 0;   // free bytes below which the computation pauses
    };

    /*!
        ensures
            - Returns the automatic budget, the smaller of 10 % of the volume and 25 % of its free
              space at activation, lowered to max_bytes when it is not 0, and the reserve, the
              larger of 15 % of the volume and 20 GiB.
    !*/
    disk_budget automatic_disk_budget(uint64_t volume_bytes, uint64_t free_bytes_at_activation,
        uint64_t max_bytes = 0);

    /*!
        ensures
            - Returns how the storage of a role stands: "full" when what its workspace holds reaches its
              budget or the free space of its volume is below the reserve, "low" from 90 % of the budget or
              below 1.25 times the reserve, "ok" otherwise; a free space below 0 is unknown. A student
              tells its master in its reports, a worse state at once; a master and a student set aside what
              would go beyond.
            - A state better than previous, the one the last reading gave, needs a margin of 5 % of the budget and
              of the reserve beyond its threshold (0.10.0): a volume whose free space hovers at a threshold keeps
              its state from one reading to the next.
    !*/
    std::string storage_state(long long used, long long budget, double free_bytes, double reserve_bytes,
        const std::string& previous = std::string());

    /*!
        ensures
            - Returns the use of the busiest engine of the cards by the processes outside own, from 0 to 1, as the
              manager of tasks of Windows counts it: instances holds the counters GPU Engine of Windows, each named
              pid_<process>_luid_<card>_phys_<n>_eng_<n>_engtype_<kind> with its use in percent; the uses of an
              engine, the name past its process, sum over its processes, each clamped to 0..100, and a name out of
              that form counts for nothing.
    !*/
    double busiest_gpu_engine(const std::vector<std::pair<std::wstring, double>>& instances,
        const std::vector<unsigned long>& own);

    /*!
        ensures
            - Returns the use of the busiest engine of each card by every process, from 0 to 1, as
              busiest_gpu_engine() reads the counters with no process left out, by the name of the card in them,
              luid_<high>_<low> in small letters (luid_0x00000000_0x0000d1b5); a name out of that form counts for
              nothing.
    !*/
    std::map<std::string, double> busiest_engine_by_card(const std::vector<std::pair<std::wstring, double>>& instances);

    struct protection_decision
    {
        bool compute = false;          // the worker may compute
        bool keep_worker = false;      // paused, the worker stays in memory without computing
        int cpu_cap_percent = 1;       // hard cap of the job object now
        double intensity = 0;          // share of the cap the worker uses while it computes, by pauses
        std::vector<std::string> reduced;      // conditions lowering the intensity
        int gpu_cap_percent = 0;
        bool gpu_rest = false;         // the card rests between batches
        bool transfers = true;         // transfers with the relay may run
        std::vector<std::string> reasons;      // conditions holding the computation back
        std::vector<std::string> unavailable;  // sensors that gave no reading
        double resume_at = 0;          // earliest time of a resumption, when paused
    };

    /*!
        ensures
            - Returns the reasons of d that pause the collection of the documents of a subscription (0.11.0), in the
              order of d: the component turned off, a processor or a card too hot, the reserve of the disk reached,
              the battery saver of Windows. The collection runs in the background: the presence of the user, a card
              in use, a full screen, the load of other programs, the memory, Albireo, the rest, the schedule and the
              battery alone never pause it.
    !*/
    std::vector<std::string> collection_holds(const protection_decision& d);

    /*!
        ensures
            - Returns the seconds the collection waits before a pass after failures passes failed in a row (0.11.0):
              none without a failure, then 1, 2, 4 and 8 minutes, then 15.
    !*/
    double collection_spacing(int failures);

    /*!
        ensures
            - Returns whether the collection starts a pass now (0.11.0). asked: a pass was asked since the last one
              started (the window, a join, a change of the policy or of the folders); fresh: no pass ran since the
              start of the service; cut: the last pass was cut short; failures: the passes that failed in a row; age:
              the seconds since the last whole pass of the corpus of the subscription, -1 for a corpus never
              collected, 0 or -2 for a corpus that takes no pass (training_host::corpus_age()); period: the seconds
              of inventory_minutes; waited: the seconds since the last pass started or failed.
            - A pass is due when asked, fresh, cut, after a failure, for a corpus never collected or older than the
              period; a pass asked starts at once, any other once the spacing of the failures passed.
    !*/
    bool collection_starts(bool asked, bool fresh, bool cut, int failures, long long age, double period,
        double waited);

    /*!
        ensures
            - Returns the state of the collection the status gives (0.11.0): "stopped" by its administrator,
              "running", "paused" while a reason of collection_holds() holds it, "idle" without a subscription,
              "failed" after a pass that failed, or "waiting" for its next pass.
    !*/
    std::string collection_state(bool on, bool running, bool held, bool subscribed, int failures);

    class protection_engine
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The rules of section 7. The computation starts once every condition has held
                for resume_hold_seconds, the first time included. A use of a card by other
                programs that reaches other_gpu_active over 5 s holds the computation back as an
                input does, until idle_minutes passed since the last one; without waiting for the
                idle computer (wait_idle), or with an idle delay of 0 minutes (0.11.0), an input holds
                nothing back and a card holds it back while its use by other programs over the last
                minute reaches other_gpu_active. A pause keeps the worker
                in memory for keep_worker_seconds; a pause that comes from the user, from a card in
                use, from a session without its agent or from Albireo releases it at once, with the
                cap of the job brought to 1 %, so
                that the program that took the card finds its memory free. A thermal pause of
                the card ends at gpu_resume_margin, and each recurrence within the hour lowers
                the cap of the card by 10 points. A thermal pause of the processor lasts
                cpu_heat_pause_minutes and lowers the cap of the job by 10 points. A computation
                that ran work_minutes rests rest_minutes.
                While it computes, the intensity is the smallest of: 1 while other programs and the
                work of the master use at most other_cpu_limit of the processor, else the share they
                leave, headroom_margin kept, over the cap; the distance of the processor to its
                maximum over cpu_warm_margin; the margin of the card between its margins of pause and
                of resumption; the memory available above its floor over memory_margin; never below
                min_intensity. It lowers at once and rises by 0.05 a second at most.

                An open session whose agent gives no report holds the computation back as an input or
                a full screen would, while the settings wait for the idle computer with an idle delay
                above 0 minutes, or pause for a full screen (agent_missing).

                Reasons: "disabled", "user_active", "gpu_active", "busy_display", "agent_missing",
                "on_battery", "battery_saver", "albireo_busy", "other_programs", "memory", "gpu_heat",
                "cpu_heat", "rest", "disk_reserve", "schedule".
                Reductions: "other_programs", "host_work", "cpu_warm", "gpu_warm", "memory_low".
        !*/
    public:
        explicit protection_engine(const resource_settings& settings = resource_settings(),
            uint64_t disk_reserve_bytes = 0);

        void set_settings(const resource_settings& settings);
        const resource_settings& settings() const { return s_; }

        // Takes the readings of one tick, in increasing time, and returns what to apply.
        protection_decision update(const host_readings& r);

        bool computing() const { return computing_; }

    private:
        resource_settings s_;
        uint64_t reserve_ = 0;
        bool computing_ = false;
        bool keep_ = false;
        double clear_since_ = -1;      // since when every condition holds
        double paused_at_ = 0;
        double work_since_ = -1;       // start of the current stretch of computation
        double rest_until_ = -1;
        double cpu_heat_until_ = -1;
        double cpu_slow_since_ = -1;
        bool gpu_hot_ = false;
        std::vector<double> gpu_heat_events_;
        int cpu_cap_ = 60;
        int gpu_cap_ = 70;
        double intensity_ = 1;
        double host_minute_ = -1;      // the work of the master averaged over a minute, without its reading
        double gpu_active_at_ = -1e18; // the last use of a card by other programs that was an activity
        double last_time_ = -1;
    };

    class rate_limiter
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A token bucket for the transfers with the relay: one second of rate as burst, a minute of rate as
                debt at most.
        !*/
    public:
        explicit rate_limiter(double bytes_per_second) : rate_(bytes_per_second) {}
        void set_rate(double bytes_per_second) { rate_ = bytes_per_second; }
        // Seconds to wait before sending bytes at time now; the bytes are then accounted for.
        double delay_for(uint64_t bytes, double now);
    private:
        double rate_;
        double tokens_ = 0;
        double last_ = -1;
    };
}
}

#endif // ALBIREO_TRAINING_CORE_PROTECTION_H_
