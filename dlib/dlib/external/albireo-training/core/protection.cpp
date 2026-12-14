// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "protection.h"

#include <algorithm>
#include <cmath>
#include <cwchar>
#include <map>
#include <set>
#include "schema.h"

namespace albireo
{
namespace training
{
    namespace
    {
        bool in_schedule(const std::vector<schedule_window>& windows, int weekday, int minute)
        {
            if (windows.empty()) return true;
            for (const auto& w : windows)
            {
                const bool today = (w.weekday_mask >> weekday) & 1;
                const bool yesterday = (w.weekday_mask >> ((weekday + 6) % 7)) & 1;
                if (w.begin_minute <= w.end_minute)
                {
                    if (today && minute >= w.begin_minute && minute < w.end_minute) return true;
                }
                else
                {
                    // A window across midnight belongs to the day it starts.
                    if (today && minute >= w.begin_minute) return true;
                    if (yesterday && minute < w.end_minute) return true;
                }
            }
            return false;
        }

        void add(std::vector<std::string>& list, const char* code)
        {
            if (std::find(list.begin(), list.end(), code) == list.end()) list.push_back(code);
        }
    }

    json host_profile::to_json() const
    {
        json j = json::object();
        j["logical_processors"] = static_cast<long long>(logical_processors);
        j["memory_gib"] = memory_gib;
        j["battery"] = battery;
        j["card_memory_gib"] = card_memory_gib;
        j["volume_gib"] = volume_gib;
        j["nvidia"] = nvidia;
        j["intel_graphics"] = intel_graphics;
        return j;
    }

    resource_settings host_defaults(const host_profile& h)
    {
        resource_settings s;
        if (h.logical_processors >= 1)
        {
            const int kept = 100 * (h.logical_processors - 1) / h.logical_processors;
            s.cpu_cap_percent = std::max(50, std::min(90, kept));
        }
        if (h.battery)
            s.cpu_max_celsius = 87;
        if (h.memory_gib > 0)
            s.memory_floor = h.memory_gib < 12 ? 0.25 : h.memory_gib < 24 ? 0.15 : 0.12;
        if (h.card_memory_gib >= 0)
            s.gpu_cap_percent = h.card_memory_gib >= 1 ? 80 : 60;
        return s;
    }

    resource_settings raise_former_defaults(const resource_settings& stored, const host_profile& h)
    {
        // The defaults before 0.9.0: those of the former resource_settings(), then those the former host_defaults()
        // drew.
        int drawn_cpu = 60, drawn_gpu = 70;
        double drawn_floor = 0.20, drawn_celsius = 90;
        if (h.logical_processors >= 1)
            drawn_cpu = std::max(25, std::min(60, 100 * (h.logical_processors - 2) / h.logical_processors));
        if (h.battery)
        {
            drawn_cpu = std::max(25, drawn_cpu - 10);
            drawn_celsius = 85;
        }
        if (h.memory_gib > 0)
            drawn_floor = h.memory_gib < 12 ? 0.30 : h.memory_gib < 24 ? 0.20 : 0.15;
        if (h.card_memory_gib >= 0)
            drawn_gpu = h.card_memory_gib >= 1 ? 70 : 50;
        const resource_settings now = host_defaults(h);
        resource_settings out = stored;
        // A value read back from the settings equals its default within the rounding of its text.
        const auto former = [](double value, double a, double b) {
            return std::fabs(value - a) < 1e-9 || std::fabs(value - b) < 1e-9;
        };
        const auto raise = [&](double& value, double a, double b, double raised) {
            if (former(value, a, b))
                value = raised;
        };
        raise(out.other_cpu_limit, 0.25, 0.25, now.other_cpu_limit);
        raise(out.other_cpu_pause, 0.80, 0.80, now.other_cpu_pause);
        raise(out.other_gpu_active, 0.25, 0.25, now.other_gpu_active);
        raise(out.headroom_margin, 0.10, 0.10, now.headroom_margin);
        raise(out.min_intensity, 0.10, 0.10, now.min_intensity);
        raise(out.memory_floor, 0.20, drawn_floor, now.memory_floor);
        raise(out.cpu_max_celsius, 90, drawn_celsius, now.cpu_max_celsius);
        raise(out.work_minutes, 50, 50, now.work_minutes);
        raise(out.rest_minutes, 10, 10, now.rest_minutes);
        if (out.cpu_cap_percent == 60 || out.cpu_cap_percent == drawn_cpu)
            out.cpu_cap_percent = now.cpu_cap_percent;
        if (out.gpu_cap_percent == 70 || out.gpu_cap_percent == drawn_gpu)
            out.gpu_cap_percent = now.gpu_cap_percent;
        return out;
    }

    resource_settings resource_settings::from_json(const json& value)
    {
        resource_settings s;
        strict_object o(value, "resources");
        s.enabled = o.boolean("enabled", s.enabled);
        s.wait_idle = o.boolean("wait_idle", s.wait_idle);
        s.idle_minutes = o.number("idle_minutes", 0, 240, s.idle_minutes);
        s.pause_on_busy_display = o.boolean("pause_on_busy_display", s.pause_on_busy_display);
        s.battery_above_80 = o.boolean("battery_above_80", s.battery_above_80);
        s.albireo_quiet_seconds = o.number("albireo_quiet_seconds", 10, 3600, s.albireo_quiet_seconds);
        s.other_cpu_limit = o.number("other_cpu_limit", 0.05, 1, s.other_cpu_limit);
        s.other_cpu_pause = o.number("other_cpu_pause", 0.3, 1, s.other_cpu_pause);
        s.other_gpu_active = o.number("other_gpu_active", 0.05, 1, s.other_gpu_active);
        s.headroom_margin = o.number("headroom_margin", 0, 0.5, s.headroom_margin);
        s.min_intensity = o.number("min_intensity", 0.05, 1, s.min_intensity);
        s.memory_floor = o.number("memory_floor", 0.05, 0.9, s.memory_floor);
        s.memory_margin = o.number("memory_margin", 0.01, 0.5, s.memory_margin);
        s.cpu_cap_percent = static_cast<int>(o.integer("cpu_cap_percent", 10, 100, s.cpu_cap_percent));
        s.gpu_cap_percent = static_cast<int>(o.integer("gpu_cap_percent", 10, 100, s.gpu_cap_percent));
        s.gpu_pause_margin = o.number("gpu_pause_margin", 1, 40, s.gpu_pause_margin);
        s.gpu_resume_margin = o.number("gpu_resume_margin", 2, 60, s.gpu_resume_margin);
        s.cpu_max_celsius = o.number("cpu_max_celsius", 50, 110, s.cpu_max_celsius);
        s.cpu_warm_margin = o.number("cpu_warm_margin", 1, 40, s.cpu_warm_margin);
        s.cpu_min_performance = o.number("cpu_min_performance", 0.1, 1, s.cpu_min_performance);
        s.cpu_heat_pause_minutes = o.number("cpu_heat_pause_minutes", 1, 120, s.cpu_heat_pause_minutes);
        s.work_minutes = o.number("work_minutes", 5, 1440, s.work_minutes);
        s.rest_minutes = o.number("rest_minutes", 0, 240, s.rest_minutes);
        s.resume_hold_seconds = o.number("resume_hold_seconds", 0, 3600, s.resume_hold_seconds);
        s.keep_worker_seconds = o.number("keep_worker_seconds", 0, 600, s.keep_worker_seconds);
        s.upload_bytes_per_second = o.number("upload_bytes_per_second", 1e4, 1e10, s.upload_bytes_per_second);
        s.download_bytes_per_second = o.number("download_bytes_per_second", 1e4, 1e10,
            s.download_bytes_per_second);
        s.inventory_minutes = o.number("inventory_minutes", 5, 1440, s.inventory_minutes);
        s.collection_cpu_percent = static_cast<int>(o.integer("collection_cpu_percent", 5, 100,
            s.collection_cpu_percent));
        if (o.has("schedule"))
        {
            const json& list = o.array("schedule", 28);
            for (size_t i = 0; i < list.size(); ++i)
            {
                strict_object w(list[i], "resources.schedule[" + std::to_string(i) + "]");
                schedule_window win;
                win.weekday_mask = static_cast<int>(w.integer("weekdays", 1, 0x7F));
                win.begin_minute = static_cast<int>(w.integer("begin", 0, 1439));
                win.end_minute = static_cast<int>(w.integer("end", 0, 1440));
                w.done();
                if (win.begin_minute == win.end_minute)
                    throw schema_error("resources.schedule[" + std::to_string(i) + "]: the window is empty");
                s.schedule.push_back(win);
            }
        }
        o.done();
        if (s.gpu_resume_margin <= s.gpu_pause_margin)
            throw schema_error("resources: the margin of resumption must exceed the margin of pause");
        return s;
    }

    json resource_settings::to_json() const
    {
        json j = json::object();
        j["enabled"] = enabled;
        j["idle_minutes"] = idle_minutes;
        j["wait_idle"] = wait_idle;
        j["pause_on_busy_display"] = pause_on_busy_display;
        j["battery_above_80"] = battery_above_80;
        j["albireo_quiet_seconds"] = albireo_quiet_seconds;
        j["other_cpu_limit"] = other_cpu_limit;
        j["other_cpu_pause"] = other_cpu_pause;
        j["other_gpu_active"] = other_gpu_active;
        j["headroom_margin"] = headroom_margin;
        j["min_intensity"] = min_intensity;
        j["memory_floor"] = memory_floor;
        j["memory_margin"] = memory_margin;
        j["cpu_cap_percent"] = static_cast<long long>(cpu_cap_percent);
        j["gpu_cap_percent"] = static_cast<long long>(gpu_cap_percent);
        j["gpu_pause_margin"] = gpu_pause_margin;
        j["gpu_resume_margin"] = gpu_resume_margin;
        j["cpu_max_celsius"] = cpu_max_celsius;
        j["cpu_warm_margin"] = cpu_warm_margin;
        j["cpu_min_performance"] = cpu_min_performance;
        j["cpu_heat_pause_minutes"] = cpu_heat_pause_minutes;
        j["work_minutes"] = work_minutes;
        j["rest_minutes"] = rest_minutes;
        j["resume_hold_seconds"] = resume_hold_seconds;
        j["keep_worker_seconds"] = keep_worker_seconds;
        j["upload_bytes_per_second"] = upload_bytes_per_second;
        j["download_bytes_per_second"] = download_bytes_per_second;
        j["inventory_minutes"] = inventory_minutes;
        j["collection_cpu_percent"] = static_cast<long long>(collection_cpu_percent);
        json windows = json::array();
        for (const auto& w : schedule)
        {
            json o = json::object();
            o["weekdays"] = static_cast<long long>(w.weekday_mask);
            o["begin"] = static_cast<long long>(w.begin_minute);
            o["end"] = static_cast<long long>(w.end_minute);
            windows.push_back(o);
        }
        j["schedule"] = windows;
        return j;
    }

    double busiest_gpu_engine(const std::vector<std::pair<std::wstring, double>>& instances,
        const std::vector<unsigned long>& own)
    {
        std::map<std::wstring, double> engines;
        for (const auto& item : instances)
        {
            const std::wstring& name = item.first;
            const size_t card = name.find(L"_luid_");
            if (name.compare(0, 4, L"pid_") != 0 || card == std::wstring::npos || card == 4 ||
                    name.find_first_not_of(L"0123456789", 4) != card || card - 4 > 10)
                continue;
            const unsigned long process = std::wcstoul(name.c_str() + 4, nullptr, 10);
            if (std::find(own.begin(), own.end(), process) != own.end())
                continue;
            const double use = item.second;
            engines[name.substr(card + 1)] += use > 0 ? std::min(100.0, use) : 0.0;
        }
        double busiest = 0;
        for (const auto& e : engines)
            busiest = std::max(busiest, e.second);
        return std::min(1.0, busiest / 100.0);
    }

    std::map<std::string, double> busiest_engine_by_card(const std::vector<std::pair<std::wstring, double>>& instances)
    {
        // Each engine of each card, its processes summed, read as busiest_gpu_engine() reads the names.
        std::map<std::wstring, double> engines;
        for (const auto& item : instances)
        {
            const std::wstring& name = item.first;
            const size_t card = name.find(L"_luid_");
            if (name.compare(0, 4, L"pid_") != 0 || card == std::wstring::npos || card == 4 ||
                    name.find_first_not_of(L"0123456789", 4) != card || card - 4 > 10)
                continue;
            const double use = item.second;
            engines[name.substr(card + 1)] += use > 0 ? std::min(100.0, use) : 0.0;
        }
        std::map<std::string, double> cards;
        for (const auto& e : engines)
        {
            // luid_0x00000000_0x0000D1B5_phys_0_eng_3_engtype_3D: the card is what comes before its physical part.
            const size_t phys = e.first.find(L"_phys_");
            if (phys == std::wstring::npos || phys > 32)
                continue;
            std::string key;
            bool plain = true;
            for (size_t k = 0; k < phys; ++k)
            {
                const wchar_t c = e.first[k];
                if (c >= L'A' && c <= L'Z')
                    key += static_cast<char>(c - L'A' + L'a');
                else if ((c >= L'a' && c <= L'z') || (c >= L'0' && c <= L'9') || c == L'_')
                    key += static_cast<char>(c);
                else
                    plain = false;
            }
            if (!plain)
                continue;
            double& busiest = cards[key];
            busiest = std::max(busiest, std::min(1.0, e.second / 100.0));
        }
        return cards;
    }

    disk_budget automatic_disk_budget(uint64_t volume_bytes, uint64_t free_bytes, uint64_t max_bytes)
    {
        disk_budget b;
        b.budget = std::min(volume_bytes / 10, free_bytes / 4);
        if (max_bytes) b.budget = std::min(b.budget, max_bytes);
        b.reserve = std::max<uint64_t>(volume_bytes / 100 * 15, 20ull << 30);
        return b;
    }

    std::string storage_state(long long used, long long budget, double free_bytes, double reserve_bytes,
        const std::string& previous)
    {
        // A state left behind keeps its hold for 5 % of the budget and of the reserve beyond its threshold.
        const double margin_full = previous == "full" ? 0.05 : 0.0;
        const double margin_low = previous == "full" || previous == "low" ? 0.05 : 0.0;
        const double u = static_cast<double>(used), b = static_cast<double>(budget);
        if ((budget > 0 && u >= (1.0 - margin_full) * b) ||
            (free_bytes >= 0 && free_bytes < (1.0 + margin_full) * reserve_bytes))
            return "full";
        if ((budget > 0 && u >= (0.9 - margin_low) * b) ||
            (free_bytes >= 0 && free_bytes < (1.25 + margin_low) * reserve_bytes))
            return "low";
        return "ok";
    }

    protection_engine::protection_engine(const resource_settings& settings, uint64_t reserve) :
        reserve_(reserve)
    {
        set_settings(settings);
    }

    void protection_engine::set_settings(const resource_settings& settings)
    {
        s_ = settings;
        cpu_cap_ = s_.cpu_cap_percent;
        gpu_cap_ = s_.gpu_cap_percent;
    }

    protection_decision protection_engine::update(const host_readings& r)
    {
        protection_decision d;
        std::vector<std::string>& why = d.reasons;
        const double now = r.time;

        if (!s_.enabled) add(why, "disabled");

        // The user: any input within the idle delay holds the computation back, unless it does not wait for the
        // idle computer.
        bool user = false;
        if (r.idle_seconds < 0) add(d.unavailable, "input");
        else if (s_.wait_idle && r.idle_seconds < s_.idle_minutes * 60) user = true;
        if (user) add(why, "user_active");
        // The cards: a use by other programs over 5 s from other_gpu_active is an activity of the computer, which the
        // idle delay follows as it follows an input, its counters read or not since. The sensors read them while the
        // component is on alone: off, they are no missing sensor.
        if (r.other_gpu_recent < 0)
        {
            if (s_.enabled)
                add(d.unavailable, "gpu_engines");
        }
        else if (r.other_gpu_recent >= s_.other_gpu_active)
            gpu_active_at_ = now;
        // Without waiting for the idle computer, or with an idle delay of 0 minutes (0.11.0), a card pauses the
        // computation only while other programs use it, over the last minute: a use of a few seconds pauses nothing.
        const bool card = s_.wait_idle && s_.idle_minutes > 0 ? now - gpu_active_at_ < s_.idle_minutes * 60 :
            r.other_gpu_share >= s_.other_gpu_active;
        if (card) add(why, "gpu_active");
        if (s_.pause_on_busy_display && r.busy_display) add(why, "busy_display");
        // An open session whose agent gives no report: its input and its display unknown, the computation waits as it
        // would for either, an input pausing nothing with an idle delay of 0 minutes (0.11.0).
        const bool agent = r.agent_missing && ((s_.wait_idle && s_.idle_minutes > 0) || s_.pause_on_busy_display);
        if (agent) add(why, "agent_missing");

        // Power.
        if (r.on_battery)
        {
            const bool allowed = s_.battery_above_80 && r.battery_percent >= 80;
            if (!allowed) add(why, "on_battery");
        }
        if (r.battery_saver) add(why, "battery_saver");

        // Albireo answers someone.
        bool albireo = false;
        if (r.albireo_present)
        {
            if (r.albireo_idle_seconds < 0) add(d.unavailable, "albireo");
            else if (r.albireo_idle_seconds < s_.albireo_quiet_seconds) albireo = true;
        }
        if (albireo) add(why, "albireo_busy");

        // The work of the master on this computer, averaged over a minute, is no load of other programs:
        // only a load of others held for a minute pauses the student.
        const double dt = last_time_ >= 0 ? std::max(0.0, now - last_time_) : 0.0;
        last_time_ = now;
        const double host = std::max(0.0, r.host_work_share);
        host_minute_ = host_minute_ < 0 ? host : host_minute_ + (host - host_minute_) * std::min(1.0, dt / 60);
        const double host_minute = r.host_work_minute >= 0 ? r.host_work_minute : host_minute_;
        if (r.other_cpu_share < 0) add(d.unavailable, "processor_load");
        else if (r.other_cpu_share - host_minute > s_.other_cpu_pause) add(why, "other_programs");

        if (r.memory_available_share < 0) add(d.unavailable, "memory");
        else if (r.memory_available_share < s_.memory_floor) add(why, "memory");

        // The card: its thermal margin, else its temperature against its slowdown threshold.
        double margin = r.gpu_margin_celsius;
        if (margin < -999 && r.gpu_celsius >= 0 && r.gpu_slowdown_celsius > 0)
            margin = r.gpu_slowdown_celsius - r.gpu_celsius;
        if (margin < -999 && !r.gpu_thermal_throttle)
        {
            add(d.unavailable, "gpu_temperature");
        }
        else
        {
            const bool hot = r.gpu_thermal_throttle || (margin > -999 && margin < s_.gpu_pause_margin);
            if (hot && !gpu_hot_)
            {
                gpu_hot_ = true;
                gpu_heat_events_.erase(std::remove_if(gpu_heat_events_.begin(), gpu_heat_events_.end(),
                    [&](double t) { return now - t > 3600; }), gpu_heat_events_.end());
                if (!gpu_heat_events_.empty()) gpu_cap_ = std::max(10, gpu_cap_ - 10);
                gpu_heat_events_.push_back(now);
            }
            else if (gpu_hot_ && !r.gpu_thermal_throttle && margin >= s_.gpu_resume_margin)
            {
                gpu_hot_ = false;
            }
        }
        if (gpu_hot_) add(why, "gpu_heat");

        // The processor: its hottest zone, else its effective frequency under load for a minute.
        if (r.cpu_celsius < 0 && r.cpu_performance_share < 0) add(d.unavailable, "cpu_temperature");
        bool cpu_hot = r.cpu_celsius >= s_.cpu_max_celsius;
        if (computing_ && r.cpu_celsius < 0 && r.cpu_performance_share >= 0 &&
            r.cpu_performance_share < s_.cpu_min_performance)
        {
            if (cpu_slow_since_ < 0) cpu_slow_since_ = now;
            if (now - cpu_slow_since_ >= 60) cpu_hot = true;
        }
        else
        {
            cpu_slow_since_ = -1;
        }
        if (cpu_hot && now >= cpu_heat_until_)
        {
            cpu_heat_until_ = now + s_.cpu_heat_pause_minutes * 60;
            cpu_cap_ = std::max(10, cpu_cap_ - 10);
            cpu_slow_since_ = -1;
        }
        if (now < cpu_heat_until_) add(why, "cpu_heat");

        // Rest after a long stretch of computation.
        if (computing_ && work_since_ >= 0 && now - work_since_ >= s_.work_minutes * 60)
            rest_until_ = now + s_.rest_minutes * 60;
        if (now < rest_until_) add(why, "rest");

        if (r.disk_free_bytes >= 0 && reserve_ && r.disk_free_bytes < static_cast<double>(reserve_))
            add(why, "disk_reserve");
        if (r.disk_free_bytes < 0) add(d.unavailable, "disk");

        if (!in_schedule(s_.schedule, r.weekday, r.minute)) add(why, "schedule");

        d.transfers = !r.network_metered;
        d.gpu_cap_percent = gpu_cap_;
        d.gpu_rest = r.gpu_utilization >= 0 && r.gpu_utilization * 100 > gpu_cap_;

        if (why.empty())
        {
            if (clear_since_ < 0) clear_since_ = now;
            if (!computing_ && now - clear_since_ >= s_.resume_hold_seconds)
            {
                computing_ = true;
                keep_ = false;
                work_since_ = now;
            }
            if (!computing_) d.resume_at = clear_since_ + s_.resume_hold_seconds;
        }
        else
        {
            clear_since_ = -1;
            const bool from_user = user || card || albireo || agent;
            if (computing_)
            {
                computing_ = false;
                paused_at_ = now;
                keep_ = !from_user && s_.keep_worker_seconds > 0;
                work_since_ = -1;
            }
            else if (keep_ && (from_user || now - paused_at_ >= s_.keep_worker_seconds))
            {
                keep_ = false;
            }
            double resume = now + s_.resume_hold_seconds;
            if (now < rest_until_) resume = std::max(resume, rest_until_ + s_.resume_hold_seconds);
            if (now < cpu_heat_until_) resume = std::max(resume, cpu_heat_until_ + s_.resume_hold_seconds);
            d.resume_at = resume;
        }

        d.compute = computing_;
        d.keep_worker = !computing_ && keep_;
        // The cap of the job: its setting while computing, 1 % once paused, so that the step in
        // progress ends without weighing on the user, Albireo or the cause of the pause.
        d.cpu_cap_percent = computing_ ? cpu_cap_ : 1;

        // The intensity: what the other programs, the work of the master, the heat and the memory leave.
        double target = 1;
        const auto lower = [&](double factor, const char* code) {
            if (factor < 0.999)
            {
                target = std::min(target, factor);
                add(d.reduced, code);
            }
        };
        const double recent = r.other_cpu_recent >= 0 ? r.other_cpu_recent : r.other_cpu_share;
        if (recent >= 0)
        {
            const double foreign = std::max(0.0, recent - host);
            if (foreign + host > s_.other_cpu_limit)
            {
                const double left = (1 - s_.headroom_margin - foreign - host) / (cpu_cap_ / 100.0);
                if (left < 0.999)
                    lower(left, host > foreign ? "host_work" : "other_programs");
            }
        }
        if (r.cpu_celsius >= 0 && r.cpu_celsius > s_.cpu_max_celsius - s_.cpu_warm_margin)
            lower((s_.cpu_max_celsius - r.cpu_celsius) / s_.cpu_warm_margin, "cpu_warm");
        if (!gpu_hot_ && margin > -999 && margin < s_.gpu_resume_margin)
            lower((margin - s_.gpu_pause_margin) / (s_.gpu_resume_margin - s_.gpu_pause_margin), "gpu_warm");
        if (r.memory_available_share >= 0 && r.memory_available_share < s_.memory_floor + s_.memory_margin)
            lower((r.memory_available_share - s_.memory_floor) / s_.memory_margin, "memory_low");
        target = std::max(s_.min_intensity, std::min(1.0, target));
        // Down at once, up by 0.05 a second, so that a load that comes back finds the student slow.
        intensity_ = target < intensity_ ? target : std::min(target, intensity_ + 0.05 * dt);
        d.intensity = computing_ ? intensity_ : 0.0;
        return d;
    }

    std::vector<std::string> collection_holds(const protection_decision& d)
    {
        // The rules that keep the hardware and the disk: the collection of the documents runs in the background
        // under every other rule (0.11.0).
        static const std::set<std::string> holding = {"disabled", "cpu_heat", "gpu_heat", "disk_reserve",
            "battery_saver"};
        std::vector<std::string> out;
        for (const std::string& w : d.reasons)
            if (holding.count(w) > 0)
                out.push_back(w);
        return out;
    }

    double collection_spacing(int failures)
    {
        if (failures <= 0)
            return 0;
        return std::min(900.0, 60.0 * static_cast<double>(1 << std::min(failures - 1, 4)));
    }

    bool collection_starts(bool asked, bool fresh, bool cut, int failures, long long age, double period,
        double waited)
    {
        // No corpus open (a subscription that starts again), or a session that reads no document of this computer.
        if (age == -2 || age == 0)
            return false;
        const bool due = asked || fresh || cut || failures > 0 || age < 0 || static_cast<double>(age) > period;
        return due && (asked || waited >= collection_spacing(failures));
    }

    std::string collection_state(bool on, bool running, bool held, bool subscribed, int failures)
    {
        if (!on)
            return "stopped";
        if (running)
            return "running";
        if (held)
            return "paused";
        if (!subscribed)
            return "idle";
        return failures > 0 ? "failed" : "waiting";
    }

    double rate_limiter::delay_for(uint64_t bytes, double now)
    {
        if (rate_ <= 0) return 0;
        if (last_ < 0)
        {
            last_ = now;
            tokens_ = rate_;
        }
        tokens_ = std::min(rate_, tokens_ + (now - last_) * rate_);
        last_ = now;
        // The debt holds a minute of rate at most (0.2.0): after a transfer far beyond the rate, the next ones wait a
        // minute at most.
        tokens_ = std::max(tokens_ - static_cast<double>(bytes), -60.0 * rate_);
        return tokens_ >= 0 ? 0 : -tokens_ / rate_;
    }
}
}
