// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the protection of the host and the constitution of a corpus, in a scratch folder:
        test_collect <scratch folder>
    The protection engine gets made-up readings, one test per rule: inactivity, busy display,
    battery, Albireo, other programs, memory, the temperature of the card and of the processor,
    the rest after a long computation, the disk reserve and the schedule, with the hold before a
    resumption and the release of the worker; without waiting for the idle computer (wait_idle), an
    input pauses nothing and a card only its use over the last minute, the other rules holding. The
    inventory walks a tree of files without opening any, refuses links, hidden and excluded folders,
    sensitive and unknown types, and gives each file its reason. The extraction reads Office
    packages, PDF, HTML and text by their content and refuses what does not match its family. The
    filters remove secrets and apply the criteria of a policy. The corpus builder keeps what an
    inventory admits, follows changes, duplicates and deletions, seals each document and each entry,
    removes nothing when an inventory is stopped in its walk or at a reading, and leaves nothing
    after a purge. The collector
    program walks and reads the same tree through its pipes as the core does in process, and a
    collector that lies (a file outside the scope, a text of another size, an answer of another
    type) breaks its client, which reads nothing more from it.
        test_collect <scratch folder> [<collector program>]
*/
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <sys/utime.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <functional>
#include <string>
#include <dlib/data_io/language_model_data.h>
#include <dlib/documents/pdf_text.h>
#include <dlib/zip/zip_archive.h>
#include "../../albireo/common/platform.h"
#include "../core/collector.h"
#include "../core/corpus.h"
#include "../core/inventory.h"
#include "../core/keys.h"
#include "../core/protection.h"
#include "../core/schema.h"
#include "../core/wire.h"
#if !defined(_WIN32)
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#endif

using namespace albireo;
using namespace albireo::training;

namespace
{
    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok) ++failures;
    }

    template <typename F>
    bool throws(F f)
    {
        try { f(); }
        catch (...) { return true; }
        return false;
    }

    bool has(const std::vector<std::string>& list, const std::string& v)
    {
        return std::find(list.begin(), list.end(), v) != list.end();
    }

    void write_bytes(const std::string& path, const std::string& data)
    {
        std::ofstream out(path, std::ios::binary);
        out << data;
    }

    // Readings of an idle computer on mains power, at time t.
    host_readings calm(double t)
    {
        host_readings r;
        r.time = t;
        r.weekday = 2;
        r.minute = 600;
        r.idle_seconds = 3600 + t;
        r.other_cpu_share = 0.02;
        r.memory_available_share = 0.6;
        r.gpu_utilization = 0.5;
        r.other_gpu_share = 0.02;
        r.other_gpu_recent = 0.02;
        r.gpu_margin_celsius = 30;
        r.cpu_celsius = 60;
        r.disk_free_bytes = 500e9;
        r.disk_total_bytes = 1000e9;
        return r;
    }

    // Brings an engine to computation: the conditions hold for the hold delay.
    double start(protection_engine& e, double t)
    {
        for (; !e.computing() && t < 1000; t += 0.5) e.update(calm(t));
        return t;
    }

    void test_protection()
    {
        /*
            The scenarios play the rules of the engine on the thresholds of the specification before 0.9.0, which
            their checks name; the defaults of 0.9.0 are checked with those a computer draws (host_defaults()).
        */
        resource_settings s;
        s.cpu_cap_percent = 60;
        s.gpu_cap_percent = 70;
        s.other_cpu_limit = 0.25;
        s.other_cpu_pause = 0.80;
        s.other_gpu_active = 0.25;
        s.headroom_margin = 0.10;
        s.min_intensity = 0.10;
        s.memory_floor = 0.20;
        s.cpu_max_celsius = 90;
        s.work_minutes = 50;
        s.rest_minutes = 10;
        protection_engine e(s, 100ull << 30);

        // Inactivity: no start before five minutes without input, then the hold of a minute.
        host_readings r = calm(0);
        r.idle_seconds = 10;
        protection_decision d = e.update(r);
        check(!d.compute && has(d.reasons, "user_active") && d.cpu_cap_percent == 1, "input within 5 min holds back");
        r = calm(1);
        r.idle_seconds = 300;
        d = e.update(r);
        check(!d.compute && d.reasons.empty() && d.resume_at == 61, "idle for 5 min: the hold of 60 s starts");
        r = calm(60.5);
        r.idle_seconds = 359.5;
        check(!e.update(r).compute, "not before the hold ends");
        r = calm(61);
        r.idle_seconds = 360;
        d = e.update(r);
        check(d.compute && d.cpu_cap_percent == 60, "computation starts, capped at 60 %");
        r = calm(61.5);
        r.idle_seconds = 0.2;
        d = e.update(r);
        check(!d.compute && !d.keep_worker && d.cpu_cap_percent == 1 && has(d.reasons, "user_active"),
            "an input brings the cap to 1 % at the next tick and releases the worker");

        // Without waiting for the idle computer: an input holds nothing back, the hold of a minute alone delays the
        // start, a card pauses the computation only while other programs use it over the last minute, and every
        // other rule holds.
        {
            resource_settings busy = s;
            busy.wait_idle = false;
            protection_engine w(busy);
            host_readings u = calm(0);
            u.idle_seconds = 1;
            d = w.update(u);
            check(!d.compute && d.reasons.empty() && d.resume_at == 60, "without waiting for the idle computer, an "
                "input holds nothing back and the hold of 60 s starts");
            u.time = 60;
            d = w.update(u);
            check(d.compute && d.cpu_cap_percent == 60, "the computation starts while the computer is in use");
            u.time = 60.5;
            u.other_gpu_recent = 0.9;
            d = w.update(u);
            check(d.compute && !has(d.reasons, "gpu_active"), "a use of a card of a few seconds pauses nothing");
            u.time = 61;
            u.other_gpu_share = 0.6;
            d = w.update(u);
            check(!d.compute && !d.keep_worker && has(d.reasons, "gpu_active"),
                "a card other programs use over the last minute pauses it and releases the worker");
            u.time = 62;
            u.other_gpu_share = 0.1;
            u.other_gpu_recent = 0.1;
            d = w.update(u);
            check(!has(d.reasons, "gpu_active") && d.resume_at == 122, "and no longer once they leave it");
            u.time = 63;
            u.busy_display = true;
            d = w.update(u);
            check(has(d.reasons, "busy_display"), "a full screen still pauses it");
            u.busy_display = false;
            u.on_battery = true;
            u.battery_percent = 95;
            d = w.update(u);
            check(has(d.reasons, "on_battery"), "and so does the battery");
            check(resource_settings::from_json(busy.to_json()).wait_idle == false &&
                resource_settings::from_json(json::object()).wait_idle, "the setting goes through JSON, on by "
                "default");
        }
        {
            /*
                An idle delay of 0 minutes (0.11.0): an input holds nothing back, the hold of a minute alone delays the
                start, and a card pauses the computation while other programs use it over the last minute.
            */
            resource_settings at_once = s;
            at_once.idle_minutes = 0;
            protection_engine z(at_once);
            host_readings u = calm(0);
            u.idle_seconds = 0.5;
            d = z.update(u);
            check(!d.compute && d.reasons.empty() && d.resume_at == 60,
                "an idle delay of 0 minutes holds no input back, the hold of 60 s alone delaying the start");
            u.time = 60;
            d = z.update(u);
            check(d.compute, "and the computation starts while the computer is in use");
            u.time = 60.5;
            u.other_gpu_recent = 0.9;
            d = z.update(u);
            const bool brief = d.compute;
            u.time = 61;
            u.other_gpu_share = 0.6;
            d = z.update(u);
            check(brief && !d.compute && has(d.reasons, "gpu_active"),
                "a card that other programs use over the last minute pauses it, a use of a few seconds none");
            json zero = at_once.to_json();
            bool refused = false;
            zero["idle_minutes"] = -1;
            try { resource_settings::from_json(zero); }
            catch (const std::exception&) { refused = true; }
            check(resource_settings::from_json(at_once.to_json()).idle_minutes == 0 && refused,
                "an idle delay of 0 minutes goes through JSON, below none");
        }
        {
            // The collection of the documents in the background (0.11.0): the rules that keep the hardware and the
            // disk alone pause it, and its cap goes through JSON within its bounds.
            protection_decision held;
            held.reasons = {"user_active", "gpu_active", "busy_display", "agent_missing", "on_battery",
                "battery_saver", "albireo_busy", "other_programs", "memory", "gpu_heat", "cpu_heat", "rest",
                "disk_reserve", "schedule", "disabled"};
            const std::vector<std::string> holds = collection_holds(held);
            protection_decision calm_decision;
            calm_decision.reasons = {"user_active", "on_battery", "other_programs", "memory", "rest", "schedule"};
            resource_settings capped = s;
            capped.collection_cpu_percent = 40;
            json low = capped.to_json();
            low["collection_cpu_percent"] = 4;
            bool refused = false;
            try { resource_settings::from_json(low); }
            catch (const std::exception&) { refused = true; }
            check(holds == std::vector<std::string>({"battery_saver", "gpu_heat", "cpu_heat", "disk_reserve",
                "disabled"}) && collection_holds(calm_decision).empty() &&
                resource_settings::from_json(capped.to_json()).collection_cpu_percent == 40 && refused &&
                resource_settings().collection_cpu_percent == 25,
                "the heat, the reserve of the disk, the battery saver and the component turned off alone pause the "
                "collection, whose cap of 25 % by default goes through JSON from 5 %");
            /*
                When the collection takes a pass (0.11.0): a pass asked at once, a pass due for its age, a corpus
                never collected, the start of the service, a pass cut short or one that failed once the spacing of
                the failures passed, none for a corpus that takes none.
            */
            const double spaced[] = {0, 60, 120, 240, 480, 900, 900};
            bool spacing = true;
            for (int f = 0; f <= 6; ++f)
                spacing = spacing && collection_spacing(f) == spaced[f];
            const bool due = collection_starts(false, false, false, 0, 1801, 1800, 0) &&
                !collection_starts(false, false, false, 0, 600, 1800, 1e6) &&
                collection_starts(false, false, false, 0, -1, 1800, 0) &&
                collection_starts(false, true, false, 0, 600, 1800, 0) &&
                collection_starts(false, false, true, 0, 600, 1800, 0) &&
                collection_starts(true, false, false, 0, 600, 1800, 0);
            const bool failing = !collection_starts(false, false, false, 2, 600, 1800, 119) &&
                collection_starts(false, false, false, 2, 600, 1800, 120) &&
                collection_starts(true, false, false, 5, 600, 1800, 0) &&
                !collection_starts(false, false, false, 1, 1801, 1800, 30);
            const bool nothing = !collection_starts(true, true, true, 0, 0, 1800, 1e6) &&
                !collection_starts(true, true, true, 0, -2, 1800, 1e6);
            const bool states = collection_state(false, true, true, true, 1) == "stopped" &&
                collection_state(true, true, true, false, 1) == "running" &&
                collection_state(true, false, true, false, 1) == "paused" &&
                collection_state(true, false, false, false, 1) == "idle" &&
                collection_state(true, false, false, true, 1) == "failed" &&
                collection_state(true, false, false, true, 0) == "waiting";
            check(spacing && due && failing && nothing && states,
                "the collection takes a pass when asked at once, for its age, its first, the start of the service, a "
                "pass cut short or one that failed once spaced, none for a corpus without one, and says its state");
        }
        {
            // An open session whose agent gives no report: its input and its display unknown, the computation waits
            // as for either, the worker released, while the settings wait for the idle computer or pause for a full
            // screen, and under a reason of its own.
            protection_engine a(s);
            const double at = start(a, 0);
            host_readings u = calm(at);
            u.agent_missing = true;
            d = a.update(u);
            check(!d.compute && !d.keep_worker && d.cpu_cap_percent == 1 && has(d.reasons, "agent_missing") &&
                !has(d.reasons, "user_active") && !has(d.reasons, "busy_display"),
                "a session without its agent holds the computation back under its own reason and releases the worker");
            resource_settings in_use = s;
            in_use.wait_idle = false;
            protection_engine w(in_use);
            u = calm(0);
            u.agent_missing = true;
            check(has(w.update(u).reasons, "agent_missing"), "without waiting for the idle computer, it still holds it "
                "back for the full screen it may hide");
            in_use.pause_on_busy_display = false;
            protection_engine free_screen(in_use);
            check(!has(free_screen.update(u).reasons, "agent_missing"), "and nothing once neither an input nor a full "
                "screen pauses the computation");
            resource_settings at_once = s;
            at_once.idle_minutes = 0;
            at_once.pause_on_busy_display = false;
            protection_engine zero(at_once);
            check(!has(zero.update(u).reasons, "agent_missing"), "nor with an idle delay of 0 minutes, an input "
                "pausing nothing then (0.11.0)");
        }

        // Busy display: the worker stays 30 s in memory, then is released.
        protection_engine b(s);
        double t = start(b, 0);
        r = calm(t);
        r.busy_display = true;
        d = b.update(r);
        check(!d.compute && d.keep_worker && d.cpu_cap_percent == 1 && has(d.reasons, "busy_display"),
            "full screen pauses and keeps the worker");
        r.time = t + 29;
        check(b.update(r).keep_worker, "for 30 s");
        r.time = t + 30.5;
        check(!b.update(r).keep_worker, "then releases it");
        r = calm(t + 31);
        d = b.update(r);
        check(!d.compute && d.resume_at == t + 91, "a resumption waits 60 s of calm");

        // A card that other programs use beyond 25 % over 5 s: an activity, which the idle delay follows.
        protection_engine card(s);
        t = start(card, 0);
        r = calm(t);
        r.other_gpu_recent = 0.6;
        r.other_gpu_share = 0.3;
        d = card.update(r);
        check(!d.compute && !d.keep_worker && d.cpu_cap_percent == 1 && has(d.reasons, "gpu_active"),
            "a card that other programs use pauses at once and releases the worker");
        check(!card.update(calm(t + 299)).compute && has(card.update(calm(t + 299.5)).reasons, "gpu_active"),
            "for the idle delay after its last use");
        d = card.update(calm(t + 300.5));
        check(!has(d.reasons, "gpu_active") && d.resume_at == t + 360.5, "then the hold of 60 s starts");
        r = calm(t + 301);
        r.other_gpu_recent = 0.2;
        check(card.update(r).reasons.empty(), "a use under 25 % is no activity");
        r = calm(t + 301.5);
        r.other_gpu_recent = -1;
        r.other_gpu_share = -1;
        d = card.update(r);
        check(d.reasons.empty() && has(d.unavailable, "gpu_engines"),
            "a computer whose cards give no counters is named, and nothing holds it back");
        // The component off reads no card: its counters are no missing sensor then.
        resource_settings off_settings = s;
        off_settings.enabled = false;
        protection_engine cards_off(off_settings);
        d = cards_off.update(r);
        check(has(d.reasons, "disabled") && !has(d.unavailable, "gpu_engines"),
            "the component off names no counter of the cards as missing");
        // Counters lost after a use of the card hold the computation for the idle delay all the same.
        protection_engine lost(s);
        t = start(lost, 0);
        r = calm(t);
        r.other_gpu_recent = 0.9;
        lost.update(r);
        r = calm(t + 10);
        r.other_gpu_recent = -1;
        r.other_gpu_share = -1;
        d = lost.update(r);
        r.time = t + 299.5;
        const protection_decision later = lost.update(r);
        r.time = t + 300.5;
        check(has(d.reasons, "gpu_active") && has(later.reasons, "gpu_active") &&
            !has(lost.update(r).reasons, "gpu_active"),
            "counters lost after a use of the card hold the computation for the idle delay all the same");
        // The busiest engine of the cards, summed over the processes outside those of the component.
        const std::vector<std::pair<std::wstring, double>> instances = {
            {L"pid_100_luid_0x00000000_0x0000D1B2_phys_0_eng_0_engtype_3D", 30},
            {L"pid_200_luid_0x00000000_0x0000D1B2_phys_0_eng_0_engtype_3D", 25},
            {L"pid_300_luid_0x00000000_0x0000D1B2_phys_0_eng_0_engtype_3D", 40},
            {L"pid_100_luid_0x00000000_0x0000D1B2_phys_0_eng_3_engtype_VideoDecode", 50},
            {L"pid_200_luid_0x00000000_0x0000E5A1_phys_0_eng_0_engtype_3D", 250},
            {L"pid_300_luid_0x00000000_0x0000E5A1_phys_0_eng_1_engtype_Compute_0", -5},
            {L"pid__luid_0x00000000_0x0000D1B2_phys_0_eng_0_engtype_3D", 90},
            {L"pid_12x_luid_0x00000000_0x0000D1B2_phys_0_eng_0_engtype_3D", 90},
            {L"luid_0x00000000_0x0000D1B2_phys_0_eng_0_engtype_3D", 90},
            {L"pid_400", 90}};
        check(std::abs(busiest_gpu_engine(instances, {200}) - 0.7) < 1e-9 &&
            std::abs(busiest_gpu_engine(instances, {200, 300}) - 0.5) < 1e-9 &&
            std::abs(busiest_gpu_engine(instances, {}) - 1.0) < 1e-9 &&
            busiest_gpu_engine(instances, {100, 200, 300}) == 0 && busiest_gpu_engine({}, {}) == 0,
            "the busiest engine sums the processes outside the component, each clamped, and a name out of its form "
            "counts for nothing");
        // The busiest engine of each card by every process, for the page Resources (0.9.0).
        const std::map<std::string, double> cards = busiest_engine_by_card(instances);
        check(cards.size() == 2 && cards.count("luid_0x00000000_0x0000d1b2") &&
              std::abs(cards.at("luid_0x00000000_0x0000d1b2") - 0.95) < 1e-9 &&
              cards.count("luid_0x00000000_0x0000e5a1") && cards.at("luid_0x00000000_0x0000e5a1") == 1.0 &&
              busiest_engine_by_card({}).empty(),
            "the busiest engine of each card sums its processes, each clamped, under the name of the card in small "
            "letters, and a name out of its form counts for nothing");
        resource_settings loose = s;
        loose.other_gpu_active = 0.7;
        protection_engine played(loose);
        t = start(played, 0);
        r = calm(t);
        r.other_gpu_recent = 0.6;
        check(played.update(r).compute, "the threshold of the activity of the cards is a setting");

        // Battery and the option above 80 %.
        protection_engine p(s);
        r = calm(0);
        r.on_battery = true;
        r.battery_percent = 95;
        check(has(p.update(r).reasons, "on_battery"), "on battery: pause");
        resource_settings s80 = s;
        s80.battery_above_80 = true;
        protection_engine p80(s80);
        check(!has(p80.update(r).reasons, "on_battery"), "the option allows a battery above 80 %");
        r.battery_percent = 70;
        check(has(p80.update(r).reasons, "on_battery"), "not below");
        r = calm(1);
        r.battery_saver = true;
        check(has(p.update(r).reasons, "battery_saver"), "the battery saver pauses");

        // Albireo answering: immediate stop without keeping the worker.
        protection_engine a(s);
        t = start(a, 0);
        r = calm(t);
        r.albireo_present = true;
        r.albireo_idle_seconds = 5;
        d = a.update(r);
        check(!d.compute && !d.keep_worker && has(d.reasons, "albireo_busy"), "Albireo busy stops at once");
        r.albireo_idle_seconds = 61;
        check(!has(a.update(r).reasons, "albireo_busy"), "Albireo quiet for 60 s no longer holds back");

        // Other programs: their load lowers the intensity to what they leave, a tenth kept; held above 80 %
        // over a minute, it pauses. Memory below 20 % pauses.
        protection_engine o(s);
        t = start(o, 0);
        r = calm(t);
        r.other_cpu_share = 0.4;
        r.other_cpu_recent = 0.5;
        d = o.update(r);
        check(d.compute && d.reasons.empty() && has(d.reduced, "other_programs") &&
              std::abs(d.intensity - 0.4 / 0.6) < 1e-9, "other programs at 50 % lower the intensity, pausing nothing");
        r = calm(t + 0.5);
        r.other_cpu_share = 0.3;
        r.other_cpu_recent = 0.2;
        d = o.update(r);
        check(d.compute && std::abs(d.intensity - (0.4 / 0.6 + 0.025)) < 1e-9,
            "the intensity rises by 0.05 a second at most");
        r = calm(t + 1);
        r.other_cpu_share = 0.85;
        r.other_cpu_recent = 0.9;
        check(has(o.update(r).reasons, "other_programs"), "a load of other programs above 80 % over a minute pauses");
        r = calm(t + 1.5);
        r.memory_available_share = 0.15;
        check(has(o.update(r).reasons, "memory"), "memory below 20 % pauses");

        // The work of the master on the same computer lowers the intensity of the student and pauses nothing,
        // whatever the load it adds to the minute.
        protection_engine h(s);
        t = start(h, 0);
        r = calm(t);
        r.host_work_share = 0.6;
        r.host_work_minute = 0.6;
        r.other_cpu_recent = 0.65;
        r.other_cpu_share = 0.9;
        d = h.update(r);
        check(d.compute && d.reasons.empty() && has(d.reduced, "host_work") &&
              std::abs(d.intensity - (1 - 0.1 - 0.05 - 0.6) / 0.6) < 1e-9,
            "the work of the master lowers the intensity of the student and pauses nothing");

        // Heat and memory near their limits lower the intensity before their pauses.
        protection_engine m(s);
        t = start(m, 0);
        r = calm(t);
        r.cpu_celsius = 86;
        d = m.update(r);
        check(d.compute && has(d.reduced, "cpu_warm") && std::abs(d.intensity - 0.5) < 1e-9,
            "a processor 4 degrees from its maximum halves the intensity");
        r = calm(t + 0.5);
        r.memory_available_share = 0.22;
        r.gpu_margin_celsius = 10;
        d = m.update(r);
        check(d.compute && has(d.reduced, "memory_low") && has(d.reduced, "gpu_warm") &&
              std::abs(d.intensity - 0.2) < 1e-9,
            "memory short and a warm card lower the intensity, the smallest wins");
        r = calm(t + 1);
        r.memory_available_share = 0.205;
        d = m.update(r);
        check(d.compute && std::abs(d.intensity - 0.1) < 1e-9, "never below the least intensity");
        check(!m.update([&] { host_readings x = calm(t + 1.5); x.idle_seconds = 1; return x; }()).intensity,
            "a paused worker has no intensity");

        // The card: pause below 5 degrees of margin, resumption at 15, the cap lowered on recurrence.
        protection_engine g(s);
        t = start(g, 0);
        r = calm(t);
        r.gpu_margin_celsius = 4;
        d = g.update(r);
        check(!d.compute && has(d.reasons, "gpu_heat") && d.gpu_cap_percent == 70,
            "card at 4 degrees of margin: pause");
        r.time = t + 10;
        r.gpu_margin_celsius = 10;
        check(has(g.update(r).reasons, "gpu_heat"), "still paused at 10 degrees");
        r.time = t + 20;
        r.gpu_margin_celsius = 16;
        check(!has(g.update(r).reasons, "gpu_heat"), "resumption allowed at 15 degrees");
        t = start(g, t + 20.5);
        r = calm(t);
        r.gpu_thermal_throttle = true;
        d = g.update(r);
        check(has(d.reasons, "gpu_heat") && d.gpu_cap_percent == 60,
            "a recurrence within the hour lowers the card to 60 %");
        protection_engine gt(s);
        r = calm(0);
        r.gpu_margin_celsius = -1000;
        r.gpu_celsius = 85;
        r.gpu_slowdown_celsius = 88;
        check(has(gt.update(r).reasons, "gpu_heat"), "without margin, temperature against slowdown threshold");
        r = calm(1);
        r.gpu_margin_celsius = -1000;
        check(has(gt.update(r).unavailable, "gpu_temperature"), "a card without sensor is reported");
        check(d.gpu_rest == false, "an average below the cap needs no rest");
        r = calm(2);
        r.gpu_utilization = 0.8;
        check(gt.update(r).gpu_rest, "an average above 70 % rests between batches");

        // The processor: 90 degrees pause 10 minutes and lower the cap by 10 points.
        protection_engine c(s);
        t = start(c, 0);
        r = calm(t);
        r.cpu_celsius = 91;
        d = c.update(r);
        check(!d.compute && has(d.reasons, "cpu_heat"), "processor at 91 degrees: pause");
        r = calm(t + 599);
        check(has(c.update(r).reasons, "cpu_heat"), "for ten minutes");
        r = calm(t + 601);
        d = c.update(r);
        check(!has(d.reasons, "cpu_heat"), "then the condition clears");
        t = start(c, t + 601);
        check(c.update(calm(t)).cpu_cap_percent == 50, "and the cap of the job is 50 %");
        protection_engine f(s);
        t = start(f, 0);
        for (double u = t; u < t + 62; u += 0.5)
        {
            r = calm(u);
            r.cpu_celsius = -1;
            r.cpu_performance_share = 0.6;
            d = f.update(r);
        }
        check(has(d.reasons, "cpu_heat"), "a frequency under 70 % for a minute counts as heat");

        // The rest after 50 minutes of computation.
        protection_engine w(s);
        t = start(w, 0);
        d = w.update(calm(t + 50 * 60 - 1));
        check(d.compute, "computing for 50 minutes");
        d = w.update(calm(t + 50 * 60));
        check(!d.compute && has(d.reasons, "rest"), "then rests");
        check(has(w.update(calm(t + 59 * 60)).reasons, "rest"), "for 10 minutes");
        check(!has(w.update(calm(t + 60 * 60 + 1)).reasons, "rest"), "and no longer");

        // The disk reserve and the schedule.
        protection_engine k(s, 100ull << 30);
        r = calm(0);
        r.disk_free_bytes = 50e9;
        check(has(k.update(r).reasons, "disk_reserve"), "free space below the reserve pauses");
        resource_settings night = s;
        schedule_window win;
        win.weekday_mask = 1;          // Monday
        win.begin_minute = 22 * 60;
        win.end_minute = 6 * 60;
        night.schedule.push_back(win);
        protection_engine n(night);
        r = calm(0);
        r.weekday = 0;
        r.minute = 23 * 60;
        check(!has(n.update(r).reasons, "schedule"), "Monday 23:00 is in the window");
        r.weekday = 1;
        r.minute = 3 * 60;
        check(!has(n.update(r).reasons, "schedule"), "Tuesday 03:00 too, the window crossing midnight");
        r.minute = 12 * 60;
        check(has(n.update(r).reasons, "schedule"), "Tuesday noon is not");

        // Disabled, unavailable sensors, budget, settings and rates.
        resource_settings off = s;
        off.enabled = false;
        protection_engine z(off);
        r = calm(0);
        r.idle_seconds = -1;
        r.memory_available_share = -1;
        d = z.update(r);
        check(has(d.reasons, "disabled") && has(d.unavailable, "input") && has(d.unavailable, "memory"),
            "disabled, and the sensors without reading are named");
        const disk_budget db = automatic_disk_budget(1000ull << 30, 400ull << 30);
        check(db.budget == 100ull << 30 && db.reserve == 150ull << 30, "budget of 10 % and reserve of 15 %");
        const disk_budget small = automatic_disk_budget(100ull << 30, 40ull << 30, 5ull << 30);
        check(small.budget == 5ull << 30 && small.reserve == 20ull << 30, "budget capped, reserve of 20 GiB at least");
        // The settings of the activity drawn from a computer (D16), on the thresholds of 0.9.0.
        const resource_settings plain;
        check(plain.cpu_cap_percent == 90 && plain.gpu_cap_percent == 80 && std::fabs(plain.other_cpu_limit - 0.30) <
              1e-12 && std::fabs(plain.other_cpu_pause - 0.85) < 1e-12 && std::fabs(plain.other_gpu_active - 0.30) <
              1e-12 && std::fabs(plain.headroom_margin - 0.08) < 1e-12 && std::fabs(plain.min_intensity - 0.15) <
              1e-12 && std::fabs(plain.memory_floor - 0.15) < 1e-12 && plain.cpu_max_celsius == 92 &&
              plain.work_minutes == 55 && plain.rest_minutes == 5,
            "the defaults of 0.9.0 let a computer of heavy computation work more");
        host_profile desktop;
        desktop.logical_processors = 16;
        desktop.memory_gib = 31.8;
        desktop.card_memory_gib = 7.9;
        const resource_settings big = host_defaults(desktop);
        check(big.cpu_cap_percent == 90 && std::fabs(big.memory_floor - 0.12) < 1e-12 && big.gpu_cap_percent == 80 &&
            big.cpu_max_celsius == 92 && big.work_minutes == resource_settings().work_minutes,
            "a computer of 16 processors, 32 GiB and a card of its own works up to 90 %, its memory floor at 12 %");
        host_profile laptop;
        laptop.logical_processors = 4;
        laptop.memory_gib = 7.7;
        laptop.battery = true;
        laptop.card_memory_gib = 0.1;
        const resource_settings small_one = host_defaults(laptop);
        check(small_one.cpu_cap_percent == 75 && std::fabs(small_one.memory_floor - 0.25) < 1e-12 &&
            small_one.gpu_cap_percent == 60 && small_one.cpu_max_celsius == 87,
            "a laptop of 4 processors and 8 GiB, its card sharing its memory: a cap of 75 %, a floor of 25 %, the "
            "card at 60 % and the processor at 87 degrees at most");
        host_profile two;
        two.logical_processors = 2;
        two.memory_gib = 16;
        const resource_settings tiny = host_defaults(two);
        check(tiny.cpu_cap_percent == 50 && std::fabs(tiny.memory_floor - 0.15) < 1e-12 &&
            tiny.gpu_cap_percent == resource_settings().gpu_cap_percent,
            "two processors keep a cap of 50 %, and a card unknown its default");
        two.battery = true;
        check(host_defaults(two).cpu_cap_percent == 50, "a laptop of two processors keeps 50 % at least");
        // Settings saved with the defaults before 0.9.0 take those of 0.9.0 once; a value chosen stays.
        resource_settings former = s;
        check(raise_former_defaults(former, desktop).to_json().dump() == host_defaults(desktop).to_json().dump(),
            "settings that held the defaults before 0.9.0 take those of 0.9.0");
        former.cpu_cap_percent = 40;
        former.memory_floor = 0.30;
        former.gpu_cap_percent = 50;
        former.cpu_max_celsius = 85;
        check(raise_former_defaults(former, laptop).to_json().dump() == host_defaults(laptop).to_json().dump(),
            "and so do the values a laptop drew before 0.9.0");
        resource_settings chosen = s;
        chosen.cpu_cap_percent = 45;
        chosen.other_cpu_pause = 0.6;
        chosen.idle_minutes = 12;
        const resource_settings kept_chosen = raise_former_defaults(chosen, desktop);
        check(kept_chosen.cpu_cap_percent == 45 && std::fabs(kept_chosen.other_cpu_pause - 0.6) < 1e-12 &&
              kept_chosen.idle_minutes == 12 && kept_chosen.gpu_cap_percent == 80 && kept_chosen.work_minutes == 55,
            "a threshold its administrator chose keeps its value, the others taking those of 0.9.0");
        check(host_defaults(host_profile()).to_json().dump() == resource_settings().to_json().dump(),
            "a computer of which nothing is known keeps the defaults of the specification");
        bool taken = true;
        for (int n = 1; n <= 64; ++n)
        {
            host_profile any;
            any.logical_processors = n;
            any.battery = n % 2 == 0;
            any.memory_gib = n;
            any.card_memory_gib = n % 3;
            const json j = host_defaults(any).to_json();
            taken = taken && resource_settings::from_json(j).to_json().dump() == j.dump();
        }
        check(taken, "the defaults of 1 to 64 processors are settings the service takes");
        const resource_settings back = resource_settings::from_json(night.to_json());
        check(back.to_json().dump() == night.to_json().dump(), "the settings go through JSON");
        json extra = night.to_json();
        extra["exclude_words"] = "secret";
        check(throws([&] { resource_settings::from_json(extra); }), "an unknown member is refused");
        check(storage_state(50, 100, 500e9, 150e9) == "ok" && storage_state(95, 100, 500e9, 150e9) == "low" &&
              storage_state(100, 100, 500e9, 150e9) == "full" && storage_state(10, 100, 170e9, 150e9) == "low" &&
              storage_state(10, 100, 140e9, 150e9) == "full" && storage_state(10, 0, -1, 150e9) == "ok",
            "the storage of a role is ok, low or full, against its budget and the reserve of its volume");
        check(storage_state(88, 100, 500e9, 150e9, "low") == "low" &&
              storage_state(84, 100, 500e9, 150e9, "low") == "ok" &&
              storage_state(10, 100, 190e9, 150e9, "low") == "low" &&
              storage_state(10, 100, 200e9, 150e9, "low") == "ok" &&
              storage_state(97, 100, 500e9, 150e9, "full") == "full" &&
              storage_state(94, 100, 500e9, 150e9, "full") == "low" &&
              storage_state(10, 100, 155e9, 150e9, "full") == "full" &&
              storage_state(10, 100, 160e9, 150e9, "full") == "low" &&
              storage_state(84, 100, 500e9, 150e9, "full") == "ok" &&
              storage_state(95, 100, 500e9, 150e9, "ok") == "low",
            "a better state needs a margin of 5 % beyond its threshold, a worse one comes at once");
        rate_limiter up(4e6);
        check(up.delay_for(4000000, 0) == 0, "a second of rate passes at once");
        check(std::abs(up.delay_for(4000000, 0) - 1.0) < 1e-9, "the next second waits");
    }

    std::string package(const std::vector<std::pair<std::string, std::string>>& parts)
    {
        dlib::zip_archive_writer w;
        for (const auto& p : parts) w.add(p.first, p.second);
        return w.finish();
    }

    std::string docx_of(const std::string& paragraph)
    {
        const std::string rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/";
        return package({
            {"[Content_Types].xml",
             "<?xml version=\"1.0\"?><Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">"
             "<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>"
             "<Default Extension=\"xml\" ContentType=\"application/xml\"/><Override PartName=\"/word/document.xml\" "
             "ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml\"/>"
             "</Types>"},
            {"_rels/.rels", "<?xml version=\"1.0\"?><Relationships xmlns=\"http://schemas.openxmlformats.org/package/"
             "2006/relationships\"><Relationship Id=\"rId1\" Type=\"" + rel + "officeDocument\" "
             "Target=\"word/document.xml\"/></Relationships>"},
            {"word/document.xml",
             "<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\">"
             "<w:body><w:p><w:r><w:t>" + paragraph + "</w:t></w:r></w:p></w:body></w:document>"}});
    }

    std::string pdf_of(const std::vector<std::string>& lines)
    {
        dlib::pdf_text_document source;
        source.pages.resize(1);
        std::vector<std::vector<dlib::pdf_text_segment>> pages(1);
        for (size_t i = 0; i < lines.size(); ++i)
        {
            dlib::pdf_text_segment s;
            s.text = lines[i];
            s.x = 72;
            s.y = 700 - 16.0 * static_cast<double>(i);
            s.font_size = 11;
            s.width = 5.5 * static_cast<double>(lines[i].size());
            s.line = i;
            pages[0].push_back(s);
        }
        return dlib::write_pdf_text(source, pages);
    }

    const char* const english =
        "The annual report of the committee presents the results of the study, and it describes how the "
        "work was organized during the year with the help of the teams that took part in it.";
    const char* const french =
        "Le rapport annuel du comit\xC3\xA9 pr\xC3\xA9sente les r\xC3\xA9sultats de l'\xC3\xA9tude et il d\xC3\xA9"
        "crit comment le travail a \xC3\xA9t\xC3\xA9 organis\xC3\xA9 pendant l'ann\xC3\xA9"
        "e avec les \xC3\xA9quipes.";

    void test_extraction()
    {
        extraction x = extract_text(docx_of(english), "word");
        check(x.reason.empty() && x.format == "docx" && x.text == english, "a Word document is read");
        check(extract_text(docx_of(english), "pdf").reason == "format",
            "a package under the extension of a PDF is refused");
        x = extract_text(pdf_of({"The annual report presents a thor-", "ough review of the results.", "Page 2"}),
            "pdf");
        check(x.reason.empty() && x.text == "The annual report presents a thorough review of the results.\nPage 2",
            "a PDF is read, the word cut at the end of a line joined");
        x = extract_text("<html><head><title>t</title></head><body><p>One &amp; two</p><script>x()</script>"
                         "<p>Three</p></body></html>", "html");
        check(x.reason.empty() && x.text == "One & two\nThree", "an HTML page gives its text");
        const std::string utf16 = std::string("\xFF\xFE", 2) + std::string("H\0i\0\r\0\n\0!\0", 10);
        x = extract_text(utf16, "text");
        check(x.reason.empty() && x.text == "Hi\n!", "text in UTF-16 is decoded, line ends unified");
        check(extract_text(std::string("\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1", 8) + std::string(600, '\0'),
            "word").reason == "protected", "a protected or legacy Office file is set aside");
        check(extract_text(std::string("PK\x03\x04", 4) + std::string(100, 'x'), "word").reason != "",
            "a damaged package is set aside");
        check(extract_text("   \n\n", "text").reason == "empty", "an empty text is set aside");
        // A package whose part inflates far beyond what its size allows is refused before inflating.
        {
            dlib::zip_archive_writer w;
            const std::string zeros(40u << 20, '0');
            const std::string doc = docx_of(english);
            dlib::zip_archive_reader r(doc);
            for (const auto& e : r.entries())
                w.add(e.name, r.read(e.name));
            w.add("word/media/padding.bin", zeros);
            const std::string bomb = w.finish();
            check(bomb.size() < (1u << 20) && extract_text(bomb, "word").reason == "unreadable",
                "a package that inflates beyond its bound is refused");
        }
        check(extract_text("%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF", "pdf").reason != "",
            "a PDF without pages is set aside");
    }

    effective_policy default_policy()
    {
        return intersect(local_policy(), master_rules());
    }

    void test_filters()
    {
        effective_policy policy = default_policy();
        const std::string key = std::string("sk_") + "live_4eC39HqLyjWDarjtT1zdp7dc";
        std::string text = std::string(english) + "\nThe payment key is " + key + " for the tests.";
        text_verdict v = filter_text(text, policy);
        check(v.reason.empty() && v.secrets == 1 && text.find(key) == std::string::npos && v.language == "en",
            "a secret is removed and the text kept");
        policy.languages = {"fr", "de"};
        text = english;
        check(filter_text(text, policy).reason == "language", "a language outside the rules is set aside");
        text = french;
        v = filter_text(text, policy);
        check(v.reason.empty() && v.language == "fr", "a language of the rules is kept");
        policy = default_policy();
        policy.min_chars = 1000;
        text = english;
        check(filter_text(text, policy).reason == "length", "a text shorter than the minimum is set aside");
        policy = default_policy();
        policy.min_letter_share = 0.6;
        text = "12.5\t13.7\t14.2\n15.0\t16.1\t17.9\nTotal\t84.4\n";
        check(filter_text(text, policy).reason == "letters", "a table of numbers is set aside");
        policy = default_policy();
        policy.max_repetition = 0.3;
        text.clear();
        for (int i = 0; i < 10; ++i) text += "Confidential, do not distribute this page outside the company.\n";
        check(filter_text(text, policy).reason == "repetition", "a repeated text is set aside");
        check(text_fingerprint("The  Report, 2026!") == text_fingerprint("the report 2026"),
            "the fingerprint ignores case, blanks and punctuation");
    }

    void test_inventory(const std::string& work)
    {
        const std::string root = join_path(work, "docs");
        make_dirs(join_path(root, "sub"));
        make_dirs(join_path(root, ".git"));
        make_dirs(join_path(root, "excluded"));
        write_bytes(join_path(root, "a.docx"), docx_of(english));
        write_bytes(join_path(root, "b.pdf"),
            pdf_of({"The annual report presents a thor-", "ough review of the results."}));
        write_bytes(join_path(root, "c.txt"), english);
        write_bytes(join_path(root, "d.csv"), "a,b\n1,2\n");
        write_bytes(join_path(root, "e.kdbx"), "vault");
        write_bytes(join_path(root, ".hidden.txt"), english);
        write_bytes(join_path(root, "f.zip"), "PK");
        write_bytes(join_path(root, "g.txt"), "");
        write_bytes(join_path(root, "big.pdf"), std::string(2 << 20, 'x'));
        write_bytes(join_path(root, "old.md"), english);
        write_bytes(join_path(root, "sub/inner.md"), french);
        write_bytes(join_path(root, ".git/config"), "[core]");
        write_bytes(join_path(root, "excluded/x.txt"), english);
#if !defined(_WIN32)
        struct timeval times[2] = {{0, 0}, {0, 0}};
        times[0].tv_sec = times[1].tv_sec = 1000000000;
        utimes(join_path(root, "old.md").c_str(), times);
        check(symlink(join_path(root, "c.txt").c_str(), join_path(root, "link.txt").c_str()) == 0, "a link is made");
        check(symlink(join_path(root, "sub").c_str(), join_path(root, "linkdir").c_str()) == 0, "a folder link too");
#else
        // The same age on Windows, and a file that its attribute alone hides.
        struct _utimbuf aged;
        aged.actime = aged.modtime = 1000000000;
        check(_wutime(widen(join_path(root, "old.md")).c_str(), &aged) == 0, "an old file is made");
        write_bytes(join_path(root, "veiled.txt"), english);
        check(SetFileAttributesW(widen(join_path(root, "veiled.txt")).c_str(), FILE_ATTRIBUTE_HIDDEN) != 0,
            "a file is hidden by its attribute");
#endif
        effective_policy policy = default_policy();
        policy.max_file_mb = 1;
        policy.max_age_days = 3650;
        inventory_scope scope;
        scope.roots = {root};
        scope.excluded = {join_path(root, "excluded")};
        std::map<std::string, std::string> reasons;
        std::vector<std::string> order;
        const inventory_counts counts = walk_inventory(scope, policy, now_unix(),
            [&](const file_facts& f, const std::string& why) {
                std::string name = f.path.substr(root.size() + 1);
                std::replace(name.begin(), name.end(), '\\', '/');
                reasons[name] = why;
                order.push_back(name);
                return true;
            });
        check(reasons["a.docx"].empty() && reasons["b.pdf"].empty() && reasons["c.txt"].empty() &&
              reasons["sub/inner.md"].empty(), "the documents of the default families are admitted");
        check(reasons["d.csv"] == "family", "data is a family left out by default");
        check(reasons["e.kdbx"] == "sensitive", "a vault is sensitive");
        check(reasons[".hidden.txt"] == "hidden", "a hidden file is set aside");
#if defined(_WIN32)
        check(reasons["veiled.txt"] == "hidden", "a file its attribute hides is set aside");
#endif
        check(reasons["f.zip"] == "type", "an archive has no family");
        check(reasons["g.txt"] == "empty", "an empty file is set aside");
        check(reasons["big.pdf"] == "too_large", "a file above the size threshold is set aside");
        check(reasons["old.md"] == "too_old", "a file older than the rules allow is set aside");
        check(!reasons.count(".git/config") && !reasons.count("excluded/x.txt"),
            "hidden and excluded folders are not entered");
#if !defined(_WIN32)
        check(reasons["link.txt"] == "link" && reasons["linkdir"] == "link" && !reasons.count("linkdir/inner.md"),
            "links are reported and never followed");
#endif
        check(counts.admitted == 4 && counts.refused_folders == 2 && counts.refused_ranks.empty(),
            "the counts of the walk");
        {
            /*
                The roots that read nothing are told by their ranks (0.14.0): a missing one, a file in place of one,
                and one that an exclusion covers.
            */
            inventory_scope four;
            four.roots = {join_path(root, "missing-folder"), join_path(root, "sub"), join_path(root, "c.txt"),
                join_path(root, "excluded")};
            four.excluded = {join_path(root, "excluded")};
            const inventory_counts c = walk_inventory(four, policy, now_unix(),
                [](const file_facts&, const std::string&) { return true; });
            check(c.refused_roots == 2 && c.refused_ranks == std::vector<size_t>{0, 2, 3} && c.admitted == 1,
                "the roots that read nothing are told by their ranks, a root an exclusion covers included");
        }
        check(std::is_sorted(order.begin(), order.end()), "the walk goes in the order of the names");
        {
            /*
                A walk that resumes after a file it listed (0.15.0) lists the files that follow it in the order of the
                walk, those of a later root included, and the roots before its own tell only that they read nothing.
            */
            const std::string second = join_path(work, "docs-two");
            make_dirs(join_path(second, "deep/er"));
            write_bytes(join_path(second, "deep/er/one.txt"), english);
            write_bytes(join_path(second, "deep/two.txt"), english);
            write_bytes(join_path(second, "three.txt"), english);
            inventory_scope two = scope;
            two.roots = {join_path(work, "missing-root"), root, second};
            std::vector<std::pair<size_t, std::string>> whole;
            walk_inventory(two, policy, now_unix(), [&](const file_facts& f, const std::string&) {
                whole.emplace_back(f.root, f.path);
                return true;
            });
            bool same = whole.size() > 8;
            for (size_t k = 0; k < whole.size() && same; ++k)
            {
                inventory_scope resumed = two;
                resumed.resume_root = whole[k].first;
                resumed.resume_path = whole[k].second;
                std::vector<std::pair<size_t, std::string>> rest;
                const inventory_counts told = walk_inventory(resumed, policy, now_unix(),
                    [&](const file_facts& f, const std::string&) {
                        rest.emplace_back(f.root, f.path);
                        return true;
                    });
                same = rest == std::vector<std::pair<size_t, std::string>>(whole.begin() + k + 1, whole.end()) &&
                    told.refused_ranks == std::vector<size_t>{0};
            }
            // After a file deleted since, the walk goes on with the names that follow it; after a folder's last file,
            // with the names after that folder.
            inventory_scope gone = two;
            gone.resume_root = 2;
            gone.resume_path = join_path(second, "deep/er/zero.txt");
            std::vector<std::string> after_gone;
            walk_inventory(gone, policy, now_unix(), [&](const file_facts& f, const std::string&) {
                after_gone.push_back(f.path);
                return true;
            });
            // The paths as the walk writes them, with the separators of the system.
            check(same && after_gone == std::vector<std::string>{join_path(join_path(second, "deep"), "two.txt"),
                join_path(second, "three.txt")}, "a walk resumes after the file it names, in the order of the walk, "
                "a file deleted since or a later root included (" + std::to_string(whole.size()) + " files)");
        }
        check(path_within(join_path(root, "sub/x"), root) && !path_within(root + "x", root),
            "a folder holds its children, not its namesakes");
        // The folders that may keep a short name of Windows, and the roots such a folder may meet (D20).
        check(holds_short_name("C:\\Users\\ALICES~1\\Private") && holds_short_name("D:/Data/PRIVAT~12.TXT") &&
            !holds_short_name("C:\\Users\\alice\\My~Folder") && !holds_short_name("C:\\a~\\b"),
            "a folder with the shape of a short name of Windows is told apart");
        check(may_meet("C:\\Users\\ALICES~1\\Documents\\Private", "C:\\Users\\Alice Smith\\Documents") &&
            may_meet("D:\\Shared\\Team\\PRIVAT~1", "D:\\Shared\\Team") &&
            may_meet("C:\\Users\\ALICES~1", "C:\\Users\\Alice Smith\\Documents") &&
            !may_meet("C:\\Users\\ALICES~1\\Private", "C:\\Data") &&
            !may_meet("D:\\Users\\ALICES~1", "C:\\Users\\Alice") &&
            !may_meet("C:\\Users\\ALICES~1\\Private", "C:\\Users\\Alice Smith\\Documents"),
            "a folder that keeps a short name meets the roots it may be, hold or lie in, its short names matching any");
        check(family_of("A.DOCX") == "word" && family_of("x.tar.gz").empty() && extension_of("noext").empty(),
            "families by extension");
    }

    void test_corpus(const std::string& work)
    {
        const std::string root = join_path(work, "docs");
        const std::string wsroot = join_path(work, "ws");
        const std::string install = to_hex(random_bytes(16));
        workspace::create(wsroot, install);
        journal j(join_path(work, "state/training.db"));
        workspace ws(wsroot, install, j, 64 << 20);
        const std::string session = new_identifier();
        const std::string data_key = random_bytes(32), journal_key = random_bytes(32);
        effective_policy policy = default_policy();
        policy.max_file_mb = 1;
        policy.max_age_days = 3650;
        policy.pseudonymize = false;
        inventory_scope scope;
        scope.roots = {root};
        scope.excluded = {join_path(root, "excluded")};
        size_t reads = 0;
        const corpus_builder::reader read = [&](const file_facts& f) {
            ++reads;
            std::string bytes;
            read_file(f.path, bytes);
            return extract_text(bytes, family_of(f.path));
        };
        corpus_builder c(j, ws, session, data_key, journal_key, policy);
        corpus_builder::counts n = c.update(scope, now_unix(), read, nullptr);
        // a.docx and c.txt say the same: the second is a duplicate; old.md is too old.
        check(n.added == 3 && n.used == 3 && n.reasons["duplicate"] == 1 && n.reasons["too_old"] == 1,
            "the first inventory builds the corpus");
        check(reads == 4, "only admitted documents are read");
        bool sealed = true;
        for (const auto& path : c.corpus_files())
        {
            const std::string bytes = ws.read_file(path, 1 << 24);
            sealed = sealed && bytes.find("annual") == std::string::npos && bytes.find("rapport") == std::string::npos;
            const std::string id = path.substr(path.find_last_of('/') + 1);
            const std::vector<std::string> docs = corpus_documents(data_key, session, id, bytes);
            sealed = sealed && docs.size() == 1 && !docs[0].empty();
            check(corpus_documents(random_bytes(32), session, id, bytes).empty(), "another key opens nothing");
        }
        check(sealed, "each document is sealed in the corpus format");
        bool entries_sealed = true;
        for (const auto& r : j.documents(session))
            entries_sealed = entries_sealed && r.entry.find("docs") == std::string::npos;
        check(entries_sealed, "the journal holds no path in clear");

        reads = 0;
        n = c.update(scope, now_unix(), read, nullptr);
        check(n.unchanged > 0 && n.added == 0 && n.removed == 0 && reads == 0 && n.used == 3,
            "an inventory without change reads nothing");
        // A file set aside for a reason of two words keeps its entry from one inventory to the next.
        check(n.excluded == 0 && n.aside["too_old"] == 1,
            "a file set aside as too old stays so without a new decision");

        // A change, a deletion and a new duplicate.
        write_bytes(join_path(root, "c.txt"), std::string(english) + " It was extended.");
        std::remove(join_path(root, "sub/inner.md").c_str());
        reads = 0;
        n = c.update(scope, now_unix(), read, nullptr);
        check(n.added == 1 && n.removed == 1 && n.used == 3 && reads == 1,
            "a changed document is read again and a deleted one leaves the corpus");

        /*
            A document a program writes now waits until its writing settled, and one another program wrote while it
            was read is read again at the next inventory, its facts unchanged (0.14.0).
        */
        {
            const std::string settled_root = join_path(work, "settled");
            make_dirs(settled_root);
            write_bytes(join_path(settled_root, "fresh.txt"), english);
            write_bytes(join_path(settled_root, "moving.txt"), french);
            inventory_scope settled_scope;
            settled_scope.roots = {settled_root};
            const std::string settled_session = new_identifier();
            corpus_builder settled(j, ws, settled_session, data_key, journal_key, policy);
            settled.set_settle(settle_seconds);
            size_t settled_reads = 0;
            bool moving = true;
            const corpus_builder::reader writing = [&](const file_facts& f) {
                ++settled_reads;
                std::string bytes;
                read_file(f.path, bytes);
                extraction x = extract_text(bytes, family_of(f.path));
                if (moving && f.path.find("moving") != std::string::npos)
                {
                    x.reason = "changing";
                    x.text.clear();
                }
                return x;
            };
            const int64_t t0 = now_unix();
            corpus_builder::counts a = settled.update(settled_scope, t0, writing, nullptr);
            check(a.used == 0 && a.reasons["recent"] == 2 && settled_reads == 0,
                "documents changed a moment ago wait until their writing settled");
            a = settled.update(settled_scope, t0 + settle_seconds + 1, writing, nullptr);
            check(a.used == 1 && a.reasons["changing"] == 1 && settled_reads == 2,
                "a document written during its reading is set aside as changing");
            moving = false;
            settled_reads = 0;
            a = settled.update(settled_scope, t0 + settle_seconds + 2, writing, nullptr);
            check(a.used == 2 && settled_reads == 1, "a document set aside as changing is read again at the next "
                "inventory, its facts unchanged");
            // A document dated far ahead of the clock, which its writing cannot explain, is read.
            write_bytes(join_path(settled_root, "ahead.txt"), std::string(english) + " Dated ahead.");
            a = settled.update(settled_scope, t0 - 10 * settle_seconds, writing, nullptr);
            check(a.used == 3 && a.reasons["recent"] == 0, "a date ahead of the clock keeps no document out");
            /*
                The facts the walk listed are those the reading checks (0.14.0) outside Windows, whose entries of
                folders may lag behind a file: a document written since the walk is changing, and read with its new
                facts.
            */
#if !defined(_WIN32)
            file_facts listed_facts;
            inventory_scope one_root;
            one_root.roots = {settled_root};
            walk_inventory(one_root, policy, now_unix(), [&](const file_facts& f, const std::string&) {
                if (f.path.find("fresh") != std::string::npos)
                    listed_facts = f;
                return true;
            });
            write_bytes(join_path(settled_root, "fresh.txt"), std::string(english) + " Written after the walk.");
            std::string fresh_bytes, fresh_reason;
            const bool stale_read = read_document_bytes(listed_facts.path, 1 << 20, fresh_bytes, fresh_reason,
                &listed_facts);
            const std::string stale_reason = fresh_reason;
            file_facts now_facts;
            walk_inventory(one_root, policy, now_unix(), [&](const file_facts& f, const std::string&) {
                if (f.path.find("fresh") != std::string::npos)
                    now_facts = f;
                return true;
            });
            check(!listed_facts.path.empty() && !stale_read && stale_reason == "changing" &&
                  read_document_bytes(now_facts.path, 1 << 20, fresh_bytes, fresh_reason, &now_facts) &&
                  fresh_bytes.find("Written after the walk") != std::string::npos,
                "a document written since the walk listed it is changing, and read with the facts of a new walk");
#endif
            ws.purge(settled_session);
            j.erase_documents(settled_session);
        }

        // An inventory stopped in its walk removes no document from the corpus, and one stopped at the reading of a
        // document none of those it lists.
        size_t listed = 0;
        bool stopped = false;
        try
        {
            c.update([&](const corpus_builder::visitor& visit) {
                walk_inventory(scope, policy, now_unix(), [&](const file_facts& f, const std::string& why) {
                    if (++listed > 1)
                        throw inventory_stopped("the service stops");
                    return visit(f, why);
                });
            }, now_unix(), read, nullptr);
        }
        catch (const inventory_stopped&)
        {
            stopped = true;
        }
        check(stopped && c.corpus_files().size() == 3, "an inventory stopped in its walk removes no document");
        write_bytes(join_path(root, "c.txt"), std::string(english) + " It was extended twice.");
        stopped = false;
        try
        {
            c.update(scope, now_unix(), [](const file_facts&) -> extraction { throw inventory_stopped("stop"); },
                nullptr);
        }
        catch (const inventory_stopped&)
        {
            stopped = true;
        }
        check(stopped && c.corpus_files().size() == 3,
            "an inventory stopped at a reading removes none of the documents it lists");
        reads = 0;
        n = c.update(scope, now_unix(), read, nullptr);
        check(n.added == 1 && n.removed == 0 && n.used == 3 && reads == 1,
            "the next inventory reads what the stopped one left (" + std::to_string(n.added) + " added, " +
            std::to_string(n.removed) + " removed, " + std::to_string(reads) + " read)");

        /*
            Once its walk returned, an inventory removes the documents it no longer lists before any reading
            (0.11.0): a reading stopped keeps their removal, and a duplicate whose original left takes its place at
            the next inventory.
        */
        write_bytes(join_path(root, "copy.txt"), std::string(english) + " It was extended twice.");
        n = c.update(scope, now_unix(), read, nullptr);
        const bool copied = n.reasons["duplicate"] == 1 && n.used == 3;
        std::remove(join_path(root, "c.txt").c_str());
        write_bytes(join_path(root, "n.txt"), std::string(english) + " It was noted once more.");
        stopped = false;
        corpus_builder::counts removed_first;
        c.set_progress([&](const corpus_builder::counts& told) {
            if (told.examined == 0)
                removed_first = told;
        });
        try
        {
            c.update(scope, now_unix(), [](const file_facts&) -> extraction { throw inventory_stopped("stop"); },
                nullptr);
        }
        catch (const inventory_stopped&)
        {
            stopped = true;
        }
        c.set_progress(corpus_builder::progress());
        const bool gone = stopped && removed_first.removed == 1 && c.corpus_files().size() == 2;
        reads = 0;
        n = c.update(scope, now_unix(), read, nullptr);
        const bool taken = n.added == 2 && n.used == 4 && reads == 2;
        // The corpus as it was, for the checks that follow.
        std::remove(join_path(root, "copy.txt").c_str());
        std::remove(join_path(root, "n.txt").c_str());
        write_bytes(join_path(root, "c.txt"), std::string(english) + " It was extended twice.");
        n = c.update(scope, now_unix(), read, nullptr);
        check(copied && gone && taken && n.used == 3 && c.corpus_files().size() == 3,
            "a document deleted leaves the corpus before the reading, a reading stopped keeping it out, and its "
            "duplicate takes its place at the next inventory");

        // A document out of the corpus whose entry the registry still names (a write cut short): the next inventory
        // writes it all the same and goes on to its end, a document deleted meanwhile having left before its reading.
        write_bytes(join_path(root, "n.txt"), std::string(english) + " It was noted twice.");
        n = c.update(scope, now_unix(), read, nullptr);
        std::string noted;
        for (const document_entry& e : c.entries())
            if (e.path == join_path(root, "n.txt"))
                noted = e.path;
        write_bytes(join_path(root, "n.txt"), std::string(english));
        n = c.update(scope, now_unix(), read, nullptr);
        const std::string cut = c.corpus_path(c.document_id(noted));
        file_entry before;
        const bool out_of_corpus = !noted.empty() && !j.find_file(cut, before) && n.reasons["duplicate"] >= 1;
        j.enter_file(session, cut, cut + ".part-cut", 64);
        write_bytes(join_path(root, "n.txt"), std::string(english) + " It was noted again.");
        std::remove(join_path(root, "b.pdf").c_str());
        bool went_on = true;
        try { n = c.update(scope, now_unix(), read, nullptr); }
        catch (const std::exception&) { went_on = false; }
        file_entry after;
        check(out_of_corpus && went_on && n.removed >= 1 && j.find_file(cut, after) && after.complete,
            "a document whose entry a cut write left behind is written, and the inventory goes to its end");

        // The files of the corpus purged while its entries stay: the next inventory reads its documents again.
        ws.purge(session);
        reads = 0;
        n = c.update(scope, now_unix(), read, nullptr);
        check(n.added == 3 && n.used == 3 && reads == 3 && c.corpus_files().size() == 3,
            "the documents of the corpus whose files are gone are read again (" + std::to_string(n.added) +
            " added, " + std::to_string(reads) + " read)");

#if !defined(_WIN32)
        // A file of the corpus the workspace cannot remove (held by another process; here a folder takes its name):
        // its document leaves the corpus with its file still named, and the inventories try again until the file
        // goes, for a document become a duplicate as for a deleted one.
        const auto file_of = [&](const std::string& source) { return c.corpus_path(c.document_id(source)); };
        const auto block = [&](const std::string& source) {
            const std::string path = join_path(ws.root(), file_of(source));
            return std::remove(path.c_str()) == 0 && ::mkdir(path.c_str(), 0700) == 0;
        };
        const auto unblock = [&](const std::string& source) {
            return ::rmdir(join_path(ws.root(), file_of(source)).c_str()) == 0;
        };
        const auto recorded = [&](const std::string& source, bool& used) {
            for (const document_record& r : j.documents(session))
                if (r.id == c.document_id(source))
                {
                    used = r.used;
                    return true;
                }
            return false;
        };
        const std::string duplicate = join_path(root, "c.txt"), deleted = join_path(root, "n.txt");
        file_entry named;
        bool used = true, went_through = true;
        const bool blocked = block(duplicate) && block(deleted);
        write_bytes(duplicate, english);
        std::remove(deleted.c_str());
        size_t held_back = 0, removed = 0, duplicates = 0;
        for (int k = 0; k < 2; ++k)
        {
            try { n = c.update(scope, now_unix(), read, nullptr); }
            catch (const std::exception&) { went_through = false; }
            used = true;
            removed += n.removed;
            duplicates += n.reasons["duplicate"];
            held_back += n.used == 1 && recorded(deleted, used) && !used && j.find_file(file_of(duplicate), named) &&
                j.find_file(file_of(deleted), named) ? 1 : 0;
        }
        check(blocked && went_through && held_back == 2 && removed == 2 && duplicates == 2,
            "the documents whose files the workspace cannot remove leave the corpus and stay recorded, inventory "
            "after inventory (" + std::to_string(held_back) + " inventories, " + std::to_string(removed) +
            " removed)");
        // A file of the corpus that no document names, as a stop between a write and its record leaves it.
        const std::string orphan = c.corpus_path(to_hex(random_bytes(32)));
        ws.write_file(session, orphan, "left by a stop");
        const bool unblocked = unblock(duplicate) && unblock(deleted);
        reads = 0;
        n = c.update(scope, now_unix(), read, nullptr);
        check(unblocked && n.used == 1 && reads == 1 && !recorded(deleted, used) &&
            !j.find_file(file_of(duplicate), named) && !j.find_file(file_of(deleted), named) &&
            !j.find_file(orphan, named),
            "the next inventory removes their files and the one no document names, the unchanged duplicate read "
            "again and the deleted document forgotten (" + std::to_string(reads) + " read)");
        // The documents come back, for the checks that follow.
        write_bytes(duplicate, std::string(english) + " It was extended once more.");
        write_bytes(deleted, std::string(english) + " It was noted again.");
        n = c.update(scope, now_unix(), read, nullptr);
        check(n.used == 3 && n.added == 2, "the documents that come back enter the corpus again");
#endif

        // The pseudonymization the policy requires: without Pseudalis nothing is kept in clear.
        effective_policy strict = policy;
        strict.pseudonymize = true;
        const std::string s2 = new_identifier();
        corpus_builder p(j, ws, s2, data_key, journal_key, strict);
        n = p.update(scope, now_unix(), read, nullptr);
        check(n.used == 0 && n.reasons["pseudonymization"] == 3, "without Pseudalis the documents are set aside");
        n = p.update(scope, now_unix(), read, [](std::string&, const std::string&, std::string&) { return true; });
        check(n.added == 3 && n.used == 3, "the documents set aside while Pseudalis was away enter at its return");
        const std::string s3 = new_identifier();
        corpus_builder q(j, ws, s3, data_key, journal_key, strict);
        n = q.update(scope, now_unix(), read, [](std::string& text, const std::string&, std::string& writer) {
            const size_t at = text.find("committee");
            if (at != std::string::npos) text.replace(at, 9, "board");
            writer = "first";
            return true;
        }, "first");
        bool replaced = n.used == 3;
        for (const auto& path : q.corpus_files())
        {
            const std::string id = path.substr(path.find_last_of('/') + 1);
            for (const auto& d : corpus_documents(data_key, s3, id, ws.read_file(path, 1 << 24)))
                replaced = replaced && d.find("committee") == std::string::npos;
        }
        check(replaced, "with Pseudalis the corpus holds the substitutes");
        // Another writer (a corpus of Pseudalis made again) reads again what the former one wrote.
        size_t rewritten = 0;
        n = q.update(scope, now_unix(), read, [&](std::string&, const std::string&, std::string& writer) {
            ++rewritten;
            writer = "second";
            return true;
        }, "first");
        const bool kept = n.added == 0 && n.used == 3 && rewritten == 0;
        n = q.update(scope, now_unix(), read, [&](std::string&, const std::string&, std::string& writer) {
            ++rewritten;
            writer = "second";
            return true;
        }, "second");
        bool second = true;
        for (const auto& e : q.entries())
            if (e.decision == "used") second = second && e.writer == "second";
        check(kept && n.added == 3 && rewritten == 3 && second && n.replaced == 0,
            "the documents another writer pseudonymized are read again, the others kept");

        // The import folder of the user, outside the walk of the computer, with its own pseudonymization:
        // the master asks for it, the folder does not, and its document keeps its words.
        const std::string imports = join_path(work, "import");
        make_dirs(imports);
        write_bytes(join_path(imports, "notes.txt"), std::string(english) + " The committee kept its notes apart.");
        effective_policy mixed = strict;
        mixed.import_folder = imports;
        mixed.import_pseudonymize = false;
        mixed.import_families = document_families();
        mixed.excluded_folders.push_back(imports);
        const std::string s4 = new_identifier();
        corpus_builder m(j, ws, s4, data_key, journal_key, mixed);
        inventory_scope both = scope;
        both.excluded.push_back(imports);
        n = m.update(both, now_unix(), read, [](std::string& text, const std::string&, std::string&) {
            for (size_t at = text.find("committee"); at != std::string::npos; at = text.find("committee"))
                text.replace(at, 9, "board");
            return true;
        });
        size_t from_import = 0, kept_words = 0, substituted = 0;
        for (const auto& e : m.entries())
            from_import += e.origin == "import" && e.decision == "used" ? 1 : 0;
        for (const auto& path : m.corpus_files())
        {
            const std::string id = path.substr(path.find_last_of('/') + 1);
            for (const auto& d : corpus_documents(data_key, s4, id, ws.read_file(path, 1 << 24)))
            {
                kept_words += d.find("kept its notes apart") != std::string::npos &&
                    d.find("committee") != std::string::npos ? 1 : 0;
                substituted += d.find("committee") == std::string::npos ? 1 : 0;
            }
        }
        check(n.used == 4 && from_import == 1 && kept_words == 1 && substituted == 3,
            "the import folder follows its own pseudonymization, the documents of the computer that of the master");

        /*
            An account that makes its import folder one of its included folders (D20): the next inventory walks that
            folder with the computer, and its document, of another provenance now, is read again under the
            pseudonymization of the computer; the import folder named again gives it back its own.
        */
        const corpus_builder::pseudonymizer boards = [](std::string& text, const std::string&, std::string&) {
            for (size_t at = text.find("committee"); at != std::string::npos; at = text.find("committee"))
                text.replace(at, 9, "board");
            return true;
        };
        document_folders none;
        none.included_folders = {root, imports};
        m.set_folders(none);
        inventory_scope wide = scope;
        wide.roots.push_back(imports);
        n = m.update(wide, now_unix(), read, boards);
        const size_t replaced_moving = n.replaced;
        size_t moved = 0, boarded = 0;
        for (const auto& e : m.entries())
            moved += e.origin == "computer" && e.decision == "used" && e.path.find("notes.txt") != std::string::npos;
        for (const auto& path : m.corpus_files())
        {
            const std::string id = path.substr(path.find_last_of('/') + 1);
            for (const auto& d : corpus_documents(data_key, s4, id, ws.read_file(path, 1 << 24)))
                boarded += d.find("kept its notes apart") != std::string::npos &&
                    d.find("committee") == std::string::npos ? 1 : 0;
        }
        document_folders back;
        back.import_folder = imports;
        m.set_folders(back);
        n = m.update(both, now_unix(), read, boards);
        const size_t replaced_back = n.replaced;
        size_t returned = 0, raw_again = 0;
        for (const auto& e : m.entries())
            returned += e.origin == "import" && e.decision == "used" ? 1 : 0;
        for (const auto& path : m.corpus_files())
        {
            const std::string id = path.substr(path.find_last_of('/') + 1);
            for (const auto& d : corpus_documents(data_key, s4, id, ws.read_file(path, 1 << 24)))
                raw_again += d.find("kept its notes apart") != std::string::npos &&
                    d.find("committee") != std::string::npos ? 1 : 0;
        }
        check(moved == 1 && boarded == 1 && returned == 1 && raw_again == 1 && n.used == 4 && replaced_moving == 1 &&
            replaced_back == 1,
            "a document whose import folder an account drops is read again as one of the computer, pseudonymized, "
            "and back, read again with its own words, each time replaced");

        // The share of the workspace: a corpus that would exceed it sets its documents aside, read again once
        // the share has room.
        const std::string s5 = new_identifier();
        corpus_builder bounded(j, ws, s5, data_key, journal_key, policy);
        bounded.set_share(1);
        n = bounded.update(scope, now_unix(), read, nullptr);
        const bool held = n.used == 0 && n.reasons["budget"] == 3;
        bounded.set_share(0);
        n = bounded.update(scope, now_unix(), read, nullptr);
        check(held && n.used == 3 && n.added == 3,
            "a corpus beyond its share sets its documents aside until room comes");

        // The windows of the worker: tokens, causal windows, 2 % held out.
        std::vector<std::vector<int>> tokens;
        for (const auto& path : c.corpus_files())
        {
            const std::string id = path.substr(path.find_last_of('/') + 1);
            for (const auto& d : corpus_documents(data_key, session, id, ws.read_file(path, 1 << 24)))
            {
                std::vector<int> t;
                for (int k = 0; k < 40; ++k)
                    for (unsigned char ch : d) t.push_back(ch);
                tokens.push_back(t);
            }
        }
        std::vector<dlib::matrix<int, 0, 1>> x, xt, xv;
        std::vector<dlib::matrix<unsigned long, 0, 1>> y, yt, yv;
        dlib::build_causal_lm_dataset(tokens, 32, 32, 0, 1000000, true, x, y);
        dlib::split_training_dataset(x, y, 0.02, 7, xt, yt, xv, yv);
        check(x.size() > 100 && xv.size() == x.size() * 2 / 100 && xt.size() + xv.size() == x.size(),
            "the corpus gives causal windows with 2 % held out");

        // The purge leaves no file and no entry.
        for (const auto& s : {session, s2, s3, s4, s5})
        {
            ws.purge(s);
            j.erase_documents(s);
        }
        check(ws.used() == 0 && j.documents(session).empty() && ws.foreign_files(session).empty(),
            "the purge erases the corpus and its journal");
    }

    void test_near_duplicates(const std::string& work)
    {
        /*
            The near duplicates (0.15.0): a text with a few words changed stays out of the corpus while the text it
            resembles is there, and takes its place once it left; the documents of a corpus kept from an earlier
            release take their signatures from their sealed texts; without the setting, none stays out for it.
        */
        const std::string root = join_path(work, "near");
        const std::string wsroot = join_path(work, "near-ws");
        make_dirs(root);
        const std::string install = to_hex(random_bytes(16));
        workspace::create(wsroot, install);
        journal j(join_path(work, "near-state/training.db"));
        workspace ws(wsroot, install, j, 64 << 20);
        const std::string session = new_identifier();
        const std::string data_key = random_bytes(32), journal_key = random_bytes(32);
        effective_policy policy = default_policy();
        policy.max_age_days = 3650;
        policy.pseudonymize = false;
        policy.languages.clear();
        // Words of letters alone, distinct: a number written in the letters from a to j.
        const auto word = [](const char* head, int number) {
            std::string w = head;
            for (const char digit : std::to_string(number))
                w += static_cast<char>('a' + (digit - '0'));
            return w;
        };
        std::string base, edited, other;
        for (int i = 0; i < 240; ++i)
        {
            const std::string w = word("w", i * 7919 % 100003);
            const char* const end = i % 12 == 11 ? ".\n" : " ";
            base += w + end;
            // Two words changed: 10 sequences of five words of 236 differ, a similarity of 226 / 246.
            edited += (i % 120 == 60 ? std::string("changed") : w) + end;
            other += word("t", i * 104729 % 100019) + end;
        }
        write_bytes(join_path(root, "base.txt"), base);
        write_bytes(join_path(root, "edit.txt"), edited);
        write_bytes(join_path(root, "other.txt"), other);
        inventory_scope scope;
        scope.roots = {root};
        size_t reads = 0;
        const corpus_builder::reader read = [&](const file_facts& f) {
            ++reads;
            std::string bytes;
            read_file(f.path, bytes);
            return extract_text(bytes, family_of(f.path));
        };
        // A corpus without the setting, as an earlier release built it: every text in it, without signature.
        corpus_builder kept(j, ws, session, data_key, journal_key, policy);
        corpus_builder::counts n = kept.update(scope, now_unix(), read, nullptr);
        bool unsigned_entries = true;
        for (const document_entry& e : kept.entries())
            unsigned_entries = unsigned_entries && e.signature.empty();
        check(n.used == 3 && n.added == 3 && unsigned_entries,
            "without the setting, a near duplicate enters the corpus");
        // With it, the kept documents take their signatures from their sealed texts, nothing read again.
        corpus_builder c(j, ws, session, data_key, journal_key, policy);
        c.set_near_duplicates(near_duplicate_similarity);
        reads = 0;
        n = c.update(scope, now_unix(), read, nullptr);
        std::string original, near_of;
        bool signed_entries = true;
        for (const document_entry& e : c.entries())
        {
            if (e.decision == "used")
                signed_entries = signed_entries && e.signature.size() == 4 * dlib::minhash_size;
            if (e.path == join_path(root, "base.txt"))
                original = c.document_id(e.path);
            if (e.reason == "near_duplicate")
                near_of = e.original;
        }
        check(reads == 0 && n.used == 2 && n.removed == 1 && n.reasons["near_duplicate"] == 1 && signed_entries &&
            !original.empty() && near_of == original, "the documents kept from an earlier release take their "
            "signatures from their sealed texts, and a near duplicate among them leaves the corpus (" +
            std::to_string(reads) + " read, " + std::to_string(n.used) + " used)");
        reads = 0;
        n = c.update(scope, now_unix(), read, nullptr);
        check(reads == 0 && n.used == 2 && n.excluded == 0 && n.aside["near_duplicate"] == 1,
            "a near duplicate stays out without a new reading");
        // Its original leaves: the near duplicate is read again and takes its place.
        std::remove(join_path(root, "base.txt").c_str());
        reads = 0;
        n = c.update(scope, now_unix(), read, nullptr);
        check(reads == 1 && n.used == 2 && n.added == 1 && n.removed == 1,
            "a near duplicate whose original left the corpus takes its place");
        // A text read anew that resembles a document of the corpus stays out; another text enters.
        write_bytes(join_path(root, "base.txt"), base);
        write_bytes(join_path(root, "fresh.txt"), std::string("A short note on another subject, written apart.\n"));
        reads = 0;
        n = c.update(scope, now_unix(), read, nullptr);
        check(reads == 2 && n.used == 3 && n.added == 1 && n.reasons["near_duplicate"] == 1,
            "a text read anew that resembles a document of the corpus stays out of it");
        // Without the setting, the near duplicates come back.
        corpus_builder plain(j, ws, session, data_key, journal_key, policy);
        reads = 0;
        n = plain.update(scope, now_unix(), read, nullptr);
        check(reads == 1 && n.used == 4 && n.added == 1, "without the setting, the near duplicates come back");
        /*
            With the setting again, the near duplicate leaves the corpus; its original rewritten with another text, the
            near duplicate is read again, at the same inventory when the walk lists it after its original and at the
            next one otherwise, and enters the corpus.
        */
        reads = 0;
        n = c.update(scope, now_unix(), read, nullptr);
        const bool out_again = reads == 0 && n.used == 3 && n.reasons["near_duplicate"] == 1;
        std::string rewritten;
        for (int i = 0; i < 240; ++i)
            rewritten += word("r", i * 7907 % 100043) + (i % 12 == 11 ? ".\n" : " ");
        write_bytes(join_path(root, "edit.txt"), rewritten);
        reads = 0;
        c.update(scope, now_unix(), read, nullptr);
        n = c.update(scope, now_unix(), read, nullptr);
        check(out_again && reads == 2 && n.used == 4 && n.aside["near_duplicate"] == 0, "a near duplicate whose "
            "original holds another text is read again, and enters the corpus (" + std::to_string(reads) + " read)");
        // A near duplicate of a document edited slightly stays one: read again once, its entry rewritten, no more.
        std::string near_text, base_edited;
        for (int i = 0; i < 240; ++i)
        {
            const std::string w = word("w", i * 7919 % 100003);
            const char* const end = i % 12 == 11 ? ".\n" : " ";
            near_text += (i == 30 ? std::string("other") : w) + end;
            base_edited += (i == 200 ? std::string("slightly") : w) + end;
        }
        write_bytes(join_path(root, "near.txt"), near_text);
        reads = 0;
        n = c.update(scope, now_unix(), read, nullptr);
        const bool near_out = reads == 1 && n.reasons["near_duplicate"] == 1;
        write_bytes(join_path(root, "base.txt"), base_edited);
        reads = 0;
        c.update(scope, now_unix(), read, nullptr);
        const size_t edited_reads = reads;
        reads = 0;
        c.update(scope, now_unix(), read, nullptr);
        const size_t settled_reads = reads;
        reads = 0;
        n = c.update(scope, now_unix(), read, nullptr);
        check(near_out && edited_reads + settled_reads == 2 && reads == 0 && n.aside["near_duplicate"] == 1,
            "a near duplicate of a document edited slightly is read again once, and then no more (" +
            std::to_string(edited_reads) + ", " + std::to_string(settled_reads) + " and " + std::to_string(reads) +
            " read)");
    }

    void test_resumed_inventory(const std::string& work)
    {
        /*
            An inventory stopped resumes where it stopped (0.15.0): its walk after the last file it sealed, or its
            decisions after the last count it sealed; a listing of another digest, too old, or after a plain update,
            goes.
        */
        const std::string root = join_path(work, "resumed");
        for (int folder = 0; folder < 3; ++folder)
            for (int file = 0; file < 4; ++file)
            {
                make_dirs(join_path(root, "f" + std::to_string(folder)));
                write_bytes(join_path(root, "f" + std::to_string(folder) + "/d" + std::to_string(file) + ".txt"),
                    std::string(english) + " Folder " + std::to_string(folder) + ", file " + std::to_string(file) +
                    ".");
            }
        const std::string wsroot = join_path(work, "resumed-ws");
        const std::string install = to_hex(random_bytes(16));
        workspace::create(wsroot, install);
        journal j(join_path(work, "resumed-state/training.db"));
        workspace ws(wsroot, install, j, 64 << 20);
        const std::string session = new_identifier();
        effective_policy policy = default_policy();
        policy.max_age_days = 3650;
        policy.pseudonymize = false;
        inventory_scope scope;
        scope.roots = {root};
        size_t visited = 0, reads = 0, walks = 0;
        size_t stop_after_visits = 0, stop_after_reads = 0;
        corpus_builder::walk_mark asked;
        const corpus_builder::resumable_walker walk = [&](const corpus_builder::walk_mark& from,
            const corpus_builder::visitor& visit) {
            ++walks;
            asked = from;
            inventory_scope s = scope;
            s.resume_root = from.root;
            s.resume_path = from.path;
            walk_inventory(s, policy, now_unix(), [&](const file_facts& f, const std::string& why) {
                if (stop_after_visits > 0 && visited >= stop_after_visits)
                    throw inventory_stopped("the service stops");
                ++visited;
                return visit(f, why);
            });
        };
        const corpus_builder::reader read = [&](const file_facts& f) {
            if (stop_after_reads > 0 && reads >= stop_after_reads)
                throw inventory_stopped("the service stops");
            ++reads;
            std::string bytes;
            read_file(f.path, bytes);
            return extract_text(bytes, family_of(f.path));
        };
        const std::string digest = walk_digest(scope, policy);
        corpus_builder c(j, ws, session, random_bytes(32), random_bytes(32), policy);
        c.set_walk_part(4);
        // The walk stops at its seventh file: one part of four sealed.
        stop_after_visits = 6;
        bool stopped = false;
        try { c.update(walk, digest, now_unix(), read, nullptr); }
        catch (const inventory_stopped&) { stopped = true; }
        const bool sealed_part = j.walk_parts(session).size() == 2;
        stop_after_visits = 0;
        visited = 0;
        reads = 0;
        corpus_builder::counts n = c.update(walk, digest, now_unix(), read, nullptr);
        check(stopped && sealed_part && asked.path == join_path(join_path(root, "f0"), "d3.txt") && asked.listed == 4 &&
              visited == 8 && n.listed == 12 && n.used == 12 && reads == 12 && j.walk_parts(session).empty() &&
              n.resumed == 4 && !n.resumed_walked,
            "an inventory stopped in its walk walks after the last file it sealed, and removes its listing at its end "
            "(" + std::to_string(visited) + " files walked again)");
        // Twelve new files; the reading stops at the seventh: the next inventory walks nothing and decides on.
        for (int file = 0; file < 12; ++file)
            write_bytes(join_path(root, "f1/n" + std::to_string(10 + file) + ".txt"),
                std::string(french) + " Nouveau " + std::to_string(file) + ".");
        walks = 0;
        reads = 0;
        stop_after_reads = 6;
        stopped = false;
        try { c.update(walk, digest, now_unix(), read, nullptr); }
        catch (const inventory_stopped&) { stopped = true; }
        const size_t read_before = reads;
        stop_after_reads = 0;
        walks = 0;
        reads = 0;
        n = c.update(walk, digest, now_unix(), read, nullptr);
        check(stopped && read_before == 6 && walks == 0 && reads >= 6 && reads < 12 && n.used == 24 &&
              n.examined == 24 && n.resumed == 24 && n.resumed_walked, "an inventory stopped at its readings decides "
              "on without walking again, from the last count it sealed (" + std::to_string(reads) + " read again)");
        // Another digest, or a listing too old, is walked anew; a plain update removes the listing it finds.
        const auto stop_in_walk = [&] {
            stop_after_visits = 3;
            visited = 0;
            try { c.update(walk, digest, now_unix(), read, nullptr); }
            catch (const inventory_stopped&) {}
            stop_after_visits = 0;
            visited = 0;
        };
        stop_in_walk();
        c.set_walk_part(2);
        stop_in_walk();
        const bool partial = !j.walk_parts(session).empty();
        n = c.update(walk, "another scope", now_unix(), read, nullptr);
        const bool other_digest = asked.path.empty() && visited == 24;
        stop_in_walk();
        visited = 0;
        n = c.update(walk, digest, now_unix() + 2 * walk_resume_seconds, read, nullptr);
        const bool too_old = asked.path.empty() && visited == 24;
        stop_in_walk();
        c.update([&](const corpus_builder::visitor& visit) { walk(corpus_builder::walk_mark(), visit); }, now_unix(),
            read, nullptr);
        check(partial && other_digest && too_old && j.walk_parts(session).empty() && n.used == 24,
            "a listing of another digest or too old is walked anew, and a plain inventory removes it");
        // A listing whose seal does not open is walked anew.
        stop_in_walk();
        std::vector<std::pair<long long, std::string>> parts = j.walk_parts(session);
        parts[1].second[parts[1].second.size() / 2] ^= 1;
        j.put_walk(session, {parts[1]});
        visited = 0;
        n = c.update(walk, digest, now_unix(), read, nullptr);
        check(asked.path.empty() && visited == 24 && n.used == 24, "a listing whose seal does not open is walked anew");
        // A part of another listing, under the same number, does not open: the listing is walked anew.
        stop_in_walk();
        const std::vector<std::pair<long long, std::string>> former = j.walk_parts(session);
        c.update(walk, "a plain scope", now_unix(), read, nullptr);
        stop_in_walk();
        std::vector<std::pair<long long, std::string>> latter = j.walk_parts(session);
        bool swapped = false;
        for (const auto& p : former)
            if (p.first == 1)
            {
                j.put_walk(session, {p});
                swapped = true;
            }
        visited = 0;
        n = c.update(walk, digest, now_unix(), read, nullptr);
        check(swapped && latter.size() == former.size() && asked.path.empty() && visited == 24 && n.used == 24,
            "a part of another listing does not open, and the listing is walked anew");
        /*
            A walk bounded in files counts those its listing holds, as the service bounds the collector: taken up
            after four files, a bound of eight lists four more.
        */
        const size_t bound = 8;
        const corpus_builder::resumable_walker bounded = [&](const corpus_builder::walk_mark& from,
            const corpus_builder::visitor& visit) {
            asked = from;
            inventory_scope s = scope;
            s.resume_root = from.root;
            s.resume_path = from.path;
            s.max_files = bound - std::min(bound, from.walk_listed);
            walk_inventory(s, policy, now_unix(), [&](const file_facts& f, const std::string& why) {
                if (stop_after_visits > 0 && visited >= stop_after_visits)
                    throw inventory_stopped("the service stops");
                ++visited;
                return visit(f, why);
            });
        };
        stop_after_visits = 5;
        visited = 0;
        stopped = false;
        try { c.update(bounded, digest, now_unix(), read, nullptr); }
        catch (const inventory_stopped&) { stopped = true; }
        stop_after_visits = 0;
        visited = 0;
        n = c.update(bounded, digest, now_unix(), read, nullptr);
        check(stopped && asked.walk_listed == 4 && visited == 4 && n.listed == 8 && n.resumed == 4,
            "a walk bounded in files counts those its listing holds as it resumes (" + std::to_string(n.listed) +
            " listed)");
        // A listing taken up whose walk had ended with no file tells it before its removals, alone.
        const std::string empty_root = join_path(work, "resumed-empty");
        make_dirs(empty_root);
        inventory_scope nothing;
        nothing.roots = {empty_root};
        const corpus_builder::resumable_walker walk_nothing = [&](const corpus_builder::walk_mark& from,
            const corpus_builder::visitor& visit) {
            inventory_scope s = nothing;
            s.resume_root = from.root;
            s.resume_path = from.path;
            walk_inventory(s, policy, now_unix(), visit);
        };
        corpus_builder d(j, ws, new_identifier(), random_bytes(32), random_bytes(32), policy);
        bool stop_first = true;
        std::vector<corpus_builder::counts> told;
        d.set_progress([&](const corpus_builder::counts& k) {
            told.push_back(k);
            if (stop_first)
            {
                stop_first = false;
                throw inventory_stopped("the service stops");
            }
        });
        bool stopped_nothing = false;
        try { d.update(walk_nothing, walk_digest(nothing, policy), now_unix(), read, nullptr); }
        catch (const inventory_stopped&) { stopped_nothing = true; }
        told.clear();
        d.update(walk_nothing, walk_digest(nothing, policy), now_unix(), read, nullptr);
        check(stopped_nothing && told.size() >= 2 && told[0].before_removals && told[0].resumed_walked &&
            told[0].resumed == 0 && !told[1].before_removals, "a listing taken up whose walk had ended with no file "
            "tells it before its removals, in a report of its own");
        // The purge of the session removes its listing with its documents.
        stop_in_walk();
        j.erase_documents(session);
        check(j.walk_parts(session).empty(), "the purge of a session removes the listing of its inventory");
    }

#if !defined(_WIN32)
    // Starts a program with its standard input and output on pipes.
    pid_t spawn(const std::string& program, int& to_child, int& from_child)
    {
        int in[2], out[2];
        if (pipe(in) != 0 || pipe(out) != 0)
            return -1;
        const pid_t pid = fork();
        if (pid == 0)
        {
            dup2(in[0], 0);
            dup2(out[1], 1);
            close(in[0]); close(in[1]); close(out[0]); close(out[1]);
            execl(program.c_str(), program.c_str(), static_cast<char*>(nullptr));
            _exit(127);
        }
        close(in[0]);
        close(out[1]);
        to_child = in[1];
        from_child = out[0];
        return pid;
    }

    void test_collector(const std::string& work, const std::string& program)
    {
        const std::string root = join_path(work, "docs");
        effective_policy policy = default_policy();
        policy.max_file_mb = 1;
        policy.max_age_days = 3650;
        inventory_scope scope;
        scope.roots = {root};
        scope.excluded = {join_path(root, "excluded")};
        const int64_t now = now_unix();

        std::map<std::string, std::string> local;
        walk_inventory(scope, policy, now, [&](const file_facts& f, const std::string& why) {
            local[f.path] = why;
            return true;
        });

        int to = -1, from = -1;
        const pid_t pid = spawn(program, to, from);
        check(pid > 0, "the collector program starts");
        channel ch = fd_channel(from, to);
        collector_client client(ch);
        std::map<std::string, std::string> remote;
        const inventory_counts c = client.inventory(scope, policy, now,
            [&](const file_facts& f, const std::string& why) {
                remote[f.path] = why;
                return true;
            });
        check(remote == local && c.admitted == 4, "the collector walks the tree as the core does");
        // A walk that resumes through the pipes (0.15.0): the files after the one named, each with its root.
        {
            inventory_scope resumed = scope;
            resumed.resume_root = 0;
            resumed.resume_path = join_path(root, "c.txt");
            std::vector<std::string> expected, given;
            for (const auto& kv : local)
                if (kv.first > resumed.resume_path)
                    expected.push_back(kv.first);
            bool ranks = true;
            client.inventory(resumed, policy, now, [&](const file_facts& f, const std::string&) {
                given.push_back(f.path);
                ranks = ranks && f.root == 0;
                return true;
            });
            std::sort(given.begin(), given.end());
            check(!given.empty() && given == expected && ranks,
                "the collector resumes a walk after the file named, each file with the rank of its root");
        }
        file_facts doc;
        doc.path = join_path(root, "a.docx");
        const extraction x = client.read(doc, 1 << 20);
        check(x.reason.empty() && x.format == "docx" && x.text == english, "and reads a document through its pipes");
        doc.path = join_path(root, "link.txt");
        check(client.read(doc, 1 << 20).reason == "link", "a link is not followed at reading either");
        doc.path = join_path(root, "big.pdf");
        check(client.read(doc, 1 << 20).reason == "too_large", "nor a file above the bound read");

        // The corpus of a session built through the collector.
        const std::string wsroot = join_path(work, "ws-collector");
        const std::string install = to_hex(random_bytes(16));
        workspace::create(wsroot, install);
        journal j(join_path(work, "state-collector/training.db"));
        workspace ws(wsroot, install, j, 64 << 20);
        effective_policy open_policy = policy;
        open_policy.pseudonymize = false;
        corpus_builder cb(j, ws, new_identifier(), random_bytes(32), random_bytes(32), open_policy);
        const corpus_builder::counts n = cb.update(
            [&](const corpus_builder::visitor& visit) { client.inventory(scope, open_policy, now, visit); }, now,
            [&](const file_facts& f) { return client.read(f, 1 << 20); }, nullptr);
        check(n.added == 3 && n.used == 3, "a corpus is built through the collector");
        if (n.added != 3 || n.used != 3)
            for (const auto& r : n.reasons) std::printf("     %s: %zu\n", r.first.c_str(), r.second);
        // The long names of folders, which a collector away from Windows gives back as they are (D20).
        const std::vector<std::string> asked = {root, join_path(root, "excluded")};
        std::vector<bool> unlisted;
        check(client.long_paths(asked, &unlisted) == asked && unlisted == std::vector<bool>(2, false),
            "the collector gives the long names of folders, here unchanged, none hidden from its listing");
        client.quit();
        int status = 0;
        waitpid(pid, &status, 0);
        check(WIFEXITED(status) && WEXITSTATUS(status) == 0, "the collector ends on its request");
        close(to);
        close(from);

        // A collector that lies breaks its client.
        auto lying = [&](const std::function<void(channel&)>& script) {
            int sv[2];
            socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
            std::thread t([&] {
                channel peer = fd_channel(sv[1], sv[1]);
                std::string request;
                peer.receive(request);
                script(peer);
                shutdown(sv[1], SHUT_RDWR);
            });
            channel mine = fd_channel(sv[0], sv[0]);
            collector_client liar(mine);
            bool broke = false;
            try
            {
                file_facts f;
                f.path = join_path(root, "a.docx");
                liar.inventory(scope, policy, now, [](const file_facts&, const std::string&) { return true; });
                liar.read(f, 1 << 20);
            }
            catch (const std::exception&)
            {
                broke = liar.broken();
            }
            t.join();
            close(sv[0]);
            close(sv[1]);
            return broke;
        };
        check(lying([&](channel& peer) {
            file_facts f;
            f.path = "/etc/passwd";
            json m = json::object();
            m["type"] = "file";
            m["path"] = f.path;
            m["size"] = 10;
            m["modified"] = 0;
            for (const char* k : {"hidden", "system", "encrypted", "on_demand", "link"}) m[k] = false;
            m["reason"] = "";
            peer.send(m.dump());
        }), "a file outside the scope breaks the client");
        check(lying([&](channel& peer) {
            json m = json::object();
            m["type"] = "text";
            peer.send(m.dump());
        }), "an answer of another type breaks it");
        check(lying([&](channel& peer) {
            json end = json::object();
            end["type"] = "end";
            for (const char* k : {"folders", "files", "admitted", "refused_folders", "refused_roots"}) end[k] = 0;
            end["refused_ranks"] = json::parse_or_null("[7]");
            peer.send(end.dump());
        }), "a root that reads nothing out of the scope breaks it");
        check(lying([&](channel& peer) {
            json end = json::object();
            end["type"] = "end";
            for (const char* k : {"folders", "files", "admitted", "refused_folders", "refused_roots"}) end[k] = 0;
            end["refused_ranks"] = json::array();
            peer.send(end.dump());
            std::string request;
            peer.receive(request);
            json head = json::object();
            head["type"] = "text";
            head["reason"] = "";
            head["format"] = "docx";
            head["bytes"] = 10;
            peer.send(head.dump());
            peer.send(std::string(20, 'x'));
        }), "a text longer than announced breaks it");

        /*
            The long names a collector answers write out the short names of the folders asked, and nothing else (D20):
            1 when the client takes them, 0 when they break it, 2 otherwise.
        */
        const auto long_answer = [&](const std::vector<std::string>& paths, const std::vector<std::string>& given,
                                     const json& flags) {
            int sv[2];
            socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
            std::thread t([&] {
                channel peer = fd_channel(sv[1], sv[1]);
                std::string request;
                peer.receive(request);
                json m = json::object();
                m["type"] = "long_paths";
                m["paths"] = json::array();
                for (const std::string& p : given)
                    m["paths"].push_back(p);
                if (!flags.is_null())
                    m["unlisted"] = flags;
                peer.send(m.dump());
                shutdown(sv[1], SHUT_RDWR);
            });
            channel mine = fd_channel(sv[0], sv[0]);
            collector_client asking(mine);
            int taken = 2;
            try
            {
                taken = asking.long_paths(paths) == given ? 1 : 2;
            }
            catch (const std::exception&)
            {
                taken = asking.broken() ? 0 : 2;
            }
            t.join();
            close(sv[0]);
            close(sv[1]);
            return taken;
        };
        json one = json::array(), two = json::array(), word = json::array();
        one.push_back(false);
        two.push_back(false);
        two.push_back(true);
        word.push_back("yes");
        check(long_answer({"C:\\Users\\ALICES~1\\Documents"}, {"C:\\Users\\Alice Smith\\Documents"}, one) == 1 &&
            long_answer({"C:/Users/alice/Docs"}, {"c:\\users\\ALICE\\docs"}, one) == 1 &&
            long_answer({"C:\\"}, {"C:\\"}, one) == 1,
            "long names that write out the short names of the folders are taken");
        check(long_answer({"C:\\Users\\alice\\Documents"}, {"C:\\Users\\bob\\Documents"}, one) == 0 &&
            long_answer({"C:\\Users\\ALICES~1"}, {"D:\\Users\\Alice Smith"}, one) == 0 &&
            long_answer({"C:\\Users\\ALICES~1"}, {"C:\\Users\\.."}, one) == 0 &&
            long_answer({"C:\\Users\\ALICES~1"}, {"C:\\Users\\Alice:stream"}, one) == 0 &&
            long_answer({"C:\\Users\\ALICES~1\\x"}, {"C:\\Users\\Alice\\Smith\\x"}, one) == 0 &&
            long_answer({"C:\\a", "C:\\b"}, {"C:\\a"}, one) == 0 &&
            long_answer({"C:\\a"}, {"C:\\a"}, json()) == 0 && long_answer({"C:\\a"}, {"C:\\a"}, two) == 0 &&
            long_answer({"C:\\a"}, {"C:\\a"}, word) == 0,
            "a collector that changes another folder, the drive or the number of folders or of paths, or that "
            "says no flag for each, breaks its client");
    }
#endif
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::printf("usage: test_collect <scratch folder>\n");
        return 2;
    }
    const std::string work = join_path(argv[1], "test_collect-" + random_hex(8));
    make_dirs(work);
    try
    {
        test_protection();
        test_extraction();
        test_filters();
        test_inventory(work);
#if !defined(_WIN32)
        std::string program = argc > 2 ? argv[2] : join_path(parent_path(executable_path()),
            "albireo-training-collector");
        if (file_exists(program))
            test_collector(work, program);
        else
            check(false, "the collector program is missing: " + program);
#endif
        test_corpus(work);
        test_near_duplicates(work);
        test_resumed_inventory(work);
    }
    catch (const std::exception& e)
    {
        check(false, std::string("unexpected exception: ") + e.what());
    }
    remove_tree(work);
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
