// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    albireo-training-service: the service AlbireoTraining (LocalSystem), alone allowed to talk to
    the relay and to the local services of Albireo and Pseudalis, and to start the confined
    processes.
        albireo-training-service              started by the service control manager
        albireo-training-service --console    the same loop in a console, until Ctrl+C
        albireo-training-service --selftest   checks the confinement and the caps on this computer
                                              and prints its report in JSON (as LocalSystem)
    Every 500 ms the service reads its sensors and the reports of the agents of the sessions,
    asks the protection engine what to do, and applies it: the hard cap of the job of the worker,
    its start, its pause in memory or its end. Two pipes serve the sessions:
        \\.\pipe\albireo-training-agent   the agents of the sessions write the age of the last
                                          input and the full screen state, every 500 ms;
        \\.\pipe\albireo-training         the window reads the state ("status"); an elevated
                                          administrator changes the settings ("enable",
                                          "resources"), runs the checks ("selftest") or purges
                                          before an uninstallation ("uninstall").
    A session open without a fresh report of its agent counts as active: the computer computes
    only while every open session reports its idleness, and a logon, an unlock or a connection to
    a session counts as an input.
    The data folder (%ProgramData%\Albireo-Training) is changed by SYSTEM and the administrators
    only (secure_folder()): the service refuses to run on a folder another account could have
    prepared, reads its settings only from a file that SYSTEM or the administrators own, and keeps
    its workspace in a subfolder "workspace" of a local volume that keeps permissions. The pipes
    grant the sessions reading and writing, never the creation of an instance, and the service
    checks the rights of a request after reading it, by the identity of its client.
*/
#if !defined(_WIN32)
#include <cstdio>
int main()
{
    std::fprintf(stderr, "albireo-training-service runs on Windows\n");
    return 1;
}
#else

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <objbase.h>
#include <sddl.h>
#include <userenv.h>
#include <wtsapi32.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cwctype>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "../../albireo/common/json.h"
#include "../../albireo/common/log.h"
#include "../../albireo/common/platform.h"
#include "../../albireo/windows/service_client.h"
#include "../common/version.h"
#include "../core/channel.h"
#include "../core/collector.h"
#include "../core/grant.h"
#include "../core/protection.h"
#include "../core/schema.h"
#include "../windows/confine.h"
#include "../windows/sensors.h"

using namespace albireo;
using namespace albireo::training;

namespace
{
    const wchar_t* const service_name = L"AlbireoTraining";
    SERVICE_STATUS_HANDLE status_handle = nullptr;
    HANDLE stop_event = nullptr;

    std::string data_folder()
    {
        wchar_t raw[MAX_PATH] = {};
        const DWORD n = GetEnvironmentVariableW(L"ProgramData", raw, MAX_PATH);
        const std::string base = n && n < MAX_PATH ? narrow(raw) : std::string("C:\\ProgramData");
        return join_path(base, "Albireo-Training");
    }

    std::string program(const char* name)
    {
        return join_path(executable_dir(), name);
    }

    struct agent_report
    {
        double idle_seconds = 0;
        bool busy = false;
        double at = -1;
    };

    struct settings_file
    {
        bool enabled = false;
        resource_settings resources;
        std::string workspace;
        relay_settings relay;   // the address of the relay and the grant of its operator for a master

        static settings_file load(const std::string& path)
        {
            settings_file s;
            std::string text;
            // Settings that SYSTEM or the administrators did not write are not those of this computer.
            if (!file_exists(path)) return s;
            if (!owned_by_system(path))
            {
                log_error("settings: the file does not belong to SYSTEM or the administrators; the defaults apply");
                return s;
            }
            if (!read_file(path, text, 1 << 20)) return s;
            const json j = json::parse_or_null(text);
            try
            {
                s.enabled = j["enabled"].as_bool();
                if (j.contains("resources")) s.resources = resource_settings::from_json(j["resources"]);
                s.workspace = j["workspace"].as_string();
                if (j.contains("relay")) s.relay = relay_settings::from_json(j["relay"]);
            }
            catch (const std::exception& e)
            {
                log_error("settings: " + std::string(e.what()) + "; the defaults apply");
                s = settings_file();
            }
            return s;
        }

        bool save(const std::string& path) const
        {
            json j = json::object();
            j["enabled"] = enabled;
            j["resources"] = resources.to_json();
            j["workspace"] = workspace;
            j["relay"] = relay.to_json();
            return write_file_restricted(path, j.dump());
        }
    };

    // What the window shows of the access to the relay: its address, and what the grant holds, never the grant.
    json relay_status(const relay_settings& r)
    {
        json j = json::object();
        j["url"] = r.url;
        j["relay"] = r.relay_name();
        if (r.grant.empty())
        {
            j["grant"] = json();
            return j;
        }
        try
        {
            const relay_grant g = read_grant(r.grant);
            json k = json::array();
            for (const auto& kind : g.kinds) k.push_back(kind);
            json grant = json::object();
            grant["installation"] = g.installation;
            grant["relay"] = g.relay;
            grant["kinds"] = k;
            grant["sessions"] = g.sessions;
            grant["expires"] = g.expires;
            grant["name"] = g.name;
            grant["id"] = g.id;
            grant["signed"] = training_authority_public_key_pem[0] == '\0' ? json() :
                json(grant_signed_by(r.grant, training_authority_public_key_pem));
            j["grant"] = grant;
        }
        catch (const std::exception&)
        {
            j["grant"] = json();
            j["grant_error"] = "form";
        }
        return j;
    }

    // The workspace a setting names: a local folder on a fixed volume that keeps permissions.
    bool workspace_allowed(const std::string& folder, std::string& why)
    {
        const std::wstring w = widen(folder);
        if (w.size() < 3 || !iswalpha(w[0]) || w[1] != L':' || (w[2] != L'\\' && w[2] != L'/'))
        {
            why = "the workspace must be a folder of a local drive (C:\\...)";
            return false;
        }
        const std::wstring root = w.substr(0, 3);
        if (GetDriveTypeW(root.c_str()) != DRIVE_FIXED)
        {
            why = "the workspace must be on a fixed drive";
            return false;
        }
        std::string file_system;
        if (!drive_keeps_permissions(folder, file_system))
        {
            why = "the workspace must be on a drive that keeps permissions (" + file_system + ")";
            return false;
        }
        return true;
    }

    class training_service
    {
    public:
        training_service() : folder_(data_folder())
        {
            secure_ = secure_folder(folder_, secure_error_, true);
            if (secure_)
                settings_ = settings_file::load(join_path(folder_, "settings.json"));
            relay_status_ = relay_status(settings_.relay);
        }

        void run(std::atomic<bool>& stop);
        json selftest();
        bool secure() const { return secure_; }
        const std::string& secure_error() const { return secure_error_; }
        // A logon, an unlock or a connection to a session: an input at once.
        void session_event() { session_event_at_ = now(); }

    private:
        double now() const
        {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
        }
        void agent_server(std::atomic<bool>& stop);
        void agent_connection(HANDLE pipe);
        void ui_server(std::atomic<bool>& stop);
        void ui_connection(HANDLE pipe);
        json answer(const json& request, bool administrator);
        void readings_of_sessions(host_readings& r);
        void probe_albireo(host_readings& r);
        void albireo_prober(std::atomic<bool>& stop);
        void manage_worker(const protection_decision& d);
        bool start_worker(std::string& error);
        void stop_worker(bool now);
        void read_worker(channel* ch);
        bool send_worker(const json& m);
        std::string workspace_folder();
        bool connection_slot();

        std::string folder_;
        bool secure_ = false;
        std::string secure_error_;
        std::atomic<double> session_event_at_{-100};
        std::atomic<int> connections_{0};
        std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
        std::mutex m_;
        settings_file settings_;
        std::map<DWORD, agent_report> agents_;
        json status_ = json::object();
        json relay_status_ = json::object();   // what the window shows of the access to the relay
        bool settings_changed_ = false;
        std::unique_ptr<win::job> job_;
        std::unique_ptr<win::worker_desktop> desktop_;
        win::confined_process worker_;
        std::shared_ptr<channel> worker_channel_;
        std::mutex worker_send_m_;                 // the writers of the pipe of the worker take turns
        std::thread worker_reader_;
        std::atomic<double> worker_heard_at_{-1};
        double worker_stop_at_ = -1;
        bool worker_paused_ = false;
        double worker_intensity_ = -1;             // the intensity the worker received last
        int applied_cap_ = -1;
        bool cap_ok_ = false;
        // What the prober of Albireo found, outside the loop of 500 ms.
        bool albireo_present_ = false;
        double albireo_idle_ = -1;
        double albireo_checked_ = -100;
    };

    void training_service::readings_of_sessions(host_readings& r)
    {
        // Every active session needs a report younger than 5 s, else it counts as active.
        WTS_SESSION_INFOW* sessions = nullptr;
        DWORD count = 0;
        double idle = 24 * 3600;
        bool busy = false;
        const double t = now();
        if (WTSEnumerateSessionsW(WTS_CURRENT_SERVER_HANDLE, 0, 1, &sessions, &count))
        {
            std::lock_guard<std::mutex> lock(m_);
            for (DWORD i = 0; i < count; ++i)
            {
                if (sessions[i].State != WTSActive || sessions[i].SessionId == 0) continue;
                const auto it = agents_.find(sessions[i].SessionId);
                if (it == agents_.end() || t - it->second.at > 5)
                {
                    idle = 0;
                    continue;
                }
                idle = std::min(idle, it->second.idle_seconds);
                busy = busy || it->second.busy;
            }
            WTSFreeMemory(sessions);
        }
        else
        {
            idle = 0;
        }
        // A logon, an unlock or a connection counts as an input.
        idle = std::min(idle, std::max(0.0, t - session_event_at_.load()));
        r.idle_seconds = idle;
        r.busy_display = busy;
    }

    void training_service::albireo_prober(std::atomic<bool>& stop)
    {
        // The requests to Albireo may wait seconds: they stay out of the loop of 500 ms.
        service_client albireo;
        double reloaded = now();
        while (!stop)
        {
            if (now() - reloaded > 300)
            {
                albireo.reload();
                reloaded = now();
            }
            json status;
            std::string error;
            const bool answered = albireo.poll("/albireo/v1/status", status, error, 2);
            // Albireo installed that does not answer is taken as busy, so that training pauses.
            const bool installed = answered || !albireo.data_dir().empty();
            double idle = -1;
            if (answered)
            {
                const json& a = status["activity"];
                idle = a["active"].as_int(0) > 0 ? 0.0 : a["idle_seconds"].as_double(-1);
                if (idle < 0 && a.contains("idle_seconds")) idle = 24 * 3600;
            }
            else if (installed)
            {
                idle = 0;
                albireo.reload();
            }
            {
                std::lock_guard<std::mutex> lock(m_);
                albireo_present_ = installed;
                albireo_idle_ = idle;
                albireo_checked_ = now();
            }
            WaitForSingleObject(stop_event, 5000);
        }
    }

    void training_service::probe_albireo(host_readings& r)
    {
        std::lock_guard<std::mutex> lock(m_);
        const double t = now();
        r.albireo_present = albireo_present_;
        r.albireo_idle_seconds = albireo_present_ && albireo_idle_ >= 0 ? albireo_idle_ + (t - albireo_checked_) : -1;
    }

    void training_service::read_worker(channel* ch)
    {
        // The reports and answers of the worker are read as they come, so that its pipe never fills,
        // each answer with the data frames it announces. A frame out of the protocol ends the reading,
        // and the worker, silent from then on, is replaced.
        std::string frame;
        while (ch->receive(frame))
        {
            worker_heard_at_ = now();
            json head;
            try
            {
                head = parse_canonical(frame, data_frame_bytes, 6, 1u << 20);
            }
            catch (const std::exception&)
            {
                break;
            }
            const long long frames = static_cast<const json&>(head)["frames"].as_int(0);
            if (frames < 0 || frames > (1 << 13))
                break;
            bool ok = true;
            for (long long k = 0; k < frames && ok; ++k)
                ok = ch->receive(frame);
            if (!ok)
                break;
        }
    }

    bool training_service::send_worker(const json& m)
    {
        std::lock_guard<std::mutex> lock(worker_send_m_);
        return worker_channel_ && worker_channel_->send(m.dump());
    }

    bool training_service::start_worker(std::string& error)
    {
        if (!desktop_ || desktop_->name().empty())
        {
            error = "the desktop of the worker is missing";
            return false;
        }
        HANDLE token = win::worker_token(error);
        if (!token) return false;
        const bool ok = win::start_confined(token, widen(program("albireo-training-worker.exe")), L"",
            desktop_->name(), *job_, worker_, error);
        CloseHandle(token);
        if (!ok) return false;
        worker_channel_.reset(new channel(handle_channel(worker_.from_child, worker_.to_child, data_frame_bytes)));
        worker_heard_at_ = now();
        std::shared_ptr<channel> ch = worker_channel_;
        worker_reader_ = std::thread([this, ch] { read_worker(ch.get()); });
        worker_paused_ = true;
        log_info("worker: started, process " + std::to_string(worker_.pid));
        return true;
    }

    void training_service::stop_worker(bool now_too)
    {
        if (!worker_.process) return;
        if (worker_channel_ && worker_stop_at_ < 0 && worker_.alive())
        {
            json m = json::object();
            m["type"] = "stop";
            send_worker(m);
            worker_stop_at_ = now();
        }
        if (now_too || !worker_.alive() || now() - worker_stop_at_ > 10)
        {
            if (worker_.alive()) job_->terminate(1);
            WaitForSingleObject(worker_.process, 5000);
            const DWORD code = worker_.exit_code();
            // The pipes close with the process: the reader of its reports ends.
            if (worker_reader_.joinable()) worker_reader_.join();
            worker_channel_.reset();
            worker_.close();
            worker_stop_at_ = -1;
            log_info("worker: ended (code " + std::to_string(code) + ")");
        }
    }

    void training_service::manage_worker(const protection_decision& d)
    {
        std::string error;
        if (applied_cap_ != d.cpu_cap_percent || !cap_ok_)
        {
            cap_ok_ = job_->set_cpu_cap(d.cpu_cap_percent, error);
            if (cap_ok_) applied_cap_ = d.cpu_cap_percent;
            else log_error("job: " + error);
        }
        // A worker that ended by itself, crashed or met the memory bound is taken away, as is one
        // that has not reported for a minute although it reports every second.
        if (worker_.process && !worker_.alive())
        {
            log_error("worker: ended by itself (code " + std::to_string(worker_.exit_code()) + ")");
            stop_worker(true);
        }
        else if (worker_.process && worker_stop_at_ < 0 && now() - worker_heard_at_.load() > 60)
        {
            log_error("worker: silent for a minute, ended");
            stop_worker(true);
        }
        // Without its hard cap, the worker computes nothing.
        if (d.compute && cap_ok_)
        {
            // A worker asked to stop ends first; the next one starts once it has.
            if (worker_stop_at_ >= 0)
            {
                stop_worker(false);
                return;
            }
            if (!worker_.process && !start_worker(error))
            {
                log_error("worker: " + error);
                return;
            }
            // The intensity goes with run, again when it moves by a twentieth.
            if (worker_channel_ && (worker_paused_ || std::abs(d.intensity - worker_intensity_) >= 0.05))
            {
                json m = json::object();
                m["type"] = "run";
                m["intensity"] = d.intensity;
                const bool sent = send_worker(m);
                worker_paused_ = !sent;
                if (sent)
                    worker_intensity_ = d.intensity;
            }
        }
        else if (d.keep_worker || (d.compute && !cap_ok_))
        {
            if (worker_.process && !worker_paused_ && worker_channel_)
            {
                json m = json::object();
                m["type"] = "pause";
                send_worker(m);
                worker_paused_ = true;
            }
        }
        else
        {
            stop_worker(false);
        }
    }

    std::string training_service::workspace_folder()
    {
        // A subfolder of its own, which alone receives the access of LocalService.
        std::string root;
        {
            std::lock_guard<std::mutex> lock(m_);
            root = settings_.workspace.empty() ? folder_ : settings_.workspace;
        }
        std::string why;
        if (root != folder_ && !workspace_allowed(root, why))
        {
            log_error("workspace: " + why + "; the data folder holds it");
            root = folder_;
        }
        return join_path(root, "workspace");
    }

    /*
        Makes the workspace usable by the worker: the folder that holds it changed by SYSTEM and the
        administrators only, then the subfolder, made by the service or found owned by them and no
        link, which alone receives the access of LocalService and the low label. The data folder of
        the component, or a folder the setting names that does not exist yet, receives these
        permissions; an existing folder the setting names must have them already, so that no folder
        of a user is ever changed.
    */
    bool prepare_workspace(const std::string& workspace, bool own_root, std::string& error)
    {
        const std::string root = parent_path(workspace);
        if (own_root || GetFileAttributesW(widen(root).c_str()) == INVALID_FILE_ATTRIBUTES)
        {
            if (!secure_folder(root, error))
                return false;
        }
        else if (!folder_admin_only(root))
        {
            error = "the folder named for the workspace must be changed by SYSTEM and the administrators only";
            return false;
        }
        const std::wstring w = widen(workspace);
        const DWORD attributes = GetFileAttributesW(w.c_str());
        if (attributes == INVALID_FILE_ATTRIBUTES)
        {
            if (!CreateDirectoryW(w.c_str(), nullptr))
            {
                error = "the workspace cannot be created (error " + std::to_string(GetLastError()) + ")";
                return false;
            }
        }
        else if ((attributes & FILE_ATTRIBUTE_DIRECTORY) == 0 || (attributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0 ||
                 !owned_by_system(workspace))
        {
            error = "the workspace is a link, a file or a folder of another account";
            return false;
        }
        return win::prepare_workspace_acl(w, error);
    }

    void training_service::run(std::atomic<bool>& stop)
    {
        if (!secure_)
        {
            // Nothing is written in a folder another account could have prepared, the log included.
            std::fprintf(stderr, "Albireo-Training: the data folder is not safe (%s); the service stops\n",
                secure_error_.c_str());
            OutputDebugStringW(widen("Albireo-Training: the data folder is not safe: " + secure_error_).c_str());
            return;
        }
        CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        log_file::instance().open(join_path(folder_, "service.log"));
        log_info(std::string("Albireo-Training ") + ALBIREO_TRAINING_VERSION + " starts");
        std::string error;
        job_.reset(new win::job());
        desktop_.reset(new win::worker_desktop());
        if (desktop_->name().empty())
            log_error("worker: Windows refused its window station or its desktop (error " +
                std::to_string(GetLastError()) + ")");
        // The confinement is checked again every minute until it holds: nothing computes before.
        bool confined = false;
        double confinement_tried = -100;
        const auto confine = [&] {
            confinement_tried = now();
            bool ok = true;
            for (const char* name : {"albireo-training-worker.exe", "albireo-training-collector.exe"})
                if (!win::block_network(widen(program(name)), error))
                {
                    log_error("network filter: " + error + "; nothing is computed");
                    ok = false;
                }
            MEMORYSTATUSEX memory = {};
            memory.dwLength = sizeof(memory);
            GlobalMemoryStatusEx(&memory);
            if (!job_->limit(memory.ullTotalPhys / 2, 1, error))
            {
                log_error("job: " + error + "; nothing is computed");
                ok = false;
            }
            return ok;
        };
        confined = confine();
        std::thread agents([this, &stop] { agent_server(stop); });
        std::thread ui([this, &stop] { ui_server(stop); });
        std::thread albireo([this, &stop] { albireo_prober(stop); });

        const std::string workspace = workspace_folder();
        const bool workspace_ok = prepare_workspace(workspace, parent_path(workspace) == folder_, error);
        if (!workspace_ok)
        {
            log_error("workspace: " + error + "; nothing is computed");
            confined = false;
        }
        resource_settings resources;
        bool enabled = false;
        {
            std::lock_guard<std::mutex> lock(m_);
            resources = settings_.resources;
            enabled = settings_.enabled;
        }
        win::host_sensors sensors(widen(workspace));
        log_info("sensors: " + sensors.description());
        ULARGE_INTEGER free_bytes = {}, total = {}, free_total = {};
        GetDiskFreeSpaceExW(widen(workspace).c_str(), &free_bytes, &total, &free_total);
        const disk_budget budget = automatic_disk_budget(total.QuadPart, free_bytes.QuadPart);
        resource_settings applied = resources;
        applied.enabled = enabled && confined;
        protection_engine engine(applied, budget.reserve);
        std::string last_reasons = "-";
        while (!stop)
        {
            if (!confined && workspace_ok && now() - confinement_tried >= 60 && confine())
            {
                confined = true;
                std::lock_guard<std::mutex> lock(m_);
                settings_changed_ = true;
            }
            {
                std::lock_guard<std::mutex> lock(m_);
                if (settings_changed_)
                {
                    applied = settings_.resources;
                    applied.enabled = settings_.enabled && confined;
                    engine.set_settings(applied);
                    settings_changed_ = false;
                }
            }
            host_readings r;
            r.time = now();
            SYSTEMTIME local;
            GetLocalTime(&local);
            r.weekday = (local.wDayOfWeek + 6) % 7;
            r.minute = local.wHour * 60 + local.wMinute;
            sensors.read(r, r.time, job_->cpu_time());
            readings_of_sessions(r);
            probe_albireo(r);
            const protection_decision d = engine.update(r);
            manage_worker(d);
            std::string reasons;
            for (const auto& w : d.reasons) reasons += (reasons.empty() ? "" : ",") + w;
            if (reasons != last_reasons)
            {
                log_info(d.compute ? "compute" : "pause: " + (reasons.empty() ? std::string("waiting") : reasons));
                last_reasons = reasons;
            }
            json s = json::object();
            s["version"] = ALBIREO_TRAINING_VERSION;
            s["enabled"] = applied.enabled;
            s["confined"] = confined;
            s["compute"] = d.compute;
            s["keep_worker"] = d.keep_worker;
            s["cpu_cap"] = d.cpu_cap_percent;
            s["gpu_cap"] = d.gpu_cap_percent;
            s["intensity"] = d.intensity;
            json lowered = json::array();
            for (const auto& w : d.reduced) lowered.push_back(w);
            s["reduced"] = lowered;
            json why = json::array(), missing = json::array();
            for (const auto& w : d.reasons) why.push_back(w);
            for (const auto& w : d.unavailable) missing.push_back(w);
            s["reasons"] = why;
            s["unavailable"] = missing;
            s["resume_in"] = d.compute ? 0.0 : std::max(0.0, d.resume_at - r.time);
            json readings = json::object();
            readings["idle_seconds"] = r.idle_seconds;
            readings["memory_available"] = r.memory_available_share;
            readings["other_cpu"] = r.other_cpu_share;
            readings["other_cpu_recent"] = r.other_cpu_recent;
            readings["host_work"] = r.host_work_share;
            readings["gpu_utilization"] = r.gpu_utilization;
            readings["gpu_celsius"] = r.gpu_celsius;
            readings["cpu_celsius"] = r.cpu_celsius;
            readings["battery"] = r.battery_percent;
            readings["on_battery"] = r.on_battery;
            readings["disk_free"] = r.disk_free_bytes;
            s["readings"] = readings;
            s["workspace"] = workspace;
            s["budget"] = static_cast<unsigned long long>(budget.budget);
            s["reserve"] = static_cast<unsigned long long>(budget.reserve);
            s["resources"] = applied.to_json();
            {
                std::lock_guard<std::mutex> lock(m_);
                s["relay"] = relay_status_;
                status_ = s;
            }
            WaitForSingleObject(stop_event, 500);
        }
        stop_worker(true);
        agents.detach();
        ui.detach();
        albireo.join();
        log_info("Albireo-Training stops");
        CoUninitialize();
    }

    /*
        A pipe whose instances only SYSTEM creates: the sessions get reading, writing of data and of
        attributes (0x12019b), never FILE_CREATE_PIPE_INSTANCE, which GENERIC_WRITE would carry.
        The first instance of the service is the first instance of the pipe: a pipe of that name made
        before it by another account is refused, and the clients check that the server is the service.
    */
    HANDLE make_pipe(const wchar_t* name, DWORD access, const wchar_t* sddl, bool first)
    {
        SECURITY_ATTRIBUTES sa = {};
        sa.nLength = sizeof(sa);
        PSECURITY_DESCRIPTOR sd = nullptr;
        if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, SDDL_REVISION_1, &sd, nullptr))
            return INVALID_HANDLE_VALUE;
        sa.lpSecurityDescriptor = sd;
        HANDLE h = CreateNamedPipeW(name, access | (first ? FILE_FLAG_FIRST_PIPE_INSTANCE : 0),
            PIPE_TYPE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS, 64, 1 << 16, 1 << 16, 0, &sa);
        LocalFree(sd);
        return h;
    }

    bool training_service::connection_slot()
    {
        // At most 32 connections at once: a flood of them is refused instead of exhausting the threads.
        if (++connections_ > 32)
        {
            --connections_;
            return false;
        }
        return true;
    }

    void training_service::agent_server(std::atomic<bool>& stop)
    {
        bool first = true;
        while (!stop)
        {
            HANDLE pipe = make_pipe(L"\\\\.\\pipe\\albireo-training-agent", PIPE_ACCESS_INBOUND,
                L"D:P(A;;GA;;;SY)(A;;0x12019b;;;IU)", first);
            if (pipe == INVALID_HANDLE_VALUE)
            {
                if (first) log_error("pipe of the agents: refused (error " + std::to_string(GetLastError()) + ")");
                Sleep(1000);
                continue;
            }
            first = false;
            if ((ConnectNamedPipe(pipe, nullptr) || GetLastError() == ERROR_PIPE_CONNECTED) && connection_slot())
            {
                try
                {
                    std::thread([this, pipe] { agent_connection(pipe); --connections_; }).detach();
                }
                catch (const std::exception&)
                {
                    --connections_;
                    CloseHandle(pipe);
                }
            }
            else
            {
                CloseHandle(pipe);
            }
        }
    }

    void training_service::agent_connection(HANDLE pipe)
    {
        ULONG session = 0;
        if (!GetNamedPipeClientSessionId(pipe, &session) || session == 0)
        {
            CloseHandle(pipe);
            return;
        }
        channel ch = handle_channel(pipe, pipe, 4096);
        std::string frame;
        while (ch.receive(frame))
        {
            try
            {
                const json m = parse_canonical(frame, 4096, 2, 16);
                strict_object o(m, "agent", 8);
                o.choice("type", {"input"});
                agent_report a;
                a.idle_seconds = static_cast<double>(o.integer("idle_ms", 0, 1LL << 40)) / 1000.0;
                a.busy = o.boolean("busy");
                o.done();
                a.at = now();
                std::lock_guard<std::mutex> lock(m_);
                agents_[session] = a;
            }
            catch (const std::exception&)
            {
                break;
            }
        }
        {
            std::lock_guard<std::mutex> lock(m_);
            agents_.erase(session);
        }
        DisconnectNamedPipe(pipe);
        CloseHandle(pipe);
    }

    bool client_is_administrator(HANDLE pipe)
    {
        if (!ImpersonateNamedPipeClient(pipe)) return false;
        HANDLE token = nullptr;
        BOOL member = FALSE;
        if (OpenThreadToken(GetCurrentThread(), TOKEN_QUERY, TRUE, &token))
        {
            SID_IDENTIFIER_AUTHORITY nt = SECURITY_NT_AUTHORITY;
            PSID admins = nullptr;
            if (AllocateAndInitializeSid(&nt, 2, SECURITY_BUILTIN_DOMAIN_RID, DOMAIN_ALIAS_RID_ADMINS, 0, 0, 0, 0, 0, 0,
                    &admins))
            {
                if (!CheckTokenMembership(token, admins, &member)) member = FALSE;
                FreeSid(admins);
            }
            CloseHandle(token);
        }
        RevertToSelf();
        return member != FALSE;
    }

    void training_service::ui_server(std::atomic<bool>& stop)
    {
        bool first = true;
        while (!stop)
        {
            HANDLE pipe = make_pipe(L"\\\\.\\pipe\\albireo-training", PIPE_ACCESS_DUPLEX,
                L"D:P(A;;GA;;;SY)(A;;0x12019b;;;BA)(A;;0x12019b;;;IU)", first);
            if (pipe == INVALID_HANDLE_VALUE)
            {
                if (first) log_error("pipe of the window: refused (error " + std::to_string(GetLastError()) + ")");
                Sleep(1000);
                continue;
            }
            first = false;
            if ((ConnectNamedPipe(pipe, nullptr) || GetLastError() == ERROR_PIPE_CONNECTED) && connection_slot())
            {
                try
                {
                    std::thread([this, pipe] { ui_connection(pipe); --connections_; }).detach();
                }
                catch (const std::exception&)
                {
                    --connections_;
                    CloseHandle(pipe);
                }
            }
            else
            {
                CloseHandle(pipe);
            }
        }
    }

    void training_service::ui_connection(HANDLE pipe)
    {
        channel ch = handle_channel(pipe, pipe, 1 << 16);
        std::string frame;
        while (ch.receive(frame))
        {
            json reply;
            try
            {
                // The identity of the client is the one of the message just read.
                const bool administrator = client_is_administrator(pipe);
                reply = answer(parse_canonical(frame, 1 << 16, 6, 512), administrator);
            }
            catch (const std::exception& e)
            {
                reply = json::object();
                reply["error"] = e.what();
            }
            if (!ch.send(reply.dump())) break;
        }
        DisconnectNamedPipe(pipe);
        CloseHandle(pipe);
    }

    json training_service::answer(const json& request, bool administrator)
    {
        const std::string type = request["type"].as_string();
        if (type == "status")
        {
            std::lock_guard<std::mutex> lock(m_);
            return status_;
        }
        if (!administrator)
            throw schema_error("this request needs the rights of an administrator");
        json reply = json::object();
        if (type == "enable")
        {
            strict_object o(request, "request", 4);
            o.choice("type", {"enable"});
            const bool on = o.boolean("on");
            o.done();
            std::lock_guard<std::mutex> lock(m_);
            settings_.enabled = on;
            settings_changed_ = true;
            reply["ok"] = settings_.save(join_path(folder_, "settings.json"));
        }
        else if (type == "resources")
        {
            strict_object o(request, "request", 4);
            o.choice("type", {"resources"});
            const resource_settings r = resource_settings::from_json(o.raw("settings"));
            o.done();
            std::lock_guard<std::mutex> lock(m_);
            settings_.resources = r;
            settings_changed_ = true;
            reply["ok"] = settings_.save(join_path(folder_, "settings.json"));
        }
        else if (type == "relay")
        {
            // The address of the relay and the grant of its operator, which the window enters.
            strict_object o(request, "request", 4);
            o.choice("type", {"relay"});
            const relay_settings r = relay_settings::from_json(o.raw("settings"));
            o.done();
            std::lock_guard<std::mutex> lock(m_);
            settings_.relay = r;
            // What the window shows of it, read once per change: a signature checked every half second would
            // cost the computer for nothing.
            relay_status_ = relay_status(r);
            settings_changed_ = true;
            reply["ok"] = settings_.save(join_path(folder_, "settings.json"));
        }
        else if (type == "selftest")
        {
            reply = selftest();
        }
        else if (type == "uninstall")
        {
            // The service holds no session yet: nothing to purge beyond the settings.
            std::lock_guard<std::mutex> lock(m_);
            settings_.enabled = false;
            settings_changed_ = true;
            reply["ok"] = remove_file(join_path(folder_, "settings.json")) ||
                !file_exists(join_path(folder_, "settings.json"));
        }
        else
        {
            throw schema_error("unknown request " + type);
        }
        return reply;
    }

    json training_service::selftest()
    {
        json report = json::object();
        std::string error;
        if (!secure_)
        {
            report["error"] = "the data folder is not safe: " + secure_error_;
            return report;
        }
        const std::string worker_path = program("albireo-training-worker.exe");
        const std::string collector_path = program("albireo-training-collector.exe");
        report["network_filters"] = win::block_network(widen(worker_path), error) &&
                                    win::block_network(widen(collector_path), error);
        if (!error.empty()) report["network_filters_error"] = error;
        const std::string workspace = workspace_folder();
        error.clear();
        report["workspace"] = workspace;
        report["workspace_prepared"] = prepare_workspace(workspace, parent_path(workspace) == folder_, error);
        if (!error.empty()) report["workspace_error"] = error;

        // The worker: it writes in the workspace, nowhere else, and connects nowhere.
        {
            win::job j;
            win::worker_desktop desktop;
            json w = json::object();
            error.clear();
            HANDLE token = win::worker_token(error);
            win::confined_process p;
            if (token && j.limit(1ull << 30, 1, error) &&
                win::start_confined(token, widen(worker_path), L"", desktop.name(), j, p, error))
            {
                channel ch = handle_channel(p.from_child, p.to_child, data_frame_bytes);
                // A process that dies at its start is seen here, its code with it.
                Sleep(1000);
                w["alive"] = p.alive();
                if (!p.alive())
                    w["exit_code"] = static_cast<long long>(p.exit_code());
                json probe = json::object();
                probe["type"] = "probe";
                json writes = json::array();
                writes.push_back(workspace);
                writes.push_back("C:\\Users\\Public");
                writes.push_back("C:\\Windows\\Temp");
                probe["write"] = writes;
                probe["read"] = json::array();
                probe["read"].push_back("C:\\Users\\Public\\Documents");
                probe["connect"] = "cydral-technology.eu:443";
                ch.send(probe.dump());
                std::string frame;
                for (int k = 0; k < 20 && ch.receive(frame); ++k)
                {
                    const json m = json::parse_or_null(frame);
                    if (m["type"].as_string() == "probe")
                    {
                        w["probe"] = m;
                        break;
                    }
                }
                // The cap: 30 % of the processors for 10 s, then 1 % for 2 s, on the fixed load of the
                // measures.
                const unsigned cores = std::max(1u, std::thread::hardware_concurrency());
                j.set_cpu_cap(30, error);
                json measure = json::object();
                measure["type"] = "measure";
                ch.send(measure.dump());
                json run = json::object();
                run["type"] = "run";
                ch.send(run.dump());
                const uint64_t t0 = j.cpu_time();
                const auto w0 = std::chrono::steady_clock::now();
                Sleep(10000);
                const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
                w["share_at_30"] = static_cast<double>(j.cpu_time() - t0) / 1e7 / wall / cores;
                j.set_cpu_cap(1, error);
                const auto w1 = std::chrono::steady_clock::now();
                Sleep(500);
                const uint64_t t1 = j.cpu_time();
                Sleep(2000);
                const double wall1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - w1).count() - 0.5;
                w["share_at_1"] = static_cast<double>(j.cpu_time() - t1) / 1e7 / wall1 / cores;
                json stop = json::object();
                stop["type"] = "stop";
                ch.send(stop.dump());
                WaitForSingleObject(p.process, 10000);
                j.terminate(1);
                p.close();
            }
            else
            {
                w["error"] = error;
            }
            if (token) CloseHandle(token);
            report["worker"] = w;
        }

        // The collector of the active console session: it reads, writes nowhere and connects nowhere.
        {
            json c = json::object();
            const DWORD session = WTSGetActiveConsoleSessionId();
            win::job j;
            HANDLE token = session != 0xFFFFFFFF ? win::collector_token(session, error) : nullptr;
            win::confined_process p;
            if (token && j.limit(512ull << 20, 1, error) &&
                win::start_confined(token, widen(collector_path), L"", L"winsta0\\default", j, p, error))
            {
                channel ch = handle_channel(p.from_child, p.to_child, 1u << 20);
                Sleep(1000);
                c["alive"] = p.alive();
                if (!p.alive())
                    c["exit_code"] = static_cast<long long>(p.exit_code());
                c["session"] = static_cast<long long>(session);
                wchar_t profile[MAX_PATH] = {};
                DWORD size = MAX_PATH;
                HANDLE user = nullptr;
                std::string documents;
                if (WTSQueryUserToken(session, &user))
                {
                    if (GetUserProfileDirectoryW(user, profile, &size))
                        documents = join_path(narrow(profile), "Documents");
                    CloseHandle(user);
                }
                json probe = json::object();
                probe["type"] = "probe";
                json writes = json::array(), reads = json::array();
                if (!documents.empty())
                {
                    writes.push_back(documents);
                    writes.push_back(join_path(narrow(profile), "AppData\\LocalLow"));
                    reads.push_back(documents);
                }
                writes.push_back("C:\\Windows\\Temp");
                probe["write"] = writes;
                probe["read"] = reads;
                probe["connect"] = "cydral-technology.eu:443";
                std::string frame;
                if (ch.send(probe.dump()) && ch.receive(frame))
                    c["probe"] = json::parse_or_null(frame);
                json quit = json::object();
                quit["type"] = "quit";
                ch.send(quit.dump());
                WaitForSingleObject(p.process, 5000);
                j.terminate(1);
                p.close();
            }
            else
            {
                c["error"] = token ? error : (session == 0xFFFFFFFF ? "no console session" : error);
            }
            if (token) CloseHandle(token);
            report["collector"] = c;
        }
        return report;
    }

    // The service object is never destroyed: the threads of the pipes, detached, may outlive run().
    std::atomic<training_service*> active_service(nullptr);
    std::atomic<bool> stopping(false);

    void report(DWORD state, DWORD code = NO_ERROR)
    {
        SERVICE_STATUS s = {};
        s.dwServiceType = SERVICE_WIN32_OWN_PROCESS;
        s.dwCurrentState = state;
        s.dwControlsAccepted = state == SERVICE_RUNNING
            ? SERVICE_ACCEPT_STOP | SERVICE_ACCEPT_SHUTDOWN | SERVICE_ACCEPT_SESSIONCHANGE : 0;
        s.dwWin32ExitCode = code;
        s.dwWaitHint = 10000;
        SetServiceStatus(status_handle, &s);
    }

    DWORD WINAPI control(DWORD code, DWORD event, LPVOID, LPVOID)
    {
        if (code == SERVICE_CONTROL_STOP || code == SERVICE_CONTROL_SHUTDOWN)
        {
            report(SERVICE_STOP_PENDING);
            stopping = true;
            SetEvent(stop_event);
            return NO_ERROR;
        }
        if (code == SERVICE_CONTROL_SESSIONCHANGE)
        {
            // Someone at a session: its agent may not run yet, the cap goes down at once.
            training_service* service = active_service.load();
            if ((event == WTS_CONSOLE_CONNECT || event == WTS_REMOTE_CONNECT || event == WTS_SESSION_LOGON ||
                    event == WTS_SESSION_UNLOCK) && service)
                service->session_event();
            return NO_ERROR;
        }
        return code == SERVICE_CONTROL_INTERROGATE ? NO_ERROR : ERROR_CALL_NOT_IMPLEMENTED;
    }

    void WINAPI service_main(DWORD, LPWSTR*)
    {
        status_handle = RegisterServiceCtrlHandlerExW(service_name, control, nullptr);
        if (!status_handle) return;
        report(SERVICE_START_PENDING);
        training_service* service = new training_service();
        active_service = service;
        if (!service->secure())
        {
            service->run(stopping);
            report(SERVICE_STOPPED, ERROR_ACCESS_DENIED);
            return;
        }
        report(SERVICE_RUNNING);
        service->run(stopping);
        report(SERVICE_STOPPED);
    }

    BOOL WINAPI console_handler(DWORD)
    {
        stopping = true;
        SetEvent(stop_event);
        return TRUE;
    }
}

int wmain(int argc, wchar_t** argv)
{
    SetDllDirectoryW(L"");
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_APPLICATION_DIR);
    stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    const std::wstring mode = argc > 1 ? argv[1] : L"";
    if (mode == L"--console")
    {
        log_file::instance().set_console(true);
        SetConsoleCtrlHandler(console_handler, TRUE);
        training_service* service = new training_service();
        service->run(stopping);
        return 0;
    }
    if (mode == L"--selftest")
    {
        training_service s;
        std::printf("%s\n", s.selftest().dump().c_str());
        return s.secure() ? 0 : 1;
    }
    wchar_t name[] = L"AlbireoTraining";
    SERVICE_TABLE_ENTRYW table[] = {{name, service_main}, {nullptr, nullptr}};
    return StartServiceCtrlDispatcherW(table) ? 0 : 1;
}

#endif
