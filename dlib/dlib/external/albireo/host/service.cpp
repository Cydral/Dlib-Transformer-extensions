// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#if defined(_WIN32) && !defined(_WIN32_WINNT)
#define _WIN32_WINNT 0x0A00
#endif

#include <dlib/external/httplib/httplib.h>

#include "service.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>

#include "../common/browser_storage.h"
#include "../common/builtin_models.h"
#include "../common/engine_api.h"
#include "../common/engine_loader.h"
#include "../common/log.h"
#include "../common/platform.h"
#include "../common/system_info.h"
#include "../common/version.h"
#include "certificates.h"
#include "crypto.h"
#include "http_fetch.h"
#include "model_fit.h"
#include "relay.h"
#include "web_access.h"

namespace albireo
{

    namespace
    {
        const int64_t catalog_period = 6 * 3600;
        const int64_t update_period = 6 * 3600;
        const int64_t certificate_period = 24 * 3600;
        const int64_t inbox_period = 60;

        /*
            The key of the database that records the default model of the catalog chosen for the work in the
            background, which keeps it when a later catalog names another default model.
        */
        const char* const background_record = "background_model";

        // The errors of the requests that the service ends.
        const char* const stopping_reason = "the service stops";
        const char* const offline_reason = "offline mode: no request leaves this computer";

        std::string trim(const std::string& s)
        {
            const size_t b = s.find_first_not_of(" \t\r\n");
            if (b == std::string::npos) return std::string();
            const size_t e = s.find_last_not_of(" \t\r\n");
            return s.substr(b, e - b + 1);
        }

        bool ends_with(const std::string& s, const std::string& suffix)
        {
            return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
        }

        bool is_role(const std::string& r)
        {
            for (const char* m : model_roles)
                if (r == m) return true;
            return r == embedding_role;
        }

        // True when the catalog entry of a model names the role among its uses.
        bool has_role(const json& descriptor, const std::string& role)
        {
            for (const auto& r : descriptor["roles"].elements())
                if (r.as_string() == role) return true;
            return false;
        }

        // The names of a path between its separators.
        std::vector<std::string> path_names(const std::string& p)
        {
#if defined(_WIN32)
            const char* const separators = "\\/";
#else
            const char* const separators = "/";
#endif
            std::vector<std::string> names;
            for (size_t at = 0; at <= p.size();)
            {
                size_t end = p.find_first_of(separators, at);
                if (end == std::string::npos) end = p.size();
                if (end > at) names.push_back(p.substr(at, end - at));
                at = end + 1;
            }
            return names;
        }

        bool same_name(const std::string& a, const std::string& b)
        {
#if defined(_WIN32)
            const std::wstring x = widen(a), y = widen(b);
            return CompareStringOrdinal(x.c_str(), static_cast<int>(x.size()), y.c_str(), static_cast<int>(y.size()),
                TRUE) == CSTR_EQUAL;
#else
            return a == b;
#endif
        }

        /*
            Whether path, as written, is folder or lies under it, the letters of the names
            compared in either case on Windows; within receives folder followed by the names
            of path beyond it.  The file system is not read.
        */
        bool path_under(const std::string& path, const std::string& folder, std::string& within)
        {
            const std::vector<std::string> p = path_names(path), f = path_names(folder);
            if (f.empty() || p.size() < f.size()) return false;
            for (size_t i = 0; i < f.size(); ++i)
                if (!same_name(p[i], f[i])) return false;
            within = folder;
            for (size_t i = f.size(); i < p.size(); ++i) within = join_path(within, p[i]);
            return true;
        }

        /*
            The code of a path that the imports by path refuse from its text alone, or an
            empty string: relative, on a share, a device or a namespace of the system, or
            invalid.  The file system is not read, so that nothing is revealed of it.
        */
        std::string path_problem(const std::string& p)
        {
            if (p.empty() || p.size() > 4096) return "import_path_invalid";
            for (char c : p)
                if (static_cast<unsigned char>(c) < 0x20) return "import_path_invalid";
#if defined(_WIN32)
            const bool separator = p[0] == '\\' || p[0] == '/';
            if (p.size() >= 2 && separator && (p[1] == '\\' || p[1] == '/'))
            {
                // \\?\ and \\.\ name the namespaces of the system, \\server\share a share.
                if (p.size() >= 3 && (p[2] == '?' || p[2] == '.')) return "import_path_device";
                return "import_path_network";
            }
            if (p.compare(0, 4, "\\??\\") == 0) return "import_path_device";
            const bool letter = (p[0] >= 'A' && p[0] <= 'Z') || (p[0] >= 'a' && p[0] <= 'z');
            if (p.size() < 3 || !letter || p[1] != ':' || (p[2] != '\\' && p[2] != '/')) return "import_path_relative";
            // A stream (file:stream) or a wildcard.
            if (p.find_first_of(":*?\"<>|", 2) != std::string::npos) return "import_path_invalid";
            const std::vector<std::string> names = path_names(p.substr(3));
            for (const auto& n : names)
            {
                if (n == "." || n == "..") return "import_path_invalid";
                // The names of devices, which Windows opens as devices in any folder: CON, NUL, COM1...
                std::string stem = n.substr(0, n.find('.'));
                while (!stem.empty() && stem.back() == ' ') stem.pop_back();
                for (char& c : stem) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
                const bool numbered = stem.size() == 4
                    && (stem.compare(0, 3, "COM") == 0 || stem.compare(0, 3, "LPT") == 0) && stem[3] >= '0'
                    && stem[3] <= '9';
                if (numbered || stem == "CON" || stem == "PRN" || stem == "AUX" || stem == "NUL" || stem == "CONIN$"
                    || stem == "CONOUT$")
                    return "import_path_device";
            }
            if (GetDriveTypeW(widen(p.substr(0, 2) + "\\").c_str()) == DRIVE_REMOTE) return "import_path_network";
#else
            if (p[0] != '/') return "import_path_relative";
            if (p.compare(0, 2, "//") == 0) return "import_path_network";
            for (const auto& n : path_names(p))
                if (n == "." || n == "..") return "import_path_invalid";
            const std::vector<std::string> names = path_names(p);
            if (!names.empty() && (names[0] == "dev" || names[0] == "proc" || names[0] == "sys"))
                return "import_path_device";
#endif
            return std::string();
        }

        /*
            The certificates of the local server (certificates.h), and on Windows the trust
            of a new authority: it takes the place of the authority the machine trusted, or
            follows the choice of the installation (host_settings::trust_authority).
        */
        bool prepare_certificates(const std::string& dir, int trust_choice, bool& renewed, std::string& error)
        {
#if defined(_WIN32)
            const bool was_trusted = authority_trusted();
#endif
            if (!ensure_certificates(dir, renewed, error)) return false;
#if defined(_WIN32)
            if (renewed && (trust_choice > 0 || (trust_choice < 0 && was_trusted)))
            {
                std::string e;
                if (trust_authority(dir, e))
                    log_info("certificates: the new local authority is trusted by this computer");
                else
                    log_warning("certificates: " + e);
            }
            else if (renewed && was_trusted)
            {
                // Not trusted by the choice of the installation: the earlier authority leaves.
                untrust_authority();
            }
#else
            (void)trust_choice;
#endif
            return true;
        }

        // Whether an error of SQLite tells a damaged database, which never opens again by itself.
        bool damaged_database(const std::string& what)
        {
            return what.find("not a database") != std::string::npos || what.find("malformed") != std::string::npos;
        }

        // Keeps a damaged database aside under a name of its own, with its journal; false when it cannot be renamed.
        bool set_aside_database(const std::string& db_path, const std::string& what)
        {
            const std::string aside = db_path + ".corrupt-" + std::to_string(now_unix());
            log_error("service: the database " + db_path + " is damaged (" + what + "): it is kept as " + aside
                + ", and a new database records again the models of the models folder");
            if (!rename_file(db_path, aside)) return false;
            for (const char* part : { "-wal", "-shm" })
                if (file_exists(db_path + part)) rename_file(db_path + part, aside + part);
            return true;
        }

        // The options of the socket the server listens on.
        void set_listen_options(httplib::Server& server)
        {
            server.set_socket_options([](socket_t sock) {
#if defined(_WIN32)
                // No other process may bind the port of the service.
                httplib::set_socket_opt(sock, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1);
#else
                httplib::set_socket_opt(sock, SOL_SOCKET, SO_REUSEADDR, 1);
#endif
            });
        }
    }

    bool port_available(int port)
    {
        httplib::Server probe;
        set_listen_options(probe);
        const bool ok = probe.bind_to_port("127.0.0.1", port);
        probe.stop();
        return ok;
    }

    bool is_openvino_variant(const std::string& variant)
    {
        return variant.compare(0, 8, "openvino") == 0;
    }

    std::vector<engine_choice> engine_options(const std::vector<engine_candidate>& candidates, const std::string& graph)
    {
        // The OpenVINO engine with the richest processor kernels that run here: its devices
        // make the choices of the NPU and of the graphics processor.
        const engine_candidate* openvino = nullptr;
        for (const char* v : { "openvino-avxvnni", "openvino" })
            for (const auto& c : candidates)
                if (!openvino && c.usable && c.variant == v) openvino = &c;
        std::vector<engine_choice> out;
        for (const auto& c : candidates)
        {
            if (!c.usable) continue;
            if (is_openvino_variant(c.variant))
            {
                if (&c != openvino) continue;
                // One choice per kind of device, and one for the NPU and the graphics
                // processor together, where dlib routes each product to the faster of
                // them.
                std::string npu, gpu;
                for (const auto& d : c.description["devices"].elements())
                {
                    /*
                        The processor, "CPU", is listed when the plugin of the processor of OpenVINO loads, for the
                        graph of the models (openvino:cpu), which the setting graph off leaves out; graph on leaves
                        out the NPU, which computes no graph, and with it the choice of both devices.
                    */
                    const std::string type = d["type"].as_string();
                    const bool processor = type == "cpu" && d["id"].as_string() == "CPU";
                    if ((type != "npu" && type != "gpu" && !processor) || (processor && graph == "off")
                        || (type == "npu" && graph == "on"))
                        continue;
                    const std::string key = "openvino:" + type;
                    bool seen = false;
                    for (const auto& e : out) seen = seen || e.key == key;
                    if (seen) continue;
                    engine_choice e;
                    e.candidate = &c;
                    e.device = d["id"].str(type == "npu" ? "NPU" : type == "gpu" ? "GPU" : "CPU");
                    e.key = key;
                    out.push_back(e);
                    if (type == "npu") npu = e.device;
                    if (type == "gpu") gpu = e.device;
                }
                if (!npu.empty() && !gpu.empty())
                {
                    engine_choice e;
                    e.candidate = &c;
                    e.device = npu + "," + gpu;
                    e.key = "openvino:both";
                    out.push_back(e);
                }
                continue;
            }
            engine_choice e;
            e.candidate = &c;
            e.key = c.variant;
            out.push_back(e);
        }
        return out;
    }

    engine_choice choose_engine(const std::vector<engine_candidate>& candidates, const host_settings& s)
    {
        const std::vector<engine_choice> options = engine_options(candidates, s.graph);
        /*
            The speed of a typical request when every measured choice has one, else the speed of the
            answers, which the measures of the versions before 1.0.20 give alone: the choices compare on
            the same measure.
        */
        auto measured = [&](const engine_choice& e, const char* key) {
            return s.engine_benchmarks[e.key][key].as_double(0);
        };
        bool typical = true;
        for (const auto& e : options)
            if (measured(e, "tokens_per_second") > 0 && measured(e, "request_tokens_per_second") <= 0) typical = false;
        auto rate = [&](const engine_choice& e) {
            return measured(e, typical ? "request_tokens_per_second" : "tokens_per_second");
        };
        // The engines of the processor, the graph of OpenVINO on the processor among them.
        auto is_cpu = [](const engine_choice& e) { return e.key.compare(0, 3, "cpu") == 0 || e.key == "openvino:cpu"; };
        auto is_npu = [](const engine_choice& e) { return e.key == "openvino:npu"; };
        auto is_gpu = [](const engine_choice& e) { return e.key == "cuda" || e.key == "openvino:gpu"; };
        auto is_accelerator = [](const engine_choice& e) {
            return e.key == "cuda" || e.key == "openvino:npu" || e.key == "openvino:gpu" || e.key == "openvino:both";
        };
        auto fastest = [&](const std::function<bool(const engine_choice&)>& keep) {
            const engine_choice* best = nullptr;
            for (const auto& e : options)
                if (keep(e) && rate(e) > 0 && (!best || rate(e) > rate(*best))) best = &e;
            return best;
        };
        auto first = [&](const std::vector<std::string>& keys) {
            for (const auto& k : keys)
                for (const auto& e : options)
                    if (e.key == k) return &e;
            return static_cast<const engine_choice*>(nullptr);
        };

        if (s.engine != "auto" && s.engine != "best")
        {
            // A variant named in the settings; for the engines with several devices, the
            // accelerator setting picks the device.  "openvino" names the OpenVINO engine
            // that engine_options() keeps.
            const engine_choice* named = nullptr;
            const bool graph_cpu = s.accelerator == "cpu";
            for (const auto& e : options)
            {
                const bool openvino = s.engine == "openvino" && is_openvino_variant(e.candidate->variant);
                if (e.key != s.engine && e.candidate->variant != s.engine && !openvino) continue;
                // The accelerator cpu names the graph on the processor and none of the devices of OpenVINO.
                if (graph_cpu && is_openvino_variant(e.candidate->variant) && e.key != "openvino:cpu") continue;
                if (!named) named = &e;
                if ((s.accelerator == "npu" && is_npu(e)) || (s.accelerator == "gpu" && is_gpu(e))
                    || (s.accelerator == "both" && e.key == "openvino:both")
                    || (graph_cpu && e.key == "openvino:cpu")) named = &e;
            }
            if (named) return *named;
            if (graph_cpu && is_openvino_variant(s.engine))
                log_warning("engines: the graph of OpenVINO on the processor, the accelerator cpu of the settings, is "
                    + std::string(s.graph == "off" ? "off (setting graph)" : "not usable") + ", automatic selection");
            else
                log_warning("engines: the engine '" + s.engine + "' of the settings is not usable, automatic "
                    "selection");
        }
        // The processor engine: the fastest measured one, else the one of the richest kernels.
        const engine_choice* processor = fastest(is_cpu);
        if (!processor) processor = first({ "cpu-avxvnni", "cpu-avx2", "cpu" });
        const engine_choice* e = nullptr;
        if (s.accelerator == "npu")
        {
            e = fastest(is_npu);
            if (!e) e = first({ "openvino:npu" });
        }
        else if (s.accelerator == "gpu")
        {
            e = fastest(is_gpu);
            if (!e) e = first({ "cuda", "openvino:gpu" });
        }
        else if (s.accelerator == "both")
        {
            e = fastest(is_accelerator);
            if (!e) e = first({ "cuda", "openvino:both", "openvino:gpu", "openvino:npu" });
        }
        else if (s.accelerator == "cpu")
        {
            // The graph of OpenVINO on the processor.
            e = first({ "openvino:cpu" });
        }
        else if (s.accelerator == "none")
        {
            e = processor;
        }
        else
        {
            // The engine "best": the fastest measured one.
            if (s.engine == "best") e = fastest([](const engine_choice&) { return true; });
            /*
                The accelerator of the computer, the processor computing what its device does not:
                the NVIDIA card, else the NPU and the graphics processor of Intel together, else
                the one of them present.  A measure that found it slower than the processor engine
                gives way to the processor engine.
            */
            if (!e) e = first({ "cuda", "openvino:both", "openvino:gpu", "openvino:npu" });
            if (e && processor && rate(*e) > 0 && rate(*processor) > rate(*e)) e = processor;
        }
        if (!e) e = processor;
        if (!e && !options.empty()) e = &options.front();
        return e ? *e : engine_choice();
    }

    service::service() : program_dir_(executable_dir()), data_dir_(albireo::data_dir())
    {
    }

    service::~service()
    {
        stop();
        if (background_.joinable()) background_.join();
        if (restarter_.joinable()) restarter_.join();
    }

    std::string service::speech_dir() const
    {
        return join_path(program_dir_, "speech");
    }

    std::string service::speech_program() const
    {
#if defined(_WIN32)
        return join_path(program_dir_, "albireo-speech.exe");
#else
        return join_path(program_dir_, "albireo-speech");
#endif
    }

    std::string service::engines_dir() const
    {
        const std::string d = join_path(program_dir_, "engines");
        return dir_exists(d) ? d : program_dir_;
    }

    json service::engine_config(const host_settings& s, const std::string& device) const
    {
        json c = json::object();
        c["threads"] = s.threads;
        c["context"] = s.context;
        c["max_sequences"] = s.max_sequences;
        c["kv_mb"] = s.kv_mb;
        c["kv_type"] = s.kv_type;
        c["graph"] = s.graph;
        c["draft_tokens"] = s.draft_tokens;
        c["integer_prompt"] = s.integer_prompt;
        c["v2ram"] = s.v2ram;
        c["v2ram_max_mb"] = s.v2ram_max_mb;
        c["offload_mb"] = s.device_mb;
        c["device"] = device;
        c["cache_dir"] = join_path(data_dir_, "engine-cache");
        return c;
    }

    bool service::run(std::string& error)
    {
        started_at_ = now_unix();
#if defined(_WIN32)
        /*
            The data folder holds the settings, the token, the keys, the logs and the import
            folder, which the service reads and writes with the rights of the system: only
            SYSTEM and the administrators may change it, whoever created it (secure_folder()).
        */
        std::string insecure;
        if (!secure_folder(data_dir_, insecure))
        {
            error = "the data folder cannot be secured: " + insecure;
            return false;
        }
#else
        if (!make_dirs(data_dir_))
        {
            error = "cannot create the data folder " + data_dir_;
            return false;
        }
#endif
        const std::string logs = join_path(data_dir_, "logs");
        make_dirs(logs);
        log_file::instance().open(join_path(logs, "service.log"));
        log_info(std::string(ALBIREO_FULL_NAME) + " " + ALBIREO_VERSION + " starting");
        log_info("programs in " + program_dir_ + ", data in " + data_dir_);

        const std::string settings_path = join_path(data_dir_, "settings.json");
        const bool first_run = !file_exists(settings_path);
        settings_.reset(new settings_store(settings_path));
        {
            // Under the lock of stop(), which a thread of the system may call at any time.
            std::lock_guard<std::mutex> lock(server_m_);
            /*
                The token of a sign-in to GitHub Copilot goes to the profile of the provider
                "copilot", the one of the relay or the one saved beside it.
            */
            auto keep_token = [this](const std::string& token, const std::string& account, const std::string& base,
                const std::string& client) {
                settings_->update([&](host_settings& s) {
                    relay_profile& p = s.relay.provider == "copilot" ? static_cast<relay_profile&>(s.relay)
                        : s.relay.saved["copilot"];
                    p.auth = "key";
                    p.secret = token;
                    p.user = account;
                    p.url = base;
                    if (!client.empty() && client != ALBIREO_GITHUB_CLIENT_ID) p.client_id = client;
                });
                return true;
            };
            /*
                The model that the account of a token names by default, once its list came, goes to
                the profiles of "copilot" that hold that token without a model, or with "auto",
                which the versions before 1.1.2 wrote and GitHub does not list.  The settings are
                written only when a profile takes it.
            */
            auto settle_model = [this](const std::string& token, const std::string& model) {
                auto lacks = [&token](const relay_profile& p) {
                    return p.secret == token && (p.model.empty() || p.model == "auto");
                };
                auto settle = [&](host_settings& s) {
                    bool changed = false;
                    if (s.relay.provider == "copilot" && lacks(s.relay))
                    {
                        s.relay.model = model;
                        changed = true;
                    }
                    const auto saved = s.relay.saved.find("copilot");
                    if (saved != s.relay.saved.end() && lacks(saved->second))
                    {
                        saved->second.model = model;
                        changed = true;
                    }
                    return changed;
                };
                host_settings now = settings_->get();
                const bool lacking = settle(now);
                wipe_secret(now.relay.secret);
                for (auto& kv : now.relay.saved) wipe_secret(kv.second.secret);
                if (!lacking) return;
                settings_->update([&](host_settings& s) { settle(s); });
                log_info("relay: GitHub Copilot answers with the default model of its account (" + model + ")");
            };
            relay_.reset(new relay_service([this]() { return settings_->get(); },
                [this](const std::string& data_url, const std::atomic<bool>& cancelled, std::string& description,
                    std::string& error) { return describe_image(data_url, cancelled, description, error); },
                keep_token, settle_model));
        }
        const host_settings st = settings_->get();
        if (first_run) settings_->set(st);
        port_ = st.port;
        apply_network_settings(st);
        // Where the downloads come from (distribution.h).
        log_info(std::string("distribution: the versions and the catalog from ") + ALBIREO_DISTRIBUTION_URL
            + ", the files of the models from the official addresses of the catalog");
        log_info("web search: " + web_search_provider(st));

        const std::string db_path = join_path(data_dir_, "albireo.db");
        try
        {
            db_.reset(new store(db_path));
        }
        catch (const std::exception& e)
        {
            /*
                A file that is no database, or a damaged one, never opens again by itself: it is
                kept aside under a name of its own, and a new database starts, in which the
                models of the models folder are recorded again (background_loop()).  The other
                failures, a file read-only, held by another program or on a full disk, may pass:
                the start fails, and the next attempt tries again.
            */
            const std::string what = e.what();
            if (!damaged_database(what))
            {
                error = "the database cannot be opened: " + what;
                return false;
            }
            if (!set_aside_database(db_path, what))
            {
                error = "the database " + db_path + " is damaged and cannot be set aside";
                return false;
            }
            try
            {
                db_.reset(new store(db_path));
                database_restarted_ = true;
            }
            catch (const std::exception& again)
            {
                error = std::string("the database cannot be opened: ") + again.what();
                return false;
            }
        }

        // The token of the administration interface, read by the tray.
        const std::string token_path = join_path(data_dir_, "admin.token");
        std::string token;
        if (!read_file(token_path, token, 4096) || trim(token).size() < 32)
        {
            token = random_hex(48);
            if (!write_file_restricted(token_path, token, true))
            {
                error = "cannot write " + token_path;
                return false;
            }
        }
        admin_token_ = trim(token);

        const std::string cert_dir = join_path(data_dir_, "certificates");
        bool renewed = false;
        if (!prepare_certificates(cert_dir, st.trust_authority, renewed, error)) return false;

        // An update downloaded earlier is applied before anything else starts.
        {
            std::unique_ptr<updater> u(new updater(join_path(data_dir_, "updates")));
            std::lock_guard<std::mutex> lock(server_m_);
            if (stopping_) u->cancel();
            updater_ = std::move(u);
        }
        if (!updater_->staged_installer().empty() && !stopping_)
        {
            user_error e;
            if (updater_->launch_staged(e))
            {
                update_started_ = true;
                log_info("updates: the installer of version " + updater_->status()["latest"].as_string()
                    + " is started, the service stops for the update");
                return true;
            }
            if (!e.text.empty()) log_warning("updates: " + e.text);
        }

        /*
            The models and the models that come with Albireo read and write the database: a
            database found damaged only now is set aside as at its opening, and the step runs
            again once on a new database.  Any other failure fails the start, tried again.
        */
        for (int attempt = 0;; ++attempt)
        {
            try
            {
                std::unique_ptr<model_manager> m(new model_manager(*db_, st.effective_models_dir()));
                m->on_installed([this](const installed_model& im) { on_installed(im); });
                m->on_replace([this](const std::string& id, const std::function<bool()>& place) {
                    return replace_model_files(id, place);
                });
                {
                    std::lock_guard<std::mutex> lock(server_m_);
                    if (stopping_) m->stop();
                    models_ = std::move(m);
                }
                register_builtin_models();
                break;
            }
            catch (const std::exception& e)
            {
                const std::string what = e.what();
                {
                    std::lock_guard<std::mutex> lock(server_m_);
                    models_.reset();
                }
                if (attempt > 0 || !damaged_database(what))
                {
                    error = "the database cannot be read: " + what;
                    return false;
                }
                db_.reset();
                if (!set_aside_database(db_path, what))
                {
                    error = "the database " + db_path + " is damaged and cannot be set aside";
                    return false;
                }
                try
                {
                    db_.reset(new store(db_path));
                    database_restarted_ = true;
                }
                catch (const std::exception& again)
                {
                    error = std::string("the database cannot be opened: ") + again.what();
                    return false;
                }
            }
        }

        // The engines start in the background (start_engines()), once the server answers.
        // The key of the server reaches the TLS server from memory, decrypted here only.
        std::string cert_pem, key_pem;
        if (!read_file(certificate_paths(cert_dir).server_cert, cert_pem) || !read_server_key(cert_dir, key_pem))
        {
            wipe_secret(key_pem);
            error = "the certificate or the key of the local server cannot be read in " + cert_dir;
            return false;
        }
        {
            std::lock_guard<std::mutex> lock(server_m_);
            if (stopping_)
            {
                wipe_secret(key_pem);
                return true;
            }
            httplib::SSLServer::PemMemory pem = {};
            pem.cert_pem = cert_pem.c_str();
            pem.cert_pem_len = cert_pem.size();
            pem.key_pem = key_pem.c_str();
            pem.key_pem_len = key_pem.size();
            server_.reset(new httplib::SSLServer(pem));
        }
        wipe_secret(key_pem);
        if (!server_->is_valid())
        {
            error = "the TLS configuration of the server failed";
            return false;
        }
        /*
            The limits of the bodies are those of each route (server.cpp).  A wait for a client
            lasts 30 seconds at most, during its TLS handshake, its request or the writing of an
            answer: a client that stalls frees its thread and the place of its request in the
            engine.  Eight threads serve the connections, up to 64 while they are busy, since a
            streamed answer holds its thread; 128 connections at most wait for one, and the next
            ones are closed at once, so that a flood of connections holds a bounded number of
            sockets.  A connection kept between two requests holds its thread too: it is closed
            after 5 seconds without a request, so that the idle connections of the browsers of
            several users leave the threads to the requests.
        */
        server_->set_payload_max_length(0);
        server_->set_keep_alive_timeout(5);
        server_->set_read_timeout(30);
        server_->set_write_timeout(30);
        server_->new_task_queue = []() { return new httplib::ThreadPool(8, 64, 128); };
        set_listen_options(*server_);
        if (!server_->bind_to_port("127.0.0.1", port_))
        {
            /*
                The port of the settings is taken by another program, or reserved by the
                system since it was chosen: the server opens the last port it served on, which
                the settings take again so that the tray finds the service there.
            */
            int last = 0;
            try
            {
                last = std::atoi(db_->value("server_port").c_str());
            }
            catch (const std::exception& e)
            {
                log_warning(std::string("server: the last port served on cannot be read: ") + e.what());
            }
            // A bind that failed leaves the server refusing the next one until stop().
            if (last != port_ && last >= 1024 && last <= 65535) server_->stop();
            if (last == port_ || last < 1024 || last > 65535 || !server_->bind_to_port("127.0.0.1", last))
            {
                error = "the port " + std::to_string(port_) + " is in use or cannot be opened";
                return false;
            }
            log_warning("server: the port " + std::to_string(port_) + " is in use or cannot be opened, the service "
                "answers on " + std::to_string(last) + ", its last port");
            port_ = last;
            settings_->update([last](host_settings& s) { s.port = last; });
        }
        try
        {
            db_->set_value("server_port", std::to_string(port_));
            // Every port served, whose origins the uninstaller deletes from the storage of the browsers.
            const std::string served = db_->value("served_ports");
            const std::string with_port = browser_storage::add_port(served, port_);
            if (with_port != served) db_->set_value("served_ports", with_port);
        }
        catch (const std::exception& e)
        {
            log_warning(std::string("server: the port served on cannot be recorded: ") + e.what());
        }
        // The routes compare the Host header with the port opened.
        install_routes(*server_, *this);
        {
            // A stop that came before the bind found no socket to close: the bound one is
            // closed here, and listen_after_bind() returns at once.
            std::lock_guard<std::mutex> lock(server_m_);
            if (stopping_) server_->stop();
        }
        log_info("server: https://localhost:" + std::to_string(port_) + "/");

        background_ = std::thread([this]() {
            try
            {
                background_loop();
            }
            catch (const std::exception& e)
            {
                log_error("service: the background tasks stopped: " + std::string(e.what()));
            }
            catch (...)
            {
                log_error("service: the background tasks stopped");
            }
            // A start cut short by an error ends the starting state all the same.
            engines_ready_ = true;
            models_ready_ = true;
        });
        server_->listen_after_bind();
        const bool stopped = stopping_;

        // Shutdown: the requests to the network end first, so that nothing waits for
        // them, then the background tasks, the downloads (their progress is kept), the
        // engine.
        stop();
        if (background_.joinable()) background_.join();
        std::unique_ptr<model_manager> models;
        std::unique_ptr<updater> updates;
        {
            std::lock_guard<std::mutex> lock(server_m_);
            server_.reset();
            models = std::move(models_);
            updates = std::move(updater_);
        }
        models.reset();
        engine_.stop();
        {
            // The unloadings end with the engine.
            std::vector<std::thread> retirers;
            {
                std::lock_guard<std::mutex> lock(retire_m_);
                retirers.swap(retirers_);
            }
            retire_cv_.notify_all();
            for (auto& t : retirers)
                if (t.joinable()) t.join();
        }
        updates.reset();
        log_info("service stopped");
        if (!stopped)
        {
            error = "the server stopped unexpectedly";
            return false;
        }
        return true;
    }

    void service::stop()
    {
        {
            // Under the lock of the waits, so that a wait about to start sees the flag.
            std::lock_guard<std::mutex> lock(m_);
            stopping_ = true;
        }
        cv_.notify_all();
        {
            std::lock_guard<std::mutex> lock(retire_m_);
        }
        retire_cv_.notify_all();
        std::lock_guard<std::mutex> lock(server_m_);
        // The downloads, the imports and the checks end at once; their progress is kept.
        http_cancel_all(stopping_reason);
        // The answers of the relay end, so that the requests of the server that wait for them end too.
        if (relay_) relay_->stop();
        if (models_) models_->stop();
        if (updater_) updater_->cancel();
        if (server_) server_->stop();
    }

    void service::apply_network_settings(const host_settings& s)
    {
        set_http_proxy(s.proxy);
        {
            std::lock_guard<std::mutex> lock(server_m_);
            if (stopping_) return;
            /*
                The downloads are cancelled when the offline mode starts; another save of the
                settings leaves the requests of the offline mode, the relay and Pseudalis, going.
            */
            if (s.offline && !http_cancelled()) http_cancel_all(offline_reason);
            else if (!s.offline) http_restore();
        }
        // The background tasks start or end their network work at once.
        cv_.notify_all();
    }

    void service::request_restart()
    {
        if (restart_.exchange(true)) return;
        log_info("service: restart requested");
        // From a handler of the server: the response is written before the server stops.
        restarter_ = std::thread([this]() {
            std::unique_lock<std::mutex> lock(m_);
            cv_.wait_for(lock, std::chrono::milliseconds(300), [this]() { return stopping_.load(); });
            lock.unlock();
            stop();
        });
    }

    void service::start_engines()
    {
        // The status reports the start until the end of this function, whatever happens.
        struct ready_at_exit
        {
            std::atomic<bool>& flag;
            ~ready_at_exit() { flag = true; }
        } ready{ engines_ready_ };
        // The engine of this machine; a processor engine when the chosen one fails.
        const host_settings st = settings_->get();
        // The descriptions end at once when the service stops.
        candidates_ = engine_.discover(engines_dir(), executable_path(), &stopping_);
        choice_ = choose_engine(candidates_, st);
        if (stopping_) return;
        if (choice_.candidate)
        {
            std::string e;
            if (!engine_.start(*choice_.candidate, engine_config(st, choice_.device), e))
            {
                engine_error_ = choice_.key + ": " + e;
                log_error("engines: " + engine_error_);
                for (const auto& o : engine_options(candidates_, st.graph))
                {
                    if (o.key.compare(0, 3, "cpu") != 0) continue;
                    if (engine_.start(*o.candidate, engine_config(st, o.device), e))
                    {
                        choice_ = o;
                        break;
                    }
                    log_error("engines: " + o.key + ": " + e);
                }
            }
        }
        else
        {
            engine_error_ = "no usable engine in " + engines_dir();
            log_error("engines: " + engine_error_);
        }
    }

    std::string service::starting_phase() const
    {
        if (!engines_ready_) return "engines";
        if (!models_ready_) return "models";
        return std::string();
    }

    bool service::model_loading(const std::string& requested)
    {
        const host_settings st = settings_->get();
        std::string id = requested;
        std::string role = requested;
        if (role.compare(0, 8, "albireo-") == 0) role = role.substr(8);
        if (requested.empty() || requested == "auto" || requested == "albireo") role = "general";
        if (role == "background")
        {
            const std::string background = background_model();
            if (!background.empty()) id = background;
            else role = "general";
        }
        if (is_role(role))
        {
            const std::map<std::string, std::string> models = effective_models(st);
            const auto it = models.find(role);
            if (it == models.end()) return false;
            id = it->second;
        }
        std::lock_guard<std::mutex> lock(m_);
        const auto state = load_state_.find(id);
        return state != load_state_.end() && state->second == "loading";
    }

    void service::background_loop()
    {
        /*
            The network tasks run on threads of their own and start first; the local work
            follows at once and never waits for them: the engines, while the server already
            answers, the models of the roles, the files of the import folder, the default
            model among those installed.
        */
        bool online = false;
        int64_t next_catalog = 0;
        int64_t next_update = 0;
        // The wait given after the last check that could not download from the website, 0 otherwise.
        int64_t update_retry = 0;
        // The start of the last of those checks already counted.
        long long failed_check = 0;
        auto network = [&](const host_settings& st) {
            if (st.offline)
            {
                online = false;
                return;
            }
            const int64_t now = now_unix();
            if (!online)
            {
                // At the start, and back online: the interrupted downloads resume, the
                // catalog and the updates are checked at once.
                online = true;
                models_->resume_pending();
                next_catalog = now;
                next_update = now;
            }
            if (now >= next_catalog)
            {
                next_catalog = now + catalog_period;
                models_->refresh_catalog_async();
            }
            if (st.check_updates && now >= next_update)
            {
                next_update = now + update_period;
                updater_->check_async();
            }
            else if (st.check_updates)
            {
                /*
                    A check that could not reach the website comes again sooner than the usual
                    period (update_retry_after()), and a check that ends otherwise brings the
                    waits back to their start.
                */
                const json u = updater_->status();
                const std::string state = u["state"].as_string();
                const long long at = u["checked_at"].as_int(0);
                if (state == "error" && u["code"].as_string() == "update_download")
                {
                    if (at != failed_check)
                    {
                        failed_check = at;
                        update_retry = update_retry_after(update_retry, update_period);
                        next_update = std::min<int64_t>(next_update, at + update_retry);
                    }
                }
                else if (state != "checking") update_retry = 0;
            }
        };
        // A task that fails, on a database that cannot be written for instance, is logged and
        // comes again at its next turn, and the other tasks go on.
        auto attempt = [](const char* task, const std::function<void()>& work) {
            try
            {
                work();
            }
            catch (const std::exception& e)
            {
                log_error(std::string("service: ") + task + ": " + e.what());
            }
            catch (...)
            {
                log_error(std::string("service: ") + task + " failed");
            }
        };
        attempt("network", [&]() { network(settings_->get()); });
        attempt("engines", [&]() { start_engines(); });
        // A database started anew records the models of the models folder again, before they load.
        if (database_restarted_)
            attempt("models folder", [&]() {
                const json r = models_->import_path(models_->models_dir(), models_->models_dir(), true);
                log_info("models: " + std::to_string(r["imported"].size()) + " models of " + models_->models_dir()
                    + " recorded again");
                for (const auto& e : r["errors"].elements()) log_warning("models: " + e.as_string());
            });
        attempt("models", [&]() { load_active_models(); });
        models_ready_ = true;
        if (stopping_) return;
        attempt("import folder", [&]() { scan_inbox(); });
        unsigned catalog_seen = models_->catalog_generation();
        attempt("default models", [&]() { ensure_default_model(); });

        int64_t next_certificate = now_unix() + certificate_period;
        int64_t next_inbox = now_unix() + inbox_period;
        std::unique_lock<std::mutex> lock(m_);
        while (!stopping_)
        {
            cv_.wait_for(lock, std::chrono::seconds(5));
            if (stopping_) break;
            lock.unlock();
            const bool was_online = online;
            attempt("network", [&]() { network(settings_->get()); });
            // A new catalog, downloaded or imported, may name the default model, which
            // can be downloaded once back online.
            if (models_->catalog_generation() != catalog_seen || (online && !was_online))
            {
                catalog_seen = models_->catalog_generation();
                attempt("default models", [&]() { ensure_default_model(); });
            }
            const int64_t now = now_unix();
            if (now >= next_inbox)
            {
                next_inbox = now + inbox_period;
                attempt("import folder", [&]() { scan_inbox(); });
            }
            if (now >= next_certificate)
            {
                next_certificate = now + certificate_period;
                attempt("certificates", [&]() {
                    const std::string cert_dir = join_path(data_dir_, "certificates");
                    bool renewed = false;
                    std::string error;
                    if (prepare_certificates(cert_dir, settings_->get().trust_authority, renewed, error) && renewed)
                    {
                        log_info("certificates: the certificates were renewed, restart");
                        request_restart();
                    }
                });
            }
            lock.lock();
        }
    }

    void service::scan_inbox()
    {
        /*
            What is left in the import folder of the data folder, by the installer from its
            medium or by an administrator, with the layout of an offline bundle: a signed
            catalog, models (also in a "models" subfolder), a signed update with its
            installer.  What is installed leaves the folder; a file that cannot be installed
            is renamed with the suffix ".rejected", so that it is read only once.
        */
        const std::string inbox = join_path(data_dir_, "import");
        if (!dir_exists(inbox)) return;
        std::lock_guard<std::mutex> serial(import_m_);
        std::string insecure;
        if (!secure_inbox(insecure))
        {
            log_error("models: import folder: " + insecure + "; nothing is imported from it");
            return;
        }
        // The models subfolder is read when it is reached through no link; a link is never opened.
        const std::string sub = join_path(inbox, "models");
        std::vector<std::string> dirs = { inbox };
        if (link_free_folder(sub, inbox)) dirs.push_back(sub);
        // A copy in progress: the folder waits for the next pass.
        for (const std::string& dir : dirs)
            for (const auto& n : list_dir(dir))
            {
                const std::string p = join_path(dir, n);
                if (!is_link(p) && file_being_written(p)) return;
            }
        // What cannot be installed is renamed aside, a link as itself.
        auto set_aside = [](const std::string& f) {
            if (file_exists(f) || is_link(f)) rename_file(f, f + ".rejected");
        };

        const std::string catalog = join_path(inbox, "catalog.json");
        if ((file_exists(catalog) || is_link(catalog)) && (file_exists(catalog + ".sig") || is_link(catalog + ".sig")))
        {
            const json r = models_->import_catalog(inbox, inbox);
            if (r.contains("error"))
            {
                log_warning("models: import folder: " + r["error"].as_string());
                set_aside(catalog);
                set_aside(catalog + ".sig");
            }
            else
            {
                remove_file(catalog);
                remove_file(catalog + ".sig");
            }
        }

        /*
            The models of the folder and of its models subfolder in one import, so that each
            projector goes with its decoder.  A file installed, installed already (a model that
            comes with Albireo say) or kept as a pending projector left the folder; one that
            could not be installed is set aside with its sidecar description.
        */
        bool models = false;
        for (const std::string& dir : dirs)
            for (const auto& n : list_dir(dir)) models = models || ends_with(n, ".gguf");
        if (models && !stopping_)
        {
            const json r = models_->import_path(inbox, inbox, true);
            for (const auto& e : r["errors"].elements()) log_warning("models: import folder: " + e.as_string());
            for (const auto& f : r["files"].elements())
            {
                const std::string file = f["file"].as_string();
                const std::string result = f["result"].as_string();
                // A file the import did not reach, the service stopping, stays for the next start.
                if (!ends_with(file, ".gguf") || result.empty()) continue;
                const std::string side = file.substr(0, file.size() - 5) + ".json";
                if (result != "error") remove_file(side);
                else if (!stopping_)
                {
                    set_aside(file);
                    set_aside(side);
                }
            }
        }
        if (stopping_) return;

        const std::string feed = join_path(inbox, "feed.json");
        if ((file_exists(feed) || is_link(feed)) && (file_exists(feed + ".sig") || is_link(feed + ".sig"))
            && !stopping_)
        {
            const json r = updater_->import_offline(inbox, inbox);
            const std::string installer = r["installer"].as_string();
            const std::string source = installer.empty() ? std::string() : join_path(inbox, installer);
            // The installer the feed names may still be on its way, and a stop leaves the files to the next start.
            if (r.contains("error") && !source.empty() && !file_exists(source) && !is_link(source)) return;
            if (r["code"].as_string() == "stopping") return;
            if (r.contains("error"))
            {
                log_warning("updates: import folder: " + r["error"].as_string());
                set_aside(feed);
                set_aside(feed + ".sig");
                if (!source.empty()) set_aside(source);
            }
            else
            {
                remove_file(feed);
                remove_file(feed + ".sig");
                if (!source.empty()) remove_file(source);
            }
        }
    }

    bool service::secure_inbox(std::string& error)
    {
        const std::string inbox = join_path(data_dir_, "import");
        if (folder_admin_only(inbox)) return true;
        /*
            Another account may write in the import folder, which the service reads with the
            rights of the system: the folder receives the permissions of the data folder,
            and what other accounts placed in it is set aside (secure_folder()).
        */
        log_warning("models: the import folder " + inbox + " lets other accounts than the administrators write in "
            "it: it is secured, and what they placed is set aside");
        return secure_folder(inbox, error, true);
    }

    json service::import_folder(const std::string& path, user_error& refusal)
    {
        std::lock_guard<std::mutex> serial(import_m_);
        auto refuse = [&](const std::string& code, const std::string& english) {
            refusal.set(english, code).arg("path", path);
            log_warning("import: " + english);
            return json::object();
        };
        // The refusals that the text of the path decides, before anything is read.
        const std::string problem = path_problem(path);
        if (problem == "import_path_relative")
            return refuse(problem, "the path " + path + " is relative: an import names a folder by its full path");
        if (problem == "import_path_network")
            return refuse(problem, "the path " + path + " is on a network share: an import reads local drives only");
        if (problem == "import_path_device")
            return refuse(problem, "the path " + path + " names a device or a namespace of the system");
        if (!problem.empty())
            return refuse(problem, "the path " + path + " is not valid for an import: it holds a stream, a wildcard, "
                "a control character or a name . or ..");

        json result = json::object();
        const std::string inbox = join_path(data_dir_, "import");
        std::string within;
        if (path_under(path, inbox, within))
        {
            // The import folder, which only SYSTEM and the administrators fill.
            std::string insecure;
            if (dir_exists(inbox) && !secure_inbox(insecure))
                return refuse("import_folder_insecure", "the import folder lets other accounts than the administrators "
                    "write in it and cannot be secured: " + insecure);
            const bool whole = within == inbox;
            const bool folder = whole ? dir_exists(inbox) : link_free_folder(within, inbox);
            if (!folder)
            {
                link_free_file probe;
                std::string why;
                if (whole || !probe.open(within, inbox, why))
                {
                    if (why == "link")
                        return refuse("import_path_link", "the path " + path + " is reached through a link, which "
                            "imports never follow");
                    return refuse("import_not_found", "the path " + path + " is not found in the import folder");
                }
            }
            if (folder && file_exists(join_path(within, "catalog.json")))
                result["catalog"] = models_->import_catalog(within, inbox);
            const json r = models_->import_path(within, inbox, false);
            result["imported"] = r["imported"];
            result["already"] = r["already"];
            result["pending"] = r["pending"];
            result["errors"] = r["errors"];
            if (folder && file_exists(join_path(within, "feed.json")))
                result["update"] = updater_->import_offline(within, inbox);
            log_info("import: " + path + ", " + std::to_string(r["imported"].size()) + " models");
            return result;
        }

        // Elsewhere, a signed offline bundle only; a model file of a user comes through the upload route.
        if (path.size() > 5 && same_name(path.substr(path.size() - 5), ".gguf"))
            return refuse("import_use_upload", "a model file outside the import folder is sent to the service by its "
                "user: Import..., then Model files (*.gguf), in the Models window, or the route "
                "/albireo/v1/models/upload");
        /*
            The signed files decide, read through no link from the root of the drive; the
            answer is the same whether the folder is missing, unreadable, unsigned or reached
            through a link, so that it reveals nothing of a folder of another account.
        */
        std::string catalog_body, catalog_sig, feed_body, feed_sig;
        const bool catalog = read_file_link_free(join_path(path, "catalog.json"), std::string(), catalog_body,
                16u << 20)
            && read_file_link_free(join_path(path, "catalog.json.sig"), std::string(), catalog_sig, 4096);
        const bool feed = read_file_link_free(join_path(path, "feed.json"), std::string(), feed_body, 1u << 20)
            && read_file_link_free(join_path(path, "feed.json.sig"), std::string(), feed_sig, 4096);
        const bool signed_catalog = catalog && verify_signature(catalog_body, catalog_sig, feed_public_key_pem);
        const bool signed_feed = feed && verify_signature(feed_body, feed_sig, feed_public_key_pem);
        if (!signed_catalog && !signed_feed)
            return refuse("import_not_bundle", "the path " + path + " is no signed offline bundle of a local drive "
                "reached through no link: a folder with catalog.json and catalog.json.sig, or feed.json and "
                "feed.json.sig, signed by Albireo");
        result["imported"] = json::array();
        result["already"] = json::array();
        result["pending"] = json::array();
        result["errors"] = json::array();
        if (catalog)
        {
            result["catalog"] = models_->import_catalog(path, std::string());
            // The models the signed catalog lists, with their projectors, whatever catalog stays in use.
            if (signed_catalog)
            {
                const json r = models_->import_bundle(path, json::parse_or_null(catalog_body));
                result["imported"] = r["imported"];
                result["already"] = r["already"];
                result["pending"] = r["pending"];
                result["errors"] = r["errors"];
            }
        }
        if (feed) result["update"] = updater_->import_offline(path, std::string());
        log_info("import: offline bundle " + path + ", " + std::to_string(result["imported"].size()) + " models");
        return result;
    }

    bool service::is_embedding(const installed_model& m)
    {
        return m.descriptor["embedding"].as_bool(false) || has_role(m.descriptor, embedding_role);
    }

    void service::register_builtin_models()
    {
        std::vector<installed_model> removed;
        const std::vector<installed_model> added =
            models_->register_builtin(join_path(program_dir_, builtin_models_folder), removed);
        /*
            A model that no longer comes with Albireo leaves its functions to the new model of
            its kind, a language model to a language model and an embedding model to an
            embedding model: an update that changes the model that comes with Albireo keeps the
            functions where the user had them.
        */
        std::map<std::string, std::string> successor;
        std::set<std::string> successors;
        for (const auto& r : removed)
            for (const auto& a : added)
                if (is_embedding(a) == is_embedding(r) && !successors.count(a.id))
                {
                    successor[r.id] = a.id;
                    successors.insert(a.id);
                    log_info("models: " + a.id + " takes the place of " + r.id);
                    break;
                }
        /*
            A language model of the catalog made of the file a new model that comes with Albireo was made from
            (source_sha256 of its manifest), the default model of the catalog that stood for it after the installer
            of the updates for instance, leaves it its functions, so that the same weights do not load twice; its
            files stay until the Models window deletes them.
        */
        std::map<std::string, std::string> carrier;
        const std::vector<installed_model> installed = db_->models();
        for (const auto& a : added)
        {
            const std::string source = a.descriptor["source_sha256"].as_string();
            if (source.empty() || is_embedding(a)) continue;
            for (const auto& c : installed)
                if (c.source != "builtin" && !is_embedding(c) && c.sha256 == source && !carrier.count(c.id))
                {
                    carrier[c.id] = a.id;
                    log_info("models: " + a.id + " takes the functions of " + c.id + ", made of the same file");
                }
        }
        if (!removed.empty() || !carrier.empty())
        {
            settings_->update([&](host_settings& s) {
                for (auto it = s.active.begin(); it != s.active.end();)
                {
                    const auto next = successor.find(it->second);
                    const auto same = carrier.find(it->second);
                    const bool left = std::find_if(removed.begin(), removed.end(),
                        [&](const installed_model& r) { return r.id == it->second; }) != removed.end();
                    if (next != successor.end())
                    {
                        it->second = next->second;
                        ++it;
                    }
                    else if (same != carrier.end())
                    {
                        it->second = same->second;
                        ++it;
                    }
                    else if (left)
                    {
                        it = s.active.erase(it);
                    }
                    else
                    {
                        ++it;
                    }
                }
            });
        }
        // The engine is not started yet: the functions are given now, the models load with
        // the others.
        for (const auto& m : added)
            if (!successors.count(m.id)) on_installed(m);
        // The model that comes with Albireo, or the catalog default model standing for it, works in the background.
        update_background_model();
    }

    std::string service::background_model() const
    {
        std::lock_guard<std::mutex> lock(background_m_);
        return background_model_;
    }

    std::string service::choose_background_model()
    {
        // A model being deleted once its requests are served is left out.
        std::set<std::string> leaving;
        {
            std::lock_guard<std::mutex> lock(retire_m_);
            leaving = removing_;
        }
        auto usable = [&leaving](const installed_model& m) {
            return !is_embedding(m) && file_exists(m.file) && leaving.count(m.id) == 0;
        };
        const std::vector<installed_model> installed = db_->models();
        for (const auto& m : installed)
            if (m.source == "builtin" && usable(m)) return m.id;
        // A download worker may get here after the stop of the service, which takes the manager away (run()).
        json catalog;
        {
            std::lock_guard<std::mutex> server(server_m_);
            if (!models_) return std::string();
            catalog = models_->catalog();
        }
        std::string wanted;
        for (const auto& e : catalog["models"].elements())
            if (e["default"].as_bool(false) && !has_role(e, embedding_role))
            {
                wanted = e["id"].as_string();
                break;
            }
        // The default entry of the catalog, else the default model of an earlier catalog chosen last.
        const std::string recorded = db_->value(background_record);
        std::string earlier;
        for (const auto& m : installed)
        {
            if (!usable(m)) continue;
            if (m.id == wanted) return m.id;
            if (m.id == recorded) earlier = m.id;
        }
        return earlier;
    }

    void service::update_background_model()
    {
        std::string chosen, previous;
        {
            // Serialized with the activations and the deletions, which read the model of the background.
            std::lock_guard<std::mutex> serial(models_m_);
            if (stopping_) return;
            chosen = choose_background_model();
            // A stop during the choice leaves the model as it is: the manager it read may be gone.
            if (stopping_) return;
            // The record names the default model of the catalog chosen, none when a model comes with Albireo.
            installed_model m;
            const bool builtin = !chosen.empty() && db_->find_model(chosen, m) && m.source == "builtin";
            const std::string record = builtin ? std::string() : chosen;
            try
            {
                if (!chosen.empty() && db_->value(background_record) != record)
                    db_->set_value(background_record, record);
            }
            catch (const std::exception& e)
            {
                log_warning("models: the model of the work in the background cannot be recorded: "
                    + std::string(e.what()));
            }
            std::lock_guard<std::mutex> lock(background_m_);
            if (chosen == background_model_) return;
            previous = background_model_;
            background_model_ = chosen;
        }
        if (chosen.empty())
            log_info("models: no model comes with Albireo, the general model serves the work in the background");
        else
            log_info("models: " + chosen + " serves the work in the background");
        auto leave_unless_used = [this](const std::string& id) {
            if (id.empty() || id == background_model()) return;
            bool used = false;
            for (const auto& kv : settings_->get().active) used = used || kv.second == id;
            if (!used) retire(id);
        };
        // The new model loads whatever its functions; the previous one leaves unless a function uses it.
        if (!chosen.empty()) reload_model(chosen);
        leave_unless_used(previous);
        // A choice made by another thread while the new model loaded leaves it in the same way.
        leave_unless_used(chosen);
    }

    void service::note_default_failure(const json& entry, const user_error& error, const std::string& what)
    {
        log_warning("models: " + what + " cannot be downloaded: " + error.text);
        models_->note_failure(entry["id"].as_string(), error);
    }

    void service::ensure_default_model()
    {
        const host_settings st = settings_->get();
        const std::vector<installed_model> installed = db_->models();
        const json catalog = models_->catalog();
        /*
            The download of a default model of the catalog: one in progress goes on, one cancelled in the Models
            window waits for the next start of the service, and one that failed starts again at the next check, at
            the next refresh of the catalog.  A model whose official address withdrew its file waits for a catalog
            that names another address, seven days at most: the Models window tells why and still starts its
            download.
        */
        const json jobs = models_->downloads();
        auto fetch = [&](const json& e, const std::string& what) {
            const std::string id = e["id"].as_string();
            std::string state;
            for (const auto& d : jobs.elements())
                if (d["id"].as_string() == id) state = d["state"].as_string();
            if (state == "queued" || state == "downloading" || state == "verifying" || state == "cancelled") return;
            user_error gone;
            if (models_->withdrawn(e, &gone))
            {
                // The Models window keeps the reason, which no download in progress tells any more.
                log_info("models: " + what + " " + id + " is no longer published at its official address and waits "
                    "for a catalog that names another one");
                models_->note_failure(id, gone);
                return;
            }
            user_error error;
            if (models_->start_download(id, error))
                log_info("models: download of " + what + " " + id);
            else
                note_default_failure(e, error, what);
        };

        // The document search always has its embedding model: an installed one, else the
        // default one of the catalog, downloaded whatever the options of the installation
        // (the computers without network receive it in their offline bundle).
        if (!st.active.count(embedding_role))
        {
            const installed_model* pick = nullptr;
            for (const auto& m : installed)
                if (is_embedding(m) && (!pick || m.descriptor["default"].as_bool(false))) pick = &m;
            user_error error;
            if (pick)
            {
                if (!activate(pick->id, embedding_role, error)) log_warning("models: " + pick->id + ": " + error.text);
            }
            else if (!st.offline)
            {
                for (const auto& e : catalog["models"].elements())
                {
                    if (!has_role(e, embedding_role) || !e["default"].as_bool(false)) continue;
                    fetch(e, "the embedding model");
                    break;
                }
            }
        }

        /*
            The language model that comes with Albireo: the complete installer carries it, and after the
            installer of the updates the default language model of the catalog stands for it, downloaded
            whatever the options of the installation and the other models installed (the computers without
            network receive it in their offline bundle).  The work in the background, the descriptions of the
            images of the projects included, then keeps the model chosen for it whatever the models of the
            functions, a general model that reads no image for instance.
        */
        update_background_model();
        if (background_model().empty() && !st.offline)
            for (const auto& e : catalog["models"].elements())
            {
                if (!e["default"].as_bool(false) || has_role(e, embedding_role)) continue;
                fetch(e, "the default model");
                break;
            }

        if (st.active.count("general")) return;
        const installed_model* pick = nullptr;
        for (const auto& m : installed)
        {
            // The model of the catalog meant for general use, else the first language model.
            if (is_embedding(m)) continue;
            if (!pick || has_role(m.descriptor, "general") || m.descriptor["default"].as_bool(false)) pick = &m;
        }
        if (pick)
        {
            user_error error;
            if (!activate(pick->id, "general", error)) log_warning("models: " + pick->id + ": " + error.text);
        }
    }

    void service::on_installed(const installed_model& m)
    {
        if (stopping_) return;
        // A model of the engine whose files changed, a projector given to it say, loads again with them.
        const std::vector<std::string> loaded = engine_.loaded_models();
        if (std::find(loaded.begin(), loaded.end(), m.id) != loaded.end())
        {
            log_info("models: " + m.id + " loads again with its files once its requests are served");
            retire(m.id, true);
        }
        else
        {
            // A model whose files were replaced while it was out of the engine (replace_model_files()) loads again.
            reload_model(m.id);
        }
        if (is_embedding(m))
        {
            // The first embedding model serves the document search.
            user_error error;
            if (!settings_->get().active.count(embedding_role) && !activate(m.id, embedding_role, error))
                log_warning("models: " + m.id + ": " + error.text);
            return;
        }
        // When no model comes with Albireo, the default model of the catalog that arrives stands for it.
        update_background_model();
        const bool background = m.id == background_model();
        /*
            A new model takes the functions its catalog entry names and no model holds yet, and the general one
            when it is free, so that every function has a model.  The model of the work in the background,
            downloaded beside the models of the user, takes only the functions that no other model serves, the
            general model serving those without a model of their own (effective_models()).
        */
        std::vector<std::string> roles;
        for (const auto& r : m.descriptor["roles"].elements())
        {
            const std::string role = r.as_string();
            if (role == "general" || role == "code" || role == "security") roles.push_back(role);
        }
        roles.push_back("general");
        for (const auto& role : roles)
        {
            const host_settings st = settings_->get();
            if (st.active.count(role)) continue;
            if (background)
            {
                const std::map<std::string, std::string> served = effective_models(st);
                const auto it = served.find(role);
                if (it != served.end() && it->second != m.id) continue;
            }
            user_error error;
            if (!activate(m.id, role, error)) log_warning("models: " + m.id + ": " + error.text);
        }
    }

    bool service::load_model(const installed_model& m, std::string& error)
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            load_state_[m.id] = "loading";
        }
        /*
            The engine parses the files of the model with the rights of the service: their folders must be
            those that only SYSTEM and the administrators change (folder_admin_only()).  A folder another
            account may write in, a drive without permissions, or a folder put in the place of the models
            folder by an account that renamed one of its parents, leaves the model unloaded.
        */
        for (const std::string& file : { m.file, m.projector })
        {
            if (file.empty() || folder_admin_only(parent_path(file))) continue;
            error = "the folder of " + file + " lets accounts other than the administrators change its files";
            std::lock_guard<std::mutex> lock(m_);
            load_state_[m.id] = error;
            log_error("models: " + m.id + " not loaded: " + error);
            return false;
        }
        const host_settings st = settings_->get();
        json options = json::object();
        // The settings of the conversations apply to the language models; an embedding
        // model keeps the defaults of the engine for its short inputs.
        if (!is_embedding(m))
        {
            if (st.context > 0) options["context"] = st.context;
            options["max_sequences"] = st.max_sequences;
            if (st.kv_mb > 0) options["kv_mb"] = st.kv_mb;
            options["kv_type"] = st.kv_type;
            options["draft_tokens"] = st.draft_tokens;
        }
        // The vision encoder of a model that reads images.
        if (!m.projector.empty())
        {
            if (file_exists(m.projector)) options["projector"] = m.projector;
            else
                log_warning("models: the projector " + m.projector + " of " + m.id + " is missing: it reads text only");
        }
        const bool ok = engine_.load_model(m.id, m.file, options, error);
        std::lock_guard<std::mutex> lock(m_);
        load_state_[m.id] = ok ? std::string("ready") : error;
        if (ok) log_info("models: " + m.id + " loaded");
        else log_error("models: " + m.id + " not loaded: " + error);
        return ok;
    }

    void service::load_active_models()
    {
        std::lock_guard<std::mutex> serial(models_m_);
        if (!engine_.running()) return;
        const host_settings st = settings_->get();
        std::vector<std::string> done;
        for (const auto& kv : st.active)
        {
            if (stopping_) return;
            if (std::find(done.begin(), done.end(), kv.second) != done.end()) continue;
            done.push_back(kv.second);
            installed_model m;
            if (!db_->find_model(kv.second, m) || !file_exists(m.file))
            {
                log_warning("models: the active model " + kv.second + " is not installed");
                std::lock_guard<std::mutex> lock(m_);
                load_state_[kv.second] = "not installed";
                continue;
            }
            std::string error;
            load_model(m, error);
        }
        // The model of the work in the background, loaded with or without functions.
        const std::string background = background_model();
        if (!background.empty() && !stopping_ && std::find(done.begin(), done.end(), background) == done.end())
        {
            installed_model m;
            std::string error;
            if (db_->find_model(background, m) && file_exists(m.file)) load_model(m, error);
        }
    }

    bool service::activate(const std::string& id, const std::string& role, user_error& error)
    {
        if (!is_role(role))
        {
            error.set("unknown role '" + role + "' (general, code, security or embedding)", "unknown_role")
                .arg("role", role);
            return false;
        }
        std::lock_guard<std::mutex> serial(models_m_);
        installed_model m;
        if (!db_->find_model(id, m) || !file_exists(m.file))
        {
            error.set("the model " + id + " is not installed", "not_installed").arg("m", id);
            return false;
        }
        const std::string name = m.name.empty() ? id : m.name;
        {
            std::lock_guard<std::mutex> lock(retire_m_);
            if (removing_.count(id) != 0)
            {
                error.set("the model " + id + " is being deleted", "being_deleted").arg("m", name);
                return false;
            }
        }
        if ((role == embedding_role) != is_embedding(m))
        {
            if (role == embedding_role)
                error.set("the model " + id + " writes text; the document search needs an embedding model",
                    "needs_embedding_model").arg("m", name);
            else
                error.set("the model " + id + " computes the vectors of the document search and answers no "
                    "conversation", "embedding_model_only").arg("m", name);
            return false;
        }
        // A model waiting for its requests before it leaves stays.
        if (engine_.keep_model(id)) log_info("models: " + id + " stays loaded");
        wait_retired(id);
        {
            const host_settings st = settings_->get();
            const auto current = st.active.find(role);
            if (current != st.active.end() && current->second == id) return true;
        }
        const std::vector<std::string> loaded = engine_.loaded_models();
        std::string load_error;
        if (engine_.running() && std::find(loaded.begin(), loaded.end(), id) == loaded.end()
            && !load_model(m, load_error))
        {
            error.set(load_error, "load_failed").arg("m", name).arg("e", load_error);
            return false;
        }
        // The settings may have changed while the model loaded: the function is set on
        // the settings as they are now.
        std::string previous;
        const host_settings st = settings_->update([&](host_settings& s) {
            const auto current = s.active.find(role);
            if (current != s.active.end()) previous = current->second;
            s.active[role] = id;
        });
        log_info("models: " + id + " active for " + role);
        // The model the role used before is released when no other role uses it.
        if (!previous.empty() && previous != id)
        {
            bool used = false;
            for (const auto& kv : st.active) used = used || kv.second == previous;
            if (!used) retire(previous);
        }
        return true;
    }

    void service::retire(const std::string& id, bool reload, bool background)
    {
        /*
            The model of the work in the background stays loaded without functions; it leaves to load again only,
            or for its new files.
        */
        if (!reload && !background && id == background_model()) return;
        std::lock_guard<std::mutex> lock(retire_m_);
        // The threads of the retirements that ended, which take this lock no more.
        for (const auto& ended : ended_retirers_)
        {
            const auto t = std::find_if(retirers_.begin(), retirers_.end(),
                [&ended](const std::thread& r) { return r.get_id() == ended; });
            if (t == retirers_.end()) continue;
            t->join();
            retirers_.erase(t);
        }
        ended_retirers_.clear();
        if (stopping_) return;
        // A model leaving already loads again once it left, when it is still used then.
        if (reload) reloading_.insert(id);
        if (!retiring_.insert(id).second) return;
        {
            std::lock_guard<std::mutex> state(m_);
            load_state_[id] = removing_.count(id) != 0 ? "removing" : "unloading";
        }
        // No new request goes to the model; the thread waits for those it has.
        engine_.begin_unload(id);
        retirers_.emplace_back([this, id]() {
            try
            {
                bool unloaded = engine_.finish_unload(id);
                if (unloaded) log_info("models: " + id + " unloaded");
                for (;;)
                {
                    bool remove = false;
                    {
                        // The last check and the end of the retirement in one step, so that a
                        // deletion asked meanwhile is either seen here or done by remove_model.
                        std::lock_guard<std::mutex> l(retire_m_);
                        if (removing_.count(id) == 0)
                        {
                            std::lock_guard<std::mutex> state(m_);
                            if (unloaded) load_state_.erase(id);
                            else load_state_[id] = "ready";
                            retiring_.erase(id);
                            break;
                        }
                        remove = unloaded;
                        if (remove) removing_.erase(id);
                    }
                    if (!remove)
                    {
                        // Kept by an activation, then deleted: it leaves after all.
                        engine_.begin_unload(id);
                        unloaded = engine_.finish_unload(id);
                        if (unloaded) log_info("models: " + id + " unloaded");
                        continue;
                    }
                    /*
                        The engine closed the files of the model; another program may still read
                        them a moment (a scan), and Windows deletes no open file, so the deletion
                        is tried again for 10 seconds.
                    */
                    std::string error;
                    bool removed = false;
                    for (int attempt = 0; attempt < 20 && !removed && !stopping_; ++attempt)
                    {
                        if (attempt > 0) std::this_thread::sleep_for(std::chrono::milliseconds(500));
                        std::lock_guard<std::mutex> server(server_m_);
                        installed_model left;
                        removed = !models_ || !db_->find_model(id, left) || models_->remove(id, error);
                    }
                    if (!removed && !error.empty()) log_warning("models: " + error);
                }
                /*
                    A model that left to load again with its files: the activations that wait for
                    the end of its retirement go first, then it loads when a function or the work
                    in the background still uses it.
                */
                bool again = false;
                {
                    std::lock_guard<std::mutex> l(retire_m_);
                    again = reloading_.erase(id) != 0;
                }
                if (again && unloaded)
                {
                    retire_cv_.notify_all();
                    reload_model(id);
                }
            }
            catch (const std::exception& e)
            {
                // A database that cannot be written, for instance: the retirement ends all the
                // same, so that no activation waits for it.
                log_error("models: " + id + ": " + e.what());
                std::lock_guard<std::mutex> l(retire_m_);
                removing_.erase(id);
                retiring_.erase(id);
                reloading_.erase(id);
                std::lock_guard<std::mutex> state(m_);
                load_state_.erase(id);
            }
            {
                std::lock_guard<std::mutex> l(retire_m_);
                ended_retirers_.push_back(std::this_thread::get_id());
            }
            retire_cv_.notify_all();
        });
    }

    void service::reload_model(const std::string& id)
    {
        // Serialized with the activations, which load the models too.
        std::lock_guard<std::mutex> serial(models_m_);
        if (stopping_ || !engine_.running()) return;
        {
            // A model still leaving the engine loads again once it left (retire()).
            std::lock_guard<std::mutex> l(retire_m_);
            if (retiring_.count(id) != 0)
            {
                reloading_.insert(id);
                return;
            }
        }
        const host_settings st = settings_->get();
        bool used = id == background_model();
        for (const auto& kv : st.active) used = used || kv.second == id;
        const std::vector<std::string> loaded = engine_.loaded_models();
        installed_model m;
        if (!used || std::find(loaded.begin(), loaded.end(), id) != loaded.end() || !db_->find_model(id, m)
            || !file_exists(m.file))
            return;
        std::string error;
        load_model(m, error);
    }

    bool service::replace_model_files(const std::string& id, const std::function<bool()>& place)
    {
        /*
            A model that comes with Albireo keeps its files, which a new installer replaces; the default model of the
            catalog that stands for it, which stays loaded for the work in the background, leaves the engine for its
            new files and loads again.
        */
        installed_model held;
        if (db_->find_model(id, held) && held.source == "builtin") return false;
        const bool background = id == background_model();
        bool retired = false;
        for (int attempt = 0; attempt < 3 && !stopping_; ++attempt)
        {
            bool placed = false, ok = false;
            {
                // No activation and no load takes the model between the check and the renames.
                std::lock_guard<std::mutex> serial(models_m_);
                bool leaving = false;
                {
                    std::lock_guard<std::mutex> l(retire_m_);
                    // A model being deleted keeps no new file: its deletion takes the files it names.
                    if (removing_.count(id) != 0) return false;
                    leaving = retiring_.count(id) != 0;
                }
                const std::vector<std::string> loaded = engine_.loaded_models();
                if (!leaving && std::find(loaded.begin(), loaded.end(), id) == loaded.end())
                {
                    ok = place();
                    placed = true;
                }
            }
            if (placed)
            {
                // A replacement that failed leaves the model with its files: it comes back as it was.
                if (!ok && retired) reload_model(id);
                return ok;
            }
            log_info("models: " + id + " leaves the engine once its requests are served, its files being replaced");
            retire(id, false, background);
            wait_retired(id);
            retired = true;
        }
        if (retired) reload_model(id);
        return false;
    }

    json service::leaving_models()
    {
        json o = json::object();
        std::lock_guard<std::mutex> state(m_);
        for (const auto& kv : load_state_)
            if (kv.second == "unloading" || kv.second == "removing") o[kv.first] = kv.second;
        return o;
    }

    void service::rate_models(json& models)
    {
        if (!engines_ready_) return;
        // The parameters that compute a token in the file of an installed model, read once per file and size.
        auto active_of = [this](const std::string& file, uint64_t size) -> uint64_t {
            if (file.empty()) return 0;
            {
                std::lock_guard<std::mutex> lock(active_m_);
                const auto it = active_parameters_.find(file);
                if (it != active_parameters_.end() && it->second.first == size) return it->second.second;
            }
            const uint64_t active = gguf_active_parameters(file);
            std::lock_guard<std::mutex> lock(active_m_);
            active_parameters_[file] = std::make_pair(size, active);
            return active;
        };
        auto read_model = [&](const json& m) {
            fit_model f;
            f.decoder = static_cast<uint64_t>(std::max<long long>(0, m["size"].as_int(0)));
            f.files = static_cast<uint64_t>(std::max<long long>(0, m["total_size"].as_int(static_cast<long long>(
                f.decoder))));
            f.parameters = static_cast<uint64_t>(std::max<long long>(0, m["parameters"].as_int(0)));
            f.active_parameters = static_cast<uint64_t>(std::max<long long>(0, m["active_parameters"].as_int(0)));
            if (f.active_parameters == 0 && m["installed"].as_bool(false))
                f.active_parameters = active_of(m["file"].as_string(), f.decoder);
            return f;
        };
        fit_hardware h;
        h.memory = read_memory_info().total;
        // The cards of the CUDA engine, which the description of the engines gives with their memory.
        for (const auto& c : candidates_)
        {
            if (c.variant != "cuda" || !c.usable) continue;
            for (const auto& d : c.description["devices"].elements())
                if (d["type"].as_string() == "gpu" && d["memory"].as_int(0) > 0)
                    h.cards.push_back(static_cast<uint64_t>(d["memory"].as_int(0)));
        }
        /*
            The throughput of the memory of the computer, from the measures of the engines that read it (all of them
            but the one of the cards): the tokens per second of a measure times the weights a token of the model of
            that measure reads.
        */
        const host_settings st = settings_->get();
        for (const auto& kv : st.engine_benchmarks.items())
        {
            const double rate = kv.second["tokens_per_second"].as_double(0);
            installed_model im;
            if (kv.first == "cuda" || rate <= 0 || !db_->find_model(kv.second["model"].as_string(), im)) continue;
            fit_model measured;
            measured.decoder = im.size;
            measured.files = im.size + im.projector_size;
            measured.parameters = static_cast<uint64_t>(std::max<long long>(0, im.descriptor["parameters"].as_int(0)));
            measured.active_parameters = static_cast<uint64_t>(std::max<long long>(0,
                im.descriptor["active_parameters"].as_int(0)));
            if (measured.active_parameters == 0) measured.active_parameters = active_of(im.file, im.size);
            h.throughput = std::max(h.throughput, rate * static_cast<double>(fit_token_bytes(measured)));
        }
        for (auto& m : models.elements()) m["fit"] = model_fit(read_model(m), h);
    }

    void service::wait_retired(const std::string& id)
    {
        std::unique_lock<std::mutex> lock(retire_m_);
        retire_cv_.wait(lock, [&]() { return stopping_.load() || retiring_.count(id) == 0; });
    }

    std::string service::successor_of(const std::string& id)
    {
        const std::string background = background_model();
        installed_model b;
        if (background.empty() || background == id || !db_->find_model(background, b) || !file_exists(b.file))
            return std::string();
        return background;
    }

    bool service::deactivate(const std::string& id, const std::string& role, user_error& error)
    {
        if (!role.empty() && !is_role(role))
        {
            error.set("unknown role '" + role + "' (general, code, security or embedding)", "unknown_role")
                .arg("role", role);
            return false;
        }
        std::lock_guard<std::mutex> serial(models_m_);
        /*
            The functions taken from the model go to the model that comes with Albireo, chosen for
            them, so that the general model of another choice does not take them; without it, they
            are served as no choice is made for them.
        */
        const std::string builtin = successor_of(id);
        bool refused = false;
        bool changed = false;
        bool used = false;
        bool implicit = false;
        settings_->update([&](host_settings& st) {
            const auto embedding = st.active.find(embedding_role);
            if (embedding != st.active.end() && embedding->second == id && (role.empty() || role == embedding_role))
            {
                refused = true;
                return;
            }
            /*
                A function the model serves through its general function, without a choice of its
                own, goes to the model that comes with Albireo when it is taken alone, and stays
                with the model when the general function alone is taken.
            */
            const auto general = st.active.find("general");
            const bool serves_general = general != st.active.end() && general->second == id;
            implicit = !role.empty() && role != "general" && role != embedding_role && st.active.count(role) == 0
                && serves_general;
            if (implicit && !builtin.empty())
            {
                st.active[role] = builtin;
                changed = true;
            }
            if (role == "general" && serves_general)
                for (const char* r : model_roles)
                    if (st.active.count(r) == 0) st.active[r] = id;
            for (auto it = st.active.begin(); it != st.active.end();)
            {
                if (it->second == id && (role.empty() || it->first == role))
                {
                    changed = true;
                    if (!builtin.empty() && it->first != embedding_role)
                    {
                        it->second = builtin;
                        ++it;
                    }
                    else
                    {
                        it = st.active.erase(it);
                    }
                }
                else
                {
                    used = used || it->second == id;
                    ++it;
                }
            }
        });
        // A function the model does not serve is refused, so that the windows show the functions as they are.
        if (refused || (!changed && !implicit && !role.empty()))
        {
            installed_model m;
            const std::string name = db_->find_model(id, m) && !m.name.empty() ? m.name : id;
            if (refused)
                error.set("the document search needs an embedding model: activate another one to replace " + id,
                    "embedding_needed").arg("m", name);
            else
                error.set(id + " does not answer for the " + role + " function", "role_not_served").arg("m", name)
                    .arg("role", role);
            return false;
        }
        if (changed)
            log_info("models: " + id + (role.empty() ? std::string(" deactivated") : " no longer active for " + role)
                + (builtin.empty() ? std::string() : ", " + builtin + " takes its place"));
        // A model that keeps other functions stays loaded.
        if (!used) retire(id);
        return true;
    }

    bool service::remove_model(const std::string& id, user_error& error, bool& pending)
    {
        std::lock_guard<std::mutex> serial(models_m_);
        pending = false;
        installed_model m;
        if (!db_->find_model(id, m))
        {
            error.set("the model '" + id + "' is not installed", "not_installed").arg("m", id);
            return false;
        }
        const std::string name = m.name.empty() ? id : m.name;
        // The default model of the catalog that stands for the model that comes with Albireo stays as it would.
        if (m.source == "builtin" || id == background_model())
        {
            error.set("the model " + id + " comes with Albireo: it can leave its functions to other models, it "
                "cannot be deleted", "builtin_model").arg("m", name);
            return false;
        }
        // Its language functions go to the model that comes with Albireo, as a deactivation gives them.
        const std::string builtin = successor_of(id);
        bool changed = false;
        settings_->update([&](host_settings& st) {
            for (auto it = st.active.begin(); it != st.active.end();)
            {
                if (it->second != id)
                {
                    ++it;
                    continue;
                }
                changed = true;
                if (!builtin.empty() && it->first != embedding_role)
                {
                    it->second = builtin;
                    ++it;
                }
                else
                {
                    it = st.active.erase(it);
                }
            }
        });
        if (changed)
            log_info("models: " + id + " deactivated" + (builtin.empty() ? std::string() : ", " + builtin
                + " takes its place"));
        const std::vector<std::string> loaded = engine_.loaded_models();
        const bool in_engine = std::find(loaded.begin(), loaded.end(), id) != loaded.end();
        {
            std::lock_guard<std::mutex> lock(retire_m_);
            if (in_engine || retiring_.count(id) != 0)
            {
                // Deleted by its retirement, once its requests are served.
                removing_.insert(id);
                pending = true;
            }
        }
        if (!pending)
        {
            std::string why;
            if (models_->remove(id, why)) return true;
            error.set(why, "delete_failed").arg("m", name).arg("file", m.file);
            return false;
        }
        retire(id);
        std::lock_guard<std::mutex> state(m_);
        load_state_[id] = "removing";
        log_info("models: " + id + " deleted once its requests are served");
        return true;
    }

    std::map<std::string, std::string> service::effective_models(const host_settings& st) const
    {
        std::map<std::string, std::string> out = st.active;
        const auto general = st.active.find("general");
        const std::string background = background_model();
        for (const char* role : model_roles)
        {
            if (out.count(role)) continue;
            if (general != st.active.end()) out[role] = general->second;
            else if (!background.empty()) out[role] = background;
        }
        return out;
    }

    std::string service::resolve_model(const std::string& requested)
    {
        const host_settings st = settings_->get();
        const std::vector<std::string> loaded = engine_.loaded_models();
        auto is_loaded = [&](const std::string& id) {
            return std::find(loaded.begin(), loaded.end(), id) != loaded.end();
        };
        std::string role = requested;
        if (role.compare(0, 8, "albireo-") == 0) role = role.substr(8);
        if (requested.empty() || requested == "auto" || requested == "albireo") role = "general";
        // The work in the background goes to the model that comes with Albireo, else to the
        // general model.
        const std::string background = background_model();
        if (role == "background")
        {
            if (!background.empty() && is_loaded(background)) return background;
            role = "general";
        }
        const auto embedding = st.active.find(embedding_role);
        const std::string embedder = embedding == st.active.end() ? std::string() : embedding->second;
        if (role == embedding_role || requested == embedder) return std::string();
        if (is_role(role))
        {
            auto it = st.active.find(role);
            if (it != st.active.end() && is_loaded(it->second)) return it->second;
            // A role without its own model is served by the general model, else by the model
            // that comes with Albireo, else by the first language model loaded.
            it = st.active.find("general");
            if (it != st.active.end() && is_loaded(it->second)) return it->second;
            if (!background.empty() && is_loaded(background)) return background;
            for (const auto& id : loaded)
                if (id != embedder) return id;
            return std::string();
        }
        return is_loaded(requested) ? requested : std::string();
    }

    std::string service::resolve_embedding_model(const std::string& requested)
    {
        const host_settings st = settings_->get();
        const std::vector<std::string> loaded = engine_.loaded_models();
        auto is_loaded = [&](const std::string& id) {
            return std::find(loaded.begin(), loaded.end(), id) != loaded.end();
        };
        if (!requested.empty() && requested != "auto" && requested != embedding_role
            && requested != std::string("albireo-") + embedding_role)
        {
            installed_model m;
            return is_loaded(requested) && db_->find_model(requested, m) && is_embedding(m) ? requested : std::string();
        }
        const auto it = st.active.find(embedding_role);
        return it != st.active.end() && is_loaded(it->second) ? it->second : std::string();
    }

    std::map<std::string, json> service::loaded_traits()
    {
        std::map<std::string, json> out;
        json query = json::object();
        query["op"] = "models";
        const json answer = engine_.running() ? engine_.query(query) : json();
        for (const auto& id : engine_.loaded_models())
        {
            // The inputs the engine reads for the model: text alone unless its query says more.
            json inputs = json::array();
            inputs.push_back("text");
            for (const auto& m : answer["models"].elements())
                if (m["id"].as_string() == id && m["inputs"].is_array() && m["inputs"].size() > 0) inputs = m["inputs"];
            json t = json::object();
            t["inputs"] = inputs;
            installed_model record;
            const json& entry = record.descriptor;
            t["publisher"] = db_->find_model(id, record) ? entry["publisher"].str() : std::string();
            out[id] = t;
        }
        return out;
    }

    std::string service::image_model()
    {
        const std::map<std::string, json> traits = loaded_traits();
        auto reads_images = [&traits](const std::string& id) {
            const auto t = traits.find(id);
            if (t == traits.end()) return false;
            for (const json& input : t->second["inputs"].elements())
                if (input.as_string() == "image") return true;
            return false;
        };
        const std::string general = resolve_model("general");
        if (!general.empty() && reads_images(general)) return general;
        for (const auto& kv : traits)
            if (reads_images(kv.first)) return kv.first;
        return std::string();
    }

    bool service::describe_image(const std::string& data_url, const std::atomic<bool>& cancelled,
        std::string& description, std::string& error)
    {
        const std::string model = image_model();
        if (model.empty())
        {
            error = "no model of the computer that reads images is loaded";
            return false;
        }
        json request = json::object();
        request["model"] = model;
        request["max_tokens"] = 1024;
        request["temperature"] = 0.2;
        request["reasoning"] = false;
        json messages = json::array();
        json system = json::object();
        system["role"] = "system";
        system["content"] = "You describe pictures for another assistant, which cannot see them, so that it can "
            "answer questions about them. Write in English what the picture shows and its kind (photograph, diagram, "
            "chart, table, screenshot, scanned page, form...), then the text it shows, copied in full, its numbers "
            "and its layout. Write the description alone.";
        messages.push_back(system);
        json user = json::object();
        user["role"] = "user";
        json content = json::array();
        json text = json::object();
        text["type"] = "text";
        text["text"] = "Describe this picture.";
        content.push_back(text);
        json image = json::object();
        image["type"] = "image_url";
        json url = json::object();
        url["url"] = data_url;
        image["image_url"] = url;
        content.push_back(image);
        user["content"] = content;
        messages.push_back(user);
        request["messages"] = messages;

        // The answer of the engine, which the thread of the relay waits for.
        struct answer
        {
            std::mutex m;
            std::condition_variable cv;
            std::string text, message;
            bool finished = false, failed = false;
        };
        auto a = std::make_shared<answer>();
        uint64_t id = 0;
        if (!engine_.submit(request, [a](int kind, const std::string& data) {
                std::lock_guard<std::mutex> lock(a->m);
                if (kind == ALBIREO_EVENT_CONTENT) a->text += data;
                if (kind == ALBIREO_EVENT_DONE || kind == ALBIREO_EVENT_ERROR)
                {
                    a->finished = true;
                    a->failed = kind == ALBIREO_EVENT_ERROR;
                    if (a->failed) a->message = json::parse_or_null(data)["message"].as_string();
                    a->cv.notify_all();
                }
            }, id, error))
            return false;
        std::unique_lock<std::mutex> lock(a->m);
        while (!a->finished)
        {
            if (cancelled || stopping_)
            {
                lock.unlock();
                engine_.cancel(id);
                error = "the description was cancelled";
                return false;
            }
            a->cv.wait_for(lock, std::chrono::milliseconds(200));
        }
        if (a->failed)
        {
            error = a->message.empty() ? std::string("the engine failed") : a->message;
            return false;
        }
        const size_t first = a->text.find_first_not_of(" \t\r\n");
        description = first == std::string::npos ? std::string()
            : a->text.substr(first, a->text.find_last_not_of(" \t\r\n") - first + 1);
        if (description.empty()) error = "the model gave no description";
        return !description.empty();
    }

    json service::relay_status()
    {
        const host_settings st = settings_->get();
        json r = relay_description(st.relay);
        // The offline mode keeps the engines of this computer and of its local network alone.
        std::string why;
        r["offline"] = st.offline;
        if (st.offline && r["ready"].as_bool(false) && !relay_offline_ready(st.relay, why))
        {
            r["ready"] = false;
            r["reason"] = why;
        }
        relay_model m;
        const bool known = relay_model_of(st.relay, m);
        std::string mode = "none";
        if (known && m.images && !st.relay.pseudonymize) mode = "sent";
        else if (r["enabled"].as_bool(false) && !image_model().empty()) mode = "described";
        r["image_mode"] = mode;
        r["images"] = mode != "none";
        /*
            Claude and the models of OpenAI search the web themselves when a request asks for it
            (web_search), the web access allowing it, unless Pseudalis replaces the names of the
            texts, which their searches would then look for.
        */
        r["web_search"] = relay_provider_searches(st.relay.provider);
        r["web"] = relay_provider_searches(st.relay.provider) && !st.relay.pseudonymize;
        if (st.relay.enabled && st.relay.pseudonymize && relay_) r["pseudalis"] = relay_->pseudonymization_status();
        return r;
    }

    void service::record_usage(long prompt_tokens, long generated_tokens)
    {
        usage_prompt_ += prompt_tokens;
        usage_generated_ += generated_tokens;
        ++usage_requests_;
        try
        {
            db_->add_usage(prompt_tokens, generated_tokens, 1);
        }
        catch (const std::exception& e)
        {
            log_warning(std::string("usage: ") + e.what());
        }
    }

    json service::status()
    {
        const host_settings st = settings_->get();
        json s = json::object();
        s["product"] = ALBIREO_PRODUCT_NAME;
        s["edition"] = ALBIREO_EDITION;
        s["version"] = ALBIREO_VERSION;
        s["website"] = ALBIREO_WEBSITE_URL;
        s["contact"] = ALBIREO_CONTACT_EMAIL;
        s["copyright"] = ALBIREO_COPYRIGHT;
        s["project"] = ALBIREO_PROJECT_URL;
        s["started_at"] = static_cast<long long>(started_at_);
        s["uptime"] = static_cast<long long>(now_unix() - started_at_);
        const std::string phase = starting_phase();
        s["state"] = phase.empty() ? "ready" : "starting";
        if (!phase.empty()) s["starting"] = phase;
        s["port"] = port_;
        s["url"] = "https://localhost:" + std::to_string(port_) + "/";
        s["data_dir"] = data_dir_;
        s["models_dir"] = st.effective_models_dir();
        s["models_dir_free"] = static_cast<unsigned long long>(free_disk_space(st.effective_models_dir()));

        json host = json::object();
        const cpu_info cpu = read_cpu_info();
        const memory_info mem = read_memory_info();
        host["name"] = host_name();
        host["os"] = operating_system_name();
        json c = json::object();
        c["name"] = cpu.brand.empty() ? cpu.vendor : cpu.brand;
        c["cores"] = cpu.physical_cores;
        c["threads"] = cpu.logical_cores;
        json features = json::array();
        if (cpu.avx2) features.push_back("AVX2");
        if (cpu.fma) features.push_back("FMA");
        if (cpu.f16c) features.push_back("F16C");
        if (cpu.avx_vnni) features.push_back("AVX-VNNI");
        if (cpu.avx512f) features.push_back("AVX-512");
        if (cpu.avx512vnni) features.push_back("AVX512-VNNI");
        if (cpu.amx) features.push_back("AMX");
        c["features"] = features;
        host["cpu"] = c;
        json m = json::object();
        m["total"] = static_cast<unsigned long long>(mem.total);
        m["available"] = static_cast<unsigned long long>(mem.available);
        m["commit_total"] = static_cast<unsigned long long>(mem.commit_total);
        m["commit_available"] = static_cast<unsigned long long>(mem.commit_available);
        host["memory"] = m;
        s["host"] = host;
        // The activity of the engine, which Albireo-Training reads to leave the computer to Albireo.
        {
            long active = 0;
            json activity = json::object();
            activity["requests"] = engine_.activity(active);
            activity["active"] = active;
            activity["idle_seconds"] = engine_.seconds_since_last_request();
            s["activity"] = activity;
        }

        json e = json::object();
        e["running"] = engine_.running();
        e["variant"] = engine_.variant();
        const bool chosen = engines_ready_;
        e["key"] = chosen ? choice_.key : std::string();
        e["device"] = chosen ? choice_.device : std::string();
        e["error"] = chosen ? engine_error_ : std::string();
        e["description"] = engine_.description();
        json query = json::object();
        query["op"] = "stats";
        e["stats"] = engine_.running() ? engine_.query(query) : json();
        s["engine"] = e;
        query["op"] = "models";
        s["loaded_models"] = engine_.running() ? engine_.query(query)["models"] : json::array();

        json active = json::object(), selected = json::object();
        for (const auto& kv : effective_models(st)) active[kv.first] = kv.second;
        for (const auto& kv : st.active) selected[kv.first] = kv.second;
        s["active"] = active;
        s["selected"] = selected;
        s["background"] = background_model();
        json loading = json::object();
        {
            std::lock_guard<std::mutex> lock(m_);
            for (const auto& kv : load_state_) loading[kv.first] = kv.second;
        }
        s["models_state"] = loading;
        s["relay"] = relay_status();
        json usage = json::object();
        usage["requests"] = usage_requests_.load();
        usage["prompt_tokens"] = usage_prompt_.load();
        usage["completion_tokens"] = usage_generated_.load();
        s["usage"] = usage;
        s["downloads"] = models_->downloads();
        s["updates"] = updater_->status();
        s["catalog"] = models_->catalog_status();
        s["offline"] = st.offline;
        json settings = json::object();
        settings["engine"] = st.engine;
        settings["accelerator"] = st.accelerator;
        settings["v2ram"] = st.v2ram;
        settings["v2ram_max_mb"] = st.v2ram_max_mb;
        settings["device_mb"] = st.device_mb;
        settings["language"] = st.language;
        settings["check_updates"] = st.check_updates;
        settings["offline"] = st.offline;
        s["settings"] = settings;
        return s;
    }

    json service::engines()
    {
        const host_settings st = settings_->get();
        if (!engines_ready_)
        {
            // The engines are being described: nothing to list yet.
            json out = json::object();
            out["starting"] = true;
            out["engines"] = json::array();
            out["options"] = json::array();
            out["current"] = "";
            out["setting"] = st.engine;
            out["accelerator"] = st.accelerator;
            out["accelerators_available"] = false;
            return out;
        }
        json list = json::array();
        for (const auto& c : candidates_)
        {
            json j = json::object();
            j["variant"] = c.variant;
            j["path"] = c.path;
            j["usable"] = c.usable;
            j["version"] = c.description["version"];
            j["build"] = c.description["build"];
            j["devices"] = c.description["devices"];
            if (c.description["missing"].is_string()) j["missing"] = c.description["missing"];
            if (!c.usable)
            {
                j["reason"] = c.description["reason"];
                if (c.description.contains("reason_code"))
                {
                    j["reason_code"] = c.description["reason_code"];
                    j["reason_args"] = c.description["reason_args"];
                }
            }
            j["current"] = choice_.candidate && choice_.candidate->path == c.path;
            list.push_back(j);
        }
        json options = json::array();
        for (const auto& o : engine_options(candidates_, st.graph))
        {
            json j = json::object();
            j["key"] = o.key;
            j["variant"] = o.candidate->variant;
            j["device"] = o.device;
            j["current"] = o.key == choice_.key;
            j["measure"] = st.engine_benchmarks[o.key];
            // The kind of the choice and the names of its devices, which the menus show.
            const std::string kind = o.key == "cuda" || o.key == "openvino:gpu" ? "gpu"
                : o.key == "openvino:npu" ? "npu" : o.key == "openvino:both" ? "both" : "cpu";
            j["kind"] = kind;
            json names = json::array();
            for (const auto& d : o.candidate->description["devices"].elements())
            {
                const std::string type = d["type"].as_string();
                const bool wanted = kind == "both" ? (type == "npu" || type == "gpu")
                    : o.key == "openvino:cpu" ? (type == "cpu" && d.contains("id")) : type == kind;
                if (wanted && (kind != "cpu" || o.key == "openvino:cpu" || names.empty()))
                    names.push_back(d["name"]);
            }
            j["names"] = names;
            options.push_back(j);
        }
        json out = json::object();
        out["engines"] = list;
        out["options"] = options;
        out["current"] = choice_.key;
        out["setting"] = st.engine;
        out["accelerator"] = st.accelerator;
        // The tray offers the choice of the accelerator while a processor engine runs.
        bool accelerators = false;
        for (const auto& o : engine_options(candidates_, st.graph))
            accelerators = accelerators || o.key == "cuda" || o.key == "openvino:npu" || o.key == "openvino:gpu";
        out["accelerators_available"] = accelerators;
        if (!accelerators)
        {
            // Why none is offered: no engine of a device in the installation, or none that
            // runs on this computer (the list of the engines gives the reasons).
            bool installed = false;
            for (const auto& c : candidates_)
                installed = installed || c.variant == "cuda" || is_openvino_variant(c.variant);
            out["accelerators_reason"] = installed ? "unusable" : "not_installed";
        }
        return out;
    }

    json service::benchmark_engines()
    {
        // One measure at a time: the engines of a second one would run beside those of the first and skew both.
        std::unique_lock<std::mutex> running(benchmark_m_, std::try_to_lock);
        if (!running.owns_lock())
        {
            json busy = json::object();
            busy["error"] = "a measure of the engines is in progress";
            busy["code"] = "benchmark_running";
            return busy;
        }
        // The model of the measure: the general model, else the smallest one installed.
        const host_settings st = settings_->get();
        installed_model model;
        bool found = st.active.count("general") && db_->find_model(st.active.at("general"), model);
        if (!found)
        {
            for (const auto& m : db_->models())
                if (!found || m.size < model.size)
                {
                    model = m;
                    found = true;
                }
        }
        json out = json::object();
        if (!engines_ready_)
        {
            out["error"] = "the service is starting";
            out["code"] = "starting";
            return out;
        }
        if (!found)
        {
            out["error"] = "no model is installed";
            return out;
        }
        json results = json::object();
        // Waits until the engine of the service serves no request, two minutes at most.
        auto wait_idle = [&]() {
            for (int i = 0; i < 240 && !stopping_; ++i)
            {
                long active = 0;
                engine_.activity(active);
                if (active == 0) return;
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
            }
        };
        for (const auto& o : engine_options(candidates_, st.graph))
        {
            if (stopping_) break;
            json config = engine_config(st, o.device);
            config["context"] = 2048;
            // The graphs of a device compile before the products they serve, so that the
            // measure reflects the device.
            config["benchmark"] = true;
            std::string output;
            int code = -1;
            const std::vector<std::string> args = { "--bench-engine", o.candidate->path, model.file, config.dump() };
            for (int attempt = 0; attempt < 2 && !stopping_; ++attempt)
            {
                wait_idle();
                long active = 0;
                const unsigned long long before = engine_.activity(active);
                log_info("engines: measuring " + o.key + " with " + model.id);
                output.clear();
                // The measure ends with the service, which then waits for no child process.
                code = run_process(executable_path(), args, &output, 600000, &stopping_);
                // A measure during which the service computed shared the processor with it.
                if (engine_.activity(active) == before && active == 0) break;
                log_info("engines: the service served requests during the measure of " + o.key
                    + (attempt == 0 ? ", which is made again" : ", which is kept"));
            }
            const size_t start = output.rfind("\n{");
            const json r = json::parse_or_null(start == std::string::npos ? output : output.substr(start + 1));
            if (code == 0 && r["tokens_per_second"].as_double(0) > 0)
            {
                json m = r;
                m["model"] = model.id;
                m["measured_at"] = static_cast<long long>(now_unix());
                results[o.key] = m;
                log_info("engines: " + o.key + " writes " + std::to_string(r["tokens_per_second"].as_double())
                    + " tokens/s, reads " + std::to_string(r["prompt_tokens_per_second"].as_double(0))
                    + " tokens/s, typical request " + std::to_string(r["request_tokens_per_second"].as_double(0))
                    + " tokens/s");
            }
            else
            {
                json m = json::object();
                const std::string failed = "the measure failed (code " + std::to_string(code) + ")";
                m["error"] = r["error"].is_string() ? r["error"] : json(failed);
                results[o.key] = m;
                log_warning("engines: measure of " + o.key + " failed");
            }
        }
        // The measures join the settings as they are now, which may have changed meanwhile.
        const host_settings updated = settings_->update([&](host_settings& s) {
            for (const auto& kv : results.items())
                if (!kv.second.contains("error")) s.engine_benchmarks[kv.first] = kv.second;
        });
        out["model"] = model.id;
        out["results"] = results;
        // The engine "best", or an accelerator choice among several devices, follows the
        // new measures after a restart.
        const engine_choice next = choose_engine(candidates_, updated);
        out["restart"] = next.key != choice_.key;
        if (next.key != choice_.key) request_restart();
        return out;
    }

    int service::probe_engine(const std::string& path)
    {
        engine_library lib;
        std::string error;
        json d;
        if (!lib.load(path, error))
        {
            d = json::object();
            d["usable"] = false;
            d["reason"] = error;
            std::cout << d.dump() << std::endl;
            return 2;
        }
        // The runtime of a device starts with the description; the process that ends after it
        // (main.cpp) leaves the library loaded.
        lib.keep_loaded();
        d = lib.description();
        if (!d.is_object())
        {
            d = json::object();
            d["usable"] = false;
            d["reason"] = "the library gives no description";
        }
        std::cout << d.dump() << std::endl;
        return 0;
    }

    int service::benchmark_engine(const std::string& path, const std::string& model, const std::string& config)
    {
        auto fail = [](const std::string& message) {
            json r = json::object();
            r["error"] = message;
            std::cout << r.dump() << std::endl;
            return 2;
        };
        engine_library lib;
        std::string error;
        if (!lib.load(path, error)) return fail(error);
        lib.keep_loaded();
        char err[2048] = { 0 };
        albireo_engine* e = lib.create(config.c_str(), nullptr, nullptr, err, sizeof(err));
        if (!e) return fail(err);
        json options = json::object();
        options["context"] = 2048;
        options["max_sequences"] = 1;
        if (lib.load_model(e, "bench", model.c_str(), options.dump().c_str(), err, sizeof(err)) != ALBIREO_OK)
        {
            lib.destroy(e);
            return fail(err);
        }

        struct waiter
        {
            std::mutex m;
            std::condition_variable cv;
            bool done = false;
            std::string result;
            static void ALBIREO_ENGINE_CALL on_event(void* user, int kind, const char* data, size_t size)
            {
                waiter* w = static_cast<waiter*>(user);
                if (kind != ALBIREO_EVENT_DONE && kind != ALBIREO_EVENT_ERROR) return;
                std::lock_guard<std::mutex> lock(w->m);
                w->done = true;
                w->result.assign(data, size);
                w->cv.notify_all();
            }
        };
        auto run = [&](const std::string& content, int tokens, json& done) {
            json req = json::object();
            req["model"] = "bench";
            json messages = json::array();
            json msg = json::object();
            msg["role"] = "user";
            msg["content"] = content;
            messages.push_back(msg);
            req["messages"] = messages;
            req["max_tokens"] = tokens;
            req["temperature"] = 0;
            req["reasoning"] = false;
            json stop_none = json::array();
            req["stop"] = stop_none;
            waiter w;
            uint64_t id = 0;
            if (lib.submit(e, req.dump().c_str(), &waiter::on_event, &w, &id, err, sizeof(err)) != ALBIREO_OK)
                return false;
            std::unique_lock<std::mutex> lock(w.m);
            w.cv.wait(lock, [&]() { return w.done; });
            done = json::parse_or_null(w.result);
            return done["usage"].is_object();
        };
        const std::string question = "Write a detailed explanation of how a refracting telescope forms an image, "
            "covering the objective lens, the focal length, the eyepiece and the magnification.";
        // A text of about a thousand tokens, which no earlier request of the measure begins.
        std::string text = "Summarize the following notes in three sentences.\n\n";
        const char* const notes[] = {
            "The objective lens of a refracting telescope gathers the light of a distant object and brings it to a "
            "focus, forming a small real image at its focal plane. ",
            "The eyepiece, placed behind that plane, acts as a magnifying glass through which the observer examines "
            "the image formed by the objective. ",
            "The magnification equals the focal length of the objective divided by the focal length of the "
            "eyepiece, so that a long objective and a short eyepiece give a large one. ",
            "Chromatic aberration, the failure of a single lens to focus every colour at the same point, led the "
            "makers of the eighteenth century to pair lenses of crown and flint glass. ",
            "The aperture of the objective sets both the light the telescope collects and the finest detail it can "
            "separate, which the diffraction of light limits. ",
            "Mounts that follow the rotation of the sky let the observer keep an object in the field for long "
            "exposures, which photography and later electronic sensors made routine. " };
        for (int round = 0; round < 6; ++round)
            for (const char* n : notes) text += std::string("(") + std::to_string(round + 1) + ") " + n;
        /*
            A first request reads the model from the disk into the memory of the system, lets a
            device compile its graphs and copy its matrices, and lets the engines of the devices
            measure where each product runs faster.  A request then reads the notes, which gives the
            speed of the prompts, and two requests write answers of 64 tokens: the faster of the two
            is kept, so that a pause of the system during one of them does not set the measure.
        */
        json warm, prompt, done, again;
        const bool ok = run(question, 16, warm) && run(text, 8, prompt) && run("Question 1. " + question, 64, done)
            && run("Question 2. " + question, 64, again);
        lib.unload_model(e, "bench");
        lib.destroy(e);
        if (!ok)
        {
            const json& failed = again.is_object() ? again : done.is_object() ? done : prompt.is_object() ? prompt
                : warm;
            return fail(failed["message"].str("the measure did not complete"));
        }
        const json& t = done["timings"];
        const json& u = again["timings"];
        json r = json::object();
        const double generation = std::max(t["generation_per_second"].as_double(0),
            u["generation_per_second"].as_double(0));
        const double reading = prompt["timings"]["prompt_per_second"].as_double(0);
        r["tokens_per_second"] = generation;
        r["prompt_tokens_per_second"] = reading;
        r["prompt_tokens"] = prompt["usage"]["prompt_tokens"];
        /*
            The speed of a typical request, 1500 tokens read and 300 written, which orders the engines:
            the reading of the prompts weighs as much as the writing of the answers it precedes.
        */
        if (generation > 0 && reading > 0)
            r["request_tokens_per_second"] = 1800.0 / (1500.0 / reading + 300.0 / generation);
        r["generated"] = done["usage"]["completion_tokens"];
        std::cout << r.dump() << std::endl;
        return 0;
    }

}
