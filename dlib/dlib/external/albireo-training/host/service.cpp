// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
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
        \\.\pipe\albireo-training         one request a connection (D21): the window and the
                                          icon read the state ("status", with the folders of the
                                          account of the window), the icon asks the feed of the
                                          updates at once ("update_check", once a minute at most
                                          whoever asks); each account saves
                                          its folders ("account_folders", D20, a new import folder
                                          with the consent of an administrator) and stages the
                                          changes an administrator confirms ("stage", read back by
                                          "staged_outcome"), which the elevated program of the
                                          component takes in the session of Windows of that
                                          window ("staged_take", D21), begins at once
                                          ("staged_begin") and ends ("staged_done"); an elevated
                                          administrator changes the settings ("enable",
                                          "resources", "relay", "policy", "accelerator", the
                                          engine of the worker, "former_folders_clear"), runs the checks
                                          ("selftest"), installs the update staged
                                          ("update_apply"), leads the roles ("master_create",
                                          "master_accept", "master_decline", "master_exclude",
                                          "master_readmit", "master_pause", "master_resume",
                                          "master_dissolve", "master_export", "master_purge",
                                          "master_version", "master_assign", "master_destroy",
                                          "master_teacher", "master_key", "master_become",
                                          "master_relinquish", "master_pin",
                                          "student_join", "student_leave", "student_computer",
                                          "student_datasets_purge", "collection", the start or the
                                          stop of the collection of the documents, and "inventory",
                                          a start of the window of 0.10.0), generates the
                                          dialogues of a distillation
                                          ("distillation_start", "distillation_stop",
                                          "distillation_clear") or purges before an uninstallation
                                          ("uninstall"); the status shows the generative models of
                                          Albireo, read every five minutes, which the window offers
                                          as teachers and as the models a session of adapters
                                          fine-tunes.
    The roles live in training_host (core/training_host.h): the session of the master and the
    subscription of the student, kept across restarts by their checkpoints, their secrets sealed by
    DPAPI for LocalSystem in the folder state. The worker computes the model of the student, and
    starts only while a subscription runs, with the engine of the accelerator of the settings or, for
    the automatic one, the engine of a graphics processor of NVIDIA, then the most capable engine
    that the processor runs (choose_engine()); the
    collector of the console session collects the documents of its account, in the folders that
    account saved (those of the policy of an earlier delivery when it saved none, its profile
    otherwise), for the corpus of the subscription, in the background (0.11.0): on by default, from
    the start of the service and from the joining of a student until its administrator stops it
    ("collection"), a pass at once, then every inventory_minutes of the rules of the activity, and at
    once after a change of the policy, of the folders of the account or of the session, which ends
    the pass under way; under the cap of its own rule while the computer does not compute,
    pseudonymized by Pseudalis as the policy of the session asks. The component turned off, or held
    off while its worker cannot be confined, its workspace cannot be made usable or an update was cut
    short, the heat, the reserve of the disk and the battery saver alone pause it
    (collection_holds()), its next pass starting once they clear; the presence of the user and every
    other rule of the computation leave it running, and a pass due waits for a user at the console,
    whose documents it reads. A master that
    brings its data has the collector of the console session read the folder that the account of that
    session chose (master_data(), D21), under the local policy and pseudonymized as it asks, in an area
    of the workspace emptied before and after, and at the start of the service; a stop or an
    uninstallation of the roles ends that reading and waits for it. The export of the model is
    written as the client of the window, or as the account that staged it when an administrator confirmed it (D21),
    in a folder that is no link, and the export a new session takes up is read as that account. A change of an
    administrator is staged by the program of the component beside the service alone. The uninstallation ends both
    roles, gives their ends a minute to reach the relay, then purges here the checkpoints, the
    workspace, the corpora of Pseudalis, the journal and the folder of the state before it answers;
    a component turned off, or whose roles do not run (roles that cannot start, or a workspace that
    failed a step once open), contacts no relay and purges at once. The dialogues of a distillation are
    written by the generative models of the Albireo of this computer, through its local interface, on
    a thread of their own that a stop of the service or the uninstallation ends first; the store keeps
    them sealed in an area of the workspace, without the name of a teacher (core/distillation.h).
    A stop of the service ends the
    requests to the relay in progress (http_cancel_all()) and those of the worker before the roles
    stop, and a stop of the roles ends the collector of an inventory under way, whose documents keep
    their decisions. The roles tick on two threads of their own (0.10.0), that of the student and that
    of the master, so that the loop of the roles never waits for the relay; a stop of the roles ends
    their requests, those of the installations of the host and those to Pseudalis that its purges,
    the inventory and a reading of the data of a master wait for, and no other request of the process.
    A session open without a fresh report of its agent holds the computation back (agent_missing)
    while the settings wait for the idle computer or pause for a full screen: its input and its
    display are unknown. A logon, an unlock or a connection to a session counts as an input.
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
#include <wincrypt.h>
#include <objbase.h>
#include <sddl.h>
#include <shlobj.h>
#include <userenv.h>
#include <wtsapi32.h>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <cwctype>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include <dlib/simd/cpu_features.h>
#include "../../albireo/common/json.h"
#include "../../albireo/common/log.h"
#include "../../albireo/common/platform.h"
#include "../../albireo/host/certificates.h"
#include "../../albireo/host/http_fetch.h"
#include "../../albireo/windows/service_client.h"
#include "../common/status_parts.h"
#include "../common/version.h"
#include "../core/channel.h"
#include "../core/collector.h"
#include "../core/compute.h"
#include "../core/distillation.h"
#include "../core/engine_loader.h"
#include "../core/grant.h"
#include "../core/journal.h"
#include "../core/model.h"
#include "../core/protection.h"
#include "../core/pseudonymize.h"
#include "albireo_request.h"
#include "updater.h"
#include "../core/schema.h"
#include "../core/staged.h"
#include "../core/training_host.h"
#include "../core/workspace.h"
#include "../windows/admin_only.h"
#include "../windows/leftovers.h"
#include "../windows/confine.h"
#include "../windows/file_rename.h"
#include "../windows/setup_lock.h"
#include "../windows/sensors.h"

using namespace albireo;
using namespace albireo::training;

namespace
{
    const wchar_t* const service_name = L"AlbireoTraining";
    SERVICE_STATUS_HANDLE status_handle = nullptr;
    HANDLE stop_event = nullptr;

    /*
        The data folder of the component where its installer makes it: in ProgramData as Windows names it for the
        computer (FOLDERID_ProgramData, which the installer reads too, windows/setup.cpp), never as the environment
        names it, which an administrator elevated shares with its unelevated programs.
    */
    std::string data_folder()
    {
        static const GUID program_data = {0x62ab5d82, 0xfdc1, 0x4dc3, {0xa9, 0xdd, 0x07, 0x0d, 0x1d, 0x49, 0x5d, 0x97}};
        PWSTR raw = nullptr;
        std::string base;
        if (SUCCEEDED(SHGetKnownFolderPath(program_data, 0, nullptr, &raw)) && raw)
            base = narrow(raw);
        if (raw)
            CoTaskMemFree(raw);
        return join_path(base.empty() ? std::string("C:\\ProgramData") : base, "Albireo-Training");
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

    // The choices of the menu Accelerator of the icon: the engine of the worker, "auto" for the most capable one.
    bool accelerator_choice(const std::string& value)
    {
        return value == "auto" || value == "cpu" || value == "cpu-avx2" || value == "cuda" || value == "openvino";
    }

    // The accounts whose folders the settings keep (D20), at most.
    const size_t max_accounts = 32;

    // Whether text is a SID as ConvertSidToStringSid writes it: "S-1-", then digits and dashes, 184 bytes at most.
    bool sid_form(const std::string& text)
    {
        return text.size() > 4 && text.size() <= 184 && text.compare(0, 4, "S-1-") == 0 &&
            text.find_first_not_of("0123456789-", 4) == std::string::npos && text.back() != '-' &&
            text.find("--") == std::string::npos;
    }

    // A text of Windows that LocalFree() releases, released on every way out.
    struct local_text
    {
        LPWSTR p = nullptr;
        ~local_text()
        {
            if (p)
                LocalFree(p);
        }
    };

    // The SID of the account of a token as text (sid_form()), empty when it cannot be read.
    std::string token_sid(HANDLE token)
    {
        DWORD size = 0;
        GetTokenInformation(token, TokenUser, nullptr, 0, &size);
        std::vector<unsigned char> user(size);
        local_text text;
        if (size == 0 || !GetTokenInformation(token, TokenUser, user.data(), size, &size) ||
                !ConvertSidToStringSidW(reinterpret_cast<TOKEN_USER*>(user.data())->User.Sid, &text.p) || !text.p)
            return std::string();
        const std::string sid = narrow(text.p);
        return sid_form(sid) ? sid : std::string();
    }

    /*
        The profile, the documents and the desktop of the account of a token, as its shell names them, a folder its
        administrator moved included (0.14.0): what the folders of the configuration of the students are written out
        with, and written back from. Read in the registry of the account by the shell, which lists no folder; a folder
        it cannot name stays empty.
    */
    known_folders known_folders_of(HANDLE token)
    {
        known_folders k;
        wchar_t raw[MAX_PATH] = {};
        DWORD size = MAX_PATH;
        if (GetUserProfileDirectoryW(token, raw, &size))
            k.profile = narrow(raw);
        const auto named = [&](REFKNOWNFOLDERID id) {
            PWSTR path = nullptr;
            std::string out;
            if (SUCCEEDED(SHGetKnownFolderPath(id, KF_FLAG_DONT_VERIFY, token, &path)) && path)
                out = narrow(path);
            if (path)
                CoTaskMemFree(path);
            return out;
        };
        k.documents = named(FOLDERID_Documents);
        k.desktop = named(FOLDERID_Desktop);
        return k;
    }

    /*
        Whether the token names the group sid among its groups, for denying alone as well: the token of an
        administrator whose program runs without elevation holds the group of the administrators that way (0.10.0).
    */
    bool token_names_group(HANDLE token, PSID group)
    {
        DWORD size = 0;
        GetTokenInformation(token, TokenGroups, nullptr, 0, &size);
        if (size == 0)
            return false;
        std::vector<unsigned char> buffer(size);
        if (!GetTokenInformation(token, TokenGroups, buffer.data(), size, &size))
            return false;
        const TOKEN_GROUPS* groups = reinterpret_cast<const TOKEN_GROUPS*>(buffer.data());
        for (DWORD k = 0; k < groups->GroupCount; ++k)
            if (EqualSid(groups->Groups[k].Sid, group))
                return true;
        return false;
    }

    // Whether the token runs at the medium level of integrity or above: a program of low integrity speaks for no
    // administrator (0.10.0).
    bool token_medium_or_above(HANDLE token)
    {
        DWORD size = 0;
        GetTokenInformation(token, TokenIntegrityLevel, nullptr, 0, &size);
        if (size == 0)
            return false;
        std::vector<unsigned char> buffer(size);
        if (!GetTokenInformation(token, TokenIntegrityLevel, buffer.data(), size, &size))
            return false;
        const PSID label = reinterpret_cast<const TOKEN_MANDATORY_LABEL*>(buffer.data())->Label.Sid;
        if (!IsValidSid(label) || *GetSidSubAuthorityCount(label) == 0)
            return false;
        return *GetSidSubAuthority(label, *GetSidSubAuthorityCount(label) - 1) >= SECURITY_MANDATORY_MEDIUM_RID;
    }

    /*
        Whether the profile of the account sid is gone from this computer, Windows keeping none for it any more: an
        account offline from its domain keeps its profile, and only a local key is read.
    */
    bool profile_gone(const std::string& sid)
    {
        HKEY key = nullptr;
        const std::wstring path = L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\ProfileList\\" + widen(sid);
        const LONG r = RegOpenKeyExW(HKEY_LOCAL_MACHINE, path.c_str(), 0, KEY_READ | KEY_WOW64_64KEY, &key);
        if (r == ERROR_SUCCESS)
        {
            RegCloseKey(key);
            return false;
        }
        return r == ERROR_FILE_NOT_FOUND;
    }

    /*
        The folders of the policy of an earlier delivery in the form of the folders of an account (D20): a path of a
        drive with "\\" for separator and no separator at its end, the root of a drive aside, as the earlier pickers
        did not always write it.
    */
    document_folders former_form(document_folders f)
    {
        /*
            A letter alone names the whole drive only where it leaves documents out: the walk of an earlier delivery
            read nothing from such a root, which stays out of form in the folders read, and reads nothing.
        */
        const auto plain = [](std::string p, bool excluded) {
            if (p.size() >= 2 && std::isalpha(static_cast<unsigned char>(p[0])) && p[1] == ':')
            {
                std::replace(p.begin(), p.end(), '/', '\\');
                if (p.size() == 2 && excluded)
                    p += '\\';
            }
            while (p.size() > 3 && (p.back() == '\\' || p.back() == '/'))
                p.pop_back();
            return p;
        };
        for (std::string& p : f.included_folders)
            p = plain(p, false);
        for (std::string& p : f.excluded_folders)
            p = plain(p, true);
        f.import_folder = plain(f.import_folder, false);
        return f;
    }

    /*
        The folders of an object as they are, read without the bounds of their form, for former_form(). A member of
        another type throws: folders that cannot be read are no settings of this computer, whose defaults apply.
    */
    document_folders lenient_folders(const json& j)
    {
        document_folders f;
        for (const std::string member : {"included_folders", "excluded_folders"})
        {
            if (!j.contains(member))
                continue;
            if (!j[member].is_array())
                throw std::runtime_error("the folders of the former policy hold " + member + " that is no list");
            for (const json& e : j[member].elements())
            {
                if (!e.is_string())
                    throw std::runtime_error("the folders of the former policy hold " + member + " that are no paths");
                (member == "included_folders" ? f.included_folders : f.excluded_folders).push_back(e.as_string());
            }
        }
        if (j.contains("import_folder") && !j["import_folder"].is_string())
            throw std::runtime_error("the folders of the former policy hold an import folder that is no path");
        f.import_folder = j["import_folder"].as_string();
        return f;
    }

    /*
        A change that the account of a client makes only with the consent of an administrator (D20): its reply says
        so ("administrator"), and the window stages the change for the elevated program of the component.
    */
    class needs_administrator : public std::runtime_error
    {
    public:
        explicit needs_administrator(const std::string& what) : std::runtime_error(what) {}
    };

    struct settings_file
    {
        bool enabled = false;
        resource_settings resources;
        std::string workspace;
        relay_settings relay;   // the address of the relay and the grant of its operator for a master
        local_policy policy;    // the documents the subscriptions may use
        std::string accelerator = "auto";   // the engine of the worker (accelerator_choice())
        // Whether the documents of the subscription are collected in the background (0.11.0), on by default.
        bool collection = true;
        /*
            The folders of the accounts (D20): by the SID of each, the folders its window saved, which the inventory
            of the console session takes for its account; max_accounts at most, each kept as the file holds it and
            read when it serves (folders_of()), so that an entry out of its form reads nothing rather than the profile.
        */
        json accounts = json::object();
        /*
            The folders the policy of an earlier delivery held, which an administrator saved for the computer: those
            of every account that saved none of its own, as they were before D20.
        */
        json former = json();
        /*
            The configuration of the students that the master this computer follows gives (0.14.0): whether the
            computer follows it, which its administrator decides, on by default; the revision applied last with its
            configuration and the time it was applied ({"revision", "configuration", "applied_at"}, null before one);
            and the accounts that saved folders of their own since, which read those rather than the folders of the
            configuration until the next revision.
        */
        bool managed_follow = true;
        json managed = json();
        json managed_own = json::array();
        /*
            Whether the settings were read: false when a file exists that could not be read whole, or that SYSTEM or
            the administrators did not write, the defaults applying then; no account saves its folders over those
            defaults until a change of an administrator wrote the settings.
        */
        bool loaded = true;
        /*
            Whether the file was written before 0.9.0 (no defaults_version 2): its thresholds that still held the
            defaults of that time took those of now (raise_former_defaults()), and so did a size of document of
            64 MB, the former default, which became 25 MB; the service writes the settings again once.
        */
        bool raised = false;

        // The settings of the file at path, the activity of a file without one taking defaults (host_defaults()).
        static settings_file load(const std::string& path, const resource_settings& defaults,
            const host_profile& profile)
        {
            settings_file s;
            s.resources = defaults;
            std::string text;
            // Settings that SYSTEM or the administrators did not write are not those of this computer.
            if (!file_exists(path)) return s;
            if (!owned_by_system(path))
            {
                log_error("settings: the file does not belong to SYSTEM or the administrators; the defaults apply");
                s.loaded = false;
                return s;
            }
            // The folders of the accounts take 64 KiB each at most, a request of the window bounding them.
            if (!read_file(path, text, 4 << 20))
            {
                log_error("settings: the file cannot be read; the defaults apply");
                s.loaded = false;
                return s;
            }
            const json j = json::parse_or_null(text);
            if (!j.is_object())
            {
                log_error("settings: the file holds no object of JSON; the defaults apply");
                s.loaded = false;
                return s;
            }
            try
            {
                s.enabled = j["enabled"].as_bool();
                s.collection = j["collection"].as_bool(true);
                if (j.contains("resources")) s.resources = resource_settings::from_json(j["resources"]);
                s.workspace = j["workspace"].as_string();
                if (j.contains("relay")) s.relay = relay_settings::from_json(j["relay"]);
                if (j.contains("policy"))
                {
                    document_folders old;
                    s.policy = local_policy::from_json(j["policy"], "policy", &old);
                    if (!old.empty())
                        s.former = former_form(old).to_json();
                }
                // Folders of the accounts that cannot be read are no settings of this computer: the defaults apply,
                // which turn the component off, rather than the profiles of the accounts.
                if (j.contains("former_folders"))
                {
                    if (!j["former_folders"].is_object())
                        throw std::runtime_error("the folders of the former policy are no object");
                    s.former = former_form(lenient_folders(j["former_folders"])).to_json();
                }
                if (j.contains("accounts") && !j["accounts"].is_object())
                    throw std::runtime_error("the folders of the accounts are no object");
                // The folders of each account as the file holds them, read when they serve (folders_of()).
                for (const auto& kv : j["accounts"].items())
                {
                    if (!sid_form(kv.first) || s.accounts.size() >= max_accounts)
                    {
                        log_error("settings: an account out of its form, or beyond " + std::to_string(max_accounts) +
                            " accounts, is left out");
                        continue;
                    }
                    s.accounts[kv.first] = kv.second;
                }
                /*
                    The configuration of the students as the service applied it, with the identity of the master that
                    gave it (0.14.0): one out of its form is applied again from what the host keeps, the folders of
                    the accounts reading their own meanwhile.
                */
                s.managed_follow = j["managed_follow"].as_bool(true);
                if (j.contains("managed"))
                {
                    try
                    {
                        const json& m = j["managed"];
                        strict_object o(m, "managed", 4);
                        o.hex("identity", 32);
                        o.integer("revision", 1, 1LL << 53);
                        managed_configuration::from_json(o.raw("configuration"));
                        o.integer("applied_at", 0, 1LL << 40);
                        o.done();
                        s.managed = m;
                        for (const json& sid : j["managed_own"].elements())
                            if (sid.is_string() && sid_form(sid.as_string()) && s.managed_own.size() < max_accounts)
                                s.managed_own.push_back(sid);
                    }
                    catch (const std::exception&)
                    {
                        log_error("settings: the configuration of the master applied last is out of its form; it is "
                            "applied again");
                        s.managed = json();
                    }
                }
                // An accelerator out of the choices leaves the automatic one, and the rest of the settings in place.
                if (j.contains("accelerator") && accelerator_choice(j["accelerator"].as_string()))
                    s.accelerator = j["accelerator"].as_string();
                else if (j.contains("accelerator"))
                    log_error("settings: an accelerator out of auto, cpu, cpu-avx2, cuda and openvino; the automatic "
                        "one applies");
                // The defaults of a computer of heavy computation (0.9.0) replace those of a former version.
                if (j["defaults_version"].as_int(1) < 2)
                {
                    s.resources = raise_former_defaults(s.resources, profile);
                    if (s.policy.max_file_mb == 64)
                        s.policy.max_file_mb = 25;
                    s.raised = true;
                }
            }
            catch (const std::exception& e)
            {
                log_error("settings: " + std::string(e.what()) + "; the defaults apply");
                s = settings_file();
                s.resources = defaults;
                s.loaded = false;
            }
            return s;
        }

        // Writes the settings, which then hold what the service holds: an account saves its folders over them.
        bool save(const std::string& path)
        {
            json j = json::object();
            j["enabled"] = enabled;
            j["resources"] = resources.to_json();
            j["workspace"] = workspace;
            j["relay"] = relay.to_json();
            j["policy"] = policy.to_json();
            j["accelerator"] = accelerator;
            j["collection"] = collection;
            j["accounts"] = accounts;
            // The defaults the thresholds took (0.9.0): those of a former version are raised once at the next start.
            j["defaults_version"] = 2LL;
            if (former.is_object())
                j["former_folders"] = former;
            j["managed_follow"] = managed_follow;
            if (managed.is_object())
            {
                j["managed"] = managed;
                j["managed_own"] = managed_own;
            }
            if (!write_file_restricted(path, j.dump()))
                return false;
            loaded = true;
            return true;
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
            json grant = json::object();
            grant["installation"] = g.installation;
            grant["relay"] = g.relay;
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

    /*
        Why the master of this computer cannot create a session on the relay of the settings with the grant entered
        (0.9.0), "" when it can as far as this computer knows (grant_problem()): a grant out of its form, for another
        relay or another installation, not valid yet, or expired. With no grant entered, the relay says whether it
        needs one (require_grant of its settings), and a session it refuses for that goes whole
        (training_host::publish_master()). The relay checks the rest, the signature and the sessions open under the
        grant.
    */
    std::string grant_refusal(const relay_settings& relay, const std::string& installation, int64_t now)
    {
        if (relay.grant.empty())
            return std::string();
        const std::string p = grant_problem(relay.grant, installation, relay.relay_name(), now);
        if (p.empty())
            return std::string();
        if (p == "form")
            return "the grant of the operator entered is not in its form";
        if (p == "signature")
            return "the grant of the operator entered is not signed by the key this component knows";
        if (p == "relay")
            return "the grant of the operator entered is for another relay";
        if (p == "installation")
            return "the grant of the operator entered is for another installation";
        if (p == "not_yet")
            return "the grant of the operator entered is not valid yet";
        return "the grant of the operator entered expired";
    }

    /*
        The secrets of the roles, sealed by DPAPI for the account of the service, LocalSystem: no other account opens
        them, and they stay on this computer. A secret sealed with an entropy opens with that entropy alone (D18).
    */
    std::string dpapi_seal_with(const std::string& plain, const std::string& entropy)
    {
        DATA_BLOB in = {static_cast<DWORD>(plain.size()), reinterpret_cast<BYTE*>(const_cast<char*>(plain.data()))};
        DATA_BLOB extra = {static_cast<DWORD>(entropy.size()),
            reinterpret_cast<BYTE*>(const_cast<char*>(entropy.data()))};
        DATA_BLOB out = {};
        if (!CryptProtectData(&in, L"albireo-training", entropy.empty() ? nullptr : &extra, nullptr, nullptr,
                CRYPTPROTECT_UI_FORBIDDEN, &out))
            throw std::runtime_error("DPAPI refused to seal (error " + std::to_string(GetLastError()) + ")");
        std::string sealed(reinterpret_cast<const char*>(out.pbData), out.cbData);
        LocalFree(out.pbData);
        return sealed;
    }

    std::string dpapi_open_with(const std::string& sealed, const std::string& entropy)
    {
        DATA_BLOB in = {static_cast<DWORD>(sealed.size()), reinterpret_cast<BYTE*>(const_cast<char*>(sealed.data()))};
        DATA_BLOB extra = {static_cast<DWORD>(entropy.size()),
            reinterpret_cast<BYTE*>(const_cast<char*>(entropy.data()))};
        DATA_BLOB out = {};
        if (!CryptUnprotectData(&in, nullptr, entropy.empty() ? nullptr : &extra, nullptr, nullptr,
                CRYPTPROTECT_UI_FORBIDDEN, &out))
            throw std::runtime_error("DPAPI refused to open a secret (error " + std::to_string(GetLastError()) + ")");
        std::string plain(reinterpret_cast<const char*>(out.pbData), out.cbData);
        SecureZeroMemory(out.pbData, out.cbData);
        LocalFree(out.pbData);
        return plain;
    }

    std::string dpapi_seal(const std::string& plain)
    {
        return dpapi_seal_with(plain, std::string());
    }

    std::string dpapi_open(const std::string& sealed)
    {
        return dpapi_open_with(sealed, std::string());
    }

    // The store of the dialogues of the generation of the master, sealed by DPAPI whatever the name of each file.
    std::string store_seal(const std::string&, const std::string& bytes)
    {
        return dpapi_seal(bytes);
    }

    std::string store_open(const std::string&, const std::string& sealed)
    {
        return dpapi_open(sealed);
    }

    /*
        The store of the pairs of preference of the generation of the master (D18), sealed under an entropy of its
        own: a batch of dialogues does not open as a batch of pairs, nor a batch of pairs as dialogues.
    */
    const char* const pairs_entropy = "albireo-training preferences";

    /*
        The area of the workspace where the data of a master is read (master_data()): 32 hexadecimal digits, as the
        workspace names its areas, the first ones of the SHA-256 of "albireo-training master data", which no session
        draws but by one chance in 2^128.
    */
    const char* const master_data_area = "eda9245f4ba9ba94d7a409d05b2dece7";

    /*
        The account a request of a session or a version of a master acts for while the host serves it on this thread
        (D21): the account that staged its change, or the client of the pipe. The reading of its data folder checks
        that the console session is that account (master_data()), and the export it takes up is read with the
        identity its window lent when it staged it (token), or by the service without one.
    */
    struct acting_account
    {
        std::string sid;
        HANDLE token = nullptr;
    };
    thread_local const acting_account* acting = nullptr;
    void as_client(HANDLE pipe, HANDLE stager, const std::function<void()>& act);

    /*
        The folders of an account and others the service names (own), under the long names of their folders as the
        collector lists them with the token of the account (collector_client::long_paths(), D20): a folder named
        through a short name (8.3) is a root, an exclusion or the import folder under the names the walk meets. The
        service itself never lists them, so that an account learns no name it could not list and Windows follows no
        link of its own for the service. Returns the folders the account excludes, and its import folder, that hold
        the shape of a short name below a folder the collector could not list (hold_unsure_roots()).
    */
    std::vector<std::string> long_names(collector_client& collector, document_folders& folders,
        std::vector<std::string>& own)
    {
        std::vector<std::string> paths = folders.included_folders;
        paths.insert(paths.end(), folders.excluded_folders.begin(), folders.excluded_folders.end());
        if (!folders.import_folder.empty())
            paths.push_back(folders.import_folder);
        paths.insert(paths.end(), own.begin(), own.end());
        std::vector<bool> unlisted;
        const std::vector<std::string> longer = collector.long_paths(paths, &unlisted);
        std::vector<std::string> unsure;
        size_t k = 0;
        for (std::string& f : folders.included_folders)
            f = longer[k++];
        for (std::string& f : folders.excluded_folders)
        {
            f = longer[k];
            if (unlisted[k++] && holds_short_name(f))
                unsure.push_back(f);
        }
        if (!folders.import_folder.empty())
        {
            folders.import_folder = longer[k];
            if (unlisted[k++] && holds_short_name(folders.import_folder))
                unsure.push_back(folders.import_folder);
        }
        for (std::string& f : own)
            f = longer[k++];
        return unsure;
    }

    /*
        The roots of an inventory that a folder the account excludes, or its import folder, may meet while it keeps a
        short name (8.3) its collector could not write out, a folder above it that the account cannot list (unsure,
        long_names(), D20): each such root is excluded whole, so that no document enters the corpus under a name its
        exclusion does not match, and the documents the root held leave the corpus. Returns how many roots are left
        unread.
    */
    size_t hold_unsure_roots(inventory_scope& scope, const std::vector<std::string>& unsure)
    {
        size_t held = 0;
        const std::vector<std::string> roots = scope.roots;
        for (const std::string& root : roots)
            for (const std::string& u : unsure)
                if (may_meet(u, root))
                {
                    scope.excluded.push_back(root);
                    ++held;
                    break;
                }
        return held;
    }

    std::string pairs_seal(const std::string&, const std::string& bytes)
    {
        return dpapi_seal_with(bytes, pairs_entropy);
    }

    std::string pairs_open(const std::string&, const std::string& sealed)
    {
        return dpapi_open_with(sealed, pairs_entropy);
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

    /*
        The processor time of the service of Albireo, whose engine answers in its own process: charged to the
        student of this computer while it holds a teacher, as its own work, so that the protection does not take
        the questions of the student for a load of other programs. 0 while the service is not found, looked for
        again every half minute. Its process is also left out of the use of the cards by other programs while the
        student or the master of this computer generates with it.
    */
    class albireo_process_time
    {
    public:
        albireo_process_time() = default;
        albireo_process_time(const albireo_process_time&) = delete;
        albireo_process_time& operator=(const albireo_process_time&) = delete;
        ~albireo_process_time()
        {
            if (process_)
                CloseHandle(process_);
        }

        // In units of 100 ns; now in seconds.
        unsigned long long read(double now)
        {
            if (!process_ && now - looked_ >= 30)
                open(now);
            if (!process_)
                return 0;
            FILETIME created, ended, kernel, user;
            DWORD code = 0;
            if (GetExitCodeProcess(process_, &code) && code == STILL_ACTIVE &&
                    GetProcessTimes(process_, &created, &ended, &kernel, &user))
                return time_of(kernel) + time_of(user);
            CloseHandle(process_);
            process_ = nullptr;
            return 0;
        }

        // The identifier of the process of Albireo found by the last read(), 0 without it.
        unsigned long process_id() const { return process_ ? GetProcessId(process_) : 0; }

    private:
        static unsigned long long time_of(const FILETIME& t)
        {
            return (static_cast<unsigned long long>(t.dwHighDateTime) << 32) | t.dwLowDateTime;
        }

        void open(double now)
        {
            looked_ = now;
            SC_HANDLE manager = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
            if (!manager)
                return;
            SC_HANDLE albireo = OpenServiceW(manager, L"Albireo", SERVICE_QUERY_STATUS);
            if (albireo)
            {
                SERVICE_STATUS_PROCESS status = {};
                DWORD needed = 0;
                if (QueryServiceStatusEx(albireo, SC_STATUS_PROCESS_INFO, reinterpret_cast<LPBYTE>(&status),
                        sizeof(status), &needed) && status.dwCurrentState == SERVICE_RUNNING && status.dwProcessId)
                    process_ = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, status.dwProcessId);
                CloseServiceHandle(albireo);
            }
            CloseServiceHandle(manager);
        }

        HANDLE process_ = nullptr;
        double looked_ = -1e9;
    };

    /*
        Whether the folders on the path of folder, from the first under its drive root to its parent, exist and only
        SYSTEM and the administrators change them: no other account can rename one of them and put a folder of its
        own in the place of the next.
    */
    bool parents_admin_only(const std::string& folder)
    {
        std::wstring full(32768, L'\0');
        const DWORD n = GetFullPathNameW(widen(folder).c_str(), static_cast<DWORD>(full.size()), &full[0], nullptr);
        if (n == 0 || n >= full.size())
            return false;
        full.resize(n);
        for (size_t at = 3; at < full.size(); ++at)
            if (full[at] == L'\\' && !folder_admin_only(narrow(full.substr(0, at))))
                return false;
        return true;
    }

    /*
        A folder of the service made with the owner and the permissions that secure_folder() gives, or found owned
        by SYSTEM or the administrators, a link of theirs to a folder of theirs included: a folder that another
        account made, which secure_folder() would take over while it is empty, is refused, since a handle its maker
        opened beforehand would keep its rights over it. Its parent must exist; with weigh_parents, the folders on
        its path must be changed by SYSTEM and the administrators alone before a new one is made in them, which
        the root of a workspace a setting names needs and the data folder under ProgramData does not. The data
        folder and the root of the workspace go through it before secure_folder(), whatever the shared layer does
        for Albireo and Pseudalis.
    */
    bool claim_owned_folder(const std::string& folder, bool weigh_parents, std::string& error)
    {
        for (int attempt = 0; attempt < 4; ++attempt)
        {
            if (dir_exists(folder) || is_link(folder) || file_exists(folder))
            {
                if (dir_exists(folder) && owned_by_system(folder) && owned_by_system(final_path(folder)))
                    return true;
                error = folder + " was made by another account than SYSTEM and the administrators: delete it, then "
                    "start the service again";
                return false;
            }
            if (!dir_exists(parent_path(folder)) || (weigh_parents && !parents_admin_only(folder)))
            {
                error = "the folders that would hold " + folder + " must exist and be changed by SYSTEM and the "
                    "administrators only: make the folder with the installer of the component";
                return false;
            }
            PSECURITY_DESCRIPTOR sd = nullptr;
            if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(
                    L"O:BAD:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;0x1200a9;;;BU)", SDDL_REVISION_1, &sd, nullptr))
            {
                error = "cannot create " + folder;
                return false;
            }
            SECURITY_ATTRIBUTES sa = {sizeof(sa), sd, FALSE};
            const bool made = CreateDirectoryW(widen(folder).c_str(), &sa) != 0;
            const DWORD e = GetLastError();
            LocalFree(sd);
            if (made)
                return true;
            // Made meanwhile: weighed again as a folder already there.
            if (e != ERROR_ALREADY_EXISTS)
            {
                error = "cannot create " + folder + " (error " + std::to_string(e) + ")";
                return false;
            }
        }
        error = folder + " is made again by another account";
        return false;
    }

    /*
        The requests to Pseudalis of the purges of a host (0.10.0): each purge holds a cancellable of its own while it
        runs, whatever its thread, so that cancel() ends them all; a purge that starts after cancel() fails at once.
    */
    class purge_requests
    {
    public:
        std::shared_ptr<albireo::cancellable> open()
        {
            const std::shared_ptr<albireo::cancellable> c = std::make_shared<albireo::cancellable>();
            std::lock_guard<std::mutex> lock(m_);
            if (cancelled_)
                c->cancel();
            live_.insert(c);
            return c;
        }
        void close(const std::shared_ptr<albireo::cancellable>& c)
        {
            std::lock_guard<std::mutex> lock(m_);
            live_.erase(c);
        }
        void cancel()
        {
            std::vector<std::shared_ptr<albireo::cancellable>> all;
            {
                std::lock_guard<std::mutex> lock(m_);
                cancelled_ = true;
                all.assign(live_.begin(), live_.end());
            }
            for (const std::shared_ptr<albireo::cancellable>& c : all)
                c->cancel();
        }
    private:
        std::mutex m_;
        bool cancelled_ = false;
        std::set<std::shared_ptr<albireo::cancellable>> live_;
    };

    class training_service
    {
    public:
        training_service() : folder_(data_folder())
        {
            secure_ = claim_owned_folder(folder_, false, secure_error_) && secure_folder(folder_, secure_error_, true);
            // The activity of a computer whose settings hold none takes its values from the computer (D16).
            profile_ = win::read_host_profile(widen(folder_));
            defaults_ = host_defaults(profile_);
            settings_.resources = defaults_;
            if (secure_)
                settings_ = settings_file::load(join_path(folder_, "settings.json"), defaults_, profile_);
            // Written again once, so that a later change of a threshold to a former default stays (0.9.0).
            if (secure_ && settings_.raised && settings_.loaded)
            {
                settings_.raised = false;
                defaults_raised_ = settings_.save(join_path(folder_, "settings.json"));
            }
            relay_status_ = relay_status(settings_.relay);
            // The requests of the student reach the worker of the moment through its pipe, whose writers
            // take turns.
            client_.reset(new worker_client([this](const std::vector<std::string>& frames) {
                std::lock_guard<std::mutex> lock(worker_send_m_);
                if (!worker_channel_)
                    return false;
                for (const std::string& f : frames)
                    if (!worker_channel_->send(f))
                        return false;
                return true;
            }, [this](const std::vector<std::string>& frames) {
                // A cancellation never waits for a writer of the pipe: it leaves after that writing (0.10.0).
                std::unique_lock<std::mutex> lock(worker_send_m_, std::try_to_lock);
                if (!lock.owns_lock() || !worker_channel_)
                    return false;
                for (const std::string& f : frames)
                    if (!worker_channel_->send(f))
                        return false;
                return true;
            }));
        }

        void run(std::atomic<bool>& stop);
        // The service was started by an installer of the component (--after-setup): it installs no update at its start.
        void started_by_setup() { after_setup_ = true; }
        json selftest();
        bool secure() const { return secure_; }
        // A logon, an unlock or a connection to a session: an input at once.
        void session_event() { session_event_at_ = now(); }
        // A resume of the computer, which Windows also makes of a start under its fast startup.
        void resume_event() { resumed_ = true; }

    private:
        double now() const
        {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
        }
        void agent_server(std::atomic<bool>& stop);
        void agent_connection(HANDLE pipe);
        void ui_server(std::atomic<bool>& stop);
        void ui_connection(HANDLE pipe, unsigned long session, unsigned long long connected);
        /*
            The client of the pipe: whether it runs elevated as an administrator, the SID of its account (empty when its
            token cannot be read) and its logon session.
        */
        struct client_rights
        {
            bool elevated = false;
            /*
                An administrator of the computer, elevated or not, at the medium level of integrity at least
                (0.10.0): its window makes the changes that keep the documents and the trust of this computer on it
                without the prompt of Windows (keeps_on_computer()).
            */
            bool administrator = false;
            std::string sid;
            unsigned long session = 0xFFFFFFFFul;
            // When the client connected, in units of 100 ns since 1601 (GetSystemTimeAsFileTime()), which its process
            // was created before (client_runs_installed_program(), D21).
            unsigned long long connected = 0;
        };
        json answer(const json& request, const client_rights& rights, HANDLE pipe);
        /*
            The changes the window of an account stages for an administrator (D20): the window builds the requests of
            an action that needs the rights of an administrator (staged_actions()) and stages them under a name drawn
            here; the program of the component, elevated through the prompt of Windows in the session of Windows of
            that window (D21), takes them (staged_take), checks them and begins them at once (staged_begin, D21),
            sends them and gives their replies back (staged_done), which the window of the account reads
            (staged_outcome). A change waits 10 minutes to be taken, begins within 11 minutes of its take and is kept
            12, ends within 75 minutes of its beginning, longer than its window waits, and its outcome waits 10
            minutes to be read; 32 at most, 4 of an account that have not ended. An export or a new session keeps the
            identity of the window that staged it (stager) until its change ends, as which the files of the export are
            written and the export a session takes up is read (D21): the administrator who accepts the prompt lends the
            rights of the service to the change, which reaches no file that account could not reach.
        */
        struct staged_change
        {
            std::string sid, account, action;
            unsigned long session = 0xFFFFFFFFul;
            json requests;
            double created = 0, taken_at = -1, begun_at = -1, done_at = -1;
            json outcome;
            std::shared_ptr<void> stager;
            // The process of the window that staged it, and the elevated program that took it, each by its
            // identifier and its time of creation (0.10.0).
            unsigned long window_pid = 0, program_pid = 0;
            unsigned long long window_created = 0, program_created = 0;
            // Whether the period of its window held when it was staged, whose program alone takes it then; a change
            // staged without a period goes to the program the prompt of Windows starts (0.10.0).
            bool by_period = false;
        };
        json stage_request(const std::string& type, const json& request, const client_rights& rights, HANDLE pipe);
        /*
            The account that staged the change id (D21), which the elevated program of the component names in the
            requests of an export, of a session or a version of a master and of a generation, once it began that
            change: its SID, and the identity its window lent when it staged an export or a session, as which the
            service writes the export and reads the export a session takes up. Throws when id names no change of one
            of actions begun and not ended.
        */
        struct staged_account
        {
            std::string sid;
            std::shared_ptr<void> token;
        };
        staged_account staged_actor(const std::string& id, const std::set<std::string>& actions);
        /*
            The folders of the account sid (D20), and where they come from: "managed" for those of the configuration
            of the students the computer follows (0.14.0), written with %USERPROFILE%, %DOCUMENTS% and %DESKTOP%,
            which an inventory writes out for the account, while the account saved none of its own since the revision
            applied; "own" for those it saved, "former" for those of the policy of an earlier delivery when it saved
            none, "profile" for none (its profile), "invalid" for folders out of their form, which read nothing, and
            "unknown" for an account that could not be read. The caller holds m_.
        */
        std::string folders_of(const std::string& sid, document_folders& folders);
        // The folders of the configuration of the students that sid reads now, false when it reads others; the caller
        // holds m_ (0.14.0).
        bool managed_folders(const std::string& sid, document_folders& folders);
        /*
            The installation of a student its master prepared (0.14.0), which the installer put in the data folder:
            read_student_setup_file() checks the file before the host starts; take_student_setup() makes the host
            follow that master, gives the settings its relay and turns the computation on, then removes the file, the
            roles starting again on another relay. A file refused is kept as albireo-training-student.refused.json,
            and logged (refuse_student_setup()).
        */
        bool read_student_setup_file(student_setup& setup);
        void refuse_student_setup(const std::string& why);
        void take_student_setup(training_host& h, const student_setup& setup);
        // Whether the configuration of the master gives folders, which the accounts read until they save their own.
        bool managed_gives_folders(document_folders* folders);
        // The known folders of the account of a window, from the cache or read as its client (0.14.0).
        known_folders account_known(const std::string& sid, HANDLE pipe);
        /*
            The configuration of the students that the master of this computer gives (0.14.0), on the thread of the
            ticks of the student: each new revision applied once while the administrator lets the computer follow its
            master, through the paths of a policy, of the activity, of the collection and of the availability saved
            on the computer, and what the computer holds otherwise told to its master.
        */
        void follow_managed(training_host& h);
        void apply_managed(training_host& h, const json& received);
        // What the configuration of the students stands at on this computer, for the reports of the student (0.14.0).
        json managed_state(training_host& h, const json& received);
        // The configuration of the students this master gives, from the settings of this computer (managed_save).
        managed_configuration managed_from_settings(const std::set<std::string>& parts);
        // The SID of the user of the console session, empty when no user is logged on there.
        std::string console_sid();
        // The folders of an account saved from its window (request "account_folders").
        json save_folders(const json& request, const client_rights& rights);
        /*
            Whether an installer of the component runs: one holds the mutex of the installations, or waits for it
            (windows/setup_lock.h), or the progress it writes in the data folder (setup-progress.json) names a
            process created at the time it names that still runs. A progress that an installer left behind, ended or
            killed, goes.
        */
        bool installer_runs();
        json uninstall_purge();
        void readings_of_sessions(host_readings& r);
        void probe_albireo(host_readings& r);
        void albireo_prober(std::atomic<bool>& stop);
        void manage_worker(const protection_decision& d);
        bool start_worker(std::string& error);
        void stop_worker(bool now);
        void read_worker(channel* ch);
        std::string workspace_folder();
        // A slot for a connection of an agent or of a window, of the logon session of its client (0.2.0).
        bool connection_slot(HANDLE pipe, bool agent, unsigned long& session);
        void release_slot(bool agent, unsigned long session);
        void open_workspace(const std::string& folder);
        /*
            A host of the settings; serial, when given, receives the count of the policies saved it was made after,
            and purges the requests to Pseudalis of its purges, which stop_host() cancels (0.10.0).
        */
        std::shared_ptr<training_host> make_host(unsigned long long* serial = nullptr,
            std::shared_ptr<purge_requests>* purges = nullptr);
        void start_host();
        std::string start_failure_;            // the last failure of start_host(), logged once
        void stop_host();
        void roles_loop(std::atomic<bool>& stop);
        /*
            The two threads of the ticks of the host (0.10.0): tick_student() and tick_master() each on a thread of
            its own, every two seconds or at once when woken (wake_roles()), each bound to a stop scope that ends its
            requests to the relay when the roles stop; the loop of the roles keeps the switch, the restarts, the
            inventory and the reading of the roles, and asks the relay nothing. Started and stopped by the thread of
            the loop alone: start_ticks() starts those that do not run, stop_ticks() ends both and waits for them.
        */
        struct tick_thread
        {
            std::thread t;
            stop_scope scope;
            std::atomic<bool> ending{false};
            HANDLE wake = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        };
        tick_thread ticks_[2];
        void start_ticks(const std::shared_ptr<training_host>& h);
        // Tells both threads to end, their requests to the relay ended, without waiting for them.
        void signal_ticks();
        void stop_ticks();
        /*
            The pause of the loop of the roles between two looks: two seconds, less when a request changed what the
            roles do (wake_roles()) or when the service stops (0.10.0), which waits on its stop event.
        */
        void roles_pause();
        void wake_roles();
        void corpus_inventory(std::shared_ptr<training_host> host);
        /*
            Starts the collector of the console session, confined, and gives the profile of its account and its SID,
            with the known folders of the account (its documents and its desktop, 0.14.0) when known is given.
        */
        bool start_collector(win::job& j, win::confined_process& p, std::string& profile, std::string& sid,
            std::string& error, known_folders* known = nullptr);
        /*
            The folders of the account of the console session for an inventory (D20): the folders of the configuration
            of the students, its own, the former ones of the policy when it saved none, none for its profile; false
            when its SID could not be read or its folders are out of their form, the inventory then reading nothing.
            source, when given, receives where they come from (folders_of()).
        */
        bool console_folders(const std::string& sid, document_folders& folders, std::string* source = nullptr);
        // The known folders of the accounts of the windows, read once in ten minutes at most (0.14.0).
        std::map<std::string, std::pair<known_folders, double>> known_of_;
        // The folders of the configuration applied, parsed once per revision (managed_gives_folders()), under m_.
        std::string managed_parsed_for_;
        bool managed_parsed_folders_ = false;
        document_folders managed_parsed_;
        // On the thread of the ticks: a revision that does not apply, and when one whose settings could not be
        // written is applied again.
        std::string managed_refused_;
        double managed_retry_at_ = 0;
        // When the thread of the ticks last looked for the file of the installation of a student, and whether it
        // could not read it then.
        double setup_looked_at_ = 0;
        bool setup_unread_ = false;
        // The SHA-256 of the file read last and of the file taken last while the service runs, hexadecimal.
        std::string setup_text_, setup_taken_;
        /*
            The folders of the configuration of the students that read nothing at the last inventory (0.14.0): the
            ranks of its included folders that could not be written out or whose walk reads nothing, and whether its
            import folder does; under m_.
        */
        std::vector<size_t> managed_unread_;
        bool managed_import_unread_ = false;
        /*
            When the state of the configuration was last weighed for the host, 0 weighing it at the next tick; written
            by the thread of the ticks and by a request that turns the switch.
        */
        std::atomic<double> managed_weighed_at_{0};
        /*
            The documents of a folder of this computer for a session of its master (host_services), which the
            collector of the console session reads as its account: chooser, the account that chose the folder, must
            be that account (D21).
        */
        // stopped, when given, ends the reading as a stop of the roles does (the stop of a generation, 0.10.0).
        std::vector<std::string> master_data(const std::string& folder, const std::string& chooser,
            const std::function<bool()>& stopped = std::function<bool()>());
        // Ends the reading of the data of a master under way and waits for it, a minute at most; stop_master_data()
        // also refuses every reading until the roles start again.
        void end_master_data();
        void stop_master_data();
        static json roles_status(training_host& host);
        json role_request(const std::string& type, const json& request, const client_rights& rights, HANDLE pipe);
        /*
            The events of the roles that the journal keeps (0.10.0): a page of them for the window ("journal", read
            as the status is), the newest first, or their removal ("journal_purge", a change of an administrator),
            which the event that opens the new list tells with the account that asked for it.
        */
        json journal_request(const std::string& type, const json& request, const client_rights& rights);
        bool send_control(const json& m);
        std::shared_ptr<training_host> host();

        std::string folder_;
        bool secure_ = false;
        std::string secure_error_;
        host_profile profile_;                  // what the defaults of the activity take from this computer
        resource_settings defaults_;            // those defaults (host_defaults())
        bool defaults_raised_ = false;          // the settings of a former version took them at this start (0.9.0)
        std::atomic<double> session_event_at_{-100};
        /*
            The connections at once (0.2.0): 16 of the agents and 32 of the windows, each logon session holding 2
            of the agents and 8 of the windows at most, so that the connections an account holds open shut out
            neither the other sessions nor the other pipe.
        */
        std::mutex slots_m_;
        int agent_connections_ = 0, window_connections_ = 0;
        std::map<unsigned long, int> agent_sessions_, window_sessions_;
        std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
        std::mutex m_;
        settings_file settings_;
        // Under m_: when each account last saved its folders, and when a save last asked for an inventory (D20).
        std::map<std::string, double> folders_saved_at_;
        double folders_asked_at_ = -1e9;
        double folders_ask_due_ = 0;            // a pass asked by a save within ten seconds of the last one
        static constexpr double folders_ask_seconds = 10;
        // What the folders of the account sid are now (folders_of()), which a change staged for it names. The caller
        // holds m_.
        std::string folders_base(const std::string& sid);
        std::mutex staged_m_;
        std::map<std::string, staged_change> staged_;
        /*
            A period of administration (0.10.0): the elevated program of the component that sent the first change of
            a window keeps running and sends the later changes that window stages, each confirmed by the
            administrator in a dialog of that program, without another prompt of Windows. One period by session of
            Windows, under staged_m_: it belongs to the account and to the process of the window that staged its first
            change, and to the elevated program of the same account that opened it. It ends fifteen minutes after
            it opened, at the end of that window or of that program, at a lock, a logoff or a disconnection of its
            session of Windows, when the window asks for it, and when the service stops.
        */
        struct admin_period
        {
            std::string sid;
            unsigned long window_pid = 0, program_pid = 0;
            unsigned long long window_created = 0, program_created = 0;
            double opened = 0, until = 0;
        };
        std::map<unsigned long, admin_period> periods_;
        // A change staged, a period ended, the service stopping: what a program that waits for the next change hears.
        std::condition_variable staged_cv_;
        json period_request(const std::string& type, const json& request, const client_rights& rights, HANDLE pipe);
        // Whether the period of the session still holds, its window and its program running; the caller holds
        // staged_m_, and a period that no longer holds goes.
        bool period_holds(unsigned long session, double t);
    public:
        // The session of Windows locked, logged off or disconnected: its period of administration ends (0.10.0).
        void session_left(unsigned long session);
    private:
        std::map<DWORD, agent_report> agents_;
        /*
            The status by revision (0.10.0, common/status_parts.h), under m_: each pass of the protection keeps the live
            members apart from the settled part, whose revision moves when the settled part changes or when the roles
            or the models of Albireo moved (their serials, which the threads that read them move on a change); an
            answer is put together on demand from these, the roles and the models. The epoch, drawn at each start of
            the service, makes the first reading of a window whole.
        */
        status_revisions status_{to_hex(random_bytes(8))};
        unsigned long long roles_serial_ = 0, models_serial_ = 0;
        json relay_status_ = json::object();   // what the window shows of the access to the relay
        bool settings_changed_ = false;
        std::unique_ptr<win::job> job_;
        std::unique_ptr<win::worker_desktop> desktop_;
        win::confined_process worker_;
        std::shared_ptr<channel> worker_channel_;
        std::mutex worker_send_m_;                 // the writers of the pipe of the worker take turns
        std::thread worker_reader_;
        // A real handle of the thread of the reader, which a stop cancels the read of when the worker does not end
        // (0.10.0); null before the thread takes it.
        std::atomic<void*> worker_reader_handle_{nullptr};
        std::atomic<int> journal_calls_{0};            // the requests of the journal under way (journal_request())
        std::atomic<bool> worker_reader_done_{true};   // the reader of the reports of the worker ended
        std::atomic<double> worker_heard_at_{-1};
        double worker_stop_at_ = -1;
        bool worker_paused_ = false;
        double worker_intensity_ = -1;             // the intensity the worker received last
        int applied_cap_ = -1;
        bool cap_ok_ = false;
        std::string start_problem_;                // the loop alone: why the last start of the worker failed
        /*
            The engines of the worker (core/engine_loader.h, D16, D17): the one the accelerator of the settings
            asks, then those of the processor; for "auto", the engine of a graphics processor of NVIDIA, then the
            most capable one the processor runs; the one a worker was started with and the one it reported. A device
            engine runs only on a computer that holds its device (device_present()). An engine the worker could not
            load, or with which it ended before its report, is set aside, the next one taking its place: for ten
            minutes when the cause may pass (the library could not be mapped or loaded, the memory lacked, on the
            device or for the session, the worker ended at its start, the file went), until the service starts
            again or the accelerator changes otherwise (a processor without its instructions, a device the worker
            cannot use, a runtime of the device that does not start, another build or interface). After its report
            the worker computed the data of the sessions, which may have taken it over: an instruction the processor
            refused then sets an engine compiled for AVX2 (cpu-avx2, cuda, openvino) aside for ten minutes, and the
            engine "cpu", whose SSE2 every x64 processor runs, never; a device that failed in a request (the code 4
            of the worker) sets its engine aside for ten minutes, for an hour when it failed so again without
            answering a request in between. With the engine "cpu" set aside as well, no worker starts.
            choose_engine(), engines_status(), set_engine_aside() and engine_set_aside() run under m_. The seconds
            before an engine set aside for a while is tried again go to retry, by variant, a member of the status that
            moves by itself (0.10.0).
        */
        std::string choose_engine();
        json engines_status(json& retry);
        bool device_present(const std::string& variant) const;
        // seconds below 0: until the service starts again or the accelerator changes.
        void set_engine_aside(const std::string& variant, const std::string& why, double seconds);
        bool engine_set_aside(const std::string& variant);
        std::string engine_started_;               // m_
        std::string engine_in_use_;                // m_, empty until the worker of the moment reported its engine
        long long engine_extended_ = 0;            // m_, the bytes of the card its extended memory manages (0.15.0)
        // m_: each engine set aside, why, and until when (seconds of now()), below 0 until a restart or a change
        std::map<std::string, std::pair<std::string, double>> engine_refused_;
        // m_: the device engines whose device failed in a request since the last answer one of them gave.
        std::map<std::string, int> device_failures_;
        /*
            m_: the workers that ended by themselves after their report, for another reason, since the last answer a
            worker gave; the loop alone: when the next worker may start (manage_worker()).
        */
        int worker_endings_ = 0;
        double worker_restart_at_ = -1;
        std::atomic<bool> engine_reported_{false};
        std::atomic<bool> engine_change_{false};   // the accelerator changed since the loop read it
        // The worker reported a refusal, or a second engine: the loop ends it at once.
        std::atomic<bool> worker_out_of_protocol_{false};
        // What the prober of Albireo found, outside the loop of 500 ms.
        bool albireo_present_ = false;
        double albireo_idle_ = -1;
        double albireo_checked_ = -100;
        // The generative models of Albireo as its web application shows them to every user, without their files.
        json albireo_models_ = json::array();
        // The roles: the worker client of the student, the generation of the worker of the moment, the
        // journal and the workspace of the sessions, the host of the roles and the corpora of Pseudalis.
        std::unique_ptr<worker_client> client_;
        std::atomic<unsigned long> generation_{1};
        std::unique_ptr<journal> journal_;
        std::unique_ptr<workspace> ws_;
        std::unique_ptr<pseudalis_corpora> pseudalis_;
        std::string workspace_problem_;         // why the workspace did not open at the start, guarded by m_
        std::string roles_problem_;             // why the roles do not start, while it lasts, guarded by m_ (0.10.0)
        std::string update_interrupted_;        // the version of an update cut before its end, by m_
        // Whether an update in place may still go back, putting the former journal back (update-plan.json).
        bool update_may_go_back();
        /*
            The version of an update in place cut before its end, empty for none: while its programs were replaced or
            put back, or once they were all in place and before its service answered, unless an installer runs now,
            which settles it.
        */
        std::string interrupted_update();
        // The host of the roles, started and stopped by the thread of the roles, which alone talks to the relay:
        // the loop of the protection never waits for the network. A request of the window holds a copy of it.
        std::mutex host_m_;
        std::shared_ptr<training_host> host_;
        std::shared_ptr<purge_requests> host_purges_;   // the purges of host_ (make_host()), under host_m_
        /*
            The storage of the roles (0.10.0): the free space of the volume and the reserve as the loop of the
            protection last read them, the budget of the workspace, and the state the loop of the roles computes
            every ten seconds (storage_state()), shown under storage and told to the host on a change.
        */
        std::atomic<double> disk_free_{-1}, disk_reserve_{0};
        std::atomic<long long> workspace_budget_{0};
        json storage_status_;                   // {state, used}, guarded by m_
        std::string storage_told_;              // what the host was told, by the thread of the roles alone
        std::string storage_last_;              // what the last reading gave, the base of its margin, likewise
        double storage_read_ = -1e9;            // when the thread of the roles last computed it
        json roles_;                            // what the thread of the roles last read, guarded by m_
        std::atomic<bool> student_active_{false};
        std::atomic<bool> computing_{false};    // what the protection last decided
        std::atomic<bool> restart_roles_{false};   // the address of the relay changed: the roles start again
        /*
            One request of the policy at a time, from its check to its application to the host, and the start of a
            host that takes a policy saved while it started (0.10.0); taken before m_ and the lock of the host.
            policy_serial_ counts the policies saved, under m_.
        */
        std::mutex policy_m_;
        unsigned long long policy_serial_ = 0;
        // Ends the pause of the loop of the roles (wake_roles()); the service object is never destroyed.
        HANDLE roles_wake_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        std::atomic<bool> uninstalling_{false};    // the roles end for the uninstallation: the loop leaves them
        std::atomic<bool> roles_parked_{false};    // the loop of the roles left them, its inventory ended
        std::atomic<bool> uninstall_busy_{false};  // an uninstallation runs: one at a time
        std::atomic<bool> service_stops_{false};   // run() is ending: nothing takes requests again
        /*
            When the waits of an uninstallation end (uninstall_purge(), 0.10.0), on the clock of now(): the requests to
            Albireo end then as at a stop (albireo_stops()), so that the service answers the installer within its
            bound. Far ahead outside an uninstallation.
        */
        std::atomic<double> uninstall_until_{1e300};
        bool albireo_stops() const { return service_stops_.load() || now() > uninstall_until_.load(); }
        /*
            The updates of the component, read from its feed two minutes after the start and every six hours, at once
            on update_check: a check that could not read the website comes again 15 minutes later, then after twice
            the wait before at each failure that follows, six hours at most. A version staged installs at the next
            start of the service, or while it runs at the first resume of the computer, or after a day, once the
            service could stop (staged_install_moment).
        */
        std::unique_ptr<training_updater> updater_;
        std::atomic<bool> update_check_asked_{false};
        std::atomic<bool> resumed_{false};      // the computer resumed since the loop last read it
        bool after_setup_ = false;   // an installer started the service (--after-setup): it installs no update
        double update_check_answered_ = -1e9;   // when update_check last asked the feed; m_ held
        // The job of the collector of the inventory under way, which a stop of the roles ends: a reading that the
        // volume of a document holds back then fails at once.
        std::mutex collector_m_;
        win::job* collector_job_ = nullptr;
        win::job* master_job_ = nullptr;               // the collector reading the data of a master
        // The requests to Pseudalis of the inventory and of the reading of the data of a master under way, which
        // the end of their collector cancels (0.10.0).
        albireo::cancellable* collector_cancel_ = nullptr;
        albireo::cancellable* master_cancel_ = nullptr;
        std::mutex master_data_m_;                     // one reading of the data of a master at a time
        std::mutex export_m_;                          // one export at a time
        // The operations of an administrator under way, an export or a self-test, which an update installed while
        // the service runs waits for.
        std::atomic<int> admin_operations_{0};
        struct admin_operation
        {
            explicit admin_operation(std::atomic<int>& n) : count(n) { ++count; }
            ~admin_operation() { --count; }
            admin_operation(const admin_operation&) = delete;
            admin_operation& operator=(const admin_operation&) = delete;
            std::atomic<int>& count;
        };
        std::atomic<int> master_data_calls_{0};        // readings under way, which a stop of the roles waits for
        std::atomic<int> purge_calls_{0};              // purges under way, which an uninstallation waits for
        std::atomic<bool> master_data_stop_{false};    // the roles stop or uninstall: no reading runs or starts
        void end_collector();
        std::thread corpus_thread_;
        std::atomic<bool> corpus_running_{false};
        /*
            The passes of the collection asked (a student that joins, a change of the policy or of the folders of an
            account, a start of the collection by its administrator), counted, and the count the thread of the roles
            took or dropped: a request made after the roles were read is never dropped on their account. A pass asked
            while another runs ends that one, the next starting at once with the parameters of now (0.11.0).
        */
        std::atomic<unsigned long long> corpus_asks_{0};
        unsigned long long corpus_served_ = 0;
        double corpus_tried_ = -1e9;           // the last start or failure of a pass, on the thread of the roles
        std::atomic<bool> corpus_stop_{false};
        /*
            The collection of the documents in the background (0.11.0): the reasons of the protection that pause it
            now (collection_holds()) and the error of the last pass that could not run, under m_; how the last pass
            ended (corpus_outcome_: 1 at its end, 2 cut short by a pause, a change or a stop, 3 failed), a pass cut
            short being taken up as soon as it may and the failures in a row spacing the next ones from one to fifteen
            minutes; the progress of the pass under way, the reasons of the documents its last whole pass set aside
            (under m_), and the cap of the processors of its collector now.
        */
        std::vector<std::string> collection_holds_;
        std::string corpus_error_;
        json corpus_reasons_ = json::object();
        std::atomic<int> corpus_outcome_{0};
        std::atomic<int> corpus_failures_{0};
        // No pass ran since the start of the service; the last pass was cut short: on the thread of the roles.
        bool corpus_fresh_ = true;
        bool corpus_cut_ = false;
        // The dataset the counts belong to, on the thread of the roles; a pass due waits for a user at the console.
        std::string collection_area_;
        std::atomic<bool> corpus_no_user_{false};
        std::atomic<long long> corpus_listed_{0}, corpus_examined_{0}, corpus_used_{-1}, corpus_added_{0},
            corpus_excluded_{0}, corpus_started_{0}, corpus_ended_{0};
        std::atomic<int> collection_cap_{25};
        // Starts, stops or takes up the pass of the collection, on the thread of the roles (0.11.0).
        void collection_tick(const std::shared_ptr<training_host>& h);
        // Joins the thread of the pass that ended and takes how it ended, on the thread of the roles (0.11.0).
        void join_collection();
        // The collection as the status shows it (0.11.0).
        json collection_status();

        /*
            The generation of the dialogues of a distillation (core/distillation.h), on a thread of its own: the
            window chooses its teachers among the generative models of Albireo, which this thread asks through the
            local interface of Albireo. Their identifiers stay in the thread, out of the state the window reads,
            of the log and of every file; the errors name a teacher by its rank. A teacher that Albireo does not
            serve yet is downloaded, then taken as the general model of Albireo for the time of its share: the file
            albireo-restore.json names the model that function had, and the digest of the teacher, so that the
            prober of Albireo gives that function back after a generation cut short.
        */
        struct distillation_job
        {
            distillation_settings settings;
            std::vector<std::pair<std::string, double>> teachers;   // model, weight
            std::string data_folder;        // its passages read under the local policy, pseudonymized as it asks
            std::string chooser;            // the account that chose that folder (master_data(), D21)
        };
        // Reads the generative models of Albireo again into albireo_models_; false when Albireo does not answer.
        bool read_albireo_models(const albireo_link& albireo);
        json distillation_start(const json& request, const client_rights& rights);
        void distillation_run(const distillation_job& job);
        // Asks the generation to stop and waits for its end, seconds at most; false when it runs still.
        bool distillation_end(int seconds);
        void distillation_show(const std::string& step, const json& values);
        // The counts of the store, after a writing or an erasure.
        void distillation_count(dialogue_store& store);
        // Gives Albireo back the general model a generation took for a teacher, when the record names one; the prober
        // leaves a record to the generation under way and waits ten minutes between two requests, where a generation
        // and the uninstallation ask for the former model at once, a function of the user that Albireo refused
        // waiting ten minutes for any caller that can wait. restore_locked() is called under albireo_model_m_; both
        // return false when the record remains.
        bool restore_albireo_model(albireo_link& albireo, bool from_prober = false, const json* status = nullptr);
        /*
            given_up, when given, receives the functions of the user that Albireo did not take back and that no later
            pass asks for again (0.10.0), which the uninstallation names. keep_refused lets a refusal that does not last
            keep a function for the prober, for a caller that does not need the record cleared to go on; settled, when
            given, tells whether the general function settled, functions of the user being left or not; seen, when
            given, is the status of Albireo the prober just read, which spares a reading; look_only stops once the
            record noted what that status tells, for the prober while a generation holds Albireo.
        */
        bool restore_locked(albireo_link& albireo, bool throttled = false,
            std::vector<std::string>* given_up = nullptr, bool keep_refused = false, bool* settled = nullptr,
            const json* seen = nullptr, bool look_only = false);
        /*
            The steps of a teacher, which the generation of the master and that of a student of this computer
            (D25) share: fetch_teacher() has Albireo download a model of its catalog it does not hold, telling
            the percentage received; serve_teacher() makes it the general model of Albireo when Albireo does not
            serve it yet, the record of the model it replaces written first (calling loading() before);
            ask_teacher() puts one question to it, the requests of a student counted for the prober. Each throws
            std::runtime_error with what failed, and a stop ends a question at once, which Albireo then cancels,
            and a download, cancelled in Albireo when fetch_teacher() started it.
        */
        void fetch_teacher(albireo_link& albireo, const std::string& model, json& overview,
            const std::function<bool()>& stopped, const std::function<void(long long)>& progress);
        void serve_teacher(albireo_link& albireo, const std::string& model, const std::function<void()>& loading,
            const std::function<bool()>& stopped);
        teacher_answer ask_teacher(albireo_link& albireo, const std::string& model, const std::string& instructions,
            const std::string& question, long long max_tokens, double temperature, unsigned long seed,
            const std::function<bool()>& stopped, bool student = false);
        /*
            The probabilities the teacher gives an answer after its instructions and the turns before it (0.17.0),
            through the scoring of Albireo (POST /albireo/v1/score), counted as ask_teacher() counts the questions of
            the student: error "unavailable" for an Albireo older than 1.1.8, which gives none.
        */
        teacher_scores score_teacher(albireo_link& albireo, const std::string& model, const std::string& instructions,
            const std::vector<dialogue_turn>& turns, const std::string& answer, const std::function<bool()>& stopped,
            bool student = false);
        /*
            The teachers of a distillation whose students write their dialogues (teacher_services of
            core/student_generation.h), for the student of this computer: one generation at a time, that of the
            master and that of the student taking turns under distillation_m_, and the prober leaving the general
            model of Albireo to the student between its prepare and its release.
        */
        teacher_services::preparation student_prepare(const std::string& model, const local_policy& policy,
            const std::function<bool()>& stop);
        void student_release();
        std::atomic<bool> student_teacher_{false};   // the student holds the general model of Albireo
        /*
            The requests the student sent its teacher, each counted before it leaves, the one under way counted
            first: the prober of Albireo tells them from the requests of the people of this computer.
        */
        std::atomic<unsigned long long> student_asked_{0};
        std::atomic<long> student_in_flight_{0};
        std::atomic<bool> albireo_installed_{false};   // as the prober last saw it
        std::string albireo_restore_file() const { return join_path(folder_, "albireo-restore.json"); }
        /*
            The teachers whose functions of the user a restore gave up while the teacher stays installed (0.10.0),
            by the SHA-256 of their identifiers, in a record sealed by DPAPI that outlives a restart:
            remove_teachers_locked() lets them leave its record without removing them from Albireo, the user being told
            to choose them again, and a teacher a subscription notes again leaves it. spared_m_ guards the file, a lock
            taken last, under which nothing but the file and the log is reached.
        */
        std::string albireo_spared_file() const { return join_path(folder_, "albireo-spared.json"); }
        std::mutex spared_m_;
        std::set<std::string> read_spared_locked();
        bool write_spared_locked(const std::set<std::string>& spared);
        void spare_teacher(const std::string& digest, bool kept);
        /*
            The teachers the subscriptions of this computer had Albireo download, in a record sealed by DPAPI that
            names each by the SHA-256 of its identifier, held while a subscription may use them, with the times of
            the downloads of the last day. student_prepare() holds the record through a preparation: it notes a
            teacher before its download, the teachers noted before it leaving Albireo first, and holds again a
            teacher of the record that Albireo still keeps; teacher_services::forget() tells the end of the
            subscription; the prober removes the teachers no subscription holds an hour after that end, and the
            uninstallation every one, cancelling the downloads still under way. The functions Albireo gives a
            teacher at its install go back at once (release_installed_locked()), the teacher staying in the record
            until they do, so that a teacher a function of Albireo serves once its former model came back was chosen
            by the people of the computer: it stays in Albireo and leaves the record. A teacher Albireo took for its
            work in the background stays in Albireo as its own and leaves the record. All under teachers_m_, which no
            thread takes holding distillation_m_ or albireo_model_m_.
        */
        std::string albireo_teachers_file() const { return join_path(folder_, "albireo-teachers.json"); }
        std::mutex teachers_m_;
        /*
            The end of a subscription that teacher_services::forget() could not write, the lock of the teachers busy
            (0.10.0): the thread of the roles never waits for it. The next holder of the lock writes it
            (apply_teachers_forgotten_locked()) before it reads the record: the prober, a preparation, which marks
            the teachers held afterwards, and the uninstallation. A note that cannot be written goes back for the next
            holder, but in a preparation (kept false), whose subscription the note would otherwise release.
        */
        std::atomic<long long> teachers_forgotten_at_{0};
        void forget_teachers_locked(long long ended);
        void apply_teachers_forgotten_locked(bool kept = true);
        // The prober removes teachers: set under distillation_m_, no generation starts meanwhile.
        std::atomic<bool> removing_teachers_{false};
        std::atomic<bool> albireo_restoring_{false};   // the general model of Albireo given back after a generation
        json read_teachers_locked();
        void write_teachers_locked(json record);
        /*
            Removes from Albireo the teachers of the record but keep (a digest); all: the uninstallation, which
            cancels their downloads and removes the record. Returns the teachers Albireo kept when asked to remove
            them, or that a stop left; serving, when given, receives those that stay for functions of the user: a
            function serves them, their functions were given up, or the restore record waits to give them back. The
            teacher of an install note that stays keeps its place in the record but at the uninstallation, and a
            teacher Albireo took for its work in the background leaves the record without being removed or counted.
        */
        size_t remove_teachers_locked(albireo_link& albireo, const std::string& keep, bool all,
            size_t* serving = nullptr);
        /*
            The functions Albireo gave a teacher a subscription had it download (0.10.0): a model that installs takes
            the functions its entry names that no model holds, and the general one when it is free (on_installed()
            of Albireo), and loads for them. The record notes before the download the teacher and the functions free
            then (fresh, free); once the install ended, the functions the teacher took go where they went before
            the download, the general model serving those that followed it, so that no function of the user stays
            with a model that a subscription downloaded. A teacher that holds a function that was not free was chosen
            since, and keeps them all. Under teachers_m_, albireo_model_m_ taken for the requests that move the
            functions; wait lets an install under way end first, 15 minutes at most. True once the note went,
            false while it stays: a download under way, Albireo silent, a refusal or a stop, the next preparation
            or removal trying again.
        */
        bool release_installed_locked(albireo_link& albireo, json& record, const std::function<bool()>& stopped,
            bool wait);
        // The merged model of an export, written by the service before the client copies it.
        // The merged model of an export, in a folder for SYSTEM and the administrators alone (0.12.0).
        std::string export_staging_file() const { return join_path(join_path(folder_, "export"), "export-model.gguf"); }
        double restore_logged_ = -1e9;         // the last error of a restore in the log, under albireo_model_m_
        double install_logged_ = -1e9;         // the last functions of an install kept, in the log, under teachers_m_
        double restore_tried_ = -1e9;          // the last request for the former model after the teacher left
        std::mutex distillation_m_;
        std::thread distillation_thread_;
        std::atomic<bool> distillation_stop_{false}, distillation_running_{false};
        json distillation_ = json::object();   // what the window shows of the generation, guarded by distillation_m_
        std::mutex albireo_model_m_;           // the general model of Albireo: taken and given back one at a time
    };

    void training_service::readings_of_sessions(host_readings& r)
    {
        // Every active session needs a report younger than 5 s, else its input and its display are unknown.
        WTS_SESSION_INFOW* sessions = nullptr;
        DWORD count = 0;
        double idle = 24 * 3600;
        bool busy = false, missing = false;
        const double t = now();
        if (WTSEnumerateSessionsW(WTS_CURRENT_SERVER_HANDLE, 0, 1, &sessions, &count))
        {
            std::lock_guard<std::mutex> lock(m_);
            for (DWORD i = 0; i < count; ++i)
            {
                if (sessions[i].State != WTSActive || sessions[i].SessionId == 0) continue;
                const auto it = agents_.find(sessions[i].SessionId);
                // Its input and its display unknown: the protection holds the computation back as it would for
                // either (agent_missing).
                if (it == agents_.end() || t - it->second.at > 5)
                {
                    missing = true;
                    continue;
                }
                idle = std::min(idle, it->second.idle_seconds);
                busy = busy || it->second.busy;
            }
            WTSFreeMemory(sessions);
        }
        else
        {
            missing = true;
        }
        // A logon, an unlock or a connection counts as an input.
        idle = std::min(idle, std::max(0.0, t - session_event_at_.load()));
        r.idle_seconds = idle;
        r.busy_display = busy;
        r.agent_missing = missing;
    }

    void training_service::albireo_prober(std::atomic<bool>& stop)
    {
        // The requests to Albireo may wait seconds: they stay out of the loop of 500 ms.
        albireo_link albireo;
        double reloaded = now(), models_read = -1000;
        /*
            The requests Albireo had counted at the last look, those the student had counted before it, whether a
            request of the student was on its way to Albireo then, and when someone else last asked.
        */
        long long seen_requests = -1;
        unsigned long long seen_asked = 0;
        bool seen_transit = false;
        double others_at = -1, forgot = -1000;
        std::string distrust_told;
        while (!stop)
        {
            if (now() - reloaded > 300)
            {
                albireo.reload();
                reloaded = now();
            }
            /*
                An Albireo installed whose folder is not protected, or whose service has not written its token, receives
                nothing and holds nothing back, as an Albireo absent; the log says so once (0.2.0).
            */
            std::string distrust;
            const bool registered = albireo_link::installed();
            const bool trusted = albireo.trusted(distrust);
            if (registered && !trusted)
            {
                if (distrust != distrust_told)
                    log_warning("albireo: " + distrust + "; the component sends it nothing");
                distrust_told = distrust;
            }
            else
                distrust_told.clear();
            // The models the window offers, read again every five minutes, and every minute while Albireo does not
            // answer.
            if (now() - models_read > 300)
                models_read = read_albireo_models(albireo) ? now() : now() - 240;
            json status;
            std::string error;
            const unsigned long long asked_before = student_asked_.load();
            const long flight_before = student_in_flight_.load();
            const bool answered = albireo.poll("/albireo/v1/status", status, error, 2);
            const long flight_after = student_in_flight_.load();
            const unsigned long long asked_after = student_asked_.load();
            /*
                Albireo installed that does not answer is taken as busy, so that training pauses; a computer without
                Albireo, whose folder another account may have made, and an Albireo the component does not trust are
                never held back by it (0.2.0).
            */
            const bool installed = answered || (registered && trusted);
            double idle = -1;
            if (answered)
            {
                const json& a = status["activity"];
                const long long active = a["active"].as_int(0), requests = a["requests"].as_int(-1);
                idle = active > 0 ? 0.0 : a["idle_seconds"].as_double(-1);
                if (idle < 0 && a.contains("idle_seconds")) idle = 24 * 3600;
                /*
                    The questions the subscription of this computer puts to its teacher are no activity of its
                    people: when every request Albireo counted since the last look can be one of them, and every
                    request under way, the idleness runs from the last request of someone else. The student asks
                    one question at a time: one under way at the last look that Albireo did not count as active
                    yet may have reached it after that look.
                */
                const long flight = std::max<long>(std::max(flight_before, flight_after), 0);
                const unsigned long long ours = asked_after - seen_asked + (seen_transit ? 1 : 0);
                const bool own = requests >= 0 && seen_requests >= 0 && requests >= seen_requests &&
                    static_cast<unsigned long long>(requests - seen_requests) <= ours && active <= flight;
                if (own)
                    idle = others_at >= 0 ? now() - others_at : 24 * 3600;
                else if (idle >= 0)
                    others_at = now() - idle;
                seen_requests = requests;
                seen_asked = asked_before;
                seen_transit = flight > active;
            }
            else if (installed)
            {
                idle = 0;
                seen_requests = -1;
                albireo.reload();
            }
            {
                std::lock_guard<std::mutex> lock(m_);
                albireo_present_ = installed;
                albireo_idle_ = idle;
                albireo_checked_ = now();
            }
            albireo_installed_ = installed;
            /*
                A generation cut short by a stop of the service left the general model of Albireo to a teacher; while
                a generation runs, the prober only notes what it sees of that function (0.10.0).
            */
            if (!stop && answered && file_exists(albireo_restore_file()))
                restore_albireo_model(albireo, true, &status);
            /*
                The teachers no subscription holds, an hour after the end of the last one, every ten minutes at
                most: a subscription that follows soon, as a move to the next version of a schema, holds them again.
            */
            if (!stop && answered && !student_teacher_ && !distillation_running_ && now() - forgot >= 600 &&
                    file_exists(albireo_teachers_file()))
            {
                forgot = now();
                std::unique_lock<std::mutex> lock(teachers_m_, std::try_to_lock);
                if (lock.owns_lock())
                {
                    try
                    {
                        apply_teachers_forgotten_locked();
                        // A note of an install whose functions may remain counts as a teacher (0.10.0).
                        json r = read_teachers_locked();
                        if (!r["held"].as_bool(false) && (!r["teachers"].empty() || r.contains("fresh")) &&
                                now_unix() - r["ended"].as_int(0) >= 3600)
                        {
                            // A generation of the master or of the student starts once the removal ended, which
                            // holds no lock of the loop of the protection across its requests to Albireo.
                            bool removing = false;
                            {
                                std::lock_guard<std::mutex> generation(distillation_m_);
                                if (!distillation_running_ && !student_teacher_)
                                    removing = removing_teachers_ = true;
                            }
                            if (removing)
                            {
                                struct removed
                                {
                                    std::atomic<bool>& flag;
                                    ~removed() { flag = false; }
                                } ends{removing_teachers_};
                                remove_teachers_locked(albireo, std::string(), false);
                            }
                        }
                    }
                    catch (const std::exception& e)
                    {
                        log_error(std::string("distillation: ") + e.what());
                    }
                }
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

    // ---------------------------------------------------------------------------------------------------------------
    // The generation of the dialogues of a distillation.

    namespace
    {
        // An identifier of a model of Albireo, as its routes take it.
        bool model_identifier(const std::string& id)
        {
            // Letters, digits and "-_.", opening with a letter or a digit: never a path of the interface of Albireo.
            if (id.empty() || id.size() > 128 || id[0] == '-' || id[0] == '_' || id[0] == '.')
                return false;
            for (char c : id)
                if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' ||
                      c == '-' || c == '_'))
                    return false;
            return true;
        }

        /*
            An identifier Albireo gives a model (safe_id() of Albireo, 0.10.0): letters, digits and "-_.", 128 bytes at
            most, not opening with a dot, the name of a file imported in Albireo opening with "-" or "_" at times. A
            model read from Albireo, which the requests of the component name, passes it; a teacher, which a master
            names, passes model_identifier().
        */
        bool albireo_identifier(const std::string& id)
        {
            if (id.empty() || id.size() > 128 || id[0] == '.')
                return false;
            for (char c : id)
                if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' ||
                      c == '-' || c == '_'))
                    return false;
            return true;
        }

        // The entry of a model in the overview of Albireo, nullptr when it is not a generative model there.
        const json* model_entry(const json& overview, const std::string& id)
        {
            for (const json& m : overview["models"].elements())
                if (m["id"].as_string() == id)
                    return &m;
            return nullptr;
        }

        // The bytes of the teachers a computer downloads for its subscriptions in a day, whatever their number.
        const unsigned long long teacher_bytes_per_day = 64ULL << 30;

        // A download Albireo has not ended yet: queued, receiving or checking its files.
        bool download_running(const json& d)
        {
            const std::string state = d["state"].as_string();
            return state == "queued" || state == "downloading" || state == "verifying";
        }

        // Whether a function of Albireo has the model, as the overview tells.
        bool selected_model(const json& overview, const std::string& id)
        {
            for (const auto& kv : overview["selected"].items())
                if (kv.second.as_string() == id)
                    return true;
            return false;
        }

        // Whether Albireo holds the model in memory, as the overview tells.
        bool loaded_model(const json& overview, const std::string& id)
        {
            for (const json& m : overview["loaded"].elements())
                if (!id.empty() && m.as_string() == id)
                    return true;
            return false;
        }

        bool served_by(const json& models, const std::string& id)
        {
            for (const json& m : models["data"].elements())
                if (m["id"].as_string() == id)
                    return true;
            return false;
        }

        // What Albireo answered to a failed request without its text, which may name a model: its code, or that it
        // refused, or the failure of the transport (out is not an object when no answer came).
        std::string albireo_refusal(const json& out, const std::string& transport)
        {
            std::string code = out["error"]["code"].as_string();
            if (code.empty())
                code = out["code"].as_string();
            const bool readable = !code.empty() && code.size() <= 64 &&
                code.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") == std::string::npos;
            if (readable)
                return "Albireo refused (" + code + ")";
            if (out.is_object())
                return "Albireo refused the request";
            return "Albireo did not answer (" + transport.substr(0, 64) + ")";
        }
    }

    bool training_service::read_albireo_models(const albireo_link& albireo)
    {
        // The generative models of Albireo the window offers as teachers and as the models of a session of adapters:
        // what the web application of Albireo shows to every user of this computer, 64 at most, without the files.
        json overview, served;
        std::string error;
        if (!albireo.get("/albireo/v1/models", overview, error, 15))
            return false;
        albireo.get("/v1/models", served, error, 15);
        // A text of 128 bytes at most, cut between two characters.
        const auto bounded = [](std::string t) {
            if (t.size() > 128)
            {
                size_t cut = 128;
                while (cut > 0 && (static_cast<unsigned char>(t[cut]) & 0xC0) == 0x80)
                    --cut;
                t.resize(cut);
            }
            return t;
        };
        json list = json::array();
        for (const json& m : overview["models"].elements())
        {
            const std::string id = m["id"].as_string();
            if (!model_identifier(id) || list.size() == 64)
                continue;
            json e = json::object();
            e["id"] = id;
            e["name"] = bounded(m["name"].str());
            e["publisher"] = bounded(m["publisher"].str());
            e["license"] = bounded(m["license"].str());
            e["installed"] = m["installed"].as_bool(false);
            e["size"] = m["total_size"].as_int(0);
            e["served"] = served_by(served, id);
            list.push_back(e);
        }
        std::lock_guard<std::mutex> lock(m_);
        if (list != albireo_models_)
        {
            albireo_models_ = list;
            ++models_serial_;
        }
        return true;
    }

    json training_service::distillation_start(const json& request, const client_rights& rights)
    {
        strict_object o(request, "request", 6);
        o.choice("type", {"distillation_start"});
        distillation_job job;
        job.settings = distillation_settings::from_json(o.raw("settings"));
        // The generation of this computer writes on the folder of its data: documents of students mean nothing here.
        if (job.settings.documents)
            throw schema_error("request.settings.documents: the generation of a master writes on its own data");
        const json& teachers = o.raw("teachers");
        if (!teachers.is_array() || teachers.size() == 0 || teachers.size() > 8)
            throw schema_error("request.teachers: one to eight teachers are expected");
        for (const json& t : teachers.elements())
        {
            strict_object to(t, "request.teachers", 2);
            const std::string model = to.token("model", 128, "-_.");
            const double weight = to.number("weight", 0.01, 100, 1);
            to.done();
            if (!model_identifier(model))
                throw schema_error("request.teachers: the identifier of a model of Albireo is expected");
            for (const auto& other : job.teachers)
                if (other.first == model)
                    throw schema_error("request.teachers: a model is given twice");
            job.teachers.push_back({model, weight});
        }
        if (o.has("data_folder"))
        {
            job.data_folder = o.text("data_folder", 1024, std::string());
            if (job.data_folder.find('\0') != std::string::npos)
                throw schema_error("request.data_folder: a folder is expected");
        }
        // The account that chose the folder: the one that staged the generation (D21), or the client of the pipe.
        const std::string staged = o.has("staged") ? o.hex("staged", 16) : std::string();
        o.done();
        job.chooser = staged.empty() ? rights.sid : staged_actor(staged, {"generate"}).sid;
        {
            /*
                A component turned off computes nothing for its roles, and generates nothing either, as a workspace
                that did not open whole at the start of the service, after an update cut short or a step of its
                opening that failed, whose roles stay off (0.12.0).
            */
            std::lock_guard<std::mutex> lock(m_);
            if (!settings_.enabled)
                throw std::runtime_error("the component is off: turn it on to generate dialogues");
            if (!workspace_problem_.empty())
                throw std::runtime_error("the workspace of the component did not open whole at the start of the "
                    "service, after an update cut short or a step of its opening that failed, which the overview "
                    "names: the roles and the generation stay off until a later start of the service opens it");
        }
        // The flags of a stop or an uninstallation are read under the lock that their end of the generation takes:
        // a start either comes before that end, which waits for it, or sees them.
        std::lock_guard<std::mutex> lock(distillation_m_);
        if (uninstalling_ || service_stops_)
            throw std::runtime_error("the component stops");
        if (!ws_ || !journal_)
            throw std::runtime_error("the workspace of the component is not open");
        if (distillation_running_)
            throw std::runtime_error("a generation of dialogues is under way");
        if (student_teacher_)
            throw std::runtime_error("the subscription of this computer writes the dialogues of its master with "
                "Albireo: generate once it is done");
        if (removing_teachers_)
            throw std::runtime_error("the teachers of a former subscription leave Albireo: generate in a moment");
        if (distillation_thread_.joinable())
            distillation_thread_.join();
        distillation_stop_ = false;
        distillation_running_ = true;
        json held = distillation_["held"], generated = distillation_["generated"];
        distillation_ = json::object();
        distillation_["step"] = "preparing";
        distillation_["teachers"] = static_cast<long long>(job.teachers.size());
        distillation_["target"] = job.settings.dialogues;
        distillation_["held"] = held;
        distillation_["generated"] = generated;
        try
        {
            distillation_thread_ = std::thread([this, job] { distillation_run(job); });
        }
        catch (...)
        {
            distillation_running_ = false;
            throw;
        }
        log_info("distillation: a generation of " + std::to_string(job.settings.dialogues) + " dialogues starts with " +
            std::to_string(job.teachers.size()) + " teachers");
        json reply = json::object();
        reply["ok"] = true;
        return reply;
    }

    bool training_service::distillation_end(int seconds)
    {
        distillation_stop_ = true;
        for (int k = 0; k < 10 * seconds && distillation_running_; ++k)
            Sleep(100);
        std::lock_guard<std::mutex> lock(distillation_m_);
        if (distillation_running_)
            return false;
        if (distillation_thread_.joinable())
            distillation_thread_.join();
        return true;
    }

    void training_service::distillation_show(const std::string& step, const json& values)
    {
        std::lock_guard<std::mutex> lock(distillation_m_);
        distillation_["step"] = step;
        if (values.is_object())
            for (const auto& kv : values.items())
                distillation_[kv.first] = kv.second;
    }

    void training_service::distillation_count(dialogue_store& store)
    {
        const long long held = store.count(), generated = store.generated();
        std::lock_guard<std::mutex> lock(distillation_m_);
        distillation_["held"] = held;
        distillation_["generated"] = generated;
    }

    bool training_service::restore_albireo_model(albireo_link& albireo, bool from_prober, const json* status)
    {
        // The prober does not wait behind a teacher that Albireo loads: it looks at the activity of Albireo meanwhile.
        std::unique_lock<std::mutex> lock(albireo_model_m_, std::defer_lock);
        if (!from_prober)
            lock.lock();
        else if (!lock.try_lock())
            return false;
        /*
            While a generation holds Albireo, the prober only notes in the record what the status it read tells of the
            general function (0.10.0), with no request to Albireo; a record it cannot open goes, as at any pass.
        */
        if (from_prober && (distillation_running_ || student_teacher_))
            return status && restore_locked(albireo, true, nullptr, true, nullptr, status, true);
        // The model Albireo loads again is the work of the component, which the use of the cards leaves out.
        struct restoring
        {
            std::atomic<bool>& flag;
            explicit restoring(std::atomic<bool>& f) : flag(f) { flag = true; }
            ~restoring() { flag = false; }
        } during(albireo_restoring_);
        return restore_locked(albireo, from_prober, nullptr, true, nullptr, status);
    }

    bool training_service::restore_locked(albireo_link& albireo, bool throttled, std::vector<std::string>* given_up,
        bool keep_refused, bool* settled, const json* seen, bool look_only)
    {
        if (settled)
            *settled = false;
        /*
            A stop of the service gives back nothing (0.10.0): the record stays for the prober of the next start, and
            a request to Albireo under way ends within a quarter of a second. An uninstallation, which does not stop
            the service, gives the model back whole.
        */
        if (albireo_stops())
            return false;
        const std::function<bool()> stopping = [this] { return albireo_stops(); };
        std::string sealed;
        if (!read_file(albireo_restore_file(), sealed, 1 << 16))
            return true;
        json r;
        try
        {
            r = json::parse_or_null(dpapi_open(sealed));
        }
        catch (const std::exception&)
        {
            remove_file(albireo_restore_file());
            log_error("distillation: a record of the general model of Albireo that this service did not seal was "
                "removed");
            return true;
        }
        // The record written again, sealed: false when it cannot be, a seal that fails included (0.10.0).
        const auto keep = [&](const json& record) {
            try
            {
                return write_file_atomic(albireo_restore_file(), dpapi_seal(record.dump()));
            }
            catch (const std::exception&)
            {
                return false;
            }
        };
        /*
            What becomes of a general function that the release left free, Albireo having no model in the background
            (0.10.0). Albireo gives such a function on its own to a model of its choice once it starts, reads its
            catalog (every six hours while online) or goes back online, and to a model that installs; any other change
            is the user's. Each pass over a released record, before any wait, reads in the status of Albireo (that the
            prober read, else read here) its start, its last reading of the catalog, whether it is offline and its
            general model, which the record keeps, written when they change, with the time of the look that saw it go
            back online (online_at), Albireo telling no time of that return: a model that took the function, free at
            the last look, becomes Albireo's choice (albireo_choice) when Albireo started again, read its catalog or
            went back online since that look, when it started or read its catalog less than ten minutes before this
            look, when the look that first saw it back online came less than ten minutes before, or when the model
            was installed since the release, the record noting before the release the models installed. A release
            whose status could not be read notes no start, reading or state, which no later look differs from; a
            time ahead of the clock of the service, set back since, is no recent one.
        */
        const json& noted = r;
        const bool left_free = (noted.contains("background") && noted["background"].as_string().empty()) ||
            (noted.contains("released_general") && noted["released_general"].as_string().empty());
        bool looked = false, offline_now = false;
        long long started_now = 0, uptime_now = -1, catalog_now = 0;
        std::string general_looked;
        // The status of Albireo, read once: false when it does not tell its start.
        const auto look = [&] {
            if (!looked)
            {
                looked = true;
                json read;
                std::string why;
                const json* status = seen;
                if (!status && albireo.get("/albireo/v1/status", read, why, 30))
                    status = &read;
                if (status)
                {
                    const json& st = *status;
                    started_now = std::max<long long>(0, st["started_at"].as_int(0));
                    uptime_now = st["uptime"].as_int(-1);
                    catalog_now = std::max<long long>(0, st["catalog"]["time"].as_int(0));
                    offline_now = st["offline"].as_bool(false);
                    general_looked = st["selected"]["general"].as_string();
                }
            }
            return started_now > 0;
        };
        // A model that took the free general function since the last look, which Albireo gave it on its own (above).
        const auto albireo_took = [&](const std::string& model) {
            if (model.empty() || model == noted["albireo_choice"].as_string() || !look())
                return false;
            if (noted["installed"].is_array())
            {
                const std::string digest = to_hex(sha256(model));
                bool known = false;
                for (const json& d : noted["installed"].elements())
                    known = known || d.as_string() == digest;
                if (!known)
                    return true;
            }
            const long long last_start = noted["albireo_started"].as_int(0), online_at = noted["online_at"].as_int(0);
            const long long now_s = static_cast<long long>(now_unix()), recent = now_s - 600;
            const bool catalog_read = catalog_now > 0 && ((noted.contains("catalog_time") &&
                catalog_now != noted["catalog_time"].as_int(0)) || (catalog_now > recent && catalog_now <= now_s));
            return (last_start > 0 && started_now != last_start) || (uptime_now >= 0 && uptime_now < 600) ||
                catalog_read || (noted["albireo_offline"].as_bool(false) && !offline_now) ||
                (online_at > recent && online_at <= now_s);
        };
        // What the last look saw in the general function, before this one notes its own.
        const std::string seen_before = noted["seen_general"].as_string();
        // What this look saw, noted in the record, with the time of a return online it is the first to see.
        const auto note_look = [&] {
            if (noted["albireo_offline"].as_bool(false) && !offline_now)
                r["online_at"] = static_cast<long long>(now_unix());
            r["albireo_started"] = started_now;
            r["seen_general"] = general_looked;
            r["catalog_time"] = catalog_now;
            r["albireo_offline"] = offline_now;
        };
        if (left_free && noted["released"].as_bool(false) && look())
        {
            if (seen_before.empty() && albireo_took(general_looked))
                r["albireo_choice"] = general_looked;
            if (started_now != noted["albireo_started"].as_int(0) || general_looked != seen_before ||
                    catalog_now != noted["catalog_time"].as_int(0) ||
                    offline_now != noted["albireo_offline"].as_bool(false))
            {
                note_look();
                // A record not written looks again at the next pass.
                keep(r);
            }
        }
        // A pass of the prober while a generation holds Albireo only looks (0.10.0).
        if (look_only)
            return false;
        /*
            The prober asks again ten minutes after a request Albireo refused for a while (a former model that waits, a
            function of the user refused), before it asks Albireo anything (0.10.0).
        */
        {
            const json& waiting = r;
            const bool refused_before = waiting["settled"].as_bool(false) && waiting["tries"].as_int(0) > 0;
            if (now() - restore_tried_ < 600 && ((throttled && (waiting["released"].as_bool(false) ||
                    refused_before)) || (keep_refused && refused_before)))
            {
                if (settled)
                    *settled = waiting["settled"].as_bool(false);
                return false;
            }
        }
        json overview, out;
        std::string error;
        if (!albireo.get("/albireo/v1/models", overview, error, 30))
        {
            if (settled)
                *settled = static_cast<const json&>(r)["settled"].as_bool(false);
            return false;     // Albireo does not answer: the prober tries again
        }
        // The functions of the user that a record names, a list of 16 names of 64 bytes at most.
        const auto roles_of = [](const json& record) {
            std::vector<std::string> roles;
            for (const json& role : record["roles_left"].elements())
                if (role.is_string() && !role.as_string().empty() && role.as_string().size() <= 64)
                    roles.push_back(role.as_string());
            if (roles.size() > 16)
                roles.clear();
            return roles;
        };
        // What a record that cannot be kept leaves the user to choose again in Albireo, for the log.
        const auto to_choose = [&](const json& record) {
            std::string names;
            for (const std::string& role : roles_of(record))
                names += (names.empty() ? "" : ", ") + role;
            return "choose the general model" + (names.empty() ? std::string() : " and the functions " + names) +
                " again in Albireo";
        };
        // A teacher whose functions of the user are given up while Albireo still holds it (spare_teacher()).
        const auto spare = [this](const std::string& model) {
            if (model_identifier(model))
                spare_teacher(to_hex(sha256(model)), true);
        };
        /*
            The functions of the user go back to the teacher, one at a time (0.10.0), each while Albireo still gives
            it the model the release left it (left_with, its background model) or none: a function the user gave
            another model since is the user's. A stop keeps those left in the record for the next pass; so does a
            refusal that does not last (the model that does not load now, Albireo silent) for a caller that can wait
            (keep_refused), the prober asking again three times at most, ten minutes apart; any other refusal gives
            the function up, said in the log and to the uninstallation (given_up), its teacher staying in Albireo.
        */
        const auto give_back = [&](const std::string& model, const std::vector<std::string>& roles,
                const std::string& left_with, long long tries) {
            std::vector<std::string> left;
            bool refused_now = false;
            for (size_t k = 0; k < roles.size(); ++k)
            {
                const std::string served = overview["selected"][roles[k]].as_string();
                if (!served.empty() && served != model && served != left_with)
                    continue;
                json role_body = json::object(), role_out;
                std::string role_error;
                role_body["role"] = roles[k];
                if (!stopping() && send_stoppable(albireo, "/albireo/v1/models/" + model + "/activate", role_body,
                        role_out, role_error, 300, stopping))
                    continue;
                if (stopping())
                {
                    left.insert(left.end(), roles.begin() + static_cast<std::ptrdiff_t>(k), roles.end());
                    break;
                }
                const std::string code = role_out["code"].as_string();
                const bool lasts = code == "not_installed" || code == "being_deleted" || code == "unknown_role" ||
                    code == "needs_embedding_model" || code == "embedding_model_only";
                if (!lasts && keep_refused && tries < 3)
                {
                    left.push_back(roles[k]);
                    refused_now = true;
                    continue;
                }
                log_error("distillation: Albireo did not take back the model of the " + roles[k] + " function (" +
                    albireo_refusal(role_out, role_error) + "): choose it again in Albireo");
                if (given_up)
                    given_up->push_back(roles[k]);
                // A teacher Albireo still holds stays in it, for the user to choose again.
                if (!lasts)
                    spare(model);
            }
            if (left.empty())
                return true;
            // The general function settled, the record keeps the functions left alone, for a later pass.
            json kept = json::object(), names = json::array();
            for (const std::string& role : left)
                names.push_back(role);
            kept["settled"] = true;
            kept["roles_model"] = model;
            kept["roles_left"] = names;
            kept["background"] = left_with;
            kept["tries"] = tries + (refused_now ? 1 : 0);
            if (refused_now)
                restore_tried_ = now();
            if (!keep(kept))
            {
                /*
                    A record that cannot be kept goes, the functions left with it, so that no former record is asked
                    again at each pass of the prober.
                */
                log_error("distillation: the functions of Albireo left to give back to their model cannot be kept: "
                    "choose them again in Albireo");
                remove_file(albireo_restore_file());
                if (given_up)
                    given_up->insert(given_up->end(), left.begin(), left.end());
                spare(model);
                return true;
            }
            if (settled)
                *settled = true;
            return false;
        };
        if (r["settled"].as_bool(false))
        {
            const std::string model = r["roles_model"].as_string();
            const std::vector<std::string> roles = roles_of(r);
            if (!model_identifier(model) || roles.empty())
            {
                remove_file(albireo_restore_file());
                return true;
            }
            if (!give_back(model, roles, r["background"].as_string(), r["tries"].as_int(0)))
                return false;
            remove_file(albireo_restore_file());
            if (settled)
                *settled = true;
            return true;
        }
        const std::string general = overview["selected"]["general"].as_string();
        const std::string previous = r["previous"].as_string();
        const bool former = albireo_identifier(previous);
        const bool released = r["released"].as_bool(false);
        // The teacher still serves the general function, which the generation gave it.
        const bool ours = model_identifier(general) && to_hex(sha256(general)) == r["teacher"].as_string();
        json body = json::object();
        body["role"] = "general";
        const auto activate_former = [&] {
            out = json();
            return former && send_stoppable(albireo, "/albireo/v1/models/" + previous + "/activate", body, out,
                error, 900, stopping);
        };
        // A refusal that lasts: the former model removed, being removed or of another kind.
        const auto lasting = [&] {
            const std::string code = out["code"].as_string();
            return code == "not_installed" || code == "being_deleted" || code == "unknown_role" ||
                code == "needs_embedding_model" || code == "embedding_model_only";
        };
        const auto later = [&](const std::string& what) {
            if (now() - restore_logged_ > 3600)
            {
                log_error("distillation: " + what + " (" + albireo_refusal(out, error) + "); the prober tries again");
                restore_logged_ = now();
            }
            return false;
        };
        bool restored = false, lost = false;
        // What came of the general function, said once it settled.
        const auto tell = [&] {
            if (restored)
                log_info("distillation: Albireo took back its general model");
            else if (lost)
                log_error("distillation: Albireo could not take back its former general model (" +
                    albireo_refusal(out, error) + "); the function goes to its default model");
        };
        /*
            The functions of the user that the record keeps, given back to their model once the general function
            settled (0.10.0): false, the record kept for those left, when a stop came first.
        */
        const auto give_back_kept = [&] {
            const std::string model = r["roles_model"].as_string();
            const std::vector<std::string> roles = roles_of(r);
            return !model_identifier(model) || roles.empty() || give_back(model, roles, r["background"].as_string(), 0);
        };
        /*
            A release of the teacher that a stop cut (releasing, 0.10.0): a teacher that left the general function
            since goes on as a release whose former model waits, its functions given back once that function settles;
            one that holds it still is released again below. So is a released teacher that holds the general function
            again when Albireo gave it that function on its own (albireo_choice, above); a user chose it otherwise.
        */
        const bool cut = !released && !ours && r["releasing"].as_bool(false);
        const bool take_back = ours && (!released || noted["albireo_choice"].as_string() == general);
        // What Albireo gives the general function itself: none, its model in the background, noted or now, its choice.
        const std::string background_now = static_cast<const json&>(overview)["background"].as_string();
        const auto albireo_own = [&](const std::string& model) {
            return model.empty() || model == noted["background"].as_string() || model == background_now ||
                model == noted["albireo_choice"].as_string();
        };
        // What Albireo may give a free general function on its own, noted: the models installed, 64 at most.
        const auto note_albireo = [&](const json& view) {
            json installed = json::array();
            for (const json& m : view["models"].elements())
                if (m["installed"].as_bool(false) && albireo_identifier(m["id"].as_string()))
                    installed.push_back(to_hex(sha256(m["id"].as_string())));
            if (installed.size() <= 64)
                r["installed"] = installed;
            else
                r.erase("installed");
            // A status Albireo does not tell leaves nothing noted, which no later look then differs from.
            if (look())
            {
                r["albireo_started"] = started_now;
                r["catalog_time"] = catalog_now;
                r["albireo_offline"] = offline_now;
            }
            else
                for (const char* field : {"albireo_started", "catalog_time", "albireo_offline"})
                    r.erase(field);
        };
        if (!take_back && (released || cut))
        {
            /*
                The teacher left every function already, and the former model waits for Albireo to take it: the
                prober asks again once in ten minutes at most, a generation and the uninstallation at once, while
                the general function stays the one Albireo gave when the teacher left; a model chosen since keeps
                it. A change between the status read above and the overview is left to the next look.
            */
            if (left_free && looked && started_now > 0 && general != general_looked)
                return false;
            if (!r.contains("released_general"))
            {
                /*
                    A record that says nothing of it, a release that a stop cut or whose answer did not come back:
                    the release left the general function to the background model of Albireo, or to none, which the
                    record notes before the release (0.10.0), so that any other general model is one the user chose
                    since, which keeps the function. What Albireo serves now becomes the reference otherwise, and for a
                    record of an earlier version, written before the former model is asked for, so that a model the
                    user chooses afterwards keeps the function.
                */
                /*
                    A model that took the function the release left free, which Albireo gave it on its own (above),
                    and the look of this pass, noted with the release as at any look; a change between the status
                    and the overview is left to the next look.
                */
                if (left_free && look() && general != general_looked)
                    return false;
                if (left_free && seen_before.empty() && albireo_took(general))
                    r["albireo_choice"] = general;
                if (left_free && look())
                    note_look();
                const bool chosen_since = noted.contains("background") && !albireo_own(general);
                const std::string reference = chosen_since ? noted["background"].as_string() : general;
                r["released"] = true;
                r["released_general"] = reference;
                if (!keep(r))
                {
                    log_error("distillation: the record of the general model of Albireo cannot be written: " +
                        to_choose(r));
                    remove_file(albireo_restore_file());
                    if (given_up)
                        for (const std::string& role : roles_of(r))
                            given_up->push_back(role);
                    if (!roles_of(r).empty())
                        spare(r["roles_model"].as_string());
                    return false;
                }
            }
            const std::string reference = static_cast<const json&>(r)["released_general"].as_string();
            if (general != reference && !(albireo_own(general) && albireo_own(reference)))
            {
                // The general function settled by the user; the functions of the user go back to the teacher.
                log_info("distillation: the general model of Albireo was chosen again since the teacher left it");
                if (!give_back_kept())
                    return false;
                remove_file(albireo_restore_file());
                if (settled)
                    *settled = true;
                return true;
            }
            if (throttled && now() - restore_tried_ < 600)
                return false;
            restore_tried_ = now();
            // Without a former model, the general function stays the default one Albireo gave.
            restored = activate_former();
            if (!restored && former && (!out.is_object() || !lasting()))
                return later("Albireo did not take back its former general model yet");
            lost = !restored && former;
            if (!give_back_kept())
            {
                tell();
                return false;
            }
        }
        else if (take_back)
        {
            /*
                The functions of the user that an earlier release of this teacher left in the record, when Albireo gave
                it the general function again (0.10.0): they go back to it with those it holds once that function
                settles.
            */
            std::vector<std::string> earlier;
            if (noted["roles_model"].as_string() == general)
                earlier = roles_of(r);
            restored = activate_former();
            // Without an answer of Albireo, the prober tries again later.
            if (!restored && former && !out.is_object())
                return later("Albireo did not take back its general model");
            if (restored && !give_back(general, earlier, noted["background"].as_string(), 0))
            {
                tell();
                return false;
            }
            if (!restored)
            {
                /*
                    Without a former model, or with one that Albireo no longer takes, the teacher leaves every
                    function to the default models of Albireo, which then unloads it, unless the user had chosen it
                    for a function of its own, which it keeps once the general function is settled. A former model
                    that failed to load beside the teacher, or another refusal, is asked again once the teacher has
                    left and freed its memory; when it fails again for a passing reason, the record says that the
                    teacher left and what Albireo serves since, and the prober asks for the former model again,
                    the functions of the user left to the models of Albireo until it comes back.
                */
                const bool lasts = !former || lasting();
                // The functions the user had chosen the teacher for, which the release gives to the models that
                // come with Albireo, those of an earlier release first.
                const json& view = overview;
                std::vector<std::string> own_roles = earlier;
                for (const auto& kv : view["selected"].items())
                    if (kv.first != "general" && kv.second.as_string() == general &&
                            std::find(own_roles.begin(), own_roles.end(), kv.first) == own_roles.end())
                        own_roles.push_back(kv.first);
                /*
                    The record says first that the teacher is being released, with those functions (0.10.0): a stop
                    during the release, or during the request for the former model that follows, leaves them to the
                    next pass, which gives them back once the general function settled. What an earlier release
                    noted goes.
                */
                json names = json::array();
                for (const std::string& role : own_roles)
                    names.push_back(role);
                for (const char* stale : {"released", "released_general", "background", "installed",
                        "albireo_started", "albireo_choice", "seen_general", "catalog_time", "albireo_offline",
                        "online_at"})
                    r.erase(stale);
                r["releasing"] = true;
                r["roles_model"] = general;
                r["roles_left"] = names;
                /*
                    What the release leaves the functions, when the overview of Albireo says it, and without a model
                    in the background, what Albireo may give the free general function on its own.
                */
                if (view.contains("background"))
                {
                    r["background"] = view["background"].as_string();
                    if (view["background"].as_string().empty())
                        note_albireo(view);
                }
                if (!keep(r))
                    log_error("distillation: the record of the general model of Albireo cannot be written: a stop "
                        "during the release of the teacher would leave the functions of the user to the models of "
                        "Albireo");
                out = json();
                if (!send_stoppable(albireo, "/albireo/v1/models/" + general + "/deactivate", json::object(), out,
                        error, 120, stopping))
                    return later("Albireo did not release the teacher");
                if (!lasts)
                {
                    restored = activate_former();
                    if (!restored && (!out.is_object() || !lasting()))
                    {
                        /*
                            The former model waits: the record says that the teacher left and what Albireo serves
                            since, so that a model the user chooses meanwhile keeps the function. Without an answer
                            of Albireo the record says nothing of it, and the next request takes what Albireo serves
                            then as that model. The functions the user had chosen the teacher for stay with the
                            models of Albireo while the general function waits, kept in the record: giving them back
                            here would load the teacher again, and the memory it took is what the former model waits
                            for.
                        */
                        json now_served;
                        std::string served_error;
                        const bool told = albireo.get("/albireo/v1/models", now_served, served_error, 30);
                        r["released"] = true;
                        if (told)
                            r["released_general"] = now_served["selected"]["general"].as_string();
                        restore_tried_ = now();
                        if (!keep(r))
                        {
                            log_error("distillation: the record of the general model of Albireo cannot be written: " +
                                to_choose(r));
                            remove_file(albireo_restore_file());
                            if (given_up)
                                for (const std::string& role : roles_of(r))
                                    given_up->push_back(role);
                            if (!roles_of(r).empty())
                                spare(r["roles_model"].as_string());
                            return false;
                        }
                        return later("Albireo did not take back its former general model yet");
                    }
                }
                lost = !restored && !previous.empty();
                /*
                    The general function is settled, so the functions of the user go back to the teacher, which
                    Albireo loads again for them.
                */
                if (!give_back(general, own_roles, r["background"].as_string(), 0))
                {
                    tell();
                    return false;
                }
            }
        }
        // Otherwise the function changed hands before the release (the user chose another model): nothing to give
        // back.
        tell();
        remove_file(albireo_restore_file());
        if (settled)
            *settled = true;
        return true;
    }

    void training_service::fetch_teacher(albireo_link& albireo, const std::string& model, json& overview,
        const std::function<bool()>& stopped, const std::function<void(long long)>& progress)
    {
        const json* entry = model_entry(overview, model);
        if (entry && (*entry)["installed"].as_bool(false))
            return;
        // A download of the teacher already under way is someone else's: a stop leaves it.
        bool started = true;
        for (const json& d : overview["downloads"].elements())
            if (d["id"].as_string() == model && download_running(d))
                started = false;
        std::string error;
        json out;
        if (!albireo.send("POST", "/albireo/v1/models/" + model + "/download", json::object(), out, error, 60))
            throw std::runtime_error("the download of the teacher: " + albireo_refusal(out, error));
        int silent = 0;
        for (;;)
        {
            for (int w = 0; w < 50 && !stopped(); ++w)
                Sleep(100);
            if (stopped())
            {
                if (started)
                {
                    json cancelled;
                    std::string why;
                    if (!albireo.send("DELETE", "/albireo/v1/models/" + model + "/download", json::object(),
                            cancelled, why, 30))
                        log_error("distillation: the download of a teacher could not be cancelled (" +
                            albireo_refusal(cancelled, why) + ")");
                }
                return;
            }
            if (!albireo.get("/albireo/v1/models", overview, error, 30))
            {
                if (++silent > 24)
                    throw std::runtime_error("Albireo stopped answering during a download");
                continue;
            }
            silent = 0;
            entry = model_entry(overview, model);
            if (entry && (*entry)["installed"].as_bool(false))
                return;
            for (const json& d : overview["downloads"].elements())
                if (d["id"].as_string() == model)
                {
                    const std::string state = d["state"].as_string();
                    if (state == "error" || state == "cancelled")
                        throw std::runtime_error("the download of the teacher ended: " + (state == "error" ?
                            albireo_refusal(d, std::string()) : state));
                    // A percentage, never the sizes, which would tell the model.
                    const double total = d["total"].as_double(0);
                    if (progress)
                        progress(total > 0 ? static_cast<long long>(100 * d["received"].as_double(0) / total) : 0ll);
                }
        }
    }

    void training_service::serve_teacher(albireo_link& albireo, const std::string& model,
        const std::function<void()>& loading, const std::function<bool()>& stopped)
    {
        // A stop of the service or of the work that asks for the teacher ends the loading at once (0.10.0).
        const std::function<bool()> stopping = [this, &stopped] {
            return service_stops_.load() || uninstalling_.load() || (stopped && stopped());
        };
        std::string error;
        json served, overview;
        if (!albireo.get("/v1/models", served, error, 30))
            throw std::runtime_error(albireo_refusal(served, error));
        if (served_by(served, model))
            return;
        if (loading)
            loading();
        std::lock_guard<std::mutex> lock(albireo_model_m_);
        // A record a former teacher left goes first: the model the function had is never lost.
        if (!restore_locked(albireo))
            throw std::runtime_error("Albireo has not taken back the general model a teacher replaced");
        if (!albireo.get("/albireo/v1/models", overview, error, 30))
            throw std::runtime_error(albireo_refusal(overview, error));
        // The record goes sealed: the model the function had, and the digest of the teacher.
        json record = json::object();
        record["previous"] = overview["selected"]["general"];
        record["teacher"] = to_hex(sha256(model));
        if (!write_file_atomic(albireo_restore_file(), dpapi_seal(record.dump())))
            throw std::runtime_error("the record of the general model of Albireo cannot be written");
        json body = json::object(), out;
        body["role"] = "general";
        if (!send_stoppable(albireo, "/albireo/v1/models/" + model + "/activate", body, out, error, 900, stopping))
            throw std::runtime_error(stopping() ? std::string("the loading of the teacher stopped") :
                "Albireo did not load the teacher: " + albireo_refusal(out, error));
        if (!albireo.get("/v1/models", served, error, 30) || !served_by(served, model))
            throw std::runtime_error("Albireo does not serve the teacher");
    }

    teacher_answer training_service::ask_teacher(albireo_link& albireo, const std::string& model,
        const std::string& instructions, const std::string& question, long long max_tokens, double temperature,
        unsigned long seed, const std::function<bool()>& stopped, bool student)
    {
        json body = json::object(), messages = json::array();
        if (!instructions.empty())
        {
            json m = json::object();
            m["role"] = "system";
            m["content"] = instructions;
            messages.push_back(m);
        }
        json u = json::object();
        u["role"] = "user";
        u["content"] = question;
        messages.push_back(u);
        body["model"] = model;
        body["messages"] = messages;
        body["max_tokens"] = max_tokens;
        body["temperature"] = temperature;
        body["top_p"] = 0.9;
        body["seed"] = static_cast<long long>(seed & 0x7fffffff);
        body["stream"] = false;
        // No reasoning, which would take the tokens of the answer; the requests of the people of this computer go
        // first.
        body["think"] = false;
        body["priority"] = "background";
        teacher_answer a;
        std::string why;
        /*
            A request of the student waits as long as an answer of max_tokens takes at two tokens a second, five
            minutes at least and an hour at most. A request that took that long is not sent again, its seed giving
            the same answer: it counts as an answer cut by its length.
        */
        const int timeout = student ? static_cast<int>(std::min<long long>(3600, std::max<long long>(300,
            120 + max_tokens / 2))) : 900;
        for (int attempt = 0; attempt < 10 && !stopped(); ++attempt)
        {
            json out;
            bool sent = false;
            const auto started = std::chrono::steady_clock::now();
            {
                // The requests of the student, which the prober tells from those of the people of this computer:
                // under way first, then counted, until its answer comes.
                struct flight
                {
                    std::atomic<long>* n;
                    ~flight()
                    {
                        if (n)
                            --*n;
                    }
                } counted{nullptr};
                if (student)
                {
                    ++student_in_flight_;
                    counted.n = &student_in_flight_;
                    ++student_asked_;
                }
                // A stop closes the connection, and Albireo cancels the question within a second.
                sent = send_stoppable(albireo, "/v1/chat/completions", body, out, why, timeout, stopped);
                // Albireo sees the client of a question cut short leave within a second: the question stays under
                // way for the prober until then.
                if (!sent && student && why == "stopped")
                    Sleep(1500);
            }
            if (sent)
            {
                for (const json& c : out["choices"].elements())
                {
                    a.text = c["message"]["content"].as_string();
                    a.finish = c["finish_reason"].as_string();
                    break;
                }
                a.ok = true;
                return a;
            }
            // Read through a constant view, which leaves an answer without a body as it came.
            const std::string code = static_cast<const json&>(out)["error"]["code"].as_string();
            if (code == "context_length_exceeded")
            {
                // A question too long for the teacher: refused as an answer cut short.
                a.ok = true;
                a.finish = "length";
                return a;
            }
            if (code == "model_not_found")
            {
                a.error = "Albireo no longer serves the teacher (its general model changed meanwhile)";
                return a;
            }
            if (!out.is_object() && std::chrono::steady_clock::now() - started >= std::chrono::seconds(timeout - 5))
            {
                a.ok = true;
                a.finish = "length";
                return a;
            }
            why = albireo_refusal(out, why);
            for (int w = 0; w < 60 && !stopped(); ++w)
                Sleep(100);
        }
        a.error = stopped() ? std::string("stopped") : "no answer after ten requests: " + why;
        return a;
    }

    teacher_scores training_service::score_teacher(albireo_link& albireo, const std::string& model,
        const std::string& instructions, const std::vector<dialogue_turn>& turns, const std::string& answer,
        const std::function<bool()>& stopped, bool student)
    {
        // The messages the answer came after, as the teacher read them, then the answer itself.
        json body = json::object(), messages = json::array();
        if (!instructions.empty())
        {
            json m = json::object();
            m["role"] = "system";
            m["content"] = instructions;
            messages.push_back(m);
        }
        for (const dialogue_turn& t : turns)
        {
            json m = json::object();
            m["role"] = t.role == "question" ? "user" : "assistant";
            m["content"] = t.text;
            messages.push_back(m);
        }
        json a = json::object();
        a["role"] = "assistant";
        a["content"] = answer;
        messages.push_back(a);
        body["model"] = model;
        body["messages"] = messages;
        body["think"] = false;
        body["priority"] = "background";
        teacher_scores out;
        std::string why;
        // An Albireo that starts or loads its model asks for a few seconds: waited for a minute at most.
        int waits = 0;
        for (int attempt = 0; attempt < 3 && !stopped(); ++attempt)
        {
            json reply;
            bool sent = false;
            const auto asked = std::chrono::steady_clock::now();
            {
                // Counted as the questions of the student, which the prober tells from those of the people of this
                // computer.
                struct flight
                {
                    std::atomic<long>* n;
                    ~flight()
                    {
                        if (n)
                            --*n;
                    }
                } counted{nullptr};
                if (student)
                {
                    ++student_in_flight_;
                    counted.n = &student_in_flight_;
                    ++student_asked_;
                }
                // The text is read and never written: a few seconds, ten minutes at most on a slow computer.
                sent = send_stoppable(albireo, "/albireo/v1/score", body, reply, why, 600, stopped);
                if (!sent && student && why == "stopped")
                    Sleep(1500);
            }
            if (sent)
            {
                // Read through a constant view, which adds no member to the answer and so moves none of them.
                const json& scored = reply;
                const json& bytes = scored["bytes"];
                const json& values = scored["logprobs"];
                if (!bytes.is_array() || !values.is_array() || bytes.size() != values.size())
                {
                    out.error = "Albireo gave scores out of their form";
                    return out;
                }
                for (const json& b : bytes.elements())
                    out.bytes.push_back(static_cast<int>(std::max<long long>(0, std::min<long long>(1 << 20,
                        b.as_int(0)))));
                // A value outside the log probabilities a float holds reads as none, which the check refuses.
                for (const json& v : values.elements())
                {
                    const double d = v.is_number() ? v.as_double() : 1.0;
                    out.log_probs.push_back(d <= 0 && d > -1e30 ? static_cast<float>(d) :
                        std::numeric_limits<float>::quiet_NaN());
                }
                out.ok = true;
                return out;
            }
            // An Albireo older than 1.1.8 knows no such request: a 404 without a body.
            if (!reply.is_object() && why == "status 404")
            {
                out.error = "unavailable";
                return out;
            }
            const std::string code = static_cast<const json&>(reply)["error"]["code"].as_string();
            if (code == "model_not_found")
            {
                out.error = "Albireo no longer serves the teacher (its general model changed meanwhile)";
                return out;
            }
            const bool loading = code == "starting" || code == "model_loading";
            // A text the teacher cannot score, longer than its context or whose tokens do not write it back.
            if (reply.is_object() && code != "engine_busy" && code != "not_scored" && !loading)
            {
                out.error = albireo_refusal(reply, why);
                return out;
            }
            // A request that reached its ten minutes is not asked again: the teacher would be held thirty. A request
            // cut by a pause is asked again.
            if (!reply.is_object() && why != "stopped" && !stopped() &&
                    std::chrono::steady_clock::now() - asked >= std::chrono::seconds(590))
            {
                out.error = "Albireo did not score the answer within ten minutes";
                return out;
            }
            if (loading && waits < 10)
            {
                ++waits;
                --attempt;
            }
            why = albireo_refusal(reply, why);
            for (int w = 0; w < 60 && !stopped(); ++w)
                Sleep(100);
        }
        out.error = stopped() ? std::string("stopped") : "no probabilities after three requests: " + why;
        return out;
    }

    teacher_services::preparation training_service::student_prepare(const std::string& model,
        const local_policy& policy, const std::function<bool()>& stop)
    {
        teacher_services::preparation p;
        {
            // The generation of the master and that of the student take turns: one holds Albireo at a time.
            std::lock_guard<std::mutex> lock(distillation_m_);
            if (distillation_running_ || removing_teachers_ || uninstalling_ || service_stops_)
            {
                p.reason = "busy";
                return p;
            }
            student_teacher_ = true;
        }
        // The record of the teachers stays with this preparation: the prober removes none of them meanwhile. The end
        // of the former subscription, if its note waits, is written before this one holds its teachers (0.10.0).
        std::lock_guard<std::mutex> teachers(teachers_m_);
        try
        {
            apply_teachers_forgotten_locked(false);
        }
        catch (const std::exception& e)
        {
            log_error(std::string("distillation: ") + e.what());
        }
        const auto stopped = [&] { return stop() || uninstalling_.load() || service_stops_.load(); };
        if (!model_identifier(model))
        {
            p.reason = "teacher";
            return p;
        }
        albireo_link albireo;
        /*
            The functions Albireo gave a teacher at an install that a stop cut short of their release go back first,
            whatever the teacher of this preparation (0.10.0): the student waits while they stay.
        */
        {
            json noted = read_teachers_locked();
            if (!release_installed_locked(albireo, noted, stopped, true))
            {
                p.reason = "busy";
                p.detail = "the functions Albireo gave a teacher at its install have not gone back yet";
                return p;
            }
        }
        json overview;
        std::string error;
        if (!albireo.get("/albireo/v1/models", overview, error, 30))
        {
            p.reason = "albireo";
            p.detail = albireo_refusal(overview, error);
            return p;
        }
        // A text of the catalog for the window of this computer, 128 bytes at most, cut between two characters.
        const auto bounded = [](std::string t) {
            if (t.size() > 128)
            {
                size_t cut = 128;
                while (cut > 0 && (static_cast<unsigned char>(t[cut]) & 0xC0) == 0x80)
                    --cut;
                t.resize(cut);
            }
            return t;
        };
        const json* entry = model_entry(overview, model);
        if (!entry)
        {
            p.reason = "teacher";
            p.detail = "the catalog of Albireo holds no generative model of this identifier";
            return p;
        }
        // A model the people of this computer imported is theirs: a master names only the models of the catalog of
        // Albireo, and those that come with it.
        const std::string source = (*entry)["source"].str();
        if (!source.empty() && source != "catalog" && source != "builtin")
        {
            p.reason = "teacher";
            p.detail = "the model was imported on this computer, and a teacher comes from the catalog of Albireo";
            return p;
        }
        // An installed teacher is the file its entry names, in the catalog or in the models that come with
        // Albireo: a file imported under the identifier of an entry has a digest of its own.
        const bool installed = (*entry)["installed"].as_bool(false);
        if (installed)
        {
            const std::string local = (*entry)["local_sha256"].str(), listed = (*entry)["sha256"].str();
            if (local.empty() || local != listed)
            {
                p.reason = "teacher";
                p.detail = "the model installed is not the file its entry of Albireo names, which an update of the "
                    "model in Albireo brings";
                return p;
            }
        }
        const std::string license = (*entry)["license"].str();
        p.name = bounded((*entry)["name"].str());
        p.publisher = bounded((*entry)["publisher"].str());
        p.license = bounded(license);
        // The whole text of the license is checked; a model that names none passes no policy that refuses some.
        const std::string refused = refused_license(policy, license);
        if (!refused.empty() || (license.find_first_not_of(" \t\r\n\v\f") == std::string::npos &&
                !policy.refused_licenses.empty()))
        {
            p.reason = "license";
            p.detail = refused.empty() ? std::string("the catalog of Albireo names no license for the model, and the "
                "policy of this computer refuses some") : "the policy of this computer refuses the licenses that hold "
                "\"" + refused + "\"";
            return p;
        }
        const unsigned long long size = static_cast<unsigned long long>((*entry)["total_size"].as_int(0));
        const std::string digest = to_hex(sha256(model));
        // Whether this preparation noted the teacher for its download, and whether Albireo holds it now.
        bool downloading = false;
        const auto installed_now = [&] {
            json now_held;
            std::string why;
            if (!albireo.get("/albireo/v1/models", now_held, why, 30))
                return false;
            const json* e = model_entry(now_held, model);
            return e && (*e)["installed"].as_bool(false);
        };
        /*
            The teacher on the devices of the computer, as Albireo rates it, and beside the floor of memory of the
            protection, the general model it replaces leaving its room: a teacher beyond it would pause the computer
            as soon as Albireo loads it, and be given back. False with the reason in p.
        */
        const auto fits = [&](const json& view, teacher_services::preparation& refusal) {
            const json* rated = model_entry(view, model);
            const std::string fit = rated ? (*rated)["fit"]["code"].as_string() : std::string();
            if (fit == "too_large")
            {
                refusal.reason = "space";
                refusal.detail = "no device of this computer holds the teacher, as Albireo rates it";
                return false;
            }
            // A teacher a card holds takes nothing of the memory of the computer.
            if (!rated || fit == "card" || loaded_model(view, model))
                return true;
            double floor = 0.2;
            {
                std::lock_guard<std::mutex> lock(m_);
                floor = settings_.resources.memory_floor;
            }
            unsigned long long freed = 0;
            std::string general = view["active"]["general"].as_string();
            if (general.empty())
                general = view["selected"]["general"].as_string();
            const json* former = loaded_model(view, general) ? model_entry(view, general) : nullptr;
            if (former)
                freed = static_cast<unsigned long long>((*former)["total_size"].as_int(0));
            MEMORYSTATUSEX memory = {};
            memory.dwLength = sizeof(memory);
            if (GlobalMemoryStatusEx(&memory) && memory.ullTotalPhys > 0 &&
                    static_cast<double>(memory.ullAvailPhys) + static_cast<double>(freed) -
                    1.1 * static_cast<double>(size) < floor * static_cast<double>(memory.ullTotalPhys))
            {
                refusal.reason = "space";
                refusal.detail = "the memory of this computer would fall under the floor of its protection with the "
                    "teacher loaded";
                return false;
            }
            return true;
        };
        const auto forget_digest = [&] {
            try
            {
                json record = read_teachers_locked();
                json left = json::array();
                for (const json& t : record["teachers"].elements())
                    if (t.as_string() != digest)
                        left.push_back(t);
                record["teachers"] = left;
                write_teachers_locked(record);
            }
            catch (const std::exception& e)
            {
                log_error(std::string("distillation: ") + e.what());
            }
        };
        try
        {
            json record = read_teachers_locked();
            bool noted = false;
            for (const json& t : record["teachers"].elements())
                noted = noted || t.as_string() == digest;
            if (installed)
            {
                // A teacher a former subscription downloaded, which this one uses again.
                if (noted && !record["held"].as_bool(false))
                {
                    record["held"] = true;
                    write_teachers_locked(record);
                }
            }
            else
            {
                // Checked before the download too, so that a teacher this computer cannot hold is never downloaded.
                if (!fits(overview, p))
                    return p;
                if (size > teacher_bytes_per_day)
                {
                    p.reason = "space";
                    p.detail = "the teacher is larger than the bytes a computer downloads for its subscriptions in a "
                        "day";
                    return p;
                }
                // A download of Albireo under way goes first: the teacher waits for its end.
                for (const json& d : overview["downloads"].elements())
                    if (download_running(d))
                    {
                        p.reason = "busy";
                        p.detail = "Albireo downloads a model";
                        return p;
                    }
                // Eight downloads and 64 GiB a day at most, however often a master changes the teacher of this
                // computer.
                unsigned long long day_bytes = 0;
                for (const json& d : record["downloads"].elements())
                    day_bytes += static_cast<unsigned long long>(d[1].as_int(0));
                if (record["downloads"].size() >= 8 || day_bytes + size > teacher_bytes_per_day)
                {
                    p.reason = "busy";
                    p.detail = "the teachers downloaded for the subscriptions of this computer reached the bound of a "
                        "day";
                    return p;
                }
                // One teacher downloaded at a time: those noted before leave Albireo first.
                if (!record["teachers"].empty())
                {
                    remove_teachers_locked(albireo, digest, false);
                    record = read_teachers_locked();
                    if (!albireo.get("/albireo/v1/models", overview, error, 30))
                    {
                        p.reason = "albireo";
                        p.detail = albireo_refusal(overview, error);
                        return p;
                    }
                }
                /*
                    The room of the volume of the models of Albireo, which its overview tells: the size of the
                    teacher and a tenth more, with a tenth of the volume left free besides, as the folder of a model
                    it downloaded gives it, 2 GiB when none tells it (the models that come with Albireo lie in its
                    own folder).
                */
                long long free_bytes = overview["free"].as_int(-1);
                unsigned long long kept = 2ULL << 30;
                for (const json& m : overview["models"].elements())
                {
                    const std::string file = m["file"].as_string();
                    if (!m["installed"].as_bool(false) || m["builtin"].as_bool(false) || file.empty())
                        continue;
                    const size_t slash = file.find_last_of("\\/");
                    ULARGE_INTEGER available = {}, total = {};
                    if (slash != std::string::npos && GetDiskFreeSpaceExW(widen(file.substr(0, slash + 1)).c_str(),
                            &available, &total, nullptr))
                    {
                        kept = total.QuadPart / 10;
                        if (free_bytes < 0)
                            free_bytes = static_cast<long long>(available.QuadPart);
                    }
                    break;
                }
                if (free_bytes >= 0 && size + size / 10 + kept > static_cast<unsigned long long>(free_bytes))
                {
                    p.reason = "space";
                    p.detail = "the volume of the models of Albireo leaves " + std::to_string(free_bytes >> 20) +
                        " MiB";
                    return p;
                }
                // Noted before it is downloaded: the end of the subscription removes it, whatever stops meanwhile.
                if (!noted)
                    record["teachers"].push_back(digest);
                // A teacher the subscriptions manage again is no longer one kept for the user (0.10.0).
                spare_teacher(digest, false);
                // The functions no model holds now, which Albireo gives the teacher at its install (0.10.0).
                json free_roles = json::array();
                for (const char* role : {"general", "code", "security"})
                    if (static_cast<const json&>(overview)["selected"][role].as_string().empty())
                        free_roles.push_back(std::string(role));
                record["fresh"] = digest;
                record["free"] = free_roles;
                record["held"] = true;
                json download = json::array();
                download.push_back(static_cast<long long>(now_unix()));
                download.push_back(static_cast<long long>(size));
                record["downloads"].push_back(download);
                write_teachers_locked(record);
                downloading = true;
            }
            fetch_teacher(albireo, model, overview, stopped, nullptr);
            if (downloading && !installed_now())
            {
                // A download cut short leaves the record: the people of the computer may download that model later.
                forget_digest();
                p.reason = stopped() ? "busy" : "failed";
                return p;
            }
            // The functions Albireo gave the teacher at its install go back before it serves, the install awaited.
            if (downloading && !release_installed_locked(albireo, record, stopped, true))
            {
                p.reason = "busy";
                p.detail = "the functions Albireo gave the teacher at its install have not gone back yet";
                return p;
            }
            // The download goes on through a pause of the protection, which Albireo would otherwise start again
            // from nothing; the teacher is loaded once the protection lets the computer compute.
            while (!computing_ && !stopped())
                Sleep(1000);
            if (stopped())
            {
                p.reason = "busy";
                return p;
            }
            // The memory of the computer again, which changed during the download.
            json now_held;
            if (albireo.get("/albireo/v1/models", now_held, error, 30) && !fits(now_held, p))
                return p;
            serve_teacher(albireo, model, nullptr, stopped);
        }
        catch (const std::exception& e)
        {
            p.reason = stopped() ? "busy" : "failed";
            p.detail = e.what();
            if (downloading && !installed_now())
                forget_digest();
        }
        return p;
    }

    void training_service::forget_teachers_locked(long long ended)
    {
        json record = read_teachers_locked();
        if (!record["held"].as_bool(false))
            return;
        record["held"] = false;
        record["ended"] = ended;
        write_teachers_locked(record);
    }

    void training_service::apply_teachers_forgotten_locked(bool kept)
    {
        const long long ended = teachers_forgotten_at_.exchange(0);
        if (ended == 0)
            return;
        try
        {
            forget_teachers_locked(ended);
        }
        catch (...)
        {
            // Written by the next holder; a preparation drops it, as it holds the teachers for its subscription.
            long long none = 0;
            if (kept)
                teachers_forgotten_at_.compare_exchange_strong(none, ended);
            throw;
        }
    }

    json training_service::read_teachers_locked()
    {
        json r = json::object();
        std::string sealed;
        if (read_file(albireo_teachers_file(), sealed, 1 << 16))
        {
            try
            {
                r = json::parse_or_null(dpapi_open(sealed));
            }
            catch (const std::exception&)
            {
                r = json();
            }
            if (!r.is_object())
            {
                remove_file(albireo_teachers_file());
                log_error("distillation: a record of teachers that this service did not seal was removed");
                r = json::object();
            }
        }
        // What this service writes alone: digests of 64 hexadecimal digits, the downloads of the last day (time and
        // bytes).
        json teachers = json::array(), downloads = json::array();
        for (const json& t : r["teachers"].elements())
        {
            const std::string d = t.as_string();
            if (d.size() == 64 && d.find_first_not_of("0123456789abcdef") == std::string::npos && teachers.size() < 64)
                teachers.push_back(d);
        }
        const long long at = static_cast<long long>(now_unix());
        for (const json& d : r["downloads"].elements())
            if (d.is_array() && at - d[0].as_int(0) < 24 * 3600 && d[1].as_int(-1) >= 0 && downloads.size() < 64)
            {
                json one = json::array();
                one.push_back(d[0].as_int(0));
                one.push_back(d[1].as_int(0));
                downloads.push_back(one);
            }
        json out = json::object();
        out["held"] = r["held"].as_bool(false);
        out["ended"] = r["ended"].as_int(0);
        out["teachers"] = teachers;
        out["downloads"] = downloads;
        // The teacher whose install may give it functions of the user, and the functions free before its download.
        const json& in = r;
        const std::string fresh = in["fresh"].as_string();
        if (fresh.size() == 64 && fresh.find_first_not_of("0123456789abcdef") == std::string::npos)
        {
            json free_roles = json::array();
            for (const json& role : in["free"].elements())
                if (role.as_string() == "general" || role.as_string() == "code" || role.as_string() == "security")
                    free_roles.push_back(role.as_string());
            out["fresh"] = fresh;
            out["free"] = free_roles;
        }
        return out;
    }

    void training_service::write_teachers_locked(json record)
    {
        if (record["teachers"].empty() && record["downloads"].empty() && !record["held"].as_bool(false) &&
                static_cast<const json&>(record)["fresh"].as_string().empty())
        {
            remove_file(albireo_teachers_file());
            return;
        }
        if (!write_file_atomic(albireo_teachers_file(), dpapi_seal(record.dump())))
            throw std::runtime_error("the record of the teachers downloaded for the subscriptions cannot be written");
    }

    bool training_service::release_installed_locked(albireo_link& albireo, json& record,
        const std::function<bool()>& stopped, bool wait)
    {
        const std::string fresh = static_cast<const json&>(record)["fresh"].as_string();
        if (fresh.empty())
            return true;
        const std::function<bool()> stopping = [this, &stopped] { return albireo_stops() || (stopped && stopped()); };
        json overview;
        std::string error, model;
        bool installed = false;
        // Albireo gives the functions while it installs the teacher, its download still under way until then.
        for (int tick = 0;; ++tick)
        {
            if (!albireo.get("/albireo/v1/models", overview, error, 30))
                return false;
            const json& view = overview;
            model.clear();
            installed = false;
            for (const json& m : view["models"].elements())
                if (model_identifier(m["id"].as_string()) && to_hex(sha256(m["id"].as_string())) == fresh)
                {
                    model = m["id"].as_string();
                    installed = m["installed"].as_bool(false);
                }
            bool running = false;
            for (const json& d : view["downloads"].elements())
                running = running || (!model.empty() && d["id"].as_string() == model && download_running(d));
            if (!running)
                break;
            if (!installed || !wait || tick >= 1800 || stopping())
                return false;
            Sleep(500);
        }
        const json& view = overview;
        if (installed)
        {
            // The functions the teacher holds, each free before its download unless one was chosen since.
            std::vector<std::string> given;
            bool chosen = false;
            for (const auto& kv : view["selected"].items())
                if (kv.second.as_string() == model)
                {
                    bool was_free = false;
                    for (const json& role : static_cast<const json&>(record)["free"].elements())
                        was_free = was_free || role.as_string() == kv.first;
                    if (was_free)
                        given.push_back(kv.first);
                    else
                        chosen = true;
                }
            if (!chosen && !given.empty())
            {
                /*
                    A general function that was free goes back to the model of Albireo in the background, or free,
                    with the functions that followed it: the release of the teacher gives them so. Otherwise the
                    functions the teacher took followed the general model, which takes them.
                */
                const std::string general = view["selected"]["general"].as_string();
                json out;
                std::string why, names;
                bool back = true;
                {
                    std::lock_guard<std::mutex> lock(albireo_model_m_);
                    if (general.empty() || general == model)
                        back = !stopping() && send_stoppable(albireo, "/albireo/v1/models/" + model + "/deactivate",
                            json::object(), out, why, 120, stopping);
                    else if (!albireo_identifier(general))
                        back = false;
                    else
                        for (const std::string& role : given)
                        {
                            json body = json::object();
                            body["role"] = role;
                            out = json();
                            if (stopping() || !send_stoppable(albireo, "/albireo/v1/models/" + general + "/activate",
                                    body, out, why, 300, stopping))
                            {
                                back = false;
                                break;
                            }
                        }
                }
                for (const std::string& role : given)
                    names += (names.empty() ? "" : ", ") + role;
                if (!back)
                {
                    if (!stopping() && now() - install_logged_ > 3600)
                    {
                        log_error("distillation: the functions " + names + " that Albireo gave a teacher downloaded "
                            "for a subscription at its install did not go back (" + albireo_refusal(out, why) +
                            "); they are asked for again");
                        install_logged_ = now();
                    }
                    return false;
                }
                log_info("distillation: the functions " + names + " that Albireo gave a teacher downloaded for a "
                    "subscription at its install went back");
            }
        }
        record.erase("fresh");
        record.erase("free");
        try
        {
            write_teachers_locked(record);
        }
        catch (const std::exception& e)
        {
            // The note read again finds the functions gone.
            log_error(std::string("distillation: ") + e.what());
        }
        return true;
    }

    std::set<std::string> training_service::read_spared_locked()
    {
        std::set<std::string> spared;
        std::string sealed;
        if (!read_file(albireo_spared_file(), sealed, 1 << 16))
            return spared;
        try
        {
            const json j = json::parse_or_null(dpapi_open(sealed));
            for (const json& d : j["spared"].elements())
                if (d.is_string() && d.as_string().size() == 64 && spared.size() < 64)
                    spared.insert(d.as_string());
        }
        catch (const std::exception&)
        {
            remove_file(albireo_spared_file());
            log_error("distillation: a record of teachers kept for the user that this service did not seal was "
                "removed");
        }
        return spared;
    }

    bool training_service::write_spared_locked(const std::set<std::string>& spared)
    {
        if (spared.empty())
            return remove_file(albireo_spared_file()) || !file_exists(albireo_spared_file());
        json j = json::object(), list = json::array();
        for (const std::string& d : spared)
            list.push_back(d);
        j["spared"] = list;
        try
        {
            return write_file_atomic(albireo_spared_file(), dpapi_seal(j.dump()));
        }
        catch (const std::exception&)
        {
            return false;
        }
    }

    void training_service::spare_teacher(const std::string& digest, bool kept)
    {
        bool written = true;
        {
            std::lock_guard<std::mutex> lock(spared_m_);
            std::set<std::string> spared = read_spared_locked();
            const bool changed = kept ? spared.insert(digest).second : spared.erase(digest) > 0;
            // A 65th teacher is not noted, the record holding 64 at most.
            if (changed)
                written = spared.size() <= 64 && write_spared_locked(spared);
        }
        if (!written)
            log_error("distillation: the teachers to keep in Albireo cannot be noted");
    }

    size_t training_service::remove_teachers_locked(albireo_link& albireo, const std::string& keep, bool all,
        size_t* serving)
    {
        if (serving)
            *serving = 0;
        json record = read_teachers_locked();
        // The functions Albireo gave a teacher at its install go back first, so that it leaves as the others do.
        release_installed_locked(albireo, record, std::function<bool()>(), false);
        const size_t noted = record["teachers"].size();
        if (noted == 0)
        {
            if (all)
                remove_file(albireo_teachers_file());
            // Without a teacher noted, no teacher to keep is one the subscriptions manage (0.10.0).
            std::lock_guard<std::mutex> lock(spared_m_);
            write_spared_locked(std::set<std::string>());
            return 0;
        }
        json overview;
        std::string error;
        if (!albireo.get("/albireo/v1/models", overview, error, 30))
        {
            // The uninstallation leaves no record behind: the installer tells what Albireo may keep.
            if (all)
                remove_file(albireo_teachers_file());
            return noted;
        }
        // While Albireo has not taken back its general model, the teacher that holds it stays in the record.
        const bool restoring = file_exists(albireo_restore_file());
        /*
            The teacher the record of the general model waits to give the functions of the user back to stays as well
            (0.10.0), noted, whether or not a function serves it now.
        */
        std::string awaited;
        {
            std::string sealed;
            if (read_file(albireo_restore_file(), sealed, 1 << 16))
            {
                try
                {
                    const json waiting = json::parse_or_null(dpapi_open(sealed));
                    if (waiting["roles_left"].size() > 0 && model_identifier(waiting["roles_model"].as_string()))
                        awaited = to_hex(sha256(waiting["roles_model"].as_string()));
                }
                catch (const std::exception&)
                {
                }
            }
        }
        // A stop, or the end of the waits of an uninstallation, ends the requests under way (0.10.0): the teachers
        // not removed then stay in the record, or are counted for the installer.
        const std::function<bool()> stopping = [this] { return albireo_stops(); };
        // The teachers whose functions of the user a restore gave up leave the record and stay in Albireo (0.10.0).
        std::set<std::string> spared;
        {
            std::lock_guard<std::mutex> lock(spared_m_);
            spared = read_spared_locked();
        }
        // The models of the overview by the digest of their identifier.
        const json& view = overview;
        std::map<std::string, std::string> ids;
        for (const json& m : view["models"].elements())
        {
            const std::string id = m["id"].as_string();
            if (model_identifier(id))
                ids[to_hex(sha256(id))] = id;
        }
        /*
            The teacher whose install note stays, the functions Albireo gave it not gone back (0.10.0): it keeps its
            place in the record, but at the uninstallation, where it leaves Albireo as the others do when every
            function it holds was free before its download.
        */
        const std::string pending = static_cast<const json&>(record)["fresh"].as_string();
        const auto install_only = [&](const std::string& model) {
            bool only = true;
            for (const auto& kv : view["selected"].items())
                if (kv.second.as_string() == model)
                {
                    bool was_free = false;
                    for (const json& role : static_cast<const json&>(record)["free"].elements())
                        was_free = was_free || role.as_string() == kv.first;
                    only = only && was_free;
                }
            return only;
        };
        json left = json::array();
        size_t kept = 0, removed = 0, chosen = 0;
        for (const json& t : record["teachers"].elements())
        {
            const std::string digest = t.as_string();
            const auto found = ids.find(digest);
            const json* entry = found == ids.end() ? nullptr : model_entry(overview, found->second);
            // Whether Albireo holds the teacher, its files installed.
            const bool held = entry && (*entry)["installed"].as_bool(false);
            /*
                The teacher being prepared stays, and the one the functions of the user go back to, which the
                uninstallation, whose keep it is, counts among the teachers kept for the user.
            */
            if (digest == keep || (!awaited.empty() && digest == awaited))
            {
                if (held && (digest == awaited || all))
                    ++chosen;
                left.push_back(digest);
                continue;
            }
            if (found == ids.end())
                continue;     // Albireo no longer lists it
            const std::string& model = found->second;
            const bool noted_install = !pending.empty() && digest == pending;
            if (noted_install && !all)
            {
                left.push_back(digest);
                continue;
            }
            // A teacher whose functions were given up stays in Albireo, counted while Albireo holds it (0.10.0).
            if (spared.count(digest) > 0)
            {
                if (held)
                    ++chosen;
                continue;
            }
            // A teacher Albireo took for its work in the background, which it never deletes, is its own.
            if (held && model == view["background"].as_string())
                continue;
            if (held && selected_model(overview, model) && !(noted_install && install_only(model)))
            {
                // A function serves it: the people of the computer chose it once the former model came back.
                ++chosen;
                if (restoring && !all)
                    left.push_back(digest);
                continue;
            }
            if (stopping())
            {
                ++kept;
                if (!all)
                    left.push_back(digest);
                continue;
            }
            if (!held)
            {
                // A download of it still under way: cancelled with its partial files at the uninstallation, kept
                // in the record otherwise.
                bool running = false;
                for (const json& d : view["downloads"].elements())
                    running = running || (d["id"].as_string() == model && download_running(d));
                if (running && all)
                {
                    json out;
                    std::string why;
                    if (!send_stoppable(albireo, "/albireo/v1/models/" + model + "/download", json::object(), out, why,
                            30, stopping, "DELETE"))
                        ++kept;
                }
                else if (running)
                    left.push_back(digest);
                continue;
            }
            json out;
            std::string why;
            if (send_stoppable(albireo, "/albireo/v1/models/" + model, json::object(), out, why, 120, stopping,
                    "DELETE"))
            {
                ++removed;
                continue;
            }
            log_error("distillation: Albireo kept a teacher downloaded for a subscription (" +
                albireo_refusal(out, why) + ")");
            ++kept;
            if (!all)
                left.push_back(digest);
        }
        if (all)
            remove_file(albireo_teachers_file());
        else
        {
            record["teachers"] = left;
            write_teachers_locked(record);
        }
        if (serving)
            *serving = chosen;
        /*
            The entries read go: their teachers left the record above or were never noted, but for the teacher being
            prepared, whose download made its entry stale, and the one the restore record waits for, which a restore
            that gives its functions up spares again.
        */
        if (!spared.empty())
        {
            bool written = true;
            {
                std::lock_guard<std::mutex> lock(spared_m_);
                std::set<std::string> now_spared = read_spared_locked();
                for (const std::string& digest : spared)
                    now_spared.erase(digest);
                written = write_spared_locked(now_spared);
            }
            if (!written)
                log_error("distillation: the teachers to keep in Albireo cannot be noted");
        }
        if (removed > 0)
            log_info("distillation: " + std::to_string(removed) + " teachers downloaded for the subscriptions left "
                "Albireo");
        return kept;
    }

    void training_service::student_release()
    {
        // Only what the student took goes back: a student turned away while the master generates touches nothing.
        if (!student_teacher_)
            return;
        // The general model of Albireo goes back to the model it was; the prober gives it back later when Albireo
        // does not answer now.
        try
        {
            albireo_link albireo;
            restore_albireo_model(albireo);
        }
        catch (const std::exception& e)
        {
            log_error(std::string("distillation: the general model of Albireo waits to be given back (") + e.what() +
                ")");
        }
        std::lock_guard<std::mutex> lock(distillation_m_);
        student_teacher_ = false;
    }

    void training_service::distillation_run(const distillation_job& job)
    {
        struct running
        {
            std::atomic<bool>& flag;
            ~running() { flag = false; }
        } ends{distillation_running_};
        const size_t n = job.teachers.size();
        // The errors name a teacher by its rank and carry the codes of Albireo, never its texts; as a second barrier,
        // the identifiers, names and publishers of the teachers (names[k], filled once the overview is read) and the
        // addresses leave every error here, in one pass, the longest name first, case ignored.
        std::vector<std::vector<std::string>> names(n);
        for (size_t k = 0; k < n; ++k)
            names[k].push_back(job.teachers[k].first);
        const auto lower = [](std::string s) {
            for (char& c : s)
                if (c >= 'A' && c <= 'Z')
                    c = static_cast<char>(c - 'A' + 'a');
            return s;
        };
        const auto anonymous = [&](const std::string& s) {
            const std::string lowered = lower(s);
            std::string out;
            for (size_t i = 0; i < s.size();)
            {
                size_t best = 0, rank = 0;
                for (size_t k = 0; k < n; ++k)
                    for (const std::string& name : names[k])
                        if (name.size() >= 3 && name.size() > best && lowered.compare(i, name.size(), lower(name)) == 0)
                        {
                            best = name.size();
                            rank = k;
                        }
                if (best > 0)
                {
                    out += "teacher " + std::to_string(rank + 1);
                    i += best;
                }
                else if (lowered.compare(i, 7, "http://") == 0 || lowered.compare(i, 8, "https://") == 0)
                {
                    const size_t end = s.find_first_of(" \t\r\n)\"'", i);
                    out += "<address>";
                    i = end == std::string::npos ? s.size() : end;
                }
                else
                {
                    out += s[i++];
                }
            }
            return out;
        };
        const auto stopped = [this] {
            return distillation_stop_.load() || uninstalling_.load() || service_stops_.load();
        };
        distillation_counts counts;
        std::string failure;
        albireo_link albireo;
        std::unique_ptr<dialogue_store> store;
        /*
            What Albireo computes the answers on (0.9.0): the variant of its engine, the devices of that engine beside
            the processor, and the speed of the teacher it serves, as its status gives them, read again every 30 s at
            most while the teacher answers; empty until read.
        */
        json computing = json::object();
        std::chrono::steady_clock::time_point computing_read;
        const auto printable = [](const std::string& t, size_t most) {
            std::string out;
            for (const char c : t)
                if (c >= 0x20 && c < 0x7F && out.size() < most)
                    out += c;
            return out;
        };
        const auto read_computing = [&](const std::string& model) {
            computing_read = std::chrono::steady_clock::now();
            json status;
            std::string error;
            if (!albireo.get("/albireo/v1/status", status, error, 10) || !status.is_object())
                return;
            json c = json::object();
            const json& engine = status["engine"];
            c["variant"] = printable(engine["variant"].as_string(), 32);
            std::string devices;
            for (const json& d : engine["description"]["devices"].elements())
                if (d["type"].as_string() != "cpu" && !d["name"].as_string().empty())
                    devices += (devices.empty() ? "" : ", ") + printable(d["name"].as_string(), 80);
            c["devices"] = printable(devices, 160);
            for (const json& m : status["loaded_models"].elements())
                if (m["id"].as_string() == model)
                    c["tokens_per_second"] = m["generation_tokens_per_second"].as_double(0);
            computing = c;
        };
        const auto show = [&](const std::string& step, size_t k) {
            json v = json::object();
            v["teacher"] = static_cast<long long>(k);
            v["counts"] = counts.to_json();
            if (computing.size() > 0)
                v["computing"] = computing;
            distillation_show(step, v);
        };
        try
        {
            json overview;
            std::string error;
            if (!albireo.get("/albireo/v1/models", overview, error, 30))
                throw std::runtime_error(albireo_refusal(overview, error));
            // The names the dialogues may not hold: those of the teachers, of their models and of their publishers.
            std::vector<std::string> forbidden;
            for (size_t k = 0; k < n; ++k)
            {
                const json* entry = model_entry(overview, job.teachers[k].first);
                if (!entry)
                    throw std::runtime_error("the teacher " + std::to_string(k + 1) + " is no generative model of "
                        "Albireo");
                names[k].push_back((*entry)["name"].as_string());
                names[k].push_back((*entry)["publisher"].as_string());
                forbidden.push_back(job.teachers[k].first);
                forbidden.push_back((*entry)["name"].as_string());
                forbidden.push_back((*entry)["publisher"].as_string());
            }
            // A general model of Albireo that an earlier generation cut short did not give back goes back first.
            {
                std::lock_guard<std::mutex> lock(albireo_model_m_);
                if (!restore_locked(albireo))
                    throw std::runtime_error("Albireo has not taken back the general model an earlier generation "
                        "replaced");
            }
            std::vector<std::string> documents;
            if (!job.data_folder.empty())
            {
                // Read under the policy of this computer, which says whether they are pseudonymized.
                show("reading", 0);
                documents = master_data(job.data_folder, job.chooser, stopped);
                if (documents.empty())
                    throw std::runtime_error("the folder of the data of the master gives no document");
            }
            std::random_device device;
            store.reset(new dialogue_store(*ws_, *journal_, store_seal, store_open));
            // The pairs of preference of the generation (D18), in a store of their own that no session reads.
            dialogue_store pairs_store(*ws_, *journal_, pairs_seal, pairs_open, distillation_area(),
                "corpus/" + distillation_area() + "/preferences", true);
            // The dialogues the store holds, which the plan never writes again (D18).
            std::set<std::string> known;
            try
            {
                known = store->fingerprints(std::set<std::string>());
            }
            catch (const std::exception&)
            {
                known.clear();
            }
            distillation_plan plan(job.settings, documents, forbidden_names(forbidden),
                (static_cast<unsigned long>(device()) << 1) ^ static_cast<unsigned long>(device()), known);
            if (!documents.empty())
            {
                // What the documents gave as passages and what they left out, by reason (0.9.0).
                std::string aside;
                for (const auto& kv : plan.set_aside())
                    aside += ", " + kv.first + " " + std::to_string(kv.second);
                log_info("distillation: " + std::to_string(plan.passages()) + " passages from " +
                    std::to_string(documents.size()) + " documents" + (aside.empty() ? std::string() :
                    "; set aside" + aside.substr(1)));
            }
            documents.clear();
            for (const std::string& language : job.settings.languages)
                store->ensure_canonical(language);
            distillation_count(*store);
            std::vector<double> weights;
            for (const auto& t : job.teachers)
                weights.push_back(t.second);
            const std::vector<long long> shares = teacher_shares(weights, job.settings.dialogues);
            for (size_t k = 0; k < n && !stopped(); ++k)
            {
                if (shares[k] <= 0)
                    continue;
                const std::string& model = job.teachers[k].first;
                // Albireo downloads a teacher of its catalog that it does not hold, and serves it as its general model
                // for the time of its share when it does not serve it yet; the errors name the teacher by its rank.
                try
                {
                    const json* entry = model_entry(overview, model);
                    if (!entry || !(*entry)["installed"].as_bool(false))
                        show("downloading", k + 1);
                    fetch_teacher(albireo, model, overview, stopped, [&](long long percent) {
                        json v = json::object();
                        v["download_percent"] = percent;
                        distillation_show("downloading", v);
                    });
                    if (stopped())
                        break;
                    serve_teacher(albireo, model, [&] { show("loading", k + 1); }, stopped);
                }
                catch (const std::exception& e)
                {
                    throw std::runtime_error("teacher " + std::to_string(k + 1) + ": " + e.what());
                }
                read_computing(model);
                show("generating", k + 1);
                // The dialogues and their marks (D18), and the pairs of preference.
                std::vector<std::string> batch, pairs;
                std::vector<example_mark> marks, pair_marks;
                const auto flush = [&] {
                    if (!batch.empty())
                        store->add(batch, std::string(), std::vector<std::string>(), marks);
                    if (!pairs.empty())
                        pairs_store.add(pairs, std::string(), std::vector<std::string>(), pair_marks);
                    batch.clear();
                    marks.clear();
                    pairs.clear();
                    pair_marks.clear();
                    distillation_count(*store);
                };
                const teacher_function ask = [&](const std::string& instructions, const std::string& question,
                                                 long long max_tokens, double temperature, unsigned long seed) {
                    if (std::chrono::steady_clock::now() - computing_read > std::chrono::seconds(30))
                    {
                        read_computing(model);
                        show("generating", k + 1);
                    }
                    return ask_teacher(albireo, model, instructions, question, max_tokens, temperature, seed, stopped);
                };
                // The probabilities of the answers, for a generation that asks for them (0.17.0).
                teacher_scoring score;
                if (job.settings.probabilities)
                    score = [&](const std::string& instructions, const std::vector<dialogue_turn>& turns,
                                const std::string& answer) {
                        return score_teacher(albireo, model, instructions, turns, answer, stopped);
                    };
                plan.generate(shares[k], ask, stopped, [&](const std::string& d) {
                    batch.push_back(d);
                    marks.push_back(plan.last_mark());
                    if (batch.size() >= 25)
                        flush();
                    show("generating", k + 1);
                }, counts, [&](const std::string& pair) {
                    pairs.push_back(pair);
                    pair_marks.push_back(plan.last_mark());
                }, score);
                flush();
                /*
                    The general model of Albireo goes back to the model it was, before the next teacher; functions of
                    the user that Albireo refused for a while wait for the prober, and the next teacher asks for them
                    once more before it takes the general function (0.10.0).
                */
                {
                    std::lock_guard<std::mutex> lock(albireo_model_m_);
                    bool general_back = false;
                    if (!restore_locked(albireo, false, nullptr, true, &general_back) && !general_back)
                        throw std::runtime_error("Albireo has not taken back the general model teacher " +
                            std::to_string(k + 1) + " replaced");
                }
                if (!counts.error.empty() && !stopped())
                    throw std::runtime_error("teacher " + std::to_string(k + 1) + ": " + counts.error);
            }
        }
        catch (const std::exception& e)
        {
            failure = anonymous(e.what());
        }
        try
        {
            restore_albireo_model(albireo);
            if (store)
                distillation_count(*store);
        }
        catch (const std::exception& e)
        {
            if (failure.empty())
                failure = anonymous(e.what());
        }
        counts.error = anonymous(counts.error);
        json v = json::object();
        v["counts"] = counts.to_json();
        if (!failure.empty())
            v["error"] = failure;
        const std::string end = !failure.empty() ? "failed" : stopped() ? "stopped" : "done";
        distillation_show(end, v);
        log_info("distillation: " + end + ", " + std::to_string(counts.kept) + " dialogues kept for " +
            std::to_string(counts.questions) + " questions" + (failure.empty() ? std::string() : ": " + failure));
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
            const json& m = head;
            // No more data than the request sent last may receive: a worker that announces more is broken.
            const long long frames = m["frames"].as_int(0);
            if (frames < 0 || frames > client_->answer_frames(data_frame_bytes))
                break;
            std::vector<std::string> data(static_cast<size_t>(frames));
            bool ok = true;
            for (size_t k = 0; k < data.size() && ok; ++k)
                ok = ch->receive(data[k]);
            if (!ok)
                break;
            // The answers of the requests of the student; the reports of the worker keep it heard.
            const std::string type = m["type"].as_string();
            if (type == "done" || type == "failed")
            {
                // A device engine that answered a request starts its count of failures again.
                if (type == "done")
                {
                    std::lock_guard<std::mutex> lock(m_);
                    if (!engine_in_use_.empty())
                        device_failures_.erase(engine_in_use_);
                    worker_endings_ = 0;
                }
                client_->deliver(m, std::move(data));
            }
            else if (type == "engine")
            {
                /*
                    The engine the worker loaded, or why it loaded none, once: an engine it names that is not the one
                    it was started with, or a reason out of those it gives, counts as a refusal of the interface, and
                    a refusal or a second report ends the reading, the loop ending the worker. The log takes the codes
                    alone, never the words of a process the service does not trust.
                */
                static const std::set<std::string> reasons = {"variant", "processor", "missing", "build", "load",
                    "interface", "arguments", "memory", "device", "runtime"};
                // The causes that may pass: a library that could not be mapped or loaded, a memory that lacked, a
                // file that went.
                static const std::set<std::string> passing = {"load", "memory", "missing"};
                if (engine_reported_.exchange(true))
                {
                    worker_out_of_protocol_ = true;
                    break;
                }
                const std::string variant = m["variant"].as_string(), refused = m["error"].as_string();
                // A worker of another build than this service, which programs of two versions would start, computes
                // nothing.
                const bool same_build = m["build"].as_string() == engine_build();
                std::lock_guard<std::mutex> lock(m_);
                if (!variant.empty() && refused.empty() && variant == engine_started_ && same_build)
                {
                    engine_in_use_ = variant;
                    // The memory of the card that the extended memory of the engine manages (0.15.0), 1 PiB at most.
                    const long long extended = m["extended_memory"].as_int(0);
                    engine_extended_ = extended > 0 && extended <= (1LL << 50) ? extended : 0;
                    log_info("worker: computes with the engine " + variant + (engine_extended_ > 0 ?
                        ", its extended memory managing " + std::to_string(engine_extended_ >> 20) + " MiB of the "
                        "card" : std::string()));
                    continue;
                }
                const std::string why = !refused.empty() ? (reasons.count(refused) ? refused : "interface") :
                    !same_build ? std::string("build") : std::string("interface");
                set_engine_aside(engine_started_, why, passing.count(why) ? 600 : -1);
                log_error("worker: the engine " + engine_started_ + " did not load (" + why + ") and is set aside");
                worker_out_of_protocol_ = true;
                break;
            }
        }
        client_->abandon("the worker ended");
    }

    bool training_service::send_control(const json& m)
    {
        // The loop of the protection never waits for a request of many frames written to a worker held to 1 %
        // of the processor: a control that finds the pipe busy goes at the next turn of the loop.
        std::unique_lock<std::mutex> lock(worker_send_m_, std::try_to_lock);
        return lock.owns_lock() && worker_channel_ && worker_channel_->send(m.dump());
    }

    bool training_service::start_worker(std::string& error)
    {
        if (!desktop_ || desktop_->name().empty())
        {
            error = "the desktop of the worker is missing";
            return false;
        }
        // An uninstallation abandoned the requests of the worker for good: no worker undoes that (0.10.0).
        if (uninstalling_ || service_stops_)
        {
            error = "the component stops";
            return false;
        }
        std::string variant;
        {
            std::lock_guard<std::mutex> lock(m_);
            variant = choose_engine();
            engine_started_ = variant;
            engine_in_use_.clear();
            engine_extended_ = 0;
        }
        if (variant.empty())
        {
            error = "no engine of the worker runs on this computer";
            return false;
        }
        HANDLE token = win::worker_token(error);
        if (!token) return false;
        engine_reported_ = false;
        worker_out_of_protocol_ = false;
        const bool ok = win::start_confined(token, widen(program("albireo-training-worker.exe")),
            L"--engine " + widen(variant), desktop_->name(), *job_, worker_, error);
        CloseHandle(token);
        if (!ok) return false;
        {
            std::lock_guard<std::mutex> lock(worker_send_m_);
            worker_channel_.reset(new channel(handle_channel(worker_.from_child, worker_.to_child, data_frame_bytes)));
        }
        // A new worker holds nothing of the session: the student gives it its corpus and its model again.
        ++generation_;
        client_->reset();
        worker_heard_at_ = now();
        std::shared_ptr<channel> ch = worker_channel_;
        worker_reader_done_ = false;
        worker_reader_ = std::thread([this, ch] {
            HANDLE self = nullptr;
            if (DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &self, 0, FALSE,
                    DUPLICATE_SAME_ACCESS))
                worker_reader_handle_ = self;
            read_worker(ch.get());
            worker_reader_done_ = true;
        });
        worker_paused_ = true;
        log_info("worker: started, process " + std::to_string(worker_.pid) + ", engine " + variant);
        // A student that failed while no worker ran steps again at once, without waiting for its backoff (0.10.0).
        if (const std::shared_ptr<training_host> h = host())
            h->worker_ready();
        return true;
    }

    void training_service::set_engine_aside(const std::string& variant, const std::string& why, double seconds)
    {
        engine_refused_[variant] = std::make_pair(why, seconds >= 0 ? now() + seconds : -1.0);
    }

    bool training_service::engine_set_aside(const std::string& variant)
    {
        const auto at = engine_refused_.find(variant);
        if (at == engine_refused_.end())
            return false;
        if (at->second.second >= 0 && now() >= at->second.second)
        {
            engine_refused_.erase(at);
            return false;
        }
        return true;
    }

    bool training_service::device_present(const std::string& variant) const
    {
        // The cards that DXGI gave at the start (host_profile), with the driver of CUDA in System32 for NVIDIA.
#if defined(_WIN32)
        if (variant == "cuda")
        {
            wchar_t system[MAX_PATH] = {};
            const UINT n = GetSystemDirectoryW(system, MAX_PATH);
            return profile_.nvidia && n > 0 && n < MAX_PATH &&
                file_exists(join_path(narrow(std::wstring(system, n)), "nvcuda.dll"));
        }
        if (variant == "openvino")
            return profile_.intel_graphics;
#else
        if (variant == "cuda")
            return file_exists("/proc/driver/nvidia/version");
        if (variant == "openvino")
            return true;
#endif
        return !device_variant(variant);
    }

    std::string training_service::choose_engine()
    {
        // A chosen engine that cannot run comes down to those of the processor, "cpu-avx2" then "cpu".
        std::vector<std::string> order = automatic_variants();
        const std::string& chosen = settings_.accelerator;
        if (chosen != "auto")
        {
            order = processor_variants();
            if (chosen == "cpu")
                order.assign(1, "cpu");
            else if (chosen != "cpu-avx2")
                order.insert(order.begin(), chosen);
        }
        for (const std::string& variant : order)
            if (processor_runs(variant) && file_exists(engine_path(executable_dir(), variant)) &&
                    device_present(variant) && !engine_set_aside(variant))
                return variant;
        return std::string();
    }

    json training_service::engines_status(json& retry)
    {
        retry = json::object();
        json a = json::object();
        a["setting"] = settings_.accelerator;
        a["engine"] = engine_in_use_.empty() ? json() : json(engine_in_use_);
        if (!engine_in_use_.empty() && engine_extended_ > 0)
            a["extended_memory"] = engine_extended_;
        const std::string next = choose_engine();
        a["next"] = next.empty() ? json() : json(next);
        json list = json::array();
        for (const std::string& variant : engine_variants())
        {
            json e = json::object();
            e["variant"] = variant;
            std::string why;
            if (!processor_runs(variant))
                why = "processor";
            else if (!file_exists(engine_path(executable_dir(), variant)))
                why = "missing";
            else if (!device_present(variant))
                why = "device";
            else if (engine_set_aside(variant))
            {
                const std::pair<std::string, double>& aside = engine_refused_.at(variant);
                why = aside.first;
                e["set_aside"] = true;
                // An engine set aside for a while gives the seconds before it is tried again.
                if (aside.second >= 0)
                    retry[variant] = static_cast<long long>(std::ceil(std::max(0.0, aside.second - now())));
            }
            e["usable"] = why.empty();
            if (!why.empty())
                e["reason"] = why;
            list.push_back(e);
        }
        a["engines"] = list;
        a["processor"] = dlib::get_cpu_features().brand;
        return a;
    }

    void training_service::stop_worker(bool now_too)
    {
        if (!worker_.process) return;
        if (worker_channel_ && worker_stop_at_ < 0 && worker_.alive())
        {
            // A stop that finds the pipe busy is not sent: the job ends the worker after ten seconds.
            json m = json::object();
            m["type"] = "stop";
            send_control(m);
            worker_stop_at_ = now();
        }
        if (now_too || !worker_.alive() || now() - worker_stop_at_ > 10)
        {
            if (worker_.alive()) job_->terminate(1);
            WaitForSingleObject(worker_.process, 5000);
            const DWORD code = worker_.exit_code();
            // The pipes close with the process: the reader of its reports ends, and the requests in progress fail.
            client_->abandon("the worker stopped");
            /*
                A worker that does not end (a driver that holds it) leaves its pipe open: the reads of the reader are
                cancelled until it ends, a read it begins after a cancel cancelled as well (0.10.0).
            */
            if (worker_reader_.joinable())
            {
                while (worker_.alive() && !worker_reader_done_)
                {
                    if (void* reader = worker_reader_handle_.load())
                        CancelSynchronousIo(reader);
                    Sleep(50);
                }
                worker_reader_.join();
            }
            if (void* reader = worker_reader_handle_.exchange(nullptr))
                CloseHandle(reader);
            {
                std::lock_guard<std::mutex> lock(worker_send_m_);
                worker_channel_.reset();
            }
            worker_.close();
            worker_stop_at_ = -1;
            {
                std::lock_guard<std::mutex> lock(m_);
                engine_in_use_.clear();
                engine_extended_ = 0;
            }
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
            const DWORD exit_code = worker_.exit_code();
            const bool asked = worker_stop_at_ >= 0;   // the loop asked the worker to stop
            log_error("worker: ended by itself (code " + std::to_string(exit_code) + ")");
            // The reader reads every frame the worker wrote before it ended, its report among them, and ends.
            stop_worker(true);
            /*
                A worker that ended before its report ran the programs of the installation alone, since it reads
                the requests after its report: its engine is set aside, until a restart or a change when the
                processor refused an instruction of an engine compiled for AVX2 (STATUS_ILLEGAL_INSTRUCTION), for
                ten minutes otherwise. After its report the worker read the data of the sessions, which may have
                taken it over and can end it so on purpose: a refused instruction then sets such an engine aside for
                ten minutes, and the end of a worker of the engine "cpu", whose SSE2 every x64 processor runs, counts
                as a crash, the next worker starting with the same engine.
            */
            const bool reported = engine_reported_;
            std::lock_guard<std::mutex> lock(m_);
            const bool refused = exit_code == static_cast<DWORD>(0xC000001D) && !engine_started_.empty() &&
                engine_started_ != "cpu";
            if (!reported || refused)
            {
                const std::string why = refused ? "processor" : "start";
                const bool for_a_while = reported || !refused;
                set_engine_aside(engine_started_, why, for_a_while ? 600 : -1);
                log_error("worker: the engine " + engine_started_ + " is set aside (" + why + (for_a_while ?
                    ", for ten minutes)" : ")"));
            }
            /*
                A device that failed in a request (D17): its memory taken meanwhile by another program, a reset of its
                driver. Its engine goes aside for ten minutes, for an hour when it failed so again without answering a
                request in between, never longer: a worker that the data of a session took over can end with that
                code too, which slows the computation and stops nothing.
            */
            else if (exit_code == 4 && device_variant(engine_started_))
            {
                const int failures = ++device_failures_[engine_started_];
                set_engine_aside(engine_started_, "device", failures > 1 ? 3600 : 600);
                log_error("worker: the device of the engine " + engine_started_ + " failed in a request; the engine is "
                    "set aside for " + (failures > 1 ? "an hour" : "ten minutes"));
            }
            else if (!asked)
            {
                /*
                    Any other end after the report that the loop did not ask, a request out of the protocol or a
                    failure of the engine (the code 2) or a crash, starts a worker of the same engine again: after 5 s,
                    twice as long at each such end that follows without an answer in between, five minutes at most, so
                    that a worker that ends at once does not receive its session again every 500 ms.
                */
                worker_endings_ = std::min(worker_endings_ + 1, 7);
                const double wait = std::min(300.0, 5.0 * (1 << (worker_endings_ - 1)));
                worker_restart_at_ = now() + wait;
                log_error("worker: the next one starts in " + std::to_string(static_cast<int>(wait)) + " s");
            }
        }
        else if (worker_.process && worker_out_of_protocol_.exchange(false))
        {
            log_error("worker: reported no engine, or a second one, and is ended");
            stop_worker(true);
        }
        // A worker whose engine is no longer the one the accelerator asks leaves its place, and the next worker starts
        // without the wait of the ends before.
        if (engine_change_.exchange(false))
        {
            worker_restart_at_ = -1;
            if (worker_.process && worker_stop_at_ < 0)
            {
                std::string next;
                {
                    std::lock_guard<std::mutex> lock(m_);
                    next = choose_engine();
                }
                if (next != engine_started_)
                {
                    log_info("worker: the accelerator asks the engine " + (next.empty() ? std::string("none") : next) +
                        ", the worker of the engine " + engine_started_ + " ends");
                    stop_worker(false);
                }
            }
        }
        else if (worker_.process && worker_stop_at_ < 0 && now() - worker_heard_at_.load() > 60)
        {
            log_error("worker: silent for a minute, ended");
            stop_worker(true);
        }
        // Without its hard cap the worker computes nothing, and without a subscription it has nothing to compute.
        if (d.compute && cap_ok_ && student_active_)
        {
            // A worker asked to stop ends first; the next one starts once it has.
            if (worker_stop_at_ >= 0)
            {
                stop_worker(false);
                return;
            }
            if (!worker_.process && now() < worker_restart_at_)
                return;
            if (!worker_.process && !start_worker(error))
            {
                // The same reason is told once, at each start that fails, for a worker the loop tries every 500 ms.
                if (error != start_problem_)
                    log_error("worker: " + error);
                start_problem_ = error;
                return;
            }
            start_problem_.clear();
            // A worker that computes on a device keeps the share of the card that its cap gives it, by the same pauses.
            double intensity = d.intensity;
            {
                std::lock_guard<std::mutex> lock(m_);
                if (device_variant(engine_started_))
                    intensity = std::min(intensity, std::max(0.05, d.gpu_cap_percent / 100.0));
            }
            // The intensity goes with run, again when it moves by a twentieth.
            if (worker_channel_ && (worker_paused_ || std::abs(intensity - worker_intensity_) >= 0.05))
            {
                json m = json::object();
                m["type"] = "run";
                m["intensity"] = intensity;
                const bool sent = send_control(m);
                worker_paused_ = !sent;
                if (sent)
                    worker_intensity_ = intensity;
            }
        }
        else if (student_active_ && (d.keep_worker || (d.compute && !cap_ok_)))
        {
            if (worker_.process && !worker_paused_ && worker_channel_)
            {
                json m = json::object();
                m["type"] = "pause";
                if (send_control(m))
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
            if (!claim_owned_folder(root, !own_root, error) || !secure_folder(root, error))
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

    /*
        Whether a workspace holds nothing but its marker and the temporary copies of it that a crash left
        (workspace::create()); a folder that does not exist holds nothing.
    */
    bool holds_only_marker(const std::string& workspace)
    {
        for (const std::string& name : list_dir(workspace))
            if (name != ".albireo-training" && name.compare(0, 22, ".albireo-training.tmp-") != 0)
                return false;
        return true;
    }

    /*
        The folder of the state, its journal and the record of the roles among it, for SYSTEM and the administrators
        alone (D15): no other account reads its files, nor keeps one of them open, which would stall the journal. A
        folder made before this rule takes it once, what it holds taking it by inheritance; the files a migration
        made for SYSTEM and the administrators alone keep their own permissions. The folder of the merged model of
        an export takes the same rule (0.12.0), the data folder letting the users read what it holds; what names the
        folder in the errors.
    */
    static bool make_private_folder(const std::string& state, const std::string& what, std::string& error)
    {
        PACL current = nullptr;
        PSECURITY_DESCRIPTOR held = nullptr;
        SECURITY_DESCRIPTOR_CONTROL control = 0;
        DWORD revision = 0;
        bool already = GetNamedSecurityInfoW(widen(state).c_str(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr,
            nullptr, &current, nullptr, &held) == ERROR_SUCCESS && current &&
            GetSecurityDescriptorControl(held, &control, &revision) && (control & SE_DACL_PROTECTED);
        for (WORD i = 0; already && i < current->AceCount; ++i)
        {
            void* ace = nullptr;
            if (!GetAce(current, i, &ace))
            {
                already = false;
                break;
            }
            const ACE_HEADER* h = static_cast<const ACE_HEADER*>(ace);
            const bool plain = h->AceType == ACCESS_ALLOWED_ACE_TYPE;
            const PSID sid = plain ? reinterpret_cast<PSID>(&static_cast<ACCESS_ALLOWED_ACE*>(ace)->SidStart) : nullptr;
            already = h->AceType == ACCESS_DENIED_ACE_TYPE || (sid && (IsWellKnownSid(sid, WinLocalSystemSid) ||
                IsWellKnownSid(sid, WinBuiltinAdministratorsSid)));
        }
        if (held)
            LocalFree(held);
        if (already)
            return true;
        PSECURITY_DESCRIPTOR wanted = nullptr;
        if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)",
                SDDL_REVISION_1, &wanted, nullptr))
        {
            error = "the permissions of " + what + " cannot be made";
            return false;
        }
        BOOL present = FALSE, defaulted = FALSE;
        PACL dacl = nullptr;
        std::wstring name = widen(state);
        const DWORD set = GetSecurityDescriptorDacl(wanted, &present, &dacl, &defaulted) && present ?
            SetNamedSecurityInfoW(&name[0], SE_FILE_OBJECT, DACL_SECURITY_INFORMATION |
                PROTECTED_DACL_SECURITY_INFORMATION, nullptr, nullptr, dacl, nullptr) : ERROR_INVALID_SECURITY_DESCR;
        LocalFree(wanted);
        if (set != ERROR_SUCCESS)
        {
            error = what + " keeps the permissions of the data folder (error " + std::to_string(set) + ")";
            return false;
        }
        return true;
    }

    void training_service::open_workspace(const std::string& folder)
    {
        // The journal of the sessions in the folder of the state; the workspace marked with the identifier
        // of this installation, drawn once.
        const std::string state = join_path(folder_, "state");
        if (!dir_exists(state) && !make_dirs(state))
            throw std::runtime_error("the folder of the state cannot be created");
        {
            std::string why;
            if (!make_private_folder(state, "the folder of the state", why))
                log_warning("state: " + why);
        }
        const std::string id_path = join_path(state, "workspace.id");
        std::string id;
        // An identifier the disk does not give now is never drawn again: the marker of the workspace would no longer
        // match it, and the roles would stay off for good. They stay off until the next start of the service, which
        // reads it again.
        if (file_exists(id_path))
        {
            if (!read_file(id_path, id, 64) || id.size() != 32)
                throw std::runtime_error("the identifier of the workspace cannot be read now");
        }
        else
        {
            id = to_hex(random_bytes(16));
            if (!write_file_atomic(id_path, id))
                throw std::runtime_error("the identifier of the workspace cannot be kept");
        }
        // An empty folder takes its marker, and a marker that a crash left unfinished in a folder that holds nothing
        // else is written again.
        workspace::settle_marker(folder, id);
        journal_.reset(new journal(join_path(state, "training.db")));
        // A journal of a former version came to this one (migrate_journal()): what it kept and what it could not.
        const json& migrated = journal_->migration();
        if (migrated["from"].as_int() != migrated["to"].as_int())
        {
            long long written = 0, refused = 0;
            for (const auto& t : migrated["tables"].items())
            {
                written += t.second["written"].as_int();
                refused += t.second["refused"].as_int();
            }
            log_info("state: the journal came from version " + std::to_string(migrated["from"].as_int()) +
                " to version " + std::to_string(migrated["to"].as_int()) + ", " + std::to_string(written) +
                " rows kept, " + std::to_string(refused) + " refused; export and report in " +
                migrated["folder"].as_string());
            for (const json& n : migrated["notes"].elements())
                log_warning("state: " + n.as_string());
            if (migrated["partial"].as_bool(false))
                log_error("state: rows of the journal could not be read; what remained readable is kept, as the "
                    "report says");
        }
        // The copies of the rows of a migration go once the new version ran its days (migration_copy_days), but
        // while an update may still put its copy of the journal back.
        if (!update_may_go_back() &&
                retire_migration_copies(journal_->path(), now_unix() - migration_copy_days * 86400))
            log_warning("state: copies of a migration of the journal could not be removed; they go later");
        ULARGE_INTEGER free_bytes = {}, total = {}, free_total = {};
        GetDiskFreeSpaceExW(widen(folder).c_str(), &free_bytes, &total, &free_total);
        /*
            The free space counts what the workspace holds already, and the largest budget an opening gave on its
            volume, kept in the folder of the state, holds whatever else fills the volume (0.10.0): its budget does not
            shrink as the volume fills, a tenth of the volume at most, and the reserve of the volume, which
            storage_state() weighs, guards it.
        */
        disk_budget budget = automatic_disk_budget(total.QuadPart, free_bytes.QuadPart +
            static_cast<uint64_t>(std::max<long long>(0, journal_->registered_bytes())));
        {
            /*
                The budget kept is "<serial number of the volume> <bytes>": another volume, or a file out of its form,
                starts it again from the budget of this opening, and a file that cannot be read now leaves this opening
                its computed budget, the file kept as it is.
            */
            const std::string kept_path = join_path(state, "workspace.budget");
            wchar_t volume[MAX_PATH + 1] = {};
            DWORD serial = 0;
            if (GetVolumePathNameW(widen(folder).c_str(), volume, MAX_PATH + 1) &&
                    GetVolumeInformationW(volume, nullptr, 0, &serial, nullptr, nullptr, nullptr, 0))
            {
                const bool exists = file_exists(kept_path);
                std::string text;
                const bool read = exists && read_file(kept_path, text, 64);
                const size_t space = text.find(' ');
                unsigned long long kept = 0;
                bool same = false;
                if (read && space != std::string::npos && space >= 1 && space <= 10 && text.size() > space + 1 &&
                        text.size() - space - 1 <= 20 && text.find_first_not_of("0123456789 ") == std::string::npos &&
                        text.find(' ', space + 1) == std::string::npos)
                {
                    same = std::strtoull(text.substr(0, space).c_str(), nullptr, 10) == serial;
                    kept = std::strtoull(text.c_str() + space + 1, nullptr, 10);
                }
                if (same && kept > 0)
                    budget.budget = std::min<uint64_t>(total.QuadPart / 10, std::max<uint64_t>(kept, budget.budget));
                if ((!exists || read) && (!same || budget.budget > kept) &&
                        !write_file_atomic(kept_path, std::to_string(serial) + " " + std::to_string(budget.budget)))
                    log_warning("workspace: its budget cannot be kept");
            }
        }
        ws_.reset(new workspace(folder, id, *journal_, static_cast<long long>(budget.budget)));
        pseudalis_.reset(new pseudalis_corpora());
        log_info("workspace: opened, budget " + std::to_string(budget.budget >> 20) + " MiB");
        // The files a stop or a crash left before their completion go before anything is written.
        const settle_report settled = ws_->settle();
        if (settled.removed)
            log_warning("workspace: " + std::to_string(settled.removed) + " files that a stop left unfinished were "
                "removed");
        if (!settled.kept.empty())
            log_warning("workspace: " + std::to_string(settled.kept.size()) + " files that a stop left unfinished "
                "cannot be removed now, among them " + settled.kept.front());
    }

    std::shared_ptr<training_host> training_service::host()
    {
        std::lock_guard<std::mutex> lock(host_m_);
        return host_;
    }

    std::shared_ptr<training_host> training_service::make_host(unsigned long long* serial,
        std::shared_ptr<purge_requests>* purges)
    {
        // The requests to Pseudalis of the purges of this host, which a stop of its roles ends (0.10.0).
        const std::shared_ptr<purge_requests> requests = std::make_shared<purge_requests>();
        if (purges)
            *purges = requests;
        host_services hs;
        hs.seal = dpapi_seal;
        hs.open = dpapi_open;
        // The version of Pseudalis its entry among the installed programs gives (D15, corpus_processing()).
        hs.pseudalis_version = [] {
            wchar_t v[64] = {};
            DWORD bytes = sizeof(v);
            return RegGetValueW(HKEY_LOCAL_MACHINE,
                L"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Pseudalis", L"DisplayVersion",
                RRF_RT_REG_SZ, nullptr, v, &bytes) == ERROR_SUCCESS ? narrow(v) : std::string();
        };
        hs.connect = [this](const std::string& token) {
            std::string url;
            {
                std::lock_guard<std::mutex> lock(m_);
                url = settings_.relay.url;
            }
            return std::unique_ptr<http_relay>(new http_relay(url, token));
        };
        hs.clock = [] { return static_cast<long long>(now_unix()); };
        // The name Windows gives this computer, which its master sees until its administrator names it otherwise.
        hs.computer_name = [] {
            wchar_t name[256];
            DWORD size = 256;
            return GetComputerNameExW(ComputerNameDnsHostname, name, &size) ? narrow(std::wstring(name, size)) :
                std::string();
        };
        hs.initial_model = [](const std::string& id, unsigned long seed, dlib::parameter_layout& layout,
            std::vector<float>& parameters) {
            // The network of the architecture drawn from the seed, built on a corpus of its own just long enough.
            const architecture* a = find_architecture(id);
            std::vector<std::vector<int>> documents(1);
            for (long k = 0; k < 16 * (a ? a->window : 1024); ++k)
                documents[0].push_back(static_cast<int>(k % std::min<long>(a ? a->vocabulary : 256, 251)));
            training_options options;
            options.seed = seed;
            std::unique_ptr<trainable> t = make_trainable(id, documents, options);
            layout = t->layout();
            t->get_parameters(parameters);
        };
        /*
            The models of Albireo a session of adapters fine-tunes, as its overview names them: the container
            Albireo installed for an identifier, for a master, and the one of these bytes, for a student. The
            overview comes from the service of Albireo, whose certificate the client checks.
        */
        hs.base_model_path = [](const std::string& id) {
            albireo_link albireo;
            json overview;
            std::string error;
            if (!albireo.get("/albireo/v1/models", overview, error, 15))
                throw std::runtime_error("Albireo does not answer (" + error + ")");
            const json* m = model_entry(overview, id);
            const std::string file = m ? (*m)["file"].as_string() : std::string();
            if (!m || !(*m)["installed"].as_bool(false) || file.empty() || !file_exists(file))
                throw std::runtime_error("Albireo holds no installed model " + id + ": install it there first");
            return file;
        };
        hs.find_base_model = [](const std::string& digest, long long bytes) {
            albireo_link albireo;
            json overview;
            std::string error;
            if (!albireo.get("/albireo/v1/models", overview, error, 15))
                throw std::runtime_error("Albireo does not answer (" + error + ")");
            for (const json& m : overview["models"].elements())
                if (m["installed"].as_bool(false) && m["local_sha256"].as_string() == digest &&
                        file_exists(m["file"].as_string()) &&
                        file_size(m["file"].as_string()) == static_cast<uint64_t>(bytes))
                    return m["file"].as_string();
            return std::string();
        };
        hs.worker = client_.get();
        hs.generation = &generation_;
        hs.master_documents = [this](const std::string& folder) {
            return master_data(folder, acting ? acting->sid : std::string());
        };
        hs.taken_model = [](const std::string& path, const std::string& root, std::string& bytes, uint64_t bound) {
            if (!acting || !acting->token)
                return read_file_link_free(path, root, bytes, bound);
            bool read = false;
            as_client(nullptr, acting->token, [&] { read = read_file_link_free(path, root, bytes, bound); });
            return read;
        };
        // The dialogues a generation wrote, split between the shares, and those written beforehand, which every
        // share carries.
        const auto store_documents = [this](bool canonical) {
            if (distillation_running_)
                throw std::runtime_error("the generation of the dialogues is under way: wait for its end or stop it");
            if (!ws_ || !journal_)
                throw std::runtime_error("the workspace of the component is not open");
            dialogue_store store(*ws_, *journal_, store_seal, store_open);
            return canonical ? store.canonical_documents() : store.generated_documents();
        };
        hs.generated_documents = [store_documents] { return store_documents(false); };
        hs.common_documents = [store_documents] { return store_documents(true); };
        hs.generated_bytes = [this] {
            if (!ws_ || !journal_)
                return 0LL;
            dialogue_store store(*ws_, *journal_, store_seal, store_open);
            return store.bytes();
        };
        // The generative models of Albireo as the teachers of a distillation whose students write their dialogues.
        hs.teachers.prepare = [this](const std::string& model, const local_policy& policy,
                                     const std::function<bool()>& stop) {
            return student_prepare(model, policy, stop);
        };
        hs.teachers.ask = [this](const std::string& model, const std::string& instructions, const std::string& question,
                                 long long max_tokens, double temperature, unsigned long seed,
                                 const std::function<bool()>& stop) {
            albireo_link albireo;
            return ask_teacher(albireo, model, instructions, question, max_tokens, temperature, seed, [&] {
                return stop() || uninstalling_.load() || service_stops_.load();
            }, true);
        };
        hs.teachers.score = [this](const std::string& model, const std::string& instructions,
                                   const std::vector<dialogue_turn>& turns, const std::string& answer,
                                   const std::function<bool()>& stop) {
            albireo_link albireo;
            return score_teacher(albireo, model, instructions, turns, answer, [&] {
                return stop() || uninstalling_.load() || service_stops_.load();
            }, true);
        };
        hs.teachers.release = [this] { student_release(); };
        // The generation asks nothing while the protection pauses the student, and a computer without Albireo
        // joins no such session; the end of a subscription removes the teachers it downloaded.
        hs.teachers.allowed = [this] { return computing_.load(); };
        hs.teachers.present = [this] {
            // The prober may not have looked yet at a join that follows the start of the service: an Albireo the
            // component does not trust is absent there as well (0.2.0).
            if (albireo_installed_)
                return true;
            std::string why;
            return albireo_link::installed() && albireo_link().trusted(why);
        };
        hs.teachers.forget = [this] {
            /*
                The teachers of the subscription that ended are held no more: the prober removes them an hour later,
                unless the next subscription holds them again. The thread that tells it never waits for the lock of
                the teachers (0.10.0): busy, the end is noted for its next holder.
            */
            std::unique_lock<std::mutex> lock(teachers_m_, std::try_to_lock);
            if (!lock.owns_lock())
            {
                teachers_forgotten_at_ = static_cast<long long>(now_unix());
                return;
            }
            teachers_forgotten_at_ = 0;
            forget_teachers_locked(static_cast<long long>(now_unix()));
        };
        // A document an inventory reads ends with the subscription that cancelled it (0.10.0).
        hs.end_inventory = [this] { end_collector(); };
        hs.purge = [this, requests](const std::string& area) {
            // An area the host names: 32 hexadecimal digits in lower case, never empty, which the journal would read
            // as every area (0.2.0).
            bool named = area.size() == 32;
            for (char c : area)
                named = named && ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'));
            if (!named)
                throw std::runtime_error("no area of the workspace is named " + area);
            // Counted while it runs: a join purges outside the lock of the roles, and the uninstallation waits for it
            // before it releases the workspace (0.2.0).
            struct purging
            {
                std::atomic<int>& calls;
                explicit purging(std::atomic<int>& c) : calls(c) { ++calls; }
                ~purging() { --calls; }
            } under_way(purge_calls_);
            const purge_report r = ws_->purge(area);
            journal_->erase_documents(area);
            {
                // A cancellable of its own, which a stop of the roles ends with those of the other purges.
                struct held
                {
                    purge_requests& all;
                    const std::shared_ptr<albireo::cancellable> c;
                    explicit held(purge_requests& r) : all(r), c(r.open()) {}
                    ~held() { all.close(c); }
                    held(const held&) = delete;
                    held& operator=(const held&) = delete;
                } one(*requests);
                forget_corpus(*journal_, *pseudalis_, area, one.c.get());
            }
            /*
                The copies a migration made of the rows outlive no purge, but while an update may still go back
                (update_may_go_back()), which puts its copy of the journal back: they go at the next purge after it,
                or once their days ran. The pages the purge freed go back to the disk, a failure of which leaves the
                purge done.
            */
            if (!update_may_go_back() && retire_migration_copies(journal_->path(), now_unix() + 1))
                log_warning("purge: copies of a migration of the journal could not be removed; they go later");
            try
            {
                journal_->compact();
            }
            catch (const std::exception& e)
            {
                log_warning(std::string("purge: the journal keeps the pages it freed (") + e.what() + ")");
            }
            log_info("purge: area " + area + ", " + std::to_string(r.removed) + " files removed");
        };
        hs.ws = ws_.get();
        hs.j = journal_.get();
        // A document modified less than two minutes ago is read at a later pass (0.14.0).
        hs.settle_seconds = settle_seconds;
        // The near duplicates of the documents stay out of the corpus (0.15.0).
        hs.near_duplicates = near_duplicate_similarity;
        /*
            The tokens the worker keeps for a subscription (0.15.0): a thirty-second of the memory of the computer in
            tokens, a sixteenth of it in tokens of 16 bits, an eighth in tokens of 32 bits, within the half of it the
            job of the worker allows beside the model; 16 Mi tokens at least.
        */
        {
            MEMORYSTATUSEX memory = {};
            memory.dwLength = sizeof(memory);
            if (GlobalMemoryStatusEx(&memory) && memory.ullTotalPhys > 0)
                hs.worker_tokens = static_cast<long long>(std::max<unsigned long long>(memory.ullTotalPhys / 32,
                    16ull << 20));
        }
        {
            std::lock_guard<std::mutex> lock(m_);
            hs.policy = settings_.policy;
            if (serial)
                *serial = policy_serial_;
        }
        return std::shared_ptr<training_host>(new training_host(hs, join_path(folder_, "state")));
    }

    void training_service::start_host()
    {
        if (host() || !ws_)
            return;
        {
            // A workspace that failed a step of its opening keeps the roles off until the next start of the service,
            // as the log of the service and the window tell (0.11.0).
            std::lock_guard<std::mutex> lock(m_);
            if (!workspace_problem_.empty())
                return;
        }
        master_data_stop_ = false;
        try
        {
            // The installation its master prepared (0.14.0), checked before the host starts.
            student_setup setup;
            const bool prepared = read_student_setup_file(setup);
            unsigned long long serial = 0;
            std::shared_ptr<purge_requests> purges;
            std::shared_ptr<training_host> h = make_host(&serial, &purges);
            h->start();
            if (prepared)
                take_student_setup(*h, setup);
            {
                std::lock_guard<std::mutex> lock(host_m_);
                host_ = h;
                host_purges_ = purges;
            }
            start_ticks(h);
            /*
                A policy saved while this host started, which a request of the policy did not find it to apply to
                (0.10.0): the host takes it here, after any such request, which holds policy_m_ until it is done.
            */
            {
                std::lock_guard<std::mutex> one(policy_m_);
                local_policy now;
                bool saved_since = false;
                {
                    std::lock_guard<std::mutex> lock(m_);
                    saved_since = policy_serial_ != serial;
                    now = settings_.policy;
                }
                if (saved_since)
                {
                    try
                    {
                        h->apply_policy(now);
                    }
                    catch (const std::exception& e)
                    {
                        log_error(std::string("policy: the roles start again to take it (") + e.what() + ")");
                        restart_roles_ = true;
                    }
                }
            }
            start_failure_.clear();
            {
                std::lock_guard<std::mutex> lock(m_);
                roles_problem_.clear();
            }
            log_info("roles: started");
        }
        catch (const std::exception& e)
        {
            // Tried again every two seconds: a failure that repeats is logged once (0.2.0), and the window says it
            // while it lasts (0.10.0).
            if (e.what() != start_failure_)
                log_error(std::string("roles: ") + e.what());
            start_failure_ = e.what();
            std::lock_guard<std::mutex> lock(m_);
            roles_problem_ = e.what();
        }
    }

    bool training_service::read_student_setup_file(student_setup& setup)
    {
        /*
            A file found is claimed first, renamed: a newer file that an installer writes while one is taken never
            goes with it, and a claimed file that a stop left behind is taken again at the next look. A file another
            program still writes, a copy under way, waits. A claimed file that holds the bytes taken last, which the
            service could not remove (a scanner holding it), is not taken again while the service runs: its removal
            alone is tried again.
        */
        const std::string found = join_path(folder_, "albireo-training-student.json");
        const std::string path = join_path(folder_, "albireo-training-student.taking.json");
        if (!file_exists(path))
        {
            if (!file_exists(found))
                return false;
            if (file_being_written(found) || !rename_file(found, path))
            {
                if (!setup_unread_)
                    log_warning("student: the file of the installation the master prepared is being written or "
                        "cannot be moved now; it is read again in a minute");
                setup_unread_ = true;
                return false;
            }
        }
        std::string text;
        std::string refused;
        // A file of more than 64 KiB is refused; one that cannot be read now, a scanner holding it, waits.
        if (file_size(path) > (64u << 10))
            refused = "the file holds more than 64 KiB";
        else if (!read_file(path, text, 64 << 10))
        {
            if (!setup_unread_)
                log_warning("student: the file of the installation the master prepared cannot be read now; it is "
                    "read again in a minute");
            setup_unread_ = true;
            return false;
        }
        else if (!setup_taken_.empty() && sha256_hex(text) == setup_taken_)
        {
            if (!remove_file(path))
                rename_file(path, join_path(folder_, "albireo-training-student.taken.json"));
            return false;
        }
        else
        {
            setup_unread_ = false;
            try
            {
                setup = read_student_setup(text);
                setup_text_ = sha256_hex(text);
            }
            catch (const std::exception& e)
            {
                refused = e.what();
            }
        }
        if (refused.empty())
            return true;
        refuse_student_setup(refused);
        return false;
    }

    void training_service::refuse_student_setup(const std::string& why)
    {
        log_error("student: the installation the master prepared is refused (" + why + "); its file is kept as "
            "albireo-training-student.refused.json");
        const std::string path = join_path(folder_, "albireo-training-student.taking.json");
        const std::string kept = join_path(folder_, "albireo-training-student.refused.json");
        if (!rename_file(path, kept))
            remove_file(path);
    }

    void training_service::take_student_setup(training_host& h, const student_setup& setup)
    {
        {
            // Settings that could not be read are not those of this computer: the file waits until they are.
            std::lock_guard<std::mutex> lock(m_);
            if (!settings_.loaded)
                return;
        }
        try
        {
            h.take_student_setup(setup);
        }
        catch (const std::invalid_argument& e)
        {
            refuse_student_setup(e.what());
            return;
        }
        catch (const std::exception& e)
        {
            // A record that could not be written: the file is taken again in a minute.
            log_error(std::string("student: the installation the master prepared is not taken now (") + e.what() +
                "); it is taken again in a minute");
            return;
        }
        /*
            Taken by the host, whose record a power loss keeps: the relay of the master, the default one when the file
            names none, and the computation on, as the installation chose, the grant of a master staying as it is. A
            stop before the file goes takes it again at the next start, to the same effect.
        */
        bool relay_changed = false;
        {
            std::lock_guard<std::mutex> lock(m_);
            const settings_file before = settings_;
            const std::string url = setup.relay.empty() ? relay_settings().url : setup.relay;
            relay_changed = url != settings_.relay.url;
            settings_.relay.url = url;
            settings_.enabled = true;
            if (!settings_.save(join_path(folder_, "settings.json")))
            {
                settings_ = before;
                log_error("student: the settings cannot be written; the installation the master prepared is taken "
                    "again in a minute");
                return;
            }
            if (relay_changed)
                relay_status_ = relay_status(settings_.relay);
            settings_changed_ = true;
        }
        // Taken: the claimed file goes, or at least leaves the names the service looks for.
        setup_taken_ = setup_text_;
        const std::string claimed = join_path(folder_, "albireo-training-student.taking.json");
        if (!remove_file(claimed) && !rename_file(claimed, join_path(folder_, "albireo-training-student.taken.json")))
            log_warning("student: the file of the installation the master prepared cannot be removed now; its removal "
                "is tried again at the next look, the file taken once while the service runs");
        log_info("student: this computer follows the master " + setup.fingerprint.substr(0, 16) +
            " its installation names");
        // The installations reach the relay through clients made for its address: the roles start again.
        if (relay_changed)
            restart_roles_ = true;
    }

    void training_service::end_collector()
    {
        std::lock_guard<std::mutex> lock(collector_m_);
        if (collector_job_)
            collector_job_->terminate(1);
        if (collector_cancel_)
            collector_cancel_->cancel();
    }

    void training_service::end_master_data()
    {
        // The collector of the reading ends, its requests to Pseudalis with it; the reading, which sees the flag,
        // stops at its next document.
        {
            std::lock_guard<std::mutex> lock(collector_m_);
            if (master_job_)
                master_job_->terminate(1);
            if (master_cancel_)
                master_cancel_->cancel();
        }
        for (int k = 0; k < 600 && master_data_calls_ > 0; ++k)
            Sleep(100);
    }

    void training_service::stop_master_data()
    {
        master_data_stop_ = true;
        end_master_data();
    }

    void training_service::stop_host()
    {
        /*
            The threads of the ticks are told to end first (0.10.0), their requests to the relay ended, so that they
            begin nothing more; then what the roles wait for ends: the requests to Pseudalis of the purges of the host,
            of the inventory and of a reading of the data of a master; then the threads of the ticks are waited for;
            then the host, which ends the requests of its installations, those of the runners that take them again
            from their checkpoints. The other requests of the process, the updates among them, go on.
        */
        signal_ticks();
        {
            std::lock_guard<std::mutex> lock(host_m_);
            if (host_purges_)
                host_purges_->cancel();
        }
        corpus_stop_ = true;
        stop_master_data();
        end_collector();
        stop_ticks();
        // A pass the stop cut short is taken up by the next host as soon as it may (0.11.0).
        join_collection();
        corpus_stop_ = false;
        std::shared_ptr<training_host> h;
        {
            std::lock_guard<std::mutex> lock(host_m_);
            h.swap(host_);
            host_purges_.reset();
        }
        if (h)
        {
            h->stop();
            student_active_ = false;
            log_info("roles: stopped, their checkpoints kept");
        }
    }

    void training_service::start_ticks(const std::shared_ptr<training_host>& h)
    {
        for (int k = 0; k < 2; ++k)
        {
            tick_thread& t = ticks_[k];
            if (t.t.joinable())
                continue;
            t.ending = false;
            t.scope.reset();
            const bool master = k == 1;
            try
            {
                t.t = std::thread([this, h, &t, master] {
                    set_thread_scope(&t.scope);
                    // A failure that repeats from tick to tick is logged once.
                    std::string last_failure, last_managed_failure, last_setup_failure;
                    while (!t.ending)
                    {
                        try
                        {
                            if (master)
                                h->tick_master();
                            else
                                h->tick_student();
                            last_failure.clear();
                        }
                        catch (const std::exception& e)
                        {
                            if (e.what() != last_failure)
                                log_error(std::string("roles: ") + e.what());
                            last_failure = e.what();
                        }
                        /*
                            The configuration the master gives its students, and the installation it prepared, which
                            an installer put in the data folder while the roles ran, looked for once a minute (0.14.0):
                            apart from the tick, which a failure that lasts would hold them back with.
                        */
                        if (!master && !t.ending)
                        {
                            try
                            {
                                follow_managed(*h);
                                last_managed_failure.clear();
                            }
                            catch (const std::exception& e)
                            {
                                if (e.what() != last_managed_failure)
                                    log_error(std::string("managed: ") + e.what());
                                last_managed_failure = e.what();
                            }
                            if (now() - setup_looked_at_ >= 60)
                            {
                                setup_looked_at_ = now();
                                try
                                {
                                    student_setup setup;
                                    if (read_student_setup_file(setup))
                                        take_student_setup(*h, setup);
                                    last_setup_failure.clear();
                                }
                                catch (const std::exception& e)
                                {
                                    if (e.what() != last_setup_failure)
                                        log_error(std::string("student: ") + e.what());
                                    last_setup_failure = e.what();
                                }
                            }
                        }
                        if (t.ending)
                            break;
                        // The stop of the service ends the ticks; the loop of the roles then stops the host.
                        const HANDLE events[2] = {stop_event, t.wake};
                        if (WaitForMultipleObjects(t.wake ? 2 : 1, events, FALSE, 2000) == WAIT_OBJECT_0)
                            break;
                    }
                    set_thread_scope(nullptr);
                });
            }
            catch (const std::exception& e)
            {
                // Tried again at the next pass of the loop of the roles.
                log_error(std::string("roles: the thread of the ticks cannot start (") + e.what() + ")");
            }
        }
    }

    void training_service::signal_ticks()
    {
        for (tick_thread& t : ticks_)
        {
            t.ending = true;
            t.scope.stop();
            if (t.wake)
                SetEvent(t.wake);
        }
    }

    void training_service::stop_ticks()
    {
        signal_ticks();
        for (tick_thread& t : ticks_)
            if (t.t.joinable())
                t.t.join();
    }

    void training_service::roles_loop(std::atomic<bool>& stop)
    {
        // Every two seconds: the roles follow the switch of the component (off, it reads nothing and contacts no
        // relay), the sessions that ended are purged or closed, the window gets their state, and the inventory of
        // the subscription starts when it is due. A failure that repeats from look to look is logged once (0.2.0).
        std::string last_failure, last_collection_failure;
        while (!stop)
        {
            if (uninstalling_)
            {
                // The uninstallation ends the roles itself, once the threads of the ticks, the inventory and the
                // reading of the data of a master under way have ended; uninstall_purge() refuses the readings
                // meanwhile.
                stop_ticks();
                corpus_stop_ = true;
                end_master_data();
                end_collector();
                join_collection();
                corpus_stop_ = false;
                roles_parked_ = true;
                roles_pause();
                continue;
            }
            bool want = false;
            {
                std::lock_guard<std::mutex> lock(m_);
                want = settings_.enabled;
            }
            if (restart_roles_.exchange(false) && host())
                stop_host();
            if (want && !host() && ws_)
            {
                start_host();
                // A new host is told how the storage stands at once.
                storage_told_.clear();
                storage_read_ = -1e9;
            }
            else if (!want && host())
                stop_host();
            // How the storage of the roles stands (0.10.0), every ten seconds, the cadence of the free space: shown
            // in the window, and told to the host on a change, which its subscription tells its master.
            if (ws_ && now() - storage_read_ >= 10)
            {
                storage_read_ = now();
                try
                {
                    const long long used = ws_->used();
                    workspace_budget_ = ws_->budget();
                    const std::string state = storage_state(used, ws_->budget(), disk_free_.load(),
                        disk_reserve_.load(), storage_last_);
                    storage_last_ = state;
                    json st = json::object();
                    st["state"] = state;
                    st["used"] = used;
                    {
                        std::lock_guard<std::mutex> lock(m_);
                        storage_status_ = st;
                    }
                    if (std::shared_ptr<training_host> h = host())
                        if (state != storage_told_)
                        {
                            h->set_storage(state);
                            storage_told_ = state;
                        }
                }
                catch (const std::exception& e)
                {
                    log_error(std::string("workspace: the state of the storage cannot be read (") + e.what() + ")");
                }
            }
            // Roles the switch turns off are no roles that fail to start.
            if (!want)
            {
                std::lock_guard<std::mutex> lock(m_);
                roles_problem_.clear();
            }
            // A pass a save of folders asked within ten seconds of the last one, once they passed (0.11.0).
            {
                std::lock_guard<std::mutex> lock(m_);
                if (folders_ask_due_ > 0 && now() >= folders_ask_due_)
                {
                    folders_ask_due_ = 0;
                    folders_asked_at_ = now();
                    ++corpus_asks_;
                }
            }
            json roles;
            if (std::shared_ptr<training_host> h = host())
            {
                // The inventories asked before the roles are read, which roles without a subscription drop.
                const unsigned long long asks = corpus_asks_.load();
                bool read = false;
                // The ticks run on threads of their own (0.10.0), started again here when an uninstallation gave the
                // roles back; this loop writes the events and reads the roles, and waits for no relay.
                start_ticks(h);
                try
                {
                    h->flush_events();
                    roles = roles_status(*h);
                    read = true;
                    last_failure.clear();
                }
                catch (const std::exception& e)
                {
                    if (e.what() != last_failure)
                        log_error(std::string("roles: ") + e.what());
                    last_failure = e.what();
                }
                student_active_ = roles.contains("student");
                /*
                    The collection of the documents of the subscription (0.11.0), in the background: a request made
                    before roles without a subscription were read is dropped.
                */
                if (read && !student_active_)
                    corpus_served_ = asks;
                try
                {
                    collection_tick(h);
                    last_collection_failure.clear();
                }
                catch (const std::exception& e)
                {
                    // A look of the collection that failed, memory short, is taken again at the next one, logged once.
                    try
                    {
                        if (e.what() != last_collection_failure)
                            log_error(std::string("inventory: ") + e.what());
                        last_collection_failure = e.what();
                    }
                    catch (...)
                    {
                    }
                }
            }
            else
                student_active_ = false;
            {
                // The roles move the revision of the status when they changed (0.10.0).
                std::lock_guard<std::mutex> lock(m_);
                if (roles != roles_)
                {
                    roles_ = roles;
                    ++roles_serial_;
                }
            }
            roles_pause();
        }
        stop_host();
    }

    void training_service::roles_pause()
    {
        const HANDLE events[2] = {stop_event, roles_wake_};
        WaitForMultipleObjects(roles_wake_ ? 2 : 1, events, FALSE, 2000);
    }

    void training_service::wake_roles()
    {
        if (roles_wake_)
            SetEvent(roles_wake_);
        for (tick_thread& t : ticks_)
            if (t.wake)
                SetEvent(t.wake);
    }

    json training_service::uninstall_purge()
    {
        // The loop of the roles leaves them to this request once its inventory ended. A loop held by a request to
        // the relay or to the worker for more than half a minute has it ended; nothing is purged before the loop
        // and its inventory have let go of the workspace and of the journal. Each request of the pipe runs on a thread
        // of its own: a second uninstallation meanwhile is refused.
        if (uninstall_busy_.exchange(true))
        {
            json busy = json::object();
            busy["error"] = "an uninstallation is under way";
            busy["busy"] = true;
            return busy;
        }
        struct release
        {
            std::atomic<bool>& busy;
            std::atomic<double>& until;
            ~release()
            {
                until = 1e300;
                busy = false;
            }
        } released{uninstall_busy_, uninstall_until_};
        /*
            The waits of the uninstallation end 25 minutes after it began at the latest (0.10.0), the requests to
            Albireo with them: the service answers within the half hour the installer gives it (setup.cpp). Each wait
            keeps its own bound within that one.
        */
        const double until = now() + 1500;
        uninstall_until_ = until;
        const auto left = [&](int seconds) {
            return static_cast<int>(std::max(0.0, std::min(static_cast<double>(seconds), until - now())));
        };
        const auto wait_while = [&](const std::function<bool()>& holds, int seconds) {
            const double end = now() + left(seconds);
            while (holds() && now() < end)
                Sleep(100);
        };
        roles_parked_ = false;
        uninstalling_ = true;
        master_data_stop_ = true;
        // The generation of dialogues writes in the workspace too: it ends first, its question in progress answered,
        // and Albireo takes back the general model a teacher took; its record goes in any case.
        const bool generation_ended = distillation_end(left(300));
        // The subscription of this computer gives back the teacher it holds: its next request sees the
        // uninstallation, and its download stops.
        wait_while([this] { return student_teacher_.load(); }, 300);
        bool albireo_restored = true, general_settled = true;
        size_t teachers_left = 0, teachers_serving = 0;
        json roles_left = json::array();
        if (generation_ended)
        {
            albireo_link albireo;
            std::string awaited;
            {
                std::lock_guard<std::mutex> lock(albireo_model_m_);
                std::vector<std::string> given_up;
                albireo_restored = restore_locked(albireo, false, &given_up);
                /*
                    What the record still says once the restore ends (0.10.0): a record of the functions alone says
                    that the general function settled; the functions it names, and those Albireo did not take back,
                    the installer tells, their teacher staying in Albireo.
                */
                general_settled = albireo_restored;
                std::string sealed;
                if (!albireo_restored && read_file(albireo_restore_file(), sealed, 1 << 16))
                {
                    try
                    {
                        const json r = json::parse_or_null(dpapi_open(sealed));
                        general_settled = r["settled"].as_bool(false);
                        for (const json& role : r["roles_left"].elements())
                            if (role.is_string() && !role.as_string().empty() && role.as_string().size() <= 64)
                                given_up.push_back(role.as_string());
                        if (r["roles_left"].size() > 0 && model_identifier(r["roles_model"].as_string()))
                            awaited = to_hex(sha256(r["roles_model"].as_string()));
                    }
                    catch (const std::exception&)
                    {
                    }
                }
                for (const std::string& role : given_up)
                {
                    bool named = false;
                    for (const json& known : roles_left.elements())
                        named = named || known.as_string() == role;
                    if (!named && roles_left.size() < 16)
                        roles_left.push_back(role);
                }
                remove_file(albireo_restore_file());
            }
            /*
                The teachers downloaded for the subscriptions of this computer leave Albireo, as far as it answers, a
                preparation under way ending first; those that stay for functions of the user (a function serves
                them, the restore gave their functions up or was to give them back) the installer counts apart from
                those Albireo kept (0.10.0).
            */
            std::lock_guard<std::mutex> lock(teachers_m_);
            teachers_forgotten_at_ = 0;
            teachers_left = remove_teachers_locked(albireo, awaited, true, &teachers_serving);
            // The teachers kept for the user are told to the installer: their record goes.
            std::lock_guard<std::mutex> spared_lock(spared_m_);
            write_spared_locked(std::set<std::string>());
        }
        wait_while([this] { return !roles_parked_; }, 30);
        bool abandoned = false;
        // The requests of the relay and of the worker taken again, unless the service stops: a stop that begins
        // meanwhile ends them again.
        const auto restore_requests = [this](bool worker) {
            if (service_stops_)
                return;
            http_restore();
            if (worker)
                client_->reset();
            if (service_stops_)
            {
                http_cancel_all("the service stops");
                client_->abandon("the service stops");
            }
        };
        if (!roles_parked_)
        {
            // The inventory under way stops as at a stop of the roles: what it decided stays, nothing more.
            http_cancel_all("the uninstallation");
            client_->abandon("the uninstallation");
            abandoned = true;
            corpus_stop_ = true;
            end_collector();
            {
                std::lock_guard<std::mutex> lock(collector_m_);
                if (master_job_)
                    master_job_->terminate(1);
            }
            wait_while([this] { return !roles_parked_; }, 120);
            // The worker stays abandoned through the purge, or until the roles go on.
            restore_requests(false);
        }
        // A reading of the data of a master holds the workspace and the journal as well.
        wait_while([this] { return master_data_calls_ > 0; }, 60);
        json report = json::object();
        // A teacher that Albireo still serves as its general model, which the installer tells the user about, and
        // the teachers downloaded for the subscriptions that Albireo kept.
        if (!general_settled)
            report["albireo_general_not_restored"] = true;
        if (roles_left.size() > 0)
            report["albireo_roles_left"] = roles_left;
        if (teachers_left > 0)
            report["albireo_teachers_left"] = static_cast<long long>(teachers_left);
        if (teachers_serving > 0)
            report["albireo_teachers_chosen"] = static_cast<long long>(teachers_serving);
        if (!roles_parked_ || master_data_calls_ > 0 || !generation_ended)
        {
            // The loop or the generation of dialogues still holds the workspace and the journal: nothing is purged,
            // the roles go on with a worker that takes requests again, and the installer says so and keeps the
            // service for another attempt.
            if (abandoned)
                restore_requests(true);
            uninstalling_ = false;
            master_data_stop_ = false;
            const std::string what = generation_ended ? "the roles" : "the generation of dialogues";
            log_error("uninstall: " + what + " did not stop; the data of the component stays");
            report["error"] = what + " did not stop: the data of the component stays in " + folder_;
            return report;
        }
        std::shared_ptr<training_host> h;
        {
            std::lock_guard<std::mutex> lock(host_m_);
            h.swap(host_);
            host_purges_.reset();
        }
        try
        {
            if (h)
            {
                // The ends of the roles are given a minute to reach the relay; the requests still in progress then
                // end, and everything purges.
                report["roles"] = h->uninstall(left(60), [] { http_cancel_all("the uninstallation"); });
                restore_requests(false);
            }
            else if (ws_)
            {
                // A component turned off contacts no relay: a host made for the purge, never started, purges here.
                h = make_host();
                report["roles"] = h->uninstall(0);
            }
        }
        catch (const std::exception& e)
        {
            if (http_cancelled())
                restore_requests(false);
            log_error(std::string("uninstall: ") + e.what());
            report["roles_error"] = e.what();
        }
        h.reset();
        student_active_ = false;
        // A purge of the roles still under way outside their lock (a join that takes back what a former subscription
        // left) holds the workspace and the journal: the uninstallation waits for it a minute at most, then keeps
        // the data of the component (0.2.0).
        wait_while([this] { return purge_calls_ > 0; }, 60);
        // So do the requests of the journal under way (0.10.0); none begins once the uninstallation began.
        wait_while([this] { return journal_calls_ > 0; }, 60);
        // What the roles leave: every area the registry of the workspace knows, the corpora of Pseudalis, the
        // journal and the folder of the state. The folder of the state, the marker of the workspace and the
        // settings, which name the workspace, stay unless the purge ran whole, and the installer names the
        // workspace whose files may remain.
        bool purged = false;
        const std::string workspace_root = ws_ ? ws_->root() : workspace_folder();
        if (purge_calls_ > 0)
            report["purge_error"] = "a purge of the roles did not end";
        else if (journal_calls_ > 0)
            report["purge_error"] = "a request of the journal did not end";
        else if (ws_ && journal_)
        {
            try
            {
                std::set<std::string> areas;
                for (const file_entry& f : journal_->files())
                    areas.insert(f.session);
                size_t refused = 0;
                for (const std::string& area : areas)
                {
                    refused += ws_->purge(area).refused.size();
                    journal_->erase_documents(area);
                }
                report["pseudalis_left"] = static_cast<long long>(forget_every_corpus(*journal_, *pseudalis_));
                if (refused > 0)
                    report["purge_error"] = std::to_string(refused) + " entries of the registry could not be removed "
                        "(held, or outside the workspace)";
                else
                    purged = true;
            }
            catch (const std::exception& e)
            {
                report["purge_error"] = e.what();
            }
        }
        else if (!journal_ && !file_exists(join_path(join_path(folder_, "state"), "training.db")) &&
                 holds_only_marker(workspace_root))
            purged = true;      // no journal was ever written, and the workspace holds no file
        else
        {
            std::string why;
            {
                std::lock_guard<std::mutex> lock(m_);
                why = workspace_problem_;
            }
            report["purge_error"] = "the workspace of the component is not open (" +
                (why.empty() ? std::string("no journal names its files") : why) + ")";
        }
        if (!purged)
        {
            log_error("uninstall: " + report["purge_error"].as_string() + "; the state, the settings and the "
                "workspace " + workspace_root + " stay");
            report["workspace"] = workspace_root;
            std::lock_guard<std::mutex> lock(m_);
            settings_.enabled = false;
            settings_changed_ = true;
            roles_ = json();
            ++roles_serial_;
            return report;
        }
        {
            // Under the lock that a clearing of the dialogues and a generation take before they use them (0.10.0).
            std::lock_guard<std::mutex> lock(distillation_m_);
            ws_.reset();
            journal_.reset();
        }
        /*
            The workspace first, emptied by the purges: its folders, each removed only when empty, then its marker and
            its copies, then the folder itself. The folder of the state follows, the identifier of the workspace last:
            a stop at any moment leaves a workspace that its marker and that identifier still open.
        */
        for (const std::string& top : workspace_folders())
            RemoveDirectoryW(widen(join_path(workspace_root, top)).c_str());
        for (const std::string& name : list_dir(workspace_root))
            if (name == ".albireo-training" || name.compare(0, 22, ".albireo-training.tmp-") == 0)
                remove_file(join_path(workspace_root, name));
        RemoveDirectoryW(widen(workspace_root).c_str());
        // The folder of the state, which SYSTEM and the administrators alone change, empties whole, the exports of the
        // migrations of its journal included.
        const std::string state = join_path(folder_, "state");
        remove_tree(join_path(state, "migration"));
        WIN32_FIND_DATAW found = {};
        HANDLE walk = FindFirstFileW(widen(join_path(state, "*")).c_str(), &found);
        if (walk != INVALID_HANDLE_VALUE)
        {
            do
            {
                if (!(found.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) &&
                        _wcsicmp(found.cFileName, L"workspace.id") != 0)
                    DeleteFileW(widen(join_path(state, narrow(found.cFileName))).c_str());
            }
            while (FindNextFileW(walk, &found));
            FindClose(walk);
        }
        remove_file(join_path(state, "workspace.id"));
        RemoveDirectoryW(widen(state).c_str());
        // The folder of the merged model of an export (0.12.0), unless an export under way holds it.
        {
            std::unique_lock<std::mutex> exporting(export_m_, std::try_to_lock);
            if (exporting.owns_lock())
            {
                remove_file(export_staging_file());
                remove_file(export_staging_file() + ".part");
                RemoveDirectoryW(widen(join_path(folder_, "export")).c_str());
            }
        }
        // The updates staged go too, a check under way ended first: no installer of the component stays behind.
        if (updater_)
        {
            http_cancel_all("the uninstallation");
            updater_->purge();
            restore_requests(false);
        }
        {
            std::lock_guard<std::mutex> lock(m_);
            settings_.enabled = false;
            settings_changed_ = true;
            roles_ = json();
            ++roles_serial_;
            remove_file(join_path(folder_, "settings.json"));
            // The installation of a student its master prepared (0.14.0), which a later installation would take.
            for (const char* name : {"albireo-training-student.json", "albireo-training-student.taking.json",
                    "albireo-training-student.taken.json", "albireo-training-student.refused.json"})
                remove_file(join_path(folder_, name));
        }
        log_info("uninstall: the roles ended and the data of the component purged");
        return report;
    }

    void training_service::join_collection()
    {
        if (!corpus_thread_.joinable())
            return;
        corpus_thread_.join();
        /*
            How the pass ended: a pass cut short is taken up as soon as it may, a failure spaces the next pass from its
            time, a whole pass ends the failures; a pass whose corpus closed meanwhile tells nothing.
        */
        const int outcome = corpus_outcome_.exchange(0);
        if (outcome == 0)
            return;
        corpus_cut_ = outcome == 2;
        if (outcome == 1)
            corpus_failures_ = 0;
        if (outcome == 3)
        {
            ++corpus_failures_;
            corpus_tried_ = now();
        }
    }

    void training_service::collection_tick(const std::shared_ptr<training_host>& h)
    {
        /*
            The collection of the documents of the subscription in the background (0.11.0): on unless its
            administrator stopped it, it takes a pass at the start of the service, for a corpus never collected, one
            older than the period of the rules of the activity, a pass asked, one cut short or one that failed, each
            once the pauses of the collection (collection_holds()) cleared and, but for a pass asked, the spacing of
            the failures passed (collection_starts()). A stop, a pause, a pass asked or the end of the subscription
            ends the pass under way at its next document, what it decided staying.
        */
        bool on = true;
        bool held = false;
        double period = 1800;
        {
            std::lock_guard<std::mutex> lock(m_);
            on = settings_.collection;
            held = !collection_holds_.empty();
            period = settings_.resources.inventory_minutes * 60;
        }
        const bool asked = corpus_asks_.load() != corpus_served_;
        if (corpus_running_)
        {
            if (!corpus_stop_ && (!on || held || asked || !student_active_ || uninstalling_))
            {
                corpus_stop_ = true;
                end_collector();
            }
            return;
        }
        join_collection();
        /*
            The counts of the collection are those of the dataset of the subscription: a subscription on another one,
            whoever joined it (the window, the host on its own, a move by the master, a policy of other documents),
            counts anew, its first pass asked at once.
        */
        const std::string area = h->corpus_area();
        if (!area.empty() && area != collection_area_)
        {
            corpus_used_ = -1;
            corpus_listed_ = 0;
            corpus_examined_ = 0;
            corpus_added_ = 0;
            corpus_excluded_ = 0;
            corpus_ended_ = 0;
            corpus_failures_ = 0;
            {
                std::lock_guard<std::mutex> lock(m_);
                corpus_reasons_ = json::object();
                corpus_error_.clear();
            }
            ++corpus_asks_;
            // Recorded last: a look that failed before resets them again at the next one.
            collection_area_ = area;
        }
        if (!on || held || !student_active_ || uninstalling_ ||
                !collection_starts(corpus_asks_.load() != corpus_served_, corpus_fresh_, corpus_cut_,
                    corpus_failures_.load(), h->corpus_age(), period, now() - corpus_tried_))
        {
            corpus_no_user_ = false;
            return;
        }
        // No user at the console: the collection reads the documents of no account, and waits for one (0.11.0).
        corpus_no_user_ = console_sid().empty();
        if (corpus_no_user_)
            return;
        corpus_stop_ = false;
        corpus_running_ = true;
        const unsigned long long serving = corpus_asks_.load();
        try
        {
            corpus_thread_ = std::thread([this, h] { corpus_inventory(h); });
        }
        catch (const std::exception& e)
        {
            // No thread now: the pass asked counts as served, and the failure spaces the next try, which stays due.
            corpus_running_ = false;
            corpus_served_ = serving;
            ++corpus_failures_;
            corpus_tried_ = now();
            // Told when memory allows: what came of the pass is decided already.
            try
            {
                const std::string why = std::string("the thread of a pass cannot start (") + e.what() + ")";
                log_error("inventory: " + why);
                std::lock_guard<std::mutex> lock(m_);
                corpus_error_ = why;
            }
            catch (...)
            {
            }
            return;
        }
        corpus_served_ = serving;
        corpus_tried_ = now();
        corpus_fresh_ = false;
        corpus_cut_ = false;
    }

    json training_service::collection_status()
    {
        json c = json::object();
        bool on = true;
        std::vector<std::string> holds;
        std::string error;
        json reasons;
        double period = 1800;
        {
            std::lock_guard<std::mutex> lock(m_);
            on = settings_.collection;
            holds = collection_holds_;
            error = corpus_error_;
            reasons = corpus_reasons_;
            period = settings_.resources.inventory_minutes * 60;
        }
        // Stopped by its administrator, running, paused, idle without a subscription, failed, or waiting for its
        // next pass (collection_state()).
        c["on"] = on;
        c["state"] = collection_state(on, corpus_running_.load(), !holds.empty(), student_active_.load(),
            corpus_failures_.load());
        // A pass due waits for a user at the console (0.11.0), one taken again after a failure as well.
        const std::string state = c["state"].as_string();
        if (corpus_no_user_ && (state == "waiting" || state == "failed"))
            c["no_user"] = true;
        json held = json::array();
        for (const std::string& w : holds)
            held.push_back(w);
        c["holds"] = held;
        c["listed"] = corpus_listed_.load();
        c["examined"] = corpus_examined_.load();
        c["used"] = corpus_used_.load();
        c["added"] = corpus_added_.load();
        c["excluded"] = corpus_excluded_.load();
        c["started_at"] = corpus_started_.load();
        const long long ended = corpus_ended_.load();
        c["ended_at"] = ended;
        // The seconds before the next pass, once a pass ended whole: the window has no clock of the service.
        if (ended > 0)
            c["next_in"] = std::max(0LL, ended + static_cast<long long>(period) - static_cast<long long>(now_unix()));
        if (!error.empty())
            c["error"] = error;
        c["reasons"] = reasons;
        return c;
    }

    void training_service::corpus_inventory(std::shared_ptr<training_host> host)
    {
        // The collector of the console session reads the documents of its account: confined, without network,
        // without any right to write.
        // The area of the corpus: the dataset of the subscription (D15), whose corpus of Pseudalis it names too.
        std::string error, area;
        effective_policy policy;
        // The corpus this policy is the one of: a corpus opened meanwhile takes nothing of this walk (0.10.0).
        unsigned long long serial = 0;
        if (!host->corpus_policy(policy, area, &serial))
        {
            corpus_running_ = false;
            return;
        }
        // The progress of this pass, which the status shows as it runs (0.11.0); the documents of the corpus stay
        // those it held until the walk of this pass ends.
        corpus_listed_ = 0;
        corpus_examined_ = 0;
        corpus_added_ = 0;
        corpus_excluded_ = 0;
        corpus_started_ = now_unix();
        // A pass that could not run says why, the next one spaced; the error stays until a pass runs whole.
        const auto failed = [this](const std::string& why) {
            log_error("inventory: " + why);
            {
                std::lock_guard<std::mutex> lock(m_);
                corpus_error_ = why;
            }
            corpus_outcome_ = 3;
            corpus_running_ = false;
        };
        std::string profile, sid;
        known_folders named_folders;
        win::job j;
        win::confined_process p;
        if (!start_collector(j, p, profile, sid, error, &named_folders))
        {
            failed(error);
            return;
        }
        // The collector takes the cap of the collection, or that of the computation while it runs (0.11.0).
        {
            std::string cap_error;
            j.set_cpu_cap(collection_cap_.load(), cap_error);
        }
        // The folders of the account of the console session (D20), whose documents the collector reads.
        document_folders folders;
        std::string source;
        if (!console_folders(sid, folders, &source))
        {
            WaitForSingleObject(p.process, 0);
            j.terminate(1);
            p.close();
            failed("the folders of the account of the console session cannot be read; no document is read");
            return;
        }
        /*
            The folders of the configuration of the students, written out for this account (0.14.0): one whose known
            folder the shell does not name reads nothing and is told to the master by its rank, as one whose walk
            reads nothing; template_ranks gives the rank in the configuration of each included folder written out.
        */
        const bool managed_source = source == "managed";
        std::vector<size_t> unresolved, template_ranks;
        bool import_unresolved = false;
        if (managed_source)
        {
            const size_t given = folders.included_folders.size();
            try
            {
                folders = resolve_managed_folders(folders, named_folders, &unresolved, &import_unresolved);
            }
            catch (const std::exception&)
            {
                WaitForSingleObject(p.process, 0);
                j.terminate(1);
                p.close();
                failed("the profile of the account of the console session cannot be named; no document is read");
                return;
            }
            for (size_t k = 0; k < given; ++k)
                if (std::find(unresolved.begin(), unresolved.end(), k) == unresolved.end())
                    template_ranks.push_back(k);
            if (!unresolved.empty() || import_unresolved)
                log_error("inventory: " + std::to_string(unresolved.size() + (import_unresolved ? 1 : 0)) +
                    " folder(s) "
                    "of the configuration of the master name a folder of the account that its shell does not know");
        }
        /*
            The job is known while the collector runs, and forgotten on every way out of this function; so are the
            requests of the inventory to Pseudalis, which the end of the collector cancels with it (0.10.0).
        */
        albireo::cancellable requests;
        struct known_job
        {
            training_service& s;
            known_job(training_service& owner, win::job& job, albireo::cancellable& cancel) : s(owner)
            {
                // A stop that ran before the job was known ends it here, before its walk.
                std::lock_guard<std::mutex> lock(s.collector_m_);
                s.collector_job_ = &job;
                s.collector_cancel_ = &cancel;
                if (s.corpus_stop_)
                {
                    job.terminate(1);
                    cancel.cancel();
                }
            }
            ~known_job()
            {
                std::lock_guard<std::mutex> lock(s.collector_m_);
                s.collector_job_ = nullptr;
                s.collector_cancel_ = nullptr;
            }
        } known(*this, j, requests);
        try
        {
            channel ch = handle_channel(p.from_child, p.to_child, 1u << 20);
            collector_client collector(ch);
            // The folders of the account and of its profile under the long names the collector lists (D20).
            std::vector<std::string> own = {profile, join_path(profile, "AppData"), join_path(profile, "OneDrive")};
            const std::vector<std::string> unsure = long_names(collector, folders, own);
            policy = with_folders(policy, folders);
            // The documents of the account by default; the folders it included otherwise. The folders of the
            // component, of Albireo and of Pseudalis are never entered.
            inventory_scope scope;
            scope.roots = policy.included_folders.empty() ? std::vector<std::string>{own[0]} :
                policy.included_folders;
            scope.excluded = policy.excluded_folders;
            scope.excluded.push_back(own[1]);
            scope.excluded.push_back(own[2]);
            scope.excluded.push_back(folder_);
            scope.excluded.push_back(ws_->root());
            if (const size_t held = hold_unsure_roots(scope, unsure))
                log_error("inventory: " + std::to_string(held) + " folder(s) of the account read nothing: a folder it "
                    "excludes, or its import folder, keeps a short name (8.3) that its collector could not write out");
            fictive_pseudonymizer pseudo(*pseudalis_, *journal_, area,
                fictive_settings_for(policy, computer_language()), &requests);
            const uint64_t max_bytes = static_cast<uint64_t>(policy.max_file_mb) << 20;
            corpus_builder::counts counts;
            /*
                A stop of the collection, a pause, a change or a stop of the roles ends the walk or the reading at
                once: what the inventory decided stays, a walk stopped removing no document for not being listed.
            */
            // Each file with the walk that reached it (0.15.0): 0 for the folders of the account, 1 for its import
            // folder.
            const auto visitor = [&](const corpus_builder::visitor& visit, unsigned walk) {
                return [&visit, walk, this](const file_facts& f, const std::string& why) {
                    if (corpus_stop_)
                        throw inventory_stopped("the collection stops");
                    if (f.walk == walk)
                        return visit(f, why);
                    file_facts g = f;
                    g.walk = walk;
                    return visit(g, why);
                };
            };
            // The progress of the pass, which the status shows as it runs (0.11.0).
            bool resumption_told = false;
            const corpus_builder::progress told = [this, &resumption_told](const corpus_builder::counts& c) {
                // A pass that takes up the listing of a stopped one says so once (0.15.0).
                if ((c.resumed > 0 || c.resumed_walked) && !resumption_told)
                {
                    resumption_told = true;
                    log_info("inventory: the pass takes up the listing of a stopped one, " + std::to_string(c.resumed) +
                        (c.resumed_walked ? " files, its walk done" : " files, its walk going on after them"));
                }
                corpus_listed_ = static_cast<long long>(c.listed);
                corpus_examined_ = static_cast<long long>(c.examined);
                corpus_used_ = static_cast<long long>(c.used);
                corpus_added_ = static_cast<long long>(c.added);
                corpus_excluded_ = static_cast<long long>(c.excluded);
            };
            // The walk of the folders of the account, then of its import folder.
            const auto walk_folders = [&](const corpus_builder::walk_mark& from, const corpus_builder::visitor& visit) {
                // The walk of the computer never enters the import folder, which has a walk of its own with the
                // families the session allows there.
                inventory_scope computer = scope;
                if (!policy.import_folder.empty())
                    computer.excluded.push_back(policy.import_folder);
                /*
                    A pass that resumes (0.15.0) walks after the last file it sealed; once in the import folder, the
                    folders of the account only tell which of them read nothing, none walked.
                */
                if (from.walk == 0)
                {
                    computer.resume_root = from.root;
                    computer.resume_path = from.path;
                    // The files its first part listed count in the bound of the walk.
                    computer.max_files -= std::min(computer.max_files, from.walk_listed);
                }
                else
                {
                    computer.resume_root = computer.roots.size();
                }
                const inventory_counts walked = collector.inventory(computer, policy, now_unix(), visitor(visit, 0));
                size_t refused = walked.refused_roots;
                // The folders of the configuration of the students that read nothing, by their ranks there (0.14.0).
                std::vector<size_t> unread = unresolved;
                if (managed_source && !policy.included_folders.empty())
                    for (size_t r : walked.refused_ranks)
                    {
                        // A folder within the import folder is read by the walk of that folder.
                        const bool imported = r < computer.roots.size() && !policy.import_folder.empty() &&
                            path_within(computer.roots[r], policy.import_folder);
                        if (r < template_ranks.size() && !imported)
                            unread.push_back(template_ranks[r]);
                    }
                bool import_unread = import_unresolved;
                // A stop between the two walks ends the inventory there: no document of the import folder
                // leaves the corpus for not being listed.
                if (corpus_stop_)
                    throw inventory_stopped("the collection stops");
                if (!policy.import_folder.empty())
                {
                    inventory_scope import = scope;
                    import.roots = {policy.import_folder};
                    // The import folder held as the roots are, by a folder it may hold under a short name.
                    if (hold_unsure_roots(import, unsure) > 0)
                        log_error("inventory: the import folder of the account reads nothing: a folder it "
                            "excludes keeps a short name (8.3) that its collector could not write out");
                    effective_policy p = policy;
                    p.families = policy.import_families;
                    if (from.walk == 1)
                    {
                        import.resume_root = from.root;
                        import.resume_path = from.path;
                        import.max_files -= std::min(import.max_files, from.walk_listed);
                    }
                    const inventory_counts imported = collector.inventory(import, p, now_unix(), visitor(visit, 1));
                    refused += imported.refused_roots;
                    // Missing, a link, or within a folder the walk never enters (0.14.0).
                    import_unread = import_unread || imported.refused_roots > 0 || !imported.refused_ranks.empty();
                }
                {
                    std::sort(unread.begin(), unread.end());
                    unread.erase(std::unique(unread.begin(), unread.end()), unread.end());
                    if (unread.size() > 64)
                        unread.resize(64);
                    std::lock_guard<std::mutex> lock(m_);
                    managed_unread_ = managed_source ? unread : std::vector<size_t>();
                    managed_import_unread_ = managed_source && import_unread;
                }
                // A folder of the account that is missing, a link, reached through a link or on a drive that is
                // not fixed reads nothing: said, its path aside.
                if (refused > 0)
                    log_error("inventory: " + std::to_string(refused) + " folder(s) of the account read nothing: "
                        "missing, a link, reached through a link, or not on a fixed drive");
            };
            /*
                A pass stopped (the service stopped, the computer cut off) is taken up by the next one under the same
                folders and policy, after the last file its listing sealed (0.15.0).
            */
            const bool taken = host->update_corpus(
                [&](const corpus_builder::walk_mark& from, const corpus_builder::visitor& visit) {
                    // A collector ended by the stop fails its walk: the inventory stops there, as at a reading.
                    try
                    {
                        walk_folders(from, visit);
                    }
                    catch (const inventory_stopped&)
                    {
                        throw;
                    }
                    catch (const std::exception&)
                    {
                        if (corpus_stop_)
                            throw inventory_stopped("the collection stops");
                        throw;
                    }
                },
                walk_digest(scope, policy),
                [&](const file_facts& f) {
                    if (corpus_stop_)
                        throw inventory_stopped("the collection stops");
                    // A collector ended by the stop fails its reading: the document keeps its former decision.
                    try
                    {
                        return collector.read(f, max_bytes);
                    }
                    catch (const std::exception&)
                    {
                        if (corpus_stop_)
                            throw inventory_stopped("the collection stops");
                        throw;
                    }
                },
                pseudo.function(), pseudo.writer(), pseudo.readiness(), &counts, &folders, serial, told);
            collector.quit();
            if (taken)
            {
                // A whole pass: the files of the walk set aside now by reason, which the window shows, and no error.
                json reasons = json::object();
                for (const auto& kv : counts.aside)
                    reasons[kv.first] = static_cast<long long>(kv.second);
                {
                    std::lock_guard<std::mutex> lock(m_);
                    corpus_reasons_ = reasons;
                    corpus_error_.clear();
                }
                corpus_used_ = static_cast<long long>(counts.used);
                corpus_ended_ = now_unix();
                corpus_outcome_ = 1;
                log_info("inventory: " + std::to_string(counts.used) + " documents in the corpus");
            }
        }
        catch (const inventory_stopped& e)
        {
            // Cut short: the next pass takes it up as soon as it may, what this one decided staying.
            corpus_outcome_ = 2;
            log_info(std::string("inventory: stopped before its end (") + e.what() + "); the next pass takes it up");
        }
        catch (const std::exception& e)
        {
            if (corpus_stop_)
            {
                corpus_outcome_ = 2;
                log_info(std::string("inventory: stopped before its end (") + e.what() + "); the next pass takes it "
                    "up");
            }
            else
            {
                log_error(std::string("inventory: ") + e.what());
                std::lock_guard<std::mutex> lock(m_);
                corpus_error_ = e.what();
                corpus_outcome_ = 3;
            }
        }
        WaitForSingleObject(p.process, 5000);
        j.terminate(1);
        p.close();
        corpus_running_ = false;
    }

    bool training_service::console_folders(const std::string& sid, document_folders& folders, std::string* where)
    {
        std::string source;
        {
            std::lock_guard<std::mutex> lock(m_);
            source = folders_of(sid, folders);
        }
        if (where)
            *where = source;
        if (source == "invalid")
            log_error("folders: the folders of the account of the console session are out of their form; no document "
                "is read until it saves them again from its window");
        return source != "invalid" && source != "unknown";
    }

    bool training_service::start_collector(win::job& j, win::confined_process& p, std::string& profile,
        std::string& sid, std::string& error, known_folders* known)
    {
        const DWORD console = WTSGetActiveConsoleSessionId();
        HANDLE token = console != 0xFFFFFFFF ? win::collector_token(console, error) : nullptr;
        HANDLE user = nullptr;
        sid.clear();
        if (console != 0xFFFFFFFF && WTSQueryUserToken(console, &user))
        {
            wchar_t raw[MAX_PATH] = {};
            DWORD size = MAX_PATH;
            if (GetUserProfileDirectoryW(user, raw, &size))
                profile = narrow(raw);
            // The known folders of the account, which the folders of the configuration of the students name (0.14.0).
            if (known)
                *known = known_folders_of(user);
            // The account, whose folders the inventory reads (D20).
            try
            {
                sid = token_sid(user);
            }
            catch (const std::exception&)
            {
                sid.clear();
            }
            CloseHandle(user);
        }
        if (!token || profile.empty() || !j.limit(512ull << 20, 1, error) ||
            !win::start_confined(token, widen(program("albireo-training-collector.exe")), L"", L"winsta0\\default", j,
                p, error))
        {
            if (!token || profile.empty())
                error = "no console session with a profile";
            if (token) CloseHandle(token);
            return false;
        }
        CloseHandle(token);
        return true;
    }

    std::vector<std::string> training_service::master_data(const std::string& folder, const std::string& chooser,
        const std::function<bool()>& stopped)
    {
        const auto ends = [this, &stopped] { return master_data_stop_.load() || (stopped && stopped()); };
        // The documents of the folder the account of the console session chose for its master (D21), read by the
        // collector of that session as an inventory reads them, under the local policy of this computer and
        // pseudonymized as it asks, in an area of the workspace of their own that the reading empties again: the
        // session holds them, split into shares sealed for the students that receive them. A stop or an
        // uninstallation of the roles ends the reading and waits for it.
        std::unique_lock<std::mutex> one(master_data_m_, std::try_to_lock);
        if (!one.owns_lock())
            throw std::runtime_error("the data of a master is being read already");
        struct reading
        {
            std::atomic<int>& calls;
            explicit reading(std::atomic<int>& c) : calls(c) { ++calls; }
            ~reading() { --calls; }
        } under_way(master_data_calls_);
        if (master_data_stop_ || uninstalling_ || service_stops_ || !ws_ || !journal_ || !pseudalis_)
            throw std::runtime_error("the roles stop: the data of the master is not read");
        effective_policy policy;
        {
            std::lock_guard<std::mutex> lock(m_);
            policy = intersect(settings_.policy, master_rules());
        }
        policy.import_families.clear();
        /*
            One area for every reading, emptied before and after it: a reading cut short leaves nothing for long. Its
            name has the 32 hexadecimal digits of the areas of the workspace (master_data_area), which refused the
            former "master-data" and every document read under it (D20).
        */
        const std::string area = master_data_area;
        // The requests of the reading to Pseudalis, which its end cancels with its collector (0.10.0).
        albireo::cancellable requests;
        const auto purge = [&] {
            try
            {
                ws_->purge(area);
                journal_->erase_documents(area);
                forget_corpus(*journal_, *pseudalis_, area, &requests);
            }
            catch (const std::exception& e)
            {
                log_error("master data: " + std::string(e.what()));
            }
        };
        purge();
        // The purge forbids a corpus of Pseudalis to the area (forget_corpus()): this reading makes a new one.
        allow_corpus(*journal_, area);
        std::string error, profile, sid;
        known_folders named_folders;
        win::job j;
        win::confined_process p;
        if (!start_collector(j, p, profile, sid, error, &named_folders))
            throw std::runtime_error("the data of the master cannot be read: " + error);
        /*
            The collector reads as the account of the console session: the account that chose the folder, which
            staged the change or sent the request (D21), must be that one, whoever logged on since.
        */
        if (chooser.empty() || chooser != sid)
        {
            WaitForSingleObject(p.process, 0);
            j.terminate(1);
            p.close();
            throw std::runtime_error("the data of the master cannot be read: the folder is read as the account of the "
                "console session, which did not choose it");
        }
        // The folders the account of the console session left out stay out of the data of its master too (D20).
        document_folders folders;
        std::string source;
        bool written_out = console_folders(sid, folders, &source);
        // Those of a configuration of the students, written out for the account (0.14.0).
        if (written_out && source == "managed")
        {
            try
            {
                folders = resolve_managed_folders(folders, named_folders);
            }
            catch (const std::exception&)
            {
                written_out = false;
            }
        }
        if (!written_out)
        {
            WaitForSingleObject(p.process, 0);
            j.terminate(1);
            p.close();
            throw std::runtime_error("the data of the master cannot be read: the folders of the account of the "
                "console session cannot be read");
        }
        // The job is known while the collector reads, so that a stop of the roles ends it.
        struct known_job
        {
            training_service& s;
            known_job(training_service& owner, win::job& job, albireo::cancellable& cancel) : s(owner)
            {
                std::lock_guard<std::mutex> lock(s.collector_m_);
                s.master_job_ = &job;
                s.master_cancel_ = &cancel;
                if (s.master_data_stop_)
                {
                    job.terminate(1);
                    cancel.cancel();
                }
            }
            ~known_job()
            {
                std::lock_guard<std::mutex> lock(s.collector_m_);
                s.master_job_ = nullptr;
                s.master_cancel_ = nullptr;
            }
        } known(*this, j, requests);
        std::string data_key = random_bytes(32), journal_key = random_bytes(32);
        std::vector<std::string> documents;
        const auto finish = [&] {
            WaitForSingleObject(p.process, 5000);
            j.terminate(1);
            p.close();
            purge();
            wipe_secret(data_key);
            wipe_secret(journal_key);
        };
        try
        {
            channel ch = handle_channel(p.from_child, p.to_child, 1u << 20);
            collector_client collector(ch);
            // The folder of the master and those of the account and of its profile under their long names (D20).
            std::vector<std::string> own = {folder, join_path(profile, "AppData"), join_path(profile, "OneDrive")};
            const std::vector<std::string> unsure = long_names(collector, folders, own);
            policy.included_folders = {own[0]};
            policy.excluded_folders = folders.excluded_folders;
            // The import folder of the account as well, whose documents follow the rule of the import folders.
            if (!folders.import_folder.empty())
                policy.excluded_folders.push_back(folders.import_folder);
            policy.import_folder.clear();
            inventory_scope scope;
            scope.roots = {own[0]};
            scope.excluded = policy.excluded_folders;
            scope.excluded.push_back(own[1]);
            scope.excluded.push_back(own[2]);
            scope.excluded.push_back(folder_);
            scope.excluded.push_back(ws_->root());
            if (hold_unsure_roots(scope, unsure) > 0)
                throw std::runtime_error("a folder the account of the console session excludes, or its import folder, "
                    "keeps a short name (8.3) that its collector could not write out, and may lie within the folder");
            fictive_pseudonymizer pseudo(*pseudalis_, *journal_, area,
                fictive_settings_for(policy, computer_language()), &requests);
            const uint64_t max_bytes = static_cast<uint64_t>(policy.max_file_mb) << 20;
            corpus_builder builder(*journal_, *ws_, area, data_key, journal_key, policy);
            // The sealed documents within what a session carries, and a little more for their seals.
            builder.set_share(max_master_data_bytes + (max_master_data_bytes >> 4));
            corpus_builder::counts counts = builder.update(
                [&](const corpus_builder::visitor& visit) {
                    collector.inventory(scope, policy, now_unix(), [&](const file_facts& f, const std::string& why) {
                        if (ends())
                            throw inventory_stopped("the reading stops");
                        return visit(f, why);
                    });
                },
                now_unix(),
                [&](const file_facts& f) {
                    if (ends())
                        throw inventory_stopped("the reading stops");
                    return collector.read(f, max_bytes);
                },
                pseudo.function(), pseudo.writer(), pseudo.readiness(), ends);
            collector.quit();
            // A set of documents in part is refused: those waiting for Pseudalis, or beyond what a session carries.
            if (counts.reasons["pseudonymization"] > 0)
                throw std::runtime_error(std::to_string(counts.reasons["pseudonymization"]) + " documents wait for "
                    "their fictive values: Pseudalis does not answer");
            if (counts.reasons["budget"] > 0)
                throw std::runtime_error("the folder holds more than the " +
                    std::to_string(max_master_data_bytes >> 20) + " MiB a session carries, or than the workspace "
                    "holds (" + std::to_string(counts.reasons["budget"]) + " documents left out)");
            long long bytes = 0;
            for (const std::string& path : builder.corpus_files())
            {
                const std::string id = path.substr(path.find_last_of('/') + 1);
                for (std::string& text : corpus_documents(data_key, area, id, ws_->read_file(path, 1LL << 30)))
                {
                    bytes += static_cast<long long>(text.size());
                    if (bytes > max_master_data_bytes)
                        throw std::runtime_error("the folder holds more than the " +
                            std::to_string(max_master_data_bytes >> 20) + " MiB a session carries");
                    documents.push_back(std::move(text));
                }
            }
            log_info("master data: " + std::to_string(counts.used) + " documents of " + folder);
        }
        catch (...)
        {
            finish();
            throw;
        }
        finish();
        return documents;
    }

    json training_service::roles_status(training_host& host)
    {
        return host.status();
    }

    // Set on a thread whose RevertToSelf() failed: it acts as the client still, and its connection ends.
    thread_local bool identity_kept = false;

    // Runs act as the client of the pipe, which opened it for impersonation (win::open_service_pipe), or, given the
    // identity an account lent when it staged an export (stager, D21), as that account: an identification alone
    // opens no file. What act throws comes back once the service is itself again.
    void as_client(HANDLE pipe, HANDLE stager, const std::function<void()>& act)
    {
        if (stager ? !ImpersonateLoggedOnUser(stager) : !ImpersonateNamedPipeClient(pipe))
            throw std::runtime_error(stager ? "the service cannot act as the account that asked for this change" :
                "the service cannot act as the client of the window");
        bool failed = false;
        std::string error;
        try
        {
            HANDLE token = nullptr;
            SECURITY_IMPERSONATION_LEVEL level = SecurityAnonymous;
            DWORD size = 0;
            if (OpenThreadToken(GetCurrentThread(), TOKEN_QUERY, TRUE, &token))
            {
                GetTokenInformation(token, TokenImpersonationLevel, &level, sizeof(level), &size);
                CloseHandle(token);
            }
            if (level < SecurityImpersonation)
                throw std::runtime_error("the window did not let the service act as its account");
            act();
        }
        catch (const std::exception& e)
        {
            failed = true;
            error = e.what();
        }
        catch (...)
        {
            failed = true;
        }
        if (!RevertToSelf())
        {
            identity_kept = true;
            throw std::runtime_error("the service could not take its own identity back (error " +
                std::to_string(GetLastError()) + "): the connection of the window ends");
        }
        if (failed)
            throw std::runtime_error(error.empty() ? std::string("the export failed") : error);
    }

    // A handle closed with its scope.
    struct owned_handle
    {
        HANDLE h = INVALID_HANDLE_VALUE;
        owned_handle() = default;
        explicit owned_handle(HANDLE given) : h(given) {}
        ~owned_handle()
        {
            if (valid())
                CloseHandle(h);
        }
        owned_handle(const owned_handle&) = delete;
        owned_handle& operator=(const owned_handle&) = delete;
        bool valid() const { return h != INVALID_HANDLE_VALUE && h != nullptr; }
    };

    // The path of an open file or folder as Windows resolved it, in the form \\?\..., or "".
    std::wstring resolved_path(HANDLE h)
    {
        std::vector<wchar_t> buffer(MAX_PATH + 1);
        DWORD n = GetFinalPathNameByHandleW(h, buffer.data(), static_cast<DWORD>(buffer.size()),
            FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
        if (n >= buffer.size())
        {
            buffer.resize(n + 1);
            n = GetFinalPathNameByHandleW(h, buffer.data(), static_cast<DWORD>(buffer.size()),
                FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
        }
        return n == 0 || n >= buffer.size() ? std::wstring() : std::wstring(buffer.data(), n);
    }

    // A path without separators at its end.
    std::wstring without_end_separators(std::wstring p)
    {
        while (!p.empty() && (p.back() == L'\\' || p.back() == L'/'))
            p.pop_back();
        return p;
    }

    // A path without the prefix \\?\ (\\?\UNC\ giving \\) and without separators at its end.
    std::wstring plain_path(std::wstring p)
    {
        if (p.compare(0, 8, L"\\\\?\\UNC\\") == 0)
            p = L"\\\\" + p.substr(8);
        else if (p.compare(0, 4, L"\\\\?\\") == 0)
            p = p.substr(4);
        return without_end_separators(p);
    }

    bool same_path(const std::wstring& a, const std::wstring& b)
    {
        return a.size() == b.size() && CompareStringOrdinal(a.c_str(), static_cast<int>(a.size()), b.c_str(),
            static_cast<int>(b.size()), TRUE) == CSTR_EQUAL;
    }

    // Writes size bytes through a handle.
    void write_all(HANDLE h, const char* data, size_t size)
    {
        while (size > 0)
        {
            const DWORD part = static_cast<DWORD>(std::min<size_t>(size, 1u << 20));
            DWORD put = 0;
            if (!WriteFile(h, data, part, &put, nullptr))
                throw std::runtime_error("the export cannot be written (error " + std::to_string(GetLastError()) +
                    ")");
            if (put == 0)
                throw std::runtime_error("the export cannot be written: the disk took no byte");
            data += put;
            size -= put;
        }
    }

    // The room kept beside a bound of a merged model.
    const unsigned long long merge_margin = 256ull << 20;

    // Whether a file of that handle goes with its last handle.
    bool set_deleted(HANDLE file, bool deleted)
    {
        FILE_DISPOSITION_INFO gone = { static_cast<BOOLEAN>(deleted ? TRUE : FALSE) };
        return SetFileInformationByHandle(file, FileDispositionInfo, &gone, sizeof(gone)) != 0;
    }

    // The serial number of the volume of a folder, or 0.
    unsigned long volume_of(const std::string& folder)
    {
        owned_handle h(CreateFileW(widen(folder).c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE |
            FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr));
        DWORD serial = 0;
        return h.valid() && GetVolumeInformationByHandleW(h.h, nullptr, 0, &serial, nullptr, nullptr, nullptr, 0) ?
            serial : 0;
    }

    /*
        A folder of the client of the pipe, opened as the client and held open, sharing no deletion, while an
        export writes in it: a folder that is no link and that no link leads to. Its files are staged under names
        drawn at random, checked to lie in it and deleted with their handles until commit() gives them their
        names through their handles, within the folder held: a file or a link under any name is never written
        through, nor replaced. In a folder of the network, whose server refuses a rename beside the handle of a
        folder, a rename names the full path of its file instead (\\?\UNC\...), which the name UNC, if the account
        defines it for its own session meanwhile as it may a drive letter, could lead to another folder of that
        share, one the account may write to itself. Run as the client, but for its destruction, which deletes
        the files staged and not committed.
    */
    class client_folder
    {
    public:
        explicit client_folder(const std::string& folder) : folder_(folder)
        {
            dir_.h = CreateFileW(widen(folder).c_str(), FILE_LIST_DIRECTORY | FILE_TRAVERSE | FILE_READ_ATTRIBUTES |
                SYNCHRONIZE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            if (!dir_.valid())
            {
                const DWORD why = GetLastError();
                throw std::runtime_error(why == ERROR_FILE_NOT_FOUND || why == ERROR_PATH_NOT_FOUND ?
                    "the folder " + folder + " does not exist" :
                    "the folder " + folder + " cannot be opened (error " + std::to_string(why) + ")");
            }
            BY_HANDLE_FILE_INFORMATION info;
            if (!GetFileInformationByHandle(dir_.h, &info))
                throw std::runtime_error("the folder " + folder + " cannot be read (error " +
                    std::to_string(GetLastError()) + ")");
            if (!(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
                throw std::runtime_error(folder + " is a file, not a folder");
            // A link is a reparse point that names another place; a folder of a storage in the cloud, whose
            // reparse point names none, is a folder as any other. A volume without reparse points (FAT, exFAT)
            // has no tag to read.
            if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)
            {
                FILE_ATTRIBUTE_TAG_INFO tag;
                if (!GetFileInformationByHandleEx(dir_.h, FileAttributeTagInfo, &tag, sizeof(tag)))
                    throw std::runtime_error("the folder " + folder + " cannot be read (error " +
                        std::to_string(GetLastError()) + ")");
                if (IsReparseTagNameSurrogate(tag.ReparseTag))
                    throw std::runtime_error("the folder " + folder + " is a link: choose the folder it leads to");
            }
            // The folder Windows resolved is the one the client named, in its long names: a link among its parents
            // leads elsewhere.
            dir_path_ = without_end_separators(resolved_path(dir_.h));
            std::vector<wchar_t> full(32768), long_name(32768);
            DWORD n = GetFullPathNameW(widen(folder).c_str(), static_cast<DWORD>(full.size()), full.data(), nullptr);
            std::wstring named = n > 0 && n < full.size() ? std::wstring(full.data(), n) : std::wstring();
            n = named.empty() ? 0 : GetLongPathNameW(named.c_str(), long_name.data(),
                static_cast<DWORD>(long_name.size()));
            if (n > 0 && n < long_name.size())
                named.assign(long_name.data(), n);
            if (dir_path_.empty() || named.empty() || !same_path(plain_path(dir_path_), plain_path(named)))
                throw std::runtime_error("the folder " + folder + " is reached through a link" +
                    (dir_path_.empty() ? std::string() : " (it leads to " + narrow(plain_path(dir_path_)) + ")") +
                    ": choose the folder it leads to");
            // A redirector may refuse the writes of a file deleted with its handle: a folder of the network takes
            // that state only when its file fails.
            remote_ = dir_path_.compare(0, 8, L"\\\\?\\UNC\\") == 0;
            wchar_t system[MAX_PATH + 1] = {};
            DWORD serial = 0;
            if (GetVolumeInformationByHandleW(dir_.h, nullptr, 0, &serial, nullptr, nullptr, system, MAX_PATH + 1))
            {
                volume_ = serial;
                fat_ = std::wstring(system).compare(0, 3, L"FAT") == 0;
            }
        }

        ~client_folder()
        {
            for (const std::unique_ptr<staged_file>& staged : staged_)
                if (staged->file.valid())
                    set_deleted(staged->file.h, true);
        }

        client_folder(const client_folder&) = delete;
        client_folder& operator=(const client_folder&) = delete;

        const std::string& name() const { return folder_; }
        unsigned long volume() const { return volume_; }
        // Whether the volume holds files of 4 GiB at most (FAT32).
        bool small_files() const { return fat_; }

        // The bytes free on the volume of the folder.
        unsigned long long free_space() const
        {
            ULARGE_INTEGER available;
            return GetDiskFreeSpaceExW((plain_path(dir_path_) + L"\\").c_str(), &available, nullptr, nullptr) ?
                available.QuadPart : 0;
        }

        // Whether the folder holds an entry of that name.
        bool holds(const std::string& name) const
        {
            return GetFileAttributesW((dir_path_ + L"\\" + widen(name)).c_str()) != INVALID_FILE_ATTRIBUTES;
        }

        /*
            Deletes the files an export cut short left in the folder under the names it draws for what it stages
            or replaced, which no other program gives; those of an export under way are held by handles that share
            their deletion with no other program, and do not open. A file set aside that a failed export could not
            give its name again keeps a name that tells its own, which its error gave, and stays.
        */
        void sweep() const
        {
            struct search_handle
            {
                HANDLE h;
                ~search_handle()
                {
                    if (h != INVALID_HANDLE_VALUE)
                        FindClose(h);
                }
            };
            WIN32_FIND_DATAW found;
            const search_handle search = { FindFirstFileW((dir_path_ + L"\\.albireo-training-*").c_str(), &found) };
            if (search.h == INVALID_HANDLE_VALUE)
                return;
            do
            {
                const std::wstring entry = found.cFileName;
                if ((found.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || !ours(entry))
                    continue;
                owned_handle stale(CreateFileW((dir_path_ + L"\\" + entry).c_str(), DELETE | SYNCHRONIZE, 0, nullptr,
                    OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
                if (stale.valid() && same_path(resolved_path(stale.h), dir_path_ + L"\\" + entry))
                    set_deleted(stale.h, true);
            } while (FindNextFileW(search.h, &found));
        }

        // Stages the file of that name: fill writes its bytes through the handle of a file created under a name
        // drawn at random, deleted with its handle until commit().
        void stage(const std::string& name, const std::function<void(HANDLE)>& fill)
        {
            std::unique_ptr<staged_file> staged(new staged_file());
            staged->name = name;
            const std::wstring path = dir_path_ + L"\\" + drawn(L".partial");
            staged->file.h = CreateFileW(path.c_str(), GENERIC_WRITE | DELETE | SYNCHRONIZE, 0, nullptr, CREATE_NEW,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            if (!staged->file.valid())
                throw std::runtime_error("no file can be created in " + folder_ + " (error " +
                    std::to_string(GetLastError()) + ")");
            try
            {
                if (!remote_ && !set_deleted(staged->file.h, true))
                    throw std::runtime_error("no file can be created in " + folder_ + " (error " +
                        std::to_string(GetLastError()) + ")");
                if (!same_path(resolved_path(staged->file.h), path))
                    throw std::runtime_error("the folder " + folder_ + " changed while the export wrote in it");
                fill(staged->file.h);
                if (!FlushFileBuffers(staged->file.h))
                    throw std::runtime_error("the export cannot be written in " + folder_ + " (error " +
                        std::to_string(GetLastError()) + ")");
            }
            catch (...)
            {
                set_deleted(staged->file.h, true);
                throw;
            }
            staged_.push_back(std::move(staged));
        }

        /*
            Gives the staged files their names, the last staged first, all or none: the files of those names go
            aside first, under names that tell theirs, through handles that share their deletion with no other
            program, then the staged files take the names; a step that fails puts everything back, and its error
            names a file set aside that could not take its name again and a new file that could not leave the name
            it took. Once all took their names, the files set aside go, a file whose deletion fails (a model that a
            program maps) under a name that sweep() deletes; commit() returns those that kept a name set aside. A
            read-only file is not replaced; a service ended within these steps may leave files set aside, which
            stay for their owner.
        */
        std::string commit()
        {
            struct former
            {
                owned_handle file;
                std::wstring name;
                std::wstring path;           // its full path, by which it is opened
                std::wstring place;          // what a rename to its name names (target())
                std::wstring aside_name;
                std::wstring aside_place;
                std::wstring gone_place;
                bool aside = false;
            };
            /*
                Every name, every target, every slot and the room of a rename are drawn before the first rename: the
                undo allocates nothing. A rename within a folder of this computer names its name beside the handle of
                the folder held, which no path leads elsewhere; within a folder of the network, whose server refuses
                such a handle, it names the full path of its file (windows/file_rename.h).
            */
            const auto target = [this](const std::wstring& name) {
                return remote_ ? dir_path_ + L"\\" + name : name;
            };
            const size_t count = staged_.size();
            std::vector<std::unique_ptr<former>> formers;
            std::vector<std::wstring> away;
            formers.reserve(count);
            away.reserve(count);
            size_t longest = 0;
            for (const std::unique_ptr<staged_file>& staged : staged_)
            {
                std::unique_ptr<former> f(new former());
                f->name = widen(staged->name);
                f->path = dir_path_ + L"\\" + f->name;
                f->place = target(f->name);
                f->aside_name = drawn(L"." + f->name + L".former");
                f->aside_place = target(f->aside_name);
                f->gone_place = target(drawn(L".partial"));
                away.push_back(target(drawn(L".partial")));
                longest = std::max(longest, std::max(std::max(f->place.size(), f->aside_place.size()),
                    std::max(f->gone_place.size(), away.back().size())));
                formers.push_back(std::move(f));
            }
            if (!remote_ && !win::rename_within_ready())
                throw std::runtime_error("the files of the export cannot take their names in " + folder_ +
                    ": Windows gives no rename within a folder");
            std::vector<unsigned long long> request(win::rename_room(longest));
            const auto rename_file = [this, &request](HANDLE file, const std::wstring& place) {
                return remote_ ? win::rename_to(file, place, request) : win::rename_within(file, dir_.h, place,
                    request);
            };
            std::vector<char> placed(count, 0), back(count, 1), stays(count, 0), stuck(count, 0);
            std::exception_ptr failure;
            try
            {
                for (size_t k = count; k-- > 0;)
                {
                    former& f = *formers[k];
                    const std::string name = staged_[k]->name;
                    const std::wstring& path = f.path;
                    f.file.h = CreateFileW(path.c_str(), DELETE | SYNCHRONIZE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                        nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS, nullptr);
                    if (!f.file.valid())
                    {
                        const DWORD why = GetLastError();
                        if (why == ERROR_FILE_NOT_FOUND)
                            continue;
                        throw std::runtime_error(name + " cannot be replaced in " + folder_ + " (error " +
                            std::to_string(why) + "): " + (why == ERROR_SHARING_VIOLATION ? "another program holds it" :
                            why == ERROR_ACCESS_DENIED ? "the account of the window may not replace it" :
                            "it cannot be opened"));
                    }
                    BY_HANDLE_FILE_INFORMATION info;
                    const bool file = GetFileInformationByHandle(f.file.h, &info) &&
                        !(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY);
                    if (!file || !same_path(resolved_path(f.file.h), path))
                        throw std::runtime_error(name + " in " + folder_ + " is no file to replace");
                    if (info.dwFileAttributes & FILE_ATTRIBUTE_READONLY)
                        throw std::runtime_error(name + " in " + folder_ + " is read-only: make it writable, or choose "
                            "another folder");
                    if (!rename_file(f.file.h, f.aside_place))
                        throw std::runtime_error(name + " cannot be replaced in " + folder_ + " (error " +
                            std::to_string(GetLastError()) + ")");
                    f.aside = true;
                }
                for (size_t k = count; k-- > 0;)
                {
                    staged_file& staged = *staged_[k];
                    if (!set_deleted(staged.file.h, false) ||
                            !rename_file(staged.file.h, formers[k]->place))
                    {
                        const DWORD why = GetLastError();
                        set_deleted(staged.file.h, true);
                        throw std::runtime_error(staged.name + " cannot be written in " + folder_ + " (error " +
                            std::to_string(why) + ")");
                    }
                    placed[k] = 1;
                }
            }
            catch (...)
            {
                failure = std::current_exception();
            }
            if (failure)
            {
                // The files placed leave their names and go, a file that cannot leave its name going with its
                // handle at once, unless its deletion fails too; then the files set aside take their names again.
                for (size_t k = 0; k < count; ++k)
                {
                    if (!placed[k])
                        continue;
                    staged_file& staged = *staged_[k];
                    const bool left = rename_file(staged.file.h, away[k]);
                    const bool gone = set_deleted(staged.file.h, true);
                    if (!left)
                    {
                        CloseHandle(staged.file.h);
                        staged.file.h = INVALID_HANDLE_VALUE;
                        stays[k] = gone ? 0 : 1;
                    }
                }
                for (size_t k = 0; k < count; ++k)
                    if (formers[k]->aside)
                        back[k] = rename_file(formers[k]->file.h, formers[k]->place) ? 1 : 0;
                std::string stayed, kept;
                for (size_t k = 0; k < count; ++k)
                {
                    if (stays[k])
                        stayed += (stayed.empty() ? std::string() : std::string(", ")) + staged_[k]->name;
                    if (!back[k])
                        kept += (kept.empty() ? std::string() : std::string(", ")) +
                            narrow(formers[k]->aside_name) + " (" + staged_[k]->name + ")";
                }
                std::string why = "the export cannot be written in " + folder_;
                try
                {
                    std::rethrow_exception(failure);
                }
                catch (const std::exception& e)
                {
                    why = e.what();
                }
                catch (...)
                {
                }
                throw std::runtime_error(why +
                    (stayed.empty() ? std::string() : "; the new " + stayed + " of this export could not be removed "
                        "from " + folder_) +
                    (kept.empty() ? std::string() : "; the former files stay in " + folder_ + " under " + kept +
                        ": give them their names again"));
            }
            // All took their names, which the new files keep once their handles close; then the files set aside
            // go, a file whose deletion fails (a model that a program maps, for instance) under a name that the
            // next export deletes. Nothing allocates before the list of the files that kept a name set aside,
            // which an allocation that fails leaves empty.
            staged_.clear();
            for (size_t k = 0; k < count; ++k)
                if (formers[k]->aside)
                {
                    const bool renamed = rename_file(formers[k]->file.h, formers[k]->gone_place);
                    stuck[k] = !set_deleted(formers[k]->file.h, true) && !renamed ? 1 : 0;
                }
            std::string left;
            try
            {
                for (size_t k = 0; k < count; ++k)
                    if (stuck[k])
                        left += (left.empty() ? std::string() : std::string(", ")) + narrow(formers[k]->aside_name) +
                            " (" + narrow(formers[k]->name) + ")";
            }
            catch (...)
            {
                left.clear();
            }
            return left;
        }

    private:
        struct staged_file
        {
            owned_handle file;
            std::string name;
        };

        // A name the export draws at random; sweep() deletes those that end in .partial.
        static std::wstring drawn(const std::wstring& end)
        {
            return L".albireo-training-" + widen(random_hex(16)) + end;
        }

        // Whether entry is a name the export draws for what it stages or replaced: a file that may go.
        static bool ours(const std::wstring& entry)
        {
            const size_t head = std::wcslen(L".albireo-training-");
            if (entry.size() != head + 16 + std::wcslen(L".partial") ||
                    entry.compare(0, head, L".albireo-training-") != 0)
                return false;
            for (size_t i = head; i < head + 16; ++i)
                if (!((entry[i] >= L'0' && entry[i] <= L'9') || (entry[i] >= L'a' && entry[i] <= L'f')))
                    return false;
            return entry.compare(head + 16, std::wstring::npos, L".partial") == 0;
        }

        std::string folder_;
        owned_handle dir_;
        std::wstring dir_path_;   // as Windows resolved it, in the form \\?\..., without a separator at its end
        bool remote_ = false;
        bool fat_ = false;
        unsigned long volume_ = 0;
        std::vector<std::unique_ptr<staged_file>> staged_;
    };

    /*
        Writes the files of an export as the client of the pipe, or as the account that staged it (stager, D21), in a
        folder that holds no link: the service writes nothing where the client could not, and the files of an export
        take their names together, once all are written. The model of a session of adapters (merges) is merged by the
        service in its own data folder (staging), from the model of Albireo that the client may read itself, then
        copied as the client: no file the service writes as itself lies where the client could put a link. When that
        model cannot be written, the parameters and the report are exported alone, which the error says, unless the
        folder holds a model.gguf that would stay beside them; an export without that model refuses such a folder from
        the start. The journal names the former files that kept a name set aside, their deletion failing.
    */
    void write_export_as_client(HANDLE pipe, HANDLE stager, const std::string& folder, const std::string& parameters,
        const std::string& report, bool merges, const std::string& staging,
        const std::function<bool(const std::string&,
            const std::function<void(const std::string&, unsigned long long)>&)>& merged)
    {
        std::unique_ptr<client_folder> out;
        as_client(pipe, stager, [&] {
            out.reset(new client_folder(folder));
            out->sweep();
            if (!merges && out->holds("model.gguf"))
                throw std::runtime_error("the folder " + folder + " holds the model.gguf of another export, which "
                    "would stay beside the parameters of this session: choose another folder");
            out->stage("parameters.bin", [&parameters](HANDLE h) {
                write_all(h, parameters.data(), parameters.size());
            });
            out->stage("report.json", [&report](HANDLE h) { write_all(h, report.data(), report.size()); });
        });
        // The model of Albireo, read by the service, is one the client may read itself, and the folder of the
        // client has the room of its merged copy (a bound and a margin), twice when the data folder of the service
        // shares its volume, in files of the size it takes.
        const unsigned long staging_volume = volume_of(parent_path(staging));
        const auto client_check = [pipe, stager, &out, staging_volume](const std::string& path,
            unsigned long long bound) {
            as_client(pipe, stager, [&] {
                owned_handle h(CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE |
                    FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr));
                if (!h.valid())
                    throw std::runtime_error("the model of Albireo the session adapted cannot be read by the account "
                        "of the window");
                if (out->small_files() && bound >= (4ull << 30))
                    throw std::runtime_error("the folder " + out->name() + " lies on a volume whose files hold 4 GiB "
                        "at most, and the adapted model may take " + std::to_string(bound >> 20) + " MiB");
                const unsigned long long copy = bound + merge_margin;
                const unsigned long long needed = out->volume() != 0 && out->volume() == staging_volume ?
                    2 * copy : copy;
                const unsigned long long room = out->free_space();
                if (room < needed)
                    throw std::runtime_error("the adapted model needs " + std::to_string(needed >> 20) + " MiB in " +
                        out->name() + ", which leaves " + std::to_string(room >> 20) + " MiB");
            });
        };
        const auto clear = [&staging] {
            remove_file(staging);
            remove_file(staging + ".part");
        };
        clear();
        bool model_failed = false;
        std::string model_error, left;
        try
        {
            // A session of adapters gives its model whole too, the adapters merged into the weights they adapt; the
            // model, staged last, takes its name first, the file another program may hold open.
            if (merges)
            {
                try
                {
                    if (merged(staging, client_check))
                    {
                        owned_handle source(CreateFileW(widen(staging).c_str(), GENERIC_READ, FILE_SHARE_READ,
                            nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr));
                        LARGE_INTEGER size;
                        if (!source.valid() || !GetFileSizeEx(source.h, &size))
                            throw std::runtime_error("the adapted model written in " + staging +
                                " cannot be read again");
                        as_client(pipe, stager, [&] {
                            const unsigned long long room = out->free_space();
                            if (room < static_cast<unsigned long long>(size.QuadPart))
                                throw std::runtime_error("the adapted model takes " +
                                    std::to_string(size.QuadPart >> 20) + " MiB, and the folder " + out->name() +
                                    " leaves " + std::to_string(room >> 20) + " MiB");
                            out->stage("model.gguf", [&source](HANDLE target) {
                                std::vector<char> buffer(1 << 20);
                                for (;;)
                                {
                                    DWORD got = 0;
                                    if (!ReadFile(source.h, buffer.data(), static_cast<DWORD>(buffer.size()), &got,
                                            nullptr))
                                        throw std::runtime_error("the adapted model cannot be read again (error " +
                                            std::to_string(GetLastError()) + ")");
                                    if (got == 0)
                                        break;
                                    write_all(target, buffer.data(), got);
                                }
                            });
                        });
                    }
                }
                catch (const std::exception& e)
                {
                    // A thread that keeps the identity of its client goes no further.
                    if (identity_kept)
                        throw;
                    model_failed = true;
                    model_error = e.what();
                }
                clear();
                if (model_failed)
                {
                    bool other_model = false;
                    as_client(pipe, stager, [&] { other_model = out->holds("model.gguf"); });
                    if (other_model)
                        throw std::runtime_error("the adapted model cannot be written (" + model_error + "), and the "
                            "folder " + folder + " holds the model.gguf of another export, which would stay beside "
                            "these parameters: nothing is exported; choose another folder");
                }
            }
            as_client(pipe, stager, [&] { left = out->commit(); });
        }
        catch (...)
        {
            clear();
            throw;
        }
        clear();
        // The export is done: a journal that cannot take its line leaves it done.
        try
        {
            if (!left.empty())
                log_error("master: the former files of the export stay in " + folder + " under " + left);
        }
        catch (...)
        {
        }
        if (model_failed)
            throw std::runtime_error("parameters.bin and report.json are exported in " + folder + ", without the "
                "adapted model: " + model_error);
    }

    json training_service::role_request(const std::string& type, const json& request, const client_rights& rights,
        HANDLE pipe)
    {
        // A copy of the host: the thread of the roles may stop it meanwhile, and it ends with the last copy.
        const std::shared_ptr<training_host> h = host();
        if (!h)
            throw std::runtime_error("the component is off, or its workspace is not ready");
        json reply = json::object();
        // Five members at most: a version of a master holds its type, its session, its request, the purge of the
        // datasets and the change that staged it (D21), and a staged export four.
        strict_object o(request, "request", 5);
        o.choice("type", {type});
        // The session of the pool a request of the master names, the current session of the default schema without.
        const auto session_of = [&o]() { return o.has("session") ? o.hex("session", 16) : std::string(); };
        if (type == "master_create" || type == "master_version")
        {
            // A new schema of the pool, or the next version of the schema of the session named (D23, D24).
            const std::string session = type == "master_version" ? o.hex("session", 16) : std::string();
            master_request r = master_request::from_json(o.raw("master"));
            // A version may ask its students to purge the datasets they keep for the schema (D15).
            const bool reset_data = type == "master_version" && o.boolean("reset_data", false);
            /*
                The account the request acts for (D21): the one that staged its change, which the elevated program
                alone names, or the client of the pipe.
            */
            const std::string staged = o.has("staged") ? o.hex("staged", 16) : std::string();
            if (!staged.empty() && !rights.elevated)
                throw schema_error("request.staged: a change is named by the elevated program alone");
            relay_settings relay;
            {
                std::lock_guard<std::mutex> lock(m_);
                relay = settings_.relay;
            }
            r.grant = relay.grant;
            o.done();
            // A grant entered that cannot serve refuses the creation before anything is prepared (0.9.0): no session
            // waits refused for a purge.
            const std::string refused = grant_refusal(relay, h->installation_id("master"), now_unix());
            if (!refused.empty())
                throw std::runtime_error(refused);
            /*
                An export taken up is read by the service with the identity of the account that staged the change, or
                with its own: a request of the first tier (0.14.0), sent by a window without elevation, takes up none
                without that consent.
            */
            if (!r.start_from.empty() && staged.empty() && !rights.elevated)
                throw needs_administrator("a session that takes up an export needs the consent of an administrator");
            // A folder of this computer, whose documents or tokenizer go to the students, is said before it goes.
            if ((!r.data_folder.empty() || !r.tokenizer_folder.empty()) && staged.empty() && !rights.elevated)
                throw needs_administrator("a session that reads a folder of this computer needs the consent of an "
                    "administrator");
            const staged_account by = staged.empty() ? staged_account{rights.sid, nullptr} :
                staged_actor(staged, {"create", "new_version"});
            acting_account account;
            account.sid = by.sid;
            account.token = static_cast<HANDLE>(by.token.get());
            struct acting_now
            {
                explicit acting_now(const acting_account& a) { acting = &a; }
                ~acting_now() { acting = nullptr; }
            } now(account);
            reply = type == "master_create" ? h->create_session(r) : h->new_version(session, r, reset_data);
        }
        else if (type == "master_assign")
        {
            // A computer of the pool sent to the schema of the session named, moved there at once.
            const std::string identity = o.hex("identity", 32);
            const std::string session = o.hex("session", 16);
            o.done();
            h->assign(identity, session);
            reply["ok"] = true;
        }
        else if (type == "master_destroy")
        {
            const std::string session = o.hex("session", 16);
            o.done();
            h->destroy_schema(session);
            reply["ok"] = true;
        }
        else if (type == "master_teacher")
        {
            // The teacher of that rank of the list of its session for a member, -1 for the draw again (D25).
            const std::string key = o.hex("key", 16);
            const long long rank = o.integer("rank", -1, 7);
            o.done();
            h->assign_teacher(key, rank);
            reply["ok"] = true;
        }
        else if (type == "master_accept" || type == "master_decline" || type == "master_exclude")
        {
            const std::string key = o.hex("key", 16);
            o.done();
            if (type == "master_accept") h->accept(key);
            else if (type == "master_decline") h->decline(key);
            else h->exclude(key);
            reply["ok"] = true;
        }
        else if (type == "master_readmit")
        {
            // The computer of that identity, which an exclusion turned away, reaches the window again.
            const std::string identity = o.hex("identity", 32);
            o.done();
            h->readmit(identity);
            reply["ok"] = true;
        }
        else if (type == "master_pause" || type == "master_resume")
        {
            const std::string session = session_of();
            o.done();
            if (type == "master_pause") h->pause_master(session);
            else h->resume_master(session);
            reply["ok"] = true;
        }
        else if (type == "student_computer")
        {
            // The name of this computer for its master, and whether it takes part on its own.
            const std::string name = o.text("name", 64);
            const bool available = o.boolean("available");
            o.done();
            // A computer that takes part on its own again waits for the consent of an administrator (0.10.0).
            if (!h->set_computer(name, available, rights.elevated))
                throw needs_administrator("a computer that takes part on its own needs the consent of an "
                    "administrator");
            reply["ok"] = true;
        }
        else if (type == "master_dissolve")
        {
            const std::string session = session_of();
            o.done();
            h->dissolve(session);
            reply["ok"] = true;
        }
        else if (type == "master_become")
        {
            /*
                This computer becomes the master of its infrastructure: it draws the identity whose
                fingerprint its students pin, once and for good. The private half never leaves it.
            */
            o.done();
            reply["fingerprint"] = h->become_master();
            reply["master"] = true;
        }
        else if (type == "master_relinquish")
        {
            // This computer stops leading its infrastructure; its identity stays on it, for a lead taken again (0.9.0).
            o.done();
            h->relinquish_master();
            reply["ok"] = true;
        }
        else if (type == "master_pin")
        {
            // The identity this computer follows, and the acts published for it.
            const std::string fingerprint = o.hex("fingerprint", 32);
            std::vector<std::string> acts;
            if (o.has("acts"))
            {
                const json& list = o.raw("acts");
                if (!list.is_array() || list.size() > 64)
                    throw schema_error("acts: a list of 64 acts at most is expected");
                for (const json& a : list.elements())
                {
                    if (!a.is_string() || a.as_string().size() > 4096)
                        throw schema_error("acts: an act of 4096 bytes at most is expected");
                    acts.push_back(a.as_string());
                }
            }
            o.done();
            h->pin_master(fingerprint, acts);
            reply["ok"] = true;
        }
        else if (type == "master_export")
        {
            const std::string folder = o.text("folder", 1024);
            const std::string session = session_of();
            // The change of an account that staged this export (D21), which the service named when it was staged:
            // the files are written as that account.
            const std::string staged = o.has("staged") ? o.hex("staged", 16) : std::string();
            o.done();
            const std::shared_ptr<void> stager = staged.empty() ? std::shared_ptr<void>() :
                staged_actor(staged, {"export"}).token;
            if (!staged.empty() && !stager)
                throw std::runtime_error("the export cannot be written as the account that asked for it");
            // One export at a time: the model of a session of adapters takes its file in the data folder. None
            // starts once the uninstallation began, which removes that folder (0.12.0).
            if (uninstalling_)
                throw std::runtime_error("the component is being uninstalled");
            std::unique_lock<std::mutex> exporting(export_m_, std::try_to_lock);
            if (!exporting.owns_lock())
                throw std::runtime_error("an export is under way");
            {
                const std::string staging = join_path(folder_, "export");
                std::string why;
                if ((!dir_exists(staging) && !make_dirs(staging)) ||
                    !make_private_folder(staging, "the folder of the export", why))
                    throw std::runtime_error(why.empty() ? std::string("the folder of the export cannot be created") :
                        why);
            }
            const admin_operation operation(admin_operations_);
            std::string parameters, report;
            h->export_bytes(parameters, report, session);
            // A session of adapters, whose report names the model it adapted, gives that model merged too.
            const bool merges = json::parse_or_null(report)["base_model"].is_object();
            write_export_as_client(pipe, static_cast<HANDLE>(stager.get()), folder, parameters, report, merges,
                export_staging_file(),
                [h, session](const std::string& path,
                    const std::function<void(const std::string&, unsigned long long)>& check) {
                    return h->export_merged_model(path, check, session);
                });
            log_info("master: final model and report exported");
            reply["ok"] = true;
        }
        else if (type == "master_purge")
        {
            const bool force = o.boolean("force", false);
            const std::string session = session_of();
            o.done();
            h->purge_master(force, session);
            reply["ok"] = true;
        }
        else if (type == "master_key")
        {
            // The fingerprint of the identity of the infrastructure, which its students pin.
            o.done();
            reply["fingerprint"] = h->master_fingerprint();
        }
        else if (type == "master_student_setup")
        {
            /*
                The file of the installation of the students (0.14.0), signed by the identity of the infrastructure,
                with the relay of this computer and the configuration of the students: the window writes it in the
                folder its account chooses.
            */
            o.done();
            std::string relay;
            {
                std::lock_guard<std::mutex> lock(m_);
                relay = settings_.relay.url;
            }
            reply["file"] = h->student_setup_file(relay);
            // Named by the infrastructure, so that a folder shared by several of them keeps the file of each.
            reply["name"] = "albireo-training-student-" + h->master_fingerprint().substr(0, 16) + ".json";
        }
        else if (type == "student_join")
        {
            const student_request r = student_request::from_json(o.raw("student"));
            o.done();
            reply = h->join_session(r);
            ++corpus_asks_;
        }
        else if (type == "student_datasets_purge")
        {
            // The datasets this computer keeps between sessions, which no subscription holds (D15).
            o.done();
            reply["waiting"] = static_cast<long long>(h->purge_datasets());
        }
        else if (type == "student_leave")
        {
            const bool force = o.boolean("force", false);
            o.done();
            h->leave(force);
            reply["ok"] = true;
        }
        return reply;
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
        if (defaults_raised_)
            log_info("settings: the thresholds that held the defaults of a former version take those of this one");
        {
            // What the defaults of the activity took from this computer, and the engines its processor runs.
            char line[256];
            std::snprintf(line, sizeof(line), "computer: %d logical processors, %.1f GiB of memory, %s, card of "
                "%.1f GiB of its own, volume of %.0f GiB; processor %s", profile_.logical_processors,
                profile_.memory_gib, profile_.battery ? "battery" : "no battery", profile_.card_memory_gib,
                profile_.volume_gib, processor_runs("cpu-avx2") ? "that runs the engine cpu-avx2" :
                "without the instructions of the engine cpu-avx2");
            log_info(line);
        }
        // The temporary files of the writings that a stop or a power loss cut, beside the settings, the state and the
        // updates (windows/leftovers.h), unless an installer runs, whose copies are its own.
        size_t swept = 0;
        if (!win::setup_running())
            for (const std::string& f : {folder_, join_path(folder_, "state"), join_path(folder_, "updates")})
                swept += win::sweep_temporaries(f);
        if (swept)
            log_info("start: " + std::to_string(swept) + " temporary files that a stop left were removed");
        // A merged model an export left when the service ended meanwhile, and the one of a version before 0.12.0,
        // which the data folder held.
        for (const std::string& left : {export_staging_file(), join_path(folder_, "export-model.gguf")})
        {
            remove_file(left);
            remove_file(left + ".part");
        }
        // The version of the Albireo of this computer, which an update may need, from its entry of the installed
        // programs.
        updater_.reset(new training_updater(ALBIREO_TRAINING_DISTRIBUTION_URL, join_path(folder_, "updates"),
            join_path(folder_, "updates-newest.json"), [] {
            wchar_t v[64] = {};
            DWORD bytes = sizeof(v);
            return RegGetValueW(HKEY_LOCAL_MACHINE, L"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Albireo",
                L"DisplayVersion", RRF_RT_REG_SZ, nullptr, v, &bytes) == ERROR_SUCCESS ? narrow(v) : std::string();
        }));
        /*
            An update staged before this start installs now, before the roles start: its installer stops this
            service, copies the programs and starts the new service, which the service waits for while the installer
            runs, half an hour at most. An installer that ends without that stop leaves the start to go on, its
            installation told as not completed, which the administrator takes up from the menu of the icon. A start
            that an installer made (--after-setup), or one while an installer of the component runs, installs
            nothing: the two would write the same folder.
        */
        if (!after_setup_ && installer_runs())
        {
            /*
                A start while an installer of the component runs, which an interactive user may make, waits for its
                end before the workspace opens, half an hour at most: the installer brings the journal of the state
                to its version meanwhile (--migrate-state), then stops this service and starts its own.
            */
            log_info("update: an installer of the component runs; the service and the update staged wait for its "
                "end");
            const double until = now() + 1800;
            while (!stop && now() < until && installer_runs())
                WaitForSingleObject(stop_event, 1000);
            if (stop)
                return;
        }
        else if (!after_setup_)
        {
            std::string version, why;
            if (updater_->apply_staged(version, why))
            {
                log_info("update: the installer of version " + version + " starts with the service");
                const double until = now() + 1800;
                while (!stop && now() < until && updater_->status()["state"].as_string() == "installing")
                    WaitForSingleObject(stop_event, 1000);
                if (stop)
                {
                    updater_->cancel();
                    return;
                }
                const bool still = updater_->status()["state"].as_string() == "installing";
                log_error("update: the installer of version " + version + (still ?
                    " still runs after half an hour; the service starts its roles" :
                    " ended without stopping the service"));
            }
            else if (!why.empty())
            {
                log_error("update: " + why);
            }
        }
        update_schedule updates(now());
        staged_install_moment install_moment;
        std::string last_update_error;
        std::string last_install_error;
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
        // Whether each server ended, which a server left to the end of the process may still write.
        const std::shared_ptr<std::atomic<bool>> agents_ended = std::make_shared<std::atomic<bool>>(false);
        const std::shared_ptr<std::atomic<bool>> ui_ended = std::make_shared<std::atomic<bool>>(false);
        std::thread agents([this, &stop, agents_ended] {
            agent_server(stop);
            *agents_ended = true;
        });
        std::thread ui([this, &stop, ui_ended] {
            ui_server(stop);
            *ui_ended = true;
        });
        std::thread albireo([this, &stop] { albireo_prober(stop); });

        /*
            An update in place that a stop of Windows or a power loss cut before its end (update-plan.json, which the
            installer writes, windows/setup.cpp): the programs may be of two versions, or the previous version may
            come back with the journal its migration kept, so that nothing runs until an installer, or a restart of
            the service from the menu of the icon, settles it, which the window tells.
        */
        const std::string interrupted = interrupted_update();
        const std::string workspace = workspace_folder();
        const bool workspace_ok = interrupted.empty() &&
            prepare_workspace(workspace, parent_path(workspace) == folder_, error);
        if (!interrupted.empty())
        {
            log_error("update: the update to version " + interrupted + " was cut before its end; nothing runs until "
                "its installer runs again or the service restarts from the menu of the icon");
            confined = false;
            std::lock_guard<std::mutex> lock(m_);
            update_interrupted_ = interrupted;
            workspace_problem_ = "the update to version " + interrupted + " was cut before its end";
        }
        else if (!workspace_ok)
        {
            log_error("workspace: " + error + "; nothing is computed");
            confined = false;
            std::lock_guard<std::mutex> lock(m_);
            workspace_problem_ = error;
        }
        resource_settings resources;
        bool enabled = false;
        {
            std::lock_guard<std::mutex> lock(m_);
            resources = settings_.resources;
            enabled = settings_.enabled;
        }
        if (workspace_ok)
        {
            try
            {
                open_workspace(workspace);
                // The deletions of corpora of Pseudalis left pending by an earlier run go first, and what a reading
                // of the data of a master cut short left behind.
                replay_corpus_deletions(*journal_, *pseudalis_);
                ws_->purge(master_data_area);
                journal_->erase_documents(master_data_area);
                forget_corpus(*journal_, *pseudalis_, master_data_area);
                // The decisions an earlier delivery left under the former name, whose files the workspace refused.
                journal_->erase_documents("master-data");
                forget_corpus(*journal_, *pseudalis_, "master-data");
                dialogue_store store(*ws_, *journal_, store_seal, store_open);
                distillation_count(store);
            }
            catch (const std::exception& e)
            {
                log_error(std::string("workspace: ") + e.what() + "; the roles stay off");
                std::lock_guard<std::mutex> lock(m_);
                workspace_problem_ = e.what();
            }
        }
        std::thread roles([this, &stop] { roles_loop(stop); });
        win::host_sensors sensors(widen(workspace));
        log_info("sensors: " + sensors.description());
        ULARGE_INTEGER free_bytes = {}, total = {}, free_total = {};
        GetDiskFreeSpaceExW(widen(workspace).c_str(), &free_bytes, &total, &free_total);
        const disk_budget budget = automatic_disk_budget(total.QuadPart, free_bytes.QuadPart);
        resource_settings applied = resources;
        applied.enabled = enabled && confined;
        bool switched_on = enabled;
        protection_engine engine(applied, budget.reserve);
        http_relay::set_transfer_rates(applied.upload_bytes_per_second, applied.download_bytes_per_second);
        std::string last_reasons = "-";
        // The processor time Albireo takes while the student holds its teacher, charged to the student.
        albireo_process_time albireo_time;
        unsigned long long albireo_last = 0, albireo_charged = 0;
        // Until when the use of the cards by Albireo is the work of the component: while the student or the master
        // generates with it, while the service gives its general model back or takes a teacher away, and a minute
        // after, so that the loads these leave count as theirs.
        double albireo_ours_until = -1;
        // The passes that failed in a row, and the reason of the last one, logged once (0.10.0).
        int pass_failures = 0;
        std::string pass_failure;
        while (!stop)
        {
            try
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
                        switched_on = settings_.enabled;
                        engine.set_settings(applied);
                        // The rates of the transfers with the relay (0.2.0).
                        http_relay::set_transfer_rates(applied.upload_bytes_per_second,
                            applied.download_bytes_per_second);
                        settings_changed_ = false;
                    }
                }
                host_readings r;
                r.time = now();
                SYSTEMTIME local;
                GetLocalTime(&local);
                r.weekday = (local.wDayOfWeek + 6) % 7;
                r.minute = local.wHour * 60 + local.wMinute;
                const unsigned long long albireo_now = albireo_time.read(r.time);
                if (student_teacher_ && albireo_last > 0 && albireo_now >= albireo_last)
                    albireo_charged += albireo_now - albireo_last;
                albireo_last = albireo_now;
                // The processes whose use of the cards is the work of the component: the worker, this service, and
                // Albireo while it works for the component; the system and its idle process, whose paging of the memory
                // of a card follows the worker, are no other program either.
                std::vector<unsigned long> own = job_->process_ids();
                own.push_back(GetCurrentProcessId());
                own.push_back(0);
                own.push_back(4);
                if (student_teacher_ || distillation_running_ || removing_teachers_ || albireo_restoring_)
                    albireo_ours_until = r.time + 60;
                if (r.time < albireo_ours_until && albireo_time.process_id())
                    own.push_back(albireo_time.process_id());
                sensors.watch_cards(applied.enabled, own);
                sensors.read(r, r.time, job_->cpu_time() + albireo_charged);
                readings_of_sessions(r);
                probe_albireo(r);
                const protection_decision d = engine.update(r);
                /*
                    While passes fail, the worker stays held from one pass to the next (0.10.0), whichever step of the
                    pass fails: paused under the cap of a pause, ended once three passes in a row failed. The first
                    pass that runs to its end lets it compute again at the next one.
                */
                if (pass_failures > 0)
                {
                    protection_decision hold;
                    hold.keep_worker = pass_failures < 3;
                    manage_worker(hold);
                    computing_ = false;
                }
                else
                {
                    manage_worker(d);
                    computing_ = d.compute;
                }
                /*
                    The collection of the documents runs in the background (0.11.0): the component turned off, the
                    heat, the reserve of the disk and the battery saver alone pause it (collection_holds()), a pass
                    under way ending at once, what it decided staying for the next one, which starts once they
                    clear. Its collector takes the cap of the processors of the worker while the computer computes,
                    and the cap of the collection otherwise.
                */
                const std::vector<std::string> holds = collection_holds(d);
                {
                    std::lock_guard<std::mutex> lock(m_);
                    collection_holds_ = holds;
                }
                if (corpus_running_ && !corpus_stop_ && !holds.empty())
                {
                    corpus_stop_ = true;
                    end_collector();
                    log_info("inventory: paused by the protection of the computer; it is taken up once the pause "
                        "ends");
                }
                collection_cap_ = d.compute ? std::max(1, d.cpu_cap_percent) : applied.collection_cpu_percent;
                {
                    std::lock_guard<std::mutex> lock(collector_m_);
                    std::string cap_error;
                    if (collector_job_)
                        collector_job_->set_cpu_cap(collection_cap_.load(), cap_error);
                }
                std::string reasons;
                for (const auto& w : d.reasons) reasons += (reasons.empty() ? "" : ",") + w;
                if (reasons != last_reasons)
                {
                    log_info(d.compute ? "compute" : "pause: " + (reasons.empty() ? std::string("waiting") : reasons));
                    last_reasons = reasons;
                }
                // The checks of the updates (update_schedule): due, asked by a user, sooner after a failure, held while
                // the connection is metered, whose installer then waits for another connection.
                bool download = true;
                if (updates.due(r.time, r.network_metered, update_check_asked_.exchange(false), download))
                    updater_->check_async(download);
                json s = json::object();
                s["version"] = ALBIREO_TRAINING_VERSION;
                const json update = updater_->status();
                updates.ended(r.time, update["checked_at"].as_int(0), update["code"].as_string());
                // What went wrong with the updates, logged once each time it changes; a download that waits for a
                // connection that is not metered is no error.
                const std::string update_error = update["error"].as_string();
                if (update_error != last_update_error)
                {
                    if (update["code"].as_string() == "metered")
                        log_info("update: " + update_error);
                    else if (!update_error.empty())
                        log_error("update: " + update_error);
                    last_update_error = update_error;
                }
                // The version staged installs while the service runs at the first resume of the computer, or after a
                // day, once the service could stop: no process of the worker, which manage_worker() may just have
                // started, and no work of the roles or of an administrator. Windows keeps a service running for weeks.
                const bool quiet = job_->idle() && !student_teacher_ && !distillation_running_ && !removing_teachers_ &&
                    !albireo_restoring_ && !corpus_running_ && master_data_calls_ == 0 && admin_operations_ == 0;
                const std::string automatic = update.contains("staged") && update["automatic"].as_bool(false) ?
                    update["staged"].as_string() : std::string();
                if (install_moment.due(r.time, automatic, resumed_.exchange(false), quiet,
                        update["judged_at"].as_int(0)))
                {
                    std::string version, why;
                    if (installer_runs())
                    {
                        log_info("update: an installer of the component runs; version " + automatic + " waits");
                    }
                    else if (updater_->apply_staged(version, why))
                    {
                        log_info("update: the installer of version " + version + " starts while the service runs");
                    }
                    else
                    {
                        // Refused until a check judges the version again: the resumes meanwhile try nothing.
                        install_moment.refused();
                        if (!why.empty())
                            log_error("update: " + why);
                    }
                }
                const std::string install_error = update["install_error"].as_string();
                if (install_error != last_install_error)
                {
                    if (!install_error.empty())
                        log_error("update: " + install_error);
                    last_install_error = install_error;
                }
                s["update"] = update;
                s["enabled"] = applied.enabled;
                // The switch of the component as its administrator set it, which a confinement that does not hold
                // leaves without effect.
                s["switched_on"] = switched_on;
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
                readings["other_gpu"] = r.other_gpu_share;
                readings["other_gpu_recent"] = r.other_gpu_recent;
                readings["gpu_celsius"] = r.gpu_celsius;
                readings["cpu_celsius"] = r.cpu_celsius;
                // The loads of the processors over the last 5 s, which the page Resources shows (0.9.0).
                readings["cpu_load"] = r.cpu_load;
                readings["nvidia_load"] = r.nvidia_load;
                readings["intel_gpu_load"] = r.intel_gpu_load;
                readings["npu_load"] = r.npu_load;
                readings["battery"] = r.battery_percent;
                readings["on_battery"] = r.on_battery;
                readings["disk_free"] = r.disk_free_bytes;
                s["readings"] = readings;
                disk_free_ = r.disk_free_bytes;
                disk_reserve_ = static_cast<double>(budget.reserve);
                s["workspace"] = workspace;
                // The budget the workspace opened with, which counts the bytes it held then (0.10.0).
                const long long opened_with = workspace_budget_.load();
                s["budget"] = opened_with > 0 ? static_cast<unsigned long long>(opened_with) :
                    static_cast<unsigned long long>(budget.budget);
                s["reserve"] = static_cast<unsigned long long>(budget.reserve);
                s["resources"] = applied.to_json();
                // The collection of the documents in the background (0.11.0), which moves by itself.
                s["collection"] = collection_status();
                // The subscription of this computer writes the dialogues of its master with Albireo: no generation of
                // the master starts meanwhile (0.9.0, the buttons of the window).
                s["student_teacher"] = student_teacher_.load();
                {
                    std::lock_guard<std::mutex> lock(distillation_m_);
                    s["distillation"] = distillation_;
                }
                {
                    std::lock_guard<std::mutex> lock(m_);
                    if (storage_status_.is_object())
                        s["storage"] = storage_status_;
                    s["relay"] = relay_status_;
                    s["policy"] = settings_.policy.to_json();
                    // Whether this computer applies the configuration its master gives the students (0.14.0).
                    s["managed_follow"] = settings_.managed_follow;
                    json retry;
                    s["accelerator"] = engines_status(retry);
                    s["engine_retry"] = retry;
                    s["computer"] = profile_.to_json();
                    s["resource_defaults"] = defaults_.to_json();
                    // The policy of a new installation, which "Restore the default values" of the window takes (0.9.0).
                    s["policy_defaults"] = local_policy().to_json();
                    // Why the roles stay off from the start: an update cut short, or a workspace that did not open
                    // (0.9.0).
                    if (!update_interrupted_.empty())
                        s["update_interrupted"] = update_interrupted_;
                    if (!workspace_problem_.empty())
                        s["workspace_problem"] = workspace_problem_;
                    if (!roles_problem_.empty())
                        s["roles_problem"] = roles_problem_;
                    /*
                        The status by revision (0.10.0): the live members apart; the settled part, the roles and the
                        models of Albireo move the revision when they changed, which a reading compares with its own.
                    */
                    status_.keep(s, roles_serial_, models_serial_);
                }
                if (pass_failures > 0)
                {
                    log_info("service: the passes of the protection succeed again");
                    pass_failures = 0;
                    pass_failure.clear();
                }
            }
            catch (const std::exception& e)
            {
                /*
                    A pass that fails (a memory that runs out while the state is built) holds the computation back
                    until a pass runs to its end again (0.10.0): no decision of the protection holds without its
                    readings. The worker pauses under the cap of a pause, here and at each pass until then, and ends
                    once three passes in a row failed, which gives its memory back. Each reason is logged once; the loop
                    never ends on an exception, which would end the process before the service is reported stopped.
                */
                ++pass_failures;
                computing_ = false;
                // The log and the hold allocate too: a memory that runs out again here only waits for the next pass.
                try
                {
                    if (e.what() != pass_failure)
                        log_error(std::string("service: a pass of the protection failed (") + e.what() + "); the "
                            "computation waits until a pass succeeds");
                    pass_failure = e.what();
                }
                catch (...)
                {
                }
                try
                {
                    protection_decision hold;
                    hold.keep_worker = pass_failures < 3;
                    manage_worker(hold);
                }
                catch (...)
                {
                }
            }
            WaitForSingleObject(stop_event, 500);
        }
        // The roles stop first: the requests to the relay in progress end at once, those of their student fail, and
        // the worker ends.
        service_stops_ = true;
        // A program that waits for the next change of its period of administration hears it at once (0.10.0).
        {
            std::lock_guard<std::mutex> lock(staged_m_);
            staged_cv_.notify_all();
        }
        http_cancel_all("the service stops");
        updater_->cancel();
        client_->abandon("the service stops");
        // A generation ends at its next question; one that Albireo holds longer is left to the end of the process,
        // and the prober of the next start gives Albireo its general model back.
        if (!distillation_end(60))
        {
            std::lock_guard<std::mutex> lock(distillation_m_);
            if (distillation_thread_.joinable())
                distillation_thread_.detach();
        }
        roles.join();
        stop_worker(true);
        /*
            The servers of the pipes wait for a connection: one made here wakes each, which then sees the stop and
            ends (0.10.0), a few seconds at most; a server that does not end in that time is left to the end of the
            process.
        */
        const auto wake = [](const wchar_t* name, DWORD access) {
            const HANDLE h = CreateFileW(name, access, 0, nullptr, OPEN_EXISTING, 0, nullptr);
            if (h != INVALID_HANDLE_VALUE)
                CloseHandle(h);
        };
        for (int k = 0; k < 30 && (!*agents_ended || !*ui_ended); ++k)
        {
            if (!*agents_ended)
                wake(L"\\\\.\\pipe\\albireo-training-agent", GENERIC_WRITE);
            if (!*ui_ended)
                wake(L"\\\\.\\pipe\\albireo-training", GENERIC_READ | GENERIC_WRITE);
            Sleep(100);
        }
        if (*agents_ended)
            agents.join();
        else
            agents.detach();
        if (*ui_ended)
            ui.join();
        else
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

    bool training_service::connection_slot(HANDLE pipe, bool agent, unsigned long& session)
    {
        // A flood of connections is refused instead of exhausting the threads, an account at a time.
        ULONG id = 0;
        session = GetNamedPipeClientSessionId(pipe, &id) ? id : 0xFFFFFFFFul;
        std::lock_guard<std::mutex> lock(slots_m_);
        int& all = agent ? agent_connections_ : window_connections_;
        int& mine = (agent ? agent_sessions_ : window_sessions_)[session];
        if (all >= (agent ? 16 : 32) || mine >= (agent ? 2 : 8))
        {
            if (mine == 0)
                (agent ? agent_sessions_ : window_sessions_).erase(session);
            return false;
        }
        ++all;
        ++mine;
        return true;
    }

    void training_service::release_slot(bool agent, unsigned long session)
    {
        std::lock_guard<std::mutex> lock(slots_m_);
        --(agent ? agent_connections_ : window_connections_);
        std::map<unsigned long, int>& sessions = agent ? agent_sessions_ : window_sessions_;
        if (--sessions[session] <= 0)
            sessions.erase(session);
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
            unsigned long session = 0;
            const bool connected = ConnectNamedPipe(pipe, nullptr) || GetLastError() == ERROR_PIPE_CONNECTED;
            // The connection that wakes the server at a stop of the service ends it (0.10.0).
            if (stop)
            {
                CloseHandle(pipe);
                break;
            }
            if (connected && connection_slot(pipe, true, session))
            {
                try
                {
                    std::thread([this, pipe, session] {
                        agent_connection(pipe);
                        release_slot(true, session);
                    }).detach();
                }
                catch (const std::exception&)
                {
                    release_slot(true, session);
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

    /*
        The requests an administrator of the computer makes from its window without elevation (0.10.0): none of them
        gives more of the documents of this computer than its policy does, reaches the relay under the identity of its
        master or moves the trust of the computer; a policy that gives more and an availability turned on are refused
        where they are saved.
    */
    bool keeps_on_computer(const std::string& type)
    {
        /*
            The actions of the master on its pool join them (0.14.0): the computer that leads its infrastructure runs
            in an environment its administrator holds, and these move neither the trust of this computer nor its
            documents but those the master chose to give, read by the collector of the account that chose them. A
            session or a version that takes up an export, which the service reads, still asks for the consent of an
            administrator (role_request()); so do the identity, the relay, a policy that gives more and a new import
            folder. The configuration of the students, its file of installation and the switch that stops following it
            join them as well, the switch turned on again asking for that consent (managed_follow).
        */
        static const std::set<std::string> kept = {"enable", "selftest", "resources", "policy", "inventory",
            "collection", "student_leave", "student_datasets_purge", "student_computer", "distillation_start",
            "distillation_stop", "distillation_clear", "master_pause", "master_resume", "master_key", "update_download",
            "journal_purge", "master_create", "master_version", "master_accept", "master_decline", "master_exclude",
            "master_readmit", "master_dissolve", "master_export", "master_purge", "master_assign", "master_destroy",
            "master_teacher", "managed_save", "managed_follow", "master_student_setup"};
        return kept.count(type) > 0;
    }

    /*
        The known folders of the account of a client of the pipe (0.14.0): its profile, its documents and its desktop,
        as its shell names them, read under its identity; empty members for what cannot be read.
    */
    known_folders client_known_folders(HANDLE pipe)
    {
        known_folders k;
        try
        {
            as_client(pipe, nullptr, [&] {
                // SHGetKnownFolderPath() may duplicate the token of the account it names a folder for.
                HANDLE token = nullptr;
                if (!OpenThreadToken(GetCurrentThread(), TOKEN_QUERY | TOKEN_IMPERSONATE | TOKEN_DUPLICATE, TRUE,
                        &token))
                    throw std::runtime_error("the token of the client of the window cannot be read");
                k = known_folders_of(token);
                CloseHandle(token);
            });
        }
        catch (const std::exception&)
        {
            // A thread that could not take its own identity back acts as the client still: its request ends here.
            if (identity_kept)
                throw;
            return known_folders();
        }
        return k;
    }

    /*
        Whether the client is an elevated administrator, whether it is an administrator of the computer at all, its
        program running at the medium level of integrity at least (0.10.0), and the SID of its account (D20).
    */
    void client_rights_of(HANDLE pipe, bool& elevated, bool& administrator, std::string& sid)
    {
        elevated = false;
        administrator = false;
        sid.clear();
        if (!ImpersonateNamedPipeClient(pipe)) return;
        HANDLE token = nullptr;
        PSID admins = nullptr;
        try
        {
            SID_IDENTIFIER_AUTHORITY nt = SECURITY_NT_AUTHORITY;
            if (OpenThreadToken(GetCurrentThread(), TOKEN_QUERY, TRUE, &token) &&
                    AllocateAndInitializeSid(&nt, 2, SECURITY_BUILTIN_DOMAIN_RID, DOMAIN_ALIAS_RID_ADMINS, 0, 0, 0, 0,
                        0, 0, &admins))
            {
                BOOL member = FALSE;
                if (CheckTokenMembership(token, admins, &member) && member)
                    elevated = true;
                administrator = elevated || (token_names_group(token, admins) && token_medium_or_above(token));
                // The account of the client, which its folders and the changes it stages are kept under.
                sid = token_sid(token);
            }
        }
        catch (...)
        {
            // A buffer the system refused: no right is told.
            elevated = false;
            administrator = false;
            sid.clear();
        }
        if (admins)
            FreeSid(admins);
        if (token)
            CloseHandle(token);
        if (!RevertToSelf())
        {
            // The thread keeps the identity of the client: no right is told, and its connection ends.
            identity_kept = true;
            elevated = false;
            administrator = false;
            sid.clear();
        }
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
            unsigned long session = 0;
            const bool connected = ConnectNamedPipe(pipe, nullptr) || GetLastError() == ERROR_PIPE_CONNECTED;
            // The connection that wakes the server at a stop of the service ends it (0.10.0).
            if (stop)
            {
                CloseHandle(pipe);
                break;
            }
            if (connected && connection_slot(pipe, false, session))
            {
                // The moment of the connection, before which the process of the client was created.
                FILETIME at = {};
                GetSystemTimeAsFileTime(&at);
                const unsigned long long connected = (static_cast<unsigned long long>(at.dwHighDateTime) << 32) |
                    at.dwLowDateTime;
                try
                {
                    std::thread([this, pipe, session, connected] {
                        ui_connection(pipe, session, connected);
                        release_slot(false, session);
                    }).detach();
                }
                catch (const std::exception&)
                {
                    release_slot(false, session);
                    CloseHandle(pipe);
                }
            }
            else
            {
                CloseHandle(pipe);
            }
        }
    }

    void training_service::ui_connection(HANDLE pipe, unsigned long session, unsigned long long connected)
    {
        // A request holds 64 KiB at most, which its reading checks; a status may hold more.
        channel ch = handle_channel(pipe, pipe, 1 << 20);
        std::string frame;
        while (ch.receive(frame))
        {
            json reply;
            try
            {
                // The identity of the client is the one of the message just read.
                client_rights rights;
                client_rights_of(pipe, rights.elevated, rights.administrator, rights.sid);
                rights.session = session;
                rights.connected = connected;
                if (identity_kept)
                    throw std::runtime_error("the service could not take its own identity back: the connection ends");
                const json request = parse_canonical(frame, 1 << 16, 6, 512);
                // A service that stops answers its state alone (0.10.0): no change begins against its end.
                if (service_stops_ && request["type"].as_string() != "status")
                    throw std::runtime_error("the component stops");
                reply = answer(request, rights, pipe);
            }
            catch (const waiting_for_relay& e)
            {
                // The window offers to do it on this computer alone.
                reply = json::object();
                reply["error"] = e.what();
                reply["force_possible"] = true;
            }
            catch (const needs_administrator& e)
            {
                // The window stages the change for the elevated program of the component (D20).
                reply = json::object();
                reply["error"] = e.what();
                reply["administrator"] = true;
            }
            catch (const std::exception& e)
            {
                reply = json::object();
                reply["error"] = e.what();
            }
            if (!ch.send(reply.dump())) break;
            // A thread that kept the identity of its client serves nothing more: its connection ends with it.
            if (identity_kept)
            {
                log_error("pipe of the window: the service could not take its own identity back; the connection ends");
                break;
            }
            /*
                One request a connection (D21): every client sends one, and a program of the session that copied the
                handle of a connection of the window writes nothing after the request of the window.
            */
            break;
        }
        // The client reads its reply before the pipe disconnects, which drops what it has not read yet.
        FlushFileBuffers(pipe);
        DisconnectNamedPipe(pipe);
        CloseHandle(pipe);
    }

    /*
        Whether a plan that the administrators alone could write names an update that may still put the former journal
        back: from the migration of the journal on ("migrate", "start", "restore"), never before it nor once its new
        service answered ("done").
    */
    bool training_service::update_may_go_back()
    {
        std::string text;
        if (!folder_admin_only(folder_) || !read_file(join_path(folder_, "update-plan.json"), text, 16 << 20))
            return false;
        const json plan = json::parse_or_null(text);
        const std::string step = plan["step"].as_string();
        // A copy named, or a journal before the migration under the version the new programs write.
        const bool migrated = plan["journal_before"].is_number() && (!plan["journal_target"].is_number() ||
            plan["journal_before"].as_int(0) < plan["journal_target"].as_int(0));
        return (step == "migrate" || step == "start" || step == "restore") &&
            (plan.contains("journal_backup") || migrated);
    }

    /*
        The plan an installer writes before it replaces the programs of an update in place (update-plan.json in the
        data folder, which SYSTEM and the administrators alone write, windows/setup.cpp): its step says that the
        programs are being replaced ("copy") or put back ("restore"), the programs then possibly of two versions, or
        that they are all in place and their service did not answer yet ("migrate", "start"), the way back then
        possibly putting the former journal back. A stop of Windows or a power loss cut it there unless an installer
        runs now. Its version, empty when no update was cut there.
    */
    std::string training_service::interrupted_update()
    {
        std::string text;
        if (!folder_admin_only(folder_) || !read_file(join_path(folder_, "update-plan.json"), text, 16 << 20))
            return std::string();
        const json plan = json::parse_or_null(text);
        const std::string step = plan["step"].as_string(), version = plan["version"].as_string();
        /*
            Once the programs are all in place, the service that an installer starts answers it; started otherwise, a
            service would write a journal that the way back of a failed start would replace with the former one.
        */
        const bool held = step == "copy" || step == "restore" || ((step == "migrate" || step == "start") &&
            !installer_runs());
        if (!held)
            return std::string();
        return version.empty() || version.size() > 32 || version.find_first_not_of("0123456789.") != std::string::npos ?
            std::string("?") : version;
    }

    bool training_service::installer_runs()
    {
        if (win::setup_running())
            return true;
        const std::string path = join_path(folder_, "setup-progress.json");
        std::string text;
        if (!read_file(path, text, 4096))
            return false;
        const json p = json::parse_or_null(text);
        const long long pid = p["pid"].as_int(0), created = p["created"].as_int(0);
        bool runs = false;
        if (pid > 0 && pid <= 0xFFFFFFFFll && created > 0)
        {
            const HANDLE h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE,
                static_cast<DWORD>(pid));
            if (h)
            {
                FILETIME c, e, k, u;
                runs = WaitForSingleObject(h, 0) == WAIT_TIMEOUT && GetProcessTimes(h, &c, &e, &k, &u) &&
                    (static_cast<unsigned long long>(c.dwHighDateTime) << 32 | c.dwLowDateTime) ==
                        static_cast<unsigned long long>(created);
                CloseHandle(h);
            }
        }
        if (!runs)
            remove_file(path);
        return runs;
    }

    bool training_service::managed_gives_folders(document_folders* folders)
    {
        // The caller holds m_.
        if (!settings_.managed_follow || !settings_.managed.is_object())
            return false;
        // Read once for each revision of each master: a revision names one configuration.
        const json& kept = settings_.managed;
        const std::string revision = kept["identity"].as_string() + ":" + std::to_string(kept["revision"].as_int());
        if (revision != managed_parsed_for_)
        {
            managed_parsed_for_ = revision;
            managed_parsed_folders_ = false;
            managed_parsed_ = document_folders();
            try
            {
                const managed_configuration c = managed_configuration::from_json(kept["configuration"]);
                managed_parsed_folders_ = c.folders_given;
                managed_parsed_ = c.folders;
            }
            catch (const std::exception&)
            {
                managed_parsed_folders_ = false;
            }
        }
        if (!managed_parsed_folders_)
            return false;
        if (folders)
            *folders = managed_parsed_;
        return true;
    }

    bool training_service::managed_folders(const std::string& sid, document_folders& folders)
    {
        // The caller holds m_. An account that saved its own folders reads them instead (save_folders()).
        for (const json& own : settings_.managed_own.elements())
            if (own.as_string() == sid)
                return false;
        return managed_gives_folders(&folders);
    }

    known_folders training_service::account_known(const std::string& sid, HANDLE pipe)
    {
        {
            std::lock_guard<std::mutex> lock(m_);
            const auto found = known_of_.find(sid);
            if (found != known_of_.end() && now() - found->second.second < 600)
                return found->second.first;
            document_folders given;
            if (sid.empty() || !managed_folders(sid, given))
                return known_folders();
        }
        // Read as the client of the window, outside the lock of the service; a reading that failed is not kept.
        const known_folders k = client_known_folders(pipe);
        if (k.profile.empty())
            return k;
        std::lock_guard<std::mutex> lock(m_);
        if (known_of_.size() >= max_accounts)
            known_of_.clear();
        known_of_[sid] = std::make_pair(k, now());
        return k;
    }

    std::string training_service::folders_of(const std::string& sid, document_folders& folders)
    {
        folders = document_folders();
        if (sid.empty())
            return "unknown";
        // The folders the master gives its students, until the account saves its own again (0.14.0).
        if (managed_folders(sid, folders))
            return "managed";
        const bool own = settings_.accounts.contains(sid);
        if (!own && !settings_.former.is_object())
            return "profile";
        try
        {
            folders = own ? document_folders::from_json(settings_.accounts[sid], "accounts") :
                document_folders::from_json(settings_.former, "former_folders");
            return own ? "own" : "former";
        }
        catch (const std::exception&)
        {
            // Folders out of their form read nothing: the profile would read more than the account chose.
            folders = document_folders();
            return "invalid";
        }
    }

    void training_service::follow_managed(training_host& h)
    {
        const json received = h.managed_received();
        // The master whose configuration applies here: the one this computer follows, none while it leads its own.
        const std::string followed = h.followed_master();
        bool follow = true, loaded = true, cleared = false;
        long long applied = 0;
        std::string applied_from;
        {
            std::lock_guard<std::mutex> lock(m_);
            follow = settings_.managed_follow;
            loaded = settings_.loaded;
            const json& kept = settings_.managed;
            applied = kept["revision"].as_int(0);
            applied_from = kept["identity"].as_string();
            /*
                The configuration of a master this computer follows no more, or a computer that leads its
                infrastructure now: the accounts read their own folders again, and the settings it gave stay as they
                are, the computer's own from now on.
            */
            if (loaded && kept.is_object() && applied_from != followed && now() >= managed_retry_at_)
            {
                const settings_file before = settings_;
                const bool folders_before = managed_gives_folders(nullptr);
                settings_.managed = json();
                settings_.managed_own = json::array();
                if (settings_.save(join_path(folder_, "settings.json")))
                {
                    managed_unread_.clear();
                    managed_import_unread_ = false;
                    settings_changed_ = true;
                    cleared = true;
                    applied = 0;
                    applied_from.clear();
                    // The accounts read their own folders at once.
                    if (folders_before && settings_.collection)
                        ++corpus_asks_;
                }
                else
                {
                    settings_ = before;
                    managed_retry_at_ = now() + 60;
                }
            }
        }
        if (cleared)
        {
            log_info("managed: the configuration of a master this computer follows no more applies no more");
            managed_weighed_at_ = 0;
        }
        if (!received.is_object())
            return;
        /*
            A revision above the one applied, or any revision of another master than the one that gave it, which
            numbers its revisions by its own clock. Settings that could not be read are not those of this computer:
            no master writes over them either. A revision that does not apply is not tried again, and one whose
            settings could not be written a minute later.
        */
        const std::string named = received["identity"].as_string() + ":" +
            std::to_string(received["revision"].as_int());
        // The configuration of the master followed alone: a pin that changed between the two readings waits.
        if (follow && loaded && received["identity"].as_string() == followed &&
                (received["revision"].as_int() > applied || received["identity"].as_string() != applied_from) &&
                named != managed_refused_ && now() >= managed_retry_at_)
        {
            apply_managed(h, received);
            managed_weighed_at_ = 0;
        }
        // What the computer holds otherwise, weighed every ten seconds at most and told when it changes.
        const double t = now();
        if (t - managed_weighed_at_ < 10)
            return;
        managed_weighed_at_ = t;
        try
        {
            h.set_managed_state(managed_state(h, received));
        }
        catch (const std::exception& e)
        {
            log_error(std::string("managed: the state of the configuration of the master is not told (") + e.what() +
                ")");
        }
    }

    void training_service::apply_managed(training_host& h, const json& received)
    {
        const long long revision = received["revision"].as_int();
        const std::string identity = received["identity"].as_string();
        const std::string named = identity + ":" + std::to_string(revision);
        managed_configuration c;
        try
        {
            c = managed_configuration::from_json(received["configuration"]);
        }
        catch (const std::exception& e)
        {
            log_error("managed: revision " + std::to_string(revision) + " of the configuration of the master is out "
                "of its form (" + e.what() + ")");
            managed_refused_ = named;
            return;
        }
        /*
            Each part of the revision applies, those the computer changed since included: the configuration of the
            master holds until its next revision. The participation first, in the record of the host: the settings
            that name the revision applied come after it, so that a stop between the two applies the revision again.
            The switch is read again before it, the host being called outside the lock of the service.
        */
        const json given = c.to_json();
        local_policy policy;
        bool collection_before = false, collection_now = false, policy_taken = false, folders_taken = false;
        std::string skipped;
        {
            /*
                One change of the policy at a time, as a request of the window takes it (0.10.0), the switch included,
                from its reading on: a switch turned off meanwhile waits for the end of this revision.
            */
            std::lock_guard<std::mutex> one(policy_m_);
            {
                std::lock_guard<std::mutex> lock(m_);
                if (!settings_.managed_follow || !settings_.loaded)
                    return;
            }
            if (c.available >= 0)
            {
                try
                {
                    h.set_available(c.available == 1, true);
                }
                catch (const std::exception& e)
                {
                    log_error(std::string("managed: the participation of this computer does not change now (") +
                        e.what() + "); the revision is applied again in a minute");
                    managed_retry_at_ = now() + 60;
                    return;
                }
            }
            {
                std::lock_guard<std::mutex> lock(m_);
                // A guard: the switch changes under the lock of the policy, which this revision holds since it read it.
                if (!settings_.managed_follow || !settings_.loaded)
                    return;
                const json& kept = settings_.managed;
                if (kept.is_object() && kept["identity"].as_string() == identity &&
                        kept["revision"].as_int() >= revision)
                    return;
                const settings_file before = settings_;
                // Whether folders of a configuration applied until now, which a revision without folders ends.
                const bool folders_before = managed_gives_folders(nullptr);
                // A part that does not fit the settings of this computer is left out, the master told by the
                // differences that remain; the others apply.
                if (c.policy.is_object())
                {
                    try
                    {
                        settings_.policy = c.applied_to(settings_.policy);
                        policy_taken = true;
                    }
                    catch (const std::exception& e)
                    {
                        skipped += std::string(" policy (") + e.what() + ")";
                    }
                }
                if (c.resources.is_object())
                {
                    try
                    {
                        settings_.resources = resource_settings::from_json(c.applied_resources(
                            settings_.resources.to_json()));
                    }
                    catch (const std::exception& e)
                    {
                        skipped += std::string(" resources (") + e.what() + ")";
                    }
                }
                collection_before = settings_.collection;
                if (c.collection >= 0)
                    settings_.collection = c.collection == 1;
                json applied = json::object();
                applied["identity"] = identity;
                applied["revision"] = revision;
                applied["configuration"] = given;
                applied["applied_at"] = static_cast<long long>(now_unix());
                settings_.managed = applied;
                /*
                    The folders given: each account reads them until it saves its own again. A revision without
                    folders after one with them: each account reads its own again. Either way the documents are read
                    anew, and the unread ranks of the folders before go: the next pass tells those of the revision.
                */
                folders_taken = c.folders_given || folders_before;
                const std::vector<size_t> unread_before = managed_unread_;
                const bool import_unread_before = managed_import_unread_;
                if (folders_taken)
                    settings_.managed_own = json::array();
                managed_unread_.clear();
                managed_import_unread_ = false;
                /*
                    The settings are written first, under the lock under which they changed: a stop or a power loss
                    before the host takes the policy leaves the next start to give it, from the settings it reads, and
                    the revision applied is never applied twice.
                */
                if (!settings_.save(join_path(folder_, "settings.json")))
                {
                    settings_ = before;
                    managed_unread_ = unread_before;
                    managed_import_unread_ = import_unread_before;
                    log_error("managed: the settings cannot be written; revision " + std::to_string(revision) +
                        " of the configuration of the master is applied again in a minute");
                    managed_retry_at_ = now() + 60;
                    return;
                }
                if (policy_taken)
                    ++policy_serial_;
                settings_changed_ = true;
                policy = settings_.policy;
                collection_now = settings_.collection;
            }
            // The subscription takes the policy at once, its documents read anew when they change (0.10.0).
            if (policy_taken)
            {
                try
                {
                    const std::string left = h.apply_policy(policy);
                    if (!left.empty())
                        log_info("managed: the subscription leaves its session, whose rules the configuration of the "
                            "master no longer fits (" + left + ")");
                }
                catch (const std::exception& e)
                {
                    log_error(std::string("managed: the roles start again to take the policy (") + e.what() + ")");
                    restart_roles_ = true;
                }
            }
        }
        if (!skipped.empty())
            log_error("managed: revision " + std::to_string(revision) + " of the configuration of the master leaves "
                "out what does not fit the settings of this computer:" + skipped);
        // The collection reads the documents of the new configuration at once, or the pass under way ends.
        if (collection_now && (policy_taken || folders_taken || c.collection >= 0))
            ++corpus_asks_;
        else if (collection_before && !collection_now && corpus_running_ && !corpus_stop_)
        {
            corpus_stop_ = true;
            end_collector();
        }
        log_info("managed: revision " + std::to_string(revision) + " of the configuration of the master is applied");
        wake_roles();
    }

    json training_service::managed_state(training_host& h, const json& received)
    {
        // Read outside the lock of the service: the account of the console session and the participation.
        const std::string sid = console_sid();
        const bool available = h.computer_available();
        std::lock_guard<std::mutex> lock(m_);
        const json& applied = settings_.managed;
        json state = json::object();
        state["follow"] = settings_.managed_follow;
        state["revision"] = applied["revision"].as_int(0);
        // What differs from the revision applied, or from the one received while the computer follows none.
        const json& given = settings_.managed_follow && applied.is_object() ? applied["configuration"] :
            received["configuration"];
        json deviations = json::array();
        try
        {
            const managed_configuration c = managed_configuration::from_json(given);
            document_folders shown;
            // No account at the console: the folders of the configuration are taken for followed.
            const bool followed = sid.empty() || managed_folders(sid, shown);
            for (const std::string& name : c.deviations(settings_.policy, followed, settings_.resources.to_json(),
                    settings_.collection, available))
                if (deviations.size() < 64)
                    deviations.push_back(name);
        }
        catch (const std::exception&)
        {
            // A configuration out of its form differs in nothing the window can name.
        }
        state["deviations"] = deviations;
        json unread = json::array();
        for (size_t r : managed_unread_)
            if (r < 64)
                unread.push_back(static_cast<long long>(r));
        state["unread"] = unread;
        state["import_unread"] = managed_import_unread_;
        return state;
    }

    managed_configuration training_service::managed_from_settings(const std::set<std::string>& parts)
    {
        // The caller holds m_.
        managed_configuration c;
        if (parts.count("policy"))
            c.policy = settings_.policy.to_json();
        if (parts.count("activity"))
        {
            json resources = settings_.resources.to_json();
            // The switch of the activity stays on each computer.
            resources.erase("enabled");
            c.resources = resources;
        }
        if (parts.count("collection"))
            c.collection = settings_.collection ? 1 : 0;
        if (parts.count("available"))
            c.available = 1;
        return c;
    }

    std::string training_service::console_sid()
    {
        const DWORD console = WTSGetActiveConsoleSessionId();
        HANDLE user = nullptr;
        if (console == 0xFFFFFFFF || !WTSQueryUserToken(console, &user))
            return std::string();
        std::string sid;
        try
        {
            sid = token_sid(user);
        }
        catch (const std::exception&)
        {
            sid.clear();
        }
        CloseHandle(user);
        return sid;
    }

    std::string training_service::folders_base(const std::string& sid)
    {
        document_folders folders;
        const std::string source = folders_of(sid, folders);
        return sha256_hex(source + "\n" + folders.to_json().dump());
    }

    json training_service::save_folders(const json& request, const client_rights& rights)
    {
        /*
            The folders of an account (D20), which it saves without the rights of an administrator: each account
            decides alone what its documents bring (D3), the next inventory of its console session following them;
            empty folders give it the folders of the former policy again, or its profile. An import folder other
            than the one the account reads now, whose documents take the families of the session and the
            pseudonymization of the import folders, needs the consent of an administrator: the window stages the
            folders then, which the service binds to its account ("account", which an elevated client alone names).
        */
        strict_object o(request, "request", 4);
        o.choice("type", {"account_folders"});
        const document_folders f = document_folders::from_json(o.raw("folders"));
        const std::string base = o.has("base") ? o.hex("base", 32) : std::string();
        std::string sid = rights.sid;
        if (o.has("account"))
        {
            if (!rights.elevated)
                throw schema_error("request.account: the folders of another account need the rights of an "
                    "administrator");
            sid = o.token("account", 184, "-");
            if (!sid_form(sid))
                throw schema_error("request.account: the SID of an account expected");
        }
        o.done();
        if (sid.empty())
            throw std::runtime_error("the account of the window cannot be read: its folders are not saved");
        const double t = now();
        /*
            32 accounts keep their folders at most: when they are full, an account whose profile is gone from this
            computer gives its place to a new one, read outside the lock.
        */
        std::vector<std::string> held;
        {
            std::lock_guard<std::mutex> lock(m_);
            if (!f.empty() && !settings_.accounts.contains(sid) && settings_.accounts.size() >= max_accounts)
                for (const auto& kv : settings_.accounts.items())
                    held.push_back(kv.first);
        }
        std::string gone;
        for (const std::string& other : held)
            if (profile_gone(other))
            {
                gone = other;
                break;
            }
        json reply = json::object();
        bool changed = false;
        {
            std::lock_guard<std::mutex> lock(m_);
            if (!settings_.loaded)
                throw std::runtime_error("the settings of the service could not be read: no folder is saved until an "
                    "administrator saves the settings, or the service reads them at its next start");
            document_folders now_folders;
            const std::string source = folders_of(sid, now_folders);
            if (!base.empty() && base != folders_base(sid))
                throw std::runtime_error("the folders of this account changed since the change was asked for: ask for "
                    "it again from the window");
            /*
                An account that reads the folders of the former policy, which stay unseen, replaces them all with its
                own: folders that name none to read would read its whole profile instead.
            */
            if (source != "managed" && !settings_.accounts.contains(sid) && settings_.former.is_object() &&
                    !f.empty() && f.included_folders.empty())
                throw std::runtime_error("the folders of the former version still apply to this account: name the "
                    "folders to read, which replace them all");
            /*
                The import folder the master gives is read written out for the account (0.14.0), with the known folders
                its window read last: an account whose known folders are not read yet names any import folder as a new
                one.
            */
            if (source == "managed")
            {
                const auto found = known_of_.find(sid);
                try
                {
                    now_folders = found != known_of_.end() && !found->second.first.profile.empty() ?
                        resolve_managed_folders(now_folders, found->second.first) : document_folders();
                }
                catch (const std::exception&)
                {
                    now_folders = document_folders();
                }
            }
            if (!f.import_folder.empty() && f.import_folder != now_folders.import_folder && !rights.elevated)
                throw needs_administrator("an import folder other than the one the account reads now needs the "
                    "consent of an administrator");
            const bool own = settings_.accounts.contains(sid);
            /*
                The folders the master gives (0.14.0): an account that saves its own reads them instead, until it
                empties them and reads those of the master again.
            */
            const bool gives = managed_gives_folders(nullptr);
            bool apart = false;
            for (const json& o2 : settings_.managed_own.elements())
                apart = apart || o2.as_string() == sid;
            changed = f.empty() ? own || apart :
                !own || source != "own" || f.to_json().dump() != settings_.accounts[sid].dump();
            if (!changed)
            {
                reply["ok"] = true;
                reply["unchanged"] = true;
                return reply;
            }
            // A program of the account that saves its folders again and again writes the settings once in two
            // seconds at most; an administrator who confirmed the folders is never held back.
            for (auto it = folders_saved_at_.begin(); it != folders_saved_at_.end();)
                it = t - it->second > 60 ? folders_saved_at_.erase(it) : std::next(it);
            const auto last = folders_saved_at_.find(sid);
            if (!rights.elevated && last != folders_saved_at_.end() && t - last->second < 2)
                throw std::runtime_error("the folders of this account were saved a moment ago: save them again in a "
                    "few seconds");
            const auto leaves_managed = [&](const std::string& who) {
                json kept = json::array();
                for (const json& o2 : settings_.managed_own.elements())
                    if (o2.as_string() != who)
                        kept.push_back(o2);
                settings_.managed_own = kept;
            };
            if (!gone.empty() && settings_.accounts.contains(gone))
            {
                settings_.accounts.erase(gone);
                leaves_managed(gone);
                log_info("folders: an account whose profile is gone gives its place to another one");
            }
            if (!f.empty() && !own && settings_.accounts.size() >= max_accounts)
                throw std::runtime_error("the folders of " + std::to_string(max_accounts) + " accounts are kept "
                    "already");
            if (f.empty())
            {
                settings_.accounts.erase(sid);
                leaves_managed(sid);
            }
            else
            {
                settings_.accounts[sid] = f.to_json();
                if (gives && !apart)
                    settings_.managed_own.push_back(sid);
            }
            folders_saved_at_[sid] = t;
            settings_changed_ = true;
            reply["ok"] = settings_.save(join_path(folder_, "settings.json"));
        }
        log_info("folders: an account saved " + std::to_string(f.included_folders.size()) + " included folders, " +
            std::to_string(f.excluded_folders.size()) + " excluded ones and " +
            (f.import_folder.empty() ? "no" : "an") + " import folder" +
            (rights.elevated ? ", which an administrator confirmed" : ""));
        /*
            A pass of the collection follows at once when the account of the console session changed its folders,
            the pass under way ending, once in ten seconds at most (0.11.0): the changes within ten seconds of the
            last pass asked ask for one more once those seconds passed (roles_loop()), so that a row saved in steps
            starts one pass at once, then one more each ten seconds while the saves go on, the last one on its final
            folders.
        */
        if (sid == console_sid())
        {
            std::lock_guard<std::mutex> lock(m_);
            if (t - folders_asked_at_ >= folders_ask_seconds)
            {
                folders_asked_at_ = t;
                folders_ask_due_ = 0;
                ++corpus_asks_;
            }
            else
                folders_ask_due_ = folders_asked_at_ + folders_ask_seconds;
        }
        return reply;
    }

    namespace
    {
        // The name of the account sid as Windows gives it (domain\name), the SID itself when it has none.
        std::string account_name(const std::string& sid)
        {
            PSID bytes = nullptr;
            if (!ConvertStringSidToSidW(widen(sid).c_str(), &bytes))
                return sid;
            wchar_t name[256] = {}, domain[256] = {};
            DWORD n = 256, d = 256;
            SID_NAME_USE use = SidTypeUnknown;
            const bool found = LookupAccountSidW(nullptr, bytes, name, &n, domain, &d, &use) && *name;
            LocalFree(bytes);
            if (!found)
                return sid;
            return (*domain ? narrow(domain) + "\\" : std::string()) + narrow(name);
        }
    }

    /*
        Whether the client of the pipe runs the program of the component beside the service, as the window of the
        installed component does (D21): a script of the session that writes to the pipe stages no change, and so
        raises no prompt of Windows for a change of its own. The native path of the image of the client is
        compared, as text and whatever its case, with the one of the installed program, which a handle on the
        folder of the programs gives: the service never opens the file a client names, so that a program run from
        a share makes the account of the computer authenticate nowhere (0.12.0). The process must have been
        created before the connection (connected), so that a process that took the identifier of a client gone is
        no client.
    */
    bool client_runs_installed_program(HANDLE pipe, unsigned long long connected)
    {
        ULONG pid = 0;
        if (!GetNamedPipeClientProcessId(pipe, &pid))
            return false;
        owned_handle process(OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid));
        if (!process.valid())
            return false;
        FILETIME created = {}, ended = {}, kernel = {}, user = {};
        if (!GetProcessTimes(process.h, &created, &ended, &kernel, &user) ||
                ((static_cast<unsigned long long>(created.dwHighDateTime) << 32) | created.dwLowDateTime) > connected)
            return false;
        std::vector<wchar_t> image(32768);
        DWORD size = static_cast<DWORD>(image.size());
        if (!QueryFullProcessImageNameW(process.h, PROCESS_NAME_NATIVE, image.data(), &size) || size == 0)
            return false;
        owned_handle file(CreateFileW(widen(program("albireo-training.exe")).c_str(), 0, FILE_SHARE_READ |
            FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr));
        if (!file.valid())
            return false;
        std::vector<wchar_t> installed(32768);
        const DWORD length = GetFinalPathNameByHandleW(file.h, installed.data(), static_cast<DWORD>(installed.size()),
            FILE_NAME_NORMALIZED | VOLUME_NAME_NT);
        if (length == 0 || length >= installed.size())
            return false;
        return CompareStringOrdinal(image.data(), static_cast<int>(size), installed.data(), static_cast<int>(length),
            TRUE) == CSTR_EQUAL;
    }

    /*
        Ends the confined processes of a job that does not answer within its time (0.10.0): their pipes then close,
        and a read that waits for them returns. Disarmed at its destruction, which waits for its thread.
    */
    class watchdog
    {
    public:
        watchdog(win::job& j, int seconds) : thread_([this, &j, seconds] {
            std::unique_lock<std::mutex> lock(m_);
            if (!cv_.wait_for(lock, std::chrono::seconds(seconds), [this] { return done_; }))
                j.terminate(1);
        })
        {
        }
        ~watchdog()
        {
            {
                std::lock_guard<std::mutex> lock(m_);
                done_ = true;
            }
            cv_.notify_all();
            thread_.join();
        }
        watchdog(const watchdog&) = delete;
        watchdog& operator=(const watchdog&) = delete;

    private:
        std::mutex m_;
        std::condition_variable cv_;
        bool done_ = false;
        std::thread thread_;
    };

    // The process of the client of the pipe, by its identifier and its time of creation (0.10.0).
    bool client_process(HANDLE pipe, unsigned long& pid, unsigned long long& created)
    {
        ULONG id = 0;
        if (!GetNamedPipeClientProcessId(pipe, &id) || id == 0)
            return false;
        owned_handle process(OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, id));
        FILETIME made = {}, ended = {}, kernel = {}, user = {};
        if (!process.valid() || !GetProcessTimes(process.h, &made, &ended, &kernel, &user))
            return false;
        pid = id;
        created = (static_cast<unsigned long long>(made.dwHighDateTime) << 32) | made.dwLowDateTime;
        return true;
    }

    // Whether the process of that identifier and that time of creation still runs (0.10.0).
    bool process_runs(unsigned long pid, unsigned long long created)
    {
        if (pid == 0)
            return false;
        owned_handle process(OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, FALSE, pid));
        FILETIME made = {}, ended = {}, kernel = {}, user = {};
        return process.valid() && GetProcessTimes(process.h, &made, &ended, &kernel, &user) &&
            ((static_cast<unsigned long long>(made.dwHighDateTime) << 32) | made.dwLowDateTime) == created &&
            WaitForSingleObject(process.h, 0) == WAIT_TIMEOUT;
    }

    bool training_service::period_holds(unsigned long session, double t)
    {
        const auto found = periods_.find(session);
        if (found == periods_.end())
            return false;
        const admin_period& p = found->second;
        if (t < p.until && process_runs(p.window_pid, p.window_created) &&
                process_runs(p.program_pid, p.program_created))
            return true;
        periods_.erase(found);
        staged_cv_.notify_all();
        log_info("administration: a period ended, its term reached or its window or its program gone");
        return false;
    }

    void training_service::session_left(unsigned long session)
    {
        std::lock_guard<std::mutex> lock(staged_m_);
        if (periods_.erase(session) > 0)
        {
            staged_cv_.notify_all();
            log_info("administration: a period ended with its session of Windows");
        }
    }

    json training_service::period_request(const std::string& type, const json& request, const client_rights& rights,
        HANDLE pipe)
    {
        json reply = json::object();
        if (type == "period_close")
        {
            // The window ends the period of its session and of its account, or the program its own at its end.
            strict_object o(request, "request", 1);
            o.choice("type", {"period_close"});
            o.done();
            /*
                The window ends the period of its own process, the elevated program its own period (0.10.0): an older
                program whose period another one replaced ends nothing of it.
            */
            unsigned long caller = 0;
            unsigned long long caller_created = 0;
            const bool known = client_process(pipe, caller, caller_created);
            std::lock_guard<std::mutex> lock(staged_m_);
            const auto found = periods_.find(rights.session);
            if (found != periods_.end() && known && !rights.sid.empty() && found->second.sid == rights.sid &&
                    ((found->second.window_pid == caller && found->second.window_created == caller_created) ||
                    (found->second.program_pid == caller && found->second.program_created == caller_created)))
            {
                periods_.erase(found);
                staged_cv_.notify_all();
                log_info("administration: a period ended at the request of its window or of its program");
            }
            reply["ok"] = true;
            return reply;
        }
        // The elevated program of the installed component alone opens a period and waits in it.
        unsigned long pid = 0;
        unsigned long long created = 0;
        if (!rights.elevated || !client_runs_installed_program(pipe, rights.connected) ||
                !client_process(pipe, pid, created))
            throw std::runtime_error("a period of administration is the work of the elevated program of the component");
        if (type == "period_open")
        {
            strict_object o(request, "request", 2);
            o.choice("type", {"period_open"});
            const std::string id = o.hex("id", 16);
            o.done();
            const double t = now();
            std::lock_guard<std::mutex> lock(staged_m_);
            const auto found = staged_.find(id);
            /*
                Its first change, begun once confirmed (0.10.0: the window may read the end of that change and so let
                it go before this request comes): taken by this program in its session of Windows, for the account
                that runs it, never declined. A change an administrator confirmed for another account, over its
                shoulder, opens no period, so that no account makes the changes of an administrator without its
                consent each time.
            */
            if (found == staged_.end() || found->second.begun_at < 0 ||
                    (found->second.done_at >= 0 && found->second.outcome["declined"].as_bool(true)) ||
                    found->second.session != rights.session ||
                    found->second.program_pid != pid || found->second.program_created != created ||
                    rights.sid.empty() || found->second.sid != rights.sid || found->second.window_pid == 0)
                throw std::runtime_error("no change this program sent for its own account opens a period");
            admin_period p;
            p.sid = rights.sid;
            p.window_pid = found->second.window_pid;
            p.window_created = found->second.window_created;
            p.program_pid = pid;
            p.program_created = created;
            p.opened = found->second.created;
            p.until = t + 900;
            periods_[rights.session] = p;
            log_info("administration: a period of fifteen minutes opens for " + found->second.account);
            reply["ok"] = true;
            reply["seconds"] = 900;
            return reply;
        }
        // period_next: the next change the window of the period staged, waited for ten seconds at most.
        strict_object o(request, "request", 1);
        o.choice("type", {"period_next"});
        o.done();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        std::unique_lock<std::mutex> lock(staged_m_);
        for (;;)
        {
            const auto found = periods_.find(rights.session);
            if (service_stops_ || uninstalling_ || found == periods_.end() || found->second.program_pid != pid ||
                    found->second.program_created != created || !period_holds(rights.session, now()))
            {
                reply["closed"] = true;
                return reply;
            }
            const admin_period& p = found->second;
            for (const auto& kv : staged_)
            {
                const staged_change& c = kv.second;
                if (c.taken_at < 0 && c.by_period && c.session == rights.session && c.sid == p.sid &&
                        c.window_pid == p.window_pid && c.window_created == p.window_created && c.created >= p.opened)
                {
                    reply["id"] = kv.first;
                    return reply;
                }
            }
            if (staged_cv_.wait_until(lock, deadline) == std::cv_status::timeout)
            {
                reply["wait"] = true;
                return reply;
            }
        }
    }

    training_service::staged_account training_service::staged_actor(const std::string& id,
        const std::set<std::string>& actions)
    {
        std::lock_guard<std::mutex> lock(staged_m_);
        const auto found = staged_.find(id);
        if (found == staged_.end() || !actions.count(found->second.action) || found->second.begun_at < 0 ||
                found->second.done_at >= 0)
            throw std::runtime_error("no change staged by an account is under way under this name");
        staged_account a;
        a.sid = found->second.sid;
        a.token = found->second.stager;
        return a;
    }

    json training_service::stage_request(const std::string& type, const json& request, const client_rights& rights,
        HANDLE pipe)
    {
        json reply = json::object();
        const double t = now();
        // A change of an administrator comes from the window of the installed component alone (D21).
        if (type == "stage" && !client_runs_installed_program(pipe, rights.connected))
            throw std::runtime_error("a change of an administrator is staged by the window of the installed component "
                "alone");
        // The name of the account, which Windows may look up on the network, read before the lock of the changes.
        const std::string named = type == "stage" && !rights.sid.empty() ? account_name(rights.sid) : std::string();
        /*
            The identity of the window that stages an export or a new session (D21), lent for the impersonation of
            its pipe (win::ask_service()) and kept, as the service itself opens it, until the change ends: the files
            of the export are written as that account, and the export a session takes up is read as it
            (staged_actor()). The action is checked again below.
        */
        const std::string& asked = request["action"].as_string();
        const bool lends = type == "stage" && (asked == "export" || asked == "create");
        std::shared_ptr<void> stager;
        if (lends)
        {
            HANDLE token = nullptr;
            try
            {
                as_client(pipe, nullptr, [&token] {
                    if (!OpenThreadToken(GetCurrentThread(), TOKEN_QUERY | TOKEN_IMPERSONATE, TRUE, &token))
                        throw std::runtime_error("the identity of the window cannot be kept for its change (error " +
                            std::to_string(GetLastError()) + ")");
                });
            }
            catch (...)
            {
                // A token opened before the service could not take its own identity back goes with the error.
                if (token)
                    CloseHandle(token);
                throw;
            }
            stager.reset(token, CloseHandle);
        }
        // The address of the relay, which the values of a change are checked against (staged_values_fit()) and
        // which a change of the relay names, and what the folders of the account are now, which folders staged for
        // it name.
        std::string relay_url, folders_now;
        if (type == "stage")
        {
            std::lock_guard<std::mutex> lock(m_);
            relay_url = settings_.relay.url;
            folders_now = folders_base(rights.sid);
        }
        /*
            The account of the console session, whose collector reads the data folder of a master as that account
            (master_data()): only that account stages a change that names one (D21).
        */
        const std::string console = type == "stage" ? console_sid() : std::string();
        /*
            A new session or a version needs the grant of the operator (0.9.0): one that cannot serve refuses the change
            before the prompt of Windows. The host is asked outside the lock of the changes, which it takes under its
            own lock (staged_actor()).
        */
        if (type == "stage" && (asked == "create" || asked == "new_version"))
        {
            const std::shared_ptr<training_host> h = host();
            relay_settings relay;
            {
                std::lock_guard<std::mutex> lock(m_);
                relay = settings_.relay;
            }
            const std::string refused = h ? grant_refusal(relay, h->installation_id("master"), now_unix()) :
                std::string();
            if (!refused.empty())
                throw std::runtime_error(refused);
        }
        std::lock_guard<std::mutex> lock(staged_m_);
        // The changes whose time passed go: untaken, taken and not begun, begun and not ended, or ended and not read.
        for (auto it = staged_.begin(); it != staged_.end();)
        {
            const staged_change& c = it->second;
            const bool gone = c.done_at >= 0 ? t - c.done_at > 600 : c.begun_at >= 0 ? t - c.begun_at > 4500 :
                c.taken_at >= 0 ? t - c.taken_at > 720 : t - c.created > 600;
            if (gone)
                it = staged_.erase(it);
            else
                ++it;
        }
        if (type == "stage")
        {
            /*
                An action of the window that an administrator confirms (staged_actions()) and the requests its window
                built, each of a type of that action and no more of them than it sends: no other change is staged.
                The requests come as the texts of their JSON, each read under the bounds of a request of this pipe,
                so that staging one nests nothing deeper than the pipe reads.
            */
            strict_object o(request, "request", 4);
            o.choice("type", {"stage"});
            const std::string action = o.token("action", 64, "_");
            const json& texts = o.array("requests", 64);
            // A change the window sends to the prompt of Windows, which no period takes (0.10.0).
            const bool prompt = o.boolean("prompt", false);
            o.done();
            const auto known = staged_actions().find(action);
            if (known == staged_actions().end())
                throw schema_error("request.action: an action of the window that an administrator confirms "
                    "expected");
            if (texts.size() == 0 || texts.size() > known->second.most)
                throw schema_error("request.requests: from 1 to " + std::to_string(known->second.most) +
                    " requests expected for " + action);
            if (rights.sid.empty())
                throw std::runtime_error("the account of the window cannot be read: no change is staged");
            if (rights.session == 0xFFFFFFFFul)
                throw std::runtime_error("the session of Windows of the window cannot be read: no change is staged");
            if ((action == "export" || action == "create") && !stager)
                throw std::runtime_error("the identity of the window cannot be kept for its change");
            const std::string id = to_hex(random_bytes(16));
            json requests = json::array();
            for (size_t i = 0; i < texts.size(); ++i)
            {
                json q = texts[i].is_string() ? parse_canonical(texts[i].as_string(), 1 << 16, 6, 512) : json();
                if (!q.is_object() || !known->second.types.count(q["type"].as_string()))
                    throw schema_error("request.requests[" + std::to_string(i) + "]: a request of " + action +
                        " expected");
                // Values that fit the action, where two actions send requests of one type.
                std::string why;
                if (!staged_values_fit(action, q, relay_url, why))
                    throw schema_error("request.requests[" + std::to_string(i) + "]: " + why);
                /*
                    The folders of an account go to the account that staged them, whoever confirms them, over the
                    folders it has now: a save the account made meanwhile refuses them.
                */
                if (q["type"].as_string() == "account_folders")
                {
                    q["account"] = rights.sid;
                    q["base"] = folders_now;
                }
                // A change of the relay over the address it was asked over: another change meanwhile refuses it.
                if (q["type"].as_string() == "relay")
                    q["base"] = sha256_hex(relay_url);
                /*
                    A data folder of a master, and the folder of the tokenizer of a session (0.11.0), are read as the
                    account of the console session, which alone chooses them (D21): the collector checks it again when
                    it reads them (master_data()).
                */
                const json& given = q;
                const std::string& folder = given["type"].as_string() == "distillation_start" ?
                    given["data_folder"].as_string() : given["master"]["data_folder"].as_string();
                const std::string& tokenizer_folder = given["master"]["tokenizer_folder"].as_string();
                if ((!folder.empty() || !tokenizer_folder.empty()) && (console.empty() || console != rights.sid))
                    throw std::runtime_error("a folder of a master is read as the account of the console session, "
                        "which alone may choose it: no change is staged");
                // The requests that name a path name their change, whose account they act for (staged_actor()).
                const std::string kind = given["type"].as_string();
                if (kind == "master_export" || kind == "master_create" || kind == "master_version" ||
                        kind == "distillation_start")
                    q["staged"] = id;
                requests.push_back(q);
            }
            size_t mine = 0;
            for (const auto& kv : staged_)
                if (kv.second.sid == rights.sid && kv.second.done_at < 0)
                    ++mine;
            if (mine >= 4)
                throw std::runtime_error("four changes of this account wait for an administrator already");
            if (staged_.size() >= 32)
                throw std::runtime_error("too many changes wait for an administrator: try again in a few minutes");
            staged_change c;
            c.sid = rights.sid;
            c.account = named;
            c.action = action;
            c.session = rights.session;
            c.requests = requests;
            c.created = t;
            c.stager = stager;
            // The window that staged it, which a period of administration serves alone (0.10.0).
            client_process(pipe, c.window_pid, c.window_created);
            /*
                The service decides the way of the change, under the lock of the changes: the period of this window, its
                program taking it, or the prompt of Windows, which the window raises when the reply says no period.
            */
            const auto period = periods_.find(rights.session);
            c.by_period = !prompt && period != periods_.end() && c.window_pid != 0 &&
                period->second.sid == rights.sid && period->second.window_pid == c.window_pid &&
                period->second.window_created == c.window_created && period_holds(rights.session, t);
            const unsigned long program = c.by_period ? periods_[rights.session].program_pid : 0;
            staged_[id] = c;
            staged_cv_.notify_all();
            reply["id"] = id;
            reply["period"] = c.by_period;
            // The program of the period, which the window lets come to the front for its dialog.
            if (c.by_period)
                reply["program"] = static_cast<long long>(program);
            return reply;
        }
        strict_object o(request, "request", 5);
        o.choice("type", {type});
        const std::string id = o.hex("id", 16);
        const auto found = staged_.find(id);
        if (type == "staged_outcome")
        {
            // The window of the account that staged it alone reads what came of it, once.
            const bool cancel = o.boolean("cancel", false);
            o.done();
            if (found == staged_.end() || rights.sid.empty() || found->second.sid != rights.sid)
            {
                reply["state"] = "missing";
                return reply;
            }
            staged_change& c = found->second;
            if (c.done_at >= 0)
            {
                reply["state"] = "done";
                reply["declined"] = c.outcome["declined"].as_bool(false);
                reply["replies"] = c.outcome["replies"];
                reply["reason"] = c.outcome["reason"].as_string();
                staged_.erase(found);
                return reply;
            }
            if (cancel && c.taken_at < 0)
            {
                staged_.erase(found);
                reply["state"] = "cancelled";
                return reply;
            }
            /*
                The program that took it ended before its end (0.10.0): a change it did not begin goes, the window
                asking again; one it began says so, and the state of the service tells what came of it.
            */
            if (c.taken_at >= 0 && c.program_pid != 0 && !process_runs(c.program_pid, c.program_created))
            {
                if (c.begun_at < 0)
                {
                    staged_.erase(found);
                    reply["state"] = "abandoned";
                    return reply;
                }
                reply["program_ended"] = true;
            }
            reply["state"] = c.begun_at >= 0 ? "begun" : c.taken_at >= 0 ? "taken" : "waiting";
            return reply;
        }
        if (type == "staged_take")
        {
            o.done();
            if (found == staged_.end())
                throw std::runtime_error("no change waits under this name: ask for it again from the window");
            staged_change& c = found->second;
            if (c.taken_at >= 0)
                throw std::runtime_error("this change was taken already");
            // Taken in the session of Windows of the window that staged it alone (D21), where its prompt shows.
            if (rights.session != c.session)
                throw std::runtime_error("this change was asked for in another session of Windows");
            c.taken_at = t;
            // The program that took it, whose end the window hears of (0.10.0).
            client_process(pipe, c.program_pid, c.program_created);
            reply["action"] = c.action;
            reply["requests"] = c.requests;
            reply["account"] = c.account;
            // The account that staged it, which answer() reads the folders of and keeps to itself.
            reply["sid"] = c.sid;
            /*
                The process of the window that staged it, the installed program (client_runs_installed_program()),
                named by its identifier alone, and only while the process of that identifier and time of creation
                runs (process_runs()): the elevated program lets it take the foreground back only once it finds a
                window of the class of the component that process shows, so that a process that took its identifier
                since then gets nothing unless it shows such a window too (0.11.0).
            */
            if (process_runs(c.window_pid, c.window_created))
                reply["window"] = static_cast<long long>(c.window_pid);
            return reply;
        }
        if (type == "staged_begin")
        {
            /*
                The elevated program begins the change once it took and checked it (D21), within eleven minutes of the
                take: the change is sent now, and the window waits for its end, however long it runs.
            */
            o.done();
            if (found == staged_.end() || found->second.taken_at < 0 || found->second.begun_at >= 0 ||
                    found->second.done_at >= 0 || t - found->second.taken_at > 660)
                throw std::runtime_error("the time to confirm this change passed: ask for it again from the window");
            found->second.begun_at = t;
            reply["ok"] = true;
            return reply;
        }
        // staged_done: how the change ended, and the replies of the requests sent, as the texts of their JSON, which
        // the window reads.
        const bool declined = o.boolean("declined");
        const json& replies = o.array("replies", 64);
        // Why the elevated program declined a change: its settings changed, it is no change of the pages, the
        // service did not give its state, or the administrator answered No to its short confirmation (0.9.0).
        const std::string reason = o.has("reason") ? o.choice("reason", {"changed", "malformed", "no_service",
            "refused_by_user"}) : std::string();
        o.done();
        for (size_t i = 0; i < replies.size(); ++i)
            if (!replies[i].is_string())
                throw schema_error("request.replies[" + std::to_string(i) + "]: the text of a reply expected");
        if (found == staged_.end() || found->second.taken_at < 0 || found->second.done_at >= 0 ||
                (!declined && found->second.begun_at < 0))
            throw std::runtime_error("no change taken waits under this name");
        staged_change& c = found->second;
        c.done_at = t;
        // The identity the window lent goes once the change ended: an export under way holds its own copy.
        c.stager.reset();
        c.outcome = json::object();
        c.outcome["declined"] = declined;
        c.outcome["replies"] = declined ? json::array() : replies;
        c.outcome["reason"] = declined ? reason : std::string();
        log_info(std::string("change of an administrator: ") + c.action + (declined ? " declined" : " confirmed") +
            " for " + c.account);
        reply["ok"] = true;
        return reply;
    }

    json training_service::journal_request(const std::string& type, const json& request, const client_rights& rights)
    {
        // Counted before the check: an uninstallation waits for the requests under way before the journal goes.
        struct counted
        {
            std::atomic<int>& calls;
            explicit counted(std::atomic<int>& c) : calls(c) { ++calls; }
            ~counted() { --calls; }
        } call(journal_calls_);
        if (uninstalling_ || service_stops_)
            throw std::runtime_error("the component stops");
        const std::shared_ptr<training_host> h = host();
        json reply = json::object();
        if (type == "journal_purge")
        {
            strict_object o(request, "request", 1);
            o.choice("type", {"journal_purge"});
            o.done();
            const std::string who = rights.sid.empty() ? std::string("an administrator") : account_name(rights.sid);
            if (h)
            {
                h->clear_events(who);
            }
            else
            {
                // Under the lock an uninstallation takes before it lets the journal go.
                std::lock_guard<std::mutex> lock(distillation_m_);
                if (!journal_)
                    throw std::runtime_error("the workspace of the component is not open");
                // One transaction: the list is emptied with the event that tells who emptied it, or not at all.
                journal_->transaction([&] {
                    journal_->clear_events();
                    journal_->add_events({{static_cast<long long>(now_unix()), "the list of events was emptied by " +
                        who}}, events_kept);
                });
            }
            log_info("journal: the list of events was emptied by " + who);
            reply["ok"] = true;
            return reply;
        }
        // The history of the events is the administrators' to read; the status carries the last fifty to every
        // window.
        if (!rights.elevated && !rights.administrator)
            throw needs_administrator("the list of events is read by an administrator");
        strict_object o(request, "request", 5);
        o.choice("type", {"journal"});
        const long long before = o.integer("before", 0, 1LL << 62, 0);
        const long long count = o.integer("count", 1, 500, 100);
        const std::string role = o.choice("role", {"", "master", "student", "service"}, "");
        const std::string words = o.text("words", 200, "");
        o.done();
        // The events told a moment ago first.
        if (h)
            h->flush_events();
        std::lock_guard<std::mutex> lock(distillation_m_);
        if (!journal_)
            throw std::runtime_error("the workspace of the component is not open");
        const std::vector<journal_event> page = journal_->events(before, static_cast<size_t>(count) + 1, role, words);
        json events = json::array();
        for (size_t k = 0; k < page.size() && k < static_cast<size_t>(count); ++k)
        {
            json e = json::object();
            e["id"] = page[k].id;
            e["time"] = iso_time(page[k].at);
            // An event written before 0.19.0 gets its escapes here; log_text() leaves the others as they are.
            e["text"] = log_text(page[k].text);
            events.push_back(e);
        }
        reply["events"] = events;
        reply["more"] = page.size() > static_cast<size_t>(count);
        reply["total"] = journal_->count_events(role, words);
        return reply;
    }

    json training_service::answer(const json& request, const client_rights& rights, HANDLE pipe)
    {
        const std::string type = request["type"].as_string();
        if (type == "update_check")
        {
            // Asked by any user from the menu of the icon: the feed is read once a minute at most.
            strict_object o(request, "request", 2);
            o.choice("type", {"update_check"});
            o.done();
            json reply = json::object();
            std::lock_guard<std::mutex> lock(m_);
            reply["ok"] = now() - update_check_answered_ >= 60;
            if (reply["ok"].as_bool())
            {
                update_check_answered_ = now();
                update_check_asked_ = true;
            }
            return reply;
        }
        if (type == "status")
        {
            /*
                The period of administration of the window (0.10.0): whether it holds, how long it still runs, and the
                elevated program the window lets come to the front for the dialog of each change.
            */
            json administration = json::object();
            administration["open"] = false;
            {
                std::lock_guard<std::mutex> lock(staged_m_);
                const double t = now();
                const auto found = periods_.find(rights.session);
                if (found != periods_.end() && !rights.sid.empty() && found->second.sid == rights.sid &&
                        period_holds(rights.session, t))
                {
                    const admin_period& p = periods_[rights.session];
                    administration["open"] = true;
                    administration["seconds"] = static_cast<long long>(std::ceil(p.until - t));
                    administration["program"] = static_cast<long long>(p.program_pid);
                }
            }
            // The known folders of the account, which the folders its master gives name (0.14.0).
            const known_folders named_folders = account_known(rights.sid, pipe);
            std::lock_guard<std::mutex> lock(m_);
            /*
                A reading that names the revision it holds gets the live members alone while the revision holds
                (0.10.0); any other gets the whole status, put together here, with its revision. A window of an earlier
                version names none.
            */
            const std::string revision = status_.revision();
            const std::string known = request["known"].as_string();
            json s;
            if (status_.kept() && !known.empty() && known.size() <= 48 && known == revision)
            {
                s = status_.live();
                s["unchanged"] = true;
            }
            else
            {
                s = status_.settled();
                for (const auto& kv : status_.live().items())
                    s[kv.first] = kv.second;
                if (status_.kept())
                {
                    s["roles"] = roles_;
                    s["albireo_models"] = albireo_models_;
                }
            }
            s["revision"] = revision;
            s["administration"] = administration;
            /*
                The folders of the account of the window (D20), its own alone: those of the former policy, which an
                administrator saved for the computer, stay unseen as they were, the window saying where they come from.
            */
            document_folders folders;
            const std::string source = folders_of(rights.sid, folders);
            json account = json::object();
            account["known"] = !rights.sid.empty();
            account["source"] = source;
            // Whether folders of the former policy remain, which an administrator may forget.
            account["former"] = settings_.former.is_object();
            // Whether the account saved folders of its own, which replace those of the former policy.
            account["own"] = !rights.sid.empty() && settings_.accounts.contains(rights.sid);
            json shown = (source == "own" ? folders : document_folders()).to_json();
            /*
                The folders the master gives its students (0.14.0), written out for this account: the account saves
                them as its own, which its master no longer replaces, or empties its own to read them again.
            */
            if (source == "managed" && !named_folders.profile.empty())
            {
                try
                {
                    shown = resolve_managed_folders(folders, named_folders).to_json();
                }
                catch (const std::exception&)
                {
                    shown = document_folders().to_json();
                }
            }
            account["folders"] = shown;
            s["account"] = account;
            return s;
        }
        if (type == "journal")
            return journal_request(type, request, rights);
        if (type == "account_folders")
            return save_folders(request, rights);
        if (type == "stage" || type == "staged_outcome")
            return stage_request(type, request, rights, pipe);
        if (type == "period_open" || type == "period_next" || type == "period_close")
            return period_request(type, request, rights, pipe);
        /*
            The changes that keep the documents and the trust of this computer on it (0.10.0): an administrator of the
            computer makes them from its window without elevation, a policy and an availability checked again where
            they are saved. Every other change, and these from another account, wait for the consent of an
            administrator, which the window asks for through the elevated program of the component (D20).
        */
        /*
            Whether a policy would make the subscription leave its session changes nothing: every window asks it before
            it saves or stages that policy, so that the leave is said to any account (0.10.0).
        */
        const bool policy_check = type == "policy" && request["check"].as_bool(false);
        /*
            The folders a configuration of the students gives are those of the account of the window (0.14.0): from
            an account that is no administrator, the elevated program that a consent runs would give those of the
            administrator who confirms it (staged_values_fit()).
        */
        if (type == "managed_save" && !rights.elevated && !rights.administrator)
            for (const json& part : request["parts"].elements())
                if (part.is_string() && part.as_string() == "folders")
                    throw std::runtime_error("the folders of a configuration are given from the window of an "
                        "administrator");
        if (!rights.elevated && (!rights.administrator || !keeps_on_computer(type)) && !policy_check)
            throw needs_administrator("this change needs the consent of an administrator");
        if (type == "staged_take")
        {
            /*
                What the service holds now under the folders of the account and the address of the relay that the
                change names, read outside the lock of the changes, with the base the change would be refused under
                ("base"): the elevated program declines a change whose folders or relay moved since it was staged.
            */
            json taken = stage_request(type, request, rights, pipe);
            taken.erase("sid");
            json befores = json::array();
            std::lock_guard<std::mutex> lock(m_);
            for (const json& q : taken["requests"].elements())
            {
                json before;
                if (q["type"].as_string() == "account_folders")
                {
                    document_folders folders;
                    folders_of(q["account"].as_string(), folders);
                    before = json::object();
                    before["folders"] = folders.to_json();
                    before["base"] = folders_base(q["account"].as_string());
                }
                else if (q["type"].as_string() == "relay")
                {
                    before = json::object();
                    before["settings"] = json::object();
                    before["settings"]["url"] = settings_.relay.url;
                    before["base"] = sha256_hex(settings_.relay.url);
                }
                befores.push_back(before);
            }
            taken["befores"] = befores;
            return taken;
        }
        if (type == "staged_begin" || type == "staged_done")
            return stage_request(type, request, rights, pipe);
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
        else if (type == "collection" || type == "inventory")
        {
            /*
                The collection of the documents in the background (0.11.0): started, it takes a pass at once and
                stays on until its administrator stops it; stopped, the pass under way ends at its next document,
                what it decided staying. The request inventory of a window of 0.10.0 starts it.
            */
            const bool legacy = type == "inventory";
            strict_object o(request, "request", legacy ? 1 : 2);
            o.choice("type", {"collection", "inventory"});
            const bool run = legacy || o.boolean("run");
            o.done();
            {
                std::lock_guard<std::mutex> lock(m_);
                settings_.collection = run;
                reply["ok"] = settings_.save(join_path(folder_, "settings.json"));
            }
            if (run)
                ++corpus_asks_;
            else if (corpus_running_ && !corpus_stop_)
            {
                corpus_stop_ = true;
                end_collector();
            }
            log_info(std::string("inventory: the collection of the documents is ") + (run ? "started" : "stopped") +
                " by an administrator of the computer");
            wake_roles();
        }
        else if (type == "accelerator")
        {
            // The engine of the worker (D16): a worker computing with another engine leaves its place at once, and the
            // engines left during this run of the service are tried again.
            strict_object o(request, "request", 2);
            o.choice("type", {"accelerator"});
            const std::string value = o.choice("value", {"auto", "cpu", "cpu-avx2", "cuda", "openvino"});
            o.done();
            std::lock_guard<std::mutex> lock(m_);
            settings_.accelerator = value;
            engine_refused_.clear();
            device_failures_.clear();
            worker_endings_ = 0;
            engine_change_ = true;
            reply["ok"] = settings_.save(join_path(folder_, "settings.json"));
        }
        else if (type == "resources")
        {
            strict_object o(request, "request", 4);
            o.choice("type", {"resources"});
            const resource_settings r = resource_settings::from_json(o.raw("settings"));
            const std::string base = o.has("base") ? o.hex("base", 32) : std::string();
            o.done();
            std::lock_guard<std::mutex> lock(m_);
            /*
                Rules built over rules that changed since, by another change, are refused: an administrator who
                confirms them late would undo that change unseen (settings_base(), D20).
            */
            if (!base.empty() && base != settings_base(settings_.resources.to_json()))
                throw std::runtime_error("the rules of the activity changed since the window read them: read them "
                    "again and save them anew");
            settings_.resources = r;
            settings_changed_ = true;
            reply["ok"] = settings_.save(join_path(folder_, "settings.json"));
        }
        else if (type == "relay")
        {
            // The address of the relay and the grant of its operator, which the window enters.
            strict_object o(request, "request", 4);
            o.choice("type", {"relay"});
            const json given = o.raw("settings");
            relay_settings r = relay_settings::from_json(given);
            const std::string base = o.has("base") ? o.hex("base", 32) : std::string();
            o.done();
            std::lock_guard<std::mutex> lock(m_);
            // A change asked over another address than the one the service holds now would undo a change unseen.
            if (!base.empty() && base != sha256_hex(settings_.relay.url))
                throw std::runtime_error("the address of the relay changed since the window read it: read it again "
                    "and save it anew");
            // The window never reads the grant back: settings without one keep the grant in place, an empty one
            // removes it.
            if (!given.contains("grant"))
                r.grant = settings_.relay.grant;
            settings_.relay = r;
            // What the window shows of it, read once per change: a signature checked every half second would
            // cost the computer for nothing.
            relay_status_ = relay_status(r);
            settings_changed_ = true;
            // The installations reach the relay through clients made for its address: the roles start again.
            restart_roles_ = true;
            reply["ok"] = settings_.save(join_path(folder_, "settings.json"));
        }
        else if (type == "policy")
        {
            /*
                The documents this computer gives and how (0.10.0): the policy holds at once, for the subscription
                under way as well, which leaves a session the policy no longer fits (training_host::apply_policy()).
                "check" asks only whether the subscription would leave, which the window says before it saves.
            */
            strict_object o(request, "request", 5);
            o.choice("type", {"policy"});
            const json& given = o.raw("policy");
            // The folders belong to the accounts (D20): a policy that names some is refused.
            for (const char* name : {"included_folders", "excluded_folders", "import_folder"})
                if (given.contains(name))
                    throw schema_error(std::string("request.policy.") + name + ": the folders are those of each "
                        "account, which saves them from its window");
            const local_policy p = local_policy::from_json(given);
            const std::string base = o.has("base") ? o.hex("base", 32) : std::string();
            const bool check = o.boolean("check", false);
            o.done();
            /*
                One request of the policy at a time, from its check to its application (0.10.0): the policy saved last
                is the one the host holds. The settings are saved first, under the lock under which the policy they
                replace is checked: a host that a stop or a power loss keeps from taking it takes it at its next start
                (training_host::start()), and a host that starts meanwhile takes it once started (start_host()).
            */
            std::lock_guard<std::mutex> one(policy_m_);
            const auto changed_since = [&] {
                // A policy built over a policy that changed since is refused, as the rules of the activity are.
                if (!base.empty() && base != settings_base(settings_.policy.to_json()))
                    throw std::runtime_error("the policy changed since the window read it: read it again and save it "
                        "anew");
            };
            if (check)
            {
                {
                    std::lock_guard<std::mutex> lock(m_);
                    changed_since();
                }
                std::shared_ptr<training_host> h = host();
                reply["ok"] = true;
                reply["leaves"] = h ? h->subscription_unfit(p) : std::string();
                return reply;
            }
            {
                std::lock_guard<std::mutex> lock(m_);
                changed_since();
                // A policy that gives more of the documents waits for the consent of an administrator (0.10.0).
                if (!rights.elevated && !policy_widenings(settings_.policy.to_json(), p.to_json()).empty())
                    throw needs_administrator("this policy gives more of the documents of this computer");
                const local_policy former = settings_.policy;
                settings_.policy = p;
                if (!settings_.save(join_path(folder_, "settings.json")))
                {
                    // Nothing changes: the host keeps the policy the settings keep.
                    settings_.policy = former;
                    reply["ok"] = false;
                    return reply;
                }
                ++policy_serial_;
                settings_changed_ = true;
            }
            reply["ok"] = true;
            // The host takes it; a failure there starts the roles again, the new host made with the saved policy.
            try
            {
                std::shared_ptr<training_host> h = host();
                const std::string left = h ? h->apply_policy(p) : std::string();
                if (!left.empty())
                    reply["left"] = left;
            }
            catch (const std::exception& e)
            {
                log_error(std::string("policy: the roles start again to take it (") + e.what() + ")");
                restart_roles_ = true;
            }
            // The documents of the new policy are read at once (0.10.0).
            ++corpus_asks_;
        }
        else if (type == "journal_purge")
        {
            reply = journal_request(type, request, rights);
        }
        else if (type == "managed_save")
        {
            /*
                The configuration of the students of this master (0.14.0), from the settings of this computer: the
                parts ticked, the folders being those of the account of the window, written for each student with the
                known folders of its own account (generalize_managed_folders()).
            */
            strict_object o(request, "request", 2);
            o.choice("type", {"managed_save"});
            const std::vector<std::string> parts = o.choices("parts", {"policy", "folders", "activity", "collection",
                "available"});
            o.done();
            if (parts.empty())
                throw schema_error("request.parts: one part of the settings at least is expected");
            std::shared_ptr<training_host> h = host();
            if (!h)
                throw std::runtime_error("the roles of this computer have not started");
            const bool folders = std::find(parts.begin(), parts.end(), "folders") != parts.end();
            const known_folders known = folders ? client_known_folders(pipe) : known_folders();
            managed_configuration c;
            {
                std::lock_guard<std::mutex> lock(m_);
                c = managed_from_settings(std::set<std::string>(parts.begin(), parts.end()));
                if (folders)
                {
                    document_folders f;
                    const std::string source = folders_of(rights.sid, f);
                    if (source == "invalid" || source == "unknown")
                        throw std::runtime_error("the folders of the account of the window cannot be read");
                    // The folders of a former version, which its window does not show, are no folders to give.
                    if (source == "former")
                        throw std::runtime_error("the folders of this account are those of an earlier version, which "
                            "its window does not show: save the folders of the account first");
                    // Written for each account from the known folders of this one, which must be read.
                    if (source != "managed" && known.profile.empty())
                        throw std::runtime_error("the known folders of the account of the window cannot be read: its "
                            "folders are not given");
                    // Folders of a configuration are given as they are written; any other ones for each account.
                    c.folders = source == "managed" ? f : generalize_managed_folders(f, known);
                    c.folders_given = true;
                }
            }
            reply["revision"] = h->set_managed(c);
            reply["ok"] = true;
            log_info("managed: an administrator gives revision " + std::to_string(reply["revision"].as_int()) +
                " of the configuration of the students");
        }
        else if (type == "managed_follow")
        {
            // Whether this computer applies the configuration its master gives the students (0.14.0): turned on
            // again, it gives its master more, which needs the consent of an administrator.
            strict_object o(request, "request", 2);
            o.choice("type", {"managed_follow"});
            const bool follow = o.boolean("follow");
            o.done();
            // After a revision being applied, which holds the lock of the policy from its reading of the switch on.
            std::lock_guard<std::mutex> one(policy_m_);
            std::lock_guard<std::mutex> lock(m_);
            if (follow && !settings_.managed_follow && !rights.elevated)
                throw needs_administrator("following the configuration of the master gives it more of this computer");
            if (follow != settings_.managed_follow)
            {
                const settings_file before = settings_;
                // Folders of the configuration that stop applying: each account reads its own at once.
                const bool folders_before = managed_gives_folders(nullptr);
                settings_.managed_follow = follow;
                // Followed again, the configuration of the master is applied anew at the next tick.
                if (follow)
                {
                    settings_.managed = json();
                    settings_.managed_own = json::array();
                }
                if (!settings_.save(join_path(folder_, "settings.json")))
                {
                    settings_ = before;
                    reply["ok"] = false;
                    return reply;
                }
                settings_changed_ = true;
                managed_weighed_at_ = 0;
                if (folders_before && !follow)
                {
                    managed_unread_.clear();
                    managed_import_unread_ = false;
                    if (settings_.collection)
                        ++corpus_asks_;
                }
                log_info(std::string("managed: an administrator ") + (follow ? "follows" : "stops following") +
                    " the configuration of the master");
            }
            reply["ok"] = true;
        }
        else if (type == "former_folders_clear")
        {
            // The folders of the policy of an earlier delivery go (D20): the accounts that saved none read their
            // profile from then on.
            strict_object o(request, "request", 1);
            o.choice("type", {"former_folders_clear"});
            o.done();
            {
                std::lock_guard<std::mutex> lock(m_);
                settings_.former = json();
                settings_changed_ = true;
                reply["ok"] = settings_.save(join_path(folder_, "settings.json"));
            }
            log_info("folders: an administrator forgot the folders of the former policy");
            // The collection reads the folders of now at once, the pass under way ending (0.11.0).
            ++corpus_asks_;
            wake_roles();
        }
        else if (type.compare(0, 7, "master_") == 0 || type.compare(0, 8, "student_") == 0)
        {
            static const std::set<std::string> known = {"master_create", "master_accept", "master_decline",
                "master_exclude", "master_readmit", "master_pause", "master_resume", "master_dissolve",
                "master_export", "master_purge", "master_version", "master_assign", "master_destroy", "master_key",
                "master_teacher", "master_become", "master_relinquish", "master_pin", "student_join", "student_leave",
                "student_computer", "student_datasets_purge", "master_student_setup"};
            if (!known.count(type))
                throw schema_error("unknown request " + type);
            reply = role_request(type, request, rights, pipe);
        }
        else if (type == "distillation_start")
        {
            reply = distillation_start(request, rights);
        }
        else if (type == "distillation_stop")
        {
            strict_object o(request, "request", 1);
            o.choice("type", {"distillation_stop"});
            o.done();
            distillation_stop_ = true;
            reply["ok"] = true;
        }
        else if (type == "distillation_clear")
        {
            // The dialogues a generation wrote, erased while none runs with the area that holds them and their pairs
            // of preference (D18): a session created keeps its shares.
            strict_object o(request, "request", 1);
            o.choice("type", {"distillation_clear"});
            o.done();
            /*
                Marked as a generation under way while the files go, outside the lock that the loop of the protection
                takes every half second (0.10.0): no generation starts meanwhile, and neither a stop nor an
                uninstallation releases the workspace under it.
            */
            {
                std::lock_guard<std::mutex> lock(distillation_m_);
                if (distillation_running_)
                    throw std::runtime_error("a generation of dialogues is under way: stop it first");
                if (uninstalling_ || service_stops_)
                    throw std::runtime_error("the component stops");
                if (!ws_ || !journal_)
                    throw std::runtime_error("the workspace of the component is not open");
                distillation_running_ = true;
            }
            struct cleared
            {
                training_service& s;
                ~cleared()
                {
                    std::lock_guard<std::mutex> lock(s.distillation_m_);
                    s.distillation_running_ = false;
                }
            } ends{*this};
            dialogue_store store(*ws_, *journal_, store_seal, store_open);
            store.clear();
            {
                std::lock_guard<std::mutex> lock(distillation_m_);
                distillation_ = json::object();
                distillation_["held"] = 0ll;
                distillation_["generated"] = 0ll;
            }
            log_info("distillation: the dialogues were erased");
            reply["ok"] = true;
        }
        else if (type == "selftest")
        {
            const admin_operation operation(admin_operations_);
            reply = selftest();
        }
        else if (type == "update_apply")
        {
            // The installation of the update staged, the version the administrator confirmed.
            strict_object o(request, "request", 2);
            o.choice("type", {"update_apply"});
            const std::string version = o.token("version", 32, ".");
            o.done();
            if (!updater_)
                throw std::runtime_error("the updates are not read yet");
            if (installer_runs())
                throw std::runtime_error("an installation of the component is under way");
            std::string why;
            if (!updater_->apply(version, why))
                throw std::runtime_error(why);
            log_info("update: the installer of version " + version + " starts");
            reply["ok"] = true;
        }
        else if (type == "update_download")
        {
            // The download of the version the feed announces over a metered connection, which the administrator
            // confirmed: no check downloads on its own while the connection is metered.
            strict_object o(request, "request", 2);
            o.choice("type", {"update_download"});
            const std::string version = o.token("version", 32, ".");
            o.done();
            if (!updater_)
                throw std::runtime_error("the updates are not read yet");
            if (updater_->status()["available"].as_string() != version)
                throw std::runtime_error("the feed no longer announces version " + version);
            if (!updater_->check_async(true))
                throw std::runtime_error("a check of the updates is under way: try again in a moment");
            log_info("update: the download of version " + version + " starts, asked by an administrator");
            reply["ok"] = true;
        }
        else if (type == "uninstall")
        {
            strict_object o(request, "request", 2);
            o.choice("type", {"uninstall"});
            o.done();
            reply = uninstall_purge();
        }
        else
        {
            throw schema_error("unknown request " + type);
        }
        // The roles take the change at once rather than at their next look (0.10.0).
        wake_roles();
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

        // The worker: it loads the engine the service would start it with, writes in the workspace, nowhere else, and
        // connects nowhere.
        {
            win::job j;
            win::worker_desktop desktop;
            json w = json::object();
            error.clear();
            std::string variant;
            {
                std::lock_guard<std::mutex> lock(m_);
                variant = choose_engine();
            }
            w["engine_asked"] = variant;
            HANDLE token = variant.empty() ? nullptr : win::worker_token(error);
            if (variant.empty())
                error = "no engine of the worker runs on this computer";
            win::confined_process p;
            if (token && j.limit(1ull << 30, 1, error) &&
                win::start_confined(token, widen(worker_path), L"--engine " + widen(variant), desktop.name(), j, p,
                    error))
            {
                channel ch = handle_channel(p.from_child, p.to_child, data_frame_bytes);
                // A worker that does not answer within a minute ends, and the test with it (0.10.0).
                const watchdog guard(j, 60);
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
                    if (m["type"].as_string() == "engine")
                        w["engine"] = m;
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
                // A collector that does not answer within a minute ends, and the test with it (0.10.0).
                const watchdog guard(j, 60);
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

    // The state told to the service manager, from any thread; nothing follows the final state.
    std::mutex status_m;
    bool reported_stopped = false;

    void report(DWORD state, DWORD code = NO_ERROR)
    {
        std::lock_guard<std::mutex> lock(status_m);
        static DWORD checkpoint = 1;
        if (reported_stopped) return;
        if (state == SERVICE_STOPPED) reported_stopped = true;
        SERVICE_STATUS s = {};
        s.dwServiceType = SERVICE_WIN32_OWN_PROCESS;
        s.dwCurrentState = state;
        // The end of a session of Windows comes as the preshutdown, whose wait the installer sets (30 s).
        s.dwControlsAccepted = state == SERVICE_RUNNING
            ? SERVICE_ACCEPT_STOP | SERVICE_ACCEPT_PRESHUTDOWN | SERVICE_ACCEPT_SESSIONCHANGE |
                SERVICE_ACCEPT_POWEREVENT
            : 0;
        s.dwWin32ExitCode = code;
        const bool settled = state == SERVICE_RUNNING || state == SERVICE_STOPPED;
        s.dwWaitHint = settled ? 0 : 10000;
        s.dwCheckPoint = settled ? 0 : checkpoint++;
        SetServiceStatus(status_handle, &s);
    }

    /*
        Tells the service manager every two seconds that the stop goes on, until the service stopped: the worker
        has ten seconds to end, a request to the relay or to Albireo the bounds of its connection, and the manager
        then waits rather than take the service for one that does not answer.
    */
    void report_stop_progress()
    {
        static std::atomic<bool> started(false);
        if (started.exchange(true)) return;
        try
        {
            /*
                The stop reports its progress every two seconds, two minutes and a half at most (0.10.0): a stop held
                beyond by a request that does not end reports the service stopped and ends the process, every file
                of the component being written whole or not at all, so that neither the manager of the services nor
                an installer waits without end.
            */
            std::thread([] {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(150);
                for (;;)
                {
                    std::this_thread::sleep_for(std::chrono::seconds(2));
                    {
                        std::lock_guard<std::mutex> lock(status_m);
                        if (reported_stopped) return;
                    }
                    if (std::chrono::steady_clock::now() >= deadline)
                    {
                        /*
                            Reported without an error (0.10.0): the manager of the services restarts a service that
                            stops with one, whose administrator asked for its stop.
                        */
                        log_error("service: the stop did not end within two minutes and a half; the process ends");
                        report(SERVICE_STOPPED, NO_ERROR);
                        TerminateProcess(GetCurrentProcess(), 1);
                    }
                    report(SERVICE_STOP_PENDING);
                }
            }).detach();
        }
        catch (const std::system_error&)
        {
        }
    }

    DWORD WINAPI control(DWORD code, DWORD event, LPVOID data, LPVOID)
    {
        if (code == SERVICE_CONTROL_STOP || code == SERVICE_CONTROL_PRESHUTDOWN || code == SERVICE_CONTROL_SHUTDOWN)
        {
            report(SERVICE_STOP_PENDING);
            stopping = true;
            SetEvent(stop_event);
            // The requests under way end at once, those of the start of the service included (0.10.0).
            http_cancel_all("the service stops");
            report_stop_progress();
            return NO_ERROR;
        }
        if (code == SERVICE_CONTROL_SESSIONCHANGE)
        {
            // Someone at a session: its agent may not run yet, the cap goes down at once.
            training_service* service = active_service.load();
            if ((event == WTS_CONSOLE_CONNECT || event == WTS_REMOTE_CONNECT || event == WTS_SESSION_LOGON ||
                    event == WTS_SESSION_UNLOCK) && service)
                service->session_event();
            // A session locked, logged off or disconnected ends its period of administration (0.10.0).
            if ((event == WTS_SESSION_LOCK || event == WTS_SESSION_LOGOFF || event == WTS_CONSOLE_DISCONNECT ||
                    event == WTS_REMOTE_DISCONNECT) && service && data)
                service->session_left(static_cast<const WTSSESSION_NOTIFICATION*>(data)->dwSessionId);
            return NO_ERROR;
        }
        if (code == SERVICE_CONTROL_POWEREVENT)
        {
            // A resume, which a start of the computer under the fast startup of Windows is too: an update staged
            // installs then.
            training_service* service = active_service.load();
            if (event == PBT_APMRESUMEAUTOMATIC && service)
                service->resume_event();
            return NO_ERROR;
        }
        return code == SERVICE_CONTROL_INTERROGATE ? NO_ERROR : ERROR_CALL_NOT_IMPLEMENTED;
    }

    void WINAPI service_main(DWORD argc, LPWSTR* argv)
    {
        status_handle = RegisterServiceCtrlHandlerExW(service_name, control, nullptr);
        if (!status_handle) return;
        report(SERVICE_START_PENDING);
        training_service* service = new training_service();
        // The arguments of the start, after the name of the service: an installer gives --after-setup, which counts
        // while an installer of the component runs alone, an administrator being able to start the service too.
        for (DWORD i = 1; i < argc; ++i)
            if (argv[i] && std::wstring(argv[i]) == L"--after-setup" && win::setup_running())
                service->started_by_setup();
        active_service = service;
        /*
            Once the service is reported stopped, the process ends at once (0.10.0): the threads a stop leaves (a
            connection of a pipe, a request to Albireo) never meet the state of the program as its end destroys it.
        */
        if (!service->secure())
        {
            service->run(stopping);
            report(SERVICE_STOPPED, ERROR_ACCESS_DENIED);
            TerminateProcess(GetCurrentProcess(), 0);
            return;
        }
        report(SERVICE_RUNNING);
        service->run(stopping);
        report(SERVICE_STOPPED);
        TerminateProcess(GetCurrentProcess(), 0);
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
    // The libraries it loads by their name come from System32 alone, those it imports that Windows does not load from
    // there by itself included, which a build of MinGW loads at their first call (CMakeLists.txt).
    SetDllDirectoryW(L"");
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32);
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
        // Run by hand, elevated: the data folder must be one the installation made, which SYSTEM and the
        // administrators alone change, held while the test runs; nothing is made otherwise.
        const HANDLE held = win::hold_admin_only_folder(data_folder());
        if (held == INVALID_HANDLE_VALUE)
        {
            json refused = json::object();
            refused["error"] = "the data folder " + data_folder() + " is not one that SYSTEM and the administrators "
                "alone change: install the component first";
            std::printf("%s\n", refused.dump().c_str());
            return 1;
        }
        int code = 1;
        {
            training_service s;
            std::printf("%s\n", s.selftest().dump().c_str());
            code = s.secure() ? 0 : 1;
        }
        CloseHandle(held);
        return code;
    }
    if (mode == L"--migrate-state")
    {
        /*
            The installer of an update brings the journal of the state to the version of this program before the
            service starts (migrate_journal()). It runs this program elevated, with its own environment, which its
            account shares with its unelevated programs: the data folder comes from Windows (data_folder()), nothing
            is made, and the data folder and its folder state must be folders that SYSTEM and the administrators alone
            change, held from their check to the end of the migration. The report goes to the standard output on one
            line, 0 once the journal is of this version, 1 otherwise, the former journal then left as it was.
        */
        const std::string folder = data_folder();
        const std::string state = join_path(folder, "state");
        json report = json::object();
        int code = 1;
        const HANDLE held_data = win::hold_admin_only_folder(folder);
        const HANDLE held_state = held_data == INVALID_HANDLE_VALUE ? INVALID_HANDLE_VALUE :
            win::hold_admin_only_folder(state);
        if (held_state == INVALID_HANDLE_VALUE)
            report["error"] = "the data folder " + folder + " or its folder state is not one that SYSTEM and the "
                "administrators alone change";
        else
        {
            try
            {
                report = migrate_journal(join_path(state, "training.db"));
                code = 0;
            }
            catch (const std::exception& e)
            {
                report["error"] = std::string(e.what());
            }
        }
        if (held_state != INVALID_HANDLE_VALUE)
            CloseHandle(held_state);
        if (held_data != INVALID_HANDLE_VALUE)
            CloseHandle(held_data);
        std::printf("%s\n", report.dump().c_str());
        std::fflush(stdout);
        return code;
    }
    wchar_t name[] = L"AlbireoTraining";
    SERVICE_TABLE_ENTRYW table[] = {{name, service_main}, {nullptr, nullptr}};
    return StartServiceCtrlDispatcherW(table) ? 0 : 1;
}

#endif
