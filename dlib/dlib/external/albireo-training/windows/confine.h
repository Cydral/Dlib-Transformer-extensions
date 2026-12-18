// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_CONFINE_H_
#define ALBIREO_TRAINING_WINDOWS_CONFINE_H_

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstdint>
#include <string>
#include <vector>

/*
    The confinement of the processes that touch documents (section 7 of the specification):
        - the collector runs under the token of the account whose documents it reads, without
          privilege, the administrators denied, with a low integrity and restricted for writing:
          a write passes only when the logon SID of the session or RESTRICTED is granted it, as the
          window station and the desktop of the session are, never a file of the account, while
          reading follows the rights of the account;
        - the worker runs under the token of LocalService, without privilege and with a low
          integrity, on a window station and a desktop of its own: it reaches neither the profiles
          nor the documents of the accounts, whose folders grant neither Users nor LocalService, and
          writes only into the workspace, which grants LocalService and the low integrity, and into
          what grants the low integrity, as its own profile may. It still reads what grants Users,
          Authenticated Users, Everyone, SERVICE or LocalService their reading: the folders of the
          programs, of the data of the computer and of the public profile, the files that other
          services under LocalService keep, and the folders made at the root of a volume, which
          inherit the reading of Users. A computer that joins sessions keeps there no document that
          only some accounts may read;
        - each runs alone in a job without child process, killed when the job closes, with a
          memory bound and a hard cap of the processor, at a low priority with EcoQoS, without
          console;
        - persistent filters of the Windows Filtering Platform block the connections and the
          incoming connections of their programs, whoever starts them, in a sublayer of the
          highest weight, their action final.
    What the filters do not cover: the names that the DNS Client service resolves for a process,
    the shares that the redirector of the system opens, and the volumes without permissions (FAT,
    exFAT) a process could write to. The component therefore reads and writes no path that the
    service did not check, and places its workspace on a local volume that keeps permissions; the
    containers of applications (AppContainer) that would close these channels for a compromised
    collector are the direction of a later release.
    Every function returns false with the reason in error when Windows refuses a step: the service
    then starts nothing.
*/

namespace albireo
{
namespace training
{
namespace win
{
    class job
    {
    public:
        job();
        ~job();
        job(const job&) = delete;
        job& operator=(const job&) = delete;

        bool ok() const { return h_ != nullptr; }
        HANDLE handle() const { return h_; }

        // Bounds the memory of each process and the number of processes; kills them all on close.
        bool limit(uint64_t memory_bytes, unsigned processes, std::string& error);
        // Hard cap of the processor time of the job, in percent of all the processors, 1 to 100.
        bool set_cpu_cap(int percent, std::string& error);
        // Processor time of every process the job held, in units of 100 ns.
        uint64_t cpu_time() const;
        bool assign(HANDLE process, std::string& error);
        void terminate(UINT code);
        // Whether a process of the job still runs.
        bool running() const;
        // Whether the job holds no process; false when the system cannot tell.
        bool idle() const;
        // The identifiers of the processes the job holds, 64 at most.
        std::vector<unsigned long> process_ids() const;

    private:
        HANDLE h_ = nullptr;
    };

    // The token of the account of a session, ready for the collector; nullptr with error otherwise.
    HANDLE collector_token(DWORD session_id, std::string& error);

    // The token of LocalService, ready for the worker; nullptr with error otherwise.
    HANDLE worker_token(std::string& error);

    struct confined_process
    {
        HANDLE process = nullptr;
        DWORD pid = 0;
        HANDLE to_child = nullptr;     // its standard input
        HANDLE from_child = nullptr;   // its standard output
        bool alive() const;
        DWORD exit_code() const;       // STILL_ACTIVE while it runs
        void close();
    };

    class worker_desktop
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A window station and a desktop of the service, granted to LocalService with a low
                label, on which the worker starts: the window station of session 0 grants
                LocalService nothing, and a process that loads the interface libraries of Windows
                without a desktop it may open dies at its start.
        !*/
    public:
        worker_desktop();
        ~worker_desktop();
        worker_desktop(const worker_desktop&) = delete;
        worker_desktop& operator=(const worker_desktop&) = delete;
        // "station\\desktop", empty when Windows refused one of them.
        const std::wstring& name() const { return name_; }

    private:
        HWINSTA station_ = nullptr;
        HDESK desktop_ = nullptr;
        std::wstring name_;
    };

    /*!
        ensures
            - Starts program with args under token on the desktop desktop_name ("winsta0\\default"
              for the collector of a session, worker_desktop::name() for the worker), suspended,
              without console and inheriting its two pipes only, assigns it to j, lowers its
              priority and sets EcoQoS, then lets it run.
    !*/
    bool start_confined(HANDLE token, const std::wstring& program, const std::wstring& args,
        const std::wstring& desktop_name, job& j, confined_process& out, std::string& error);

    /*!
        ensures
            - block_network() adds, once, the persistent filters that block every connection and
              every incoming connection of program, by its identity for the filtering platform, in
              a sublayer of the component; unblock_network() removes them, and remove_sublayer()
              the sublayer once no filter remains in it.
    !*/
    bool block_network(const std::wstring& program, std::string& error);
    bool unblock_network(const std::wstring& program, std::string& error);
    bool remove_sublayer(std::string& error);

    // The low integrity label and the access of LocalService on the workspace folder.
    bool prepare_workspace_acl(const std::wstring& folder, std::string& error);
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_CONFINE_H_
