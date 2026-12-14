// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_WINDOWS_SETUP_ACTIONS_H_
#define ALBIREO_WINDOWS_SETUP_ACTIONS_H_

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../common/json.h"

namespace albireo
{
namespace setup
{

    /*
        The operations of the installer, each one usable by the wizard, by the silent
        update the service starts, and by the uninstaller.  Paths are UTF-8.
    */

    const char* const service_name = "Albireo";

    struct install_options
    {
        std::string program_dir;      // C:\Program Files\Albireo by default
        std::string data_dir;         // C:\ProgramData\Albireo by default
        std::string models_dir;       // empty: <data>\models
        bool autostart = true;        // the tray at the sign in of every user
        bool desktop_shortcut = false;
        bool trust_certificate = true;
        bool offline = false;         // no Internet access: nothing is fetched, files are imported
        int port = 8443;
    };

    // Folders of the machine.
    std::string default_program_dir();
    std::string default_models_dir();

    /*
        Why a folder cannot receive the programs (program true) or the models: the key of the text that
        says it (strings.cpp, with {d} for the folder), or an empty string when it can.  The folder must
        be on a local drive that answers (folder_drive_unavailable) and keeps permissions, NTFS or ReFS
        (folder_no_permissions), below its root, and neither a folder of Windows or of the users nor one
        that holds them; the models folder may lie inside them, the folder of the programs may not.  The
        links on its path must belong to SYSTEM or the administrators, and no other account may rename a
        folder on the path of the programs (folder_parent_unsafe), the root of its drive included, which
        then lets other accounts delete or rename what it holds (folder_root_unsafe).  An existing
        folder of the programs must be empty or hold an installation of Albireo; an existing models
        folder must belong to SYSTEM or the administrators, or be empty, and hold nothing of another
        account.  The models folder lies apart from the folder of the programs program_dir, when given
        (folder_overlap): an update replaces what that folder holds.
    */
    std::string folder_problem(const std::string& dir, bool program, const std::string& program_dir = std::string());

    /*
        Why a folder cannot hold the data (the settings, the database, the logs, the
        certificates and, by default, the models): the key of the text that says it, or an
        empty string when it can.  The folder must be on a local fixed drive that answers and
        keeps permissions, below its root, outside the folder of Windows and the folders of
        the users, holding none of them, and apart from the folder of the programs
        program_dir; no other account may rename a folder on its path, the root of its drive
        included.  An existing folder must be empty, or hold the data of an earlier
        installation (settings.json, albireo.db) and belong to SYSTEM or the administrators.
    */
    std::string data_folder_problem(const std::string& dir, const std::string& program_dir);

    /*
        The problem of a folder of the programs or of the data whose path another account may
        change, checked again once the installer made the folders: folder_root_unsafe,
        folder_parent_unsafe, or an empty string.  A folder made on the path by another account
        between the choice of the folders and their creation shows there.
    */
    std::string movable_folder_problem(const std::string& dir);

    /*
        The marks of the text of a problem of folder_problem() or data_folder_problem() for
        dir: {d}, the folder, and as the problem needs them {p}, the folder on its path that
        other accounts may rename (folder_parent_unsafe), {r}, the root of its drive
        (folder_root_unsafe), and {fs}, the file system of its drive (folder_no_permissions).
    */
    std::vector<std::pair<std::string, std::string>> folder_problem_marks(const std::string& problem,
        const std::string& dir);

    /*
        Makes the missing folders on the path of dir, below the folder that exists, with
        the permissions of secure_folder(), so that no other account may rename them and
        put a folder of its own in the place of dir.
    */
    bool secure_parents(const std::string& dir, std::string& error);

    /*
        The folders of an installation recorded in HKLM\Software\Albireo, which only the
        administrators change: the data folder, which every program reads first
        (data_dir()), and a models folder chosen outside the data folder, with whether it
        was new or empty when chosen, which the uninstaller then removes whole.
        recorded_data_dir() is empty without a record; default_data_dir() is the folder of
        the data without a choice, %ProgramData%\Albireo.  forget_folders() deletes the record.
    */
    std::string recorded_data_dir();
    std::string default_data_dir();
    bool record_data_dir(const std::string& dir, std::string& error);
    void record_models_dir(const std::string& dir, bool owned);
    bool models_dir_owned(const std::string& dir);
    void forget_folders();

    /*
        Whether the uninstaller may remove a folder whole: a folder on a local drive, below
        its root, that is neither a folder of Windows or of the users nor one that holds
        them.
    */
    bool removable_folder(const std::string& dir);

    /*
        The model files the service recorded in its database (albireo.db of the data folder)
        that lie in folder, with the files of their downloads and imports in progress.
    */
    std::vector<std::string> recorded_model_files(const std::string& folder);

    /*
        The ports at which the service served the web application: the port of the settings
        (settings.json of data_folder, 8443 without one) and those its database recorded
        (albireo.db: server_port, served_ports).
    */
    std::set<int> served_ports(const std::string& data_folder);

    struct browser_storage_removal
    {
        // The folders deleted, and the browsers that keep folders, as "Microsoft Edge (account)".
        size_t removed = 0;
        std::vector<std::string> kept;
    };

    /*
        Deletes the storage that the browsers of every account of this computer keep for the
        web application (common/browser_storage.h): its discussions, projects, documents,
        images and settings, at the ports given and at those the storage of a profile marks as
        its own, for that profile.  Each folder goes through remove_tree_link_free() from the
        folder of the account, never through a link, and moves first within the folder of its
        profile, which a browser that still holds one of its files open refuses: busy, given
        the browsers that hold such folders, returns whether to try them again, as the wizard
        asks the user once these browsers are closed.  Nothing waits for the restart of
        Windows, the folders of an account being its own to change until then: what stays is
        named in kept and in the log.
    */
    browser_storage_removal remove_browser_storage(const std::set<int>& ports,
        const std::function<bool(const std::vector<std::string>& busy)>& retry);

    /*
        Deletes the key Software\Albireo, the preferences of the icon, from the registry of the
        account of this program and of the accounts signed in (HKEY_USERS); the registry of an
        account that is not signed in is not loaded for it.
    */
    void remove_user_settings();

    // The installation recorded in the registry: folder and version, empty when none.
    std::string installed_dir();
    std::string installed_version();

    /*
        The options of the installation in place, for a new run of the installer over it:
        its folder, the port, the models folder, the default model and the offline mode
        recorded in settings.json, the start of the tray and the shortcut of the desktop as
        found in the registry and on the desktop.  The defaults without an installation.
    */
    install_options installed_options();

    /*
        Service control; the wait is bounded by timeout_ms.  A service that does not stop
        in time is ended.  service_running() is true for a service in any state but
        stopped.
    */
    bool service_exists();
    bool service_running();
    // Whether the service waits for its deletion, until the programs that hold it close it; error says what to do.
    bool service_marked_for_deletion(std::string& error);
    // Whether the service is disabled, by an administrator for instance.
    bool service_disabled();
    bool stop_service(unsigned timeout_ms, std::string& error);
    bool start_service(std::string& error);
    /*
        The start of the service with Windows: automatic, delayed after the start of the
        system as the installer registers it, or manual, a service stopped from the icon of
        the tray staying stopped until it is started from there again.
    */
    bool set_service_start(bool automatic, std::string& error);
    /*
        Waits until the service runs and its process listens on the port of settings.json,
        which the service rewrites when it falls back on its last port; without the table
        of the sockets, a connection to the port serves.  A service that stops without an
        error code meanwhile counts as started: it stops so for an update it starts, or
        when asked to.  Returns false, with the reason in error, when the service stops
        with an error code or does not listen within timeout_ms.
    */
    bool wait_for_service(unsigned timeout_ms, std::string& error);
    // Writes the last lines of the log of the service (logs\service.log) into the log of the installer.
    void log_service_tail();
    /*
        Registers the service, with the restarts the service manager makes after a failure.
        With keep_start_type, a service in place keeps the start chosen for it (an update);
        otherwise it starts with Windows, after a delay.
    */
    bool register_service(const std::string& program_dir, bool keep_start_type, std::string& error);
    /*
        Turns off the restarts after a failure while the programs are replaced, so that a
        service ended by stop_service() does not start again on the files being copied;
        restore_recovery() and register_service() turn them on again.
    */
    void suspend_recovery();
    void restore_recovery();
    bool remove_service(std::string& error);

    // Asks the trays of this session to close and waits for them; true when one was open.
    bool close_trays(unsigned timeout_ms);

    /*!
        ensures
            - Starts albireo-tray.exe of program_dir with args once in each session where an icon
              of program_dir runs (albireo-tray.exe, whatever an update renamed it to), with the
              rights of the user of that icon: its token, as a primary token, and the
              environment of its user.  The installer of an update that the service started runs
              as SYSTEM, which may start a program in the session of another account; an icon of
              the session of the installer that cannot be started so starts through the shell of
              the desktop (launch_unelevated()).
            - Returns the number of icons started.
    !*/
    int start_icons_in_sessions(const std::string& program_dir, const std::string& args);

    /*
        Waits until no process runs a program of folder, this one aside, for timeout_ms at
        most, then ends those that remain, in every session, and waits for their end: the
        trays of the other users, and the children of the service (the probes and the
        measures of the engines, the restart of the service).  With program, only the
        processes of that file of folder count.  Returns false when one still runs.
    */
    bool end_processes(const std::string& folder, unsigned timeout_ms, const std::string& program = std::string());

    // The version of a program file (its version resource, "1.2.3"), empty without one.
    std::string program_version(const std::string& path);

    // Receives the successive pieces of a file; returns false to stop.
    typedef std::function<bool(const void* data, size_t size)> chunk_writer;

    class staged_files
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The files an installation writes, as one change.  Each new file is
                written beside the file it replaces (name.new) and flushed to the disk;
                commit() then moves each file replaced aside (name.old-<random>) and each
                new file into its place.  rollback() puts the previous files back and
                finish() deletes them; the files in use, such as a program running in
                another session, are deleted at the next restart of Windows.  Destroyed
                before commit(), the set deletes its new files.  The moves are tried again
                for a few seconds, the time a scanner takes to release a file.
        !*/
    public:
        staged_files() = default;
        staged_files(const staged_files&) = delete;
        staged_files& operator=(const staged_files&) = delete;
        ~staged_files();

        // Writes the new content of target, which body gives to the writer it receives.
        bool write(const std::string& target, const std::function<bool(const chunk_writer&)>& body,
            std::string& error);
        // The path of the new file of target, which the caller writes; the file joins the set.
        std::string add(const std::string& target);
        /*
            A file of the installation that the change removes: commit() sets it aside with
            the files replaced, so that rollback() puts it back.  A file that cannot be set
            aside stays, and finish() deletes it, at the next restart of Windows when in use.
        */
        void remove(const std::string& target);
        /*
            Moves the new files into place; on failure, puts every file back and returns
            false, error naming the files that could not be put back, if any.
        */
        bool commit(std::string& error);
        /*
            After commit(): puts the previous files back.  Returns true when every previous
            file is in place again (also without a commit, when commit() put them back), else
            false with the files that stay aside in error.
        */
        bool rollback(std::string& error);
        // After commit(): deletes the previous files.
        void finish();
        // The files the set installs.
        std::vector<std::string> targets() const;

    private:
        struct entry
        {
            std::string target, fresh, aside;
            bool removal = false;
            bool placed = false;
            bool kept = false;   // a removed file that could not be set aside
        };
        bool restore(size_t count, std::string& failed);
        std::vector<entry> entries_;
        bool committed_ = false;
        // The previous files that a failed commit() could not put back.
        std::string unrestored_;
    };

    /*
        Deletes the files an earlier update left aside or unfinished, and the temporary files
        of a write.  A file in use goes at the next restart of Windows, or, with now_only,
        stays for a later call.  Returns the number of files that stay.
    */
    size_t remove_old_files(const std::string& program_dir, bool now_only = false);

    /*
        Adds to the set, as files it removes, the files of the engines, the web application,
        the licenses and the voices that an earlier installation placed in program_dir and
        that the set does not install: commit() sets them aside with the files it replaces,
        rollback() puts them back and finish() deletes them.  The paths compare without case,
        as Windows names its files; the links stay, with what they lead to, and so do the
        files of the models folder of settings.json and of the data folder.
    */
    void stage_stale_files(const std::string& program_dir, staged_files& files);

    // Removes the folders of the engines, the web application, the licenses and the voices that hold nothing.
    void remove_empty_program_folders(const std::string& program_dir);

    // Writes this program into the set, without its payload and its models, as the uninstaller.
    bool stage_uninstaller(const std::string& program_dir, staged_files& files, std::string& error);

    /*
        The models that come with Albireo, which the complete installer carries after its
        program, or beside it when both would reach the size Windows runs
        (common/builtin_models.h): the manifest, with the position of each file in the file
        that holds them, and the size of their files.  The installer without models has none.
    */
    struct builtin_overlay
    {
        std::string file;       // the installer, or the file of its models beside it; empty when that file is missing
        bool beside = false;    // the models lie in a file of their own beside the installer
        uint64_t start = 0;     // position of the overlay in file: in the installer, the size of its program
        uint64_t total = 0;     // bytes of the files of the models
        json manifest;
        // The bytes of the program of the installer, before the models or the reference that follow it.
        uint64_t program = 0;
        // The file of the models beside the installer as the reference of the installer gives it.
        uint64_t beside_size = 0;
        std::string beside_sha256;
        bool present() const { return manifest["models"].size() > 0; }
        // The installer refers to a file of models beside it that is not there, or not the one it describes.
        bool missing() const { return present() && file.empty(); }
    };
    /*!
        ensures
            - Returns the models the installer carries.
            - For an installer followed by its reference to the file of its models
              (common/builtin_models.h), returns those of that file beside it, under the name of
              the installer with the extension .models (builtin_overlay_beside()) or under the name
              of the website (builtin_overlay_published_name()), when its size and the text of its
              manifest are those of the reference; otherwise the models the reference describes,
              without a file (missing()).
            - Returns none for the installer without models.
    !*/
    builtin_overlay read_builtin_overlay(const std::string& installer);
    // The file of the models beside an installer: its name with the extension .models.
    std::string builtin_overlay_beside(const std::string& installer);

    // The address of the file of the models of this version in the folder of the versions of the website.
    std::string builtin_models_address();

    class models_download
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The progress of download_builtin_models(), which a window reads from its own
                thread, and its cancellation.
        !*/
    public:
        // The bytes checked or received so far, and their total.
        std::atomic<uint64_t> done{0};
        std::atomic<uint64_t> total{0};
        // True while the part downloaded earlier is read again into the hash of the file.
        std::atomic<bool> checking{false};
        // Set when the website does not serve the file: an address that answers 404 or 410.
        std::atomic<bool> unpublished{false};

        // Ends the download at once, from any thread: the request in progress is closed, the part
        // downloaded stays for the next download.
        void cancel();
        bool cancelled() const { return cancelled_; }

        // For download_builtin_models(): holds the request in progress, which cancel() closes; false
        // once cancelled.  release() closes the request held.
        bool hold(void* request);
        void release();

    private:
        std::mutex m_;
        std::atomic<bool> cancelled_{false};
        void* request_ = nullptr;
    };

    /*!
        requires
            - o.missing(): o describes the file of the models with beside_size and beside_sha256.
        ensures
            - Downloads that file from address, http or https, into target, through
              target.partial in the same folder: the folder is reached through no link and the
              file opened in it, as link_free_output does, since the installer runs with the
              rights of the administrators in a folder its user changes.
            - A partial file left by an earlier download is read again into the hash of the
              file, then completed from where it stops, with a request of the bytes that follow
              (Range); a server that answers the whole file starts it again.
            - The request goes through the proxy of the user, its automatic configuration
              included, and is bounded in time; a transfer that breaks starts again from where
              it stopped, up to five times without progress.
            - The file takes the name target once its size and its SHA-256 are those of o; a file
              whose hash differs is emptied, for a download from its start.
            - state receives the progress, and its cancellation stops the download.  Returns false
              with the reason in error otherwise ("stopped" once cancelled).
    !*/
    bool download_builtin_models(const builtin_overlay& o, const std::string& address, const std::string& target,
        models_download& state, std::string& error);

    /*
        Writes the models that come with this installer into the set, for the "models"
        folder of program_dir: each file copied and checked against its hash, unless the
        same file is there already; the files of the models that no longer come with
        Albireo removed; the manifest builtin.json, which the service reads at its start,
        placed last.  progress receives the bytes done and the name of the file.
        builtin_bytes_to_copy() gives the bytes these new files take.
    */
    bool stage_builtin_models(const std::string& program_dir, staged_files& files,
        const std::function<void(uint64_t done, uint64_t total, const std::string& file)>& progress,
        std::string& error);
    uint64_t builtin_bytes_to_copy(const std::string& program_dir);

    /*
        The data folder, secured before the installer writes anything in it: SYSTEM and
        the administrators full control, the users read (the tray reads the certificate
        of the authority and the token), and nothing that another account placed there
        (secure_folder()).  A data folder that another account made, or a link of another
        account, is renamed aside first.  The log of the installer starts there.
    */
    bool prepare_data_dir(std::string& error);

    // Merges the options into settings.json, keeping the other settings.
    bool write_settings(const install_options& o, std::string& error);

    /*
        Copies the offline bundle the installer comes with, on a medium, into the import
        folder of the service, which installs it at its start: the catalog next to the
        installer (catalog.json and catalog.json.sig) when its signature is that of
        Albireo, and the models of its "models" folder that this catalog lists, with their
        projectors, each checked against its hash.  progress receives the bytes copied,
        their total and the name of the file.  Returns false, with the reason in error,
        when the bundle cannot be copied whole (an unsigned catalog, too little space, a
        damaged model).
    */
    bool stage_bundle(const std::function<void(uint64_t done, uint64_t total, const std::string& file)>& progress,
        std::string& error);

    /*
        The certificates of the local server, which the service makes and renews under its
        own account (host/certificates.h), so that the key of the server is encrypted for
        LocalSystem and the key of the authority is never written: a new installation
        deletes those found in the data folder, an update keeps them.  The choice of trust
        reaches the service through the settings (trust_authority).  trust_authority() adds
        the authority of the data folder to the trusted roots of the machine once it has
        checked that it is the one Albireo makes; authority_trusted() tells whether the
        trusted roots hold an authority of Albireo; untrust_authority() removes them.
    */
    bool prepare_certificates(bool new_installation, std::string& error);
    bool trust_authority(std::string& error);
    bool authority_trusted();
    void untrust_authority();

    // Registry: the entry of the installed programs and the start of the tray.
    bool register_uninstall(const std::string& program_dir, uint64_t size_bytes, std::string& error);
    void remove_uninstall();
    void set_autostart(const std::string& program_dir, bool on);

    /*
        The values of the entry of the installed programs, saved before an installation
        changes it and written back by restore_uninstall_entry() when the installation fails;
        a snapshot taken without an entry removes the entry.
    */
    struct uninstall_entry
    {
        struct value
        {
            std::wstring name;
            uint32_t type = 0;
            std::vector<uint8_t> data;
        };
        bool present = false;
        std::vector<value> values;
    };
    uninstall_entry save_uninstall_entry();
    void restore_uninstall_entry(const uninstall_entry& entry);

    // Shortcuts of the Start menu and of the desktop.
    void create_shortcuts(const std::string& program_dir, bool desktop);
    void remove_shortcuts();

    /*
        Starts a program with the rights of the user of the desktop, from an elevated
        program, through the shell of the desktop; without one (a remote session, a
        service), the program is not started.
    */
    bool launch_unelevated(const std::string& program, const std::string& args);

    /*
        Removes a folder and its content; a link goes alone, without what it leads to.
        What is in use is renamed aside and deleted at the next restart of Windows.
    */
    void remove_folder(const std::string& path);

    /*
        The list of the files of an installation, kept in its folder: write_file_list()
        adds the files given to those it names already; the first list also names the
        programs, engines, web application, licenses and models that an earlier
        installation left.

        remove_installation() removes the folder of the programs whole, with what the
        programs or the user added there, the installer refusing a folder that holds other
        files: links go alone, without what they lead to, and the folders of keep that lie
        in it stay, with their parents (the models and the data kept for a later
        installation).  A folder that removable_folder() refuses only loses the files the
        list names and the files the programs make there (the files an update set aside or
        left unfinished, the temporary files of a write).  The running uninstaller stays:
        finish_removal() starts, as this program ends, a copy of it in a folder of its own
        of %TEMP%, which waits for the end of this program, deletes the uninstaller and
        what the folder still holds by the same rules, then the folder, and leaves for the
        restart of Windows only what stays in use.  remove_installation() returns false
        when the folder stays, with the folders of keep or the files of a refused folder.

        complete_removal() is that copy, started with /finish-removal; it reads what to do
        from the file its folder holds, which only an administrator writes.
    */
    void write_file_list(const std::string& program_dir, const std::vector<std::string>& files);
    bool remove_installation(const std::string& program_dir, const std::vector<std::string>& keep);
    void finish_removal();
    int complete_removal();

    /*
        The result of the last run of the installer, logs\setup-result.json in the data
        folder, which the tray reads to tell the user of an update that failed out of sight:
        operation "installation" or "update", the version installed or kept, ok, and when it
        failed, the error and whether the previous programs were put back.
    */
    void write_result(const std::string& operation, const std::string& previous, bool ok, bool rolled_back,
        const std::string& error);

    // Log of the installer in the data folder; the lines wait until prepare_data_dir().
    void log(const std::string& line);

    /*
        The lines of the log that still wait for a data folder, which a refused folder or a
        removal of a copy that was not installed never makes, go to albireo-setup.log of
        the temporary folder of the account.
    */
    void flush_log();

    /*
        Takes back the lines this run wrote in the log of the data folder, which then wait
        again for flush_log(): called before a data folder that a failed installation made
        is removed, so that albireo-setup.log of the temporary folder keeps them.
    */
    void detach_log();

}
}

#endif // ALBIREO_WINDOWS_SETUP_ACTIONS_H_
