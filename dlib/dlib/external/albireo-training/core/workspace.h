// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_WORKSPACE_H_
#define ALBIREO_TRAINING_CORE_WORKSPACE_H_

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "journal.h"

/*
    The workspace: the only folder where the component writes. The component creates it itself,
    new or empty, and marks it with a file .albireo-training that carries the identifier of the
    installation, written whole under a temporary name before it takes its own; a folder without
    this marker is never taken for a workspace.

    Every file enters the registry of the journal before it exists, under its final name and
    the temporary name it is written under; it is written, reaches the disk, takes its name, and
    only then is complete. The purge of a session walks the registry, never the disk: each file
    is opened within the workspace, one folder after the other from the root and without
    following any link, then removed through what was opened. A file the registry does not know
    is never removed; the purge reports it.
*/

namespace albireo
{
namespace training
{

    class workspace_error : public std::runtime_error
    {
    public:
        explicit workspace_error(const std::string& what) : std::runtime_error(what) {}
    };

    // The folders of a workspace; a session owns <folder>/<session>/ in each of the first four.
    const std::vector<std::string>& workspace_folders();   // corpus, tokens, models, traces, exchange, logs

    /*!
        ensures
            - Returns whether path is a relative path of the workspace: names of letters, digits,
              '.', '-' and '_' separated by '/', none empty, none starting with a dot, at most 8
              of them, the first one a folder of workspace_folders().
    !*/
    bool valid_relative_path(const std::string& path);

    struct purge_report
    {
        size_t removed = 0;                 // files removed
        size_t missing = 0;                 // entries whose file was not there
        std::vector<std::string> refused;   // entries that led to no regular file within the workspace
        std::vector<std::string> foreign;   // files of the folders of the session that no entry names
        size_t folders_removed = 0;
    };

    struct settle_report
    {
        size_t removed = 0;                 // entries a crash left incomplete, removed with what they wrote
        std::vector<std::string> kept;      // such entries whose files cannot be removed now
    };

    class workspace
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                An open workspace, its registry kept by a journal, its writings bounded by a
                budget of bytes.
        !*/
    public:
        // Creates the folder root, which must not exist or be an empty folder, and its marker.
        static void create(const std::string& root, const std::string& installation_id);

        /*!
            ensures
                - Settles the marker of the folder root that a crash left unfinished: its temporary copies go,
                  and when the folder holds nothing else, a missing marker, or one that is not 32 hexadecimal
                  digits and an end of line (empty, cut short, zeros), is written again with create(), which
                  also makes a folder root that does not exist. A whole marker of another installation, or a
                  folder that holds any other name, stays as it is, for the constructor to refuse.
                - Throws workspace_error when the marker cannot be written again.
        !*/
        static void settle_marker(const std::string& root, const std::string& installation_id);

        // Opens a workspace; throws workspace_error when its marker is missing or names another
        // installation, or when root is a link.
        workspace(const std::string& root, const std::string& installation_id, journal& j, long long budget);
        ~workspace();
        workspace(const workspace&) = delete;
        workspace& operator=(const workspace&) = delete;

        /*!
            ensures
                - Writes data as the file path of the workspace, for session: the file is entered,
                  written under its temporary name, flushed to the disk, renamed and completed.
                - Throws workspace_error when the path is invalid or entered already, or when the
                  budget cannot hold the data.
        !*/
        void write_file(const std::string& session, const std::string& path, const std::string& data);

        // Reads a complete file of the registry and checks its SHA-256; throws workspace_error.
        std::string read_file(const std::string& path, long long max_bytes);

        // Removes one file of the registry, as the purge does.
        void remove_file(const std::string& path);

        // Removes every file the registry holds for session, then its empty folders.
        purge_report purge(const std::string& session);

        // The files of the folders of a session, and of the root, that no entry names.
        std::vector<std::string> foreign_files(const std::string& session);

        /*!
            ensures
                - Removes each entry of the registry that a crash left incomplete, with its temporary file, and its
                  final name when that holds what the entry planned, as remove_file() does: no caller holds a file
                  whose write_file() never returned, and a writer that writes the same path again finds it free.
                - Returns what was removed and the entries whose files cannot be removed now, which stay.
                - Called once the workspace is open, before any writing.
        !*/
        settle_report settle();

        long long budget() const { return budget_; }
        long long used() { return j_.registered_bytes(); }
        const std::string& root() const { return root_; }

    private:
        std::string root_;
        journal& j_;
        long long budget_;
        long long root_handle_ = -1;    // a descriptor, or a HANDLE on Windows
    };

}
}

#endif // ALBIREO_TRAINING_CORE_WORKSPACE_H_
