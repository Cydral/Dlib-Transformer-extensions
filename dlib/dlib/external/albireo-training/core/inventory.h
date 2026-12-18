// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_INVENTORY_H_
#define ALBIREO_TRAINING_CORE_INVENTORY_H_

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>
#include "policy.h"

/*
    The inventory of the documents (section 6, step 1): a walk of the allowed locations on the
    attributes of the files alone, without opening any of them. Links, junctions and mount
    points are never followed, hidden and system folders are never entered, and a file that is
    hidden, system, encrypted, on demand or a link is set aside with its reason. A name that
    begins with a dot is hidden on every system, Windows included.
*/

namespace albireo
{
namespace training
{
    // Thrown by the visitor of a walk or by the reader of an inventory to stop it at once: the documents decided
    // so far keep their decision, and a walk stopped removes no document for not being listed (corpus_builder).
    class inventory_stopped : public std::runtime_error
    {
    public:
        explicit inventory_stopped(const std::string& what) : std::runtime_error(what) {}
    };

    // What the walk knows of a file without opening it.
    struct file_facts
    {
        std::string path;          // UTF-8, as the walk reached it
        uint64_t size = 0;
        int64_t modified = 0;      // seconds since 1970, UTC
        bool hidden = false;
        bool system = false;
        bool encrypted = false;
        bool on_demand = false;    // offline, or recalled on open or on data access
        bool link = false;         // symbolic link or other reparse point
        // Where the walk reached it (0.15.0): the rank of its root among those of the scope, and the walk of the
        // inventory, numbered from 0 by a walker of several walks (the folders of the computer, then the import
        // folder), so that an inventory resumes after the last file it listed.
        size_t root = 0;
        unsigned walk = 0;
    };

    // The family of the extension of path ("word", "pdf", "code"...), or "" when it has none.
    std::string family_of(const std::string& path);

    // The extension of path, without its dot and in lower case.
    std::string extension_of(const std::string& path);

    // Whether the extension names a vault, a key, a certificate or a mailbox, which no setting admits.
    bool sensitive_extension(const std::string& extension);

    /*!
        ensures
            - Returns "" when the policy admits the file, else the reason: "link", "on_demand",
              "hidden", "system", "encrypted", "sensitive", "extension", "type" (no family),
              "family", "empty", "too_large" or "too_old".
            - now is the current time in seconds since 1970.
    !*/
    std::string admit_file(const file_facts& f, const effective_policy& policy, int64_t now);

    struct inventory_scope
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                Where a walk goes. roots are the folders walked, the included folders of the
                policy or the fixed drives; excluded holds the folders the component never
                enters (the system, the programs, the profiles of the other accounts, AppData,
                the recycle bin, the folders of Albireo, of Pseudalis and of the workspace) and
                the excluded folders of the policy. On Windows the paths compare without case.
        !*/
        std::vector<std::string> roots;
        std::vector<std::string> excluded;
        size_t max_depth = 64;
        size_t max_files = 2000000;
        /*
            Where a walk resumes (0.15.0): the rank in roots of the root of the last file a walk listed, and the path
            of that file, "" for none. The walk lists then only what follows that file in its order: the roots before
            that rank are not walked, though each still tells whether it reads nothing (refused_ranks), and within
            that root the folders and files whose names come before the path are passed by.
        */
        size_t resume_root = 0;
        std::string resume_path;
    };

    struct inventory_counts
    {
        size_t folders = 0;
        size_t files = 0;
        size_t admitted = 0;
        size_t refused_folders = 0;   // excluded, hidden, system or links
        size_t refused_roots = 0;     // roots missing, links, reached through a link or on a drive that is not fixed
        // The ranks in scope.roots of those roots and of the roots an exclusion covers (0.14.0), the first 256.
        std::vector<size_t> refused_ranks;
    };

    /*!
        ensures
            - Walks the roots of scope depth first, in the order of the names, and calls visit
              for every regular file reached with its facts, the rank of its root, and the reason
              admit_file() gives; from scope.resume_root and after scope.resume_path when they
              name the last file of a walk (0.15.0), which a path outside that root does not.
            - Never opens a file, never follows a link and never enters an excluded, hidden or
              system folder or one beyond max_depth; stops after max_files files or when visit
              returns false.
            - Returns the counts of the walk.
    !*/
    inventory_counts walk_inventory(const inventory_scope& scope, const effective_policy& policy, int64_t now,
        const std::function<bool(const file_facts&, const std::string& reason)>& visit);

    // Whether path is folder or lies inside it (case folded on Windows, separators unified).
    bool path_within(const std::string& path, const std::string& folder);

    /*!
        ensures
            - Returns whether a folder of path has the shape of a short name (8.3) of Windows, a "~" followed by a
              digit, which a long name rarely holds (D20).
    !*/
    bool holds_short_name(const std::string& path);

    /*!
        ensures
            - Returns whether folder, which may keep short names that no one wrote out, may be root, lie within it or
              hold it (D20): their folders compared from the drive on as path_within() compares them, a folder of
              folder with the shape of a short name matching any. An exclusion that may meet a root of an inventory
              so leaves the whole root unread rather than missing the documents it names.
    !*/
    bool may_meet(const std::string& folder, const std::string& root);

#if defined(_WIN32)
    /*!
        ensures
            - Returns whether the folder or the file of handle, which Windows opened for path (the full path of a
              folder or a file of a drive), is the very one named (D20): its normalized name, after any junction or
              link among its folders and with the long name of each of them, is the device of its drive followed by
              the rest of the path, compared without regard to case. A short name (8.3) in path therefore refuses
              it. It reads the device of the drive (QueryDosDeviceW) and the name in the namespace of the system,
              which a confined process reads as well.
    !*/
    bool opened_as_named(void* handle, const std::string& path);

    /*!
        ensures
            - Returns path (the full path of a folder of a drive) with the long name of each of its folders, as
              Windows lists each in its parent from the root of the drive down (D20), so that a folder an account
              names through a short name (8.3) is matched against the long names an inventory meets; from a folder
              that is missing, is a link or a junction, which is never entered, holds a wildcard or cannot be
              listed, the rest of the path as named. *unlisted, when given, says whether a folder could not be
              listed for another reason than a missing name, which hides the long names below it. The collector
              calls it under the token of the account (collector_client::long_paths()), never the service: the
              account learns no name it could not list itself.
    !*/
    std::string long_path(const std::string& path, bool* unlisted = nullptr);
#endif
}
}

#endif // ALBIREO_TRAINING_CORE_INVENTORY_H_
