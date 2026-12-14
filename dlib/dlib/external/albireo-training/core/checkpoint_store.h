// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_CHECKPOINT_STORE_H_
#define ALBIREO_TRAINING_CORE_CHECKPOINT_STORE_H_

#include <functional>
#include <set>
#include <string>
#include <vector>

#include "journal.h"
#include "round.h"
#include "workspace.h"

/*
    The checkpoints of the engines on the disk of the computer. The record, which holds the keys of
    an engine, goes sealed (DPAPI for LocalSystem on Windows) in a file of the folder of the state,
    which SYSTEM and the administrators alone open; the parts, which hold its large values, go in the
    workspace as files of an area of its own (models/<area>/checkpoint-<name>), entered in its
    registry, counted against its budget, read back against their SHA-256 and removed by the purge of
    the area with the rest of what it produced. A part goes sealed by AES-256-GCM under a key of the
    checkpoint that its record keeps, its name and its area as associated data: the worker, which the
    workspace admits, reads nothing of it.
*/

namespace albireo
{
namespace training
{
    class workspace_checkpoint_store : public checkpoint_store
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The checkpoint of one engine: the record in record_path, written in one rename after
                the parts it names, and the parts in the workspace, in an area that no other engine
                shares: the session of a student, an area derived from the session for its master
                (master_area()), so that both roles of a session on one computer keep and purge what
                is theirs alone. load() removes the parts of the area that the record does not name,
                which a checkpoint cut short left behind; erase() removes the record, then every part
                that can go now.
        !*/
    public:
        using sealer = std::function<std::string(const std::string&)>;
        // seal() and open() protect the record; open() throws when it cannot open what seal() wrote. area: 32
        // hexadecimal digits, as a session of the workspace.
        workspace_checkpoint_store(workspace& ws, journal& j, const std::string& area,
            const std::string& record_path, sealer seal, sealer open);
        ~workspace_checkpoint_store();

        bool has_part(const std::string& name) override;
        void put_part(const std::string& name, const std::string& bytes) override;
        std::string get_part(const std::string& name) override;
        void commit(const std::string& record, const std::vector<std::string>& parts) override;
        bool load(std::string& record) override;

        /*
            Removes the record and every part of the session: the engine has nothing left to restore. The record
            goes first, with the key of the parts; a part that another program holds stays in the area, which the
            purge of the area takes again (0.2.0). Throws only when the record cannot be removed.
        */
        void erase();
        // Whether a record waits to be restored.
        bool exists() const;

    private:
        std::string part_path(const std::string& name) const;
        std::vector<std::string> stored_parts();
        // Removes the parts that named does not hold, those that cannot go now left to a later call.
        void remove_unnamed(const std::set<std::string>& named);
        // Reads the record: its parts and the key of its parts; false when there is none.
        bool read_record(std::string& record, std::vector<std::string>& parts, std::string& key);
        // The key of the parts: the one of the record on the disk, or a new one when there is none.
        const std::string& key();

        workspace& ws_;
        journal& j_;
        std::string area_;
        std::string record_path_;
        sealer seal_, open_;
        std::set<std::string> known_;
        std::string key_;
    };

    // The area of the workspace where the master of a session keeps its checkpoint: 32 hexadecimal digits
    // derived from the session, so that a student of the same session on this computer keeps its own.
    std::string master_area(const std::string& session);
}
}

#endif // ALBIREO_TRAINING_CORE_CHECKPOINT_STORE_H_
