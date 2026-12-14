// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "checkpoint_store.h"

#include <sstream>
#include <dlib/serialize.h>

#include "../../albireo/common/platform.h"
#include "../../albireo/host/certificates.h"
#include "keys.h"
#include "schema.h"

namespace albireo
{
namespace training
{
    namespace
    {
        const std::string record_header = "albireo-training checkpoint record";
        // A part holds at most the largest value of an engine: a model of a few billion parameters.
        const long long max_part_bytes = 16LL << 30;
        // The names the engines give their parts: letters, digits and dashes.
        bool part_name(const std::string& name)
        {
            if (name.empty() || name.size() > 160)
                return false;
            for (char c : name)
                if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-'))
                    return false;
            return true;
        }
    }

    std::string master_area(const std::string& session)
    {
        return to_hex(sha256("albireo-training master area|" + session)).substr(0, 32);
    }

    workspace_checkpoint_store::workspace_checkpoint_store(workspace& ws, journal& j, const std::string& area,
        const std::string& record_path, sealer seal, sealer open)
        : ws_(ws), j_(j), area_(area), record_path_(record_path), seal_(std::move(seal)), open_(std::move(open))
    {
    }

    workspace_checkpoint_store::~workspace_checkpoint_store()
    {
        wipe_secret(key_);
    }

    std::string workspace_checkpoint_store::part_path(const std::string& name) const
    {
        if (!part_name(name))
            throw schema_error("checkpoint: a part named out of its form");
        return "models/" + area_ + "/checkpoint-" + name;
    }

    const std::string& workspace_checkpoint_store::key()
    {
        if (key_.empty())
        {
            // A part written before the record was read takes the key of the record: the parts it keeps stay
            // readable.
            std::string record, key;
            std::vector<std::string> parts;
            if (read_record(record, parts, key))
            {
                wipe_secret(record);
                key_ = key;
                known_ = std::set<std::string>(parts.begin(), parts.end());
            }
            else
            {
                key_ = random_bytes(32);
            }
            wipe_secret(key);
        }
        return key_;
    }

    bool workspace_checkpoint_store::has_part(const std::string& name)
    {
        return known_.count(name) > 0;
    }

    void workspace_checkpoint_store::put_part(const std::string& name, const std::string& bytes)
    {
        const std::string path = part_path(name);
        const std::string nonce = random_bytes(12);
        const std::string sealed = nonce + aead_seal(key(), nonce, "albireo-training part\n" + area_ + "\n" + name,
            bytes);
        // A part a checkpoint cut short left behind, under the same name, goes before it is written again.
        file_entry entry;
        if (j_.find_file(path, entry))
            ws_.remove_file(path);
        ws_.write_file(area_, path, sealed);
        known_.insert(name);
    }

    std::string workspace_checkpoint_store::get_part(const std::string& name)
    {
        const std::string sealed = ws_.read_file(part_path(name), max_part_bytes + 28);
        std::string plain;
        if (sealed.size() < 28 || !aead_open(key(), sealed.substr(0, 12), "albireo-training part\n" + area_ + "\n" +
                name, sealed.substr(12), plain))
            throw schema_error("checkpoint: the part " + name + " does not open with the key of its record");
        return plain;
    }

    std::vector<std::string> workspace_checkpoint_store::stored_parts()
    {
        const std::string prefix = "models/" + area_ + "/checkpoint-";
        std::vector<std::string> names;
        for (const file_entry& f : j_.files(area_))
            if (f.path.compare(0, prefix.size(), prefix) == 0)
                names.push_back(f.path.substr(prefix.size()));
        return names;
    }

    void workspace_checkpoint_store::remove_unnamed(const std::set<std::string>& named)
    {
        for (const std::string& name : stored_parts())
        {
            if (named.count(name))
                continue;
            try
            {
                ws_.remove_file(part_path(name));
            }
            catch (const std::exception&)
            {
                // A file held by another program, or a link, stays for the next call.
            }
        }
    }

    void workspace_checkpoint_store::commit(const std::string& record, const std::vector<std::string>& parts)
    {
        std::ostringstream out;
        dlib::serialize(record_header, out);
        dlib::serialize(area_, out);
        dlib::serialize(parts, out);
        dlib::serialize(key(), out);
        dlib::serialize(record, out);
        std::string plain = out.str();
        const std::string sealed = seal_(plain);
        wipe_secret(plain);
        if (!write_file_atomic(record_path_, sealed))
            throw std::runtime_error("checkpoint: the record cannot be written in " + record_path_);
        // The parts the record no longer names go once it is on the disk; one that cannot go now goes at the next
        // checkpoint or load, and fails neither.
        const std::set<std::string> named(parts.begin(), parts.end());
        remove_unnamed(named);
        known_ = named;
    }

    bool workspace_checkpoint_store::read_record(std::string& record, std::vector<std::string>& parts,
        std::string& key)
    {
        std::string sealed;
        if (!file_exists(record_path_))
            return false;
        // A record the disk does not give now is no record out of its form: the caller tries again later.
        if (!read_file(record_path_, sealed, 1LL << 30))
            throw std::runtime_error("checkpoint: the record cannot be read from " + record_path_);
        std::string plain = open_(sealed);
        std::istringstream in(plain);
        std::string header, area;
        try
        {
            dlib::deserialize(header, in);
            dlib::deserialize(area, in);
            dlib::deserialize(parts, in);
            dlib::deserialize(key, in);
            dlib::deserialize(record, in);
        }
        catch (const dlib::serialization_error& e)
        {
            wipe_secret(plain);
            throw schema_error(std::string("checkpoint: the record cannot be read: ") + e.what());
        }
        wipe_secret(plain);
        if (header != record_header || area != area_)
            throw schema_error("checkpoint: the record of another engine");
        if (key.size() != 32)
            throw schema_error("checkpoint: the record holds no key of its parts");
        return true;
    }

    bool workspace_checkpoint_store::load(std::string& record)
    {
        std::vector<std::string> parts;
        std::string key;
        if (!read_record(record, parts, key))
            return false;
        wipe_secret(key_);
        key_ = key;
        wipe_secret(key);
        // What a checkpoint cut short wrote after the record goes.
        const std::set<std::string> named(parts.begin(), parts.end());
        remove_unnamed(named);
        known_ = named;
        return true;
    }

    void workspace_checkpoint_store::erase()
    {
        if (file_exists(record_path_) && !remove_file(record_path_))
            throw std::runtime_error("checkpoint: the record cannot be removed from " + record_path_);
        // The parts, sealed under a key that went with the record; one that another program holds stays in the area,
        // whose purge decides (0.2.0).
        remove_unnamed(std::set<std::string>());
        known_.clear();
        // A checkpoint written after the erasure takes a key of its own.
        wipe_secret(key_);
    }

    bool workspace_checkpoint_store::exists() const
    {
        return file_exists(record_path_);
    }
}
}
