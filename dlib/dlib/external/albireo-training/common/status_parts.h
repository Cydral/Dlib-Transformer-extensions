// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_COMMON_STATUS_PARTS_H_
#define ALBIREO_TRAINING_COMMON_STATUS_PARTS_H_

#include <string>
#include <utility>
#include <vector>

#include "../../albireo/common/json.h"

/*
    The status of the service by revision (0.10.0). The members that move by themselves (the decision of the
    protection, the readings, the collection of the documents (0.11.0), the counts of a generation, the storage of
    the roles, the seconds before an engine set aside is tried again, and what each caller sees of its own: its
    period of administration and the folders of its account) go with every reading; the settled members, the roles
    and the models of Albireo among them, go when the revision of the status moves. A reader names the revision it
    holds ("known"): the service answers the live members alone while it holds ("unchanged"), the whole status with
    its revision otherwise. One list for the service, the window and the icon, portable so that the tests check it.
*/

namespace albireo
{
namespace training
{
    // The members of the status that go with every reading.
    inline const std::vector<std::string>& live_status_members()
    {
        static const std::vector<std::string> names = {"version", "compute", "keep_worker", "cpu_cap", "gpu_cap",
            "intensity", "reduced", "reasons", "unavailable", "resume_in", "readings", "collection",
            "student_teacher", "distillation", "storage", "engine_retry", "administration", "account"};
        return names;
    }

    inline bool live_status_member(const std::string& name)
    {
        for (const std::string& n : live_status_members())
            if (n == name)
                return true;
        return false;
    }

    // Splits a status into its live members and its settled ones; its revision and the mark of a short answer go
    // to neither.
    inline void split_status(const json& status, json& live, json& settled)
    {
        live = json::object();
        settled = json::object();
        for (const auto& kv : status.items())
        {
            if (kv.first == "revision" || kv.first == "unchanged")
                continue;
            (live_status_member(kv.first) ? live : settled)[kv.first] = kv.second;
        }
    }

    /*
        A status held, updated by a short answer of its revision: each member of the answer, its revision and its mark
        apart, replaces its value, so that a member a later service moves by itself moves here too; a live member of
        this list that the answer lacks goes, and the other members stay as they were.
    */
    inline void overlay_status(json& held, const json& answer)
    {
        for (const auto& kv : answer.items())
            if (kv.first != "revision" && kv.first != "unchanged")
                held[kv.first] = kv.second;
        for (const std::string& name : live_status_members())
            if (!answer.contains(name))
                held.erase(name);
    }

    // The revision an answer names: printable text of 48 bytes at most, empty otherwise.
    inline std::string status_revision_of(const json& answer)
    {
        const std::string r = answer["revision"].as_string();
        if (r.size() > 48)
            return std::string();
        for (const char c : r)
            if (c < 0x21 || c > 0x7e)
                return std::string();
        return r;
    }

    class status_revisions
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The status of a service by revision: an epoch drawn at its start and a count, as the text
                "<epoch>-<count>", which moves when the settled part of the status changes or when the serial of a
                part kept apart (the roles, the models of Albireo) moved; the live members, kept apart, move nothing.
        !*/
    public:
        explicit status_revisions(const std::string& epoch) : epoch_(epoch) {}

        // Keeps the status a pass built and the serials of the parts kept apart; returns whether the revision moved.
        bool keep(const json& status, unsigned long long roles_serial, unsigned long long models_serial)
        {
            json live, settled;
            split_status(status, live, settled);
            const bool moved = !kept_ || settled != settled_ || roles_serial != roles_ || models_serial != models_;
            if (moved)
            {
                ++count_;
                settled_ = std::move(settled);
                roles_ = roles_serial;
                models_ = models_serial;
            }
            live_ = std::move(live);
            kept_ = true;
            return moved;
        }

        std::string revision() const { return epoch_ + "-" + std::to_string(count_); }
        bool kept() const { return kept_; }
        const json& live() const { return live_; }
        const json& settled() const { return settled_; }

    private:
        std::string epoch_;
        unsigned long long count_ = 0, roles_ = 0, models_ = 0;
        bool kept_ = false;
        json live_ = json::object(), settled_ = json::object();
    };

    /*!
        ensures
            - Takes an answer to a reading into the status held and its revision: a whole status replaces the one
              held and brings its revision (none from a service of an earlier version, which reads no "known"); a
              short answer ("unchanged") of the revision held updates its live members (overlay_status()). A short
              answer of another revision, or with nothing held, is not taken: the revision held is forgotten, and
              the reader asks for the whole status at once. Returns whether the answer was taken.
    !*/
    inline bool take_status(json& held, std::string& revision, const json& answer)
    {
        if (!answer.is_object())
            return false;
        if (answer["unchanged"].as_bool(false))
        {
            if (revision.empty() || !held.is_object() || status_revision_of(answer) != revision)
            {
                revision.clear();
                return false;
            }
            overlay_status(held, answer);
            return true;
        }
        held = answer;
        held.erase("revision");
        revision = status_revision_of(answer);
        return true;
    }
}
}

#endif // ALBIREO_TRAINING_COMMON_STATUS_PARTS_H_
