// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "datasets.h"

#include <vector>

#include "../../albireo/host/crypto.h"
#include "wire.h"

namespace albireo
{
namespace training
{
    namespace
    {
        // The areas of the registry, read before any of them changes.
        std::vector<std::string> areas_of(const json& registry)
        {
            std::vector<std::string> areas;
            for (const auto& entry : registry.items())
                areas.push_back(entry.first);
            return areas;
        }

        long long last_use(const json& d)
        {
            return d["used"].as_int(d["created"].as_int(0));
        }
    }

    std::string corpus_processing(const std::string& pseudalis_version)
    {
        return "corpus " + std::to_string(corpus_processing_version) + "; pseudalis " + pseudalis_version;
    }

    bool waits_first_inventory(const json& d, bool holds_documents)
    {
        return holds_documents || d["inventoried_at"].as_int(0) > 0;
    }

    dataset_registry::dataset_registry(json& registry) : registry_(registry)
    {
        if (!registry_.is_object())
            registry_ = json::object();
    }

    std::string dataset_registry::key_of(const std::string& master, const std::string& lineage,
        const std::string& corpus, long long epoch, const std::string& processing)
    {
        return sha256_hex("albireo-training dataset\n" + master + "\n" + lineage + "\n" + corpus + "\n" +
            std::to_string(epoch) + "\n" + processing);
    }

    std::string dataset_registry::assign(const std::string& session, const std::string& master,
        const std::string& lineage, long long epoch, const json& rules, const std::string& corpus,
        const std::string& processing, long long now)
    {
        const std::string key = key_of(master, lineage, corpus, epoch, processing);
        const json& kept = registry_;
        std::string area;
        for (const std::string& a : areas_of(kept))
        {
            registry_[a].erase("held");
            const json& d = kept[a];
            /*
                A dataset of the same schema of the same master under another key (a reset its master asked, rules
                or a processing that read its documents otherwise) serves no subscription any more, nor does one
                read with another processing.
            */
            if ((d["master"].as_string() == master && d["lineage"].as_string() == lineage &&
                    d["key"].as_string() != key) || d["processing"].as_string() != processing)
                registry_[a]["purge"] = true;
            // A dataset its administrator asked to purge at the end of its subscription is never taken back.
            if (kept[a]["purge_at_release"].as_bool(false))
            {
                registry_[a]["purge"] = true;
                registry_[a].erase("purge_at_release");
            }
            if (area.empty() && d["key"].as_string() == key && !kept[a]["purge"].as_bool(false))
                area = a;
        }
        if (area.empty())
        {
            area = new_identifier();
            json d = json::object();
            d["key"] = key;
            d["master"] = master;
            d["lineage"] = lineage;
            d["epoch"] = epoch;
            d["rules"] = rules;
            d["corpus"] = corpus;
            d["processing"] = processing;
            d["created"] = now;
            registry_[area] = d;
            // The least used go beyond max_datasets.
            for (;;)
            {
                size_t count = 0;
                std::string oldest;
                for (const auto& entry : kept.items())
                {
                    if (entry.second["purge"].as_bool(false))
                        continue;
                    ++count;
                    if (entry.first != area && (oldest.empty() || last_use(entry.second) < last_use(kept[oldest])))
                        oldest = entry.first;
                }
                if (count <= max_datasets || oldest.empty())
                    break;
                registry_[oldest]["purge"] = true;
            }
        }
        registry_[area]["held"] = session;
        registry_[area]["used"] = now;
        return area;
    }

    size_t dataset_registry::processing(const std::string& current)
    {
        const json& kept = registry_;
        size_t set = 0;
        for (const std::string& area : areas_of(kept))
        {
            const json& d = kept[area];
            if (d.contains("held") || d["purge"].as_bool(false) || d["processing"].as_string() == current)
                continue;
            registry_[area]["purge"] = true;
            ++set;
        }
        return set;
    }

    void dataset_registry::hold_only(const std::string& session)
    {
        const json& kept = registry_;
        for (const std::string& area : areas_of(kept))
            if (kept[area].contains("held") && (session.empty() || kept[area]["held"].as_string() != session))
            {
                registry_[area].erase("held");
                // A purge asked for its release reaches it now.
                if (kept[area]["purge_at_release"].as_bool(false))
                {
                    registry_[area]["purge"] = true;
                    registry_[area].erase("purge_at_release");
                }
            }
    }

    void dataset_registry::release(const std::string& area, long long now, bool same)
    {
        if (!registry_.contains(area))
            return;
        registry_[area].erase("held");
        registry_[area]["used"] = now;
        if (!same || registry_[area]["purge_at_release"].as_bool(false))
            registry_[area]["purge"] = true;
        registry_[area].erase("purge_at_release");
    }

    size_t dataset_registry::purge_all()
    {
        const json& kept = registry_;
        size_t set = 0;
        for (const std::string& area : areas_of(kept))
        {
            registry_[area][kept[area].contains("held") ? "purge_at_release" : "purge"] = true;
            ++set;
        }
        return set;
    }

    size_t dataset_registry::purge_unless(const std::function<bool(const json& dataset)>& same)
    {
        const json& kept = registry_;
        size_t set = 0;
        for (const std::string& area : areas_of(kept))
        {
            const json& d = kept[area];
            if (d.contains("held") || d["purge"].as_bool(false) || same(d))
                continue;
            registry_[area]["purge"] = true;
            ++set;
        }
        return set;
    }

    std::string dataset_registry::due(long long now, bool* changed)
    {
        const json& kept = registry_;
        std::string next;
        bool set = false;
        for (const std::string& area : areas_of(kept))
        {
            const json& d = kept[area];
            if (d.contains("held"))
                continue;
            // A dataset unused for its days goes.
            if (!d["purge"].as_bool(false) && now - last_use(d) >= dataset_retention_days * 86400)
            {
                registry_[area]["purge"] = true;
                set = true;
            }
            // A purge that failed is taken again at its own time, the others going on meanwhile.
            if (next.empty() && kept[area]["purge"].as_bool(false) && kept[area]["retry_at"].as_int(0) <= now)
                next = area;
        }
        if (changed)
            *changed = set;
        return next;
    }

    void dataset_registry::retry(const std::string& area, long long at)
    {
        if (registry_.contains(area))
            registry_[area]["retry_at"] = at;
    }

    void dataset_registry::retry_all()
    {
        const json& kept = registry_;
        for (const std::string& area : areas_of(kept))
            registry_[area].erase("retry_at");
    }

    void dataset_registry::inventoried(const std::string& area, long long when, long long documents)
    {
        if (!registry_.contains(area))
            return;
        registry_[area]["inventoried_at"] = when;
        registry_[area]["documents"] = documents;
    }

    void dataset_registry::forget(const std::string& area)
    {
        registry_.erase(area);
    }

    const json& dataset_registry::find(const std::string& area) const
    {
        const json& kept = registry_;
        return kept[area];
    }
}
}
