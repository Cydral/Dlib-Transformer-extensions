// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_DATASETS_H_
#define ALBIREO_TRAINING_CORE_DATASETS_H_

#include <cstddef>
#include <functional>
#include <string>

#include "../../albireo/common/json.h"

/*
    The datasets a student keeps between the sessions of one schema of its master (D15). The documents of the
    computer that a subscription reads go to an area of the workspace of their own, named at random, rather than
    to the area of its session, which its end purges: the next subscription to the same schema of the same master,
    under the same policy for its documents and the same reset of its master, takes that area back with what its
    inventories read, and reads only what changed since. The keys of a corpus derive from the secret of the computer
    and the name of its area (student_corpus), so that the registry holds no key.
*/

namespace albireo
{
namespace training
{
    // The days a dataset stays unused before it goes, and how many datasets a computer keeps.
    const long long dataset_retention_days = 30;
    const size_t max_datasets = 4;

    /*
        The version of what the component does to a text before it enters a corpus: the removal of its secrets,
        its filters and the form of the corpus. It grows with any change to them, so that no dataset keeps what an
        earlier version let through: the datasets read under another version go (dataset_registry::processing()).
    */
    const int corpus_processing_version = 1;

    /*
        What a dataset was read with: corpus_processing_version, and the version of Pseudalis the computer runs
        (DisplayVersion of its entry among the installed programs, empty when it has none), whose fictive values
        it holds.
    */
    std::string corpus_processing(const std::string& pseudalis_version);

    /*
        Whether a subscription that takes the dataset d of the registry back gives its worker none of its documents
        before its own first inventory ended (D15): an inventory of the dataset ended, or the dataset holds documents
        in its corpus (holds_documents), which a pass cut short or failed may have kept for folders or an account that
        changed since (0.11.0).
    */
    bool waits_first_inventory(const json& d, bool holds_documents);

    class dataset_registry
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The registry of the datasets of a computer, an object of the record of its host, by area: the key
                a subscription finds it by, its master, the lineage of its schema and the reset its master asked
                (epoch), the rules of the master and the fingerprint of the policy its documents were read under
                (corpus), when it was made and last used, the session that holds it, what its last inventory
                found, and whether it waits for its purge. A dataset that waits for its purge is never given to a
                subscription again, nor is one held by a subscription purged; its purge (the caller's) ends with
                forget().
        !*/
    public:
        // registry: the member of the record that holds the datasets, made an empty object when it is none.
        explicit dataset_registry(json& registry);

        // The key a subscription finds its dataset by: SHA-256 of what decides the documents it holds.
        static std::string key_of(const std::string& master, const std::string& lineage, const std::string& corpus,
            long long epoch, const std::string& processing);

        /*!
            ensures
                - Gives the subscription of session the dataset of its key, held by it from now on, or a new one
                  named by a random area, and returns its area. No subscription runs when it is called: a dataset
                  still held is released first.
                - Sets to purge the other datasets of the same master and lineage (a reset its master asked, rules
                  or a processing that read the documents otherwise), those read with another processing
                  (corpus_processing()), those whose purge was asked for their release, and the least used beyond
                  max_datasets.
        !*/
        std::string assign(const std::string& session, const std::string& master, const std::string& lineage,
            long long epoch, const json& rules, const std::string& corpus, const std::string& processing,
            long long now);

        // Sets to purge the datasets no subscription holds that were read with another processing; returns how
        // many it set.
        size_t processing(const std::string& current);

        // Keeps as held only the dataset session holds, empty for none: a hold that no subscription takes any more
        // (a join whose start failed) lets the purges reach its dataset, a purge asked for its release included.
        void hold_only(const std::string& session);

        // The dataset of area once its subscription ended, used now; with same false, the local policy changed
        // meanwhile, and it goes, as it goes when its administrator asked for a purge during the subscription.
        void release(const std::string& area, long long now, bool same);

        // Sets to purge every dataset no subscription holds, and the one held to purge at its release; returns how
        // many it sets.
        size_t purge_all();

        // Sets to purge the datasets no subscription holds for which same() answers false (the local policy would
        // read their documents otherwise); returns how many it set.
        size_t purge_unless(const std::function<bool(const json& dataset)>& same);

        /*!
            ensures
                - Sets to purge the datasets no subscription holds that went unused for dataset_retention_days,
                  *changed telling whether it set one.
                - Returns the area of a dataset waiting for its purge that no subscription holds and whose retry
                  (retry()) is due, empty for none.
        !*/
        std::string due(long long now, bool* changed);

        // The purge of the dataset of area failed: due() takes it again from at on, the other datasets going on.
        void retry(const std::string& area, long long at);
        // Every purge waiting is taken again at once (a request of the administrator).
        void retry_all();

        // The inventory of the dataset of area found documents.
        void inventoried(const std::string& area, long long when, long long documents);

        // The purge of the dataset of area ended.
        void forget(const std::string& area);

        // The dataset of area, a null value for none.
        const json& find(const std::string& area) const;

    private:
        json& registry_;
    };
}
}

#endif // ALBIREO_TRAINING_CORE_DATASETS_H_
