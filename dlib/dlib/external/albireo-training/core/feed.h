// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_FEED_H_
#define ALBIREO_TRAINING_CORE_FEED_H_

#include <cstdint>
#include <string>
#include "../../albireo/common/json.h"

/*
    The update feed of the component (section 11): feed.json and its detached signature
    feed.json.sig, ECDSA P-256 over the exact bytes of the feed, in base64, published in
    files/albireo-training/dist/ and signed with the key of the component, which differs from the
    key of Albireo (decision D8):
        {"product": "albireo-training", "expires": 1796083200,
         "channels": {"stable": {"version": "0.2.0", "date": "2026-12-01",
                                 "installer": {"file": "albireo-training-setup-0.2.0.exe",
                                               "size": 1234567, "sha256": "<64 hex>"},
                                 "min_albireo": "1.0.30", "integration": 1,
                                 "notes": {"en": "...", "fr": "..."}}}}
    A feed is read only once its signature verifies and while the time it gives ("expires") has not
    passed; the installer it names is a plain file name of the folder of the feed, checked against its
    size and its SHA-256 right before it starts. The
    feed is written and signed by tools/publish_training.py; the website shows its version, its
    date, its notes and the minimal version of Albireo on its pages.
*/

namespace albireo
{
namespace training
{
    // The public key of the feed, in PEM; empty until the publisher sets the key of the component,
    // which keeps every update refused.
    extern const char* const training_feed_public_key_pem;

    struct feed_entry
    {
        std::string version;
        std::string date;          // "" when the feed gives no day of publication
        std::string file;
        uint64_t size = 0;
        std::string sha256;
        std::string min_albireo;   // "" when any version of Albireo serves
        long long integration = 1; // level of the interface of Albireo the component needs
        json notes;                // texts by language code
        long long expires = 0;     // the time the feed holds until, in seconds since 1970
    };

    /*!
        ensures
            - Returns true, with out filled, when signature verifies body with public_pem and body
              describes the stable channel within its schema, with the time it expires at ("expires",
              seconds since 1970), which has not passed; false with error otherwise.
    !*/
    bool read_feed(const std::string& body, const std::string& signature_base64, const std::string& public_pem,
        feed_entry& out, std::string& error);

    enum class update_verdict
    {
        up_to_date,          // the feed holds this version or an older one
        newer,               // an update applies
        waits_for_albireo    // the update needs a newer Albireo, or another level of its interface
    };

    update_verdict judge_update(const feed_entry& e, const std::string& current_version,
        const std::string& albireo_version, long long integration_level);

    // Whether the file at path has the size and the SHA-256 the feed gives for the installer.
    bool installer_matches(const std::string& path, const feed_entry& e);
}
}

#endif // ALBIREO_TRAINING_CORE_FEED_H_
