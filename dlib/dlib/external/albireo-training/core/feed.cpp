// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "feed.h"

#include "../../albireo/common/platform.h"
#include "../../albireo/host/crypto.h"
#include "schema.h"

namespace albireo
{
namespace training
{
    // Set by the publisher from the output of "albireo-sign keygen" before the first release.
    const char* const training_feed_public_key_pem = "";

    namespace
    {
        bool version_text(const std::string& v)
        {
            if (v.empty() || v.size() > 32) return false;
            int parts = 1;
            bool digit = false;
            for (char c : v)
            {
                if (c == '.')
                {
                    if (!digit) return false;
                    ++parts;
                    digit = false;
                }
                else if (c >= '0' && c <= '9') digit = true;
                else return false;
            }
            return digit && parts >= 2 && parts <= 4;
        }
    }

    bool read_feed(const std::string& body, const std::string& signature_base64, const std::string& public_pem,
        feed_entry& out, std::string& error)
    {
        if (public_pem.empty())
        {
            error = "no key of the feed: updates stay off";
            return false;
        }
        if (body.size() > (1u << 16) || !verify_signature(body, signature_base64, public_pem))
        {
            error = "the signature of the feed is not valid";
            return false;
        }
        try
        {
            const json feed = json::parse_or_null(body);
            strict_object o(feed, "feed", 4);
            o.choice("product", {"albireo-training"});
            // A feed may say until when it holds: a copy replayed after that date is refused.
            if (o.has("expires"))
            {
                const long long expires = o.integer("expires", 0, 1LL << 40);
                if (now_unix() > expires)
                    throw schema_error("feed: expired");
            }
            strict_object channels = o.object("channels", 4);
            strict_object stable = channels.object("stable", 8);
            feed_entry e;
            e.notes = json::object();
            e.version = stable.text("version", 32);
            {
                strict_object installer = stable.object("installer", 4);
                e.file = installer.token("file", 128, "-_.");
                e.size = static_cast<uint64_t>(installer.integer("size", 1, 1LL << 32));
                e.sha256 = installer.hex("sha256", 32);
                installer.done();
            }
            e.min_albireo = stable.has("min_albireo") ? stable.text("min_albireo", 32) : std::string();
            e.integration = stable.integer("integration", 1, 1000, 1);
            if (stable.has("notes"))
            {
                strict_object notes = stable.object("notes", 8);
                for (const char* lang : {"en", "fr", "de", "it", "es"})
                    if (notes.has(lang))
                        e.notes[lang] = notes.text(lang, 4096);
                notes.done();
            }
            stable.done();
            channels.done();
            o.done();
            if (!version_text(e.version) || (!e.min_albireo.empty() && !version_text(e.min_albireo)))
                throw schema_error("feed: a version is not of the form 1.2.3");
            if (e.file != "albireo-training-setup-" + e.version + ".exe")
                throw schema_error("feed: the installer is not named after its version");
            out = e;
            return true;
        }
        catch (const std::exception& ex)
        {
            error = ex.what();
            return false;
        }
    }

    update_verdict judge_update(const feed_entry& e, const std::string& current_version,
        const std::string& albireo_version, long long integration_level)
    {
        if (compare_versions(e.version, current_version) <= 0)
            return update_verdict::up_to_date;
        if (e.integration != integration_level)
            return update_verdict::waits_for_albireo;
        if (!e.min_albireo.empty() && (albireo_version.empty() || compare_versions(albireo_version, e.min_albireo) < 0))
            return update_verdict::waits_for_albireo;
        return update_verdict::newer;
    }

    bool installer_matches(const std::string& path, const feed_entry& e)
    {
        std::string data;
        if (!read_file(path, data, e.size + 1) || data.size() != e.size)
            return false;
        return sha256_hex(data) == e.sha256;
    }
}
}
