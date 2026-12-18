// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "identity.h"

#include <map>
#include <set>
#include <stdexcept>
#include <utility>

#include "../../albireo/host/crypto.h"
#include "grant.h"
#include "keys.h"
#include "policy.h"
#include "schema.h"

namespace albireo
{
namespace training
{
    namespace
    {
        std::string to_base64url(const std::string& data)
        {
            std::string s = base64_encode(data);
            while (!s.empty() && s.back() == '=') s.pop_back();
            for (char& c : s)
            {
                if (c == '+') c = '-';
                else if (c == '/') c = '_';
            }
            return s;
        }

        bool from_base64url(const std::string& text, std::string& out)
        {
            if (text.empty() || text.size() % 4 == 1) return false;
            std::string s = text;
            for (char& c : s)
            {
                if (c == '-') c = '+';
                else if (c == '_') c = '/';
                else if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'))) return false;
            }
            while (s.size() % 4) s.push_back('=');
            out = base64_decode(s);
            return !out.empty();
        }

        // An act in its form: its payload and its signature, each of a size an act can hold.
        bool split_act(const std::string& text, std::string& payload, std::string& signature)
        {
            if (text.size() > 4096) return false;
            const size_t dot = text.find('.');
            if (dot == std::string::npos || text.find('.', dot + 1) != std::string::npos) return false;
            return from_base64url(text.substr(0, dot), payload) &&
                from_base64url(text.substr(dot + 1), signature) && signature.size() <= 128;
        }

        bool printable(const std::string& s)
        {
            for (char c : s)
                if (static_cast<unsigned char>(c) < 32 || static_cast<unsigned char>(c) > 126) return false;
            return true;
        }

        bool hexadecimal(const std::string& s, size_t digits)
        {
            return s.size() == digits && s.find_first_not_of("0123456789abcdef") == std::string::npos;
        }
    }

    std::string fingerprint_of(const std::string& public_der)
    {
        return public_der.empty() ? std::string() : sha256_hex(public_der);
    }

    json identity_act::to_json() const
    {
        json o = json::object();
        o["kind"] = kind;
        o["by"] = base64_encode(by_public_der);
        if (kind == "succession")
            o["to"] = base64_encode(to_public_der);
        o["issued"] = issued;
        if (!reason.empty())
            o["reason"] = reason;
        return o;
    }

    identity_act identity_act::from_json(const json& value)
    {
        strict_object o(value, "act", 5);
        identity_act a;
        a.kind = o.choice("kind", {"succession", "revocation"});
        const std::string by = o.text("by", 512, "");
        a.by_public_der = base64_decode(by);
        if (a.by_public_der.empty() || base64_encode(a.by_public_der) != by)
            throw schema_error("act.by: base64 of a public key expected");
        if (a.kind == "succession")
        {
            const std::string to = o.text("to", 512, "");
            a.to_public_der = base64_decode(to);
            if (a.to_public_der.empty() || base64_encode(a.to_public_der) != to)
                throw schema_error("act.to: base64 of a public key expected");
            if (a.to_public_der == a.by_public_der)
                throw schema_error("act.to: an identity does not succeed itself");
        }
        a.issued = o.integer("issued", 0, 4102444800LL);
        if (o.has("reason"))
            a.reason = o.text("reason", 128, "");
        if (!printable(a.reason))
            throw schema_error("act.reason: printable ASCII expected");
        o.done();
        return a;
    }

    std::string sign_act(const identity_act& act, const std::string& identity_private_pem)
    {
        const key_pair signer = key_pair::from_private_pem(identity_private_pem);
        if (signer.public_der() != act.by_public_der)
            throw std::runtime_error("the act names an identity other than the key that signs it");
        // The act read back from its own form: what is signed is what a student will read.
        const std::string payload = act.to_json().dump();
        identity_act::from_json(json::parse_or_null(payload));
        const std::string signature = signer.sign(payload);
        if (signature.empty())
            throw std::runtime_error("the act cannot be signed");
        return to_base64url(payload) + "." + to_base64url(signature);
    }

    identity_state follow_acts(const std::string& pinned, const std::vector<std::string>& acts)
    {
        if (!hexadecimal(pinned, 64))
            throw std::invalid_argument("identity: a fingerprint of 64 hexadecimal digits is expected");
        /*
            Every act well formed and signed by the key it carries, read before any is followed (0.12.0): the
            revocations of an identity, signed by that identity, and the successions out of it. The chain never
            follows a succession out of a revoked identity, and two successions out of one identity toward two
            different keys, which only a key in two hands signs, stop it as revoked: what the chain reaches does
            not depend on the order the acts come in.
        */
        typedef std::pair<identity_act, std::string> signed_act;
        /*
            Of two acts of one kind out of one identity, toward one key for a succession, the one of the earlier
            date, the smaller payload deciding between two of one date: the reason and the date of what the chain
            reaches do not depend on the order either.
        */
        const auto earlier = [](const identity_act& a, const std::string& payload, const signed_act& kept) {
            return a.issued != kept.first.issued ? a.issued < kept.first.issued : payload < kept.second;
        };
        std::map<std::string, signed_act> revocations;
        std::map<std::string, std::map<std::string, signed_act>> successions;
        for (const std::string& text : acts)
        {
            std::string payload, signature;
            if (!split_act(text, payload, signature)) continue;
            identity_act a;
            try
            {
                a = identity_act::from_json(json::parse_or_null(payload));
            }
            catch (const schema_error&)
            {
                continue;
            }
            if (!verify(a.by_public_der, payload, signature)) continue;
            const std::string by = fingerprint_of(a.by_public_der);
            if (a.kind == "revocation")
            {
                const auto kept = revocations.find(by);
                if (kept == revocations.end() || earlier(a, payload, kept->second))
                    revocations[by] = signed_act(a, payload);
            }
            else
            {
                std::map<std::string, signed_act>& out = successions[by];
                const std::string to = fingerprint_of(a.to_public_der);
                const auto kept = out.find(to);
                if (kept == out.end() || earlier(a, payload, kept->second))
                    out[to] = signed_act(a, payload);
            }
        }
        identity_state state;
        state.fingerprint = pinned;
        // The identities already left, so that no chain comes back on itself.
        std::set<std::string> behind;
        behind.insert(pinned);
        for (;;)
        {
            const auto revoked = revocations.find(state.fingerprint);
            if (revoked != revocations.end())
            {
                state.revoked = true;
                state.reason = revoked->second.first.reason;
                state.issued = revoked->second.first.issued;
                if (state.public_der.empty())
                    state.public_der = revoked->second.first.by_public_der;
                return state;
            }
            const auto out = successions.find(state.fingerprint);
            if (out == successions.end())
                return state;
            if (out->second.size() > 1)
            {
                state.revoked = true;
                state.reason = "two successions out of one identity";
                if (state.public_der.empty())
                    state.public_der = out->second.begin()->second.first.by_public_der;
                return state;
            }
            const std::string next = out->second.begin()->first;
            const identity_act& a = out->second.begin()->second.first;
            if (behind.count(next))
                return state;
            behind.insert(next);
            if (state.public_der.empty())
                state.public_der = a.by_public_der;
            state.fingerprint = next;
            state.public_der = a.to_public_der;
            state.issued = a.issued;
            ++state.successions;
        }
    }

    bool signed_by_identity(const identity_state& state, const std::string& public_der,
        const std::string& data, const std::string& signature)
    {
        if (state.revoked || public_der.empty()) return false;
        if (fingerprint_of(public_der) != state.fingerprint) return false;
        return verify(public_der, data, signature);
    }

    namespace
    {
        const char* const student_setup_kind = "albireo-training student setup";
    }

    std::string write_student_setup(const student_setup& s, const std::string& identity_private_pem)
    {
        const key_pair identity = key_pair::from_private_pem(identity_private_pem);
        if (fingerprint_of(identity.public_der()) != s.fingerprint)
            throw std::invalid_argument("write_student_setup: the key is not the one of the fingerprint");
        json payload = json::object();
        payload["kind"] = student_setup_kind;
        payload["fingerprint"] = s.fingerprint;
        payload["public"] = to_base64url(identity.public_der());
        if (!s.relay.empty())
            payload["relay"] = s.relay;
        if (s.managed.is_object())
            payload["managed"] = s.managed;
        payload["created"] = s.created;
        const std::string data = payload.dump();
        json file = json::object();
        file["payload"] = to_base64url(data);
        file["signature"] = to_base64url(identity.sign(data));
        const std::string text = file.dump_formatted(2) + "\n";
        // What the installer will refuse is never written.
        read_student_setup(text);
        return text;
    }

    student_setup read_student_setup(const std::string& text)
    {
        if (text.size() > (64u << 10))
            throw schema_error("student setup: more than 64 KiB");
        json file;
        if (!json::parse(text, file, nullptr, 8, 4096))
            throw schema_error("student setup: no document of JSON");
        strict_object f(file, "setup", 2);
        std::string data, signature;
        if (!from_base64url(f.text("payload", 60000), data) || !from_base64url(f.text("signature", 256), signature) ||
                signature.size() > 128)
            throw schema_error("student setup: a payload and a signature in base64url expected");
        f.done();
        json payload;
        if (!json::parse(data, payload, nullptr, 8, 4096))
            throw schema_error("student setup: a payload of JSON expected");
        strict_object o(payload, "setup.payload", 6);
        o.choice("kind", {student_setup_kind});
        student_setup s;
        s.fingerprint = o.text("fingerprint", 64);
        if (!hexadecimal(s.fingerprint, 64))
            throw schema_error("student setup: a fingerprint of 64 hexadecimal digits expected");
        if (!from_base64url(o.text("public", 256), s.public_der) || !is_public_key(s.public_der) ||
                fingerprint_of(s.public_der) != s.fingerprint)
            throw schema_error("student setup: the public key is not the one of the fingerprint");
        if (o.has("relay"))
        {
            json relay = json::object();
            relay["url"] = o.text("relay", 512);
            s.relay = relay_settings::from_json(relay).url;
        }
        if (o.has("managed"))
        {
            strict_object m = o.object("managed", 2);
            const long long revision = m.integer("revision", 1, 1LL << 53);
            const managed_configuration c = managed_configuration::from_json(m.raw("configuration"),
                "setup.payload.managed.configuration");
            m.done();
            s.managed = json::object();
            s.managed["revision"] = revision;
            s.managed["configuration"] = c.to_json();
        }
        s.created = o.integer("created", 0, 1LL << 40);
        o.done();
        if (!verify(s.public_der, data, signature))
            throw schema_error("student setup: the signature is not the one of the identity it names");
        return s;
    }
}
}
