// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "identity.h"

#include <set>
#include <stdexcept>

#include "../../albireo/host/crypto.h"
#include "keys.h"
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
        identity_state state;
        state.fingerprint = pinned;
        // The acts already read, and the identities already left, so that no chain comes back on itself.
        std::set<size_t> read;
        std::set<std::string> behind;
        behind.insert(pinned);
        for (bool moved = true; moved; )
        {
            moved = false;
            for (size_t k = 0; k < acts.size(); ++k)
            {
                if (read.count(k)) continue;
                std::string payload, signature;
                if (!split_act(acts[k], payload, signature)) continue;
                identity_act a;
                try
                {
                    a = identity_act::from_json(json::parse_or_null(payload));
                }
                catch (const schema_error&)
                {
                    continue;
                }
                // The act speaks for the identity in force, and its own key proves it.
                if (fingerprint_of(a.by_public_der) != state.fingerprint) continue;
                if (!verify(a.by_public_der, payload, signature)) continue;
                read.insert(k);
                if (state.public_der.empty())
                    state.public_der = a.by_public_der;
                if (a.kind == "revocation")
                {
                    state.revoked = true;
                    state.reason = a.reason;
                    state.issued = a.issued;
                    return state;
                }
                const std::string next = fingerprint_of(a.to_public_der);
                if (behind.count(next)) continue;
                behind.insert(next);
                state.fingerprint = next;
                state.public_der = a.to_public_der;
                state.issued = a.issued;
                ++state.successions;
                moved = true;
                break;
            }
        }
        /*
            A revocation of the identity the chain reached, which that identity signs for itself: read
            after the successions, so that revoking the key in force does not depend on the order the
            acts come in.
        */
        for (size_t k = 0; k < acts.size(); ++k)
        {
            if (read.count(k)) continue;
            std::string payload, signature;
            if (!split_act(acts[k], payload, signature)) continue;
            identity_act a;
            try
            {
                a = identity_act::from_json(json::parse_or_null(payload));
            }
            catch (const schema_error&)
            {
                continue;
            }
            if (a.kind != "revocation" || fingerprint_of(a.by_public_der) != state.fingerprint) continue;
            if (!verify(a.by_public_der, payload, signature)) continue;
            state.revoked = true;
            state.reason = a.reason;
            state.issued = a.issued;
            if (state.public_der.empty())
                state.public_der = a.by_public_der;
            return state;
        }
        return state;
    }

    bool signed_by_identity(const identity_state& state, const std::string& public_der,
        const std::string& data, const std::string& signature)
    {
        if (state.revoked || public_der.empty()) return false;
        if (fingerprint_of(public_der) != state.fingerprint) return false;
        return verify(public_der, data, signature);
    }
}
}
