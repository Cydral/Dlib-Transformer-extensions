// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "grant.h"

#include <stdexcept>

#include "../../albireo/host/crypto.h"
#include "schema.h"

namespace albireo
{
namespace training
{
    const char* const training_authority_public_key_pem = "";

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

        // The bytes of a base64url text; false for any character outside the alphabet.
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

        bool split_grant(const std::string& text, std::string& payload, std::string& signature)
        {
            if (text.size() > 4096) return false;
            const size_t dot = text.find('.');
            if (dot == std::string::npos || text.find('.', dot + 1) != std::string::npos) return false;
            return from_base64url(text.substr(0, dot), payload) && from_base64url(text.substr(dot + 1), signature) &&
                signature.size() <= 128;
        }

        bool printable(const std::string& s)
        {
            for (char c : s)
                if (static_cast<unsigned char>(c) < 32 || static_cast<unsigned char>(c) > 126) return false;
            return true;
        }

        // The host of an address "scheme://host[:port]/path": lower case, without its port.
        bool address_parts(const std::string& url, std::string& scheme, std::string& host)
        {
            const size_t colon = url.find("://");
            if (colon == std::string::npos) return false;
            scheme = url.substr(0, colon);
            const size_t start = colon + 3;
            const size_t end = url.find_first_of("/?#", start);
            std::string authority = url.substr(start, end == std::string::npos ? std::string::npos : end - start);
            if (authority.empty() || authority.find('@') != std::string::npos) return false;
            if (authority[0] == '[')
            {
                const size_t close = authority.find(']');
                if (close == std::string::npos) return false;
                host = authority.substr(0, close + 1);
            }
            else
            {
                host = authority.substr(0, authority.find(':'));
            }
            for (char& c : host)
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            for (char& c : scheme)
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            return !host.empty() && printable(url) && url.find(' ') == std::string::npos;
        }
    }

    json relay_grant::to_json() const
    {
        json j = json::object();
        j["version"] = 1;
        j["relay"] = relay;
        j["installation"] = installation;
        json k = json::array();
        for (const auto& s : kinds) k.push_back(s);
        j["kinds"] = k;
        j["sessions"] = sessions;
        j["issued"] = issued;
        j["expires"] = expires;
        j["id"] = id;
        j["name"] = name;
        return j;
    }

    relay_grant relay_grant::from_json(const json& value)
    {
        strict_object o(value, "grant", 16);
        relay_grant g;
        o.integer("version", 1, 1);
        g.relay = o.token("relay", 253, "-.[]:");
        g.installation = o.hex("installation", 16);
        g.kinds = o.choices("kinds", {"public", "organization"});
        if (g.kinds.empty()) throw schema_error("grant.kinds: a grant allows one kind of session at least");
        g.sessions = o.integer("sessions", 1, 64);
        g.issued = o.integer("issued", 0, 1LL << 40);
        g.expires = o.integer("expires", 0, 1LL << 40);
        g.id = o.hex("id", 16);
        g.name = o.text("name", 64, std::string());
        if (!printable(g.name)) throw schema_error("grant.name: printable ASCII is expected");
        o.done();
        if (g.expires <= g.issued) throw schema_error("grant.expires: a grant expires after its issue");
        return g;
    }

    std::string issue_grant(const relay_grant& grant, const std::string& authority_private_pem)
    {
        // The grant read back from its own form: what is signed is what the relay will read.
        const std::string payload = grant.to_json().dump();
        relay_grant::from_json(json::parse_or_null(payload));
        std::string error;
        const std::string signature = base64_decode(sign_data(payload, authority_private_pem, error));
        if (signature.empty()) throw std::runtime_error("the grant cannot be signed: " + error);
        return to_base64url(payload) + "." + to_base64url(signature);
    }

    relay_grant read_grant(const std::string& text)
    {
        std::string payload, signature;
        if (!split_grant(text, payload, signature)) throw schema_error("grant: not a grant in its form");
        return relay_grant::from_json(parse_canonical(payload, 4096, 4, 64));
    }

    bool grant_signed_by(const std::string& text, const std::string& authority_public_pem)
    {
        std::string payload, signature;
        if (authority_public_pem.empty() || !split_grant(text, payload, signature)) return false;
        return verify_signature(payload, base64_encode(signature), authority_public_pem);
    }

    std::string grant_problem(const std::string& text, const std::string& installation, const std::string& relay_name,
        int64_t now)
    {
        relay_grant g;
        try
        {
            g = read_grant(text);
        }
        catch (const std::exception&)
        {
            return "form";
        }
        if (training_authority_public_key_pem[0] != '\0' && !grant_signed_by(text, training_authority_public_key_pem))
            return "signature";
        if (g.relay != relay_name) return "relay";
        if (g.installation != installation) return "installation";
        if (g.issued > now + 600) return "not_yet";
        if (g.expires <= now) return "expired";
        return std::string();
    }

    relay_settings relay_settings::from_json(const json& value, const std::string& path)
    {
        strict_object o(value, path, 8);
        relay_settings s;
        s.url = o.text("url", 512, s.url);
        s.grant = o.text("grant", 4096, std::string());
        o.done();
        std::string scheme, host;
        if (!address_parts(s.url, scheme, host))
            throw schema_error(path + ".url: an address scheme://host/path is expected");
        const bool loopback = host == "127.0.0.1" || host == "localhost" || host == "[::1]";
        if (scheme != "https" && !(scheme == "http" && loopback))
            throw schema_error(path + ".url: the relay is reached in HTTPS (in HTTP on the loopback alone)");
        if (!s.grant.empty())
        {
            std::string payload, signature;
            if (!split_grant(s.grant, payload, signature)) throw schema_error(path + ".grant: not a grant in its form");
        }
        return s;
    }

    json relay_settings::to_json() const
    {
        json j = json::object();
        j["url"] = url;
        j["grant"] = grant;
        return j;
    }

    std::string relay_settings::relay_name() const
    {
        std::string scheme, host;
        return address_parts(url, scheme, host) ? host : std::string();
    }
}
}
