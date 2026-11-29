// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_GRANT_H_
#define ALBIREO_TRAINING_CORE_GRANT_H_

#include <cstdint>
#include <string>
#include <vector>

#include "../../albireo/common/json.h"

/*
    The access of a computer to the relay of the website (section 9): its address, and for a master
    the grant of the operator of the relay. A session is created on the relay with a grant that the
    operator signed for the installation of the master, "<payload>.<signature>", both in base64url:
    the payload is a JSON object, the signature its ECDSA P-256 signature with SHA-256 (DER) by a key
    whose public half the relay holds (relay/api/training/v1/config.sample.php). A grant names its
    relay, its installation, the kinds of sessions it allows, the open sessions it bounds, its dates,
    and its identifier, which a revocation names. A grant is no secret: without the token of its
    installation it creates nothing. A computer that only joins sessions needs none.
*/

namespace albireo
{
namespace training
{

    // The public key of the operator of the relay of the website, in PEM; empty until the operator sets
    // it, the relay alone then checking the signature of a grant.
    extern const char* const training_authority_public_key_pem;

    struct relay_grant
    {
        std::string relay;                    // the name of the relay, the host of its address
        std::string installation;             // the identifier the relay gave the installation, 32 hex digits
        std::vector<std::string> kinds;       // among public and organization
        long long sessions = 1;               // open sessions of the installation at most, 1 to 64
        long long issued = 0, expires = 0;    // seconds since 1970
        std::string id;                       // 32 hexadecimal digits
        std::string name;                     // whom the operator granted: printable ASCII, 64 bytes at most

        json to_json() const;
        // Throws schema_error on any member outside the schema or value outside its bounds.
        static relay_grant from_json(const json& value);
    };

    /*!
        ensures
            - Returns grant signed by the private key authority_private_pem (PEM of an ECDSA P-256 key):
              "<payload>.<signature>".
        throws
            - std::runtime_error when the key cannot sign, schema_error when grant leaves its schema.
    !*/
    std::string issue_grant(const relay_grant& grant, const std::string& authority_private_pem);

    /*!
        ensures
            - Returns the grant text holds, its signature unchecked.
        throws
            - schema_error when text is not a grant in its form (4096 bytes at most).
    !*/
    relay_grant read_grant(const std::string& text);

    // Whether text is a grant in its form signed by the key of authority_public_pem.
    bool grant_signed_by(const std::string& text, const std::string& authority_public_pem);

    /*!
        ensures
            - Returns what keeps the grant text from creating a session of installation on the relay
              relay_name at the time now: "" for nothing, else "form", "signature" (checked when
              training_authority_public_key_pem is set), "relay", "installation", "not_yet" or
              "expired".
    !*/
    std::string grant_problem(const std::string& text, const std::string& installation, const std::string& relay_name,
        int64_t now);

    struct relay_settings
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The settings of the access to the relay, which the administrator of the computer
                enters in the window of the component: the address of the relay, in HTTPS (in
                HTTP on the loopback alone, for the tests), and the grant of its operator for the
                masters of this computer, empty for a computer that only joins sessions.
        !*/
        std::string url = "https://cydral-technology.eu/api/training/v1/";
        std::string grant;

        // Throws schema_error on any member outside the schema or value outside its bounds.
        static relay_settings from_json(const json& value, const std::string& path = "relay");
        json to_json() const;
        // The host of url: the name of the relay that its grants carry.
        std::string relay_name() const;
    };

}
}

#endif // ALBIREO_TRAINING_CORE_GRANT_H_
