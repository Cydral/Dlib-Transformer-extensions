// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_WIRE_H_
#define ALBIREO_TRAINING_CORE_WIRE_H_

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "../../albireo/common/json.h"
#include "keys.h"
#include "schema.h"

/*
    The forms of the exchanges. Every message is an envelope in canonical JSON, signed by its
    sender: the session, the type, the epoch of the content key, a sequence number, the sender and
    the recipient, the time and a body whose schema the type fixes. The signed envelope then
    travels sealed:
        - under the content key of its epoch for what a master sends to all its students;
        - for one key, with an ephemeral agreement, for what goes to one participant (the updates
          of a student to its master, the acceptance of a student with its content key);
        - in clear, signed only, for the description of a public session, which the relay lists.
    The relay sees opaque blobs and the identifiers that route them.

    Large values (states of models, updates, summaries of curvature) travel as objects: chunks of
    8 MiB sealed with AES-256-GCM under a key of their own, whose position and number are bound to
    each chunk, and a manifest, itself a signed message, which gives the size and the SHA-256 of
    each sealed chunk. A receiver checks every size against its bounds before any allocation, and
    every chunk against the manifest before it opens it.
*/

namespace albireo
{
namespace training
{

    // The types of messages, and who may send each of them.
    enum class sender_role { master, student };
    bool known_message_type(const std::string& type, sender_role& role);

    struct envelope
    {
        std::string session;      // 32 hexadecimal digits
        std::string type;
        long long epoch = 0;      // of the content key
        long long seq = 0;        // of the sender, from 1, increasing
        std::string from;         // key_id() of the signing key of the sender
        std::string to;           // key_id() of the recipient, or "*" for every member
        long long time = 0;       // seconds since 1970, by the clock of the sender
        json body;
    };

    // Limits of the documents a program reads.
    const size_t max_message_bytes = 64 * 1024;
    const size_t max_chunk_bytes = 8 * 1024 * 1024;

    /*!
        ensures
            - Returns the envelope in canonical JSON followed by the signature of signer, framed
              as "ATS1", the length of the envelope on 4 bytes, the envelope, the length of the
              signature on 2 bytes and the signature.
            - Throws schema_error when the body does not follow the schema of its type.
    !*/
    std::string sign_envelope(const envelope& e, const key_pair& signer);

    // The key_id() that the envelope of a signed blob names, before any check; empty when the blob is malformed.
    std::string signer_of(const std::string& signed_blob);

    /*!
        ensures
            - Checks the signature of the blob with signer_public_der, then reads the envelope in
              canonical form and the body against the schema of its type.
            - Throws schema_error when any of this fails, or when the envelope names another key
              than signer_public_der as its sender.
    !*/
    envelope open_signed(const std::string& signed_blob, const std::string& signer_public_der);

    // Checks body against the schema of the type; throws schema_error.
    void check_body(const std::string& type, const json& body);

    /*!
        ensures
            - Returns the public signing key that the body of a "subscribe" blob gives, read before
              any check, when it is the key the envelope names as its sender; empty otherwise. The
              key then checks the signature of the blob (open_signed()), which proves that the
              sender holds its private part.
    !*/
    std::string subscription_key_of(const std::string& signed_blob);

    /*!
        ensures
            - Returns, in hexadecimal, the proof that a student belongs to the organization of a
              session: the HMAC-SHA-256, under the proof key of the organization, of the session,
              of the key_id() of the signing key of the master and of the one of the student, so
              that a proof serves one subscription to one session only.
    !*/
    std::string membership_proof(const std::string& proof_key, const std::string& session,
        const std::string& master_key_id, const std::string& student_key_id);

    /*!
        ensures
            - seal_description() returns the signed description as the relay keeps it: in clear for
              a public session (empty description_key), sealed with AES-256-GCM under the
              description key of its organization otherwise.
            - open_description() opens it, checks its signature with the signing key its body gives
              and that it names session, the one the relay served it for, and returns the envelope;
              a description proves only that its signer holds that key, and, sealed, that it comes
              from a member of the organization.
            - Throw schema_error when the description is malformed, altered, sealed under another key
              or of another session.
    !*/
    std::string seal_description(const std::string& signed_blob, const std::string& description_key);
    envelope open_description(const std::string& stored, const std::string& description_key,
        const std::string& session);

    /*!
        ensures
            - seal_for_session() seals a signed blob under the content key of an epoch, the
              session and the epoch bound to it.
            - open_for_session() opens it with the key that key_of_epoch() returns for its epoch,
              and throws schema_error when the key is unknown or the blob was not sealed so.
    !*/
    std::string seal_for_session(const std::string& signed_blob, const std::string& session,
        long long epoch, const std::string& content_key);
    std::string open_for_session(const std::string& sealed, const std::string& session,
        const std::function<std::string(long long)>& key_of_epoch, long long& epoch);

    // The same for one recipient, through wrap_for() and unwrap_with(); context binds the session.
    std::string seal_for_key(const std::string& signed_blob, const std::string& recipient_public_der,
        const std::string& session);
    std::string open_for_key(const std::string& sealed, const key_pair& recipient, const std::string& session);

    struct object_manifest
    {
        std::string object_id;              // 32 hexadecimal digits
        std::string kind;                   // state, delta, curvature, traces, corpus
        long long size = 0;                 // bytes of the plain object
        long long chunk_size = 0;
        std::vector<std::string> chunks;    // SHA-256 of each sealed chunk, in hexadecimal
        std::string wrapped_key;            // in base64 when the key goes to one recipient, empty otherwise

        json to_json() const;
        // Throws schema_error; max_size bounds the size an object may declare.
        static object_manifest from_json(const json& value, long long max_size, const std::string& path);
    };

    // The key of an object sent to every member, derived from the content key of its epoch.
    std::string object_key_for(const std::string& content_key, const std::string& object_id);

    struct sealed_object
    {
        object_manifest manifest;
        std::vector<std::string> chunks;
    };

    /*!
        requires
            - key holds 32 bytes, object_id 32 hexadecimal digits.
        ensures
            - Cuts data into chunks of chunk_size bytes and seals each with the key, its nonce
              made of its position and its associated data of the identifier, its position, the
              number of chunks and the size.
    !*/
    sealed_object seal_object(const std::string& data, const std::string& kind, const std::string& object_id,
        const std::string& key, size_t chunk_size = max_chunk_bytes);

    /*!
        ensures
            - Checks each chunk against the manifest, opens it, and returns the object.
            - Throws schema_error when a chunk is missing, altered, out of place, or when the
              object does not have the size its manifest declares.
    !*/
    std::string open_object(const object_manifest& m, const std::vector<std::string>& chunks,
        const std::string& key);

    // A new identifier of 16 random bytes, in hexadecimal.
    std::string new_identifier();

}
}

#endif // ALBIREO_TRAINING_CORE_WIRE_H_
