// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_WIRE_H_
#define ALBIREO_TRAINING_CORE_WIRE_H_

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "../../albireo/common/json.h"
#include "identity.h"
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
        - in clear, signed by the identity of the master, for the description of a session, which
          the relay lists under the lookup identifier of its infrastructure.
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

    // The languages of the dialogues of a distillation: en, fr, de, es, it (distillation_languages(), distillation.h).
    const std::vector<std::string>& dialogue_languages();
    /*
        The tasks of the examples on passages (D30): summary, explanation, questions, translation, tool_calls, and
        those of the synthetic data of D18, paraphrase, continuation, expansion, instructions and conversation
        (distillation_tasks(), distillation.h).
    */
    const std::vector<std::string>& dialogue_tasks();
    // The tasks that write texts for a foundation (D18): translation, paraphrase, continuation and expansion.
    const std::vector<std::string>& text_tasks();

    // The reasons a student gives for a teacher it cannot use (D25), in the report it sends its master.
    const std::vector<std::string>& teacher_unavailable_reasons();

    /*
        The names a student gives its master of what it holds otherwise than the configuration of the students of
        that master (managed_configuration::deviations(), 0.14.0): "policy.<member>" and "resources.<member>" for each
        member those objects write, "folders", "collection" and "available".
    */
    const std::vector<std::string>& managed_deviation_names();

    // Whether state is the "managed" member of a report as check_body() reads it.
    bool managed_report_form(const json& state);

    /*!
        requires
            - body is the body of a "teacher" message as the wire checked it, or null.
        ensures
            - Returns the model of the teacher a student writes its dialogues with: the only one the body
              lists, or one drawn by the weights from the SHA-256 of key_id and the revision of the body, so
              that a student never chooses its teacher and draws the same one again for the same revision.
            - Returns an empty string for a null body.
    !*/
    std::string drawn_teacher(const json& body, const std::string& key_id);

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

    /*!
        ensures
            - open_signed() in two steps: verified_text() checks the signature of the blob with
              signer_public_der and gives the text it signs, throwing schema_error when the blob is
              malformed or the signature does not verify; read_signed() reads that text as
              open_signed() does, throwing schema_error.
            - other_version, when given, receives whether the text names a version of the protocol
              or a type of message that this program does not know, as an honest program of another
              version may send: a refusal of such a text says nothing against its signer.
    !*/
    std::string verified_text(const std::string& signed_blob, const std::string& signer_public_der);
    envelope read_signed(const std::string& text, const std::string& signer_public_der, bool* other_version);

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
            - description_attestation() returns what the identity of a master signs to bind the keys of
              one of its sessions to itself: the session, then its signing and agreement keys.
            - open_description() opens the description the relay served, checks its signature with the
              signing key its body gives, that it names session, the one the relay served it for, and
              that the identity it carries is the one this computer pinned, or the one a chain of
              successions led to from it, and that this identity signed the keys of the session. It
              returns the envelope.
            - Throw schema_error when the description is malformed, altered, of another session, or of
              a master other than the one the computer holds.
    !*/
    std::string description_attestation(const std::string& session, const std::string& sign_der,
        const std::string& agree_der);

    /*!
        ensures
            - Returns what the durable identity of a computer signs to bind the keys of one of its
              subscriptions to itself: the session, then the signing and agreement keys of the
              subscription. A master reads it in each request, so that what its administrator decided
              for a computer holds for every key that computer subscribes with.
    !*/
    std::string subscription_attestation(const std::string& session, const std::string& sign_der,
        const std::string& agree_der);
    envelope open_description(const std::string& stored, const std::string& session,
        const identity_state& identity);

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
