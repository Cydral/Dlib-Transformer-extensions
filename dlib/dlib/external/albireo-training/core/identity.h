// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_IDENTITY_H_
#define ALBIREO_TRAINING_CORE_IDENTITY_H_

#include <string>
#include <vector>

#include "../../albireo/common/json.h"

/*
    The identity of the master of an infrastructure: one key pair, generated on its computer, whose
    private half never leaves it. Only the fingerprint of its public half is published, and every
    student pins that fingerprint when it is installed: a student takes up a session only when its
    description is signed by the identity it pinned, or by one that a chain of successions leads to
    from that identity. Neither the relay nor anyone able to write to it can then pass for the master,
    since none of them holds the private half, and no secret has to be carried to a student and typed
    there.

    An act of succession names the key that follows and is signed by the key it follows, so that a
    master rolls its identity without anything being distributed again to its students: each follows
    the chain from the fingerprint it pinned and keeps the identity the chain reaches. An act of
    revocation is signed by the identity it revokes; a student that reads it takes up nothing more from
    that identity, nor from any succession out of it. Losing the private half leaves
    no signature possible, so the students are then pinned again on a new fingerprint, published as
    the first one was: an empty chain and a fresh fingerprint, which is bounded work on a published
    value and never a program to build and hand out again.

    Every act carries the public key it is signed by, which is what lets a student check an act
    against a fingerprint alone: the fingerprint of that key must be the one the student holds, and
    the signature must be that key's. The acts of an infrastructure are public, in any order, and a
    student that reads none of them stays on the identity it pinned.
*/

namespace albireo
{
namespace training
{
    // 64 hexadecimal digits, the SHA-256 of a DER public key: what names an identity in the open.
    std::string fingerprint_of(const std::string& public_der);

    struct identity_act
    {
        std::string kind;              // "succession" or "revocation"
        std::string by_public_der;     // the identity that signs the act
        std::string to_public_der;     // the identity that follows it, for a succession
        long long issued = 0;          // seconds since 1970
        std::string reason;            // of a revocation: printable ASCII, 128 bytes at most

        json to_json() const;
        // Throws schema_error on any member outside the schema or value outside its bounds.
        static identity_act from_json(const json& value);
    };

    /*!
        ensures
            - Returns the act as "<payload>.<signature>", both in base64url, the payload a JSON object
              and the signature its ECDSA P-256 signature with SHA-256 (DER) by identity_private_pem,
              whose public half the act names in by_public_der.
        throws
            - std::runtime_error when the key cannot sign or does not match by_public_der,
              schema_error when the act leaves its schema.
    !*/
    std::string sign_act(const identity_act& act, const std::string& identity_private_pem);

    // What reading the acts of an infrastructure from a pinned fingerprint reaches.
    struct identity_state
    {
        std::string fingerprint;       // of the identity in force, the pinned one when no act follows it
        std::string public_der;        // of that identity, empty when no act named it
        long long issued = 0;          // of the act that brought it, 0 for the pinned identity
        bool revoked = false;          // that identity is revoked: nothing of it is taken up
        std::string reason;            // of the revocation
        long long successions = 0;     // acts of succession followed from the pinned fingerprint
    };

    /*!
        requires
            - pinned holds 64 hexadecimal digits.
        ensures
            - Follows the acts from pinned: an act of succession signed by the identity in force moves
              it to the key that act names, unless an act of revocation signed by that identity marks it
              revoked, which no succession out of it then undoes; two successions out of one identity
              toward two different keys mark it revoked too. Acts come in any order, which changes
              nothing of what the chain reaches, and a chain that would come back to an identity it
              already left stops there. Returns what the chain reaches.
            - An act that is not well formed, that is not signed by the identity it names, or that no
              identity of the chain signs, is left out without stopping the reading: the acts are
              public, so anything may be published beside them.
        throws
            - std::invalid_argument when pinned is not 64 hexadecimal digits.
    !*/
    identity_state follow_acts(const std::string& pinned, const std::vector<std::string>& acts);

    /*!
        ensures
            - Returns whether public_der is the identity in force of state, which is not revoked, and
              signature the signature of data by it. The key comes with the data it signs, which is
              what lets a student that has read no act at all check a description against the
              fingerprint it pinned and nothing else.
    !*/
    bool signed_by_identity(const identity_state& state, const std::string& public_der,
        const std::string& data, const std::string& signature);

    /*
        The file a master gives the installation of its students (0.14.0, albireo-training-student.json): the
        fingerprint of its identity, which the computer pins, its public key, the address of the relay when the
        infrastructure uses another one than the default, and the configuration of its students with its revision,
        all signed by that identity. The installer puts it in the folder of the state of the component, where the
        service takes it at its next start: the computer then follows that master, joins its sessions on its own and
        applies that configuration, without a step of its administrator. Whoever deploys the file chooses the master
        the computers follow, as the copy of a fingerprint chose it before.
    */
    struct student_setup
    {
        std::string fingerprint;    // 64 hexadecimal digits
        std::string public_der;     // whose fingerprint it is
        std::string relay;          // the address of the relay, empty for the default one
        json managed;               // {"revision", "configuration"} (managed_configuration), null for none
        long long created = 0;      // seconds since 1970
    };

    // The file, its payload signed by the identity whose private key is given (PEM).
    std::string write_student_setup(const student_setup& s, const std::string& identity_private_pem);

    /*!
        ensures
            - Returns the setup the file text holds, once its form, its bounds (64 KiB, a configuration of
              managed_configuration, a relay of relay_settings) and its signature by the identity it names check.
            - Throws schema_error otherwise.
    !*/
    student_setup read_student_setup(const std::string& text);
}
}

#endif // ALBIREO_TRAINING_CORE_IDENTITY_H_
