// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_KEYS_H_
#define ALBIREO_TRAINING_CORE_KEYS_H_

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

/*
    The cryptography of the exchanges, on the primitives of Mbed TLS that Albireo uses already:
    ECDSA and ECDH on P-256, HKDF with SHA-256, AES-256-GCM, and a generator seeded by the
    entropy of the system. Every secret is a std::string of raw bytes.
*/

namespace albireo
{
namespace training
{

    class crypto_error : public std::runtime_error
    {
    public:
        explicit crypto_error(const std::string& what) : std::runtime_error(what) {}
    };

    // n bytes from a generator seeded by the entropy of the system.
    std::string random_bytes(size_t n);

    // Overwrites the bytes of a text with zeros, in a way the compiler keeps, and empties it.
    void wipe_text(std::string& s);

    std::string to_hex(const std::string& bytes);
    // Throws crypto_error on an odd length or on a character that is no hexadecimal digit.
    std::string from_hex(const std::string& hex);

    // The 32 bytes of SHA-256.
    std::string sha256(const std::string& data);

    std::string hmac_sha256(const std::string& key, const std::string& data);

    std::string hkdf_sha256(const std::string& ikm, const std::string& salt, const std::string& info, size_t n);

    /*!
        requires
            - key holds 32 bytes and nonce 12.
        ensures
            - aead_seal() returns the ciphertext of plaintext followed by its 16-byte tag.
            - aead_open() returns false, and leaves plaintext empty, when sealed was not sealed so
              with this key, this nonce and these associated data.
    !*/
    std::string aead_seal(const std::string& key, const std::string& nonce, const std::string& aad,
        const std::string& plaintext);
    bool aead_open(const std::string& key, const std::string& nonce, const std::string& aad,
        const std::string& sealed, std::string& plaintext);

    class secure_random
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                Numbers that no reader of what they produce can predict: the stream of AES-256 in counter
                mode under a key drawn from random_bytes(), read 64 bits at a time. It draws the noise of the
                privacy of an update, the votes of a student and the rounding of what it encodes, which a
                generator seeded by a few bytes would let the master that reads them strip away. Each object
                draws its own key; none is kept by a checkpoint.
        !*/
    public:
        secure_random();
        ~secure_random();
        secure_random(secure_random&&) noexcept;
        secure_random& operator=(secure_random&&) noexcept;
        secure_random(const secure_random&) = delete;
        secure_random& operator=(const secure_random&) = delete;

        uint64_t get_random_64bit_number();
        uint32_t get_random_32bit_number();
        // Uniform in [0, 1), on 53 bits.
        double get_random_double();
        // Of a standard normal distribution (the polar method of Marsaglia).
        double get_random_gaussian();

    private:
        struct state;
        std::unique_ptr<state> state_;
    };

    class key_pair
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                A key pair on P-256: it signs with ECDSA (SHA-256, deterministic per RFC 6979)
                and agrees on secrets with ECDH. Its public key travels in DER form and is named
                by key_id().
        !*/
    public:
        key_pair();
        ~key_pair();
        key_pair(key_pair&&) noexcept;
        key_pair& operator=(key_pair&&) noexcept;
        key_pair(const key_pair&) = delete;
        key_pair& operator=(const key_pair&) = delete;

        static key_pair generate();
        static key_pair from_private_pem(const std::string& pem);

        bool empty() const;
        std::string private_pem() const;
        std::string public_der() const;
        std::string public_pem() const;
        // The first 16 bytes of the SHA-256 of public_der(), in hexadecimal.
        std::string key_id() const;

        // The DER encoded ECDSA signature of the SHA-256 of data.
        std::string sign(const std::string& data) const;

        // The 32 bytes of the ECDH secret shared with the holder of peer_public_der.
        std::string agree(const std::string& peer_public_der) const;

    private:
        struct impl;
        std::unique_ptr<impl> p_;
    };

    std::string key_id_of(const std::string& public_der);

    // Whether public_der is a public key of P-256 whose point lies on the curve (0.12.0).
    bool is_public_key(const std::string& public_der);

    // Whether signature is the ECDSA signature of data by the key of public_der.
    bool verify(const std::string& public_der, const std::string& data, const std::string& signature);

    /*!
        ensures
            - wrap_for() seals secret for the holder of recipient_public_der: an ephemeral key
              agrees with it, HKDF-SHA-256 derives a key from the agreement, its public key and
              context, and AES-256-GCM seals the secret, context as associated data.
            - unwrap_with() returns false when wrapped was not made for this key and context.
    !*/
    std::string wrap_for(const std::string& recipient_public_der, const std::string& secret,
        const std::string& context);
    bool unwrap_with(const key_pair& recipient, const std::string& wrapped, const std::string& context,
        std::string& secret);

    struct infrastructure_keys
    {
        std::string lookup_id;        // hexadecimal; under which the relay lists the sessions of the master
        std::string join_key;         // 32 bytes; writes a subscription on the relay, whose hash it keeps
    };

    /*!
        requires
            - fingerprint holds 64 hexadecimal digits: the identity of the master of the infrastructure.
        ensures
            - Returns what that fingerprint derives, each value under its own label of HKDF: where the
              relay lists the sessions of this master, and what writes a subscription to one of them.
            - Neither value is a secret, the fingerprint being published: they say which infrastructure
              a message belongs to, and the quotas of the relay, with the master that attaches its
              students one by one, are what bounds who writes to it. Nothing of a session is kept from
              the relay by them, and no secret is carried to a student to be typed there.
        throws
            - crypto_error when fingerprint is not 64 hexadecimal digits.
    !*/
    infrastructure_keys derive_infrastructure_keys(const std::string& fingerprint);

}
}

#endif // ALBIREO_TRAINING_CORE_KEYS_H_
