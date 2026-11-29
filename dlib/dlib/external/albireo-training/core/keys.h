// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_KEYS_H_
#define ALBIREO_TRAINING_CORE_KEYS_H_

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

    struct organization_keys
    {
        std::string lookup_id;        // hexadecimal; the only value the relay ever holds
        std::string proof_key;        // 32 bytes; proves the membership to a master
        std::string description_key;  // 32 bytes; encrypts the description of the session
        std::string join_key;         // 32 bytes; admits a member on the relay, which keeps its hash only
    };

    // What a 32-byte organization key derives, each value under its own label of HKDF.
    organization_keys derive_organization_keys(const std::string& organization_key);

}
}

#endif // ALBIREO_TRAINING_CORE_KEYS_H_
