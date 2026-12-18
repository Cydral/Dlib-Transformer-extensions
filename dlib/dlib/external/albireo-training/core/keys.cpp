// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "keys.h"

#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

#include <mbedtls/aes.h>
#include <mbedtls/ctr_drbg.h>
#include <mbedtls/ecdh.h>
#include <mbedtls/ecp.h>
#include <mbedtls/entropy.h>
#include <mbedtls/gcm.h>
#include <mbedtls/hkdf.h>
#include <mbedtls/md.h>
#include <mbedtls/pk.h>
#include <mbedtls/platform_util.h>
#include <mbedtls/sha256.h>
#include <psa/crypto.h>

namespace albireo
{
namespace training
{

    namespace
    {
        const unsigned char* bytes_of(const std::string& s)
        {
            return reinterpret_cast<const unsigned char*>(s.data());
        }

        // The generator every function of this file draws from, seeded once.
        class generator
        {
        public:
            static generator& get()
            {
                static generator g;
                return g;
            }

            // Draws n bytes, by requests the generator accepts (MBEDTLS_CTR_DRBG_MAX_REQUEST each).
            int fill(unsigned char* out, size_t n)
            {
                std::lock_guard<std::mutex> lock(m_);
                while (n > 0)
                {
                    const size_t k = n < MBEDTLS_CTR_DRBG_MAX_REQUEST ? n : MBEDTLS_CTR_DRBG_MAX_REQUEST;
                    const int status = mbedtls_ctr_drbg_random(&drbg_, out, k);
                    if (status != 0)
                        return status;
                    out += k;
                    n -= k;
                }
                return 0;
            }

            static int callback(void* self, unsigned char* out, size_t n)
            {
                return static_cast<generator*>(self)->fill(out, n);
            }

        private:
            generator()
            {
                psa_crypto_init();
                mbedtls_entropy_init(&entropy_);
                mbedtls_ctr_drbg_init(&drbg_);
                static const char personal[] = "albireo-training";
                if (mbedtls_ctr_drbg_seed(&drbg_, mbedtls_entropy_func, &entropy_,
                        reinterpret_cast<const unsigned char*>(personal), sizeof(personal) - 1) != 0)
                    throw crypto_error("the random generator cannot be seeded");
                mbedtls_ctr_drbg_set_prediction_resistance(&drbg_, MBEDTLS_CTR_DRBG_PR_OFF);
            }
            ~generator()
            {
                mbedtls_ctr_drbg_free(&drbg_);
                mbedtls_entropy_free(&entropy_);
            }

            std::mutex m_;
            mbedtls_entropy_context entropy_;
            mbedtls_ctr_drbg_context drbg_;
        };

        int rng(void* p, unsigned char* out, size_t n)
        {
            return generator::callback(p, out, n);
        }

        void* rng_state()
        {
            return &generator::get();
        }

        void put_u16(std::string& out, size_t v)
        {
            out += static_cast<char>((v >> 8) & 0xff);
            out += static_cast<char>(v & 0xff);
        }

        // Parses a public key in DER form; throws crypto_error when it is no point of P-256.
        void parse_public(mbedtls_pk_context& pk, const std::string& der)
        {
            if (der.empty() || mbedtls_pk_parse_public_key(&pk, bytes_of(der), der.size()) != 0 ||
                mbedtls_pk_get_type(&pk) != MBEDTLS_PK_ECKEY ||
                mbedtls_ecp_keypair_get_group_id(mbedtls_pk_ec(pk)) != MBEDTLS_ECP_DP_SECP256R1)
                throw crypto_error("public key of P-256 expected");
        }
    }

    std::string random_bytes(size_t n)
    {
        std::string out(n, '\0');
        if (n && generator::get().fill(reinterpret_cast<unsigned char*>(&out[0]), n) != 0)
            throw crypto_error("the random generator failed");
        return out;
    }

    void wipe_text(std::string& s)
    {
        if (!s.empty())
            mbedtls_platform_zeroize(&s[0], s.size());
        s.clear();
    }

    std::string to_hex(const std::string& bytes)
    {
        static const char* digits = "0123456789abcdef";
        std::string out;
        out.reserve(bytes.size() * 2);
        for (unsigned char b : bytes)
        {
            out += digits[b >> 4];
            out += digits[b & 15];
        }
        return out;
    }

    std::string from_hex(const std::string& hex)
    {
        if (hex.size() % 2 != 0)
            throw crypto_error("hexadecimal of odd length");
        auto value = [](char c) -> int
        {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            throw crypto_error("hexadecimal digit expected");
        };
        std::string out(hex.size() / 2, '\0');
        for (size_t i = 0; i < out.size(); ++i)
            out[i] = static_cast<char>(value(hex[2 * i]) * 16 + value(hex[2 * i + 1]));
        return out;
    }

    std::string sha256(const std::string& data)
    {
        unsigned char h[32];
        mbedtls_sha256(bytes_of(data), data.size(), h, 0);
        return std::string(reinterpret_cast<const char*>(h), 32);
    }

    std::string hmac_sha256(const std::string& key, const std::string& data)
    {
        unsigned char out[32];
        if (mbedtls_md_hmac(mbedtls_md_info_from_type(MBEDTLS_MD_SHA256), bytes_of(key), key.size(), bytes_of(data),
                data.size(), out) != 0)
            throw crypto_error("HMAC failed");
        return std::string(reinterpret_cast<const char*>(out), 32);
    }

    std::string hkdf_sha256(const std::string& ikm, const std::string& salt, const std::string& info, size_t n)
    {
        std::string out(n, '\0');
        if (mbedtls_hkdf(mbedtls_md_info_from_type(MBEDTLS_MD_SHA256), bytes_of(salt), salt.size(), bytes_of(ikm),
                ikm.size(), bytes_of(info), info.size(), reinterpret_cast<unsigned char*>(&out[0]), n) != 0)
            throw crypto_error("HKDF failed");
        return out;
    }

    std::string aead_seal(const std::string& key, const std::string& nonce, const std::string& aad,
        const std::string& plaintext)
    {
        if (key.size() != 32 || nonce.size() != 12)
            throw crypto_error("AES-256-GCM takes a key of 32 bytes and a nonce of 12");
        std::string out(plaintext.size() + 16, '\0');
        mbedtls_gcm_context gcm;
        mbedtls_gcm_init(&gcm);
        unsigned char* o = reinterpret_cast<unsigned char*>(&out[0]);
        const bool ok = mbedtls_gcm_setkey(&gcm, MBEDTLS_CIPHER_ID_AES, bytes_of(key), 256) == 0 &&
            mbedtls_gcm_crypt_and_tag(&gcm, MBEDTLS_GCM_ENCRYPT, plaintext.size(), bytes_of(nonce), 12,
                bytes_of(aad), aad.size(), bytes_of(plaintext), o, 16, o + plaintext.size()) == 0;
        mbedtls_gcm_free(&gcm);
        if (!ok)
            throw crypto_error("AES-256-GCM failed");
        return out;
    }

    bool aead_open(const std::string& key, const std::string& nonce, const std::string& aad,
        const std::string& sealed, std::string& plaintext)
    {
        plaintext.clear();
        if (key.size() != 32 || nonce.size() != 12 || sealed.size() < 16)
            return false;
        const size_t n = sealed.size() - 16;
        std::string out(n, '\0');
        mbedtls_gcm_context gcm;
        mbedtls_gcm_init(&gcm);
        const bool ok = mbedtls_gcm_setkey(&gcm, MBEDTLS_CIPHER_ID_AES, bytes_of(key), 256) == 0 &&
            mbedtls_gcm_auth_decrypt(&gcm, n, bytes_of(nonce), 12, bytes_of(aad), aad.size(), bytes_of(sealed) + n,
                16, bytes_of(sealed), reinterpret_cast<unsigned char*>(n ? &out[0] : nullptr)) == 0;
        mbedtls_gcm_free(&gcm);
        if (ok)
            plaintext.swap(out);
        return ok;
    }

    struct secure_random::state
    {
        mbedtls_aes_context aes;
        unsigned char counter[16] = {0}, block[16] = {0};
        size_t offset = 0;
        unsigned char stream[4096];
        size_t used = sizeof(stream);
        double spare = 0;
        bool has_spare = false;

        state()
        {
            mbedtls_aes_init(&aes);
            const std::string key = random_bytes(32);
            if (mbedtls_aes_setkey_enc(&aes, bytes_of(key), 256) != 0)
                throw crypto_error("the key of a random stream");
        }
        ~state() { mbedtls_aes_free(&aes); }

        void refill()
        {
            static const unsigned char zeros[sizeof(stream)] = {0};
            if (mbedtls_aes_crypt_ctr(&aes, sizeof(stream), &offset, counter, block, zeros, stream) != 0)
                throw crypto_error("the random stream failed");
            used = 0;
        }
    };

    secure_random::secure_random() : state_(new state()) {}
    secure_random::~secure_random() {}
    secure_random::secure_random(secure_random&& other) noexcept : state_(std::move(other.state_)) {}
    secure_random& secure_random::operator=(secure_random&& other) noexcept
    {
        state_ = std::move(other.state_);
        return *this;
    }

    uint64_t secure_random::get_random_64bit_number()
    {
        if (state_->used + 8 > sizeof(state_->stream))
            state_->refill();
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i)
            v = (v << 8) | state_->stream[state_->used + static_cast<size_t>(i)];
        state_->used += 8;
        return v;
    }

    uint32_t secure_random::get_random_32bit_number()
    {
        return static_cast<uint32_t>(get_random_64bit_number() >> 32);
    }

    double secure_random::get_random_double()
    {
        return static_cast<double>(get_random_64bit_number() >> 11) * (1.0 / 9007199254740992.0);
    }

    double secure_random::get_random_gaussian()
    {
        if (state_->has_spare)
        {
            state_->has_spare = false;
            return state_->spare;
        }
        double u = 0, v = 0, s = 0;
        do
        {
            u = 2 * get_random_double() - 1;
            v = 2 * get_random_double() - 1;
            s = u * u + v * v;
        } while (s >= 1 || s == 0);
        const double f = std::sqrt(-2 * std::log(s) / s);
        state_->spare = v * f;
        state_->has_spare = true;
        return u * f;
    }

    struct key_pair::impl
    {
        mbedtls_pk_context pk;
        impl() { mbedtls_pk_init(&pk); }
        ~impl() { mbedtls_pk_free(&pk); }
    };

    key_pair::key_pair() {}
    key_pair::~key_pair() {}
    key_pair::key_pair(key_pair&& other) noexcept : p_(std::move(other.p_)) {}
    key_pair& key_pair::operator=(key_pair&& other) noexcept
    {
        p_ = std::move(other.p_);
        return *this;
    }

    bool key_pair::empty() const
    {
        return !p_;
    }

    key_pair key_pair::generate()
    {
        key_pair k;
        k.p_.reset(new impl());
        if (mbedtls_pk_setup(&k.p_->pk, mbedtls_pk_info_from_type(MBEDTLS_PK_ECKEY)) != 0 ||
            mbedtls_ecp_gen_key(MBEDTLS_ECP_DP_SECP256R1, mbedtls_pk_ec(k.p_->pk), rng, rng_state()) != 0)
            throw crypto_error("the key pair cannot be generated");
        return k;
    }

    key_pair key_pair::from_private_pem(const std::string& pem)
    {
        key_pair k;
        k.p_.reset(new impl());
        if (mbedtls_pk_parse_key(&k.p_->pk, reinterpret_cast<const unsigned char*>(pem.c_str()), pem.size() + 1,
                nullptr, 0, rng, rng_state()) != 0 ||
            mbedtls_pk_get_type(&k.p_->pk) != MBEDTLS_PK_ECKEY ||
            mbedtls_ecp_keypair_get_group_id(mbedtls_pk_ec(k.p_->pk)) != MBEDTLS_ECP_DP_SECP256R1)
            throw crypto_error("private key of P-256 expected");
        return k;
    }

    std::string key_pair::private_pem() const
    {
        if (!p_)
            throw crypto_error("empty key pair");
        std::vector<unsigned char> buf(1024);
        if (mbedtls_pk_write_key_pem(&p_->pk, buf.data(), buf.size()) != 0)
            throw crypto_error("the private key cannot be written");
        std::string out(reinterpret_cast<const char*>(buf.data()));
        std::memset(buf.data(), 0, buf.size());
        return out;
    }

    std::string key_pair::public_pem() const
    {
        if (!p_)
            throw crypto_error("empty key pair");
        std::vector<unsigned char> buf(512);
        if (mbedtls_pk_write_pubkey_pem(&p_->pk, buf.data(), buf.size()) != 0)
            throw crypto_error("the public key cannot be written");
        return std::string(reinterpret_cast<const char*>(buf.data()));
    }

    std::string key_pair::public_der() const
    {
        if (!p_)
            throw crypto_error("empty key pair");
        unsigned char buf[256];
        const int n = mbedtls_pk_write_pubkey_der(&p_->pk, buf, sizeof(buf));
        if (n <= 0)
            throw crypto_error("the public key cannot be written");
        // The function writes at the end of the buffer.
        return std::string(reinterpret_cast<const char*>(buf + sizeof(buf) - n), static_cast<size_t>(n));
    }

    std::string key_id_of(const std::string& public_der)
    {
        return to_hex(sha256(public_der).substr(0, 16));
    }

    bool is_public_key(const std::string& public_der)
    {
        psa_crypto_init();
        mbedtls_pk_context pk;
        mbedtls_pk_init(&pk);
        mbedtls_ecp_group grp;
        mbedtls_ecp_point q;
        mbedtls_mpi d;
        mbedtls_ecp_group_init(&grp);
        mbedtls_ecp_point_init(&q);
        mbedtls_mpi_init(&d);
        bool ok = false;
        try
        {
            parse_public(pk, public_der);
            ok = mbedtls_ecp_export(mbedtls_pk_ec(pk), &grp, &d, &q) == 0 && mbedtls_ecp_check_pubkey(&grp, &q) == 0;
        }
        catch (const crypto_error&)
        {
            ok = false;
        }
        mbedtls_mpi_free(&d);
        mbedtls_ecp_point_free(&q);
        mbedtls_ecp_group_free(&grp);
        mbedtls_pk_free(&pk);
        return ok;
    }

    std::string key_pair::key_id() const
    {
        return key_id_of(public_der());
    }

    std::string key_pair::sign(const std::string& data) const
    {
        if (!p_)
            throw crypto_error("empty key pair");
        const std::string h = sha256(data);
        unsigned char sig[MBEDTLS_PK_SIGNATURE_MAX_SIZE];
        size_t n = 0;
        if (mbedtls_pk_sign(&p_->pk, MBEDTLS_MD_SHA256, bytes_of(h), h.size(), sig, sizeof(sig), &n, rng,
                rng_state()) != 0)
            throw crypto_error("the signature failed");
        return std::string(reinterpret_cast<const char*>(sig), n);
    }

    std::string key_pair::agree(const std::string& peer_public_der) const
    {
        if (!p_)
            throw crypto_error("empty key pair");
        mbedtls_pk_context peer;
        mbedtls_pk_init(&peer);
        mbedtls_ecp_group grp, peer_grp;
        mbedtls_mpi d, z, peer_d;
        mbedtls_ecp_point q, own_q;
        mbedtls_ecp_group_init(&grp);
        mbedtls_ecp_group_init(&peer_grp);
        mbedtls_mpi_init(&d);
        mbedtls_mpi_init(&z);
        mbedtls_mpi_init(&peer_d);
        mbedtls_ecp_point_init(&q);
        mbedtls_ecp_point_init(&own_q);
        std::string out;
        bool ok = false;
        try
        {
            parse_public(peer, peer_public_der);
            const mbedtls_ecp_keypair* mine = mbedtls_pk_ec(p_->pk);
            const mbedtls_ecp_keypair* theirs = mbedtls_pk_ec(peer);
            unsigned char buf[32];
            ok = mbedtls_ecp_export(mine, &grp, &d, &own_q) == 0 &&
                mbedtls_ecp_export(theirs, &peer_grp, &peer_d, &q) == 0 &&
                mbedtls_ecp_check_pubkey(&grp, &q) == 0 &&
                mbedtls_ecdh_compute_shared(&grp, &z, &q, &d, rng, rng_state()) == 0 &&
                mbedtls_mpi_write_binary(&z, buf, sizeof(buf)) == 0;
            if (ok)
                out.assign(reinterpret_cast<const char*>(buf), sizeof(buf));
            std::memset(buf, 0, sizeof(buf));
        }
        catch (...)
        {
            ok = false;
        }
        mbedtls_ecp_point_free(&own_q);
        mbedtls_ecp_point_free(&q);
        mbedtls_mpi_free(&peer_d);
        mbedtls_mpi_free(&z);
        mbedtls_mpi_free(&d);
        mbedtls_ecp_group_free(&peer_grp);
        mbedtls_ecp_group_free(&grp);
        mbedtls_pk_free(&peer);
        if (!ok)
            throw crypto_error("the key agreement failed");
        return out;
    }

    bool verify(const std::string& public_der, const std::string& data, const std::string& signature)
    {
        psa_crypto_init();
        mbedtls_pk_context pk;
        mbedtls_pk_init(&pk);
        bool ok = false;
        try
        {
            parse_public(pk, public_der);
            const std::string h = sha256(data);
            ok = !signature.empty() && mbedtls_pk_verify(&pk, MBEDTLS_MD_SHA256, bytes_of(h), h.size(),
                bytes_of(signature), signature.size()) == 0;
        }
        catch (const crypto_error&)
        {
            ok = false;
        }
        mbedtls_pk_free(&pk);
        return ok;
    }

    namespace
    {
        std::string wrap_key(const std::string& shared, const std::string& ephemeral_der, const std::string& context)
        {
            return hkdf_sha256(shared, ephemeral_der, std::string("albireo-training wrap\n") + context, 32);
        }
    }

    std::string wrap_for(const std::string& recipient_public_der, const std::string& secret,
        const std::string& context)
    {
        const key_pair ephemeral = key_pair::generate();
        const std::string der = ephemeral.public_der();
        const std::string key = wrap_key(ephemeral.agree(recipient_public_der), der, context);
        const std::string nonce = random_bytes(12);
        std::string out;
        put_u16(out, der.size());
        out += der;
        out += nonce;
        out += aead_seal(key, nonce, context, secret);
        return out;
    }

    bool unwrap_with(const key_pair& recipient, const std::string& wrapped, const std::string& context,
        std::string& secret)
    {
        secret.clear();
        if (wrapped.size() < 2)
            return false;
        const size_t n = (static_cast<unsigned char>(wrapped[0]) << 8) | static_cast<unsigned char>(wrapped[1]);
        if (n == 0 || wrapped.size() < 2 + n + 12 + 16)
            return false;
        const std::string der = wrapped.substr(2, n);
        const std::string nonce = wrapped.substr(2 + n, 12);
        try
        {
            const std::string key = wrap_key(recipient.agree(der), der, context);
            return aead_open(key, nonce, context, wrapped.substr(2 + n + 12), secret);
        }
        catch (const crypto_error&)
        {
            return false;
        }
    }

    infrastructure_keys derive_infrastructure_keys(const std::string& fingerprint)
    {
        if (fingerprint.size() != 64 ||
                fingerprint.find_first_not_of("0123456789abcdef") != std::string::npos)
            throw crypto_error("an identity is named by 64 hexadecimal digits");
        infrastructure_keys k;
        const std::string salt = "albireo-training infrastructure";
        k.lookup_id = to_hex(hkdf_sha256(fingerprint, salt, "lookup", 16));
        k.join_key = hkdf_sha256(fingerprint, salt, "join", 32);
        return k;
    }

}
}
