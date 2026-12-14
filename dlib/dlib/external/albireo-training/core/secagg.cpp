// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "secagg.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>

#include <mbedtls/aes.h>

namespace albireo
{
namespace training
{
namespace secure_aggregation
{
    namespace
    {
        // GF(2^8) over the polynomial of AES, 0x11B, through the powers of its generator 3.
        struct field
        {
            unsigned char exp[512];
            unsigned char log[256];
            field()
            {
                unsigned x = 1;
                for (int i = 0; i < 255; ++i)
                {
                    exp[i] = static_cast<unsigned char>(x);
                    log[x] = static_cast<unsigned char>(i);
                    // x times 3: x times 2, reduced, plus x.
                    unsigned twice = x << 1;
                    if (twice & 0x100)
                        twice ^= 0x11B;
                    x = twice ^ x;
                }
                for (int i = 255; i < 512; ++i)
                    exp[i] = exp[i - 255];
                log[0] = 0;
            }
            unsigned char mul(unsigned char a, unsigned char b) const
            {
                return a == 0 || b == 0 ? 0 : exp[log[a] + log[b]];
            }
            unsigned char div(unsigned char a, unsigned char b) const
            {
                return a == 0 ? 0 : exp[log[a] + 255 - log[b]];
            }
        };

        const field& gf()
        {
            static const field f;
            return f;
        }

        // A generator of numbers from a seed, the same on every computer: HMAC-SHA-256 of a counter.
        class seeded_numbers
        {
        public:
            seeded_numbers(const std::string& seed, const std::string& label) : key_(sha256(label + "\n" + seed)) {}
            uint64_t next()
            {
                const std::string block = hmac_sha256(key_, std::to_string(counter_++));
                uint64_t v = 0;
                for (int i = 0; i < 8; ++i)
                    v = (v << 8) | static_cast<unsigned char>(block[static_cast<size_t>(i)]);
                return v;
            }
            // A number below n, n above zero; the bias of the remainder is below n / 2^64.
            size_t below(size_t n) { return static_cast<size_t>(next() % static_cast<uint64_t>(n)); }
        private:
            std::string key_;
            uint64_t counter_ = 0;
        };

        std::string salt_of(const std::string& session, long long round, const std::string& attempt)
        {
            return "albireo-training secure aggregation\n" + session + "\n" + std::to_string(round) + "\n" +
                to_hex(attempt);
        }

        std::string box_data(const std::string& session, long long round, const std::string& attempt, size_t from,
            size_t to)
        {
            return salt_of(session, round, attempt) + "\n" + std::to_string(from) + "\n" + std::to_string(to);
        }

        bool ascending_within(const std::vector<size_t>& ranks, size_t members)
        {
            for (size_t i = 0; i < ranks.size(); ++i)
                if (ranks[i] >= members || (i > 0 && ranks[i] <= ranks[i - 1]))
                    return false;
            return true;
        }

        const size_t box_bytes = 12 + seed_bytes + 16;

        /*
            Removes from in the members of the edges until no edge keeps both of its members: each time the
            member in the most edges left, the higher rank on a tie. Returns those removed, in that order.
        */
        std::vector<size_t> cover(const std::vector<std::pair<size_t, size_t>>& edges, std::vector<unsigned char>& in)
        {
            std::vector<size_t> removed;
            while (true)
            {
                std::map<size_t, size_t> degree;
                for (const auto& e : edges)
                    if (in[e.first] && in[e.second])
                    {
                        ++degree[e.first];
                        ++degree[e.second];
                    }
                if (degree.empty())
                    return removed;
                size_t worst = 0, most = 0;
                for (const auto& d : degree)
                    if (d.second >= most)
                    {
                        most = d.second;
                        worst = d.first;
                    }
                in[worst] = 0;
                removed.push_back(worst);
            }
        }

        // Removes from in, again and again, the members left with fewer neighbours in it than threshold.
        void prune(const std::vector<std::vector<size_t>>& neighbours, size_t threshold, std::vector<unsigned char>& in)
        {
            for (bool changed = true; changed;)
            {
                changed = false;
                for (size_t u = 0; u < in.size(); ++u)
                {
                    if (!in[u])
                        continue;
                    size_t near = 0;
                    for (size_t j : neighbours[u])
                        near += in[j] ? 1 : 0;
                    if (near < threshold)
                    {
                        in[u] = 0;
                        changed = true;
                    }
                }
            }
        }

        // The next set of k indices below n in lexicographic order, false after the last one.
        bool next_combination(std::vector<size_t>& at, size_t n)
        {
            const size_t k = at.size();
            for (size_t i = k; i-- > 0;)
                if (at[i] < n - k + i)
                {
                    ++at[i];
                    for (size_t j = i + 1; j < k; ++j)
                        at[j] = at[j - 1] + 1;
                    return true;
                }
            return false;
        }

        /*
            The seed that threshold of the shares give back and that matches commitment, trying the first
            threshold shares, then the sets that leave out one, two and three of them. wrong then holds the
            positions of the shares that do not lie on the polynomial of that seed.
        */
        template <typename commit>
        bool rebuild(const std::vector<std::pair<unsigned char, std::string>>& shares, size_t threshold,
            const std::string& commitment, const commit& commit_of, std::string& seed, std::vector<size_t>& wrong)
        {
            wrong.clear();
            const size_t n = shares.size();
            if (threshold < 1 || n < threshold)
                return false;
            for (size_t out = 0; out <= std::min<size_t>(3, n - threshold); ++out)
            {
                std::vector<size_t> left(out);
                for (size_t i = 0; i < out; ++i)
                    left[i] = i;
                do
                {
                    std::vector<std::pair<unsigned char, std::string>> chosen;
                    for (size_t i = 0, l = 0; i < n && chosen.size() < threshold; ++i)
                    {
                        if (l < out && left[l] == i)
                        {
                            ++l;
                            continue;
                        }
                        chosen.push_back(shares[i]);
                    }
                    const std::string candidate = combine(chosen);
                    if (commit_of(candidate) != commitment)
                        continue;
                    seed = candidate;
                    // A share lies on the polynomial when it gives the seed back with threshold - 1 of the others.
                    for (size_t i = 0; i < n; ++i)
                    {
                        std::vector<std::pair<unsigned char, std::string>> check;
                        for (const auto& c : chosen)
                            if (check.size() + 1 < threshold && c.first != shares[i].first)
                                check.push_back(c);
                        check.push_back(shares[i]);
                        if (check.size() != threshold || combine(check) != seed)
                            wrong.push_back(i);
                    }
                    return true;
                } while (out > 0 && next_combination(left, n));
            }
            return false;
        }
    }

    size_t degree_for(size_t members)
    {
        if (members <= 17)
            return members > 0 ? members - 1 : 0;
        size_t bits = 0;
        while ((size_t(1) << bits) < members)
            ++bits;
        return std::min(members - 1, 4 * bits) & ~size_t(1);
    }

    size_t threshold_for(size_t neighbours)
    {
        return neighbours / 2 + 1;
    }

    std::vector<std::vector<size_t>> neighbours(size_t members, size_t degree, const std::string& seed)
    {
        if (members > max_members)
            throw crypto_error("secure aggregation: more members than a round holds");
        std::vector<std::vector<size_t>> out(members);
        if (members == 0)
            return out;
        const size_t half = degree / 2;
        if (degree >= members - 1 || 2 * half >= members - 1)
        {
            for (size_t r = 0; r < members; ++r)
                for (size_t o = 0; o < members; ++o)
                    if (o != r)
                        out[r].push_back(o);
            return out;
        }
        // The ranks around a cycle in the order of a permutation drawn from the seed.
        std::vector<size_t> cycle(members);
        for (size_t i = 0; i < members; ++i)
            cycle[i] = i;
        seeded_numbers numbers(seed, "graph");
        for (size_t i = members - 1; i > 0; --i)
            std::swap(cycle[i], cycle[numbers.below(i + 1)]);
        for (size_t p = 0; p < members; ++p)
            for (size_t d = 1; d <= half; ++d)
            {
                out[cycle[p]].push_back(cycle[(p + d) % members]);
                out[cycle[p]].push_back(cycle[(p + members - d) % members]);
            }
        for (std::vector<size_t>& n : out)
            std::sort(n.begin(), n.end());
        return out;
    }

    std::vector<std::string> split(const std::string& secret, size_t threshold, const std::vector<unsigned char>& xs)
    {
        if (threshold < 1 || threshold > xs.size() || xs.size() > 255)
            throw crypto_error("secure aggregation: a threshold out of the shares");
        for (size_t i = 0; i < xs.size(); ++i)
        {
            if (xs[i] == 0)
                throw crypto_error("secure aggregation: a share at x = 0");
            for (size_t j = 0; j < i; ++j)
                if (xs[j] == xs[i])
                    throw crypto_error("secure aggregation: two shares at the same x");
        }
        const field& f = gf();
        std::vector<std::string> shares(xs.size(), std::string(secret.size(), '\0'));
        // A polynomial of degree threshold - 1 per byte, its constant the byte of the secret.
        const std::string coefficients = threshold > 1 ? random_bytes(secret.size() * (threshold - 1)) : std::string();
        for (size_t b = 0; b < secret.size(); ++b)
            for (size_t k = 0; k < xs.size(); ++k)
            {
                // Horner, from the highest coefficient down to the byte of the secret.
                unsigned char y = 0;
                for (size_t c = threshold - 1; c > 0; --c)
                    y = static_cast<unsigned char>(f.mul(y, xs[k]) ^
                        static_cast<unsigned char>(coefficients[b * (threshold - 1) + (c - 1)]));
                y = static_cast<unsigned char>(f.mul(y, xs[k]) ^ static_cast<unsigned char>(secret[b]));
                shares[k][b] = static_cast<char>(y);
            }
        return shares;
    }

    std::string combine(const std::vector<std::pair<unsigned char, std::string>>& shares)
    {
        if (shares.empty())
            throw crypto_error("secure aggregation: no share to combine");
        const size_t bytes = shares[0].second.size();
        for (size_t i = 0; i < shares.size(); ++i)
        {
            if (shares[i].first == 0 || shares[i].second.size() != bytes)
                throw crypto_error("secure aggregation: shares of different sizes or at x = 0");
            for (size_t j = 0; j < i; ++j)
                if (shares[j].first == shares[i].first)
                    throw crypto_error("secure aggregation: two shares at the same x");
        }
        const field& f = gf();
        // The Lagrange coefficient of each share at x = 0: the product of x_m / (x_m - x_j), minus being xor.
        std::vector<unsigned char> weight(shares.size());
        for (size_t j = 0; j < shares.size(); ++j)
        {
            unsigned char w = 1;
            for (size_t m = 0; m < shares.size(); ++m)
                if (m != j)
                    w = f.mul(w, f.div(shares[m].first, static_cast<unsigned char>(shares[m].first ^ shares[j].first)));
            weight[j] = w;
        }
        std::string secret(bytes, '\0');
        for (size_t b = 0; b < bytes; ++b)
        {
            unsigned char y = 0;
            for (size_t j = 0; j < shares.size(); ++j)
                y = static_cast<unsigned char>(y ^ f.mul(weight[j], static_cast<unsigned char>(shares[j].second[b])));
            secret[b] = static_cast<char>(y);
        }
        return secret;
    }

    void add_stream(std::vector<uint32_t>& values, const std::string& seed, bool subtract)
    {
        if (seed.size() != seed_bytes)
            throw crypto_error("secure aggregation: a seed of another size than 32 bytes");
        mbedtls_aes_context aes;
        mbedtls_aes_init(&aes);
        struct release
        {
            mbedtls_aes_context& a;
            ~release() { mbedtls_aes_free(&a); }
        } released{aes};
        if (mbedtls_aes_setkey_enc(&aes, reinterpret_cast<const unsigned char*>(seed.data()), 256) != 0)
            throw crypto_error("secure aggregation: the key of a stream");
        unsigned char counter[16] = {0}, block[16] = {0};
        size_t offset = 0;
        const size_t chunk = 16384;
        std::vector<unsigned char> zeros(4 * chunk, 0), stream(4 * chunk);
        for (size_t at = 0; at < values.size(); at += chunk)
        {
            const size_t n = std::min(chunk, values.size() - at);
            if (mbedtls_aes_crypt_ctr(&aes, 4 * n, &offset, counter, block, zeros.data(), stream.data()) != 0)
                throw crypto_error("secure aggregation: the stream of a mask");
            for (size_t k = 0; k < n; ++k)
            {
                const unsigned char* p = &stream[4 * k];
                const uint32_t r = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                    (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
                values[at + k] = subtract ? values[at + k] - r : values[at + k] + r;
            }
        }
    }

    std::string mask_seed(const std::string& agreed, const std::string& session, long long round,
        const std::string& attempt, size_t a, size_t b)
    {
        return hkdf_sha256(agreed, salt_of(session, round, attempt),
            "mask\n" + std::to_string(std::min(a, b)) + "\n" + std::to_string(std::max(a, b)), seed_bytes);
    }

    std::string box_key(const std::string& agreed, const std::string& session, long long round,
        const std::string& attempt, size_t from, size_t to)
    {
        return hkdf_sha256(agreed, salt_of(session, round, attempt),
            "box\n" + std::to_string(from) + "\n" + std::to_string(to), 32);
    }

    std::string seed_commitment(const std::string& session, long long round, const std::string& attempt,
        size_t rank, const std::string& seed)
    {
        return sha256(salt_of(session, round, attempt) + "\nseed\n" + std::to_string(rank) + "\n" + seed);
    }

    std::string pair_commitment(const std::string& session, long long round, const std::string& attempt,
        size_t a, size_t b, const std::string& seed)
    {
        return sha256(salt_of(session, round, attempt) + "\npair\n" + std::to_string(std::min(a, b)) + "\n" +
            std::to_string(std::max(a, b)) + "\n" + seed);
    }

    double scale_for(double bound, size_t members)
    {
        if (!(bound > 0) || !std::isfinite(bound) || members == 0)
            throw crypto_error("secure aggregation: the bound of the values or the members of a round");
        // Each value rounds up by one at most: the sum keeps one unit per member to spare.
        const double scale = std::floor((2147483647.0 - static_cast<double>(members)) /
            (static_cast<double>(members) * bound));
        if (!(scale >= 1))
            throw crypto_error("secure aggregation: a bound of the values too large for the members of a round");
        return scale;
    }

    std::vector<uint32_t> encode(const std::vector<float>& values, double bound, size_t members, secure_random& rnd)
    {
        const double scale = scale_for(bound, members);
        std::vector<uint32_t> out(values.size());
        for (size_t k = 0; k < values.size(); ++k)
        {
            double v = static_cast<double>(values[k]);
            v = std::isfinite(v) ? std::max(-bound, std::min(bound, v)) : 0.0;
            const double scaled = v * scale;
            const double low = std::floor(scaled);
            const long long whole = static_cast<long long>(low) + (rnd.get_random_double() < scaled - low ? 1 : 0);
            out[k] = static_cast<uint32_t>(whole);
        }
        return out;
    }

    std::vector<double> decode_sum(const std::vector<uint32_t>& sum, double bound, size_t members)
    {
        const double scale = scale_for(bound, members);
        std::vector<double> out(sum.size());
        for (size_t k = 0; k < sum.size(); ++k)
        {
            const double whole = sum[k] >= 0x80000000u ? static_cast<double>(sum[k]) - 4294967296.0 :
                static_cast<double>(sum[k]);
            out[k] = whole / scale;
        }
        return out;
    }

    coordinates coordinates_for(size_t dimension, double fraction, const std::string& seed)
    {
        coordinates c;
        c.dimension = dimension;
        if (!(fraction > 0) || fraction >= 1 || dimension == 0)
            return c;
        c.stride = std::max<size_t>(1, static_cast<size_t>(std::llround(1.0 / fraction)));
        seeded_numbers numbers(seed, "coordinates");
        c.offset = numbers.below(std::min(c.stride, dimension));
        return c;
    }

    // ---------------------------------------------------------------------------------------

    member_round::member_round(const std::string& session, long long round, size_t rank,
        const std::vector<std::string>& roster, const std::string& attempt)
        : session_(session), attempt_(attempt), round_(round), rank_(rank), roster_(roster)
    {
        if (roster.size() < min_members || roster.size() > max_members || rank >= roster.size())
            throw crypto_error("secure aggregation: a round of 3 to 255 members, this one among them");
        // Two members of one key would share the masks of their pairs, which would then cancel out.
        std::vector<std::string> keys = roster;
        std::sort(keys.begin(), keys.end());
        if (std::adjacent_find(keys.begin(), keys.end()) != keys.end())
            throw crypto_error("secure aggregation: two members of a round with the same key");
        neighbours_ = neighbours(roster.size(), degree_for(roster.size()), attempt);
        threshold_ = threshold_for(neighbours_[rank].size());
        self_seed_ = random_bytes(seed_bytes);
    }

    std::string member_round::agreed_with(const key_pair& agree, size_t other) const
    {
        return agree.agree(roster_[other]);
    }

    std::vector<std::pair<size_t, std::string>> member_round::boxes(const key_pair& agree) const
    {
        const std::vector<size_t>& near = neighbours_[rank_];
        std::vector<unsigned char> xs;
        for (size_t j : near)
            xs.push_back(static_cast<unsigned char>(j + 1));
        const std::vector<std::string> shares = split(self_seed_, threshold_, xs);
        std::vector<std::pair<size_t, std::string>> out;
        for (size_t k = 0; k < near.size(); ++k)
        {
            const std::string key = box_key(agreed_with(agree, near[k]), session_, round_, attempt_, rank_, near[k]);
            const std::string nonce = random_bytes(12);
            out.push_back(std::make_pair(near[k],
                nonce + aead_seal(key, nonce, box_data(session_, round_, attempt_, rank_, near[k]), shares[k])));
        }
        return out;
    }

    std::string member_round::commitment() const
    {
        return seed_commitment(session_, round_, attempt_, rank_, self_seed_);
    }

    std::vector<std::pair<size_t, std::string>> member_round::pair_commitments(const key_pair& agree) const
    {
        std::vector<std::pair<size_t, std::string>> out;
        for (size_t j : neighbours_[rank_])
            out.push_back(std::make_pair(j, pair_commitment(session_, round_, attempt_, rank_, j,
                mask_seed(agreed_with(agree, j), session_, round_, attempt_, rank_, j))));
        return out;
    }

    bool member_round::take_boxes(const key_pair& agree, const std::vector<size_t>& u2,
        const std::vector<std::pair<size_t, std::string>>& routed, std::vector<size_t>& complaints)
    {
        complaints.clear();
        if (!u2_.empty() || !ascending_within(u2, roster_.size()) || !std::binary_search(u2.begin(), u2.end(), rank_))
            return false;
        // Its neighbours in u2, never itself, against the threshold: below it the master could read a sum of
        // too few members.
        const std::vector<size_t>& near = neighbours_[rank_];
        size_t near_in_u2 = 0;
        for (size_t j : near)
            near_in_u2 += std::binary_search(u2.begin(), u2.end(), j) ? 1 : 0;
        if (near_in_u2 < threshold_)
            return false;
        std::vector<unsigned char> opened(roster_.size(), 0);
        std::set<size_t> seen;
        for (const auto& box : routed)
        {
            const size_t from = box.first;
            // A box from a member outside u2, from no neighbour, or a second one from the same member.
            if (!std::binary_search(u2.begin(), u2.end(), from) ||
                    !std::binary_search(near.begin(), near.end(), from) || !seen.insert(from).second)
                return false;
            std::string share;
            if (box.second.size() != box_bytes)
                continue;
            const std::string key = box_key(agreed_with(agree, from), session_, round_, attempt_, from, rank_);
            if (aead_open(key, box.second.substr(0, 12), box_data(session_, round_, attempt_, from, rank_),
                    box.second.substr(12), share) && share.size() == seed_bytes)
                opened[from] = 1;
        }
        // A neighbour of u2 whose box is missing or does not open: this member masks with it all the same, and
        // the master leaves one of the two out of the sum.
        for (size_t j : near)
            if (std::binary_search(u2.begin(), u2.end(), j) && !opened[j])
                complaints.push_back(j);
        opened_ = opened;
        u2_.assign(roster_.size(), 0);
        for (size_t r : u2)
            u2_[r] = 1;
        return true;
    }

    std::vector<uint32_t> member_round::mask(const key_pair& agree, std::vector<uint32_t> values) const
    {
        if (u2_.empty())
            throw crypto_error("secure aggregation: an input masked before the boxes of the round");
        add_stream(values, self_seed_, false);
        for (size_t j : neighbours_[rank_])
            if (u2_[j])
                add_stream(values, mask_seed(agreed_with(agree, j), session_, round_, attempt_, rank_, j), rank_ > j);
        return values;
    }

    bool member_round::reveal(const key_pair& agree, const std::vector<size_t>& survivors,
        const std::vector<size_t>& dropped, std::vector<std::pair<size_t, std::string>>& keys,
        std::vector<std::pair<size_t, std::string>>& seeds)
    {
        keys.clear();
        seeds.clear();
        if (revealed_ || u2_.empty())
            return false;
        // The first lists this member reads are the ones it answers, or none.
        revealed_ = true;
        if (!ascending_within(survivors, roster_.size()) || !ascending_within(dropped, roster_.size()) ||
                !std::binary_search(survivors.begin(), survivors.end(), rank_))
            return false;
        // The two lists split u2 between them, with nothing outside it.
        std::vector<unsigned char> seen(roster_.size(), 0);
        for (size_t r : survivors)
            seen[r] = 1;
        for (size_t r : dropped)
        {
            if (seen[r])
                return false;
            seen[r] = 2;
        }
        for (size_t r = 0; r < roster_.size(); ++r)
            if ((seen[r] != 0) != (u2_[r] != 0))
                return false;
        // A threshold of surviving neighbours, never this member, each one whose box opened for this member.
        size_t near = 0;
        for (size_t j : neighbours_[rank_])
            if (seen[j] == 1)
            {
                if (!opened_[j])
                    return false;
                ++near;
            }
        if (near < threshold_)
            return false;
        // The key of the box of a surviving neighbour, which the master opens on the box that neighbour signed.
        for (size_t j : neighbours_[rank_])
        {
            if (seen[j] == 1)
                keys.push_back(std::make_pair(j, box_key(agreed_with(agree, j), session_, round_, attempt_, j,
                    rank_)));
            else if (seen[j] == 2)
                seeds.push_back(std::make_pair(j, mask_seed(agreed_with(agree, j), session_, round_, attempt_, rank_,
                    j)));
        }
        return true;
    }

    // ---------------------------------------------------------------------------------------

    master_round::master_round(size_t members, size_t dimension, const std::string& session, long long round,
        const std::string& attempt)
        : session_(session), attempt_(attempt), round_(round), members_(members), dimension_(dimension)
    {
        if (members < min_members || members > max_members)
            throw crypto_error("secure aggregation: a round of 3 to 255 members");
        neighbours_ = neighbours(members, degree_for(members), attempt);
        threshold_ = threshold_for(neighbours_[0].size());
        u2_.assign(members, 0);
        inputs_.assign(members, 0);
        pending_.assign(members, 0);
        survivors_.assign(members, 0);
        dropped_.assign(members, 0);
        revealed_.assign(members, 0);
    }

    bool master_round::take_boxes(size_t from, const std::vector<std::pair<size_t, std::string>>& boxes,
        const std::string& commitment, const std::vector<std::pair<size_t, std::string>>& pairs)
    {
        if (boxes_closed_ || from >= members_ || boxes_.count(from) || commitment.size() != seed_bytes)
            return false;
        const std::vector<size_t>& near = neighbours_[from];
        if (boxes.size() != near.size() || pairs.size() != near.size())
            return false;
        for (size_t k = 0; k < near.size(); ++k)
            if (boxes[k].first != near[k] || boxes[k].second.size() != box_bytes || pairs[k].first != near[k] ||
                    pairs[k].second.size() != seed_bytes)
                return false;
        boxes_[from] = boxes;
        commitments_[from] = commitment;
        for (const auto& p : pairs)
            pair_commitments_[std::make_pair(from, p.first)] = p.second;
        return true;
    }

    std::vector<size_t> master_round::close_boxes()
    {
        if (!boxes_closed_)
        {
            boxes_closed_ = true;
            for (const auto& b : boxes_)
                u2_[b.first] = 1;
            // Two members that committed to different seeds for their pair would leave its mask in the sum.
            std::vector<std::pair<size_t, size_t>> edges;
            for (size_t u = 0; u < members_; ++u)
                for (size_t j : neighbours_[u])
                    if (u2_[u] && j > u && u2_[j] && pair_commitments_.at(std::make_pair(u, j)) !=
                            pair_commitments_.at(std::make_pair(j, u)))
                        edges.push_back(std::make_pair(u, j));
            const std::vector<unsigned char> before = u2_;
            cover(edges, u2_);
            for (const auto& e : edges)
            {
                fault f;
                f.rank = !u2_[e.first] && before[e.first] ? e.first : e.second;
                f.other = f.rank == e.first ? e.second : e.first;
                f.conflict = true;
                f.what = "left out of the round: its commitment to the seed of a pair and the one of the other "
                    "member differ, and nothing tells which of the two is wrong";
                faults_.push_back(f);
            }
            prune(neighbours_, threshold_, u2_);
        }
        std::vector<size_t> u2;
        for (size_t r = 0; r < members_; ++r)
            if (u2_[r])
                u2.push_back(r);
        return u2;
    }

    std::vector<std::pair<size_t, std::string>> master_round::routed_to(size_t rank) const
    {
        std::vector<std::pair<size_t, std::string>> out;
        if (rank >= members_)
            return out;
        for (size_t from : neighbours_[rank])
        {
            const auto b = boxes_.find(from);
            if (b == boxes_.end() || !u2_[from])
                continue;
            for (const auto& box : b->second)
                if (box.first == rank)
                    out.push_back(std::make_pair(from, box.second));
        }
        return out;
    }

    bool master_round::take_input(size_t from, const std::vector<uint32_t>& masked,
        const std::vector<size_t>& complaints)
    {
        if (!boxes_closed_ || inputs_closed_ || from >= members_ || !u2_[from] || inputs_[from] ||
                masked.size() != dimension_)
            return false;
        for (size_t i = 0; i < complaints.size(); ++i)
        {
            const size_t j = complaints[i];
            if ((i > 0 && j <= complaints[i - 1]) || j >= members_ || !u2_[j] ||
                    !std::binary_search(neighbours_[from].begin(), neighbours_[from].end(), j))
                return false;
        }
        if (total_.empty())
            total_.assign(dimension_, 0u);
        for (size_t k = 0; k < dimension_; ++k)
            total_[k] += masked[k];
        inputs_[from] = 1;
        complaints_[from] = complaints;
        return true;
    }

    void master_round::close_inputs(std::vector<size_t>& survivors, std::vector<size_t>& dropped,
        std::vector<size_t>& removed)
    {
        if (!inputs_closed_ && boxes_closed_)
        {
            inputs_closed_ = true;
            std::vector<unsigned char> kept(members_, 0);
            for (size_t u = 0; u < members_; ++u)
                kept[u] = u2_[u] && inputs_[u];
            // A complaint leaves one of its two members out: its share of the other's seed is missing.
            std::vector<std::pair<size_t, size_t>> edges;
            for (const auto& c : complaints_)
                for (size_t j : c.second)
                    if (kept[c.first] && kept[j])
                        edges.push_back(std::make_pair(c.first, j));
            const std::vector<unsigned char> before = kept;
            cover(edges, kept);
            for (const auto& e : edges)
            {
                fault f;
                f.rank = !kept[e.first] && before[e.first] ? e.first : e.second;
                f.other = f.rank == e.first ? e.second : e.first;
                f.conflict = true;
                f.what = "left out of the sum: a box between it and the other member did not open, and nothing "
                    "tells which of the two failed";
                faults_.push_back(f);
            }
            prune(neighbours_, threshold_, kept);
            for (size_t u = 0; u < members_; ++u)
            {
                survivors_[u] = kept[u];
                dropped_[u] = u2_[u] && !kept[u];
                pending_[u] = dropped_[u] && inputs_[u];
            }
        }
        survivors.clear();
        dropped.clear();
        removed.clear();
        for (size_t r = 0; r < members_; ++r)
        {
            if (survivors_[r])
                survivors.push_back(r);
            else if (dropped_[r])
                dropped.push_back(r);
            if (pending_[r])
                removed.push_back(r);
        }
    }

    bool master_round::subtract_input(size_t from, const std::vector<uint32_t>& masked)
    {
        if (!inputs_closed_ || from >= members_ || !pending_[from] || masked.size() != dimension_)
            return false;
        for (size_t k = 0; k < dimension_; ++k)
            total_[k] -= masked[k];
        pending_[from] = 0;
        return true;
    }

    bool master_round::take_reveal(size_t from, const std::vector<std::pair<size_t, std::string>>& keys,
        const std::vector<std::pair<size_t, std::string>>& seeds)
    {
        if (!inputs_closed_ || from >= members_ || !survivors_[from] || revealed_[from])
            return false;
        // Exactly a key for each surviving neighbour and a seed for each dropped one, in ascending order.
        std::vector<size_t> want_keys, want_seeds;
        for (size_t j : neighbours_[from])
            if (survivors_[j])
                want_keys.push_back(j);
            else if (dropped_[j])
                want_seeds.push_back(j);
        if (keys.size() != want_keys.size() || seeds.size() != want_seeds.size())
            return false;
        for (size_t k = 0; k < keys.size(); ++k)
            if (keys[k].first != want_keys[k] || keys[k].second.size() != seed_bytes)
                return false;
        for (size_t k = 0; k < seeds.size(); ++k)
            if (seeds[k].first != want_seeds[k] || seeds[k].second.size() != seed_bytes)
                return false;
        for (const auto& k : keys)
            keys_[std::make_pair(k.first, from)] = k.second;
        for (const auto& s : seeds)
            seeds_[std::make_pair(from, s.first)] = s.second;
        revealed_[from] = 1;
        return true;
    }

    std::vector<size_t> master_round::silent() const
    {
        std::vector<size_t> out;
        for (size_t r = 0; r < members_; ++r)
            if (inputs_closed_ && survivors_[r] && !revealed_[r])
                out.push_back(r);
        return out;
    }

    bool master_round::unmask(std::vector<uint32_t>& sum)
    {
        if (!inputs_closed_)
            return false;
        for (size_t u = 0; u < members_; ++u)
            if (pending_[u])
                return false;
        const auto blame = [this](size_t rank, size_t other, const std::string& what) {
            fault f;
            f.rank = rank;
            f.other = other;
            f.what = what;
            faults_.push_back(f);
        };
        std::map<size_t, std::string> self_seeds;
        for (size_t u = 0; u < members_; ++u)
        {
            if (!survivors_[u])
                continue;
            // The shares of the self seed of u, from the boxes u signed for its surviving neighbours, each opened
            // with the key its holder revealed: a key that does not open its box is the fault of its revealer.
            std::vector<std::pair<unsigned char, std::string>> shares;
            const auto& sealed = boxes_.at(u);
            for (const auto& box : sealed)
            {
                const size_t v = box.first;
                const auto k = keys_.find(std::make_pair(u, v));
                if (!survivors_[v] || k == keys_.end())
                    continue;
                std::string share;
                if (!aead_open(k->second, box.second.substr(0, 12), box_data(session_, round_, attempt_, u, v),
                        box.second.substr(12), share) || share.size() != seed_bytes)
                {
                    blame(v, u, "revealed a key that does not open the box the other member sealed for it");
                    continue;
                }
                shares.push_back(std::make_pair(static_cast<unsigned char>(v + 1), share));
            }
            if (shares.size() < threshold_)
                return false;
            std::string seed;
            std::vector<size_t> wrong;
            const auto commit_of = [this, u](const std::string& candidate) {
                return seed_commitment(session_, round_, attempt_, u, candidate);
            };
            // Every share comes from a box u signed: one off the polynomial of its seed, or a seed that matches no
            // set of them, is the fault of u.
            if (!rebuild(shares, threshold_, commitments_.at(u), commit_of, seed, wrong))
            {
                blame(u, static_cast<size_t>(-1), "sealed shares of its self seed that its commitment does not "
                    "confirm");
                return false;
            }
            for (size_t w : wrong)
                blame(u, static_cast<size_t>(shares[w].first) - 1, "sealed for the other member a share off the "
                    "polynomial of its self seed");
            self_seeds[u] = seed;
            for (size_t d : neighbours_[u])
            {
                if (!dropped_[d])
                    continue;
                const auto p = seeds_.find(std::make_pair(u, d));
                if (p == seeds_.end())
                    return false;
                if (pair_commitment(session_, round_, attempt_, u, d, p->second) !=
                        pair_commitments_.at(std::make_pair(u, d)))
                {
                    blame(u, d, "revealed a seed of its pair with the other member that its commitment does not "
                        "confirm");
                    return false;
                }
            }
        }
        sum = total_.empty() ? std::vector<uint32_t>(dimension_, 0u) : total_;
        for (const auto& s : self_seeds)
            add_stream(sum, s.second, true);
        // A survivor added the mask it shares with a dropped neighbour of a higher rank and took away the
        // one it shares with a neighbour of a lower rank: the opposite takes them out.
        for (const auto& p : seeds_)
            add_stream(sum, p.second, p.first.first < p.first.second);
        return true;
    }
}
}
}
