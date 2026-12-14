// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_SECAGG_H_
#define ALBIREO_TRAINING_CORE_SECAGG_H_

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "keys.h"

/*
    The secure aggregation of the updates of a round, after SecAgg+ (Bell et al., 2020, which follows
    Bonawitz et al., 2017): the master learns sums of the updates of the members that took part, each the sum
    of more members than the threshold of a neighbourhood, and nothing of any update by itself, as long as the
    members of the round follow the protocol, whatever lists the master sends them.

    Each member of the round holds its update as whole numbers modulo 2^32 and sends it masked: a mask of
    its own, drawn from a self seed b, and, for each of its neighbours in the graph of the round, a mask
    drawn from the secret it agrees with that neighbour, added by the member of the lower rank and taken
    away by the other, so that the masks of the pairs cancel in the sum. The member first shares b among
    its neighbours (Shamir, any threshold of the shares giving it back), each share sealed for its
    neighbour under a key the two agree on, which the master routes without reading, and commits to b and
    to the seed of each of its pairs. The members whose boxes came form u2; a member whose box does not open
    for a neighbour still masks with that neighbour and names it in its input, and the master leaves one of
    the two out of the sum. Once the masked inputs are in, the master names those it keeps (the survivors)
    and the others of u2 (the dropped); every survivor then reveals, for each surviving neighbour, the key of
    the box that neighbour sealed for it, and, for each dropped neighbour, the seed of the mask it shares
    with it. The master opens the boxes it routed with those keys, rebuilds every self seed from shares its
    commitment confirms, takes the self masks away and the masks of the pairs a dropped member left
    unmatched, and holds the sum. A box opened by its key is the one its owner signed: a share off the
    polynomial of a seed is the fault of its owner, a key that does not open a box the fault of its
    revealer, and a complaint or two commitments that differ name the two members, which the master cannot
    tell apart.

    A member counts its neighbours, never itself, against the threshold, both in u2 and among the survivors,
    answers the first lists it reads and no other, and never reveals both for the same neighbour. A master
    that sends different lists to different members then still needs, to read one input, a threshold of
    neighbours that call its member a survivor and as many others that call it dropped: more neighbours
    than it has.

    The agreements use the keys of the subscriptions (ECDH on P-256), every secret of a round derived from
    them by HKDF under the session, the round and its attempt (the seed the command of the round draws, new
    at each announcement), so that a seed revealed for one attempt says nothing of another. The graph is
    circulant over a permutation of the members drawn from that seed, each member the neighbour of the
    members at distances 1 to degree / 2 on both sides, every other member when the round holds at most
    degree + 1 of them; a self seed is rebuilt from threshold shares, a majority of the neighbours of its
    member.
*/

namespace albireo
{
namespace training
{
namespace secure_aggregation
{
    // The x-coordinates of the shares are the ranks plus one, over GF(2^8).
    const size_t max_members = 255;
    // The least members of a round: with two, each would read the update of the other in the sum.
    const size_t min_members = 3;
    // The bytes of a seed, of a share of one and of a commitment.
    const size_t seed_bytes = 32;

    // The degree of the graph of a round of members: every other member up to 16 of them, then four
    // times the bits of their count, an even number.
    size_t degree_for(size_t members);

    // The shares of a self seed a master needs, of the neighbours of its member: a majority of them.
    size_t threshold_for(size_t neighbours);

    /*!
        requires
            - members <= max_members
        ensures
            - Returns, for each rank, its neighbours in ascending order: those at distances 1 to degree / 2
              on both sides around a cycle of the ranks permuted by seed, every other rank when members <=
              degree + 1. The graph is symmetric and the same for every holder of seed.
    !*/
    std::vector<std::vector<size_t>> neighbours(size_t members, size_t degree, const std::string& seed);

    /*!
        requires
            - 1 <= threshold <= xs.size() <= 255, every x distinct and above 0
        ensures
            - Returns the share of secret for each x of xs, byte by byte over GF(2^8): any threshold of them
              give secret back through combine(), fewer tell nothing of it.
    !*/
    std::vector<std::string> split(const std::string& secret, size_t threshold, const std::vector<unsigned char>& xs);

    /*!
        ensures
            - Returns the secret the shares give, each a pair of its x-coordinate and its bytes.
            - Throws crypto_error when shares is empty, holds two shares of one x or shares of different
              sizes.
    !*/
    std::string combine(const std::vector<std::pair<unsigned char, std::string>>& shares);

    // Adds to values, modulo 2^32, the stream that the 32 bytes of seed give (AES-256 in counter mode), or
    // takes it away.
    void add_stream(std::vector<uint32_t>& values, const std::string& seed, bool subtract);

    /*
        What the members of a round derive under the session, the round and its attempt: the seed of the mask
        of a pair, from the secret its two members agree on and their two ranks; the key of the boxes one sends
        the other, which differs with the direction; and the commitments to a self seed and to the seed of a
        pair, against which the master checks what the survivors reveal.
    */
    std::string mask_seed(const std::string& agreed, const std::string& session, long long round,
        const std::string& attempt, size_t a, size_t b);
    std::string box_key(const std::string& agreed, const std::string& session, long long round,
        const std::string& attempt, size_t from, size_t to);
    std::string seed_commitment(const std::string& session, long long round, const std::string& attempt,
        size_t rank, const std::string& seed);
    std::string pair_commitment(const std::string& session, long long round, const std::string& attempt,
        size_t a, size_t b, const std::string& seed);

    /*!
        ensures
            - scale_for() returns the whole factor that the values of members members, each within
              [-bound, bound], take so that their sum stays within 31 bits; it throws crypto_error when that
              factor is below 1.
            - encode() returns the values as whole numbers modulo 2^32: each clamped to [-bound, bound],
              scaled and rounded at random to one of its two neighbouring numbers, so that the expectation of
              the sum is the sum of the values scaled.
    !*/
    double scale_for(double bound, size_t members);
    // What a member of a round did against the protocol: the member it names, the other member it involves
    // (none when it involves no other), whether nothing tells which of the two failed (a conflict, which the
    // master settles by leaving one of them out), and what.
    struct fault
    {
        size_t rank = 0;
        size_t other = static_cast<size_t>(-1);
        bool conflict = false;
        std::string what;
    };
    std::vector<uint32_t> encode(const std::vector<float>& values, double bound, size_t members, secure_random& rnd);
    // The sum of encoded values, read back: each whole number of 32 bits in two's complement, divided by
    // the scale.
    std::vector<double> decode_sum(const std::vector<uint32_t>& sum, double bound, size_t members);

    // The coordinates of the round that every member sends: one in stride from offset, the stride the
    // inverse of the share of the values sent, the offset drawn from the seed of the round.
    struct coordinates
    {
        size_t dimension = 0, stride = 1, offset = 0;
        size_t count() const { return offset < dimension ? (dimension - offset + stride - 1) / stride : 0; }
        size_t at(size_t k) const { return offset + k * stride; }
    };
    coordinates coordinates_for(size_t dimension, double fraction, const std::string& seed);

    class member_round
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                What one member does of a round: it shares its self seed among its neighbours, reads the
                shares they sent it, masks its input and answers the master that names the survivors and the
                dropped. It is not kept by the checkpoints: a member started again in the middle of a round
                takes no further part in it, which the others meet as a member that dropped.
        !*/
    public:
        member_round() = default;
        /*!
            requires
                - roster holds the agreement keys of the members of the round, in the order of their ranks,
                  rank the one of this member, 3 to 255 of them
            ensures
                - Draws the self seed of this member.
                - Throws crypto_error when two members of the roster hold the same key.
        !*/
        member_round(const std::string& session, long long round, size_t rank,
            const std::vector<std::string>& roster, const std::string& attempt);

        bool active() const { return !roster_.empty(); }
        long long round() const { return round_; }
        size_t rank() const { return rank_; }
        size_t members() const { return roster_.size(); }
        size_t threshold() const { return threshold_; }
        const std::vector<size_t>& neighbourhood() const { return neighbours_[rank_]; }

        // The shares of the self seed, one box per neighbour: pairs of its rank and the box, which is the
        // nonce followed by what AES-256-GCM sealed of the share.
        std::vector<std::pair<size_t, std::string>> boxes(const key_pair& agree) const;
        // The commitment to the self seed, and the one to the seed of each pair with a neighbour, in the
        // ascending order of their ranks.
        std::string commitment() const;
        std::vector<std::pair<size_t, std::string>> pair_commitments(const key_pair& agree) const;

        /*!
            ensures
                - Reads the boxes the master routed, those of the members whose boxes came (u2, ranks in
                  ascending order, this member among them).
                - Returns false, and keeps nothing, when u2 is out of form or does not hold this member, when
                  fewer of the neighbours of this member than the threshold are in u2, or when a box comes from
                  a member outside u2, from no neighbour or twice from one.
                - Otherwise keeps the share of every box that opens, and gives in complaints the neighbours in
                  u2 whose box is missing or does not open.
        !*/
        bool take_boxes(const key_pair& agree, const std::vector<size_t>& u2,
            const std::vector<std::pair<size_t, std::string>>& routed, std::vector<size_t>& complaints);

        // The input masked: values plus the self mask, plus or minus the mask of each neighbour of u2.
        std::vector<uint32_t> mask(const key_pair& agree, std::vector<uint32_t> values) const;

        /*!
            ensures
                - Answers the first lists it reads and no other: for each surviving neighbour, the key of the
                  box it sealed for this member, and for each dropped neighbour the seed of the mask the two
                  share.
                - Returns false, and reveals nothing, when this member already read lists, did not read the
                  boxes, is no survivor, when the two lists overlap or do not split u2, when fewer of its
                  neighbours than the threshold survive, or when a survivor is a neighbour whose box did not
                  open for it.
        !*/
        bool reveal(const key_pair& agree, const std::vector<size_t>& survivors, const std::vector<size_t>& dropped,
            std::vector<std::pair<size_t, std::string>>& keys, std::vector<std::pair<size_t, std::string>>& seeds);

    private:
        std::string agreed_with(const key_pair& agree, size_t other) const;

        std::string session_, attempt_;
        long long round_ = 0;
        size_t rank_ = 0, threshold_ = 0;
        std::vector<std::string> roster_;
        std::vector<std::vector<size_t>> neighbours_;
        std::string self_seed_;
        std::vector<unsigned char> u2_;                 // one flag per rank, once the boxes are read
        std::vector<unsigned char> opened_;             // the neighbours whose boxes opened for this member
        bool revealed_ = false;
    };

    class master_round
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                What the master does of a round: it routes the boxes of the shares, adds up the masked
                inputs as they come, names the survivors and the dropped, and takes the masks away with
                what the survivors reveal, once their commitments confirm it. It is not kept by the
                checkpoints: a master started again in the middle of a round rejects that round.
        !*/
    public:
        master_round() = default;
        master_round(size_t members, size_t dimension, const std::string& session, long long round,
            const std::string& attempt);

        bool active() const { return members_ > 0; }
        size_t members() const { return members_; }
        size_t threshold() const { return threshold_; }

        // The boxes of a member, its commitment and those of its pairs, once; false when they are not one per
        // neighbour, of their sizes, in the ascending order of the ranks.
        bool take_boxes(size_t from, const std::vector<std::pair<size_t, std::string>>& boxes,
            const std::string& commitment, const std::vector<std::pair<size_t, std::string>>& pairs);
        /*!
            ensures
                - Fixes u2 at the first call and returns it: the members whose boxes came, less one of the two
                  members of each pair whose commitments differ (the one in the most such pairs first) and
                  those left with fewer neighbours in u2 than the threshold.
        !*/
        std::vector<size_t> close_boxes();
        // The boxes addressed to rank by the members of u2.
        std::vector<std::pair<size_t, std::string>> routed_to(size_t rank) const;

        // The masked input of a member of u2, added to the sum, with the neighbours whose boxes did not open
        // for it; false when it comes twice, from outside u2, of another dimension, or names a member other than
        // its neighbours in u2.
        bool take_input(size_t from, const std::vector<uint32_t>& masked, const std::vector<size_t>& complaints);
        /*!
            ensures
                - Fixes the survivors and the dropped at the first call: the members of u2 whose input came,
                  less one of the two members of each complaint (the one in the most complaints first) and
                  those left with fewer surviving neighbours than the threshold; the dropped are the others of
                  u2.
                - removed holds the members left out whose input the sum holds: subtract_input() takes each
                  away before unmask() reads the sum.
        !*/
        void close_inputs(std::vector<size_t>& survivors, std::vector<size_t>& dropped, std::vector<size_t>& removed);
        bool subtract_input(size_t from, const std::vector<uint32_t>& masked);

        // The answer of a survivor, once: the keys of the boxes of its surviving neighbours and the seeds of its
        // pairs with the dropped; false when it holds what the survivors and the dropped do not ask.
        bool take_reveal(size_t from, const std::vector<std::pair<size_t, std::string>>& keys,
            const std::vector<std::pair<size_t, std::string>>& seeds);
        // The survivors whose answers have not come.
        std::vector<size_t> silent() const;
        /*!
            ensures
                - Returns true, and the sum of the inputs of the survivors in sum, once every self seed of a
                  survivor is rebuilt from the shares of its boxes that its commitment confirms, every mask
                  between a survivor and a dropped neighbour is revealed with a seed that its commitment
                  confirms, and every input left out is taken away.
                - Returns false while something misses, or when the shares of a seed or a revealed seed do not
                  match their commitments; faults() then tells who.
        !*/
        bool unmask(std::vector<uint32_t>& sum);
        // What the members of the round did against the protocol, found so far.
        const std::vector<fault>& faults() const { return faults_; }

    private:
        std::string session_, attempt_;
        long long round_ = 0;
        size_t members_ = 0, dimension_ = 0, threshold_ = 0;
        std::vector<std::vector<size_t>> neighbours_;
        std::map<size_t, std::vector<std::pair<size_t, std::string>>> boxes_;
        std::map<size_t, std::string> commitments_;
        std::map<std::pair<size_t, size_t>, std::string> pair_commitments_;
        std::map<size_t, std::vector<size_t>> complaints_;
        std::vector<unsigned char> u2_, inputs_, pending_;
        bool boxes_closed_ = false, inputs_closed_ = false;
        std::vector<uint32_t> total_;
        std::vector<unsigned char> survivors_, dropped_;
        std::map<std::pair<size_t, size_t>, std::string> keys_;      // owner of the box, revealer: its key
        std::map<std::pair<size_t, size_t>, std::string> seeds_;     // survivor, dropped
        std::vector<unsigned char> revealed_;
        std::vector<fault> faults_;
    };
}
}
}

#endif // ALBIREO_TRAINING_CORE_SECAGG_H_
