// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the secure aggregation of the updates of a round (core/secagg.h):
        test_secagg
    The shares of a seed give it back from any threshold of them; the graph of a round is symmetric, of
    the degree announced and the same for every holder of its seed; a stream added then taken away leaves
    the values as they were; the sum of encoded values reads back within the rounding of each, and a bound
    too large for the members of a round is refused. A round of twelve members, one that never sends its
    boxes and three whose inputs do not come, gives the master the exact sum of the inputs of the survivors,
    while a masked input alone tells nothing of its input; a member answers the first lists it reads and no
    other, never lists that overlap, leave u2 or leave it fewer surviving neighbours than the threshold. A
    round of forty members, a sparse graph, a fifth of them dropping after their boxes, sums its survivors
    exactly. A master that sends a member a list of the members whose boxes came holding fewer of its
    neighbours than the threshold, or that names it dropped before naming it a survivor, gets nothing of it.
    A key revealed wrong opens no box and is the fault of its revealer, a share sealed off the polynomial of
    its seed is found by the commitment of that seed, left out and blamed on its owner, a seed of a pair
    revealed wrong stops the sum and is blamed on its revealer; the survivors that do not answer are named,
    one of five leaving a threshold of shares and two of them too few.
    A member whose boxes do not open is left out on the complaints of its neighbours and its input taken
    back out of the sum, a complaint naming both of its members; a member that commits to other seeds of its
    pairs than its neighbours is left out of u2, a survivor left with too few surviving neighbours is left
    out too, and a roster that names one key twice is refused.
*/

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include <dlib/rand.h>

#include "../core/keys.h"
#include "../core/secagg.h"

using namespace albireo::training;
namespace sa = albireo::training::secure_aggregation;

namespace
{
    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok)
            ++failures;
    }

    typedef std::vector<std::pair<size_t, std::string>> ranked;

    void shares()
    {
        const std::string secret = random_bytes(32);
        std::vector<unsigned char> xs;
        for (int x = 1; x <= 9; ++x)
            xs.push_back(static_cast<unsigned char>(3 * x));
        const std::vector<std::string> parts = sa::split(secret, 5, xs);
        bool every = true;
        for (size_t start = 0; start + 5 <= parts.size(); ++start)
        {
            std::vector<std::pair<unsigned char, std::string>> some;
            for (size_t k = start; k < start + 5; ++k)
                some.push_back(std::make_pair(xs[k], parts[k]));
            every = every && sa::combine(some) == secret;
        }
        std::vector<std::pair<unsigned char, std::string>> four;
        for (size_t k = 0; k < 4; ++k)
            four.push_back(std::make_pair(xs[k], parts[k]));
        check(every && sa::combine(four) != secret, "any five shares of nine give the seed back, four do not");
        bool refused = false;
        try
        {
            sa::combine({std::make_pair(static_cast<unsigned char>(1), parts[0]),
                std::make_pair(static_cast<unsigned char>(1), parts[1])});
        }
        catch (const crypto_error&) { refused = true; }
        check(refused, "two shares at the same x are refused");
    }

    void graph()
    {
        bool symmetric = true, sized = true;
        for (size_t members : {3, 10, 17, 18, 40, 255})
        {
            const size_t degree = sa::degree_for(members);
            const auto g = sa::neighbours(members, degree, "seed of the round");
            const auto again = sa::neighbours(members, degree, "seed of the round");
            sized = sized && g == again;
            for (size_t r = 0; r < members; ++r)
            {
                sized = sized && g[r].size() == std::min(members - 1, degree);
                for (size_t j : g[r])
                {
                    bool back = false;
                    for (size_t k : g[j])
                        back = back || k == r;
                    symmetric = symmetric && back && j != r;
                }
            }
        }
        check(symmetric && sized, "the graph of a round is symmetric, of the degree announced, and the same from "
            "its seed");
        check(sa::degree_for(17) == 16 && sa::degree_for(255) == 32 && sa::threshold_for(16) == 9,
            "every member neighbours every other up to 17 members, and a self seed needs a majority");
    }

    void streams_and_codes()
    {
        std::vector<uint32_t> values(70000);
        for (size_t k = 0; k < values.size(); ++k)
            values[k] = static_cast<uint32_t>(k * 2654435761u);
        std::vector<uint32_t> masked = values;
        const std::string seed = random_bytes(32);
        sa::add_stream(masked, seed, false);
        size_t same = 0;
        for (size_t k = 0; k < values.size(); ++k)
            same += masked[k] == values[k];
        sa::add_stream(masked, seed, true);
        check(masked == values && same < 10, "a stream added then taken away leaves the values as they were");

        secure_random rnd;
        const size_t members = 9;
        const double bound = 3.0;
        std::vector<uint32_t> sum(1000, 0u);
        std::vector<double> expected(1000, 0.0);
        double mean = 0, square = 0;
        for (size_t m = 0; m < members; ++m)
        {
            std::vector<float> x(1000);
            for (float& v : x)
            {
                v = static_cast<float>(rnd.get_random_gaussian());
                mean += v;
                square += static_cast<double>(v) * v;
            }
            for (size_t k = 0; k < x.size(); ++k)
                expected[k] += std::max(-bound, std::min(bound, static_cast<double>(x[k])));
            const std::vector<uint32_t> code = sa::encode(x, bound, members, rnd);
            for (size_t k = 0; k < x.size(); ++k)
                sum[k] += code[k];
        }
        const double draws = static_cast<double>(members * 1000);
        mean /= draws;
        square /= draws;
        check(std::abs(mean) < 0.05 && std::abs(square - 1) < 0.08, "the cryptographic generator draws a standard "
            "normal noise (mean " + std::to_string(mean) + ", second moment " + std::to_string(square) + ")");
        const std::vector<double> read = sa::decode_sum(sum, bound, members);
        double gap = 0;
        for (size_t k = 0; k < read.size(); ++k)
            gap = std::max(gap, std::abs(read[k] - expected[k]));
        check(gap <= static_cast<double>(members) / sa::scale_for(bound, members),
            "the sum of encoded values reads back within the rounding of each value");
        bool refused = false;
        try { sa::scale_for(1e8, 255); }
        catch (const crypto_error&) { refused = true; }
        check(refused, "a bound of the values too large for the members of a round is refused");
    }

    /*
        A round of n members of the given dimension, run step by step: each member holds its key, its
        member_round and an input of whole numbers below 1000; the bench keeps the masked inputs, so that one
        left out of the sum can be taken back out of it.
    */
    struct bench
    {
        const std::string session = "0123456789abcdef0123456789abcdef";
        const long long round = 5;
        const std::string attempt = random_bytes(16);
        size_t n = 0, dimension = 0;
        std::vector<key_pair> keys;
        std::vector<std::string> roster;
        sa::master_round master;
        std::vector<sa::member_round> member;
        std::vector<std::vector<uint32_t>> inputs, masked;
        std::vector<size_t> u2;

        bench(size_t members, size_t dim) : n(members), dimension(dim)
        {
            dlib::rand rnd(static_cast<unsigned long>(members));
            for (size_t r = 0; r < n; ++r)
            {
                keys.push_back(key_pair::generate());
                roster.push_back(keys.back().public_der());
            }
            master = sa::master_round(n, dimension, session, round, attempt);
            for (size_t r = 0; r < n; ++r)
            {
                member.push_back(sa::member_round(session, round, r, roster, attempt));
                std::vector<uint32_t> x(dimension);
                for (uint32_t& v : x)
                    v = static_cast<uint32_t>(rnd.get_random_32bit_number() % 1000);
                inputs.push_back(x);
            }
            masked.resize(n);
        }

        bool send_boxes(size_t r)
        {
            return master.take_boxes(r, member[r].boxes(keys[r]), member[r].commitment(),
                member[r].pair_commitments(keys[r]));
        }

        // Member r reads its boxes and sends its masked input, with its complaints.
        bool send_input(size_t r)
        {
            std::vector<size_t> complaints;
            if (!member[r].take_boxes(keys[r], u2, master.routed_to(r), complaints))
                return false;
            masked[r] = member[r].mask(keys[r], inputs[r]);
            return master.take_input(r, masked[r], complaints);
        }

        // Fixes the survivors and the dropped, and takes the inputs of those left out back out of the sum.
        void close_inputs(std::vector<size_t>& survivors, std::vector<size_t>& dropped)
        {
            std::vector<size_t> removed;
            master.close_inputs(survivors, dropped, removed);
            for (size_t r : removed)
                master.subtract_input(r, masked[r]);
        }

        std::vector<uint32_t> sum_of(const std::vector<size_t>& survivors) const
        {
            std::vector<uint32_t> s(dimension, 0u);
            for (size_t r : survivors)
                for (size_t k = 0; k < dimension; ++k)
                    s[k] += inputs[r][k];
            return s;
        }

        // Every survivor answers the lists; true when each answer is taken.
        bool answer(const std::vector<size_t>& survivors, const std::vector<size_t>& dropped)
        {
            bool taken = true;
            for (size_t r : survivors)
            {
                ranked s, d;
                taken = member[r].reveal(keys[r], survivors, dropped, s, d) && master.take_reveal(r, s, d) && taken;
            }
            return taken;
        }

        // Whether a fault names rank, alone or with other.
        bool faulted(size_t rank, size_t other = static_cast<size_t>(-1)) const
        {
            for (const auto& f : master.faults())
                if (f.rank == rank && (other == static_cast<size_t>(-1) || f.other == other))
                    return true;
            return false;
        }
    };

    void round_of_members()
    {
        const size_t members = 12;
        bench b(members, 4000);
        // Member 11 never sends its boxes; a second sending of a member is refused.
        bool taken = true;
        for (size_t r = 0; r + 1 < members; ++r)
            taken = b.send_boxes(r) && taken;
        taken = taken && !b.send_boxes(0);
        b.u2 = b.master.close_boxes();
        check(taken && b.u2.size() == members - 1, "the master takes the boxes of each member once, u2 holding those "
            "whose boxes came");

        bool added = true, alone_tells_nothing = true;
        for (size_t r : b.u2)
        {
            // Members 2, 5 and 8 drop after their boxes: their inputs never come.
            if (r == 2 || r == 5 || r == 8)
            {
                std::vector<size_t> complaints;
                b.member[r].take_boxes(b.keys[r], b.u2, b.master.routed_to(r), complaints);
                continue;
            }
            added = b.send_input(r) && !b.master.take_input(r, b.masked[r], std::vector<size_t>()) && added;
            size_t same = 0;
            for (size_t k = 0; k < b.dimension; ++k)
                same += b.masked[r][k] == b.inputs[r][k];
            alone_tells_nothing = alone_tells_nothing && same < 5;
        }
        check(added, "every member of u2 opens the boxes of its neighbours, and the master adds each masked input "
            "once");
        check(alone_tells_nothing, "a masked input alone keeps none of its values");
        std::vector<size_t> survivors, dropped;
        b.close_inputs(survivors, dropped);
        check(survivors.size() == members - 4 && dropped.size() == 3, "the master names the survivors and the dropped");

        // Lists that overlap, that leave u2 or that leave a member fewer surviving neighbours than the threshold
        // get no answer, each from a member that reads them first; a member then answers no other lists.
        {
            const size_t r = survivors[0];
            ranked s, d;
            std::vector<size_t> overlapping = dropped;
            overlapping.push_back(survivors[1]);
            std::sort(overlapping.begin(), overlapping.end());
            sa::member_round first = b.member[r], second = b.member[r], third = b.member[r];
            const bool overlap = first.reveal(b.keys[r], survivors, overlapping, s, d);
            std::vector<size_t> partial(dropped.begin(), dropped.begin() + 1);
            const bool leaves_u2 = second.reveal(b.keys[r], survivors, partial, s, d);
            // Survivors of which r keeps three neighbours, the others called dropped.
            std::vector<size_t> few(survivors.begin(), survivors.begin() + 4), others = dropped;
            others.insert(others.end(), survivors.begin() + 4, survivors.end());
            std::sort(others.begin(), others.end());
            const bool too_few = third.reveal(b.keys[r], few, others, s, d);
            const bool after = third.reveal(b.keys[r], survivors, dropped, s, d);
            check(!overlap && !leaves_u2 && !too_few && !after && s.empty() && d.empty(), "a member reveals nothing "
                "for lists that overlap, leave u2 or leave it fewer surviving neighbours than the threshold, nor "
                "for any lists after the first it reads");
        }
        std::vector<uint32_t> sum;
        check(!b.master.unmask(sum), "nothing is unmasked before the survivors answer");
        bool answered = b.answer(survivors, dropped);
        for (size_t r : survivors)
        {
            ranked s, d;
            answered = answered && !b.member[r].reveal(b.keys[r], survivors, dropped, s, d);
        }
        check(answered, "every survivor answers once");
        check(b.master.unmask(sum) && sum == b.sum_of(survivors), "the master holds the exact sum of the inputs of "
            "the survivors");
        check(!b.master.take_input(0, b.inputs[0], std::vector<size_t>()), "an input after the survivors are named is "
            "refused");
    }

    void sparse_round()
    {
        // Forty members: a circulant graph of degree 24, a threshold of 13; eight drop after their boxes.
        const size_t members = 40;
        bench b(members, 500);
        for (size_t r = 0; r < members; ++r)
            b.send_boxes(r);
        b.u2 = b.master.close_boxes();
        bool sent = b.u2.size() == members;
        for (size_t r : b.u2)
            if (r % 5 != 3)
                sent = b.send_input(r) && sent;
        std::vector<size_t> survivors, dropped;
        b.close_inputs(survivors, dropped);
        const bool answered = b.answer(survivors, dropped);
        std::vector<uint32_t> sum;
        check(sent && survivors.size() == 32 && answered && b.master.unmask(sum) && sum == b.sum_of(survivors),
            "a round of forty members on a sparse graph, eight of them dropping after their boxes, sums its "
            "survivors exactly");
    }

    void lists_of_a_curious_master()
    {
        // Four members, every one the neighbour of the others, a threshold of two: a list of u2 that keeps one
        // neighbour of member 0 is refused.
        {
            bench b(4, 50);
            for (size_t r = 0; r < 4; ++r)
                b.send_boxes(r);
            b.master.close_boxes();
            std::vector<size_t> complaints;
            const bool refused = !b.member[0].take_boxes(b.keys[0], {0, 3}, b.master.routed_to(0), complaints);
            check(refused, "a member refuses a list of u2 that holds fewer of its neighbours than the threshold");
        }
        // Forty members: a list of u2 made of member 5 and twelve members that are none of its neighbours.
        {
            bench b(40, 50);
            const std::vector<size_t>& near = b.member[5].neighbourhood();
            std::vector<size_t> strangers;
            strangers.push_back(5);
            for (size_t r = 0; r < 40 && strangers.size() < 13; ++r)
                if (r != 5 && !std::binary_search(near.begin(), near.end(), r))
                    strangers.push_back(r);
            std::sort(strangers.begin(), strangers.end());
            std::vector<size_t> complaints;
            check(!b.member[5].take_boxes(b.keys[5], strangers, ranked(), complaints), "a member refuses a list of u2 "
                "whose members are not its neighbours, which would leave its input under its self mask alone");
        }
        // A member named dropped first answers no list that names it a survivor afterwards.
        {
            bench b(5, 50);
            for (size_t r = 0; r < 5; ++r)
                b.send_boxes(r);
            b.u2 = b.master.close_boxes();
            for (size_t r : b.u2)
                b.send_input(r);
            ranked s, d;
            const bool as_dropped = b.member[0].reveal(b.keys[0], {1, 2, 3, 4}, {0}, s, d);
            const bool as_survivor = b.member[0].reveal(b.keys[0], {0, 1, 2, 3, 4}, {}, s, d);
            check(!as_dropped && !as_survivor && s.empty() && d.empty(), "a member named dropped answers no list that "
                "names it a survivor afterwards");
        }
    }

    void wrong_secrets()
    {
        // Eight members, all survivors: member 3 reveals a wrong key of the box of member 0, which opens nothing;
        // the other shares give the seed back.
        {
            bench b(8, 300);
            for (size_t r = 0; r < 8; ++r)
                b.send_boxes(r);
            b.u2 = b.master.close_boxes();
            for (size_t r : b.u2)
                b.send_input(r);
            std::vector<size_t> survivors, dropped;
            b.close_inputs(survivors, dropped);
            bool taken = true;
            for (size_t r : survivors)
            {
                ranked k, d;
                b.member[r].reveal(b.keys[r], survivors, dropped, k, d);
                if (r == 3)
                    for (auto& key : k)
                        if (key.first == 0)
                            key.second[0] = static_cast<char>(key.second[0] ^ 0x5a);
                taken = b.master.take_reveal(r, k, d) && taken;
            }
            std::vector<uint32_t> sum;
            check(taken && b.master.unmask(sum) && sum == b.sum_of(survivors) && b.faulted(3, 0), "a key revealed "
                "wrong opens no box, its revealer is named, and the sum stays exact");
        }
        // Eight members: member 2 seals for member 6 a share off the polynomial of its seed. Member 6 opens the
        // box all the same; the commitment of the seed finds the share, which is blamed on member 2.
        {
            bench b(8, 300);
            for (size_t r = 0; r < 8; ++r)
            {
                if (r != 2)
                {
                    b.send_boxes(r);
                    continue;
                }
                ranked boxes = b.member[r].boxes(b.keys[r]);
                for (auto& box : boxes)
                    if (box.first == 6)
                    {
                        // The key both members derive, the share replaced by another one sealed under it.
                        const std::string key = sa::box_key(b.keys[2].agree(b.roster[6]), b.session, b.round,
                            b.attempt, 2, 6);
                        const std::string nonce = random_bytes(12);
                        const std::string data = "albireo-training secure aggregation\n" + b.session + "\n" +
                            std::to_string(b.round) + "\n" + to_hex(b.attempt) + "\n2\n6";
                        box.second = nonce + aead_seal(key, nonce, data, random_bytes(32));
                    }
                b.master.take_boxes(r, boxes, b.member[r].commitment(), b.member[r].pair_commitments(b.keys[r]));
            }
            b.u2 = b.master.close_boxes();
            bool sent = true;
            for (size_t r : b.u2)
                sent = b.send_input(r) && sent;
            std::vector<size_t> survivors, dropped;
            b.close_inputs(survivors, dropped);
            const bool answered = b.answer(survivors, dropped);
            std::vector<uint32_t> sum;
            check(sent && answered && survivors.size() == 8 && b.master.unmask(sum) && sum == b.sum_of(survivors) &&
                  b.faulted(2, 6) && !b.faulted(6), "a share sealed off the polynomial of its seed is left out and "
                "blamed on the member that sealed it, never on the one that opened it");
        }
        // Six members, member 4 dropped after its boxes: member 1 reveals a wrong seed of its pair with it.
        {
            bench b(6, 300);
            for (size_t r = 0; r < 6; ++r)
                b.send_boxes(r);
            b.u2 = b.master.close_boxes();
            for (size_t r : b.u2)
                if (r != 4)
                    b.send_input(r);
            std::vector<size_t> survivors, dropped;
            b.close_inputs(survivors, dropped);
            for (size_t r : survivors)
            {
                ranked k, d;
                b.member[r].reveal(b.keys[r], survivors, dropped, k, d);
                if (r == 1)
                    for (auto& seed : d)
                        seed.second[0] = static_cast<char>(seed.second[0] ^ 0x5a);
                b.master.take_reveal(r, k, d);
            }
            std::vector<uint32_t> sum;
            check(dropped == std::vector<size_t>{4} && !b.master.unmask(sum) && b.faulted(1, 4), "a seed of a pair "
                "revealed wrong stops the sum, and its revealer is named");
        }
        // Five members, each with four neighbours and a threshold of three: one survivor that does not answer
        // leaves enough shares and is named all the same; two leave too few and stop the sum.
        for (size_t quiet = 1; quiet <= 2; ++quiet)
        {
            bench b(5, 100);
            for (size_t r = 0; r < 5; ++r)
                b.send_boxes(r);
            b.u2 = b.master.close_boxes();
            for (size_t r : b.u2)
                b.send_input(r);
            std::vector<size_t> survivors, dropped;
            b.close_inputs(survivors, dropped);
            for (size_t r : survivors)
                if (r < 5 - quiet)
                {
                    ranked k, d;
                    b.member[r].reveal(b.keys[r], survivors, dropped, k, d);
                    b.master.take_reveal(r, k, d);
                }
            std::vector<uint32_t> sum;
            const bool unmasked = b.master.unmask(sum);
            if (quiet == 1)
                check(unmasked && sum == b.sum_of(survivors) && b.master.silent() == std::vector<size_t>{4},
                    "one survivor that does not answer leaves a threshold of shares, and is named");
            else
                check(!unmasked && b.master.silent() == std::vector<size_t>{3, 4}, "two survivors that do not answer "
                    "leave too few shares, and are named");
        }
    }

    void faults_left_out()
    {
        // Seven members: the boxes of member 2 do not open. Its neighbours complain, the master leaves it out
        // and takes its input back out of the sum, which holds the others exactly.
        {
            bench b(7, 300);
            for (size_t r = 0; r < 7; ++r)
            {
                if (r != 2)
                {
                    b.send_boxes(r);
                    continue;
                }
                ranked boxes = b.member[r].boxes(b.keys[r]);
                for (auto& box : boxes)
                    box.second = random_bytes(box.second.size());
                b.master.take_boxes(r, boxes, b.member[r].commitment(), b.member[r].pair_commitments(b.keys[r]));
            }
            b.u2 = b.master.close_boxes();
            bool sent = true;
            for (size_t r : b.u2)
                sent = b.send_input(r) && sent;
            std::vector<size_t> survivors, dropped;
            b.close_inputs(survivors, dropped);
            const bool answered = b.answer(survivors, dropped);
            std::vector<uint32_t> sum;
            bool both = true;
            for (const auto& f : b.master.faults())
                both = both && f.rank == 2 && f.other != static_cast<size_t>(-1);
            check(sent && dropped == std::vector<size_t>{2} && answered && b.master.unmask(sum) &&
                  sum == b.sum_of(survivors) && b.faulted(2) && both, "a member whose boxes do not open is left out on "
                "the complaints of its neighbours, its input taken back out of the sum, each complaint naming its two "
                "members");
        }
        // Seven members: member 6 commits to other seeds of its pairs than its neighbours do.
        {
            bench b(7, 300);
            for (size_t r = 0; r < 7; ++r)
            {
                ranked pairs = b.member[r].pair_commitments(b.keys[r]);
                if (r == 6)
                    for (auto& p : pairs)
                        p.second = random_bytes(32);
                b.master.take_boxes(r, b.member[r].boxes(b.keys[r]), b.member[r].commitment(), pairs);
            }
            b.u2 = b.master.close_boxes();
            bool sent = true;
            for (size_t r : b.u2)
                sent = b.send_input(r) && sent;
            std::vector<size_t> survivors, dropped;
            b.close_inputs(survivors, dropped);
            const bool answered = b.answer(survivors, dropped);
            std::vector<uint32_t> sum;
            check(b.u2.size() == 6 && !std::binary_search(b.u2.begin(), b.u2.end(), size_t(6)) && sent && answered &&
                  b.master.unmask(sum) && sum == b.sum_of(survivors) && b.faulted(6), "a member that commits to other "
                "seeds of its pairs than its neighbours is left out of u2");
        }
        // Forty members: the neighbours of member 0 drop, all but twelve; the master leaves member 0 out, takes
        // its input back out of the sum and sums the others exactly.
        {
            bench b(40, 200);
            for (size_t r = 0; r < 40; ++r)
                b.send_boxes(r);
            b.u2 = b.master.close_boxes();
            const std::vector<size_t> near = b.member[0].neighbourhood();
            std::vector<size_t> silent(near.begin() + 12, near.end());
            for (size_t r : b.u2)
                if (!std::binary_search(silent.begin(), silent.end(), r))
                    b.send_input(r);
            std::vector<size_t> survivors, dropped, removed;
            b.master.close_inputs(survivors, dropped, removed);
            const bool left_out = std::find(removed.begin(), removed.end(), size_t(0)) != removed.end() &&
                !std::binary_search(survivors.begin(), survivors.end(), size_t(0));
            for (size_t r : removed)
                b.master.subtract_input(r, b.masked[r]);
            const bool answered = b.answer(survivors, dropped);
            std::vector<uint32_t> sum;
            check(left_out && answered && b.master.unmask(sum) && sum == b.sum_of(survivors), "a survivor left with "
                "fewer surviving neighbours than the threshold is left out, its input taken back out of the sum");
        }
        // A roster that names one key twice.
        {
            std::vector<std::string> roster;
            const key_pair a = key_pair::generate(), c = key_pair::generate();
            roster.push_back(a.public_der());
            roster.push_back(c.public_der());
            roster.push_back(a.public_der());
            bool refused = false;
            try { sa::member_round("0123456789abcdef0123456789abcdef", 1, 1, roster, random_bytes(16)); }
            catch (const crypto_error&) { refused = true; }
            check(refused, "a roster that names one key twice is refused");
        }
    }
}

int main()
{
    try
    {
        shares();
        graph();
        streams_and_codes();
        round_of_members();
        sparse_round();
        lists_of_a_curious_master();
        wrong_secrets();
        faults_left_out();
    }
    catch (const std::exception& e)
    {
        std::printf("FAIL unexpected failure: %s\n", e.what());
        ++failures;
    }
    std::printf(failures ? "FAILED: %d failure(s)\n" : "PASSED: %d failure(s)\n", failures);
    return failures ? 1 : 0;
}
