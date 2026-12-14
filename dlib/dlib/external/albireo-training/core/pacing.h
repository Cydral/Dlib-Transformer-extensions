// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_PACING_H_
#define ALBIREO_TRAINING_CORE_PACING_H_

#include <algorithm>
#include <cmath>
#include <cstdint>

/*
    The pauses of a runner between its attempts. After a failure, an exponential backoff with full
    jitter: a pause drawn between a tenth of the base and a bound that doubles at each failure in a row
    up to a ceiling, never shorter than the pause the other side asked (Retry-After of the relay), to
    which a quarter of it at most is added at random. Between two polls, the pause asked drawn within a
    fifth of it. Thousands of computers refused or polling at the same moment thus come back apart, and
    a relay that recovers is not flooded at once.
*/

namespace albireo
{
namespace training
{
    class retry_pacing
    {
    public:
        retry_pacing(double base_seconds, double ceiling_seconds, uint64_t seed)
            : base_(std::max(0.01, base_seconds)), ceiling_(std::max(base_seconds, ceiling_seconds)),
              state_(seed ? seed : 0x9e3779b97f4a7c15ull) {}

        // The pause after one more failure in a row; given: the pause the other side asked, 0 for none.
        double after_failure(double given)
        {
            failures_ = std::min(failures_ + 1, 30);
            const double bound = std::min(ceiling_, base_ * std::pow(2.0, failures_ - 1));
            const double drawn = std::max(base_ / 10, bound * uniform());
            const double asked = std::min(std::max(0.0, given), 3600.0);
            return std::max(drawn, asked * (1 + 0.25 * uniform()));
        }

        // A success ends the failures in a row.
        void succeeded() { failures_ = 0; }

        // The pause between two polls, drawn within a fifth of seconds.
        double poll(double seconds) { return seconds * (0.8 + 0.4 * uniform()); }

        int failures() const { return failures_; }

    private:
        // xorshift64*, in [0, 1).
        double uniform()
        {
            state_ ^= state_ >> 12;
            state_ ^= state_ << 25;
            state_ ^= state_ >> 27;
            const uint64_t x = state_ * 2685821657736338717ull;
            return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
        }

        double base_, ceiling_;
        uint64_t state_;
        int failures_ = 0;
    };
}
}

#endif // ALBIREO_TRAINING_CORE_PACING_H_
