// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "model_fit.h"

#include <algorithm>

namespace albireo
{

    uint64_t fit_work_memory(uint64_t files)
    {
        return (uint64_t(1) << 30) + files / 20;
    }

    uint64_t fit_card_room(uint64_t card)
    {
        const uint64_t reserve = std::max<uint64_t>(uint64_t(1) << 30, card / 10);
        return card > reserve ? card - reserve : 0;
    }

    uint64_t fit_token_bytes(const fit_model& m)
    {
        if (m.parameters == 0 || m.active_parameters == 0 || m.active_parameters >= m.parameters) return m.decoder;
        return static_cast<uint64_t>(static_cast<double>(m.decoder) * static_cast<double>(m.active_parameters)
            / static_cast<double>(m.parameters));
    }

    json model_fit(const fit_model& m, const fit_hardware& h)
    {
        json r = json::object();
        const uint64_t need = m.files + fit_work_memory(m.files);
        uint64_t card = 0;
        for (uint64_t c : h.cards)
            if (need <= fit_card_room(c) && c > card) card = c;
        if (card > 0)
        {
            r["suited"] = true;
            r["code"] = "card";
            r["memory"] = static_cast<unsigned long long>(card);
            return r;
        }
        r["memory"] = static_cast<unsigned long long>(h.memory);
        if (h.memory == 0 || static_cast<double>(need) > fit_memory_share * static_cast<double>(h.memory))
        {
            r["suited"] = false;
            r["code"] = "too_large";
            return r;
        }
        const double throughput = h.throughput > 0 ? h.throughput : fit_default_throughput;
        const bool fast = static_cast<double>(fit_token_bytes(m)) * fit_tokens_per_second <= throughput;
        r["suited"] = fast;
        r["code"] = fast ? "memory" : "too_slow";
        return r;
    }

}
