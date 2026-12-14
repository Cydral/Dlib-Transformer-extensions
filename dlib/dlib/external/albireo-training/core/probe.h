// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_PROBE_H_
#define ALBIREO_TRAINING_CORE_PROBE_H_

#include <string>
#include "../../albireo/common/json.h"

/*
    The probes of the confinement: what a confined process tries on request of the service, so that
    the service checks on the computer that writing, reading and connecting are refused where they
    must be. A probe creates at most one empty file, removed at once, per folder it is given.
*/

namespace albireo
{
namespace training
{
    // Whether an empty file can be created, then removed, in folder.
    bool probe_write(const std::string& folder);

    // Whether folder can be listed.
    bool probe_read(const std::string& folder);

    // Whether a TCP connection to "host:port" opens.
    bool probe_connect(const std::string& target);

    // Answers {"type":"probe","write":[...],"read":[...],"connect":"host:port"} with the results.
    json run_probe(const json& request);
}
}

#endif // ALBIREO_TRAINING_CORE_PROBE_H_
