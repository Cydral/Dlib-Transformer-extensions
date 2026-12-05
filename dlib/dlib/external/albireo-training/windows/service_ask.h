// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_SERVICE_ASK_H_
#define ALBIREO_TRAINING_WINDOWS_SERVICE_ASK_H_

#include "../../albireo/common/json.h"
#include "../core/channel.h"
#include "service_pipe.h"

/*
    One request to the service and its answer, for the icon and the window: a frame of JSON on an instance of the
    pipe of the service, whose server is checked to be the service (service_pipe.h). The export alone lets the
    service act as the client, which writes the files of the model as the account of the window.
*/

namespace albireo
{
namespace training
{
namespace win
{
    inline bool ask_service(const json& request, json& reply)
    {
        const bool export_request = request["type"].as_string() == "master_export";
        HANDLE pipe = open_service_pipe(L"\\\\.\\pipe\\albireo-training", GENERIC_READ | GENERIC_WRITE,
            export_request);
        if (pipe == INVALID_HANDLE_VALUE)
            return false;
        channel ch = handle_channel(pipe, pipe, 1 << 20);
        std::string frame;
        const bool ok = ch.send(request.dump()) && ch.receive(frame);
        CloseHandle(pipe);
        if (!ok)
            return false;
        reply = json::parse_or_null(frame);
        return reply.is_object();
    }
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_SERVICE_ASK_H_
