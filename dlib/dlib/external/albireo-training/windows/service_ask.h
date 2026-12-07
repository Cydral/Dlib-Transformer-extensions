// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_SERVICE_ASK_H_
#define ALBIREO_TRAINING_WINDOWS_SERVICE_ASK_H_

#include "../../albireo/common/json.h"
#include "../core/channel.h"
#include "service_pipe.h"

/*
    One request to the service and its answer, for the icon and the window: a frame of JSON on an instance of the
    pipe of the service, whose server is checked to be the service (service_pipe.h). The window lets the service act
    as its account for an export and for the staging of an export or of a new session for an administrator (D21):
    the service writes the files of the export, and reads the export a session takes up, as that account. A staged
    export, which the elevated program sends, names its change, and the service writes it as the account that
    staged it: that program lends nothing.
*/

namespace albireo
{
namespace training
{
namespace win
{
    inline bool ask_service(const json& request, json& reply)
    {
        const std::string& type = request["type"].as_string();
        const std::string& action = request["action"].as_string();
        const bool export_request = (type == "master_export" && !request.contains("staged")) ||
            (type == "stage" && (action == "export" || action == "create"));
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
