// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_HOST_ALBIREO_REQUEST_H_
#define ALBIREO_TRAINING_HOST_ALBIREO_REQUEST_H_

#include <cstdint>
#include <functional>
#include <string>

#include "../../albireo/common/json.h"
#include "../../albireo/windows/service_client.h"

namespace albireo
{
namespace training
{
    class albireo_link : public service_client
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The local interface of Albireo as the service of the component reaches it (0.2.0): the calls of
                service_client, made only while Albireo is installed, its data folder recorded by its installer
                under HKEY_LOCAL_MACHINE\\Software\\Albireo, and while that folder, its certificates, its
                authority, its token and its settings belong to SYSTEM and the administrators alone, as for
                Pseudalis. A folder another account could have made, on a computer without Albireo, would receive
                passages of documents and give answers of its own: every call then fails, error telling why.
        !*/
    public:
        // Whether Albireo is installed, by the record of its installer.
        static bool installed();
        // Whether the folder of the Albireo installed holds what its installer and its service wrote alone.
        bool trusted(std::string& why) const;

        bool get(const std::string& path, json& out, std::string& error, int timeout_seconds = 10) const;
        bool send(const char* method, const std::string& path, const json& body, json& out, std::string& error,
            int timeout_seconds = 30) const;
        bool poll(const std::string& path, json& out, std::string& error, int timeout_seconds = 10) const;
        bool upload(const std::string& path, const std::string& file,
            const std::function<bool(uint64_t, uint64_t)>& progress, json& out, std::string& error) const;
    };

    /*
        A POST to the local interface of Albireo that a stop ends within a quarter of a second: a watcher closes
        the connection once stopped() turns true, and Albireo cancels a request whose client left. The connection
        follows the rules of service_client: HTTPS to localhost on the port of the settings of Albireo, its
        certificate checked against the local authority of its data folder, and the administration token of that
        folder. timeout_seconds bounds the wait for the answer. Returns true with out holding the answer, an answer
        read whole before a stop included; false with error telling why, "stopped" after a stop, and out holding
        the body of a refusal of Albireo, null when no answer came. stopped() is called from another thread, and
        may be empty. Nothing leaves for an Albireo that albireo_link does not trust. method is the method of the
        request, "POST" by default (0.10.0).
    */
    bool send_stoppable(const albireo_link& albireo, const std::string& path, const json& body, json& out,
        std::string& error, int timeout_seconds, const std::function<bool()>& stopped, const char* method = "POST");
}
}

#endif // ALBIREO_TRAINING_HOST_ALBIREO_REQUEST_H_
