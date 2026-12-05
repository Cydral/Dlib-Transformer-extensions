// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include "../../../albireo/common/json.h"

/*
    What the window of Windows exchanges with the rest of the component: the service through its pipe, which the
    window reads as the user it runs for (core/channel.h, windows/service_pipe.h), and the requests that need the
    rights of an administrator, which go through the elevated copy of the program of the icon: albireo-training.exe
    in the folder of the service as the service manager registered it, wherever this window runs from. That copy
    reads the requests from a pipe of this process, shows them, sends them once the administrator confirms, and shows
    their answers, as it does for the window of the icon. Nothing here holds a key, and nothing of the requests
    reaches a command line.
*/

namespace albireo::training::window_app
{
    std::wstring widen(const std::string& utf8);
    std::string narrow(const std::wstring& wide);

    // The answer of the service to a request; false when the service does not answer.
    bool ask_service(const json& request, json& reply);

    // The SHA-256 of data in lowercase hexadecimal, as the component fingerprints the policy a page read.
    std::string sha256_hex(const std::string& data);

    /*!
        ensures
            - Returns the program of the icon that serves as the elevated copy: albireo-training.exe in the folder
              of the binary of the service AlbireoTraining as the service manager holds it, which the administrators
              alone change; a program beside this window or in a folder its user may write is never started.
            - Returns an empty path with the reason in error when the service is not registered or the program is
              not in its folder.
    !*/
    std::wstring icon_program(std::string& error);

    /*!
        requires
            - Called off the thread of the window, on a thread that initialised COM in a single-threaded apartment.
        ensures
            - Hands requests to an elevated copy of the program of the icon (icon_program()), which the elevation
              prompt of Windows starts in front of owner, through a pipe that SYSTEM and the elevated administrators
              alone open, once the client is checked to be the copy this process started. Waits a minute at most
              for that copy.
            - Returns false with the reason in error when the copy cannot start or does not take the requests,
              "cancelled" when the administrator declined the prompt.
    !*/
    bool send_elevated(const json& requests, HWND owner, std::string& error);

    /*!
        requires
            - Called as send_elevated() is.
        ensures
            - Starts the elevated copy of the program of the icon for an action of the page of the state ("enable
              on", "enable off" or "selftest"), which sends it to the service and shows its answer.
            - Returns false with the reason in error when the copy cannot start, "cancelled" when the administrator
              declined the prompt.
    !*/
    bool run_elevated_action(const std::wstring& what, HWND owner, std::string& error);

    class status_reader
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The status of the service, read once a second on a thread of its own, and handed to deliver, on
                that thread, a null value while the service does not answer.
        !*/
    public:
        status_reader() = default;
        ~status_reader();
        status_reader(const status_reader&) = delete;
        status_reader& operator=(const status_reader&) = delete;

        void start(std::function<void(const json&)> deliver);
        // Ends the readings and waits for the thread.
        void stop();

    private:
        std::thread thread_;
        std::mutex mutex_;
        std::condition_variable wake_;
        bool stop_ = false;     // guarded by mutex_
    };
}
