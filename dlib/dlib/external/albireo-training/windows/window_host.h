// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_WINDOW_HOST_H_
#define ALBIREO_TRAINING_WINDOWS_WINDOW_HOST_H_

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <string>

/*
    The window of the component: albireo-training.exe --window, a process of its own that the icon starts. It hosts
    in WebView2 the page of the window (windows/web), served from the folder of the program under a host name of its
    own, and gives it the layout and the state of the service written by the portable model (windows/model/view.h);
    the actions of the page come back as messages, which the window turns into requests (windows/model/requests.h)
    and sends to the service itself. Started by an administrator with --admin through the prompt of Windows, the
    window runs elevated and takes every action at once; started otherwise, it shows the state and asks for that mode
    when an action needs it, the window of the administrator taking its place. Nothing of the page reaches a command
    line, and the page reaches nothing but the messages the window reads.
*/

namespace albireo
{
namespace training
{
namespace window_host
{
    /*
        The window of the icon of the session (windows/tray.cpp), which runs with the rights of its user, and the
        requests the window of an administrator posts to it, so that the elevated window starts no program and calls
        no other one itself: open an address of the component (wParam: 1 the website, 2 the project), or the window of
        the user on a page (wParam: its index among window_model::page). The icon opens nothing else, whoever posts.
    */
    const wchar_t* const tray_class = L"AlbireoTrainingTray";
    const UINT tray_open_link = WM_APP + 5;
    const UINT tray_open_window = WM_APP + 6;

    /*!
        ensures
            - Runs the window until it closes and returns the code of the process. arguments are those after
              --window: "--admin" for the window of an administrator, which only an elevated process opens, and
              "--page <name>" for the page shown first (window_model::page_name()).
            - A window already open in the session takes the page asked and comes to the front, and this process
              ends; the window of an administrator closes the other one of the session.
    !*/
    int run(HINSTANCE instance, const std::wstring& arguments);

    /*!
        ensures
            - Starts the program of the window for the page named, through the prompt of elevation of Windows when
              administrator is true; returns whether the program started (false when that prompt was declined).
    !*/
    bool start(const std::string& page, bool administrator);

    /*!
        ensures
            - Returns whether this process runs elevated from another program than the one of the folder of the
              installed component, which the folder of its service gives: such a process loads nothing more.
    !*/
    bool elevated_outside();
    /*!
        ensures
            - Starts the program of the folder of the service with --accelerator value through the prompt of
              elevation of Windows, which owner owns, and waits for its end, three minutes at most: the engine of the
              worker is a setting of the computer, which an elevated administrator changes (D16). Returns the code it
              ended with, 0 once the service took the choice, or -1 when the prompt was declined, the component is not
              installed or the program did not end.
    !*/
    int change_accelerator(const std::string& value, HWND owner);
    /*!
        ensures
            - The elevated program asks the service for the accelerator value ("auto", "cpu", "cpu-avx2", "cuda" or
              "openvino") and returns 0 once the service took it, 1 when the service refused it or did not answer, 2
              when this process is not elevated or value is no choice of the menu.
    !*/
    int set_accelerator(const std::wstring& value);
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_WINDOW_HOST_H_
