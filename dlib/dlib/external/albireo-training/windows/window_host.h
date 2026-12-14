// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_WINDOW_HOST_H_
#define ALBIREO_TRAINING_WINDOWS_WINDOW_HOST_H_

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <string>

/*
    The window of the component: albireo-training.exe --window, a process of its own that the icon starts, always
    without elevation (D20). It hosts in WebView2 the page of the window (windows/web), served from the folder of the
    program under a host name of its own, and gives it the layout and the state of the service written by the
    portable model (windows/model/view.h); the actions of the page come back as messages, which the window turns into
    requests (windows/model/requests.h). Those any account runs, the folders of its documents among them, go to the
    service at once; those of an administrator are staged at the service and applied by the program of the installed
    component, elevated through the prompt of Windows (--confirm), which checks them and sends them at once, without
    a dialog of its own (D21). Nothing of the page reaches a command line but the name of an action of the table of
    the changes of an administrator (staged_actions()), and the page reaches nothing but the messages the window reads.
*/

namespace albireo
{
namespace training
{
namespace window_host
{
    /*
        The window of the icon of the session (windows/tray.cpp), which runs with the rights of its user, and the
        request an elevated start of the window posts to it, so that the window opens with the rights of the user on a
        page (wParam: its index among window_model::page). The icon opens nothing else, whoever posts.
    */
    const wchar_t* const tray_class = L"AlbireoTrainingTray";
    const UINT tray_open_window = WM_APP + 6;

    /*!
        ensures
            - Runs the window until it closes and returns the code of the process. arguments are those after
              --window: "--page <name>" for the page shown first (window_model::page_name()).
            - A window already open in the session takes the page asked and comes to the front, and this process
              ends.
            - An elevated process opens no window: it asks the icon of the session to open the window of its user, or
              says how to open it, and ends.
    !*/
    int run(HINSTANCE instance, const std::wstring& arguments);

    /*!
        ensures
            - Starts the program of the window for the page named, without elevation; returns whether the program
              started.
    !*/
    bool start(const std::string& page);

    /*!
        ensures
            - Returns whether this process runs elevated from another program than the one of the folder of the
              installed component, which the folder of its service gives: such a process loads nothing more.
    !*/
    bool elevated_outside();

    /*!
        requires
            - This process runs elevated from the folder of the installed component (elevated_outside() is false).
        ensures
            - arguments are those after --confirm: "<name> <action>", the name of the change (32 hexadecimal digits)
              and its action (a key of staged_actions()), which the details of the prompt of Windows show.
            - Takes from the service the change staged under name by the window of an account in the session of this
              process (D20, D21), declines it when its action is not the one named, when it is out of the table, when
              the settings it was built over moved or when its values do not fit its action, and otherwise sends its
              requests at once, without a dialog of its own (D21), and gives their replies back to the service, which
              the window reads; a change declined is sent nowhere. Returns 0 once the requests were sent, 1 when the
              change was declined or could not be taken, 2 for a process not elevated or arguments out of form.
    !*/
    int confirm(const std::wstring& arguments);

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
