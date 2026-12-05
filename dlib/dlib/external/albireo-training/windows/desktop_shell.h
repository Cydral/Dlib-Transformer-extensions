// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_DESKTOP_SHELL_H_
#define ALBIREO_TRAINING_WINDOWS_DESKTOP_SHELL_H_

#include <windows.h>
// Before shldisp.h, so that the macro ShellExecute names the declaration and the call alike.
#include <shellapi.h>
#include <exdisp.h>
#include <shldisp.h>
#include <shlobj.h>
#include <string>

/*
    A program started, or an address opened, by the desktop of the shell of the session: Explorer runs it with the
    rights of its user, so that an elevated program (the installer, the window of an administrator) hands none of its
    rights to what it starts, a browser among them.
*/

namespace albireo
{
namespace training
{
namespace win
{
    /*!
        requires
            - The calling thread holds a single-threaded apartment of COM.
        ensures
            - Asks the desktop of the session to start file (a program or an address) with the arguments args, with
              the rights of the user of the desktop. Returns false when no desktop answers, which a session without
              Explorer gives, or when the desktop refused.
    !*/
    inline bool open_as_user(const std::wstring& file, const std::wstring& args)
    {
        bool ok = false;
        IShellWindows* windows = nullptr;
        if (FAILED(CoCreateInstance(CLSID_ShellWindows, nullptr, CLSCTX_LOCAL_SERVER, IID_IShellWindows,
                reinterpret_cast<void**>(&windows))) || !windows)
            return false;
        VARIANT empty;
        VariantInit(&empty);
        long window = 0;
        IDispatch* desktop = nullptr;
        if (SUCCEEDED(windows->FindWindowSW(&empty, &empty, SWC_DESKTOP, &window, SWFO_NEEDDISPATCH, &desktop)) &&
            desktop != nullptr)
        {
            IServiceProvider* provider = nullptr;
            IShellBrowser* browser = nullptr;
            IShellView* view = nullptr;
            IDispatch* background = nullptr;
            IShellFolderViewDual* folder = nullptr;
            IDispatch* application = nullptr;
            IShellDispatch2* shell = nullptr;
            if (SUCCEEDED(desktop->QueryInterface(IID_IServiceProvider, reinterpret_cast<void**>(&provider))) &&
                SUCCEEDED(provider->QueryService(SID_STopLevelBrowser, IID_IShellBrowser,
                    reinterpret_cast<void**>(&browser))) &&
                SUCCEEDED(browser->QueryActiveShellView(&view)) &&
                SUCCEEDED(view->GetItemObject(SVGIO_BACKGROUND, IID_IDispatch,
                    reinterpret_cast<void**>(&background))) &&
                SUCCEEDED(background->QueryInterface(IID_IShellFolderViewDual, reinterpret_cast<void**>(&folder))) &&
                SUCCEEDED(folder->get_Application(&application)) &&
                SUCCEEDED(application->QueryInterface(IID_IShellDispatch2, reinterpret_cast<void**>(&shell))))
            {
                BSTR name = SysAllocString(file.c_str());
                VARIANT line, directory, operation, show;
                VariantInit(&line);
                VariantInit(&directory);
                VariantInit(&operation);
                VariantInit(&show);
                line.vt = VT_BSTR;
                line.bstrVal = SysAllocString(args.c_str());
                show.vt = VT_I4;
                show.lVal = SW_SHOWNORMAL;
                ok = name != nullptr && line.bstrVal != nullptr &&
                    SUCCEEDED(shell->ShellExecute(name, line, directory, operation, show));
                VariantClear(&line);
                SysFreeString(name);
            }
            if (shell) shell->Release();
            if (application) application->Release();
            if (folder) folder->Release();
            if (background) background->Release();
            if (view) view->Release();
            if (browser) browser->Release();
            if (provider) provider->Release();
            desktop->Release();
        }
        windows->Release();
        return ok;
    }
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_DESKTOP_SHELL_H_
