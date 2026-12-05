// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_SERVICE_PIPE_H_
#define ALBIREO_TRAINING_WINDOWS_SERVICE_PIPE_H_

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

/*
    The client end of the pipes of the service (host/service.cpp), for the icon, its agent and the
    installer: the server may identify the client (SECURITY_IDENTIFICATION), and impersonate it only
    for the request that asks for it, the export of a model, which the service writes as its client;
    the server must be the process of the service AlbireoTraining, which an instance of the pipe
    created by another program is not, and the client writes nothing before it checked it. A service
    run with --console serves no client.
*/

namespace albireo
{
namespace training
{
namespace win
{
    // The process of the running service AlbireoTraining, 0 when it does not run.
    inline DWORD service_process()
    {
        SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
        if (!scm) return 0;
        DWORD pid = 0;
        SC_HANDLE s = OpenServiceW(scm, L"AlbireoTraining", SERVICE_QUERY_STATUS);
        if (s)
        {
            SERVICE_STATUS_PROCESS st = {};
            DWORD needed = 0;
            if (QueryServiceStatusEx(s, SC_STATUS_PROCESS_INFO, reinterpret_cast<LPBYTE>(&st), sizeof(st), &needed) &&
                st.dwCurrentState == SERVICE_RUNNING)
                pid = st.dwProcessId;
            CloseServiceHandle(s);
        }
        CloseServiceHandle(scm);
        return pid;
    }

    inline HANDLE open_service_pipe(const wchar_t* name, DWORD access, bool impersonation = false)
    {
        const DWORD quality = SECURITY_SQOS_PRESENT |
            (impersonation ? SECURITY_IMPERSONATION : SECURITY_IDENTIFICATION);
        HANDLE pipe = CreateFileW(name, access, 0, nullptr, OPEN_EXISTING, quality, nullptr);
        // The service makes the next instance of its pipe once a client took the last one: a client that comes in
        // between, as the icon and the window that read it each second may, waits a moment for it, once.
        if (pipe == INVALID_HANDLE_VALUE && GetLastError() == ERROR_PIPE_BUSY && WaitNamedPipeW(name, 200))
            pipe = CreateFileW(name, access, 0, nullptr, OPEN_EXISTING, quality, nullptr);
        if (pipe == INVALID_HANDLE_VALUE)
            return pipe;
        ULONG server = 0;
        const DWORD expected = service_process();
        if (!expected || !GetNamedPipeServerProcessId(pipe, &server) || server != expected)
        {
            CloseHandle(pipe);
            return INVALID_HANDLE_VALUE;
        }
        return pipe;
    }
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_SERVICE_PIPE_H_
