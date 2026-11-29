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
    installer: the server may identify the client and never impersonate it (SECURITY_IDENTIFICATION),
    and the server must be the process of the service AlbireoTraining, which an instance of the pipe
    created by another program is not. A service run with --console serves no client.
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

    inline HANDLE open_service_pipe(const wchar_t* name, DWORD access)
    {
        HANDLE pipe = CreateFileW(name, access, 0, nullptr, OPEN_EXISTING,
            SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION, nullptr);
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
