// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_SERVICE_PIPE_H_
#define ALBIREO_TRAINING_WINDOWS_SERVICE_PIPE_H_

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <string>
#include <vector>

/*
    The client end of the pipes of the service (host/service.cpp), for the icon, its agent and the
    installer: the server may identify the client (SECURITY_IDENTIFICATION), and impersonate it only
    for the request that asks for it, the export of a model, which the service writes as its client;
    the server must be the process of the service AlbireoTraining, which an instance of the pipe
    created by another program is not, and the client writes nothing before it checked it. A service
    run with --console serves no client. With them, the state of the service and the folder of the
    programs its registration names, which the icon reads for the menu of the service.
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

    // The state of the service AlbireoTraining as its manager tells it (SERVICE_RUNNING, SERVICE_STOPPED, ...), 0 when
    // it is not registered or cannot be read.
    inline DWORD service_state()
    {
        SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
        if (!scm) return 0;
        DWORD state = 0;
        SC_HANDLE s = OpenServiceW(scm, L"AlbireoTraining", SERVICE_QUERY_STATUS);
        if (s)
        {
            SERVICE_STATUS st = {};
            if (QueryServiceStatus(s, &st)) state = st.dwCurrentState;
            CloseServiceHandle(s);
        }
        CloseServiceHandle(scm);
        return state;
    }

    /*
        The folder of the programs as the service manager registered the service AlbireoTraining: the folder of its
        binary, given as a quoted path or as a path up to its ".exe"; empty when the service is not registered or its
        registration cannot be read. A program that asks for the rights of an administrator starts the installer of
        that folder, which only the administrators change, never a program beside a copy of itself.
    */
    inline std::wstring service_folder()
    {
        SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
        if (!scm) return std::wstring();
        std::wstring binary;
        SC_HANDLE s = OpenServiceW(scm, L"AlbireoTraining", SERVICE_QUERY_CONFIG);
        if (s)
        {
            DWORD needed = 0;
            if (!QueryServiceConfigW(s, nullptr, 0, &needed) && GetLastError() == ERROR_INSUFFICIENT_BUFFER)
            {
                // Storage of 8-byte words for the structure the manager writes and the strings that follow it.
                std::vector<unsigned long long> storage(needed / sizeof(unsigned long long) + 1);
                QUERY_SERVICE_CONFIGW* config = reinterpret_cast<QUERY_SERVICE_CONFIGW*>(storage.data());
                if (QueryServiceConfigW(s, config, static_cast<DWORD>(storage.size() * sizeof(storage[0])), &needed) &&
                    config->lpBinaryPathName)
                    binary = config->lpBinaryPathName;
            }
            CloseServiceHandle(s);
        }
        CloseServiceHandle(scm);
        if (!binary.empty() && binary[0] == L'"')
        {
            const size_t close = binary.find(L'"', 1);
            binary = close == std::wstring::npos ? std::wstring() : binary.substr(1, close - 1);
        }
        else
        {
            size_t end = std::wstring::npos;
            for (size_t i = 0; end == std::wstring::npos && i + 4 <= binary.size(); ++i)
                if (CompareStringOrdinal(binary.c_str() + i, 4, L".exe", 4, TRUE) == CSTR_EQUAL)
                    end = i + 4;
            binary = end == std::wstring::npos ? std::wstring() : binary.substr(0, end);
        }
        const size_t slash = binary.find_last_of(L"\\/");
        return slash == std::wstring::npos ? std::wstring() : binary.substr(0, slash);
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
