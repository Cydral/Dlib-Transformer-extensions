// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "pch.h"
#include "link.h"

#include <chrono>
#include <vector>
#include "../service_pipe.h"
#include "../../core/channel.h"

namespace albireo::training::window_app
{
    std::wstring widen(const std::string& utf8)
    {
        if (utf8.empty())
            return std::wstring();
        const int n = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
        std::wstring out(static_cast<size_t>(n > 0 ? n : 0), L'\0');
        if (n > 0)
            MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), out.data(), n);
        return out;
    }

    std::string narrow(const std::wstring& wide)
    {
        if (wide.empty())
            return std::string();
        const int n = WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), nullptr, 0, nullptr,
            nullptr);
        std::string out(static_cast<size_t>(n > 0 ? n : 0), '\0');
        if (n > 0)
            WideCharToMultiByte(CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), out.data(), n, nullptr,
                nullptr);
        return out;
    }

    bool ask_service(const json& request, json& reply)
    {
        const HANDLE pipe = win::open_service_pipe(L"\\\\.\\pipe\\albireo-training", GENERIC_READ | GENERIC_WRITE);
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

    std::string sha256_hex(const std::string& data)
    {
        unsigned char digest[32] = {};
        BCRYPT_ALG_HANDLE algorithm = nullptr;
        BCRYPT_HASH_HANDLE hash = nullptr;
        const bool hashed = BCRYPT_SUCCESS(BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM, nullptr,
                0)) && BCRYPT_SUCCESS(BCryptCreateHash(algorithm, &hash, nullptr, 0, nullptr, 0, 0)) &&
            BCRYPT_SUCCESS(BCryptHashData(hash, reinterpret_cast<PUCHAR>(const_cast<char*>(data.data())),
                static_cast<ULONG>(data.size()), 0)) &&
            BCRYPT_SUCCESS(BCryptFinishHash(hash, digest, static_cast<ULONG>(sizeof(digest)), 0));
        if (hash)
            BCryptDestroyHash(hash);
        if (algorithm)
            BCryptCloseAlgorithmProvider(algorithm, 0);
        if (!hashed)
            return std::string();
        static const char* const digits = "0123456789abcdef";
        std::string out;
        for (const unsigned char b : digest)
        {
            out += digits[b >> 4];
            out += digits[b & 15];
        }
        return out;
    }

    std::wstring icon_program(std::string& error)
    {
        // The binary of the service as the service manager holds it: a quoted path, or a path up to its ".exe".
        std::wstring binary;
        const SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
        if (!scm)
        {
            error = "the service manager does not answer (error " + std::to_string(GetLastError()) + ")";
            return std::wstring();
        }
        const SC_HANDLE s = OpenServiceW(scm, L"AlbireoTraining", SERVICE_QUERY_CONFIG);
        const DWORD opened = s ? ERROR_SUCCESS : GetLastError();
        DWORD read = ERROR_SUCCESS;
        if (s)
        {
            DWORD needed = 0;
            if (!QueryServiceConfigW(s, nullptr, 0, &needed) && GetLastError() == ERROR_INSUFFICIENT_BUFFER)
            {
                // Storage of 8-byte words for the structure the manager writes and the strings that follow it.
                std::vector<unsigned long long> storage(needed / sizeof(unsigned long long) + 1);
                QUERY_SERVICE_CONFIGW* config = reinterpret_cast<QUERY_SERVICE_CONFIGW*>(storage.data());
                if (QueryServiceConfigW(s, config, static_cast<DWORD>(storage.size() * sizeof(storage[0])), &needed))
                    binary = config->lpBinaryPathName ? config->lpBinaryPathName : L"";
                else
                    read = GetLastError();
            }
            else
            {
                read = GetLastError();
            }
            CloseServiceHandle(s);
        }
        CloseServiceHandle(scm);
        if (opened == ERROR_SERVICE_DOES_NOT_EXIST)
        {
            error = "the service AlbireoTraining is not registered on this computer";
            return std::wstring();
        }
        if (opened != ERROR_SUCCESS || read != ERROR_SUCCESS || binary.empty())
        {
            error = "the registration of the service AlbireoTraining cannot be read (error " +
                std::to_string(opened != ERROR_SUCCESS ? opened : read) + ")";
            return std::wstring();
        }
        if (binary[0] == L'"')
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
        if (slash == std::wstring::npos)
        {
            error = "the path of the service AlbireoTraining names no folder";
            return std::wstring();
        }
        const std::wstring program = binary.substr(0, slash) + L"\\albireo-training.exe";
        const DWORD attributes = GetFileAttributesW(program.c_str());
        if (attributes == INVALID_FILE_ATTRIBUTES || (attributes & FILE_ATTRIBUTE_DIRECTORY))
        {
            error = "albireo-training.exe is not in the folder of the service AlbireoTraining";
            return std::wstring();
        }
        return program;
    }

    bool send_elevated(const json& requests, HWND owner, std::string& error)
    {
        const std::wstring program = icon_program(error);
        if (program.empty())
            return false;
        // The pipe the copy is told: its prefix and 32 hexadecimal digits drawn for this request alone.
        unsigned char drawn[16] = {};
        if (!BCRYPT_SUCCESS(BCryptGenRandom(nullptr, drawn, static_cast<ULONG>(sizeof(drawn)),
                BCRYPT_USE_SYSTEM_PREFERRED_RNG)))
        {
            error = "the system gave no random name for the pipe";
            return false;
        }
        std::wstring name = L"\\\\.\\pipe\\albireo-training-elevated-";
        static const wchar_t* const digits = L"0123456789abcdef";
        for (const unsigned char b : drawn)
        {
            name += digits[b >> 4];
            name += digits[b & 15];
        }
        SECURITY_ATTRIBUTES sa = {};
        sa.nLength = sizeof(sa);
        PSECURITY_DESCRIPTOR sd = nullptr;
        if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:P(A;;GA;;;SY)(A;;GA;;;BA)", SDDL_REVISION_1,
                &sd, nullptr))
        {
            error = "the security of the pipe cannot be set";
            return false;
        }
        sa.lpSecurityDescriptor = sd;
        const HANDLE pipe = CreateNamedPipeW(name.c_str(), PIPE_ACCESS_OUTBOUND | FILE_FLAG_FIRST_PIPE_INSTANCE |
            FILE_FLAG_OVERLAPPED, PIPE_TYPE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS, 1, 1 << 20, 0, 0, &sa);
        LocalFree(sd);
        if (pipe == INVALID_HANDLE_VALUE)
        {
            error = "the pipe of the requests cannot be created";
            return false;
        }
        SHELLEXECUTEINFOW info = {};
        info.cbSize = sizeof(info);
        // The shell shows no box of its own: the bar of the page tells what failed.
        info.fMask = SEE_MASK_NOCLOSEPROCESS | SEE_MASK_FLAG_NO_UI;
        info.hwnd = owner;
        info.lpVerb = L"runas";
        info.lpFile = program.c_str();
        const std::wstring parameters = L"--admin -pipe " + name;
        info.lpParameters = parameters.c_str();
        info.nShow = SW_HIDE;
        if (!ShellExecuteExW(&info) || !info.hProcess)
        {
            // The administrator who declines the prompt asked for nothing more: nothing to tell.
            error = GetLastError() == ERROR_CANCELLED ? "cancelled" : "the elevated copy of the icon did not start";
            CloseHandle(pipe);
            return false;
        }
        OVERLAPPED ov = {};
        ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        bool connected = ConnectNamedPipe(pipe, &ov) != FALSE || GetLastError() == ERROR_PIPE_CONNECTED;
        if (!connected && GetLastError() == ERROR_IO_PENDING)
        {
            // The copy connects at once, or ends without connecting.
            const HANDLE waits[2] = {ov.hEvent, info.hProcess};
            DWORD unused = 0;
            connected = WaitForMultipleObjects(2, waits, FALSE, 60000) == WAIT_OBJECT_0 &&
                GetOverlappedResult(pipe, &ov, &unused, FALSE);
            if (!connected)
                CancelIo(pipe);
        }
        bool sent = false;
        ULONG client = 0;
        if (connected && GetNamedPipeClientProcessId(pipe, &client) && client == GetProcessId(info.hProcess))
        {
            const std::string payload = requests.dump();
            OVERLAPPED wov = {};
            wov.hEvent = ov.hEvent;
            ResetEvent(ov.hEvent);
            DWORD written = 0;
            if (WriteFile(pipe, payload.data(), static_cast<DWORD>(payload.size()), &written, &wov))
                sent = written == payload.size();
            else if (GetLastError() == ERROR_IO_PENDING && WaitForSingleObject(ov.hEvent, 60000) == WAIT_OBJECT_0 &&
                     GetOverlappedResult(pipe, &wov, &written, FALSE))
                sent = written == payload.size();
            else
                CancelIo(pipe);
            FlushFileBuffers(pipe);
        }
        CloseHandle(ov.hEvent);
        CloseHandle(pipe);
        CloseHandle(info.hProcess);
        if (!sent)
            error = "the elevated copy of the icon did not take the requests";
        return sent;
    }

    bool run_elevated_action(const std::wstring& what, HWND owner, std::string& error)
    {
        const std::wstring program = icon_program(error);
        if (program.empty())
            return false;
        SHELLEXECUTEINFOW info = {};
        info.cbSize = sizeof(info);
        info.fMask = SEE_MASK_FLAG_NO_UI;
        info.hwnd = owner;
        info.lpVerb = L"runas";
        info.lpFile = program.c_str();
        const std::wstring parameters = L"--admin " + what;
        info.lpParameters = parameters.c_str();
        info.nShow = SW_HIDE;
        if (ShellExecuteExW(&info))
            return true;
        error = GetLastError() == ERROR_CANCELLED ? "cancelled" : "the elevated copy of the icon did not start";
        return false;
    }

    status_reader::~status_reader()
    {
        stop();
    }

    void status_reader::start(std::function<void(const json&)> deliver)
    {
        stop();
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            stop_ = false;
        }
        thread_ = std::thread([this, deliver] {
            json request = json::object();
            request["type"] = "status";
            std::unique_lock<std::mutex> lock(mutex_);
            while (!stop_)
            {
                lock.unlock();
                json reply;
                if (!ask_service(request, reply))
                    reply = json();
                lock.lock();
                if (stop_)
                    break;
                lock.unlock();
                deliver(reply);
                lock.lock();
                wake_.wait_for(lock, std::chrono::seconds(1), [this] { return stop_; });
            }
        });
    }

    void status_reader::stop()
    {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        if (thread_.joinable())
            thread_.join();
    }
}
