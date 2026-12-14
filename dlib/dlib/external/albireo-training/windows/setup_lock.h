// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_SETUP_LOCK_H_
#define ALBIREO_TRAINING_WINDOWS_SETUP_LOCK_H_

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <aclapi.h>
#include <sddl.h>

/*
    One installation of the component at a time on the computer: the wizard, a silent installation, the update
    that the service starts and the uninstallation each hold the mutex Global\AlbireoTraining-setup for their
    whole run, and the service starts no update while it exists (windows/setup.cpp, host/service.cpp). The
    installers make it with the administrators as its owner, SYSTEM and the administrators alone in its list of
    access. Any account may make an object of that name first, which it then owns: such an object neither holds
    an installation nor keeps the service from starting an update.
*/

namespace albireo
{
namespace training
{
namespace win
{
    const wchar_t* const setup_mutex_name = L"Global\\AlbireoTraining-setup";

    // Whether the owner of the kernel object is SYSTEM or the administrators, which only they can make it.
    inline bool owned_by_administrators(HANDLE object)
    {
        PSID owner = nullptr;
        PSECURITY_DESCRIPTOR sd = nullptr;
        if (GetSecurityInfo(object, SE_KERNEL_OBJECT, OWNER_SECURITY_INFORMATION, &owner, nullptr, nullptr,
                nullptr, &sd) != ERROR_SUCCESS)
            return false;
        const bool ok = owner && (IsWellKnownSid(owner, WinBuiltinAdministratorsSid) ||
            IsWellKnownSid(owner, WinLocalSystemSid));
        LocalFree(sd);
        return ok;
    }

    // Whether an installer of the component holds the mutex or waits for it; read by SYSTEM and the administrators.
    inline bool setup_running()
    {
        const HANDLE h = OpenMutexW(SYNCHRONIZE | READ_CONTROL, FALSE, setup_mutex_name);
        if (!h)
            return false;
        const bool installer = owned_by_administrators(h);
        CloseHandle(h);
        return installer;
    }

    class setup_lock
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The mutex of the installations, which an installer holds from the acquire() that returned true
                to the destruction of this object, or to the end of its process.
        !*/
    public:
        setup_lock() = default;
        ~setup_lock() { release(); }
        setup_lock(const setup_lock&) = delete;
        setup_lock& operator=(const setup_lock&) = delete;

        /*!
            ensures
                - Waits at most milliseconds for the installer that holds the mutex, and returns true once this
                  one holds it. An object of that name that no installer made, or that this process cannot open,
                  returns true at once without it: the installation runs as it did before the mutex existed.
                - Returns false when an installer still holds the mutex at the end of the wait.
        !*/
        bool acquire(DWORD milliseconds)
        {
            release();
            SECURITY_ATTRIBUTES sa = {sizeof(sa), nullptr, FALSE};
            PSECURITY_DESCRIPTOR sd = nullptr;
            if (ConvertStringSecurityDescriptorToSecurityDescriptorW(L"O:BAD:P(A;;GA;;;SY)(A;;GA;;;BA)",
                    SDDL_REVISION_1, &sd, nullptr))
                sa.lpSecurityDescriptor = sd;
            const HANDLE h = CreateMutexW(&sa, FALSE, setup_mutex_name);
            const DWORD made = GetLastError();
            if (sd)
                LocalFree(sd);
            if (!h)
                return true;
            if (made == ERROR_ALREADY_EXISTS && !owned_by_administrators(h))
            {
                CloseHandle(h);
                return true;
            }
            const DWORD w = WaitForSingleObject(h, milliseconds);
            if (w != WAIT_OBJECT_0 && w != WAIT_ABANDONED)
            {
                CloseHandle(h);
                return false;
            }
            mutex_ = h;
            return true;
        }

        void release()
        {
            if (!mutex_)
                return;
            ReleaseMutex(mutex_);
            CloseHandle(mutex_);
            mutex_ = nullptr;
        }

    private:
        HANDLE mutex_ = nullptr;
    };
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_SETUP_LOCK_H_
