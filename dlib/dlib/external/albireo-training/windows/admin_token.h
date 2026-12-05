// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_ADMIN_TOKEN_H_
#define ALBIREO_TRAINING_WINDOWS_ADMIN_TOKEN_H_

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

/*
    The owner of what an elevated program of the component makes. With the policy "System objects: Default owner for
    objects created by members of the Administrators group" set to "Object creator", what an elevated administrator
    makes belongs to its account, which its unelevated programs share: they would then hold the rights of an owner over
    it, the right to change its permissions among them. The installer and the window of an administrator give the
    owner of their token to the administrators at their start, so that what they and their children make belongs to
    the administrators whatever that policy says.
*/

namespace albireo
{
namespace training
{
namespace win
{
    /*!
        requires
            - The process runs elevated: its token holds the group of the administrators as a group that may own.
        ensures
            - Makes the administrators the default owner of the token of the process, which the processes it starts
              afterwards inherit. Returns false when the token cannot be changed.
    !*/
    inline bool own_as_administrators()
    {
        HANDLE token = nullptr;
        if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_DEFAULT | TOKEN_QUERY, &token))
            return false;
        BYTE sid[SECURITY_MAX_SID_SIZE];
        DWORD size = sizeof(sid);
        TOKEN_OWNER owner = {sid};
        const bool ok = CreateWellKnownSid(WinBuiltinAdministratorsSid, nullptr, sid, &size) &&
            SetTokenInformation(token, TokenOwner, &owner, sizeof(owner));
        CloseHandle(token);
        return ok;
    }
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_ADMIN_TOKEN_H_
