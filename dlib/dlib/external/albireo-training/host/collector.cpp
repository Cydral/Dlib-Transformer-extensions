// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    albireo-training-collector: walks the folders of an account and reads its documents for the
    service, through the frames of its standard input and output (core/collector.h). The service
    starts it under the token of the account with a low integrity, alone in a job without child
    process, with a filter of the firewall that blocks its network; it starts itself at the lowest
    priority of the processor and of the disk.
*/
#include <cstdio>
#include "../core/collector.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

int main()
{
#if defined(_WIN32)
    // The libraries it loads by their name come from System32 alone (CMakeLists.txt).
    SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32);
    SetPriorityClass(GetCurrentProcess(), PROCESS_MODE_BACKGROUND_BEGIN);
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
    albireo::training::channel ch = albireo::training::handle_channel(GetStdHandle(STD_INPUT_HANDLE),
        GetStdHandle(STD_OUTPUT_HANDLE), 1u << 20);
#else
    if (nice(19) == -1) std::fprintf(stderr, "the priority stays as it is\n");
    albireo::training::channel ch = albireo::training::fd_channel(0, 1, 1u << 20);
#endif
    return albireo::training::run_collector(ch);
}
