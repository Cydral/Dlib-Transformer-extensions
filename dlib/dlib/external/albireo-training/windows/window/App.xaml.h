// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#pragma once

#include "App.xaml.g.h"
#include "shell.h"

namespace winrt::AlbireoTraining::implementation
{
    struct App : AppT<App>
    {
        App();

        // One window in a session of Windows: a second start of the program brings the first one to the front and
        // ends.
        void OnLaunched(Microsoft::UI::Xaml::LaunchActivatedEventArgs const&);

    private:
        std::unique_ptr<::albireo::training::window_app::shell> shell_;
        HANDLE instance_ = nullptr;
        HANDLE show_ = nullptr;
    };
}
