// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "pch.h"
#include "App.xaml.h"

namespace winrt::AlbireoTraining::implementation
{
    App::App()
    {
#if defined _DEBUG && !defined DISABLE_XAML_GENERATED_BREAK_ON_UNHANDLED_EXCEPTION
        UnhandledException([](Windows::Foundation::IInspectable const&,
            Microsoft::UI::Xaml::UnhandledExceptionEventArgs const&) {
            if (IsDebuggerPresent())
                __debugbreak();
        });
#endif
    }

    void App::OnLaunched(Microsoft::UI::Xaml::LaunchActivatedEventArgs const&)
    {
        instance_ = CreateMutexW(nullptr, FALSE, L"Local\\AlbireoTraining-window");
        if (GetLastError() == ERROR_ALREADY_EXISTS)
        {
            if (const HANDLE show = OpenEventW(EVENT_MODIFY_STATE, FALSE, L"Local\\AlbireoTraining-window-show"))
            {
                // This start holds the foreground the user gave it, and hands it to the window it brings back.
                AllowSetForegroundWindow(ASFW_ANY);
                SetEvent(show);
                CloseHandle(show);
            }
            Microsoft::UI::Xaml::Application::Current().Exit();
            return;
        }
        show_ = CreateEventW(nullptr, FALSE, FALSE, L"Local\\AlbireoTraining-window-show");
        shell_ = std::make_unique<::albireo::training::window_app::shell>();
        shell_->open();
        // The request of a second start comes back to the thread of the window, until its queue ends.
        if (show_)
        {
            const Microsoft::UI::Dispatching::DispatcherQueue queue =
                Microsoft::UI::Dispatching::DispatcherQueue::GetForCurrentThread();
            ::albireo::training::window_app::shell* const target = shell_.get();
            const HANDLE show = show_;
            std::thread([queue, target, show] {
                while (WaitForSingleObject(show, INFINITE) == WAIT_OBJECT_0)
                    if (!queue.TryEnqueue([target] { target->bring_to_front(); }))
                        return;
            }).detach();
        }
    }
}
