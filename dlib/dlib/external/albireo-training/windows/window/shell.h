// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#pragma once

#include "link.h"
#include "../model/layout.h"
#include "../model/lists.h"
#include "../model/requests.h"
#include "../model/texts.h"

namespace albireo::training::window_app
{
    class shell
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The window of Windows of the component (WinUI 3): the rail of its pages on the left, which shows
                the page of the master on the computer that leads its infrastructure alone, and the state of the
                service at its foot; each page its title and its note, a card of its sentences, the cards of its
                rows and the card of its actions, as the portable model lays them out (windows/model). The rows
                take what the status of the service gives them, a row the user changed keeping the change while
                the status keeps the value it had, and a reading the service did not answer leaves them as they
                were; an action builds its requests with the model and hands them to the elevated copy of the
                program of the icon (icon_program()), which shows them and sends them once confirmed; a reason why
                nothing is sent appears in a bar at the top of the page.

            THREAD SAFETY
                Everything runs on the thread of the window; the readings of the service and the hand-over of the
                requests run on threads of their own and come back to it through its queue. One hand-over runs at
                a time: the buttons of the actions wait until it ends.
        !*/
    public:
        shell();
        ~shell();
        shell(const shell&) = delete;
        shell& operator=(const shell&) = delete;

        // Builds the window, starts the readings of the service and shows the window.
        void open();

        // Brings the window to the front, as a second start of the program asks.
        void bring_to_front();

    private:
        struct row_ui
        {
            const window_model::row_spec* spec = nullptr;
            winrt::Microsoft::UI::Xaml::Controls::TextBox text{nullptr};
            winrt::Microsoft::UI::Xaml::Controls::ComboBox list{nullptr};
            winrt::Microsoft::UI::Xaml::Controls::ToggleSwitch toggle{nullptr};
            winrt::Microsoft::UI::Xaml::Controls::DropDownButton menu{nullptr};
            window_model::choice_list choices;  // the lines of a list or a menu and the value each stands for
            std::string filled;                 // the value the status last wrote in the row
            bool edited = false;                // the user changed the row since, or chose the line of its list
        };

        struct page_ui
        {
            winrt::Microsoft::UI::Xaml::Controls::StackPanel root{nullptr};
            winrt::Microsoft::UI::Xaml::Controls::InfoBar bar{nullptr};
            winrt::Microsoft::UI::Xaml::Controls::TextBlock sentences{nullptr};
            std::wstring shown;                 // the sentences last written
        };

        struct tile_ui
        {
            winrt::Microsoft::UI::Xaml::Controls::TextBlock value{nullptr};
            winrt::Microsoft::UI::Xaml::Controls::TextBlock note{nullptr};
        };

        std::wstring t(const std::string& key) const;
        void build();
        winrt::Microsoft::UI::Xaml::Controls::StackPanel build_page(window_model::page p);
        winrt::Microsoft::UI::Xaml::UIElement build_state_tiles();
        winrt::Microsoft::UI::Xaml::UIElement build_row(size_t index);
        winrt::Microsoft::UI::Xaml::FrameworkElement build_control(size_t index);
        void select(int page);
        void on_status(const json& status);
        void fill_rows(const json& status);
        void update_texts(const json& status);
        void update_footer(const json& status);
        row_ui* row(const char* label);
        std::string value_of(const row_ui& r) const;
        void write_row(row_ui& r, const std::string& value);
        void set_list(row_ui& r, const window_model::choice_list& list, int fallback);
        void set_menu(row_ui& r, const window_model::choice_list& list);
        std::string selected_schema();
        void add_teacher(const std::string& id);
        std::wstring pick(bool folder, const std::wstring& initial);
        void tell(int page, winrt::Microsoft::UI::Xaml::Controls::InfoBarSeverity severity, const std::wstring& what);
        winrt::fire_and_forget on_action(std::string label);
        void on_state_action(const wchar_t* what);
        void elevate(int page, std::function<bool(HWND, std::string&)> work);
        void set_busy(bool busy);
        HWND handle() const;

        window_model::language language_;
        winrt::Microsoft::UI::Xaml::Window window_{nullptr};
        winrt::Microsoft::UI::Xaml::Controls::NavigationView nav_{nullptr};
        winrt::Microsoft::UI::Xaml::Controls::ScrollViewer scroller_{nullptr};
        std::vector<winrt::Microsoft::UI::Xaml::Controls::NavigationViewItem> items_;
        std::vector<winrt::Microsoft::UI::Xaml::Controls::Button> action_buttons_;
        std::vector<page_ui> pages_;
        std::vector<row_ui> rows_;
        tile_ui compute_tile_, cap_tile_, readings_tile_;
        winrt::Microsoft::UI::Xaml::Shapes::Ellipse dot_{nullptr};
        winrt::Microsoft::UI::Xaml::Controls::TextBlock footer_{nullptr};
        int current_ = 0;
        bool leads_ = false;
        bool filling_ = false;          // the window writes the rows: their changes are not the user's
        bool busy_ = false;             // a hand-over to the elevated copy runs
        json status_;
        std::vector<window_model::pool_entry> pool_;
        std::string policy_seen_, computer_seen_, policy_read_;
        bool folders_known_ = false;
        int protection_read_ = 0;
        status_reader reader_;
        // Whether this object still lives, for the work that comes back to the window from another thread.
        std::shared_ptr<std::atomic<bool>> alive_;
    };
}
