// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "pch.h"
#include "shell.h"

#include <algorithm>
#include "../../common/version.h"
#include "../../core/policy.h"
#include "../model/sentences.h"

namespace xaml = winrt::Microsoft::UI::Xaml;
namespace automation = winrt::Microsoft::UI::Xaml::Automation;
namespace controls = winrt::Microsoft::UI::Xaml::Controls;
namespace media = winrt::Microsoft::UI::Xaml::Media;
namespace wm = albireo::training::window_model;

namespace albireo::training::window_app
{
    namespace
    {
        // The language of the interface of Windows, English for any language the component does not write.
        wm::language windows_language()
        {
            switch (PRIMARYLANGID(GetUserDefaultUILanguage()))
            {
                case LANG_FRENCH: return wm::language::french;
                case LANG_GERMAN: return wm::language::german;
                case LANG_ITALIAN: return wm::language::italian;
                case LANG_SPANISH: return wm::language::spanish;
                default: return wm::language::english;
            }
        }

        // A resource of WinUI, a style or a brush of the theme; null when the resources hold none of that name.
        template <typename T>
        T resource(const wchar_t* key)
        {
            try
            {
                return xaml::Application::Current().Resources().Lookup(winrt::box_value(winrt::hstring(key)))
                    .try_as<T>();
            }
            catch (const winrt::hresult_error&)
            {
                return T{nullptr};
            }
        }

        controls::TextBlock text_block(const std::wstring& text, const wchar_t* style)
        {
            controls::TextBlock block;
            if (const xaml::Style s = resource<xaml::Style>(style))
                block.Style(s);
            block.Text(text);
            block.TextWrapping(xaml::TextWrapping::Wrap);
            return block;
        }

        // The name and the help a screen reader gives a control: those of its row.
        void describe(xaml::DependencyObject const& control, const std::wstring& name, const std::wstring& help)
        {
            automation::AutomationProperties::SetName(control, name);
            automation::AutomationProperties::SetHelpText(control, help);
        }

        // Whether two paths name the same file or folder, as Windows compares them: without regard to case.
        bool same_path(const std::wstring& a, const std::wstring& b)
        {
            return CompareStringOrdinal(a.c_str(), static_cast<int>(a.size()), b.c_str(), static_cast<int>(b.size()),
                TRUE) == CSTR_EQUAL;
        }

        // The secondary color of the theme, for what a text says beside its value.
        void dim(controls::TextBlock const& block)
        {
            if (const media::Brush b = resource<media::Brush>(L"TextFillColorSecondaryBrush"))
                block.Foreground(b);
        }

        media::SolidColorBrush solid(uint8_t r, uint8_t g, uint8_t b)
        {
            return media::SolidColorBrush(winrt::Microsoft::UI::ColorHelper::FromArgb(255, r, g, b));
        }

        // A card of a page, in the colors of the cards of the theme: its heading, then what it holds.
        controls::Border card(const std::wstring& heading, xaml::UIElement const& body)
        {
            controls::StackPanel panel;
            panel.Spacing(12);
            if (!heading.empty())
                panel.Children().Append(text_block(heading, L"SubtitleTextBlockStyle"));
            panel.Children().Append(body);
            controls::Border box;
            box.Child(panel);
            box.Padding(xaml::Thickness{20, 16, 20, 18});
            box.CornerRadius(xaml::CornerRadius{8, 8, 8, 8});
            box.BorderThickness(xaml::Thickness{1, 1, 1, 1});
            if (const media::Brush back = resource<media::Brush>(L"CardBackgroundFillColorDefaultBrush"))
                box.Background(back);
            if (const media::Brush edge = resource<media::Brush>(L"CardStrokeColorDefaultBrush"))
                box.BorderBrush(edge);
            return box;
        }

        // The icons of the pages in the rail, from the font of the symbols of Windows.
        const wchar_t* const page_glyphs[] = {L"\xE80F", L"\xE8B7", L"\xE9D9", L"\xE8F1", L"\xE7EF", L"\xE7BE",
            L"\xE890", L"\xE713"};
    }

    shell::shell() : language_(windows_language()), alive_(std::make_shared<std::atomic<bool>>(true))
    {
        for (const wm::row_spec& spec : wm::rows())
        {
            row_ui r;
            r.spec = &spec;
            rows_.push_back(r);
        }
        pages_.resize(static_cast<size_t>(wm::page_count));
    }

    shell::~shell()
    {
        *alive_ = false;
        reader_.stop();
    }

    std::wstring shell::t(const std::string& key) const
    {
        return widen(wm::text(key, language_));
    }

    void shell::open()
    {
        window_ = xaml::Window();
        window_.Title(widen(ALBIREO_TRAINING_PRODUCT_NAME));
        build();
        try
        {
            window_.SystemBackdrop(media::MicaBackdrop());
        }
        catch (const winrt::hresult_error&)
        {
        }
        // Its size at the scale of its monitor, and the icon of the programs of the component.
        const HWND h = handle();
        const double scale = h ? GetDpiForWindow(h) / 96.0 : 1.0;
        window_.AppWindow().Resize(winrt::Windows::Graphics::SizeInt32{static_cast<int32_t>(1180 * scale),
            static_cast<int32_t>(800 * scale)});
        if (h)
        {
            const HINSTANCE self = GetModuleHandleW(nullptr);
            // windows.h makes small a macro: the two icons are named for their size in the shell.
            const HANDLE large_icon = LoadImageW(self, MAKEINTRESOURCEW(1), IMAGE_ICON, GetSystemMetrics(SM_CXICON),
                GetSystemMetrics(SM_CYICON), 0);
            const HANDLE caption_icon = LoadImageW(self, MAKEINTRESOURCEW(1), IMAGE_ICON,
                GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), 0);
            if (large_icon)
                SendMessageW(h, WM_SETICON, ICON_BIG, reinterpret_cast<LPARAM>(large_icon));
            if (caption_icon)
                SendMessageW(h, WM_SETICON, ICON_SMALL, reinterpret_cast<LPARAM>(caption_icon));
        }
        const std::shared_ptr<std::atomic<bool>> alive = alive_;
        window_.Closed([alive](auto&&, auto&&) { *alive = false; });
        // The readings of the service come back to the thread of the window.
        const winrt::Microsoft::UI::Dispatching::DispatcherQueue queue = window_.DispatcherQueue();
        reader_.start([this, alive, queue](const json& status) {
            queue.TryEnqueue([this, alive, status]() {
                if (*alive)
                    on_status(status);
            });
        });
        window_.Activate();
    }

    void shell::bring_to_front()
    {
        // A start that comes once the window closed finds nothing to bring.
        if (!window_ || !*alive_)
            return;
        try
        {
            window_.Activate();
        }
        catch (const winrt::hresult_error&)
        {
            return;
        }
        if (const HWND h = handle())
        {
            ShowWindow(h, IsIconic(h) ? SW_RESTORE : SW_SHOW);
            SetForegroundWindow(h);
        }
    }

    HWND shell::handle() const
    {
        HWND h = nullptr;
        if (window_)
            if (const winrt::com_ptr<::IWindowNative> native = window_.try_as<::IWindowNative>())
                native->get_WindowHandle(&h);
        return h;
    }

    void shell::build()
    {
        nav_ = controls::NavigationView();
        nav_.PaneDisplayMode(controls::NavigationViewPaneDisplayMode::Left);
        nav_.IsBackButtonVisible(controls::NavigationViewBackButtonVisible::Collapsed);
        nav_.IsSettingsVisible(false);
        nav_.IsPaneToggleButtonVisible(false);
        nav_.OpenPaneLength(240);
        // The name of the product and its version above the rail.
        controls::StackPanel header;
        header.Spacing(2);
        header.Padding(xaml::Thickness{16, 14, 16, 14});
        header.Children().Append(text_block(widen(ALBIREO_TRAINING_PRODUCT_NAME), L"SubtitleTextBlockStyle"));
        controls::TextBlock version = text_block(widen(ALBIREO_TRAINING_VERSION), L"CaptionTextBlockStyle");
        dim(version);
        header.Children().Append(version);
        nav_.PaneHeader(header);
        for (int p = 0; p < wm::page_count; ++p)
        {
            controls::NavigationViewItem item;
            item.Content(winrt::box_value(winrt::hstring(t(wm::page_key(static_cast<wm::page>(p))))));
            controls::FontIcon icon;
            icon.Glyph(page_glyphs[p]);
            item.Icon(icon);
            item.Tag(winrt::box_value(p));
            // The page of the master appears once the service says that this computer leads its infrastructure.
            if (p == static_cast<int>(wm::page::master))
                item.Visibility(xaml::Visibility::Collapsed);
            nav_.MenuItems().Append(item);
            items_.push_back(item);
        }
        // The state of the service at the foot of the rail.
        controls::StackPanel foot;
        foot.Orientation(controls::Orientation::Horizontal);
        foot.Spacing(8);
        foot.Padding(xaml::Thickness{16, 12, 16, 16});
        dot_ = xaml::Shapes::Ellipse();
        dot_.Width(10);
        dot_.Height(10);
        dot_.VerticalAlignment(xaml::VerticalAlignment::Center);
        dot_.Fill(solid(156, 163, 175));
        footer_ = text_block(t("no_service"), L"CaptionTextBlockStyle");
        footer_.VerticalAlignment(xaml::VerticalAlignment::Center);
        footer_.MaxWidth(190);
        foot.Children().Append(dot_);
        foot.Children().Append(footer_);
        nav_.PaneFooter(foot);
        for (int p = 0; p < wm::page_count; ++p)
            pages_[static_cast<size_t>(p)].root = build_page(static_cast<wm::page>(p));
        scroller_ = controls::ScrollViewer();
        scroller_.HorizontalScrollBarVisibility(controls::ScrollBarVisibility::Disabled);
        scroller_.VerticalScrollBarVisibility(controls::ScrollBarVisibility::Auto);
        nav_.Content(scroller_);
        nav_.SelectionChanged([this](controls::NavigationView const&,
            controls::NavigationViewSelectionChangedEventArgs const& args) {
            if (const controls::NavigationViewItem item = args.SelectedItem().try_as<controls::NavigationViewItem>())
                select(winrt::unbox_value<int32_t>(item.Tag()));
        });
        window_.Content(nav_);
        nav_.SelectedItem(items_[0]);
        select(0);
    }

    controls::StackPanel shell::build_page(wm::page p)
    {
        const size_t index = static_cast<size_t>(p);
        controls::StackPanel root;
        root.Spacing(16);
        root.Padding(xaml::Thickness{32, 24, 32, 32});
        root.MaxWidth(1100);
        root.Children().Append(text_block(t(wm::page_key(p)), L"TitleTextBlockStyle"));
        controls::TextBlock note = text_block(t(wm::page_note_key(p)), L"BodyTextBlockStyle");
        dim(note);
        root.Children().Append(note);
        // Why an action sent nothing, or what failed: closed until then.
        controls::InfoBar bar;
        bar.IsClosable(true);
        bar.IsOpen(false);
        root.Children().Append(bar);
        pages_[index].bar = bar;
        if (p == wm::page::state)
            root.Children().Append(build_state_tiles());
        controls::TextBlock sentences = text_block(std::wstring(), L"BodyTextBlockStyle");
        sentences.IsTextSelectionEnabled(true);
        pages_[index].sentences = sentences;
        root.Children().Append(card(t("group_overview"), sentences));
        // The rows of the page, card by card, in the order of the first row of each card.
        std::vector<std::string> groups;
        for (const row_ui& r : rows_)
            if (r.spec->where == p && std::find(groups.begin(), groups.end(), r.spec->group) == groups.end())
                groups.push_back(r.spec->group);
        for (const std::string& group : groups)
        {
            controls::StackPanel body;
            body.Spacing(16);
            for (size_t i = 0; i < rows_.size(); ++i)
                if (rows_[i].spec->where == p && group == rows_[i].spec->group)
                    body.Children().Append(build_row(i));
            root.Children().Append(card(t(group), body));
        }
        // The actions of the page, and on the page of the state those that turn the component on and off.
        controls::VariableSizedWrapGrid buttons;
        buttons.Orientation(controls::Orientation::Horizontal);
        buttons.ItemWidth(236);
        buttons.ItemHeight(44);
        bool any = false;
        for (const wm::action_spec& a : wm::actions())
        {
            if (a.where != p)
                continue;
            controls::Button b;
            b.Content(winrt::box_value(winrt::hstring(t(a.label))));
            b.HorizontalAlignment(xaml::HorizontalAlignment::Stretch);
            b.Margin(xaml::Thickness{0, 0, 8, 8});
            const std::string label = a.label;
            b.Click([this, label](auto&&, auto&&) { on_action(label); });
            buttons.Children().Append(b);
            action_buttons_.push_back(b);
            any = true;
        }
        if (p == wm::page::state)
        {
            const std::pair<const char*, const wchar_t*> state_actions[] = {{"enable", L"enable on"},
                {"disable", L"enable off"}, {"selftest", L"selftest"}};
            for (const auto& action : state_actions)
            {
                controls::Button b;
                b.Content(winrt::box_value(winrt::hstring(t(action.first))));
                b.HorizontalAlignment(xaml::HorizontalAlignment::Stretch);
                b.Margin(xaml::Thickness{0, 0, 8, 8});
                const wchar_t* what = action.second;
                b.Click([this, what](auto&&, auto&&) { on_state_action(what); });
                buttons.Children().Append(b);
                action_buttons_.push_back(b);
            }
            any = true;
        }
        if (any)
            root.Children().Append(card(t("group_actions"), buttons));
        return root;
    }

    xaml::UIElement shell::build_state_tiles()
    {
        controls::Grid grid;
        grid.ColumnSpacing(16);
        const auto add = [&grid](int column, const std::wstring& caption, tile_ui& tile) {
            controls::ColumnDefinition c;
            c.Width(xaml::GridLength{1, xaml::GridUnitType::Star});
            grid.ColumnDefinitions().Append(c);
            controls::StackPanel body;
            body.Spacing(4);
            controls::TextBlock top = text_block(caption, L"CaptionTextBlockStyle");
            dim(top);
            tile.value = text_block(L"-", L"SubtitleTextBlockStyle");
            tile.note = text_block(std::wstring(), L"CaptionTextBlockStyle");
            dim(tile.note);
            body.Children().Append(top);
            body.Children().Append(tile.value);
            body.Children().Append(tile.note);
            const controls::Border box = card(std::wstring(), body);
            controls::Grid::SetColumn(box, column);
            grid.Children().Append(box);
        };
        add(0, t("compute_state"), compute_tile_);
        add(1, t("cap"), cap_tile_);
        add(2, t("readings"), readings_tile_);
        return grid;
    }

    xaml::UIElement shell::build_row(size_t index)
    {
        const wm::row_spec& s = *rows_[index].spec;
        controls::Grid grid;
        grid.ColumnSpacing(24);
        controls::ColumnDefinition words_column, control_column;
        words_column.Width(xaml::GridLength{1, xaml::GridUnitType::Star});
        control_column.Width(xaml::GridLength{0, xaml::GridUnitType::Auto});
        grid.ColumnDefinitions().Append(words_column);
        grid.ColumnDefinitions().Append(control_column);
        // Its name, and under it what it is for.
        controls::StackPanel words;
        words.Spacing(2);
        words.VerticalAlignment(xaml::VerticalAlignment::Center);
        words.Children().Append(text_block(t(s.label), L"BodyStrongTextBlockStyle"));
        controls::TextBlock hint = text_block(t(std::string(s.label) + "_hint"), L"CaptionTextBlockStyle");
        dim(hint);
        words.Children().Append(hint);
        grid.Children().Append(words);
        const xaml::FrameworkElement control = build_control(index);
        control.VerticalAlignment(xaml::VerticalAlignment::Center);
        controls::Grid::SetColumn(control, 1);
        grid.Children().Append(control);
        return grid;
    }

    xaml::FrameworkElement shell::build_control(size_t index)
    {
        row_ui& r = rows_[index];
        const wm::row_spec& s = *r.spec;
        const std::wstring name = t(s.label), help = t(std::string(s.label) + "_hint");
        r.filled = s.initial;
        if (s.kind == wm::row_kind::choice && std::string(s.label) == "teacher_pick")
        {
            // The models of Albireo in a menu: the one chosen joins the teachers of the row below, and the arrows
            // of the keyboard that go through the menu take none (set_menu()).
            r.menu = controls::DropDownButton();
            r.menu.Content(winrt::box_value(winrt::hstring(t("choose"))));
            controls::MenuFlyout flyout;
            flyout.Placement(controls::Primitives::FlyoutPlacementMode::BottomEdgeAlignedLeft);
            r.menu.Flyout(flyout);
            r.menu.IsEnabled(false);
            describe(r.menu, name, help);
            return r.menu;
        }
        if (s.kind == wm::row_kind::toggle)
        {
            r.toggle = controls::ToggleSwitch();
            describe(r.toggle, name, help);
            r.toggle.IsOn(std::string(s.initial) != "no");
            r.toggle.Toggled([this, index](auto&&, auto&&) {
                if (!filling_)
                    rows_[index].edited = true;
            });
            return r.toggle;
        }
        if (s.kind == wm::row_kind::choice)
        {
            r.list = controls::ComboBox();
            describe(r.list, name, help);
            r.list.MinWidth(320);
            r.list.MaxWidth(520);
            if (std::string(s.label) == "protection")
            {
                int level = 0;
                set_list(r, wm::protection_list(0, 0, language_, level), level);
            }
            else
            {
                // The values the layout gives the list; the service fills the others.
                wm::choice_list fixed;
                for (const std::string& v : wm::typed_list(s.values))
                {
                    fixed.lines.push_back(v);
                    fixed.values.push_back(v);
                }
                set_list(r, fixed, fixed.index_of(s.initial));
            }
            r.list.SelectionChanged([this, index](auto&&, auto&&) {
                if (filling_)
                    return;
                rows_[index].edited = true;
                if (std::string(rows_[index].spec->label) == "schema")
                {
                    // The schema shown names the teachers a member may be given, and the sentences of the page; a
                    // reading the service did not answer leaves the lists as they are (on_status()).
                    const json& now = status_;
                    if (now.is_object())
                        fill_rows(now);
                    update_texts(now);
                }
            });
            return r.list;
        }
        r.text = controls::TextBox();
        describe(r.text, name, help);
        r.text.Text(widen(s.initial));
        r.text.TextChanged([this, index](auto&&, auto&&) {
            if (!filling_)
                rows_[index].edited = true;
        });
        if (s.kind == wm::row_kind::number)
        {
            r.text.Width(120);
            if (!*s.unit)
                return r.text;
            controls::StackPanel with_unit;
            with_unit.Orientation(controls::Orientation::Horizontal);
            with_unit.Spacing(8);
            controls::TextBlock unit = text_block(t(s.unit), L"BodyTextBlockStyle");
            unit.VerticalAlignment(xaml::VerticalAlignment::Center);
            with_unit.Children().Append(r.text);
            with_unit.Children().Append(unit);
            return with_unit;
        }
        r.text.Width(360);
        if (s.kind != wm::row_kind::folder && s.kind != wm::row_kind::file)
            return r.text;
        /*
            A folder or a file, typed or chosen in the dialog of Windows, which opens on the first folder the row
            holds or on its file; a row of several folders takes the one chosen after those it holds, once.
        */
        controls::Button choose;
        choose.Content(winrt::box_value(winrt::hstring(t("choose"))));
        describe(choose, name + widen(wm::colon(language_)) + t("choose"), help);
        const bool folder = s.kind == wm::row_kind::folder;
        choose.Click([this, index, folder](auto&&, auto&&) {
            row_ui& target = rows_[index];
            const std::wstring current = target.text.Text().c_str();
            const std::vector<std::string> held = wm::typed_list(narrow(current));
            const std::wstring picked = pick(folder, folder ? (held.empty() ? std::wstring() : widen(held.front())) :
                current);
            if (picked.empty())
                return;
            if (!folder || target.spec->single || held.empty())
            {
                target.text.Text(picked);
                return;
            }
            for (const std::string& h : held)
                if (same_path(widen(h), picked))
                    return;
            target.text.Text(current + L"; " + picked);
        });
        controls::StackPanel with_button;
        with_button.Orientation(controls::Orientation::Horizontal);
        with_button.Spacing(8);
        with_button.Children().Append(r.text);
        with_button.Children().Append(choose);
        return with_button;
    }

    void shell::select(int page)
    {
        if (page < 0 || page >= wm::page_count)
            return;
        current_ = page;
        scroller_.Content(pages_[static_cast<size_t>(page)].root);
        scroller_.ChangeView(nullptr, winrt::box_value(0.0).as<winrt::Windows::Foundation::IReference<double>>(),
            nullptr);
        update_texts(status_);
    }

    void shell::on_status(const json& status)
    {
        status_ = status;
        // Read through a constant: a member read adds nothing to the status, which stays as the service gave it.
        const json& s = status_;
        /*
            A reading the service did not answer (a restart, an update, a moment its pipe served another client)
            leaves the rail and the rows as they were, the choices made in the lists included: the sentences, the
            tiles and the foot of the rail say that the service does not answer.
        */
        if (s.is_object())
        {
            // The page of the master for the computer that leads its infrastructure alone.
            const bool leads = s["roles"]["role"]["master"].as_bool(false);
            if (leads != leads_)
            {
                leads_ = leads;
                const size_t master = static_cast<size_t>(wm::page::master);
                items_[master].Visibility(leads ? xaml::Visibility::Visible : xaml::Visibility::Collapsed);
                if (!leads && current_ == static_cast<int>(master))
                    nav_.SelectedItem(items_[0]);
            }
            fill_rows(s);
        }
        update_texts(s);
        update_footer(s);
    }

    shell::row_ui* shell::row(const char* label)
    {
        for (row_ui& r : rows_)
            if (std::string(r.spec->label) == label)
                return &r;
        return nullptr;
    }

    std::string shell::value_of(const row_ui& r) const
    {
        if (r.toggle)
            return r.toggle.IsOn() ? "yes" : "no";
        if (r.list)
        {
            const int at = r.list.SelectedIndex();
            return at >= 0 && static_cast<size_t>(at) < r.choices.lines.size() ?
                r.choices.lines[static_cast<size_t>(at)] : std::string();
        }
        if (r.text)
            return narrow(r.text.Text().c_str());
        return std::string();
    }

    void shell::write_row(row_ui& r, const std::string& value)
    {
        // A row the user changed keeps the change while the status keeps the value it wrote there.
        if (r.edited && value == r.filled)
            return;
        filling_ = true;
        if (r.toggle)
            r.toggle.IsOn(value != "no");
        else if (r.text)
            r.text.Text(widen(value));
        else if (r.list)
            r.list.SelectedIndex(r.choices.index_of(value));
        filling_ = false;
        r.filled = value;
        r.edited = false;
    }

    void shell::set_list(row_ui& r, const wm::choice_list& list, int fallback)
    {
        if (!r.list || (list.lines == r.choices.lines && list.values == r.choices.values))
            return;
        /*
            The line chosen stays on the value it stands for while the list moves. An empty value, the entry of a
            new schema, stays only when the user chose it: otherwise it is the one line of a list that waits for
            its first schema, and the default schema takes its place as in the window of the icon.
        */
        const int at = r.list.SelectedIndex();
        const std::string chosen = at >= 0 && static_cast<size_t>(at) < r.choices.values.size() ?
            r.choices.values[static_cast<size_t>(at)] : std::string();
        const int kept = at >= 0 && (!chosen.empty() || r.edited) ? list.index_of(chosen) : -1;
        filling_ = true;
        r.list.Items().Clear();
        for (const std::string& line : list.lines)
            r.list.Items().Append(winrt::box_value(winrt::hstring(widen(line))));
        r.choices = list;
        r.list.SelectedIndex(kept >= 0 ? kept : fallback);
        filling_ = false;
        // A choice the list no longer holds gives the line back to the window.
        if (kept < 0)
            r.edited = false;
    }

    void shell::set_menu(row_ui& r, const wm::choice_list& list)
    {
        if (!r.menu || (list.lines == r.choices.lines && list.values == r.choices.values))
            return;
        const controls::MenuFlyout flyout = r.menu.Flyout().try_as<controls::MenuFlyout>();
        if (!flyout)
            return;
        flyout.Items().Clear();
        for (size_t i = 0; i < list.lines.size(); ++i)
        {
            controls::MenuFlyoutItem item;
            item.Text(widen(list.lines[i]));
            const std::string id = list.values[i];
            item.Click([this, id](auto&&, auto&&) { add_teacher(id); });
            flyout.Items().Append(item);
        }
        r.choices = list;
        r.menu.IsEnabled(!list.lines.empty());
    }

    std::string shell::selected_schema()
    {
        const row_ui* r = row("schema");
        if (!r || !r->list)
            return std::string();
        const int at = r->list.SelectedIndex();
        return at >= 0 && static_cast<size_t>(at) < r->choices.values.size() ?
            r->choices.values[static_cast<size_t>(at)] : std::string();
    }

    void shell::fill_rows(const json& s)
    {
        // The policy, once it changed: its rows, and its level of protection, which a saving compares with the level
        // chosen (requests_of()).
        const json& policy = s["policy"];
        if (policy.is_object() && policy.contains("pseudonymize") && policy.dump() != policy_seen_)
        {
            policy_seen_ = policy.dump();
            bool folders = false;
            for (const auto& kv : wm::policy_values(policy, folders))
                if (row_ui* r = row(kv.first.c_str()))
                    write_row(*r, kv.second);
            folders_known_ = folders;
            if (row_ui* r = row("protection"))
            {
                int level = 0;
                set_list(*r, wm::protection_list(policy["noise_floor"].as_double(0), policy["max_epsilon"].as_double(0),
                    language_, level), level);
                filling_ = true;
                r->list.SelectedIndex(level);
                filling_ = false;
                protection_read_ = level;
            }
            policy_read_ = sha256_hex(policy_seen_);
        }
        const json& roles = s["roles"];
        if (row_ui* r = row("architecture"))
        {
            const wm::choice_list forms = wm::architecture_list(roles["architectures"]);
            if (!forms.lines.empty())
                set_list(*r, forms, 0);
        }
        if (row_ui* r = row("schema"))
            set_list(*r, wm::schema_list(roles, language_), 0);
        pool_ = wm::pool_of(roles);
        if (row_ui* r = row("pool_student"))
            set_list(*r, wm::pool_list(pool_, language_), -1);
        const json& models = s["albireo_models"];
        if (models.is_array())
        {
            if (row_ui* r = row("teacher_pick"))
                set_menu(*r, wm::teacher_pick_list(models, language_));
            if (row_ui* r = row("base_model"))
                set_list(*r, wm::base_model_list(models), 0);
        }
        if (row_ui* r = row("teacher_assigned"))
            set_list(*r, wm::teacher_list(roles, selected_schema(), models, language_), -1);
        // This computer as its master sees it, written again only when the service changes it.
        const json& computer = roles["role"]["computer"];
        if (computer.is_object() && computer.dump() != computer_seen_)
        {
            computer_seen_ = computer.dump();
            if (row_ui* r = row("computer_name"))
                write_row(*r, computer["name"].as_string());
            if (row_ui* r = row("available"))
                write_row(*r, computer["available"].as_bool(true) ? "yes" : "no");
        }
    }

    void shell::update_texts(const json& s)
    {
        page_ui& page = pages_[static_cast<size_t>(current_)];
        const std::wstring text = widen(wm::page_text(static_cast<wm::page>(current_), s, selected_schema(),
            language_));
        if (page.sentences && text != page.shown)
        {
            page.sentences.Text(text);
            page.shown = text;
        }
        if (current_ != static_cast<int>(wm::page::state) || !compute_tile_.value)
            return;
        // The tiles of the state: the computation and why it waits, the cap of the processor, the readings.
        if (!s.is_object() || !s.contains("compute"))
        {
            compute_tile_.value.Text(t("no_service"));
            compute_tile_.note.Text(L"");
            cap_tile_.value.Text(L"-");
            cap_tile_.note.Text(L"");
            readings_tile_.value.Text(L"-");
            readings_tile_.note.Text(L"");
            return;
        }
        const bool computing = s["compute"].as_bool(false);
        compute_tile_.value.Text(t(computing ? "computing" : s["enabled"].as_bool(false) ? "paused" : "disabled"));
        std::wstring why;
        for (const json& reason : s["reasons"].elements())
            why += (why.empty() ? L"" : L", ") + t(reason.as_string());
        compute_tile_.note.Text(computing ? std::wstring() : why.empty() ? t("waiting") : why);
        const json& r = s["readings"];
        cap_tile_.value.Text(std::to_wstring(s["cpu_cap"].as_int(0)) + L" %");
        const double other = r["other_gpu"].as_double(-1);
        cap_tile_.note.Text(widen(wm::label("other_gpu_use", language_) +
            wm::reading(other < 0 ? -1 : other * 100, "%", language_)));
        readings_tile_.value.Text(widen("CPU " + wm::reading(r["cpu_celsius"].as_double(-1), "\xC2\xB0" "C",
            language_)));
        const double memory = r["memory_available"].as_double(-1);
        readings_tile_.note.Text(widen("GPU " + wm::reading(r["gpu_celsius"].as_double(-1), "\xC2\xB0" "C",
            language_) + "   " + wm::label("word_memory", language_) +
            wm::reading(memory < 0 ? -1 : memory * 100, "%", language_)));
    }

    void shell::update_footer(const json& s)
    {
        if (!s.is_object() || !s.contains("compute"))
        {
            dot_.Fill(solid(156, 163, 175));
            footer_.Text(t("no_service"));
            return;
        }
        const bool computing = s["compute"].as_bool(false), enabled = s["enabled"].as_bool(false);
        dot_.Fill(computing ? solid(47, 163, 96) : enabled ? solid(255, 176, 59) : solid(156, 163, 175));
        footer_.Text(t(computing ? "computing" : enabled ? "paused" : "disabled"));
    }

    void shell::add_teacher(const std::string& id)
    {
        // A model chosen in the menu joins the teachers of their row, with a weight of one, once.
        row_ui* teachers = row("teachers");
        if (!teachers || !teachers->text)
            return;
        const std::string current = narrow(teachers->text.Text().c_str());
        const std::vector<std::string> items = wm::typed_list(current);
        for (const std::string& item : items)
            if (item.substr(0, item.rfind(':')) == id)
                return;
        teachers->text.Text(widen(items.empty() ? id : current + "; " + id));
    }

    std::wstring shell::pick(bool folder, const std::wstring& initial)
    {
        // The class of the dialog by the identifier its declaration carries, which no library has to define.
        winrt::com_ptr<IFileOpenDialog> dialog;
        if (FAILED(CoCreateInstance(__uuidof(FileOpenDialog), nullptr, CLSCTX_INPROC_SERVER,
                IID_PPV_ARGS(dialog.put()))))
            return std::wstring();
        FILEOPENDIALOGOPTIONS options = 0;
        dialog->GetOptions(&options);
        dialog->SetOptions(options | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST |
            (folder ? FOS_PICKFOLDERS : FOS_FILEMUSTEXIST));
        // The file of a model taken up: its parameters, or any file of parameters.
        const COMDLG_FILTERSPEC types[] = {{L"parameters.bin", L"parameters.bin"}, {L"*.bin", L"*.bin"}};
        if (!folder)
            dialog->SetFileTypes(2, types);
        // The dialog opens on the folder the row holds, or on the folder of its file with its name.
        std::wstring start = initial, name;
        if (!folder)
        {
            const size_t slash = initial.find_last_of(L"\\/");
            start = slash == std::wstring::npos ? std::wstring() : initial.substr(0, slash);
            name = slash == std::wstring::npos ? initial : initial.substr(slash + 1);
        }
        winrt::com_ptr<IShellItem> where;
        if (!start.empty() && SUCCEEDED(SHCreateItemFromParsingName(start.c_str(), nullptr, IID_PPV_ARGS(where.put()))))
            dialog->SetFolder(where.get());
        if (!name.empty())
            dialog->SetFileName(name.c_str());
        if (FAILED(dialog->Show(handle())))
            return std::wstring();
        winrt::com_ptr<IShellItem> item;
        if (FAILED(dialog->GetResult(item.put())))
            return std::wstring();
        PWSTR path = nullptr;
        if (FAILED(item->GetDisplayName(SIGDN_FILESYSPATH, &path)) || !path)
            return std::wstring();
        const std::wstring out = path;
        CoTaskMemFree(path);
        return out;
    }

    void shell::tell(int page, controls::InfoBarSeverity severity, const std::wstring& what)
    {
        const controls::InfoBar& bar = pages_[static_cast<size_t>(page)].bar;
        bar.Severity(severity);
        bar.Message(what);
        bar.IsOpen(true);
    }

    void shell::set_busy(bool busy)
    {
        busy_ = busy;
        for (const controls::Button& b : action_buttons_)
            b.IsEnabled(!busy);
    }

    void shell::elevate(int page, std::function<bool(HWND, std::string&)> work)
    {
        // The elevated copy runs off the thread of the window, one at a time, and what failed comes back to the bar
        // of the page; an administrator who declined the prompt asked for nothing more.
        const std::shared_ptr<std::atomic<bool>> alive = alive_;
        const winrt::Microsoft::UI::Dispatching::DispatcherQueue queue = window_.DispatcherQueue();
        const HWND owner = handle();
        const wm::language l = language_;
        set_busy(true);
        try
        {
            std::thread([this, alive, queue, owner, page, work, l]() {
                // The prompt of the elevation is work of the shell, which asks for COM in a single-threaded apartment.
                const HRESULT com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
                std::string error;
                const bool done = work(owner, error);
                if (SUCCEEDED(com))
                    CoUninitialize();
                const std::wstring failure = done || error == "cancelled" ? std::wstring() :
                    widen(wm::say("elevation_failed", l, {{"{e}", error}}));
                queue.TryEnqueue([this, alive, page, failure]() {
                    if (!*alive)
                        return;
                    set_busy(false);
                    if (!failure.empty())
                        tell(page, controls::InfoBarSeverity::Error, failure);
                });
            }).detach();
        }
        catch (const std::system_error&)
        {
            set_busy(false);
            tell(page, controls::InfoBarSeverity::Error, widen(wm::say("elevation_failed", l,
                {{"{e}", "no thread could be started for the elevated copy"}})));
        }
    }

    void shell::on_state_action(const wchar_t* what)
    {
        if (busy_)
            return;
        const int page = current_;
        pages_[static_cast<size_t>(page)].bar.IsOpen(false);
        const std::wstring action = what;
        elevate(page, [action](HWND owner, std::string& error) { return run_elevated_action(action, owner, error); });
    }

    winrt::fire_and_forget shell::on_action(std::string label)
    {
        if (busy_)
            co_return;
        const std::shared_ptr<std::atomic<bool>> alive = alive_;
        const int page = current_;
        // A reason told by an earlier action gives way to what this one tells.
        pages_[static_cast<size_t>(page)].bar.IsOpen(false);
        // A service that does not answer takes no request (requests_of()): no dialog opens for it.
        if (!status_.is_object())
        {
            tell(page, controls::InfoBarSeverity::Warning, t("no_service"));
            co_return;
        }
        wm::form f;
        // What the model cannot ask: the folder of an export, and the confirmation of a computer that becomes the
        // master of its infrastructure, whose identity it draws once and whose private half never leaves it.
        if (label == "export")
        {
            f.folder = narrow(pick(true, std::wstring()));
            if (f.folder.empty())
                co_return;
        }
        if (label == "lead")
        {
            controls::ContentDialog dialog;
            dialog.XamlRoot(window_.Content().XamlRoot());
            dialog.Title(winrt::box_value(winrt::hstring(t("lead"))));
            dialog.Content(text_block(t("lead_warning"), L"BodyTextBlockStyle"));
            dialog.PrimaryButtonText(t("lead"));
            dialog.CloseButtonText(t("cancel"));
            dialog.DefaultButton(controls::ContentDialogButton::Close);
            const controls::ContentDialogResult result = co_await dialog.ShowAsync();
            if (!*alive || busy_ || result != controls::ContentDialogResult::Primary)
                co_return;
        }
        for (const row_ui& r : rows_)
            f.fields[r.spec->label] = value_of(r);
        f.schema = selected_schema();
        if (row_ui* pool = row("pool_student"); pool && pool->list)
        {
            const int at = pool->list.SelectedIndex();
            if (at >= 0 && static_cast<size_t>(at) < pool_.size())
                f.chosen = pool_[static_cast<size_t>(at)];
        }
        if (row_ui* teacher = row("teacher_assigned"); teacher && teacher->list)
        {
            const int at = teacher->list.SelectedIndex();
            f.teacher_rank = at < 0 ? -2 : at - 1;
        }
        if (row_ui* level = row("protection"); level && level->list)
        {
            const int at = level->list.SelectedIndex();
            if (at >= 0 && at < protection_level_count && at != protection_read_)
                f.protection_level = at;
        }
        f.policy_read = policy_read_;
        f.folders_known = folders_known_;
        const wm::action_requests a = wm::requests_of(label, f, status_);
        if (!a.refusal.empty())
        {
            tell(page, wm::asks_a_choice(a.refusal) ? controls::InfoBarSeverity::Informational :
                controls::InfoBarSeverity::Warning, t(a.refusal));
            co_return;
        }
        if (!a.note.empty())
            tell(page, controls::InfoBarSeverity::Informational, t(a.note));
        if (a.requests.size() == 0)
            co_return;
        const json requests = a.requests;
        elevate(page, [requests](HWND owner, std::string& error) { return send_elevated(requests, owner, error); });
    }
}
