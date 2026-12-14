// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_WINDOWS_MODEL_LAYOUT_H_
#define ALBIREO_TRAINING_WINDOWS_MODEL_LAYOUT_H_

#include <string>
#include <utility>
#include <vector>

/*
    How the window of the component is laid out: the sections of its rail, each with the pages of its tabs, each
    page with its cards, and the rows and actions of the cards. A row belongs to one card of one page and names its
    value in the forms of the requests (windows/model/requests.h); an action belongs to the card whose button carries
    it, or to the bar at the foot of its page when it names no card. The page script of the window renders what this
    layout and the state of the service give (windows/model/view.h); nothing here reads a control or the service.
*/

namespace albireo
{
namespace training
{
namespace window_model
{
    // The sections of the rail, in its order.
    enum class section { overview, training, data, monitoring, settings };
    const int section_count = 5;

    // The pages, each a tab of its section, in the order of the tabs.
    enum class page
    {
        overview,
        session, pool, distillation, computer,
        documents, privacy, sharing,
        monitor, sensors, journal,
        activity, connection, workspace, about
    };
    const int page_count = 15;

    // What a card shows: rows and their actions, facts the state gives, the head of the overview, the readings of the
    // computer, the drawing of the session, the curve of the loss, the progress of a generation, the events, the
    // computers of the pool, or the computers that wait for their master.
    enum class card_kind { form, facts, hero, gauges, graph, loss, generation, events, pool, waiting };

    /*
        What a row offers to fill: a text, a number, a list of fixed values or of values the service gives, folders or
        a file, a switch; values of a fixed list to tick (options), or shown whole as chips that a click selects
        (chips), texts to add one by one (tags), and the teachers of a generation with their weights (teachers). Its
        value is a text, the items of a list separated by semicolons, which requests_of() reads.
    */
    enum class row_kind { text, number, choice, folder, file, toggle, options, chips, tags, teachers };

    // How a button looks: the main action of its card, an ordinary one, or one that removes or stops.
    enum class action_style { primary, standard, danger };

    /*
        Who may run an action: an administrator, who confirms it in a dialog of the elevated program of the component,
        which the prompt of Windows starts once for a period of administration and which then sends it at once (D20,
        D21, 0.10.0); an administrator of the computer from its window without elevation, for a change that keeps the
        documents and the trust of this computer on it, the service asking for that consent when the change gives more
        or comes from another account (local, 0.10.0); any user of the computer, the folders of an account among
        them; or the window alone, which asks nothing of the service (a copy, a link).
    */
    enum class action_reach { administrator, local, anyone, window };

    struct card_spec
    {
        page where;
        card_kind kind;
        const char* key;                // the key of its heading, and the name of its facts in the state
        bool wide = false;              // across the width of the page, or half of it beside another card
        const char* icon = "";          // the name of its icon in the page script
    };

    struct row_spec
    {
        page where;
        const char* label;              // its name: the key of its text, and of its value in a form
        const char* initial;            // its value before the service fills it
        row_kind kind = row_kind::text;
        const char* card = "";          // the key of the card it sits in
        const char* unit = "";          // the key of what a number counts, written after it; empty for none
        const char* values = "";        // the values of a list, separated by semicolons; empty for a list the service
                                        // fills
        bool single = false;            // a folder row that names one folder, not a list of them
    };

    struct action_spec
    {
        page where;
        const char* label;              // the action as requests_of() names it, and the key of the text of its button
        const char* card = "";          // the card whose button it is; empty for the bar at the foot of the page
        action_style style = action_style::standard;
        action_reach reach = action_reach::administrator;
        const char* confirm = "";       // the key of the question the window asks before the action, empty for none
        // An action without a button, which the page runs once the rows it reads change (0.9.0): the settings save
        // themselves.
        bool automatic = false;
    };

    /*
        What guides the filling of a row in the page, before the service checks it: the bounds and the step of a
        number (zero_or_min: 0, or that much at least), the length in bytes of a text, the form of a text as a
        regular expression of JavaScript with the key of the text that names it, matched on an empty text as well when
        required is true, a text written in lower case, the
        most items of a list and the least ticked of a list of options. The page weighs a text with its spaces and
        tabs at both ends left out, as the window reads it. A row of the rules of the activity takes its bounds from
        the service (window_model::state_json() holds them).
    */
    struct row_guide
    {
        const char* label;
        double low = 0, high = 0, step = 0;     // a number when step > 0
        double zero_or_min = 0;
        int max_bytes = 0;
        const char* pattern = "";
        const char* form = "";                  // the key of the text that says the form of the pattern
        bool lower = false;
        int max_items = 0;
        int least = 0;
        bool required = false;
    };

    // The guide of the row named, null for a row that has none here.
    const row_guide* guide_of(const std::string& label);

    /*
        The rows whose values the requests of an action read (window_model::requests_of()), which the page checks
        against their guides before it sends the action, wherever they show: none for an action that reads no row.
    */
    std::vector<std::string> rows_read(const std::string& action);

    // The section of a page, and the cards, rows and actions of every page, in their order.
    section section_of(page p);
    const std::vector<card_spec>& cards();
    const std::vector<row_spec>& rows();
    const std::vector<action_spec>& actions();
    /*
        The pairs of actions that share their place in a card (0.10.0), the one the state allows showing alone: the
        first and the second of each, the first shown when neither applies. Their two states exclude each other.
    */
    const std::vector<std::pair<std::string, std::string>>& action_pairs();

    // Whether a page belongs to the computer that leads its infrastructure alone: the pages of the master, which act
    // on the schema the bar above their cards chooses (the row "schema").
    bool master_page(page p);

    // The names the page script and the texts give them: "overview", "training", ... for the sections, whose texts
    // are "section_<name>" and "section_note_<name>", and "overview", "session", ... for the pages, whose tabs are
    // "page_<name>".
    const char* section_name(section s);
    const char* page_name(page p);

    // The icon of a section in the page script.
    const char* section_icon(section s);
}
}
}

#endif // ALBIREO_TRAINING_WINDOWS_MODEL_LAYOUT_H_
