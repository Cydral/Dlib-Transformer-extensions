// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    The guides of the page of the window against the validators of the service (windows/model/layout.cpp): each bound
    a guide gives passes the validator that the service runs on the value the window sends, and the value beyond it
    does not; the patterns of the texts, run by std::wregex in the grammar of ECMAScript as the page runs them, take
    what the service takes; the rows each action reads, as the layout names them, hold every field its requests read.

        test_window_bounds
*/
#include <cstdio>
#include <functional>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <vector>

#include "../core/distillation.h"
#include "../core/grant.h"
#include "../core/policy.h"
#include "../core/protection.h"
#include "../core/schema.h"
#include "../core/training_host.h"
#include "../windows/model/layout.h"
#include "../windows/model/requests.h"
#include "../windows/model/texts.h"
#include "../windows/model/view.h"

using namespace albireo;
using namespace albireo::training;
namespace wm = albireo::training::window_model;

namespace
{
    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok)
            ++failures;
    }

    // Whether f runs without an exception.
    bool accepts(const std::function<void()>& f)
    {
        try
        {
            f();
            return true;
        }
        catch (const std::exception&)
        {
            return false;
        }
    }

    // A text of UTF-8 as code points, as the page reads it; a byte that starts no character stands for itself.
    std::wstring wide(const std::string& s)
    {
        std::wstring out;
        for (size_t i = 0; i < s.size();)
        {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            const size_t len = c < 0x80 ? 1 : (c & 0xe0) == 0xc0 ? 2 : (c & 0xf0) == 0xe0 ? 3 : (c & 0xf8) == 0xf0 ? 4 :
                1;
            unsigned long cp = len == 1 ? c : len == 2 ? (c & 0x1fu) : len == 3 ? (c & 0x0fu) : (c & 0x07u);
            for (size_t k = 1; k < len && i + k < s.size(); ++k)
                cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3fu);
            // A wchar_t of 16 bits, as Windows has it, takes a character beyond the first plane as two surrogates.
            if (sizeof(wchar_t) == 2 && cp > 0xffff)
            {
                out.push_back(static_cast<wchar_t>(0xd800 + ((cp - 0x10000) >> 10)));
                out.push_back(static_cast<wchar_t>(0xdc00 + ((cp - 0x10000) & 0x3ff)));
            }
            else
                out.push_back(static_cast<wchar_t>(cp));
            i += len;
        }
        return out;
    }

    const json& c(const json& j)
    {
        return j;
    }

    // Whether the pattern of the guide of a row takes a text whole, as the page tests it: a text the guide writes in
    // lower case is lowered first, its spaces left out, as the field does while it is typed.
    bool matches(const json& layout, const std::string& row, const std::string& text)
    {
        const json& g = layout["rows"][row]["guide"];
        const std::regex_constants::syntax_option_type flags = std::regex_constants::ECMAScript;
        std::string typed;
        for (const char ch : text)
            if (!g["lower"].as_bool(false))
                typed += ch;
            else if (ch != ' ' && ch != '\t')
                typed += ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch - 'A' + 'a') : ch;
        return std::regex_match(wide(typed), std::wregex(wide(g["pattern"].as_string()), flags));
    }

    // What the window sends of the value v of a row of the session, as the service reads it.
    json session_request(const std::string& row, long long v)
    {
        json m = json::object();
        if (row == "round_minutes")
            m["round_seconds"] = v * 60;
        else if (row == "min_contribution")
            m["min_contribution"] = static_cast<double>(v) / 100.0;
        else if (row == "sync_fragments")
            m["fragments"] = v;
        else if (row == "adapter_rank")
        {
            m["base_model"] = "model-a";
            json a = json::object();
            a["rank"] = v;
            m["adapters"] = a;
        }
        else if (row == "dialogues" || row == "teachers")
        {
            m["objective"] = "distillation";
            json teacher = json::object(), teachers = json::array(), generation = json::object();
            teacher["model"] = "model-a";
            teacher["weight"] = row == "teachers" ? static_cast<double>(v) : 1.0;
            teachers.push_back(teacher);
            m["teachers"] = teachers;
            m["teacher_rule"] = "draw";
            generation["dialogues"] = row == "dialogues" ? v : 500;
            m["generation"] = generation;
        }
        else
            m[row] = v;
        return m;
    }

    // The bounds of the rows of the session, of the policy and of the teachers against the validators of the service.
    void bounds_of_numbers(const json& layout)
    {
        for (const char* row : {"rounds", "round_minutes", "min_students", "min_contribution", "sync_fragments",
                "adapter_rank", "dialogues", "teachers"})
        {
            const json& g = layout["rows"][row]["guide"];
            const long long low = g["min"].as_int(-1), high = g["max"].as_int(-1);
            const auto taken = [&](long long v) {
                return accepts([&] { master_request::from_json(session_request(row, v)); });
            };
            // The weights of the teachers go below 1 in the service: the guide keeps whole numbers.
            const bool below = std::string(row) == "teachers" ? true : !taken(low - 1);
            check(low >= 0 && high > low && taken(low) && taken(high) && below && !taken(high + 1),
                std::string("the bounds of ") + row + " are those the service takes");
        }
        const auto policy = [](const char* row, long long v) {
            json p = json::object();
            p[row] = v;
            return accepts([&] { local_policy::from_json(p); });
        };
        const json& file = layout["rows"]["max_file_mb"]["guide"];
        check(policy("max_file_mb", file["min"].as_int()) && policy("max_file_mb", file["max"].as_int()) &&
            !policy("max_file_mb", file["min"].as_int() - 1) && !policy("max_file_mb", file["max"].as_int() + 1),
            "the bounds of max_file_mb are those the service takes");
        const json& daily = layout["rows"]["daily_transfer_mb"]["guide"];
        const long long least = daily["zero_or_min"].as_int(-1), most = daily["max"].as_int(-1);
        check(policy("daily_transfer_mb", 0) && policy("daily_transfer_mb", least) &&
            !policy("daily_transfer_mb", least - 1) && policy("daily_transfer_mb", most) &&
            !policy("daily_transfer_mb", most + 1), "the quota of the day is 0, or the least to the most the service "
            "takes");
        // The folders of an account (D20): as many as the guide of their rows says, never one more.
        for (const char* row : {"included_folders", "excluded_folders"})
        {
            const long long most_items = layout["rows"][row]["guide"]["max_items"].as_int(-1);
            const auto folders = [&](long long n) {
                json f = json::object();
                f[row] = json::array();
                for (long long k = 0; k < n; ++k)
#if defined(_WIN32)
                    f[row].push_back("C:\\Folder " + std::to_string(k));
#else
                    f[row].push_back("/folder-" + std::to_string(k));
#endif
                return accepts([&] { document_folders::from_json(f); });
            };
            check(most_items > 0 && folders(most_items) && !folders(most_items + 1),
                std::string("the most items of ") + row + " are those the service takes");
        }
    }

    // The rules of the activity: each row at its bounds, through the reading of the window, then beyond them.
    void bounds_of_rules(const json& layout)
    {
        const json defaults = resource_settings().to_json();
        for (const auto& kv : layout["rows"].items())
        {
            const json& g = kv.second["guide"];
            if (kv.second["page"].as_string() != "activity" || !g.contains("min"))
                continue;
            const std::string row = kv.first;
            const long long low = g["min"].as_int(), high = g["max"].as_int();
            // The margins of the card go together: the one of resumption stays above the one of pause.
            std::map<std::string, std::string> others;
            if (row == "gpu_pause_margin")
                others["gpu_resume_margin"] = "60";
            if (row == "gpu_resume_margin")
                others["gpu_pause_margin"] = "1";
            const auto read = [&](long long v, std::string& refused) {
                std::map<std::string, std::string> fields = others;
                fields[row] = std::to_string(v);
                return wm::resources_of(fields, defaults, refused);
            };
            std::string refused_low, refused_high;
            const json at_low = read(low, refused_low), at_high = read(high, refused_high);
            const auto taken = [](const json& settings) {
                return settings.is_object() && accepts([&] { resource_settings::from_json(settings); });
            };
            // What a unit of the row is in the setting, read from the value the window wrote at its upper bound.
            const double unit = at_high.is_object() && high != 0 ?
                at_high[row].as_double() / static_cast<double>(high) : 0;
            json beyond_low = at_low.is_object() ? at_low : defaults, beyond_high = at_high.is_object() ? at_high :
                defaults;
            beyond_low[row] = static_cast<double>(low - 1) * unit;
            beyond_high[row] = static_cast<double>(high + 1) * unit;
            check(refused_low.empty() && refused_high.empty() && taken(at_low) && taken(at_high) && unit > 0 &&
                !taken(beyond_low) && !taken(beyond_high), "the bounds of the rule " + row + " are those the service "
                "takes");
        }
    }

    // The patterns of the texts against what the service reads.
    void patterns(const json& layout)
    {
        const auto relay = [](const std::string& url) {
            json r = json::object();
            r["url"] = url;
            return accepts([&] { relay_settings::from_json(r); });
        };
        bool same = true;
        std::string differs;
        for (const char* url : {"https://cydral-technology.eu/api/training/v1/", "HTTPS://Cydral-Technology.EU/api/",
                "https://host:8443/x?y=1#z", "https://host", "http://127.0.0.1:8099/api/training/v1/",
                "http://LOCALHOST/x", "http://[::1]:80/", "https://[2001:db8::1]/a", "", "http://example.com/",
                "https://", "https://user@host/", "https://ho st/", "https://h\xc3\xb4te.fr/", "ftp://host/",
                "https://host/a b", "https://host/\xc3\xa9", "https:/host/", "https://[::1/", "http://127.0.0.2/",
                "https://:443/", "https://host/?q=@", "https://\xc5\xbfomething.eu/", "https://\xe2\x84\xaa.eu/",
                "HTTP://LocalHost:8099/"})
            if (matches(layout, "relay_url", url) != relay(url))
            {
                same = false;
                differs += std::string(" \"") + url + "\"";
            }
        check(same, "the address of the relay: the page takes what the service takes" + differs);
        const auto grant = [](const std::string& g) {
            json r = json::object();
            r["url"] = "https://cydral-technology.eu/api/training/v1/";
            r["grant"] = g;
            return accepts([&] { relay_settings::from_json(r); });
        };
        same = true;
        differs.clear();
        const std::string signature(171, 'A'), longer(172, 'A');
        for (const std::string& g : {std::string("abcd.efgh"), std::string("abc.de"), std::string("ab.cd"),
                std::string("a.bc"), std::string("ab.c"), std::string("abcde.fghi"), std::string("ab_-.Z9"),
                std::string("abcd"), std::string("ab.cd.ef"), std::string("ab+c.defg"), std::string("abcd."),
                std::string(".abcd"), std::string("abcd.ef gh"), std::string("abcd.") + signature,
                std::string("abcd.") + longer, std::string("ABCD.\xc3\xa9\x66"), std::string()})
            // An empty field keeps the grant in place: the page tests a text that holds something.
            if (!g.empty() && matches(layout, "grant", g) != grant(g))
            {
                same = false;
                differs += " \"" + g + "\"";
            }
        check(same, "the grant: the page takes what the service takes" + differs);
        const auto follow = [&](const std::string& fingerprint) {
            wm::form f;
            f.fields["master_fingerprint"] = fingerprint;
            json status = json::object();
            status["compute"] = false;
            return wm::requests_of("follow", f, status).refusal.empty();
        };
        same = true;
        for (const std::string& f : {std::string(64, 'a'), std::string(64, '0') , std::string(63, 'a'),
                std::string(65, 'a'), std::string(64, 'g'), std::string(32, 'a') + std::string(32, 'F')})
            same = same && matches(layout, "master_fingerprint", f) == follow(f);
        check(same, "the fingerprint of a master: the page takes what the window sends");
        // A plain text: what the page takes, the service takes; what the service takes, tabs aside, the page takes.
        same = true;
        for (const std::string& t : {std::string("Atelier-GPU"), std::string("caf\xc3\xa9 \xe2\x82\xac"),
                std::string("a\tb"), std::string("a\nb"), std::string("a\x7f"), std::string("a\xc2\x85" "b"),
                std::string("a\xc2\xa0" "b"), std::string("\xf0\x9f\x98\x80")})
        {
            const bool page = matches(layout, "computer_name", t), service = clean_text(t, false);
            same = same && (!page || service) && (page || !service || t.find('\t') != std::string::npos);
        }
        check(same, "a plain text: the page takes no character of control that the service refuses, C1 included");
    }

    // A form whose rows hold values that take every branch of the requests of the actions.
    wm::form full_form(bool documents)
    {
        wm::form f;
        for (const wm::row_spec& r : wm::rows())
            f.fields[r.label] = r.initial;
        f.fields["objective"] = documents ? "adapters" : "distillation";
        f.fields["base_model"] = "model-a";
        f.fields["students_write"] = "yes";
        f.fields["students_documents"] = documents ? "yes" : "no";
        f.fields["teachers"] = "model-a:2";
        f.fields["teacher_rule"] = "draw";
        f.fields["tasks"] = "summary";
        f.fields["languages"] = "en;fr";
        f.fields["start_from"] = "model.dat";
        f.fields["data_folder"] = "C:\\Data";
        f.fields["computer_name"] = "Atelier";
        f.fields["master_fingerprint"] = std::string(64, 'a');
        f.fields["relay_url"] = "https://cydral-technology.eu/api/training/v1/";
        f.schema = wm::new_schema;
        f.fields["schema_name"] = "main";
        return f;
    }

    // The rows each action reads, as the layout names them, hold every field its requests read.
    void rows_read(const json& layout)
    {
        json status = json::object();
        status["compute"] = false;
        status["roles"] = json::object();
        status["resources"] = resource_settings().to_json();
        status["relay"] = json::object();
        status["relay"]["url"] = "https://cydral-technology.eu/api/training/v1/";
        std::set<std::string> rows;
        for (const wm::row_spec& r : wm::rows())
            rows.insert(r.label);
        for (const wm::action_spec& a : wm::actions())
        {
            std::set<std::string> read;
            for (const bool documents : {false, true})
            {
                wm::form f = full_form(documents);
                // A new version applies to a schema of the pool.
                if (std::string(a.label) == "new_version")
                    f.schema = "s1";
                wm::requests_of(a.label, f, status);
                read.insert(f.asked.begin(), f.asked.end());
                check(std::string(a.label) != "new_version" || f.asked.count("rounds"),
                    "a new version reads the rows of its rules");
            }
            std::set<std::string> named;
            for (const json& r : layout["actions"][a.label]["reads"].elements())
                named.insert(r.as_string());
            std::string missing;
            for (const std::string& r : read)
                if (!named.count(r))
                    missing += " " + r;
            for (const std::string& r : named)
                if (!rows.count(r))
                    missing += " (no row " + r + ")";
            check(missing.empty(), std::string("the rows the layout names for ") + a.label + " hold what it reads" +
                missing);
        }
    }

    // Numbers the page refuses are refused by the window as well, with their row; "+5" is a whole number.
    void whole_numbers()
    {
        json status = json::object();
        status["compute"] = false;
        status["roles"] = json::object();
        const auto create = [&](const std::string& rounds) {
            wm::form f = full_form(false);
            f.fields["rounds"] = rounds;
            return wm::requests_of("create", f, status);
        };
        const wm::action_requests dotted = create("100.0"), exponent = create("1e3"), signed_plus = create("+5");
        check(dotted.refusal == "whole_number" && dotted.row == "rounds" && exponent.refusal == "whole_number" &&
            exponent.row == "rounds" && signed_plus.refusal.empty() &&
            c(signed_plus.requests)[size_t(0)]["master"]["rounds"].as_int(0) == 5,
            "a number that is no whole number is refused with its row, never read as the default");
    }

    /*
        The families of documents of the page (D20): those the core reads, in its order, the default ones selected
        first; the window sends each of them and refuses any other with its row.
    */
    void families(const json& layout)
    {
        const json& row = layout["rows"]["families"];
        std::string values;
        for (const json& v : row["choices"]["values"].elements())
            values += (values.empty() ? "" : ";") + v.as_string();
        std::string core, defaults;
        for (const std::string& family : document_families())
            core += (core.empty() ? "" : ";") + family;
        for (const std::string& family : default_document_families())
            defaults += (defaults.empty() ? "" : ";") + family;
        wm::form f;
        f.fields = {{"pseudonymize", "no"}, {"import_pseudonymize", "no"}, {"local_documents", "yes"},
            {"teacher_generation", "yes"}, {"teacher_documents", "yes"}, {"daily_transfer_mb", "0"},
            {"max_file_mb", "64"}, {"families", core}};
        const wm::action_requests all = wm::requests_of("save_policy", f, json::object());
        f.fields["families"] = core + ";archives";
        const wm::action_requests other = wm::requests_of("save_policy", f, json::object());
        check(values == core && row["initial"].as_string() == defaults && all.refusal.empty() &&
            c(all.requests)[size_t(0)]["fields"]["families"].size() == document_families().size() &&
            other.refusal == "bad_family" && other.row == "families",
            "the chips of the families are those the core reads, the default ones selected first, each sent and any "
            "other refused with its row");
    }
}

int main()
{
    const json layout = wm::layout_json(wm::language::english);
    bounds_of_numbers(layout);
    bounds_of_rules(layout);
    patterns(layout);
    rows_read(layout);
    whole_numbers();
    families(layout);
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
