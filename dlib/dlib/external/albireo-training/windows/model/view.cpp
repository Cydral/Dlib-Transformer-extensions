// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "view.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>
#include "../../common/version.h"
#include "../../core/policy.h"
#include "icon_view.h"
#include "lists.h"
#include "requests.h"
#include "sentences.h"

namespace albireo
{
namespace training
{
namespace window_model
{
    namespace
    {
        const char* kind_name(card_kind k)
        {
            static const char* const names[] = {"form", "facts", "hero", "gauges", "graph", "loss", "generation",
                "events", "pool", "waiting"};
            return names[static_cast<int>(k)];
        }

        const char* row_kind_name(row_kind k)
        {
            static const char* const names[] = {"text", "number", "choice", "folder", "file", "toggle", "options",
                "chips", "tags", "teachers"};
            return names[static_cast<int>(k)];
        }

        const char* style_name(action_style s)
        {
            static const char* const names[] = {"primary", "standard", "danger"};
            return names[static_cast<int>(s)];
        }

        const char* reach_name(action_reach r)
        {
            static const char* const names[] = {"administrator", "local", "anyone", "window"};
            return names[static_cast<int>(r)];
        }

        std::string count(long long v)
        {
            return std::to_string(v);
        }

        std::string or_dash(const std::string& v)
        {
            return v.empty() ? std::string("-") : v;
        }

        // A size in gibibytes with one decimal, "-" for a size the service does not give.
        std::string gib(double bytes, language l)
        {
            return bytes < 0 ? std::string("-") : decimal(bytes / 1073741824.0, 1, l) + " " + text("unit_gib", l);
        }

        // A size in mebibytes, without decimals.
        std::string mib(double bytes, language l)
        {
            return decimal(std::max(0.0, bytes) / 1048576.0, 0, l) + " " + text("unit_mb", l);
        }

        // The day of a time in seconds since 1970, in UTC, as 2026-12-31, its hyphens kept on one line.
        std::string iso_day(long long seconds)
        {
            if (seconds <= 0)
                return "-";
            long long z = seconds / 86400 + 719468;
            const long long era = (z >= 0 ? z : z - 146096) / 146097;
            const long long doe = z - era * 146097;
            const long long yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
            const long long doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
            const long long mp = (5 * doy + 2) / 153;
            const long long d = doy - (153 * mp + 2) / 5 + 1;
            const long long m = mp < 10 ? mp + 3 : mp - 9;
            const long long y = yoe + era * 400 + (m <= 2 ? 1 : 0);
            char out[80];
            std::snprintf(out, sizeof(out), "%04lld\xE2\x80\x91%02lld\xE2\x80\x91%02lld", y, m, d);
            return out;
        }

        std::string percent(double share, language l)
        {
            return decimal(100 * share, 0, l) + " %";
        }

        // A number as a row writes it: no decimals when it holds none, two at most otherwise, in the language.
        std::string plain(double v, language l)
        {
            if (std::fabs(v - std::round(v)) < 1e-9)
                return count(static_cast<long long>(std::llround(v)));
            std::string w = decimal(v, 2, l);
            while (!w.empty() && w.back() == '0')
                w.pop_back();
            if (!w.empty() && (w.back() == '.' || w.back() == ','))
                w.pop_back();
            return w;
        }

        // One line of a card: its name, its value, the tone of its value and, from 0 to 1, a bar under it.
        json fact(const std::string& label, const std::string& value, const char* tone = "", double bar = -1)
        {
            json f = json::object();
            f["label"] = label;
            f["value"] = value;
            if (*tone)
                f["tone"] = tone;
            if (bar >= 0)
                f["bar"] = std::min(1.0, bar);
            return f;
        }

        // What a card of facts holds: its lines, the state in a word beside its heading, a sentence under its
        // lines with its tone, and a technical detail in the words of the service.
        struct facts_card
        {
            json facts = json::array();
            std::string badge, badge_tone, note, note_tone, detail;

            void add(const std::string& label, const std::string& value, const char* tone = "", double bar = -1)
            {
                facts.push_back(fact(label, value, tone, bar));
            }

            json to_json() const
            {
                json c = json::object();
                c["facts"] = facts;
                if (!badge.empty())
                {
                    c["badge"] = badge;
                    c["badge_tone"] = badge_tone.empty() ? std::string("neutral") : badge_tone;
                }
                if (!note.empty())
                {
                    c["note"] = note;
                    c["note_tone"] = note_tone.empty() ? std::string("plain") : note_tone;
                }
                if (!detail.empty())
                    c["detail"] = detail;
                return c;
            }
        };

        // The text of prefix and name where the table holds one, the name as the service gives it otherwise.
        std::string named(const char* prefix, const std::string& name, language l)
        {
            const std::string key = prefix + name;
            return translated(key, language::english) ? text(key, l) : name;
        }

        bool service_answers(const json& s)
        {
            return s.is_object() && s.contains("compute");
        }

        const json& roles_of(const json& s)
        {
            return s["roles"];
        }

        bool leads(const json& s)
        {
            return roles_of(s)["role"]["master"].as_bool(false);
        }

        // The objective of a session in words.
        std::string objective_words(const std::string& objective, language l)
        {
            static const std::set<std::string> known = {"foundation", "distillation", "fine_tuning", "adapters"};
            return known.count(objective) ? text("choice_objective_" + objective, l) : or_dash(objective);
        }

        // Where the session of a schema stands, in a word with its tone.
        void session_badge(const json& m, language l, std::string& badge, std::string& tone)
        {
            if (m.contains("create_error"))
                badge = text("badge_refused", l), tone = "critical";
            else if (!m["created"].as_bool(false))
                badge = text("badge_preparing", l), tone = "info";
            else if (m["ended"].as_bool(false) || m["closed"].as_bool(false))
                badge = text("badge_ended", l), tone = "neutral";
            else if (m["paused"].as_bool(false))
                badge = text("badge_paused", l), tone = "caution";
            else
                badge = text("badge_running", l), tone = "good";
        }

        // Whether the subscription reads documents of this computer, neither the data of its master nor none.
        bool reads_documents(const json& student)
        {
            return !student["master_data"].as_bool(false) &&
                !(student["local_documents"].is_bool() && !student["local_documents"].as_bool(true));
        }

        /*
            The documents of the corpus of a student, or that its inventory has not counted them yet: those the passes
            of the collection kept so far, a pass under way or cut short included (0.11.0), and none for a session
            that reads no document of this computer.
        */
        std::string documents_words(const json& s, const json& student, language l)
        {
            if (student["local_documents"].is_bool() && !student["local_documents"].as_bool(true))
                return text("documents_none_read", l);
            long long n = student["corpus_documents"].as_int(-1);
            if (reads_documents(student) && s["collection"]["used"].as_int(-1) >= 0)
                n = s["collection"]["used"].as_int(-1);
            return n < 0 ? text("documents_not_counted", l) : count(n);
        }

        // Whether the collection of the documents runs a pass now (0.11.0).
        bool collecting(const json& s)
        {
            return s["collection"]["state"].as_string() == "running";
        }

        // What a card that reads the roles says while the status holds none (defined with those cards, below).
        std::string without_roles(const json& s, language l);

        /*
            Where the collection of the documents stands (0.11.0), in words with their tone: a pass under way and how
            far it went, a pause and its reasons, a failure and its words, a stop of its administrator, a pass that
            waits for a user at the console, roles that do not run, or its next pass; a session that reads no
            document of this computer leaves it without object.
        */
        void collection_words(const json& s, const json& student, language l, std::string& words, const char*& tone)
        {
            const json& c = s["collection"];
            const std::string state = c["state"].as_string();
            tone = "";
            if (!c.is_object())
            {
                words = or_dash(std::string());
                return;
            }
            if (state == "stopped")
            {
                words = text("collection_state_stopped", l);
                tone = "caution";
            }
            else if (student.is_object() && !reads_documents(student))
                words = text("collection_state_none_needed", l);
            else if (state == "running")
            {
                const long long listed = c["listed"].as_int(0);
                words = listed <= 0 ? text("collection_state_listing", l) : say("collection_state_running", l,
                    {{"{e}", count(c["examined"].as_int(0))}, {"{n}", count(listed)}});
                tone = "info";
            }
            else if (state == "paused")
            {
                /*
                    The component switched on that holds as one turned off says why, as the Overview does: an update
                    cut short, a workspace that did not open, or a worker the service cannot confine.
                */
                std::string off = text("pause_disabled", l);
                if (s["switched_on"].as_bool(false))
                {
                    if (!s["update_interrupted"].as_string().empty())
                        off = text("hero_update_cut", l);
                    else if (!s["workspace_problem"].as_string().empty())
                        off = text("hero_workspace_closed", l);
                    else if (!s["confined"].as_bool(true))
                        off = text("hero_unconfined", l);
                }
                std::string reasons;
                for (const json& r : c["holds"].elements())
                    reasons += (reasons.empty() ? "" : ", ") + (r.as_string() == "disabled" ? off :
                        named("pause_", r.as_string(), l));
                words = say("collection_state_paused", l, {{"{r}", or_dash(reasons)}});
                tone = "caution";
            }
            // A pass due, after a failure or not, waits for a user at the console, and is tried only then (0.11.0).
            else if (c["no_user"].as_bool(false))
                words = text("collection_state_no_user", l);
            else if (state == "failed")
            {
                words = say("collection_state_failed", l, {{"{e}", or_dash(c["error"].as_string())}});
                tone = "critical";
            }
            // Roles that do not run take no pass, as the overview says why (0.11.0): no subscription is awaited.
            else if (state == "idle" && !roles_of(s).is_object())
            {
                words = without_roles(s, l);
                if (words == text("roles_stopped_note", l))
                    tone = "caution";
            }
            else if (state == "idle")
                words = text("collection_state_idle", l);
            else if (c.contains("next_in") && c["next_in"].as_int(0) > 0)
                words = say("collection_state_waiting", l, {{"{m}",
                    count((c["next_in"].as_int(0) + 59) / 60)}});
            else
                words = text("collection_state_due", l);
        }

        /*
            The documents the last whole pass of the collection set aside, by their reasons (0.11.0): the files that
            are no documents (another type, hidden, of the system, a link, not downloaded) count for nothing, and the
            three reasons that set aside the most are named.
        */
        std::string aside_words(const json& s, language l, long long& total)
        {
            static const std::set<std::string> no_document = {"type", "hidden", "system", "link", "on_demand",
                "not_regular"};
            std::vector<std::pair<long long, std::string>> by_count;
            total = 0;
            for (const auto& kv : s["collection"]["reasons"].items())
            {
                if (no_document.count(kv.first) > 0 || kv.second.as_int(0) <= 0)
                    continue;
                total += kv.second.as_int(0);
                by_count.emplace_back(kv.second.as_int(0), kv.first);
            }
            std::sort(by_count.begin(), by_count.end(), [](const std::pair<long long, std::string>& a,
                    const std::pair<long long, std::string>& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            std::string named_reasons;
            for (size_t k = 0; k < by_count.size() && k < 3; ++k)
                named_reasons += (named_reasons.empty() ? "" : ", ") + named("aside_", by_count[k].second, l) + " " +
                    count(by_count[k].first);
            return total == 0 ? count(0) : count(total) + " (" + named_reasons + ")";
        }

        // The last loss a round of the master validated, a negative value for none.
        double last_validated(const json& m)
        {
            const json& last = m["last_rounds"];
            for (size_t k = last.size(); k > 0; --k)
                if (last[k - 1].contains("validated"))
                    return last[k - 1]["validated"].as_double(-1);
            return -1;
        }

        /*
            Whether something computes on this computer while its rules let it (0.10.0): a subscription, a
            generation of dialogues, the teacher of its subscription, an inventory, or a session of its master that
            has members and runs, neither paused nor replaced by a version nor destroyed.
        */
        bool works(const json& s)
        {
            const json& roles = roles_of(s);
            if (roles["student"].is_object() || s["student_teacher"].as_bool(false) || collecting(s))
                return true;
            static const std::set<std::string> running = {"preparing", "reading", "downloading", "loading",
                "generating"};
            if (s["distillation"].is_object() && running.count(s["distillation"]["step"].as_string()) > 0)
                return true;
            for (const json& m : roles["schemas"].elements())
                if (m["created"].as_bool(false) && !m["ended"].as_bool(false) && !m["closed"].as_bool(false) &&
                        !m["paused"].as_bool(false) && !m["destroyed"].as_bool(false) &&
                        m["superseded"].as_string().empty() && m["members"].as_int(0) > 0)
                    return true;
            return false;
        }

        // The title of a session of the master that runs without member, neither paused nor ended, empty when none
        // (0.10.0).
        std::string waiting_session(const json& s)
        {
            for (const json& m : roles_of(s)["schemas"].elements())
                if (m["created"].as_bool(false) && !m["ended"].as_bool(false) && !m["closed"].as_bool(false) &&
                        !m["paused"].as_bool(false) && !m["destroyed"].as_bool(false) &&
                        m["superseded"].as_string().empty() && m["members"].as_int(0) == 0)
                    return m["title"].as_string().empty() ? m["schema"].as_string() : m["title"].as_string();
            return std::string();
        }

        /*
            What brings work to a master that has none (0.10.0), from the sessions of its infrastructure that a version
            did not replace nor its master destroy, in the order of what brings it soonest: one being created on the
            relay, which pauses the version before it; one paused; one the relay refused; none that runs; empty when a
            session runs, the computer then taking the step of a student.
        */
        const char* master_next(const json& s)
        {
            const json& schemas = roles_of(s)["schemas"];
            if (schemas.size() == 0)
                return "hero_ready_detail_master";
            bool creating = false, refused = false, paused = false, runs = false;
            for (const json& m : schemas.elements())
            {
                if (m["destroyed"].as_bool(false) || !m["superseded"].as_string().empty())
                    continue;
                if (!m["created"].as_bool(false))
                    (m["create_error"].as_string().empty() ? creating : refused) = true;
                else if (!m["ended"].as_bool(false) && !m["closed"].as_bool(false))
                    (m["paused"].as_bool(false) ? paused : runs) = true;
            }
            return creating ? "hero_ready_detail_creating" : paused ? "hero_ready_detail_paused" :
                refused ? "hero_ready_detail_refused" : !runs ? "hero_ready_detail_none" : "";
        }

        // The head of the overview: whether the computer computes, why it waits, and what an update does.
        json hero_of(const json& s, language l)
        {
            json h = json::object();
            json reasons = json::array();
            if (!service_answers(s))
            {
                h["tone"] = "critical";
                h["icon"] = "plug";
                h["title"] = text("hero_no_service", l);
                h["detail"] = text("hero_no_service_detail", l);
                h["reasons"] = reasons;
                return h;
            }
            const bool enabled = s["enabled"].as_bool(false), compute = s["compute"].as_bool(false);
            const std::string interrupted = s["update_interrupted"].as_string();
            const std::string closed = s["workspace_problem"].as_string();
            if (!interrupted.empty())
            {
                // An update cut before its end: nothing runs until an installer, or a restart of the service from
                // the menu of the icon, settles it (0.9.0).
                h["tone"] = "critical";
                h["icon"] = "download";
                h["title"] = text("hero_update_cut", l);
                h["detail"] = say("hero_update_cut_detail", l, {{"{v}", interrupted}});
            }
            else if (!closed.empty())
            {
                // A workspace that did not open at the start of the service: the roles stay off (0.9.0).
                h["tone"] = "critical";
                h["icon"] = "folder";
                h["title"] = text("hero_workspace_closed", l);
                h["detail"] = say("hero_workspace_closed_detail", l, {{"{e}", closed}});
            }
            else if (enabled && !s["roles_problem"].as_string().empty())
            {
                // Roles that the service cannot start, which it tries again every two seconds (0.10.0).
                h["tone"] = "critical";
                h["icon"] = "power";
                h["title"] = text("hero_roles_failed", l);
                h["detail"] = say("hero_roles_failed_detail", l, {{"{e}", s["roles_problem"].as_string()}});
            }
            else if (!s["confined"].as_bool(true) && s["switched_on"].as_bool(true))
            {
                // Switched on, the component computes nothing while the service cannot confine its worker.
                h["tone"] = "critical";
                h["icon"] = "lock";
                h["title"] = text("hero_unconfined", l);
                h["detail"] = text("hero_unconfined_detail", l);
            }
            else if (!enabled)
            {
                h["tone"] = "neutral";
                h["icon"] = "power";
                h["title"] = text("disabled", l);
                h["detail"] = text("hero_disabled_detail", l);
            }
            else if (compute && works(s))
            {
                h["tone"] = "good";
                h["icon"] = "play";
                h["title"] = text("computing", l);
                h["detail"] = say("hero_computing_detail", l, {{"{c}", count(s["cpu_cap"].as_int(0))}});
                for (const json& r : s["reduced"].elements())
                    reasons.push_back(named("reduced_", r.as_string(), l));
            }
            else if (compute)
            {
                // The rules let the computer compute, and nothing asks for it yet (0.10.0); roles the service has not
                // read yet are starting.
                const std::string waiting = waiting_session(s);
                const bool starting = !roles_of(s)["role"].is_object();
                h["tone"] = "info";
                h["icon"] = "hourglass";
                h["title"] = text(starting ? "hero_starting" : waiting.empty() ? "hero_ready" : "hero_waiting_students",
                    l);
                /*
                    What brings work to the computer: a master creates a session, or resumes one, a computer that
                    follows no master pins one, a computer that follows its master joins its sessions on its own or
                    from its page; roles that the service has not read yet say nothing more.
                */
                const json& role = roles_of(s)["role"];
                const char* next = leads(s) ? master_next(s) : "";
                if (*next == '\0')
                    next = !role.is_object() ? "hero_ready_detail_starting" :
                        !leads(s) && role["fingerprint"].as_string().empty() ? "hero_ready_detail_follow" :
                        role["computer"]["joins_on_its_own"].as_bool(false) ? "hero_ready_detail_own" :
                        "hero_ready_detail_ask";
                h["detail"] = !waiting.empty() ? say("hero_waiting_students_detail", l, {{"{t}", waiting}}) :
                    text(next, l);
            }
            else
            {
                const json& why = s["reasons"];
                h["tone"] = why.size() > 0 ? "caution" : "info";
                h["icon"] = why.size() > 0 ? "pause" : "hourglass";
                h["title"] = text(why.size() > 0 ? "paused" : "hero_waiting", l);
                const double resume = s["resume_in"].as_double(0);
                h["detail"] = resume >= 60 ? say("hero_resume_in", l, {{"{m}",
                    count(static_cast<long long>(std::ceil(resume / 60)))}}) :
                    text(why.size() > 0 ? "hero_paused_detail" : "hero_waiting_detail", l);
                for (const json& r : why.elements())
                    if (r.as_string() != "disabled")
                        reasons.push_back(named("pause_", r.as_string(), l));
            }
            h["reasons"] = reasons;
            // The sensors that give no reading, which the scheduler counts as absent.
            json missing = json::array();
            for (const json& u : s["unavailable"].elements())
                missing.push_back(named("sensor_", u.as_string(), l));
            if (missing.size() > 0)
                h["missing"] = missing;
            // What an update does: installing, ready to install, or what went wrong at its installation.
            const icon_view v = view_of_icon(s, json(), 0, false);
            const json& u = s["update"];
            json banner;
            if (v.state == "update_installing")
            {
                banner = json::object();
                banner["tone"] = "info";
                banner["text"] = say("update_installing", l, {{"{v}", v.version}});
            }
            else if (!v.ready.empty())
            {
                banner = json::object();
                banner["tone"] = "good";
                banner["text"] = say(v.ready_automatic ? "banner_ready_automatic" : "banner_ready_manual", l,
                    {{"{v}", v.ready}});
            }
            if (!u["install_error"].as_string().empty())
            {
                banner = json::object();
                banner["tone"] = "critical";
                banner["text"] = text("banner_install_failed", l);
                banner["detail"] = u["install_error"].as_string();
            }
            if (banner.is_object())
                h["banner"] = banner;
            return h;
        }

        // This computer in the infrastructure: its role, the identity it leads or follows, its name and its
        // participation.
        /*
            What a card that reads the roles says while the status holds none (0.10.0), from the state the head of the
            overview tells: no service; roles that stay stopped (an update cut short, a workspace that did not open,
            roles that cannot start); a switch turned off; roles that start.
        */
        std::string without_roles(const json& s, language l)
        {
            if (!service_answers(s))
                return text("hero_no_service", l);
            if (!s["update_interrupted"].as_string().empty() || !s["workspace_problem"].as_string().empty() ||
                    !s["roles_problem"].as_string().empty())
                return text("roles_stopped_note", l);
            // The switch alone, as the actions read it: the roles follow it, confined or not.
            const bool on = s.contains("switched_on") ? s["switched_on"].as_bool(false) : s["enabled"].as_bool(false);
            return text(on ? "roles_starting_note" : "roles_off", l);
        }

        facts_card role_card(const json& s, language l)
        {
            facts_card c;
            const json& roles = roles_of(s);
            if (!roles.is_object())
            {
                c.note = without_roles(s, l);
                c.note_tone = "dim";
                return c;
            }
            const json& role = roles["role"];
            const std::string fingerprint = role["fingerprint"].as_string();
            if (role["master"].as_bool(false))
            {
                c.badge = text("role_master", l), c.badge_tone = "master";
                c.add(text("fact_role", l), text("role_leads", l));
            }
            else if (!fingerprint.empty())
            {
                c.badge = text("role_student", l), c.badge_tone = "student";
                c.add(text("fact_role", l), text("role_follows", l));
            }
            else
            {
                c.badge = text("role_none", l), c.badge_tone = "neutral";
                c.add(text("fact_role", l), text("role_none_words", l), "dim");
                c.note = text("role_none_note", l);
                c.note_tone = "info";
            }
            if (!fingerprint.empty())
                c.add(text("fact_infrastructure", l), fingerprint.substr(0, 16));
            if (role["revoked"].as_bool(false))
                c.add(text("fact_identity", l), text("identity_revoked", l), "critical");
            const json& computer = role["computer"];
            if (computer.is_object())
            {
                c.add(text("fact_computer_name", l), or_dash(computer["name"].as_string()));
                c.add(text("fact_participation", l), text(computer["available"].as_bool(true) ?
                    "participation_auto" : "participation_asked", l));
            }
            /*
                The configuration of the students (0.14.0): the revision this master gives, or the one this computer
                received from its master, whether it applies it, what it holds otherwise and the folders of that
                configuration that read nothing here.
            */
            if (roles["managed"].is_object())
                c.add(text("fact_students_configuration", l), say("managed_given", l,
                    {{"{r}", count(roles["managed"]["revision"].as_int(0))}}));
            else if (roles["managed_received"].is_object())
            {
                const json& st = roles["managed_state"];
                const long long applied = st["revision"].as_int(0);
                const bool follows = s["managed_follow"].as_bool(true);
                c.add(text("fact_master_configuration", l), !follows ? text("managed_not_followed", l) :
                    applied > 0 ? say("managed_applied", l, {{"{r}", count(applied)}}) :
                    text("managed_waiting", l), follows ? "" : "dim");
                const long long deviations = static_cast<long long>(st["deviations"].size());
                if (follows && deviations > 0)
                    c.add(text("fact_managed_deviations", l), count(deviations));
                const long long unread = static_cast<long long>(st["unread"].size()) +
                    (st["import_unread"].as_bool(false) ? 1 : 0);
                if (follows && unread > 0)
                    c.add(text("fact_managed_unread", l), count(unread), "caution");
            }
            return c;
        }

        // The session this computer leads in its default schema, or the one it follows as a student.
        facts_card session_summary(const json& s, language l)
        {
            facts_card c;
            const json& roles = roles_of(s);
            const std::string default_schema;
            const json& m = roles.is_object() ? shown_master(roles, default_schema) : roles;
            if (roles.is_object() && m.is_object() && m.contains("session"))
            {
                session_badge(m, l, c.badge, c.badge_tone);
                c.add(text("fact_session", l), or_dash(m["title"].as_string()));
                c.add(text("fact_objective", l), objective_words(m["objective"].as_string(), l));
                const long long rounds = m["rounds"].as_int(0), planned = m["rounds_planned"].as_int(0);
                c.add(text("fact_iteration", l), say("iteration_of", l, {{"{r}", count(rounds)},
                    {"{n}", count(planned)}}), "", planned > 0 ? static_cast<double>(rounds) / planned : -1);
                c.add(text("fact_students", l), count(m["members"].as_int(0)));
                const double loss = last_validated(m);
                if (loss >= 0)
                    c.add(text("fact_last_loss", l), decimal(loss, 4, l));
                return c;
            }
            if (roles.is_object() && roles.contains("student"))
            {
                const json& st = roles["student"];
                c.badge = text("role_student", l), c.badge_tone = "student";
                c.add(text("fact_session", l), or_dash(st["title"].as_string()));
                c.add(text("fact_iteration", l), count(st["round"].as_int(0)));
                c.add(text("fact_documents", l), documents_words(s, st, l));
                return c;
            }
            c.note = text(service_answers(s) ? "no_session_yet" : "hero_no_service", l);
            c.note_tone = "dim";
            return c;
        }

        facts_card workspace_card(const json& s, language l, bool whole)
        {
            facts_card c;
            if (!service_answers(s))
            {
                c.note = text("hero_no_service", l);
                c.note_tone = "dim";
                return c;
            }
            c.add(text("fact_folder", l), or_dash(s["workspace"].as_string()));
            c.add(text("fact_budget", l), gib(s["budget"].as_double(-1), l));
            c.add(text("fact_reserve", l), gib(s["reserve"].as_double(-1), l));
            c.add(text("fact_disk_free", l), gib(s["readings"]["disk_free"].as_double(-1), l));
            // What the workspace holds, and whether it nears its budget or the reserve of the volume (0.10.0).
            const json& storage = s["storage"];
            const std::string state = storage["state"].as_string();
            if (state == "ok" || state == "low" || state == "full")
                c.add(text("fact_storage", l), say("storage_words_" + state, l,
                    {{"{u}", gib(storage["used"].as_double(-1), l)}}), state == "full" ? "critical" :
                    state == "low" ? "caution" : "");
            // The engine of the worker (D16): the one it computes with, or the one it would start with.
            const icon_view v = view_of_icon(s, json(), 0, false);
            if (!v.accelerator.empty())
            {
                // The engine chosen in the menu, the automatic one, or an engine of the processor in place of the
                // engine chosen that cannot run.
                std::string engine = text("accel_no_engine", l);
                if (!v.engine.empty())
                    engine = say(v.accelerator == "auto" ? "engine_auto" : v.accelerator == v.engine ? "engine_chosen" :
                        "engine_fallback", l, {{"{e}", text(engine_text(v.engine), l)}});
                c.add(text("fact_engine", l), engine, v.engine.empty() ? "caution" : "");
                // The memory of the card that the extended memory of the engine manages (V2RAM, 0.15.0).
                const double extended = s["accelerator"]["extended_memory"].as_double(0);
                if (extended > 0)
                    c.add(text("fact_extended_memory", l), say("extended_memory_words", l,
                        {{"{g}", decimal(extended / 1073741824.0, 1, l) + " " + text("unit_gib", l)}}));
            }
            // What the defaults of the activity took from the computer.
            const json& h = s["computer"];
            if (whole && h["logical_processors"].as_int(-1) > 0 && h["memory_gib"].as_double(-1) > 0)
            {
                std::string words = say("computer_words", l, {{"{p}", count(h["logical_processors"].as_int(0))},
                    {"{m}", decimal(h["memory_gib"].as_double(0), 1, l) + " " + text("unit_gib", l)}});
                if (h["card_memory_gib"].as_double(-1) >= 1)
                    words += say("computer_card", l,
                        {{"{g}", decimal(h["card_memory_gib"].as_double(0), 1, l) + " " + text("unit_gib", l)}});
                if (h["battery"].as_bool(false))
                    words += text("computer_battery", l);
                c.add(text("fact_hardware", l), words);
            }
            if (whole)
            {
                c.note = text("workspace_note", l);
                c.note_tone = "dim";
            }
            return c;
        }

        // The session of the schema the pages of the master show.
        facts_card current_session(const json& s, const std::string& schema, language l)
        {
            facts_card c;
            const json& roles = roles_of(s);
            if (!roles.is_object())
            {
                c.note = without_roles(s, l);
                c.note_tone = "dim";
                return c;
            }
            const json& m = shown_master(roles, schema);
            if (!m.is_object() || !m.contains("session"))
            {
                c.note = text("no_master_session", l);
                c.note_tone = "dim";
                return c;
            }
            session_badge(m, l, c.badge, c.badge_tone);
            c.add(text("fact_session", l), or_dash(m["title"].as_string()));
            c.add(text("fact_schema", l), m["schema"].as_string() + ", " + say("schema_version", l,
                {{"{n}", count(m["version"].as_int(1))}}));
            c.add(text("fact_objective", l), objective_words(m["objective"].as_string(), l));
            if (m.contains("base_model"))
                c.add(text("fact_model", l), say("adapters_of", l, {{"{k}", count(m["rank"].as_int(0))},
                    {"{b}", m["base_model"].as_string()}}));
            else
                c.add(text("fact_architecture", l), or_dash(m["architecture"].as_string()));
            const long long rounds = m["rounds"].as_int(0), planned = m["rounds_planned"].as_int(0);
            c.add(text("fact_iteration", l), say("iteration_of", l, {{"{r}", count(rounds)}, {"{n}", count(planned)}}),
                "", planned > 0 ? static_cast<double>(rounds) / planned : -1);
            // The members beside those an iteration waits for (0.11.0), a session short of them saying so.
            const long long members = m["members"].as_int(0), least = m["min_students"].as_int(0);
            const bool short_of = least > 0 && members < least;
            c.add(text("fact_students", l), least > 0 ? say("students_of_least", l, {{"{n}", count(members)},
                {"{m}", count(least)}}) : count(members), short_of ? "caution" : "");
            const long long pending = m["pending_count"].as_int(static_cast<long long>(m["pending"].size()));
            c.add(text("fact_pending", l), count(pending), pending > 0 ? "info" : "");
            if (m["secure_aggregation"].as_bool(false))
                c.add(text("fact_aggregation", l), text("aggregation_secure", l));
            // The fragments the iterations synchronize in turn (0.16.0).
            if (m["fragments"].as_int(1) > 1)
                c.add(text("fact_fragments", l), say("fragments_words", l, {{"{n}", count(m["fragments"].as_int(1))}}));
            const double loss = last_validated(m);
            if (loss >= 0)
                c.add(text("fact_last_loss", l), decimal(loss, 4, l));
            if (m["teachers"].size() > 0)
                c.add(text("fact_teachers", l), say("teachers_count", l, {{"{n}", count(m["teachers"].size())},
                    {"{r}", text(m["teacher_rule"].as_string() == "assigned" ? "rule_assigned" : "rule_draw", l)}}));
            if (m.contains("create_error"))
            {
                c.note = text("session_refused_note", l);
                c.note_tone = "critical";
                c.detail = m["create_error"].as_string();
            }
            else if (m["ended"].as_bool(false) || m["closed"].as_bool(false))
            {
                c.note = say("session_ended_note", l, {{"{e}", end_words(m["end_reason"].as_string(), l)}});
                c.note_tone = "info";
            }
            else if (!m["created"].as_bool(false))
            {
                c.note = text("session_preparing_note", l);
                c.note_tone = "info";
            }
            else if (!m["last_error"].as_string().empty())
            {
                c.note = text("session_trouble_note", l);
                c.note_tone = "caution";
                c.detail = m["last_error"].as_string();
            }
            else if (short_of && !m["paused"].as_bool(false))
            {
                c.note = least == 1 ? text("session_least_note_one", l) :
                    say("session_least_note", l, {{"{m}", count(least)}});
                c.note_tone = "info";
            }
            return c;
        }

        // The subscription of this computer, as a student of its master.
        facts_card subscription_card(const json& s, language l)
        {
            facts_card c;
            const json& roles = roles_of(s);
            if (!roles.is_object())
            {
                c.note = without_roles(s, l);
                c.note_tone = "dim";
                return c;
            }
            if (!roles.contains("student"))
            {
                c.badge = text("badge_no_subscription", l), c.badge_tone = "neutral";
                const json& role = roles["role"];
                const bool follows = role["master"].as_bool(false) || !role["fingerprint"].as_string().empty();
                const bool available = role["computer"]["available"].as_bool(true);
                c.note = text(!follows ? "subscription_no_master" : available ? "subscription_auto" :
                    "subscription_asked", l);
                c.note_tone = follows ? "dim" : "info";
                const std::string look = role["computer"]["look"].as_string();
                if (follows && !look.empty())
                    c.detail = look;
                return c;
            }
            const json& st = roles["student"];
            const std::string title = st["title"].as_string();
            c.add(text("fact_session", l), or_dash(title));
            if (st["leaving"].as_bool(false) || st.contains("ending"))
            {
                c.badge = text("badge_leaving", l), c.badge_tone = "caution";
                c.note = text("subscription_leaving", l);
                c.note_tone = "caution";
            }
            else if (st["accepted"].as_bool(false))
            {
                c.badge = text("badge_member", l), c.badge_tone = "good";
                c.add(text("fact_iteration", l), count(st["round"].as_int(0)));
            }
            else if (st["subscribed"].as_bool(false))
            {
                c.badge = text("badge_waiting_master", l), c.badge_tone = "info";
                c.note = text("subscription_waiting", l);
                c.note_tone = "info";
            }
            else
            {
                c.badge = text("badge_preparing", l), c.badge_tone = "info";
                c.note = text("subscription_joined", l);
                c.note_tone = "info";
            }
            c.add(text("fact_documents", l), documents_words(s, st, l));
            // Where the collection of its documents stands, which the page Documents starts and stops (0.11.0).
            {
                std::string words;
                const char* tone = "";
                collection_words(s, st, l, words, tone);
                c.add(text("fact_inventory", l), words, tone);
            }
            if (st.contains("local_loss"))
                c.add(text("fact_local_loss", l), decimal(st["local_loss"].as_double(0), 4, l));
            if (st.contains("base_model"))
                c.add(text("fact_model", l), st["base_model"].as_string());
            const double max = st["epsilon_max"].as_double(0), spent = st["epsilon"].as_double(-1);
            if (max > 0 && spent >= 0)
                c.add(text("fact_privacy", l), percent(std::min(1.0, spent / max), l),
                    spent / max > 0.8 ? "caution" : "", spent / max);
            // The teacher of a student that writes its dialogues, and where its writing stands.
            const json& te = st["teacher"];
            if (te.is_object())
            {
                const std::string name = te["name"].as_string().empty() ? te["model"].as_string() :
                    te["name"].as_string();
                if (!name.empty())
                    c.add(text("fact_teacher", l), name);
                const std::string state = te["state"].as_string();
                if (state == "generating" || state == "ready")
                    c.add(text("fact_writing", l), say("say_teacher_" + state, l,
                        {{"{d}", count(te["dialogues"].as_int(0))}}), state == "ready" ? "good" : "");
                else if (state == "unavailable")
                    c.add(text("fact_writing", l), say("say_teacher_unavailable", l,
                        {{"{r}", named("reason_", te["reason"].as_string(), l)}}), "caution");
                // A teacher the generation has not taken yet (0.11.0).
                else if (!te["model"].as_string().empty())
                    c.add(text("fact_writing", l), text("say_teacher_starting", l), "dim");
                else
                    c.add(text("fact_writing", l), text("say_teacher_waiting", l), "dim");
            }
            if (!st["last_error"].as_string().empty() && st["accepted"].as_bool(false))
            {
                c.note = text("subscription_trouble", l);
                c.note_tone = "caution";
                c.detail = st["last_error"].as_string();
            }
            return c;
        }

        facts_card last_session_card(const json& s, language l)
        {
            facts_card c;
            const json& last = roles_of(s)["last_student"];
            if (!last.is_object())
            {
                c.note = text("no_last_session", l);
                c.note_tone = "dim";
                return c;
            }
            c.add(text("fact_session", l), or_dash(last["title"].as_string()));
            c.add(text("fact_end", l), end_words(last["end_reason"].as_string(), l));
            return c;
        }

        facts_card budget_card(const json& s, language l)
        {
            facts_card c;
            const json& st = roles_of(s)["student"];
            const double max = st["epsilon_max"].as_double(0), spent = st["epsilon"].as_double(-1);
            if (!(max > 0) || spent < 0)
            {
                c.note = text("no_budget", l);
                c.note_tone = "dim";
                return c;
            }
            c.add(text("fact_privacy", l), percent(std::min(1.0, spent / max), l), spent / max > 0.8 ? "caution" :
                "", spent / max);
            c.add(text("fact_epsilon", l), decimal(spent, 2, l) + " / " + decimal(max, 2, l));
            c.note = text("budget_note", l);
            c.note_tone = "dim";
            return c;
        }

        facts_card transfer_card(const json& s, language l)
        {
            facts_card c;
            const json& roles = roles_of(s);
            const json& t = roles["student"]["transfer"].is_object() ? roles["student"]["transfer"] :
                roles["transfer"];
            if (!t.is_object())
            {
                c.note = text("no_transfer", l);
                c.note_tone = "dim";
                return c;
            }
            const double quota = static_cast<double>(t["quota"].as_int(0));
            const double used = static_cast<double>(std::max<long long>(0,
                t.contains("bytes") ? t["bytes"].as_int(0) : t["used"].as_int(0)));
            if (quota > 0)
                c.add(text("fact_transfer_today", l), mib(used, l) + " / " + mib(quota, l),
                    used / quota > 0.8 ? "caution" : "", used / quota);
            else
                c.add(text("fact_transfer_today", l), mib(used, l) + "  (" + text("no_quota", l) + ")");
            c.note = text("transfer_note", l);
            c.note_tone = "dim";
            return c;
        }

        // The documents of this computer: the corpus of its subscription, which keeps the policy of its joining.
        facts_card corpus_card(const json& s, language l)
        {
            facts_card c;
            const json& st = roles_of(s)["student"];
            // The corpora this computer keeps for the next sessions of their schemas (D15).
            const json& kept = roles_of(s)["datasets"];
            if (kept.is_object() && (kept["kept"].as_int(0) > 0 || kept["waiting"].as_int(0) > 0))
                c.add(text("fact_datasets", l), say(kept["waiting"].as_int(0) > 0 ? "datasets_words_waiting" :
                    "datasets_words", l, {{"{n}", count(kept["kept"].as_int(0))},
                    {"{s}", mib(static_cast<double>(kept["bytes"].as_int(0)), l)},
                    {"{w}", count(kept["waiting"].as_int(0))}}));
            // The collection of the documents in the background (0.11.0): where it stands, with or without a
            // subscription, and the documents its last whole pass set aside.
            if (s["collection"].is_object())
            {
                std::string words;
                const char* tone = "";
                collection_words(s, st, l, words, tone);
                c.add(text("fact_inventory", l), words, tone);
            }
            if (st.is_object())
            {
                c.add(text("fact_documents", l), documents_words(s, st, l));
                long long aside = 0;
                const std::string words = aside_words(s, l, aside);
                if (aside > 0 && reads_documents(st))
                    c.add(text("fact_set_aside", l), words);
                c.note = text("policy_live", l);
                c.note_tone = "dim";
            }
            else
            {
                // Without roles, what keeps them from running rather than a subscription awaited (0.11.0).
                c.note = roles_of(s).is_object() ? text("corpus_none", l) : without_roles(s, l);
                c.note_tone = "dim";
            }
            return c;
        }

        /*
            The folders of the account of the window (D20): its own, those its master gives its students (0.14.0),
            those of the policy of an earlier delivery when it saved none, which stay unseen, or its profile; folders
            out of their form read nothing.
        */
        facts_card folders_card(const json& s, language l)
        {
            facts_card c;
            if (!service_answers(s))
                return c;
            const json& a = s["account"];
            const std::string source = a["source"].as_string();
            c.note = text(!a["known"].as_bool(false) || source == "unknown" ? "folders_unknown" :
                source == "own" ? "folders_own" : source == "former" ? "folders_former" :
                source == "managed" ? "folders_managed" : source == "invalid" ? "folders_invalid" :
                "folders_profile", l);
            c.note_tone = source == "invalid" ? "caution" : "dim";
            return c;
        }

        // The relay and the grant of its operator, which a master needs to create its sessions.
        facts_card relay_card(const json& s, language l)
        {
            facts_card c;
            if (!service_answers(s))
            {
                c.note = text("hero_no_service", l);
                c.note_tone = "dim";
                return c;
            }
            const json& r = s["relay"];
            const json& g = r["grant"];
            const std::string installation = roles_of(s)["installations"]["master"].as_string();
            if (!installation.empty())
                c.add(text("fact_installation", l), installation);
            if (g.is_object())
            {
                c.add(text("fact_grant", l), say(g["sessions"].as_int(0) == 1 ? "grant_words_one" : "grant_words", l,
                    {{"{n}", or_dash(g["name"].as_string())},
                    {"{s}", count(g["sessions"].as_int(0))}, {"{d}", iso_day(g["expires"].as_int(0))}}),
                    g["signed"].is_bool() && !g["signed"].as_bool(false) ? "critical" : "good");
                if (g["installation"].as_string() != installation && !installation.empty())
                {
                    c.note = text("grant_other_installation", l);
                    c.note_tone = "critical";
                }
                else if (g["signed"].is_bool() && !g["signed"].as_bool(false))
                {
                    c.note = text("grant_not_signed", l);
                    c.note_tone = "critical";
                }
            }
            else
            {
                c.add(text("fact_grant", l), text(r.contains("grant_error") ? "grant_malformed" : "grant_none", l),
                    "caution");
                if (leads(s))
                {
                    c.note = text("grant_needed_note", l);
                    c.note_tone = "info";
                }
            }
            return c;
        }

        // The identity of the infrastructure this computer leads or follows.
        facts_card infrastructure_card(const json& s, language l)
        {
            facts_card c;
            const json& roles = roles_of(s);
            if (!roles.is_object())
            {
                c.note = without_roles(s, l);
                c.note_tone = "dim";
                return c;
            }
            const json& role = roles["role"];
            const std::string fingerprint = role["fingerprint"].as_string();
            if (role["master"].as_bool(false))
            {
                c.badge = text("role_master", l), c.badge_tone = "master";
                c.add(text("fact_role", l), text("role_leads", l));
                c.note = text("infrastructure_leads_note", l);
                c.note_tone = "dim";
            }
            else if (!fingerprint.empty())
            {
                c.badge = text("role_student", l), c.badge_tone = "student";
                c.add(text("fact_role", l), text("role_follows", l));
            }
            else
            {
                c.badge = text("role_none", l), c.badge_tone = "neutral";
                c.note = text("infrastructure_none_note", l);
                c.note_tone = "info";
            }
            if (!fingerprint.empty())
                c.add(text("fact_fingerprint", l), fingerprint);
            const std::string in_force = role["identity"].as_string();
            if (!in_force.empty() && in_force != fingerprint)
                c.add(text("fact_identity_in_force", l), in_force);
            if (role["revoked"].as_bool(false))
            {
                c.add(text("fact_identity", l), text("identity_revoked", l), "critical");
                if (!role["reason"].as_string().empty())
                    c.detail = role["reason"].as_string();
            }
            return c;
        }

        facts_card about_card(language l)
        {
            facts_card c;
            c.add(text("fact_version", l), ALBIREO_TRAINING_VERSION);
            c.add(text("fact_publisher", l), ALBIREO_TRAINING_COPYRIGHT);
            c.note = text("about_text", l);
            c.note_tone = "plain";
            return c;
        }

        facts_card updates_card(const json& s, language l)
        {
            facts_card c;
            c.add(text("fact_installed_version", l), ALBIREO_TRAINING_VERSION);
            if (!service_answers(s))
            {
                c.note = text("hero_no_service", l);
                c.note_tone = "dim";
                return c;
            }
            const icon_view v = view_of_icon(s, json(), 0, false);
            if (v.state == "update_installing")
                c.add(text("fact_update", l), say("update_installing", l, {{"{v}", v.version}}), "info");
            else if (!v.ready.empty())
                c.add(text("fact_update", l), say(v.ready_automatic ? "update_ready" : "update_ready_window", l,
                    {{"{v}", v.ready}}), "good");
            if (v.check == "off")
            {
                c.note = text("updates_off", l);
                c.note_tone = "dim";
            }
            else if (!v.check.empty() && v.check != "up_to_date")
            {
                c.add(text("fact_last_check", l), text("check_" + v.check, l),
                    v.check == "checking" ? "info" : "caution");
                if (!v.check_error.empty())
                    c.detail = v.check_error;
            }
            else if (v.check == "up_to_date")
            {
                c.add(text("fact_last_check", l), text("check_up_to_date", l), "good");
            }
            const std::string failed = s["update"]["install_error"].as_string();
            if (!failed.empty())
            {
                c.note = text("banner_install_failed", l);
                c.note_tone = "critical";
                c.detail = failed;
            }
            return c;
        }

        // The gauges of the readings: the temperatures against their bounds, the memory left, the cap of the
        // computation and what the other programs take.
        json gauges_of(const json& s, language l)
        {
            json out = json::array();
            if (!service_answers(s))
                return out;
            const json& r = s["readings"];
            const json& res = s["resources"];
            const auto gauge = [&out](const std::string& label, const std::string& value, double part,
                    const char* tone, const std::string& note) {
                json g = json::object();
                g["label"] = label;
                g["value"] = value;
                g["part"] = std::max(0.0, std::min(1.0, part));
                g["tone"] = tone;
                if (!note.empty())
                    g["note"] = note;
                out.push_back(g);
            };
            /*
                The load of each processor over the last 5 s (0.9.0): every logical processor, then the graphics card of
                NVIDIA, the graphics processor of Intel and the NPU when the computer holds them, each beside its
                temperature when the sensors read it.
            */
            const auto load = [&](const char* key, double value) {
                gauge(text(key, l), percent(value, l), value, value >= 0.9 ? "accent" : "neutral",
                    text("gauge_load_note", l));
            };
            const double cpu_load = r["cpu_load"].as_double(-1);
            if (cpu_load >= 0)
                load("gauge_cpu_load", cpu_load);
            const double cpu = r["cpu_celsius"].as_double(-1), cpu_max = res["cpu_max_celsius"].as_double(92);
            const double warm = res["cpu_warm_margin"].as_double(8);
            if (cpu > 0)
                gauge(text("gauge_cpu", l), decimal(cpu, 1, l) + " \xC2\xB0" "C", cpu / cpu_max,
                    cpu >= cpu_max ? "critical" : cpu >= cpu_max - warm ? "caution" : "good",
                    say("gauge_cpu_note", l, {{"{m}", plain(cpu_max, l)}}));
            else
                gauge(text("gauge_cpu", l), "-", 0, "neutral", text("sensor_cpu_temperature", l));
            const double nvidia = r["nvidia_load"].as_double(-1);
            if (nvidia >= 0)
                load("gauge_nvidia_load", nvidia);
            const double gpu = r["gpu_celsius"].as_double(-1);
            if (gpu > 0)
                gauge(text("gauge_gpu", l), decimal(gpu, 1, l) + " \xC2\xB0" "C", gpu / 100,
                    gpu >= 90 ? "critical" : gpu >= 80 ? "caution" : "good", std::string());
            const double intel = r["intel_gpu_load"].as_double(-1), npu = r["npu_load"].as_double(-1);
            if (intel >= 0)
                load("gauge_intel_load", intel);
            if (npu >= 0)
                load("gauge_npu_load", npu);
            /*
                The memory as the protection weighs it, with its floor and its margin as the protection applies them
                (core/protection.cpp): a pause under the floor, a lower intensity under the floor and the margin.
            */
            const double memory = r["memory_available"].as_double(-1), floor = res["memory_floor"].as_double(0.15),
                slower = floor + res["memory_margin"].as_double(0.1);
            if (memory >= 0)
                gauge(text("gauge_memory", l), percent(memory, l), memory,
                    memory < floor ? "critical" : memory < slower ? "caution" : "good",
                    say("gauge_memory_note", l, {{"{m}", percent(floor, l)}, {"{r}", percent(slower, l)}}));
            const long long cap = s["cpu_cap"].as_int(0);
            gauge(text("gauge_cap", l), count(cap) + " %", cap / 100.0, s["compute"].as_bool(false) ? "accent" :
                "neutral", say("gauge_cap_note", l, {{"{m}", count(res["cpu_cap_percent"].as_int(cap))}}));
            const double other = r["other_cpu"].as_double(-1);
            if (other >= 0)
                gauge(text("gauge_other_cpu", l), percent(other, l), other,
                    other > res["other_cpu_pause"].as_double(0.85) ? "caution" : "neutral", std::string());
            const double other_gpu = r["other_gpu"].as_double(-1);
            if (other_gpu >= 0)
                gauge(text("gauge_other_gpu", l), percent(other_gpu, l), other_gpu,
                    other_gpu > res["other_gpu_active"].as_double(0.3) ? "caution" : "neutral", std::string());
            const double battery = r["battery"].as_double(-1);
            if (battery >= 0 && r["on_battery"].as_bool(false))
                gauge(text("gauge_battery", l), decimal(battery, 0, l) + " %", battery / 100,
                    battery < 30 ? "caution" : "neutral", text("on_battery", l));
            return out;
        }

        // An event as the page lists it: its time in UTC when known, the role that tells it, and its words.
        json event_line(const std::string& time, const std::string& words)
        {
            json one = json::object();
            if (!time.empty())
                one["time"] = time;
            std::string role = "service", rest = words;
            for (const char* prefix : {"master: ", "student: "})
                if (rest.compare(0, std::string(prefix).size(), prefix) == 0)
                {
                    role = std::string(prefix).substr(0, std::string(prefix).size() - 2);
                    rest = rest.substr(std::string(prefix).size());
                }
            one["role"] = role;
            one["text"] = rest;
            return one;
        }

        // The events of the roles, the newest first: their time in UTC, the role that tells them, and their words.
        json events_of(const json& s)
        {
            json out = json::array();
            const json& events = roles_of(s)["events"];
            for (size_t k = events.size(); k > 0; --k)
            {
                const std::string e = events[k - 1].as_string();
                const size_t space = e.find(' ');
                if (space != std::string::npos && space >= 10 && e[4] == '-')
                    out.push_back(event_line(e.substr(0, space), e.substr(space + 1)));
                else
                    out.push_back(event_line(std::string(), e));
            }
            return out;
        }

        const char* state_tone(const std::string& state)
        {
            if (state == "assigned") return "good";
            if (state == "excluded") return "critical";
            if (state == "leaving") return "caution";
            return "info";
        }

        // The computers of the pool, one line each with the cells of its columns.
        json pool_of_state(const json& s, language l)
        {
            json p = json::object();
            json columns = json::array();
            for (const char* key : {"column_computer", "column_identity", "column_state", "column_schema",
                    "column_teacher", "column_contribution", "column_configuration"})
                columns.push_back(text(key, l));
            p["columns"] = columns;
            json lines = json::array();
            for (const pool_entry& e : pool_of(roles_of(s)))
            {
                json line = json::object();
                line["identity"] = e.identity;
                line["key"] = e.key;
                line["state"] = e.state;
                // A member short of room is marked, its computer unable to keep what a round asks (0.10.0).
                line["tone"] = e.storage == "full" && e.state != "excluded" ? "caution" : state_tone(e.state);
                json cells = json::array();
                cells.push_back(or_dash(e.name) + (e.same_name ? "  (" + text("same_name", l) + ")" : std::string()));
                cells.push_back(e.identity.substr(0, 16));
                cells.push_back(named("state_", e.state, l) + (e.storage.empty() ? std::string() :
                    ", " + text("pool_storage_" + e.storage, l)));
                cells.push_back(e.session.empty() ? std::string("-") : e.schema + ", " + say("schema_version", l,
                    {{"{n}", count(e.version)}}));
                std::string teacher = "-";
                if (e.teaches)
                {
                    teacher = e.teacher < 0 ? text("teacher_draw", l) : count(e.teacher + 1);
                    if (e.teacher_state == "generating" || e.teacher_state == "ready")
                        teacher += " " + say("pool_teacher_" + e.teacher_state, l,
                            {{"{d}", count(e.teacher_dialogues)}});
                    else if (e.teacher_state == "unavailable")
                        teacher += " " + say("pool_teacher_unavailable", l,
                            {{"{r}", named("reason_", e.teacher_reason, l)}});
                }
                cells.push_back(teacher);
                cells.push_back(e.drawn > 0 ? say(e.drawn == 1 ? "pool_contribution_one" : "pool_contribution", l,
                    {{"{s}", count(std::lround(100 * e.score))},
                    {"{n}", count(e.drawn)}}) : std::string("-"));
                // The configuration of the students on its computer, as its last report told (0.14.0).
                std::string configuration = "-";
                if (e.managed)
                {
                    configuration = !e.managed_follow ? text("pool_managed_off", l) : e.managed_revision > 0 ?
                        say("pool_managed_revision", l, {{"{r}", count(e.managed_revision)}}) :
                        text("pool_managed_waiting", l);
                    if (e.managed_deviations > 0)
                        configuration += ", " + say(e.managed_deviations == 1 ? "pool_managed_deviation_one" :
                            "pool_managed_deviations", l, {{"{n}", count(e.managed_deviations)}});
                    if (e.managed_unread > 0)
                        configuration += ", " + say(e.managed_unread == 1 ? "pool_managed_unread_one" :
                            "pool_managed_unread", l, {{"{n}", count(e.managed_unread)}});
                }
                cells.push_back(configuration);
                line["cells"] = cells;
                lines.push_back(line);
            }
            p["lines"] = lines;
            if (lines.size() == 0)
                p["empty"] = leads(s) ? text("pool_empty", l) : without_roles(s, l);
            return p;
        }

        /*
            The computers that wait for the decision of the master, in every schema of its pool: the requests it has
            not accepted yet, the computers it accepted that enter at the next iteration, each with its schema and
            what it declared of its memory and of its graphics card; on the computer that leads its infrastructure
            alone.
        */
        json waiting_of_state(const json& s, language l)
        {
            json w = json::object();
            json columns = json::array();
            for (const char* key : {"column_computer", "column_identity", "column_schema", "column_state",
                    "column_memory", "column_graphics"})
                columns.push_back(text(key, l));
            w["columns"] = columns;
            json lines = json::array();
            const json& roles = roles_of(s);
            bool pending = false;
            for (const json& schema : roles["schemas"].elements())
            {
                const std::string schema_words = schema["schema"].as_string().empty() ? std::string("-") :
                    schema["schema"].as_string() + ", " + say("schema_version", l,
                    {{"{n}", count(schema["version"].as_int(1))}});
                pending = pending || schema["pending"].size() > 0;
                const auto line = [&](const json& who, const std::string& state, bool declared) {
                    json one = json::object();
                    one["identity"] = who["identity"].as_string();
                    one["tone"] = state_tone(state);
                    json cells = json::array();
                    cells.push_back(or_dash(who["name"].as_string()));
                    cells.push_back(who["identity"].as_string().substr(0, 16));
                    cells.push_back(schema_words);
                    cells.push_back(named("state_", state, l));
                    cells.push_back(declared && who["memory_mb"].as_int(0) > 0 ?
                        gib(who["memory_mb"].as_double() * 1048576.0, l) : std::string("-"));
                    cells.push_back(declared && who["gpu_mb"].as_int(0) > 0 ?
                        gib(who["gpu_mb"].as_double() * 1048576.0, l) : std::string("-"));
                    one["cells"] = cells;
                    lines.push_back(one);
                };
                for (const json& p : schema["pending"].elements())
                    line(p, "waiting", true);
                for (const json& p : schema["pool"].elements())
                    if (p["joining"].as_bool(false))
                        line(p, "joining", false);
            }
            w["lines"] = lines;
            // The decision the note asks for concerns the requests alone: an accepted computer waits for the iteration.
            if (!service_answers(s))
                w["empty"] = text("hero_no_service", l);
            else if (!leads(s))
                w["empty"] = text("waiting_master_only", l);
            else if (lines.size() == 0)
                w["empty"] = text("waiting_none", l);
            else if (pending)
                w["note"] = text("waiting_note", l);
            return w;
        }

        // The drawing of the session: the master, its members at work, those waiting, and what the round heard.
        json graph_of(const json& s, language l)
        {
            json g = json::object();
            const json& roles = roles_of(s);
            const bool master = roles.is_object() && roles.contains("master");
            const bool student = roles.is_object() && roles.contains("student");
            g["any"] = master || student;
            g["leads"] = master;
            if (!master && !student)
            {
                g["empty"] = text("no_session_yet", l);
                return g;
            }
            // The members of the session drawn: those at work and those it accepted that enter at the next iteration.
            long long at_work = 0, waiting = 0, drawn = 0, sent = 0, members = 0;
            if (master)
            {
                const json& m = roles["master"];
                if (m["pool"].is_array())
                {
                    long long listed = 0, joining = 0;
                    for (const json& k : m["pool"].elements())
                    {
                        ++listed;
                        if (k["joining"].as_bool(false))
                        {
                            ++joining;
                            continue;
                        }
                        if (k["in_cohort"].as_bool(false)) ++drawn;
                        if (k["contributed"].as_bool(false)) ++sent;
                    }
                    // The status lists 200 lines of each kind at most, which its counts complete.
                    at_work = std::max<long long>(0, m["pool_count"].as_int(listed) - joining);
                    members = at_work + joining;
                }
                else
                {
                    at_work = members = m["members"].as_int(0);
                }
                /*
                    The computers that wait to enter, in every schema of the pool as the card of the computers waiting
                    lists them: the requests the master has not decided, and the computers it accepted that enter at
                    the next iteration. A master that reports no schemas counts its own.
                */
                if (roles["schemas"].size() > 0)
                    for (const json& schema : roles["schemas"].elements())
                    {
                        waiting += schema["pending_count"].as_int(static_cast<long long>(schema["pending"].size()));
                        for (const json& k : schema["pool"].elements())
                            waiting += k["joining"].as_bool(false) ? 1 : 0;
                    }
                else
                {
                    waiting = m["pending_count"].as_int(static_cast<long long>(m["pending"].size()));
                    for (const json& k : m["pool"].elements())
                        waiting += k["joining"].as_bool(false) ? 1 : 0;
                }
                g["iteration"] = m["rounds"].as_int(0);
                g["queued"] = m["queued"].as_int(0);
            }
            else
            {
                at_work = members = 1;
                g["iteration"] = roles["student"]["round"].as_int(0);
                g["queued"] = roles["student"]["queued"].as_int(0);
            }
            g["at_work"] = at_work;
            g["waiting"] = waiting;
            g["drawn"] = drawn;
            g["sent"] = sent;
            g["running"] = s["compute"].as_bool(false);
            g["master_label"] = text(master ? "label_master" : "label_their_master", l);
            g["work_label"] = text(master ? (at_work == 1 ? "pool_at_work_one" : "pool_at_work") : "label_here", l);
            g["waiting_label"] = text(waiting == 1 ? "pool_waiting_one" : "pool_waiting", l);
            g["caption"] = say(master ? "graph_caption_master" : "graph_caption_student", l,
                {{"{d}", count(drawn)}, {"{s}", count(sent)}, {"{w}", count(waiting)}});
            g["footer"] = say("graph_footer", l, {{"{m}", count(members)},
                {"{q}", count(g["queued"].as_int(0))}, {"{r}", count(g["iteration"].as_int(0))}});
            return g;
        }

        json loss_of(const json& s, language l)
        {
            json out = json::object();
            json losses = json::array(), accepted = json::array();
            const json& roles = roles_of(s);
            int kept = 0, total = 0;
            if (roles.is_object() && roles.contains("master"))
                for (const json& r : roles["master"]["last_rounds"].elements())
                {
                    const bool ok = r["accepted"].as_bool(false);
                    accepted.push_back(ok);
                    ++total;
                    if (ok) ++kept;
                    if (r.contains("validated"))
                        losses.push_back(r["validated"].as_double());
                }
            else if (roles.is_object() && roles["student"].contains("local_loss"))
            {
                losses.push_back(roles["student"]["local_loss"].as_double());
                accepted.push_back(true);
                total = kept = 1;
            }
            out["losses"] = losses;
            out["accepted"] = accepted;
            if (losses.size() == 0)
            {
                out["empty"] = text("no_loss_yet", l);
                return out;
            }
            const double last = losses[losses.size() - 1].as_double();
            out["last"] = decimal(last, 3, l);
            if (losses.size() > 1)
            {
                const double delta = last - losses[losses.size() - 2].as_double();
                out["delta"] = (delta <= 0 ? std::string("\xE2\x88\x92 ") : std::string("+ ")) +
                    decimal(std::fabs(delta), 3, l) + " " + text("since_last", l);
                out["better"] = delta <= 0;
            }
            out["caption"] = say("loss_caption", l, {{"{n}", count(total)}, {"{a}", count(kept)}});
            return out;
        }

        // What a generation of dialogues has done, and where it stands.
        json generation_of(const json& s, language l)
        {
            json out = json::object();
            const json& d = s["distillation"];
            out["held"] = d["held"].as_int(0);
            if (!d.is_object() || !d.contains("step"))
            {
                out["active"] = false;
                out["empty"] = d.is_object() && d["held"].as_int(0) > 0 ? say("generation_held", l,
                    {{"{h}", count(d["held"].as_int(0))}}) : text("no_generation", l);
                return out;
            }
            out["active"] = true;
            const std::string step = d["step"].as_string();
            static const std::set<std::string> steps = {"preparing", "reading", "downloading", "loading", "generating",
                "done", "stopped", "failed"};
            out["step"] = steps.count(step) ? text("step_" + step, l) : step;
            out["tone"] = step == "failed" ? "critical" : step == "done" ? "good" : step == "stopped" ? "neutral" :
                "info";
            if (d["teacher"].as_int(0) > 0)
                out["teacher"] = say("teacher_of", l, {{"{t}", count(d["teacher"].as_int(0))},
                    {"{n}", count(d["teachers"].as_int(0))}});
            if (step == "downloading" && d.contains("download_percent"))
                out["download"] = d["download_percent"].as_int(0);
            const long long kept = d["counts"]["kept"].as_int(0), target = std::max<long long>(1,
                d["target"].as_int(0));
            out["part"] = std::min(1.0, static_cast<double>(kept) / target);
            out["counts"] = say("generation_counts", l, {{"{k}", count(kept)}, {"{t}", count(d["target"].as_int(0))},
                {"{q}", count(d["counts"]["questions"].as_int(0))}, {"{h}", count(d["held"].as_int(0))}});
            /*
                What Albireo computes the answers on (0.9.0): the variant of its engine and the devices it uses beside
                the processor, or the processor alone, with the speed of the teacher once it answered; told while
                the generation runs.
            */
            const json& c = d["computing"];
            const bool ended = step == "done" || step == "stopped" || step == "failed";
            if (!ended && c.is_object() && !c["variant"].as_string().empty())
            {
                const std::string devices = c["devices"].as_string();
                std::string words = devices.empty() ? say("generation_computing_cpu", l,
                    {{"{e}", c["variant"].as_string()}}) : say("generation_computing", l,
                    {{"{e}", c["variant"].as_string()}, {"{d}", devices}});
                const double speed = c["tokens_per_second"].as_double(0);
                if (speed > 0)
                    words += " " + say("generation_speed", l, {{"{s}", decimal(speed, 1, l)}});
                out["computing"] = words;
            }
            json refused = json::array();
            for (const auto& kv : d["counts"]["rejected"].items())
            {
                // A question refused before its answer carries the reason of an answer after "question_".
                const bool question = kv.first.compare(0, 9, "question_") == 0;
                const std::string why = question ? kv.first.substr(9) : kv.first;
                std::string words = named("rejected_", why, l);
                if (question)
                    words = say("rejected_question", l, {{"{r}", words}});
                refused.push_back(say("refused_reason", l, {{"{r}", words}, {"{n}", count(kv.second.as_int(0))}}));
            }
            out["refused"] = refused;
            if (d.contains("error"))
                out["error"] = d["error"].as_string();
            return out;
        }

        /*
            The rows of the activity, each a member of the settings of the resources: the share of a percent row,
            the factor of the rates, and the bounds the service holds (core/protection.cpp).
        */
        struct resource_row
        {
            const char* label;
            double low, high;       // the bounds of the setting itself
            double scale;           // what the row shows of the setting: 100 for a share, 1/1000 for a rate
            bool toggle;
            bool whole;             // a whole number in the settings
        };

        const std::vector<resource_row>& resource_rows()
        {
            static const std::vector<resource_row> list = {
                {"wait_idle", 0, 1, 1, true, false},
                {"idle_minutes", 0, 240, 1, false, false},
                {"pause_on_busy_display", 0, 1, 1, true, false},
                {"battery_above_80", 0, 1, 1, true, false},
                {"albireo_quiet_seconds", 10, 3600, 1, false, false},
                {"cpu_cap_percent", 10, 100, 1, false, true},
                {"gpu_cap_percent", 10, 100, 1, false, true},
                {"memory_floor", 0.05, 0.9, 100, false, false},
                {"other_cpu_pause", 0.3, 1, 100, false, false},
                {"cpu_max_celsius", 50, 110, 1, false, false},
                {"cpu_warm_margin", 1, 40, 1, false, false},
                {"gpu_pause_margin", 1, 40, 1, false, false},
                {"gpu_resume_margin", 2, 60, 1, false, false},
                {"cpu_heat_pause_minutes", 1, 120, 1, false, false},
                {"work_minutes", 5, 1440, 1, false, false},
                {"rest_minutes", 0, 240, 1, false, false},
                {"upload_bytes_per_second", 1e4, 1e10, 0.001, false, false},
                {"download_bytes_per_second", 1e4, 1e10, 0.001, false, false},
                {"inventory_minutes", 5, 1440, 1, false, false},
                {"collection_cpu_percent", 5, 100, 1, false, true},
                {"other_cpu_limit", 0.05, 1, 100, false, false},
                {"other_gpu_active", 0.05, 1, 100, false, false},
                {"headroom_margin", 0, 0.5, 100, false, false},
                {"min_intensity", 0.05, 1, 100, false, false},
                {"memory_margin", 0.01, 0.5, 100, false, false},
                {"cpu_min_performance", 0.1, 1, 100, false, false},
                {"resume_hold_seconds", 0, 3600, 1, false, false},
                {"keep_worker_seconds", 0, 600, 1, false, false},
            };
            return list;
        }

        /*
            A rule of the activity as its row shows it: a whole number in the unit of the row, in digits alone, which a
            field of numbers reads in every language. A row that still shows it keeps the rule as the service holds it
            (resources_of()).
        */
        std::string shown_rule(double value, const resource_row& r)
        {
            return count(std::llround(value * r.scale));
        }

        // A text without its spaces and tabs at both ends.
        std::string trimmed_text(const std::string& text)
        {
            const size_t first = text.find_first_not_of(" \t");
            if (first == std::string::npos)
                return std::string();
            return text.substr(first, text.find_last_not_of(" \t") - first + 1);
        }

        // A number typed in a row, a comma read as a point; false for anything else.
        bool typed_number(const std::string& text, double& v)
        {
            std::string t;
            for (const char c : text)
                if (c != ' ')
                    t += c == ',' ? '.' : c;
            if (t.empty())
                return false;
            char* end = nullptr;
            errno = 0;
            v = std::strtod(t.c_str(), &end);
            return end && *end == '\0' && errno == 0 && std::isfinite(v);
        }

        /*
            What the service gives the rows: the policy, the folders of the account of the window (D20), this computer,
            the relay, the master it follows and the settings of the resources.
        */
        json values_of(const json& s, language)
        {
            json v = json::object();
            if (!service_answers(s))
                return v;
            for (const auto& kv : policy_values(s["policy"]))
                v[kv.first] = kv.second;
            for (const auto& kv : folder_values(s["account"]))
                v[kv.first] = kv.second;
            const json& computer = roles_of(s)["role"]["computer"];
            if (computer.is_object())
            {
                v["computer_name"] = computer["name"].as_string();
                v["available"] = computer["available"].as_bool(true) ? "yes" : "no";
            }
            // Whether this computer applies the configuration its master gives the students (0.14.0).
            v["managed_follow"] = s["managed_follow"].as_bool(true) ? "yes" : "no";
            /*
                The parts the configuration this master gives holds, ticked, so that a new revision gives them again
                unless they are unticked; every part before the first revision.
            */
            const json& given = roles_of(s)["managed"]["configuration"];
            if (given.is_object())
            {
                static const char* const parts[][2] = {{"policy", "policy"}, {"folders", "folders"},
                    {"resources", "activity"}, {"collection", "collection"}, {"available", "available"}};
                std::string ticked;
                for (const auto& p : parts)
                    if (given.contains(p[0]))
                        ticked += (ticked.empty() ? "" : ";") + std::string(p[1]);
                v["managed_parts"] = ticked;
            }
            v["relay_url"] = s["relay"]["url"].as_string();
            const json& role = roles_of(s)["role"];
            if (role.is_object() && !role["master"].as_bool(false))
                v["master_fingerprint"] = role["fingerprint"].as_string();
            const json& res = s["resources"];
            if (res.is_object())
                for (const resource_row& r : resource_rows())
                {
                    if (!res.contains(r.label))
                        continue;
                    if (r.toggle)
                        v[r.label] = res[r.label].as_bool(false) ? "yes" : "no";
                    else
                        v[r.label] = shown_rule(res[r.label].as_double(0), r);
                }
            return v;
        }

        /*
            The values the rows take again from "Restore the default values" (0.9.0), in the units the rows show: the
            policy of a new installation and the rules of the activity this computer draws (host_defaults()), as the
            service gives them, and the address of the relay of the component.
        */
        json defaults_of(const json& s)
        {
            json v = json::object();
            if (!service_answers(s))
                return v;
            const json& p = s["policy_defaults"];
            for (const auto& kv : policy_values(p))
                v[kv.first] = kv.second;
            if (p.is_object() && p.contains("noise_floor"))
            {
                const int level = protection_level_of(p["noise_floor"].as_double(0), p["max_epsilon"].as_double(0));
                if (level >= 0)
                    v["protection"] = std::to_string(level);
            }
            const json& res = s["resource_defaults"];
            if (res.is_object())
                for (const resource_row& r : resource_rows())
                {
                    if (!res.contains(r.label))
                        continue;
                    if (r.toggle)
                        v[r.label] = res[r.label].as_bool(false) ? "yes" : "no";
                    else
                        v[r.label] = shown_rule(res[r.label].as_double(0), r);
                }
            for (const row_spec& r : rows())
                if (std::string(r.label) == "relay_url")
                    v["relay_url"] = r.initial;
            return v;
        }

        json list_json(const choice_list& c)
        {
            json out = json::object();
            json lines = json::array(), values = json::array();
            for (const std::string& line : c.lines)
                lines.push_back(line);
            for (const std::string& value : c.values)
                values.push_back(value);
            out["lines"] = lines;
            out["values"] = values;
            return out;
        }

        // The actions that apply to the state, by their names: false hides or disables the others.
        json actions_of(const json& s, const std::string& schema)
        {
            json a = json::object();
            const bool answers = service_answers(s);
            // The switch as the administrator set it, which a confinement that does not hold leaves without effect.
            const bool on = s.contains("switched_on") ? s["switched_on"].as_bool(false) : s["enabled"].as_bool(false);
            a["enable"] = answers && !on;
            a["disable"] = answers && on;
            a["selftest"] = answers;
            const json& roles = roles_of(s);
            const json& m = roles.is_object() ? shown_master(roles, schema) : roles;
            const bool session = m.is_object() && m.contains("session");
            const bool refused = session && m.contains("create_error");
            const bool created = session && m["created"].as_bool(false);
            const bool ended = session && (m["ended"].as_bool(false) || m["closed"].as_bool(false));
            a["pause"] = created && !ended && !m["paused"].as_bool(false);
            a["resume"] = created && !ended && m["paused"].as_bool(false);
            a["export"] = created;
            a["dissolve"] = created && !ended;
            a["purge"] = session && (ended || refused || !created);
            a["new_version"] = created && !refused;
            /*
                A first session opens from any choice; a pool that holds schemas opens another from the entry of a
                new schema alone, a schema chosen taking its next version (0.10.0, the pair of the card).
            */
            a["create"] = answers && (roles["schemas"].size() == 0 || schema == new_schema);
            a["accept"] = session && m["pending_count"].as_int(static_cast<long long>(m["pending"].size())) > 0;
            // The default class pauses and ends, and is never destroyed (training_host::destroy_schema()).
            a["destroy_schema"] = session && !refused && !m["default"].as_bool(false) && !m["destroyed"].as_bool(false);
            const json& st = roles["student"];
            // A computer that leads its infrastructure, or follows a master, joins its sessions (0.9.0).
            const json& role = roles["role"];
            const bool infrastructure = role.is_object() && !role["fingerprint"].as_string().empty();
            a["join"] = answers && roles.is_object() && !st.is_object() && infrastructure;
            a["leave"] = st.is_object() && !st["leaving"].as_bool(false);
            // The collection of the documents, started or stopped from its card alone (0.11.0).
            a["collection_start"] = answers && s["collection"].is_object() && !s["collection"]["on"].as_bool(true);
            a["collection_stop"] = answers && s["collection"]["on"].as_bool(false);
            /*
                A generation of dialogues runs alone (0.9.0): it starts while none runs and while the subscription of
                this computer does not write the dialogues of its master, stops while it runs, and its dialogues are
                cleared while it does not.
            */
            static const std::set<std::string> running = {"preparing", "reading", "downloading", "loading",
                "generating"};
            const json& d = s["distillation"];
            const bool generating = d.is_object() && running.count(d["step"].as_string()) > 0;
            a["generate"] = answers && !generating && !s["student_teacher"].as_bool(false);
            a["stop_generation"] = generating;
            a["clear_generation"] = answers && !generating && d["held"].as_int(0) > 0;
            a["purge_datasets"] = roles["datasets"]["kept"].as_int(0) > 0;
            // The journal holds at least the events of the roles in the status.
            a["purge_journal"] = answers && roles["events"].size() > 0;
            // The folders of an account whose SID the service read (D20).
            a["save_folders"] = answers && s["account"]["known"].as_bool(false);
            a["forget_former"] = answers && s["account"]["former"].as_bool(false);
            const icon_view v = view_of_icon(s, json(), 0, false);
            a["apply_update"] = !v.ready.empty() && v.state != "update_installing";
            a["download_update"] = v.check == "metered" && !v.download.empty();
            a["check_updates"] = answers && v.check != "off" && v.check != "checking";
            a["show_key"] = leads(s);
            // A computer that leads its infrastructure neither follows another master nor takes the lead again.
            a["follow"] = answers && roles.is_object() && !leads(s);
            a["lead"] = answers && roles.is_object() && !leads(s) && !infrastructure;
            // A master stops leading once none of its sessions is left (0.9.0).
            a["relinquish"] = leads(s) && roles["schemas"].size() == 0;
            a["copy_installation"] = !roles["installations"]["master"].as_string().empty();
            // A grant entered, or one that cannot be read, is what its removal takes away (0.10.0).
            a["remove_grant"] = answers && (s["relay"]["grant"].is_object() || s["relay"].contains("grant_error"));
            a["reset_defaults"] = answers;
            return a;
        }
    }

    json layout_json(language l)
    {
        json out = json::object();
        out["language"] = code_of(l);
        out["version"] = ALBIREO_TRAINING_VERSION;
        out["product"] = ALBIREO_TRAINING_PRODUCT_NAME;
        out["copyright"] = ALBIREO_TRAINING_COPYRIGHT;
        out["website"] = ALBIREO_TRAINING_WEBSITE_URL;
        out["project"] = ALBIREO_TRAINING_PROJECT_URL;
        // The value of the entry of a new schema in the list of the schemas, which the page follows to the schema its
        // session made.
        out["new_schema"] = new_schema;
        json sections = json::array();
        for (int k = 0; k < section_count; ++k)
        {
            const section sec = static_cast<section>(k);
            json one = json::object();
            one["id"] = section_name(sec);
            one["name"] = text(std::string("section_") + section_name(sec), l);
            one["note"] = text(std::string("section_note_") + section_name(sec), l);
            one["icon"] = section_icon(sec);
            json pages = json::array();
            for (int p = 0; p < page_count; ++p)
                if (section_of(static_cast<page>(p)) == sec)
                    pages.push_back(page_name(static_cast<page>(p)));
            one["pages"] = pages;
            sections.push_back(one);
        }
        out["sections"] = sections;
        json pages = json::object();
        for (int p = 0; p < page_count; ++p)
        {
            const page pg = static_cast<page>(p);
            json one = json::object();
            one["name"] = text(std::string("page_") + page_name(pg), l);
            one["section"] = section_name(section_of(pg));
            one["master"] = master_page(pg);
            json page_cards = json::array();
            for (const card_spec& c : cards())
            {
                if (c.where != pg)
                    continue;
                json card = json::object();
                card["key"] = c.key;
                card["kind"] = kind_name(c.kind);
                card["title"] = text(c.key, l);
                card["wide"] = c.wide;
                card["icon"] = c.icon;
                json card_rows = json::array(), card_actions = json::array();
                for (const row_spec& r : rows())
                    if (r.where == pg && std::string(r.card) == c.key)
                        card_rows.push_back(r.label);
                for (const action_spec& a : actions())
                    if (a.where == pg && std::string(a.card) == c.key && !a.automatic)
                        card_actions.push_back(a.label);
                card["rows"] = card_rows;
                card["actions"] = card_actions;
                page_cards.push_back(card);
            }
            one["cards"] = page_cards;
            json bar = json::array();
            for (const action_spec& a : actions())
                if (a.where == pg && !*a.card && !a.automatic)
                    bar.push_back(a.label);
            one["bar"] = bar;
            pages[page_name(pg)] = one;
        }
        out["pages"] = pages;
        json row_map = json::object();
        for (const row_spec& r : rows())
        {
            json one = json::object();
            one["label"] = text(r.label, l);
            one["hint"] = text(std::string(r.label) + "_hint", l);
            one["kind"] = row_kind_name(r.kind);
            one["initial"] = r.initial;
            one["page"] = page_name(r.where);
            if (*r.unit)
                one["unit"] = text(r.unit, l);
            one["single"] = r.single;
            // A list of fixed values names each in words, a family of documents by its own text.
            if ((r.kind == row_kind::choice || r.kind == row_kind::options || r.kind == row_kind::chips) && *r.values)
            {
                choice_list c;
                for (const std::string& value : typed_list(r.values))
                {
                    c.values.push_back(value);
                    c.lines.push_back(value == "-" ? std::string("-") : std::string(r.label) == "families" ?
                        text("family_" + value, l) : text(std::string("choice_") + r.label + "_" + value, l));
                }
                one["choices"] = list_json(c);
            }
            // What guides its filling in the page: its own guide, or the bounds of a rule of the activity in the
            // unit of the row.
            json guide = json::object();
            if (const row_guide* g = guide_of(r.label))
            {
                if (g->step > 0)
                {
                    guide["min"] = g->low;
                    guide["max"] = g->high;
                    guide["step"] = g->step;
                }
                if (g->zero_or_min > 0)
                    guide["zero_or_min"] = g->zero_or_min;
                if (g->max_bytes > 0)
                    guide["max_bytes"] = g->max_bytes;
                if (*g->pattern)
                {
                    guide["pattern"] = g->pattern;
                    guide["form"] = text(g->form, l);
                }
                if (g->lower)
                    guide["lower"] = true;
                if (g->required)
                    guide["required"] = true;
                if (g->max_items > 0)
                    guide["max_items"] = g->max_items;
                if (g->least > 0)
                    guide["least"] = g->least;
            }
            for (const resource_row& rr : resource_rows())
                if (!rr.toggle && std::string(rr.label) == r.label)
                {
                    guide["min"] = std::round(rr.low * rr.scale);
                    guide["max"] = std::round(rr.high * rr.scale);
                    guide["step"] = 1;
                }
            if (guide.size() > 0)
                one["guide"] = guide;
            row_map[r.label] = one;
        }
        out["rows"] = row_map;
        json action_map = json::object();
        for (const action_spec& a : actions())
        {
            json one = json::object();
            one["label"] = text(a.label, l);
            one["style"] = style_name(a.style);
            one["reach"] = reach_name(a.reach);
            if (*a.confirm)
                one["confirm"] = text(a.confirm, l);
            if (a.automatic)
                one["automatic"] = true;
            json reads = json::array();
            for (const std::string& row : rows_read(a.label))
                reads.push_back(row);
            one["reads"] = reads;
            action_map[a.label] = one;
        }
        out["actions"] = action_map;
        json pairs = json::array();
        for (const auto& pair : action_pairs())
        {
            json one = json::array();
            one.push_back(pair.first);
            one.push_back(pair.second);
            pairs.push_back(one);
        }
        out["pairs"] = pairs;
        json all = json::object();
        for (const std::string& key : text_keys())
            all[key] = text(key, l);
        out["texts"] = all;
        return out;
    }

    json state_json(const json& s, const view_choices& c, language l)
    {
        json out = json::object();
        const bool answers = service_answers(s);
        out["service"] = answers;
        out["leads"] = leads(s);
        out["hero"] = hero_of(s, l);
        json card_map = json::object();
        card_map["card_role"] = role_card(s, l).to_json();
        card_map["card_session_summary"] = session_summary(s, l).to_json();
        card_map["card_workspace_summary"] = workspace_card(s, l, false).to_json();
        card_map["card_workspace"] = workspace_card(s, l, true).to_json();
        card_map["card_current_session"] = current_session(s, c.schema, l).to_json();
        card_map["card_subscription"] = subscription_card(s, l).to_json();
        card_map["card_last_session"] = last_session_card(s, l).to_json();
        card_map["card_budget"] = budget_card(s, l).to_json();
        card_map["card_transfer"] = transfer_card(s, l).to_json();
        card_map["card_corpus"] = corpus_card(s, l).to_json();
        card_map["card_folders"] = folders_card(s, l).to_json();
        card_map["card_relay"] = relay_card(s, l).to_json();
        card_map["card_infrastructure"] = infrastructure_card(s, l).to_json();
        card_map["card_about"] = about_card(l).to_json();
        card_map["card_updates"] = updates_card(s, l).to_json();
        out["cards"] = card_map;
        out["gauges"] = gauges_of(s, l);
        out["events"] = events_of(s);
        // The count of the events told since the start of the roles, whose change brings the page Journal up to date.
        out["events_told"] = roles_of(s)["events_told"].as_int(0);
        out["pool"] = pool_of_state(s, l);
        out["waiting"] = waiting_of_state(s, l);
        out["graph"] = graph_of(s, l);
        out["loss"] = loss_of(s, l);
        out["generation"] = generation_of(s, l);
        out["values"] = values_of(s, l);
        out["defaults"] = defaults_of(s);
        json lists = json::object();
        if (answers)
        {
            const json& roles = roles_of(s);
            const choice_list architectures = architecture_list(roles["architectures"]);
            if (!architectures.lines.empty())
                lists["architecture"] = list_json(architectures);
            lists["schema"] = list_json(schema_list(roles, l));
            lists["teacher_assigned"] = list_json(teacher_list(roles, c.schema, s["albireo_models"], l));
            if (s["albireo_models"].is_array())
            {
                lists["teacher_pick"] = list_json(teacher_pick_list(s["albireo_models"], l));
                lists["base_model"] = list_json(base_model_list(s["albireo_models"]));
            }
            const json& p = s["policy"];
            if (p.is_object() && p.contains("noise_floor"))
            {
                int level = 0;
                lists["protection"] = list_json(protection_list(p["noise_floor"].as_double(0),
                    p["max_epsilon"].as_double(0), l, level));
                out["protection_read"] = level < protection_level_count ? level : -1;
            }
        }
        out["lists"] = lists;
        out["actions"] = actions_of(s, c.schema);
        // The period of administration of this window (0.10.0): its bar says how long it still runs.
        const json& period = s["administration"];
        json administration = json::object();
        administration["open"] = period["open"].as_bool(false);
        if (period["open"].as_bool(false))
        {
            const long long minutes = std::max(1LL, (period["seconds"].as_int(0) + 59) / 60);
            administration["text"] = say("admin_period_open", l, {{"{m}", count(minutes)}});
            administration["end"] = text("end_administration", l);
        }
        out["administration"] = administration;
        return out;
    }

    json resources_of(const std::map<std::string, std::string>& fields, const json& current, std::string& row)
    {
        row.clear();
        json settings = current.is_object() ? current : json::object();
        for (const resource_row& r : resource_rows())
        {
            const auto it = fields.find(r.label);
            if (it == fields.end())
                continue;
            if (r.toggle)
            {
                bool on = false;
                if (!typed_answer(it->second, on))
                {
                    row = r.label;
                    return json();
                }
                settings[r.label] = on;
                continue;
            }
            // A row that still shows the rule as the service holds it keeps it exactly.
            if (current.is_object() && current.contains(r.label) &&
                    trimmed_text(it->second) == shown_rule(current[r.label].as_double(0), r))
                continue;
            double shown = 0;
            if (!typed_number(it->second, shown))
            {
                row = r.label;
                return json();
            }
            const double v = shown / r.scale;
            // The bounds of the settings, with the rounding of what the row shows.
            const double slack = 1e-9 * std::max(1.0, std::fabs(r.high));
            if (v < r.low - slack || v > r.high + slack || (r.whole && std::fabs(v - std::round(v)) > 1e-9))
            {
                row = r.label;
                return json();
            }
            if (r.whole)
                settings[r.label] = static_cast<long long>(std::llround(v));
            else
                settings[r.label] = std::max(r.low, std::min(r.high, v));
        }
        // The card resumes further from its limit than it pauses (core/protection.cpp).
        if (settings["gpu_resume_margin"].as_double(15) <= settings["gpu_pause_margin"].as_double(5))
        {
            row = "gpu_resume_margin";
            return json();
        }
        return settings;
    }

    json journal_page(const json& reply)
    {
        json out = json::object();
        out["ok"] = false;
        if (!reply.is_object() || reply.contains("error") || !reply["events"].is_array())
        {
            out["error"] = reply["error"].as_string();
            if (reply["administrator"].as_bool(false))
                out["administrator"] = true;
            return out;
        }
        json events = json::array();
        for (const json& e : reply["events"].elements())
        {
            json one = event_line(e["time"].as_string(), e["text"].as_string());
            one["id"] = e["id"].as_int(0);
            events.push_back(one);
        }
        out["ok"] = true;
        out["events"] = events;
        out["more"] = reply["more"].as_bool(false);
        out["total"] = reply["total"].as_int(0);
        return out;
    }
}
}
}
