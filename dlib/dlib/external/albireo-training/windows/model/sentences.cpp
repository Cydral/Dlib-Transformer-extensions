// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "sentences.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <vector>

namespace albireo
{
namespace training
{
namespace window_model
{
    namespace
    {
        std::string count(long long v)
        {
            return std::to_string(v);
        }

        std::string or_dash(const std::string& v)
        {
            return v.empty() ? std::string("-") : v;
        }

        // The text of key as the heading of the lines under it: a colon, after a space in French.
        std::string heading(const std::string& key, language l)
        {
            return text(key, l) + (l == language::french ? " :" : ":");
        }

        // The state of the computation, why it waits, the readings and the updates of the component.
        std::string state_text(const json& s, language l)
        {
            std::string t = s["compute"].as_bool(false) ? text("computing", l) :
                s["enabled"].as_bool(false) ? text("paused", l) : text("disabled", l);
            t += "\n\n";
            const json& reasons = s["reasons"];
            if (!s["compute"].as_bool(false))
            {
                if (reasons.size() == 0)
                {
                    t += text("waiting", l) + "\n";
                }
                else
                {
                    t += heading("reasons", l) + "\n";
                    for (const json& r : reasons.elements())
                        t += "  - " + text(r.as_string(), l) + "\n";
                }
            }
            const json& r = s["readings"];
            t += "\n" + label("cap", l) + count(s["cpu_cap"].as_int(0)) + " %\n";
            t += std::string("CPU") + colon(l) + reading(r["cpu_celsius"].as_double(-1), "\xC2\xB0" "C", l) +
                "   GPU" + colon(l) + reading(r["gpu_celsius"].as_double(-1), "\xC2\xB0" "C", l) + "\n";
            const double memory = r["memory_available"].as_double(-1);
            t += label("memory_available", l) + reading(memory < 0 ? -1 : memory * 100, "%", l) + "\n";
            const double other_gpu = r["other_gpu"].as_double(-1);
            t += label("other_gpu_use", l) + reading(other_gpu < 0 ? -1 : other_gpu * 100, "%", l) + "\n";
            // The updates of the component: the version installing, or the one ready to install, and what went wrong.
            const json& u = s["update"];
            if (u.contains("installing"))
                t += "\n" + say("update_installing", l, {{"{v}", u["installing"].as_string()}}) + "\n";
            else if (u.contains("staged"))
                t += "\n" + say(u["automatic"].as_bool(false) ? "update_ready" : "update_ready_menu", l,
                    {{"{v}", u["staged"].as_string()}}) + "\n";
            if (!u["install_error"].as_string().empty())
                t += "\n" + label("update_error", l) + u["install_error"].as_string() + "\n";
            if (!u["error"].as_string().empty())
                t += "\n" + label("update_error", l) + u["error"].as_string() + "\n";
            return t;
        }

        // The session of the master the page shows, in sentences: where it stands, who takes part, how the model
        // goes, what went wrong, then the distillation of this computer.
        std::string master_text(const json& s, const std::string& schema, language l)
        {
            const json& m = shown_master(s["roles"], schema);
            if (!m.is_object() || !m.contains("session"))
                return text("no_master", l) + distillation_text(s["distillation"], l);
            std::string t = say("say_schema", l, {{"{s}", m["schema"].as_string()},
                {"{n}", count(m["version"].as_int(1))}}) + "\n";
            const std::string title = m["title"].as_string();
            const std::string rounds = count(m["rounds"].as_int(0)), planned = count(m["rounds_planned"].as_int(0));
            if (!m["created"].as_bool(false))
                t += say("say_preparing", l, {{"{t}", title}});
            else if (m["ended"].as_bool(false) || m["closed"].as_bool(false))
                t += say("say_ended", l, {{"{t}", title}, {"{r}", rounds},
                    {"{e}", end_words(m["end_reason"].as_string(), l)}});
            else if (m["paused"].as_bool(false))
                t += say("say_paused", l, {{"{t}", title}, {"{r}", rounds}, {"{n}", planned}});
            else
                t += say("say_running", l, {{"{t}", title}, {"{r}", rounds}, {"{n}", planned}});
            if (m.contains("base_model"))
                t += "\n" + say("say_adapters", l, {{"{k}", count(m["rank"].as_int(0))},
                    {"{b}", m["base_model"].as_string()}});
            // The teachers of a distillation whose students write their dialogues, as the catalog of this Albireo
            // names them, and on their documents as well (D30), with the tasks on passages of the session.
            if (m["teachers"].size() > 0)
            {
                const json& g = m["generation"];
                t += "\n" + say("say_master_teachers", l, {{"{d}", count(g["dialogues"].as_int(0))},
                    {"{r}", text(m["teacher_rule"].as_string() == "assigned" ? "rule_assigned" : "rule_draw", l)}});
                if (g["documents"].as_bool(false))
                    t += "\n" + say("say_master_documents", l, {{"{t}", task_words(g["tasks"], l)}});
                long long k = 0;
                for (const json& teacher : m["teachers"].elements())
                    t += "\n   " + count(++k) + ". " + teacher_words(teacher["model"].as_string(), s["albireo_models"]);
            }
            t += "\n" + say("say_people", l, {{"{m}", count(m["members"].as_int(0))},
                {"{p}", count(m["pending_count"].as_int(static_cast<long long>(m["pending"].size())))}});
            // The last loss a round validated, which a round without one leaves to the rounds before.
            const json& last = m["last_rounds"];
            for (size_t k = last.size(); k > 0; --k)
                if (last[k - 1].contains("validated"))
                {
                    t += "\n" + say("say_last_loss", l,
                        {{"{l}", decimal(last[k - 1]["validated"].as_double(0), 4, l)}});
                    break;
                }
            const std::string trouble = m["create_error"].as_string().empty() ? m["last_error"].as_string() :
                m["create_error"].as_string();
            if (!trouble.empty())
                t += "\n" + say("say_trouble", l, {{"{e}", trouble}});
            return t + "\n" + distillation_text(s["distillation"], l);
        }

        // The teacher of a student that writes its dialogues: the task of the master, the teacher of this computer
        // as its own Albireo names it, and where the writing stands.
        std::string student_teacher_text(const json& st, language l)
        {
            const json& g = st["generation"];
            const json& te = st["teacher"];
            std::string languages;
            for (const json& code : g["languages"].elements())
                languages += (languages.empty() ? "" : ", ") + code.as_string();
            std::string t = "\n" + say("say_student_task", l, {{"{n}", count(g["dialogues"].as_int(0))},
                {"{l}", languages}});
            if (g["documents"].as_bool(false))
                t += "\n" + say("say_student_documents", l, {{"{t}", task_words(g["tasks"], l)}});
            const std::string name = te["name"].as_string().empty() ? te["model"].as_string() : te["name"].as_string();
            if (!name.empty())
                t += "\n" + say("say_student_teacher", l, {{"{t}", name}, {"{p}", or_dash(te["publisher"].as_string())},
                    {"{c}", or_dash(te["license"].as_string())}});
            const std::string state = te["state"].as_string();
            if (state == "generating" || state == "ready")
                t += "\n" + say("say_teacher_" + state, l, {{"{d}", count(te["dialogues"].as_int(0))}});
            else if (state == "unavailable")
                t += "\n" + say("say_teacher_unavailable", l, {{"{r}", text("reason_" + te["reason"].as_string(), l)}});
            else
                t += "\n" + text("say_teacher_waiting", l);
            return t;
        }

        // The subscription of this computer in a sentence, the last one that ended, and this computer as its master
        // sees it with what its last look for a session found.
        std::string student_text(const json& roles, language l)
        {
            std::string t;
            if (roles.contains("student"))
            {
                const json& st = roles["student"];
                const std::string title = st["title"].as_string();
                if (st["leaving"].as_bool(false) || st.contains("ending"))
                    t += say("say_leaving", l, {{"{t}", title}});
                else if (st["accepted"].as_bool(false))
                    t += say("say_member", l, {{"{t}", title}, {"{r}", count(st["round"].as_int(0))},
                        {"{d}", count(std::max<long long>(0, st["corpus_documents"].as_int(0)))}});
                else if (st["subscribed"].as_bool(false))
                    t += say("say_waiting", l, {{"{t}", title}});
                else
                    t += say("say_joined", l, {{"{t}", title}});
                if (st.contains("base_model"))
                    t += "\n" + say("say_student_adapters", l, {{"{b}", st["base_model"].as_string()}});
                if (st["teacher"].is_object())
                    t += student_teacher_text(st, l);
                if (!st["last_error"].as_string().empty() && st["accepted"].as_bool(false))
                    t += "\n" + say("say_trouble", l, {{"{e}", st["last_error"].as_string()}});
                t += "\n";
            }
            else
            {
                t = text("no_student", l) + "\n";
            }
            if (roles.contains("last_student"))
                t += say("say_last", l, {{"{t}", roles["last_student"]["title"].as_string()},
                    {"{e}", end_words(roles["last_student"]["end_reason"].as_string(), l)}}) + "\n";
            const json& computer = roles["role"]["computer"];
            if (computer.is_object())
            {
                t += say("say_computer", l, {{"{n}", or_dash(computer["name"].as_string())},
                    {"{f}", computer["fingerprint"].as_string().substr(0, 16)}}) + "\n";
                const std::string look = computer["look"].as_string();
                t += !computer["available"].as_bool(true) ? text("say_asked_only", l) : look.empty() ?
                    text("say_on_its_own_alone", l) : say("say_on_its_own", l, {{"{l}", look}});
                t += "\n";
            }
            return t;
        }

        // The loop as it stands, then the last actions of the roles, the newest first.
        std::string observation_text(const json& roles, language l)
        {
            std::string t;
            if (roles.contains("master"))
            {
                const json& m = roles["master"];
                t += say("observation_master", l, {{"{r}", count(m["rounds"].as_int(0))},
                    {"{n}", count(m["rounds_planned"].as_int(0))}, {"{m}", count(m["members"].as_int(0))},
                    {"{q}", count(m["queued"].as_int(0))}}) + "\n";
            }
            if (roles.contains("student"))
            {
                const json& st = roles["student"];
                const std::string round = count(st["round"].as_int(0));
                const std::string documents = count(st["corpus_documents"].as_int(0));
                t += (st.contains("local_loss") ? say("observation_student_loss", l, {{"{r}", round},
                    {"{l}", decimal(st["local_loss"].as_double(0), 4, l)}, {"{d}", documents}}) :
                    say("observation_student", l, {{"{r}", round}, {"{d}", documents}})) + "\n";
            }
            t += "\n";
            const json& events = roles["events"];
            for (size_t k = events.size(); k > 0; --k)
                t += events[k - 1].as_string() + "\n";
            return t;
        }
    }

    std::string reading(double v, const char* unit, language l)
    {
        if (!(v >= 0))
            return "-";
        return decimal(v, 1, l) + " " + unit;
    }

    std::string end_words(const std::string& reason, language l)
    {
        static const std::set<std::string> told = {"objective_reached", "excluded", "master_stopped", "student_left",
            "policy_changed", "privacy_budget", "converged", "time_limit", "moved", "inactive", "harmful_updates"};
        return told.count(reason) ? text("end_" + reason, l) : or_dash(reason);
    }

    std::string teacher_words(const std::string& model, const json& albireo_models)
    {
        for (const json& m : albireo_models.elements())
            if (m["id"].as_string() == model)
            {
                std::string w = m["name"].as_string().empty() ? model : m["name"].as_string();
                if (!m["publisher"].as_string().empty())
                    w += ", " + m["publisher"].as_string();
                if (!m["license"].as_string().empty())
                    w += ", " + m["license"].as_string();
                return w;
            }
        return model;
    }

    std::string task_words(const json& tasks, language l)
    {
        std::string w;
        for (const json& t : tasks.elements())
            w += (w.empty() ? "" : ", ") + text("task_" + t.as_string(), l);
        return w;
    }

    std::string distillation_text(const json& d, language l)
    {
        if (!d.is_object())
            return std::string();
        std::string t = "\n\n" + label("generation", l) + count(d["held"].as_int(0)) + " " + text("held", l) + ", " +
            count(d["generated"].as_int(0)) + " " + text("generated_count", l) + "\n";
        if (!d.contains("step"))
            return t;
        const std::string step = d["step"].as_string();
        static const std::vector<std::string> steps = {"preparing", "reading", "downloading", "loading", "generating",
            "done", "stopped", "failed"};
        t += "  " + (std::find(steps.begin(), steps.end(), step) != steps.end() ? text("step_" + step, l) : step);
        if (d["teacher"].as_int(0) > 0)
            t += ", " + text("teacher_rank", l) + " " + count(d["teacher"].as_int(0)) + " " + text("of", l) + " " +
                count(d["teachers"].as_int(0));
        if (step == "downloading" && d.contains("download_percent"))
            t += ", " + count(d["download_percent"].as_int(0)) + " %";
        t += "\n";
        const json& c = d["counts"];
        if (c.is_object())
            t += "  " + text("kept", l) + " " + count(c["kept"].as_int(0)) + " " + text("of", l) + " " +
                count(d["target"].as_int(0)) + ", " + text("questions", l) + " " + count(c["questions"].as_int(0)) +
                ", " + text("refused", l) + " " + c["rejected"].dump() + "\n";
        if (d.contains("error"))
            t += "  " + label("error_label", l) + d["error"].as_string() + "\n";
        return t;
    }

    std::string schema_line(const json& s, language l)
    {
        std::string line = s["schema"].as_string() + "   " + say("schema_version", l,
            {{"{n}", count(s["version"].as_int(1))}});
        if (s["default"].as_bool(false))
            line += "   (" + text("schema_default", l) + ")";
        if (s["ended"].as_bool(false) || s["closed"].as_bool(false))
            line += "   - " + end_words(s["end_reason"].as_string(), l);
        return line;
    }

    std::string pool_line(const pool_entry& e, language l)
    {
        std::string line = or_dash(e.name) + "   " + e.identity.substr(0, 16) + "   " + text("state_" + e.state, l);
        if (!e.session.empty())
            line += "   " + e.schema + " " + say("schema_version", l, {{"{n}", count(e.version)}});
        // In a distillation whose students write their dialogues: its teacher, and where its writing stands.
        if (e.teaches)
        {
            line += "   " + say("say_pool_teacher", l, {{"{t}", e.teacher < 0 ? text("teacher_draw", l) :
                count(e.teacher + 1)}});
            if (e.teacher_state == "generating" || e.teacher_state == "ready")
                line += " " + say("pool_teacher_" + e.teacher_state, l, {{"{d}", count(e.teacher_dialogues)}});
            else if (e.teacher_state == "unavailable")
                line += " " + say("pool_teacher_unavailable", l, {{"{r}", text("reason_" + e.teacher_reason, l)}});
        }
        // Its contribution (D31), once an iteration drew it: the score, and the iterations it stands on.
        if (e.drawn > 0)
            line += "   " + say("say_pool_contribution", l, {{"{s}", count(std::lround(100 * e.score))},
                {"{n}", count(e.drawn)}});
        if (e.same_name)
            line += "   (" + text("same_name", l) + ")";
        return line;
    }

    std::string page_text(page p, const json& s, const std::string& schema, language l)
    {
        if (!s.is_object() || !s.contains("compute"))
            return text("no_service", l);
        std::string t;
        if (p == page::state)
        {
            t = state_text(s, l);
        }
        else if (p == page::workspace)
        {
            t = label("folder", l) + s["workspace"].as_string() + "\n";
            t += label("budget", l) + reading(s["budget"].as_double(-1) / (1 << 30), "GiB", l) + "\n";
            t += label("reserve", l) + reading(s["reserve"].as_double(-1) / (1 << 30), "GiB", l) + "\n";
        }
        else if (p == page::resources)
        {
            for (const auto& kv : s["resources"].items())
                t += kv.first + ": " + kv.second.dump() + "\n";
        }
        else if (p == page::master || p == page::student || p == page::observation)
        {
            const json& roles = s["roles"];
            if (!roles.is_object())
                return text("roles_off", l) + (p == page::master ? distillation_text(s["distillation"], l) :
                    std::string());
            t = p == page::master ? master_text(s, schema, l) : p == page::student ? student_text(roles, l) :
                observation_text(roles, l);
        }
        else if (p == page::settings)
        {
            const json& r = s["relay"];
            t = label("relay_url", l) + r["url"].as_string() + "\n";
            t += label("grant", l) + (r["grant"].is_object() ? r["grant"].dump() : std::string("-")) + "\n";
            const json& roles = s["roles"];
            if (roles.is_object() && roles.contains("installations"))
                t += "\n" + heading("installation", l) + "\n  " + roles["installations"]["master"].as_string() + "\n";
            else
                t += "\n" + text("roles_off", l) + "\n";
        }
        else if (p == page::data)
        {
            // The policy of the computer, then what the inventory of the subscription found.
            for (const auto& kv : s["policy"].items())
                t += kv.first + ": " + kv.second.dump() + "\n";
            const json& roles = s["roles"];
            if (roles.is_object() && roles.contains("student"))
                t += "\n" + text("frozen", l) + "\n" + say(s["inventory_running"].as_bool(false) ? "corpus_running" :
                    "corpus_count", l, {{"{d}", count(roles["student"]["corpus_documents"].as_int(-1))}}) + "\n";
        }
        return t;
    }
}
}
}
