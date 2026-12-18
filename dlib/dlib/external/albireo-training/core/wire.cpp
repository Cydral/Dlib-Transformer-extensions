// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "wire.h"

#include "identity.h"

#include <algorithm>

#include "../../albireo/host/crypto.h"
#include "../common/version.h"
#include "policy.h"
#include "protection.h"

namespace albireo
{
namespace training
{

    namespace
    {
        void put_u32(std::string& out, uint32_t v)
        {
            for (int s = 24; s >= 0; s -= 8)
                out += static_cast<char>((v >> s) & 0xff);
        }

        void put_u16(std::string& out, uint32_t v)
        {
            out += static_cast<char>((v >> 8) & 0xff);
            out += static_cast<char>(v & 0xff);
        }

        uint32_t get_u32(const std::string& in, size_t at)
        {
            uint32_t v = 0;
            for (size_t i = 0; i < 4; ++i)
                v = (v << 8) | static_cast<unsigned char>(in[at + i]);
            return v;
        }

        uint32_t get_u16(const std::string& in, size_t at)
        {
            return (static_cast<uint32_t>(static_cast<unsigned char>(in[at])) << 8) |
                static_cast<unsigned char>(in[at + 1]);
        }

        const long long max_object_bytes = 2LL * 1024 * 1024 * 1024;

        // A key or a wrapped secret in base64, of at most max_bytes bytes once decoded.
        std::string base64_member(strict_object& o, const char* name, size_t max_bytes)
        {
            const std::string text = o.token(name, (max_bytes + 2) / 3 * 4, "+/=");
            const std::string raw = base64_decode(text);
            if (raw.empty() || raw.size() > max_bytes || base64_encode(raw) != text)
                throw schema_error(o.path() + "." + name + ": base64 expected");
            return raw;
        }

        void numbers_member(strict_object& o, const char* name, size_t max_count, double lo, double hi)
        {
            const json& a = o.array(name, max_count);
            for (const json& v : a.elements())
                if (!v.is_number() || !(v.as_double() >= lo && v.as_double() <= hi))
                    throw schema_error(o.path() + "." + name + ": numbers within their bounds expected");
        }

        void manifest_member(strict_object& o, const char* name)
        {
            object_manifest::from_json(o.raw(name), max_object_bytes, o.path() + "." + name);
        }

        // The ranks of members of a round of secure aggregation, in ascending order (core/secagg.h).
        void ranks_member(strict_object& o, const char* name)
        {
            const json& a = o.array(name, 255);
            long long previous = -1;
            for (const json& v : a.elements())
            {
                if (!v.is_integer() || v.as_int() <= previous || v.as_int() > 254)
                    throw schema_error(o.path() + "." + name + ": ranks in ascending order below 255 expected");
                previous = v.as_int();
            }
        }

        /*
            Pairs of a rank and a secret of secure aggregation in base64, at most 254 of them: the boxes of the
            shares (60 bytes each, the nonce, the share and its tag), the shares or the seeds a survivor
            reveals (32 bytes each).
        */
        void ranked_member(strict_object& o, const char* name, const char* rank, const char* value, size_t bytes)
        {
            const json& a = o.array(name, 254);
            long long previous = -1;
            size_t k = 0;
            for (const json& v : a.elements())
            {
                strict_object item(v, o.path() + "." + name + "[" + std::to_string(k++) + "]", 2);
                const long long r = item.integer(rank, 0, 254);
                if (r <= previous)
                    throw schema_error(item.path() + "." + rank + ": ranks in ascending order expected");
                previous = r;
                if (base64_member(item, value, bytes).size() != bytes)
                    throw schema_error(item.path() + "." + value + ": " + std::to_string(bytes) + " bytes expected");
                item.done();
            }
        }

        const std::vector<std::string>& objectives()
        {
            static const std::vector<std::string> v = { "foundation", "fine_tuning", "distillation_set",
                "distillation" };
            return v;
        }

        const std::vector<std::string>& end_reasons()
        {
            static const std::vector<std::string> v = { "objective_reached", "master_stopped", "role_changed",
                "uninstalled", "abandoned", "student_left", "policy_changed", "lease_expired", "excluded",
                "harmful_updates", "inactive", "privacy_budget", "out_of_sync", "target_reached", "converged",
                "diverged", "quorum_lost", "no_contributions", "time_limit", "moved" };
            return v;
        }

        const std::vector<std::string>& teacher_states()
        {
            static const std::vector<std::string> v = { "generating", "ready", "unavailable" };
            return v;
        }

        const std::vector<std::string>& generation_profiles()
        {
            static const std::vector<std::string> v = { "none", "cybersecurity", "medicine", "law", "finance" };
            return v;
        }

        const std::vector<std::string>& object_kinds()
        {
            static const std::vector<std::string> v = { "state", "delta", "curvature", "traces", "corpus",
                "tokenizer", "roster", "masked" };
            return v;
        }

        const long long big = 1000000000000000LL;

        void check_description(strict_object& b)
        {
            b.text("title", 120);
            const std::string objective = b.choice("objective", objectives());
            std::string architecture;
            {
                strict_object a = b.object("architecture", 4);
                architecture = a.token("id", 64);
                a.hex("fingerprint", 32);
                a.done();
            }
            /*
                A session of adapters fine-tunes a model of the catalogue of Albireo, which every student
                finds on its own computer by the digest of its bytes and its size: the description names
                it and the plan of its adapters, and the architecture it gives is "adapters", whose
                fingerprint is that of the layout of the plan. Its tokens are those of the container,
                which carries its own tokenizer: such a session gives none.
            */
            const bool low_rank = b.has("base_model") || b.has("adapters");
            if (low_rank)
            {
                if (objective != "fine_tuning" || architecture != "adapters")
                    throw schema_error("body.base_model: a session of adapters fine-tunes, on the architecture "
                        "\"adapters\"");
                if (b.has("tokenizer"))
                    throw schema_error("body.tokenizer: a session of adapters reads the tokenizer of its model");
                strict_object m = b.object("base_model", 8);
                m.token("id", 128, "-_.:");
                m.text("name", 128, std::string());
                m.hex("digest", 32);
                m.integer("bytes", 1, 1LL << 42);
                m.integer("vocabulary", 1, 1 << 24);
                m.done();
                strict_object a = b.object("adapters", 8);
                a.choice("method", {"lora", "dora"});
                a.integer("rank", 1, 256);
                a.number("alpha", 0, 4096);
                a.boolean("feed_forward");
                a.integer("max_width", 0, 1 << 20);
                // The exact aggregation, the rounds training the factors of the adapters in turn.
                if (a.has("alternate"))
                    a.boolean("alternate");
                // The layout of the plan on the container, block by block, which a student on the data of its
                // master subscribes with before its share reaches its worker: rows and columns of each matrix.
                const json& blocks = a.raw("blocks");
                if (!blocks.is_array() || blocks.size() == 0 || blocks.size() > 65536)
                    throw schema_error("body.adapters.blocks: 1 to 65536 blocks expected");
                long long values = 0;
                for (const json& block : blocks.elements())
                {
                    if (!block.is_array() || block.size() != 2)
                        throw schema_error("body.adapters.blocks: pairs of rows and columns expected");
                    const long long rows = block[0].as_int(0), cols = block[1].as_int(0);
                    if (!block[0].is_integer() || !block[1].is_integer() || rows < 1 || cols < 1 ||
                            rows > (1 << 20) || cols > (1 << 20))
                        throw schema_error("body.adapters.blocks: rows and columns from 1 to 2^20 expected");
                    values += rows * cols;
                    if (values > (1LL << 30))
                        throw schema_error("body.adapters.blocks: more values than a session carries");
                }
                a.done();
            }
            else if (architecture == "adapters")
                throw schema_error("body.architecture: the architecture \"adapters\" needs a model and a plan");
            {
                strict_object r = b.object("requirements", 8);
                r.integer("memory_mb", 0, 1 << 24);
                r.boolean("gpu");
                r.number("tokens_per_second", 0, 1e9);
                r.done();
            }
            const master_rules rules = master_rules::from_json(b.raw("rules"), "body.rules");
            // The data the master brings: the number of its shares and the size of the largest, so that a
            // computer whose policy takes less declines the session before it subscribes.
            if (b.has("data"))
            {
                if (!rules.master_data)
                    throw schema_error("body.data: data of a master whose rules bring none");
                strict_object d = b.object("data", 4);
                d.integer("shares", 1, 100000);
                d.integer("largest_mb", 0, 1 << 24);
                // Shares that hold dialogues with the probabilities of their teachers, unknown before 0.17.0.
                d.boolean("scores", false);
                d.done();
            }
            /*
                A distillation whose students write their dialogues with the teachers their master lists (D25),
                a fine tuning whose students write their examples so (D30), or a foundation whose students write
                texts on their documents and learn them beside their documents (D18): the rule that gives each
                student its teacher, the number of teachers of the list, whose models reach each member sealed for
                it alone, the dialogues or texts each student writes with each teacher it receives, their languages,
                the bound and the temperature of an answer, the tasks on passages, whether the students write
                examples on segments of their own documents, which its rules say as well, the answers a teacher
                writes for each question and a judge chooses among, whether the students keep the pairs of the
                answer chosen and of one set aside, whether the teachers give the probabilities of their answers
                (0.17.0), and for a foundation the share of the texts in what its students learn, which its rules
                give as well. Such a session brings no data of its master; its students read
                none of their documents unless they write examples or texts on them.
            */
            if (b.has("distillation"))
            {
                // A session of adapters is a fine tuning, whose students may write their examples so as well.
                const bool texts = rules.generated_share > 0;
                if ((objective != "distillation" && objective != "fine_tuning" && !(objective == "foundation" &&
                        texts)) || !rules.generated || (texts && objective != "foundation"))
                    throw schema_error("body.distillation: a distillation or a fine tuning whose rules have the "
                        "students write their dialogues, or a foundation whose rules have them write texts on their "
                        "documents");
                strict_object d = b.object("distillation", 15);
                d.choice("rule", {"draw", "assigned"});
                d.integer("teachers", 1, 8);
                d.integer("dialogues", 10, 100000);
                const std::vector<std::string> languages = d.choices("languages", dialogue_languages());
                if (languages.empty())
                    throw schema_error("body.distillation.languages: one language at least is expected");
                d.integer("max_answer_tokens", 32, 4096);
                d.number("temperature", 0, 2);
                const std::vector<std::string> tasks = d.has("tasks") ? d.choices("tasks", texts ? text_tasks() :
                    dialogue_tasks()) : std::vector<std::string>(1, texts ? "paraphrase" : "summary");
                if (tasks.empty())
                    throw schema_error("body.distillation.tasks: one task at least is expected");
                // A translation goes from one language of the session into another: alone, it needs two.
                if (tasks.size() == 1 && tasks[0] == "translation" && languages.size() < 2)
                    throw schema_error("body.distillation.tasks: a translation alone needs two languages");
                if (d.has("passage_chars"))
                    d.integer("passage_chars", 200, 8000);
                if (d.boolean("documents", false) != rules.generated_documents)
                    throw schema_error("body.distillation.documents: the rules of the session say whether its "
                        "students write examples on their documents");
                const long long samples = d.integer("samples", 1, 4, 1);
                if (d.boolean("preferences", false) && (samples < 2 || texts))
                    throw schema_error("body.distillation.preferences: the pairs of preference come from two answers "
                        "at least to a question of a dialogue");
                // The probabilities the teachers give the answers of dialogues, which adapters do not learn (0.17.0).
                if (d.boolean("probabilities", false) && (texts || b.has("adapters")))
                    throw schema_error("body.distillation.probabilities: the probabilities of the teachers go with "
                        "the answers of dialogues, which a session of adapters learns without them");
                if (d.boolean("texts", false) != texts)
                    throw schema_error("body.distillation.texts: the rules of the session say whether its students "
                        "learn texts beside their documents");
                if (texts && d.number("share", 0.05, 0.5) != rules.generated_share)
                    throw schema_error("body.distillation.share: the share the rules of the session give");
                d.done();
            }
            else if (rules.generated)
                throw schema_error("body.rules.generated: a session whose students write their dialogues describes "
                    "its distillation");
            // The tokenizer of the session, which each member receives beside the state: its SHA-256 and size.
            if (b.has("tokenizer"))
            {
                strict_object k = b.object("tokenizer", 4);
                k.hex("digest", 32);
                k.integer("bytes", 1, max_session_tokenizer_bytes);
                k.done();
            }
            {
                strict_object q = b.object("quorum", 4);
                q.integer("min_students", 1, 100000);
                q.integer("round_seconds", 60, 30LL * 86400);
                q.done();
            }
            b.integer("inner_steps", 1, 1000000);
            // What a student needs of the settings of the session (session_settings of round.h): the codecs,
            // the clipping norm, the pace of the curvature and the step lengths the students evaluate.
            if (b.has("training"))
            {
                strict_object t = b.object("training", 12);
                for (const char* name : { "uplink", "downlink" })
                {
                    strict_object c = t.object(name, 4);
                    c.number("keep_fraction", 1e-9, 1);
                    const long long bits = c.integer("bits", 4, 32);
                    if (bits != 4 && bits != 8 && bits != 32)
                        throw schema_error(std::string("body.training.") + name + ".bits: 4, 8 or 32 expected");
                    c.done();
                }
                t.number("clip_norm", 0, 1e9);
                // The norm that follows the updates: the quantile it aims at, its step and the noise of
                // the answers; absent, the norm of the session stays where its master set it.
                if (t.has("clip_quantile"))
                {
                    t.number("clip_quantile", 0, 1);
                    t.number("clip_step", 1e-6, 1);
                    t.number("clip_noise", 0, 100);
                }
                t.integer("curvature_every", 1, 1000000);
                numbers_member(t, "steps", 8, 0, 1000);
                // The secure aggregation of the updates, the time of each of its stages after the training and
                // the largest noise multiplier a member may declare.
                if (t.has("secure"))
                {
                    strict_object sa = t.object("secure", 3);
                    sa.integer("stage_seconds", 120, 86400);
                    sa.number("noise_limit", 0, 100);
                    sa.done();
                }
                // The synchronization by fragments (0.16.0): their number and the share of its own values a member
                // keeps as it merges a fragment.
                if (t.has("fragments"))
                {
                    strict_object f = t.object("fragments", 3);
                    f.integer("count", 2, 64);
                    f.number("mixing", 0, 1);
                    f.done();
                }
                t.done();
            }
            // The conditions that end the session (stop_conditions of round.h).
            if (b.has("stop"))
            {
                strict_object c = b.object("stop", 16);
                c.integer("max_rounds", 0, 1000000000, 0);
                c.number("max_days", 0, 3650, 0);
                c.integer("max_local_steps", 0, 1LL << 50, 0);
                c.integer("max_tokens", 0, 1LL << 60, 0);
                c.number("tokens_per_step", 0, 1e9, 0);
                c.number("target_loss", 0, 1e6, 0);
                c.number("plateau_fraction", 0, 1, 0);
                c.integer("plateau_rounds", 0, 100000, 0);
                c.integer("rejected_rounds", 0, 100000, 0);
                c.number("divergence_fraction", 0, 1000, 0);
                c.integer("divergence_rounds", 0, 100000, 0);
                c.number("empty_days", 0, 3650, 0);
                c.number("quorum_days", 0, 3650, 0);
                c.done();
            }
            {
                strict_object k = b.object("keys", 4);
                base64_member(k, "sign", 256);
                base64_member(k, "agree", 256);
                k.done();
            }
            /*
                The identity of the master, which binds the keys of this session to the fingerprint a
                student pinned when it was installed: its public key, and its signature over the session
                and those keys. A description that carries no identity is one no student takes up.
            */
            {
                strict_object i = b.object("identity", 4);
                base64_member(i, "key", 512);
                base64_member(i, "signature", 128);
                i.done();
            }
            /*
                The schema of the pool the session runs: its name, whether it is the default one, the version of
                its rules, the session of its first version and, once its master asked for one, the number of the
                resets of the datasets its students keep (D15), which a description of an earlier release lacks.
            */
            if (b.has("schema"))
            {
                strict_object s = b.object("schema", 5);
                s.text("name", 120);
                s.boolean("default");
                s.integer("version", 1, 1000000);
                s.hex("lineage", 16);
                s.integer("data_epoch", 1, 1000000, 0);
                s.done();
            }
            if (b.has("generation"))
            {
                strict_object g = b.object("generation", 4);
                g.choice("profile", generation_profiles());
                g.text("instructions", 1000, std::string());
                g.done();
            }
            if (b.has("terms"))
            {
                const json& t = b.raw("terms");
                if (!t.is_string() || t.as_string().size() > 4096 || !clean_text(t.as_string(), true))
                    throw schema_error("body.terms: text of at most 4096 bytes expected");
            }
        }
    }

    const std::vector<std::string>& dialogue_languages()
    {
        static const std::vector<std::string> v = {"en", "fr", "de", "es", "it"};
        return v;
    }

    const std::vector<std::string>& dialogue_tasks()
    {
        static const std::vector<std::string> v = {"summary", "explanation", "questions", "translation", "tool_calls",
            "paraphrase", "continuation", "expansion", "instructions", "conversation"};
        return v;
    }

    const std::vector<std::string>& text_tasks()
    {
        static const std::vector<std::string> v = {"translation", "paraphrase", "continuation", "expansion"};
        return v;
    }

    const std::vector<std::string>& teacher_unavailable_reasons()
    {
        static const std::vector<std::string> v = { "albireo", "license", "space", "teacher", "policy", "busy",
            "failed" };
        return v;
    }

    const std::vector<std::string>& managed_deviation_names()
    {
        static const std::vector<std::string> v = [] {
            std::vector<std::string> out;
            const json policy = local_policy().to_json(), resources = resource_settings().to_json();
            for (const auto& kv : policy.items())
                out.push_back("policy." + kv.first);
            out.push_back("folders");
            for (const auto& kv : resources.items())
                if (kv.first != "enabled")
                    out.push_back("resources." + kv.first);
            out.push_back("collection");
            out.push_back("available");
            return out;
        }();
        return v;
    }

    bool managed_report_form(const json& state)
    {
        json report = json::object();
        report["tokens"] = 0;
        report["seconds"] = 0.0;
        report["pauses"] = 0;
        report["epsilon"] = 0.0;
        report["managed"] = state;
        try
        {
            check_body("report", report);
            return true;
        }
        catch (const schema_error&)
        {
            return false;
        }
    }

    std::string drawn_teacher(const json& body, const std::string& key_id)
    {
        if (!body.is_object())
            return std::string();
        const json& teachers = body["teachers"];
        if (teachers.size() == 0)
            return std::string();
        if (teachers.size() == 1)
            return teachers[0]["model"].as_string();
        double total = 0;
        for (const json& t : teachers.elements())
            total += t["weight"].as_double();
        // 53 bits of a hash of the key and of the revision, a number of [0, 1) that neither side chooses.
        const std::string h = sha256("albireo-training teacher\n" + key_id + "\n" +
            std::to_string(body["revision"].as_int()));
        unsigned long long bits = 0;
        for (size_t i = 0; i < 7; ++i)
            bits = (bits << 8) | static_cast<unsigned char>(h[i]);
        const double u = static_cast<double>(bits >> 3) / 9007199254740992.0;
        double below = 0;
        for (const json& t : teachers.elements())
        {
            below += t["weight"].as_double() / total;
            if (u < below)
                return t["model"].as_string();
        }
        return teachers[teachers.size() - 1]["model"].as_string();
    }

    bool known_message_type(const std::string& type, sender_role& role)
    {
        static const std::vector<std::string> master = { "description", "acceptance", "exclusion", "epoch", "round",
            "decision", "state", "data", "lease", "close", "dissolve", "secure_inbox", "secure_unmask", "teacher",
            "idle", "managed" };
        static const std::vector<std::string> student = { "subscribe", "update", "evaluation", "report",
            "unsubscribe", "resync", "secure_boxes", "secure_input", "secure_reveal" };
        for (const std::string& t : master)
            if (t == type) { role = sender_role::master; return true; }
        for (const std::string& t : student)
            if (t == type) { role = sender_role::student; return true; }
        return false;
    }

    void check_body(const std::string& type, const json& body)
    {
        strict_object b(body, "body", 32);
        if (type == "description")
            check_description(b);
        else if (type == "acceptance")
        {
            // The content key of the epoch, and the position of the box of all from which to read.
            b.hex("student", 16);
            b.integer("epoch", 0, 1000000000);
            base64_member(b, "key", 512);
            if (b.has("after"))
                b.integer("after", 0, 1LL << 62);
        }
        else if (type == "exclusion")
        {
            b.hex("student", 16);
            const std::string reason = b.choice("reason", end_reasons());
            // The member is asked to leave with what it computed: its update of the round under way goes first.
            if (b.has("results"))
                b.boolean("results");
            // A move names the session of the pool its computer joins next, and only a move does.
            if (reason == "moved")
                b.hex("to", 16);
        }
        else if (type == "managed")
        {
            /*
                The configuration of the students of a master (0.14.0), sealed for the member it names: its revision,
                which grows with each change, and the configuration, whose schema bounds every value
                (managed_configuration::from_json()).
            */
            b.hex("student", 16);
            b.integer("revision", 1, 1LL << 53);
            managed_configuration::from_json(b.raw("configuration"), "body.configuration");
        }
        else if (type == "teacher")
        {
            /*
                The teachers of a distillation whose students write their dialogues (D25), sealed for the member
                it names: the revision of what its master decided, the rule of the session, and the teachers the
                member draws from, or the one its master assigned it, each a model of Albireo and its weight.
            */
            b.hex("student", 16);
            b.integer("revision", 1, 1LL << 53);
            b.choice("rule", {"draw", "assigned"});
            const json& teachers = b.array("teachers", 8);
            if (teachers.size() == 0)
                throw schema_error("body.teachers: one teacher at least is expected");
            std::vector<std::string> models;
            for (size_t i = 0; i < teachers.size(); ++i)
            {
                strict_object t(teachers[i], "body.teachers[" + std::to_string(i) + "]", 2);
                const std::string model = t.token("model", 128, "-_.");
                t.number("weight", 0.01, 100);
                t.done();
                // An identifier that opens with a letter or a digit, given once: never a "." or ".." that a path
                // of the local interface of Albireo would read otherwise.
                const bool opens = !model.empty() && ((model[0] >= 'a' && model[0] <= 'z') ||
                    (model[0] >= 'A' && model[0] <= 'Z') || (model[0] >= '0' && model[0] <= '9'));
                if (!opens || std::find(models.begin(), models.end(), model) != models.end())
                    throw schema_error("body.teachers: a model of Albireo given once each is expected");
                models.push_back(model);
            }
        }
        else if (type == "epoch")
        {
            // The content key of the next epoch, in the box of the member it is for.
            b.integer("epoch", 0, 1000000000);
            const json& keys = b.array("keys", 1);
            for (size_t i = 0; i < keys.size(); ++i)
            {
                strict_object k(keys[i], "body.keys[" + std::to_string(i) + "]", 4);
                k.hex("student", 16);
                base64_member(k, "key", 512);
                k.done();
            }
        }
        else if (type == "round")
        {
            // Without a direction, the command to train; with one, the step lengths to evaluate.
            b.integer("round", 0, 1000000000);
            b.hex("digest", 8);
            b.integer("inner_steps", 1, 1000000);
            b.integer("deadline", 0, 1LL << 40);
            // The clipping norm of the round, in a session whose norm follows its updates.
            if (b.has("clip_norm"))
                b.number("clip_norm", 1e-9, 1e9);
            if (b.has("direction"))
            {
                manifest_member(b, "direction");
                numbers_member(b, "steps", 8, 0, 1000);
                b.number("trust", 0, 1000);
            }
            // The cohort of the round, when it draws part of the members: the seed of the draw and the
            // bound of the ranks drawn (53 bits); the pause between two polls of a member.
            if (b.has("cohort"))
            {
                strict_object c = b.object("cohort", 4);
                c.hex("seed", 8);
                c.integer("below", 0, 1LL << 53);
                c.done();
            }
            if (b.has("poll"))
                b.integer("poll", 10, 86400);
            // The factor of the adapters a round trains, in a session that aggregates them exactly.
            if (b.has("group"))
                b.integer("group", 0, 255);
            // The fragment a round synchronizes, in a session by fragments (0.16.0).
            if (b.has("fragment"))
                b.integer("fragment", 0, 63);
            // A round of secure aggregation: its roster, the seed of its graph and of its coordinates, the
            // coordinates every member sends, one in stride from offset, and the bound of the values encoded.
            if (b.has("secure"))
            {
                strict_object sa = b.object("secure", 8);
                manifest_member(sa, "roster");
                sa.hex("seed", 16);
                sa.integer("stride", 1, 1LL << 30);
                sa.integer("offset", 0, 1LL << 30);
                sa.number("bound", 1e-6, 1e9);
                sa.done();
            }
        }
        else if (type == "decision")
        {
            // The step applied, 0 when the round is rejected, and the digest of the state reached.
            b.integer("round", 0, 1000000000);
            b.boolean("accepted");
            b.number("step", 0, 1000);
            b.number("trust", 0, 1000);
            b.hex("digest", 8);
            if (b.has("direction"))
                manifest_member(b, "direction");
        }
        else if (type == "state")
        {
            b.integer("round", 0, 1000000000);
            b.hex("digest", 8);
            manifest_member(b, "object");
            // The tokenizer of the session beside the state, and its SHA-256.
            if (b.has("tokenizer"))
            {
                manifest_member(b, "tokenizer");
                b.hex("tokenizer_digest", 32);
            }
        }
        else if (type == "data")
        {
            // The share of the data of the master a member receives, and its key wrapped for that member.
            b.hex("student", 16);
            b.integer("share", 0, 100000);
            b.hex("digest", 32);
            manifest_member(b, "object");
            base64_member(b, "key", 512);
        }
        else if (type == "lease")
        {
            b.integer("until", 0, 1LL << 40);
        }
        else if (type == "idle")
        {
            // No round opens for a while (0.10.0): the pause between two polls of a member until the next round,
            // and why the session waits.
            b.integer("poll", 10, 3600);
            b.choice("reason", std::vector<std::string>{"paused", "quorum", "room"});
        }
        else if (type == "close" || type == "dissolve" || type == "unsubscribe")
        {
            b.choice("reason", end_reasons());
        }
        else if (type == "subscribe")
        {
            base64_member(b, "sign", 256);
            base64_member(b, "agree", 256);
            {
                // The durable identity of the computer, its signature over the keys of the subscription, and the
                // name its administrator gives the computer.
                strict_object i = b.object("identity", 4);
                base64_member(i, "key", 256);
                base64_member(i, "signature", 256);
                i.text("name", 64);
                i.done();
            }
            {
                strict_object h = b.object("hardware", 8);
                h.integer("memory_mb", 0, 1 << 24);
                h.integer("gpu_mb", 0, 1 << 24);
                h.number("tokens_per_second", 0, 1e9);
                h.done();
            }
            {
                strict_object v = b.object("volumes", 4);
                v.integer("documents", 0, big);
                v.integer("tokens", 0, big);
                v.done();
            }
        }
        else if (type == "update")
        {
            b.integer("round", 0, 1000000000);
            b.hex("digest", 8);
            // A student on the documents of its computer sends neither weight, loss nor curvature.
            if (b.has("weight"))
                b.number("weight", 0, 1e15);
            if (b.has("loss"))
                b.number("loss", 0, 1e30);
            // Whether the update stayed under the clipping norm, noised on the documents of a computer.
            if (b.has("under"))
                b.number("under", -4, 5);
            manifest_member(b, "delta");
            if (b.has("curvature"))
                manifest_member(b, "curvature");
        }
        else if (type == "evaluation")
        {
            // The losses of the candidates on the data of the master, or a vote for one of them.
            b.integer("round", 0, 1000000000);
            if (b.has("vote"))
                b.integer("vote", 0, 8);
            else
                numbers_member(b, "losses", 9, 0, 1e30);
        }
        else if (type == "report")
        {
            b.integer("tokens", 0, big);
            b.number("seconds", 0, 1e12);
            b.integer("pauses", 0, big);
            b.number("epsilon", 0, 1e6);
            if (b.has("storage"))
                b.choice("storage", std::vector<std::string>{"ok", "low", "full"});
            /*
                Where the generation of the dialogues of a distillation stands on the computer of the member
                (D25): writing, done, or stopped for a reason when the teacher cannot serve, with the dialogues
                it holds rounded down to a power of two. Never the model of the teacher.
            */
            if (b.has("teacher"))
            {
                strict_object t = b.object("teacher", 4);
                const std::string state = t.choice("state", teacher_states());
                if (state == "unavailable")
                    t.choice("reason", teacher_unavailable_reasons());
                const long long dialogues = t.integer("dialogues", 0, 1LL << 40);
                if (dialogues & (dialogues - 1))
                    throw schema_error("body.teacher.dialogues: a power of two or zero is expected");
                t.done();
            }
            /*
                Where the configuration its master gives the students stands on the computer of the member (0.14.0):
                whether it follows it, the last revision it applied, the names of what it holds otherwise, the ranks
                of the folders read of that configuration that read nothing there, and whether its import folder
                does. Never a path, a value or a name of the computer.
            */
            if (b.has("managed"))
            {
                strict_object m = b.object("managed", 5);
                m.boolean("follow");
                m.integer("revision", 0, 1LL << 53);
                const json& names = m.array("deviations", 64);
                for (size_t i = 0; i < names.size(); ++i)
                {
                    const std::vector<std::string>& known = managed_deviation_names();
                    if (!names[i].is_string() ||
                            std::find(known.begin(), known.end(), names[i].as_string()) == known.end())
                        throw schema_error("body.managed.deviations[" + std::to_string(i) + "]: a name of the "
                            "configuration expected");
                }
                const json& ranks = m.array("unread", 64);
                for (size_t i = 0; i < ranks.size(); ++i)
                    if (!ranks[i].is_number() || ranks[i].as_double() < 0 || ranks[i].as_double() > 63 ||
                            ranks[i].as_double() != static_cast<double>(ranks[i].as_int()))
                        throw schema_error("body.managed.unread[" + std::to_string(i) + "]: a rank of a folder "
                            "expected");
                m.boolean("import_unread");
                m.done();
            }
        }
        else if (type == "resync")
        {
            b.integer("round", 0, 1000000000);
        }
        else if (type == "secure_boxes")
        {
            // The shares of the self seed of a member, sealed for its neighbours, the commitment to that seed and
            // those to the seeds of its pairs, for the attempt of the round (its seed).
            b.integer("round", 0, 1000000000);
            b.hex("attempt", 16);
            ranked_member(b, "boxes", "to", "box", 60);
            if (base64_member(b, "commit", 32).size() != 32)
                throw schema_error(b.path() + ".commit: 32 bytes expected");
            ranked_member(b, "pairs", "with", "commit", 32);
        }
        else if (type == "secure_inbox")
        {
            // The members whose boxes came, and the boxes of the neighbours of the recipient among them.
            b.integer("round", 0, 1000000000);
            b.hex("attempt", 16);
            ranks_member(b, "members");
            ranked_member(b, "boxes", "from", "box", 60);
        }
        else if (type == "secure_input")
        {
            // The masked input, the neighbours whose boxes did not open, and the noise multiplier of the release.
            b.integer("round", 0, 1000000000);
            b.hex("attempt", 16);
            b.hex("digest", 8);
            manifest_member(b, "input");
            ranks_member(b, "complaints");
            b.number("noise", 0, 100);
        }
        else if (type == "secure_unmask")
        {
            b.integer("round", 0, 1000000000);
            b.hex("attempt", 16);
            ranks_member(b, "survivors");
            ranks_member(b, "dropped");
        }
        else if (type == "secure_reveal")
        {
            // The keys of the boxes of the surviving neighbours, the seeds of the pairs with the dropped.
            b.integer("round", 0, 1000000000);
            b.hex("attempt", 16);
            ranked_member(b, "keys", "of", "key", 32);
            ranked_member(b, "seeds", "with", "seed", 32);
        }
        else
            throw schema_error("unknown type of message: " + type);
        b.done();
    }

    namespace
    {
        json envelope_json(const envelope& e)
        {
            json o = json::object();
            o["v"] = ALBIREO_TRAINING_PROTOCOL;
            o["session"] = e.session;
            o["type"] = e.type;
            o["epoch"] = e.epoch;
            o["seq"] = e.seq;
            o["from"] = e.from;
            o["to"] = e.to;
            o["time"] = e.time;
            o["body"] = e.body;
            return o;
        }

        envelope read_envelope(const json& value)
        {
            strict_object o(value, "", 16);
            if (o.integer("v", 0, 1000) != ALBIREO_TRAINING_PROTOCOL)
                throw schema_error("v: version of the protocol not supported");
            envelope e;
            e.session = o.hex("session", 16);
            sender_role role;
            e.type = o.token("type", 32, "_");
            if (!known_message_type(e.type, role))
                throw schema_error("type: unknown type of message");
            e.epoch = o.integer("epoch", 0, 1000000000);
            e.seq = o.integer("seq", 1, 1LL << 50);
            e.from = o.hex("from", 16);
            e.to = o.has("to") && value["to"].as_string() == "*" ? o.text("to", 1) : o.hex("to", 16);
            e.time = o.integer("time", 0, 1LL << 40);
            e.body = o.raw("body");
            o.done();
            check_body(e.type, e.body);
            return e;
        }
    }

    std::string sign_envelope(const envelope& e, const key_pair& signer)
    {
        check_body(e.type, e.body);
        envelope copy = e;
        copy.from = signer.key_id();
        const std::string text = envelope_json(copy).dump();
        if (text.size() > max_message_bytes)
            throw schema_error("message of more than " + std::to_string(max_message_bytes) + " bytes");
        // The envelope as it is read back must be the one signed.
        read_envelope(parse_canonical(text, max_message_bytes, 12, 1 << 20));
        const std::string sig = signer.sign(text);
        std::string out = "ATS1";
        put_u32(out, static_cast<uint32_t>(text.size()));
        out += text;
        put_u16(out, static_cast<uint32_t>(sig.size()));
        out += sig;
        return out;
    }

    namespace
    {
        bool split_signed(const std::string& blob, std::string& text, std::string& sig)
        {
            if (blob.size() < 10 || blob.compare(0, 4, "ATS1") != 0)
                return false;
            const size_t n = get_u32(blob, 4);
            if (n > max_message_bytes || blob.size() < 8 + n + 2)
                return false;
            const size_t s = get_u16(blob, 8 + n);
            if (s == 0 || blob.size() != 8 + n + 2 + s)
                return false;
            text = blob.substr(8, n);
            sig = blob.substr(8 + n + 2, s);
            return true;
        }
    }

    std::string signer_of(const std::string& signed_blob)
    {
        std::string text, sig;
        if (!split_signed(signed_blob, text, sig))
            return std::string();
        json v;
        if (!json::parse(text, v, nullptr, 12, 1 << 20))
            return std::string();
        const std::string from = v["from"].as_string();
        return from.size() == 32 ? from : std::string();
    }

    std::string verified_text(const std::string& signed_blob, const std::string& signer_public_der)
    {
        std::string text, sig;
        if (!split_signed(signed_blob, text, sig))
            throw schema_error("malformed signed message");
        if (!verify(signer_public_der, text, sig))
            throw schema_error("signature not valid");
        return text;
    }

    envelope read_signed(const std::string& text, const std::string& signer_public_der, bool* other_version)
    {
        if (other_version)
        {
            /*
                Read loosely, before any check: a text out of form, or without the version of the protocol that every
                program writes as an integer, is no text of another version.
            */
            json loose;
            sender_role role;
            *other_version = json::parse(text, loose, nullptr, 12, 1 << 20) && loose.is_object() &&
                loose["v"].is_integer() && (loose["v"].as_int() != ALBIREO_TRAINING_PROTOCOL ||
                (loose["type"].is_string() && !known_message_type(loose["type"].as_string(), role)));
        }
        envelope e = read_envelope(parse_canonical(text, max_message_bytes, 12, 1 << 20));
        if (e.from != key_id_of(signer_public_der))
            throw schema_error("message signed by another key than its sender");
        return e;
    }

    envelope open_signed(const std::string& signed_blob, const std::string& signer_public_der)
    {
        return read_signed(verified_text(signed_blob, signer_public_der), signer_public_der, nullptr);
    }

    namespace
    {
        // The public key that a member of the body names, read before any check of the signature,
        // when it is the key the envelope names as its sender; empty otherwise.
        std::string self_named_key(const std::string& signed_blob, const std::string& type,
            const std::function<const json&(const json&)>& member)
        {
            std::string text, sig;
            if (!split_signed(signed_blob, text, sig))
                return std::string();
            json v;
            if (!json::parse(text, v, nullptr, 12, 1 << 20) || v["type"].as_string() != type)
                return std::string();
            const json& k = member(v["body"]);
            if (!k.is_string() || k.as_string().size() > 400)
                return std::string();
            const std::string der = base64_decode(k.as_string());
            if (der.empty() || der.size() > 256 || key_id_of(der) != v["from"].as_string())
                return std::string();
            return der;
        }
    }

    std::string subscription_key_of(const std::string& signed_blob)
    {
        return self_named_key(signed_blob, "subscribe", [](const json& body) -> const json& { return body["sign"]; });
    }

    std::string description_attestation(const std::string& session, const std::string& sign_der,
        const std::string& agree_der)
    {
        return "albireo-training session\n" + session + "\n" + base64_encode(sign_der) + "\n" +
            base64_encode(agree_der);
    }

    std::string subscription_attestation(const std::string& session, const std::string& sign_der,
        const std::string& agree_der)
    {
        return "albireo-training subscription\n" + session + "\n" + base64_encode(sign_der) + "\n" +
            base64_encode(agree_der);
    }

    envelope open_description(const std::string& stored, const std::string& session,
        const identity_state& identity)
    {
        if (stored.size() > max_message_bytes + 512)
            throw schema_error("description of more than its bound");
        const std::string der = self_named_key(stored, "description",
            [](const json& body) -> const json& { return body["keys"]["sign"]; });
        if (der.empty())
            throw schema_error("description without the key that signs it");
        envelope e = open_signed(stored, der);
        if (e.type != "description")
            throw schema_error("not a description");
        if (e.session != session)
            throw schema_error("description of another session");
        /*
            The identity of the master: the key the description carries is the one the student pinned,
            or the one a chain of successions led to from it, and it signed the keys of this session.
            Without this a description proves only that its signer holds the key it names, which any
            host that can write to the relay could do.
        */
        const json& named = e.body["identity"];
        const std::string identity_der = base64_decode(named["key"].as_string());
        const std::string signature = base64_decode(named["signature"].as_string());
        const std::string agree_der = base64_decode(e.body["keys"]["agree"].as_string());
        if (!signed_by_identity(identity, identity_der,
                description_attestation(session, der, agree_der), signature))
            throw schema_error("description of a master other than the one this computer holds");
        return e;
    }

    std::string seal_for_session(const std::string& signed_blob, const std::string& session, long long epoch,
        const std::string& content_key)
    {
        const std::string nonce = random_bytes(12);
        std::string out = "ATE1";
        put_u32(out, static_cast<uint32_t>(epoch));
        out += nonce;
        out += aead_seal(content_key, nonce, "ATE1\n" + session + "\n" + std::to_string(epoch), signed_blob);
        return out;
    }

    std::string open_for_session(const std::string& sealed, const std::string& session,
        const std::function<std::string(long long)>& key_of_epoch, long long& epoch)
    {
        if (sealed.size() < 4 + 4 + 12 + 16 || sealed.compare(0, 4, "ATE1") != 0 ||
            sealed.size() > max_message_bytes + 512)
            throw schema_error("malformed sealed message");
        epoch = get_u32(sealed, 4);
        const std::string key = key_of_epoch(epoch);
        std::string plain;
        if (key.size() != 32 || !aead_open(key, sealed.substr(8, 12), "ATE1\n" + session + "\n" +
                std::to_string(epoch), sealed.substr(20), plain))
            throw schema_error("sealed message that the keys of the session do not open");
        return plain;
    }

    std::string seal_for_key(const std::string& signed_blob, const std::string& recipient_public_der,
        const std::string& session)
    {
        return "ATK1" + wrap_for(recipient_public_der, signed_blob, "message\n" + session);
    }

    std::string open_for_key(const std::string& sealed, const key_pair& recipient, const std::string& session)
    {
        std::string plain;
        if (sealed.size() < 4 || sealed.compare(0, 4, "ATK1") != 0 || sealed.size() > max_message_bytes + 1024 ||
            !unwrap_with(recipient, sealed.substr(4), "message\n" + session, plain))
            throw schema_error("sealed message that this key does not open");
        return plain;
    }

    json object_manifest::to_json() const
    {
        json o = json::object();
        o["object_id"] = object_id;
        o["kind"] = kind;
        o["size"] = size;
        o["chunk_size"] = chunk_size;
        json c = json::array();
        for (const std::string& h : chunks)
            c.push_back(h);
        o["chunks"] = c;
        if (!wrapped_key.empty())
            o["key"] = wrapped_key;
        return o;
    }

    object_manifest object_manifest::from_json(const json& value, long long max_size, const std::string& path)
    {
        strict_object o(value, path, 8);
        object_manifest m;
        m.object_id = o.hex("object_id", 16);
        m.kind = o.choice("kind", object_kinds());
        m.size = o.integer("size", 0, max_size);
        m.chunk_size = o.integer("chunk_size", 1, static_cast<long long>(max_chunk_bytes));
        const long long count = m.size == 0 ? 1 : (m.size + m.chunk_size - 1) / m.chunk_size;
        if (count > 1000000)
            throw schema_error(path + ": too many chunks");
        const json& c = o.array("chunks", static_cast<size_t>(count));
        if (static_cast<long long>(c.size()) != count)
            throw schema_error(path + ".chunks: " + std::to_string(count) + " chunks expected");
        for (size_t i = 0; i < c.size(); ++i)
        {
            const std::string& h = c[i].as_string();
            bool ok = c[i].is_string() && h.size() == 64;
            for (char ch : h)
                ok = ok && ((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'));
            if (!ok)
                throw schema_error(path + ".chunks[" + std::to_string(i) + "]: SHA-256 expected");
            m.chunks.push_back(h);
        }
        if (o.has("key"))
            m.wrapped_key = o.token("key", 1024, "+/=");
        o.done();
        return m;
    }

    std::string object_key_for(const std::string& content_key, const std::string& object_id)
    {
        return hkdf_sha256(content_key, from_hex(object_id), "albireo-training object", 32);
    }

    namespace
    {
        std::string chunk_nonce(size_t i)
        {
            std::string n(8, '\0');
            put_u32(n, static_cast<uint32_t>(i));
            return n;
        }

        std::string chunk_aad(const std::string& id, size_t i, size_t count, long long size)
        {
            return "ATO1\n" + id + "\n" + std::to_string(i) + "\n" + std::to_string(count) + "\n" +
                std::to_string(size);
        }
    }

    sealed_object seal_object(const std::string& data, const std::string& kind, const std::string& object_id,
        const std::string& key, size_t chunk_size)
    {
        if (chunk_size == 0 || chunk_size > max_chunk_bytes)
            throw schema_error("chunk size out of its bounds");
        sealed_object s;
        s.manifest.object_id = object_id;
        s.manifest.kind = kind;
        s.manifest.size = static_cast<long long>(data.size());
        s.manifest.chunk_size = static_cast<long long>(chunk_size);
        const size_t count = data.empty() ? 1 : (data.size() + chunk_size - 1) / chunk_size;
        for (size_t i = 0; i < count; ++i)
        {
            const std::string part = data.substr(i * chunk_size, chunk_size);
            const std::string sealed = aead_seal(key, chunk_nonce(i),
                chunk_aad(object_id, i, count, s.manifest.size), part);
            s.manifest.chunks.push_back(to_hex(sha256(sealed)));
            s.chunks.push_back(sealed);
        }
        return s;
    }

    std::string open_object(const object_manifest& m, const std::vector<std::string>& chunks, const std::string& key)
    {
        if (chunks.size() != m.chunks.size())
            throw schema_error("object: chunks missing");
        // Nothing is reserved beyond what the chunks received can hold.
        size_t received = 0;
        for (const auto& c : chunks)
            received += c.size();
        if (received > static_cast<size_t>(m.size) + 16 * chunks.size())
            throw schema_error("object: chunks larger than the size of the manifest");
        std::string out;
        out.reserve(std::min(received, static_cast<size_t>(m.size)));
        for (size_t i = 0; i < chunks.size(); ++i)
        {
            if (chunks[i].size() > static_cast<size_t>(m.chunk_size) + 16 || to_hex(sha256(chunks[i])) != m.chunks[i])
                throw schema_error("object: chunk " + std::to_string(i) + " differs from its manifest");
            std::string part;
            if (!aead_open(key, chunk_nonce(i), chunk_aad(m.object_id, i, chunks.size(), m.size), chunks[i], part))
                throw schema_error("object: chunk " + std::to_string(i) + " that the key does not open");
            const bool last = i + 1 == chunks.size();
            if ((!last && static_cast<long long>(part.size()) != m.chunk_size) ||
                static_cast<long long>(out.size() + part.size()) > m.size)
                throw schema_error("object: chunk " + std::to_string(i) + " of an unexpected size");
            out += part;
        }
        if (static_cast<long long>(out.size()) != m.size)
            throw schema_error("object: size differs from its manifest");
        return out;
    }

    std::string new_identifier()
    {
        return to_hex(random_bytes(16));
    }

}
}
