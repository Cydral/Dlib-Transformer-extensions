// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the core of Albireo-Training in a scratch folder of its own:
        test_core <scratch folder>
    The rules of a master are read against their closed schema: a member the schema does not
    know, a word to look for, a path, a family or a language outside their lists, a bound out of
    range refuse them all. The intersection keeps the families both sides allow, gives a public
    master no local document unless the computer allows it, and keeps the stricter
    pseudonymization, the larger noise, the smaller budget; its fingerprint follows every change.
    The keys sign, verify, agree and wrap; a changed byte, another key or another context fails.
    The messages travel signed and sealed: a body outside its schema is refused when it is signed
    and when it is read, a message in another form than the canonical one, signed by another key
    than its sender, sealed for another epoch, session or key is refused, and an object whose
    chunks are changed, moved, missing or of another size is refused. The journal keeps its
    intents, its named values, its registry and its messages across a reopening, and a failed
    transaction leaves nothing. The workspace is created new or empty, refuses a folder marked by
    another installation, writes within its budget, refuses paths outside its folders, and its
    purge removes what the registry holds and nothing else: a file it does not know stays and is
    reported, a folder or a file replaced by a link is refused and what the link leads to stays.
    The grants of the operator of the relay are signed and read back, a changed byte or another key
    fails, and the settings of the access to the relay refuse an address in clear off the loopback
    and a grant out of its form. The names of the payload of the installer stay under the folder of
    the programs: the files of the window and of its runtime pass, a path that climbs, starts from a
    root, holds another separator, a character of another kind, an empty part, a part that starts
    or ends with a dot, or names a device of Windows does not.
*/

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <functional>
#include <string>

#include <dlib/rand.h>
#include <dlib/sqlite.h>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

#include "../../albireo/common/platform.h"
#include "../../albireo/host/crypto.h"
#include "../common/payload.h"
#include "../core/datasets.h"
#include "../core/feed.h"
#include "../core/grant.h"
#include "../core/identity.h"
#include "../core/journal.h"
#include "../core/keys.h"
#include "../core/policy.h"
#include "../core/protection.h"
#include "../core/schema.h"
#include "../core/wire.h"
#include "../core/workspace.h"
#include "../host/updater.h"

#if !defined(_WIN32)
#include <unistd.h>
#endif

using namespace albireo;
using namespace albireo::training;

namespace
{
    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok) ++failures;
    }

    template <typename F>
    bool throws(F f)
    {
        try { f(); }
        catch (const std::exception&) { return true; }
        return false;
    }

    json parse(const std::string& text)
    {
        json v;
        if (!json::parse(text, v))
            throw std::runtime_error("test document not valid: " + text);
        return v;
    }

    void write_text(const std::string& path, const std::string& text)
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << text;
    }

    std::string read_text(const std::string& path)
    {
        std::ifstream in(path, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }

    void test_policy()
    {
        const json good = parse("{\"families\":[\"word\",\"pdf\"],\"languages\":[\"fr\",\"en\"],\"min_chars\":200,"
            "\"max_chars\":200000,\"max_age_days\":3650,\"max_tokens\":5000000,\"min_letter_share\":0.6,"
            "\"max_repetition\":0.3,\"pseudonymize\":true,\"privacy\":{\"noise_multiplier\":0.5,"
            "\"max_epsilon\":8,\"delta\":1e-06}}");
        master_rules r;
        check(!throws([&] { r = master_rules::from_json(good); }), "rules of form are read");
        check(r.families.size() == 2 && r.languages.size() == 2 && r.max_tokens == 5000000, "their values are kept");
        check(!throws([&] { master_rules::from_json(r.to_json()); }), "rules written back read again");

        check(throws([] { master_rules::from_json(parse("{\"keywords\":[\"password\"]}")); }),
            "a word to look for is refused");
        check(throws([] { master_rules::from_json(parse("{\"path\":\"C:\\\\Users\"}")); }), "a path is refused");
        check(throws([] { master_rules::from_json(parse("{\"author\":\"someone\"}")); }), "an author is refused");
        check(throws([] { master_rules::from_json(parse("{\"families\":[\"archive\"]}")); }),
            "a family outside the list is refused");
        check(throws([] { master_rules::from_json(parse("{\"families\":[\"word\",\"word\"]}")); }),
            "a repeated family is refused");
        check(throws([] { master_rules::from_json(parse("{\"languages\":[\"klingon\"]}")); }),
            "a language outside the list is refused");
        check(throws([] { master_rules::from_json(parse("{\"min_chars\":-1}")); }), "a negative bound is refused");
        check(throws([] { master_rules::from_json(parse("{\"min_chars\":10000,\"max_chars\":10000}")); }) &&
              throws([] { master_rules::from_json(parse("{\"min_chars\":1000,\"max_chars\":1500}")); }) &&
              throws([] { master_rules::from_json(parse("{\"max_age_days\":1}")); }),
            "lengths and ages outside their lists, or a window that one document could fill, are refused");
        check(throws([] { master_rules::from_json(parse("{\"min_chars\":1.5}")); }), "a fractional count is refused");
        check(throws([] { master_rules::from_json(parse("{\"min_chars\":500,\"max_chars\":100}")); }),
            "crossed bounds are refused");
        check(throws([] { master_rules::from_json(parse("{\"privacy\":{\"noise_multiplier\":1,\"target\":\"x\"}}")); }),
            "an unknown member of a nested object is refused");
        check(throws([] { master_rules::from_json(parse("[]")); }), "rules that are no object are refused");

        local_policy local;
        {
            // The fictive values of Pseudalis wait for the computer or its master to ask for them: off in a policy
            // made or read without them, on for the session whose master requires them.
            const local_policy read = local_policy::from_json(parse("{}"));
            master_rules asks;
            asks.pseudonymize = true;
            check(!local.pseudonymize && !local.import_pseudonymize && !read.pseudonymize &&
                  !read.import_pseudonymize && !intersect(local, master_rules()).pseudonymize &&
                  intersect(local, asks).pseudonymize,
                "the fictive values are off by default, on where the master requires them");
        }
        {
            // By default the computer bounds no budget and adds no noise: the updates of a student are
            // exact unless its master or its administrator asks for noise.
            master_rules none;
            const effective_policy d = intersect(local, none);
            const effective_policy m = intersect(local, r);
            check(d.privacy.noise_multiplier == 0 && d.privacy.max_epsilon == 0 && m.privacy.noise_multiplier == 0.5 &&
                  m.privacy.max_epsilon == 8, "no budget by default, the noise and the budget a master requires");
        }
        {
            // The fictive values of Pseudalis follow the computer and are frozen with the policy.
            local_policy mine;
            mine.keep_cities = false;
            mine.date_shift_days = 30;
            const effective_policy p = intersect(mine, master_rules());
            const effective_policy back = effective_policy::from_json(p.to_json());
            bool refused = false;
            try
            {
                json j = mine.to_json();
                j["date_shift_days"] = 2;
                local_policy::from_json(j);
            }
            catch (const schema_error&)
            {
                refused = true;
            }
            check(!back.keep_cities && back.date_shift_days == 30 &&
                local_policy::from_json(mine.to_json()).date_shift_days == 30 && refused &&
                p.fingerprint() != intersect(local_policy(), master_rules()).fingerprint(),
                "the settings of the fictive values are frozen with the policy and bounded");
        }
        local.families = { "word", "excel", "text" };
        local.noise_floor = 1.0;
        local.max_epsilon = 4;
        local.pseudonymize = false;
        effective_policy e = intersect(local, r);
        check(e.local_documents && e.families == std::vector<std::string>({ "word" }),
            "the families both sides allow, in the order of the computer");
        check(e.pseudonymize, "a master that requires the pseudonymization gets it");
        check(e.privacy.noise_multiplier == 1.0 && e.privacy.max_epsilon == 4, "the larger noise, the smaller budget");
        local.local_documents = false;
        check(!intersect(local, r).local_documents, "a computer that gives no document of its own gives none");
        local.local_documents = true;
        check(intersect(local, r).local_documents, "and gives them again as soon as it says so");
        {
            /*
                The folders of an account (D20): the policy of the computer names none, an inventory takes those of
                its account, and the import folder keeps the pseudonymization the computer gives it over the rules
                of the master.
            */
#if defined(_WIN32)
            const std::string data = "D:\\Data for training", kept = "D:\\Kept";
#else
            const std::string data = "/data/for training", kept = "/kept";
#endif
            local_policy mine;
            mine.pseudonymize = false;
            mine.import_pseudonymize = false;
            master_rules strict;
            strict.pseudonymize = true;
            document_folders folders;
            folders.import_folder = data;
            folders.excluded_folders = {kept};
            const effective_policy frozen = intersect(mine, strict);
            const effective_policy p = with_folders(frozen, folders);
            mine.local_documents = false;
            const effective_policy shut = with_folders(intersect(mine, strict), folders);
            document_folders back;
            bool read_back = false;
            try
            {
                back = document_folders::from_json(folders.to_json());
                read_back = back.import_folder == data && back.excluded_folders == folders.excluded_folders &&
                    back.included_folders.empty();
            }
            catch (const std::exception&) {}
            check(frozen.import_folder.empty() && frozen.excluded_folders.empty() && !frozen.import_families.empty() &&
                  p.pseudonymize && p.import_folder == data && !p.import_pseudonymize &&
                  p.excluded_folders == folders.excluded_folders && shut.import_folder.empty() && read_back &&
                  p.corpus_fingerprint() == frozen.corpus_fingerprint(),
                "the import folder of an account keeps its own pseudonymization, and the folders leave the corpus "
                "of its dataset as it is");
            // A policy of an earlier delivery gives its folders to its reader and keeps none of them.
            json old = local_policy().to_json();
            json listed = json::array();
            listed.push_back(data);
            old["included_folders"] = listed;
            old["excluded_folders"] = json::array();
            old["import_folder"] = kept;
            document_folders former;
            local_policy read;
            bool migrated = false;
            try
            {
                read = local_policy::from_json(old, "policy", &former);
                const json again = read.to_json();
                migrated = former.included_folders == std::vector<std::string>{data} && former.import_folder == kept &&
                    !again.contains("included_folders") && !again.contains("import_folder");
            }
            catch (const std::exception&) {}
            check(migrated, "the folders of a policy of an earlier delivery go to the accounts");
            // A folder out of its form, a member out of the schema and a list beyond its bound are refused.
            const auto refused = [](const json& j) {
                try { document_folders::from_json(j); }
                catch (const schema_error&) { return true; }
                return false;
            };
            json relative = json::object();
            relative["included_folders"] = json::array();
            relative["included_folders"].push_back("Documents");
            json share = json::object();
#if defined(_WIN32)
            share["import_folder"] = "\\\\server\\documents";
#else
            share["import_folder"] = "documents/../x";
#endif
            json unknown = json::object();
            unknown["roots"] = json::array();
            json many = json::object();
            many["excluded_folders"] = json::array();
            for (int k = 0; k < 65; ++k)
                many["excluded_folders"].push_back(kept + std::to_string(k));
            check(refused(relative) && refused(share) && refused(unknown) && refused(many),
                "a folder of an account is the full path of a folder of a drive, 64 to a list");
            // A name that the walk would not compare as written: "." or "..", an empty one, a dot or a space at its
            // end on Windows, which drops them.
#if defined(_WIN32)
            const std::vector<std::string> unplain = {kept + "\\..\\Data", kept + "\\.", kept + "\\", kept + ".",
                kept + " ", kept + "\\Data. \\x"};
            const std::string root = "D:\\";
#else
            const std::vector<std::string> unplain = {kept + "/../data", kept + "/.", kept + "/", kept + "//data",
                kept + "/./data"};
            const std::string root = "/";
#endif
            bool all_refused = true;
            for (const std::string& folder : unplain)
            {
                json j = json::object();
                j["import_folder"] = folder;
                all_refused = all_refused && refused(j);
            }
            json at_root = json::object();
            at_root["included_folders"] = json::array();
            at_root["included_folders"].push_back(root);
            check(all_refused && !refused(at_root), "a folder of an account names no \".\" nor \"..\", the root of a "
                "drive being one");
        }
        {
            /*
                An infrastructure has one master, which every computer pinned, so a session is one of
                trust: by default the documents of a computer are given, with no least noise and no bound
                on the budget. Each of the three is changed at any moment, and a session that asks for
                more than the computer says gets the stricter of the two.
            */
            local_policy trusting;
            master_rules none, demanding;
            demanding.privacy.noise_multiplier = 2;
            demanding.privacy.max_epsilon = 3;
            const effective_policy open = intersect(trusting, none);
            const effective_policy asked = intersect(trusting, demanding);
            local_policy careful;
            careful.noise_floor = 1;
            careful.max_epsilon = 6;
            const effective_policy its_own = intersect(careful, none);
            const effective_policy both = intersect(careful, demanding);
            check(open.local_documents && open.privacy.noise_multiplier == 0 && open.privacy.max_epsilon == 0 &&
                  asked.privacy.noise_multiplier == 2 && asked.privacy.max_epsilon == 3 &&
                  its_own.privacy.noise_multiplier == 1 && its_own.privacy.max_epsilon == 6 &&
                  both.privacy.noise_multiplier == 2 && both.privacy.max_epsilon == 3,
                "a session of trust gives the documents of a computer with no noise, and the stricter of "
                "what the computer and the session ask prevails");
        }
        master_rules other;
        other.families = { "pdf" };
        check(!intersect(local, other).local_documents, "no common family, no local document");

        const std::string f1 = e.fingerprint();
        effective_policy e2 = e;
        check(e2.fingerprint() == f1 && f1.size() == 64, "the fingerprint is the same for the same policy");
        e2.max_tokens += 1;
        check(e2.fingerprint() != f1, "and changes with any value");
        effective_policy back;
        check(!throws([&] { back = effective_policy::from_json(e.to_json()); }) && back.fingerprint() == f1,
            "the frozen policy reads back to the same fingerprint");
        check(throws([] { local_policy::from_json(parse("{\"included_folders\":[\"\"]}")); }),
            "an empty folder name is refused");
        check(throws([] { local_policy::from_json(parse("{\"excluded_extensions\":[\".PST\"]}")); }),
            "an extension with a dot or capitals is refused");

        // A distillation whose students write their dialogues (D25): the computer reads none of its documents, and
        // its policy says whether it writes them and the licenses it refuses.
        {
            master_rules g;
            g.generated = true;
            const effective_policy e = intersect(local_policy(), g);
            const master_rules back = master_rules::from_json(g.to_json());
            check(e.generated && !e.local_documents && !e.master_data && back.generated &&
                  !master_rules().to_json().contains("generated") &&
                  effective_policy::from_json(e.to_json()).fingerprint() == e.fingerprint() &&
                  !intersect(local_policy(), master_rules()).to_json().contains("generated"),
                "the dialogues of the teachers take no document of the computer, and the other policies keep their "
                "form");
            check(throws([] { master_rules::from_json(parse("{\"master_data\":true,\"generated\":true}")); }),
                "a session brings the data of its master or has its students write theirs, not both");
            // Its students write examples on their documents as well (D30): they read them as the policy of the
            // computer says, and only in such a session.
            master_rules w = g;
            w.generated_documents = true;
            const effective_policy on = intersect(local_policy(), w);
            local_policy closed;
            closed.local_documents = false;
            const effective_policy back_on = effective_policy::from_json(on.to_json());
            check(on.generated && on.generated_documents && on.local_documents && !on.master_data &&
                  master_rules::from_json(w.to_json()).generated_documents &&
                  !intersect(closed, w).local_documents && !e.generated_documents &&
                  back_on.generated_documents && back_on.fingerprint() == on.fingerprint() &&
                  !g.to_json().contains("generated_documents") && !e.to_json().contains("generated_documents"),
                "the students of such a session read their documents as their computer allows, and the other "
                "sessions keep their form");
            check(throws([] { master_rules::from_json(parse("{\"generated_documents\":true}")); }) &&
                  throws([] { master_rules::from_json(parse("{\"master_data\":true,\"generated_documents\":true}")); }),
                "the students write examples on their documents only in a session whose students write their "
                "dialogues");
            /*
                A foundation that learns the texts of the teachers beside the documents (D18): a share from 0.05 to
                0.5, with the documents, which the policy of a subscription keeps; its corpus depends on whether there
                are texts, never on their share.
            */
            master_rules mixed = w;
            mixed.generated_share = 0.25;
            const effective_policy mix = intersect(local_policy(), mixed);
            effective_policy unmixed = mix, half = mix;
            unmixed.generated_share = 0;
            half.generated_share = 0.5;
            check(master_rules::from_json(mixed.to_json()).generated_share == 0.25 &&
                  effective_policy::from_json(mix.to_json()).generated_share == 0.25 &&
                  mix.corpus_fingerprint() == half.corpus_fingerprint() &&
                  mix.corpus_fingerprint() != unmixed.corpus_fingerprint() &&
                  mix.fingerprint() != unmixed.fingerprint() && mix.fingerprint() != half.fingerprint() &&
                  !on.to_json().contains("generated_share") &&
                  throws([] { master_rules::from_json(parse("{\"generated\":true,\"generated_share\":0.25}")); }) &&
                  throws([] { master_rules::from_json(parse("{\"generated\":true,\"generated_documents\":true,"
                      "\"generated_share\":0.01}")); }) &&
                  throws([] { master_rules::from_json(parse("{\"generated\":true,\"generated_documents\":true,"
                      "\"generated_share\":0.6}")); }),
                "the share of the texts of a foundation goes with the documents, from 0.05 to 0.5, a change of share "
                "leaving the corpus of a subscription as it is, and a corpus with texts is a dataset of its own");
            const local_policy d = local_policy::from_json(json::object());
            check(d.teacher_generation && d.refused_licenses.empty(),
                "a computer writes the dialogues of its master by default, and refuses no license");
            local_policy p = local_policy::from_json(parse(
                "{\"teacher_generation\":false,\"refused_licenses\":[\"Llama\",\"non-commercial\"]}"));
            const local_policy p2 = local_policy::from_json(p.to_json());
            check(!p2.teacher_generation && p2.refused_licenses.size() == 2 &&
                  refused_license(p, "LLAMA 3.1 Community License") == "Llama" &&
                  refused_license(p, "CC BY-NC 4.0 (Non-Commercial)") == "non-commercial" &&
                  refused_license(p, "Apache-2.0").empty() && refused_license(local_policy(), "anything").empty(),
                "the licenses a computer refuses are found in the license of a model, case ignored");
            json many = json::array();
            for (int k = 0; k < 17; ++k)
                many.push_back("license " + std::to_string(k));
            json too_many = json::object();
            too_many["refused_licenses"] = many;
            check(throws([&] { local_policy::from_json(too_many); }) &&
                  throws([] { local_policy::from_json(parse("{\"refused_licenses\":[\"MIT\",\"mit\"]}")); }) &&
                  throws([] { local_policy::from_json(parse("{\"refused_licenses\":[\"\"]}")); }) &&
                  throws([] { local_policy::from_json(parse("{\"refused_licenses\":[\"a\\tb\"]}")); }) &&
                  throws([] { local_policy::from_json(parse("{\"refused_licenses\":[\"" + std::string(65, 'x') +
                      "\"]}")); }),
                "a list of licenses holds 16 texts of 64 bytes at most, on one line, each once");
            // What the student may exchange with the relay in a day (D31): none by default, kept by the JSON.
            const local_policy daily = local_policy::from_json(parse("{\"daily_transfer_mb\":512}"));
            check(d.daily_transfer_mb == 0 && daily.daily_transfer_mb == 512 &&
                  local_policy::from_json(daily.to_json()).daily_transfer_mb == 512 &&
                  throws([] { local_policy::from_json(parse("{\"daily_transfer_mb\":-1}")); }) &&
                  throws([] { local_policy::from_json(parse("{\"daily_transfer_mb\":63}")); }) &&
                  local_policy::from_json(parse("{\"daily_transfer_mb\":64}")).daily_transfer_mb == 64,
                "the bytes a computer exchanges with the relay in a day are bounded by its policy alone, without "
                "bound by default and at 64 MB at least");
        }
    }

    // The configuration a master gives its students (0.14.0): its schema, what it applies and what differs.
    void test_managed()
    {
        const json good = parse(R"({"policy":{"pseudonymize":true,"families":["word","pdf"],"max_file_mb":40},)"
            R"("folders":{"included_folders":["%DOCUMENTS%/Projets","/data/corpus"],"excluded_folders":)"
            R"(["%USERPROFILE%/Archives"],"import_folder":"%DESKTOP%"},"resources":{"idle_minutes":0,)"
            R"("wait_idle":false},"collection":true,"available":true})");
        managed_configuration c;
        check(!throws([&] { c = managed_configuration::from_json(good); }), "managed: a whole configuration is read");
        check(c.folders_given && c.folders.included_folders.size() == 2 && c.collection == 1 && c.available == 1,
            "managed: its parts are kept");
        check(managed_configuration::from_json(c.to_json()).to_json() == c.to_json(),
            "managed: it reads back as written");
        check(managed_configuration::from_json(parse("{}")).empty(), "managed: an empty configuration gives nothing");
        // A configuration that a message or the file of the students could not carry is refused.
        {
            json many = json::array();
            for (int k = 0; k < 64; ++k)
            {
                const std::string name(200, static_cast<char>('a' + k % 26));
                many.push_back("%DOCUMENTS%/" + name + "/" + name + "/" + name + "/" + name);
            }
            json large = json::object();
            large["folders"] = json::object();
            large["folders"]["included_folders"] = many;
            json fewer = large;
            json half = json::array();
            for (size_t k = 0; k < 32; ++k)
                half.push_back(many[k]);
            fewer["folders"]["included_folders"] = half;
            check(large.dump().size() > managed_configuration::max_bytes &&
                throws([&] { managed_configuration::from_json(large); }) &&
                !throws([&] { managed_configuration::from_json(fewer); }),
                "managed: a configuration beyond its bound in bytes is refused");
        }
        const char* refused[] = {
            R"({"relay":{}})",
            R"({"policy":{"included_folders":["/data"]}})",
            R"({"policy":{"import_folder":"/data"}})",
            R"({"policy":{"max_file_mb":0}})",
            R"({"policy":{"unknown":1}})",
            R"({"resources":{"enabled":false}})",
            R"({"resources":{"idle_minutes":9999}})",
            R"({"resources":{"unknown":1}})",
            R"({"folders":{"included_folders":["relative/path"]}})",
            R"({"folders":{"included_folders":["%APPDATA%/x"]}})",
            R"({"folders":{"included_folders":["%DOCUMENTS%/../x"]}})",
            R"({"folders":{"included_folders":["%DOCUMENTS%x"]}})",
            R"({"folders":{"excluded_folders":["%DOCUMENTS%/a%b"]}})",
            R"({"folders":{"other":[]}})",
            R"({"collection":"yes"})" };
        for (const char* text : refused)
            check(throws([&] { managed_configuration::from_json(parse(text)); }),
                std::string("managed: refused, ") + text);

        // Applied over the settings of a computer: the members given, the rest kept.
        local_policy mine;
        mine.keep_cities = false;
        mine.date_shift_days = 30;
        const local_policy applied = c.applied_to(mine);
        check(applied.pseudonymize && applied.max_file_mb == 40 && applied.families.size() == 2 && !applied.keep_cities
            && applied.date_shift_days == 30, "managed: the policy takes the members given and keeps the others");
        const json resources = c.applied_resources(resource_settings().to_json());
        resource_settings r;
        check(!throws([&] { r = resource_settings::from_json(resources); }) && !r.wait_idle && r.idle_minutes == 0 &&
            r.cpu_cap_percent == resource_settings().cpu_cap_percent, "managed: the activity takes the members given");

        // What differs, by name.
        check(c.deviations(applied, true, resources, true, true).empty(), "managed: nothing differs once applied");
        local_policy changed = applied;
        changed.pseudonymize = false;
        changed.families = {"pdf", "word"};
        json other = resources;
        other["idle_minutes"] = 5;
        const std::vector<std::string> d = c.deviations(changed, false, other, false, true);
        const std::vector<std::string> expected = {"policy.pseudonymize", "folders", "resources.idle_minutes",
            "collection"};
        check(d == expected, "managed: the deviations name the policy, the folders, the activity and the collection, "
            "and the order of the families counts for nothing");
        for (const std::string& name : d)
            check(std::find(managed_deviation_names().begin(), managed_deviation_names().end(), name) !=
                managed_deviation_names().end(), "managed: " + name + " is a name of the wire");

        // The folders written out for an account.
        check(managed_folder_form("%USERPROFILE%") && managed_folder_form("%DOCUMENTS%/a/b") &&
            !managed_folder_form("%DOCUMENTS%/") && !managed_folder_form("%documents%/a"),
            "managed: the form of the folders");
        known_folders k;
        k.profile = "/home/u";
        k.documents = "/home/u/Documents";
        k.desktop = "/home/u/Desktop";
        std::vector<size_t> unresolved;
        bool import_unresolved = true;
        document_folders f = resolve_managed_folders(c.folders, k, &unresolved, &import_unresolved);
        check(f.included_folders == std::vector<std::string>{"/home/u/Documents/Projets", "/data/corpus"} &&
            f.excluded_folders == std::vector<std::string>{"/home/u/Archives"} &&
            f.import_folder == "/home/u/Desktop" &&
            unresolved.empty() && !import_unresolved, "managed: the known folders of the account are written out");
        k.documents.clear();
        k.desktop.clear();
        f = resolve_managed_folders(c.folders, k, &unresolved, &import_unresolved);
        check(f.included_folders == std::vector<std::string>{"/data/corpus"} && unresolved == std::vector<size_t>{0} &&
            f.import_folder.empty() && import_unresolved, "managed: an unknown known folder is left out and told");
        document_folders only;
        only.included_folders = {"%DOCUMENTS%/Projets"};
        only.excluded_folders = {"%DESKTOP%/x"};
        f = resolve_managed_folders(only, k, &unresolved, &import_unresolved);
        check(f.included_folders == std::vector<std::string>{"/home/u"} &&
            std::count(f.excluded_folders.begin(), f.excluded_folders.end(), std::string("/home/u")) == 2,
            "managed: folders read all left out read nothing, and an exclusion left out excludes the profile");
        check(throws([&] { known_folders none; resolve_managed_folders(only, none); }),
            "managed: the profile of the account is required");
        // The folders of an account written for the students, and back.
        k.documents = "/home/u/Documents";
        k.desktop = "/home/u/Desktop";
        document_folders mine_folders;
        mine_folders.included_folders = {"/home/u/Documents/Projets", "/home/u", "/data/corpus", "/home/u2/x"};
        mine_folders.excluded_folders = {"/home/u/Desktop/Temp"};
        mine_folders.import_folder = "/home/u/Documents";
        const document_folders general = generalize_managed_folders(mine_folders, k);
        check(general.included_folders == std::vector<std::string>{"%DOCUMENTS%/Projets", "%USERPROFILE%",
            "/data/corpus", "/home/u2/x"} && general.excluded_folders == std::vector<std::string>{"%DESKTOP%/Temp"} &&
            general.import_folder == "%DOCUMENTS%", "managed: the folders of an account are written for the students");
        k.documents = "/home/v/Documents";
        k.profile = "/home/v";
        k.desktop = "/home/v/Desktop";
        const document_folders theirs = resolve_managed_folders(general, k);
        check(theirs.included_folders == std::vector<std::string>{"/home/v/Documents/Projets", "/home/v",
            "/data/corpus", "/home/u2/x"} && theirs.import_folder == "/home/v/Documents",
            "managed: each computer writes them out for its own account");

        /*
            What a revision followed does to the dataset of a subscription, as the host decides it (apply_policy()):
            a change of what the documents become (their pseudonymization, the one of the import folder, their bound)
            changes the fingerprint of the corpus, whose dataset is purged and built again; the folders, the activity,
            the collection and the participation leave it, the documents out of the new folders leaving the corpus
            before anything is read.
        */
        {
            const master_rules rules;
            local_policy base;
            base.pseudonymize = false;
            const std::string before = intersect(base, rules).corpus_fingerprint();
            const auto after = [&](const char* text) {
                return intersect(managed_configuration::from_json(parse(text)).applied_to(base), rules)
                    .corpus_fingerprint();
            };
            check(after(R"({"policy":{"pseudonymize":true}})") != before &&
                after(R"({"policy":{"import_pseudonymize":true}})") != before &&
                after(R"({"policy":{"max_file_mb":40}})") != before,
                "managed: a revision that changes what the documents become builds the dataset again");
            // The folders written out for an account and given to the walk, as an inventory gives them.
            known_folders home;
            home.profile = "/home/u";
            home.documents = "/home/u/Documents";
            home.desktop = "/home/u/Desktop";
            const managed_configuration given_folders = managed_configuration::from_json(parse(
                R"({"folders":{"included_folders":["%DOCUMENTS%"],"excluded_folders":["%DESKTOP%"]}})"));
            const effective_policy walked = with_folders(intersect(given_folders.applied_to(base), rules),
                resolve_managed_folders(given_folders.folders, home));
            check(walked.included_folders == std::vector<std::string>{"/home/u/Documents"} &&
                walked.corpus_fingerprint() == before &&
                after(R"({"resources":{"idle_minutes":0},"collection":false,"available":true})") == before &&
                after(R"({"policy":{"pseudonymize":false}})") == before,
                "managed: the folders, the activity, the collection and a policy already held keep the dataset");
        }

        // On the wire: the message of the master, and the member of a report.
        json body = json::object();
        body["student"] = std::string(32, 'a');
        body["revision"] = 7;
        body["configuration"] = c.to_json();
        check(!throws([&] { check_body("managed", body); }), "managed: the message of the master is read");
        body["configuration"] = parse(R"({"resources":{"enabled":false}})");
        check(throws([&] { check_body("managed", body); }), "managed: a configuration out of its schema is refused");
        sender_role role;
        check(known_message_type("managed", role) && role == sender_role::master, "managed: a message of the master");
        json report = parse(R"({"tokens":0,"seconds":0,"pauses":0,"epsilon":0,"managed":{"follow":true,)"
            R"("revision":7,"deviations":["policy.pseudonymize","folders"],"unread":[0,3],"import_unread":false}})");
        check(!throws([&] { check_body("report", report); }), "managed: the member of a report is read");
        report["managed"]["deviations"] = parse(R"(["policy.secret"])");
        check(throws([&] { check_body("report", report); }), "managed: a name out of the configuration is refused");
        report["managed"]["deviations"] = json::array();
        report["managed"]["unread"] = parse("[64]");
        check(throws([&] { check_body("report", report); }), "managed: a rank out of the folders is refused");
        report["managed"]["unread"] = parse("[1.5]");
        check(throws([&] { check_body("report", report); }), "managed: a rank is a whole number");
    }

    // The file a master gives the installation of its students (0.14.0): written, read back, and refused once touched.
    void test_student_setup()
    {
        const key_pair identity = key_pair::generate();
        student_setup s;
        s.fingerprint = fingerprint_of(identity.public_der());
        s.relay = "https://relay.example.org/api/training/v1/";
        s.managed = parse(R"({"revision":12,"configuration":{"policy":{"pseudonymize":true},"collection":true}})");
        s.created = 1796083200;
        std::string text;
        check(!throws([&] { text = write_student_setup(s, identity.private_pem()); }),
            "setup: written by the identity");
        student_setup back;
        check(!throws([&] { back = read_student_setup(text); }) && back.fingerprint == s.fingerprint &&
            back.public_der == identity.public_der() && back.relay == s.relay && back.managed == s.managed &&
            back.created == s.created, "setup: read back whole");
        const key_pair other = key_pair::generate();
        check(throws([&] { write_student_setup(s, other.private_pem()); }), "setup: another key does not write it");
        // A payload changed after its signature, and a signature of another identity, are refused.
        const auto url = [](std::string b) {
            for (char& c : b) { if (c == '+') c = '-'; else if (c == '/') c = '_'; }
            while (!b.empty() && b.back() == '=') b.pop_back();
            return b;
        };
        json forged = parse(text);
        student_setup changed = s;
        changed.managed = parse(R"({"revision":13,"configuration":{"policy":{"pseudonymize":false}}})");
        json changed_payload = json::object();
        changed_payload["kind"] = "albireo-training student setup";
        changed_payload["fingerprint"] = s.fingerprint;
        changed_payload["public"] = url(base64_encode(identity.public_der()));
        changed_payload["relay"] = s.relay;
        changed_payload["managed"] = changed.managed;
        changed_payload["created"] = s.created;
        forged["payload"] = url(base64_encode(changed_payload.dump()));
        check(throws([&] { read_student_setup(forged.dump()); }), "setup: a payload changed after its signature is "
            "refused");
        changed_payload["fingerprint"] = fingerprint_of(other.public_der());
        changed_payload["public"] = url(base64_encode(other.public_der()));
        json foreign = json::object();
        foreign["payload"] = url(base64_encode(changed_payload.dump()));
        foreign["signature"] = url(base64_encode(identity.sign(changed_payload.dump())));
        check(throws([&] { read_student_setup(foreign.dump()); }), "setup: a signature of another identity is refused");
        // Out of its bounds: a relay in clear on a public address, a configuration out of its schema, too long.
        student_setup bad = s;
        bad.relay = "http://relay.example.org/api/training/v1/";
        check(throws([&] { write_student_setup(bad, identity.private_pem()); }), "setup: a relay in clear is refused");
        bad = s;
        bad.managed = parse(R"({"revision":1,"configuration":{"resources":{"enabled":false}}})");
        check(throws([&] { write_student_setup(bad, identity.private_pem()); }), "setup: a configuration out of its "
            "schema is refused");
        // A valid file that spaces carry beyond 64 KiB is refused for its size alone.
        check(!throws([&] { read_student_setup(text + std::string(1000, ' ')); }) &&
            throws([&] { read_student_setup(text + std::string(70000, ' ')); }),
            "setup: a file beyond 64 KiB is refused");
        student_setup bare;
        bare.fingerprint = s.fingerprint;
        bare.created = 1;
        check(!throws([&] { back = read_student_setup(write_student_setup(bare, identity.private_pem())); }) &&
            back.relay.empty() && back.managed.is_null(), "setup: a file without relay nor configuration is read");
    }

    void test_schema()
    {
        check(!throws([] { parse_canonical("{\"a\":1,\"b\":[true,null]}", 100); }), "a canonical document is read");
        check(throws([] { parse_canonical("{\"a\": 1}", 100); }), "a space refuses it");
        check(throws([] { parse_canonical("{\"a\":1,\"a\":2}", 100); }), "a repeated member refuses it");
        check(throws([] { parse_canonical("{\"a\":1.50}", 100); }), "another writing of a number refuses it");
        check(throws([] { parse_canonical(std::string(200, ' '), 100); }), "a document above its size is refused");
        check(throws([] { parse_canonical("[[[[[[[[[[1]]]]]]]]]]", 100, 4); }), "a document too deep is refused");
        check(!clean_text("a\x01" "b", true) && !clean_text("\xc3\x28", true) && clean_text("\xc3\xa9t\xc3\xa9", false),
            "control characters and invalid UTF-8 are refused, accents kept");
    }

    void test_keys()
    {
        const key_pair a = key_pair::generate();
        const key_pair b = key_pair::generate();
        const std::string data = "the round 12";
        const std::string sig = a.sign(data);
        check(verify(a.public_der(), data, sig), "a signature verifies");
        check(!verify(a.public_der(), "the round 13", sig), "not for other data");
        check(!verify(b.public_der(), data, sig), "nor with another key");
        std::string bad = sig;
        bad[bad.size() / 2] ^= 1;
        check(!verify(a.public_der(), data, bad), "nor when a byte changes");
        check(!verify("not a key", data, sig), "and a malformed key verifies nothing");

        const key_pair a2 = key_pair::from_private_pem(a.private_pem());
        check(a2.key_id() == a.key_id() && a.key_id().size() == 32,
            "a key read back from its PEM keeps its identifier");
        check(throws([] {
                  // A PEM armour around four letters, written in parts so that no scanner of secrets takes it.
                  key_pair::from_private_pem(std::string("-----BEGIN ") + "PRIVATE KEY-----\nAAAA\n-----END " +
                      "PRIVATE KEY-----\n");
              }),
            "a malformed PEM is refused");
        check(a.agree(b.public_der()) == b.agree(a.public_der()) && a.agree(b.public_der()).size() == 32,
            "the agreement is the same on both sides");

        const std::string secret = random_bytes(32);
        const std::string wrapped = wrap_for(b.public_der(), secret, "session 1");
        std::string out;
        check(unwrap_with(b, wrapped, "session 1", out) && out == secret, "a wrapped secret opens for its recipient");
        check(!unwrap_with(a, wrapped, "session 1", out) && out.empty(), "not for another key");
        check(!unwrap_with(b, wrapped, "session 2", out), "nor in another context");
        std::string damaged = wrapped;
        damaged[damaged.size() - 3] ^= 0x40;
        check(!unwrap_with(b, damaged, "session 1", out), "nor when a byte changes");

        const std::string key = random_bytes(32), nonce = random_bytes(12);
        const std::string sealed = aead_seal(key, nonce, "aad", "plain text");
        check(aead_open(key, nonce, "aad", sealed, out) && out == "plain text", "AES-256-GCM opens what it sealed");
        check(!aead_open(key, nonce, "other", sealed, out), "not with other associated data");
        check(hkdf_sha256("k", "s", "i", 32) == hkdf_sha256("k", "s", "i", 32) &&
            hkdf_sha256("k", "s", "i", 32) != hkdf_sha256("k", "s", "j", 32), "HKDF is a function of its inputs");
        const std::string named = std::string(64, 'a'), other = std::string(63, 'a') + "b";
        const infrastructure_keys i1 = derive_infrastructure_keys(named);
        const infrastructure_keys i2 = derive_infrastructure_keys(named);
        const infrastructure_keys i3 = derive_infrastructure_keys(other);
        check(i1.lookup_id == i2.lookup_id && i1.join_key == i2.join_key && i1.lookup_id.size() == 32 &&
            i1.join_key != i1.lookup_id && i3.lookup_id != i1.lookup_id &&
            throws([] { derive_infrastructure_keys("not a fingerprint"); }),
            "the identity of a master derives where its sessions are listed and what writes to them");
        check(from_hex(to_hex("\x01\xab")) == "\x01\xab" && throws([] { from_hex("0g"); }), "hexadecimal both ways");
    }

    envelope make(const std::string& session, const std::string& type, long long seq, const json& body)
    {
        envelope e;
        e.session = session;
        e.type = type;
        e.epoch = 1;
        e.seq = seq;
        e.to = "*";
        e.time = 1764200000;
        e.body = body;
        return e;
    }

    void test_wire()
    {
        const key_pair master = key_pair::generate();
        const key_pair student = key_pair::generate();
        const key_pair intruder = key_pair::generate();
        const std::string session = new_identifier();

        const std::string object_id = new_identifier();
        const std::string content_key = random_bytes(32);
        const std::string data = random_bytes(3 * 1000 + 17);
        const sealed_object so = seal_object(data, "delta", object_id, object_key_for(content_key, object_id), 1000);
        check(so.chunks.size() == 4 && so.manifest.size == 3017, "an object is cut into its chunks");
        check(open_object(so.manifest, so.chunks, object_key_for(content_key, object_id)) == data,
            "and opens back to its bytes");
        {
            std::vector<std::string> c = so.chunks;
            c[1][5] ^= 1;
            check(throws([&] { open_object(so.manifest, c, object_key_for(content_key, object_id)); }),
                "a changed chunk is refused");
            c = so.chunks;
            std::swap(c[0], c[1]);
            object_manifest m = so.manifest;
            std::swap(m.chunks[0], m.chunks[1]);
            check(throws([&] { open_object(m, c, object_key_for(content_key, object_id)); }),
                "chunks moved with their hashes are refused");
            c = so.chunks;
            c.pop_back();
            check(throws([&] { open_object(so.manifest, c, object_key_for(content_key, object_id)); }),
                "a missing chunk is refused");
            m = so.manifest;
            m.size -= 1;
            check(throws([&] { open_object(m, so.chunks, object_key_for(content_key, object_id)); }),
                "a manifest of another size is refused");
            check(throws([&] { open_object(so.manifest, so.chunks, object_key_for(random_bytes(32), object_id)); }),
                "another key opens nothing");
        }
        check(throws([&] { object_manifest::from_json(so.manifest.to_json(), 100, "m"); }),
            "a manifest above the size a receiver accepts is refused");
        {
            json j = so.manifest.to_json();
            j["chunks"].elements().push_back(json(so.manifest.chunks[0]));
            check(throws([&] { object_manifest::from_json(j, 1 << 20, "m"); }),
                "a manifest with a chunk too many is refused");
        }

        json round = json::object();
        round["round"] = 3;
        round["digest"] = "0123456789abcdef";
        round["direction"] = so.manifest.to_json();
        json steps = json::array();
        steps.push_back(0.5);
        steps.push_back(1);
        steps.push_back(2);
        round["steps"] = steps;
        round["trust"] = 0;
        round["inner_steps"] = 25;
        round["deadline"] = 1764203600;
        const std::string blob = sign_envelope(make(session, "round", 7, round), master);
        check(signer_of(blob) == master.key_id(), "the sender of a blob is known before its check");
        envelope e;
        check(!throws([&] { e = open_signed(blob, master.public_der()); }), "a signed message opens");
        check(e.type == "round" && e.seq == 7 && e.body["round"].as_int() == 3, "with its envelope and its body");
        check(throws([&] { open_signed(blob, intruder.public_der()); }), "not with another key");
        {
            std::string b = blob;
            b[20] = b[20] == '1' ? '2' : '1';
            check(throws([&] { open_signed(b, master.public_der()); }), "nor when a byte changes");
        }
        {
            json body = round;
            body["search"] = "salary";
            check(throws([&] { sign_envelope(make(session, "round", 8, body), master); }),
                "a body with a member outside its schema is not even signed");
        }
        {
            json body = json::object();
            body["round"] = 1;
            body["losses"] = json::array();
            body["losses"].push_back(1.25);
            body["losses"].push_back(1.5);
            check(!throws([&] { open_signed(sign_envelope(make(session, "evaluation", 1, body), student),
                student.public_der()); }), "the evaluation of a student travels");
            body["command"] = "delete";
            check(throws([&] { sign_envelope(make(session, "evaluation", 2, body), student); }),
                "a command in a message is refused");
        }
        check(throws([&] { sign_envelope(make(session, "execute", 1, json::object()), master); }),
            "an unknown type of message is refused");

        // Sealed for the session, the content key of its epoch.
        long long epoch = -1;
        const std::string sealed = seal_for_session(blob, session, 1, content_key);
        auto keys = [&](long long ep) { return ep == 1 ? content_key : std::string(); };
        std::string opened;
        check(!throws([&] { opened = open_for_session(sealed, session, keys, epoch); }) && opened == blob && epoch == 1,
            "a message sealed for its session opens with the key of its epoch");
        check(throws([&] { open_for_session(sealed, new_identifier(), keys, epoch); }), "not in another session");
        check(throws([&] { open_for_session(sealed, session, [](long long) { return random_bytes(32); }, epoch); }),
            "nor with another key");
        const std::string for_master = seal_for_key(blob, master.public_der(), session);
        check(!throws([&] { opened = open_for_key(for_master, master, session); }) && opened == blob,
            "a message sealed for one key opens with it");
        check(throws([&] { open_for_key(for_master, student, session); }), "and with no other");

        // A description of a session, its rules included.
        json d = json::object();
        d["title"] = "Fondation sur des notes techniques";
        d["objective"] = "foundation";
        d["architecture"] = json::object();
        d["architecture"]["id"] = "cygnus-s";
        d["architecture"]["fingerprint"] = to_hex(random_bytes(32));
        d["requirements"] = json::object();
        d["requirements"]["memory_mb"] = 8192;
        d["requirements"]["gpu"] = false;
        d["requirements"]["tokens_per_second"] = 500;
        d["rules"] = parse("{\"families\":[\"word\"],\"languages\":[\"fr\"]}");
        d["quorum"] = json::object();
        d["quorum"]["min_students"] = 3;
        d["quorum"]["round_seconds"] = 3600;
        d["inner_steps"] = 100;
        d["keys"] = json::object();
        d["keys"]["sign"] = base64_encode(master.public_der());
        d["keys"]["agree"] = base64_encode(master.public_der());
        // The identity of the master, which signs the keys of the session.
        const key_pair who = key_pair::generate();
        d["identity"] = json::object();
        d["identity"]["key"] = base64_encode(who.public_der());
        d["identity"]["signature"] = base64_encode(who.sign(description_attestation(session,
            master.public_der(), master.public_der())));
        d["terms"] = "Line one\nLine two";
        check(!throws([&] { open_signed(sign_envelope(make(session, "description", 1, d), master),
            master.public_der()); }), "a description of a session travels");
        d["rules"]["keywords"] = json::array();
        check(throws([&] { sign_envelope(make(session, "description", 2, d), master); }),
            "rules with a word to look for refuse the description");
        d["rules"].erase("keywords");

        // A distillation whose students write their dialogues (D25): the description gives the rule, the number of
        // the teachers and what each student writes, never a model, and brings no data.
        {
            json g = d;
            g["objective"] = "distillation";
            g["rules"]["generated"] = true;
            g["distillation"] = parse("{\"rule\":\"draw\",\"teachers\":3,\"dialogues\":200,"
                "\"languages\":[\"fr\",\"en\"],\"max_answer_tokens\":512,\"temperature\":0.8}");
            check(!throws([&] { sign_envelope(make(session, "description", 3, g), master); }),
                "a distillation whose students write their dialogues travels");
            json bad = g;
            bad["distillation"]["model"] = "qwen3-8b";
            json no_object = g;
            no_object.erase("distillation");
            json no_rules = g;
            no_rules["rules"].erase("generated");
            json with_data = g;
            with_data["data"] = parse("{\"shares\":2,\"largest_mb\":1}");
            json no_language = g;
            no_language["distillation"]["languages"] = json::array();
            json foundation = g;
            foundation["objective"] = "foundation";
            json teachers = g;
            teachers["distillation"]["teachers"] = 9;
            check(throws([&] { sign_envelope(make(session, "description", 4, bad), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 4, no_object), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 4, no_rules), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 4, with_data), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 4, no_language), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 4, foundation), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 4, teachers), master); }),
                "a distillation of the students names no model, goes with its rules, brings no data, has a language "
                "and eight teachers at most");

            // A fine tuning whose students write their examples with the teachers of their master, on their
            // documents as well (D30): its rules and its description say the same, and its tasks are known ones.
            json f = g;
            f["objective"] = "fine_tuning";
            f["rules"]["generated_documents"] = true;
            f["distillation"]["documents"] = true;
            f["distillation"]["tasks"] = parse("[\"summary\",\"translation\",\"tool_calls\"]");
            check(!throws([&] { sign_envelope(make(session, "description", 5, f), master); }) &&
                  !throws([&] { sign_envelope(make(session, "description", 5, g), master); }),
                "a fine tuning whose students write their examples on their documents travels");
            json no_documents = f;
            no_documents["distillation"].erase("documents");
            json no_rule = f;
            no_rule["rules"].erase("generated_documents");
            json no_task = f;
            no_task["distillation"]["tasks"] = json::array();
            json other_task = f;
            other_task["distillation"]["tasks"] = parse("[\"poetry\"]");
            json twice = f;
            twice["distillation"]["tasks"] = parse("[\"summary\",\"summary\"]");
            json not_generated = f;
            not_generated["rules"].erase("generated");
            check(throws([&] { sign_envelope(make(session, "description", 6, no_documents), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 6, no_rule), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 6, no_task), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 6, other_task), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 6, twice), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 6, not_generated), master); }),
                "its description and its rules agree on the documents, and its tasks are known, each once");

            /*
                The synthetic data (D18): new tasks and the answers a judge chooses among in a fine tuning, and a
                foundation whose students write texts on their documents, its share in its rules and in its
                description alike, its tasks those that write texts, without pairs of preference.
            */
            json judged = f;
            judged["distillation"]["tasks"] = parse("[\"paraphrase\",\"continuation\",\"expansion\",\"instructions\","
                "\"conversation\"]");
            judged["distillation"]["samples"] = 3;
            judged["distillation"]["preferences"] = true;
            json texts = f;
            texts["objective"] = "foundation";
            texts["rules"]["generated_share"] = 0.25;
            texts["distillation"]["texts"] = true;
            texts["distillation"]["share"] = 0.25;
            texts["distillation"]["tasks"] = parse("[\"translation\",\"paraphrase\",\"continuation\","
                "\"expansion\"]");
            check(!throws([&] { sign_envelope(make(session, "description", 7, judged), master); }) &&
                  !throws([&] { sign_envelope(make(session, "description", 7, texts), master); }),
                "the tasks of the synthetic data, the answers judged and a foundation that writes texts travel");
            json one_sample = judged;
            one_sample["distillation"]["samples"] = 1;
            json five = judged;
            five["distillation"]["samples"] = 5;
            json dialogue_task = texts;
            dialogue_task["distillation"]["tasks"] = parse("[\"summary\"]");
            json other_share = texts;
            other_share["distillation"]["share"] = 0.3;
            json no_share_rule = texts;
            no_share_rule["rules"].erase("generated_share");
            json pairs = texts;
            pairs["distillation"]["samples"] = 2;
            pairs["distillation"]["preferences"] = true;
            json texts_tuning = texts;
            texts_tuning["objective"] = "fine_tuning";
            json texts_flag = judged;
            texts_flag["distillation"]["texts"] = true;
            json wide = texts;
            wide["rules"]["generated_share"] = 0.6;
            wide["distillation"]["share"] = 0.6;
            check(throws([&] { sign_envelope(make(session, "description", 8, one_sample), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 8, five), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 8, dialogue_task), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 8, other_share), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 8, no_share_rule), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 8, pairs), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 8, texts_tuning), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 8, texts_flag), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 8, wide), master); }),
                "the pairs need two answers and dialogues, four answers at most, and the texts of a foundation take "
                "their tasks and the share its rules give, from 0.05 to 0.5, in a foundation alone");

            // The probabilities of the teachers (0.17.0) go with the answers of dialogues, never with the texts of a
            // foundation nor with a session of adapters.
            json scored = judged;
            scored["distillation"]["probabilities"] = true;
            json scored_texts = texts;
            scored_texts["distillation"]["probabilities"] = true;
            json adapters = judged;
            adapters["architecture"]["id"] = "adapters";
            adapters["base_model"] = parse("{\"id\":\"model-a\",\"name\":\"Model A\",\"digest\":\"" +
                std::string(64, 'a') + "\",\"bytes\":1000000,\"vocabulary\":32000}");
            adapters["adapters"] = parse("{\"method\":\"lora\",\"rank\":4,\"alpha\":8,\"feed_forward\":true,"
                "\"max_width\":0,\"blocks\":[[64,64],[64,256]]}");
            json scored_adapters = adapters;
            scored_adapters["distillation"]["probabilities"] = true;
            check(!throws([&] { sign_envelope(make(session, "description", 9, scored), master); }) &&
                  !throws([&] { sign_envelope(make(session, "description", 9, adapters), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 9, scored_texts), master); }) &&
                  throws([&] { sign_envelope(make(session, "description", 9, scored_adapters), master); }),
                "the probabilities of the teachers travel with dialogues, without the texts of a foundation nor "
                "adapters");
        }
        // A session that opens no round tells its members the pace to keep until the next one (0.10.0).
        {
            const json idle = parse("{\"poll\":900,\"reason\":\"paused\"}");
            std::string why;
            try { open_signed(sign_envelope(make(session, "idle", 5, idle), master), master.public_der()); }
            catch (const std::exception& x) { why = x.what(); }
            sender_role role = sender_role::student;
            check(why.empty() && known_message_type("idle", role) && role == sender_role::master,
                "a master tells its members that no round opens for a while" +
                (why.empty() ? std::string() : " (" + why + ")"));
            json fast = idle;
            fast["poll"] = 9;
            json slow = idle;
            slow["poll"] = 3601;
            json other = idle;
            other["reason"] = "holiday";
            json more = idle;
            more["until"] = 1;
            check(throws([&] { sign_envelope(make(session, "idle", 6, fast), master); }) &&
                  throws([&] { sign_envelope(make(session, "idle", 6, slow), master); }) &&
                  throws([&] { sign_envelope(make(session, "idle", 6, other), master); }) &&
                  throws([&] { sign_envelope(make(session, "idle", 6, more), master); }),
                "an idle message gives a pace of 10 seconds to an hour and a reason of its list, and nothing else");
        }
        // The teachers of a member, sealed for it, and where its generation stands in its report.
        {
            json t = parse("{\"student\":\"0123456789abcdef0123456789abcdef\",\"revision\":1,\"rule\":\"draw\","
                "\"teachers\":[{\"model\":\"qwen3-8b-instruct\",\"weight\":2},"
                "{\"model\":\"mistral-small_3.1\",\"weight\":0.5}]}");
            std::string why;
            try { open_signed(sign_envelope(make(session, "teacher", 5, t), master), master.public_der()); }
            catch (const std::exception& x) { why = x.what(); }
            check(why.empty(), "the teachers of a member travel" + (why.empty() ? std::string() : " (" + why + ")"));
            sender_role role = sender_role::student;
            check(known_message_type("teacher", role) && role == sender_role::master,
                "only a master sends teachers");
            json none = t;
            none["teachers"] = json::array();
            json twice = t;
            twice["teachers"].at(1)["model"] = "qwen3-8b-instruct";
            json heavy = t;
            heavy["teachers"].at(0)["weight"] = 101;
            json path = t;
            path["teachers"].at(0)["model"] = "../models/qwen";
            json dots = t;
            dots["teachers"].at(0)["model"] = "..";
            json rule = t;
            rule["rule"] = "choice";
            check(throws([&] { sign_envelope(make(session, "teacher", 6, none), master); }) &&
                  throws([&] { sign_envelope(make(session, "teacher", 6, twice), master); }) &&
                  throws([&] { sign_envelope(make(session, "teacher", 6, heavy), master); }) &&
                  throws([&] { sign_envelope(make(session, "teacher", 6, path), master); }) &&
                  throws([&] { sign_envelope(make(session, "teacher", 6, dots), master); }) &&
                  throws([&] { sign_envelope(make(session, "teacher", 6, rule), master); }),
                "the teachers of a member are one to eight models, each once and opening with a letter or a digit, "
                "of a weight up to 100, under a rule of the list");
            const std::string drawn = drawn_teacher(t, "0123456789abcdef");
            int first = 0;
            for (int k = 0; k < 400; ++k)
            {
                json r = t;
                r["revision"] = k + 1;
                first += drawn_teacher(r, to_hex(random_bytes(8))) == "qwen3-8b-instruct";
            }
            json one = t;
            one["teachers"].elements().pop_back();
            check(drawn == drawn_teacher(t, "0123456789abcdef") && first > 280 && first < 360 &&
                  drawn_teacher(one, "0123456789abcdef") == "qwen3-8b-instruct" && drawn_teacher(json(), "x").empty(),
                "a student draws its teacher by the weights, the same one for the same revision (" +
                std::to_string(first) + " of 400 for a weight of 4 to 1)");
            json report = parse("{\"tokens\":10,\"seconds\":0,\"pauses\":0,\"epsilon\":0,\"storage\":\"ok\","
                "\"teacher\":{\"state\":\"unavailable\",\"reason\":\"license\",\"dialogues\":64}}");
            check(!throws([&] { open_signed(sign_envelope(make(session, "report", 2, report), student),
                student.public_der()); }), "a report tells where the generation stands");
            json uneven = report;
            uneven["teacher"]["dialogues"] = 65;
            json reasonless = report;
            reasonless["teacher"].erase("reason");
            json named = report;
            named["teacher"]["model"] = "qwen3-8b-instruct";
            json ready_reason = report;
            ready_reason["teacher"]["state"] = "ready";
            check(throws([&] { sign_envelope(make(session, "report", 3, uneven), student); }) &&
                  throws([&] { sign_envelope(make(session, "report", 3, reasonless), student); }) &&
                  throws([&] { sign_envelope(make(session, "report", 3, named), student); }) &&
                  throws([&] { sign_envelope(make(session, "report", 3, ready_reason), student); }),
                "a report gives a power of two of dialogues, the reason of an unavailable teacher alone, and no model");
        }
    }

    /*
        Binary streams where the component reads messages (0.19.0): random bytes, and signed messages with bytes
        changed, inserted or cut, are refused by an exception, the one message as it was signed alone opening; a
        document whose text holds a NUL, bytes outside UTF-8 or control characters is refused where it reads text,
        and a text accepted; a sealed object whose chunks are random bytes opens nothing.
    */
    void test_binary_streams()
    {
        const key_pair master = key_pair::generate();
        const std::string session = new_identifier();
        json body = json::object();
        body["round"] = 3;
        body["digest"] = "0123456789abcdef";
        body["inner_steps"] = 25;
        body["deadline"] = 1764203600;
        const std::string blob = sign_envelope(make(session, "round", 1, body), master);
        dlib::rand rnd(32);
        const auto any_bytes = [&rnd](size_t n) {
            std::string out(n, '\0');
            for (char& c : out)
                c = static_cast<char>(rnd.get_random_32bit_number() & 0xff);
            return out;
        };
        int opened = 0, refused = 0;
        for (int k = 0; k < 1500; ++k)
        {
            std::string b = k < 500 ? any_bytes(1 + rnd.get_random_32bit_number() % 600) : blob;
            if (k >= 500)
            {
                const size_t at = rnd.get_random_32bit_number() % b.size();
                if (k % 3 == 0)
                    b[at] = static_cast<char>(b[at] ^ (1 + rnd.get_random_32bit_number() % 255));
                else if (k % 3 == 1)
                    b.insert(at, 1, static_cast<char>(rnd.get_random_32bit_number() & 0xff));
                else
                    b.resize(at);
            }
            if (throws([&] { open_signed(b, master.public_der()); }))
                ++refused;
            else
                ++opened;
            throws([&] { signer_of(b); });
        }
        check(opened == 0 && refused == 1500 && !throws([&] { open_signed(blob, master.public_der()); }),
            "random bytes and signed messages changed, lengthened or cut are refused (" + std::to_string(refused) +
            " of 1500), the message as signed opening");
        /*
            The documents as they travel, their bytes as they are, the JSON text written by hand: dump() writes
            U+FFFD in place of the bytes outside UTF-8.
        */
        const auto read_name = [](const std::string& name) {
            const json doc = parse_canonical("{\"name\":\"" + name + "\"}", 1000);
            strict_object o(doc, "doc", 8);
            return o.text("name", 100);
        };
        bool texts = true;
        for (const std::string& t : {std::string("a\0b", 3), std::string("a\\u0000b"), std::string("\xff\xfe"),
                std::string("\xc0\x80"), std::string("\xed\xa0\x80"), std::string("\xe2\x82"),
                std::string("\xf4\x90\x80\x80"), std::string("\\u001b[2J"), std::string("\xc2\x85")})
            texts = texts && throws([&] { read_name(t); });
        std::string read;
        check(texts && !throws([&] { read = read_name("\xc3\xa9t\xc3\xa9 \xf0\x9f\x98\x80"); }) &&
            read == "\xc3\xa9t\xc3\xa9 \xf0\x9f\x98\x80",
            "a document whose text holds a NUL, bytes outside UTF-8 or control characters is refused, a text read");
        // The text of a document (utf8_text()): UTF-8 without a NUL character, its other control characters kept.
        bool rule = true;
        for (const std::string& t : {std::string("a\0b", 3), std::string("\xe2\x82"), std::string("\x80"),
                std::string("\xf8\x88\x80\x80\x80"), std::string("\xc0\x80"), std::string("\xed\xa0\x80"),
                std::string("\xf4\x90\x80\x80")})
            rule = rule && !utf8_text(t);
        for (const std::string& t : {std::string(), std::string("\xf4\x8f\xbf\xbf"), std::string("\xc2\x85"),
                std::string("\x1b[2J"), std::string("\x7f"), std::string("tab\tpage\f\x1e\x1f")})
            rule = rule && utf8_text(t);
        check(rule, "the text of a document is UTF-8 without a NUL character, its other control characters kept");
        // The text form of bytes (text_form()): each NUL character and each byte outside UTF-8 written U+FFFD.
        const std::string fffd = "\xef\xbf\xbd";
        bool form = text_form(std::string("a\0b", 3)) == "a" + fffd + "b" &&
            text_form("\xff\xc0\x80" "c") == fffd + fffd + fffd + "c" &&
            text_form("\xed\xa0\x80") == fffd + fffd + fffd && text_form("\xe2\x82") == fffd + fffd &&
            text_form("\xc3\xa9t\xc3\xa9 \x1b\t") == "\xc3\xa9t\xc3\xa9 \x1b\t";
        for (int k = 0; k < 200; ++k)
            form = form && utf8_text(text_form(any_bytes(1 + rnd.get_random_32bit_number() % 512)));
        check(form, "the text form of bytes writes each NUL character and each byte outside UTF-8 as U+FFFD");
        const std::string object_id = new_identifier();
        const std::string content_key = random_bytes(32);
        const std::string content = random_bytes(2500);
        const sealed_object so = seal_object(content, "delta", object_id, object_key_for(content_key, object_id), 1000);
        bool chunks = true;
        for (int k = 0; k < 50; ++k)
        {
            std::vector<std::string> c = so.chunks;
            c[rnd.get_random_32bit_number() % c.size()] = any_bytes(1 + rnd.get_random_32bit_number() % 1100);
            chunks = chunks && throws([&] { open_object(so.manifest, c, object_key_for(content_key, object_id)); });
        }
        std::string opened_content;
        check(chunks && !throws([&] {
                opened_content = open_object(so.manifest, so.chunks, object_key_for(content_key, object_id));
            }) && opened_content == content,
            "a sealed object whose chunks are random bytes opens nothing, the object as sealed opening");
    }

    void test_journal(const std::string& work)
    {
        const std::string path = join_path(work, "state/training.db");
        long long first = 0, file = 0;
        {
            journal j(path);
            file_entry e0;
            first = j.begin("subscribe", "s1", parse("{\"step\":1}"));
            const long long second = j.begin("purge", "s1", json::object());
            j.finish(second);
            j.put("role", "student");
            j.put("policy.s1", "{}");
            j.put("policy.s2", "{}");
            file = j.enter_file("s1", "models/s1/state.dat", "models/s1/state.dat.part-1", 100);
            j.complete_file(file, 90, "abc");
            j.enqueue("s1", "unsubscribe", std::string("\x00\x01\x02", 3));
            check(throws([&] { j.enter_file("s1", "models/s1/state.dat", "x", 1); }), "a path is entered once");
            check(j.enter_file("s1", "models/s1/more.dat", "models/s1/more.dat.part-1", 60, std::string(), 150) == -1,
                "an entry the budget cannot hold besides the registry is refused with its check");
            check(!j.find_file("models/s1/more.dat", e0), "and nothing is entered");
            check(throws([&] { j.transaction([&] { j.put("role", "master"); throw std::runtime_error("stop"); }); }),
                "a failed transaction throws");
            std::string role;
            check(j.get("role", role) && role == "student", "and leaves nothing of its changes");
        }
        journal j(path);
        const std::vector<intent> p = j.pending();
        check(p.size() == 1 && p[0].id == first && p[0].payload["step"].as_int() == 1,
            "an unfinished intent outlives the reopening, a finished one does not");
        std::string v;
        check(j.get("role", v) && v == "student", "named values outlive it");
        j.erase_prefix("policy.");
        check(!j.get("policy.s1", v) && !j.get("policy.s2", v) && j.get("role", v), "values erased by their prefix");
        file_entry e;
        check(j.find_file("models/s1/state.dat", e) && e.complete && e.size == 90 && j.registered_bytes() == 100,
            "the registry keeps its files and counts their reservation");
        // The total the journal keeps follows its registry (0.10.0): entries, completions beyond the reservation,
        // removals, a transaction undone, a reopening.
        {
            const auto summed = [&] {
                dlib::database db(path);
                dlib::statement st(db, "SELECT COALESCE(SUM(MAX(planned, size)), 0) FROM files");
                st.exec();
                return st.move_next() ? st.get_column_as_int64(0) : -1LL;
            };
            const long long grown = j.enter_file("s1", "models/s1/grown.dat", "models/s1/grown.dat.part-1", 10);
            j.complete_file(grown, 70, "def");
            const long long gone = j.enter_file("s1", "models/s1/gone.dat", "models/s1/gone.dat.part-1", 25);
            bool kept = j.registered_bytes() == summed() && j.registered_bytes() == 195;
            j.forget_file(gone);
            kept = kept && j.registered_bytes() == summed() && j.registered_bytes() == 170;
            check(throws([&] {
                j.transaction([&] {
                    j.enter_file("s1", "models/s1/undone.dat", "models/s1/undone.dat.part-1", 500);
                    throw std::runtime_error("stop");
                });
            }) && j.registered_bytes() == summed() && j.registered_bytes() == 170 && kept,
                "the total of the registry follows its entries, completions, removals and transactions undone");
            journal again(path);
            check(again.registered_bytes() == 170 && again.enter_file("s1", "models/s1/late.dat",
                "models/s1/late.dat.part-1", 31, std::string(), 200) == -1,
                "a journal opened again counts the same total, against which the budget refuses an entry");
            j.forget_file(grown);
        }
        const std::vector<outgoing> o = j.outbox();
        check(o.size() == 1 && o[0].blob == std::string("\x00\x01\x02", 3), "the outbox keeps its messages as bytes");
        j.acknowledge(o[0].id);
        check(j.outbox().empty(), "an acknowledged message leaves it");
        // The pages a purge frees go back to the disk.
        for (int k = 0; k < 2000; ++k)
        {
            document_record d;
            d.session = "s9";
            d.id = std::to_string(k);
            d.entry = std::string(400, 'x');
            d.used = true;
            j.put_document(d);
        }
        // An area holds documents in use while one of them is used, whatever the documents set aside (0.11.0).
        {
            document_record aside;
            aside.session = "s10";
            aside.id = "1";
            aside.entry = "x";
            j.put_document(aside);
            const bool aside_only = !j.holds_documents("s10");
            aside.used = true;
            j.put_document(aside);
            check(j.holds_documents("s9") && aside_only && j.holds_documents("s10") && !j.holds_documents("s11"),
                "an area holds documents while one of them is in its corpus, those set aside counting for nothing");
            j.erase_documents("s10");
        }
        j.erase_documents("s9");
        j.compact();
        {
            dlib::database db(path);
            dlib::statement st(db, "PRAGMA freelist_count");
            st.exec();
            check(st.move_next() && st.get_column_as_int(0) == 0,
                "a compaction gives every page freed back to the disk");
        }
        // The intents done go after intent_days, those pending stay whatever their age.
        const long long held = j.intents_held();
        j.prune(std::time(nullptr) + 1);
        const std::vector<intent> still = j.pending();
        check(held == 2 && j.intents_held() == 1 && still.size() == 1 && still[0].id == first,
            "the intents done go from the journal after their days, the pending ones stay");
        // The events of the roles (0.10.0): pages the newest first, chosen by role and words, the oldest going
        // beyond what is kept, numbers never given twice.
        {
            std::vector<std::pair<long long, std::string>> told;
            for (int k = 0; k < 30; ++k)
                told.emplace_back(1000 + k, (k % 3 == 0 ? "master: round " : k % 3 == 1 ? "student: step " :
                    "the service ") + std::to_string(k) + (k == 7 ? " Relay refused" : ""));
            j.add_events(told, 25);
            const std::vector<journal_event> newest = j.events(0, 10, "", "");
            check(newest.size() == 10 && newest[0].text == "the service 29" && newest[0].at == 1029 &&
                newest[9].text == "the service 20" && j.count_events("", "") == 25,
                "the newest events come first, the oldest beyond those kept gone");
            const std::vector<journal_event> next = j.events(newest.back().id, 10, "", "");
            check(next.size() == 10 && next[0].text == "student: step 19" && next[0].id < newest.back().id,
                "the next page begins below the last event of the page before");
            const std::vector<journal_event> masters = j.events(0, 100, "master", "");
            bool only = !masters.empty();
            for (const journal_event& e : masters)
                only = only && e.text.compare(0, 8, "master: ") == 0;
            check(only && masters.size() == 8 && j.count_events("master", "") == 8 &&
                j.count_events("service", "") == 9 && j.count_events("student", "") == 8,
                "a role chooses its events, the service those of neither role");
            check(j.events(0, 5, "", "relay REFUSED").size() == 1 && j.count_events("student", "refused") == 1 &&
                j.count_events("master", "refused") == 0, "words choose the events that hold them, case aside");
            j.add_events({{1100, "student: the computer \xC3\xA9l\xC3\xA8ve-\xC5\x93uvre left"}}, 25);
            check(j.count_events("", "\xC3\x89L\xC3\x88VE-\xC5\x92UVRE") == 1 &&
                j.count_events("", "\xC3\xA9l\xC3\xA8ve") == 1,
                "the capitals of the letters of the languages of the window are found as their small letters");
            check(throws([&] { j.events(0, 5, "nobody", ""); }), "a role out of its list is refused");
            const long long last = newest[0].id;
            j.clear_events();
            j.add_events({{2000, "the list of events was emptied by someone"}}, 25);
            const std::vector<journal_event> after = j.events(0, 10, "", "");
            check(after.size() == 1 && after[0].id > last && j.count_events("", "") == 1,
                "an emptied list keeps none of its events and gives none of their numbers again");
        }
    }

    // A journal as the component wrote it before the versions of its tables, with what later versions lack or add.
    void write_former_journal(const std::string& path)
    {
        dlib::database db(path);
        db.exec("CREATE TABLE intents (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, session TEXT NOT NULL,"
            " payload TEXT NOT NULL, created INTEGER NOT NULL, done INTEGER NOT NULL DEFAULT 0)");
        // A value a later version requires, left empty here.
        db.exec("CREATE TABLE named (name TEXT PRIMARY KEY, value TEXT)");
        // A column the later versions dropped, and none of the one they added.
        db.exec("CREATE TABLE files (id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT NOT NULL, path TEXT NOT NULL "
            "UNIQUE, temp TEXT NOT NULL, planned INTEGER NOT NULL, size INTEGER NOT NULL DEFAULT 0, legacy TEXT, "
            "complete INTEGER NOT NULL DEFAULT 0)");
        db.exec("CREATE TABLE outbox (id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT NOT NULL, kind TEXT NOT NULL,"
            " blob BLOB NOT NULL, created INTEGER NOT NULL)");
        db.exec("CREATE TABLE documents (session TEXT NOT NULL, id TEXT NOT NULL, entry BLOB NOT NULL, used INTEGER "
            "NOT NULL, updated INTEGER NOT NULL, PRIMARY KEY (session, id))");
        // A table the later versions dropped.
        db.exec("CREATE TABLE obsolete (x INTEGER)");
        db.exec("INSERT INTO obsolete (x) VALUES (1), (2)");
        db.exec("INSERT INTO intents (kind, session, payload, created, done) VALUES "
            "('subscribe', 's1', '{\"step\":2}', 1000, 0), ('purge', 's1', '{}', 900, 1), ('gone', 's1', '{}', 9, 1)");
        // The last number the table gave stays given: the new journal gives none of the numbers of the former one.
        db.exec("DELETE FROM intents WHERE kind = 'gone'");
        db.exec("INSERT INTO named (name, value) VALUES ('role', 'student'), ('policy.s1', '{}'), ('broken', NULL)");
        db.exec("INSERT INTO files (session, path, temp, planned, size, legacy, complete) VALUES "
            "('s1', 'models/s1/state.dat', 'models/s1/state.dat.part', 100, 90, 'old', 1)");
        {
            dlib::statement st(db, "INSERT INTO outbox (session, kind, blob, created) "
                "VALUES ('s1', 'unsubscribe', ?, 5)");
            const std::string bytes("\x00\x01\xff", 3);
            st.bind_blob(1, std::vector<char>(bytes.begin(), bytes.end()));
            st.exec();
        }
        {
            dlib::statement st(db, "INSERT INTO documents (session, id, entry, used, updated) "
                "VALUES ('s1', 'd1', ?, 1, 7)");
            const std::string bytes("\x10\x00\x20", 3);
            st.bind_blob(1, std::vector<char>(bytes.begin(), bytes.end()));
            st.exec();
        }
    }

    int file_version(const std::string& path)
    {
        dlib::database db(path);
        dlib::statement st(db, "PRAGMA user_version");
        st.exec();
        return st.move_next() ? st.get_column_as_int(0) : -1;
    }

    void test_journal_migration(const std::string& work)
    {
        const std::string state = join_path(work, "migration-state");
        make_dirs(state);
        const std::string path = join_path(state, "training.db");
        write_former_journal(path);
        json report;
        {
            journal j(path);
            report = j.migration();
            const std::vector<intent> p = j.pending();
            std::string role, v;
            file_entry f;
            const std::vector<outgoing> o = j.outbox();
            const std::vector<document_record> d = j.documents("s1");
            const long long next = j.begin("after", "s1", json::object());
            j.finish(next);
            check(next == 4, "the numbers the former journal gave are given no more");
            check(report["from"].as_int() == 1 && report["to"].as_int() == journal_version && p.size() == 1 &&
                  p[0].payload["step"].as_int() == 2 && j.get("role", role) && role == "student" &&
                  !j.get("broken", v) && j.find_file("models/s1/state.dat", f) && f.complete && f.size == 90 &&
                  f.sha256.empty() && o.size() == 1 && o[0].blob == std::string("\x00\x01\xff", 3) && d.size() == 1 &&
                  d[0].entry == std::string("\x10\x00\x20", 3) && d[0].used,
                "a journal of a former version comes to this one with every row it can keep, blobs included");
        }
        const json& files = report["tables"]["files"];
        const json& named = report["tables"]["named"];
        bool obsolete_said = false, refusal_said = false;
        for (const json& n : report["notes"].elements())
        {
            obsolete_said = obsolete_said || n.as_string().find("table obsolete: dropped, its rows kept") == 0;
            refusal_said = refusal_said || n.as_string().find("table named: row 3 refused") == 0;
        }
        check(files["read"].as_int() == 1 && files["written"].as_int() == 1 && files["dropped_columns"].size() == 1 &&
              files["dropped_columns"][0].as_string() == "legacy" && files["added_columns"].size() == 1 &&
              files["added_columns"][0].as_string() == "sha256" && named["read"].as_int() == 3 &&
              named["written"].as_int() == 2 && named["refused"].as_int() == 1 && obsolete_said && refusal_said &&
              !report["partial"].as_bool(true),
            "its report counts the rows read, written and refused, and names the columns and tables dropped or added");
        const std::string folder = report["folder"].as_string();
        std::string text;
        const json exported = read_file(join_path(folder, "export.json"), text) ? json::parse_or_null(text) : json();
        check(file_exists(report["backup"].as_string()) && file_version(report["backup"].as_string()) == 0 &&
              exported["tables"]["obsolete"]["rows"].size() == 2 && file_exists(join_path(folder, "report.json")) &&
              file_exists(join_path(join_path(state, "migration"), "last.json")) &&
              file_version(path) == journal_version,
            "the export keeps every row of the former journal, the former file stays beside it, and the new one takes "
            "the version of this program");
        {
            journal again(path);
            check(again.migration()["from"].as_int() == journal_version && !again.migration().contains("folder"),
                "a journal of this version opens without a migration");
        }
        // The copies of the rows go once their days passed or a purge came; the reports stay.
        retire_migration_copies(path, std::time(nullptr) - migration_copy_days * 86400);
        const bool copies_kept = file_exists(join_path(folder, "export.json")) &&
            file_exists(report["backup"].as_string());
        retire_migration_copies(path, std::time(nullptr) + 1);
        check(copies_kept && !file_exists(join_path(folder, "export.json")) &&
              !file_exists(report["backup"].as_string()) && file_exists(join_path(folder, "report.json")),
            "the export and the former file of a migration go after their days or at a purge, its report stays");
        // A migration that cannot write its export leaves the former journal as it was, and runs again later.
        const std::string blocked = join_path(work, "migration-blocked");
        make_dirs(blocked);
        const std::string former = join_path(blocked, "training.db");
        write_former_journal(former);
        write_text(join_path(blocked, "migration"), "x");
        check(throws([&] { journal j(former); }) && file_version(former) == 0, "a migration cut short leaves the "
            "former journal as it was");
        remove_file(join_path(blocked, "migration"));
        // A migration that fails once its folder is made leaves no copy of the rows and no new file behind it: a
        // folder that holds a file stands where its new file would go.
        make_dirs(join_path(former + ".new", "held"));
        const bool failed = throws([&] { journal j(former); });
        size_t left = 0;
        for (const std::string& name : list_dir(join_path(blocked, "migration")))
            left += dir_exists(join_path(join_path(blocked, "migration"), name)) ? 1 : 0;
        check(failed && left == 0 && file_version(former) == 0 && !file_exists(former + ".new-journal"),
            "a migration that fails takes its copies of the rows away, the former journal as it was");
        remove_tree(former + ".new");
        {
            journal j(former);
            check(j.migration()["from"].as_int() == 1 && file_version(former) == journal_version,
                "and runs again at the next opening");
        }
        // A migration whose program ended before its report (stopped at the end of its wait, killed) left its copies
        // of the rows in a folder without a report: the next opening removes it.
        const std::string unfinished = join_path(join_path(blocked, "migration"), "20000101-000000-0123abcd");
        make_dirs(unfinished);
        write_text(join_path(unfinished, "export.json.part"), "{");
        write_text(join_path(unfinished, "training.db.v1"), "x");
        remove_file(former);
        write_former_journal(former);
        {
            journal j(former);
            check(!dir_exists(unfinished) && j.migration()["from"].as_int() == 1 &&
                  file_version(former) == journal_version,
                "the copies of the rows that a migration ended before its report left go at the next opening");
        }
#if !defined(_WIN32)
        // Two programs never migrate one journal together: the second one stops at once, the journal as it was.
        {
            remove_file(former);
            write_former_journal(former);
            const int fd = ::open((former + ".lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
            const bool held = fd >= 0 && ::flock(fd, LOCK_EX | LOCK_NB) == 0;
            bool stopped = false;
            try
            {
                journal j(former);
            }
            catch (const std::exception& e)
            {
                stopped = std::string(e.what()).find("another program migrates") != std::string::npos;
            }
            if (fd >= 0)
                ::close(fd);
            const bool unchanged = file_version(former) == 0;
            journal j(former);
            check(held && stopped && unchanged && file_version(former) == journal_version,
                "a second migration of one journal stops at once, the journal as it was, and runs once the first ends");
        }
#endif
        // The last migrations stay; a journal of a later version is refused.
        for (int k = 0; k < migrations_kept + 1; ++k)
        {
            remove_file(path);
            write_former_journal(path);
            journal j(path);
        }
        size_t folders = 0;
        for (const std::string& name : list_dir(join_path(state, "migration")))
            folders += dir_exists(join_path(join_path(state, "migration"), name)) ? 1 : 0;
        {
            dlib::database db(path);
            db.exec("PRAGMA user_version = 99");
        }
        check(folders == static_cast<size_t>(migrations_kept) && throws([&] { journal j(path); }),
            "the last migrations stay, and a journal of a later version is refused");
    }

    // The datasets a student keeps between the sessions of one schema (D15).
    void test_datasets()
    {
        json record = json::object();
        const json rules = json::object();
        const std::string master(64, 'a'), other_master(64, 'b'), lineage(32, '1'), corpus(64, 'c');
        const long long day = 86400, t0 = 1000000;
        std::string first, second, again;
        {
            dataset_registry sets(record["datasets"]);
            first = sets.assign("s1", master, lineage, 0, rules, corpus, "p1", t0);
            sets.inventoried(first, t0 + 10, 3);
        }
        const bool held = record["datasets"][first]["held"].as_string() == "s1";
        {
            dataset_registry sets(record["datasets"]);
            sets.release(first, t0 + 20, true);
            second = sets.assign("s2", master, lineage, 0, rules, corpus, "p1", t0 + 30);
        }
        check(first.size() == 32 && held && second == first && record["datasets"][first]["documents"].as_int() == 3 &&
              record["datasets"][first]["held"].as_string() == "s2",
            "a dataset stays for the next session of its schema, with what its inventory found");
        // A dataset taken back keeps its worker waiting for a first inventory, whether one of it ended or a pass cut
        // short alone kept its documents; a dataset that holds none and was never inventoried keeps it from nothing.
        {
            json fresh = json::object();
            dataset_registry sets(fresh);
            const std::string area = sets.assign("s6", master, lineage, 0, rules, corpus, "p1", t0 + 35);
            check(waits_first_inventory(record["datasets"][first], false) &&
                  waits_first_inventory(sets.find(area), true) && !waits_first_inventory(sets.find(area), false),
                "a subscription that takes back a dataset with documents waits for its first inventory, whatever the "
                "inventories of its former one");
        }
        {
            dataset_registry sets(record["datasets"]);
            const std::string another = sets.assign("s3", master, lineage, 0, rules, std::string(64, 'd'), "p1",
                t0 + 40);
            check(another != first && record["datasets"].size() == 2 &&
                  !record["datasets"][first].contains("held") && record["datasets"][first]["purge"].as_bool(false),
                "another policy for the documents of a schema takes another dataset, the former one of the schema "
                "going and a dataset left held being released");
        }
        {
            // A reset of the master: the datasets of its schema go, those of another master stay.
            dataset_registry sets(record["datasets"]);
            const std::string foreign = sets.assign("s4", other_master, lineage, 0, rules, corpus, "p1", t0 + 50);
            sets.release(foreign, t0 + 51, true);
            again = sets.assign("s5", master, lineage, 1, rules, corpus, "p1", t0 + 60);
            bool changed = false;
            const std::string next = sets.due(t0 + 61, &changed);
            check(again != first && record["datasets"][first]["purge"].as_bool(false) &&
                  !record["datasets"][foreign]["purge"].as_bool(false) && !next.empty() &&
                  record["datasets"][next]["purge"].as_bool(false) && next != again,
                "a reset of the master sets the datasets of its schema to purge, and none of another master");
            while (true)
            {
                const std::string area = sets.due(t0 + 62, nullptr);
                if (area.empty())
                    break;
                sets.forget(area);
            }
            check(!record["datasets"].contains(first) && record["datasets"].contains(foreign) &&
                  record["datasets"].contains(again),
                "a dataset leaves the registry once its purge ended");
            // A held dataset is never purged: neither its days nor a request of the administrator reach it.
            bool set = false;
            const std::string late = sets.due(t0 + 60 + 40 * day, &set);
            check(set && late == foreign && !record["datasets"][again]["purge"].as_bool(false) &&
                  sets.purge_all() == 2 && !record["datasets"][again]["purge"].as_bool(false),
                "a dataset unused for its days goes, the one a subscription holds stays until its end");
            sets.forget(foreign);
            sets.release(again, t0 + 70, true);
            check(record["datasets"][again]["purge"].as_bool(false) && sets.due(t0 + 71, nullptr) == again,
                "a purge asked during a subscription reaches its dataset at its end");
            sets.forget(again);
        }
        {
            // A policy changed during the subscription, a hold no subscription takes, another processing.
            dataset_registry sets(record["datasets"]);
            const std::string left = sets.assign("s20", master, std::string(31, '3') + "0", 0, rules, corpus, "p1",
                t0 + 200);
            sets.release(left, t0 + 201, false);
            const bool policy_gone = record["datasets"][left]["purge"].as_bool(false);
            sets.forget(left);
            const std::string stale = sets.assign("s21", master, std::string(31, '3') + "1", 0, rules, corpus, "p1",
                t0 + 210);
            sets.hold_only(std::string());
            const bool released = !record["datasets"][stale].contains("held");
            const size_t other = sets.processing("p2");
            check(policy_gone && released && other >= 1 && record["datasets"][stale]["purge"].as_bool(false),
                "a policy changed during a subscription, a hold no subscription takes and another processing each "
                "let the purge reach a dataset");
            const std::string fresh = sets.assign("s22", master, std::string(31, '3') + "2", 0, rules, corpus, "p2",
                t0 + 220);
            size_t older = 0;
            for (const auto& entry : record["datasets"].items())
                older += entry.first != fresh && !entry.second["purge"].as_bool(false) ? 1 : 0;
            check(older == 0, "a dataset given under another processing sets to purge every dataset read before it");
        }
        {
            // A purge that failed waits for its own time, the other purges going on.
            json other = json::object();
            dataset_registry sets(other);
            for (int k = 0; k < 2; ++k)
            {
                const std::string area = sets.assign("s3" + std::to_string(k), master, std::string(31, '4') +
                    std::to_string(k), 0, rules, corpus, "p1", t0);
                sets.release(area, t0, true);
            }
            const bool both = sets.purge_all() == 2;
            const std::string failed = sets.due(t0 + 1, nullptr);
            sets.retry(failed, t0 + 600);
            const std::string next = sets.due(t0 + 2, nullptr);
            sets.forget(next);
            const bool waits = sets.due(t0 + 3, nullptr).empty();
            sets.retry_all();
            check(both && !failed.empty() && !next.empty() && next != failed && waits &&
                  sets.due(t0 + 4, nullptr) == failed,
                "a purge that failed waits for its own time, the other purges going on, and an administrator takes "
                "it again at once");
        }
        {
            // Beyond max_datasets, the least used go.
            dataset_registry sets(record["datasets"]);
            std::vector<std::string> areas;
            for (int k = 0; k < static_cast<int>(max_datasets) + 2; ++k)
            {
                const std::string area = sets.assign("s" + std::to_string(10 + k), master,
                    std::string(31, '2') + std::to_string(k), 0, rules, corpus, "p1", t0 + 100 + k);
                sets.release(area, t0 + 100 + k, true);
                areas.push_back(area);
            }
            size_t kept = 0;
            for (const auto& entry : record["datasets"].items())
                kept += entry.second["purge"].as_bool(false) ? 0 : 1;
            check(kept == max_datasets && record["datasets"][areas[0]]["purge"].as_bool(false) &&
                  record["datasets"][areas[1]]["purge"].as_bool(false) &&
                  !record["datasets"][areas.back()]["purge"].as_bool(false),
                "beyond the datasets a computer keeps, the least used go");
            // A local policy that would read the documents otherwise purges what it read before.
            const size_t set = sets.purge_unless([&](const json& d) { return d["lineage"].as_string() !=
                std::string(31, '2') + std::to_string(max_datasets + 1); });
            check(set == 1 && record["datasets"][areas.back()]["purge"].as_bool(false),
                "a dataset whose policy would read its documents otherwise goes");
        }
    }

    void test_workspace(const std::string& work)
    {
        const std::string root = join_path(work, "ws");
        const std::string install = to_hex(random_bytes(16));
        check(!throws([&] { workspace::create(root, install); }), "a workspace is created in a new folder");
        check(throws([&] { workspace::create(root, install); }), "not again over it");
        make_dirs(join_path(work, "busy"));
        write_text(join_path(work, "busy/file.txt"), "x");
        check(throws([&] { workspace::create(join_path(work, "busy"), install); }), "nor in a folder that holds files");
        journal j(join_path(work, "ws-state/training.db"));
        check(throws([&] { workspace w(root, to_hex(random_bytes(16)), j, 1 << 20); }),
            "a workspace marked by another installation is refused");
        workspace w(root, install, j, 4096);
        const std::string s1 = new_identifier(), s2 = new_identifier();
        check(!throws([&] { w.write_file(s1, "models/" + s1 + "/state.dat", std::string(1000, 'a')); }),
            "a file is written in its session folder");
        check(w.read_file("models/" + s1 + "/state.dat", 1 << 20) == std::string(1000, 'a'), "and read back");
        check(throws([&] { w.write_file(s1, "models/" + s1 + "/state.dat", "b"); }), "a file is written once");
        check(throws([&] { w.write_file(s1, "models/" + s1 + "/big.dat", std::string(4000, 'b')); }),
            "the budget refuses what it cannot hold");
        for (const std::string& bad : { std::string("../escape.dat"), std::string("/etc/passwd"),
                 std::string("windows/system.dat"), std::string("models/.hidden"), std::string("models//x"),
                 std::string("models/a/../b"), std::string("models") })
            check(throws([&] { w.write_file(s1, bad, "x"); }), "the path " + bad + " is refused");
        w.write_file(s1, "corpus/" + s1 + "/part-1.txt", "corpus");
        w.write_file(s2, "models/" + s2 + "/state.dat", "other session");

        // A file of the session the registry does not know, and a file outside the workspace.
        write_text(join_path(root, "models/" + s1 + "/foreign.txt"), "foreign");
        const std::string outside = join_path(work, "outside");
        make_dirs(outside);
        write_text(join_path(outside, "state.dat"), "outside");
        // An entry left being written, as a power loss leaves it.
        j.enter_file(s1, "traces/" + s1 + "/t.bin", "traces/" + s1 + "/t.bin.part-0000", 10);
        make_dirs(join_path(root, "traces/" + s1));
        write_text(join_path(root, "traces/" + s1 + "/t.bin.part-0000"), "partial");

#if !defined(_WIN32)
        // A session whose folder is replaced by a link to the outside: nothing outside is removed.
        w.write_file(s2, "traces/" + s2 + "/x.bin", "x");
        remove_tree(join_path(root, "traces/" + s2));
        check(::symlink(outside.c_str(), join_path(root, "traces/" + s2).c_str()) == 0,
            "a folder is replaced by a link");
        j.enter_file(s2, "traces/" + s2 + "/state.dat", "traces/" + s2 + "/state.dat.part-1", 1);
        // A registered file replaced by a link to a file outside.
        w.write_file(s2, "tokens/" + s2 + "/w.bin", "w");
        ::unlink(join_path(root, "tokens/" + s2 + "/w.bin").c_str());
        check(::symlink(join_path(outside, "state.dat").c_str(),
                  join_path(root, "tokens/" + s2 + "/w.bin").c_str()) == 0,
            "a file is replaced by a link");
#endif

        const purge_report r1 = w.purge(s1);
        check(r1.removed == 3 && r1.refused.empty(),
            "the purge removes the files of the registry, partial ones included");
        check(r1.foreign == std::vector<std::string>({ "models/" + s1 + "/foreign.txt" }),
            "and reports the file it does not know");
        check(file_exists(join_path(root, "models/" + s1 + "/foreign.txt")), "which stays");
        check(j.files(s1).empty() && !dir_exists(join_path(root, "corpus/" + s1)) &&
            dir_exists(join_path(root, "models/" + s1)), "the empty folders go, the one with a foreign file stays");
        check(file_exists(join_path(root, "models/" + s2 + "/state.dat")), "the other session is untouched");
#if !defined(_WIN32)
        const purge_report r2 = w.purge(s2);
        check(r2.refused.size() == 3 && r2.removed == 1 && j.files(s2).size() == 3,
            "the three entries reached through links are refused and stay in the registry");
        check(read_text(join_path(outside, "state.dat")) == "outside", "and what the links lead to stays");
        check(!file_exists(join_path(root, "models/" + s2 + "/state.dat")), "the regular files of the session go");
#endif
        check(file_exists(join_path(root, ".albireo-training")), "the marker stays");

        // A forged entry that climbs out of the workspace is refused, and what it names stays.
        const std::string victim = join_path(work, "victim.txt");
        write_text(victim, "precious");
        const std::string s3 = new_identifier();
        const long long forged = j.enter_file(s3, "models/" + s3 + "/../../../victim.txt", "models/" + s3 + "/v.part-1",
            8);
        j.complete_file(forged, 8, "00");
        const purge_report r3 = w.purge(s3);
        check(r3.refused.size() == 1 && read_text(victim) == "precious", "a forged entry leading outside is refused");
        // A file already under the final name stays, without entry, and the writing fails.
        make_dirs(join_path(root, "models/" + s3));
        write_text(join_path(root, "models/" + s3 + "/taken.bin"), "theirs");
        check(throws([&] { w.write_file(s3, "models/" + s3 + "/taken.bin", "ours"); }),
            "a final name in use refuses the writing");
        file_entry taken;
        check(!j.find_file("models/" + s3 + "/taken.bin", taken) &&
              read_text(join_path(root, "models/" + s3 + "/taken.bin")) == "theirs", "and keeps no entry for it");
        check(throws([&] { w.write_file(s3, "models/" + s1 + "/x.bin", "x"); }) &&
              throws([&] { w.write_file(s3, "models/x.bin", "x"); }), "a file goes into the folder of its session");
        /*
            A crash between the rename and the completion (0.2.0): the entry planned the size and the SHA-256 of its
            file, whose final name a new writing of the same path and a purge free again; another file under that name
            stays, as a foreign file.
        */
        const std::string crashed = "models/" + s3 + "/crashed.bin";
        j.enter_file(s3, crashed, crashed + ".part-1", 4, sha256_hex("ours"));
        write_text(join_path(root, crashed), "ours");
        check(!throws([&] { w.write_file(s3, crashed, "again"); }) && w.read_file(crashed, 64) == "again",
            "a writing takes back a path that a crash left before its completion, with the file the entry planned");
        const std::string planted = "models/" + s3 + "/planted.bin";
        j.enter_file(s3, planted, planted + ".part-1", 4, sha256_hex("ours"));
        write_text(join_path(root, planted), "else");
        const purge_report r4 = w.purge(s3);
        check(read_text(join_path(root, planted)) == "else" && !file_exists(join_path(root, crashed)) &&
              std::find(r4.foreign.begin(), r4.foreign.end(), planted) != r4.foreign.end(),
            "a purge removes what the workspace wrote, and leaves a file that differs from what its entry planned");
        // Prefixes compare bytes.
        j.put("politique.\xC3\xA9t\xC3\xA9.a", "1");
        j.put("politique.\xC3\xA9t\xC3\xA9.b", "2");
        j.put("politique.ete.c", "3");
        j.erase_prefix("politique.\xC3\xA9t\xC3\xA9.");
        std::string kept;
        check(!j.get("politique.\xC3\xA9t\xC3\xA9.a", kept) && !j.get("politique.\xC3\xA9t\xC3\xA9.b", kept) &&
              j.get("politique.ete.c", kept), "a prefix beyond ASCII erases its names and no other");
    }

    /*
        What a crash leaves in a workspace (0.9.0): a marker cut short, temporary copies of it, and entries never
        completed, which the opening of the service settles.
    */
    void test_workspace_settling(const std::string& work)
    {
        const std::string install = to_hex(random_bytes(16));
        const std::string marker_text = install + "\n";
        const std::string fresh = join_path(work, "settle-fresh");
        workspace::create(fresh, install);
        check(read_text(join_path(fresh, ".albireo-training")) == marker_text && list_dir(fresh).size() == 1,
            "the marker is written whole, without a temporary copy beside it");
        const std::string missing = join_path(work, "settle-missing");
        workspace::settle_marker(missing, install);
        check(read_text(join_path(missing, ".albireo-training")) == marker_text,
            "a missing folder is made with its marker");
        // An empty marker, one cut within the identifier, one without its end of line, and one of zeros that a crash
        // of an earlier version left, are written again.
        for (const std::string& cut : { std::string(), install.substr(0, 10), install, std::string(33, '\0') })
        {
            const std::string root = join_path(work, "settle-cut-" + std::to_string(cut.size()));
            make_dirs(root);
            write_text(join_path(root, ".albireo-training"), cut);
            write_text(join_path(root, ".albireo-training.tmp-0a1b2c3d"), install.substr(0, 5));
            workspace::settle_marker(root, install);
            check(read_text(join_path(root, ".albireo-training")) == marker_text && list_dir(root).size() == 1,
                "a marker of " + std::to_string(cut.size()) + " bytes out of its form is written again, its copy "
                "removed");
        }
        const std::string copies = join_path(work, "settle-copies");
        make_dirs(copies);
        write_text(join_path(copies, ".albireo-training.tmp-01234567"), install);
        workspace::settle_marker(copies, install);
        check(read_text(join_path(copies, ".albireo-training")) == marker_text && list_dir(copies).size() == 1,
            "a folder that holds only a temporary copy takes its marker");
        // A marker of another installation stays, and so does a marker cut short in a folder that holds anything else.
        const std::string other = join_path(work, "settle-other");
        make_dirs(other);
        const std::string foreign_marker = to_hex(random_bytes(16)) + "\n";
        write_text(join_path(other, ".albireo-training"), foreign_marker);
        workspace::settle_marker(other, install);
        check(read_text(join_path(other, ".albireo-training")) == foreign_marker,
            "the marker of another installation stays");
        const std::string busy = join_path(work, "settle-busy");
        make_dirs(join_path(busy, "models"));
        write_text(join_path(busy, ".albireo-training"), "");
        workspace::settle_marker(busy, install);
        check(read_text(join_path(busy, ".albireo-training")).empty() &&
              throws([&] { journal jb(join_path(work, "settle-busy-state/training.db"));
                           workspace wb(busy, install, jb, 1 << 20); }),
            "an empty marker in a folder that holds anything else stays, and the workspace is refused");

        // The entries never completed go at the opening, with what they wrote; complete ones stay.
        journal j(join_path(work, "settle-state/training.db"));
        workspace w(fresh, install, j, 1 << 20);
        const std::string s = new_identifier();
        w.write_file(s, "models/" + s + "/kept.bin", "kept");
        const std::string renamed = "models/" + s + "/renamed.bin", cut = "corpus/" + s + "/cut.bin";
        // The rename done, the completion not.
        j.enter_file(s, renamed, renamed + ".part-1", 4, sha256_hex("ours"));
        write_text(join_path(fresh, renamed), "ours");
        // The writing cut short under its temporary name.
        j.enter_file(s, cut, cut + ".part-2", 7, sha256_hex("partial"));
        make_dirs(join_path(fresh, "corpus/" + s));
        write_text(join_path(fresh, cut + ".part-2"), "par");
        const long long before = w.used();
        const settle_report r = w.settle();
        file_entry e;
        check(r.removed == 2 && r.kept.empty() && !j.find_file(renamed, e) && !j.find_file(cut, e) &&
              !file_exists(join_path(fresh, renamed)) && !file_exists(join_path(fresh, cut + ".part-2")),
            "the opening removes the entries never completed, with their files");
        check(w.read_file("models/" + s + "/kept.bin", 64) == "kept" && w.used() == 4 && before == 15,
            "a complete file stays, and the budget counts it alone");
        check(!throws([&] { w.write_file(s, renamed, "again"); }) && w.read_file(renamed, 64) == "again",
            "the path of a removed entry is free again");
    }

    void test_feed(const std::string& work)
    {
        const key_pair publisher = key_pair::generate(), other = key_pair::generate();
        const std::string until = std::to_string(now_unix() + 86400);
        auto feed_text = [&until](const std::string& version, const std::string& file, const std::string& extra) {
            return "{\"channels\":{\"stable\":{" + extra + "\"installer\":{\"file\":\"" + file +
                   "\",\"sha256\":\"" + std::string(64, 'a') + "\",\"size\":12},\"integration\":1,"
                   "\"notes\":{\"en\":\"Fixes\",\"fr\":\"Corrections\"},\"version\":\"" + version +
                   "\"}},\"expires\":" + until + ",\"product\":\"albireo-training\"}";
        };
        const std::string body = feed_text("0.2.0", "albireo-training-setup-0.2.0.exe", "\"min_albireo\":\"1.0.30\",");
        std::string err;
        const std::string sig = sign_data(body, publisher.private_pem(), err);
        feed_entry e;
        check(read_feed(body, sig, publisher.public_pem(), e, err) && e.version == "0.2.0" && e.size == 12 &&
              e.notes["fr"].as_string() == "Corrections" && std::to_string(e.expires) == until,
            "a signed feed is read, with the time it holds until");
        std::string timeless = body;
        timeless.erase(timeless.find(",\"expires\""), std::string(",\"expires\":").size() + until.size());
        check(!read_feed(timeless, sign_data(timeless, publisher.private_pem(), err), publisher.public_pem(), e,
            err), "a feed that does not say until when it holds is refused");
        std::string changed = body;
        changed[changed.find("0.2.0")] = '9';
        check(!read_feed(changed, sig, publisher.public_pem(), e, err), "a changed feed is refused");
        check(!read_feed(body, sig, other.public_pem(), e, err), "a feed signed by another key is refused");
        check(!read_feed(body, sig, "", e, err), "without key of the component, every feed is refused");
        check(e.date.empty(), "a feed without a date reads none");
        // A feed as tools/make_feed.py writes it: indented, its texts in UTF-8, with the time it holds until.
        auto written = [](long long expires) {
            return "{\n  \"product\": \"albireo-training\",\n  \"expires\": " + std::to_string(expires) + ",\n"
                   "  \"channels\": {\n    \"stable\": {\n      \"version\": \"0.2.0\",\n"
                   "      \"date\": \"2026-12-01\",\n"
                   "      \"installer\": {\n        \"file\": \"albireo-training-setup-0.2.0.exe\",\n"
                   "        \"size\": 12,\n        \"sha256\": \"" + std::string(64, 'b') + "\"\n      },\n"
                   "      \"min_albireo\": \"1.0.29\",\n      \"integration\": 1,\n      \"notes\": {\n"
                   "        \"en\": \"First version\",\n        \"fr\": \"Premi\xC3\xA8re version\",\n"
                   "        \"de\": \"Erste Version\",\n        \"it\": \"Prima versione\",\n"
                   "        \"es\": \"Primera versi\xC3\xB3n\"\n      }\n    }\n  }\n}\n";
        };
        const std::string published = written(now_unix() + 86400), expired = written(now_unix() - 1);
        check(read_feed(published, sign_data(published, publisher.private_pem(), err), publisher.public_pem(), e,
                  err) && e.min_albireo == "1.0.29" && e.date == "2026-12-01" &&
              e.notes["es"].as_string() == "Primera versi\xC3\xB3n", "a feed as its publisher writes it is read");
        check(!read_feed(expired, sign_data(expired, publisher.private_pem(), err), publisher.public_pem(), e, err) &&
              err.find("expired") != std::string::npos, "a feed past the time it holds until is refused");
        const std::string dated = feed_text("0.2.0", "albireo-training-setup-0.2.0.exe", "\"date\":\"2026-12-01\",");
        check(read_feed(dated, sign_data(dated, publisher.private_pem(), err), publisher.public_pem(), e, err) &&
              e.date == "2026-12-01", "the day of the publication is read");
        for (const std::string& bad : {
                 feed_text("0.2.0", "..\\\\setup.exe", ""), feed_text("0.2.0", "albireo-training-setup-0.3.0.exe", ""),
                 feed_text("0.2", "albireo-training-setup-0.2.exe", "\"url\":\"https://x\","),
                 feed_text("0.2.x", "albireo-training-setup-0.2.x.exe", ""),
                 feed_text("0.2.0", "albireo-training-setup-0.2.0.exe", "\"date\":\"2026-13-01\","),
                 feed_text("0.2.0", "albireo-training-setup-0.2.0.exe", "\"date\":\"2026-1-01\","),
                 feed_text("0.2.0", "albireo-training-setup-0.2.0.exe", "\"date\":\"\",")})
        {
            // The reason comes from the call, so it is read after it: an argument of check() built beside the
            // call would carry the reason of the call before it, in the order a compiler chooses.
            const bool taken = read_feed(bad, sign_data(bad, publisher.private_pem(), err),
                publisher.public_pem(), e, err);
            check(!taken, "a feed outside its schema is refused even signed: " + err);
        }
        read_feed(body, sig, publisher.public_pem(), e, err);
        check(judge_update(e, "0.1.0", "1.0.31", 1) == update_verdict::newer, "a newer version applies");
        check(judge_update(e, "0.2.0", "1.0.31", 1) == update_verdict::up_to_date, "the same version does not");
        check(judge_update(e, "0.1.0", "1.0.29", 1) == update_verdict::waits_for_albireo &&
              judge_update(e, "0.1.0", "", 1) == update_verdict::waits_for_albireo &&
              judge_update(e, "0.1.0", "1.0.31", 2) == update_verdict::waits_for_albireo,
            "an update that needs a newer Albireo waits for it");
        const std::string installer = join_path(work, "albireo-training-setup-0.2.0.exe");
        write_text(installer, "hello world!");
        e.sha256 = sha256_hex("hello world!");
        check(installer_matches(installer, e), "the installer matches its size and its hash");
        write_text(installer, "hello world?");
        check(!installer_matches(installer, e), "a changed installer does not");
        check(update_retry_minutes(0) == 15 && update_retry_minutes(15) == 30 && update_retry_minutes(120) == 240 &&
            update_retry_minutes(240) == 360 && update_retry_minutes(360) == 360,
            "a check that could not read the website comes again after 15 minutes, twice longer each time, six hours "
            "at most");
        // When the service reads the feed: two minutes after its start, six hours after each check, at once on a
        // request, sooner after a failure, never on its own while the connection is metered.
        update_schedule u(1000);
        bool download = false;
        const bool early = u.due(1100, false, false, download);
        const bool first = u.due(1120, false, false, download) && download;
        u.ended(1130, 1700000000, "unreachable");
        const bool not_yet = !u.due(1130 + 899, false, false, download);
        const bool retried = u.due(1130 + 900, false, false, download);
        u.ended(2040, 1700000900, "unreachable");
        const bool doubled = u.retry_minutes() == 30 && !u.due(2040 + 1799, false, false, download) &&
            u.due(2040 + 1800, false, false, download);
        u.ended(3850, 1700002700, "");
        const bool back = u.retry_minutes() == 0 && !u.due(3850 + 3600, false, false, download) &&
            std::abs(u.next() - (3840 + 6 * 3600)) < 1e-9;
        check(!early && first && not_yet && retried && doubled && back,
            "the feed is read two minutes after the start, again after 15 then 30 minutes when the website does not "
            "answer, and six hours after a check that ended otherwise");
        update_schedule m(0);
        const bool held = !m.due(500, true, false, download);
        const bool asked = m.due(510, true, true, download) && !download;
        m.ended(520, 1700000000, "metered");
        const bool waits = !m.due(530, true, false, download);
        const bool free_again = m.due(540, false, false, download) && download;
        u.ended(4000, 1700002700, "unreachable");
        check(held && asked && waits && free_again && u.retry_minutes() == 0,
            "a metered connection holds the checks, a check asked meanwhile reads the feed without downloading, the "
            "installer waits for a free connection, and the end of a check counts once");
        // When a version staged installs while the service runs: at the first resume after it was staged, or after
        // a day, once the service could stop; one attempt each time.
        staged_install_moment w;
        const bool nothing = !w.due(0, "", true, true, 5);
        const bool staged_quiet = !w.due(10, "0.2.1", false, true, 5);
        const bool resumed_busy = !w.due(20, "0.2.1", true, false, 5);
        const bool resumed_quiet = w.due(30, "0.2.1", false, true, 5);
        const bool once = !w.due(40, "0.2.1", false, true, 5);
        const bool day = !w.due(30 + 86399, "0.2.1", false, true, 5) && w.due(30 + 86400, "0.2.1", false, true, 5);
        staged_install_moment n;
        const bool before = !n.due(0, "", true, true, 5) && !n.due(10, "0.2.1", false, true, 5);
        const bool newer = !n.due(20, "0.2.2", false, true, 5) && n.due(30, "0.2.2", true, true, 5) &&
            !n.due(40, "", true, true, 5) && !n.due(50, "0.2.2", false, true, 5);
        check(nothing && staged_quiet && resumed_busy && resumed_quiet && once && day && before && newer,
            "a version staged installs at the first resume of the computer or after a day, once the service could "
            "stop, a resume before it was staged counting for nothing");
        // An attempt the updater refused: the resumes try nothing more until a check judged the version again, a day
        // still does.
        staged_install_moment f;
        const bool first_try = f.due(0, "0.2.1", true, true, 5);
        f.refused();
        const bool resume_held = !f.due(10, "0.2.1", true, true, 5) && !f.due(20, "0.2.1", false, true, 5);
        const bool after_check = f.due(30, "0.2.1", true, true, 6);
        f.refused();
        const bool day_after = !f.due(30 + 86399, "0.2.1", false, true, 6) &&
            f.due(30 + 86400, "0.2.1", false, true, 6);
        check(first_try && resume_held && after_check && day_after,
            "after an attempt the updater refused, a resume tries again only once a check of the updates judged the "
            "version again, and a day still gives an attempt");
    }

    /*
        The identity of a master: a student pins a fingerprint and nothing else, and takes up only what
        that identity signed. A succession signed by the key in force moves the identity it takes up
        without anything being handed to it again, a revocation stops it, and whatever else is published
        beside the acts changes nothing: an act of another key, an act signed by no key of the chain, an
        act out of its form, and a chain that would come back on itself.
    */
    void test_identity()
    {
        const key_pair first = key_pair::generate(), second = key_pair::generate(),
            third = key_pair::generate(), stranger = key_pair::generate();
        const std::string pinned = fingerprint_of(first.public_der());
        check(pinned.size() == 64 && pinned.find_first_not_of("0123456789abcdef") == std::string::npos &&
            pinned != fingerprint_of(second.public_der()),
            "an identity is named in the open by the fingerprint of its key");

        // A student that has read no act stays on what it pinned, and takes up what that key signs.
        const identity_state alone = follow_acts(pinned, std::vector<std::string>());
        const std::string description = "the description of a session";
        check(alone.fingerprint == pinned && !alone.revoked && alone.successions == 0 &&
            signed_by_identity(alone, first.public_der(), description, first.sign(description)) &&
            !signed_by_identity(alone, second.public_der(), description, second.sign(description)),
            "a student that pinned an identity takes up what it signs, and nothing of another key");

        identity_act to_second;
        to_second.kind = "succession";
        to_second.by_public_der = first.public_der();
        to_second.to_public_der = second.public_der();
        to_second.issued = 1800000000;
        const std::string first_act = sign_act(to_second, first.private_pem());
        identity_act to_third;
        to_third.kind = "succession";
        to_third.by_public_der = second.public_der();
        to_third.to_public_der = third.public_der();
        to_third.issued = to_second.issued + 86400;
        const std::string second_act = sign_act(to_third, second.private_pem());
        // The acts come in any order, and what a chain reaches does not depend on it.
        const identity_state rolled = follow_acts(pinned, {second_act, first_act});
        check(rolled.fingerprint == fingerprint_of(third.public_der()) && rolled.successions == 2 &&
            !rolled.revoked && rolled.issued == to_third.issued &&
            signed_by_identity(rolled, third.public_der(), description, third.sign(description)) &&
            !signed_by_identity(rolled, first.public_der(), description, first.sign(description)),
            "a succession moves the identity a student takes up, and the former key signs nothing more");

        // An act of an identity the chain never held, one signed by another key, and one out of its form.
        identity_act forged;
        forged.kind = "succession";
        forged.by_public_der = stranger.public_der();
        forged.to_public_der = stranger.public_der() == second.public_der() ? third.public_der()
            : second.public_der();
        forged.issued = to_second.issued;
        const std::string by_a_stranger = sign_act(forged, stranger.private_pem());
        std::string mis_signed = first_act;
        mis_signed[mis_signed.size() - 3] = mis_signed[mis_signed.size() - 3] == 'A' ? 'B' : 'A';
        const identity_state ignored = follow_acts(pinned, {by_a_stranger, mis_signed, "not an act at all",
            std::string(), "a.b.c"});
        check(ignored.fingerprint == pinned && ignored.successions == 0 && !ignored.revoked,
            "what is published beside the acts of an identity moves nothing");

        // A chain that would come back on itself stops where it is.
        identity_act back_to_first;
        back_to_first.kind = "succession";
        back_to_first.by_public_der = second.public_der();
        back_to_first.to_public_der = first.public_der();
        back_to_first.issued = to_second.issued + 10;
        const identity_state looped = follow_acts(pinned, {first_act,
            sign_act(back_to_first, second.private_pem())});
        check(looped.fingerprint == fingerprint_of(second.public_der()) && looped.successions == 1,
            "a chain never comes back to an identity it left");

        // A revocation of the identity in force stops a student, whatever order it is read in.
        identity_act revoked;
        revoked.kind = "revocation";
        revoked.by_public_der = third.public_der();
        revoked.issued = to_third.issued + 3600;
        revoked.reason = "the key of the master is replaced";
        const std::string revocation = sign_act(revoked, third.private_pem());
        for (const std::vector<std::string>& order : std::vector<std::vector<std::string>>{
                {first_act, second_act, revocation}, {revocation, first_act, second_act}})
        {
            const identity_state stopped = follow_acts(pinned, order);
            check(stopped.revoked && stopped.reason == revoked.reason &&
                !signed_by_identity(stopped, third.public_der(), description, third.sign(description)),
                "a revocation stops what a student takes up of that identity");
        }
        // A revocation another key signs is none.
        identity_act pretended = revoked;
        pretended.by_public_der = stranger.public_der();
        const identity_state standing = follow_acts(pinned, {first_act, second_act,
            sign_act(pretended, stranger.private_pem())});
        check(!standing.revoked && standing.fingerprint == fingerprint_of(third.public_der()),
            "an identity is revoked by itself alone");
        // An identity the chain passes through, revoked by itself, passes nothing on, whether its revocation is
        // read before or after the succession out of it (0.12.0).
        identity_act second_revoked;
        second_revoked.kind = "revocation";
        second_revoked.by_public_der = second.public_der();
        second_revoked.issued = to_second.issued + 60;
        second_revoked.reason = "the second key is lost";
        const std::string second_revocation = sign_act(second_revoked, second.private_pem());
        bool held = true;
        for (const std::vector<std::string>& order : std::vector<std::vector<std::string>>{
                {first_act, second_act, second_revocation}, {second_act, second_revocation, first_act},
                {second_revocation, first_act, second_act}})
        {
            const identity_state s = follow_acts(pinned, order);
            held = held && s.revoked && s.reason == second_revoked.reason && s.successions == 1 &&
                s.fingerprint == fingerprint_of(second.public_der()) &&
                !signed_by_identity(s, third.public_der(), description, third.sign(description));
        }
        check(held, "a revoked identity passes nothing on, whatever order its acts are read in");
        // Two revocations of one identity: the earlier one gives the reason and the date, in either order.
        identity_act later_revoked = second_revoked;
        later_revoked.issued = second_revoked.issued + 600;
        later_revoked.reason = "a later reason";
        const std::string later_revocation = sign_act(later_revoked, second.private_pem());
        const identity_state one = follow_acts(pinned, {first_act, later_revocation, second_revocation});
        const identity_state other = follow_acts(pinned, {second_revocation, first_act, later_revocation});
        check(one.revoked && other.revoked && one.reason == second_revoked.reason &&
            other.reason == second_revoked.reason && one.issued == second_revoked.issued &&
            other.issued == second_revoked.issued, "of two revocations of one identity, the earlier gives the reason "
            "and the date, whatever order they are read in");
        // Two successions out of one identity toward two keys, which only a key in two hands signs, stop the chain
        // there as revoked; the same act read twice moves it once.
        identity_act fork = to_second;
        fork.to_public_der = stranger.public_der();
        const std::string forked = sign_act(fork, first.private_pem());
        bool forks = true;
        for (const std::vector<std::string>& order : std::vector<std::vector<std::string>>{
                {first_act, forked, second_act}, {second_act, forked, first_act}})
        {
            const identity_state s = follow_acts(pinned, order);
            forks = forks && s.revoked && s.fingerprint == pinned && s.successions == 0 &&
                s.reason == "two successions out of one identity";
        }
        const identity_state twice = follow_acts(pinned, {first_act, second_act, first_act});
        check(forks && !twice.revoked && twice.successions == 2 &&
            twice.fingerprint == fingerprint_of(third.public_der()), "two successions out of one identity toward "
            "two keys stop the chain there, the same act read twice moving it once");

        bool refused = false;
        try
        {
            follow_acts("not a fingerprint", std::vector<std::string>());
        }
        catch (const std::invalid_argument&)
        {
            refused = true;
        }
        identity_act itself;
        itself.kind = "succession";
        itself.by_public_der = first.public_der();
        itself.to_public_der = first.public_der();
        itself.issued = to_second.issued;
        bool itself_refused = false;
        try
        {
            sign_act(itself, first.private_pem());
        }
        catch (const schema_error&)
        {
            itself_refused = true;
        }
        bool other_key_refused = false;
        try
        {
            sign_act(to_second, second.private_pem());
        }
        catch (const std::runtime_error&)
        {
            other_key_refused = true;
        }
        check(refused && itself_refused && other_key_refused,
            "a fingerprint out of its form, an identity that succeeds itself and an act signed by "
            "another key than it names are refused");
    }

    void test_grant()
    {
        const key_pair authority = key_pair::generate(), other = key_pair::generate();
        relay_grant g;
        g.relay = "cydral-technology.eu";
        g.installation = to_hex(random_bytes(16));
        g.sessions = 2;
        g.issued = 1800000000;
        g.expires = g.issued + 86400;
        g.id = to_hex(random_bytes(16));
        g.name = "Example";
        const std::string text = issue_grant(g, authority.private_pem());
        const relay_grant back = read_grant(text);
        check(back.installation == g.installation && back.sessions == 2 &&
            back.expires == g.expires && back.id == g.id && back.name == "Example" &&
            text.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.") ==
            std::string::npos, "a grant is signed and read back, in base64url");
        check(grant_signed_by(text, authority.public_pem()) && !grant_signed_by(text, other.public_pem()),
            "its signature names its key");
        std::string changed = text;
        changed[5] = changed[5] == 'A' ? 'B' : 'A';
        check(!grant_signed_by(changed, authority.public_pem()), "a changed byte breaks its signature");
        check(grant_problem(text, g.installation, "cydral-technology.eu", g.issued + 10).empty() &&
            grant_problem(text, g.installation, "relay.example", g.issued + 10) == "relay" &&
            grant_problem(text, to_hex(random_bytes(16)), "cydral-technology.eu", g.issued + 10) == "installation" &&
            grant_problem(text, g.installation, "cydral-technology.eu", g.expires + 1) == "expired" &&
            grant_problem(text, g.installation, "cydral-technology.eu", g.issued - 3600) == "not_yet" &&
            grant_problem("abc", g.installation, "cydral-technology.eu", g.issued) == "form",
            "what keeps a grant from creating a session is named");
        relay_grant bad = g;
        bad.name = std::string(200, 'x');
        bool refused = false;
        try
        {
            issue_grant(bad, authority.private_pem());
        }
        catch (const schema_error&)
        {
            refused = true;
        }
        check(refused, "a grant outside its schema is never signed");

        relay_settings r;
        check(r.relay_name() == "cydral-technology.eu", "the relay of the website by default");
        json j = json::object();
        j["url"] = "http://127.0.0.1:8099/api/training/v1/";
        j["grant"] = text;
        const relay_settings local = relay_settings::from_json(j);
        check(local.relay_name() == "127.0.0.1" && local.grant == text, "a relay on the loopback for the tests");
        size_t refusals = 0;
        for (const char* url : {"http://relay.example/api/", "ftp://relay.example/", "https://user@relay.example/",
                                "relay.example/api"})
        {
            json k = json::object();
            k["url"] = url;
            try
            {
                relay_settings::from_json(k);
            }
            catch (const schema_error&)
            {
                ++refusals;
            }
        }
        json k = json::object();
        k["grant"] = "not a grant";
        try
        {
            relay_settings::from_json(k);
        }
        catch (const schema_error&)
        {
            ++refusals;
        }
        check(refusals == 5,
            "an address in clear off the loopback, another scheme, a user or a grant out of form is refused");
    }

    void test_payload_names()
    {
        size_t taken = 0;
        for (const char* name : {"albireo-training-service.exe", "WebView2Loader.dll", "web/index.html",
                                 "web/css/app.css", "web/js/app.js", "web/js/backdrop.js", "web/img/mark.svg",
                                 "licenses/webview2.txt", "_x", "a-b.c-d"})
            taken += payload_name(name) ? 1 : 0;
        check(taken == 10, "the programs, the loader of WebView2, the page of the window and the licenses are names of "
            "the payload");
        size_t refused = 0;
        const char* const refusals[] = {"", "../x.exe", "web/../../x", "/x", "web//x", "web/", "C:/x",
            "c:x", "web\\x.js", ".hidden", "web/.x", "x.", "web/x.", "..", ".", "a b", "a+b", "x*",
            "con", "CON.txt", "web/Nul", "aux.dll", "prn", "COM1", "lpt9.log", "x\xC3\xA9", "x\n"};
        for (const char* name : refusals)
            refused += payload_name(name) ? 0 : 1;
        check(refused == sizeof(refusals) / sizeof(refusals[0]) && !payload_name(std::string(201, 'a')) &&
            payload_name(std::string(200, 'a')) && payload_name("COM10") && payload_name("console.exe") &&
            payload_name("LPT0"), "a name that would leave the folder or that Windows reads otherwise is refused");
        check(payload_windows_path("web/css/app.css") == "web\\css\\app.css" &&
            payload_windows_path("a.exe") == "a.exe", "a name is written with the separator of Windows");
    }
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::printf("usage: test_core <scratch folder>\n");
        return 2;
    }
    const std::string work = join_path(argv[1], "test_core-" + random_hex(8));
    make_dirs(work);
    try
    {
        test_policy();
        test_managed();
        test_student_setup();
        test_schema();
        test_binary_streams();
        test_keys();
        test_wire();
        test_journal(work);
        test_journal_migration(work);
        test_datasets();
        test_workspace(work);
        test_workspace_settling(work);
        test_feed(work);
        test_identity();
        test_grant();
        test_payload_names();
    }
    catch (const std::exception& e)
    {
        check(false, std::string("unexpected exception: ") + e.what());
    }
    remove_tree(work);
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
