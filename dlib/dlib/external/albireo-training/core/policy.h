// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_CORE_POLICY_H_
#define ALBIREO_TRAINING_CORE_POLICY_H_

#include <cmath>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "../../albireo/common/json.h"

/*
    What a student lets a session use of its computer. The local policy belongs to the
    administrator of the computer and never comes from outside it; the folders of the documents
    belong to each account, which saves its own (document_folders, D3). The rules of a master narrow
    it with criteria of form taken from closed lists: families of documents, languages, bounds
    of length, of age, of quality and of volume, and the privacy a session demands. No rule names
    a word, a pattern, a path, a file or an author, so that no master can make a student look for
    a content. The effective policy is their intersection, taken when the student subscribes
    and again whenever its administrator changes the local policy during the subscription
    (0.10.0): documents it no longer gives leave the corpus, and a policy the session refuses
    makes the student leave it.
*/

namespace albireo
{
namespace training
{

    // The families of documents the collector reads, and the languages a rule may name.
    const std::vector<std::string>& document_families();       // word, powerpoint, excel, pdf, text,
                                                                // markdown, html, data, code
    const std::vector<std::string>& default_document_families(); // the first seven
    const std::vector<std::string>& rule_languages();           // the 24 official languages of the EU

    struct privacy_rules
    {
        double noise_multiplier = 0;    // of the Gaussian noise each student adds, over the clipping norm
        double max_epsilon = 0;         // budget of a student for the session, 0 for no bound
        double delta = 1e-6;
    };

    struct master_rules
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The criteria a master gives with its session, all of form. Empty lists and
                zero bounds leave the corresponding choice to the local policy.
        !*/
        std::vector<std::string> families;
        std::vector<std::string> languages;
        long long min_chars = 0, max_chars = 0;   // length of a document in characters
        long long max_age_days = 0;               // age of its last change
        long long max_tokens = 0;                 // tokens a student uses at most
        double min_letter_share = 0;              // share of letters among the characters
        double max_repetition = 1;                // share of repeated lines
        bool pseudonymize = false;                // requires the pseudonymization of every text
        // The students train on the shares of the documents of the master, and read none of their own.
        bool master_data = false;
        /*
            The students train on the dialogues that the generative models of their own Albireo write with the
            teachers the master lists (D25), and read none of their documents but for generated_documents; never
            with master_data.
        */
        bool generated = false;
        // With generated: the students write examples on segments of their own documents as well, which their
        // policy gives them (D30).
        bool generated_documents = false;
        /*
            With generated_documents, above 0 (from 0.05 to 0.5): a foundation whose students learn their documents
            and the texts their teachers write on them, which take this share of the bytes they learn at most (D18).
        */
        double generated_share = 0;
        privacy_rules privacy;

        // Throws schema_error on any member outside the schema or value outside its bounds.
        static master_rules from_json(const json& value, const std::string& path = "rules");
        json to_json() const;
    };

    /*
        The folders of one account of the computer (D3): those its documents are read from, empty for its profile,
        those left out, and the folder where it puts raw data for the corpus on purpose, empty for none, which the walk
        of the computer never enters and whose pseudonymization the local policy gives (import_pseudonymize), over the
        rules of a master (section 6). Each account saves its own from its window, without the rights of an
        administrator, and the inventory of the console session takes those of its account. A folder is a full path of
        a drive (a letter, ":" and "\"; a path from "/" outside Windows), of 1024 bytes at most, without the characters
        Windows refuses in a name, a stream or a second "\" in a row; 64 folders a list at most.
    */
    struct document_folders
    {
        std::vector<std::string> included_folders;     // empty for the profile of the account
        std::vector<std::string> excluded_folders;
        std::string import_folder;                     // empty for none

        bool empty() const { return included_folders.empty() && excluded_folders.empty() && import_folder.empty(); }
        // Throws schema_error on any member outside the schema or a folder out of its form.
        static document_folders from_json(const json& value, const std::string& path = "folders");
        json to_json() const;
    };

    struct local_policy
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The choices of the administrator of the computer: which documents may serve, and
                what a session may never relax. The folders belong to each account
                (document_folders, D3).
        !*/
        std::vector<std::string> families = default_document_families();
        std::vector<std::string> excluded_extensions;  // without their dot, in lower case
        long long max_file_mb = 25;                    // 64 before 0.9.0
        // The values of the same kind that Pseudalis writes in place of the personal data, long on a large corpus:
        // off by default, a master that requires it turning it on for its sessions.
        bool pseudonymize = false;
        // The pseudonymization of the import folders of the accounts, which prevails over the rules of a master.
        bool import_pseudonymize = false;
        // The fictive values of Pseudalis: the cities of 50,000 inhabitants or more kept with their postal
        // code (every other place replaced), and the bound of the shift of the dates of a document, in days.
        bool keep_cities = true;
        long long date_shift_days = 180;
        bool accept_master_data = true;
        long long master_data_mb = 4096;
        /*
            What this computer gives of its own documents, and what it asks of a session that reads
            them. An infrastructure has one master, which this computer pinned when it was installed,
            so a session is one of trust by default: the documents are given, with no least noise and
            no bound on the budget. Each of the three is changed here at any moment, and the session
            then gets the stricter of what it asks and what this says.
        */
        bool local_documents = true;                   // false: the computer gives no document of its own
        double noise_floor = 0;                        // the least noise multiplier
        double max_epsilon = 0;                        // the largest budget, 0 for no bound
        double delta = 1e-6;
        /*
            Whether the computer writes, with the generative models of its Albireo, the dialogues of a
            distillation or of a fine tuning whose teachers its master lists (D25, D30), and the licenses of the
            models it never downloads for that: a model whose license, as the catalog of Albireo gives it, holds
            one of these texts, case ignored, is refused. 16 texts of 64 bytes at most.
        */
        bool teacher_generation = true;
        std::vector<std::string> refused_licenses;
        /*
            Whether those teachers write examples on passages of the documents the computer gives a session as
            well (D30): the passages then reach the generative models of its own Albireo, on this computer, through
            its local interface. Off, the computer joins no session that asks for it.
        */
        bool teacher_documents = true;
        /*
            What the student of this computer may exchange with the relay in a day of UTC, in MiB: an object it
            sends or receives waits for the next day once the rest of the day cannot take it whole, its messages
            passing all the same (metered_relay of training_host.h), and a round whose update the day cannot store
            is left to the others before any training; 0 sets no bound, and a bound holds 64 MiB at least, eight
            chunks of the largest size. Like the rest of the policy, it holds at once, during a subscription as
            well (0.10.0).
        */
        long long daily_transfer_mb = 0;

        /*
            The folders a policy of an earlier delivery held (included_folders, excluded_folders, import_folder) are
            read and left out of the policy, given to former when it is not null; the folders of D20 belong to the
            accounts (document_folders).
        */
        static local_policy from_json(const json& value, const std::string& path = "policy",
            document_folders* former = nullptr);
        json to_json() const;
    };

    // The text of policy.refused_licenses that license holds, the letters of ASCII compared in small letters; empty
    // when the policy refuses none of it.
    std::string refused_license(const local_policy& policy, const std::string& license);

    /*
        The protection of the documents of a computer in four words, as the window offers it: none, a
        session of trust with exact updates; standard; strong; maximum. Each bounded level is a floor of
        noise and a bound of the privacy budget that hold about forty iterations of a session, each
        spending an update and a vote (student_privacy of round.h), at a budget of 10, 4 and 1 for a delta
        of 1e-6. The stronger the level, the more the noise weighs on what one computer brings: a session
        learns from such updates as many computers send them.
    */
    struct protection_level
    {
        double noise_floor;
        double max_epsilon;
    };
    const int protection_level_count = 4;
    const protection_level protection_levels[protection_level_count] = {{0, 0}, {5.5, 10}, {13, 4}, {48, 1}};
    // The level a floor and a bound make, or -1 when they are those of no level; defined here with the internal
    // linkage of the table it reads, so that the model of the windows finds the levels as the policy does without
    // linking the policy.
    static inline int protection_level_of(double noise_floor, double max_epsilon)
    {
        for (int k = 0; k < protection_level_count; ++k)
            if (std::fabs(noise_floor - protection_levels[k].noise_floor) < 1e-9 &&
                    std::fabs(max_epsilon - protection_levels[k].max_epsilon) < 1e-9)
                return k;
        return -1;
    }

    /*
        What the policy after gives of the documents of this computer beyond the policy before (0.10.0), each by a
        word the window names: "families" (a family of documents added), "extensions" (an extension no longer left
        out), "size" (larger files read), "documents" (its documents given to the sessions), "fictive" (the fictive
        values of Pseudalis turned off, for the documents or for the import folders), "cities" (the cities kept),
        "dates" (a shorter shift of the dates), "protection" (a lower floor of noise, a larger or unbounded budget, a
        larger delta), "generation" (the teachers of its Albireo writing the dialogues of its master), "teachers" (its
        passages read by those teachers), "licenses" (a license no longer refused) and "quota" (a larger or unbounded
        daily quota). Both are policies as local_policy::to_json() writes them, before whole; a member missing from
        after keeps the value of before. Empty when after gives nothing more: an administrator of the computer then
        saves it from its window without elevation.
    */
    inline std::vector<std::string> policy_widenings(const json& before, const json& after)
    {
        const auto taken = [&](const char* name) -> const json& {
            return after.contains(name) ? after[name] : before[name];
        };
        const auto texts = [](const json& list) {
            std::set<std::string> out;
            for (const json& v : list.elements())
            {
                std::string t = v.as_string();
                for (char& c : t)
                    if (c >= 'A' && c <= 'Z')
                        c = static_cast<char>(c - 'A' + 'a');
                out.insert(t);
            }
            return out;
        };
        const auto beyond = [](const std::set<std::string>& a, const std::set<std::string>& b) {
            for (const std::string& t : a)
                if (!b.count(t))
                    return true;
            return false;
        };
        const auto turned_on = [&](const char* name, bool fallback) {
            return !before[name].as_bool(fallback) && taken(name).as_bool(fallback);
        };
        const auto turned_off = [&](const char* name, bool fallback) {
            return before[name].as_bool(fallback) && !taken(name).as_bool(fallback);
        };
        std::vector<std::string> more;
        if (beyond(texts(taken("families")), texts(before["families"])))
            more.push_back("families");
        if (beyond(texts(before["excluded_extensions"]), texts(taken("excluded_extensions"))))
            more.push_back("extensions");
        if (taken("max_file_mb").as_double(0) > before["max_file_mb"].as_double(0))
            more.push_back("size");
        if (turned_on("local_documents", true))
            more.push_back("documents");
        if (turned_off("pseudonymize", false) || turned_off("import_pseudonymize", false))
            more.push_back("fictive");
        if (turned_on("keep_cities", true))
            more.push_back("cities");
        if (taken("date_shift_days").as_double(0) < before["date_shift_days"].as_double(0))
            more.push_back("dates");
        const double epsilon = before["max_epsilon"].as_double(0), next_epsilon = taken("max_epsilon").as_double(0);
        if (taken("noise_floor").as_double(0) < before["noise_floor"].as_double(0) ||
                (epsilon > 0 && (next_epsilon <= 0 || next_epsilon > epsilon)) ||
                taken("delta").as_double(0) > before["delta"].as_double(0))
            more.push_back("protection");
        if (turned_on("teacher_generation", true))
            more.push_back("generation");
        if (turned_on("teacher_documents", true))
            more.push_back("teachers");
        if (beyond(texts(before["refused_licenses"]), texts(taken("refused_licenses"))))
            more.push_back("licenses");
        const double quota = before["daily_transfer_mb"].as_double(0);
        const double next_quota = taken("daily_transfer_mb").as_double(0);
        if (quota > 0 && (next_quota <= 0 || next_quota > quota))
            more.push_back("quota");
        return more;
    }

    struct effective_policy
    {
        bool local_documents = true;           // false: the computer gives the session none of its documents
        bool master_data = false;              // the session brings the data of its master (master_rules)
        bool generated = false;                // the computer writes the dialogues of the session (master_rules)
        // and writes examples on segments of its documents as well (master_rules), local_documents saying whether
        // its policy gives them
        bool generated_documents = false;
        double generated_share = 0;            // and learns them beside its documents, within this share (master_rules)
        std::vector<std::string> families;
        std::vector<std::string> languages;    // empty: any language
        // The folders of the account whose documents an inventory reads (with_folders()), empty in the policy a
        // subscription freezes since D20: the subscriptions of an earlier delivery froze those of the computer.
        std::vector<std::string> included_folders, excluded_folders;
        std::vector<std::string> excluded_extensions;
        long long max_file_mb = 25;
        long long min_chars = 0, max_chars = 0, max_age_days = 0, max_tokens = 0;
        double min_letter_share = 0, max_repetition = 1;
        bool pseudonymize = true;              // of the documents of the computer
        std::string import_folder;             // empty: none, as included_folders
        bool import_pseudonymize = true;       // of the documents of an import folder
        std::vector<std::string> import_families;
        bool keep_cities = true;               // the fictive values of Pseudalis (local_policy)
        long long date_shift_days = 180;
        bool accept_master_data = true;
        long long master_data_mb = 0;
        privacy_rules privacy;

        json to_json() const;
        static effective_policy from_json(const json& value);
        // SHA-256 of the canonical form of to_json(), in lower case hexadecimal.
        std::string fingerprint() const;
        /*
            SHA-256 of what decides which documents of the computer enter a corpus and how they are written there:
            to_json() without the rules of privacy and of the data of the master, which change neither, nor the
            folders, which each account changes at any moment and the next inventory follows (D20). The datasets a
            student keeps between sessions are kept by it (training_host, D15). Of the share of the texts of a
            foundation, only whether it is above 0 stays in (D18), since a dataset holds the texts of a foundation or
            dialogues, never both.
        */
        std::string corpus_fingerprint() const;
    };

    /*!
        ensures
            - Returns policy with the folders of an account (D20): its included folders, its excluded
              ones and its import folder, which the walk of the computer leaves out; policy alone when
              it gives no local document.
            - Folders a policy froze before D20 give way to those of the account, which decides alone
              what its documents bring (D3).
    !*/
    effective_policy with_folders(effective_policy policy, const document_folders& folders);

    /*!
        ensures
            - Returns what a student applies to a session: the families both allow, the criteria
              of the master, the stricter of the two pseudonymizations, the larger noise, the
              smaller budget and the smaller delta.
            - A master gets no local document unless the local policy allows it
              (local_documents), and a session that brings the data of its master, or whose
              students write their dialogues with its teachers (generated), gets none, unless
              its students write examples on their documents as well (generated_documents) and
              the local policy lets its teachers read them (teacher_documents), the documents
              then read as the policy of the computer says.
            - The result holds no folder: an inventory adds those of its account (with_folders()),
              and the treatment of an import folder (import_pseudonymize, import_families) holds
              whatever folder an account names.
    !*/
    effective_policy intersect(const local_policy& local, const master_rules& rules);

    /*
        The configuration of the students of a master (0.14.0): what each computer of its pool applies in place of its
        own settings while it follows its master, which it does unless its administrator turned that off. A computer
        applies each new revision once, through the paths of a policy, of the folders of an account and of the activity
        saved on the computer, a change of the documents giving it a new dataset read from nothing; its settings stay
        open to its administrator and its accounts until the next revision, which covers them again, and the master
        sees what differs. Each part is optional, and a part of members gives only those it names, the computer
        keeping every other one; each revision holds the parts its master gives with it, a part it leaves out being
        given no more, the computer keeping its own setting for it and its accounts reading their own folders. Its text
        holds max_bytes at most, which a message and the file of the installation of a student carry:
            policy       members of local_policy::to_json(): families, extensions and size of the documents, their
                         fictive values and the protection, the data of a master, the teachers, the daily quota;
            folders      the folders read, those left out and the import folder of the account of the console
                         session, whole, each written as managed_folder_form() says;
            resources    members of resource_settings::to_json() but "enabled": caps, idle, schedule, temperatures,
                         rest, inventories;
            collection   whether the documents are collected in the background;
            available    whether the computer takes part on its own in the sessions of its master.
        No part names the identity the computer pinned, its relay, its workspace, the switch of the component or the
        folders and files the walk never enters: a master keeps no way to move the trust of a computer or to take it
        out of its own reach.
    */
    struct managed_configuration
    {
        json policy;                    // an object of members of local_policy, null for none
        bool folders_given = false;
        document_folders folders;       // with folders_given
        json resources;                 // an object of members of resource_settings, null for none
        int collection = -1;            // -1 for none, 0 off, 1 on
        int available = -1;

        static const size_t max_bytes = 40000;

        // Throws schema_error on any member outside the schema or value outside its bounds, or beyond max_bytes.
        static managed_configuration from_json(const json& value, const std::string& path = "configuration");
        json to_json() const;
        bool empty() const;

        // The policy with the members this configuration gives.
        local_policy applied_to(const local_policy& p) const;
        // The settings of the activity, as resource_settings::to_json() writes them, with the members it gives.
        json applied_resources(const json& resources) const;

        /*!
            ensures
                - Returns the names of what this configuration gives otherwise than the computer holds now, in a
                  fixed order: "policy.<member>", "folders", "resources.<member>", "collection", "available";
                  folders_followed tells whether the account of the console session reads the folders of this
                  configuration rather than its own.
        !*/
        std::vector<std::string> deviations(const local_policy& p, bool folders_followed, const json& resources,
            bool collection, bool available) const;
    };

    // The names a folder of a managed configuration opens with, each the known folder of the account of the console
    // session that the computer writes it out with: "USERPROFILE", "DOCUMENTS" and "DESKTOP".
    const std::vector<std::string>& managed_folder_names();

    /*
        A folder of a managed configuration: a full path of a drive as an account names one (document_folders), or one
        that opens with %USERPROFILE%, %DOCUMENTS% or %DESKTOP%, alone or followed by the separator of the system and
        plain names, which each computer writes out for the account of its console session (resolve_managed_folders()).
    */
    bool managed_folder_form(const std::string& folder);

    // The known folders of an account, full paths of a drive, empty when unknown.
    struct known_folders
    {
        std::string profile, documents, desktop;
    };

    /*!
        requires
            - known.profile is the full path of the profile of the account (account folder form).
        ensures
            - Returns folders with each name of managed_folder_names() written out with the known folder of the account.
            - A folder whose known folder is empty, or whose path written out leaves the form of the folders of an
              account, is left out, and the caller is told: an included folder by its rank in *unresolved_included,
              the import folder by *unresolved_import. An excluded folder so left out is replaced by the profile, so
              that no exclusion of the master is lost, and included folders all left out leave the profile both
              included and excluded: the walk reads nothing rather than the whole profile.
    !*/
    document_folders resolve_managed_folders(const document_folders& folders, const known_folders& known,
        std::vector<size_t>* unresolved_included = nullptr, bool* unresolved_import = nullptr);

    /*!
        ensures
            - Returns the folders of an account written for the configuration of its students (managed_configuration),
              the inverse of resolve_managed_folders(): a folder within the documents, the desktop or the profile of
              the account, the deepest of them first, opens with %DOCUMENTS%, %DESKTOP% or %USERPROFILE%, so that each
              computer writes it out for the account of its own console session; any other folder stays as it is. On
              Windows the names compare without case.
    !*/
    document_folders generalize_managed_folders(const document_folders& folders, const known_folders& known);

}
}

#endif // ALBIREO_TRAINING_CORE_POLICY_H_
