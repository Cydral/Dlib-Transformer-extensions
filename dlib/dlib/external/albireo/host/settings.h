// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_HOST_SETTINGS_H_
#define ALBIREO_HOST_SETTINGS_H_

#include <functional>
#include <map>
#include <mutex>
#include <string>

#include "../common/json.h"

namespace albireo
{

    // The roles a language model can be activated for: one model at most per role.
    extern const char* const model_roles[3];   // "general", "code", "security"
    // The role of the embedding model, which computes the vectors of the document search
    // of the web application; one is always active.
    extern const char* const embedding_role;   // "embedding"

    // The text that stands for the password of the proxy in settings.json and in the answers
    // of the administration interface; settings_store keeps the password itself apart.
    extern const char* const proxy_password_mask;   // "********"
    // The proxy setting with its password, when it has one, replaced by proxy_password_mask.
    std::string masked_proxy(const std::string& proxy);
    // Whether the password of a proxy setting is proxy_password_mask.
    bool proxy_password_masked(const std::string& proxy);

    // The text that stands for the key or the password of the relay in settings.json and in the
    // answers of the administration interface; settings_store keeps the secret itself apart.
    extern const char* const relay_secret_mask;   // "********"

    // The providers of the relay, in the order the tray and the catalog of the relay list them.
    extern const char* const relay_providers[6];   // "openai", "chatgpt", "claude", "ollama", "copilot", "foundry"
    bool known_relay_provider(const std::string& id);

    struct relay_profile
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                What the relay holds for one provider: its address, its model, its
                authentication with its secret, and what its model offers.  relay_settings is
                the profile of the provider it points to, and keeps those given for the other
                providers, so that a return to one of them finds its model and its key again.
        !*/
        // openai: the base of its interface; copilot: the one of its account; foundry: an endpoint of its resource
        std::string url;
        std::string model;                      // foundry: the name of a deployment of its resource
        std::string auth = "key";               // key, basic or none
        std::string user;                       // basic; copilot: the account of GitHub signed in
        std::string secret;                     // the key, the password or the token, kept in relay.secret
        long context = 131072;                  // openai, copilot, foundry: the context window of the model
        long max_output = 16384;                // openai, copilot, foundry: the tokens of an answer at most
        bool images = false;                    // openai, copilot, foundry: the model reads images
        bool reasoning = false;                 // openai, copilot, foundry: the model takes reasoning_effort
        std::string client_id;                  // copilot: the application of GitHub of the sign-in, when given

        /*
            What the secret was given for: a secret never goes to another provider, address or
            user.  The token of GitHub Copilot goes to the hosts of GitHub alone, which relay.cpp
            names: its scope is the provider, whatever the account and the base of its sign-in.
        */
        std::string secret_scope(const std::string& provider) const;
        // Whether the profile holds what a provider never set up holds.
        bool blank() const;
        json to_json() const;                   // the secret masked
        void from_json(const json& j);
    };

    struct relay_settings : relay_profile
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The relay of the inference (relay.h): the external engine to which the model
                albireo-relay sends the discussions that ask for it, the models of the
                computer staying in place for the others.

                provider is "openai", an engine of the interface of OpenAI at url (its base,
                "https://host/v1", where /chat/completions and /models lie, or the same without
                /v1, which relay.cpp then adds), "chatgpt", the interface of OpenAI itself,
                "claude", the interface of Anthropic, "ollama", the cloud of Ollama, "copilot",
                GitHub Copilot, or "foundry", Microsoft Foundry: chatgpt, claude, ollama and
                copilot have their address in relay.cpp, the three before copilot their models,
                and foundry has an endpoint of its resource as url, model naming one of its
                deployments.  auth is "key" (a key or a token, the only one of the last five),
                "basic" (user and secret) or "none".  context, max_output, images and reasoning
                describe the model of an "openai" engine or of a deployment of Microsoft Foundry
                whose model relay.cpp does not know, or the one chosen among the models of the
                account of GitHub Copilot; relay.cpp knows those of the others.  The sign-in to
                GitHub Copilot gives its token, its account (user) and the base of its interface
                (url); client_id names the application of GitHub it goes through when the build
                names none.

                The members of relay_profile are those of provider.  saved holds the profiles
                given for the other providers, never the one of provider: merge() moves them
                when the provider changes, and turning the relay off keeps them all.

                pseudonymize sends the texts through Pseudalis, the anonymization service of
                the computer, before they leave (pseudonyms.h), with the tags of its values
                when tags is true and their substitutes alone otherwise.  keep_substitutes
                leaves the substitutes in the answers, without their values: a check of what
                left the computer.  These three hold for every provider.
        !*/
        bool enabled = false;
        std::string provider = "openai";        // one of relay_providers
        bool pseudonymize = false;
        bool tags = false;
        bool keep_substitutes = false;          // the answers keep the substitutes, a check
        std::map<std::string, relay_profile> saved;

        using relay_profile::secret_scope;
        std::string secret_scope() const { return secret_scope(provider); }
        json to_json() const;                   // the secrets masked, "saved" included
        void from_json(const json& j);

        /*!
            ensures
                - Gives in out these settings with the members that changes holds: the object
                  a client of the administration interface sends for the relay.  Its member
                  "saved", which the service alone writes, is left aside.
                - When changes names another provider, the profile of the provider left goes
                  to saved, and the one saved for the provider named, or a blank one, takes its
                  place before the other members of changes apply to it.
                - The member "profiles" of changes, an object by provider, gives what was typed
                  for the other providers: each one applies to the profile saved for its
                  provider, as the members of changes apply to the one of out, and a profile left
                  blank leaves saved.  The tray sends there what its form holds for the
                  providers it showed before the one saved.
                - relay_secret_mask as the secret stands for the secret stored for the provider
                  of a profile, with the scope it was given for only (secret_scope()).  Returns
                  false when the scope differs or when no secret is stored: a secret never goes to
                  another server.
                - The account and the base of GitHub Copilot come from its sign-in: changes
                  leave them as they are, but for a token typed in place of the one stored, whose
                  account and base are unknown until its requests go.
        !*/
        bool merge(const json& changes, relay_settings& out) const;
    };

    struct host_settings
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The settings of the service, kept in settings.json in the data folder.
                The tray application changes them through the administration interface,
                and the service applies them, restarting itself when a change requires it
                (the port, the engine, the memory settings).
        !*/
        int port = 8443;
        std::string models_dir;                 // empty: <data>/models
        std::string language = "auto";          // auto, en, fr, de, it, es
        std::string engine = "auto";            // auto, best, or a variant: cpu, cpu-avx2, cpu-avxvnni, ...
        std::string accelerator = "auto";       // auto, none, npu, gpu, both (offloading engines), cpu (graph)
        bool v2ram = true;                      // extended device memory of the tensor engines
        long long v2ram_max_mb = 0;             // 0: automatic
        long long device_mb = 0;                // copies of the weights on the device, 0: automatic
        int threads = 0;                        // 0: physical cores
        long context = 0;                       // 0: automatic per model
        int max_sequences = 4;                  // requests computed together per model
        long long kv_mb = 0;                    // 0: automatic
        std::string kv_type = "auto";           // keys and values: auto (8 bits), q8 or f16
        std::string graph = "off";              // graph of OpenVINO for the models: off, auto or on
        int draft_tokens = 4;                   // tokens of the drafts a step verifies per answer, 0 to 6, 0: none
        bool integer_prompt = true;             // products of the prompts on 8-bit integers
        std::map<std::string, std::string> active;   // role -> model identifier
        bool check_updates = true;
        // A machine without Internet access: no request leaves the machine, the catalog,
        // the updates and the models come from files (import folder, removable media).
        bool offline = false;
        std::string proxy;                      // "": the proxy of the system, "none", or http://host:port
        /*
            The web access of the Web button (web_access.h): the routes through which the web
            application searches the web and reads its pages, turned off by web_access = false.
            web_search names the provider of the search: "wikipedia" or "none".
        */
        bool web_access = true;
        std::string web_search = "wikipedia";
        json engine_benchmarks = json::object();     // variant -> measured tokens per second
        /*
            The choice of the installation for the local authority in the trusted roots of
            the machine: 1 trusted, 0 not, -1 unknown (an installation before 1.0.8), where a
            new authority follows the trust of the one it replaces (certificates.h).
        */
        int trust_authority = -1;
        relay_settings relay;

        /*
            The settings as settings.json and the administration interface give them, the
            password of the proxy masked.  from_json() reads the documents of the earlier
            versions without error: web_search "auto", "brave" or "searxng" becomes
            "wikipedia", and the settings they had that this version lacks (public_link,
            web_search_url, web_search_key, web_search_key_set) are left aside.
        */
        json to_json() const;
        void from_json(const json& j);
        std::string effective_models_dir() const;
    };

    class settings_store
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The settings file, read at start and written atomically at each change,
                with a copy, settings.json.bak, written with it and at each start that reads a
                valid settings.json.  The copy is read in its place when settings.json is no
                longer valid JSON (a disk that failed, an edit by hand), then written again.

                settings.json is readable by the users of the machine, and gives the
                password of the proxy as proxy_password_mask.  The proxy with its password
                is kept in proxy.secret beside it, which only the service and the
                administrators read.  A password found in settings.json, written by an
                earlier version or by hand, moves to proxy.secret at once.  The key or the
                password of the relay goes the same way to relay.secret, encrypted for the
                account of the service on Windows (seal_secret()) with the provider, the
                address and the user it was given for: settings.json that names others reads
                no secret.  The secrets of the profiles saved for the other providers lie in
                the same file, each with what it was given for.

                A settings.json of an earlier version that holds settings this version
                lacks, or another provider of the search, is written again at the start
                without them, and web_search.secret, the key of a search provider of those
                versions, is deleted.  The file carries the version of its document,
                settings_version, 3 since Albireo 1.0.23: a document without it, written
                before 1.0.21, reads the graph of OpenVINO "auto", the default of its version,
                as "off", the default since then, unless its accelerator is "cpu", the graph on
                the processor; a document before version 3 reads the 8192 tokens of an answer
                of the relay, the default of 1.0.22, as 16384, the default since then.  Both
                are written again with their version.  A document of a later version keeps
                its version when this one writes it.
        !*/
    public:
        explicit settings_store(const std::string& path);

        host_settings get() const;
        bool set(const host_settings& s);
        /*!
            ensures
                - Applies change to the current settings and writes them, in one step: two
                  changes made at once, by a route and a background task for instance,
                  both persist.
                - Returns the settings written.
        !*/
        host_settings update(const std::function<void(host_settings&)>& change);
        const std::string& path() const { return path_; }

    private:
        // Writes proxy.secret and relay.secret, then settings.json; m_ is held.
        bool write();

        std::string path_;
        mutable std::mutex m_;
        host_settings s_;
        // The version of the document read, which write() keeps when a later version wrote it.
        long long version_ = 0;
    };

}

#endif // ALBIREO_HOST_SETTINGS_H_
