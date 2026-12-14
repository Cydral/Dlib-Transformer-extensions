// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_HOST_RELAY_H_
#define ALBIREO_HOST_RELAY_H_

#include <atomic>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../common/json.h"
#include "pseudonyms.h"
#include "settings.h"

/*
    The relay of the inference: the model albireo-relay of the interface sends a discussion to
    an external engine, which the settings name (relay_settings), and gives its answer back as
    the engine of the computer gives its own.  The service thus serves as a proxy between the
    web application, or any client of its interface, and the external engine, whose address
    and key the clients never see; the other models keep the engine of the computer.

    Six providers are known: "openai", any engine of the interface of OpenAI (the base of its
    interface in the settings, a key, a user and a password, or nothing), "chatgpt", the
    interface of OpenAI itself (https://api.openai.com/v1/responses, a key), "claude", the
    interface of Anthropic (https://api.anthropic.com/v1/messages, a key), "ollama", the cloud
    of Ollama (https://ollama.com/v1, interface of OpenAI, a key), "copilot", GitHub Copilot
    (https://api.githubcopilot.com, or the base its sign-in gives, a token), and "foundry",
    Microsoft Foundry, named Foundry AI (an endpoint of a resource, a key of that resource).  The models of
    "chatgpt", "claude" and "ollama" are known with their context window, the tokens of their
    answers, their images and their reasoning; those of an "openai" engine come from the
    settings, and those of GitHub Copilot from the list of its account, each request going to
    the interface the list names for its model: its chat completions, its responses or its
    messages.  The settings keep what was given for each provider, its key included, while the
    relay points to another one (relay_settings).

    Microsoft Foundry serves the deployments of a resource, which the requests name as their
    model, with the key of the resource in the header api-key.  The service lists them through
    GET /openai/deployments?api-version=2022-12-01 of the resource, the only list of the
    deployments that a key reaches, whose entries give the model of each deployment; the
    deployments of models other than those of chat stay aside, with those of the models of
    OpenAI that only its interface of the responses serves (codex, pro, computer use).  Azure
    gives no trait of a model to a key, beyond its kind: a deployment of a model that relay.cpp
    knows, of OpenAI, of Anthropic or of the other publishers that Azure sells directly, takes
    the traits of its tables, a model fine-tuned those of its base; another one takes those of
    the settings.  The models of Anthropic answer through the interface of the messages of the
    resource (/anthropic/v1/messages of its host services.ai.azure.com), the others through its
    chat completions (/openai/v1/chat/completions of its host openai.azure.com): an endpoint of
    the resource on one of its hosts of Azure (openai.azure.com, services.ai.azure.com,
    cognitiveservices.azure.com) leads to both, and another address, a gateway of its own, keeps
    its host for both.

    The token of GitHub Copilot comes from the sign-in of the user through the device flow of
    GitHub (RFC 8628), with the application of GitHub of Albireo that ALBIREO_GITHUB_CLIENT_ID
    names (common/version.h), or the one the settings give: the user types at github.com/login/
    device the code the service obtained, and the service receives the token, which goes to the
    settings, sealed with the other secrets of the relay.  A fine-grained token of GitHub with
    the permission Copilot Requests, typed as a key, serves the same way.  Every request names
    the integration of the command line of GitHub Copilot in its header Copilot-Integration-Id,
    which the interface of GitHub Copilot asks of every request.

    With the pseudonymization, the texts of a request leave through Pseudalis (pseudonyms.h):
    each personal value is replaced by its substitute, or its tag, and the answer gets the
    values back as it streams.  The images then never leave: a model of the computer that reads
    images describes each of them, and the description goes in its place, protected as the
    texts are.  The same happens without pseudonymization when the external model reads no
    image.
*/

namespace albireo
{

    // The model of the interface that relays a discussion to the external engine.
    extern const char* const relay_model_id;   // "albireo-relay"

    struct relay_model
    {
        std::string id;                     // the model as the provider names it
        std::string name;                   // its name for people
        long context = 0;                   // tokens of its context window
        long max_output = 0;                // tokens of an answer at most, its reasoning included
        bool images = false;                // reads images
        /*
            The reasoning: "none", "toggle" (turned on or off by the request), "always" (always
            on), with the levels of effort the model takes, if any, and the level it takes when
            the request gives none.
        */
        std::string thinking = "none";
        std::vector<std::string> efforts;
        std::string default_effort;
    };

    /*
        The models that relay.cpp knows for a provider ("chatgpt", "claude", "ollama"), newest first;
        none for "openai", "copilot" and "foundry", whose models come from the settings, from the
        account and from the deployments of the resource.
    */
    std::vector<relay_model> known_relay_models(const std::string& provider);

    // Whether the models of a provider search the web themselves when a request asks for it: "claude" and "chatgpt".
    bool relay_provider_searches(const std::string& provider);

    // Whether url can be the base of the interface of an "openai" engine: http:// or https://, no query.
    bool valid_relay_url(const std::string& url);

    /*
        Whether url can be an endpoint of a resource of Microsoft Foundry: https:// and a host,
        whose path, query and fragment the relay leaves aside, the resource being its host.
    */
    bool valid_foundry_url(const std::string& url);

    /*
        The base of the interface of the provider of r: url for "openai", without its last '/';
        for "foundry", the base of the chat completions of its resource, https://<resource>.openai
        .azure.com/openai/v1 for an endpoint of Azure.
    */
    std::string relay_base_url(const relay_settings& r);

    /*
        The base of the interface of the messages of the resource of r ("foundry"), which serves
        its deployments of models of Anthropic: https://<resource>.services.ai.azure.com/anthropic/v1
        for an endpoint of Azure.
    */
    std::string foundry_messages_url(const relay_settings& r);

    /*!
        ensures
            - Gives in m the model that r names, with its traits: those relay.cpp knows for
              "chatgpt", "claude" and "ollama", those of the settings for "openai", those of the
              latest list of the account for "copilot", else those of the settings.  The model
              "auto" of "copilot", which the versions before 1.1.2 wrote in place of a model
              and which GitHub does not list, stands for the model that the account names by
              default once listed, until the settings take that model (model_sink).  For
              "foundry", the deployment r.model with the traits of its model when relay.cpp
              knows it, the model that the latest list of the deployments of the resource gives
              or, before that list, the model that the deployment is named after; those of the
              settings otherwise.
            - Returns false when r names no model, or a model its provider does not offer here.
    !*/
    bool relay_model_of(const relay_settings& r, relay_model& m);

    /*!
        ensures
            - Returns true when r is enabled and has what a request needs: a known provider, a
              model, a valid address for "openai" and "foundry", and its secret when its
              authentication asks for one.  Otherwise why tells what is missing.
    !*/
    bool relay_ready(const relay_settings& r, std::string& why);

    /*!
        ensures
            - Returns true when the relay of r can answer in the offline mode, which keeps this
              computer and its local network alone within reach: an "openai" engine whose
              address is "localhost" or a name under .localhost, reached at 127.0.0.1, an IP
              address of the local network (loopback, private or link-local), or a name of the
              network, which each request resolves (http_resolve_local()), refuses when one of
              its addresses lies elsewhere, and reaches at an address it checked.  The other
              providers need the Internet.  Otherwise why tells it.
    !*/
    bool relay_offline_ready(const relay_settings& r, std::string& why);

    // {"providers": [{"id", "name", "url", "auths", "models": [...]}]}: what the tray offers.
    json relay_catalog();

    // The model of r and its traits as the interface gives them, without the address and the secret.
    json relay_description(const relay_settings& r);

    class relay_service
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The answers of the external engine: each request runs on a thread of its own,
                max_jobs at most at once, and gives its events as the engine of the computer
                does (common/engine_api.h): the text, the reasoning, then the end of the
                answer with its usage, or its error.  The secret goes in the headers of the
                requests alone, and never in a log, an answer or an error.

                The requests follow the proxy and the cancellation of the downloads
                (http_fetch.h), and the stop of the service ends them.  In the offline mode,
                which cancels the downloads, the relay reaches an "openai" engine of this
                computer or of its local network alone, directly, without the proxy: each
                address of its name is checked before any connection, which goes to one of
                them (relay_offline_ready()).
        !*/
    public:
        typedef std::function<void(int kind, const std::string& data)> sink_type;
        typedef std::function<host_settings()> settings_source;
        /*
            Describes an image, a data URL, with a model of the computer that reads images:
            returns false with error when none can, or once cancelled turns true.
        */
        typedef std::function<bool(const std::string& data_url, const std::atomic<bool>& cancelled,
            std::string& description, std::string& error)> image_describer;
        /*
            Keeps the token of GitHub Copilot that a sign-in received, with its account, the base
            of its interface and the application of GitHub it went through, in the profile of
            the provider "copilot" of the settings: returns false when the settings cannot be
            written.
        */
        typedef std::function<bool(const std::string& token, const std::string& account, const std::string& base,
            const std::string& client)> token_sink;
        /*
            Gives the settings the model that the account of a token of GitHub Copilot names as
            its default one, once the list of its models came: the profiles of the provider
            "copilot" that hold that token and name no model, or "auto", which the versions
            before 1.1.2 wrote in place of a model, take it.
        */
        typedef std::function<void(const std::string& token, const std::string& model)> model_sink;

        relay_service(settings_source settings, image_describer describe, token_sink store_token = token_sink(),
            model_sink settle_model = model_sink());
        ~relay_service();
        relay_service(const relay_service&) = delete;
        relay_service& operator=(const relay_service&) = delete;

        /*!
            requires
                - request is the body of a chat completion of the interface of OpenAI, its
                  messages checked by the server (check_media()).
            ensures
                - Starts the answer of request with the external engine of the settings; its
                  events go to sink, from another thread, until the end or the error.  The
                  sampling passes as numbers alone, and the stop sequences only without
                  pseudonymization; the answers of Claude take 64000 tokens at most when the
                  request gives no bound.  With "web_search": true, Claude and the models of
                  OpenAI search the web themselves, the web access of the settings allowing it
                  and the pseudonymization being off.
                - Returns false, with error, the HTTP status and the code of the refusal, when
                  the relay refuses the request at once: turned off or incomplete, an engine
                  out of reach of the offline mode, too many answers in progress, tools, or
                  several choices.
        !*/
        bool submit(const json& request, sink_type sink, uint64_t& id, std::string& error, int& status,
            std::string& code);

        // Ends the answer id, whose last event follows.
        void cancel(uint64_t id);

        // Ends the answers in progress and waits for their threads; submit() refuses afterwards.
        void stop();

        /*!
            ensures
                - Asks the external engine of r for its models, which tells whether its address
                  and its secret are right: {"ok", "models": [...]}, with "url" when the
                  interface of an "openai" engine answers at another base than the address
                  typed (with /v1, or without the path of an operation), or {"ok": false,
                  "error", "code"}, the code naming the failure for the tray ("relay_address",
                  "relay_http_key", ...), with "args": {"s": status} and "detail", the message
                  of the engine, for an HTTP status.  The settings of r stand as they are, the
                  mask of the secret excepted, which the caller replaces by the stored secret.
                - For "copilot", gives also the traits of the models of the account ("details",
                  its default model marked "default") and the account of the token ("user");
                  the profiles of that token without a model take the default one (model_sink).
                - For "foundry", "models" names the deployments of models of chat of the
                  resource, and "details" gives for each one the traits relay_model_of() takes,
                  with "deployed", the model of the deployment, and "known", true when relay.cpp
                  knows that model.  An address that is not one of a resource fails with the
                  code "foundry_address", and one that answers without a list of deployments
                  with "foundry_not_resource".
        !*/
        json test(const relay_settings& r);

        /*!
            ensures
                - Starts the sign-in to GitHub Copilot through the device flow of GitHub, with
                  the application of GitHub client, or the one of the build when client is
                  empty: GitHub gives a code, which the user types at the address of the answer,
                  {"ok": true, "user_code", "verification_uri", "expires_in"}, while the service
                  asks GitHub for the token at the pace GitHub sets, until the user grants it,
                  refuses it or the code expires (copilot_sign_in_state()).  The token granted
                  goes to the settings with its account and the base of its interface
                  (token_sink), never to an answer or a log; the list of the models of the
                  account follows, whose default model a profile without one takes
                  (model_sink).
                - Returns {"ok": false, "error", "code"} when the sign-in cannot start: no
                  application ("copilot_no_application"), the offline mode, GitHub out of
                  reach, or an application that GitHub refuses or whose device flow is off.  A
                  new sign-in ends the one in progress.
        !*/
        json copilot_sign_in(const std::string& client);

        /*
            The state of the sign-in: {"state"}, "idle" before any, "waiting" for the user with
            "user_code", "verification_uri" and the seconds left ("expires_in"), "done" with the
            account ("user"), "denied", "expired", or "failed" with "error" and "code".
        */
        json copilot_sign_in_state();

        // Ends the sign-in in progress, whose state turns "idle".
        void copilot_cancel_sign_in();

        // The state of the pseudonymization: {"found", "reason", "memory": {...}}.
        json pseudonymization_status();

        // Forgets the values kept by the pseudonymization (pseudonym_memory) and the descriptions of the images.
        void forget_pseudonyms();

        static const size_t max_jobs = 8;

    private:
        struct job;
        struct sign_in;
        void run(const std::shared_ptr<job>& j);
        // Asks GitHub for the token of a sign-in until it ends; runs on the thread of the sign-in.
        void sign_in_run(const std::shared_ptr<sign_in>& s);
        /*
            The model of a request to GitHub Copilot: the one of r, or the default one of the
            account for "auto" of the earlier versions, with its traits and the interface that
            serves it (endpoint), from the list of the account, asked again once older than
            copilot_list_seconds.  Returns false with failure, {"error", "code"}, when the list
            cannot be had.
        */
        bool copilot_resolve(const relay_settings& r, bool offline, cancellable* control, relay_model& m,
            std::string& endpoint, json& failure);
        // Gives the default model of a list of the account of the token of r to the settings (model_sink).
        void settle_copilot_model(const relay_settings& r, const std::string& model);
        /*
            The base of the interface of the provider of r: for "openai", the address typed, or
            the same with /v1 when only there a list of models answers, found once per address
            and kept; an engine that answers without listing its models is asked again after
            unlisted_seconds, one out of reach at the next request.  The connection of the
            search is held by control.
        */
        std::string base_of(const relay_settings& r, cancellable* control);
        // Keeps base for the address typed, until the time until (Unix seconds), 0 for as long as the service runs.
        void remember_base(const std::string& typed, const std::string& base, int64_t until);
        // Joins the threads of the answers that ended; jobs_m_ is held.
        void reap();

        settings_source settings_;
        image_describer describe_;
        token_sink store_token_;
        model_sink settle_model_;
        pseudalis_client pseudalis_;
        pseudonym_memory memory_;

        std::mutex jobs_m_;
        std::list<std::shared_ptr<job>> jobs_;
        uint64_t next_id_ = 1;
        bool stopped_ = false;

        // The bases found for the addresses of "openai" engines, max_bases at most, with the end of their use.
        struct known_base
        {
            std::string base;
            int64_t until = 0;
        };
        std::mutex bases_m_;
        std::map<std::string, known_base> bases_;
        static const size_t max_bases = 32;
        static const int unlisted_seconds = 600;

        /*
            What OpenAI refused to the account of a key of "chatgpt", by the SHA-256 of the key:
            the summary of the reasoning or the stream, which the requests of that key leave out
            until the service stops.  max_refused keys at most.
        */
        struct refused_options
        {
            bool summary = false;
            bool stream = false;
        };
        std::mutex refused_m_;
        std::map<std::string, refused_options> refused_;
        static const size_t max_refused = 16;

        // The descriptions of the images by the SHA-256 of their data URL, max_descriptions at most.
        std::mutex descriptions_m_;
        std::list<std::pair<std::string, std::string>> descriptions_;
        static const size_t max_descriptions = 64;

        // The sign-in to GitHub Copilot in progress or ended last, and the threads of the sign-ins.
        std::mutex sign_in_m_;
        std::shared_ptr<sign_in> sign_in_;
        std::vector<std::shared_ptr<sign_in>> sign_ins_;
    };

    /*!
        Reserved for the tests (tests/test_host.cpp).  No setting and no route reaches it.
        ensures
            - Sends the requests of the provider "chatgpt", "claude", "ollama" or "copilot" to
              origin ("http://127.0.0.1:port"), where a test server answers as the provider, and
              those of "github", the sign-in and the interface of GitHub, likewise; an empty
              origin gives them their address back.
    !*/
    void relay_origin_for_tests(const std::string& provider, const std::string& origin);

    /*!
        Reserved for the tests (tests/test_host.cpp).  No setting and no route reaches it.
        ensures
            - The offline mode resolves name, in lowercase, to addresses rather than through the
              resolver of the system; empty addresses give the name back to the resolver.
    !*/
    void relay_name_for_tests(const std::string& name, const std::vector<std::string>& addresses);

}

#endif // ALBIREO_HOST_RELAY_H_
