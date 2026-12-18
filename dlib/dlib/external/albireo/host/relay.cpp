// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#if defined(_WIN32) && !defined(_WIN32_WINNT)
#define _WIN32_WINNT 0x0A00
#endif
#include <dlib/external/httplib/httplib.h>

#include "relay.h"

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <sys/socket.h>
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <set>
#include <thread>
#include <utility>

#include "../common/engine_api.h"
#include "../common/log.h"
#include "../common/platform.h"
#include "../common/version.h"
#include "certificates.h"
#include "crypto.h"
#include "http_fetch.h"

namespace albireo
{

    const char* const relay_model_id = "albireo-relay";

    namespace
    {
        struct known_model
        {
            const char* id;
            const char* name;
            long context;
            long max_output;
            bool images;
            const char* thinking;
            const char* efforts;            // separated by spaces
            const char* default_effort;
        };

        /*
            The seven latest models of the interface of Anthropic that every key reaches, the newest
            first, with their published context windows and outputs (platform.claude.com, November
            2026): each reads images, thinks as it needs (adaptive thinking), and takes five levels of
            effort, its default being the level it takes without one.
        */
        const known_model claude_models[] = {
            { "claude-fable-5-2", "Claude Fable 5.2", 1000000, 128000, true, "always", "low medium high xhigh max",
                "high" },
            { "claude-haiku-5-5", "Claude Haiku 5.5", 1000000, 128000, true, "always", "low medium high xhigh max",
                "medium" },
            { "claude-sonnet-5-5", "Claude Sonnet 5.5", 1000000, 128000, true, "always", "low medium high xhigh max",
                "high" },
            { "claude-opus-5-5", "Claude Opus 5.5", 1000000, 128000, true, "always", "low medium high xhigh max",
                "medium" },
            { "claude-fable-5-1", "Claude Fable 5.1", 1000000, 128000, true, "always", "low medium high xhigh max",
                "high" },
            { "claude-opus-5", "Claude Opus 5", 1000000, 128000, true, "always", "low medium high xhigh max", "high" },
            { "claude-sonnet-5", "Claude Sonnet 5", 1000000, 128000, true, "always", "low medium high xhigh max",
                "high" },
        };

        /*
            The models of the cloud of Ollama of the lowest prices per token (ollama.com/pricing, November
            2026), which an account without subscription pays with its credits, under the names of its
            interface (ollama.com/api/tags), with the context windows of their pages.  The tokens of their
            answers bound the max_tokens of the requests that give one.
        */
        const known_model ollama_models[] = {
            { "gpt-oss:20b", "gpt-oss 20B", 131072, 32768, false, "always", "low medium high", "medium" },
            { "gpt-oss:120b", "gpt-oss 120B", 131072, 32768, false, "always", "low medium high", "medium" },
            { "gemma4:31b", "Gemma 4 31B", 262144, 32768, true, "toggle", "", "" },
            { "nemotron-3-super", "Nemotron 3 Super", 262144, 32768, false, "toggle", "", "" },
            { "glm-5.3-flash", "GLM-5.3 Flash", 1000000, 32768, true, "always", "low high max", "" },
        };

        /*
            The five latest models of the interface of OpenAI that every key reaches, the newest
            first (developers.openai.com, November 2026): each reads images, reasons before every
            answer and takes the levels of effort of its page, the two of the generation 6.2 refusing
            none.  Their context window holds 1050000 tokens, 128000 of them for the answer: the
            922000 left are those a request may hold, which the relay gives as their context.  The
            default of a model is the level its page gives it, empty when its page gives none.
        */
        const known_model chatgpt_models[] = {
            { "gpt-6.2-astra", "GPT-6.2 Astra", 922000, 128000, true, "always", "low medium high xhigh max", "" },
            { "gpt-6.2-sol", "GPT-6.2 Sol", 922000, 128000, true, "always", "low medium high xhigh max", "" },
            { "gpt-6.1-terra", "GPT-6.1 Terra", 922000, 128000, true, "always", "none low medium high xhigh max",
                "medium" },
            { "gpt-6.1-sol", "GPT-6.1 Sol", 922000, 128000, true, "always", "low medium high xhigh max", "medium" },
            { "gpt-6-luna", "GPT-6 Luna", 922000, 128000, true, "always", "none low medium high xhigh max",
                "medium" },
        };

        /*
            The models of OpenAI that Microsoft Foundry deploys beside those of chatgpt_models, with
            the tokens of the request and of the answer and the images of the catalog of Foundry
            (Foundry Models sold directly by Azure, December 2026), and the levels of effort and
            their default of the pages of the models of OpenAI.  The o-series and GPT-5 mini and
            nano, whose pages give no level, take low, medium and high, which every model of OpenAI
            that reasons takes.  GPT-4.1 takes the 128000 tokens of its provisioned deployments,
            below the 300000 of its standard ones.
        */
        const known_model foundry_openai_models[] = {
            { "gpt-6-sol", "GPT-6 Sol", 922000, 128000, true, "always", "none low medium high xhigh max", "" },
            { "gpt-6-astra", "GPT-6 Astra", 922000, 128000, true, "always", "low medium high xhigh max", "" },
            { "gpt-5.6-sol", "GPT-5.6 Sol", 922000, 128000, true, "always", "none low medium high xhigh max",
                "medium" },
            { "gpt-5.6-terra", "GPT-5.6 Terra", 922000, 128000, true, "always", "none low medium high xhigh max",
                "medium" },
            { "gpt-5.6-luna", "GPT-5.6 Luna", 922000, 128000, true, "always", "none low medium high xhigh max",
                "medium" },
            { "gpt-5.5", "GPT-5.5", 922000, 128000, true, "always", "none low medium high xhigh", "medium" },
            { "gpt-5.4", "GPT-5.4", 922000, 128000, true, "always", "none low medium high xhigh", "none" },
            { "gpt-5.4-mini", "GPT-5.4 mini", 272000, 128000, true, "always", "none low medium high xhigh", "none" },
            { "gpt-5.4-nano", "GPT-5.4 nano", 272000, 128000, true, "always", "none low medium high xhigh", "none" },
            { "gpt-5.2", "GPT-5.2", 272000, 128000, true, "always", "none low medium high xhigh", "none" },
            { "gpt-5.1", "GPT-5.1", 272000, 128000, true, "always", "none low medium high", "none" },
            { "gpt-5", "GPT-5", 272000, 128000, true, "always", "minimal low medium high", "" },
            { "gpt-5-mini", "GPT-5 mini", 272000, 128000, true, "always", "low medium high", "" },
            { "gpt-5-nano", "GPT-5 nano", 272000, 128000, true, "always", "low medium high", "" },
            { "o4-mini", "o4-mini", 200000, 100000, true, "always", "low medium high", "" },
            { "o3", "o3", 200000, 100000, true, "always", "low medium high", "" },
            { "o3-mini", "o3-mini", 200000, 100000, false, "always", "low medium high", "" },
            { "o1", "o1", 200000, 100000, true, "always", "low medium high", "" },
            { "gpt-4.1", "GPT-4.1", 128000, 32768, true, "none", "", "" },
            { "gpt-4.1-mini", "GPT-4.1 mini", 128000, 32768, true, "none", "", "" },
            { "gpt-4.1-nano", "GPT-4.1 nano", 128000, 32768, true, "none", "", "" },
            { "gpt-4o", "GPT-4o", 128000, 16384, true, "none", "", "" },
            { "gpt-4o-mini", "GPT-4o mini", 128000, 16384, true, "none", "", "" },
        };

        /*
            The models of the other publishers that Microsoft Foundry sells directly, with the
            traits of its catalog (December 2026), whose requests keep their sampling and
            max_tokens.  Those that reason take no level of effort, apart from the models of
            Mistral (docs.mistral.ai): Mistral Large 4, under the names of Mistral and of the
            catalog of Foundry, always reasons, takes low, medium and high, high by default, and
            refuses none; Mistral and Microsoft publish no bound of its answer, which takes the
            384000 tokens given to the deployment of the tests.  Mistral Medium 3.5 takes the
            levels high and none, so that its reasoning turns on at high and off at none (toggle).
        */
        const known_model foundry_partner_models[] = {
            { "deepseek-v4-pro", "DeepSeek V4 Pro", 1000000, 384000, false, "always", "", "" },
            { "deepseek-v4-flash", "DeepSeek V4 Flash", 1000000, 384000, false, "always", "", "" },
            { "deepseek-v4.1-flash", "DeepSeek V4.1 Flash", 1000000, 384000, false, "always", "", "" },
            { "deepseek-v3.2", "DeepSeek V3.2", 128000, 128000, false, "always", "", "" },
            { "kimi-k3.1-pro", "Kimi K3.1 Pro", 1000000, 262144, true, "always", "", "" },
            { "kimi-k2.6", "Kimi K2.6", 262144, 262144, true, "always", "", "" },
            { "kimi-k2.5", "Kimi K2.5", 262144, 262144, true, "always", "", "" },
            { "grok-4.7", "Grok 4.7", 500000, 500000, true, "none", "", "" },
            { "grok-4.6", "Grok 4.6", 200000, 128000, true, "none", "", "" },
            { "grok-4.1-fast-reasoning", "Grok 4.1 Fast Reasoning", 128000, 128000, true, "always", "", "" },
            { "grok-4.1-fast-non-reasoning", "Grok 4.1 Fast", 128000, 128000, true, "none", "", "" },
            { "grok-4", "Grok 4", 262000, 8192, false, "none", "", "" },
            { "llama-4-maverick-17b-128e-instruct-fp8", "Llama 4 Maverick", 1000000, 1000000, true, "none", "",
                "" },
            { "llama-3.3-70b-instruct", "Llama 3.3 70B", 128000, 8192, false, "none", "", "" },
            { "mai-thinking-1", "MAI-Thinking-1", 256000, 64000, false, "always", "", "" },
            { "mistral-large-4", "Mistral Large 4", 1000000, 384000, true, "always", "low medium high", "high" },
            { "mistral-large-4-0", "Mistral Large 4", 1000000, 384000, true, "always", "low medium high", "high" },
            { "mistral-large-4-latest", "Mistral Large 4", 1000000, 384000, true, "always", "low medium high",
                "high" },
            { "mistral-medium-3-5", "Mistral Medium 3.5", 128000, 128000, true, "toggle", "", "" },
            { "gpt-oss-120b", "gpt-oss-120b", 131072, 131072, false, "always", "", "" },
            { "gpt-oss-20b", "gpt-oss-20b", 131072, 131072, false, "always", "", "" },
        };

        // The levels of effort of an engine of the interface of OpenAI whose model reasons.
        const char* const openai_efforts = "low medium high";

        /*
            The tokens of an answer of Claude, its reasoning included, when the request gives none: the
            documentation of Anthropic advises 64000 to start with at the high levels of effort.
        */
        const long long claude_default_tokens = 64000;

        /*
            The searches of the web that an answer of Claude makes at most, when its request asks for
            them (web_search): each one is billed by Anthropic, and a turn this short never pauses.
        */
        const long long claude_web_searches = 5;

        /*
            The calls of the tool of the web that an answer of ChatGPT makes at most, when its request
            asks for the search (web_search): its searches, which OpenAI bills one by one, and the
            pages it opens or reads through, which count with them.
        */
        const long long chatgpt_web_calls = 10;

        /*
            GitHub Copilot: the base of its interface for the accounts whose sign-in names none,
            and the integration that its requests name in their header Copilot-Integration-Id,
            which its interface asks of every request: the one of the command line of GitHub
            Copilot, through which the Copilot SDK of GitHub serves the applications of its users.
        */
        const char* const copilot_base = "https://api.githubcopilot.com";
        const char* const copilot_integration = "copilot-developer-cli";
        // The hosts of the sign-in to GitHub and of its interface, the only ones a token of GitHub goes to.
        const char* const github_origin_default = "https://github.com";
        const char* const github_api_default = "https://api.github.com";
        // The seconds a list of the models of an account of GitHub Copilot serves before it is asked again.
        const int64_t copilot_list_seconds = 900;
        // The seconds before a list of the deployments of Microsoft Foundry that failed is asked again.
        const int64_t foundry_retry_seconds = 60;

        std::mutex origins_m;
        std::map<std::string, std::string> test_origins;
        std::map<std::string, std::vector<std::string>> test_names;

        // Thrown from the socket of a client about to connect once its answer or the requests of the service end.
        struct answer_cancelled
        {
        };

        std::vector<std::string> split_words(const char* text)
        {
            std::vector<std::string> words;
            std::string w;
            for (const char* p = text; ; ++p)
            {
                if (*p == ' ' || *p == '\0')
                {
                    if (!w.empty()) words.push_back(w);
                    w.clear();
                    if (*p == '\0') break;
                }
                else
                {
                    w += *p;
                }
            }
            return words;
        }

        relay_model model_of(const known_model& k)
        {
            relay_model m;
            m.id = k.id;
            m.name = k.name;
            m.context = k.context;
            m.max_output = k.max_output;
            m.images = k.images;
            m.thinking = k.thinking;
            m.efforts = split_words(k.efforts);
            m.default_effort = k.default_effort;
            return m;
        }

        json model_json(const relay_model& m)
        {
            json j = json::object();
            j["id"] = m.id;
            j["name"] = m.name;
            j["context"] = static_cast<long long>(m.context);
            j["max_output"] = static_cast<long long>(m.max_output);
            j["images"] = m.images;
            j["thinking"] = m.thinking;
            json efforts = json::array();
            for (const std::string& e : m.efforts) efforts.push_back(e);
            j["efforts"] = efforts;
            j["default_effort"] = m.default_effort;
            return j;
        }

        // The name of a provider for people: OpenAI for its own interface as for the engines that speak it.
        const char* provider_name(const std::string& provider)
        {
            if (provider == "claude") return "Claude";
            if (provider == "ollama") return "Ollama";
            if (provider == "copilot") return "GitHub Copilot";
            if (provider == "foundry") return "Foundry AI";
            return "OpenAI";
        }

        // The authentication a provider takes: the key alone for those whose address relay.cpp knows.
        std::string auth_of(const relay_settings& r)
        {
            return r.provider == "openai" ? r.auth : std::string("key");
        }

        bool has_effort(const relay_model& m, const std::string& level)
        {
            return std::find(m.efforts.begin(), m.efforts.end(), level) != m.efforts.end();
        }

        // The lowest of the levels of effort that m takes, from none to max, empty when it takes none of them.
        std::string lowest_effort(const relay_model& m)
        {
            for (const char* level : { "none", "minimal", "low", "medium", "high", "xhigh", "max" })
                if (has_effort(m, level)) return level;
            return std::string();
        }

        /*
            The headers of a request to the provider of r, the secret included; messages tells a
            request of GitHub Copilot or of Microsoft Foundry to the interface of the messages of
            Anthropic.  Microsoft Foundry takes the key of its resource in the header api-key, which
            its interfaces of OpenAI and of Anthropic both read.
        */
        httplib::Headers headers_of(const relay_settings& r, bool messages = false)
        {
            httplib::Headers h;
            const std::string auth = auth_of(r);
            if (r.provider == "copilot")
            {
                h.emplace("Authorization", "Bearer " + r.secret);
                h.emplace("Copilot-Integration-Id", copilot_integration);
                if (messages) h.emplace("anthropic-version", "2023-06-01");
            }
            else if (r.provider == "foundry")
            {
                h.emplace("api-key", r.secret);
                if (messages) h.emplace("anthropic-version", "2023-06-01");
            }
            else if (r.provider == "claude")
            {
                h.emplace("x-api-key", r.secret);
                h.emplace("anthropic-version", "2023-06-01");
            }
            else if (auth == "key")
            {
                h.emplace("Authorization", "Bearer " + r.secret);
            }
            else if (auth == "basic")
            {
                h.emplace("Authorization", "Basic " + base64_encode(r.user + ":" + r.secret));
            }
            h.emplace("Accept", "application/json, text/event-stream");
            return h;
        }

        // The hosts of Azure of a resource of Microsoft Foundry, each one <resource> followed by one of them.
        const char* const azure_domains[] = { ".openai.azure.com", ".services.ai.azure.com",
            ".cognitiveservices.azure.com" };

        /*
            The resource of an endpoint of Microsoft Foundry on one of its hosts of Azure, which
            lead to the same resource: its name, the letters, digits and hyphens before the
            domain; empty for another address, a gateway of its own among them.
        */
        std::string azure_resource_of(const std::string& url)
        {
            url_parts u;
            if (url.compare(0, 8, "https://") != 0 || url.size() > 2048 || !parse_url(url, u)) return std::string();
            std::string host = u.origin.substr(8);
            // A port, a user or an address in brackets: no host of Azure.
            if (host.find_first_of(":@[?#") != std::string::npos) return std::string();
            for (char& c : host) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            for (const char* domain : azure_domains)
            {
                const size_t n = std::strlen(domain);
                if (host.size() <= n || host.compare(host.size() - n, n, domain) != 0) continue;
                const std::string name = host.substr(0, host.size() - n);
                const bool plain = name.size() <= 64
                    && name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-") == std::string::npos;
                return plain ? name : std::string();
            }
            return std::string();
        }

        /*
            A text of the external engine without the secret, the user and the host of the settings,
            which an error may quote: a gateway that echoes the header of the authentication.  A
            key quoted with a part of it masked, as OpenAI quotes the first and the last characters
            of a key it refuses, goes whole: every run of letters, digits, hyphens and underscores
            around three asterisks or more.
        */
        std::string redacted(std::string text, const relay_settings& r)
        {
            std::vector<std::string> hidden;
            if (r.secret.size() >= 4) hidden.push_back(r.secret);
            if (!r.secret.empty() && !r.user.empty()) hidden.push_back(base64_encode(r.user + ":" + r.secret));
            if (r.user.size() >= 3) hidden.push_back(r.user);
            // The resource of Microsoft Foundry, which names each of its hosts.
            const std::string resource = r.provider == "foundry" ? azure_resource_of(r.url) : std::string();
            if (resource.size() >= 3) hidden.push_back(resource);
            url_parts u;
            if ((r.provider == "openai" || r.provider == "foundry") && parse_url(r.url, u))
            {
                const size_t host = u.origin.find("://");
                if (host != std::string::npos && u.origin.size() > host + 3)
                {
                    // The host with its port, then alone.
                    const std::string named = u.origin.substr(host + 3);
                    hidden.push_back(named);
                    const size_t colon = named.rfind(':');
                    if (colon != std::string::npos && named.find(']', colon) == std::string::npos && colon >= 3)
                        hidden.push_back(named.substr(0, colon));
                }
            }
            for (const std::string& h : hidden)
                for (size_t at = text.find(h); at != std::string::npos; at = text.find(h, at + 8))
                    text.replace(at, h.size(), "********");
            auto of_a_key = [](char c) {
                return std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '*';
            };
            for (size_t at = text.find("***"); at != std::string::npos; at = text.find("***", at))
            {
                size_t begin = at, end = at;
                while (begin > 0 && of_a_key(text[begin - 1])) --begin;
                while (end < text.size() && of_a_key(text[end])) ++end;
                text.replace(begin, end - begin, "********");
                at = begin + 8;
            }
            return text;
        }

        // The message that an external engine gives with an error, without the secret, the user and the host.
        std::string provider_message(const std::string& body, const relay_settings& r)
        {
            const json j = json::parse_or_null(body.substr(0, 64 * 1024));
            std::string message;
            if (j["error"].is_string()) message = j["error"].as_string();
            else if (j["error"]["message"].is_string()) message = j["error"]["message"].as_string();
            else if (j["message"].is_string()) message = j["message"].as_string();
            else if (j["detail"].is_string()) message = j["detail"].as_string();
            message = redacted(message, r);
            if (message.size() > 300) message = message.substr(0, 300) + "...";
            return message;
        }

        // The code of an HTTP status of an external engine, by which the tray words it in its language.
        const char* status_code(int status)
        {
            if (status == 401 || status == 403) return "relay_http_key";
            if (status == 402) return "relay_http_credit";
            if (status == 404) return "relay_http_address";
            if (status == 413) return "relay_http_size";
            if (status == 429) return "relay_http_limit";
            if (status >= 500) return "relay_http_failing";
            return "relay_http_refused";
        }

        std::string status_text(int status)
        {
            std::string what;
            if (status == 401 || status == 403) what = "the external engine refuses the key or the user";
            else if (status == 402) what = "the account of the external engine has no credit left";
            else if (status == 404) what = "the external engine knows neither this model nor this address";
            else if (status == 413) what = "the external engine refuses a request this large";
            else if (status == 429) what = "the external engine limits the requests or the credits of the account";
            else if (status >= 500) what = "the external engine is overloaded or failing";
            else what = "the external engine refuses the request";
            return what + " (HTTP " + std::to_string(status) + ")";
        }

        // The message of an error that an external engine answered, without the request it may quote.
        std::string provider_error(int status, const std::string& body, const relay_settings& r)
        {
            const std::string message = provider_message(body, r);
            return status_text(status) + (message.empty() ? "" : ": " + message);
        }

        std::string transfer_error(const httplib::Error e)
        {
            switch (e)
            {
            case httplib::Error::Connection: return "the external engine cannot be reached";
            case httplib::Error::ConnectionTimeout: return "the external engine does not accept the connection";
            case httplib::Error::Read: return "the answer of the external engine was cut";
            case httplib::Error::Write: return "the request could not be sent to the external engine";
            case httplib::Error::SSLConnection: return "the secure connection to the external engine failed";
            case httplib::Error::SSLServerVerification:
                return "the certificate of the external engine is not trusted, as when a filter of the network "
                    "inspects the connections";
            case httplib::Error::SSLServerHostnameVerification:
                return "the certificate of the external engine names another server";
            case httplib::Error::Timeout: return "the external engine stopped answering";
            default: return std::string("the request to the external engine failed: ") + httplib::to_string(e);
            }
        }

        // The code of a failed transfer, by which the tray words it in its language.
        const char* transfer_code(const httplib::Error e)
        {
            switch (e)
            {
            case httplib::Error::SSLServerVerification:
            case httplib::Error::SSLServerHostnameVerification: return "relay_certificate";
            case httplib::Error::Read:
            case httplib::Error::Timeout: return "relay_no_answer";
            default: return "relay_unreachable";
            }
        }

        /*
            Whether the origin "scheme://host:port" holds a host and a port alone: a name of
            letters, digits, dots, hyphens and underscores, or an IPv6 address in brackets, then
            ":" and a port from 1 to 65535.  A user, a query or a fragment there would make the
            client reach another host than the one the offline mode checks.
        */
        bool plain_authority(const std::string& origin)
        {
            const size_t scheme = origin.find("://");
            if (scheme == std::string::npos) return false;
            const std::string a = origin.substr(scheme + 3);
            size_t i = 0;
            if (!a.empty() && a[0] == '[')
            {
                const size_t close = a.find(']');
                if (close == std::string::npos || close < 3) return false;
                for (i = 1; i < close; ++i)
                    if (!std::isxdigit(static_cast<unsigned char>(a[i])) && a[i] != ':' && a[i] != '.') return false;
                i = close + 1;
            }
            else
            {
                while (i < a.size() && (std::isalnum(static_cast<unsigned char>(a[i])) || a[i] == '.' || a[i] == '-'
                    || a[i] == '_'))
                    ++i;
                if (i == 0) return false;
            }
            if (i == a.size()) return true;
            const std::string port = a.substr(i + 1);
            if (a[i] != ':' || port.empty() || port.size() > 5
                || port.find_first_not_of("0123456789") != std::string::npos)
                return false;
            const long value = std::atol(port.c_str());
            return value >= 1 && value <= 65535;
        }

        // The host of an origin "scheme://host:port" as it is written, an IPv6 address without its brackets.
        std::string written_host(const std::string& origin)
        {
            const size_t scheme = origin.find("://");
            std::string host = origin.substr(scheme == std::string::npos ? 0 : scheme + 3);
            if (!host.empty() && host[0] == '[')
            {
                const size_t end = host.find(']');
                return host.substr(1, end == std::string::npos ? std::string::npos : end - 1);
            }
            return host.substr(0, host.find_first_of(":/"));
        }

        // The host of an origin in lowercase.
        std::string origin_host(const std::string& origin)
        {
            std::string host = written_host(origin);
            for (char& c : host) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            return host;
        }

        // Whether url can be the base of the interface of an account of GitHub Copilot: a host of githubcopilot.com.
        bool copilot_host(const std::string& url)
        {
            url_parts u;
            if (url.compare(0, 8, "https://") != 0 || url.size() > 256 || !parse_url(url, u)) return false;
            if (!(u.target.empty() || u.target == "/")) return false;
            const std::string host = origin_host(u.origin);
            const std::string domain = ".githubcopilot.com";
            if (host.size() <= domain.size() || host.compare(host.size() - domain.size(), domain.size(), domain) != 0)
                return false;
            for (const char c : host)
                if (!std::isalnum(static_cast<unsigned char>(c)) && c != '.' && c != '-') return false;
            return true;
        }

        // The origin of the sign-in to GitHub ("github"), or of its interface, or the one of the tests.
        std::string github_origin(bool api)
        {
            std::lock_guard<std::mutex> lock(origins_m);
            auto it = test_origins.find("github");
            if (it != test_origins.end()) return it->second;
            return api ? github_api_default : github_origin_default;
        }

        /*
            The addresses of the name host, which the resolver of the system gives within the bound
            of http_resolve_local(), whatever the cancellation of the downloads; empty with error
            when the name has none.
        */
        std::vector<std::string> resolve_name(const std::string& host, std::string& error)
        {
            {
                std::lock_guard<std::mutex> lock(origins_m);
                auto it = test_names.find(host);
                if (it != test_names.end()) return it->second;
            }
            std::vector<std::string> addresses;
            if (!http_resolve_local(host, addresses, error)) addresses.clear();
            return addresses;
        }

        // Whether the IPv4 address of 4 bytes lies on this computer or its local network.
        bool local_v4(const unsigned char* a)
        {
            const bool unspecified = a[0] == 0 && a[1] == 0 && a[2] == 0 && a[3] == 0;
            return unspecified || a[0] == 127 || a[0] == 10 || (a[0] == 172 && (a[1] & 0xf0) == 16)
                || (a[0] == 192 && a[1] == 168) || (a[0] == 169 && a[1] == 254);
        }

        /*
            Whether the address numeric, its zone left aside, lies on this computer or its local
            network: unspecified or loopback (0.0.0.0, 127.0.0.0/8, ::, ::1), private
            (10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16, fc00::/7) or link-local (169.254.0.0/16,
            fe80::/10), an IPv4 address mapped in IPv6 as that IPv4 address.  Every other
            address, the shared space of the operators and the tunnels or translations of IPv6
            included, leads off the local network.
        */
        bool local_network_address(const std::string& numeric)
        {
            const std::string text = numeric.substr(0, numeric.find('%'));
            unsigned char b[16] = {};
            if (inet_pton(AF_INET, text.c_str(), b) == 1) return local_v4(b);
            if (inet_pton(AF_INET6, text.c_str(), b) != 1) return false;
            static const unsigned char mapped[12] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff };
            if (std::memcmp(b, mapped, sizeof(mapped)) == 0) return local_v4(b + 12);
            bool zeros = true;
            for (int i = 0; i < 15; ++i) zeros = zeros && b[i] == 0;
            return (zeros && b[15] <= 1) || (b[0] & 0xfe) == 0xfc || (b[0] == 0xfe && (b[1] & 0xc0) == 0x80);
        }

        // Whether host is an IPv4 or IPv6 address rather than a name.
        bool address_literal(const std::string& host)
        {
            unsigned char bytes[16];
            return inet_pton(AF_INET, host.c_str(), bytes) == 1 || inet_pton(AF_INET6, host.c_str(), bytes) == 1;
        }

        // "localhost" and the names under .localhost, which name this computer whatever the resolver gives.
        bool loopback_name(const std::string& host)
        {
            const std::string tail = ".localhost";
            return host == "localhost"
                || (host.size() > tail.size() && host.compare(host.size() - tail.size(), tail.size(), tail) == 0);
        }

        const char* const offline_remote = "offline mode: the address of the engine is neither on this computer nor "
            "on its local network";

        /*
            Whether host lies on this computer or its local network, which the offline mode keeps
            within reach: a loopback name, an address of the local network
            (local_network_address()), or a name whose every address is so.  why and code say
            otherwise.  address receives the address checked that the request connects to, so
            that no later resolution of the name leads elsewhere: 127.0.0.1 for a loopback name,
            which the resolver of Windows may answer otherwise, and for another name an IPv4
            address first, where the engines listen most often, else an IPv6 address with its
            zone.  It stays empty for an address, which the client connects to as it is.
        */
        bool local_host(const std::string& host, std::string& why, std::string& code, std::string& address)
        {
            address.clear();
            if (loopback_name(host))
            {
                address = "127.0.0.1";
                return true;
            }
            const bool literal = address_literal(host);
            std::string error;
            const std::vector<std::string> addresses = literal ? std::vector<std::string>{ host }
                : resolve_name(host, error);
            if (addresses.empty())
            {
                why = "offline mode: the name of the engine is not resolved on this network"
                    + (error.empty() ? std::string() : ": " + error);
                code = "relay_offline_unresolved";
                return false;
            }
            for (const std::string& a : addresses)
                if (!local_network_address(a))
                {
                    why = offline_remote;
                    code = "relay_offline_remote";
                    return false;
                }
            if (literal) return true;
            address = addresses.front();
            for (const std::string& a : addresses)
                if (a.find(':') == std::string::npos)
                {
                    address = a;
                    break;
                }
            return true;
        }

        /*
            The client of the relay for origin.  Online, a client of the downloads (http_client()),
            with their proxy and their cancellation.  In the offline mode, which cancels the
            downloads, an engine of the interface of OpenAI on this computer or its local network
            alone, reached directly: its requests end with the cancellation of their answer, and
            with the stop of the service through their registration (http_registration).  code
            names a refusal of the offline mode for the tray.
        */
        std::shared_ptr<httplib::Client> relay_client(const relay_settings& r, bool offline, const std::string& origin,
            int timeout_seconds, std::string& error, std::string& code)
        {
            if (!offline)
            {
                std::shared_ptr<httplib::Client> c = http_client(origin, timeout_seconds, error);
                if (!c && !http_cancelled())
                {
                    // The server or the proxy out of reach, which the tray words in its language.
                    std::string host, user, password;
                    int port = 0;
                    code = http_proxy_for(origin, host, port, user, password) ? "relay_proxy" : "relay_unreachable";
                    wipe_secret(password);
                }
                return c;
            }
            if (r.provider != "openai")
            {
                error = std::string("offline mode: ") + provider_name(r.provider) + " needs the Internet";
                code = "relay_offline";
                return nullptr;
            }
            std::string address;
            if (!local_host(origin_host(origin), error, code, address)) return nullptr;
            auto c = std::make_shared<httplib::Client>(origin);
            if (!address.empty()) c->set_hostname_addr_map({ { written_host(origin), address } });
            c->set_follow_location(false);
            c->set_connection_timeout(connect_seconds, 0);
            c->set_read_timeout(timeout_seconds, 0);
            c->set_write_timeout(timeout_seconds, 0);
            c->set_keep_alive(false);
            c->set_default_headers({ { "User-Agent", std::string(ALBIREO_PRODUCT_NAME) + "/" + ALBIREO_VERSION } });
            return c;
        }

        // The answer of GET <base>/models: its status, or the failure of its transfer, and the models it lists.
        struct model_listing
        {
            int status = 0;
            httplib::Error transfer = httplib::Error::Success;
            std::string error;              // the client could not be made: offline, a proxy, the service stopping
            std::string code;               // the refusal of the offline mode, for the tray
            bool listed = false;            // a list of models, {"data": [{"id"}, ...]}
            json models = json::array();
            json answer;                    // the list as the engine gave it
            std::string body;               // the start of an answer of another status, for its message
        };

        /*
            Asks base for its models, at path under it, the connection held by control when given,
            which a cancellation stops; offline, the client of the offline mode (relay_client()).
        */
        model_listing list_models(const relay_settings& r, bool offline, const std::string& base, int timeout_seconds,
            cancellable* control, const char* path = "/models")
        {
            model_listing out;
            url_parts u;
            if (!parse_url(base + path, u))
            {
                out.error = "the relay has no valid address";
                return out;
            }
            std::shared_ptr<httplib::Client> client = relay_client(r, offline, u.origin, timeout_seconds, out.error,
                out.code);
            if (!client) return out;
            // The cancellation of the downloads, which the offline mode holds, ends the requests online only.
            if (control)
            {
                client->set_socket_options([control, offline](socket_t sock) {
                    if (!(!offline && http_cancelled()) && !control->cancelled()) return;
                    httplib::detail::close_socket(sock);
                    throw answer_cancelled();
                });
                control->hold(client);
            }
            http_registration registered(client);
            httplib::Result res;
            try
            {
                if (!control || !control->cancelled()) res = client->Get(u.target, headers_of(r));
            }
            catch (...)
            {
            }
            if (control) control->release();
            if (!res)
            {
                // A request not sent, or stopped by its socket, is a cancellation.
                out.transfer = (control && control->cancelled()) || (!offline && http_cancelled())
                    ? httplib::Error::Canceled : res.error();
                return out;
            }
            out.status = res->status;
            if (res->status != 200)
            {
                out.body = res->body.substr(0, 64 * 1024);
                return out;
            }
            out.answer = json::parse_or_null(res->body.substr(0, size_t(8) << 20));
            const json& data = out.answer["data"];
            out.listed = data.is_array();
            for (const json& m : data.elements())
            {
                if (out.models.size() >= 500) break;
                if (m["id"].is_string()) out.models.push_back(m["id"]);
            }
            return out;
        }

        /*
            The bases where the interface of an "openai" engine may answer for its address: the
            address typed, without the path of an operation pasted with it, then the same with /v1,
            where most engines serve it (Ollama, vLLM, LM Studio).
        */
        std::vector<std::string> openai_bases(const relay_settings& r)
        {
            std::string base = relay_base_url(r);
            for (const char* tail : { "/chat/completions", "/completions", "/models" })
            {
                const size_t n = std::strlen(tail);
                if (base.size() > n && base.compare(base.size() - n, n, tail) == 0)
                {
                    base.erase(base.size() - n);
                    break;
                }
            }
            while (!base.empty() && base.back() == '/') base.pop_back();
            std::vector<std::string> bases{ base };
            if (base.size() < 3 || base.compare(base.size() - 3, 3, "/v1") != 0) bases.push_back(base + "/v1");
            return bases;
        }

        /*
            The answer of the base where the interface of the provider of r lies, which base gives:
            the first base whose answer is no "nothing here" (404, 405, or a page that lists no
            models), the address typed when every base answers so.
        */
        model_listing reach_interface(const relay_settings& r, bool offline, int timeout_seconds, cancellable* control,
            std::string& base)
        {
            const std::vector<std::string> bases = r.provider == "openai" ? openai_bases(r)
                : std::vector<std::string>{ relay_base_url(r) };
            model_listing first;
            base = bases.front();
            for (size_t i = 0; i < bases.size(); ++i)
            {
                model_listing l = list_models(r, offline, bases[i], timeout_seconds, control);
                const bool nothing = l.status == 404 || l.status == 405 || (l.status == 200 && !l.listed);
                if (i == 0) first = l;
                // A client refused settles every base, which lie on the same server.
                if (!l.error.empty()) return l;
                // A base that cannot be reached settles nothing for the next one, which lies on the same server.
                if (i == 0 ? !nothing : l.status != 0 && !nothing)
                {
                    base = bases[i];
                    return l;
                }
                if (control && control->cancelled()) break;
            }
            return first;
        }

        // A model of the list of an account of GitHub Copilot.
        struct copilot_entry
        {
            relay_model model;
            std::string endpoint;               // "/chat/completions", "/responses" or "/v1/messages"
            bool chosen = false;                // the model that the account names for chat by default
        };

        // The latest list of the models of an account, by the SHA-256 of its token, and its time.
        struct copilot_list
        {
            std::string account;
            int64_t time = 0;
            std::vector<copilot_entry> models;
        };
        std::mutex copilot_m;
        copilot_list copilot_models;
        /*
            The SHA-256 of the last token that GitHub Copilot refused (HTTP 401): a token revoked on
            GitHub, unused for a year, or the oldest of more than ten tokens of the account for the
            application, which GitHub then revokes.  The relay waits for a new sign-in until a request
            with that token succeeds again.
        */
        std::string copilot_refused;
        const char* const copilot_refused_reason = "GitHub Copilot refuses the token of the account: sign in again";

        // Notes the answer of GitHub Copilot to a request made with the token of r: a refusal, or a success.
        void note_copilot_answer(const relay_settings& r, int status)
        {
            if (r.provider != "copilot" || r.secret.empty() || (status != 401 && status != 200)) return;
            const std::string token = sha256_hex(r.secret);
            std::lock_guard<std::mutex> lock(copilot_m);
            if (status == 200)
            {
                if (copilot_refused == token) copilot_refused.clear();
                return;
            }
            if (copilot_refused != token)
                log_warning("relay: GitHub Copilot refuses the token of the account (HTTP 401): a new sign-in is "
                    "needed");
            copilot_refused = token;
        }

        // Whether GitHub Copilot refused the token of r at its last request.
        bool copilot_token_refused(const relay_settings& r)
        {
            if (r.provider != "copilot" || r.secret.empty()) return false;
            std::lock_guard<std::mutex> lock(copilot_m);
            return !copilot_refused.empty() && copilot_refused == sha256_hex(r.secret);
        }

        /*
            The models of chat of the answer of GET <base>/models of GitHub Copilot that the
            account may choose, with their traits: those of embeddings, those its policy turns off
            and those its picker leaves out stay aside.  Each one goes to its chat completions when
            it lists them, else to its responses, else to its messages.
        */
        std::vector<copilot_entry> copilot_entries(const json& answer)
        {
            std::vector<copilot_entry> out;
            const json& data = answer["data"];
            for (const json& e : data.elements())
            {
                if (out.size() >= 200) break;
                const json& caps = e["capabilities"];
                if (!e["id"].is_string() || e["id"].as_string().empty() || e["id"].as_string().size() > 128) continue;
                if (caps["type"].is_string() && caps["type"].as_string() != "chat") continue;
                if (e["model_picker_enabled"].is_bool() && !e["model_picker_enabled"].as_bool()) continue;
                if (e["policy"]["state"].as_string() == "disabled") continue;
                copilot_entry c;
                c.model.id = e["id"].as_string();
                c.model.name = e["name"].str(c.model.id);
                const json& limits = caps["limits"];
                const long long context = limits["max_context_window_tokens"].as_int(
                    limits["max_prompt_tokens"].as_int(128000));
                const long long output = limits["max_output_tokens"].as_int(16384);
                c.model.context = static_cast<long>(std::min<long long>(std::max<long long>(context, 1024), 1LL << 24));
                c.model.max_output = static_cast<long>(std::min<long long>(std::max<long long>(output, 16), 1LL << 20));
                const json& supports = caps["supports"];
                c.model.images = supports["vision"].as_bool(false);
                // The levels of effort its reasoning takes when the list gives them, the three of OpenAI otherwise.
                const json& effort = supports["reasoning_effort"];
                for (const json& level : effort.elements())
                    if (level.is_string() && level.as_string().size() <= 16)
                        c.model.efforts.push_back(level.as_string());
                if (c.model.efforts.empty() && effort.as_bool(false)) c.model.efforts = split_words(openai_efforts);
                c.model.thinking = c.model.efforts.empty() ? "none" : "always";
                std::vector<std::string> endpoints;
                const json& listed = e["supported_endpoints"];
                for (const json& p : listed.elements()) endpoints.push_back(p.as_string());
                auto serves = [&endpoints](const char* p) {
                    return std::find(endpoints.begin(), endpoints.end(), p) != endpoints.end();
                };
                c.endpoint = endpoints.empty() || serves("/chat/completions") ? "/chat/completions"
                    : serves("/responses") ? "/responses" : serves("/v1/messages") ? "/v1/messages"
                    : "/chat/completions";
                c.chosen = e["is_chat_default"].as_bool(false);
                out.push_back(c);
            }
            return out;
        }

        /*
            The failure of a listing of models as the tray takes it: {"error", "code"}, with
            "args": {"s": status} and "detail", the message of the engine, for an HTTP status.
        */
        json listing_failure(const model_listing& l, const relay_settings& r)
        {
            json o = json::object();
            o["ok"] = false;
            if (!l.error.empty())
            {
                o["error"] = l.error;
                if (!l.code.empty()) o["code"] = l.code;
                return o;
            }
            if (l.status == 0)
            {
                const bool cancelled = l.transfer == httplib::Error::Canceled;
                o["error"] = cancelled ? std::string("the request to the external engine was cancelled")
                    : transfer_error(l.transfer);
                if (!cancelled) o["code"] = transfer_code(l.transfer);
                return o;
            }
            o["error"] = provider_error(l.status, l.body, r);
            o["code"] = status_code(l.status);
            json args = json::object();
            args["s"] = std::to_string(l.status);
            o["args"] = args;
            // The message of the engine, in its language, which the tray adds to its own.
            const std::string message = provider_message(l.body, r);
            if (!message.empty()) o["detail"] = message;
            return o;
        }

        /*
            Asks GitHub Copilot for the models of the account of the token of r, which the list of
            the service then keeps (copilot_models).  Returns false with failure otherwise.
        */
        bool copilot_fetch(const relay_settings& r, bool offline, int timeout_seconds, cancellable* control,
            std::vector<copilot_entry>& models, json& failure)
        {
            const model_listing l = list_models(r, offline, relay_base_url(r), timeout_seconds, control);
            note_copilot_answer(r, l.status);
            if (l.status != 200)
            {
                failure = listing_failure(l, r);
                if (l.status == 401) failure["code"] = "copilot_token_refused";
                return false;
            }
            if (!l.listed)
            {
                failure = json::object();
                failure["error"] = "GitHub Copilot answered without a list of models";
                failure["code"] = "relay_not_interface";
                return false;
            }
            models = copilot_entries(l.answer);
            std::lock_guard<std::mutex> lock(copilot_m);
            copilot_models.account = sha256_hex(r.secret);
            copilot_models.time = now_unix();
            copilot_models.models = models;
            return true;
        }

        // The model that a list of an account names as its default one for chat, else its first model.
        std::string copilot_default(const std::vector<copilot_entry>& models)
        {
            for (const copilot_entry& e : models)
                if (e.chosen) return e.model.id;
            return models.empty() ? std::string() : models.front().model.id;
        }

        std::string lowercase(std::string text)
        {
            for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            return text;
        }

        /*
            Microsoft Foundry: the root under which the resource of r serves /openai and /anthropic,
            the host openai.azure.com of the resource of an endpoint of Azure, or its host
            services.ai.azure.com for the interface of the messages (messages).  Another address, a
            gateway of its own, is its root as typed, without its query and without /openai or
            /openai/v1 at its end.  The tests give the origin of their server.
        */
        std::string foundry_root(const relay_settings& r, bool messages)
        {
            {
                std::lock_guard<std::mutex> lock(origins_m);
                auto it = test_origins.find("foundry");
                if (it != test_origins.end()) return it->second;
            }
            const std::string resource = azure_resource_of(r.url);
            if (!resource.empty())
                return "https://" + resource + (messages ? ".services.ai.azure.com" : ".openai.azure.com");
            std::string root = r.url.substr(0, r.url.find_first_of("?#"));
            while (!root.empty() && root.back() == '/') root.pop_back();
            for (const char* tail : { "/openai/v1", "/openai" })
            {
                const size_t n = std::strlen(tail);
                if (root.size() > n && root.compare(root.size() - n, n, tail) == 0)
                {
                    root.erase(root.size() - n);
                    break;
                }
            }
            return root;
        }

        // Whether a model deployed is one of Anthropic, which the interface of the messages serves.
        bool anthropic_model(const std::string& deployed)
        {
            return lowercase(deployed).compare(0, 6, "claude") == 0;
        }

        /*
            The name of a model deployed as relay.cpp knows it: in lower case, without the suffix of
            a fine-tuning (".ft-") nor a version given as a date at its end (-YYYY-MM-DD), a model
            fine-tuned taking the traits of its base.
        */
        std::string base_model_name(const std::string& deployed)
        {
            std::string name = lowercase(deployed);
            const size_t tuned = name.find(".ft-");
            if (tuned != std::string::npos) name.erase(tuned);
            if (name.size() > 11)
            {
                const size_t at = name.size() - 11;
                bool date = name[at] == '-' && name[at + 5] == '-' && name[at + 8] == '-';
                for (const size_t i : { 1, 2, 3, 4, 6, 7, 9, 10 })
                    date = date && std::isdigit(static_cast<unsigned char>(name[at + i]));
                if (date) name.erase(at);
            }
            return name;
        }

        /*
            Whether a model deployed is one of OpenAI, whose models that reason refuse the sampling
            and max_tokens: gpt-, then o and a digit, apart from gpt-oss, which Azure serves as the
            models of the other publishers.
        */
        bool openai_model(const std::string& deployed)
        {
            const std::string name = lowercase(deployed);
            if (name.compare(0, 7, "gpt-oss") == 0) return false;
            return name.compare(0, 4, "gpt-") == 0
                || (name.size() > 1 && name[0] == 'o' && std::isdigit(static_cast<unsigned char>(name[1])));
        }

        /*
            Whether a model deployed answers the chat completions: those of embeddings, speech,
            images, video and documents stay aside, with the models of OpenAI that the interface of
            the responses serves alone, its codex models, its pro models and its model of the use
            of a computer.
        */
        bool chat_model(const std::string& deployed)
        {
            const std::string name = lowercase(deployed);
            for (const char* other : { "embed", "rerank", "whisper", "tts", "transcribe", "realtime", "audio",
                    "dall-e", "image", "sora", "flux", "stable-diffusion", "ocr", "document-ai", "decision", "codex",
                    "computer-use" })
                if (name.find(other) != std::string::npos) return false;
            const std::string base = base_model_name(deployed);
            const bool pro = base.size() > 4 && base.compare(base.size() - 4, 4, "-pro") == 0;
            return !(pro && openai_model(deployed));
        }

        /*
            The model that relay.cpp knows by the name of a model deployed (base_model_name()): one
            of OpenAI (chatgpt_models, foundry_openai_models), of the other publishers of Microsoft
            Foundry (foundry_partner_models) or of Anthropic (claude_models).
        */
        bool known_deployed(const std::string& deployed, relay_model& m)
        {
            const std::string name = base_model_name(deployed);
            const std::pair<const known_model*, size_t> tables[] = {
                { chatgpt_models, sizeof(chatgpt_models) / sizeof(chatgpt_models[0]) },
                { foundry_openai_models, sizeof(foundry_openai_models) / sizeof(foundry_openai_models[0]) },
                { foundry_partner_models, sizeof(foundry_partner_models) / sizeof(foundry_partner_models[0]) },
                { claude_models, sizeof(claude_models) / sizeof(claude_models[0]) },
            };
            for (const auto& t : tables)
                for (size_t i = 0; i < t.second; ++i)
                    if (name == t.first[i].id)
                    {
                        m = model_of(t.first[i]);
                        return true;
                    }
            return false;
        }

        /*
            The model of a deployment of Microsoft Foundry, under the name of the deployment, which
            its requests give as their model: the traits of the model deployed when relay.cpp knows
            it (known), those of the settings of r otherwise.
        */
        relay_model foundry_model(const relay_settings& r, const std::string& deployment, const std::string& deployed,
            bool& known)
        {
            relay_model m;
            known = known_deployed(deployed, m);
            if (!known)
            {
                m.name = deployment;
                m.context = r.context;
                m.max_output = r.max_output;
                m.images = r.images;
                m.thinking = r.reasoning ? "always" : "none";
                if (r.reasoning) m.efforts = split_words(openai_efforts);
            }
            m.id = deployment;
            return m;
        }

        // A deployment of a resource of Microsoft Foundry.
        struct foundry_deployment
        {
            std::string id;                     // its name, the model of its requests
            std::string deployed;               // the model it deploys
        };

        /*
            The latest list of the deployments of a resource, by the SHA-256 of its origin and of its
            key, and its time; a list that failed holds none until it is asked again.
        */
        struct foundry_list
        {
            std::string account;
            int64_t time = 0;
            bool failed = false;
            std::vector<foundry_deployment> deployments;
        };
        std::mutex foundry_m;
        foundry_list foundry_deployments;

        std::string foundry_account(const relay_settings& r)
        {
            return sha256_hex(foundry_root(r, false) + "\n" + r.secret);
        }

        /*
            The deployments of models of chat of the answer of GET /openai/deployments, whose
            entries give the name of a deployment (id), its model (model) and its state (status):
            those not ready, or failed, stay aside with those of the other models.
        */
        std::vector<foundry_deployment> foundry_entries(const json& answer)
        {
            std::vector<foundry_deployment> out;
            for (const json& d : answer["data"].elements())
            {
                if (out.size() >= 200) break;
                const std::string id = d["id"].as_string();
                const std::string status = d["status"].as_string();
                if (id.empty() || id.size() > 128 || (!status.empty() && status != "succeeded")) continue;
                foundry_deployment one;
                one.id = id;
                one.deployed = d["model"].is_string() && !d["model"].as_string().empty() ? d["model"].as_string() : id;
                if (one.deployed.size() > 128 || !chat_model(one.deployed)) continue;
                out.push_back(one);
            }
            return out;
        }

        /*
            Asks the resource of r for its deployments through GET /openai/deployments?api-version=
            2022-12-01, the only list of the deployments that its key reaches, which the list of the
            service then keeps (foundry_deployments).  Returns false with failure otherwise.
        */
        bool foundry_fetch(const relay_settings& r, bool offline, int timeout_seconds, cancellable* control,
            std::vector<foundry_deployment>& deployments, json& failure)
        {
            const model_listing l = list_models(r, offline, foundry_root(r, false) + "/openai", timeout_seconds,
                control, "/deployments?api-version=2022-12-01");
            const bool listed = l.status == 200 && l.listed;
            if (listed) deployments = foundry_entries(l.answer);
            else if (l.status != 200) failure = listing_failure(l, r);
            else
            {
                failure = json::object();
                failure["ok"] = false;
                failure["error"] = "the address answered without the list of the deployments of a resource";
                failure["code"] = "foundry_not_resource";
            }
            // A cancellation settles nothing about the resource.
            if (!listed && l.transfer == httplib::Error::Canceled) return false;
            const std::string account = foundry_account(r);
            std::lock_guard<std::mutex> lock(foundry_m);
            foundry_deployments.account = account;
            foundry_deployments.time = now_unix();
            foundry_deployments.failed = !listed;
            foundry_deployments.deployments = listed ? deployments : std::vector<foundry_deployment>();
            return listed;
        }

        /*
            The model that the deployment r.model deploys: the one the latest list of its resource
            gives, else the deployment itself, which its name stands for when the deployment is
            named after its model.
        */
        std::string foundry_deployed(const relay_settings& r)
        {
            const std::string account = foundry_account(r);
            std::lock_guard<std::mutex> lock(foundry_m);
            if (!r.secret.empty() && foundry_deployments.account == account)
                for (const foundry_deployment& d : foundry_deployments.deployments)
                    if (d.id == r.model) return d.deployed;
            return r.model;
        }

        /*
            Asks the resource of r for its deployments when its list is missing, older than
            copilot_list_seconds, or failed more than foundry_retry_seconds ago.
        */
        void foundry_resolve(const relay_settings& r, bool offline, cancellable* control)
        {
            const std::string account = foundry_account(r);
            {
                std::lock_guard<std::mutex> lock(foundry_m);
                const int64_t age = now_unix() - foundry_deployments.time;
                const int64_t bound = foundry_deployments.failed ? foundry_retry_seconds : copilot_list_seconds;
                if (foundry_deployments.account == account && age < bound) return;
            }
            std::vector<foundry_deployment> deployments;
            json failure;
            foundry_fetch(r, offline, 15, control, deployments, failure);
        }

        /*
            A request of the chat completions of Microsoft Foundry to a model of OpenAI that reasons,
            which refuses the sampling and max_tokens: the bound of the answer goes to
            max_completion_tokens, which holds its reasoning too.
        */
        void foundry_reasoning(json& body, const relay_model& m)
        {
            if (m.thinking == "none") return;
            for (const char* k : { "temperature", "top_p", "presence_penalty", "frequency_penalty" }) body.erase(k);
            if (!body.contains("max_tokens")) return;
            const json bound = body["max_tokens"];
            body.erase("max_tokens");
            if (!body.contains("max_completion_tokens")) body["max_completion_tokens"] = bound;
        }

        // A value of a form of the device flow, percent-encoded beyond the letters, digits and "-._~".
        std::string form_value(const std::string& v)
        {
            static const char hex[] = "0123456789ABCDEF";
            std::string out;
            for (const char c : v)
            {
                const unsigned char u = static_cast<unsigned char>(c);
                if (std::isalnum(u) || c == '-' || c == '.' || c == '_' || c == '~') out += c;
                else
                {
                    out += '%';
                    out += hex[u >> 4];
                    out += hex[u & 15];
                }
            }
            return out;
        }

        // The answer of a request of the sign-in to GitHub or of its interface: its status and its JSON.
        struct github_reply
        {
            int status = 0;
            httplib::Error transfer = httplib::Error::Success;
            std::string error;
            json answer;
        };

        /*
            Sends a request to GitHub (api false) or to its interface (true), through the proxy of
            the downloads: a form to post, a JSON to post, or nothing for a GET; token, when
            given, as its bearer.  control, when given, holds the connection for a cancellation.
        */
        github_reply github_request(bool api, const std::string& path, const std::string& form, const json* body,
            const std::string& token, cancellable* control)
        {
            github_reply out;
            std::shared_ptr<httplib::Client> client = http_client(github_origin(api), 30, out.error);
            if (!client) return out;
            if (control)
            {
                client->set_socket_options([control](socket_t sock) {
                    if (!http_cancelled() && !control->cancelled()) return;
                    httplib::detail::close_socket(sock);
                    throw answer_cancelled();
                });
                control->hold(client);
            }
            http_registration registered(client);
            httplib::Headers h;
            h.emplace("Accept", api ? "application/vnd.github+json" : "application/json");
            if (api) h.emplace("X-GitHub-Api-Version", "2022-11-28");
            if (!token.empty()) h.emplace("Authorization", "Bearer " + token);
            httplib::Result res;
            try
            {
                if (!control || !control->cancelled())
                {
                    if (body) res = client->Post(path, h, body->dump(), "application/json");
                    else if (!form.empty()) res = client->Post(path, h, form, "application/x-www-form-urlencoded");
                    else res = client->Get(path, h);
                }
            }
            catch (...)
            {
            }
            if (control) control->release();
            if (!res)
            {
                out.transfer = (control && control->cancelled()) || http_cancelled() ? httplib::Error::Canceled
                    : res.error();
                return out;
            }
            out.status = res->status;
            out.answer = json::parse_or_null(res->body.substr(0, size_t(1) << 20));
            return out;
        }

        // The account of a token of GitHub, empty when GitHub does not tell it.
        std::string github_account(const std::string& token, cancellable* control)
        {
            const github_reply r = github_request(true, "/user", std::string(), nullptr, token, control);
            const std::string login = r.status == 200 ? r.answer["login"].as_string() : std::string();
            return login.size() <= 64 ? login : std::string();
        }

        /*
            The base of the interface of GitHub Copilot for the account of a token, which the
            interface of GitHub gives (the object CopilotEndpoints of its GraphQL schema), or the
            base of the accounts that it gives none for.
        */
        std::string copilot_base_of(const std::string& token, cancellable* control)
        {
            json query = json::object();
            query["query"] = "query { viewer { copilotEndpoints { api } } }";
            const github_reply r = github_request(true, "/graphql", std::string(), &query, token, control);
            const std::string api = r.status == 200
                ? r.answer["data"]["viewer"]["copilotEndpoints"]["api"].as_string() : std::string();
            if (!copilot_host(api)) return copilot_base;
            std::string base = api;
            while (!base.empty() && base.back() == '/') base.pop_back();
            return base;
        }

        /*
            The events of a stream of server-sent events: each event, once its blank line arrives,
            goes to the receiver with its name and its data, the lines "data:" joined by "\n".
        */
        class sse_reader
        {
        public:
            // Returns false when an event is larger than max_event bytes.
            bool feed(const char* data, size_t n, const std::function<void(const std::string&, const std::string&)>& f)
            {
                buf_.append(data, n);
                size_t start = 0;
                for (;;)
                {
                    const size_t eol = buf_.find('\n', start);
                    if (eol == std::string::npos) break;
                    std::string line = buf_.substr(start, eol - start);
                    start = eol + 1;
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    if (line.empty())
                    {
                        if (has_data_) f(event_, data_);
                        event_.clear();
                        data_.clear();
                        has_data_ = false;
                        continue;
                    }
                    if (line[0] == ':') continue;
                    const size_t colon = line.find(':');
                    const std::string field = line.substr(0, colon);
                    std::string value = colon == std::string::npos ? std::string() : line.substr(colon + 1);
                    if (!value.empty() && value[0] == ' ') value.erase(0, 1);
                    if (field == "event")
                    {
                        event_ = value;
                    }
                    else if (field == "data")
                    {
                        if (has_data_) data_ += '\n';
                        data_ += value;
                        has_data_ = true;
                    }
                }
                buf_.erase(0, start);
                return buf_.size() + data_.size() <= max_event;
            }

            // The event left without its blank line when the stream ends.
            void finish(const std::function<void(const std::string&, const std::string&)>& f)
            {
                static const char blank[] = "\n\n";
                feed(blank, 2, f);
            }

        private:
            static const size_t max_event = size_t(16) << 20;
            std::string buf_, event_, data_;
            bool has_data_ = false;
        };

        // A part of a message as the relay sends it: a text, or an image as a data URL.
        struct part
        {
            bool image = false;
            std::string text;
        };

        struct message
        {
            std::string role;       // system, user or assistant
            std::vector<part> parts;
        };

        /*
            The messages of a request in the three roles the providers share: the developer
            messages join the system ones, the calls of tools of the earlier answers go, and the
            results of tools become texts of the user, since the relay offers no tool.
        */
        std::vector<message> messages_of(const json& request)
        {
            std::vector<message> out;
            for (const json& m : request["messages"].elements())
            {
                message msg;
                const std::string role = m["role"].as_string();
                msg.role = role == "developer" ? "system" : role == "tool" ? "user" : role;
                if (msg.role != "system" && msg.role != "user" && msg.role != "assistant") continue;
                const json& content = m["content"];
                if (content.is_string())
                {
                    part p;
                    p.text = content.as_string();
                    msg.parts.push_back(p);
                }
                for (const json& c : content.elements())
                {
                    const std::string kind = c["type"].as_string();
                    part p;
                    if (kind == "text")
                    {
                        p.text = c["text"].as_string();
                    }
                    else if (kind == "image_url")
                    {
                        const json& image = c["image_url"];
                        p.image = true;
                        p.text = image.is_string() ? image.as_string() : image["url"].as_string();
                    }
                    else
                    {
                        continue;
                    }
                    msg.parts.push_back(p);
                }
                if (role == "tool" && !msg.parts.empty() && !msg.parts[0].image)
                    msg.parts[0].text = "[The result of a tool]\n" + msg.parts[0].text;
                bool empty = true;
                for (const part& p : msg.parts) empty = empty && !p.image && p.text.empty();
                if (!empty) out.push_back(msg);
            }
            return out;
        }

        /*
            What the external engine reads about the tags of a request that leaves with the tags of
            Pseudalis: it copies them, and writes none of its own, which the answer would give back
            as their text (stream_restorer).  The instruction names no value and holds no text in
            the form of a tag.
        */
        const char* const tags_instruction = "Some values of this discussion were replaced by tags, each written "
            "between double square brackets with a type, a text and a code after '#'. The computer of the user "
            "turns each tag back into its value in your answer: to name one of these values, copy its tag exactly, "
            "without changing a character. Never write a tag for any other text, and never make one up.";

        // Adds the instruction on the tags to the first system message, or as a system message of its own.
        void instruct_tags(std::vector<message>& msgs)
        {
            for (message& msg : msgs)
            {
                if (msg.role != "system") continue;
                for (auto p = msg.parts.rbegin(); p != msg.parts.rend(); ++p)
                    if (!p->image)
                    {
                        p->text += std::string(p->text.empty() ? "" : "\n\n") + tags_instruction;
                        return;
                    }
            }
            message msg;
            msg.role = "system";
            part p;
            p.text = tags_instruction;
            msg.parts.push_back(p);
            msgs.insert(msgs.begin(), msg);
        }

        // The media type and the base64 data of a data URL of an image.
        bool split_data_url(const std::string& url, std::string& media_type, std::string& data)
        {
            const size_t comma = url.find(',');
            if (url.compare(0, 5, "data:") != 0 || comma == std::string::npos) return false;
            const std::string header = url.substr(5, comma - 5);
            const size_t semicolon = header.find(';');
            media_type = header.substr(0, semicolon);
            data = url.substr(comma + 1);
            return !media_type.empty();
        }

        // The body of a request of the interface of OpenAI, for an engine of that interface or Ollama.
        json openai_body(const relay_settings& r, const relay_model& m, const std::vector<message>& msgs,
            const json& request, const std::string& effort, bool reasoning_off)
        {
            json body = json::object();
            body["model"] = m.id;
            json list = json::array();
            for (const message& msg : msgs)
            {
                json one = json::object();
                one["role"] = msg.role;
                if (msg.parts.size() == 1 && !msg.parts[0].image)
                {
                    one["content"] = msg.parts[0].text;
                }
                else
                {
                    json parts = json::array();
                    for (const part& p : msg.parts)
                    {
                        json c = json::object();
                        if (p.image)
                        {
                            c["type"] = "image_url";
                            json url = json::object();
                            url["url"] = p.text;
                            c["image_url"] = url;
                        }
                        else
                        {
                            c["type"] = "text";
                            c["text"] = p.text;
                        }
                        parts.push_back(c);
                    }
                    one["content"] = parts;
                }
                list.push_back(one);
            }
            body["messages"] = list;
            body["stream"] = true;
            json options = json::object();
            options["include_usage"] = true;
            body["stream_options"] = options;
            // The sampling passes as numbers alone, which hold no text of the discussion.
            for (const char* k : { "temperature", "top_p", "seed", "presence_penalty", "frequency_penalty" })
                if (request[k].is_number()) body[k] = request[k];
            /*
                The stop sequences, texts, leave only without pseudonymization: they could name a
                person, and could not match an answer written with the substitutes anyway.
            */
            const json& stop = request["stop"];
            bool texts = stop.is_string() || (stop.is_array() && stop.size() <= 4);
            for (const json& one : stop.elements()) texts = texts && one.is_string();
            if (!r.pseudonymize && texts) body["stop"] = stop;
            // The bound of the answer when the request gives one, within the tokens of the model.
            for (const char* k : { "max_tokens", "max_completion_tokens" })
            {
                const long long n = request[k].as_int(0);
                if (n > 0) body[k] = std::min<long long>(n, m.max_output > 0 ? m.max_output : n);
            }
            /*
                A model whose reasoning turns on and off takes the level none to turn it off: those of
                the cloud of Ollama, and Mistral Medium 3.5 on Microsoft Foundry.
            */
            if (!effort.empty()) body["reasoning_effort"] = effort;
            else if (reasoning_off && (r.provider == "ollama" || r.provider == "foundry"))
                body["reasoning_effort"] = "none";
            return body;
        }

        // The body of a request of the interface of Anthropic, with its search of the web when web is true.
        json claude_body(const relay_model& m, const std::vector<message>& msgs, const json& request,
            const std::string& effort, bool web)
        {
            json body = json::object();
            body["model"] = m.id;
            // The tokens of an answer, its reasoning included: those of the request, else 64000.
            long long max_tokens = std::min<long long>(claude_default_tokens, m.max_output);
            for (const char* k : { "max_tokens", "max_completion_tokens" })
            {
                const long long n = request[k].as_int(0);
                if (n > 0) max_tokens = std::min<long long>(n, m.max_output);
            }
            body["max_tokens"] = max_tokens;
            std::string system;
            json list = json::array();
            for (const message& msg : msgs)
            {
                if (msg.role == "system")
                {
                    for (const part& p : msg.parts)
                        if (!p.image && !p.text.empty()) system += (system.empty() ? "" : "\n\n") + p.text;
                    continue;
                }
                json blocks = json::array();
                for (const part& p : msg.parts)
                {
                    json b = json::object();
                    std::string media_type, data;
                    if (p.image && split_data_url(p.text, media_type, data))
                    {
                        b["type"] = "image";
                        json source = json::object();
                        source["type"] = "base64";
                        source["media_type"] = media_type;
                        source["data"] = data;
                        b["source"] = source;
                    }
                    else if (!p.image && !p.text.empty())
                    {
                        b["type"] = "text";
                        b["text"] = p.text;
                    }
                    else
                    {
                        continue;
                    }
                    blocks.push_back(b);
                }
                if (blocks.size() == 0) continue;
                // The discussion opens with the user, and the messages of one role in a row join.
                if (list.size() == 0 && msg.role != "user") continue;
                if (list.size() > 0 && list.elements().back()["role"].as_string() == msg.role)
                {
                    for (const json& b : blocks.elements()) list.elements().back()["content"].push_back(b);
                    continue;
                }
                json one = json::object();
                one["role"] = msg.role;
                one["content"] = blocks;
                list.push_back(one);
            }
            if (!system.empty()) body["system"] = system;
            body["messages"] = list;
            body["stream"] = true;
            // The reasoning in its summary, which the models of this generation omit unless asked.
            json thinking = json::object();
            thinking["type"] = "adaptive";
            thinking["display"] = "summarized";
            body["thinking"] = thinking;
            if (!effort.empty())
            {
                json output = json::object();
                output["effort"] = effort;
                body["output_config"] = output;
            }
            if (web)
            {
                json tool = json::object();
                tool["type"] = "web_search_20250305";
                tool["name"] = "web_search";
                tool["max_uses"] = claude_web_searches;
                json tools = json::array();
                tools.push_back(tool);
                body["tools"] = tools;
            }
            return body;
        }

        /*
            The body of a request of the Responses interface of OpenAI, with its search of the web
            when web is true, the summary of its reasoning when summary is true, and its stream
            when stream is true.  The system messages keep their role, an earlier answer goes as a
            text of the assistant marked as a final answer, and the images of the user as data
            URLs.  No sampling parameter leaves, the models of this generation refusing
            temperature and top_p, and OpenAI keeps no copy of the answer for later (store).
        */
        json chatgpt_body(const relay_model& m, const std::vector<message>& msgs, const json& request,
            const std::string& effort, bool web, bool summary, bool stream)
        {
            json body = json::object();
            body["model"] = m.id;
            json input = json::array();
            for (const message& msg : msgs)
            {
                json one = json::object();
                one["role"] = msg.role;
                if (msg.role == "user")
                {
                    json parts = json::array();
                    for (const part& p : msg.parts)
                    {
                        json c = json::object();
                        if (p.image)
                        {
                            c["type"] = "input_image";
                            c["image_url"] = p.text;
                        }
                        else if (!p.text.empty())
                        {
                            c["type"] = "input_text";
                            c["text"] = p.text;
                        }
                        else
                        {
                            continue;
                        }
                        parts.push_back(c);
                    }
                    if (parts.size() == 0) continue;
                    one["content"] = parts;
                }
                else
                {
                    std::string text;
                    for (const part& p : msg.parts)
                        if (!p.image && !p.text.empty()) text += (text.empty() ? "" : "\n\n") + p.text;
                    if (text.empty()) continue;
                    one["content"] = text;
                    if (msg.role == "assistant") one["phase"] = "final_answer";
                }
                input.push_back(one);
            }
            body["input"] = input;
            // The bound of the answer, its reasoning included, when the request gives one, within those of the model.
            for (const char* k : { "max_tokens", "max_completion_tokens" })
            {
                const long long n = request[k].as_int(0);
                if (n > 0) body["max_output_tokens"] = std::min<long long>(std::max<long long>(n, 16), m.max_output);
            }
            json reasoning = json::object();
            if (!effort.empty()) reasoning["effort"] = effort;
            if (summary && effort != "none") reasoning["summary"] = "auto";
            body["reasoning"] = reasoning;
            body["store"] = false;
            body["stream"] = stream;
            if (web)
            {
                json tool = json::object();
                tool["type"] = "web_search";
                json tools = json::array();
                tools.push_back(tool);
                body["tools"] = tools;
                body["max_tool_calls"] = chatgpt_web_calls;
            }
            return body;
        }

        /*
            The sources of a text, the links that follow it: the domain of each address of the web
            cited, once each, in markdown, which the web application shows as links.  The addresses
            that are not http:// or https:// are left out.
        */
        std::string source_links(const std::vector<std::string>& urls)
        {
            std::string out;
            std::vector<std::string> seen;
            for (const std::string& url : urls)
            {
                const bool web = url.compare(0, 7, "http://") == 0 || url.compare(0, 8, "https://") == 0;
                if (!web || url.size() > 2048 || std::find(seen.begin(), seen.end(), url) != seen.end()) continue;
                seen.push_back(url);
                std::string host = url.substr(url.find("://") + 3);
                host = host.substr(0, host.find_first_of("/?#"));
                if (host.compare(0, 4, "www.") == 0) host = host.substr(4);
                std::string target;
                for (const char c : url)
                {
                    if (c == '(') target += "%28";
                    else if (c == ')') target += "%29";
                    else if (c == ' ') target += "%20";
                    else if (static_cast<unsigned char>(c) < 0x20) continue;
                    else target += c;
                }
                std::string text;
                for (const char c : host)
                    if (c != '[' && c != ']' && c != '*' && c != '_' && c != '`') text += c;
                out += (out.empty() ? "" : ", ") + std::string("[") + text + "](" + target + ")";
            }
            return out.empty() ? out : " (" + out + ")";
        }

        // The end of an answer of Claude; a turn paused among its searches (pause_turn) ends with what it wrote.
        std::string finish_of_claude(const std::string& stop)
        {
            if (stop == "max_tokens" || stop == "model_context_window_exceeded") return "length";
            if (stop == "refusal") return "content_filter";
            return "stop";
        }

        /*
            The content of a message or of a delta of the interface of OpenAI, given to emit: a
            string is a piece of the answer.  The engines of Mistral that reason write a list of
            typed blocks instead, in their answers sent whole and in their streams, where the list
            that ends the reasoning also holds the first piece of the answer: a block "text" is a
            piece of the answer, a block "thinking" a piece of the reasoning, its field thinking
            being a string or a list of blocks "text" whose texts follow each other.  The pieces
            go in the order of the list, and a block of another type is left out.
        */
        template <typename EMIT>
        void read_content(const json& content, EMIT&& emit)
        {
            if (content.is_string())
            {
                emit(ALBIREO_EVENT_CONTENT, content.as_string());
                return;
            }
            for (const json& block : content.elements())
            {
                const std::string type = block["type"].as_string();
                if (type == "text")
                {
                    emit(ALBIREO_EVENT_CONTENT, block["text"].as_string());
                }
                else if (type == "thinking")
                {
                    const json& thought = block["thinking"];
                    if (thought.is_string()) emit(ALBIREO_EVENT_REASONING, thought.as_string());
                    for (const json& part : thought.elements())
                        if (part["type"].as_string() == "text") emit(ALBIREO_EVENT_REASONING, part["text"].as_string());
                }
            }
        }

        class responses_reader
        {
            /*!
                WHAT THIS OBJECT REPRESENTS
                    An answer of the Responses interface of OpenAI as it is read, from the
                    events of its stream (event()) or from the response sent whole (whole()).
                    The text of the final answer goes to emit as the content.  The summary of
                    the reasoning, the messages marked as a commentary, which the model writes
                    while it works, and the queries of its searches of the web go as the
                    reasoning, each piece a blank line after the one before.  The sources that
                    a text cites without their address in its own words follow it as links.
            !*/
        public:
            typedef std::function<void(int kind, const std::string& text)> emitter;

            explicit responses_reader(emitter emit) : emit_(std::move(emit)) {}

            std::string finish = "stop";
            std::string failure;                // the message of the error that ended the answer
            long long input_tokens = 0, output_tokens = 0, cached_tokens = 0;
            long long web_searches = 0;         // the searches of the web, which OpenAI bills one by one
            bool ended = false;

            void event(const std::string& name, const json& e)
            {
                const std::string type = e["type"].is_string() ? e["type"].as_string() : name;
                const long long at = e["output_index"].as_int(0);
                if (type == "response.output_item.added")
                {
                    if (e["item"]["type"].as_string() == "message" && e["item"]["phase"].as_string() == "commentary")
                        commentary_.push_back(at);
                }
                else if (type == "response.output_text.delta" || type == "response.refusal.delta")
                {
                    if (aside(at)) think("message " + std::to_string(at), e["delta"].as_string());
                    else emit_(ALBIREO_EVENT_CONTENT, e["delta"].as_string());
                }
                else if (type == "response.reasoning_summary_text.delta" || type == "response.reasoning_text.delta")
                {
                    think("summary " + std::to_string(at) + " " + std::to_string(e["summary_index"].as_int(0)),
                        e["delta"].as_string());
                }
                else if (type == "response.content_part.done")
                {
                    if (!aside(at)) emit_(ALBIREO_EVENT_CONTENT, sources_of(e["part"]));
                }
                else if (type == "response.output_item.done")
                {
                    if (e["item"]["type"].as_string() == "web_search_call") search(e["item"]);
                }
                else if (type == "response.completed" || type == "response.incomplete")
                {
                    end(e["response"]);
                }
                else if (type == "response.failed")
                {
                    fail(e["response"]["error"]);
                }
                else if (type == "error")
                {
                    fail(e["error"].is_object() ? e["error"] : e);
                }
            }

            void whole(const json& response)
            {
                long long at = 0;
                for (const json& item : response["output"].elements())
                {
                    const std::string kind = item["type"].as_string();
                    const std::string piece = "item " + std::to_string(at++);
                    if (kind == "reasoning")
                    {
                        long long n = 0;
                        for (const json& part : item["summary"].elements())
                            think(piece + " " + std::to_string(n++), part["text"].as_string());
                    }
                    else if (kind == "web_search_call")
                    {
                        search(item);
                    }
                    else if (kind == "message")
                    {
                        const bool commentary = item["phase"].as_string() == "commentary";
                        for (const json& part : item["content"].elements())
                        {
                            const std::string text = part["type"].as_string() == "refusal"
                                ? part["refusal"].as_string() : part["text"].as_string();
                            if (commentary) think(piece, text);
                            else emit_(ALBIREO_EVENT_CONTENT, text + sources_of(part));
                        }
                    }
                }
                if (response["status"].as_string() == "failed") fail(response["error"]);
                else end(response);
            }

        private:
            bool aside(long long output_index) const
            {
                return std::find(commentary_.begin(), commentary_.end(), output_index) != commentary_.end();
            }

            // A piece of the reasoning, a blank line after the piece before it.
            void think(const std::string& piece, const std::string& text)
            {
                if (text.empty()) return;
                if (!piece_.empty() && piece != piece_) emit_(ALBIREO_EVENT_REASONING, "\n\n");
                piece_ = piece;
                emit_(ALBIREO_EVENT_REASONING, text);
            }

            // The queries of a search of the web, shown with the reasoning as those of Claude are.
            void search(const json& item)
            {
                const json& action = item["action"];
                if (action["type"].as_string() != "search") return;
                ++web_searches;
                std::vector<std::string> queries;
                if (action["query"].is_string()) queries.push_back(action["query"].as_string());
                for (const json& q : action["queries"].elements())
                    if (q.is_string() && queries.size() < 8
                        && std::find(queries.begin(), queries.end(), q.as_string()) == queries.end())
                        queries.push_back(q.as_string());
                for (const std::string& q : queries)
                    if (!q.empty()) emit_(ALBIREO_EVENT_REASONING, "\nweb_search: " + q.substr(0, 300) + "\n");
            }

            /*
                The links of the sources that a part of a text cites (url_citation) and that its
                words do not hold already: the model writes its citations as links in the text
                itself, which then needs none after it.
            */
            static std::string sources_of(const json& part)
            {
                if (!part["text"].is_string()) return std::string();
                const std::string& text = part["text"].as_string();
                std::vector<std::string> urls;
                for (const json& a : part["annotations"].elements())
                {
                    if (a["type"].as_string() != "url_citation" || !a["url"].is_string() || urls.size() >= 16) continue;
                    if (text.find(a["url"].as_string()) == std::string::npos) urls.push_back(a["url"].as_string());
                }
                return source_links(urls);
            }

            // The usage of a response and the reason of one that ends before its last word.
            void end(const json& response)
            {
                const json& usage = response["usage"];
                input_tokens = usage["input_tokens"].as_int(input_tokens);
                output_tokens = usage["output_tokens"].as_int(output_tokens);
                cached_tokens = usage["input_tokens_details"]["cached_tokens"].as_int(cached_tokens);
                const std::string why = response["incomplete_details"]["reason"].as_string();
                if (why == "max_output_tokens") finish = "length";
                else if (why == "content_filter") finish = "content_filter";
                ended = true;
            }

            void fail(const json& error)
            {
                failure = error["message"].is_string() ? error["message"].as_string() : error["code"].as_string();
                if (failure.empty()) failure = "the response failed";
            }

            emitter emit_;
            std::vector<long long> commentary_;     // the places of the messages marked as a commentary
            std::string piece_;                     // the piece of the reasoning written last
        };

        /*
            What the error of a request of the Responses interface refuses to the account of its key,
            by the parameter it names: "reasoning.summary", the summary of the reasoning, which
            OpenAI gives to the organizations it verified, or "stream".  Empty for another error.
        */
        std::string refused_option(const std::string& error_body)
        {
            const json e = json::parse_or_null(error_body.substr(0, 64 * 1024));
            const std::string param = e["error"]["param"].as_string();
            return param == "reasoning.summary" || param == "stream" ? param : std::string();
        }

        json error_event(const std::string& message, const std::string& code)
        {
            json e = json::object();
            e["message"] = message;
            e["code"] = code;
            return e;
        }
    }

    // ----------------------------------------------------------------------------------------

    std::vector<relay_model> known_relay_models(const std::string& provider)
    {
        std::vector<relay_model> list;
        if (provider == "claude")
            for (const known_model& k : claude_models) list.push_back(model_of(k));
        if (provider == "ollama")
            for (const known_model& k : ollama_models) list.push_back(model_of(k));
        if (provider == "chatgpt")
            for (const known_model& k : chatgpt_models) list.push_back(model_of(k));
        return list;
    }

    bool relay_provider_searches(const std::string& provider)
    {
        return provider == "claude" || provider == "chatgpt";
    }

    bool valid_relay_url(const std::string& url)
    {
        url_parts u;
        if (url.empty() || url.size() > 2048 || !parse_url(url, u)) return false;
        for (const char c : url)
            if (static_cast<unsigned char>(c) <= ' ' || c == '"' || c == '<' || c == '>' || c == '\\') return false;
        return plain_authority(u.origin) && u.target.find('?') == std::string::npos
            && u.target.find('#') == std::string::npos;
    }

    bool valid_foundry_url(const std::string& url)
    {
        url_parts u;
        if (url.compare(0, 8, "https://") != 0 || url.size() > 2048 || !parse_url(url, u)) return false;
        for (const char c : url)
            if (static_cast<unsigned char>(c) <= ' ' || c == '"' || c == '<' || c == '>' || c == '\\') return false;
        return plain_authority(u.origin);
    }

    std::string relay_base_url(const relay_settings& r)
    {
        // The chat completions of the resource of Microsoft Foundry, under its interface of OpenAI.
        if (r.provider == "foundry") return foundry_root(r, false) + "/openai/v1";
        {
            std::lock_guard<std::mutex> lock(origins_m);
            auto it = test_origins.find(r.provider);
            // The interface of GitHub Copilot lies at the root of its host.
            if (it != test_origins.end()) return it->second + (r.provider == "copilot" ? "" : "/v1");
        }
        if (r.provider == "claude") return "https://api.anthropic.com/v1";
        if (r.provider == "ollama") return "https://ollama.com/v1";
        if (r.provider == "chatgpt") return "https://api.openai.com/v1";
        if (r.provider == "copilot")
        {
            // The base that the sign-in found for the account, a host of githubcopilot.com alone.
            if (!copilot_host(r.url)) return copilot_base;
            std::string base = r.url;
            while (!base.empty() && base.back() == '/') base.pop_back();
            return base;
        }
        std::string url = r.url;
        while (!url.empty() && url.back() == '/') url.pop_back();
        return url;
    }

    std::string foundry_messages_url(const relay_settings& r)
    {
        return foundry_root(r, true) + "/anthropic/v1";
    }

    void relay_origin_for_tests(const std::string& provider, const std::string& origin)
    {
        std::lock_guard<std::mutex> lock(origins_m);
        if (origin.empty()) test_origins.erase(provider);
        else test_origins[provider] = origin;
    }

    void relay_name_for_tests(const std::string& name, const std::vector<std::string>& addresses)
    {
        std::lock_guard<std::mutex> lock(origins_m);
        if (addresses.empty()) test_names.erase(name);
        else test_names[name] = addresses;
    }

    bool relay_model_of(const relay_settings& r, relay_model& m)
    {
        if (r.model.empty()) return false;
        if (r.provider == "copilot")
        {
            /*
                The model in the latest list of the account; "auto", which the versions before
                1.1.2 wrote in place of a model, stands for the one it names by default.
            */
            {
                std::lock_guard<std::mutex> lock(copilot_m);
                if (!r.secret.empty() && copilot_models.account == sha256_hex(r.secret))
                {
                    const std::vector<copilot_entry>& list = copilot_models.models;
                    for (const copilot_entry& e : list)
                        if (r.model == "auto" ? e.chosen : e.model.id == r.model)
                        {
                            m = e.model;
                            return true;
                        }
                    if (r.model == "auto" && !list.empty())
                    {
                        m = list.front().model;
                        return true;
                    }
                }
            }
            // Before the list, or a model it does not name: the traits that the settings give.
            m = relay_model();
            m.id = r.model;
            m.name = r.model;
            m.context = r.context;
            m.max_output = r.max_output;
            m.images = r.images;
            m.thinking = r.reasoning ? "always" : "none";
            if (r.reasoning) m.efforts = split_words(openai_efforts);
            return true;
        }
        if (r.provider == "openai")
        {
            m = relay_model();
            m.id = r.model;
            m.name = r.model;
            m.context = r.context;
            m.max_output = r.max_output;
            m.images = r.images;
            m.thinking = r.reasoning ? "always" : "none";
            if (r.reasoning) m.efforts = split_words(openai_efforts);
            return true;
        }
        if (r.provider == "foundry")
        {
            bool known = false;
            m = foundry_model(r, r.model, foundry_deployed(r), known);
            return true;
        }
        for (const relay_model& k : known_relay_models(r.provider))
            if (k.id == r.model)
            {
                m = k;
                return true;
            }
        return false;
    }

    bool relay_ready(const relay_settings& r, std::string& why)
    {
        relay_model m;
        const std::string auth = auth_of(r);
        if (!r.enabled) why = "the relay is turned off";
        else if (r.provider == "openai" && !valid_relay_url(r.url)) why = "the relay has no valid address";
        else if (r.provider == "foundry" && !valid_foundry_url(r.url)) why = "the relay has no valid address";
        else if (r.model.empty()) why = "the relay has no model";
        else if (!relay_model_of(r, m)) why = "the model of the relay is not one of its provider here";
        else if (auth == "basic" && r.user.empty()) why = "the relay has no user";
        else if (r.provider == "copilot" && r.secret.empty()) why = "the relay is not signed in to GitHub Copilot";
        else if (copilot_token_refused(r)) why = copilot_refused_reason;
        else if (auth != "none" && r.secret.empty()) why = auth == "basic" ? "the relay has no password"
            : "the relay has no key";
        else
        {
            why.clear();
            return true;
        }
        return false;
    }

    bool relay_offline_ready(const relay_settings& r, std::string& why)
    {
        if (r.provider != "openai")
        {
            why = std::string("offline mode: ") + provider_name(r.provider) + " needs the Internet";
            return false;
        }
        url_parts u;
        if (!parse_url(relay_base_url(r), u)) return true;
        // A name of the network is resolved by the request, which checks each of its addresses.
        const std::string host = origin_host(u.origin);
        if (loopback_name(host) || !address_literal(host) || local_network_address(host)) return true;
        why = offline_remote;
        return false;
    }

    json relay_catalog()
    {
        json providers = json::array();
        for (const char* id : relay_providers)
        {
            relay_settings r;
            r.provider = id;
            json p = json::object();
            p["id"] = id;
            p["name"] = provider_name(id);
            // The address that the user gives: the base of an engine of OpenAI, an endpoint of a resource of Foundry.
            const bool typed = std::string(id) == "openai" || std::string(id) == "foundry";
            p["url"] = typed ? std::string() : relay_base_url(r);
            json auths = json::array();
            if (std::string(id) == "openai")
                for (const char* a : { "key", "basic", "none" }) auths.push_back(a);
            else
                auths.push_back("key");
            p["auths"] = auths;
            json models = json::array();
            for (const relay_model& m : known_relay_models(id)) models.push_back(model_json(m));
            p["models"] = models;
            // GitHub Copilot: whether the build names the application of GitHub of its sign-in.
            if (std::string(id) == "copilot") p["application"] = std::strlen(ALBIREO_GITHUB_CLIENT_ID) > 0;
            providers.push_back(p);
        }
        json j = json::object();
        j["providers"] = providers;
        return j;
    }

    json relay_description(const relay_settings& r)
    {
        json j = json::object();
        std::string why;
        const bool ready = relay_ready(r, why);
        j["enabled"] = r.enabled;
        j["ready"] = ready;
        j["reason"] = why;
        // The reason the tray and the web application give in their language.
        if (!ready && why == copilot_refused_reason) j["reason_code"] = "copilot_token_refused";
        j["provider"] = r.provider;
        j["provider_name"] = provider_name(r.provider);
        relay_model m;
        if (relay_model_of(r, m))
        {
            const json traits = model_json(m);
            for (const auto& kv : traits.items()) j[kv.first == "id" ? "model" : kv.first] = kv.second;
        }
        else
        {
            j["model"] = r.model;
        }
        j["pseudonymize"] = r.pseudonymize;
        j["tags"] = r.tags;
        j["keep_substitutes"] = r.pseudonymize && r.keep_substitutes;
        // What the relay was set for, its address included, which this fingerprint stands for without naming it.
        j["scope"] = sha256_hex(r.secret_scope()).substr(0, 16);
        return j;
    }

    // ----------------------------------------------------------------------------------------

    struct relay_service::job
    {
        uint64_t id = 0;
        json request;
        sink_type sink;
        // The cancellation of the answer and the connection it holds, to Pseudalis or to the external engine.
        cancellable control;
        std::atomic<bool> done{false};
        std::thread thread;
    };

    // A sign-in to GitHub Copilot through the device flow of GitHub, whose state sign_in_m_ guards.
    struct relay_service::sign_in
    {
        std::string client;                     // the application of GitHub
        std::string device_code;                // which the service and GitHub alone know
        std::string user_code, verification_uri;
        int64_t expires = 0;                    // Unix seconds
        int interval = 5;                       // the seconds GitHub asks between two requests of the token
        std::string state = "waiting";          // waiting, done, denied, expired or failed
        std::string user, error, code;
        cancellable control;
        std::atomic<bool> ended{false};
        std::thread thread;
    };

    relay_service::relay_service(settings_source settings, image_describer describe, token_sink store_token,
        model_sink settle_model)
        : settings_(std::move(settings)), describe_(std::move(describe)), store_token_(std::move(store_token)),
          settle_model_(std::move(settle_model))
    {
    }

    relay_service::~relay_service()
    {
        stop();
    }

    void relay_service::reap()
    {
        for (auto it = jobs_.begin(); it != jobs_.end();)
        {
            if ((*it)->done)
            {
                if ((*it)->thread.joinable()) (*it)->thread.join();
                it = jobs_.erase(it);
            }
            else
            {
                ++it;
            }
        }
    }

    bool relay_service::submit(const json& request, sink_type sink, uint64_t& id, std::string& error, int& status,
        std::string& code)
    {
        const host_settings st = settings_();
        auto refuse = [&](int s, const char* c, const std::string& e) {
            status = s;
            code = c;
            error = e;
            return false;
        };
        std::string why;
        if (!relay_ready(st.relay, why)) return refuse(404, "relay_unavailable", why);
        if (st.offline && !relay_offline_ready(st.relay, why)) return refuse(503, "offline", why);
        if (request["tools"].size() > 0)
            return refuse(400, "tools_not_supported", "the relay takes no tools: the agent mode and the web access "
                "stay with the models of the computer");
        // The search of the web that the external model makes itself, which the web access of the settings allows.
        if (request["web_search"].as_bool(false))
        {
            if (!relay_provider_searches(st.relay.provider))
                return refuse(400, "web_search_not_supported", "the search of the web of the relay takes a provider "
                    "whose models search the web themselves, Claude or ChatGPT");
            if (!st.web_access) return refuse(403, "web_access_off", "the administrator turned the web access off");
            // Pseudalis replaces the names before they leave: the searches would look for its substitutes.
            if (st.relay.pseudonymize)
                return refuse(400, "web_search_pseudonymized", "the relay pseudonymizes the texts with Pseudalis: a "
                    "search of the web would look for its substitutes rather than for the names of the question");
        }
        if (request["n"].as_int(1) != 1)
            return refuse(400, "invalid_value", "only one choice per request (n = 1) is supported");
        if (!request["messages"].is_array() || request["messages"].size() == 0)
            return refuse(400, "invalid_value", "messages must be a non-empty array");
        // Messages of roles or contents the relay leaves out would reach the external engine as an empty list.
        if (messages_of(request).empty())
            return refuse(400, "invalid_value", "the messages hold no text or image that the relay sends");
        for (const json& m : request["messages"].elements())
            for (const json& c : m["content"].elements())
                if (c["type"].as_string() == "input_audio")
                    return refuse(400, "audio_input_not_supported", "the relay sends no sound");
        std::lock_guard<std::mutex> lock(jobs_m_);
        if (stopped_) return refuse(503, "server_error", "the service is stopping");
        reap();
        if (jobs_.size() >= max_jobs)
            return refuse(503, "engine_busy", "the relay answers " + std::to_string(max_jobs)
                + " requests at once at most: try again in a moment");
        auto j = std::make_shared<job>();
        j->id = next_id_++;
        j->request = request;
        j->sink = std::move(sink);
        id = j->id;
        // An exception of the answer ends it with its error, never the service.
        auto answer = [this, j]() {
            try
            {
                run(j);
            }
            catch (const std::exception& x)
            {
                if (!j->done) j->sink(ALBIREO_EVENT_ERROR, error_event(std::string("the relay failed: ") + x.what(),
                    "relay_failed").dump());
            }
            catch (...)
            {
                if (!j->done) j->sink(ALBIREO_EVENT_ERROR, error_event("the relay failed", "relay_failed").dump());
            }
            j->request = json();
            j->done = true;
        };
        // A thread the system refuses leaves no job behind.
        try
        {
            j->thread = std::thread(answer);
        }
        catch (const std::exception&)
        {
            return refuse(503, "engine_busy", "the relay cannot start an answer now: try again in a moment");
        }
        jobs_.push_back(j);
        return true;
    }

    void relay_service::cancel(uint64_t id)
    {
        std::shared_ptr<job> j;
        {
            std::lock_guard<std::mutex> lock(jobs_m_);
            for (const auto& one : jobs_)
                if (one->id == id) j = one;
        }
        if (j) j->control.cancel();
    }

    void relay_service::stop()
    {
        std::list<std::shared_ptr<job>> all;
        {
            std::lock_guard<std::mutex> lock(jobs_m_);
            stopped_ = true;
            all = jobs_;
        }
        for (const auto& j : all) j->control.cancel();
        for (const auto& j : all)
            if (j->thread.joinable()) j->thread.join();
        {
            std::lock_guard<std::mutex> lock(jobs_m_);
            jobs_.clear();
        }
        // The sign-ins, which ask GitHub for their token until their cancellation.
        std::vector<std::shared_ptr<sign_in>> signs;
        {
            std::lock_guard<std::mutex> lock(sign_in_m_);
            signs.swap(sign_ins_);
            sign_in_.reset();
        }
        for (const auto& s : signs) s->control.cancel();
        for (const auto& s : signs)
            if (s->thread.joinable()) s->thread.join();
        forget_pseudonyms();
    }

    json relay_service::copilot_sign_in(const std::string& requested)
    {
        json o = json::object();
        o["ok"] = false;
        auto refuse = [&o](const std::string& error, const std::string& code) {
            o["error"] = error;
            o["code"] = code;
            return o;
        };
        const std::string client = requested.empty() ? std::string(ALBIREO_GITHUB_CLIENT_ID) : requested;
        if (client.empty())
            return refuse("no application of GitHub is given for the sign-in to GitHub Copilot",
                "copilot_no_application");
        if (settings_().offline) return refuse("offline mode: GitHub Copilot needs the Internet", "relay_offline");
        copilot_cancel_sign_in();
        auto s = std::make_shared<sign_in>();
        s->client = client;
        // The code of the device and the one the user types, which no scope limits: the requests of Copilot take none.
        const github_reply r = github_request(false, "/login/device/code",
            "client_id=" + form_value(client) + "&scope=", nullptr, std::string(), &s->control);
        if (!r.error.empty()) return refuse(r.error, "relay_unreachable");
        if (r.status == 0) return refuse(transfer_error(r.transfer), transfer_code(r.transfer));
        const std::string refused = r.answer["error"].as_string();
        if (refused == "device_flow_disabled")
            return refuse("the device flow of the application of GitHub is turned off", "copilot_device_flow");
        if (r.status == 404 || refused == "incorrect_client_credentials" || refused == "unauthorized_client")
            return refuse("GitHub does not know the application " + client, "copilot_application");
        if (r.status != 200 || !refused.empty())
            return refuse("GitHub refused the sign-in (" + (refused.empty() ? "HTTP " + std::to_string(r.status)
                : refused) + ")", "copilot_sign_in_refused");
        s->device_code = r.answer["device_code"].as_string();
        s->user_code = r.answer["user_code"].as_string();
        s->verification_uri = r.answer["verification_uri"].as_string();
        const long long lifetime = r.answer["expires_in"].as_int(900);
        s->expires = now_unix() + std::min<long long>(std::max<long long>(lifetime, 60), 3600);
        s->interval = static_cast<int>(std::min<long long>(std::max<long long>(r.answer["interval"].as_int(5), 1),
            60));
        // The address GitHub gives, which the tray opens: one of its own pages alone.
        if (s->device_code.empty() || s->device_code.size() > 256 || s->user_code.empty() || s->user_code.size() > 32
            || s->verification_uri.compare(0, 19, "https://github.com/") != 0 || s->verification_uri.size() > 256)
            return refuse("GitHub answered the sign-in without its code", "copilot_sign_in_refused");
        {
            std::lock_guard<std::mutex> lock(sign_in_m_);
            {
                std::lock_guard<std::mutex> jobs(jobs_m_);
                if (stopped_) return refuse("the service is stopping", "server_error");
            }
            // The threads of the sign-ins that ended, joined before the new one starts.
            for (auto it = sign_ins_.begin(); it != sign_ins_.end();)
            {
                if (!(*it)->ended)
                {
                    ++it;
                    continue;
                }
                if ((*it)->thread.joinable()) (*it)->thread.join();
                it = sign_ins_.erase(it);
            }
            sign_in_ = s;
            sign_ins_.push_back(s);
            s->thread = std::thread([this, s]() {
                try
                {
                    sign_in_run(s);
                }
                catch (const std::exception& x)
                {
                    std::lock_guard<std::mutex> lock(sign_in_m_);
                    s->state = "failed";
                    s->error = std::string("the sign-in failed: ") + x.what();
                    s->code = "copilot_sign_in_failed";
                }
                catch (...)
                {
                    std::lock_guard<std::mutex> lock(sign_in_m_);
                    s->state = "failed";
                    s->error = "the sign-in failed";
                    s->code = "copilot_sign_in_failed";
                }
                s->ended = true;
            });
        }
        o["ok"] = true;
        o["user_code"] = s->user_code;
        o["verification_uri"] = s->verification_uri;
        o["expires_in"] = static_cast<long long>(s->expires - now_unix());
        return o;
    }

    void relay_service::sign_in_run(const std::shared_ptr<sign_in>& s)
    {
        auto finish = [&](const std::string& state, const std::string& error, const std::string& code) {
            std::lock_guard<std::mutex> lock(sign_in_m_);
            if (s->state == "waiting") s->state = state;
            s->error = error;
            s->code = code;
            wipe_secret(s->device_code);
        };
        int interval = s->interval;
        std::string token;
        for (;;)
        {
            // The pace GitHub sets, by tenths of a second, which the cancellation ends.
            for (int t = 0; t < interval * 10 && !s->control.cancelled(); ++t)
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (s->control.cancelled()) return finish("failed", "the sign-in was cancelled", "cancelled");
            if (now_unix() >= s->expires)
                return finish("expired", "the code of the sign-in expired", "copilot_expired");
            const std::string form = "client_id=" + form_value(s->client) + "&device_code=" + form_value(s->device_code)
                + "&grant_type=" + form_value("urn:ietf:params:oauth:grant-type:device_code");
            github_reply r = github_request(false, "/login/oauth/access_token", form, nullptr, std::string(),
                &s->control);
            // GitHub out of reach for a moment: the next request may reach it before the code expires.
            if (r.status == 0 && http_cancelled())
                return finish("failed", "the requests to the Internet were cancelled", "cancelled");
            if (r.status == 0) continue;
            const std::string refused = r.answer["error"].as_string();
            if (r.status == 200 && r.answer["access_token"].is_string() && refused.empty())
            {
                token = r.answer["access_token"].as_string();
                r.answer = json();
                break;
            }
            if (refused == "authorization_pending") continue;
            if (refused == "slow_down")
            {
                interval = static_cast<int>(std::min<long long>(r.answer["interval"].as_int(interval + 5), 60));
                continue;
            }
            if (refused == "expired_token")
                return finish("expired", "the code of the sign-in expired", "copilot_expired");
            if (refused == "access_denied") return finish("denied", "the sign-in was refused", "copilot_denied");
            return finish("failed", "GitHub refused the sign-in (" + (refused.empty() ? "HTTP "
                + std::to_string(r.status) : refused) + ")", "copilot_sign_in_refused");
        }
        // The account of the token and the base of its interface, then the settings, which keep the token.
        const std::string account = github_account(token, &s->control);
        const std::string base = copilot_base_of(token, &s->control);
        const bool kept = store_token_ && store_token_(token, account, base, s->client);
        // The models of the account, whose default one goes to a profile of the token that names no model.
        if (kept)
        {
            relay_settings listing;
            listing.provider = "copilot";
            listing.secret = token;
            listing.url = base;
            std::vector<copilot_entry> models;
            json failure;
            if (copilot_fetch(listing, settings_().offline, 30, &s->control, models, failure))
                settle_copilot_model(listing, copilot_default(models));
            wipe_secret(listing.secret);
        }
        wipe_secret(token);
        if (!kept) return finish("failed", "the settings could not keep the token of the sign-in", "copilot_store");
        {
            std::lock_guard<std::mutex> lock(sign_in_m_);
            s->user = account;
        }
        log_info("relay: signed in to GitHub Copilot");
        finish("done", std::string(), std::string());
    }

    json relay_service::copilot_sign_in_state()
    {
        std::lock_guard<std::mutex> lock(sign_in_m_);
        json o = json::object();
        if (!sign_in_)
        {
            o["state"] = "idle";
            return o;
        }
        const sign_in& s = *sign_in_;
        o["state"] = s.state;
        if (s.state == "waiting")
        {
            o["user_code"] = s.user_code;
            o["verification_uri"] = s.verification_uri;
            o["expires_in"] = static_cast<long long>(std::max<int64_t>(0, s.expires - now_unix()));
        }
        if (!s.user.empty()) o["user"] = s.user;
        if (!s.error.empty()) o["error"] = s.error;
        if (!s.code.empty()) o["code"] = s.code;
        return o;
    }

    void relay_service::copilot_cancel_sign_in()
    {
        std::lock_guard<std::mutex> lock(sign_in_m_);
        if (!sign_in_) return;
        sign_in_->control.cancel();
        sign_in_.reset();
    }

    bool relay_service::copilot_resolve(const relay_settings& r, bool offline, cancellable* control, relay_model& m,
        std::string& endpoint, json& failure)
    {
        std::vector<copilot_entry> models;
        {
            std::lock_guard<std::mutex> lock(copilot_m);
            const bool recent = now_unix() - copilot_models.time < copilot_list_seconds;
            if (copilot_models.account == sha256_hex(r.secret) && recent) models = copilot_models.models;
        }
        if (models.empty() && !copilot_fetch(r, offline, 30, control, models, failure)) return false;
        /*
            "auto", which the versions before 1.1.2 wrote in place of a model, is the default model
            of the account, which the settings then take.
        */
        if (r.model == "auto") settle_copilot_model(r, copilot_default(models));
        const copilot_entry* chosen = nullptr;
        for (const copilot_entry& e : models)
            if (r.model == "auto" ? e.chosen : e.model.id == r.model)
            {
                chosen = &e;
                break;
            }
        if (!chosen && r.model == "auto" && !models.empty()) chosen = &models.front();
        if (chosen)
        {
            m = chosen->model;
            endpoint = chosen->endpoint;
            return true;
        }
        if (r.model == "auto")
        {
            failure = json::object();
            failure["error"] = "the account of GitHub Copilot lists no model of chat";
            failure["code"] = "copilot_no_model";
            return false;
        }
        // A model the list does not name keeps the traits of the settings and goes to the chat completions.
        endpoint = "/chat/completions";
        return true;
    }

    void relay_service::settle_copilot_model(const relay_settings& r, const std::string& model)
    {
        if (settle_model_ && !r.secret.empty() && !model.empty()) settle_model_(r.secret, model);
    }

    json relay_service::pseudonymization_status()
    {
        json j = pseudalis_.status();
        j["memory"] = memory_.stats();
        return j;
    }

    void relay_service::forget_pseudonyms()
    {
        memory_.clear();
        // The descriptions of the images, which may hold the values they show.
        std::lock_guard<std::mutex> lock(descriptions_m_);
        for (auto& d : descriptions_) wipe_secret(d.second);
        descriptions_.clear();
    }

    void relay_service::run(const std::shared_ptr<job>& j)
    {
        const host_settings st = settings_();
        const relay_settings& r = st.relay;
        const json& request = j->request;
        const auto started = std::chrono::steady_clock::now();
        // The log names the provider and the code of a failure, never its message, which may quote the request.
        auto fail = [&](const std::string& message, const std::string& code) {
            if (code != "cancelled") log_warning("relay: an answer of " + r.provider + " failed (" + code + ")");
            j->sink(ALBIREO_EVENT_ERROR, error_event(message, code).dump());
            j->done = true;
        };
        relay_model m;
        std::string why;
        if (!relay_ready(r, why) || !relay_model_of(r, m))
        {
            fail(why.empty() ? std::string("the relay changed its model") : why,
                why == copilot_refused_reason ? "copilot_token_refused" : "relay_unavailable");
            return;
        }
        // GitHub Copilot: the model of the list of the account, and the interface that serves it.
        const bool copilot = r.provider == "copilot";
        std::string endpoint;
        if (copilot)
        {
            json failure;
            if (!copilot_resolve(r, st.offline, &j->control, m, endpoint, failure))
            {
                const bool cancelled = j->control.cancelled();
                fail(cancelled ? std::string("the answer was cancelled") : failure["error"].as_string(),
                    cancelled ? "cancelled" : failure["code"].str("relay_unavailable"));
                return;
            }
        }
        /*
            Microsoft Foundry: the model of the deployment once the list of the resource names it,
            and the interface of the messages for a model of Anthropic.  A list that cannot be had
            leaves the deployment to the model it is named after.
        */
        const bool foundry = r.provider == "foundry";
        bool foundry_messages = false, foundry_openai = false;
        if (foundry)
        {
            foundry_resolve(r, st.offline, &j->control);
            if (j->control.cancelled())
            {
                fail("the answer was cancelled", "cancelled");
                return;
            }
            relay_model_of(r, m);
            const std::string deployed = foundry_deployed(r);
            foundry_messages = anthropic_model(deployed);
            foundry_openai = openai_model(deployed);
        }
        std::vector<message> msgs = messages_of(request);

        /*
            The images go to the external model when it reads them and no pseudonymization holds
            them back; otherwise a model of the computer describes each of them, and its
            description, a text, takes its place.
        */
        const bool send_images = m.images && !r.pseudonymize;
        size_t pictures = 0;
        for (message& msg : msgs)
            for (part& p : msg.parts)
            {
                if (!p.image || send_images) continue;
                if (j->control.cancelled())
                {
                    fail("the answer was cancelled", "cancelled");
                    return;
                }
                const std::string key = sha256_hex(p.text);
                std::string description, error;
                {
                    std::lock_guard<std::mutex> lock(descriptions_m_);
                    for (auto it = descriptions_.begin(); it != descriptions_.end(); ++it)
                        if (it->first == key)
                        {
                            description = it->second;
                            descriptions_.splice(descriptions_.begin(), descriptions_, it);
                            break;
                        }
                }
                if (description.empty())
                {
                    if (!describe_ || !describe_(p.text, j->control.flag(), description, error))
                    {
                        const bool cancelled = j->control.cancelled();
                        fail(cancelled ? std::string("the answer was cancelled")
                            : "the images of the discussion cannot be described on this computer: " + error,
                            cancelled ? "cancelled" : "image_input_not_supported");
                        return;
                    }
                    std::lock_guard<std::mutex> lock(descriptions_m_);
                    descriptions_.emplace_front(key, description);
                    if (descriptions_.size() > max_descriptions)
                    {
                        wipe_secret(descriptions_.back().second);
                        descriptions_.pop_back();
                    }
                }
                p.image = false;
                p.text = "[Picture " + std::to_string(++pictures) + ", described on the computer of the user: "
                    + description + "]";
            }

        /*
            The texts leave pseudonymized, the values of their substitutes kept here for the answer,
            with the texts in the form of a tag that leave, the only ones the answer may give back
            as tags.
        */
        std::map<std::string, std::string> values;
        std::set<std::string> tags_left;
        if (r.pseudonymize)
        {
            for (message& msg : msgs)
                for (part& p : msg.parts)
                {
                    if (p.image || p.text.empty()) continue;
                    std::string out, error;
                    if (j->control.cancelled() || !memory_.protect(p.text, r.tags, pseudalis_, &j->control, out,
                            values, error))
                    {
                        const bool cancelled = j->control.cancelled();
                        fail(cancelled ? std::string("the answer was cancelled") : error,
                            cancelled ? "cancelled" : "pseudonymization_failed");
                        return;
                    }
                    p.text = std::move(out);
                    add_tag_forms(p.text, tags_left);
                }
            if (r.tags && !tags_left.empty()) instruct_tags(msgs);
        }
        /*
            The check of what left keeps the substitutes in the answer: no value comes back.  With
            the pseudonymization, a text in the form of a tag that did not leave gives its text.
        */
        const bool keep = r.pseudonymize && r.keep_substitutes;
        const std::set<std::string>* tagged = r.pseudonymize ? &tags_left : nullptr;
        stream_restorer content_restorer(values, keep, tagged), reasoning_restorer(values, keep, tagged);
        for (auto& v : values) wipe_secret(v.second);
        values.clear();

        // The reasoning: the level of effort of the request, or the reasoning turned on or off.
        std::string effort = request["reasoning_effort"].as_string();
        const json& on = request["reasoning"].is_bool() ? request["reasoning"] : request["think"];
        bool reasoning_off = false;
        if (!has_effort(m, effort)) effort.clear();
        if (effort.empty() && m.thinking == "toggle" && on.is_bool())
        {
            if (on.as_bool()) effort = "high";
            else reasoning_off = true;
        }
        /*
            A model that reasons before every answer turns its reasoning down to the lowest level it
            takes, none when it takes it, for a request that turns the reasoning off without a level:
            the request keeps one meaning whatever the model.
        */
        if (effort.empty() && m.thinking == "always" && on.is_bool() && !on.as_bool()) effort = lowest_effort(m);
        // The interface of the request: the one of the provider, or the one GitHub Copilot serves the model through.
        const bool claude = r.provider == "claude" || endpoint == "/v1/messages" || foundry_messages;
        const bool chatgpt = r.provider == "chatgpt" || endpoint == "/responses";
        // The settings of the answer itself: the web access and the pseudonymization may have changed since submit().
        const bool web = relay_provider_searches(r.provider) && request["web_search"].as_bool(false) && st.web_access
            && !r.pseudonymize;
        // What OpenAI refused to the account of this key, which its requests leave out.
        const std::string account = chatgpt ? sha256_hex(r.secret) : std::string();
        refused_options left_out;
        if (chatgpt)
        {
            std::lock_guard<std::mutex> lock(refused_m_);
            const auto known = refused_.find(account);
            if (known != refused_.end()) left_out = known->second;
        }
        json body = claude ? claude_body(m, msgs, request, effort, web)
            : chatgpt ? chatgpt_body(m, msgs, request, effort, web, !left_out.summary, !left_out.stream)
            : openai_body(r, m, msgs, request, effort, reasoning_off);
        if (foundry_openai && !claude) foundry_reasoning(body, m);
        msgs.clear();

        /*
            The base of an engine of the interface of OpenAI, as typed or with /v1, which its models
            tell once; the interface of the messages of a resource of Microsoft Foundry.
        */
        const std::string base = foundry_messages ? foundry_messages_url(r) : base_of(r, &j->control);
        url_parts u;
        if (!parse_url(base + (copilot ? endpoint : claude ? "/messages" : chatgpt ? "/responses"
                : "/chat/completions"), u))
        {
            fail("the relay has no valid address", "relay_unavailable");
            return;
        }
        std::string error, refusal;
        const bool offline = st.offline;
        // The time a provider may stay silent: the ten minutes of the libraries of OpenAI for its models, whose
        // reasoning may come without its summary, five minutes for the others.
        std::shared_ptr<httplib::Client> client = relay_client(r, offline, u.origin, chatgpt ? 600 : 300, error,
            refusal);
        if (!client)
        {
            // A refusal of the offline mode answers with the code offline, an engine out of reach with its own.
            const bool refused = refusal.compare(0, 13, "relay_offline") == 0;
            fail(error.empty() ? std::string("the external engine cannot be reached") : error,
                refused ? "offline" : "relay_unreachable");
            return;
        }
        /*
            The connection opens for an answer that goes on alone, whatever the moment of its
            cancellation; the cancellation of the downloads, which the offline mode holds, ends
            the answers online only.
        */
        const cancellable* control = &j->control;
        client->set_socket_options([control, offline](socket_t sock) {
            if (!(!offline && http_cancelled()) && !control->cancelled()) return;
            httplib::detail::close_socket(sock);
            throw answer_cancelled();
        });
        http_registration registered(client);
        // An answer cancelled while it was prepared sends nothing; one cancelled since stops its client.
        j->control.hold(client);
        if (j->control.cancelled())
        {
            j->control.release();
            fail("the answer was cancelled", "cancelled");
            return;
        }

        // The answer as it streams, and its end.
        std::string finish = "stop", provider_failure;
        long long prompt_tokens = 0, completion_tokens = 0, cached_tokens = 0;
        bool first = true, ended = false;
        // The events of the stream read, and an answer sent whole, which some engines give despite "stream".
        size_t events = 0;
        bool streamed = true;
        std::string whole;
        auto first_token = started;
        auto emit = [&](int kind, const std::string& text) {
            if (text.empty()) return;
            if (first)
            {
                first = false;
                first_token = std::chrono::steady_clock::now();
            }
            // A NUL character an engine writes goes out as U+FFFD, as from the engines of Albireo (1.1.9).
            const std::string out = json::without_nul(kind == ALBIREO_EVENT_REASONING ? reasoning_restorer.feed(text)
                                                                                       : content_restorer.feed(text));
            if (!out.empty()) j->sink(kind, out);
        };
        /*
            The blocks of an answer of Claude that its search of the web adds: the queries of its
            searches (server_tool_use), shown with the reasoning, and the sources a text cites,
            whose links follow the text, by the index of their block.
        */
        struct claude_block
        {
            std::string type;
            std::string input;
            std::vector<std::string> sources;
        };
        std::map<long long, claude_block> blocks;
        long long web_searches = 0;
        auto add_source = [](claude_block& b, const json& citation) {
            if (citation["url"].is_string() && b.sources.size() < 16) b.sources.push_back(citation["url"].as_string());
        };
        auto web_block = [&](const json& b) {
            const std::string kind = b["type"].as_string();
            if (kind == "server_tool_use" && b["name"].as_string() == "web_search" && b["input"]["query"].is_string())
                emit(ALBIREO_EVENT_REASONING, "\nweb_search: " + b["input"]["query"].as_string() + "\n");
            if (kind == "web_search_tool_result" && b["content"]["error_code"].is_string())
                emit(ALBIREO_EVENT_REASONING, "\nweb_search: " + b["content"]["error_code"].as_string() + "\n");
        };
        responses_reader responses(emit);
        auto on_event = [&](const std::string& name, const std::string& data) {
            if (!claude && data == "[DONE]")
            {
                ended = true;
                return;
            }
            const json e = json::parse_or_null(data);
            if (!e.is_object()) return;
            ++events;
            if (chatgpt)
            {
                responses.event(name, e);
                ended = ended || responses.ended;
                if (!responses.failure.empty())
                    provider_failure = "the external engine ended its answer with an error: "
                        + redacted(responses.failure, r).substr(0, 300);
                return;
            }
            if (claude)
            {
                const std::string type = e["type"].is_string() ? e["type"].as_string() : name;
                if (type == "message_start")
                {
                    const json& usage = e["message"]["usage"];
                    cached_tokens = usage["cache_read_input_tokens"].as_int(0);
                    prompt_tokens = usage["input_tokens"].as_int(0) + cached_tokens
                        + usage["cache_creation_input_tokens"].as_int(0);
                }
                else if (type == "content_block_start")
                {
                    const json& b = e["content_block"];
                    claude_block& block = blocks[e["index"].as_int(0)];
                    block.type = b["type"].as_string();
                    if (block.type == "text")
                        for (const json& c : b["citations"].elements()) add_source(block, c);
                    if (block.type == "web_search_tool_result") web_block(b);
                }
                else if (type == "content_block_delta")
                {
                    const json& d = e["delta"];
                    const std::string kind = d["type"].as_string();
                    if (kind == "text_delta") emit(ALBIREO_EVENT_CONTENT, d["text"].as_string());
                    else if (kind == "thinking_delta") emit(ALBIREO_EVENT_REASONING, d["thinking"].as_string());
                    else if (kind == "input_json_delta" || kind == "citations_delta")
                    {
                        claude_block& block = blocks[e["index"].as_int(0)];
                        if (kind == "citations_delta") add_source(block, d["citation"]);
                        else if (block.input.size() < 64 * 1024) block.input += d["partial_json"].as_string();
                    }
                }
                else if (type == "content_block_stop")
                {
                    auto it = blocks.find(e["index"].as_int(0));
                    if (it == blocks.end()) return;
                    if (it->second.type == "server_tool_use")
                    {
                        json b = json::object();
                        b["type"] = "server_tool_use";
                        b["name"] = "web_search";
                        b["input"] = json::parse_or_null(it->second.input);
                        web_block(b);
                    }
                    if (it->second.type == "text") emit(ALBIREO_EVENT_CONTENT, source_links(it->second.sources));
                    blocks.erase(it);
                }
                else if (type == "message_delta")
                {
                    if (e["delta"]["stop_reason"].is_string())
                        finish = finish_of_claude(e["delta"]["stop_reason"].as_string());
                    completion_tokens = e["usage"]["output_tokens"].as_int(completion_tokens);
                    web_searches = e["usage"]["server_tool_use"]["web_search_requests"].as_int(web_searches);
                }
                else if (type == "message_stop")
                {
                    ended = true;
                }
                else if (type == "error")
                {
                    provider_failure = "the external engine ended its answer with an error: "
                        + redacted(e["error"]["message"].as_string(), r).substr(0, 300);
                }
                return;
            }
            if (e["error"].is_object() || e["error"].is_string())
            {
                provider_failure = "the external engine ended its answer with an error: "
                    + redacted(e["error"].is_string() ? e["error"].as_string() : e["error"]["message"].as_string(), r)
                    .substr(0, 300);
                return;
            }
            const json& choice = e["choices"][0];
            const json& d = choice["delta"];
            if (d["reasoning_content"].is_string()) emit(ALBIREO_EVENT_REASONING, d["reasoning_content"].as_string());
            else if (d["reasoning"].is_string()) emit(ALBIREO_EVENT_REASONING, d["reasoning"].as_string());
            read_content(d["content"], emit);
            if (choice["finish_reason"].is_string())
            {
                const std::string f = choice["finish_reason"].as_string();
                finish = f == "length" || f == "content_filter" ? f : "stop";
            }
            const json& usage = e["usage"];
            if (usage.is_object())
            {
                prompt_tokens = usage["prompt_tokens"].as_int(prompt_tokens);
                completion_tokens = usage["completion_tokens"].as_int(completion_tokens);
                cached_tokens = usage["prompt_tokens_details"]["cached_tokens"].as_int(cached_tokens);
            }
        };

        int status = 0;
        std::string error_body;
        sse_reader reader;
        bool too_large = false;
        /*
            A stream of events, by its type, or by its first bytes when its type names no stream
            and no JSON: some engines stream without the type of the events.
        */
        std::string type;
        bool sniffed = false;
        auto on_response = [&](const httplib::Response& res) {
            status = res.status;
            type = res.get_header_value("Content-Type");
            std::transform(type.begin(), type.end(), type.begin(),
                [](char c) { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); });
            streamed = type.find("text/event-stream") != std::string::npos;
            sniffed = streamed || type.find("json") != std::string::npos;
            return !j->control.cancelled();
        };
        auto on_content = [&](const char* data, size_t n, uint64_t, uint64_t) {
            if (j->control.cancelled()) return false;
            if (status != 200)
            {
                if (error_body.size() < 64 * 1024) error_body.append(data, std::min<size_t>(n, 64 * 1024));
                return true;
            }
            if (!sniffed)
            {
                whole.append(data, n);
                const size_t first = whole.find_first_not_of(" \t\r\n");
                if (first == std::string::npos) return true;
                sniffed = true;
                for (const char* field : { "data:", "event:", "id:", "retry:", ":" })
                    streamed = streamed || whole.compare(first, std::strlen(field), field) == 0;
                if (!streamed) return true;
                const std::string start = whole;
                whole.clear();
                if (!reader.feed(start.data(), start.size(), on_event))
                {
                    too_large = true;
                    return false;
                }
                return provider_failure.empty();
            }
            if (!streamed)
            {
                whole.append(data, n);
                too_large = whole.size() > (size_t(16) << 20);
                return !too_large;
            }
            if (!reader.feed(data, n, on_event))
            {
                too_large = true;
                return false;
            }
            return provider_failure.empty();
        };
        httplib::Error transfer = httplib::Error::Success;
        bool sent = false;
        // Sends the body, whose answer the two functions above read as it comes.
        auto send = [&]() {
            httplib::Request req;
            req.method = "POST";
            req.path = u.target;
            req.headers = headers_of(r, claude);
            req.body = body.dump();
            req.set_header("Content-Type", "application/json");
            req.response_handler = on_response;
            req.content_receiver = on_content;
            httplib::Response res;
            status = 0;
            error_body.clear();
            transfer = httplib::Error::Success;
            sent = false;
            try
            {
                sent = client->send(req, res, transfer);
            }
            catch (...)
            {
                // The cancellation of the requests of the service, before the connection.
                transfer = httplib::Error::Canceled;
            }
        };
        send();
        /*
            A request that OpenAI refuses for the summary of its reasoning, which it gives to the
            organizations it verified, or for its stream, goes again without the one refused, as
            the next requests of the key do: the answer then comes without its reasoning, or whole.
        */
        for (int again = 0; chatgpt && again < 2 && status == 400 && !j->control.cancelled(); ++again)
        {
            const std::string refused = refused_option(error_body);
            if (refused == "reasoning.summary" && !left_out.summary)
            {
                left_out.summary = true;
                body["reasoning"].erase("summary");
            }
            else if (refused == "stream" && !left_out.stream)
            {
                left_out.stream = true;
                body["stream"] = false;
            }
            else
            {
                break;
            }
            {
                std::lock_guard<std::mutex> lock(refused_m_);
                if (refused_.size() >= max_refused && refused_.find(account) == refused_.end()) refused_.clear();
                refused_[account] = left_out;
            }
            send();
        }
        body = json();
        j->control.release();
        if (status == 200 && sent && streamed) reader.finish(on_event);
        if (status == 200 && sent && !streamed && !too_large)
        {
            /*
                An answer sent whole: the completion or the response of the interface of OpenAI,
                or the message of Anthropic, read as the last events of a stream would be.
            */
            const json a = json::parse_or_null(whole);
            wipe_secret(whole);
            if (chatgpt && a["output"].is_array())
            {
                ++events;
                responses.whole(a);
                ended = responses.ended;
                if (!responses.failure.empty())
                    provider_failure = "the external engine answered with an error: "
                        + redacted(responses.failure, r).substr(0, 300);
            }
            else if (claude && a["content"].is_array())
            {
                ++events;
                for (const json& b : a["content"].elements())
                {
                    if (b["type"].as_string() == "thinking") emit(ALBIREO_EVENT_REASONING, b["thinking"].as_string());
                    if (b["type"].as_string() == "text")
                    {
                        claude_block block;
                        for (const json& c : b["citations"].elements()) add_source(block, c);
                        emit(ALBIREO_EVENT_CONTENT, b["text"].as_string() + source_links(block.sources));
                    }
                    web_block(b);
                }
                web_searches = a["usage"]["server_tool_use"]["web_search_requests"].as_int(0);
                if (a["stop_reason"].is_string()) finish = finish_of_claude(a["stop_reason"].as_string());
                cached_tokens = a["usage"]["cache_read_input_tokens"].as_int(0);
                prompt_tokens = a["usage"]["input_tokens"].as_int(0) + cached_tokens
                    + a["usage"]["cache_creation_input_tokens"].as_int(0);
                completion_tokens = a["usage"]["output_tokens"].as_int(0);
            }
            else if (!claude && a["choices"].is_array())
            {
                ++events;
                const json& choice = a["choices"][0];
                const json& msg = choice["message"];
                if (msg["reasoning_content"].is_string())
                    emit(ALBIREO_EVENT_REASONING, msg["reasoning_content"].as_string());
                else if (msg["reasoning"].is_string())
                    emit(ALBIREO_EVENT_REASONING, msg["reasoning"].as_string());
                read_content(msg["content"], emit);
                const std::string f = choice["finish_reason"].as_string();
                finish = f == "length" || f == "content_filter" ? f : "stop";
                prompt_tokens = a["usage"]["prompt_tokens"].as_int(0);
                completion_tokens = a["usage"]["completion_tokens"].as_int(0);
                cached_tokens = a["usage"]["prompt_tokens_details"]["cached_tokens"].as_int(0);
            }
            else if (a["error"].is_object() || a["error"].is_string())
            {
                provider_failure = "the external engine answered with an error: " + redacted(a["error"].is_string()
                    ? a["error"].as_string() : a["error"]["message"].as_string(), r).substr(0, 300);
            }
        }
        const bool downloads_cancelled = !offline && http_cancelled();
        if (j->control.cancelled() || downloads_cancelled)
        {
            fail(downloads_cancelled ? std::string("the request to the external engine was cancelled")
                : std::string("the answer was cancelled"), "cancelled");
            return;
        }
        note_copilot_answer(r, status);
        if (status != 0 && status != 200)
        {
            fail(provider_error(status, error_body, r), copilot && status == 401 ? "copilot_token_refused"
                : "relay_refused");
            return;
        }
        if (too_large)
        {
            fail("the external engine sent an answer or an event larger than 16 MB", "relay_failed");
            return;
        }
        if (!provider_failure.empty())
        {
            fail(provider_failure, "relay_failed");
            return;
        }
        if (!sent && !ended)
        {
            fail(transfer_error(transfer), "relay_failed");
            return;
        }
        // An answer of 200 whose body the relay could not read as a stream or as a completion: a web page.
        if (events == 0)
        {
            fail("the external engine gave no answer that the relay can read", "relay_failed");
            return;
        }
        if (chatgpt)
        {
            finish = responses.finish;
            prompt_tokens = responses.input_tokens;
            completion_tokens = responses.output_tokens;
            cached_tokens = responses.cached_tokens;
            web_searches = responses.web_searches;
        }
        // The substitutes that the end of the answer completes, then the end itself.
        const std::string reasoning_rest = json::without_nul(reasoning_restorer.finish());
        if (!reasoning_rest.empty()) j->sink(ALBIREO_EVENT_REASONING, reasoning_rest);
        const std::string content_rest = json::without_nul(content_restorer.finish());
        if (!content_rest.empty()) j->sink(ALBIREO_EVENT_CONTENT, content_rest);
        const auto now = std::chrono::steady_clock::now();
        const double prompt_ms = std::chrono::duration<double, std::milli>(first_token - started).count();
        const double generation_ms = std::chrono::duration<double, std::milli>(now - first_token).count();
        json usage = json::object();
        usage["prompt_tokens"] = prompt_tokens;
        usage["completion_tokens"] = completion_tokens;
        usage["total_tokens"] = prompt_tokens + completion_tokens;
        usage["cached_tokens"] = cached_tokens;
        // The searches of the web of the external model, which its provider bills apart.
        if (web_searches > 0) usage["web_search_requests"] = web_searches;
        json timings = json::object();
        timings["queued_ms"] = 0.0;
        timings["prompt_ms"] = prompt_ms;
        timings["generation_ms"] = generation_ms;
        timings["prompt_per_second"] = prompt_ms > 0 ? 1000.0 * static_cast<double>(prompt_tokens) / prompt_ms : 0.0;
        timings["generation_per_second"] = generation_ms > 0 && completion_tokens > 1
            ? 1000.0 * static_cast<double>(completion_tokens - 1) / generation_ms : 0.0;
        json done = json::object();
        done["finish_reason"] = finish;
        done["usage"] = usage;
        done["timings"] = timings;
        done["relay"] = true;
        /*
            One line per answer, its provider, its model and its tokens, never its texts, with the
            texts in the form of a tag that the request did not carry, given as their text.
        */
        const size_t unwrapped = content_restorer.unwrapped() + reasoning_restorer.unwrapped();
        log_info("relay: " + r.provider + " " + m.id + ", " + std::to_string(prompt_tokens) + " tokens read, "
            + std::to_string(completion_tokens) + " written"
            + (web_searches > 0 ? ", " + std::to_string(web_searches) + (web_searches == 1 ? " search" : " searches")
                + " of the web" : std::string())
            + (unwrapped > 0 ? ", " + std::to_string(unwrapped) + (unwrapped == 1 ? " tag" : " tags")
                + " that the request did not carry given as text" : std::string()));
        j->sink(ALBIREO_EVENT_DONE, done.dump());
        j->done = true;
    }

    std::string relay_service::base_of(const relay_settings& r, cancellable* control)
    {
        if (r.provider != "openai") return relay_base_url(r);
        const std::string typed = openai_bases(r).front();
        {
            std::lock_guard<std::mutex> lock(bases_m_);
            auto it = bases_.find(typed);
            if (it != bases_.end() && (it->second.until == 0 || now_unix() < it->second.until)) return it->second.base;
        }
        std::string base;
        const model_listing l = reach_interface(r, settings_().offline, 15, control, base);
        if (l.status == 200 && l.listed) remember_base(typed, base, 0);
        else if (l.status != 0) remember_base(typed, base, now_unix() + unlisted_seconds);
        return base;
    }

    void relay_service::remember_base(const std::string& typed, const std::string& base, int64_t until)
    {
        std::lock_guard<std::mutex> lock(bases_m_);
        if (bases_.size() >= max_bases && bases_.find(typed) == bases_.end()) bases_.clear();
        known_base& k = bases_[typed];
        k.base = base;
        k.until = until;
    }

    json relay_service::test(const relay_settings& r)
    {
        json o = json::object();
        o["ok"] = false;
        auto refuse = [&o](const std::string& error, const std::string& code) {
            o["error"] = error;
            if (!code.empty()) o["code"] = code;
            return o;
        };
        const std::string auth = auth_of(r);
        if (r.provider == "copilot")
        {
            // The models of chat of the account, which the tray offers, with the account of the token.
            if (r.secret.empty()) return refuse("GitHub Copilot is not signed in", "copilot_signed_out");
            if (settings_().offline) return refuse("offline mode: GitHub Copilot needs the Internet", "relay_offline");
            std::vector<copilot_entry> models;
            json failure;
            if (!copilot_fetch(r, false, 30, nullptr, models, failure)) return failure;
            settle_copilot_model(r, copilot_default(models));
            json ids = json::array(), details = json::array();
            for (const copilot_entry& e : models)
            {
                ids.push_back(e.model.id);
                json d = model_json(e.model);
                d["endpoint"] = e.endpoint;
                d["default"] = e.chosen;
                details.push_back(d);
            }
            o["ok"] = true;
            o["models"] = ids;
            o["details"] = details;
            // The account of a token typed, which no sign-in named.
            const std::string account = r.user.empty() ? github_account(r.secret, nullptr) : r.user;
            if (!account.empty()) o["user"] = account;
            return o;
        }
        if (r.provider == "foundry")
        {
            // The deployments of models of chat of the resource, which the tray offers, with their traits.
            if (!valid_foundry_url(r.url))
                return refuse("the address is not valid: https:// followed by an endpoint of the resource",
                    "foundry_address");
            if (r.secret.empty()) return refuse("the key is missing", "relay_key_missing");
            if (settings_().offline)
                return refuse(std::string("offline mode: ") + provider_name("foundry") + " needs the Internet",
                    "relay_offline");
            std::vector<foundry_deployment> deployments;
            json failure;
            if (!foundry_fetch(r, false, 30, nullptr, deployments, failure)) return failure;
            json ids = json::array(), details = json::array();
            for (const foundry_deployment& d : deployments)
            {
                bool known = false;
                json one = model_json(foundry_model(r, d.id, d.deployed, known));
                one["deployed"] = d.deployed;
                one["known"] = known;
                ids.push_back(d.id);
                details.push_back(one);
            }
            o["ok"] = true;
            o["models"] = ids;
            o["details"] = details;
            return o;
        }
        if (r.provider == "openai" && !valid_relay_url(r.url))
            return refuse("the address is not valid: http:// or https:// followed by the base of the interface",
                "relay_address");
        if (auth == "basic" && r.secret.empty()) return refuse("the password is missing", "relay_password_missing");
        if (auth != "none" && r.secret.empty()) return refuse("the key is missing", "relay_key_missing");
        const bool offline = settings_().offline;
        std::string why;
        if (offline && !relay_offline_ready(r, why))
            return refuse(why, r.provider == "openai" ? "relay_offline_remote" : "relay_offline");
        std::string base;
        const model_listing l = reach_interface(r, offline, 30, nullptr, base);
        if (!l.error.empty()) return refuse(l.error, l.code);
        if (l.status == 0)
        {
            if (l.transfer == httplib::Error::Canceled)
                return refuse("the request to the external engine was cancelled", "");
            return refuse(transfer_error(l.transfer), transfer_code(l.transfer));
        }
        if (l.status != 200)
        {
            refuse(provider_error(l.status, l.body, r), status_code(l.status));
            json args = json::object();
            args["s"] = std::to_string(l.status);
            o["args"] = args;
            // The message of the engine, in its language, which the tray adds to its own.
            const std::string message = provider_message(l.body, r);
            if (!message.empty()) o["detail"] = message;
            return o;
        }
        if (!l.listed)
            return refuse("the address answers, but not as an interface of OpenAI", "relay_not_interface");
        if (r.provider == "openai")
        {
            remember_base(openai_bases(r).front(), base, 0);
            // The base found when it differs from the address typed: with /v1, or without an operation.
            if (base != relay_base_url(r)) o["url"] = base;
        }
        o["ok"] = true;
        o["models"] = l.models;
        return o;
    }

}
