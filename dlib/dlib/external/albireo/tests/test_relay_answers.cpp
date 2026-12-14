// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks what the answers of the relay give back when its texts leave pseudonymized through
    Pseudalis, with a local server that answers as Pseudalis and as an engine of the interface of
    OpenAI.

        test_relay_answers [port]

    The texts in the form of a tag are found with their bounds: a type of capitals, a body
    without bracket nor end of line, a check of letters or digits, which only the types of
    Pseudalis may leave out.  The restorer (host/pseudonyms.h) gives back the values of the tags
    of the request in an answer cut at any place; a text in the form of a tag that the request did
    not carry, which the external engine made up around a word of its own or changed from a tag of
    the request, gives its body, the body of a tag of the request then giving its value; the check
    of what left keeps the tags of the request as they are and gives the others as their body; a
    tag of the request whose value is unknown stays as it is.

    The relay (host/relay.h): a value that the system message alone names, as the memory of the web
    application and the documents of a project do, leaves as its tag and comes back as its value,
    or as its tag for the check of what left; the instruction on the tags leaves at the end of the
    system message with the tags, and never with the substitutes alone, whose answers give the tags
    made up as their text too; without the pseudonymization, the answer comes as the engine wrote
    it.  The log of each answer counts the tags given as their text and names no value.  The
    engines of Mistral that reason write lists of typed blocks, in a stream, where the list that
    ends the reasoning holds the first piece of the answer, as in an answer sent whole: the relay
    gives the whole answer and the whole reasoning, with or without the pseudonymization.
*/

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <dlib/external/httplib/httplib.h>

#include "../common/engine_api.h"
#include "../common/log.h"
#include "../host/pseudonyms.h"
#include "../host/relay.h"
#include "../host/settings.h"

namespace
{
    using albireo::json;

    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok) ++failures;
    }

    // What a restorer gives back for text sent in chunks of size bytes, with the count of the tags it unwrapped.
    std::string restore(const std::map<std::string, std::string>& values, bool keep, const std::set<std::string>* tags,
        const std::string& text, size_t size, size_t& unwrapped)
    {
        albireo::stream_restorer r(values, keep, tags);
        std::string out;
        for (size_t i = 0; i < text.size(); i += size) out += r.feed(text.substr(i, size));
        out += r.finish();
        unwrapped = r.unwrapped();
        return out;
    }

    /*
        Whether text, cut in chunks of every size from one byte to its whole length, gives back
        expected with count tags unwrapped; got receives the first answer that differs.
    */
    bool cut_anywhere(const std::map<std::string, std::string>& values, bool keep, const std::set<std::string>* tags,
        const std::string& text, const std::string& expected, size_t count, std::string& got)
    {
        for (size_t size = 1; size <= text.size(); ++size)
        {
            size_t unwrapped = 0;
            const std::string out = restore(values, keep, tags, text, size, unwrapped);
            if (out != expected || unwrapped != count)
            {
                got = out + " (" + std::to_string(unwrapped) + " unwrapped, chunks of " + std::to_string(size) + ")";
                return false;
            }
        }
        got = expected;
        return true;
    }

    // The values the local Pseudalis knows: each with its type, the body of its tag and the check of its tag.
    struct known_value
    {
        const char* value;
        const char* type;
        const char* body;
        const char* check;
    };
    const known_value known[] = { { "Jean Dupont", "PERSON", "Xoydoeh Nuggwdfsorn", "EKR" },
        { "WDAC", "ORG", "QZRM", "K3P" }, { "Rennes", "LOCATION", "Mbzwqk", "7TQ" } };

    std::string tag_of(const known_value& v)
    {
        return std::string("[[") + v.type + ":" + v.body + "#" + v.check + "]]";
    }

    // The answer of the engine: a tag of the system message, a tag made up, a tag changed and a tag of the request.
    const char* const answer_chunks[] = { "Pour [[OR", "G:QZRM#K3P]], voyez [[ORG:App", "Locker#Z9Z]] et [[ORG:QZRM#K3",
        "Q]] chez [[PERSON:Xoydoeh Nugg", "wdfsorn#EKR]]." };
    const char* const reasoning_chunks[] = { "Le [[ORG:QZ", "RM#K3P]] et [[TECH:Intune#A1B]]." };

    std::string joined(const char* const* chunks, size_t n)
    {
        std::string s;
        for (size_t i = 0; i < n; ++i) s += chunks[i];
        return s;
    }

    // The checks of the texts in the form of a tag and of the restorer alone.
    void test_restorer()
    {
        std::set<std::string> found;
        albireo::add_tag_forms("a [[PERSON:Xoy Nug#EKR]] b [[ORG:QZRM]] c [[TYPE:body#CCC]] d [[WP:NPOV]] e "
            "[[TYPE:x#toolongcheck]] f [[ORG:x\ny]] g [[PERSON:]] h [[A:b#C1]] i [[Category:Rennes]] j [[ORG:a[b#C1]] "
            "k [[ORG:QZRM#K3P]][[ORG:QZRM#K3P]] l [[GEO:48.1, -1.6]] m [[ORG:QZRM#K3P", found);
        const std::set<std::string> expected_forms = { "[[PERSON:Xoy Nug#EKR]]", "[[ORG:QZRM]]", "[[TYPE:body#CCC]]",
            "[[ORG:QZRM#K3P]]", "[[GEO:48.1, -1.6]]" };
        std::string listed;
        for (const std::string& f : found) listed += (listed.empty() ? "" : " ") + f;
        check(found == expected_forms, "the texts in the form of a tag are found with their bounds, the check left out "
            "by the types of Pseudalis alone (" + listed + ")");

        std::map<std::string, std::string> values;
        std::set<std::string> left;
        for (const known_value& v : known)
        {
            if (std::string(v.value) == "Rennes") continue;
            values[tag_of(v)] = v.value;
            left.insert(tag_of(v));
        }
        const std::string written = "Pour [[ORG:QZRM#K3P]], voyez [[ORG:AppLocker#Z9Z]] et [[ORG:QZRM#K3Q]] chez "
            "[[PERSON:Xoydoeh Nuggwdfsorn#EKR]], dont Nuggwdfsorn. [[WP:NPOV]], [[Category:Rennes]] et "
            "[[ GEO:x]] restent, [[SECRET:hunter2]] non.";
        std::string got;
        bool ok = cut_anywhere(values, false, &left, written, "Pour WDAC, voyez AppLocker et WDAC chez Jean Dupont, "
            "dont Dupont. [[WP:NPOV]], [[Category:Rennes]] et [[ GEO:x]] restent, hunter2 non.", 3, got);
        check(ok, "an answer cut anywhere gives the values of the tags of the request, and the body of the tags it did "
            "not carry, made up or changed, the body of a tag of the request giving its value (" + got + ")");
        ok = cut_anywhere(values, true, &left, written, "Pour [[ORG:QZRM#K3P]], voyez AppLocker et QZRM chez "
            "[[PERSON:Xoydoeh Nuggwdfsorn#EKR]], dont Nuggwdfsorn. [[WP:NPOV]], [[Category:Rennes]] et [[ GEO:x]] "
            "restent, hunter2 non.", 3, got);
        check(ok, "the check of what left keeps the tags of the request and gives the others as their body (" + got
            + ")");

        // A tag of the request whose value the restoration could not match stays as it is.
        std::set<std::string> unmatched = { "[[ORG:Unmatched#AAA]]" };
        ok = cut_anywhere(std::map<std::string, std::string>(), false, &unmatched,
            "[[ORG:Unmatched#AAA]] et [[ORG:Unmatched#AAB]]", "[[ORG:Unmatched#AAA]] et Unmatched", 1, got);
        check(ok, "a tag of the request without its value stays as it is (" + got + ")");

        // An unfinished tag at the end of the answer, and a body longer than a tag holds, come as they are.
        const std::string open = "Fin [[ORG:AppLock";
        const std::string long_body = "[[ORG:" + std::string(600, 'a') + "#ABC]] suite";
        ok = cut_anywhere(values, false, &left, open, open, 0, got)
            && cut_anywhere(values, false, &left, long_body, long_body, 0, got);
        check(ok, "an unfinished tag and a body beyond 512 bytes come as they are (" + got.substr(0, 80) + ")");

        // Without the pseudonymization, no value and no tag: the answer comes as the engine wrote it.
        ok = cut_anywhere(std::map<std::string, std::string>(), false, nullptr, written, written, 0, got);
        check(ok, "without the pseudonymization the answer comes as it was written");
    }

    /*
        A local server that answers as Pseudalis and as an engine of the interface of OpenAI, whose
        answer takes one of three forms: "strings", a stream of strings; "blocks", the stream of an
        engine of Mistral that reasons, lists of typed blocks up to the list that ends the reasoning
        and holds the first piece of the answer, then strings; "whole", the answer of such an engine
        sent whole, its content a list of blocks.
    */
    struct relay_mock
    {
        std::mutex m;
        json body;
        std::string shape = "strings";
    };

    // A block of an answer of an engine of Mistral: "text", or "thinking" whose texts are a list of blocks or a string.
    json mistral_block(const char* type, const std::string& text, bool listed = true)
    {
        json b = json::object();
        b["type"] = type;
        if (std::string(type) == "thinking" && listed)
        {
            json part = json::object();
            part["type"] = "text";
            part["text"] = text;
            json parts = json::array();
            parts.push_back(part);
            b["thinking"] = parts;
        }
        else
        {
            b[type] = text;
        }
        return b;
    }

    void serve(httplib::Server& server, relay_mock& mock)
    {
        server.Post("/v1/text/anonymize", [](const httplib::Request& req, httplib::Response& res) {
            const json in = json::parse_or_null(req.body);
            const bool tags = in["tags"].as_bool(false);
            const std::string text = in["text"].as_string();
            std::string out;
            json spans = json::array(), subs = json::array();
            for (size_t i = 0; i < text.size();)
            {
                bool hit = false;
                for (const known_value& v : known)
                {
                    const std::string value = v.value;
                    if (text.compare(i, value.size(), value) != 0) continue;
                    json span = json::object();
                    span["begin"] = static_cast<long long>(out.size());
                    out += tags ? tag_of(v) : std::string(v.body);
                    span["end"] = static_cast<long long>(out.size());
                    span["type"] = v.type;
                    spans.push_back(span);
                    json sub = json::object();
                    sub["substitute"] = v.body;
                    sub["tag"] = tag_of(v);
                    subs.push_back(sub);
                    i += value.size();
                    hit = true;
                    break;
                }
                if (!hit) out += text[i++];
            }
            json o = json::object();
            o["text"] = out;
            o["tags"] = spans;
            if (!tags) o["substitutions"] = subs;
            res.set_content(o.dump(), "application/json");
        });
        server.Post("/v1/text/restore", [](const httplib::Request& req, httplib::Response& res) {
            const std::string text = json::parse_or_null(req.body)["text"].as_string();
            std::string out;
            json spans = json::array();
            for (size_t i = 0; i < text.size();)
            {
                bool hit = false;
                for (const known_value& v : known)
                    for (const std::string& token : { tag_of(v), std::string(v.body) })
                        if (!hit && text.compare(i, token.size(), token) == 0)
                        {
                            json span = json::object();
                            span["begin"] = static_cast<long long>(out.size());
                            out += v.value;
                            span["end"] = static_cast<long long>(out.size());
                            spans.push_back(span);
                            i += token.size();
                            hit = true;
                        }
                if (!hit) out += text[i++];
            }
            json o = json::object();
            o["text"] = out;
            o["restored"] = spans;
            res.set_content(o.dump(), "application/json");
        });
        server.Get("/v1/models", [](const httplib::Request&, httplib::Response& res) {
            res.set_content("{\"object\": \"list\", \"data\": [{\"id\": \"local-test\"}]}", "application/json");
        });
        server.Post("/v1/chat/completions", [&mock](const httplib::Request& req, httplib::Response& res) {
            std::string shape;
            {
                std::lock_guard<std::mutex> lock(mock.m);
                mock.body = json::parse_or_null(req.body);
                shape = mock.shape;
            }
            auto event = [](const char* field, const json& value) {
                json d = json::object(), c = json::object(), e = json::object();
                d[field] = value;
                c["delta"] = d;
                e["choices"] = json::array();
                e["choices"].push_back(c);
                return "data: " + e.dump() + "\n\n";
            };
            const size_t reasonings = sizeof(reasoning_chunks) / sizeof(reasoning_chunks[0]);
            const size_t answers = sizeof(answer_chunks) / sizeof(answer_chunks[0]);
            if (shape == "whole")
            {
                // The reasoning in a list of two blocks, a block of another type, then the answer in two blocks.
                json thought = mistral_block("thinking", reasoning_chunks[0]);
                thought["thinking"].push_back(mistral_block("text", reasoning_chunks[1]));
                json other = json::object();
                other["type"] = "reference";
                other["reference_ids"] = json::array();
                json content = json::array();
                content.push_back(thought);
                content.push_back(other);
                content.push_back(mistral_block("text", answer_chunks[0]));
                content.push_back(mistral_block("text", joined(answer_chunks + 1, answers - 1)));
                json msg = json::object(), c = json::object(), a = json::object(), usage = json::object();
                msg["role"] = "assistant";
                msg["content"] = content;
                c["message"] = msg;
                c["finish_reason"] = "stop";
                a["choices"] = json::array();
                a["choices"].push_back(c);
                usage["prompt_tokens"] = 40;
                usage["completion_tokens"] = 20;
                a["usage"] = usage;
                res.set_content(a.dump(), "application/json");
                return;
            }
            std::string sse;
            if (shape == "blocks")
            {
                /*
                    The reasoning in lists of one block, its texts a list then a string, the list that ends
                    it holding a block of another type and the first piece of the answer, then strings.
                */
                for (size_t i = 0; i + 1 < reasonings; ++i)
                {
                    json list = json::array();
                    list.push_back(mistral_block("thinking", reasoning_chunks[i]));
                    sse += event("content", list);
                }
                json last_thought = json::array(), other = json::object();
                other["type"] = "reference";
                last_thought.push_back(mistral_block("thinking", reasoning_chunks[reasonings - 1], false));
                last_thought.push_back(other);
                last_thought.push_back(mistral_block("text", answer_chunks[0]));
                sse += event("content", last_thought);
                for (size_t i = 1; i < answers; ++i) sse += event("content", answer_chunks[i]);
            }
            else
            {
                for (const char* r : reasoning_chunks) sse += event("reasoning", r);
                for (const char* t : answer_chunks) sse += event("content", t);
            }
            json c = json::object(), e = json::object(), usage = json::object(), last = json::object();
            c["delta"] = json::object();
            c["finish_reason"] = "stop";
            e["choices"] = json::array();
            e["choices"].push_back(c);
            sse += "data: " + e.dump() + "\n\n";
            usage["prompt_tokens"] = 40;
            usage["completion_tokens"] = 20;
            last["choices"] = json::array();
            last["usage"] = usage;
            sse += "data: " + last.dump() + "\n\ndata: [DONE]\n\n";
            res.set_content(sse, "text/event-stream");
        });
    }

    // An answer of the relay as its events give it.
    struct answer
    {
        std::mutex m;
        std::condition_variable cv;
        std::string content, reasoning, error;
        bool finished = false;
    };

    // The last line of the log that names the answers of the relay.
    std::string last_relay_line()
    {
        const std::deque<std::string> lines = albireo::log_file::instance().recent();
        for (auto it = lines.rbegin(); it != lines.rend(); ++it)
            if (it->find("relay: openai local-test") != std::string::npos) return *it;
        return std::string();
    }

    void test_relay(int port)
    {
        relay_mock mock;
        httplib::Server server;
        serve(server, mock);
        const bool listening = server.bind_to_port("127.0.0.1", port);
        std::thread listener([&]() { if (listening) server.listen_after_bind(); });
        const std::string origin = "http://127.0.0.1:" + std::to_string(port);
        check(listening, "the local server listens on the port " + std::to_string(port));
        albireo::pseudalis_client::endpoint_for_tests(origin);

        std::mutex settings_m;
        albireo::host_settings hs;
        albireo::relay_service relay(
            [&]() {
                std::lock_guard<std::mutex> lock(settings_m);
                return hs;
            },
            [](const std::string&, const std::atomic<bool>&, std::string&, std::string& error) {
                error = "no image in these tests";
                return false;
            });
        auto set_relay = [&](bool pseudonymize, bool tags, bool keep) {
            std::lock_guard<std::mutex> lock(settings_m);
            hs.relay = albireo::relay_settings();
            hs.relay.enabled = true;
            hs.relay.provider = "openai";
            hs.relay.url = origin + "/v1/";
            hs.relay.model = "local-test";
            hs.relay.secret = "sk-test-secret";
            hs.relay.pseudonymize = pseudonymize;
            hs.relay.tags = tags;
            hs.relay.keep_substitutes = keep;
        };
        // The system message names what the memory of the web application keeps; the question names no value.
        json request = json::object();
        request["model"] = albireo::relay_model_id;
        request["stream"] = true;
        request["messages"] = json::parse_or_null("[{\"role\": \"system\", \"content\": \"Tu assistes Jean Dupont. "
            "Ce que tu retiens des discussions précédentes : il déploie WDAC à Rennes.\"}, "
            "{\"role\": \"user\", \"content\": \"Que me conseilles-tu pour durcir son poste ?\"}]");
        auto ask = [&](std::shared_ptr<answer>& a) {
            a = std::make_shared<answer>();
            const std::shared_ptr<answer> target = a;
            uint64_t id = 0;
            int status = 0;
            std::string error, code;
            if (!relay.submit(request, [target](int kind, const std::string& data) {
                    std::lock_guard<std::mutex> lock(target->m);
                    if (kind == ALBIREO_EVENT_CONTENT) target->content += data;
                    if (kind == ALBIREO_EVENT_REASONING) target->reasoning += data;
                    if (kind == ALBIREO_EVENT_ERROR) target->error = data;
                    if (kind == ALBIREO_EVENT_DONE || kind == ALBIREO_EVENT_ERROR)
                    {
                        target->finished = true;
                        target->cv.notify_all();
                    }
                }, id, error, status, code))
            {
                a->error = error;
                return false;
            }
            std::unique_lock<std::mutex> lock(a->m);
            return a->cv.wait_for(lock, std::chrono::seconds(30), [&]() { return a->finished; });
        };
        auto sent = [&]() {
            std::lock_guard<std::mutex> lock(mock.m);
            return mock.body;
        };
        const std::string engine_answer = joined(answer_chunks, sizeof(answer_chunks) / sizeof(answer_chunks[0]));
        const std::string engine_reasoning = joined(reasoning_chunks,
            sizeof(reasoning_chunks) / sizeof(reasoning_chunks[0]));

        // The tags: the value of the system message comes back, the tags made up or changed give their text.
        set_relay(true, true, false);
        std::shared_ptr<answer> a;
        bool answered = ask(a);
        const json tagged = sent();
        const json& messages = tagged["messages"];
        const std::string system = messages[0]["content"].as_string();
        const std::string text = tagged.dump();
        const std::string line = last_relay_line();
        check(answered && a->error.empty() && a->content == "Pour WDAC, voyez AppLocker et WDAC chez Jean Dupont."
            && a->reasoning == "Le WDAC et Intune.", "the tag of a value of the system message comes back as its "
            "value, the tags made up or changed as their text (" + a->content + " | " + a->reasoning + " | "
            + a->error + ")");
        check(text.find("WDAC") == std::string::npos && text.find("Rennes") == std::string::npos
            && text.find("Jean Dupont") == std::string::npos && system.find("[[ORG:QZRM#K3P]]") != std::string::npos
            && messages[0]["role"].as_string() == "system" && system.find("\n\nSome values of this "
            "discussion were replaced by tags") != std::string::npos && system.find("never make one up.")
            == system.size() - 18 && messages[1]["content"].as_string().find("Some values") == std::string::npos,
            "the system message leaves pseudonymized, the instruction on the tags at its end");
        check(line.find("3 tags that the request did not carry given as text") != std::string::npos
            && line.find("WDAC") == std::string::npos && line.find("QZRM") == std::string::npos
            && line.find("AppLocker") == std::string::npos && line.find("Intune") == std::string::npos,
            "the log counts the tags given as their text and names no value (" + line + ")");

        // The check of what left: the tags of the request stay, the others give their body.
        set_relay(true, true, true);
        answered = ask(a);
        check(answered && a->error.empty()
            && a->content == "Pour [[ORG:QZRM#K3P]], voyez AppLocker et QZRM chez [[PERSON:Xoydoeh Nuggwdfsorn#EKR]]."
            && a->reasoning == "Le [[ORG:QZRM#K3P]] et Intune.", "the check of what left keeps the tags of the "
            "request and gives the others as their body (" + a->content + " | " + a->reasoning + ")");

        // The substitutes alone: no instruction, and the tags that never left give their text.
        set_relay(true, false, false);
        answered = ask(a);
        const std::string substituted = sent().dump();
        check(answered && a->error.empty() && a->content == "Pour WDAC, voyez AppLocker et WDAC chez Jean Dupont."
            && a->reasoning == "Le WDAC et Intune." && substituted.find("[[") == std::string::npos
            && substituted.find("Some values") == std::string::npos && substituted.find("WDAC") == std::string::npos
            && last_relay_line().find("6 tags that the request did not carry") != std::string::npos,
            "with the substitutes alone no instruction leaves, and each text in the form of a tag gives its text ("
            + a->content + ")");

        // Without the pseudonymization the answer comes as the engine wrote it.
        set_relay(false, false, false);
        answered = ask(a);
        check(answered && a->error.empty() && a->content == engine_answer && a->reasoning == engine_reasoning
            && sent().dump().find("Some values") == std::string::npos
            && last_relay_line().find("given as text") == std::string::npos,
            "without the pseudonymization the answer comes as the engine wrote it (" + a->content + ")");

        /*
            The engines of Mistral that reason: the stream of their lists of typed blocks, then of
            strings, and their answer sent whole, a list of blocks, give the whole answer and the
            whole reasoning, the values back through Pseudalis as with the strings.
        */
        auto set_shape = [&](const char* shape) {
            std::lock_guard<std::mutex> lock(mock.m);
            mock.shape = shape;
        };
        for (const char* shape : { "blocks", "whole" })
        {
            const std::string form = std::string(shape) == "blocks" ? "a stream of typed blocks"
                : "an answer sent whole as a list of typed blocks";
            set_shape(shape);
            set_relay(true, true, false);
            answered = ask(a);
            check(answered && a->error.empty()
                && a->content == "Pour WDAC, voyez AppLocker et WDAC chez Jean Dupont."
                && a->reasoning == "Le WDAC et Intune.", form + " gives the whole answer and its reasoning, the "
                "values back (" + a->content + " | " + a->reasoning + " | " + a->error + ")");
            set_relay(false, false, false);
            answered = ask(a);
            check(answered && a->error.empty() && a->content == engine_answer && a->reasoning == engine_reasoning,
                form + " without the pseudonymization gives the answer and the reasoning as the engine wrote them ("
                + a->content + " | " + a->reasoning + ")");
        }
        set_shape("strings");

        // Messages whose contents the relay leaves out are refused before any request leaves.
        {
            const json kept = request;
            request["messages"] = json::parse_or_null("[{\"role\": \"user\", \"content\": 42}, "
                "{\"role\": \"critic\", \"content\": \"Bonjour\"}]");
            const std::string before = sent().dump();
            answered = ask(a);
            check(!answered && a->error.find("no text or image") != std::string::npos && sent().dump() == before,
                "messages without a text or an image the relay sends are refused (" + a->error + ")");
            request = kept;
        }

        relay.stop();
        albireo::pseudalis_client::endpoint_for_tests("");
        server.stop();
        listener.join();
    }
}

int main(int argc, char** argv)
{
    const int port = argc >= 2 ? std::atoi(argv[1]) : 18497;
    std::printf("albireo relay answers\n");
    test_restorer();
    test_relay(port);
    std::printf(failures ? "%d checks FAILED\n" : "all checks passed\n", failures);
    return failures ? 1 : 0;
}
