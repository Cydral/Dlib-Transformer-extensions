// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Drives an engine library through its C interface, as the host does.

        engine_chat engine_library model.gguf [options] "question" ["question"...]
        engine_chat engine_library --describe

    The second form prints the description of the library and returns 0, and 3 when the
    engine cannot run on this computer.  The first one refuses such an engine the same way,
    before it runs any of its kernels.  The engine of a device, whose runtime the description
    starts, stays loaded: the program then ends without unloading it, as the service does.

    Options:
        --reasoning on|off   reasoning of the models that can reason
        --budget N           tokens of the reasoning after which the engine ends it (reasoning_budget):
                             0 ends it at once, -1 lifts the limit
        --max N              tokens generated at most per answer
        --temperature T      0 for the most likely tokens; auto leaves the temperature, top-p,
                             top-k and penalties to the values the authors of the model advise
        --presence P         presence penalty over the whole answer
        --parallel           submits every question at once instead of one after the other
        --turns              chains the questions as the turns of one conversation
        --pause SECONDS      waits between the turns, as a user reads the answer (the engine
                             reads the history of the answer meanwhile)
        --no-warm            does not read the histories ahead ("warm_history": false)
        --draft N            tokens of the drafts the steps verify at most per answer (draft_tokens),
                             0 for none
        --floats             computes the products of the prompts on floats ("integer_prompt": false)
        --tools              offers a weather tool to the model
        --tool-result TEXT   with --tools, gives TEXT as the result of the calls of the weather tool
                             and asks the model again with the calls and their results, as the agent
                             mode of the web application does: the second answer shows whether the
                             model reads the results of its tools
        --system TEXT        system message of the conversations
        --render FILE        prints the prompt the model receives for the conversation of FILE,
                             a JSON object {"messages", "tools", "reasoning"}, and exits
        --device NAME        device of the OpenVINO engine (NPU, GPU, NPU,GPU, CPU for its graph
                             with --graph auto or on) or number of the card of the CUDA engine; it
                             takes over the variable DLIB_NPU_DEVICE of the environment
        --graph MODE         graph of OpenVINO for the model: off, the default, auto or on
        --cache-dir DIR      folder of the cache of the engine, where the graph of OpenVINO writes
                             the file of its weights, as in the service
        --routing MODE       auto, device (every product on the device) or host
        --spin MICROSECONDS  how long the threads of the engine wait for the next parallel section
                             before they sleep ("spin_us"), 2000 by default
        --projector FILE     image encoder of a model that reads images (mmproj GGUF)
        --image FILE         a PNG or JPEG image given before each question, as a data URL;
                             repeat it for several images
        --detail LEVEL       low, auto or high: the tokens the images take at most
        --threads N, --context N

    Prints the reasoning in brackets, the answer, the tool calls, then the statistics of
    each request.  Returns 0 when every request ended normally.

    With an embedding model, the texts are embedded instead: in one request, or one request
    each with --parallel, the engine batching them either way.  The program prints the
    leading values of each vector and the cosine similarity of every pair, and with
    --reference FILE compares the vectors with those of FILE, the JSON output of another
    implementation ({"data": [{"embedding": [...]}, ...]}), in the same order.
*/

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../common/engine_loader.h"
#include "../common/platform.h"

#if defined(_WIN32)
#include <windows.h>
#include <shellapi.h>
#endif

using namespace albireo;

namespace
{
    struct pending
    {
        std::mutex m;
        std::condition_variable cv;
        bool done = false;
        bool failed = false;
        std::string content, reasoning, tools, final_json;
        int index = 0;
        bool parallel = false;
    };

    std::mutex print_mutex;

    void ALBIREO_ENGINE_CALL on_event(void* user, int kind, const char* data, size_t size)
    {
        pending& p = *static_cast<pending*>(user);
        const std::string s(data, size);
        std::lock_guard<std::mutex> lock(p.m);
        switch (kind)
        {
        case ALBIREO_EVENT_CONTENT:
            p.content += s;
            if (!p.parallel)
            {
                std::lock_guard<std::mutex> l(print_mutex);
                std::fputs(s.c_str(), stdout);
                std::fflush(stdout);
            }
            break;
        case ALBIREO_EVENT_REASONING:
            p.reasoning += s;
            if (!p.parallel)
            {
                std::lock_guard<std::mutex> l(print_mutex);
                std::printf("\x1b[2m%s\x1b[0m", s.c_str());
                std::fflush(stdout);
            }
            break;
        case ALBIREO_EVENT_TOOL_CALL:
            p.tools += s + "\n";
            break;
        case ALBIREO_EVENT_PROGRESS:
            break;
        case ALBIREO_EVENT_DONE:
        case ALBIREO_EVENT_ERROR:
            p.final_json = s;
            p.failed = kind == ALBIREO_EVENT_ERROR;
            p.done = true;
            p.cv.notify_all();
            break;
        }
    }

    void ALBIREO_ENGINE_CALL on_log(void*, int level, const char* message)
    {
        std::lock_guard<std::mutex> l(print_mutex);
        std::fprintf(stderr, "[engine %d] %s\n", level, message);
    }

    // The floats of the base64 form in which the engine returns the vectors.
    std::vector<float> decode_floats(const std::string& text)
    {
        std::string bytes;
        unsigned value = 0;
        int bits = 0;
        for (char c : text)
        {
            int d = -1;
            if (c >= 'A' && c <= 'Z') d = c - 'A';
            else if (c >= 'a' && c <= 'z') d = c - 'a' + 26;
            else if (c >= '0' && c <= '9') d = c - '0' + 52;
            else if (c == '+') d = 62;
            else if (c == '/') d = 63;
            if (d < 0) continue;
            value = (value << 6) | static_cast<unsigned>(d);
            bits += 6;
            if (bits >= 8)
            {
                bits -= 8;
                bytes += static_cast<char>((value >> bits) & 0xFF);
            }
        }
        std::vector<float> v(bytes.size() / sizeof(float));
        if (!v.empty()) std::memcpy(v.data(), bytes.data(), v.size() * sizeof(float));
        return v;
    }

    double cosine(const std::vector<float>& a, const std::vector<float>& b)
    {
        double ab = 0, aa = 0, bb = 0;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        {
            ab += static_cast<double>(a[i]) * b[i];
            aa += static_cast<double>(a[i]) * a[i];
            bb += static_cast<double>(b[i]) * b[i];
        }
        return aa > 0 && bb > 0 ? ab / std::sqrt(aa * bb) : 0.0;
    }

    // Embeds the texts and prints their vectors and similarities; 0 when everything worked.
    int embed(engine_library& lib, albireo_engine* e, const std::vector<std::string>& texts, bool parallel,
        const std::string& reference)
    {
        std::vector<std::vector<float>> vectors(texts.size());
        std::vector<std::unique_ptr<pending>> waits;
        const auto t0 = std::chrono::steady_clock::now();
        const size_t requests = parallel ? texts.size() : 1;
        int failures = 0;
        for (size_t q = 0; q < requests; ++q)
        {
            json req = json::object();
            req["model"] = "m";
            json input = json::array();
            if (parallel) input.push_back(texts[q]);
            else for (const auto& t : texts) input.push_back(t);
            req["input"] = input;
            std::unique_ptr<pending> p(new pending());
            p->parallel = true;
            uint64_t id = 0;
            char err[1024] = { 0 };
            if (lib.submit(e, req.dump().c_str(), on_event, p.get(), &id, err, sizeof(err)) != ALBIREO_OK)
            {
                // The requests already submitted report to their objects until they end: waited for below.
                std::printf("submit: %s\n", err);
                ++failures;
                break;
            }
            waits.push_back(std::move(p));
        }
        for (size_t q = 0; q < waits.size(); ++q)
        {
            pending& p = *waits[q];
            std::unique_lock<std::mutex> lock(p.m);
            p.cv.wait(lock, [&]() { return p.done; });
            const json done = json::parse_or_null(p.final_json);
            if (p.failed)
            {
                std::printf("error: %s\n", p.final_json.c_str());
                ++failures;
                continue;
            }
            for (const auto& d : done["data"].elements())
                vectors[parallel ? q : static_cast<size_t>(d["index"].as_int())] =
                    decode_floats(d["embedding"].as_string());
            std::printf("usage %s, timings %s\n", done["usage"].dump().c_str(), done["timings"].dump().c_str());
        }
        if (waits.size() < requests) return 1;
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("%zu vectors in %.2f s\n", texts.size(), s);
        for (size_t i = 0; i < vectors.size(); ++i)
        {
            const auto& v = vectors[i];
            std::printf("[%zu] %zu dimensions:", i, v.size());
            for (size_t k = 0; k < v.size() && k < 6; ++k) std::printf(" %.5f", v[k]);
            std::printf("  %s\n", texts[i].substr(0, 60).c_str());
        }
        std::printf("cosine similarities:\n");
        for (size_t i = 0; i < vectors.size(); ++i)
        {
            for (size_t j = 0; j < vectors.size(); ++j) std::printf(" %.4f", cosine(vectors[i], vectors[j]));
            std::printf("\n");
        }
        if (!reference.empty())
        {
            std::FILE* f = std::fopen(reference.c_str(), "rb");
            std::string text;
            char chunk[4096];
            size_t n;
            while (f && (n = std::fread(chunk, 1, sizeof(chunk), f)) > 0) text.append(chunk, n);
            if (f) std::fclose(f);
            const json ref = json::parse_or_null(text);
            double worst = 1.0;
            size_t k = 0;
            for (const auto& d : ref["data"].elements())
            {
                if (k >= vectors.size()) break;
                std::vector<float> r;
                for (const auto& x : d["embedding"].elements()) r.push_back(static_cast<float>(x.as_double()));
                const double c = cosine(vectors[k], r);
                std::printf("reference [%zu]: cosine %.6f\n", k, c);
                worst = std::min(worst, c);
                ++k;
            }
            if (k != vectors.size())
            {
                std::printf("the reference holds %zu vectors for %zu texts\n", k, vectors.size());
                ++failures;
            }
            else if (worst < 0.999)
            {
                std::printf("the vectors differ from the reference\n");
                ++failures;
            }
        }
        return failures ? 1 : 0;
    }
}

// The base64 form of bytes, for the data URLs of the images.
static std::string base64(const std::string& bytes)
{
    static const char* const digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((bytes.size() + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 2 < bytes.size(); i += 3)
    {
        const unsigned v = (static_cast<unsigned char>(bytes[i]) << 16)
            | (static_cast<unsigned char>(bytes[i + 1]) << 8) | static_cast<unsigned char>(bytes[i + 2]);
        out += digits[(v >> 18) & 63];
        out += digits[(v >> 12) & 63];
        out += digits[(v >> 6) & 63];
        out += digits[v & 63];
    }
    if (i < bytes.size())
    {
        unsigned v = static_cast<unsigned char>(bytes[i]) << 16;
        if (i + 1 < bytes.size()) v |= static_cast<unsigned char>(bytes[i + 1]) << 8;
        out += digits[(v >> 18) & 63];
        out += digits[(v >> 12) & 63];
        out += i + 1 < bytes.size() ? digits[(v >> 6) & 63] : '=';
        out += '=';
    }
    return out;
}

int main(int argc, char** argv)
{
#if defined(_WIN32)
    // The paths and the questions in UTF-8, as the engine reads them, and the answers shown
    // as such, whatever the code page of the console.
    std::vector<std::string> utf8_args;
    int wargc = 0;
    if (LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc))
    {
        for (int i = 0; i < wargc; ++i) utf8_args.push_back(narrow(wargv[i]));
        LocalFree(wargv);
    }
    std::vector<char*> utf8_argv;
    for (auto& a : utf8_args) utf8_argv.push_back(&a[0]);
    utf8_argv.push_back(nullptr);
    if (wargc == argc) argv = utf8_argv.data();
    SetConsoleOutputCP(CP_UTF8);
#endif
    const bool describe_only = argc == 3 && std::string(argv[2]) == "--describe";
    if (argc < 4 && !describe_only)
    {
        std::printf("usage: engine_chat engine_library model.gguf [options] question...\n"
            "       engine_chat engine_library --describe\n");
        return 2;
    }
    std::string reasoning = "";
    long max_tokens = 256;
    double temperature = 0.0;
    bool advised = false;
    long budget = -2;
    double presence = -1000.0;
    bool parallel = false, turns = false, tools = false, warm = true, floats = false;
    long draft = -1;
    long spin = -1;
    double pause = 0;
    int threads = 0;
    long context = 4096;
    std::vector<std::string> questions;
    std::string system, device, routing, reference, projector, detail, tool_result, graph, cache_dir;
    bool with_result = false;
    std::vector<std::string> images;
    for (int i = 3; i < argc; ++i)
    {
        const std::string a = argv[i];
        if (a == "--reasoning" && i + 1 < argc) reasoning = argv[++i];
        else if (a == "--max" && i + 1 < argc) max_tokens = std::atol(argv[++i]);
        else if (a == "--temperature" && i + 1 < argc)
        {
            advised = std::string(argv[++i]) == "auto";
            temperature = advised ? 0.0 : std::atof(argv[i]);
        }
        else if (a == "--budget" && i + 1 < argc) budget = std::atol(argv[++i]);
        else if (a == "--presence" && i + 1 < argc) presence = std::atof(argv[++i]);
        else if (a == "--parallel") parallel = true;
        else if (a == "--turns") turns = true;
        else if (a == "--pause" && i + 1 < argc) pause = std::atof(argv[++i]);
        else if (a == "--no-warm") warm = false;
        else if (a == "--draft" && i + 1 < argc) draft = std::atol(argv[++i]);
        else if (a == "--floats") floats = true;
        else if (a == "--tools") tools = true;
        else if (a == "--tool-result" && i + 1 < argc)
        {
            tool_result = argv[++i];
            with_result = true;
        }
        else if (a == "--system" && i + 1 < argc) system = argv[++i];
        else if (a == "--render" && i + 1 < argc) ++i;
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--context" && i + 1 < argc) context = std::atol(argv[++i]);
        else if (a == "--device" && i + 1 < argc) device = argv[++i];
        else if (a == "--graph" && i + 1 < argc) graph = argv[++i];
        else if (a == "--cache-dir" && i + 1 < argc) cache_dir = argv[++i];
        else if (a == "--routing" && i + 1 < argc) routing = argv[++i];
        else if (a == "--spin" && i + 1 < argc) spin = std::atol(argv[++i]);
        else if (a == "--reference" && i + 1 < argc) reference = argv[++i];
        else if (a == "--projector" && i + 1 < argc) projector = argv[++i];
        else if (a == "--image" && i + 1 < argc) images.push_back(argv[++i]);
        else if (a == "--detail" && i + 1 < argc) detail = argv[++i];
        else questions.push_back(a);
    }

    /*
        The OpenVINO engine reads its device from the environment when it first looks for the
        devices, which describe() below already does.  On Windows, dlib reads it from the
        environment block of the process, which SetEnvironmentVariableA writes, and each runtime
        of C keeps a copy of that block of its own, the one of this program included.
    */
    if (!device.empty())
    {
#if defined(_WIN32)
        SetEnvironmentVariableA("DLIB_NPU_DEVICE", device.c_str());
        _putenv_s("DLIB_NPU_DEVICE", device.c_str());
#else
        setenv("DLIB_NPU_DEVICE", device.c_str(), 1);
#endif
    }

    engine_library lib;
    std::string error;
    if (!lib.load(argv[1], error))
    {
        std::printf("%s\n", error.c_str());
        return 1;
    }
    bool render_mode = false;
    for (int i = 3; i < argc; ++i) render_mode = render_mode || std::string(argv[i]) == "--render";
    /*
        The runtime of a device starts with the description, and its threads would be torn down
        with the library: the library stays loaded, and once the description says the engine is
        pinned, the program ends without unloading it, as the service does (host/main.cpp).
    */
    lib.keep_loaded();
    const json description = lib.description();
    const bool pinned = description["pinned"].as_bool(false);
    const auto finish = [pinned](int code) {
        if (pinned) end_process(code);
        return code;
    };
    if (!render_mode) std::printf("%s\n", description.dump_formatted().c_str());
    if (!description["usable"].as_bool(false))
    {
        std::printf("the engine cannot run on this computer: %s\n", description["reason"].as_string().c_str());
        return finish(3);
    }
    if (describe_only) return finish(0);

    // The images given before each question, as data URLs.
    json image_parts = json::array();
    for (const auto& path : images)
    {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f)
        {
            std::printf("cannot read %s\n", path.c_str());
            return finish(1);
        }
        std::string bytes;
        char buf[65536];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) bytes.append(buf, n);
        std::fclose(f);
        const bool png = bytes.size() > 4 && bytes.compare(1, 3, "PNG") == 0;
        json part = json::object();
        part["type"] = "image_url";
        json url = json::object();
        url["url"] = std::string(png ? "data:image/png;base64," : "data:image/jpeg;base64,") + base64(bytes);
        if (!detail.empty()) url["detail"] = detail;
        part["image_url"] = url;
        image_parts.push_back(part);
    }

    json config = json::object();
    config["threads"] = threads;
    // The device engines: the device (NPU, GPU, NPU,GPU, or the number of a CUDA card) and the
    // routing of the products (auto, device, host).
    if (!device.empty()) config["device"] = device;
    if (!graph.empty()) config["graph"] = graph;
    if (!cache_dir.empty()) config["cache_dir"] = cache_dir;
    if (!routing.empty()) config["routing"] = routing;
    if (spin >= 0) config["spin_us"] = static_cast<long long>(spin);
    if (!warm) config["warm_history"] = false;
    if (floats) config["integer_prompt"] = false;
    char err[1024] = { 0 };
    albireo_engine* e = lib.create(config.dump().c_str(), render_mode ? nullptr : on_log, nullptr, err, sizeof(err));
    if (!e)
    {
        std::printf("create: %s\n", err);
        return finish(1);
    }
    json options = json::object();
    options["context"] = context;
    if (draft >= 0) options["draft_tokens"] = draft;
    if (!projector.empty()) options["projector"] = projector;
    if (lib.load_model(e, "m", argv[2], options.dump().c_str(), err, sizeof(err)) != ALBIREO_OK)
    {
        std::printf("load: %s\n", err);
        lib.destroy(e);
        return finish(1);
    }
    json models;
    lib.run_query(e, json::parse_or_null("{\"op\":\"models\"}"), models);
    if (!render_mode) std::printf("%s\n", models.dump_formatted().c_str());
    const json& listed = models;
    if (listed["models"][0]["embedding"].as_bool(false))
    {
        const int rc = embed(lib, e, questions, parallel, reference);
        json stats;
        lib.run_query(e, json::parse_or_null("{\"op\":\"stats\"}"), stats);
        std::printf("\n%s\n", stats.dump_formatted().c_str());
        lib.destroy(e);
        return finish(rc);
    }

    for (int i = 3; i + 1 < argc; ++i)
    {
        if (std::string(argv[i]) != "--render") continue;
        std::FILE* f = std::fopen(argv[i + 1], "rb");
        std::string text;
        char chunk[4096];
        size_t n;
        while (f && (n = std::fread(chunk, 1, sizeof(chunk), f)) > 0) text.append(chunk, n);
        if (f) std::fclose(f);
        json req = json::parse_or_null(text);
        req["op"] = "render";
        req["model"] = "m";
        json answer;
        const int rc = lib.run_query(e, req, answer);
        std::printf("%s", rc == ALBIREO_OK ? answer["prompt"].as_string().c_str() : answer.dump().c_str());
        lib.destroy(e);
        return finish(rc == ALBIREO_OK ? 0 : 1);
    }

    json tool_list = json::parse_or_null(R"([{"type":"function","function":{"name":"get_weather",
        "description":"Current weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string",
        "description":"City name"}},"required":["city"]}}}])");

    int failures = 0;
    json conversation = json::array();
    if (!system.empty())
    {
        json sys = json::object();
        sys["role"] = "system";
        sys["content"] = system;
        conversation.push_back(sys);
    }
    std::vector<std::unique_ptr<pending>> all;
    std::vector<json> requests;
    for (size_t q = 0; q < questions.size(); ++q)
    {
        json msg = json::object();
        msg["role"] = "user";
        msg["content"] = questions[q];
        if (!images.empty())
        {
            // The images first, then the question.
            json parts = image_parts;
            json text = json::object();
            text["type"] = "text";
            text["text"] = questions[q];
            parts.push_back(text);
            msg["content"] = parts;
        }
        json req = json::object();
        req["model"] = "m";
        if (turns)
        {
            conversation.push_back(msg);
            req["messages"] = conversation;
        }
        else
        {
            json list = conversation;
            list.push_back(msg);
            req["messages"] = list;
        }
        req["max_tokens"] = max_tokens;
        if (!advised) req["temperature"] = temperature;
        if (!reasoning.empty()) req["reasoning"] = reasoning == "on";
        if (budget >= -1) req["reasoning_budget"] = budget;
        if (presence > -1000.0)
        {
            req["presence_penalty"] = presence;
            req["repeat_last_n"] = -1;
        }
        if (tools) req["tools"] = tool_list;

        std::unique_ptr<pending> p(new pending());
        p->index = static_cast<int>(q);
        p->parallel = parallel;
        uint64_t id = 0;
        const auto t0 = std::chrono::steady_clock::now();
        if (lib.submit(e, req.dump().c_str(), on_event, p.get(), &id, err, sizeof(err)) != ALBIREO_OK)
        {
            std::printf("submit: %s\n", err);
            ++failures;
            continue;
        }
        if (!parallel)
        {
            std::printf("\n=== %s\n", questions[q].c_str());
            std::unique_lock<std::mutex> lock(p->m);
            p->cv.wait(lock, [&]() { return p->done; });
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("\n%s--- %s (%.2f s)\n", p->tools.c_str(), p->final_json.c_str(), s);
            if (p->failed) ++failures;
            if (tools && with_result && !p->failed && !p->tools.empty())
            {
                // The calls as the assistant message that made them, each followed by its result.
                json calls = json::array();
                json results = json::array();
                size_t from = 0;
                while (from < p->tools.size())
                {
                    size_t end = p->tools.find('\n', from);
                    if (end == std::string::npos) end = p->tools.size();
                    const json c = json::parse_or_null(p->tools.substr(from, end - from));
                    from = end + 1;
                    if (!c.is_object()) continue;
                    json call = json::object();
                    call["id"] = c["id"];
                    call["type"] = "function";
                    json fn = json::object();
                    fn["name"] = c["name"];
                    fn["arguments"] = c["arguments"].is_string() ? c["arguments"] : json(c["arguments"].dump());
                    call["function"] = fn;
                    calls.push_back(call);
                    json result = json::object();
                    result["role"] = "tool";
                    result["tool_call_id"] = c["id"];
                    result["name"] = c["name"];
                    result["content"] = tool_result;
                    results.push_back(result);
                }
                json next = req;
                json assistant = json::object();
                assistant["role"] = "assistant";
                assistant["content"] = p->content;
                if (!p->reasoning.empty()) assistant["reasoning_content"] = p->reasoning;
                assistant["tool_calls"] = calls;
                json list = next["messages"];
                list.push_back(assistant);
                for (const auto& r : results.elements()) list.push_back(r);
                next["messages"] = list;
                std::unique_ptr<pending> second(new pending());
                second->index = static_cast<int>(q);
                const auto t1 = std::chrono::steady_clock::now();
                if (lib.submit(e, next.dump().c_str(), on_event, second.get(), &id, err, sizeof(err)) != ALBIREO_OK)
                {
                    std::printf("submit: %s\n", err);
                    ++failures;
                }
                else
                {
                    std::printf("\n=== the results of the calls given back\n");
                    std::unique_lock<std::mutex> again(second->m);
                    second->cv.wait(again, [&]() { return second->done; });
                    const double s2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
                    std::printf("\n%s--- %s (%.2f s)\n", second->tools.c_str(), second->final_json.c_str(), s2);
                    if (second->failed) ++failures;
                }
                all.push_back(std::move(second));
            }
            if (turns)
            {
                json answer = json::object();
                answer["role"] = "assistant";
                answer["content"] = p->content;
                if (!p->reasoning.empty()) answer["reasoning_content"] = p->reasoning;
                conversation.push_back(answer);
                if (pause > 0 && q + 1 < questions.size())
                    std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<long long>(pause * 1000)));
            }
        }
        all.push_back(std::move(p));
    }
    if (parallel)
    {
        for (auto& p : all)
        {
            std::unique_lock<std::mutex> lock(p->m);
            p->cv.wait(lock, [&]() { return p->done; });
            std::printf("\n=== %s\n", questions[static_cast<size_t>(p->index)].c_str());
            if (!p->reasoning.empty()) std::printf("[%s]\n", p->reasoning.c_str());
            std::printf("%s\n%s--- %s\n", p->content.c_str(), p->tools.c_str(), p->final_json.c_str());
            if (p->failed) ++failures;
        }
    }
    json stats;
    lib.run_query(e, json::parse_or_null("{\"op\":\"stats\"}"), stats);
    std::printf("\n%s\n", stats.dump_formatted().c_str());
    lib.destroy(e);
    return finish(failures ? 1 : 0);
}
