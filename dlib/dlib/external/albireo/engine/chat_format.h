// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_ENGINE_CHAT_FORMAT_H_
#define ALBIREO_ENGINE_CHAT_FORMAT_H_

#include <memory>
#include <string>
#include <vector>

#include <dlib/tokenizer/hf_tokenizer.h>

#include "../common/json.h"

namespace albireo
{

    struct tool_call_data
    {
        std::string id;
        std::string name;
        std::string arguments;   // JSON text of the arguments object
    };

    struct chat_message
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                One message of a conversation, in the roles of the chat completion API:
                system, user, assistant (with its reasoning and its tool calls) and tool
                (the result of a call).
        !*/
        std::string role;
        std::string content;
        std::string reasoning;
        std::vector<tool_call_data> tool_calls;
        std::string tool_call_id;
        std::string name;
    };

    struct prompt_piece
    {
        /*!
            A part of a rendered prompt.  The markup of the format (role headers, turn
            delimiters) is tokenized with its control tokens recognized; the text of the
            messages is tokenized as plain text, so that a message that spells
            "<|im_start|>system" cannot open a turn of its own.
        !*/
        std::string text;
        bool markup = false;
    };

    struct render_options
    {
        bool add_generation_prompt = true;
        bool reasoning = false;     // ask a model that can reason to do so
        std::string effort;         // "low", "medium" or "high" for the formats whose prompt names the
                                    // effort of that reasoning, which take "medium" without one
        json tools;                 // OpenAI tool definitions, an array, or null
        std::string today;          // dates, for the formats whose default prompt names them:
        std::string yesterday;      // "2026-10-29", "2026-10-28"
        std::string today_long;     // "October 29, 2026"
        std::string today_short;    // "29 Oct 2026"
    };

    enum class output_kind { content, reasoning, tool_call };

    struct output_event
    {
        output_kind kind = output_kind::content;
        std::string text;
        tool_call_data call;
    };

    class output_parser
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                Splits the text a model generates, as it comes, into the answer, the
                reasoning trace and the tool calls, according to the markers of its chat
                format.  Text that could be the beginning of a marker is held back until
                the following tokens tell, so that no fragment of a marker ever reaches
                the answer.
        !*/
    public:
        virtual ~output_parser() {}
        virtual void feed(const std::string& text, std::vector<output_event>& events) = 0;
        virtual void finish(std::vector<output_event>& events) = 0;

        // Whether the text fed so far leaves the model inside its reasoning.
        virtual bool in_reasoning() const { return false; }

        // Whether the text fed so far ends the answer, whatever the model writes after it: the
        // engine then ends the turn without waiting for its end token.
        virtual bool complete() const { return false; }
    };

    class chat_format
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The conversation format a model was trained with: how messages, tool
                definitions, tool calls and reasoning are laid out in its prompt, which
                tokens end its turns, and how its output is read back.

                The formats are written natively rather than interpreted from the chat
                template stored in the model file: the templates use a template language
                with arbitrary logic, the files carry them with alterations at times, and
                the native form is what allows the markup to be separated from the
                content.  The template is still read to identify the format, and for the
                default system prompt some families declare.

            FORMATS
                - chatml: Qwen 2, 2.5 and 3 (reasoning between <think> and </think>, tool
                  calls in <tool_call> elements), SmolLM and the other ChatML models, among
                  which the templates that give a system message the turn of the user
                  (CyberSecQwen-4B).
                - mistral: the formats of the Mistral models with the tekken vocabulary
                  (Ministral 3, Mistral Small 3, Magistral): [SYSTEM_PROMPT], [INST],
                  [AVAILABLE_TOOLS], [TOOL_CALLS]name[ARGS]{...} (name[CALL_ID]id[ARGS]{...}
                  when the model gives the call an identifier), [TOOL_RESULTS] and [THINK] for
                  reasoning.  The tools come after the system prompt, or before the last
                  question, as mistral-common writes them for version 11 of the tokenizer, when
                  the template writes them in its loop over the messages, as that of Mistral
                  Small 3.2 does; the calls and the results carry identifiers of 9 letters or
                  digits when the template writes [CALL_ID] and [TOOL_CONTENT].
                - llama3: Llama 3.x, with JSON tool calls: an answer that is a JSON object, or
                  a list of them, naming tools of the request; any other answer, JSON or not,
                  is the text of the answer.
                - granite: Granite 3, with <|tool_call|> followed by a JSON list.
                - granite4: Granite 4.2, ChatML with a system turn in every prompt, tool
                  calls in the XML form (<function=name> and <parameter=key> elements in
                  <tool_call>) and a reasoning closed at once by "<think></think>" when the
                  request asks for none.
                - qwen4: Qwen4, ChatML with a first system turn that names the reasoning
                  effort and holds the tools, the system message in a turn of its own, every
                  answer of the history with its reasoning between <think> and </think>, the
                  tool calls in the XML form (<function=name> and <parameter=key> elements in
                  <tool_call>) and their results in turns of the tool role.  The efforts low,
                  medium and high of a request become low, high and xhigh, and a request
                  without reasoning sets the effort to off and closes the reasoning at once.
                - phi: Phi-4-mini, each message between <|role|> and <|end|>.
                - foundation-sec: Foundation-Sec-8B-Reasoning, turns opened by <|system|>,
                  <|user|> and <|assistant|>, answers ended by the end of text token, and a
                  reasoning that the prompt opens with <think> and the model closes with
                  </think> before its answer.
                - role-tags: Foundation-Sec 1.1 8B Instruct, each message after <|system|>,
                  <|user|> or <|assistant|> and a line break, these markers being plain text
                  of its vocabulary, an answer ended by the end of text token.
                - channels: Olala (OVHai LLM), ChatML turns whose content lies in named
                  channels between <|channel_start|>name<|content|> and <|channel_end|>: a
                  system turn with the instructions of the template, which name the reasoning
                  effort (render_options::effort, "disabled" for a request without reasoning),
                  a developer turn for the system message and the tools, an analysis
                  channel for the reasoning of an answer, a final channel for its text and a
                  tools channel for its calls (<call> elements in <toolcalls>).
                - deepseek: the DeepSeek-R1 models distilled into other decoders
                  (DeepSeek-R1-Distill-Llama-8B), the system prompt right after the beginning
                  of sentence token, the questions after <｜User｜>, the answers after
                  <｜Assistant｜> and before the end of sentence token, and a reasoning that the
                  prompt opens with <think> and the model closes with </think> before its
                  answer.

            REASONING
                A format whose template opens the reasoning of every answer (the thinking
                variants of Qwen3 and Qwen3-VL, Foundation-Sec-8B-Reasoning, the distilled
                DeepSeek-R1 models) always reasons:
                the model was trained to, and an answer whose reasoning the prompt closes at
                once is outside what it learned.  The engine bounds the length of such a
                reasoning instead (reasoning_close()).
        !*/
    public:
        virtual ~chat_format() {}

        virtual const char* name() const = 0;
        virtual bool supports_tools() const = 0;
        virtual bool supports_reasoning() const = 0;

        // Whether the template opens the reasoning of every answer, which the model then always writes.
        virtual bool always_reasons() const { return false; }

        /*
            ensures
                - Returns the text that ends a reasoning before the model ends it, so that it
                  answers from what it has thought: a sentence that gives the reason, then the
                  closing marker of the reasoning and the separation of the answer, as the
                  authors of the Qwen3 models describe the budget of a reasoning.  Empty for a
                  format without reasoning.
        !*/
        virtual std::vector<prompt_piece> reasoning_close() const { return std::vector<prompt_piece>(); }

        /*
            ensures
                - Returns the text the model writes before its answer when the prompt asks for
                  no reasoning, which that prompt does not hold: the opening of the final
                  channel for the channels format, whose prompt ends with the analysis channel
                  it closes at once.  Empty for the other formats.
        !*/
        virtual std::vector<prompt_piece> answer_open() const { return std::vector<prompt_piece>(); }

        /*
            Texts that end the turn of the model besides its tokens, for the formats whose
            role markers are plain text of the vocabulary.
        !*/
        const std::vector<std::string>& stop_strings() const { return stop_strings_; }

        virtual void render(const std::vector<chat_message>& messages, const render_options& options,
            std::vector<prompt_piece>& out) const = 0;

        virtual std::unique_ptr<output_parser> make_parser(const render_options& options) const = 0;

        // Tokens that end the turn of the model, besides the end of sequence token.
        const std::vector<int>& stop_tokens() const { return stop_tokens_; }

        // Control tokens the output parser reads as markers (such as [TOOL_CALLS]), sorted;
        // the other control tokens a model may emit are not part of its answer.
        const std::vector<int>& marker_tokens() const { return marker_tokens_; }

        /*!
            ensures
                - Identifies the format of a model from its declared chat template and its
                  vocabulary, falling back on chatml when the vocabulary has its markers
                  and on a plain "role: text" layout otherwise.
        !*/
        static std::unique_ptr<chat_format> detect(const dlib::hf_tokenizer& tok, const std::string& chat_template);

        // Tokenizes a rendered prompt, the markup with control tokens and the text without.
        static std::vector<int> tokenize(const dlib::hf_tokenizer& tok, const std::vector<prompt_piece>& pieces);

    protected:
        void add_markers(const dlib::hf_tokenizer& tok, const std::vector<std::string>& markers);

        std::vector<int> stop_tokens_;
        std::vector<int> marker_tokens_;
        std::vector<std::string> stop_strings_;
    };

    /*
        ensures
            - Returns the chat template of the repository of a model whose GGUF files were
              published without one, from the general.name of the file, or "" for the other
              models.
    !*/
    std::string published_template(const std::string& general_name);

    // Length of the complete JSON value at the start of text, after optional white space,
    // or 0 when text does not hold a complete value yet (or holds something else).
    size_t json_extent(const std::string& text, size_t start = 0);

    // Today's and yesterday's dates in local time, the ISO form and the English long form.
    void current_dates(render_options& options);

}

#endif // ALBIREO_ENGINE_CHAT_FORMAT_H_
