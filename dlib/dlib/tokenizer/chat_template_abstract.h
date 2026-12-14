// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#undef DLIB_CHAT_TEMPLATE_ABSTRACT_H_
#ifdef DLIB_CHAT_TEMPLATE_ABSTRACT_H_

#include <string>
#include "hf_tokenizer_abstract.h"

namespace dlib
{

// ----------------------------------------------------------------------------------------

    enum class chat_template_kind
    {
        raw,     // no markup, plain text completion
        zephyr,  // "<|system|>\n...</s>\n<|user|>\n...</s>\n<|assistant|>\n"
        chatml,  // "<|im_start|>role\n...<|im_end|>\n"
        guanaco, // "### Human: ...\n### Assistant: ..."
        granite, // "<|start_of_role|>role<|end_of_role|>...<|end_of_text|>\n"
        idefics3, // "<|im_start|>User: ...<end_of_utterance>\nAssistant: ..."
        channels // "<|im_start|>role<|channel_start|>name<|content|>...<|channel_end|><|im_end|>"
    };
    /*!
        WHAT THIS OBJECT REPRESENTS
            Identifies the conversation markup a chat model was trained with. Decoder
            chat models only generate reliably when their turns are delimited by the
            exact markers seen during fine-tuning; zephyr covers TinyLlama-Chat and
            other Zephyr-formatted Llama-family models, chatml covers the Qwen family
            and derivatives such as SmolLM2-Instruct, guanaco covers models fine-tuned
            on the OpenAssistant-Guanaco turn format, granite covers the IBM Granite
            instruct models (dense and mixture-of-experts), idefics3 covers the
            multimodal SmolVLM and Idefics families, channels covers the hybrid decoders
            of the olala family (Olala 1.0 mini), whose turns are those of ChatML with
            their content in named channels, and raw disables any markup for plain
            completion.

            idefics3 differs from the others in one respect: a message may open on an
            image, and the role name is then followed by no space. The distinction is
            not cosmetic, it is what the model was trained on.
    !*/

// ----------------------------------------------------------------------------------------

    bool channel_instructions(
        const std::string& chat_template,
        const std::string& effort,
        bool tools,
        std::string& out
    );
    /*!
        ensures
            - Reads, in the chat template of a model of the channels kind, the
              instructions of its system turn: the text the template writes between
              "<|im_start|>system<|channel_start|>instructions<|content|>" and
              "<|channel_end|><|im_end|>", for the reasoning effort given ("disabled",
              "low", "medium" or "high") and with or without tools.
            - The statements of that text are read as Jinja reads them with the options
              of the chat templates: comments, the value of reasoning_effort, the tests
              "if tools" and "if reasoning_effort is not defined" with their branches;
              the line break after a statement and the spaces before it on its line are
              not text, and every line ends with a line feed.
            - Returns true and writes the instructions to #out; returns false, #out
              being then unspecified, when the template holds no such turn, when its
              instructions hold any other statement, or when they exceed 256 KB or 64
              nested tests.
            - The template comes from a model file: the reading takes a time
              proportional to its length and never reads outside it.
    !*/

// ----------------------------------------------------------------------------------------

    struct idefics3_markers
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The markers of the idefics3 family, as static accessors.

                They are exposed because a caller assembling a multimodal prompt has to
                reserve the positions its vision tower will fill, and therefore has to
                know what stands in for an image. How many positions one image expands
                into is decided by the model's own preprocessing and is not readable from
                the container; it has to be taken from there.

            ACCESSORS
                conversation_start() - opens the stream, once
                end_of_utterance()   - closes every message, and stops generation
                image_boundary()     - wraps the run of image placeholders
                global_image()       - marks the whole-image view
                image_placeholder()  - stands for one visual position
        !*/
    };

// ----------------------------------------------------------------------------------------

    class chat_template_formatter
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                Produces the exact text fed to the tokenizer for each turn of a chat
                session, according to the template the target model was trained with,
                so generation programs stay model-agnostic instead of hardcoding
                markers.

                The turn strings are designed so that the running token stream of a
                conversation matches a single continuous tokenization of the whole
                dialogue: the first turn carries the system block, every later turn
                begins with the newline that follows the assistant's closing token
                (the channels kind writes none between its turns), and each assistant
                turn is closed by the tokenizer's eos token (</s> for zephyr,
                <|im_end|> for chatml and channels, <|end_of_text|> for granite). A
                generation loop therefore only
                has to feed first_turn() once, then next_turn() per exchange, and to
                append the eos token after each generated answer.

                For chatml, the assistant header depends on the model: thinking-capable
                models (e.g. Qwen3, recognized because "<think>" encodes to a single
                special token) receive an empty "<think>\n\n</think>\n\n" block, the
                documented soft switch that disables the reasoning trace, while plain
                ChatML instruct models (e.g. SmolLM2, Qwen2) receive the bare header.

                For channels, the system turn holds the instructions of the template of
                the model, read by channel_instructions() for the effort "disabled" and
                without tools; the system prompt of the conversation is the instructions
                channel of a developer turn, each question the text channel of a user
                turn, and the assistant header closes the analysis channel at once, so
                that the model writes its answer in the final channel.

            THREAD SAFETY
                Instances are immutable after construction, so concurrent calls to the
                const member functions are safe.
        !*/

    public:

        chat_template_formatter(
        );
        /*!
            ensures
                - #kind() == chat_template_kind::raw
        !*/

        explicit chat_template_formatter(
            chat_template_kind k
        );
        /*!
            ensures
                - #kind() == k
                - The thinking soft switch is disabled; use for_tokenizer() to enable
                  it from the tokenizer's capabilities.
        !*/

        static chat_template_kind detect(
            const hf_tokenizer& tok,
            const std::string& name_hint = ""
        );
        /*!
            ensures
                - Identifies the template family. The primary criterion is the chat
                  template the model declares (tokenizer.chat_template in the source
                  container, persisted with the tokenizer): the optional name_hint
                  (typically the model's declared name) is consulted first: a name
                  containing "guanaco" yields guanaco, that format leaving no
                  signature in the tokenizer itself (plain-text markup, generic
                  </s> eos) while any declared template is typically inherited from
                  the base model by the conversion. The declared template is
                  fingerprinted next: "<|start_of_role|>" yields granite,
                  "<|im_start|>" yields channels when the template also holds
                  "<|channel_start|>" and chatml otherwise, "<|user|>" yields zephyr
                  and "### Human" yields guanaco. When the
                  model declares no template, the text of the tokenizer's eos special
                  token is used as a fallback heuristic: "<|im_end|>" yields chatml,
                  "</s>" yields zephyr, "<|end_of_text|>" yields granite, anything
                  else yields raw.
                - Detecting from the tokenizer, rather than from container metadata
                  read at import time, makes the same logic work for models imported
                  live from a GGUF and for models loaded back from a serialized
                  archive, where the container is no longer available.
        !*/

        static chat_template_formatter for_tokenizer(
            const hf_tokenizer& tok
        );

        static chat_template_formatter for_tokenizer(
            const hf_tokenizer& tok,
            const std::string& name_hint
        );
        /*!
            ensures
                - Equivalent to for_tokenizer(tok, detect(tok, name_hint)).
        !*/
        /*!
            ensures
                - Returns for_tokenizer(tok, detect(tok)).
        !*/

        static chat_template_formatter for_tokenizer(
            const hf_tokenizer& tok,
            chat_template_kind forced
        );
        /*!
            ensures
                - Returns a formatter F such that F.kind() == forced. The forced form
                  serves models whose container declares no usable template and whose
                  fallback detection is wrong (e.g. Guanaco fine-tunes carried by old
                  GGUFs).
                - If F.kind() == chat_template_kind::chatml, probes whether "<think>"
                  encodes to a single special token; when it does, the model is
                  thinking-capable and the assistant header emitted by first_turn()
                  and next_turn() carries the empty think block that disables the
                  reasoning trace.
                - If F.kind() == chat_template_kind::channels, the instructions of the
                  system turn are those channel_instructions() reads in the template
                  the tokenizer holds, for the effort "disabled" and without tools, and
                  the line "Reasoning effort: disabled" when it reads none.
        !*/

        static chat_template_kind from_name(
            const std::string& n
        );
        /*!
            ensures
                - Returns the kind named by n ("zephyr", "chatml", "guanaco",
                  "granite", "idefics3", and "channels" or "olala"); any other string
                  yields chat_template_kind::raw.
        !*/

        static const char* name(
            chat_template_kind k
        );
        /*!
            ensures
                - Returns a human-readable identifier of k: "raw", "zephyr",
                  "chatml", "guanaco", "granite", "idefics3" or "channels".
        !*/

        chat_template_kind kind(
        ) const;
        /*!
            ensures
                - Returns the template family this formatter produces.
        !*/

        bool add_bos_on_first_turn(
        ) const;
        /*!
            ensures
                - Returns true if the first prefill of a conversation must be
                  prepended with the tokenizer's BOS token (zephyr and guanaco,
                  Llama-family SentencePiece models), false otherwise (chatml and
                  granite models use no leading BOS, raw follows the caller's
                  convention).
        !*/

        std::string system_prefix(
            const std::string& system_prompt
        ) const;
        /*!
            ensures
                - Returns the immutable conversation prefix holding the system block,
                  or an empty string for the raw kind. Formats without a formal
                  empty-system representation (guanaco, granite) return an empty
                  string when system_prompt is empty; chatml never emits an empty
                  block and injects the family's canonical default ("You are a
                  helpful assistant.") instead, matching the reference templates of
                  the Qwen models.
                - The returned text is a strict prefix of first_turn(system_prompt, u)
                  for any user text u, and tokenizes to a strict prefix of the first
                  turn's token sequence. Generation loops measure this prefix (encoded
                  with add_bos_on_first_turn()) to pin the attention-sink positions
                  that must survive KV-cache evictions.
        !*/

        std::string first_turn(
            const std::string& system_prompt,
            const std::string& user_text
        ) const;
        /*!
            ensures
                - Returns the text of the first conversation turn: system block, first
                  user message and assistant header, in the markup of kind(). For the
                  raw kind, returns user_text unchanged.
                - The text is meant to be encoded with add_bos == add_bos_on_first_turn()
                  and parse_special == true, then fed as the initial prefill.
        !*/

        std::string next_turn(
            const std::string& user_text
        ) const;
        /*!
            ensures
                - Returns the text of every later turn: user message and assistant
                  header, in the markup of kind(). For the raw kind, returns user_text
                  unchanged.
                - The text begins with the newline that follows the eos token the
                  generation loop fed to close the previous assistant turn, so the
                  running token stream stays identical to a one-shot tokenization of
                  the whole conversation. The channels kind writes no newline between
                  its turns: its text begins with the user turn.
        !*/

        std::string clean_answer(
            std::string text
        ) const;
        /*!
            ensures
                - For the chatml kind, returns text with every "<think>...</think>"
                  reasoning span removed (an unterminated span is removed up to the end
                  of the text).
                - For the guanaco kind, returns text truncated at the first "###",
                  removing a leaked next-turn marker.
                - For the channels kind, whose markers are control tokens the decoding
                  leaves out, returns the text of the final channel: the name "final"
                  that begins text is removed, and text is truncated where a tools
                  channel begins ("tools<toolcalls>").
                - In these cases the surrounding whitespace left behind is trimmed.
                - For the other kinds, returns text unchanged.
        !*/

        std::string stop_string(
        ) const;
        /*!
            ensures
                - Returns a text whose appearance in a generated answer must stop the
                  generation ("\n###" for the guanaco kind, which frequently opens a
                  new section of varying name instead of emitting eos), or an empty
                  string when the eos token is the only stop condition (zephyr,
                  chatml, granite, raw).
        !*/

        void set_reasoning(bool enabled);
        /*!
            ensures
                - For thinking-capable models, selects between the reasoning trace
                  (bare assistant header, the model opens its own "<think>" span) and
                  the non-thinking soft switch (empty think block in the header, the
                  default). clean_answer() strips reasoning spans in both cases. No
                  effect on models without a reasoning mode.
        !*/

        bool supports_reasoning() const;
        /*!
            ensures
                - Returns true when the detected model exposes a reasoning mode
                  (ChatML with a native "<think>" special token, e.g. Qwen3).
        !*/

        double default_temperature(
        ) const;
        /*!
            ensures
                - Returns the sampling temperature recommended for the template
                  family: 0.6 for chatml, 0.8 otherwise.
        !*/

        size_t default_top_k(
        ) const;
        /*!
            ensures
                - Returns the top-k filter recommended for the template family: 20 for
                  chatml, 40 otherwise.
        !*/

        float default_top_p(
        ) const;
        /*!
            ensures
                - Returns the nucleus threshold recommended for the template family:
                  0.95 for chatml, 0.9 otherwise.
        !*/

        float default_min_p(
        ) const;
        /*!
            ensures
                - Returns the relative min-p threshold preset (0.05).
        !*/

        float default_repeat_penalty(
        ) const;
        /*!
            ensures
                - Returns the repetition penalty preset (1.1).
        !*/
    };

// ----------------------------------------------------------------------------------------

}

#endif // DLIB_CHAT_TEMPLATE_ABSTRACT_H_
