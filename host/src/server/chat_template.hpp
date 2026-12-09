// TritFabric server — the Qwen4 chat template (GGUF tokenizer.chat_template of AitherZeal-35B-v2) in C++,
// rendered straight to token ids, and the streaming parser for what the model generates back.
//
// Rendering follows the Jinja template statement for statement (system block with the reasoning effort and
// the tool list, tool-result reordering by tool_call_id, <think> prefill per effort, XML-style tool calls);
// tests/test_server_chat.cpp compares it with Jinja2 renderings of the GGUF's own template text.
//
// Tokenization: the template's scaffolding control tokens (<|im_start|>, <|im_end|>, <think>, </think>,
// <tool_call>, </tool_call>) are emitted as ids; everything between two of them (scaffolding text + message
// data) is BPE-encoded as one run with parse_special = false, so message text can never become a control
// token (the template's own note: "the encoder tokenizes data with allow_special=false").
//
// Every message ends with <|im_end|> "\n" and the next one starts with a control token, so the tokens of a
// conversation are a prefix of the tokens of any continuation of it: that is what the server's prefix cache
// relies on (see server_main.cpp).
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "json.hpp"
#include "tritfabric/tokenizer.hpp"

namespace tritfabric::srv {

// The template's reasoning efforts ("Reasoning effort is set to <effort>." in the first system block).
enum class Effort : uint8_t { Off, Low, High, XHigh };
const char* effort_name(Effort e);
// Template names plus the usual API synonyms: none / minimal / disabled -> off, medium -> high, max -> xhigh.
bool parse_effort(std::string_view s, Effort& out);

struct BadRequest : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct RenderedPrompt {
    std::vector<int32_t> tokens;
    std::string flat;               // the template's text output (control tokens spelled out)
    int32_t system_end = 0;         // tokens up to the end of the leading system block(s): effort + tools + system prompt
    std::vector<int32_t> msg_ends;  // token count after each rendered message (in rendering order)
    bool thinking = false;          // the generation prompt leaves <think> open
};

// messages: the request's array; tools: its tool array or nullptr. Throws BadRequest on malformed input.
RenderedPrompt render_chat(const Tokenizer& tok, const js::Value& messages, const js::Value* tools, Effort effort,
                           bool preserve_thinking = true);

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments;  // JSON object text
    std::string raw;        // the generated text between <tool_call> and </tool_call> (diagnostics)
};

// Parses the body between <tool_call> and </tool_call>:
//   <function=NAME> { <parameter=KEY> VALUE </parameter> } </function>
// Values of parameters the tool schema declares as strings stay strings; others are read as JSON when they
// parse. A JSON body {"name": ..., "arguments": {...}} is accepted as well. Returns false if no name is found.
bool parse_tool_call(std::string_view body, const js::Value* tools, ToolCall& out);

struct Delta {
    std::string reasoning;
    std::string content;
    std::vector<ToolCall> tool_calls;
    bool empty() const { return reasoning.empty() && content.empty() && tool_calls.empty(); }
};

// Splits the generated token stream into reasoning text, answer text and tool calls. Leading / trailing
// whitespace of each part is dropped (the template trims both when it renders the turn back), incomplete
// UTF-8 sequences are held until their last byte arrives.
class OutputParser {
public:
    OutputParser(const Tokenizer& tok, bool thinking, const js::Value* tools);
    void feed(int32_t token, Delta& out);
    void finish(Delta& out);  // end of generation: flushes what is held
    int n_tool_calls() const { return n_calls_; }
    int64_t reasoning_tokens() const { return n_reasoning_; }

private:
    enum class St : uint8_t { Think, Content, Tool };
    struct Channel {
        bool started = false;
        std::string held_ws;
        void push(std::string_view s, std::string& out);
    };
    void text(std::string_view piece, Delta& out);
    void flush_bytes(Delta& out, bool all);
    void end_tool(Delta& out);

    const Tokenizer& tok_;
    const js::Value* tools_;
    St st_;
    int32_t id_think_open_, id_think_close_, id_tool_open_, id_tool_close_;
    Channel reasoning_, content_;
    std::string pend_;  // bytes not yet released (possibly an incomplete UTF-8 sequence at the end)
    std::string tool_buf_;
    int n_calls_ = 0;
    int64_t n_reasoning_ = 0;
};

}  // namespace tritfabric::srv
