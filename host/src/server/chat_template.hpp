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
//
// Images: an image / image_url content part of a user or tool message renders as the template does,
// <|vision_start|> <|image_pad|> <|vision_end|>, with the pad standing for the image's nx * ny cells (the vision
// tower's embeddings, fed by Qwen4Engine::forward_image). In RenderedPrompt::tokens those cells are the keys
// StateCache::image_key(id, nx, ny, i), so two prompts share a token prefix exactly as far as they share text
// and images. What an image part is (its bytes, identity and token grid) is the caller's ImageResolver; without
// one, image parts are refused.
#pragma once

#include <cstdint>
#include <functional>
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

// One image of a prompt: the cells [cell0, cell0 + nx * ny) of RenderedPrompt::tokens.
struct PromptImage {
    int32_t cell0 = 0;
    int32_t nx = 0, ny = 0;  // image tokens per row / column
    uint64_t id = 0;         // identity of the picture and its preprocessing (the resolver's)
    int index = 0;           // which image part of the request, in rendering order
    int32_t n_cells() const { return nx * ny; }
    int32_t end() const { return cell0 + nx * ny; }
};

struct RenderedPrompt {
    std::vector<int32_t> tokens;    // token ids; image cells as StateCache::image_key
    std::string flat;               // the template's text output (control tokens spelled out)
    int32_t system_end = 0;         // tokens up to the end of the leading system block(s): effort + tools + system prompt
    std::vector<int32_t> msg_ends;  // token count after each rendered message (in rendering order)
    bool thinking = false;          // the generation prompt leaves <think> open
    std::vector<PromptImage> images;  // ascending cell0 (empty for a text-only prompt)

    // the image whose cells start at `cell`, or nullptr
    const PromptImage* image_at(int32_t cell) const;
    // `cell` moved back to the start of the image it falls inside (unchanged elsewhere): an image is computed whole
    int32_t snap(int32_t cell) const;
    // the first image start at or after `cell`, or tokens.size()
    int32_t next_image(int32_t cell) const;
};

// What the caller makes of one image / image_url content part: called once per part, in rendering order.
// Throws BadRequest when the part cannot be used.
struct ImageInfo {
    uint64_t id = 0;
    int32_t nx = 0, ny = 0;
};
using ImageResolver = std::function<ImageInfo(const js::Value& part)>;

// messages: the request's array; tools: its tool array or nullptr; images: resolver of image content parts, or
// nullptr for a text-only server. Throws BadRequest on malformed input.
RenderedPrompt render_chat(const Tokenizer& tok, const js::Value& messages, const js::Value* tools, Effort effort,
                           bool preserve_thinking = true, const ImageResolver* images = nullptr);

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
