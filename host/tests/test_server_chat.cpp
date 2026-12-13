// TritFabric — tritfabric_server building blocks (no engine, no weights read: only the GGUF's tokenizer):
//   * the ordered JSON reader / writer;
//   * the C++ Qwen4 chat template vs Jinja2 renderings of the GGUF's own template
//     (tests/data/chat_template_cases.json, tools/gen_chat_template_cases.py), its token form and the
//     prefix property the server's prefix cache relies on;
//   * the generated-output parser (reasoning / answer / tool calls, UTF-8 boundaries);
//   * the disk prefix cache: round trip, index rebuild, least-recently-used eviction under a byte budget, branch points;
//   * the sampler: defaults per reasoning effort, greedy / temperature / top-k / top-p;
//   * the loop guard: exact repetition at the end of the generated tokens, per part of the response.
//
//   test_server_chat [--model <gguf>] [--cases <json>] [--tmp <dir>] [--only json|template|parser|cache|sampler|loop]
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "../src/server/chat_template.hpp"
#include "../src/server/json.hpp"
#include "../src/server/loop_guard.hpp"
#include "../src/server/prefix_cache.hpp"
#include "../src/server/sampling.hpp"
#include "../src/server/vision_service.hpp"
#include "tritfabric/gguf_loader.hpp"
#include "tritfabric/state_cache.hpp"
#include "tritfabric/tokenizer.hpp"

#ifndef TRITFABRIC_MODEL_GGUF
#define TRITFABRIC_MODEL_GGUF "models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf"
#endif
#ifndef TRITFABRIC_CHAT_CASES
#define TRITFABRIC_CHAT_CASES "host/tests/data/chat_template_cases.json"
#endif
#ifndef TRITFABRIC_TEST_TMP
#define TRITFABRIC_TEST_TMP "runs/test-server-chat"
#endif

using namespace tritfabric;
using namespace tritfabric::srv;
namespace fs = std::filesystem;

namespace {

int g_fail = 0, g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fail;
    std::printf("  FAIL: %s\n", what.c_str());
}

std::string read_file(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void show_diff(const std::string& got, const std::string& want) {
    size_t i = 0;
    while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
    const size_t b = i > 60 ? i - 60 : 0;
    std::printf("    first difference at byte %zu\n    want: ...%s\n    got:  ...%s\n", i, js::quoted(want.substr(b, 140)).c_str(),
                js::quoted(got.substr(b, 140)).c_str());
}

// ---------------------------------------------------------------------------------------------
void test_json() {
    std::printf("[json]\n");
    const std::string src = R"({"z": 1, "a": [true, false, null, -2.50, 1e3, "x\ny\u00e9\ud83d\ude80\"\\"], "m": {"k2": {}, "k1": []}, "s": "tab\there"})";
    const js::Value v = js::parse(src);
    check(v.is_obj() && v.obj.size() == 4 && v.obj[0].first == "z" && v.obj[1].first == "a" && v.obj[2].first == "m", "object keys keep input order");
    check(v.get("a")->arr[3].str == "-2.50" && v.get("a")->arr[3].num == -2.5, "numbers keep their source text");
    check(v.get("a")->arr[5].str == "x\ny\xC3\xA9\xF0\x9F\x9A\x80\"\\", "escapes, \\u and surrogate pairs decode to UTF-8");
    check(js::dumps(v, true) ==
              "{\"z\": 1, \"a\": [true, false, null, -2.50, 1e3, \"x\\ny\xC3\xA9\xF0\x9F\x9A\x80\\\"\\\\\"], \"m\": {\"k2\": {}, \"k1\": []}, \"s\": \"tab\\there\"}",
          "pythonic dump (json.dumps separators, ensure_ascii = False)");
    check(js::dumps(js::parse(js::dumps(v))) == js::dumps(v), "compact dump round trip");
    check(js::dumps(js::Value::number(42)) == "42" && js::dumps(js::Value::number(0.5)) == "0.5", "number formatting");
    check(js::quoted(std::string("\x01\x1f", 2)) == "\"\\u0001\\u001f\"", "control characters are \\u-escaped");
    {
        // invalid UTF-8 becomes U+FFFD, one per maximal invalid subpart; valid text (1-4 byte characters) is untouched
        const std::string R = "\xEF\xBF\xBD";
        const std::string ok = "a\xC3\xA9\xE2\x81\xBB\xF0\x9F\x9A\x80z";
        check(js::quoted(ok) == "\"" + ok + "\"", "valid UTF-8 passes through");
        check(js::quoted("10\xE2\x81\xBB\xE2" "9") == "\"10\xE2\x81\xBB" + R + "9\"", "lead byte + ASCII -> U+FFFD, ASCII kept");
        check(js::quoted("\xE2\x81" "x") == "\"" + R + "x\"", "truncated 3-byte sequence -> one U+FFFD");
        check(js::quoted("\x80\xBF") == "\"" + R + R + "\"", "lone continuation bytes -> one U+FFFD each");
        check(js::quoted("\xC0\xAF\xED\xA0\x80\xF4\x90\x80\x80") == "\"" + R + R + R + R + R + R + R + R + R + "\"",
              "overlong, surrogate and > U+10FFFF sequences are rejected byte by byte");
        check(js::quoted("ab\xF0\x9F\x9A") == "\"ab" + R + "\"", "truncated 4-byte sequence at the end -> one U+FFFD");
        check(js::dumps(js::Value::string("\xFF")) == "\"" + R + "\"", "dump goes through the same path");
    }
    for (const char* bad : {"", "{", "[1,]", "{\"a\" 1}", "\"abc", "tru", "1 2", "{\"a\":1,}", "\"\\x\""}) {
        bool threw = false;
        try {
            js::parse(bad);
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, std::string("malformed input is rejected: ") + bad);
    }
    std::string deep(1000, '[');
    bool threw = false;
    try {
        js::parse(deep);
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "excessive nesting is rejected, not a stack overflow");
}

// ---------------------------------------------------------------------------------------------
void test_template(const Tokenizer& tok, const fs::path& cases_path) {
    std::printf("[template] %s\n", cases_path.string().c_str());
    const js::Value cases = js::parse(read_file(cases_path));
    check(cases.is_arr() && cases.arr.size() >= 10, "golden case file loaded");
    const int32_t im_end = tok.token_id("<|im_end|>");
    const int32_t image_pad = tok.token_id("<|image_pad|>");
    check(image_pad == cfg::PLE_IMAGE_TOKEN, "the PLE image token is <|image_pad|>");
    const std::vector<int32_t> nl = tok.encode("\n", false);
    // a stand-in for the server's VisionService: identity from the part's text, a 3 x 2 token grid
    const ImageResolver stub_images = [](const js::Value& part) {
        uint64_t h = 0xcbf29ce484222325ull;
        for (const char ch : js::dumps(part)) h = (h ^ static_cast<unsigned char>(ch)) * 0x100000001b3ull;
        return ImageInfo{h, 3, 2};
    };
    for (const js::Value& c : cases.arr) {
        const std::string name = c.str_or("name", "?");
        Effort effort = Effort::High;
        check(parse_effort(c.str_or("effort", ""), effort), name + ": effort");
        const js::Value* tools = c.get_nn("tools");
        RenderedPrompt p;
        try {
            p = render_chat(tok, *c.get("messages"), tools, effort, c.bool_or("preserve_thinking", true), &stub_images);
        } catch (const std::exception& e) {
            check(false, name + ": render threw: " + e.what());
            continue;
        }
        const std::string want = c.str_or("expected", "");
        const bool same = p.flat == want;
        check(same, name + ": text equals the Jinja2 rendering of the GGUF template");
        if (!same) show_diff(p.flat, want);
        check(p.images.empty() != c.bool_or("has_images", false), name + ": images found exactly in the image cases");
        // token form: data without control-token text tokenizes exactly like the flat string with parse_special
        if (!p.images.empty()) {
            // ... once every picture's cells are folded back into the template's single <|image_pad|>
            std::vector<int32_t> folded;
            bool cells_ok = true;
            size_t at = 0;
            for (const PromptImage& im : p.images) {
                folded.insert(folded.end(), p.tokens.begin() + static_cast<std::ptrdiff_t>(at), p.tokens.begin() + im.cell0);
                folded.push_back(image_pad);
                for (int32_t i = 0; i < im.n_cells(); ++i)
                    cells_ok = cells_ok && p.tokens[static_cast<size_t>(im.cell0 + i)] == StateCache::image_key(im.id, im.nx, im.ny, i);
                cells_ok = cells_ok && im.cell0 > 0 && p.tokens[static_cast<size_t>(im.cell0) - 1] == tok.token_id("<|vision_start|>") &&
                           p.tokens[static_cast<size_t>(im.end())] == tok.token_id("<|vision_end|>");
                at = static_cast<size_t>(im.end());
            }
            folded.insert(folded.end(), p.tokens.begin() + static_cast<std::ptrdiff_t>(at), p.tokens.end());
            check(folded == tok.encode(p.flat, true), name + ": tokens with each image folded to <|image_pad|> == encode(text, parse_special)");
            check(cells_ok, name + ": image cells are their keys, between <|vision_start|> and <|vision_end|>");
            check(p.images.size() == 4 && p.images[0].id == p.images[3].id && p.images[0].id != p.images[1].id && p.images[3].index == 3,
                  name + ": the same picture gets the same identity, in request order");
        } else if (!c.bool_or("data_has_specials", false)) {
            check(p.tokens == tok.encode(p.flat, true), name + ": tokens == encode(text, parse_special)");
        } else {
            check(p.tokens != tok.encode(p.flat, true), name + ": control-token text inside message data stays plain text");
            check(tok.decode(std::span<const int32_t>(p.tokens), true) == p.flat, name + ": tokens decode back to the text");
        }
        check(p.thinking == (effort != Effort::Off), name + ": generation starts inside <think> unless effort is off");
        // every message ends with <|im_end|> "\n" at its recorded boundary; boundaries ascend
        bool bounds = p.system_end > 0 && !p.msg_ends.empty() && nl.size() == 1;
        int32_t prev = 0;
        for (const int32_t e : p.msg_ends) {
            bounds = bounds && e > prev && e <= static_cast<int32_t>(p.tokens.size()) && e >= 2 && p.tokens[static_cast<size_t>(e) - 2] == im_end &&
                     p.tokens[static_cast<size_t>(e) - 1] == nl[0];
            prev = e;
        }
        check(bounds, name + ": message boundaries");
        // prefix property: the conversation minus its last message renders to a token prefix
        const js::Value& msgs = *c.get("messages");
        if (msgs.arr.size() >= 2 && msgs.arr.back().str_or("role", "") == "user" && c.bool_or("preserve_thinking", true)) {
            js::Value shorter = js::Value::array();
            shorter.arr.assign(msgs.arr.begin(), msgs.arr.end() - 1);
            const RenderedPrompt q = render_chat(tok, shorter, tools, effort, true, &stub_images);
            const size_t body = static_cast<size_t>(q.msg_ends.back());
            check(body <= p.tokens.size() && std::equal(q.tokens.begin(), q.tokens.begin() + static_cast<std::ptrdiff_t>(body), p.tokens.begin()),
                  name + ": a shorter conversation is a token prefix of its continuation");
            check(q.system_end == p.system_end, name + ": the system block does not depend on later messages");
        }
    }

    // request errors are BadRequest, not crashes
    const auto rejects = [&](const char* messages_json, const char* what) {
        bool bad = false;
        try {
            render_chat(tok, js::parse(messages_json), nullptr, Effort::High);
        } catch (const BadRequest&) {
            bad = true;
        } catch (const std::exception&) {
        }
        check(bad, std::string("rejected with BadRequest: ") + what);
    };
    rejects("[]", "empty messages");
    rejects("{}", "messages is not an array");
    rejects("[{\"content\": \"x\"}]", "message without role");
    rejects("[{\"role\": \"wizard\", \"content\": \"x\"}]", "unknown role");
    rejects("[{\"role\": \"user\", \"content\": [{\"type\": \"image_url\", \"image_url\": {\"url\": \"x\"}}]}]", "image content without a vision projector");
    rejects("[{\"role\": \"user\", \"content\": [{\"type\": \"video_url\", \"video_url\": {\"url\": \"x\"}}]}]", "video content");
    {
        // with a resolver: images in user / tool messages only, a resolver's refusal is the request's
        const auto with_images = [&](const char* messages_json, const ImageResolver& r) {
            try {
                render_chat(tok, js::parse(messages_json), nullptr, Effort::Off, true, &r);
            } catch (const BadRequest&) {
                return false;
            }
            return true;
        };
        const char* user_img = "[{\"role\": \"user\", \"content\": [{\"type\": \"image_url\", \"image_url\": {\"url\": \"x\"}}]}]";
        check(with_images(user_img, stub_images), "an image in a user message renders with a resolver");
        check(!with_images("[{\"role\": \"system\", \"content\": [{\"type\": \"image_url\", \"image_url\": {\"url\": \"x\"}}]}, {\"role\": \"user\", \"content\": \"hi\"}]", stub_images),
              "rejected with BadRequest: an image in a system message");
        check(!with_images("[{\"role\": \"user\", \"content\": \"hi\"}, {\"role\": \"assistant\", \"content\": [{\"type\": \"image\", \"image\": \"x\"}]}]", stub_images),
              "rejected with BadRequest: an image in an assistant message");
        check(!with_images(user_img, [](const js::Value&) -> ImageInfo { throw BadRequest("not a picture"); }), "a resolver's BadRequest is passed on");

        // two prompts share their tokens exactly up to the first picture that differs; a cut never lands inside a picture
        const auto render2 = [&](const char* second) {
            const std::string m = std::string("[{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"Look: \"}, "
                                              "{\"type\": \"image_url\", \"image_url\": {\"url\": \"A\"}}, {\"type\": \"text\", \"text\": \" then \"}, "
                                              "{\"type\": \"image_url\", \"image_url\": {\"url\": \"") + second + "\"}}]}]";
            return render_chat(tok, js::parse(m), nullptr, Effort::Off, true, &stub_images);
        };
        const RenderedPrompt a = render2("B"), b = render2("C");
        size_t lcp = 0;
        while (lcp < a.tokens.size() && lcp < b.tokens.size() && a.tokens[lcp] == b.tokens[lcp]) ++lcp;
        check(a.images.size() == 2 && b.images.size() == 2 && a.images[1].cell0 == b.images[1].cell0 && lcp == static_cast<size_t>(a.images[1].cell0),
              "prompts with different pictures part at the first cell of the picture that differs");
        const PromptImage& im = a.images[1];
        check(a.snap(im.cell0) == im.cell0 && a.snap(im.cell0 + 1) == im.cell0 && a.snap(im.end() - 1) == im.cell0 && a.snap(im.end()) == im.end() &&
                  a.snap(0) == 0,
              "snap moves a cut inside a picture back to its first cell");
        check(a.image_at(im.cell0) == &im && a.image_at(im.cell0 + 1) == nullptr && a.next_image(0) == a.images[0].cell0 &&
                  a.next_image(a.images[0].cell0 + 1) == im.cell0 && a.next_image(im.cell0 + 1) == static_cast<int32_t>(a.tokens.size()),
              "image_at / next_image");
    }
    rejects("[{\"role\": \"assistant\", \"tool_calls\": [{\"function\": {\"name\": \"f\", \"arguments\": \"{oops\"}}]}]", "tool arguments that are not JSON");

    Effort e = Effort::High;
    check(parse_effort("none", e) && e == Effort::Off && parse_effort("medium", e) && e == Effort::High && parse_effort("max", e) &&
              e == Effort::XHigh && parse_effort("low", e) && e == Effort::Low && !parse_effort("turbo", e),
          "effort synonyms");
}

// ---------------------------------------------------------------------------------------------
struct Parsed {
    std::string reasoning, content;
    std::vector<ToolCall> calls;
    bool utf8_ok = true;
};

bool valid_utf8(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const size_t n = c < 0x80 ? 1 : c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 0;
        if (n == 0 || i + n > s.size()) return false;
        for (size_t k = 1; k < n; ++k)
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return false;
        i += n;
    }
    return true;
}

Parsed run_parser(const Tokenizer& tok, const std::string& generated, bool thinking, const js::Value* tools) {
    OutputParser parser(tok, thinking, tools);
    Parsed out;
    const auto take = [&](Delta& d) {
        out.utf8_ok = out.utf8_ok && valid_utf8(d.reasoning) && valid_utf8(d.content);
        out.reasoning += d.reasoning;
        out.content += d.content;
        for (ToolCall& c : d.tool_calls) out.calls.push_back(std::move(c));
    };
    for (const int32_t t : tok.encode(generated, true)) {
        Delta d;
        parser.feed(t, d);
        take(d);
    }
    Delta d;
    parser.finish(d);
    take(d);
    return out;
}

void test_parser(const Tokenizer& tok) {
    std::printf("[parser]\n");
    const js::Value tools = js::parse(R"([{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {
        "filePath": {"type": "string"}, "limit": {"type": "number"}, "flags": {"type": "array"}, "note": {"type": ["string", "null"]}}}}}])");
    {
        const Parsed p = run_parser(tok, "\nLet me think.\nTwo lines.\n</think>\n\nHello, world!\n", true, nullptr);
        check(p.reasoning == "Let me think.\nTwo lines." && p.content == "Hello, world!" && p.calls.empty(), "reasoning / answer split, both trimmed");
    }
    {
        const Parsed p = run_parser(tok, "Just an answer.", false, nullptr);
        check(p.reasoning.empty() && p.content == "Just an answer.", "effort off: everything is answer text");
    }
    {
        const std::string text = "三进制权重 🚀 流过 DDR4，Zürich naïve — ok";
        const Parsed p = run_parser(tok, text + "</think>" + text, true, nullptr);
        check(p.utf8_ok && p.reasoning == text && p.content == text, "multi-byte characters never split across deltas");
    }
    {
        const Parsed p = run_parser(tok,
                                    "Need the file.</think>Reading it.\n\n<tool_call>\n<function=read>\n<parameter=filePath>\nC:\\src\\main.cpp\n</parameter>\n"
                                    "<parameter=limit>\n20\n</parameter>\n<parameter=flags>\n[\"a\", 2]\n</parameter>\n<parameter=note>\n123\n</parameter>\n"
                                    "</function>\n</tool_call>",
                                    true, &tools);
        check(p.reasoning == "Need the file." && p.content == "Reading it." && p.calls.size() == 1, "tool call after text");
        if (p.calls.size() == 1) {
            check(p.calls[0].name == "read" && p.calls[0].id.rfind("call_", 0) == 0, "tool call name and id");
            check(p.calls[0].arguments == R"({"filePath":"C:\\src\\main.cpp","limit":20,"flags":["a",2],"note":"123"})",
                  "arguments typed by the tool schema: " + p.calls[0].arguments);
        }
    }
    {
        const Parsed p = run_parser(tok,
                                    "<tool_call>\n<function=read>\n<parameter=filePath>\na.txt\n</parameter>\n</function>\n</tool_call>\n"
                                    "<tool_call>\n<function=write>\n<parameter=content>\nline 1\n</parameter> is not the end\nline 3\n\n</parameter>\n"
                                    "<parameter=count>\n7\n</parameter>\n</function>\n</tool_call>",
                                    false, &tools);
        check(p.content.empty() && p.calls.size() == 2, "two calls, the whitespace between them is not answer text");
        if (p.calls.size() == 2) {
            check(p.calls[0].id != p.calls[1].id, "distinct call ids");
            check(p.calls[1].arguments == R"({"content":"line 1\n</parameter> is not the end\nline 3\n","count":7})",
                  "multi-line value containing a closing tag; unknown tool: JSON-looking values are parsed: " + p.calls[1].arguments);
        }
    }
    {
        const Parsed p = run_parser(tok, "thinking<tool_call>\n{\"name\": \"read\", \"arguments\": {\"filePath\": \"x\"}}\n</tool_call>", true, &tools);
        check(p.reasoning == "thinking" && p.calls.size() == 1 && p.calls[0].arguments == R"({"filePath":"x"})",
              "a call straight out of the reasoning block, JSON form");
    }
    {
        // recovery: a bare "<KEY>" for a schema parameter that has no value yet opens that parameter
        const js::Value wtools = js::parse(R"([{"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}}}}}])");
        const Parsed p = run_parser(tok,
                                    "<tool_call>\n<function=write>\n<parameter=path>\nindex.html\n</parameter>\n<content>\n<html>\n<path>x</path>\n</html>\n"
                                    "</parameter>\n</function>\n</tool_call>",
                                    false, &wtools);
        check(p.calls.size() == 1 && p.calls[0].arguments == R"({"path":"index.html","content":"<html>\n<path>x</path>\n</html>"})",
              "bare <content> opener after </parameter> is recovered: " + (p.calls.empty() ? std::string("no call") : p.calls[0].arguments));
        const Parsed q = run_parser(tok, "<tool_call>\n<function=write>\n<path>\na.txt\n</path>\n<content>\nhi\n</content>\n</function>\n</tool_call>", false,
                                    &wtools);
        check(q.calls.size() == 1 && q.calls[0].arguments == R"({"path":"a.txt","content":"hi"})",
              "bare openers with matching bare closing tags: " + (q.calls.empty() ? std::string("no call") : q.calls[0].arguments));
        const Parsed r = run_parser(tok,
                                    "<tool_call>\n<function=write>\n<parameter=path>\nb.txt\n</parameter>\n<parameter=content>\n</parameter>\n<path>\n"
                                    "</parameter>\n</function>\n</tool_call>",
                                    false, &wtools);
        check(r.calls.size() == 1 && r.calls[0].arguments == R"({"path":"b.txt","content":"</parameter>\n<path>"})",
              "a bare tag for a parameter that already has a value is plain text: " + (r.calls.empty() ? std::string("no call") : r.calls[0].arguments));
    }
    {
        const Parsed p = run_parser(tok, "<tool_call>\n<function=read>\n<parameter=filePath>\nunfinished", false, &tools);
        check(p.calls.size() == 1 && p.calls[0].arguments == R"({"filePath":"unfinished"})", "a call cut off by the token limit is still delivered");
    }
    // a rendered assistant turn parses back to what was rendered
    {
        const js::Value msgs = js::parse(R"([{"role": "user", "content": "go"}, {"role": "assistant", "content": "On it.", "reasoning_content": "plan",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{\"filePath\": \"a b.txt\", \"limit\": 5}"}}]}])");
        const RenderedPrompt p = render_chat(tok, msgs, &tools, Effort::High);
        const std::string open = "<|im_start|>assistant\n<think>";
        const size_t b = p.flat.find(open, p.flat.find("<|im_start|>user"));
        const size_t e = p.flat.find("<|im_end|>", b);
        const Parsed back = run_parser(tok, p.flat.substr(b + open.size(), e - b - open.size()), true, &tools);
        check(back.reasoning == "plan" && back.content == "On it." && back.calls.size() == 1 && back.calls[0].name == "read" &&
                  back.calls[0].arguments == R"({"filePath":"a b.txt","limit":5})",
              "render -> parse round trip of an assistant turn");
    }
}

// ---------------------------------------------------------------------------------------------
void test_cache(const fs::path& tmp) {
    std::printf("[cache] %s\n", tmp.string().c_str());
    std::error_code ec;
    fs::remove_all(tmp, ec);
    const uint64_t hash = 0x5EEDF00Dull;
    StateCache st(256);
    const auto fill = [&](int32_t n, int32_t salt) {
        std::vector<int32_t> toks(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) toks[static_cast<size_t>(i)] = 1000 + (i * 7 + salt) % 5000;
        st.clear();
        std::memcpy(st.tokens(), toks.data(), toks.size() * sizeof(int32_t));
        st.gdn_state(3)[17] = static_cast<float>(salt) + 0.25f;
        st.set_n_past(n);
        return toks;
    };
    const std::vector<float> logits(static_cast<size_t>(cfg::N_VOCAB), 0.5f);

    uint64_t one = 0;
    {
        PrefixCache probe(tmp, uint64_t{1} << 40, hash);
        const std::vector<int32_t> a = fill(64, 1);
        probe.save(st, a, logits, PrefixCache::Kind::System);
        one = probe.stats().bytes;
        check(one > (uint64_t{32} << 20) && probe.stats().entries == 1, "a snapshot holds the recurrent state (tens of MiB)");
    }
    fs::remove_all(tmp, ec);

    // budget: two and a half snapshots
    const uint64_t budget = one * 5 / 2;
    std::vector<int32_t> a, b, c, d;
    {
        PrefixCache cache(tmp, budget, hash);
        a = fill(64, 1);
        cache.save(st, a, logits, PrefixCache::Kind::System);
        const uint64_t digest_a = st.digest();
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        b = fill(96, 2);
        cache.save(st, b, logits, PrefixCache::Kind::System);
        check(cache.stats().entries == 2 && cache.stats().evictions == 0, "two snapshots fit the budget");

        // prompt = a + tail: a is the longest matching prefix, b does not match
        std::vector<int32_t> prompt = a;
        prompt.insert(prompt.end(), {7, 8, 9});
        const PrefixCache::Entry* hit = cache.best_match(prompt, static_cast<int32_t>(prompt.size()));
        check(hit && hit->tokens == a, "best_match finds the stored prefix");
        check(cache.best_match(prompt, 63) == nullptr, "best_match honours the length limit");
        check(cache.contains(a) && !cache.contains(prompt), "contains is exact");

        st.clear();
        std::vector<float> lg;
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        cache.load(*hit, st, &lg);  // refreshes a: b is now the least recently used
        check(st.n_past() == 64 && st.digest() == digest_a && lg.size() == logits.size() && lg[5] == 0.5f, "load restores the state bit for bit, with its logits row");

        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        c = fill(80, 3);
        cache.save(st, c, logits, PrefixCache::Kind::System);
        check(cache.stats().entries == 2 && cache.stats().evictions == 1 && cache.stats().bytes <= budget, "over budget: one snapshot is evicted");
        check(cache.contains(a) && !cache.contains(b) && cache.contains(c), "the least recently used snapshot went, the refreshed one stayed");
    }
    {
        PrefixCache cache(tmp, budget, hash);  // a restart rebuilds the index from the token files
        check(cache.stats().entries == 2 && cache.contains(a) && cache.contains(c), "index rebuilt from disk after a restart");
        PrefixCache other(tmp, budget, hash + 1);
        check(other.stats().entries == 0, "another model's snapshots are ignored");

        // a conversation snapshot replaces the earlier point of the same conversation
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        d = fill(40, 4);
        cache.save(st, d, logits, PrefixCache::Kind::Conversation);
        std::vector<int32_t> d2 = fill(72, 4);
        check(std::equal(d.begin(), d.end(), d2.begin()), "test setup: d is a prefix of d2");
        cache.save(st, d2, logits, PrefixCache::Kind::Conversation);
        check(!cache.contains(d) && cache.contains(d2), "a longer conversation snapshot supersedes the shorter one");
        check(cache.stats().bytes <= budget, "still within the budget");

        // A best_match() pointer dies with the next save, which erases, evicts and appends index entries: the server
        // parks the conversation it leaves between choosing a snapshot and restoring it, and once restored whatever
        // entry had moved into the chosen one's slot (another conversation's state). The entry is refreshed before
        // the save and looked up again after it.
        std::vector<int32_t> prompt = d2;
        prompt.insert(prompt.end(), {7, 8, 9});
        const int32_t P = static_cast<int32_t>(prompt.size());
        const PrefixCache::Entry* hit = cache.best_match(prompt, P);
        check(hit && hit->tokens == d2 && cache.stats().entries == 2, "test setup: d2 is the match, next to one older snapshot");
        const std::string id = hit ? hit->id : std::string();
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        cache.refresh(id);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        const std::vector<int32_t> other_conv = fill(48, 5);
        cache.save(st, other_conv, logits, PrefixCache::Kind::Conversation);  // over budget: evicts the older snapshot
        check(cache.stats().entries == 2 && cache.contains(d2) && cache.contains(other_conv), "a refreshed entry is not the next save's victim");
        hit = cache.best_match(prompt, P);
        check(hit && hit->id == id && hit->tokens == d2, "looked up again after the save, the match is the same snapshot");
        st.clear();
        std::vector<float> lg;
        if (hit) cache.load(*hit, st, &lg);
        check(st.n_past() == 72 && std::equal(d2.begin(), d2.end(), st.tokens()), "and it restores its own conversation");

        // a snapshot file that does not hold its entry's tokens is refused and dropped, never restored
        const std::string other_id = PrefixCache::id_of(other_conv);
        fs::copy_file(tmp / (other_id + ".tfss"), tmp / (id + ".tfss"), fs::copy_options::overwrite_existing, ec);
        check(!ec, "test setup: d2's snapshot file replaced by another conversation's");
        bool refused = false;
        hit = cache.best_match(prompt, P);
        try {
            if (hit) cache.load(*hit, st, &lg);
        } catch (const std::exception&) {
            refused = true;
        }
        check(refused && !cache.contains(d2) && cache.best_match(prompt, P) == nullptr, "load refuses a snapshot that holds other tokens and drops the entry");

        size_t files = 0;
        for (const auto& de : fs::directory_iterator(tmp)) files += de.is_regular_file();
        check(files == cache.stats().entries * 2, "no stray files: one .tfss + one .tok per snapshot");
    }
    {
        PrefixCache off(tmp / "never-created", 0, hash);
        check(!off.enabled() && !fs::exists(tmp / "never-created"), "a zero budget disables the cache");
    }
    fs::remove_all(tmp, ec);

    // Branch points: two prompts that share a long opening and then part (system prompts that differ only at the end,
    // one document with two questions). The server saves a snapshot inside the shared opening while the second
    // prompt's prefill passes it; a third prompt with that opening starts there.
    {
        const auto put = [&](const std::vector<int32_t>& toks) {
            st.clear();
            std::memcpy(st.tokens(), toks.data(), toks.size() * sizeof(int32_t));
            st.set_n_past(static_cast<int32_t>(toks.size()));
        };
        const auto with_tail = [](std::vector<int32_t> head, size_t keep, int32_t tail_first, size_t tail_len) {
            head.resize(keep);
            for (size_t i = 0; i < tail_len; ++i) head.push_back(tail_first + static_cast<int32_t>(i));
            return head;
        };
        PrefixCache cache(tmp, uint64_t{1} << 40, hash);
        const std::vector<int32_t> first = fill(96, 7);  // tokens 1000 .. 5999
        cache.save(st, first, logits, PrefixCache::Kind::System);
        const std::vector<int32_t> second = with_tail(first, 70, 7000, 30);
        check(cache.branch_point(second) == 70, "branch_point: the length of the opening shared with an entry the prompt parts from");
        check(cache.branch_point(with_tail(first, 96, 7000, 10)) == 0, "branch_point: an entry that is a prefix of the prompt is not a branch");
        check(cache.branch_point(std::span<const int32_t>(first.data(), 50)) == 0, "branch_point: neither is an entry that continues the whole prompt");
        check(cache.branch_point(with_tail(first, 0, 7000, 40)) == 0, "branch_point: nothing shared");

        const std::vector<int32_t> point(second.begin(), second.begin() + 64);  // the grid point inside the shared opening
        put(point);
        cache.save(st, point, logits, PrefixCache::Kind::Branch);
        const std::vector<int32_t> third = with_tail(first, 66, 8000, 30);
        const PrefixCache::Entry* hit = cache.best_match(third, static_cast<int32_t>(third.size()));
        check(hit && hit->kind == PrefixCache::Kind::Branch && hit->tokens == point, "a third prompt with the same opening starts from the branch point");
        check(cache.branch_point(third) == 66, "branch_point looks at every entry (the longest shared opening wins)");

        // conversations that run through the branch point supersede each other, never the point
        const std::vector<int32_t> conv1 = with_tail(point, 64, 9000, 20), conv2 = with_tail(conv1, 84, 9500, 20);
        put(conv1);
        cache.save(st, conv1, logits, PrefixCache::Kind::Conversation);
        put(conv2);
        cache.save(st, conv2, logits, PrefixCache::Kind::Conversation);
        check(cache.contains(point) && !cache.contains(conv1) && cache.contains(conv2), "a conversation snapshot never replaces a branch point");
    }
    {
        PrefixCache cache(tmp, uint64_t{1} << 40, hash);
        size_t branches = 0;
        for (const PrefixCache::Entry& e : cache.entries()) branches += e.kind == PrefixCache::Kind::Branch && e.tokens.size() == 64;
        check(cache.stats().entries == 3 && branches == 1, "the branch point keeps its kind across a restart");
    }
    fs::remove_all(tmp, ec);

    // a sequence with pictures: the entry is its keys (StateCache::sequence_keys), and a restored snapshot must hold
    // those pictures, not merely the same token ids
    {
        PrefixCache cache(tmp, uint64_t{1} << 40, hash);
        const auto fill_image = [&](uint64_t id) {
            fill(40, 9);
            st.rewind_to(20);
            st.begin_image(4, 3, id);  // cells 20 .. 31
            for (int32_t i = 20; i < 32; ++i) st.tokens()[i] = cfg::PLE_IMAGE_TOKEN;
            st.set_n_past(40);
            std::vector<int32_t> keys;
            st.sequence_keys(keys);
            return keys;
        };
        const std::vector<int32_t> ka = fill_image(0xAAAAull);
        const uint64_t digest_a = st.digest();
        cache.save(st, ka, logits, PrefixCache::Kind::Conversation);
        const std::vector<int32_t> kb = fill_image(0xBBBBull);
        check(ka != kb && std::equal(ka.begin(), ka.begin() + 20, kb.begin()) && ka[20] != kb[20] && ka[32] == kb[32],
              "two pictures in the same place give different keys for their cells only");
        check(cache.best_match(ka, 40) != nullptr && cache.best_match(kb, 40) == nullptr && cache.branch_point(kb) == 20,
              "a prompt with another picture does not match the entry, and parts from it at the picture");
        st.clear();
        std::vector<float> lg;
        const PrefixCache::Entry* hit = cache.best_match(ka, 40);
        bool ok = false;
        if (hit) {
            cache.load(*hit, st, &lg);
            std::vector<int32_t> now;
            st.sequence_keys(now);
            ok = now == ka && st.images().size() == 1 && st.images()[0].id == 0xAAAAull && st.digest() == digest_a && st.pos_of(32).t == 24;
        }
        check(ok, "a snapshot with a picture restores the picture's cells, identity and positions");

        // an entry whose token file names another picture than its snapshot holds is refused and dropped
        const std::string id_b = PrefixCache::id_of(kb);
        fs::copy_file(tmp / (hit ? hit->id + ".tfss" : std::string("x")), tmp / (id_b + ".tfss"), ec);
        {
            std::ifstream in(tmp / (PrefixCache::id_of(ka) + ".tok"), std::ios::binary);
            std::string tokfile((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            const size_t body = tokfile.size() - kb.size() * sizeof(int32_t);
            std::memcpy(tokfile.data() + body, kb.data(), kb.size() * sizeof(int32_t));
            std::ofstream out(tmp / (id_b + ".tok"), std::ios::binary);
            out.write(tokfile.data(), static_cast<std::streamsize>(tokfile.size()));
        }
        PrefixCache again(tmp, uint64_t{1} << 40, hash);
        const PrefixCache::Entry* forged = again.best_match(kb, 40);
        bool refused = false;
        if (forged) {
            try {
                again.load(*forged, st, &lg);
            } catch (const std::exception&) {
                refused = true;
            }
        }
        check(forged != nullptr && refused && again.best_match(kb, 40) == nullptr, "a snapshot holding another picture than its entry names is refused");
    }
    fs::remove_all(tmp, ec);
}

// ---------------------------------------------------------------------------------------------
void test_base64() {
    std::printf("[base64]\n");
    std::vector<uint8_t> out;
    check(base64_decode("aGVsbG8=", out) && std::string(out.begin(), out.end()) == "hello", "padded");
    check(base64_decode("aGVsbG8", out) && std::string(out.begin(), out.end()) == "hello", "unpadded");
    check(base64_decode("aGVs\r\nbG8g d29y\tbGQ=", out) && std::string(out.begin(), out.end()) == "hello world", "whitespace is skipped");
    const uint8_t raw[5] = {0xFB, 0xFF, 0xFE, 0x00, 0x7F};
    check(base64_decode("+//+AH8=", out) && out == std::vector<uint8_t>(raw, raw + 5), "standard alphabet");
    check(base64_decode("-__-AH8", out) && out == std::vector<uint8_t>(raw, raw + 5), "URL-safe alphabet");
    check(base64_decode("", out) && out.empty(), "empty");
    check(!base64_decode("aGVs*G8=", out) && !base64_decode("data:image/png;base64,AAAA", out), "anything else is refused");
}

// ---------------------------------------------------------------------------------------------
void test_sampler() {
    std::printf("[sampler]\n");
    const SamplerParams gguf;  // 1.0 / 0.95 / 20: the GGUF's general.sampling.* values
    {
        const SamplingDefaults d = make_sampling_defaults(gguf, -1, -1, -1);
        check(d.of(Effort::Low).temp == kThinkingTemp && d.of(Effort::High).temp == kThinkingTemp && d.of(Effort::XHigh).temp == kThinkingTemp &&
                  d.thinking.top_p == 0.95 && d.thinking.top_k == 20,
              "thinking efforts: the lowered temperature with the GGUF's top-p / top-k");
        check(d.of(Effort::Off).temp == kOffTemp && d.off.top_p == kOffTopP && d.off.top_k == 20, "effort off: the non-thinking temperature / top-p");
        check(kThinkingTemp < gguf.temp && kOffTemp < gguf.temp, "neither default samples at the base model's temperature 1");
        const SamplingDefaults o = make_sampling_defaults(gguf, 0.0, 0.5, 5);
        check(o.thinking.temp == 0.0 && o.off.temp == 0.0 && o.thinking.top_p == 0.5 && o.off.top_p == 0.5 && o.thinking.top_k == 5 && o.off.top_k == 5,
              "operator values replace the default of every effort");
        const SamplingDefaults t = make_sampling_defaults(gguf, 0.3, -1, -1);
        check(t.thinking.temp == 0.3 && t.off.temp == 0.3 && t.thinking.top_p == 0.95 && t.off.top_p == kOffTopP, "an operator temperature leaves the other defaults");
    }

    // two tokens hold the mass: p(42) = 0.9, p(7) = 0.1
    std::vector<float> lg(1000, -40.0f);
    lg[42] = std::log(0.9f);
    lg[7] = std::log(0.1f);
    const auto share_of_7 = [&](const SamplerParams& p, uint64_t seed, int n) {
        Sampler s(p, seed);
        int hits = 0;
        for (int i = 0; i < n; ++i) {
            const int32_t t = s.pick(lg);
            if (t != 42 && t != 7) return -1.0;
            hits += t == 7;
        }
        return static_cast<double>(hits) / n;
    };
    SamplerParams p;
    p.top_p = 1.0;
    p.temp = 0.0;
    check(share_of_7(p, 1, 200) == 0.0 && Sampler(p, 1).pick(lg) == spec::argmax(lg), "temperature 0 is the argmax");
    p.temp = 1.0;
    const double f1 = share_of_7(p, 1, 20000);
    check(f1 > 0.09 && f1 < 0.11, "temperature 1 samples the model's distribution (10 % -> " + std::to_string(f1) + ")");
    p.temp = 0.5;  // 0.1^2 / (0.9^2 + 0.1^2) = 1.22 %
    const double f05 = share_of_7(p, 1, 20000);
    check(f05 > 0.008 && f05 < 0.017, "temperature 0.5 sharpens it (1.22 % -> " + std::to_string(f05) + ")");
    p.temp = 1.0;
    p.top_p = 0.8;
    check(share_of_7(p, 1, 2000) == 0.0, "top-p keeps the smallest head that reaches the mass");
    p.top_p = 1.0;
    p.top_k = 1;
    check(share_of_7(p, 1, 2000) == 0.0, "top-k 1 keeps the best token only");
    p.top_k = 20;
    {
        Sampler a(p, 7), b(p, 7), c(p, 8);
        bool same = true, differs = false;
        for (int i = 0; i < 400; ++i) {
            const int32_t ta = a.pick(lg);
            same &= ta == b.pick(lg);
            differs |= ta != c.pick(lg);
        }
        check(same && differs, "a seed fixes the token sequence, another seed gives another one");
    }

    // penalties over the generated tokens: logits 5 -> 1.0, 9 -> 0.5, greedy
    std::vector<float> two(1000, -40.0f);
    two[5] = 1.0f;
    two[9] = 0.5f;
    SamplerParams g;
    g.temp = 0.0;
    {
        Sampler s(g, 1);
        s.accept(5);
        s.accept(5);
        check(s.pick(two) == 5, "without a penalty accept() changes nothing");
    }
    {
        g.presence_penalty = 1.0;
        Sampler s(g, 1);
        check(s.pick(two) == 5, "presence penalty: nothing generated yet, nothing lowered");
        s.accept(5);  // 5 -> 0.0
        check(s.pick(two) == 9, "presence penalty lowers a generated token once");
        s.accept(9);  // 9 -> -0.5
        check(s.pick(two) == 5, "presence penalty applies to every generated token");
        s.accept(5);  // still 0.0: presence does not count occurrences
        check(s.pick(two) == 5, "presence penalty does not grow with the count");
        g.presence_penalty = 0.0;
    }
    {
        g.frequency_penalty = 0.3;
        Sampler s(g, 1);
        s.accept(5);  // 5 -> 0.7
        check(s.pick(two) == 5, "frequency penalty: one occurrence, 0.3 off");
        s.accept(5);  // 5 -> 0.4
        check(s.pick(two) == 9, "frequency penalty grows with the count");
        g.frequency_penalty = 0.0;
    }
    {
        g.presence_penalty = 2.0;
        std::vector<uint8_t> exempt(1000, 0);
        exempt[5] = 1;
        Sampler s(g, 1, &exempt);
        s.accept(5);
        check(s.pick(two) == 5, "an exempt token is never penalized");
        g.presence_penalty = 0.0;
    }
    {
        // sampling: p(42) = 0.9, p(7) = 0.1; a presence penalty of ln 9 on 42 makes them equal
        SamplerParams q;
        q.top_p = 1.0;
        q.presence_penalty = std::log(9.0);
        Sampler s(q, 3);
        s.accept(42);
        int hits = 0;
        for (int i = 0; i < 20000; ++i) hits += s.pick(lg) == 7;
        check(hits > 9600 && hits < 10400, "a penalty shifts the sampled distribution (50 % -> " + std::to_string(hits / 200.0) + " %)");
    }
}

// The penalty exemption is "not a normal vocabulary token": the template's control and tag tokens must be in it.
void test_penalty_exempt(const Tokenizer& tok) {
    bool ok = true;
    for (const char* name : {"<|im_end|>", "<|im_start|>", "<think>", "</think>", "<tool_call>", "</tool_call>"}) {
        const int32_t id = tok.token_id(name);
        if (id < 0 || tok.token_type(id) == 1) {
            ok = false;
            std::printf("  %s: id %d is a normal token\n", name, id);
        }
    }
    const std::vector<int32_t> word = tok.encode("penalty", false);
    check(ok && !word.empty() && tok.token_type(word[0]) == 1, "control and tag tokens are not normal vocabulary tokens, text tokens are");
}

// ---------------------------------------------------------------------------------------------
void test_loop_guard(const Tokenizer& tok) {
    std::printf("[loop]\n");
    const auto cyc = [](int32_t first, int period, int i) { return first + i % period; };  // token i of a block repeated for ever
    {
        LoopDetector d;
        for (int i = 0; i < 30; ++i) d.push(cyc(100, 3, i));
        check(d.circling(30) == 3 && d.covered(3) == 30, "a block of 3 tokens written 10 times: 30 tokens of repetition");
        check(d.circling(31) == 0, "not circling before the token count is reached");
        check(d.circling(12, 11) == 0 && d.circling(12, 10) == 3, "nor before the repeat count is");
        d.push(999);
        check(d.circling(4) == 0, "one different token ends the run");
    }
    {
        LoopDetector d;
        for (int i = 0; i < 100; ++i) d.push(7);
        check(d.circling(64) == 1 && d.covered(1) == 100, "one token over and over is a block of 1");
    }
    {
        LoopDetector d;  // a block of 40 tokens: three copies are 120 tokens but only 3 repeats
        for (int i = 0; i < 120; ++i) d.push(cyc(500, 40, i));
        check(d.circling(64) == 0, "three repeats are not a loop yet");
        for (int i = 120; i < 160; ++i) d.push(cyc(500, 40, i));
        check(d.circling(64) == 40, "the fourth repeat is");
    }
    {
        LoopDetector d;  // every round differs in one token (a counter): never an exact repeat
        bool any = false;
        for (int i = 0; i < 400; ++i) {
            for (const int32_t t : {11, 12, 1000 + i, 13}) {
                d.push(t);
                any |= d.circling(16) != 0;
            }
        }
        check(!any, "rounds that differ in one token are not an exact repeat");
        LoopDetector small(8);
        for (int i = 0; i < 90; ++i) small.push(cyc(100, 9, i));
        check(small.circling(16) == 0, "a block longer than the detector's longest period is not recognized");
    }

    const int32_t close = tok.token_id("</think>"), tool = tok.token_id("<tool_call>");
    check(close >= 0 && tool >= 0 && close != tool, "the tokenizer has </think> and <tool_call>");
    // tokens until the guard acts on a 10-token block repeated without end (after `lead` unrelated tokens)
    const auto run = [&](LoopGuard& g, int lead, LoopAction& act) {
        for (int i = 0; i < lead; ++i) check(g.push(3000 + i) == LoopAction::None, "unrelated tokens do nothing");
        int n = 0;
        for (act = LoopAction::None; act == LoopAction::None && n < 5000; ++n) act = g.push(cyc(4000, 10, n));
        return n;
    };
    LoopAction act = LoopAction::None;
    {
        LoopGuard g(64, false, close, tool);
        const int n = run(g, 20, act);
        check(act == LoopAction::Stop && n == 64 && g.period() == 10 && g.covered() == 64, "answer: ends at N tokens of repetition, not before (" + std::to_string(n) + ")");
    }
    {
        LoopGuard g(256, true, close, tool);
        check(g.reasoning_tokens() == 64 && g.close_token() == close, "reasoning: a quarter of the answer's N");
        int n = run(g, 20, act);
        check(act == LoopAction::Inject && n == 64 && !g.copied(), "reasoning: the block is closed, the response is not ended (" + std::to_string(n) + ")");
        check(g.injection() == std::vector<int32_t>{close}, "with </think> alone");
        check(g.push(close) == LoopAction::None, "the forced </think> is taken like the model's own");
        n = run(g, 0, act);
        check(act == LoopAction::Stop && n == 256, "the answer after it is judged by the answer's N (" + std::to_string(n) + ")");
    }
    {
        LoopGuard g(256, true, close, tool);
        for (int i = 0; i < 40; ++i) check(g.push(cyc(4000, 10, i)) == LoopAction::None, "short repetition in the reasoning passes");
        check(g.push(close) == LoopAction::None, "the model closes its reasoning itself");
        const int n = run(g, 0, act);
        check(act == LoopAction::Stop && n == 256, "the answer starts clean: repetition before </think> does not count (" + std::to_string(n) + ")");
    }
    {
        LoopGuard g(256, true, close, tool);
        check(g.push(tool) == LoopAction::None, "a tool call straight out of the reasoning block");
        const int n = run(g, 0, act);
        check(act == LoopAction::Stop && n == 256, "is judged as answer (" + std::to_string(n) + ")");
    }
    {
        // across turns: the previous turn's reasoning (tokens 8000..8099), copied word for word
        std::vector<int32_t> prev;
        for (int i = 0; i < 100; ++i) prev.push_back(8000 + i);
        prev.push_back(-1);
        for (int i = 0; i < 30; ++i) prev.push_back(9000 + i);
        LoopGuard g(kLoopAnswerTokens, true, close, tool);
        g.set_previous_turns(prev, {7101, 7102});
        for (int i = 0; i < 10; ++i) check(g.push(3000 + i) == LoopAction::None, "own reasoning first");
        int n = 0;
        for (act = LoopAction::None; act == LoopAction::None && n < 100; ++n) act = g.push(8000 + n);
        check(act == LoopAction::Inject && n == kCopyTokens && g.copied() && g.covered() == kCopyTokens,
              "a reasoning that copies a previous turn is closed at kCopyTokens tokens (" + std::to_string(n) + ")");
        check(g.injection() == std::vector<int32_t>{7101, 7102, close}, "with the note, then </think>");
        check(g.push(7101) == LoopAction::None && g.push(7102) == LoopAction::None && g.push(close) == LoopAction::None, "the note and </think> are taken");
        bool again = true;
        for (int i = 0; i < 100; ++i) again &= g.push(8000 + i) == LoopAction::None;
        check(again, "the answer after it may repeat the previous turn (the agent decides)");
        LoopGuard short_copy(kLoopAnswerTokens, true, close, tool);
        short_copy.set_previous_turns(prev, {7101});
        bool quiet = true;
        for (int i = 0; i < kCopyTokens - 1; ++i) quiet &= short_copy.push(8000 + i) == LoopAction::None;
        check(quiet, "a shorter quote of a previous turn passes");
        LoopGuard answer(kLoopAnswerTokens, false, close, tool);
        answer.set_previous_turns(prev, {7101});
        quiet = true;
        for (int i = 0; i < 100; ++i) quiet &= answer.push(8000 + i) == LoopAction::None;
        check(quiet, "outside the reasoning a previous turn may be repeated (code written again, a tool call retried)");
        LoopGuard off(0, true, close, tool);
        off.set_previous_turns(prev, {7101});
        quiet = true;
        for (int i = 0; i < 100; ++i) quiet &= off.push(8000 + i) == LoopAction::None;
        check(quiet, "loop_guard 0 turns the copy check off too");
    }
    {
        LoopGuard off(0, true, close, tool), low(8, false, close, tool), dflt(kLoopAnswerTokens, false, close, tool);
        const int n = run(off, 0, act);
        check(!off.enabled() && act == LoopAction::None && n == 5000, "0 turns the guard off");
        check(low.answer_tokens() == kLoopMinTokens, "an N below the minimum is raised to it");
        // legitimate repetition under the default: 16 identical rows of a 16 x 16 zero matrix, 35 tokens each
        bool quiet = true;
        for (int i = 0; i < 16 * 35; ++i) quiet &= dflt.push(cyc(6000, 35, i)) == LoopAction::None;
        check(quiet, "the default lets 560 tokens of exact repetition pass");
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string model = TRITFABRIC_MODEL_GGUF, cases = TRITFABRIC_CHAT_CASES, tmp = TRITFABRIC_TEST_TMP, only;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--model") model = argv[i + 1];
        else if (a == "--cases") cases = argv[i + 1];
        else if (a == "--tmp") tmp = argv[i + 1];
        else if (a == "--only") only = argv[i + 1];
        else {
            std::fprintf(stderr, "usage: test_server_chat [--model <gguf>] [--cases <json>] [--tmp <dir>] [--only json|template|parser|cache|sampler|loop]\n");
            return 2;
        }
    }
    try {
        if (only.empty() || only == "json") test_json();
        if (only.empty() || only == "json") test_base64();
        if (only.empty() || only == "template" || only == "parser" || only == "sampler" || only == "loop") {
            const GgufFile gguf(model);
            const Tokenizer tok(gguf);
            if (only.empty() || only == "template") test_template(tok, cases);
            if (only.empty() || only == "parser") test_parser(tok);
            if (only.empty() || only == "sampler") test_penalty_exempt(tok);
            if (only.empty() || only == "loop") test_loop_guard(tok);
        }
        if (only.empty() || only == "cache") test_cache(tmp);
        if (only.empty() || only == "sampler") test_sampler();
    } catch (const std::exception& e) {
        std::printf("EXCEPTION: %s\n", e.what());
        return 1;
    }
    std::printf("%s: %d checks, %d failed\n", g_fail ? "FAILED" : "PASSED", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
