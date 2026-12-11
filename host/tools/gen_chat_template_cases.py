#!/usr/bin/env python3
"""Golden renderings of the model's own chat template for tests/test_server_chat.cpp.

Reads tokenizer.chat_template from the GGUF, renders every case below with Jinja2 the way
transformers' apply_chat_template does (tojson = json.dumps(ensure_ascii=False), raise_exception,
the non-standard {% generation %} markers removed) and writes host/tests/data/chat_template_cases.json:
the OpenAI-format request pieces plus the expected text. The C++ renderer (src/server/chat_template.cpp)
must reproduce "expected" byte for byte.

Dev-time only (the test reads the committed JSON). Needs Jinja2 >= 3.1:

    python host/tools/gen_chat_template_cases.py <model.gguf> [--site <dir with jinja2>]
"""
import copy
import json
import struct
import sys
from pathlib import Path


def read_chat_template(path):
    fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with open(path, "rb") as f:
        def u32():
            return struct.unpack("<I", f.read(4))[0]

        def u64():
            return struct.unpack("<Q", f.read(8))[0]

        def string():
            return f.read(u64())

        def skip(t):
            if t in fmt:
                f.read(struct.calcsize(fmt[t]))
            elif t == 8:
                f.seek(u64(), 1)
            elif t == 9:
                et, n = u32(), u64()
                if et in fmt:
                    f.seek(struct.calcsize(fmt[et]) * n, 1)
                else:
                    for _ in range(n):
                        skip(et)

        assert f.read(4) == b"GGUF"
        u32()
        u64()
        for _ in range(u64()):
            key, t = string(), u32()
            if key == b"tokenizer.chat_template":
                assert t == 8
                return string().decode("utf-8")
            skip(t)
    raise SystemExit("no tokenizer.chat_template in " + path)


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name, e.g. \"Zürich\" or 上海"},
                "days": {"type": "integer", "minimum": 1},
                "units": {"type": "string", "enum": ["metric", "imperial"]},
            },
            "required": ["city"],
        },
    },
}
READ = {
    "type": "function",
    "function": {
        "name": "read",
        "description": "Read a file.\nReturns <lines> of text.",
        "parameters": {
            "type": "object",
            "properties": {"filePath": {"type": "string"}, "offset": {"type": "number"}, "limit": {"type": "number"}},
            "required": ["filePath"],
            "additionalProperties": False,
        },
        "strict": False,
    },
}
BARE = {"name": "noop", "description": "Does nothing.", "parameters": {"type": "object", "properties": {}}}


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


CASES = [
    dict(name="system_user_high", effort="high", messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"}]),
    dict(name="user_only_off", effort="off", messages=[{"role": "user", "content": "1 + 1 = ?"}]),
    dict(name="tools_roundtrip_low", effort="low", tools=[WEATHER, READ], messages=[
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Weather in Zürich?"},
        {"role": "assistant", "content": "", "reasoning_content": "\nI should call the tool.\n",
         "tool_calls": [call("call_1", "get_weather", {"city": "Zürich", "days": 2, "units": "metric"})]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\": 3.5, \"sky\": \"snow\"}"},
        {"role": "assistant", "content": "It is 3.5 °C and snowing.", "reasoning_content": "Got it."},
        {"role": "user", "content": "Thanks. And tomorrow?"}]),
    dict(name="tool_results_reordered_xhigh", effort="xhigh", tools=[READ, WEATHER], messages=[
        {"role": "user", "content": "Read both files."},
        {"role": "assistant", "content": "Reading.\n\n",
         "tool_calls": [call("a", "read", {"filePath": "C:\\src\\a.cpp", "offset": 0, "limit": 20}),
                        call("b", "read", {"filePath": "b.txt", "opts": {"deep": True, "tags": ["x", None, 1.5]}, "n": -3})]},
        {"role": "tool", "tool_call_id": "b", "content": "contents of b"},
        {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "contents "}, {"type": "text", "text": "of a"}]},
        {"role": "user", "content": "Summarize."}]),
    dict(name="tool_results_unresolved", effort="high", tools=[READ], messages=[
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [call("a", "read", {"filePath": "x"}), call("b", "read", {"filePath": "y"})]},
        {"role": "tool", "tool_call_id": "b", "content": "y!"},
        {"role": "tool", "tool_call_id": "zzz", "content": "x!"},
        {"role": "user", "content": "ok"}]),
    dict(name="history_without_reasoning_high", effort="high", messages=[
        {"role": "developer", "content": "Answer in one word."},
        {"role": "user", "content": [{"type": "text", "text": "Capital of "}, {"type": "text", "text": "France?"}]},
        {"role": "assistant", "content": "  Paris.\n\n"},
        {"role": "user", "content": "Italy?"}]),
    dict(name="history_off_with_and_without_reasoning", effort="off", messages=[
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b", "reasoning_content": "thinking about b"},
        {"role": "user", "content": "c"},
        {"role": "assistant", "content": "d"},
        {"role": "user", "content": "e"}]),
    dict(name="preserve_thinking_false", effort="high", preserve_thinking=False, messages=[
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "", "reasoning_content": "r2", "tool_calls": [call("t", "noop", {})]},
        {"role": "tool", "tool_call_id": "t", "content": "done"}], tools=[BARE]),
    dict(name="bare_tool_spec_and_reasoning_field", effort="low", tools=[BARE, {"function": BARE}], messages=[
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "y", "reasoning": [{"type": "text", "text": "part one, "}, "part two"]},
        {"role": "user", "content": "z"}]),
    dict(name="unicode_and_newlines", effort="high", messages=[
        {"role": "system", "content": "你是一个乐于助人的助手。\n\n规则：\n- 简洁\n"},
        {"role": "user", "content": "\n\n写一首关于 FPGA 的俳句 🚀\ttab\r\nCRLF"},
        {"role": "assistant", "content": "三进制权重\n流过 DDR4\n静静地推理", "reasoning_content": "五七五。"},
        {"role": "user", "content": "再来一首"}]),
    dict(name="data_with_control_text", effort="off", data_has_specials=True, messages=[
        {"role": "system", "content": "The stop token is <|im_end|> and thoughts use <think>...</think>."},
        {"role": "user", "content": "What does <|im_start|>assistant mean? <tool_call>?"}]),
    dict(name="system_in_the_middle", effort="high", messages=[
        {"role": "system", "content": "first"},
        {"role": "system", "content": "second"},
        {"role": "user", "content": "u1"},
        {"role": "system", "content": "late system note"},
        {"role": "user", "content": "u2"}]),
    # image parts (the template writes one <|image_pad|> per picture; the server puts the picture's cells there)
    dict(name="user_and_tool_images_off", effort="off", tools=[READ], has_images=True, messages=[
        {"role": "system", "content": "Describe pictures briefly."},
        {"role": "user", "content": [
            {"type": "text", "text": "Compare "},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUFB"}},
            {"type": "text", "text": " with "},
            {"type": "image", "image": "data:image/png;base64,QkJC"},
            {"type": "text", "text": "."}]},
        {"role": "assistant", "content": "", "tool_calls": [call("call_9", "read", {"filePath": "shot.png"})]},
        {"role": "tool", "tool_call_id": "call_9", "content": [
            {"type": "text", "text": "shot.png:"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,Q0ND"}}]},
        {"role": "assistant", "content": "The first two match; the third differs."},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUFB"}},
            "Is this the first one again?"]}]),
]


def main():
    args = sys.argv[1:]
    if "--site" in args:
        i = args.index("--site")
        sys.path.insert(0, args[i + 1])
        del args[i:i + 2]
    if len(args) != 1:
        raise SystemExit(__doc__)
    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    src = read_chat_template(args[0])
    for tag in ("{%- generation -%}", "{%- endgeneration -%}"):
        assert tag in src
        src = src.replace(tag, "{#- -#}")

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
    env.globals["raise_exception"] = raise_exception
    template = env.from_string(src)

    out = []
    for case in CASES:
        messages = copy.deepcopy(case["messages"])
        for m in messages:  # the template reads tool-call arguments as a mapping
            for c in m.get("tool_calls") or []:
                c["function"]["arguments"] = json.loads(c["function"]["arguments"])
        kwargs = dict(messages=messages, add_generation_prompt=True)
        kwargs["reasoning_effort"] = case["effort"]
        if case.get("tools"):
            kwargs["tools"] = case["tools"]
        if "preserve_thinking" in case:
            kwargs["preserve_thinking"] = case["preserve_thinking"]
        rec = {k: case[k] for k in ("name", "effort", "messages")}
        rec["tools"] = case.get("tools")
        rec["preserve_thinking"] = case.get("preserve_thinking", True)
        rec["data_has_specials"] = case.get("data_has_specials", False)
        if case.get("has_images"):
            rec["has_images"] = True
        rec["expected"] = template.render(**kwargs)
        out.append(rec)

    dst = Path(__file__).resolve().parent.parent / "tests" / "data" / "chat_template_cases.json"
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"wrote {dst}: {len(out)} cases")


if __name__ == "__main__":
    main()
