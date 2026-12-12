#!/usr/bin/env python3
"""Standard-benchmark quality of a served model through an OpenAI-compatible chat API (stdlib only).

Built to compare, on the same items and with the same requests, the served ternary model on TritFabric, the same
GGUF on the llama.cpp oracle, and a K-quant of the base model on upstream llama.cpp. Tasks:

  bfcl       Berkeley Function Calling Leaderboard v4, single-turn AST categories (simple_python, multiple, parallel,
             parallel_multiple, irrelevance, live_simple, live_multiple), sent as OpenAI ``tools``; graded with a port
             of BFCL's ``ast_checker`` (Python path); irrelevance passes when the response makes no call.
  humaneval  HumanEval+ (EvalPlus v0.1.10): the model writes the function, which is run against the base + plus inputs
             and compared with the canonical solution's outputs (EvalPlus's comparison rules and ``find_zero`` oracle).
  ifeval     IFEval (google-research); graded with the official ``instructions.py`` loaded behind stdlib shims for
             absl / nltk / langdetect / immutabledict. Prompts with ``language:response_language`` are not sampled
             (needs a language identifier). Headline: prompt-level strict.
  gsm8k      GSM8K test, zero-shot, "Answer: <number>" on the last line (simple-evals style).
  mmlupro    MMLU-Pro test (TIGER-Lab), zero-shot CoT, "Answer: <letter>" (simple-evals style).

Subcommands:

  prepare  download the pinned sources into --data-dir and draw the item lists (fixed seed, stratified) into
           benchmarks/quality_bench_items.json (committed: the item ids are the benchmark definition).
  run      send every item of the chosen tasks to --base-url, one request at a time, streamed. Records go to
           <out>/<label>/<task>.jsonl, one JSON object per item (raw reasoning, answer, tool calls, finish, timing);
           a run resumes where it stopped.
  grade    grade the records of one or more labels (code runs in a throwaway directory under <out>/sandbox).
  report   accuracy with Wilson 95 % intervals, truncation / loop-abort rates, tokens per answer; --pair A B adds
           the paired comparison (exact McNemar) and the share of identical answers.

Request protocol: every request carries ``chat_template_kwargs.reasoning_effort`` and the same explicit sampling
fields on every server (temperature / top_p / top_k, min_p 0, no penalties), so llama-server's own defaults (GGUF
sampling, min_p 0.05) never apply. Each item gets its own seed (hash of task, item id and --seed-base): one seed
for every item would correlate the items. ``--greedy`` sends temperature 0.

Loop handling: a compressed model sometimes circles in paraphrase that an exact-repeat guard does not see. The
client watches the stream: for every --check-chars (1,500) new characters of reasoning + answer it measures how
many compressed bytes the new chunk adds to zlib after the preceding 30,000 characters (``novelty``: 0.11-0.45 for
prose and code, ~0.01 for a block written over and over). Below --loop-ratio (0.05) for --loop-checks (3) chunks in
a row, the client disconnects (the server stops the work) and the item is recorded as ``finish: loop_abort`` (graded
wrong). A loop that rewords itself enough to stay above the ratio runs into --max-tokens instead.
Hard limits: --max-tokens, --max-seconds per request, --stall-seconds without a byte. Every aborted response is kept
in full for audit.
"""
from __future__ import annotations

import argparse
import ast
import copy
import gzip
import hashlib
import http.client
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import types
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "runs" / "quality-bench" / "data"
DEFAULT_OUT = ROOT / "runs" / "quality-bench"
ITEMS_FILE = ROOT / "benchmarks" / "quality_bench_items.json"

# Pinned sources (commit SHAs / release tags of 2026-12-11).
GORILLA = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
GOOGLE_RESEARCH = "4f8b1d34ffe4f6440b4ed5a14af16b22699e8546"
GSM8K_SHA = "3101c7d5072418e28b9008a6636bde82a006892c"
MMLU_PRO_REV = "main"
BFCL_CATS = ["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance", "live_simple",
             "live_multiple"]
SOURCES = {
    **{"BFCL_v4_%s.json" % c: "https://raw.githubusercontent.com/ShishirPatil/gorilla/%s/berkeley-function-call-"
       "leaderboard/bfcl_eval/data/BFCL_v4_%s.json" % (GORILLA, c) for c in BFCL_CATS},
    **{"ans_BFCL_v4_%s.json" % c: "https://raw.githubusercontent.com/ShishirPatil/gorilla/%s/berkeley-function-call-"
       "leaderboard/bfcl_eval/data/possible_answer/BFCL_v4_%s.json" % (GORILLA, c) for c in BFCL_CATS
       if c != "irrelevance"},
    "HumanEvalPlus.jsonl.gz":
        "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz",
    "ifeval.jsonl": "https://raw.githubusercontent.com/google-research/google-research/%s/instruction_following_eval/"
                    "data/input_data.jsonl" % GOOGLE_RESEARCH,
    **{"ifeval_%s.py" % m: "https://raw.githubusercontent.com/google-research/google-research/%s/"
       "instruction_following_eval/%s.py" % (GOOGLE_RESEARCH, m)
       for m in ("instructions", "instructions_util", "instructions_registry")},
    "gsm8k_test.jsonl": "https://raw.githubusercontent.com/openai/grade-school-math/%s/grade_school_math/data/"
                        "test.jsonl" % GSM8K_SHA,
}
TASKS = ["bfcl", "humaneval", "ifeval", "gsm8k", "mmlupro"]
LETTERS = "ABCDEFGHIJ"


# ----------------------------------------------------------------------------------------------------------------
# data

def _get(url: str, timeout: float = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "tritfabric-quality-bench"})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503) or attempt == 7:
                raise
            time.sleep(5 * 2 ** attempt)
    raise RuntimeError(url)


def cmd_prepare(a) -> None:
    data = Path(a.data_dir)
    data.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        p = data / name
        if not p.exists():
            print("fetch", name, flush=True)
            p.write_bytes(_get(url))
    mp = data / "mmlupro_test.jsonl"
    if not mp.exists():
        rows, off = [], 0
        while True:
            u = ("https://datasets-server.huggingface.co/rows?dataset=TIGER-Lab%2FMMLU-Pro&config=default&split=test"
                 "&offset={}&length=100".format(off))
            d = json.loads(_get(u))
            batch = [r["row"] for r in d["rows"]]
            rows += batch
            off += len(batch)
            print("mmlu-pro rows", off, "/", d.get("num_rows_total"), flush=True)
            if not batch or off >= d.get("num_rows_total", 0):
                break
        with open(mp, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # draw the items
    rng = random.Random(a.seed)
    items: dict = {"seed": a.seed, "sources": {k: v for k, v in SOURCES.items()},
                   "mmlupro": "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro (datasets-server rows, test split)",
                   "tasks": {}}
    n = a.n
    # bfcl: equal share per category
    per = max(1, n["bfcl"] // len(BFCL_CATS))
    bf = []
    for c in BFCL_CATS:
        ids = [json.loads(l)["id"] for l in open(data / ("BFCL_v4_%s.json" % c), encoding="utf-8")]
        bf += sorted(rng.sample(ids, min(per, len(ids))), key=_natkey)
    items["tasks"]["bfcl"] = bf
    he = [json.loads(l)["task_id"] for l in gzip.open(data / "HumanEvalPlus.jsonl.gz", "rt", encoding="utf-8")]
    items["tasks"]["humaneval"] = sorted(rng.sample(he, min(n["humaneval"], len(he))), key=_natkey)
    ife = [json.loads(l) for l in open(data / "ifeval.jsonl", encoding="utf-8")]
    ife = [r["key"] for r in ife if "language:response_language" not in r["instruction_id_list"]]
    items["tasks"]["ifeval"] = sorted(rng.sample(ife, min(n["ifeval"], len(ife))))
    gs = list(range(sum(1 for _ in open(data / "gsm8k_test.jsonl", encoding="utf-8"))))
    items["tasks"]["gsm8k"] = sorted(rng.sample(gs, min(n["gsm8k"], len(gs))))
    mm = [json.loads(l) for l in open(mp, encoding="utf-8")]
    cats: dict = {}
    for r in mm:
        cats.setdefault(r["category"], []).append(r["question_id"])
    per = max(1, n["mmlupro"] // len(cats))
    items["tasks"]["mmlupro"] = sorted(q for c in sorted(cats) for q in rng.sample(cats[c], min(per, len(cats[c]))))
    with open(a.items, "w", encoding="utf-8", newline="\n") as f:
        json.dump(items, f, indent=1)
        f.write("\n")
    print("wrote", a.items, {k: len(v) for k, v in items["tasks"].items()})


def _natkey(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]


def load_items(path) -> dict:
    return json.load(open(path, encoding="utf-8"))


def _python_note(funcs: list) -> list:
    funcs = copy.deepcopy(funcs)
    for f in funcs:  # BFCL func_doc_language_specific_pre_processing (Python)
        f["description"] = f.get("description", "") + " Note that the provided function is in Python 3 syntax."
    return funcs


def build_items(task: str, ids: list, data: Path) -> list:
    """Return [{id, messages, tools?, meta}] in the order of ids."""
    out = []
    if task == "bfcl":
        rows = {}
        for c in BFCL_CATS:
            ans = {}
            if c != "irrelevance":
                ans = {json.loads(l)["id"]: json.loads(l) for l in open(data / ("ans_BFCL_v4_%s.json" % c),
                                                                       encoding="utf-8")}
            for l in open(data / ("BFCL_v4_%s.json" % c), encoding="utf-8"):
                r = json.loads(l)
                rows[r["id"]] = (c, r, ans.get(r["id"]))
        for i in ids:
            c, r, ans = rows[i]
            funcs = _python_note(r["function"])
            tools, names = to_openai_tools(funcs)
            out.append({"id": i, "messages": r["question"][0], "tools": tools,
                        "meta": {"category": c, "functions": funcs, "names": names,
                                 "ground_truth": ans["ground_truth"] if ans else None}})
    elif task == "humaneval":
        rows = {json.loads(l)["task_id"]: json.loads(l) for l in gzip.open(data / "HumanEvalPlus.jsonl.gz", "rt",
                                                                          encoding="utf-8")}
        for i in ids:
            r = rows[i]
            prompt = ("Read the following function signature and docstring, and fully implement the function "
                      "described. Your response should only contain the code for this function.\n\n"
                      "```python\n" + r["prompt"] + "```")
            out.append({"id": i, "messages": [{"role": "user", "content": prompt}], "meta": {}})
    elif task == "ifeval":
        rows = {json.loads(l)["key"]: json.loads(l) for l in open(data / "ifeval.jsonl", encoding="utf-8")}
        for i in ids:
            out.append({"id": i, "messages": [{"role": "user", "content": rows[i]["prompt"]}], "meta": {}})
    elif task == "gsm8k":
        rows = [json.loads(l) for l in open(data / "gsm8k_test.jsonl", encoding="utf-8")]
        for i in ids:
            q = rows[i]["question"]
            prompt = ("Solve the following math problem step by step. The last line of your response should be of "
                      "the form \"Answer: $ANSWER\" (without quotes) where $ANSWER is the answer to the problem.\n\n"
                      + q + "\n\nRemember to put your answer on its own line after \"Answer:\", and you do not need "
                      "to use a \\boxed command.")
            out.append({"id": i, "messages": [{"role": "user", "content": prompt}], "meta": {}})
    elif task == "mmlupro":
        rows = {}
        for l in open(data / "mmlupro_test.jsonl", encoding="utf-8"):
            r = json.loads(l)
            rows[r["question_id"]] = r
        for i in ids:
            r = rows[i]
            opts = "\n".join("%s) %s" % (LETTERS[k], o) for k, o in enumerate(r["options"]))
            letters = LETTERS[:len(r["options"])]
            prompt = ("Answer the following multiple choice question. The last line of your response should be of "
                      "the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of %s. Think step "
                      "by step before answering.\n\n%s\n\n%s" % (letters, r["question"], opts))
            out.append({"id": i, "messages": [{"role": "user", "content": prompt}],
                        "meta": {"category": r["category"]}})
    else:
        raise SystemExit("unknown task " + task)
    return out


# ----------------------------------------------------------------------------------------------------------------
# BFCL: OpenAI tool conversion (bfcl_eval/model_handler/utils.py convert_to_tool, OPENAI style)

GORILLA_TO_OPENAPI = {"integer": "integer", "number": "number", "float": "number", "string": "string",
                      "boolean": "boolean", "bool": "boolean", "array": "array", "list": "array", "dict": "object",
                      "object": "object", "tuple": "array", "any": "string", "byte": "integer", "short": "integer",
                      "long": "integer", "double": "number", "char": "string", "ArrayList": "array",
                      "Array": "array", "HashMap": "object", "Hashtable": "object", "Queue": "array",
                      "Stack": "array", "Any": "string", "String": "string", "Bigint": "integer"}


def _cast_types(props: dict) -> dict:
    m = GORILLA_TO_OPENAPI
    for key, v in props.items():
        if "type" not in v:
            v["type"] = "string"
        else:
            t = v["type"]
            if t == "float":
                v["format"] = "float"
                v["description"] = v.get("description", "") + " This is a float type value."
            v["type"] = m.get(t, "string")
        if v["type"] in ("array", "object"):
            if "properties" in v:
                v["properties"] = _cast_types(v["properties"])
            elif "items" in v:
                v["items"]["type"] = m[v["items"]["type"]]
                if v["items"]["type"] == "array" and "items" in v["items"]:
                    v["items"]["items"]["type"] = m[v["items"]["items"]["type"]]
                elif v["items"]["type"] == "object" and "properties" in v["items"]:
                    v["items"]["properties"] = _cast_types(v["items"]["properties"])
    return props


def to_openai_tools(funcs: list):
    tools, names = [], {}
    for f in copy.deepcopy(funcs):
        orig = f["name"]
        f["name"] = re.sub(r"\.", "_", orig)
        names[f["name"]] = orig
        f["parameters"]["type"] = "object"
        f["parameters"]["properties"] = _cast_types(f["parameters"]["properties"])
        tools.append({"type": "function", "function": f})
    return tools, names


# ----------------------------------------------------------------------------------------------------------------
# streaming client with loop detection

def item_seed(task: str, iid, base: int) -> int:
    return int(hashlib.sha256(("%s|%s|%d" % (task, iid, base)).encode()).hexdigest()[:8], 16)


def novelty(history: str, chunk: str) -> float:
    """Compressed bytes that `chunk` adds after up to 30,000 characters of `history`, per byte of chunk.

    Prose and code: 0.11-0.45 (median 0.32 over the repository's docs, sources and earlier sampling records);
    a response that writes the same long block again and again: ~0.01."""
    h = history[-30000:].encode("utf-8", "replace")
    c = chunk.encode("utf-8", "replace")
    return (len(zlib.compress(h + c, 9)) - len(zlib.compress(h, 9))) / max(1, len(c))


def stream_chat(base_url: str, body: dict, a) -> dict:
    u = urllib.parse.urlparse(base_url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=a.stall_seconds)
    path = (u.path.rstrip("/") or "") + "/v1/chat/completions"
    hdr = {"Content-Type": "application/json"}
    if a.api_key:
        hdr["Authorization"] = "Bearer " + a.api_key
    t0 = time.time()
    rec = {"reasoning": "", "content": "", "tool_calls": [], "finish": None, "usage": None, "t_first": None,
           "loop_ratios": [], "error": None}
    calls: dict = {}
    try:
        conn.request("POST", path, json.dumps(body).encode("utf-8"), hdr)
        resp = conn.getresponse()
        if resp.status != 200:
            rec["error"] = "HTTP %d: %s" % (resp.status, resp.read()[:500].decode("utf-8", "replace"))
            rec["finish"] = "error"
            return rec
        checked, low_streak = 0, 0
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                if time.time() - t0 > a.max_seconds:
                    rec["finish"] = "time_abort"
                    break
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            try:
                ev = json.loads(data)
            except UnicodeDecodeError:  # a multi-byte character split across two events: keep going, note it
                ev = json.loads(data.decode("utf-8", "replace"))
                rec["utf8_replaced"] = rec.get("utf8_replaced", 0) + 1
            if ev.get("usage"):
                rec["usage"] = ev["usage"]
            if ev.get("timings"):
                rec["timings"] = ev["timings"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if rec["t_first"] is None and (d.get("content") or d.get("reasoning_content")):
                    rec["t_first"] = time.time() - t0
                rec["reasoning"] += d.get("reasoning_content") or ""
                rec["content"] += d.get("content") or ""
                for tc in d.get("tool_calls") or []:
                    k = tc.get("index", len(calls))
                    c = calls.setdefault(k, {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    c["name"] += fn.get("name") or ""
                    c["arguments"] += fn.get("arguments") or ""
                if ch.get("finish_reason"):
                    rec["finish"] = ch["finish_reason"]
            text_len = len(rec["reasoning"]) + len(rec["content"])
            if text_len - checked >= a.check_chars and text_len >= 3 * a.check_chars:
                checked = text_len
                text = rec["reasoning"] + "\n" + rec["content"]
                r = novelty(text[:-a.check_chars], text[-a.check_chars:])
                rec["loop_ratios"].append(round(r, 4))
                low_streak = low_streak + 1 if r < a.loop_ratio else 0
                if low_streak >= a.loop_checks:
                    rec["finish"] = "loop_abort"
                    break
            if time.time() - t0 > a.max_seconds:
                rec["finish"] = "time_abort"
                break
    except (TimeoutError, OSError, http.client.HTTPException) as e:
        rec["error"] = "%s: %s" % (type(e).__name__, e)
        rec["finish"] = rec["finish"] or "stall_abort"
    finally:
        conn.close()
    rec["tool_calls"] = [calls[k] for k in sorted(calls)]
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def health(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/health", timeout=10) as r:
            return r.status == 200
    except Exception:
        return False


def cmd_run(a) -> None:
    items = load_items(a.items)
    data = Path(a.data_dir)
    outdir = Path(a.out) / a.label
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "run_config.json", "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({k: v for k, v in vars(a).items() if k not in ("func", "api_key")}) + "\n")
    for task in a.tasks:
        ids = items["tasks"][task]
        if a.limit and a.limit < len(ids):  # evenly spaced, so a subset still covers every category
            ids = [ids[(k * len(ids)) // a.limit] for k in range(a.limit)]
        if a.ids:  # explicit subset, e.g. re-running the items that looped
            ids = [i for i in ids if str(i) in set(a.ids)]
        its = build_items(task, ids, data)
        path = outdir / ("%s.jsonl" % task)
        done = set()
        if path.exists():
            for l in open(path, encoding="utf-8"):
                r = json.loads(l)
                if r.get("finish") not in ("error", "stall_abort"):
                    done.add(str(r["id"]))
        todo = [it for it in its if str(it["id"]) not in done]
        print("[%s] %s: %d items, %d to do" % (a.label, task, len(its), len(todo)), flush=True)
        for n, it in enumerate(todo):
            body = {"model": a.model, "messages": it["messages"], "stream": True,
                    "stream_options": {"include_usage": True}, "max_tokens": a.max_tokens,
                    "chat_template_kwargs": {"reasoning_effort": a.effort}}
            if a.greedy:
                body.update({"temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0})
            else:
                body.update({"temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k, "min_p": 0.0,
                             "seed": item_seed(task, it["id"], a.seed_base)})
            body.update({"presence_penalty": a.presence_penalty, "frequency_penalty": 0.0})
            if it.get("tools"):
                body["tools"] = it["tools"]
            for attempt in range(3):
                rec = stream_chat(a.base_url, body, a)
                if rec["finish"] not in ("error", "stall_abort"):
                    break
                print("  %s: %s (%s); waiting for /health" % (it["id"], rec["finish"], rec["error"]), flush=True)
                for _ in range(60):
                    if health(a.base_url):
                        break
                    time.sleep(10)
            rec.update({"id": it["id"], "task": task, "label": a.label, "seed": body.get("seed"),
                        "greedy": a.greedy, "effort": a.effort, "max_tokens": a.max_tokens})
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ct = (rec.get("usage") or {}).get("completion_tokens")
            print("  [%s %d/%d] %s finish=%s tokens=%s %.0fs" % (task, n + 1, len(todo), it["id"], rec["finish"], ct,
                                                                 rec["seconds"]), flush=True)


# ----------------------------------------------------------------------------------------------------------------
# grading: BFCL AST checker (port of bfcl_eval/eval_checker/ast_eval/ast_checker.py, Python path)

PY_TYPES = {"string": str, "integer": int, "float": float, "boolean": bool, "array": list, "tuple": list,
            "dict": dict, "any": str}


def _pa_type(pa):
    for x in pa:
        if x != "":
            return type(x)
    return None


def _type_checker(param, value, pa, exp_desc, exp_t, nested_t):
    res = {"valid": True, "error": [], "is_variable": False}
    is_var = False
    pt = _pa_type(pa)
    if pt is not None and pt != exp_t:
        is_var = True
    if type(value) == exp_t:
        if nested_t is None:
            res["is_variable"] = is_var
            return res
        for item in pa:
            flag = True
            if type(item) == list:
                for v in value:
                    if not _type_checker(param, v, item, str(nested_t), nested_t, None)["valid"]:
                        flag = False
                        break
            if flag:
                return {"valid": True, "error": [], "is_variable": is_var}
        res["valid"] = False
        res["error"] = ["nested type"]
    pt = _pa_type(pa)
    if pt is not None and type(value) == pt:
        res["is_variable"] = True
        return res
    res["valid"] = False
    res["error"].append("type of %r" % param)
    return res


def _std(s: str) -> str:
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", s).lower().replace("'", '"')


def _string_checker(param, out, pa):
    if _std(out) not in [_std(x) for x in pa if type(x) == str]:
        return {"valid": False, "error": ["value of %r" % param]}
    return {"valid": True, "error": []}


def _list_checker(param, out, pa):
    o = [(_std(x) if type(x) == str else x) for x in out]
    p = [[(_std(x) if type(x) == str else x) for x in cand] for cand in pa]
    if o not in p:
        return {"valid": False, "error": ["list value of %r" % param]}
    return {"valid": True, "error": []}


def _dict_checker(param, out, pas):
    res = {"valid": False, "error": ["dict"]}
    for cand in pas:
        if cand == "":
            continue
        flag = True
        for k, v in out.items():
            if k not in cand:
                flag = False
                break
            sv = _std(v) if type(v) == str else v
            sp = [(_std(x) if type(x) == str else x) for x in cand[k]]
            if sv not in sp:
                flag = False
                break
        for k, v in cand.items():
            if k not in out and "" not in v:
                flag = False
                break
        if flag:
            return {"valid": True, "error": []}
    return res


def _list_dict_checker(param, out, pas):
    res = {"valid": False, "error": ["list of dict"]}
    for cand in pas:
        if len(out) != len(cand):
            continue
        if all(_dict_checker(param, out[i], [cand[i]])["valid"] for i in range(len(out))):
            return {"valid": True, "error": []}
    return res


def _simple_checker(fdesc, out: dict, pa: dict):
    pa = list(pa.values())[0]
    name = re.sub(r"\.", "_", fdesc["name"])
    details = fdesc["parameters"]["properties"]
    required = fdesc["parameters"].get("required", [])
    if name not in out:
        return {"valid": False, "error": ["wrong function name"]}
    params = out[name]
    for p in required:
        if p not in params:
            return {"valid": False, "error": ["missing required %r" % p]}
    for p, value in params.items():
        if p not in details or p not in pa:
            return {"valid": False, "error": ["unexpected parameter %r" % p]}
        desc = details[p]["type"]
        exp_t = PY_TYPES[desc]
        nested_t = None
        if desc in ("array", "tuple"):
            nested_t = PY_TYPES[details[p]["items"]["type"]]
        if desc == "tuple" and type(value) == tuple:
            value = list(value)
        if desc == "float" and type(value) == int:
            value = float(value)
        tc = _type_checker(p, value, pa[p], desc, exp_t, nested_t)
        if not tc["valid"]:
            return tc
        if not tc["is_variable"]:
            if exp_t == dict:
                r = _dict_checker(p, value, pa[p])
            elif exp_t == list and nested_t == dict:
                r = _list_dict_checker(p, value, pa[p])
            elif exp_t == str:
                r = _string_checker(p, value, pa[p])
            elif exp_t == list:
                r = _list_checker(p, value, pa[p])
            else:
                r = None
            if r is not None:
                if not r["valid"]:
                    return r
                continue
        if value not in pa[p]:
            return {"valid": False, "error": ["value of %r" % p]}
    for p in pa:
        if p not in params and "" not in pa[p]:
            return {"valid": False, "error": ["optional %r not provided" % p]}
    return {"valid": True, "error": []}


def _find_desc(funcs, name):
    for f in funcs:
        if f["name"] == name:
            return f
    return None


def bfcl_check(category: str, funcs: list, out: list, gt: list) -> dict:
    if "parallel" in category:
        if len(out) != len(gt):
            return {"valid": False, "error": ["wrong number of calls"]}
        matched = []
        for want in gt:
            fd = _find_desc(funcs, list(want.keys())[0])
            ok = False
            for idx in range(len(out)):
                if idx in matched:
                    continue
                if _simple_checker(fd, out[idx], want)["valid"]:
                    matched.append(idx)
                    ok = True
                    break
            if not ok:
                return {"valid": False, "error": ["no match for %s" % list(want.keys())[0]]}
        return {"valid": True, "error": []}
    if len(out) != len(gt):
        return {"valid": False, "error": ["wrong number of calls"]}
    if "multiple" in category:
        return _simple_checker(_find_desc(funcs, list(gt[0].keys())[0]), out[0], gt[0])
    return _simple_checker(funcs[0], out[0], gt[0])


def grade_bfcl(rec: dict, it: dict) -> dict:
    m = it["meta"]
    decoded = []
    try:
        for c in rec.get("tool_calls") or []:
            decoded.append({c["name"]: json.loads(c["arguments"]) if c["arguments"].strip() else {}})
    except Exception:
        decoded = None
    if m["category"] == "irrelevance":
        return {"correct": not decoded, "detail": "calls=%d" % len(decoded or [])}
    if not decoded:
        return {"correct": False, "detail": "no decodable call"}
    # BFCL compares the model's (underscore) names against the converted ground-truth names
    res = bfcl_check(m["category"], m["functions"], decoded, m["ground_truth"])
    return {"correct": bool(res["valid"]), "detail": "; ".join(map(str, res["error"]))[:300]}


# ----------------------------------------------------------------------------------------------------------------
# grading: HumanEval+ (EvalPlus rules: canonical outputs, atol, find_zero oracle)

HARNESS = r'''
import json, math, pickle, sys, copy, time
def _poly(xs, x):
    return sum(coeff * math.pow(x, i) for i, coeff in enumerate(xs))
def is_floats(x):
    if isinstance(x, float): return True
    if isinstance(x, (list, tuple)) and x: return all(isinstance(i, float) for i in x)
    return False
def close(o, e, atol):
    if isinstance(e, (list, tuple)):
        return type(o) == type(e) and len(o) == len(e) and all(close(a, b, atol) for a, b in zip(o, e))
    try:
        return abs(o - e) <= atol + 1e-07 * abs(e)
    except Exception:
        return False
job = json.load(open(sys.argv[1], encoding="utf-8"))
mode = sys.argv[2]
g = {}
exec(job["code"], g)
fn = g[job["entry"]]
inputs = job["inputs"]
if mode == "canon":
    outs, t = [], []
    for inp in inputs:
        t0 = time.perf_counter(); outs.append(fn(*copy.deepcopy(inp))); t.append(time.perf_counter() - t0)
    pickle.dump({"out": outs, "t": t}, open(sys.argv[3], "wb"))
    sys.exit(0)
exp = pickle.load(open(sys.argv[3], "rb"))["out"]
atol0 = job["atol"]
for i, inp in enumerate(inputs):
    out = fn(*copy.deepcopy(inp))
    e = exp[i]; atol = atol0
    if job["entry"] == "find_zero":
        assert abs(_poly(*inp, out)) <= atol, "find_zero %d" % i
        continue
    ok = out == e
    if atol == 0 and is_floats(e):
        atol = 1e-6
    if not ok and atol != 0:
        ok = type(out) == type(e) and close(out, e, atol)
    assert ok, "input %d" % i
print("PASS")
'''


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py|Python)?[^\n]*\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=len) if len(blocks) > 1 else blocks[0]
    return text


def grade_humaneval(rec: dict, row: dict, sandbox: Path, timeout_s: float) -> dict:
    code = extract_code(rec.get("content") or "")
    if not code.strip():
        return {"correct": False, "detail": "no code"}
    entry = row["entry_point"]
    if re.search(r"^\s*def\s+%s\s*\(" % re.escape(entry), code, re.M):
        program = row["prompt"] + "    pass\n\n" + code
    else:
        program = row["prompt"] + code
    canon_prog = row["prompt"] + row["canonical_solution"]
    inputs = row["base_input"] + row["plus_input"]
    sandbox.mkdir(parents=True, exist_ok=True)
    tag = re.sub(r"\W", "_", row["task_id"])
    canon_job = sandbox / ("%s.canon.json" % tag)
    canon_pkl = sandbox / ("%s.canon.pkl" % tag)
    harness = sandbox / "harness.py"
    with open(harness, "w", encoding="utf-8", newline="\n") as f:
        f.write(HARNESS)
    if not canon_pkl.exists():
        canon_job.write_text(json.dumps({"code": canon_prog, "entry": entry, "inputs": inputs,
                                         "atol": row["atol"]}), encoding="utf-8")
        subprocess.run([sys.executable, "-I", str(harness), str(canon_job), "canon", str(canon_pkl)], cwd=sandbox,
                       check=True, timeout=600, capture_output=True)
    import pickle
    t_canon = sum(pickle.load(open(canon_pkl, "rb"))["t"])
    work = sandbox / ("run_%s_%d" % (tag, os.getpid()))
    work.mkdir(exist_ok=True)
    job = work / "job.json"
    job.write_text(json.dumps({"code": program, "entry": entry, "inputs": inputs, "atol": row["atol"]}),
                   encoding="utf-8")
    limit = max(timeout_s, 20 * t_canon + 5)
    try:
        p = subprocess.run([sys.executable, "-I", str(harness), str(job), "check", str(canon_pkl)], cwd=work,
                           timeout=limit, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        ok = p.returncode == 0 and p.stdout.strip().endswith("PASS")
        detail = "" if ok else (p.stderr.strip().splitlines() or ["exit %d" % p.returncode])[-1][:300]
    except subprocess.TimeoutExpired:
        ok, detail = False, "timeout %.0fs" % limit
    shutil.rmtree(work, ignore_errors=True)
    return {"correct": ok, "detail": detail}


# ----------------------------------------------------------------------------------------------------------------
# grading: IFEval (official instructions.py behind stdlib shims)

_IFEVAL = None


def _ifeval_registry(data: Path):
    global _IFEVAL
    if _IFEVAL is not None:
        return _IFEVAL

    class _Log:
        def __getattr__(self, _):
            return lambda *a, **k: None
    absl = types.ModuleType("absl")
    absl.logging = _Log()
    sys.modules.setdefault("absl", absl)
    sys.modules.setdefault("absl.logging", absl.logging)

    class LangDetectException(Exception):
        pass

    def detect(text):  # only used for the English checks of change_case:* (response_language is not sampled)
        letters = [c for c in text if c.isalpha()]
        if not letters:
            raise LangDetectException("no letters")
        return "en" if sum(c.isascii() for c in letters) >= 0.9 * len(letters) else "xx"
    ld = types.ModuleType("langdetect")
    ld.detect, ld.LangDetectException = detect, LangDetectException
    sys.modules.setdefault("langdetect", ld)

    imm = types.ModuleType("immutabledict")
    imm.immutabledict = dict
    sys.modules.setdefault("immutabledict", imm)

    pkg = types.ModuleType("instruction_following_eval")
    pkg.__path__ = []
    sys.modules["instruction_following_eval"] = pkg

    def load(name):
        mod = types.ModuleType("instruction_following_eval." + name)
        src = (data / ("ifeval_%s.py" % name)).read_text(encoding="utf-8")
        sys.modules[mod.__name__] = mod
        setattr(pkg, name, mod)
        exec(compile(src, "ifeval_%s.py" % name, "exec"), mod.__dict__)
        return mod

    nltk = types.ModuleType("nltk")
    sys.modules.setdefault("nltk", nltk)
    util = None

    class _RegexpTokenizer:
        def __init__(self, pat):
            self.pat = re.compile(pat)

        def tokenize(self, text):
            return self.pat.findall(text)

    class _Sent:
        def tokenize(self, text):
            return util.split_into_sentences(text)
    nltk.tokenize = types.SimpleNamespace(RegexpTokenizer=_RegexpTokenizer)
    nltk.data = types.SimpleNamespace(load=lambda *a, **k: _Sent())
    nltk.word_tokenize = lambda text: re.findall(r"\w+(?:[-']\w+)*|[^\w\s]", text)
    nltk.download = lambda *a, **k: True
    util = load("instructions_util")
    load("instructions")
    _IFEVAL = load("instructions_registry")
    return _IFEVAL


def _ifeval_follow(reg, row: dict, response: str) -> list:
    # A few dataset kwargs are outside what a checker accepts (key 1129: letter "!"); the official code then draws a
    # random letter. Seed per prompt so that such an item is graded the same way every time.
    random.seed(row["key"])
    res = []
    for k, iid in enumerate(row["instruction_id_list"]):
        ins = reg.INSTRUCTION_DICT[iid](iid)
        ins.build_description(**{kk: vv for kk, vv in row["kwargs"][k].items() if vv is not None})
        args = ins.get_instruction_args()
        if args and "prompt" in args:
            ins.build_description(prompt=row["prompt"])
        res.append(bool(response.strip()) and bool(ins.check_following(response)))
    return res


def grade_ifeval(rec: dict, row: dict, data: Path) -> dict:
    reg = _ifeval_registry(data)
    response = rec.get("content") or ""
    strict = _ifeval_follow(reg, row, response)
    r = response.split("\n")
    variants = ["\n".join(r[1:]).strip(), "\n".join(r[:-1]).strip(), "\n".join(r[1:-1]).strip()]
    variants = [response, response.replace("*", "")] + variants + [v.replace("*", "") for v in variants]
    loose = [False] * len(strict)
    for v in variants:
        for k, ok in enumerate(_ifeval_follow(reg, row, v)):
            loose[k] = loose[k] or ok
    return {"correct": all(strict), "loose": all(loose), "inst_strict": strict, "inst_loose": loose,
            "detail": ",".join(i for i, ok in zip(row["instruction_id_list"], strict) if not ok)}


# ----------------------------------------------------------------------------------------------------------------
# grading: GSM8K, MMLU-Pro

def _num(s: str):
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def grade_gsm8k(rec: dict, row: dict) -> dict:
    gold = _num(row["answer"].split("####")[-1])
    text = rec.get("content") or ""
    m = re.findall(r"Answer\s*:\s*\$?\s*([-+]?[\d,]*\.?\d+)", text)
    if not m:
        m = re.findall(r"\\boxed\{\s*\$?([-+]?[\d,]*\.?\d+)", text)
    pred = _num(m[-1]) if m else None
    return {"correct": pred is not None and gold is not None and abs(pred - gold) < 1e-6,
            "detail": "pred=%s gold=%s" % (pred, gold)}


def grade_mmlupro(rec: dict, row: dict) -> dict:
    text = rec.get("content") or ""
    m = re.findall(r"(?i)Answer\s*:\s*\(?\s*\**([A-J])\b", text)
    pred = m[-1].upper() if m else None
    return {"correct": pred == row["answer"], "detail": "pred=%s gold=%s" % (pred, row["answer"])}


def cmd_grade(a) -> None:
    items = load_items(a.items)
    data = Path(a.data_dir)
    rows_he = {json.loads(l)["task_id"]: json.loads(l) for l in gzip.open(data / "HumanEvalPlus.jsonl.gz", "rt",
                                                                         encoding="utf-8")}
    rows_if = {json.loads(l)["key"]: json.loads(l) for l in open(data / "ifeval.jsonl", encoding="utf-8")}
    rows_gs = [json.loads(l) for l in open(data / "gsm8k_test.jsonl", encoding="utf-8")]
    rows_mm = {}
    if (data / "mmlupro_test.jsonl").exists():
        for l in open(data / "mmlupro_test.jsonl", encoding="utf-8"):
            r = json.loads(l)
            rows_mm[r["question_id"]] = r
    for label in a.labels:
        d = Path(a.out) / label
        for task in TASKS:
            p = d / ("%s.jsonl" % task)
            if not p.exists():
                continue
            recs = [json.loads(l) for l in open(p, encoding="utf-8")]
            its = {str(it["id"]): it for it in build_items(task, [r["id"] for r in recs], data)} \
                if task == "bfcl" else {}
            graded = []
            for r in recs:
                if r.get("finish") in ("loop_abort", "time_abort", "error", "stall_abort"):
                    g = {"correct": False, "detail": r["finish"]}
                    if task == "ifeval":
                        g.update({"loose": False})
                elif task == "bfcl":
                    g = grade_bfcl(r, its[str(r["id"])])
                    g["category"] = its[str(r["id"])]["meta"]["category"]
                elif task == "humaneval":
                    g = grade_humaneval(r, rows_he[r["id"]], Path(a.out) / "sandbox", a.timeout)
                elif task == "ifeval":
                    g = grade_ifeval(r, rows_if[r["id"]], data)
                elif task == "gsm8k":
                    g = grade_gsm8k(r, rows_gs[r["id"]])
                else:
                    g = grade_mmlupro(r, rows_mm[r["id"]])
                    g["category"] = rows_mm[r["id"]]["category"]
                if task == "bfcl":
                    g["category"] = its[str(r["id"])]["meta"]["category"]
                elif task == "mmlupro":
                    g["category"] = rows_mm[r["id"]]["category"]
                g.update({"id": r["id"], "finish": r.get("finish"),
                          "loop_guard": (r.get("timings") or {}).get("loop_guard"),
                          "tokens": (r.get("usage") or {}).get("completion_tokens"), "seconds": r.get("seconds")})
                graded.append(g)
            with open(d / ("%s.graded.jsonl" % task), "w", encoding="utf-8", newline="\n") as f:
                for g in graded:
                    f.write(json.dumps(g, ensure_ascii=False) + "\n")
            print("%s %s: %d/%d" % (label, task, sum(g["correct"] for g in graded), len(graded)))


# ----------------------------------------------------------------------------------------------------------------
# report

def wilson(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def _load_graded(out: Path, label: str, task: str):
    p = out / label / ("%s.graded.jsonl" % task)
    if not p.exists():
        return None
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def cmd_report(a) -> None:
    out = Path(a.out)
    # Hit max_tokens: finish "length" without the server's loop guard. Server guard: tritfabric_server's loop guard
    # ended the response (llama-server has none). Client abort: the client's loop detector or the time limit.
    print("| Label | Task | Correct | % | 95 % CI | Hit max_tokens | Server guard | Client abort | Median tokens |")
    print("|---|---|---:|---:|---|---:|---:|---:|---:|")
    for label in a.labels:
        for task in TASKS:
            g = _load_graded(out, label, task)
            if not g:
                continue
            k, n = sum(x["correct"] for x in g), len(g)
            lo, hi = wilson(k, n)
            toks = sorted(x["tokens"] for x in g if x.get("tokens"))
            med = toks[len(toks) // 2] if toks else 0
            print("| %s | %s | %d / %d | %.1f | %.1f-%.1f | %d | %d | %d | %d |" % (
                label, task, k, n, 100 * k / n, 100 * lo, 100 * hi,
                sum(x["finish"] == "length" and not x.get("loop_guard") for x in g),
                sum(bool(x.get("loop_guard")) for x in g),
                sum(x["finish"] in ("loop_abort", "time_abort") for x in g), med))
            if task == "ifeval":
                kl = sum(x.get("loose", False) for x in g)
                ins = [v for x in g for v in x.get("inst_strict", [])]
                print("|  | ifeval (prompt loose) | %d / %d | %.1f | | | | | |" % (kl, n, 100 * kl / n))
                if ins:
                    print("|  | ifeval (instruction strict) | %d / %d | %.1f | | | | | |" % (
                        sum(ins), len(ins), 100 * sum(ins) / len(ins)))
            if task in ("bfcl", "mmlupro") and a.by_category:
                cats: dict = {}
                for x in g:
                    cats.setdefault(x.get("category"), []).append(x["correct"])
                for c in sorted(cats):
                    v = cats[c]
                    print("|  | %s / %s | %d / %d | %.1f | | | | | |" % (task, c, sum(v), len(v), 100 * sum(v) / len(v)))
    if a.pair:
        A, B = a.pair
        print("\n| Task | %s only | %s only | both | neither | McNemar p | identical answer text |" % (A, B))
        print("|---|---:|---:|---:|---:|---:|---:|")
        for task in TASKS:
            ga, gb = _load_graded(out, A, task), _load_graded(out, B, task)
            if not ga or not gb:
                continue
            ma = {str(x["id"]): x for x in ga}
            mb = {str(x["id"]): x for x in gb}
            keys = [k for k in ma if k in mb]
            b = sum(ma[k]["correct"] and not mb[k]["correct"] for k in keys)
            c = sum(mb[k]["correct"] and not ma[k]["correct"] for k in keys)
            both = sum(ma[k]["correct"] and mb[k]["correct"] for k in keys)
            ra = {str(json.loads(l)["id"]): json.loads(l) for l in open(out / A / ("%s.jsonl" % task),
                                                                          encoding="utf-8")}
            rb = {str(json.loads(l)["id"]): json.loads(l) for l in open(out / B / ("%s.jsonl" % task),
                                                                          encoding="utf-8")}
            same = sum((ra[k].get("reasoning"), ra[k].get("content"), ra[k].get("tool_calls")) ==
                       (rb[k].get("reasoning"), rb[k].get("content"), rb[k].get("tool_calls")) for k in keys)
            print("| %s | %d | %d | %d | %d | %.3f | %d / %d |" % (task, b, c, both, len(keys) - b - c - both,
                                                                    mcnemar_exact(b, c), same, len(keys)))


# ----------------------------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--items", default=str(ITEMS_FILE))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--seed", type=int, default=20261211)
    for t, n in (("bfcl", 280), ("humaneval", 164), ("ifeval", 120), ("gsm8k", 100), ("mmlupro", 112)):
        p.add_argument("--n-" + t, type=int, default=n, dest="n_" + t)
    p.set_defaults(func=lambda a: (setattr(a, "n", {t: getattr(a, "n_" + t) for t in TASKS}), cmd_prepare(a)))

    p = sub.add_parser("run")
    p.add_argument("--base-url", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    p.add_argument("--model", default="model")
    p.add_argument("--api-key", default="")
    p.add_argument("--effort", default="high", choices=["off", "low", "high", "xhigh"])
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--temperature", type=float, default=0.6)  # tritfabric_server default with thinking
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--seed-base", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--max-seconds", type=float, default=900)
    p.add_argument("--stall-seconds", type=float, default=180)
    p.add_argument("--check-chars", type=int, default=1500)
    p.add_argument("--loop-ratio", type=float, default=0.05)
    p.add_argument("--loop-checks", type=int, default=3)
    p.add_argument("--limit", type=int, default=0, help="N evenly spaced items of each task (subset runs)")
    p.add_argument("--ids", nargs="+", default=[], help="only these item ids (of every task in --tasks)")
    p.add_argument("--presence-penalty", type=float, default=0.0)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("grade")
    p.add_argument("labels", nargs="+")
    p.add_argument("--timeout", type=float, default=20)
    p.set_defaults(func=cmd_grade)

    p = sub.add_parser("report")
    p.add_argument("labels", nargs="+")
    p.add_argument("--pair", nargs=2)
    p.add_argument("--by-category", action="store_true")
    p.set_defaults(func=cmd_report)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
