#!/usr/bin/env python3
"""Sampling / reasoning-effort sensitivity of the served model on short auto-graded tasks, through the HTTP API.

Stdlib only. Deterministic task set (seed 7): 24 variable-tracking arithmetic chains with a distractor chain, and 16
Python output predictions (the expected output is computed by running the program). Every prompt is far below the
server's 1,024-token snapshot threshold, so a run leaves nothing in the prefix cache. Records go to
``runs/server-sampling/<name>_s<seed>.jsonl`` (git-ignored), one JSON object per answer; a run resumes where it stopped.

  run     one condition, one or more seeds:
            run_server_sampling.py run --name low_t0.6 --effort low --temp 0.6 --top-p 0.95 --seeds 1 2
          Sampling options that are not given are not sent: the server's defaults for the effort apply.
  report  one row per condition over every complete run in --dir:
            run_server_sampling.py report [--pair A B]

Every report carries, next to the share of correct answers, the two degeneration metrics of a low-bit model:

  hit the token limit   finish_reason "length": the response did not end by itself;
  repeated block        the response (reasoning + answer) contains a stretch of at least 200 characters that is one
                        block of at most 2,000 characters written back to back at least 4 times.

They are reported separately because they fail differently: a long but sound chain of reasoning hits the limit without
repeating anything (raise --max-tokens), a loop does both, and a loop that the server's loop guard ends early repeats
without reaching the limit of the request ("guard" counts the responses the guard cut, from timings.loop_guard).

Protocol notes: one seed for every task of a run gives every task the same first-draw quantile, so runs of one seed
are correlated; compare conditions paired by task (--pair, McNemar exact) and use several seeds. The thinking efforts
need --max-tokens >= 1500 (the default): at 700 a verbose but correct chain of reasoning is cut.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import random
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / "runs" / "server-sampling"

NAMES = ["Priya Nair", "Tomasz Zielinski", "Henrik Holm", "Aiko Tanaka", "Mateo Ruiz", "Elena Rossi", "Marcus Lind",
         "Nadia Okafor", "Ingrid Halvorsen", "Tomas Ekberg", "Lucia Marin", "Oskar Brandt"]
OBJ = ["vault", "archive locker", "reactor log", "telescope dome", "server cage", "seed bank"]
CODE_TEMPLATES = [
    "total = 0\nfor i in range({a}, {b}):\n    if i % {m} == 0:\n        total += i\n    else:\n        total -= 1\nprint(total)",
    "s = '{w}'\nout = ''\nfor i, ch in enumerate(s):\n    if i % 2 == {p}:\n        out += ch.upper()\n    else:\n        out = ch + out\nprint(out)",
    "xs = [{a}, {b}, {c}, {d}, {e}]\nys = [x * 2 if x % 2 else x // 2 for x in xs]\nprint(sum(ys) - max(ys))",
    "d = {{}}\nfor ch in '{w}':\n    d[ch] = d.get(ch, 0) + 1\nbest = sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[0]\nprint(best[0], best[1])",
    "n = {n}\nsteps = 0\nwhile n != 1:\n    n = n // 2 if n % 2 == 0 else 3 * n + 1\n    steps += 1\nprint(steps)",
    "a, b = {a}, {b}\nfor _ in range({k}):\n    a, b = b, (a + b) % 100\nprint(a, b)",
    "words = '{s}'.split()\nwords.sort(key=lambda w: (len(w), w))\nprint(words[{i}] + str(len(words)))",
    "x = {a}\nfor k in [{b}, {c}, {d}]:\n    x = x * k % 97\nprint(x)",
]
WORDS = ["calibration", "throughput", "mississippi", "bookkeeper", "parallelogram", "committee", "kernel", "telemetry"]
SENT = ["the quick brown fox jumps over a lazy dog", "ternary weights need careful rounding at every step",
        "one small change can flip a greedy token choice", "sparse attention selects the top blocks only"]


def gen_chain(rng: random.Random) -> dict:
    obj, other = rng.sample(OBJ, 2)
    people = rng.sample(NAMES, 6)
    start = rng.randrange(1200, 8800)
    val = start
    lines = ["The %s was first sealed by %s with the checksum code %d." % (obj, people[0], start)]
    for i in range(3):
        op = rng.choice(["add", "sub", "dbl", "tri"])
        if op == "add":
            k = rng.choice([100, 250, 40, 1000, 75])
            val += k
            what = "incremented the checksum code by %d" % k
        elif op == "sub":
            k = rng.choice([100, 30, 500, 60, 45])
            val -= k
            what = "decreased the checksum code by %d" % k
        elif op == "dbl":
            val *= 2
            what = "doubled the previous checksum code"
        else:
            val *= 3
            what = "tripled the previous checksum code"
        lines.append("%s then handed custody of the %s to %s, who %s." % (people[i], obj, people[i + 1], what))
    d0 = rng.randrange(1200, 8800)
    dis = ["The %s keeper %s started with the tag number %d." % (other, people[4], d0),
           "%s passed the %s to %s, who added 300 to the tag number." % (people[4], other, people[5])]
    body = lines[:2] + dis[:1] + lines[2:3] + dis[1:] + lines[3:]
    q = ("\n".join(body) + "\n\nQuestion: what is the current checksum code of the %s?\n"
         "End your reply with one final line in exactly this form:\nANSWER: <number>" % obj)
    return {"kind": "chain", "prompt": q, "answer": str(val)}


def gen_code(rng: random.Random, t: int) -> dict:
    tpl = CODE_TEMPLATES[t % len(CODE_TEMPLATES)]
    a, b = sorted(rng.sample(range(3, 40), 2))
    src = tpl.format(a=a, b=b, c=rng.randrange(2, 30), d=rng.randrange(2, 30), e=rng.randrange(2, 30), m=rng.choice([2, 3, 4]),
                     w=rng.choice(WORDS), p=rng.choice([0, 1]), n=rng.choice([6, 7, 9, 11, 12, 13, 17, 19]), k=rng.choice([4, 5, 6, 7]),
                     s=rng.choice(SENT), i=rng.choice([0, 1, 2, 3]))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(src, {})  # the program is one of the templates above
    q = ("What does this Python program print?\n\n```python\n" + src + "\n```\n\n"
         "End your reply with one final line in exactly this form:\nANSWER: <printed output>")
    return {"kind": "code", "prompt": q, "answer": buf.getvalue().strip()}


def build_tasks() -> list[dict]:
    rng = random.Random(7)
    tasks = [gen_chain(rng) for _ in range(24)] + [gen_code(rng, t) for t in range(16)]
    for i, t in enumerate(tasks):
        t["id"] = "%s-%02d" % (t["kind"], i)
    return tasks


def grade(task: dict, content: str) -> tuple[bool, str | None]:
    """The value of the LAST 'ANSWER:' line; no such line = wrong."""
    last = None
    for line in content.replace("\r", "").split("\n"):
        if line.strip().upper().startswith("ANSWER:"):
            last = line.split(":", 1)[1].strip().strip("`*").strip()
    if last is None:
        return False, None
    if task["kind"] == "chain":
        return "".join(c for c in last if c.isdigit() or c == "-") == task["answer"], last
    return last == task["answer"], last


# ---------------------------------------------------------------------------------------------------------------------
# degeneration metrics

REPEAT_MIN_CHARS = 200
REPEAT_MAX_BLOCK = 2000  # a circling reasoning block repeats whole paragraphs (seen: 123 tokens, ~560 characters)
REPEAT_MIN_TIMES = 4
_SEED = 12


def longest_repeat(text: str) -> tuple[int, int, int]:
    """(characters covered, block length, times) of the longest stretch that is one block of at most REPEAT_MAX_BLOCK
    characters written back to back at least REPEAT_MIN_TIMES times; (0, 0, 0) when there is none."""
    n = len(text)
    # candidate block lengths: distances at which a 12-character window recurs (inside a repeated stretch every
    # window recurs one block later), then an exact scan per candidate
    last: dict[str, int] = {}
    votes: dict[int, int] = {}
    for i in range(n - _SEED + 1):
        g = text[i:i + _SEED]
        j = last.get(g)
        if j is not None and i - j <= REPEAT_MAX_BLOCK:
            votes[i - j] = votes.get(i - j, 0) + 1
        last[g] = i
    best = (0, 0, 0)
    for p in sorted(p for p, v in votes.items() if v >= 8):
        need = (REPEAT_MIN_TIMES - 1) * p  # characters that must equal the character one block earlier, in a row
        run = 0
        for i in range(p, n):
            if text[i] == text[i - p]:
                run += 1
                if run >= need and run + p > best[0]:
                    best = (run + p, p, (run + p) // p)
            else:
                run = 0
    return best


def repeats(row: dict) -> bool:
    return longest_repeat((row.get("reasoning") or "") + "\n" + (row.get("content") or ""))[0] >= REPEAT_MIN_CHARS


# ---------------------------------------------------------------------------------------------------------------------
def ask(url: str, prompt: str, args: argparse.Namespace, seed: int) -> dict:
    body = {"model": args.model, "messages": [{"role": "user", "content": prompt}], "reasoning_effort": args.effort, "seed": seed,
            "max_tokens": args.max_tokens, "stream": False}
    for field, value in (("temperature", args.temp), ("top_p", args.top_p), ("top_k", args.top_k), ("presence_penalty", args.presence_penalty),
                         ("frequency_penalty", args.frequency_penalty), ("loop_guard", args.loop_guard)):
        if value is not None:
            body[field] = value
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=args.timeout) as r:
        j = json.loads(r.read().decode("utf-8"))
    ch = j["choices"][0]
    return {"content": ch["message"].get("content") or "", "reasoning": ch["message"].get("reasoning_content") or "",
            "finish": ch.get("finish_reason"), "completion_tokens": j.get("usage", {}).get("completion_tokens"),
            "loop_guard": j.get("timings", {}).get("loop_guard"), "wall": time.time() - t0}


def cmd_run(args: argparse.Namespace) -> int:
    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks()
    url = args.url.rstrip("/") + "/v1/chat/completions"
    errors = 0
    for seed in args.seeds:
        path = out / ("%s_s%d.jsonl" % (args.name, seed))
        done = set()
        if path.exists():
            with path.open(encoding="utf-8") as f:
                done = {json.loads(line)["id"] for line in f}
        with path.open("a", encoding="utf-8", newline="\n") as fo:
            for t in tasks:
                if t["id"] in done:
                    continue
                try:
                    r = ask(url, t["prompt"], args, seed)
                except Exception as e:  # keep going: a missing row makes the run incomplete, and the report says so
                    errors += 1
                    print("ERR %s s%d %s %r" % (args.name, seed, t["id"], e), flush=True)
                    continue
                ok, got = grade(t, r["content"])
                r.update({"id": t["id"], "kind": t["kind"], "ok": ok, "got": got, "want": t["answer"], "cond": args.name, "seed": seed,
                          "effort": args.effort, "max_tokens": args.max_tokens})
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                fo.flush()
                print("%s s%d %s %s got=%r want=%r tok=%s finish=%s%s %.1fs" % (
                    args.name, seed, t["id"], "OK " if ok else "BAD", got, t["answer"], r["completion_tokens"], r["finish"],
                    " guard=" + r["loop_guard"] if r["loop_guard"] else "", r["wall"]), flush=True)
    return 1 if errors else 0


def load_runs(directory: Path) -> tuple[dict[str, dict[str, dict]], list[str]]:
    """Complete runs (one row per task) by file stem; incomplete ones are listed, not counted."""
    n_tasks = len(build_tasks())
    runs, partial = {}, []
    for p in sorted(directory.glob("*.jsonl")):
        with p.open(encoding="utf-8") as f:
            rows = {r["id"]: r for r in map(json.loads, f)}
        if len(rows) == n_tasks:
            runs[p.stem] = rows
        else:
            partial.append("%s (%d of %d answers)" % (p.name, len(rows), n_tasks))
    return runs, partial


def mcnemar(a: dict[str, dict], b: dict[str, dict]) -> tuple[int, int, float]:
    """Tasks only the first / only the second run solved, and the exact two-sided p of that split."""
    w = sum(1 for k in a if a[k]["ok"] and not b[k]["ok"])
    l = sum(1 for k in a if b[k]["ok"] and not a[k]["ok"])
    n = w + l
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(w, l) + 1)) / 2 ** n) if n else 1.0
    return w, l, p


def cmd_report(args: argparse.Namespace) -> int:
    runs, partial = load_runs(Path(args.dir))
    if not runs:
        print("no complete run in %s" % args.dir)
        return 1
    conds: dict[str, list[dict]] = {}
    for stem, rows in runs.items():
        conds.setdefault(stem.rsplit("_s", 1)[0], []).extend(rows.values())

    def share(k: int, n: int) -> str:
        return "%d (%.1f %%)" % (k, 100.0 * k / n)

    print("| Condition | Answers | Correct | Hit the token limit | Repeated block | ... of those at the limit | ... correct | Guard | Mean tokens |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    tot = [0, 0, 0, 0, 0, 0]
    for cond, rows in conds.items():
        n = len(rows)
        rep = [r for r in rows if repeats(r)]
        row = [n, sum(r["ok"] for r in rows), sum(r["finish"] == "length" for r in rows), len(rep), sum(r["finish"] == "length" for r in rep),
               sum(r["ok"] for r in rep)]
        tot = [x + y for x, y in zip(tot, row)]
        print("| `%s` | %d | %s | %s | %s | %d | %d | %d | %.0f |" % (
            cond, n, share(row[1], n), share(row[2], n), share(row[3], n), row[4], row[5], sum(bool(r.get("loop_guard")) for r in rows),
            sum(r["completion_tokens"] or 0 for r in rows) / n))
    print("| all | %d | %s | %s | %s | %d | %d | | |" % (tot[0], share(tot[1], tot[0]), share(tot[2], tot[0]), share(tot[3], tot[0]), tot[4], tot[5]))
    for name in partial:
        print("incomplete, not counted: %s" % name)
    for stem, rows in runs.items():
        for r in rows.values():
            if repeats(r):
                covered, block, times = longest_repeat((r.get("reasoning") or "") + "\n" + (r.get("content") or ""))
                print("repeated block: %s %s: %d characters = a block of %d written %d times, finish %s, %s tokens, %s" % (
                    stem, r["id"], covered, block, times, r["finish"], r["completion_tokens"], "correct" if r["ok"] else "wrong"))
    if args.pair:
        a, b = args.pair
        if a not in runs or b not in runs:
            print("--pair: no complete run named %s / %s (have: %s)" % (a, b, ", ".join(runs)))
            return 1
        w, l, p = mcnemar(runs[a], runs[b])
        print("paired by task: %s %d / %d, %s %d / %d; solved only by the first %d, only by the second %d, McNemar exact p = %.3f" % (
            a, sum(r["ok"] for r in runs[a].values()), len(runs[a]), b, sum(r["ok"] for r in runs[b].values()), len(runs[b]), w, l, p))
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="ask every task under one condition")
    run.add_argument("--name", required=True, help="condition name (the file stem)")
    run.add_argument("--effort", required=True, choices=["off", "low", "high", "xhigh"])
    run.add_argument("--temp", type=float)
    run.add_argument("--top-p", type=float)
    run.add_argument("--top-k", type=int)
    run.add_argument("--presence-penalty", type=float)
    run.add_argument("--frequency-penalty", type=float)
    run.add_argument("--loop-guard", type=int, help="the request's loop_guard (0 = off); default: the server's")
    run.add_argument("--seeds", type=int, nargs="+", default=[1])
    run.add_argument("--max-tokens", type=int, default=1500)
    run.add_argument("--url", default="http://127.0.0.1:8080")
    run.add_argument("--model", default="aitherzeal-35b")
    run.add_argument("--timeout", type=float, default=1800.0)
    run.add_argument("--dir", default=str(DEFAULT_DIR))
    run.set_defaults(fn=cmd_run)
    rep = sub.add_parser("report", help="markdown table over the complete runs of a directory")
    rep.add_argument("--dir", default=str(DEFAULT_DIR))
    rep.add_argument("--pair", nargs=2, metavar=("RUN_A", "RUN_B"), help="paired comparison of two runs (file stems, e.g. low_t0.6_s1)")
    rep.set_defaults(fn=cmd_report)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
