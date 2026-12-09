#!/usr/bin/env python3
"""M6 / WP-4.0: 128k multi-depth retrieval + NoLiMa quality, 128k prefix snapshot save / restore and snapshot
bit-identity on the live FPGA 1768.

Stdlib only. Deterministic (seed 6128). Every prompt, command line, raw stdout / stderr and parsed result is written
under ``runs/m6-128k/`` (git-ignored); the snapshot goes to ``runs/snapshots/m6_128k.tfss``.

Stages (run in this order; every stage is resumable and skips work whose result JSON exists, unless --force):

  build         ~128,000-token haystack prefix with the G2b filler generator (benchmarks/run_m2b_32k_quality.py Gen:
                varied irrelevant technical prose, unique section ids), 4 exact needles at 5 / 35 / 65 / 95 % depth,
                2 zero-lexical-overlap NoLiMa clues, 10 distractors, 6 question suffixes, manifest.json (token counts with
                the pinned llama.cpp tokenizer, insert token positions / depths, split-tokenization check, lexical-overlap
                audit, forbidden-word audit of the filler, window budget, SHA-256 of every file)
  warmup        one untimed prefill of the same prefix (OS page cache: the GGUF PLE rows the text touches; E: is an HDD)
  prefill       the measured 128k prefill on the live FPGA (ADR 0007 prefill map, Exact numerics), --snapshot-save, then
                Q1 appended in the same process (--append-prompt-file): the direct-continuation reference (--trace-out)
  restore       3 fresh processes --snapshot-load + nothing else (n-gen 0): restore-time median
  quality       Q1..Q6, each in a fresh process: --snapshot-load + the question suffix + greedy answer on the FPGA (decode map,
                --prefault-experts);
                Q1 also --trace-ref the direct run (every token and logits row compared); Q4 once more with --n-ctx 132,096
                (max_ctx invariance: same tokens / logits as at 131,072)
  prefill-fast  the same 128k prefill with --fast-math (timing / temperature; no snapshot)
  rep2          POST-HOC: Q1..Q6 again with --profile (warm page cache, run-to-run determinism on silicon)
  diagnose      POST-HOC: the inserted paragraphs without the 128k filler, Q5 / Q6 at effort low / high, tritfabric
                host-only + the llama.cpp oracle (long-context retrieval loss vs the model's latent hop)
  rescore       re-parse every result JSON from its raw .out / .err logs (nothing is re-run)
  report        markdown tables for reports/m6-128k-and-hardening.md
  all           build, warmup, prefill, restore, quality, prefill-fast, report

Pre-registered protocol (fixed before any 128k run):
  * Window: n_ctx = 131,072 (128k). Prefix = the G2b chat framing (system turn "Reasoning effort is set to low", user turn
    "<archive> ... </archive>") calibrated to 128,000 +- 150 tokens; every question suffix + 1,536 generated tokens fits.
  * Needles (RULER key -> value, exact lexical match with the question): GLACIER-27 @ 5 %, TUNDRA-64 @ 35 %, MESA-39 @ 65 %,
    FJORD-58 @ 95 % (depth = section index / sections); each key has a digit-swapped near-miss distractor elsewhere.
  * NoLiMa clues (NO content word shared with the question, audited in build): Acropolis -> Athens 2 sections after the 5 %
    needle, vegan -> no cheese 2 sections after the 65 % needle; each with two same-template distractors whose latent answers
    differ (Brandenburg Gate, Sagrada Familia; gluten-free, pescatarian).
  * Greedy decoding, max 1,536 generated tokens, stop at EOG; the model must end with "ANSWER: ...". Score = the target string
    inside the LAST "ANSWER:" line (case-insensitive); no ANSWER line = FAIL.
  * G6 quality clause PASS iff >= 5 / 6 items, exact needles >= 3 / 4, NoLiMa >= 1 / 2, and no degenerate output.
  * Snapshot clause: Q1 from the restored snapshot must equal the direct continuation bit for bit (tokens and every logits row);
    restore = median of 3 fresh-process --snapshot-load runs (page-cache state recorded, the file lives on the E: HDD).

FPGA arguments (default, --host-only drops them): --fpga --fpga-images runs/fpga-images-rebal --fpga-moe-host-share 4
--fpga-chunks 32, plus --fpga-prefill auto for the prefill stages (the rebal image has no prefill record: the WP-3.3 Exact /
fast-math prefill maps are packed from the GGUF at startup) and --fpga-prefill off for the snapshot runs (decode map only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # python -I drops the script directory from sys.path: import the G2b generator explicitly
import run_m2b_32k_quality as g2b  # noqa: E402

ROOT = HERE.parent
OUT = ROOT / "runs" / "m6-128k"
SNAP = ROOT / "runs" / "snapshots" / "m6_128k.tfss"
MODEL = g2b.MODEL
TF_EXE = ROOT / "host" / "build" / "pgo-use" / "tritfabric.exe"
LLAMA_TOKENIZE = g2b.LLAMA_BIN / "llama-tokenize.exe"
LLAMA_COMMIT = g2b.LLAMA_COMMIT
SEED = 6128
N_CTX = 131072
N_CTX_ALT = 132096            # max_ctx invariance check (Q4 answered once more in a 132,096-token engine)
N_GEN = 1536
TARGET_PREFIX_TOKENS = 128000
TOL_TOKENS = 150
THREADS = "12"
FPGA_IMAGES = "runs/fpga-images-rebal"
FPGA_ARGS: list[str] = []     # set in main(): [] with --host-only
TF_EXTRA: list[str] = []

# ------------------------------------------------------------------------------------------------
# Needles, NoLiMa clues, distractors, questions
# ------------------------------------------------------------------------------------------------

NEEDLES = [  # (planned depth, id, text)
    (0.05, "N05", "Registry note: the access key GLACIER-27 maps to the record code VAL-5307-MAGPIE."),
    (0.35, "N35", "Registry note: the access key TUNDRA-64 maps to the record code VAL-8124-CORMORANT."),
    (0.65, "N65", "Registry note: the access key MESA-39 maps to the record code VAL-2768-SANDPIPER."),
    (0.95, "N95", "Registry note: the access key FJORD-58 maps to the record code VAL-4093-KINGFISHER."),
]
NOLIMA = [  # (planned depth band, id, text): inserted 2 sections after the needle of the same band
    (0.05, "L05", "Actually, Ingrid Halvorsen lives right next to the Acropolis."),
    (0.65, "L65", "Since last spring, Tomas Ekberg has followed a strictly vegan diet."),
]
DISTRACTORS = [
    "Registry note: the access key GLACIER-72 maps to the record code VAL-6611-PUFFIN.",
    "Registry note: the access key TUNDRA-46 maps to the record code VAL-1352-CURLEW.",
    "Registry note: the access key MESA-93 maps to the record code VAL-7240-STARLING.",
    "Registry note: the access key FJORD-85 maps to the record code VAL-3586-NIGHTJAR.",
    "Registry note: the access key CANYON-31 maps to the record code VAL-9218-LAPWING.",
    "Registry note: the access key DELTA-77 maps to the record code VAL-4475-SKYLARK.",
    # same NoLiMa templates, different latent answers (Berlin, Barcelona; both diets allow cheese)
    "Actually, Pieter Janssen lives right next to the Brandenburg Gate.",
    "Actually, Lucia Ferraro lives right next to the Sagrada Familia.",
    "Since last spring, Hanna Vogel has followed a strictly gluten-free diet.",
    "Since last spring, Mikko Laine has followed a strictly pescatarian diet.",
]
QUERIES = [
    {"id": "Q1", "cls": "needle", "evidence": "N05", "kind": "exact needle, 5% depth",
     "q": "What record code does the access key GLACIER-27 map to?", "fmt": "ANSWER: <record code>",
     "targets": ["VAL-5307-MAGPIE"]},
    {"id": "Q2", "cls": "needle", "evidence": "N35", "kind": "exact needle, 35% depth",
     "q": "What record code does the access key TUNDRA-64 map to?", "fmt": "ANSWER: <record code>",
     "targets": ["VAL-8124-CORMORANT"]},
    {"id": "Q3", "cls": "needle", "evidence": "N65", "kind": "exact needle, 65% depth",
     "q": "What record code does the access key MESA-39 map to?", "fmt": "ANSWER: <record code>",
     "targets": ["VAL-2768-SANDPIPER"]},
    {"id": "Q4", "cls": "needle", "evidence": "N95", "kind": "exact needle, 95% depth",
     "q": "What record code does the access key FJORD-58 map to?", "fmt": "ANSWER: <record code>",
     "targets": ["VAL-4093-KINGFISHER"]},
    {"id": "Q5", "cls": "nolima", "evidence": "L05", "kind": "NoLiMa: Acropolis -> Athens (5% band)",
     "q": "Which person mentioned in the archive has been to Athens?", "fmt": "ANSWER: <full name>",
     "targets": ["Ingrid Halvorsen"]},
    {"id": "Q6", "cls": "nolima", "evidence": "L65", "kind": "NoLiMa: vegan -> no cheese (65% band)",
     "q": "Which person mentioned in the archive should not be served cheese?", "fmt": "ANSWER: <full name>",
     "targets": ["Tomas Ekberg"]},
]
# never in the filler: words that would alias a key, an answer, a NoLiMa hop or a distractor
FORBIDDEN = ["glacier", "tundra", "mesa", "fjord", "canyon", "delta", "registry", "magpie", "cormorant", "sandpiper",
             "kingfisher", "puffin", "curlew", "starling", "nightjar", "lapwing", "skylark", "ingrid", "halvorsen", "acropolis",
             "athens", "athenian", "greece", "greek", "parthenon", "tomas", "ekberg", "vegan", "vegetarian", "cheese", "dairy",
             "milk", "diet", "gluten", "pescatarian", "pieter", "janssen", "brandenburg", "berlin", "lucia", "ferraro", "sagrada",
             "barcelona", "hanna", "vogel", "mikko", "laine"]
RESERVED_NUMBERS = g2b.RESERVED_NUMBERS | {5307, 8124, 2768, 4093, 6611, 1352, 7240, 3586, 9218, 4475}
STOPWORDS = {"a", "an", "the", "to", "of", "in", "on", "at", "by", "for", "with", "has", "have", "had", "been", "be", "is", "are",
             "was", "were", "which", "who", "what", "should", "not", "and", "or", "that", "this", "it", "its", "his", "her", "their"}


class Gen6(g2b.Gen):
    """The G2b section generator, avoiding the M6 reserved numbers as well."""

    def _num(self, lo, hi):
        while True:
            v = self.rng.randint(lo, hi)
            if v not in RESERVED_NUMBERS:
                return v


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------

def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p: Path, s: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(s.encode("utf-8"))
    return p


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def tokenize(text: str) -> list[int]:
    tmp = OUT / "_tok.txt"
    write(tmp, text)
    r = subprocess.run([str(LLAMA_TOKENIZE), "-m", str(MODEL), "-f", str(tmp), "--ids", "--log-disable"],
                       capture_output=True, text=True, check=True)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("[")][-1]
    return json.loads(line)


def find_sub(hay: list[int], needle: list[int]) -> int:
    n = len(needle)
    first = needle[0]
    for i in range(len(hay) - n + 1):
        if hay[i] == first and hay[i:i + n] == needle:
            return i
    return -1


def content_words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOPWORDS}


def tf_cmd(*args: str, fpga_prefill: str | None = None) -> list[str]:
    c = [str(TF_EXE), "--model", str(MODEL), "--priority", "high", *args]
    if FPGA_ARGS:
        c += FPGA_ARGS + (["--fpga-prefill", fpga_prefill] if fpga_prefill else [])
    return c + TF_EXTRA


def run(cmd: list[str], stem: Path) -> dict:
    return g2b.run_logged(cmd, stem)


def gen_text(out: str) -> str:
    """The generated text: everything between the last log line before the decode summary and the summary. The CLI prints
    one empty line before the first piece; with --profile a per-op table (ending in its "    QSA: ..." line) may be the last
    thing printed before the generation starts."""
    m = re.search(r"\n\n\[tritfabric\] decode: ", out)
    if not m:
        return ""
    head = out[:m.start()]
    last = max(head.rfind("\n[fpga]"), head.rfind("\n[tritfabric]"), head.rfind("\n    QSA: "), head.rfind("[tritfabric] model"))
    nl = head.find("\n", last + 1)
    return head[nl + 2:] if nl >= 0 else ""


def parse(out: str) -> dict:
    """g2b.parse_tf (prefill / snapshot / decode lines) + the M6 lines."""
    d = g2b.parse_tf(out)
    if "gen_tokens" in d:
        d["text"] = gen_text(out)
    m = re.search(r"\[tritfabric\] append prefill: (\d+) tokens in ([\d.]+) ms = ([\d.]+) tok/s", out)
    if m:
        d.update(append_tokens=int(m[1]), append_ms=float(m[2]))
    m = re.search(r"\[tritfabric\] FPGA ready in (\d+) ms", out)
    if m:
        d["fpga_ready_ms"] = int(m[1])
    m = re.search(r"\[fpga\] die temperature \(session so far, 1 Hz through the prefill\): start ([\d.]+) C, peak ([\d.]+) C, "
                  r"now ([\d.]+) C \((\d+) samples\)", out)
    if m:
        d.update(prefill_temp_start_c=float(m[1]), prefill_temp_peak_c=float(m[2]), prefill_temp_end_c=float(m[3]),
                 prefill_temp_samples=int(m[4]))
    m = re.search(r"\[fpga\] prefill: fpga_wait ([\d.]+) ms/tok \| pcie_sync ([\d.]+) ms/tok .*?\| dev_busy ([\d.]+) ms/tok .*?"
                  r"hot_hit ([\d.]+)% .*?\| PCIe up ([\d.]+) \+ down ([\d.]+) MB/tok", out)
    if m:
        d.update(pf_fpga_wait_ms=float(m[1]), pf_pcie_sync_ms=float(m[2]), pf_dev_busy_ms=float(m[3]), pf_hot_hit_pct=float(m[4]),
                 pf_pcie_up_mb=float(m[5]), pf_pcie_down_mb=float(m[6]))
    m = re.search(r"\[fpga\] prefill bytes/tok: host ([\d.]+) MB \+ FPGA DDR4 ([\d.]+) MB \+ PCIe ([\d.]+) MB = ([\d.]+) MB", out)
    if m:
        d.update(pf_host_mb=float(m[1]), pf_ddr_mb=float(m[2]), pf_pcie_mb=float(m[3]), pf_all_mb=float(m[4]))
    m = re.search(r"\[fpga\] decode bytes/tok: host ([\d.]+) MB \+ FPGA DDR4 ([\d.]+) MB \+ PCIe ([\d.]+) MB = ([\d.]+) MB", out)
    if m:
        d.update(dec_host_mb=float(m[1]), dec_ddr_mb=float(m[2]), dec_pcie_mb=float(m[3]), dec_all_mb=float(m[4]))
    m = re.search(r"\[fpga\] decode: fpga_wait ([\d.]+) ms/tok \| pcie_sync ([\d.]+) ms/tok", out)
    if m:
        d.update(dec_fpga_wait_ms=float(m[1]), dec_pcie_sync_ms=float(m[2]))
    m = re.search(r"\[fpga\] phase -> prefill: .*? in ([\d.]+) s", out)
    if m:
        d["switch_in_s"] = float(m[1])
    m = re.search(r"\[tritfabric\] memory: peak working set (\d+) MiB, peak private commit (\d+) MiB \(state (\d+) MiB incl\. "
                  r"full Q8 KV (\d+) MiB at n_ctx (\d+), workspace (\d+) MiB, host FOR-32 (\d+) MiB\)", out)
    if m:
        d.update(peak_ws_mib=int(m[1]), peak_commit_mib=int(m[2]), state_mib=int(m[3]), kv_mib=int(m[4]), n_ctx=int(m[5]),
                 workspace_mib=int(m[6]), for32_mib=int(m[7]))
    m = re.search(r"\[trace\] vs \S+: greedy tokens (\d+) / (\d+) identical", out)
    if m:
        d.update(trace_tokens_equal=int(m[1]), trace_tokens=int(m[2]))
    m = re.search(r"\[trace\] verdict: (BIT-IDENTICAL|DIFFERS) \((\d+) tokens, (\d+) / (\d+) logits rows bit-identical\)", out)
    if m:
        d.update(trace_verdict=m[1], trace_rows_bit=int(m[3]), trace_rows=int(m[4]))
    m = re.search(r"\[tritfabric\] prefill incl\. ADR 0007 phase switches: .*?, peak RSS (\d+) MiB", out)
    if m:
        d["prefill_peak_rss_mib"] = int(m[1])
    # per-op prefill profile (--profile): "  prefill per-op QPC profile ..." table rows "    <op> <ms> <ms/tok> ..."
    prof = re.search(r"\n  prefill per-op QPC profile \(.*?\):\n(.*?)\n    \(gap\)", out, re.S)
    if prof:
        ops = {}
        for ln in prof[1].splitlines()[1:]:
            f = ln.split()
            if len(f) >= 3:
                try:
                    ops[f[0]] = {"ms": float(f[1]), "ms_tok": float(f[2])}
                except ValueError:
                    pass
        d["prefill_ops"] = ops
    return d


def score(q: dict, text: str) -> dict:
    return g2b.score(q, text)


def degenerate(text: str) -> bool:
    """A long repetition of one short line = degenerate output (recorded, fails the G6 quality clause)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 12:
        return False
    tail = lines[-12:]
    return len(set(tail)) <= 2


# ------------------------------------------------------------------------------------------------
# stage: build
# ------------------------------------------------------------------------------------------------

def assemble(body: list[str]) -> tuple[str, list[dict]]:
    """Needles / NoLiMa clues / distractors as standalone paragraphs between sections; positions depend only on len(body)."""
    r = random.Random(SEED + 1)
    nb = len(body)
    inserts = []
    for depth, nid, text in NEEDLES:
        inserts.append({"idx": round(depth * nb), "order": 0, "kind": "needle", "id": nid, "planned_depth": depth, "text": text})
    for depth, nid, text in NOLIMA:
        inserts.append({"idx": round(depth * nb) + 2, "order": 1, "kind": "nolima", "id": nid, "planned_depth": depth, "text": text})
    used = {x["idx"] for x in inserts}
    for j, text in enumerate(DISTRACTORS):
        while True:
            i = r.randint(int(0.03 * nb), int(0.97 * nb))
            if all(abs(i - u) >= 3 for u in used):
                break
        used.add(i)
        inserts.append({"idx": i, "order": 2 + j, "kind": "distractor", "id": f"D{j + 1:02d}", "planned_depth": None, "text": text})
    pieces = list(body)
    for x in sorted(inserts, key=lambda x: (-x["idx"], -x["order"])):
        pieces.insert(x["idx"], x["text"])
    return "\n\n".join(pieces), inserts


def prefix_of(doc: str) -> str:
    return g2b.SYSTEM + g2b.USER_OPEN + doc + g2b.USER_CLOSE_DOC


def stage_build(args) -> None:
    man_p = OUT / "manifest.json"
    if load_json(man_p) and not args.force:
        print("[build] manifest.json exists (use --force to rebuild)")
        return
    master = random.Random(SEED)
    gen = Gen6(random.Random(master.randint(0, 2**31)), "M6")
    sections = [gen.section_text() for _ in range(int(TARGET_PREFIX_TOKENS / 200) + 120)]
    lowered = "\n".join(sections).lower()
    for w in FORBIDDEN:
        if re.search(rf"\b{re.escape(w)}\b", lowered):
            raise RuntimeError(f"forbidden word {w!r} in the M6 filler")
    for w in g2b.FORBIDDEN:  # the G2b list as well (its answers / hops must not leak either)
        if re.search(rf"\b{re.escape(w)}\b", lowered):
            raise RuntimeError(f"G2b forbidden word {w!r} in the M6 filler")
    # calibrate the number of sections: full prefix (framing + inserts) = 128,000 +- 150 tokens
    probe = len(tokenize("\n\n".join(sections[:120])))
    per_sec = probe / 120
    n = int(TARGET_PREFIX_TOKENS / per_sec)
    tried: dict[int, int] = {}
    for it in range(10):
        n = max(10, min(n, len(sections)))
        if n in tried:  # oscillating between two section counts: take the closer one
            break
        doc, inserts = assemble(sections[:n])
        tried[n] = len(tokenize(prefix_of(doc)))
        print(f"[build] calibration {it}: {n} sections -> {tried[n]} tokens", flush=True)
        if abs(tried[n] - TARGET_PREFIX_TOKENS) <= TOL_TOKENS:
            break
        step = round((TARGET_PREFIX_TOKENS - tried[n]) / per_sec)
        n += step if step != 0 else (1 if tried[n] < TARGET_PREFIX_TOKENS else -1)
    n = min(tried, key=lambda k: abs(tried[k] - TARGET_PREFIX_TOKENS))
    if abs(tried[n] - TARGET_PREFIX_TOKENS) > 2 * TOL_TOKENS:
        raise RuntimeError(f"calibration did not converge: {tried}")
    body = sections[:n]
    doc, inserts = assemble(body)
    prefix = prefix_of(doc)
    write(OUT / "prefix.txt", prefix)
    prefix_ids = tokenize(prefix)
    # every key / answer / clue string exactly where it was inserted (once)
    for x in inserts:
        if prefix.count(x["text"]) != 1:
            raise RuntimeError(f"insert {x['id']} occurs {prefix.count(x['text'])} times")
    for q in QUERIES:
        for t in q["targets"]:
            if prefix.count(t) != 1:
                raise RuntimeError(f"target {t!r} of {q['id']} occurs {prefix.count(t)} times in the prefix")
    # token positions of every insert
    ins_out = []
    for x in sorted(inserts, key=lambda x: prefix.index(x["text"])):
        ids = tokenize(x["text"])
        pos = find_sub(prefix_ids, ids)
        how = "subsequence"
        if pos < 0:
            pos = len(tokenize(prefix[:prefix.index(x["text"])]))
            how = "prefix-tokenization"
        ins_out.append({**{k: v for k, v in x.items() if k not in ("order",)}, "token_pos": pos, "token_pos_method": how,
                        "depth_frac": round(pos / len(prefix_ids), 4), "tokens_before_end_of_prefix": len(prefix_ids) - pos,
                        "n_tokens": len(ids)})
    # NoLiMa lexical-overlap audit (content words; function words in STOPWORDS only)
    ev = {nid: text for _, nid, text in NEEDLES + NOLIMA}
    overlap = {}
    for q in QUERIES:
        if q["cls"] == "nolima":
            overlap[q["id"]] = sorted(content_words(q["q"]) & content_words(ev[q["evidence"]]))
            if overlap[q["id"]]:
                raise RuntimeError(f"{q['id']} shares content words with its clue: {overlap[q['id']]}")
    # question suffixes, split tokenization, window budget
    q_entries = []
    for q in QUERIES:
        suf = g2b.question_suffix(q)
        write(OUT / f"{q['id']}.txt", suf)
        write(OUT / f"{q['id']}.full.txt", prefix + suf)
        suf_ids = tokenize(suf)
        full_ids = tokenize(prefix + suf)
        budget = len(full_ids) + N_GEN
        if budget > N_CTX:
            raise RuntimeError(f"{q['id']}: {len(full_ids)} prompt + {N_GEN} generated > {N_CTX}")
        q_entries.append({"id": q["id"], "cls": q["cls"], "kind": q["kind"], "evidence": q["evidence"], "targets": q["targets"],
                          "suffix_tokens": len(suf_ids), "full_tokens": len(full_ids), "window_budget": budget,
                          "split_tokenization_identical": prefix_ids + suf_ids == full_ids,
                          "sha256_suffix": sha256(OUT / f"{q['id']}.txt"), "sha256_full": sha256(OUT / f"{q['id']}.full.txt")})
    sents = [x for sec in body for x in re.split(r"(?<=\.) ", sec) if len(x) > 30]
    words = " ".join(body).split()
    grams = [tuple(words[i:i + 8]) for i in range(len(words) - 8)]
    manifest = {
        "seed": SEED, "effort": g2b.EFFORT, "n_ctx": N_CTX, "n_gen": N_GEN, "target_prefix_tokens": TARGET_PREFIX_TOKENS,
        "tokenizer": f"llama.cpp llama-tokenize @ {LLAMA_COMMIT} ({LLAMA_TOKENIZE})", "model": str(MODEL),
        "filler_generator": {"file": "benchmarks/run_m2b_32k_quality.py", "sha256": sha256(HERE / "run_m2b_32k_quality.py")},
        "prefix_tokens": len(prefix_ids), "prefix_chars": len(prefix), "n_sections": n, "sha256_prefix": sha256(OUT / "prefix.txt"),
        "diversity": {"sentences": len(sents), "unique_sentence_ratio": round(len(set(sents)) / len(sents), 4),
                      "distinct_8gram_ratio": round(len(set(grams)) / len(grams), 4), "unique_sections": len(set(body)) == len(body)},
        "inserts": ins_out, "queries": q_entries, "nolima_overlap": overlap,
        "forbidden_words_checked": len(FORBIDDEN) + len(g2b.FORBIDDEN),
    }
    write(man_p, json.dumps(manifest, indent=2))
    print(f"[build] prefix {len(prefix_ids)} tokens ({n} sections), inserts at "
          f"{[(x['id'], x['token_pos'], x['depth_frac']) for x in ins_out if x['kind'] != 'distractor']}", flush=True)
    print(f"[build] queries: {[(e['id'], e['full_tokens'], e['split_tokenization_identical']) for e in q_entries]}", flush=True)


# ------------------------------------------------------------------------------------------------
# stage: warmup / prefill / prefill-fast
# ------------------------------------------------------------------------------------------------

def need_build() -> dict:
    man = load_json(OUT / "manifest.json")
    if not man:
        raise SystemExit("run the build stage first")
    return man


def stage_warmup(args) -> None:
    need_build()
    p = OUT / "warmup.json"
    if load_json(p) and not args.force:
        return
    print("[warmup] untimed 128k prefill (page cache)", flush=True)
    r = run(tf_cmd("--prompt-file", str(OUT / "prefix.txt"), "--special", "--n-ctx", str(N_CTX), "--n-gen", "0",
                   "--threads", THREADS, "--threads-prefill", THREADS, fpga_prefill="auto"), OUT / "warmup")
    r.update(parse(r["stdout"]))
    write(p, json.dumps(r, indent=2))
    print(f"    -> {r.get('prefill_tokens')} tok in {r.get('prefill_ms')} ms", flush=True)


def stage_prefill(args) -> None:
    need_build()
    p = OUT / "prefill.json"
    if load_json(p) and SNAP.exists() and not args.force:
        print("[prefill] done (use --force to redo)")
        return
    q1 = QUERIES[0]
    print("[prefill] 128k prefill (Exact) + snapshot save + Q1 appended in the same process", flush=True)
    r = run(tf_cmd("--prompt-file", str(OUT / "prefix.txt"), "--special", "--n-ctx", str(N_CTX), "--n-gen", str(N_GEN),
                   "--threads", THREADS, "--threads-prefill", THREADS, "--profile",
                   "--snapshot-save", str(SNAP), "--append-prompt-file", str(OUT / f"{q1['id']}.txt"),
                   "--trace-out", str(OUT / "Q1_direct.trace"), *(["--fpga-temp-log", str(OUT / "prefill_temp.csv")] if FPGA_ARGS else []),
                   fpga_prefill="auto"), OUT / "prefill")
    r.update(parse(r["stdout"]))
    r["score"] = score(q1, r.get("text", ""))
    r["degenerate"] = degenerate(r.get("text", ""))
    r["snapshot_bytes"] = SNAP.stat().st_size if SNAP.exists() else None
    write(p, json.dumps(r, indent=2))
    print(f"    -> prefill {r.get('prefill_tokens')} tok in {r.get('prefill_ms')} ms ({r.get('prefill_tps')} tok/s), snapshot "
          f"{r.get('snap_mb')} MB saved in {r.get('snap_save_ms')} ms; Q1 direct {r['score']}", flush=True)


def stage_prefill_fast(args) -> None:
    need_build()
    p = OUT / "prefill_fast.json"
    if load_json(p) and not args.force:
        return
    print("[prefill-fast] 128k prefill with --fast-math (timing only)", flush=True)
    r = run(tf_cmd("--prompt-file", str(OUT / "prefix.txt"), "--special", "--n-ctx", str(N_CTX), "--n-gen", "0",
                   "--threads", THREADS, "--threads-prefill", THREADS, "--profile", "--fast-math",
                   *(["--fpga-temp-log", str(OUT / "prefill_fast_temp.csv")] if FPGA_ARGS else []), fpga_prefill="auto"),
            OUT / "prefill_fast")
    r.update(parse(r["stdout"]))
    write(p, json.dumps(r, indent=2))
    print(f"    -> {r.get('prefill_tokens')} tok in {r.get('prefill_ms')} ms ({r.get('prefill_tps')} tok/s)", flush=True)


# ------------------------------------------------------------------------------------------------
# stage: restore / quality
# ------------------------------------------------------------------------------------------------

def stage_restore(args) -> None:
    if not SNAP.exists():
        raise SystemExit(f"{SNAP} missing: run the prefill stage")
    for k in range(1, args.restore_reps + 1):
        p = OUT / f"restore_r{k}.json"
        if load_json(p) and not args.force:
            continue
        # host state only: the restore needs no device (the FPGA holds weights, never sequence state)
        r = run([str(TF_EXE), "--model", str(MODEL), "--priority", "high", "--snapshot-load", str(SNAP), "--n-ctx", str(N_CTX),
                 "--n-gen", "0", "--threads", THREADS], OUT / f"restore_r{k}")
        r.update(parse(r["stdout"]))
        write(p, json.dumps(r, indent=2))
        print(f"[restore] rep {k}: {r.get('snap_tokens')} tokens, {r.get('snap_mb')} MB in {r.get('snap_load_ms')} ms", flush=True)


def stage_quality(args) -> None:
    if not SNAP.exists():
        raise SystemExit(f"{SNAP} missing: run the prefill stage")
    jobs = [(q, f"{q['id']}", N_CTX) for q in QUERIES] + [(QUERIES[3], "Q4_ctx132096", N_CTX_ALT)]
    for q, stem, n_ctx in jobs:
        p = OUT / f"{stem}.json"
        if load_json(p) and not args.force:
            continue
        extra: list[str] = []
        if stem == "Q1":
            extra = ["--trace-out", str(OUT / "Q1_snapshot.trace"), "--trace-ref", str(OUT / "Q1_direct.trace")]
        if stem == "Q4_ctx132096":
            if not (OUT / "Q4_131072.trace").exists():
                raise SystemExit("Q4 at 131,072 must run first")
            extra = ["--trace-ref", str(OUT / "Q4_131072.trace")]
        if stem == "Q4":
            extra = ["--trace-out", str(OUT / "Q4_131072.trace")]
        print(f"[quality] {stem} (n_ctx {n_ctx})", flush=True)
        # --prefault-experts: a fresh process would otherwise take first-touch soft faults on the mapped expert pages
        # during the decode (~0.1 ms per first-used expert); it changes timing only, never numerics
        r = run(tf_cmd("--snapshot-load", str(SNAP), "--prompt-file", str(OUT / f"{q['id']}.txt"), "--special",
                       "--n-ctx", str(n_ctx), "--n-gen", str(N_GEN), "--threads", THREADS, "--threads-prefill", THREADS,
                       "--prefault-experts", *extra, fpga_prefill="off"), OUT / stem)
        r.update(parse(r["stdout"]))
        r["score"] = score(q, r.get("text", ""))
        r["degenerate"] = degenerate(r.get("text", ""))
        write(p, json.dumps(r, indent=2))
        print(f"    -> {r['score']} | {r.get('gen_tokens')} tok at {r.get('decode_tps')} tok/s"
              f"{' | trace ' + str(r.get('trace_verdict')) if r.get('trace_verdict') else ''}", flush=True)


def stage_rep2(args) -> None:
    """POST-HOC: a second pass of Q1..Q6 from the snapshot with --profile (page cache now warm for the generated n-grams'
    PLE rows), checking run-to-run determinism on silicon: identical answer text for every item, bit-identical tokens and
    logits rows for Q1 / Q4 (--trace-ref to the first pass)."""
    if not SNAP.exists():
        raise SystemExit(f"{SNAP} missing: run the prefill stage")
    for q in QUERIES:
        stem = f"{q['id']}_r2"
        p = OUT / f"{stem}.json"
        if load_json(p) and not args.force:
            continue
        ref = {"Q1": OUT / "Q1_snapshot.trace", "Q4": OUT / "Q4_131072.trace"}.get(q["id"])
        extra = ["--trace-ref", str(ref)] if ref and ref.exists() else []
        print(f"[rep2] {q['id']}", flush=True)
        r = run(tf_cmd("--snapshot-load", str(SNAP), "--prompt-file", str(OUT / f"{q['id']}.txt"), "--special",
                       "--n-ctx", str(N_CTX), "--n-gen", str(N_GEN), "--threads", THREADS, "--threads-prefill", THREADS,
                       "--prefault-experts", "--profile", *extra, fpga_prefill="off"), OUT / stem)
        r.update(parse(r["stdout"]))
        r["score"] = score(q, r.get("text", ""))
        first = load_json(OUT / f"{q['id']}.json") or {}
        r["same_text_as_pass1"] = bool(first) and first.get("text") == r.get("text")
        m = re.search(r"\n  decode per-op QPC profile \(.*?\):\n(.*?)\n    \(gap\)", r["stdout"], re.S)
        if m:
            for ln in m[1].splitlines()[1:]:
                f = ln.split()
                if f and f[0] == "ple":
                    r["decode_ple_ms_tok"] = float(f[2])
        write(p, json.dumps(r, indent=2))
        print(f"    -> {r['score']['pass']} | {r.get('gen_tokens')} tok at {r.get('decode_tps')} tok/s (pass 1: {first.get('decode_tps')}), "
              f"ple {r.get('decode_ple_ms_tok')} ms/tok, same text {r['same_text_as_pass1']}"
              f"{' | trace ' + str(r.get('trace_verdict')) if r.get('trace_verdict') else ''}", flush=True)


def stage_diagnose(args) -> None:
    """POST-HOC (added after Q5 failed; NOT part of the pre-registered gate): is the Q5 miss a long-context retrieval loss
    or the model's latent hop? The 16 inserted paragraphs (needles, NoLiMa clues, distractors) in their haystack order,
    WITHOUT the 128k filler (short context: every token attended), asked Q5 / Q6 at reasoning effort low (as
    pre-registered) and high, on tritfabric host-only (oracle numerics) and on the llama.cpp oracle. Greedy, so every
    cell is deterministic."""
    man = need_build()
    ddir = OUT / "diagnose"
    paras = [x["text"] for x in sorted(man["inserts"], key=lambda x: x["token_pos"])]
    qmap = {q["id"]: q for q in QUERIES}
    for qid in ("Q5", "Q6"):
        q = qmap[qid]
        for effort in ("low", "high"):
            system = f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
            prompt = system + g2b.USER_OPEN + "\n\n".join(paras) + g2b.USER_CLOSE_DOC + g2b.question_suffix(q)
            pf = write(ddir / f"{qid}-short-{effort}.txt", prompt)
            for eng in ("tf", "llama"):
                stem = ddir / f"{qid}-short-{effort}-{eng}"
                jp = Path(f"{stem}.json")
                if load_json(jp) and not args.force:
                    continue
                if eng == "tf":
                    r = run([str(TF_EXE), "--model", str(MODEL), "--priority", "high", "--prompt-file", str(pf), "--special",
                             "--n-ctx", "4096", "--n-gen", str(N_GEN), "--threads", THREADS, "--threads-prefill", THREADS], stem)
                    r.update(parse(r["stdout"]))
                else:
                    r = run(g2b.llama_cmd(pf, 4096, N_GEN, False, special_out=True), stem)
                    r.update(g2b.parse_llama(r["stderr"], r["stdout"]))
                r["score"] = score(q, r.get("text", ""))
                write(jp, json.dumps(r, indent=2))
                print(f"[diagnose] {qid} short effort={effort} {eng}: {r['score']}", flush=True)


def stage_rescore(args) -> None:
    stems = ["warmup", "prefill", "prefill_fast"] + [f"restore_r{k}" for k in range(1, 10)] + [q["id"] for q in QUERIES] + ["Q4_ctx132096"]
    qmap = {q["id"]: q for q in QUERIES}
    for stem in stems:
        jp = OUT / f"{stem}.json"
        r = load_json(jp)
        if not r or not (OUT / f"{stem}.out").exists():
            continue
        r["stdout"] = g2b.read_log(OUT / f"{stem}.out")
        r["stderr"] = g2b.read_log(OUT / f"{stem}.err")
        r.update(parse(r["stdout"]))
        q = qmap.get(stem) or (qmap["Q1"] if stem == "prefill" else qmap["Q4"] if stem == "Q4_ctx132096" else None)
        if q:
            r["score"] = score(q, r.get("text", ""))
            r["degenerate"] = degenerate(r.get("text", ""))
            print(f"[rescore] {stem}: {r['score']}")
        write(jp, json.dumps(r, indent=2))


# ------------------------------------------------------------------------------------------------
# stage: report
# ------------------------------------------------------------------------------------------------

def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def stage_report(args) -> None:
    man = load_json(OUT / "manifest.json") or {}
    ins = {x["id"]: x for x in man.get("inserts", [])}
    print(f"## 128k haystack\n\nprefix {man.get('prefix_tokens')} tokens ({man.get('n_sections')} sections, {man.get('prefix_chars')} chars), "
          f"n_ctx {N_CTX}, diversity {man.get('diversity')}, SHA-256 `{str(man.get('sha256_prefix'))[:16]}...`\n")
    print("| Insert | Kind | Planned depth | Token pos | Depth | Tokens before the question |")
    print("|---|---|---:|---:|---:|---:|")
    for x in man.get("inserts", []):
        if x["kind"] != "distractor":
            print(f"| {x['id']} | {x['kind']} | {x['planned_depth']} | {x['token_pos']:,} | {100 * x['depth_frac']:.1f}% | "
                  f"{x['tokens_before_end_of_prefix']:,} |")
    print(f"\nNoLiMa content-word overlap with the clue: {man.get('nolima_overlap')}\n")
    print("## Quality (from the restored snapshot, live FPGA 1768)\n")
    print("| Item | Kind | Evidence pos | Score | Final answer (verbatim) | Gen tok | EOG | Restore ms | Decode tok/s | Host GB/tok | "
          "all MB/tok |")
    print("|---|---|---:|---|---|---:|---|---:|---:|---:|---:|")
    tot = {"needle": [0, 0], "nolima": [0, 0]}
    degen = False
    for q in QUERIES:
        r = load_json(OUT / f"{q['id']}.json")
        if not r:
            continue
        s = r["score"]
        tot[q["cls"]][0] += int(s["pass"])
        tot[q["cls"]][1] += 1
        degen = degen or bool(r.get("degenerate"))
        pos = ins.get(q["evidence"], {}).get("token_pos")
        pos = f"{pos:,}" if isinstance(pos, int) else "?"
        print(f"| {q['id']} | {q['kind']} | {pos} | {s['correct']}/{s['total']} {'PASS' if s['pass'] else 'FAIL'} | "
              f"`{s['answer']}` | {r.get('gen_tokens')} | {r.get('stopped_eog')} | {r.get('snap_load_ms')} | {r.get('decode_tps')} | "
              f"{r.get('gb_per_tok')} | {r.get('dec_all_mb')} |")
    n_ok = tot["needle"][0] + tot["nolima"][0]
    n_all = tot["needle"][1] + tot["nolima"][1]
    gate = n_ok >= 5 and tot["needle"][0] >= 3 and tot["nolima"][0] >= 1 and not degen and n_all == 6
    print(f"\nitems {n_ok}/{n_all} (needles {tot['needle'][0]}/{tot['needle'][1]}, NoLiMa {tot['nolima'][0]}/{tot['nolima'][1]}), "
          f"degenerate output: {degen} -> G6 quality clause {'PASS' if gate else 'FAIL'}\n")
    pf = load_json(OUT / "prefill.json") or {}
    q1 = load_json(OUT / "Q1.json") or {}
    q4b = load_json(OUT / "Q4_ctx132096.json") or {}
    print("## Snapshot\n")
    print(f"- prefill (Exact, live FPGA): {pf.get('prefill_tokens')} tok in {pf.get('prefill_ms')} ms = {pf.get('prefill_tps')} tok/s; "
          f"incl. ADR 0007 switches {pf.get('prefill_incl_switch_ms')} ms; temperature {pf.get('prefill_temp_start_c')} -> peak "
          f"{pf.get('prefill_temp_peak_c')} C ({pf.get('prefill_temp_samples')} samples); peak RSS {pf.get('prefill_peak_rss_mib')} MiB; "
          f"bytes/tok host {pf.get('pf_host_mb')} + DDR4 {pf.get('pf_ddr_mb')} + PCIe {pf.get('pf_pcie_mb')} = {pf.get('pf_all_mb')} MB")
    print(f"- snapshot: {pf.get('snap_tokens')} tokens, {pf.get('snap_mb')} MB ({pf.get('snapshot_bytes')} B), saved in "
          f"{pf.get('snap_save_ms')} ms")
    loads = [(load_json(OUT / f"restore_r{k}.json") or {}).get("snap_load_ms") for k in range(1, 10)]
    loads = [x for x in loads if x is not None]
    print(f"- restore (fresh process, --snapshot-load): {loads} ms -> median {med(loads)} ms")
    print(f"- Q1 direct (same process, appended after the save): {pf.get('score')}, {pf.get('gen_tokens')} tok")
    print(f"- Q1 snapshot vs direct: {q1.get('trace_verdict')} ({q1.get('trace_tokens_equal')}/{q1.get('trace_tokens')} tokens, "
          f"{q1.get('trace_rows_bit')}/{q1.get('trace_rows')} logits rows bit-identical)")
    print(f"- Q4 n_ctx 132,096 vs 131,072: {q4b.get('trace_verdict')} ({q4b.get('trace_rows_bit')}/{q4b.get('trace_rows')} rows)")
    pff = load_json(OUT / "prefill_fast.json") or {}
    wu = load_json(OUT / "warmup.json") or {}
    print(f"- warm-up pass: {wu.get('prefill_ms')} ms; --fast-math prefill: {pff.get('prefill_tokens')} tok in {pff.get('prefill_ms')} ms "
          f"= {pff.get('prefill_tps')} tok/s, temp peak {pff.get('prefill_temp_peak_c')} C")
    if pf.get("prefill_ops"):
        print("\n## 128k prefill per-op profile (Exact)\n")
        print("| op | ms | ms/tok |")
        print("|---|---:|---:|")
        for op, v in pf["prefill_ops"].items():
            print(f"| {op} | {v['ms']:.1f} | {v['ms_tok']:.3f} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["build", "warmup", "prefill", "restore", "quality", "prefill-fast", "rep2", "diagnose", "rescore",
                                      "report", "all"])
    ap.add_argument("--out", default=None, help="result tree (default runs/m6-128k)")
    ap.add_argument("--snapshot", default=None, help="snapshot path (default runs/snapshots/m6_128k.tfss)")
    ap.add_argument("--tf-exe", default=None, help="tritfabric.exe (default host/build/pgo-use)")
    ap.add_argument("--tf-extra", default="", help="extra tritfabric arguments")
    ap.add_argument("--host-only", action="store_true", help="no FPGA arguments (dry runs)")
    ap.add_argument("--fpga-images", default=FPGA_IMAGES)
    ap.add_argument("--restore-reps", type=int, default=3)
    ap.add_argument("--force", action="store_true", help="redo a stage whose result exists")
    args = ap.parse_args()
    global OUT, SNAP, TF_EXE, TF_EXTRA, FPGA_ARGS
    if args.out:
        OUT = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    if args.snapshot:
        SNAP = Path(args.snapshot) if Path(args.snapshot).is_absolute() else ROOT / args.snapshot
    if args.tf_exe:
        TF_EXE = Path(args.tf_exe) if Path(args.tf_exe).is_absolute() else ROOT / args.tf_exe
    TF_EXTRA = args.tf_extra.split()
    FPGA_ARGS = [] if args.host_only else ["--fpga", "--fpga-images", args.fpga_images, "--fpga-moe-host-share", "4", "--fpga-chunks", "32"]
    OUT.mkdir(parents=True, exist_ok=True)
    stages = (["build", "warmup", "prefill", "restore", "quality", "prefill-fast", "report"] if args.stage == "all" else [args.stage])
    for st in stages:
        globals()["stage_" + st.replace("-", "_")](args)


if __name__ == "__main__":
    main()
