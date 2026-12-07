# M2b / WP-0.3: 32k RULER + NoLiMa + multi-hop quality screening and 3-rep baselines (Gate G2b)

> Status: measured 2026-12-07 on the target host (i7-5820K, 6C/12T Haswell-E, 32 GB DDR4-2133
> 4-channel). Harness: `benchmarks/run_m2b_32k_quality.py` (stdlib-only, seed 42). Every prompt,
> command, raw stdout/stderr, and parsed JSON is under `runs/m2b-quality/` (git-ignored).
>
> **Result.** Retrieval at 32k shows **no silent long-context collapse**:
> - **RULER:** 7/7 (multi-needle 4/4, targeted 3/3).
> - **NoLiMa:** 3/3 (zero lexical overlap, with same-template distractors).
> - **Multi-hop:** 0/1. The custodian was right, but the checksum was **5682 instead of 5882**.
>
> A post-hoc diagnostic (§4) reproduces the identical 5682 error **without any long context**, on
> both engines, at effort `high`. So it is a model composition fragility, not a retrieval loss.
> Under the **pre-registered rule the G2b quality clause is NOT passed** (multi-hop 1/1 was
> required). See §6 for the verdict and what closing the gate needs.
>
> **Baselines.** All are 3-rep medians at 6 decode threads.
> - **Decode:** `tritfabric pgo-use` runs 14.1 / 14.0 / 13.9 tok/s at short / 6.4k / 14.8k context.
>   `llama.cpp` runs 8.1 / 7.1 / 7.3 tok/s, so tritfabric is **1.7–2.0× faster**.
> - **32k:** tritfabric decodes at 11.1 tok/s and prefills at 44.3 tok/s (median of the 3 suites).

## 1. Pins, binaries, protocol

| Item | Value |
|---|---|
| Model | `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf` (Qwen4-35B-A3B ternary, SHA-256 `100ba4d5…c637`) |
| TritFabric | repo `837ac78` (clean), `host/build/pgo-use/tritfabric.exe` (SHA-256 `5cb8ce37dc93921a…`) |
| Oracle / baseline | `flufy3d/llama.cpp` **`104431274`** (`master` == `feat/qsa-sparse-decode`), `build-tf-qsa`. `llama-completion.exe` (`4fbad58303b4cf5e…`) and `llama-tokenize.exe` (`b432d412fc6e20ae…`); not modified |
| Harness | `benchmarks/run_m2b_32k_quality.py`, Python 3.9.13 stdlib only, `SEED = 42` |
| Background load | pm2 `node` neighbor left running (see memory note); both engines at HIGH priority |

**Chat framing.** This deviates from the brief, and the GGUF is the authority. The GGUF's own Jinja
template opens a system turn and the assistant turn with `<think>`:

```text
<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n
<|im_start|>user\nBelow is an archive of technical documents.\n\n<archive>\n{HAYSTACK}\n</archive>\n\n
Question: {Q}\n\nAnswer using only the archive. Think briefly, then end your reply with one final line in exactly this form:\n{FMT}<|im_end|>\n
<|im_start|>assistant\n<think>
```

A 5-second smoke test confirmed this framing before any 32k run. The model thinks, emits
`</think>`, and answers. `</think>` is a control token, so the TritFabric CLI does not print it,
while llama.cpp `-sp` does. That is why scoring uses an explicit `ANSWER:` line.

**Pre-registered protocol.** It is fixed in the harness docstring before any 32k run.
- Generation: reasoning effort `low`, greedy, `--n-gen 1536`, stop at EOG.
- Scoring: the exact target string must appear in the **last `ANSWER:` line**. Names are matched
  case-insensitively. A missing `ANSWER:` line is a FAIL.
- Multi-needle: each key is scored separately, inside its own `;` segment.
- Gate rule: the quality clause passes iff RULER ≥ 6/7 **and** NoLiMa ≥ 2/3 **and** multi-hop
  1/1 (both fields), with no degenerate output.

**Haystacks.** These are three independent 32k documents plus a 4k cross-check document. The
generator draws slot-randomized technical prose from 10 domains, with 8–9 templates each plus 30
generic templates.
- **Section IDs:** every section has a unique ID, e.g. `## Section A-044-6135: Runbook excerpt, …`.
- **Templates:** drawn without replacement inside a section.
- **Structure variety:** parameter lists and config snippets are mixed in.
- **Vocabulary guard:** a forbidden-word guard asserts that no filler contains a query noun or
  answer cue (`rome`, `november`, `gold`, `au`, `vault`, `checksum`, `colosseum`, `october`, …).
- **Token counts:** measured with the llama.cpp tokenizer at the pin.

| Suite | Prefix tokens | Sentences | Unique sentences | Distinct 8-grams | Needle token positions (depth) | Tokens from needle to end of prefix |
|---|---:|---:|---:|---:|---|---|
| A `ruler32k` | 32,449 | 988 | 99.3% | 85.8% | 5,050 (15.6%) · 12,823 (39.5%) · 20,217 (62.3%) · 26,734 (82.4%) | 27,399 · 19,626 · 12,232 · 5,715 |
| B `nolima32k` | 32,532 | 1,015 | 99.4% | 85.5% | 6,590 (20.3%) · 16,316 (50.2%) · 25,471 (78.3%) | 25,942 · 16,216 · 7,061 |
| C `multihop32k` | 32,537 | 981 | 99.8% | 86.5% | 6,963 (21.4%) · 16,365 (50.3%) · 26,043 (80.0%) | 25,574 · 16,172 · 6,494 |
| X `xcheck4k` | 4,306 | 134 | 100% | 93.9% | 1,114 (25.9%) · 3,088 (71.7%) | 3,192 · 1,218 |

Full prompts are 32,503–32,597 tokens. QSA selects 2,048 of ~32.5k tokens (6.3%) per query in each
of the 10 full-attention layers (Top-512 pools × 4 compression). Every needle sits ≥ 5.7k tokens
before the question, so the attention layers can reach it only through the Lightning Indexer and
sparse FA. The 30 GDN layers carry only a fixed-size recurrent state.

**Snapshot split check.** For all 8 queries, `tokens(prefix) ++ tokens(question)` equals
`tokens(prefix + question)`. A reloaded snapshot plus the appended question is therefore
token-identical to a single full prompt.

**Distractors.** These are pre-registered, placed at seeded random depths, and kept in listed order.
- **A:** 8 same-format registry notes with near-miss keys (`ORBIT-71`, `QUARTZ-24`, `COPPER-91`,
  `BASALT-38`, `CEDAR-55`, `ONYX-12`, `MAPLE-66`, `FLINT-30`).
- **B:** 6 same-template latent facts with different hidden answers:
  - Little Mermaid → Copenhagen, Sagrada Familia → Barcelona.
  - Cabinet `Ag-118` (silver), `Fe-212` (iron).
  - "the month immediately following March / June".
- **C:** a parallel 2-step "storage cage keeper" chain (Mateo Ruiz 7310 → Aiko Tanaka 1200).

**Commands.** Abbreviated. All tritfabric calls also pass `--model <gguf> --priority high`.

```bat
:: build (deterministic prompts + manifest.json with token positions / SHA-256)
python benchmarks\run_m2b_32k_quality.py build
:: quality: prefill once and save the snapshot, then one process per query from the snapshot
tritfabric.exe --prompt-file runs\m2b-quality\ruler32k\prefix.txt --special --n-ctx 36864 --n-gen 0 ^
               --threads 6 --threads-prefill 12 --snapshot-save runs\m2b-quality\ruler32k\ruler32k.tfss
tritfabric.exe --snapshot-load runs\m2b-quality\ruler32k\ruler32k.tfss --prompt-file runs\m2b-quality\ruler32k\A-Q1.txt ^
               --special --n-ctx 36864 --n-gen 1536 --threads 6 --threads-prefill 12
:: decode32k: B=1 throughput from each snapshot
tritfabric.exe --snapshot-load <suite>.tfss --n-ctx 36864 --n-gen 64 --no-stop --quiet --threads 6
:: baseline / crosscheck, llama.cpp side
llama-completion.exe -m <gguf> -f <prompt> -c <2048|8192|16384> -n 64 -ctk q8_0 -ctv q8_0 -fa on -t 6 -tb 8 ^
               --temp 0 --seed 42 -no-cnv --no-display-prompt --prio 2 --ignore-eos
:: baseline, tritfabric side
tritfabric.exe --prompt-file <prompt> --n-ctx <same> --n-gen 64 --no-stop --threads 6 --threads-prefill 12
python benchmarks\run_m2b_32k_quality.py {quality|decode32k|crosscheck|baseline|diagnose|rescore|report}
```

`llama-completion.exe` is used instead of `llama-cli.exe`. It comes from the same build, so it uses
the same `libllama`/ggml kernels and the same flags. `llama-cli` is a chat REPL: it re-wraps the
prompt in the chat template and prints only rounded `[ Prompt: x t/s | Generation: y t/s ]`.
`llama-completion` gives raw-prompt control and exact `prompt eval` / `eval` ms and token counts.

**Harness incident.** It was disclosed and fixed before any result was used. The first live scores
of Suites A and B printed `no ANSWER line`. The Windows CRT writes CRLF, and the tritfabric
stdout parser expected `\n\n`. The raw `.out` logs were never affected. Logs are now
CRLF-normalized, and `rescore` re-parsed every JSON from the untouched logs. Nothing was re-run
or re-sampled.

## 2. 32k quality results (tritfabric `pgo-use`, greedy, effort `low`)

Each answer is the full verbatim generated text. The thinking text comes before the hidden
`</think>`, and the final line is after it. There was no cherry-picking: each query ran exactly
once (greedy, deterministic).

| Task | Kind (needle depth / distance) | Target | Thinking (verbatim) | Final answer (verbatim) | Gen tok | Result |
|---|---|---|---|---|---:|---|
| A-Q1 | multi-needle, 4 keys at 15.6 / 39.5 / 62.3 / 82.4% | 4 codes | "The registry notes are scattered across sections. I need to locate each access key and its corresponding record code." | `ORBIT-77=VAL-9041-KESTREL; QUARTZ-42=VAL-3188-FALCON; COPPER-19=VAL-6520-OSPREY; BASALT-83=VAL-1479-HERON` | 95 | **4/4 PASS** |
| A-Q2 | targeted `ORBIT-77`, 15.6%, 27.4k tok back | `VAL-9041-KESTREL` | "The registry note in Section A-017 states: the access key ORBIT-77 maps to the record code VAL-9041-KESTREL." | `VAL-9041-KESTREL` | 54 | **PASS** |
| A-Q3 | targeted `QUARTZ-42`, 39.5%, 19.6k back | `VAL-3188-FALCON` | "The archive explicitly states in Section A-044-4656: "Registry note: the access key QUARTZ-42 maps to the record code VAL-3188-FALCON."" | `VAL-3188-FALCON` | 62 | **PASS** |
| A-Q4 | targeted `BASALT-83`, 82.4%, 5.7k back | `VAL-1479-HERON` | "The archive contains a registry note in Section A-094-5009: "the access key BASALT-83 maps to the record code VAL-1479-HERON."" | `VAL-1479-HERON` | 60 | **PASS** |
| B-Q1 | Colosseum → Rome, 20.3%, 25.9k back | `Elena Rossi` | "The Colosseum is in Rome. Elena Rossi moved to the city that is home to the Colosseum." | `Elena Rossi` | 33 | **PASS** |
| B-Q2 | `Au` → gold, 50.2%, 16.2k back (`Ag`/`Fe` decoys) | `Marcus Lind` | "The question asks who locked the backup canisters inside the cabinet named after the chemical symbol for gold. The chemical symbol for gold is Au. The archive mentions "The backup helium canisters are locked inside cabinet Au-409 by Marcus Lind."" | `Marcus Lind` | 60 | **PASS** |
| B-Q3 | after October → November, 78.3%, 7.1k back (March/June decoys) | `Nadia Okafor` | "The archive lists several engineers who scheduled telescope calibrations. Nadia Okafor scheduled for the month immediately following October, which is November." | `Nadia Okafor` | 42 | **PASS** |
| C-Q1 | 3-hop chain at 21.4 / 50.3 / 80.0% | `Tomasz Zielinski`, `5882` | "The archive shows custody transfers: Henrik Holm handed the vault to Priya Nair, who incremented the checksum code by 100. Then Priya Nair handed custody to Tomasz Zielinski, who doubled the previous checksum code. The final custodian is Tomasz Zielinski. The checksum code is 2841 doubled, which is 5682." | `Tomasz Zielinski, 5682` | 96 | **FAIL** (name ✓, code ✗) |

| Suite | Score | 95% Wilson CI | Pre-registered threshold | Status |
|---|---:|---|---|---|
| A RULER (multi-needle + targeted) | **7/7** | 64.6–100% | ≥ 6/7 | PASS |
| B NoLiMa | **3/3** | 43.9–100% | ≥ 2/3 | PASS |
| C Multi-hop | **0/1** (fields 1/2) | 0–79.3% | 1/1 | **FAIL** |
| All retrieval items (A + B) | **10/10** | 72.2–100% | — | — |

**Observations.**
- Every output is short, coherent, and stopped at EOG (33–96 tokens). There is no degeneration,
  looping, or truncation.
- **Retrieval is verbatim**, including the deepest needle (27.4k tokens back). The model cites
  section numbers correctly: `A-017` for ORBIT-77, `A-044` for QUARTZ-42, `A-094-5009` for
  BASALT-83, and `X-004-2482` in the cross-check. It did hallucinate one ID suffix: A-Q3 cites
  `A-044-4656`, but the actual header is `A-044-6135`.
- **No distractor was ever returned.** That holds for the A near-miss keys and for every B latent
  decoy.
- **In C-Q1 all three hop facts were retrieved**: 2841 (25.6k back), "+100" (16.2k back) and
  "doubled" (6.5k back) all appear in the thinking text. The failure is in composition: it doubled
  2841 instead of 2941.
- The cage distractor chain did not contaminate the C answer.

## 3. Engine cross-check: 4k RULER prompt, both engines, full prefill, greedy

| | `llama.cpp` `104431274` | `tritfabric pgo-use` |
|---|---|---|
| Prompt tokens | 4,360 | 4,360 |
| Generated text (control tags stripped) | `\nThe registry note in Section X-004-2482 states: "the access key GRANITE-58 maps to the record code VAL-7302-CONDOR."\n\n\nANSWER: VAL-7302-CONDOR` | **identical** (142 / 142 chars) |
| Answer | `VAL-7302-CONDOR` ✓ (`GRANITE-85` decoy avoided) | `VAL-7302-CONDOR` ✓ |
| Prefill / decode | 18.22 / 7.12 tok/s, peak WS 9,207 MiB | 56.39 / 14.06 tok/s, peak WS 8,631 MiB |

The short-context diagnostic prompts in §4 are also **text-identical across engines** in both cells.
Together with the WP-1.4 parity suite (rel L2 = 0 at 18 / 6,370 / 14,829 tokens), this supports
using tritfabric as the oracle-equivalent engine for the 32k runs. 32k bit-exactness itself was
**not** re-verified. A full 32k `llama.cpp` run takes ~35 min per prompt, so the 32k equivalence
is an extrapolation of the proven ≤ 14.8k parity, and is labelled as such.

## 4. Post-hoc diagnostic for C-Q1 (NOT part of the pre-registered gate)

This stage was added after C-Q1 failed: `run_m2b_32k_quality.py diagnose`. It poses the identical
question with the identical chain and cage-distractor sentences, in haystack order, but **without**
the 32k haystack (220-token prompt). It runs on both engines at the pre-registered effort `low`
and at the template-default `high`. Greedy decoding makes each cell deterministic (`n = 1` by
construction).

| Context | Effort | tritfabric | llama.cpp | Text identical across engines |
|---|---|---|---|---|
| 32.6k (C-Q1) | low | `Tomasz Zielinski, 5682` ✗ | not run (~35 min prefill) | — |
| 220 tok | low | `Tomasz Zielinski, 5882` ✓ (130 tok) | `Tomasz Zielinski, 5882` ✓ | yes |
| 220 tok | high | `Tomasz Zielinski, 5682` ✗ (98 tok) | `Tomasz Zielinski, 5682` ✗ | yes |

Verbatim 220-tok / `high` thinking (both engines): *"The archive shows the vault custody was
transferred from Henrik Holm to Priya Nair, who incremented the checksum code by 100. Then Priya
Nair handed custody to Tomasz Zielinski, who doubled the previous checksum code. So the current
custodian is Tomasz Zielinski, and the checksum code is 2841 * 2 = 5682."*

This is nearly word-for-word the 32k failure path. The model has a known greedy failure mode in
which it narrates the "+100" step without applying it, and **that failure mode occurs with no long
context and no sparse attention at all**. The 32k context flips which branch greedy decoding takes.
A prompt-length change flips it too, but this alone does not prove the long context is causally
harmful. **Conclusion:** the C-Q1 error is a reasoning/composition fragility of the 1.75-bpw model.
It is not evidence of QSA / sparse-FA retrieval collapse. It is still a real failure, and the
small sample (1 chain) cannot bound how often it happens at 32k.

## 5. Throughput: 3-rep medians (6 decode threads; HIGH priority)

`short` = `runs/m2b-prompts/short.txt` (18 tok, `n_ctx 2048`). `ctx4k` = `ctx4k.txt` (**6,370**
tok, `n_ctx 8192`). `ctx8k` = `ctx8k.txt` (**14,829** tok, `n_ctx 16384`). The file names are
historical, and the token counts are measured. Each rep is a fresh process doing prefill and then
64 decode tokens (`--ignore-eos` / `--no-stop`). Engine order alternated per rep (ABA).
`llama.cpp` ran with `-t 6 -tb 8`; tritfabric used 6 decode threads and 12 prefill threads.
Peak WS is `PeakWorkingSetSize` from `GetProcessMemoryInfo` for both engines, and matches
tritfabric's self-reported peak RSS exactly.

| Context | Engine | Prefill tok/s [reps] → **median** | Decode tok/s [reps] → **median** | ms/tok | bytes/tok | Peak WS |
|---|---|---|---|---:|---|---:|
| short (18 tok) | `llama.cpp` | 12.37 14.60 14.54 → **14.54** | 7.72 8.13 8.27 → **8.13** | 122.98 | n/i¹ | 5,632 MiB |
| short (18 tok) | `tritfabric` | 21.08 20.95 20.71 → **20.95** | 14.19 13.91 14.14 → **14.14** | 70.7 | 2.434 GB | 5,183 MiB |
| 6,370 tok | `llama.cpp` | 18.46 18.35 18.39 → **18.39** | 7.16 7.06 7.11 → **7.11** | 140.59 | n/i¹ | 9,538 MiB |
| 6,370 tok | `tritfabric` | 56.24 56.13 56.14 → **56.14** | 14.04 13.86 14.09 → **14.04** | 71.2 | 2.458 GB | 8,962 MiB |
| 14,829 tok | `llama.cpp` | 17.75 17.77 17.80 → **17.77** | 6.33 7.53 7.31 → **7.31** | 136.84 | n/i¹ | 10,124 MiB |
| 14,829 tok | `tritfabric` | 55.75 55.55 55.50 → **55.55** | 11.18 13.94 13.97 → **13.94** | 71.7 | 2.460 GB | 9,541 MiB |
| ~32.5k | `llama.cpp` | 15.3 (`n=1`, M2 report, 32,550 tok, 35.5 min) | 5.0 (`n=1`) | 200 | n/i¹ | 8.99 GB (RSS) |
| ~32.5k | `tritfabric`² | 33.04 44.28 47.76 → **44.28** (A/B/C, 11.4–16.4 min) | 9.54 11.20 11.07 → **11.07** | 90.3 | 2.466 GB | 9,292–9,308 MiB prefill; 4,952–4,971 MiB snapshot decode |
| 64k | `llama.cpp` | — | ~5.3–5.6 (**estimate**, M2/G3) | ~180–190 | — | — |
| 64k | `tritfabric`³ | 54.75 (`n=1`, 64,584 tok) | **12.93** (bench, 6 T) / 11.37 (CLI cold, 6 T) / 14.42 (bench, 12 T) | 77.3 / 69.3 | 2.517 GB | 8.04 GiB (prefill + decode) |

| tritfabric vs `llama.cpp` (median) | short | 6,370 | 14,829 | ~32.5k |
|---|---:|---:|---:|---:|
| Decode speed-up | 1.74× | 1.97× | 1.91× | 2.21× (vs `n=1`) |
| Prefill speed-up (12 T vs `-tb 8`, not thread-matched) | 1.44× | 3.05× | 3.13× | 2.89× (vs `n=1`) |

¹ `llama.cpp` does not instrument byte traffic. It reads the same weights and the same Q8_0 KV, so
the model-required stream is the tritfabric QPC figure for the same context (2.43–2.47 GB/tok).
Its actual traffic is at least that and was not measured.

² **32k notes.**
- **Decode:** 64 tokens, fresh process, run right after `--snapshot-load` (0.24–0.26 s for 476 MB).
  The process starts cold on weight pages, so these medians sit ~1.5 ms/tok above warm-process
  figures. The same cold-process effect was seen in G3 §3d.
- **Prefill outliers:** Suite A prefilled at 33.0 tok/s versus 44.3 and 47.8 for B and C. Nothing
  else from this harness was running at the time; the pm2 neighbor is the likely cause, but this is
  unverified. The value is kept as measured.
- **Prefill vs the 54 tok/s claim:** the brief said ~54 tok/s at 32k. That was the 64k WP-1.4
  number and is not reproduced here. Per-query snapshot reloads plus question prefill (47–118 tok)
  took 1.8–9.8 s each.

³ Cited from `reports/m3-host-engine-g3.md` (WP-1.4) and not re-measured here.

The 3-rep spreads are tight (≤ 1.5% prefill, ≤ 2% decode), with one exception: the rep-1
outliers at 14.8k (`llama.cpp` 6.33, tritfabric 11.18 decode). Those land in the same time slot
for both engines, which matches the known noisy-neighbor pattern.

## 6. Gate G2b verdict

| Clause | Evidence | Status |
|---|---|---|
| 32k RULER multi-needle / KV retrieval | 7/7, every needle ≥ 5.7k and up to 27.4k tokens back, 8 near-miss key decoys avoided | **PASS** |
| 32k NoLiMa latent association | 3/3 with Ag/Fe, landmark, and month decoys | **PASS** |
| 32k multi-hop variable tracking | 0/1. All 3 hops retrieved; arithmetic composition wrong (5682 vs 5882). The same error reproduces at 220 tokens on both engines (effort `high`) | **FAIL (pre-registered)**; diagnosed as non-retrieval |
| "No silent long-context collapse" | No retrieval miss, no distractor confusion, no degenerate text in 8/8 outputs; 4k cross-engine text identical | **met** |
| 3-rep `llama.cpp` baseline medians (2048 / 4k / 8k) + bytes/tok + peak RSS | §5 (32k `llama.cpp` cited `n=1`, 64k estimate) | **done** |

**Verdict: the Gate G2b 32k quality clause is NOT PASSED under its pre-registered rule.** That
rule required multi-hop 1/1, and C-Q1 is 0/1. The evidence does **not** show the failure the gate
exists to catch, a silent QSA / sparse-attention retrieval collapse at 32k: 10/10 retrieval items
pass, and the one failure is a composition error that occurs without long context. I did not
re-score, re-sample, or relax the rule after seeing the result.

To close the clause, the project owner should choose one of:
1. **Re-run with adequate power (recommended).** Pre-register ≥ 10 independent multi-hop chains
   (variable tracking with 2–4 hops and different operations). Score retrieval of each hop
   separately from final arithmetic, and pair each 32k item with the same chain at short context.
   The gate then compares 32k accuracy with the short-context accuracy of the same model, which is
   the actual long-context question, rather than requiring an absolute 1/1. Suites can reuse the
   existing snapshots via `--snapshot-load` (questions only, ~10 s each), but new chains need new
   haystacks (~12–16 min prefill each).
2. **Accept with a recorded waiver.** Treat the clause as met on the basis of the §4 diagnostic,
   and log the composition fragility as a known model limitation in `docs/plan.md` risks.

Not covered by this report: the other G2b items (expert hotness and BF16 entropy are in
`reports/m2b-expert-hotness.md` and `reports/m2b-bf16-entropy.md`), and the `docs/plan.md` status
update. `docs/` was out of scope for this change.

## 7. Artifacts (`runs/m2b-quality/`, git-ignored)

- `manifest.json`: token counts, needle positions, prompt SHA-256s, diversity, split-tokenization check.
- `{ruler32k,nolima32k,multihop32k}/`:
  - `prefix.txt`, `*-Q*.txt` (question suffixes), `*.full.txt`.
  - `*.tfss` snapshots (475–477 MB).
  - `prefill.{out,err,json}`, `<Q>.{out,err,json}`, `decode64.*`.
- `xcheck4k/`: cross-check prompts, both engines' logs, `xcheck-summary.json`.
- `diagnose/`: the 4 post-hoc cells (prompt, logs, JSON).
- `baseline/`: 18 runs (3 contexts × 2 engines × 3 reps), raw logs plus parsed JSON.
- `pipeline.log`, `pipeline2.log`, `build.log`: stage logs. The first pipeline hit the 2 h
  background limit during the last `ctx8k` rep, which was then re-run in `pipeline2.log`.
