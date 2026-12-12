# Model quality on standard benchmarks: the served ternary model next to its base model

> Status: measured 2026-12-11/12. Served model `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf` on TritFabric (host `fe5b82b`,
> `pgo-use` build, Microsoft 1768 with `tf_shell.sof` @ 175 MHz, the production server configuration: 6 decode / 12
> prefill threads, HIGH priority, n-gram speculation K = 3, loop guard 1,024 tokens). Same GGUF on the `llama.cpp`
> oracle `flufy3d/llama.cpp` @ `104431274` (`build-tf-qsa`, `llama-server`, CPU, 12 threads). Reference: the base
> model `Qwen4-35B-A3B` as `ggml-org/Qwen4-35B-A3B-GGUF` `Q4_K_M` (3 files, 32.89 GB) on upstream `llama.cpp`
> `v1.1.1` (CUDA, sm_89) on a Google Colab NVIDIA L4 (24 GB): everything on the GPU except the 11.5 GB PLE table
> (`-ngl 99 -ot per_layer_token_embd=CPU`). The GPU is only the reference's host; TritFabric itself runs on CPU + FPGA.
> Harness: [`benchmarks/run_quality_bench.py`](../benchmarks/run_quality_bench.py) (stdlib only), item list
> [`benchmarks/quality_bench_items.json`](../benchmarks/quality_bench_items.json). Raw records, graded records and
> logs: `runs/quality-bench/` (git-ignored).

## 0. Result

Same 776 items, same requests, reasoning effort `high`, the TritFabric server's default sampling for that effort
(temperature 0.6, top-p 0.95, top-k 20), one seed per item. Accuracy with 95 % Wilson intervals; the last column
is the paired difference (exact McNemar test on the items one model solved and the other did not).

| Task (items) | Ternary on TritFabric | Qwen4-35B-A3B `Q4_K_M` | Difference | McNemar p |
|---|---:|---:|---:|---:|
| BFCL v4 function calling (280) | **80.0 %** (74.9 – 84.3) | **85.4 %** (80.7 – 89.0) | −5.4 pt | 0.058 |
| HumanEval+ code (164) | **54.9 %** (47.2 – 62.3) | **88.4 %** (82.6 – 92.5) | −33.5 pt | < 0.001 |
| IFEval prompt-level strict (120) | **66.7 %** (57.8 – 74.5) | **83.3 %** (75.7 – 88.9) | −16.7 pt | 0.001 |
| GSM8K math (100) | **88.0 %** (80.2 – 93.0) | **98.0 %** (93.0 – 99.4) | −10.0 pt | 0.006 |
| MMLU-Pro knowledge (112) | **60.7 %** (51.5 – 69.3) | **91.1 %** (84.3 – 95.1) | −30.4 pt | < 0.001 |

- **The served ternary model is clearly weaker than its base model at 4 bits**, most of all where long exact output
  or broad knowledge is needed (code −33 pt, MMLU-Pro −30 pt). Tool calling holds up best: −5 pt, not significant at
  this size, and the ternary model is better at declining calls that do not fit (BFCL irrelevance 90 % vs 75 %).
- **The loss is the model's, not TritFabric's.** The same GGUF on the `llama.cpp` oracle scores the same on 100
  paired items (greedy: 69 vs 64 correct, p = 0.30; §4), and the earlier attribution study found no measurable loss
  in the engine (host bit-exact, FPGA dNLL +0.001), Q8 KV (+0.0015) or QSA sparse attention (+0.004).
- **The ternary model degenerates; the base model does not.** 30 of 776 ternary responses (3.9 %) ended in a loop
  without a usable answer, and in 29 more the server's loop guard had to close a looping reasoning block; the
  `Q4_K_M` model looped in none of its 776 (§3).
- The ternary model is not "Qwen4-35B-A3B at 1.75 bits": its publisher fine-tuned the base model (two LoRA SFT
  stages) before quantization-aware training, so the gap is fine-tune + ternary QAT together (§6).
- The `Q4_K_M` file is 32.9 GB, the ternary GGUF 21.9 GB. 32.9 GB does not fit this box's 32 GiB of RAM at all, and
  TritFabric's speed and price argument is about the ternary model; this report only measures what that costs in
  quality.

## 1. Setup

**Tiers.** (1) the served model on TritFabric, exactly as `scripts/start_server.ps1` runs it (FPGA backend), on a
separate port, cache directory and log, with the disk prefix cache off; (2) the same GGUF on the `llama.cpp` oracle,
for the question "does TritFabric lose anything"; (3) the base model `Q4_K_M` on upstream `llama.cpp` as the quality
reference. Both chat templates are byte-identical (11,670 bytes, compared from the GGUF metadata), so a request
renders to the same prompt on every tier; `llama-server` was checked to apply `chat_template_kwargs.reasoning_effort`
(`/apply-template`: `Reasoning effort is set to high.`).

**Requests.** OpenAI chat API, streamed, one request at a time. Every request carries
`chat_template_kwargs.reasoning_effort = "high"`, `max_tokens` 8,192 (reasoning included) and explicit sampling:
temperature 0.6, top-p 0.95, top-k 20, min-p 0, no penalties, `seed` = first 32 bits of
SHA-256(`task|item id|1`) — one seed per item, because one seed for every item correlates the items. These are
the TritFabric server's defaults for the thinking efforts (`docs/server.md` → Sampling); sending them explicitly keeps
`llama-server`'s own defaults (temperature 1.0 from the GGUF, min-p 0.05) out of the comparison. Greedy runs send
temperature 0 / top-k 1.

**Items.** Drawn once with seed 20261211 (`run_quality_bench.py prepare`), ids committed:

| Task | Source (pinned) | Items | Prompt | Grading |
|---|---|---|---|---|
| BFCL | gorilla `6ea5797` BFCL v4: `simple_python`, `multiple`, `parallel`, `parallel_multiple`, `irrelevance`, `live_simple`, `live_multiple` | 40 per category | the dataset's messages; functions as OpenAI `tools` (BFCL's `convert_to_tool`, "Python 3 syntax" note) | port of BFCL's `ast_checker` (Python path); irrelevance: no call made |
| HumanEval+ | EvalPlus `v0.1.10` | all 164 | simple-evals wording, signature + docstring in a code block | code runs on base + plus inputs, compared with the canonical solution's outputs (EvalPlus rules: `atol`, float tolerance, `find_zero` oracle) |
| IFEval | google-research `4f8b1d3` | 120 of 510 | the prompt | official `instructions.py` (strict / loose) |
| GSM8K | openai/grade-school-math `3101c7d` test | 100 | simple-evals ("Answer: $ANSWER" on the last line) | last `Answer:` number (or `\boxed{}`) == gold |
| MMLU-Pro | TIGER-Lab/MMLU-Pro test | 8 per category × 14 | simple-evals ("Answer: $LETTER", step by step) | last `Answer:` letter == gold |

**Loops.** A response that circles is recorded, not waited out: the client measures, for each 1,500 new
characters, how many bytes they add to zlib after the preceding 30,000 (prose and code 0.11 – 0.45, median 0.32 on
the repository's docs and sources; a block written over and over ~0.01) and disconnects after three chunks below
0.05 (`finish: loop_abort`). TritFabric's server also has its own loop guard (exact repetition of a block ≤ 512
tokens: closes the reasoning after 256 repeated tokens, ends the answer after 1,024); `llama-server` has none. Every
response that ended early is kept in full and was read (§3). A loop, a guard cut and a response that reaches
`max_tokens` are graded wrong.

**Runs.** Tiers 1 and 2 one after the other on the dev box (the production server stopped, nothing else running
but the pm2 `node` service), tier 3 in parallel on Colab: 5.35 h of requests / 276 k generated tokens for tier 1,
2.64 h / 467 k for tier 3, about 12 Colab compute units. All grading on the dev box, twice on an idle machine:
the two passes agree item for item.

## 2. Results by category

Main runs (effort `high`, default sampling):

| | Ternary on TritFabric | `Q4_K_M` |
|---|---:|---:|
| BFCL `simple_python` | 36 / 40 | 37 / 40 |
| BFCL `multiple` | 34 / 40 | 38 / 40 |
| BFCL `parallel` | 27 / 40 | 36 / 40 |
| BFCL `parallel_multiple` | 28 / 40 | 32 / 40 |
| BFCL `irrelevance` | **36 / 40** | 30 / 40 |
| BFCL `live_simple` | 33 / 40 | 34 / 40 |
| BFCL `live_multiple` | 30 / 40 | 32 / 40 |
| IFEval prompt-level loose | 83 / 120 | 105 / 120 |
| IFEval instruction-level strict | 135 / 174 | 163 / 184 |
| Median tokens per response (BFCL / HumanEval+ / IFEval / GSM8K / MMLU-Pro) | 110 / 157 / 606 / 198 / 206 | 122 / 336 / 1,267 / 261 / 388 |

The ternary model's losses on HumanEval+ are wrong programs, not formatting: of its 74 failures 56 are failed
assertions, 14 other runtime errors, 4 loops or timeouts, none "no code found". On MMLU-Pro 39 of 44 failures are
a wrong letter (3 without a parsable answer, one of them cut by the loop guard; 2 stopped by the client's loop
detector). Two hand-checked HumanEval examples: `HumanEval/14` returns the
empty prefix too, `HumanEval/10` slices the palindrome from the wrong index. It also thinks about half as long as the
base model (median tokens above).

Greedy (temperature 0), the reproducible variant; BFCL and HumanEval+ in full, the other tasks on 20 evenly spaced
items:

| Task | Ternary on TritFabric | `Q4_K_M` | McNemar p |
|---|---:|---:|---:|
| BFCL (280) | 79.3 % (74.2 – 83.6) | 82.9 % (78.0 – 86.8) | 0.21 |
| HumanEval+ (164) | 62.8 % (55.2 – 69.8) | 91.5 % (86.2 – 94.8) | < 0.001 |
| IFEval (20) | 18 / 20 | 16 / 20 | 0.63 |
| GSM8K (20) | 18 / 20 | 20 / 20 | 0.50 |
| MMLU-Pro (20) | 12 / 20 | 19 / 20 | 0.016 |

Greedy decoding helps the ternary model on code (HumanEval+ 54.9 % → 62.8 %) far more than the base model (88.4 % →
91.5 %): sampling costs the compressed model accuracy, as the server-sampling study found on its own task set
(`docs/server.md` → Sampling). The 20-item rows only show direction.

## 3. Loops and truncation

| Main runs, 776 responses each | Ternary on TritFabric | `Q4_K_M` |
|---|---:|---:|
| Ended in a loop, no usable answer | **30** (3.9 %) | **0** |
| — the client's loop detector disconnected | 9 | 0 |
| — the server's loop guard ended the answer | 18 | n/a |
| — reached 8,192 tokens in a loop the detector cannot see | 3 | 0 |
| Reached 8,192 tokens while still reasoning (no loop) | 0 | 5 |
| Server's loop guard closed a looping reasoning block, answer followed | 29 | n/a |

By task, ternary: IFEval 22 of 120 responses ended in a loop (the open-ended writing prompts: a sentence or phrase
repeated until cut, e.g. "THE SNEAKERS ARE MORE …", "He's a dad, a son, a mess."), MMLU-Pro 3, HumanEval+ 3, BFCL 2,
GSM8K 0. The three loops the detector cannot see write a growing list (`995, 997, 999, 1001, …` in HumanEval/94 and
/127; `[username611] … [username614]` in an IFEval reply): every chunk is new text, so only `max_tokens` stops them.
All 9 client disconnects were read: each is a block of reasoning written word for word again (novelty 0.006 –
0.016), none a false positive. The five `Q4_K_M` responses that reached 8,192 tokens are long, varied deliberation
(novelty 0.20 – 0.37), wrong only because they ran out of room.

This matches the user reports of the served model "looping in long blocks": it is a property of the ternary model,
measurable on standard prompts, and the server's loop guard turns part of it (29 reasoning blocks) back into answers.

## 4. Does TritFabric lose anything? (tier 2)

Greedy, 100 paired items (20 per task), the same GGUF on TritFabric and on the `llama.cpp` oracle:

| Task | TritFabric | oracle | TF only | oracle only | McNemar p | identical text | median shared prefix |
|---|---:|---:|---:|---:|---:|---:|---:|
| BFCL | 12 | 11 | 1 | 0 | 1.00 | 6 / 20 | 173 chars |
| HumanEval+ | 9 | 9 | 2 | 2 | 1.00 | 4 / 20 | 109 chars |
| IFEval | 18 | 12 | 6 | 0 | 0.031 | 1 / 20 | 201 chars |
| GSM8K | 18 | 18 | 1 | 1 | 1.00 | 3 / 20 | 154 chars |
| MMLU-Pro | 12 | 14 | 0 | 2 | 0.50 | 7 / 20 | 301 chars |
| **All** | **69** (59.4 – 77.2) | **64** (54.2 – 72.7) | 10 | 5 | 0.30 | 21 / 100 | |

No loss on TritFabric's side. The IFEval difference is loops, not instruction following: 5 of the 6 items only
TritFabric solved ended in a loop on the oracle (greedy decoding of this model loops readily), and on TritFabric two
of them were rescued by the loop guard closing the reasoning, two never looped because the text had already diverged.
That is a server feature, not engine numerics.

The texts are not identical beyond the first 100 – 300 characters, as expected: the host engine is bit-exact to the
oracle only for the same kernel path and batch, while the served configuration runs part of the matrices on the FPGA
(dNLL +0.001 measured in M5), verifies n-gram drafts in batches, and both servers reuse cached prompt prefixes; at a
near-tie between the two best tokens greedy decoding then takes the other branch. The numerics themselves were
measured directly in M3 – M5 and in the 2026-12 attribution study (teacher-forced NLL: FPGA +0.001, Q8 vs F16 KV
+0.0015 ± 0.0026, QSA vs forced dense +0.004 ± 0.002).

## 5. Grading checks

- **BFCL checker port:** on a 140-item self-test (20 per category) the ground-truth calls pass 139 times (the one
  miss is a nested-dict answer the test itself built wrong) and every irrelevance item without a call passes; every
  doubled call list and every call to an irrelevant function is rejected.
- **HumanEval+ runner:** the 164 canonical solutions pass, 164 stub functions fail.
- **IFEval:** the harness runs the official `instructions.py` with stdlib stand-ins for `nltk` (sentence splitting
  by the module's own `split_into_sentences`, regex word tokens) and `langdetect` (ASCII share, only used by the
  English-case checks). Against the official stack (`nltk` punkt, `langdetect`) on the 240 main-run responses:
  prompt level 119 / 120 for each model (one disagreement each, in opposite directions), instruction level 173 / 174
  and 183 / 184. The table in §0 uses the official stack (ternary 80, `Q4_K_M` 100; the stand-ins give 81 and 99).
  The 31 prompts with `language:response_language` are not sampled (they need a language identifier). One sampled
  prompt (key 1129) asks for six "!" as a `letter_frequency` instruction; the official code rejects "!" and draws a
  random letter instead, so its verdict changes from run to run there too. The harness seeds `random` with the prompt
  key, which makes every verdict reproducible (two passes identical); the item stays in the sample.

## 6. Limitations

- **Not a pure quantization comparison.** `AitherZeal-35B-v2-PTQ1_0-MoTE` is the base model after two LoRA SFT
  stages (35 % of the data replay of the publisher's own chats) and then ternary QAT (`MANIFEST.json`: KL 0.306 nats
  to the BF16 SFT teacher). The table compares what a user can download and run, not "1.75 bits vs 4.5 bits of the
  same weights". No BF16 or K-quant of the SFT teacher is published.
- **The reference is `Q4_K_M`, not BF16.** A 4-bit K-quant of this size loses little against BF16 in general, but
  this was not measured here.
- **Small samples.** 100 – 280 items per task; the intervals are ±5 – 10 pt. Differences below ~8 pt (BFCL) are not
  resolved. MMLU-Pro has 8 items per category: the category rows are anecdotes.
- **Subsets, not leaderboards.** BFCL covers 7 single-turn AST categories (no multi-turn, no executable, no
  `live_irrelevance`); MBPP+ was dropped (its 60+ per-task input conversions are not worth porting); prompts are
  zero-shot simple-evals style. The numbers are comparable between the tiers here, not with published leaderboard
  entries, and none are quoted.
- **Grading deviations.** HumanEval+ uses one time limit per program (≥ 20 s and ≥ 20 × the canonical run time)
  instead of EvalPlus's per-input limits; one `Q4_K_M` item passes on an idle machine and timed out under load.
  BFCL's AST checker is ported for the Python path only.
- **Different engines and hardware for the reference.** `Q4_K_M` ran on a CUDA GPU with `llama-server`, which has no
  loop guard; its sampler draws differently from TritFabric's for the same seed. Neither changes what is being
  compared, but no single response is reproducible across tiers except under greedy decoding on the same engine.
- **One reasoning effort.** Everything is effort `high` (the server's default). `off` and `low` were not measured
  here (`docs/server.md` → Sampling has a smaller study across efforts).

## 7. Server issue found

`tritfabric_server` forwards a byte sequence that the model generated and that is not valid UTF-8 into the JSON of a
stream event (MMLU-Pro item 11952: `10⁻` followed by a truncated superscript and `9`). A strict client fails to
parse that event (the harness's first run stopped on it; it now decodes such an event with replacement characters
and counts it in the record: 1 event in the 776 TritFabric responses). Fixed in `50d4aa3`: the server's JSON writer
now replaces each invalid sequence by U+FFFD (the runs above used the server before the fix).

## 8. Reproduce

```bash
python benchmarks/run_quality_bench.py prepare        # downloads the pinned sources; items are already in the repo
python benchmarks/run_quality_bench.py run --base-url http://127.0.0.1:8080 --label mine --model aitherzeal-35b
python benchmarks/run_quality_bench.py grade mine
python benchmarks/run_quality_bench.py report mine --by-category [--pair mine other]
```

`prepare` rewrites `quality_bench_items.json` with the same draw when called with the defaults used here
(`--n-bfcl 280 --n-humaneval 164 --n-ifeval 120 --n-gsm8k 100 --n-mmlupro 112`); `run` resumes an interrupted label.
HumanEval+ grading executes model-written code in a scratch directory under `runs/quality-bench/sandbox` with
`python -I` and a time limit, without further isolation: run it on a machine where that is acceptable.
