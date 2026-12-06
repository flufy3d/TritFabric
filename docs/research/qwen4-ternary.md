# Qwen4-35B-A3B ternary survey

> Status: research note, 2026-12-06. All quality/speed numbers below are
> **author-reported** and have not been reproduced on TritFabric hardware. The
> weights and manifests are public; the engine is third-party.

## Why this model

Qwen4-35B-A3B is the closest public architecture to Bonsai 2.5 27B:

| Item | Qwen4-35B-A3B | Bonsai 2.5 27B |
|---|---|---|
| Layers | 40 = 30 GDN + 10 QSA | 64 = 48 GDN + 16 full attention |
| Hidden | 2048 | 5120 |
| FFN / expert | 256 routed experts, 8 active + 1 shared, inter 512 | dense FFN 17408 |
| Attention | QSA, 16 Q / 2 KV heads, head_dim 256, top-2048 | QSA, 24 Q / 4 KV heads, head_dim 256, top-2048 |
| Context | 1,048,576 native | 262,144 native |
| Extra | 20B n-gram PLE table, 2B MTP head, vision | MTP head |
| Active params | ~3B | 27B dense |

The MoE is the key difference: per token only 8 of 256 experts are read, so the
active weight traffic is much smaller than a dense 27B.

## The ternary release: AitherZeal-35B

Aitherium publishes **AitherZeal-35B**, a 1.75-bit ternary QAT of Qwen4-35B-A3B
in the **PTQ1_0** GGUF type (143), with a mixed scheme called **MoTE** (Mixture
of Ternary Experts):

- **Routed experts**: ternary, 1.75 bpw, 6.56 GiB for all 40 layers.
- **Trunk**: 2.25 GiB, kept at higher precision (tok_embd, lm_head, 30×
  DeltaNet, 10× QSA, hyper-connections, shared experts, router F32).
- **PLE n-gram table**: 13.11 GiB, Q5_0, stays in host RAM; not a matmul.
- **Total GGUF**: 23,550,832,512 B (23.55 GB), split into 13 GitHub release
  parts. GPU-resident weights: 8.81 GiB.

Public releases (GitHub, `Aitherium/aitherkvcache`):

| Tag | What |
|---|---|
| `qwen4-35b-a3b-ptq1-mote-v1` | v1 Pure-KL QAT, 240 steps, val KL 0.8120 → 0.3469 (2.34×) |
| `aitherzeal-35b-v2-ptq1-mote` | v2 SFT + frozen-teacher PTQ1_0 KL-QAT, KL 1.046 → 0.306 (3.42×), 23.55 GB |
| `aitherzeal-35b-v2-lb2-v2` | sub-1-bit LB2, 0.787 bpp routed experts (not yet quality-competitive) |
| `aitherzeal-35b-v2-128e-ptq1-mote` | 128-expert pruned variant |
| `aitherbits-4b-v2-ptq1` | 4B dense ternary PTQ1_0 (2.57 GB) |

Engine: [`Aitherium/awzeal-core`](https://github.com/Aitherium/awzeal-core),
C/CUDA. `src/portable/` loads Qwen3/Qwen3.5/Ternary-Bonsai with PTQ1_0, PQ2_0,
Q2_0, Q1_0 and Q8_0 on AVX2 CPU; the Qwen4 MoE path (`awzeal_qwen4_*.cu`) is
CUDA. v1.0.0 is Apache-2.0; `main` (v1.1+) is AGPL-3.0-or-later or commercial.

Blog context: Aitherium explicitly says Bonsai 2.5 is the blueprint and criticises
PrismML for keeping the quantizer closed and shipping a patched llama.cpp fork.

## v2 quality (author-reported)

CE on assistant tokens, packed GGUF unpacked bit-exactly into HF, disjoint val rows:

| Model | General | Code | AitherOS |
|---|---:|---:|---:|
| Qwen4-35B-A3B BF16 base | 0.955 | 0.544 | 1.802 |
| v1 GGUF | 0.991 | 0.611 | 1.657 |
| SFT teacher BF16 | 0.689 | 0.436 | 0.720 |
| **v2 GGUF** | **0.841** | **0.531** | **0.812** |

QAT val KL against the teacher: 1.046 → 0.306. Engine decode on A100 (sm_80,
B=1): **~72 tok/s**. The no-CoT arithmetic smoke still fails at 1.75 bpw
(`17·23+41` → 413); treat mental arithmetic without CoT as weak.

## Other community low-bit (not ternary)

These are pure PTQ, standard GGUF, llama.cpp-compatible, but 2.5–3.5 bpw:

| Repo | Lowest size | Bits/weight | Notes |
|---|---|---:|---|
| ISTA-DASLab `Qwen4-35B-A3B-GSQ-RCO-GGUF` | IQ2_S | 2.75 | mixed precision, 2.75–3.5 bpw |
| TensorFold `TFQ-Compact-2.50bpw` | 2.50 | 2.50 | custom |
| Strata `Qwen4-35B-A3B-Strata` | Compact 11.49 GB | ~2.6 | custom runtime, PLE 11.52 GB extra |
| YTan2000 `Qwen4.0-35B-A3B-TQ` | TQ_XS 27.19 GB | ~3.1 | custom tqLLM engine, MTP built in |
| Unsloth / bartowski / ggml-org | Q2_K / Q2_K_XL | ~2.5–3.0 | standard GGUF |

A Hugging Face search for `Qwen4 ternary`, `Qwen4 1.58`, `Qwen4 TQ1_0` returns
nothing; the only ternary Qwen4 is AitherZeal on GitHub releases.

## What this means for TritFabric

**Attractive:**

- Active weight traffic is roughly `2.25 GiB trunk + 6.56 GiB × 8/256 experts
  ≈ 2.47 GB/token`, versus Bonsai's 6.0 GB/token — a **2.4×** reduction.
- Hidden 2048 / 40 layers vs Bonsai 5120 / 64 layers: the host attention/GDN
  compute is much smaller, so the 303 ms host non-FFN floor should drop.
- QSA + GDN + MTP are the same primitives we already implemented.
- The ternary weights are public and the format is PTQ1_0 (type 143), the same
  type our fork already supports.

**Hard parts:**

- **QAT, not PTQ.** The base Qwen4 is BF16; the ternary quality comes from SFT +
  KL-QAT. We can use the released weights (inference-only), but we cannot
  reproduce the quantizer under the no-training rule.
- **Engine is CUDA-first.** The portable CPU path covers Bonsai/Qwen3.5, not
  Qwen4 MoE. A CPU+FPGA port needs Qwen4 MoE routing, the 20B PLE lookup, the
  FWHT-512 rotation, and the MoTE expert layout.
- **Board DDR cannot hold all experts.** 6.56 GiB of ternary experts > 4.5 GiB
  card DDR. The FPGA needs a hot-expert cache or host streaming; the active
  220 MB/token is small, but routing misses are the risk.
- **Host RAM is tight.** 23.55 GB model + KV/state + OS on 32 GB. The 13.11 GiB
  PLE must be mmap'd/paged; a 64k Qwen4 KV is much smaller than Bonsai's, so it
  may fit, but it needs measurement.
- **License.** awzeal-core v1.0.0 is Apache-2.0; `main` is AGPL/commercial. The
  model release does not state a separate license in the manifest; the base
  Qwen4 is Apache-2.0. Check before product integration.

## Speed model (estimates, not measured)

> **Measured update (2026-12-06):** the CPU engine now runs the model. 32k
> host-only is **15.3 tok/s prefill** and **5.0 tok/s decode** (200 ms/token),
> 8.99 GB peak RSS; 2048 decode is 6.3 tok/s. Effective weight bandwidth is
> 13.2 GB/s against 42.8 GB/s host DDR, so the host is compute/gap-bound. The
> 8–11 and 10–12 rows below are superseded: the FPGA ceiling is ~7.2 tok/s when
> the host work and the FPGA work overlap, 4.6 tok/s if they are serial. See
> `reports/m2-qwen4-port-assessment.md`.

Assumptions:

- Active weights: trunk **2.25 GiB = 2.416 GB** + routed experts
  **6.56 GiB × 8/256 = 0.205 GiB = 0.220 GB** = **2.636 GB/token**. PLE lookup
  and KV are <1 % of traffic (the PLE is a few rows per token; Qwen4 KV is small).
- Host DDR **42.8 GB/s**, board DDR **32.4 GB/s payload**, PCIe **7.1 GB/s**.
- Host trunk compute **30–50 ms** (scaled from Bonsai's 303 ms host non-FFN;
  Qwen4 is 40 layers / hidden 2048 vs 64 / 5120 — not measured for Qwen4).
- Host non-op gap **55–87 ms** (87 ms × 40/64 = 54 ms lower bound; upper bound
  keeps the measured 87).
- Expert cache hit 70–90 %; misses 22–66 MB/token at 7.1 GB/s = **3–9 ms**.
- FPGA 0.6 TMAC/s (4,000 lanes × 150 MHz); active MACs ≈2.45 GMAC → ~4 ms, so
  the FPGA is **DDR-bound, not lane-bound**.

| Architecture | Time | tok/s |
|---|---:|---:|
| Host-only, all weights on host DDR | 61.6 + 30–50 + 55–87 = 147–199 ms | 5.0–6.8 |
| Host trunk + FPGA experts | 56.5 + 6.8 + 3–9 + 55–87 = 121–159 ms | 6.3–8.3 |
| FPGA trunk + experts, host scan/gap sequential | 81.4 + 3–9 + 55–87 = 139–177 ms | 5.6–7.2 |
| FPGA trunk + experts, host scan/gap overlapped | max(81.4 + 3–9, 55–87) = 84–90 ms | **11.1–11.9** |
| Pure FPGA roofline, all weights resident, host free | 81.4 ms | **12.3** |
| Same at 36.4 GB/s user-side | 72.4 ms | 13.8 |

**Theoretical ceiling ~12–14 tok/s; realistic 8–11 tok/s; host-only 5–7 tok/s.**
The original 10–14 target is plausible for Qwen4 ternary — unlike Bonsai dense,
where the 303 ms host non-FFN floor capped it at ~3. The board DDR is the limit;
adding lanes does not help. PCIe is enough for expert misses but cannot stream
the 2.416 GB trunk (that would be ~340 ms/token).

Caveat: the 4.5 GiB board cannot hold the 8.81 GiB of trunk + all experts. The
11–12 tok/s row assumes the trunk plus a hot expert set fit and the host
scan/gap overlaps; with a 50 % expert hit rate, subtract ~1–2 tok/s. The 12–14
row is a pure roofline, not an implementable layout.

Comparison:

| System | tok/s | Notes |
|---|---:|---|
| Bonsai 27B dense, host+FPGA | 2.3–3.1 | measured replay |
| Qwen4 ternary, host+FPGA | **8–11** | estimate; 12–14 theoretical |
| Phone Tarkh Qwen4 96E | 21.3 plain / 28.8 DF2 | pruned, short context |

## Recommendation


This is the strongest pivot candidate found so far, but do not commit to it on
author-reported numbers. A 1–2 day verification:

1. Download v2 (23.55 GB), verify the reassembled SHA-256
   `100ba4d5…c637`, inspect the GGUF tensor types and the PTQ1_0-MoTE layout.
2. Try the awzeal engine on the 3070 (sm_86; the release targets sm_80/89/120 —
   check whether sm_86 is supported) or the CPU path. If neither runs Qwen4,
   estimate the port cost against the upstream llama.cpp Qwen4 graph.
3. Measure: tokens/s at 1k and 64k, peak host RAM, active expert bytes/token,
   and a quality spot-check (the release includes CE tables, not RULER/NoLiMa).
4. Only then decide: pivot to Qwen4-35B-A3B, or keep the 27B dense route at
   ~3 tok/s.

## Links

- Model release v2: <https://github.com/Aitherium/aitherkvcache/releases/tag/aitherzeal-35b-v2-ptq1-mote>
- Model release v1: <https://github.com/Aitherium/aitherkvcache/releases/tag/qwen4-35b-a3b-ptq1-mote-v1>
- Engine: <https://github.com/Aitherium/awzeal-core>
- Blog (Bonsai blueprint): <https://blog.aitherium.com/blog/bonsai-2-5-is-a-blueprint-awzeal-qwen4>
- Blog (AitherZeal v2): <https://blog.aitherium.com/blog/aitherzeal-35b-v2-multiteacher-router-dropout-awzeal>
- Official model: <https://huggingface.co/Qwen/Qwen4-35B-A3B>
