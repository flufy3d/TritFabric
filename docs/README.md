# Documentation index

| Document | Purpose |
|---|---|
| [`plan.md`](plan.md) | Scope, milestones, gates, risks, fallbacks. Source of truth. |
| [`dev-plan.md`](dev-plan.md) | Detailed work-package development plan (M2b–M6) and acceptance gates. |
| [`architecture.md`](architecture.md) | Specialized Qwen4-35B-A3B dataflow, DDR map, C++20 host & FPGA matrix core. |
| [`decisions/0001-scope.md`](decisions/0001-scope.md) | Original project charter (64k, Q8 KV, f32 GDN, no training, no GPU). |
| [`decisions/0002-llama-fork.md`](decisions/0002-llama-fork.md) | Original llama.cpp fork choice (now oracle/baseline per ADR 0006). |
| [`decisions/0003-host-engine-port.md`](decisions/0003-host-engine-port.md) | Single-fork PTQ1_0/QSA port policy. |
| [`decisions/0004-revise-g3.md`](decisions/0004-revise-g3.md) | Revised Bonsai M2 host gate & pre-RTL replay gate. |
| [`decisions/0005-withdraw-10-14-target.md`](decisions/0005-withdraw-10-14-target.md) | Pause of Bonsai 27B dense route (2.3–3.1 tok/s ceiling). |
| [`decisions/0006-qwen4-specialized-engine.md`](decisions/0006-qwen4-specialized-engine.md) | Active pivot: Qwen4-35B-A3B + C++20/Clang/AVX2/Xbyak host + single FPGA matrix core. |
| [`decisions/0007-prefill-ddr4-residency.md`](decisions/0007-prefill-ddr4-residency.md) | Phase-level DDR4 residency: paired decode / long-prefill maps (accepted in WP-3.2). |
| [`../reports/`](../reports/) | Measured milestone reports; the latest is [`m6-128k-and-hardening.md`](../reports/m6-128k-and-hardening.md) (128k, snapshots, one-click verification, end-to-end summary). |
| [`research/qwen4-ternary.md`](research/qwen4-ternary.md) | Qwen4-35B-A3B MoTE survey and release notes. |
| [`research/32k-extrapolation.md`](research/32k-extrapolation.md) | 32k screening and 64k extrapolation methodology. |
| [`research/qsa.md`](research/qsa.md) | QSA graft model notes and quality/speed evidence. |
| [`research/host-kernel.md`](research/host-kernel.md) | Host DRAM/GEMV measurements and kernel plan. |
| [`research/long-context.md`](research/long-context.md) | Sparse attention, KV, prefill, 128k/256k notes. |

## Reading order

1. `README.md` for the one-page summary.
2. `docs/decisions/0006-qwen4-specialized-engine.md` for the active architecture decision.
3. `docs/plan.md` for milestones, gates, and execution order.
4. `docs/architecture.md` for how the C++20 host engine and FPGA matrix core fit together.
5. `reports/m2-qwen4-port-assessment.md` for measured 2048/4k/8k/32k baselines and profiles.
