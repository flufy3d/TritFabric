# Documentation index

| Document | Purpose |
|---|---|
| [`plan.md`](plan.md) | Scope, milestones, gates, risks, fallbacks. Source of truth. |
| [`architecture.md`](architecture.md) | Dataflow, memory map, PCIe protocol, host/FPGA blocks. |
| [`decisions/0001-scope.md`](decisions/0001-scope.md) | Why 64k, QSA, PTQ1_0, MTP, host/FPGA split. |
| [`decisions/0002-llama-fork.md`](decisions/0002-llama-fork.md) | Use the maintained llama.cpp fork as the host runtime base. |
| [`research/qsa.md`](research/qsa.md) | QSA graft model notes and quality/speed evidence. |
| [`research/host-kernel.md`](research/host-kernel.md) | Host DRAM/GEMV measurements and kernel plan. |
| [`research/long-context.md`](research/long-context.md) | Sparse attention, KV, prefill, 128k/256k notes. |

## Reading order

1. `README.md` for the one-page pitch.
2. `docs/plan.md` for what will be built and in what order.
3. `docs/architecture.md` for how the pieces fit.
4. `docs/research/` for the evidence behind the choices.
