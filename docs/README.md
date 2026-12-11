# Documentation index

| Document | Purpose |
|---|---|
| [`architecture.md`](architecture.md) | Specialized Qwen4-35B-A3B dataflow, 4.5 GiB DDR4 map, C++20 host & FPGA matrix core. |
| [`decisions/0006-qwen4-specialized-engine.md`](decisions/0006-qwen4-specialized-engine.md) | Architecture decision: Qwen4-35B-A3B + C++20/Clang/AVX2/Xbyak host + single FPGA matrix core. |
| [`decisions/0007-prefill-ddr4-residency.md`](decisions/0007-prefill-ddr4-residency.md) | Phase-level DDR4 residency: paired decode / long-prefill maps. |
| [`faq.md`](faq.md) | Questions people asked: model quality, multi-card, CPU choice, the card's names, Quartus license, JTAG, cooling, flash boot, server speed and cache. |
| [`server.md`](server.md) | `tritfabric_server`: start / stop, OpenAI-compatible API, reasoning efforts, the three-layer prefix cache, opencode setup, performance and tuning. |
| [`../fpga/spec/ddr4_map_and_abi.md`](../fpga/spec/ddr4_map_and_abi.md) | Frozen 4.50 GiB DDR4 memory map, BAR0 registers, and ABI 1.0 descriptor specification. |
| [`../reports/`](../reports/) | Measured milestone reports (`m2b`–`m6`); final summary in [`m6-128k-and-hardening.md`](../reports/m6-128k-and-hardening.md). |

## Reading order

1. [`../README.md`](../README.md) for the one-page summary and build/reproduce commands.
2. [`architecture.md`](architecture.md) for how the C++20 host engine and FPGA 1768 matrix core fit together.
3. [`decisions/0006-qwen4-specialized-engine.md`](decisions/0006-qwen4-specialized-engine.md) and [`decisions/0007-prefill-ddr4-residency.md`](decisions/0007-prefill-ddr4-residency.md) for the design rationale.
4. [`../reports/m6-128k-and-hardening.md`](../reports/m6-128k-and-hardening.md) for the full end-to-end results on silicon.
