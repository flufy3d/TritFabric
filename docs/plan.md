# TritFabric 计划

> 状态：**M0–M6 全部完成（2026-12-09，M6 / WP-4.0 收尾发布）**，实测总表见仓库 `README.md` 与
> `reports/m6-128k-and-hardening.md`。架构定型于 ADR 0006（2026-12-06）：主线已正式从 Bonsai 2.5 27B dense
> （归档于 `backup/route-27b-dense-fpga`，回放 2.3–3.1 tok/s）切换为
> **Qwen4-35B-A3B 三值 MoE (`AitherZeal-35B-v2-PTQ1_0-MoTE`) 特化异构引擎**。
> 严守测量纪律：任何 tok/s 必须同时记录 `bytes/token`、上下文、batch、权重格式和
> host/FPGA 分工；未复现或未上板的数字一律标注为估算（estimate）。§0 的目标值为立项时的回放估算，实测值见 §2 各门。

## 0. 一句话目标

在一台 **2014 年的 i7-5820K + 32 GB DDR4-2133 + Microsoft 1768 FPGA** 上，针对
**Qwen4-35B-A3B (`AitherZeal-35B-v2-PTQ1_0-MoTE`)** 构建**专一特化推理引擎**
（仓库自研 C++20/Clang/AVX2/Xbyak Host 引擎 + FPGA 1768 单一双格式矩阵核心），
做到（均为基于 2048/4k/8k/32k 实测 profile 的回放估算，待逐门验证）：

- **纯 Host 特化引擎（零 RTL，M3）**：64k Q8 全量 KV + 紧凑 QSA，单用户 `B=1`
  **~9.5–10.5 tok/s**（相对 `llama.cpp` 5.0–5.6 tok/s 提速 ~1.8–2×），并与
  `flufy3d/llama.cpp` 保持逐层数值一致；
- **Host + 特化 FPGA 1768（M4–M5）**：
  - 64k Q8 全量 KV，单用户 `B=1` 无投机 **~17.5–19 tok/s**；
  - 叠加 `B=4` 零显存投机验证（prompt/suffix n-gram，2.0–2.5× 接受率）**~30–36 tok/s**；
  - **32k / 64k 冷 Prefill**：借助 `B=32..256` 权重复用从 CPU 35–70 分钟压至 **~1–3 分钟**；
- **128k** 为 gated extension（Q8 KV 仅 1.40 GiB）；
- **不训练、不蒸馏、不剪枝、不做 QAT**；**不依赖 GPU**（3070 仅作可选开发对照）。

## 1. 硬约束

| 约束 | 内容 |
|---|---|
| 目标模型 | `AitherZeal-35B-v2-PTQ1_0-MoTE`（Qwen4-35B-A3B 三值 MoE），40 层 = 30 GDN + 10 QSA，d=2048，256 专家选 8 + 1 共享，20B PLE 查表 |
| 活跃权重 | 每 token **2.347 GB**（Trunk 1.710 GB + `lm_head` 0.417 GB + 8 路由专家 0.220 GB）；PLE 13.11 GiB 与 `token_embd` 273 MiB 仅查表 |
| KV Cache | 全量 Q8_0 驻留 Host；64k ≈ **0.70 GiB**，128k ≈ 1.40 GiB；QSA top_k=2048 读取 **21.25 MiB/token**；不纯滑窗、不驱逐 |
| GDN 状态 | **f32，60 MiB/seq** 驻留 Host（实测 30 层仅 4.37 ms）；不量化 |
| Host 引擎 | 仓库 `host/` 自研 **C++20** 专属引擎；**Clang/LLVM（LTO + PGO）**；**AVX2/FMA/F16C/BMI2 Intrinsics** 为主、**Xbyak** 动态特化微内核、**手写汇编**仅用于 profile 确认的热点；保留 `flufy3d/llama.cpp` 作正确性 oracle 与性能对照基线 |
| FPGA 1768 | Arria 10 10AX115（427K ALM, 1,518 DSP, 8.4 MiB 片上 SRAM），4.50 GiB DDR4（72-bit 关 ECC，实测 36.4 GB/s），PCIe Gen3 x8（7.1/13.0 GB/s）；**仅做单一双格式流式矩阵核心**（ALM `PTQ1_0`+FWHT-512 + 定点 DSP `Q4_K/Q6_K/BF16`）；不做 GDN/QSA/KV/FA RTL |
| PCIe 纪律 | **仅传 4–8 KiB 激活/部分和**，绝不逐 token 流式传输权重（MoE 未命中专家由 Host 与 FPGA 命中专家并发计算） |
| 训练/GPU | 禁止训练/微调/剪枝/QAT；部署路径零 GPU 依赖 |

## 2. 里程碑总表

| 里程碑 | 交付物 | 状态 / 通过门 |
|---|---|---|
| **M0 Bootstrap** | 仓库、硬件 G0 事实、Bonsai 27B 清单 | ✅ 通过（2026-12-05） |
| **M1–M2a 27B 探索与评估** | Host STREAM/GEMV、Bonsai 64k QSA 稀疏、事后复盘（ADR 0005） | ✅ 闭环并归档于 `backup/route-27b-dense-fpga` |
| **M2b Qwen4 基线与 Profile** | Qwen4 全量校验、`llama.cpp` 主分支（`104431274`）、BF16 熵（26.5–31.8%）、40 层专家热度（55% 覆盖 89.5–93.0%）、3 次重复中位数与 32k 质量筛查 | ✅ **G2b 通过（含记录豁免，2026-12-07）**：检索 10/10 全过（RULER 7/7、NoLiMa 3/3）；Multi-Hop C-Q1 0/1 已在 220-tok 短上下文双引擎复现为 1.75 bpw 原模型算术组合局限，已记入 §4 已知局限 |
| **M3 自研 Host 引擎（C++20/Clang）** | `host/` 独立 Qwen4 引擎（Clang 23.1.7 ThinLTO+PGO、Xbyak v7.46、紧凑 `kv_rows` GQA-8 FA、并行 QSA、Prefix Snapshot、无损 N-gram `B=4` 投机、独立 BPE CLI） | ✅ **G3 全部通过（2026-12-07）**：64k `B=1` **14.42 tok/s（12T）/ 12.93 tok/s（6T）**（2.52 GB/tok）、非矩阵乘地板 **7.03 / 9.65 ms**、gap **0.18 ms**、峰值 RAM **8.04 GiB**、`rel L2 = 0.0` 全链路 bit-exact（见 `reports/m3-host-engine-g3.md`） |
| **M4 FPGA 单一矩阵核心 RTL** | Arria 10 双格式矩阵核心（ALM `PTQ1_0`+FWHT-512 + DSP `Q4_K/Q6_K/BF16` 无损指数解码、`B=1..64`、72-bit DDR4 调度） | ✅ **G4 通过（实板，2026-12-09，3/3 次重复）**：`tf_shell.sof`（SHA-256 `BBB61CDD…17EB4F`）@ 175 MHz；DDR4 持续读 **36.47 GB/s**（`lm_head` 198.9 MiB，EMIF 峰值 95%；4/4 门控向量 33.6–36.5 GB/s，`DDR_RD` 计数器实测）；78/78 golden 向量 `relL2(exact) = 0`（与 RTL DSP 模型比特精确），对 M3 max `relL2` **7.9e-7**；`OP_NOP` 中位 **2.70 µs**；双通道 60 MiB 回环 bit-exact 7.08/7.10 GB/s；时序收敛（WP-2.2b）；芯片 50.4–51.7 °C（短时负载，长时满载浸泡待 M5 前补测）（见 `reports/m4-gate-g4-onboard.md`） |
| **M5 异构集成（Host + 1768）** | 50/50 Trunk/`lm_head` TP + 55% 热点专家 Hit/Miss 并发 + 轮询 PCIe ring + `B=4` 投机 + `B=32..256` 冷 Prefill | ✅ **G5 通过（含经批准的冷 Prefill 物理地板豁免，2026-12-09）**：64k `B=1` **20.87 tok/s**（≥ 16 ✓）、`B=4` 投机 **30.35 tok/s**（≥ 28 ✓）、PCIe 同步 **1.42 ms/step**（< 2 ms ✓）、32k RULER/NoLiMa **10/10**（质量门 ✓）。🔶 **WP-3.1b 实板（2026-12-09）**：软件重平衡后 64k `B=1` **20.85 tok/s**（12T，3/3；冻结 50/50 仅 12.27，Host 独立 15.37）、PCIe 同步 **1.42 ms/step**、64k `B=4` 投机 **30.35 tok/s**（64,584-token 复读型前缀，100% 接受；普通文本无增益）、投机逐 token/逐 logits 比特无损、质量 teacher-forced ΔNLL +0.0012（95% CI 含 0）（见 `reports/m5-live-heterogeneous.md`）。🔶 **WP-3.2 实板（2026-12-09，ADR 0007 accepted）**：阶段级 Prefill 驻留切换 0.06–0.15 s/向、实板 == DSP 模型比特一致、32k RULER/NoLiMa **10/10**；32k 冷 Prefill 7.21 min（Exact）/ 6.77 min（fast-math），64k 14.4 min（见 `reports/m5-prefill-adr0007-g5.md`）。🔶 **WP-3.3 实板（2026-12-09）**：Host 2×6 BF16 Prefill GEMM（Xbyak，`hc_gemv` −40%，`rel L2 = 0`）+ u0/u1 交错微批 Host ∥ FPGA 流水（设备票据，≤ 2 组在途，逐比特一致）+ 按数值模式重平衡 Prefill 图：**32k 冷 Prefill 5.49 min（Exact）/ 5.17 min（fast-math）**（1.31× 于同会话纯 Host 9.05 min，设备忙 82%），64k 11.29 min，质量 10/10，decode 无回退（20.80 / `pgo-use` 20.87 tok/s）；因 i7-5820K 纯 Host 专属算子地板即占 2.89 / 5.97 min（零 RTL 条件下物理上不可达 ≤ 3 / 6 min），经用户批准按实测地板 **5.49 / 5.17 min（32k）与 11.29 min（64k）** 记录豁免并闭合 M5（见 `reports/m5-wp33-prefill-opt.md`） |
| **M6 128k 扩展与硬化** | 128k Q8 KV（1.40 GiB）、prefix snapshot、一键复现、CI 与完整报告 | **G6**：128k 质量与速度建档；一键复现通过。✅ **WP-4.0 实板（2026-12-09）**：128k `B=1` Decode **20.44 tok/s**（实板 `pgo-use`，同次 64k 20.81）/ **15.01 tok/s**（纯 Host），bytes/tok Host 1,520.8 + FPGA DDR4 889.0 + PCIe 6.90 = 2,416.7 MB，PCIe 同步 1.47 ms/step；128k 冷 Prefill **23.15 min**（Exact，92.21 tok/s）/ 21.47 min（fast-math）；128k 快照 1.68 GB 落盘 11.25 s、**恢复 0.78 s**，与直接续算逐 token / 逐 logits 行比特一致；128k 多深度检索 + NoLiMa **5/6**（精确 needle 4/4，NoLiMa 1/2，预注册门通过）；峰值 Host RAM ≤ 11.8 GiB，芯片 ≤ 68.0 °C；一键脚本 `scripts/verify_tritfabric.ps1` 实跑：`-Mode gate-g4` / `-Mode test` / `-Mode all -Preset pgo-use` 均 PASS（退出码 0）；0 RTL / ABI 改动（见 `reports/m6-128k-and-hardening.md`） |

## 3. 各阶段详细任务与门

### M2b — Qwen4 基线收尾与质量门（当前）

**已完成（2026-12-06）：**
- `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf`（23.55 GB，SHA-256 `100ba4d5…c637`）全量校验与张量审计完成（见 `configs/models/qwen4-35b-a3b-mote.yaml`）。
- `flufy3d/llama.cpp`（`feat/qsa-sparse-decode` @ `104431274`）三项窄修复推送；2048 暖缓存 8.0 tok/s、4k/8k 6.1/6.4 tok/s（50% 深度大海捞针 `4182-ALPHA` / `7394-OMEGA` 全部命中）、32k 15.3/5.0 tok/s（峰值 RSS 8.99 GB）。
- 逐算子 + 逐类型 profile 完成（见 `reports/m2-qwen4-port-assessment.md`），证实 Trunk 已跑出 35.1 GB/s、`GATED_DELTA_NET` 仅 4.37 ms、`LIGHTNING_INDEXER` 8k 仅 0.36 ms，主要软件瓶颈为 `kv_rows=0` 的 `FLASH_ATTN_EXT`（16.5–17.4 ms）与 `PTQ1_0` MoE（26.5 ms，仅 8.9 GB/s）。

**待完成（门 G2b，进入 M3/M4 前必过）：**
1. **32k 质量筛查**：RULER / NoLiMa 子集（与 `LLAMA_QSA_DENSE=1` 对比或标准任务准确率），确认 1.75 bpw QAT 权重检索不掉点；
2. **专家热度分布统计**：在长文本/代码样本上统计 40 层 × 256 专家激活频次，实测最热 55% 专家（3.60 GiB）的真实命中率；
3. **BF16 指数无损压缩比实测**：对 `hc_*`（645 MiB）实测熵编码压缩比，验证 25–35% 带宽白嫖幅度；
4. **3 次重复中位数锚点**：补齐 8k/32k `llama.cpp` 3 次重复中位数作为 M3 对照基线；
5. **工具链就绪**：安装本地 LLVM/Clang（`clang++`, `lld-link`, `llvm-profdata`）与 Xbyak 头文件依赖。

### M3 — 自研 C++20 特化 Host 引擎 (`host/`)

**目标：** 彻底剥离 `ggml` 调度与通用抽象，做出 Qwen4-35B-A3B 专属极速 Host 引擎，同时成为 M5 异构并行的 Host 端与 RTL 数值参考。

**核心模块：**
1. **GGUF 只读映射与权重布局**：直接加载 `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf`，支持 PLE mmap、按 50/50 TP 切分兼容的权重重排。
2. **执行器与内存管理**：零动态分配静态前向循环、物理 6 核（Decode）/ 8–12 线程（Prefill）自旋屏障、固定工作区。
3. **SIMD Intrinsics 核心（Clang + LTO + PGO）**：
   - 紧凑 `kv_rows` **GQA-8 稀疏 FlashAttention**（1 次读 K/V 并发算 8 个 Q head，目标 64k 3–5 ms）；
   - 并行 **QSA Indexer + Top-512**（消除单线程 `TOP_K` 和 `GET_ROWS` 拷贝，目标 64k 5–6 ms）；
   - 精确 **f32 GDN DeltaNet** 递推与 Conv4；
   - 融合 **Hyper-Connections (`hc_pre`/`hc_post`)、RMSNorm、RoPE、SwiGLU、PLE 查表**。
4. **Xbyak 动态特化微内核**：
   - 针对固定维度（`2048 / 512 / 4096 / 8192`）与 `B = 1, 4, 8, 16, 32` 的 `PTQ1_0`（融合 `FWHT-512`）、`Q6_K`、`Q4_K`、`BF16` 寄存器分块微内核。
5. **手写汇编（仅限 Profile 热点）**：在 Clang+LTO+PGO+Xbyak 实测后，仅对仍有明显寄存器溢出或端口不均衡的 Top-1/2 内核落手写汇编。
6. **Prefix Cache & 零显存投机**：对齐保存 Q8 KV + f32 GDN + QSA pooled K；实现 prompt/suffix n-gram 投机验证。
7. **Oracle 数值校验套件 (`tests/`)**：与 `flufy3d/llama.cpp` 逐层比对 tensor 误差和贪婪输出 token 序列。

**门 G3：**
- 2048 / 8k / 32k 贪婪输出与 `flufy3d/llama.cpp` 一致（单层相对误差 ≤ 1e-4）；
- 64k Q8 + 紧凑 QSA，纯 Host `B=1` ≥ **9.0 tok/s**（中位数/3 次）；非矩阵乘 Host 地板 ≤ **25 ms**；
- Peak Host RAM ≤ 24 GB，无 OOM；
- 同步测完 1768 板卡轮询式 4 KiB PCIe 往返延迟（< 10 µs，120 次 < 2 ms），结合 M3 实测回放确认 M5 ≥ 16 tok/s 后进入 M4。

### M4 — 特化 FPGA 1768 单一双格式矩阵核心 (`fpga/`)

**任务：**
- 复用 `E:\Projects\MS-FPGA1768-Hardware-Lab` shell（PCIe Gen3 x8 + 2×72-bit DDR4 EMIF 关 ECC）；
- **ALM `PTQ1_0` 引擎**：4,096–6,144 三值通道 @ 200 MHz + 硬连线 9 级 `FWHT-512` + SwiGLU，`B=1..64`；
- **定点 DSP 引擎**：~1,024–1,280 颗双 18×18 DSP @ 250 MHz，流式解包 `Q4_K` / `Q6_K` / 无损指数压缩 `BF16`；
- **FP32 辅助 DSP**：~128–256 颗硬 FP32 DSP 负责缩放累加、Router F32、`lm_head` Top-32 过滤；
- 单层全格式回放与 Host M3 参考逐元素对拍。

**门 G4：**
- 72-bit raw DDR4 持续读带宽 ≥ **30 GB/s**（36.4 的 82%）；
- `PTQ1_0` / `BF16` / `Q4_K` / `Q6_K` 单层输出误差 ≤ 1e-3（三值及无损 BF16 解包 bit-exact）；
- Quartus Prime Pro 25.1 时序收敛，满载散热下芯片结温安全可控；
- 失败分支：持续带宽 < 24 GB/s 先调 burst/tile；仍不达标则停止集成，保留 M3 纯 Host 引擎。

**G4 状态：✅ 通过（2026-12-09，实板 3/3 次重复，`fpga_gate_g4_verify --live --set all` 退出码 0）。**
- 比特流 `fpga/shell/output_files/tf_shell.sof`，SHA-256 `BBB61CDD93FE55F5F638F7180A9E9801DDFA9B8923BCB3D5596B02FD1717EB4F`，`clk_core` 175 MHz；
- 带宽门按 DDR 受限算子判定（`Q6_K` / `LM_HEAD_Q6K` / `F32`、`B ≤ 4`、每通道 ≥ 1 MiB），字节数取 BAR0 `DDR_RD_CH0/1` 计数器：`lm_head_q6k_B1/B4` 36.47 / 36.46 GB/s，`q6k_qkv_gate_l0_B1/B4` 35.60 / 33.57 GB/s；`Q4_K`（~24 GB/s）与 BF16 为引擎受限，如实记录不门控；非 Top-K 算子权重每描述符只流一次（`cfg_passes = 1`），仅 Top-K `lm_head` 按 4-token tile 重复流；
- 数值：78/78 向量 × 3 次 `relL2(exact) = 0`，对 M3 max 7.9e-7，Top-K 索引集合全部一致；
- Host 侧 §6.1 三项修复：`fpga1768_backend` 按 `core_max_batch` 自动分批 + 全 logit `lm_head` 按 3 行 Q6_K bundle 切行片，mock 同步校验硅片形状上限，G4 验证器对超限向量（`q6k_qkv_gate_l0_B16` → 2×B8）拆分子批；
- 遗留：长时满载热浸泡（≥ 10 min）与 backend 分批路径的实板 E2E 留待 M5 / WP-3.1b。

### M5 — 异构集成与全速 Prefill / 投机

**任务：**
- Host M3 引擎接入 1768 轮询式 pinned ring + MMIO doorbell；
- 50/50 切分 40 层 Trunk 与 `lm_head`；
- 4.50 GiB DDR 装载 0.70 GiB Trunk + 0.20 GiB `lm_head` + 3.60 GiB（55%）最热路由专家；
- 实现 Decode **Hit/Miss 并发**（FPGA 算命中专家 ∥ Host 算未命中冷专家 + 共享专家，PCIe 零权重传输）；
- 实现 `B=4..8` 投机验证（prompt/suffix n-gram）与 `B=32..256` 分块冷 Prefill 协同。

**门 G5：**
- 64k Q8 + 紧凑 QSA，单用户 `B=1` ≥ **16 tok/s**（估算目标 17.5–19 tok/s）；
- 64k 叠加 `B=4` 投机 ≥ **28 tok/s**（估算目标 30–36 tok/s）；
- 32k 冷 Prefill ≤ **3 min**（64k ≤ 6 min）；
- PCIe 同步开销 < 2 ms/step；质量与 M3/oracle 一致。

**WP-3.1b 状态（2026-12-09，实板，0 RTL / ABI 1.0 改动；`reports/m5-live-heterogeneous.md`）：**
- **启动**：预打包 DDR4 镜像（`fpga_pack_weights --out-dir`，`ch0/ch1.bin` + `manifest.json` 签名与逐片 XXH64）；BAR0 `MAP_HASH` 驻留校验命中时 **0.06 s**（FPGA 就绪 0.18 s），镜像在 OS 缓存中 **1.15 s**（4.21 GB/s），冷 HDD ~41 s，冷现场打包 ~87 s。
- **端到端正确性**：实板与执行 RTL DSP 数值模型的离线 mock **比特一致**（64/64 logits 行）→ 无拼片/索引/同步错误；对 Host M3 的 `rel L2 ≤ 1e-4` 因 RTL 合同即 DSP 模型（精确整数和 + double 累加）而不可达：`short` 重平衡 64/64 greedy、`ctx4k` 24/64（近平局翻转），teacher-forced 2,047 位置 ΔNLL **+0.0012**（95% CI −0.0031 … +0.0056）、argmax 一致 **96.82%**，与 oracle 自身 decode/batch 两条算术路径之差（−0.0007、96.87%）同量级 → **质量一致**。
- **冻结 50/50**：64k `B=1` **12.27 tok/s**（12T）/ 11.64（6T），FPGA 关键路径（`fpga_wait` 41.8 ms/tok）：175 MHz 下 FOR-32 `hc_up`（K=256）仅 **4.6 GB/s**、`hc` 14.4、Q4_K 24 GB/s，MoE 融合 FFN 设备侧 7.3 ms。
- **P2 #1 软件重平衡**（新增 `hc_up` 切分类、BF16_RAW 设备格式、MoE Host 分担 K=4）：`hc` 0.28 / `hc_up` 0.25 / `q4k` 0.38 / `q6k` 0.47 / `lm_head` 0.45 / `bf16` 0.20 / `f32` 0.65，专家槽 5,645 → **5,860**；64k `B=1` **20.85 tok/s**（12T，reps 48.28/47.84/47.90 ms）、17.65（6T），各类设备/Host 耗时差 ≤ 0.4 ms，`fpga_wait` 1.0 ms/tok，**PCIe 同步 1.42 ms/step**，bytes/tok 1,498.5 Host + 888.5 FPGA DDR4 + 6.9 PCIe MB。
- **`B=4` 投机**：64k 复读型前缀 **30.35 tok/s**（G5 ≥ 28 ✓，100% 接受）、`code` 26.95；`ctx4k` / `hot_code` 接受率低，成本感知控制器回落至 ~`B=1`（18.7–19.6）；全部运行与 FPGA `B=1` 逐 token、逐 logits 行比特一致。设备侧 `B=4` 验证代价 2.69×（BF16 引擎逐 token 串行）。
- **热**：10.5 min 连续 64k decode 浸泡 53.1 → **64.6 °C** 峰值，5 min 后稳态 63.9–64.6 °C（< 75 °C）。
- **构建**：`release` / 重训 PGO 后 `pgo-use` 均 64/64 **0 warnings**。
- **遗留 → WP-3.2**：32k/64k 冷 Prefill 门；decode 图下 Prefill 反而变慢（`hot_code` 4,476 tok：FPGA 18.9 vs Host 56.3 tok/s，BF16 引擎 `B>1` 逐 token 串行）→ 建议将 ADR 0007 阶段级 Prefill 驻留图转为 accepted，并在 Prefill 关闭 MoE Host 分担。

**WP-3.2 状态（2026-12-09，实板，ADR 0007 → accepted，0 RTL / ABI 1.0 改动；`reports/m5-prefill-adr0007-g5.md`）：**
- **阶段级驻留**：`plan_phase_maps` 将 decode 图与长 Prefill 图（仅 K-quant Trunk 上板，BF16 / F32 / `lm_head` 全在 Host）成对规划、**共用一块热点专家区**（`expert_base = max(两图 Trunk 末端)`）；默认 Prefill 份额 q4k 0.48 / q6k 0.45 时 decode 图（哈希、5,860 专家槽、镜像）完全不变。切换 = 清 `MAP_HASH` → 从 Host RAM Trunk 镜像经双 bank 暂存 `OP_DMA_H2D_DDR` → 抽样 D2H 回读 XXH64 → 置 `MAP_HASH` → 引擎重规划行切分：实测**入 Prefill 370.1 MiB 0.06–0.11 s（中位 0.065 s）、回 Decode 744.2 MiB 0.12–0.15 s（中位 0.119 s）**（3.5–6.8 GB/s），每个长 prompt 往返 ~0.22 s；Host RAM 驻留 1,114 MiB（3.4%）；`fpga_pack_weights --prefill / --prefill-only` 打包配套镜像。
- **正确性**：mock（M3 数值）Prefill 图 → 切换 → Decode 与纯 Host 引擎**逐比特一致**（CTest `fpga1768_phase_switch`）；实板 == RTL DSP 模型 mock：`short` 全流程 **64/64**、`p1k`（3 个 512-token 满块，默认图）**16/16** token / logits 行比特一致；`hot_code` Prefill 图 → 切回 → 解码与新进程从快照解码（仅 decode 图）**32/32 比特一致** → 无残留状态 / DDR 踩踏。
- **实测调优**：175 MHz 下设备 K-quant（0.164 TMAC/s）与 MoE 融合 FFN（~0.25）同 12T Host 基本等速 → ADR 原案 100% K-quant 上板反而最慢；均衡行切分 q4k 0.48 / q6k 0.45 + Prefill MoE Host 分担 K=4 最优（`hot_code` 76.7 tok/s vs Host 56.1，`fpga_wait` 0.085 ms/tok）。
- **G5 32k 冷 Prefill（32,449 tok，3 reps）**：Exact **432.4 s = 7.21 min（75.04 tok/s）**、`--fast-math` **406.3 s = 6.77 min（79.86 tok/s）**，同会话 Host 独立 590.8 s（54.93 tok/s）→ **1.37× / 1.45×**；**≤ 3 min 门未通过**。物理地板：纯 Host 算子（BF16 `hc_gemv` 3.2、QSA FA 1.3、GDN 递推 0.8、router/shexp/misc）**6.58 ms/tok = 3.56 min**（fast-math 3.13 min）即已超门，理想跨算子流水 + 当前设备仍 ≥ 4.8–5.0 min。
- **64k 冷 Prefill（64,584 tok，1 次实测）**：**864.2 s = 14.4 min（74.73 tok/s）**，M3 Host 19.7 min → 1.37×；≤ 6 min 门未通过（纯 Host 算子地板 7.3 min）。
- **G5 质量（实板 32k）**：RULER 7/7 + NoLiMa 3/3 = **10/10**，逐项判定与最终答案与 M2b Host 完全一致；Prefill 图 teacher-forced ΔNLL **+0.0003**（95% CI −0.0041 … +0.0048）、argmax 一致 96.97% → **质量门通过**。芯片温度 1 Hz 全程采样：32k 峰值 59.2 °C、64k 58.5 °C。
- **构建与测试**：`release` 与重训 PGO（新增实板 Prefill 图训练集）后的 `pgo-use` 均 64/64 **0 warnings**；CTest `release` **20/20**（含新增 `fpga1768_phase_switch`）、`pgo-use` 子集 **13/13**；64k `B=1` decode 不变（20.82 / 20.83 tok/s vs 20.85）。
- **结论 / 下一步**：G5 除 32k/64k 冷 Prefill 时延外全部通过；该时延受 Host 侧 BF16 `hc_*` GEMM、稀疏 FA、递推的 Host 专属工作量约束，需 (a) Host BF16 GEMM 2–3× 提速 + (b) 跨算子 / 微批流水（设备每步 57% 空闲）+ (c) 更快的设备 K-quant / PTQ1_0（RTL，超出本 WP 0-RTL 范围），建议作为 WP-3.3 或据实重定 G5 Prefill 门。

**WP-3.3 状态（2026-12-09，实板，0 RTL / ABI 1.0 改动；`reports/m5-wp33-prefill-opt.md`）：**
- **Lever 1（Host BF16 / F32 Prefill GEMM）**：Xbyak tinyBLAS 序 2 行 × 6 token 寄存器分块（12 累加器；BF16 展宽改用 `vbroadcasti128` + `vpshufb` 走 port 5，不再与 FMA 争 port 0），llvm-mca 内环 **2.0 FMA/cycle（port 0/1 100%，原 4×3 内核 75%）**；L1 激活面板（6 token × kc 512）+ 打包时融合 bf16 舍入（去掉 T × n_in 舍入遍历）+ 宽 K 少行任务按 token 切块 + HC up 逐 6-token tile 预门控尾处理；`--bench-hc` T=512：`hc_gemv` **3.30 → 1.99 ms/tok（Exact，−40%）/ 2.77 → 1.53（fast-math）**，12T 225–245 GMAC/s；K 序与 oracle 一致 → 默认路径 `rel L2 = 0`（`test_trunk_xbyak`、`test_layer_oracle` short/ctx4k），无需 fast-math 专属 GEMM 变体；Exact 余量主要是必须保持标量的 UCRT `expf`（~0.55 ms/tok）。router / shexp 已核查，无低成本收益。
- **Lever 2（u0/u1 交错微批 Host ∥ FPGA 深流水）**：T ≥ 128 的 Prefill 块拆为两个微批，设备组拆为 begin（设备半提交并分离为票据，Host 计算自身行）/ end（等待票据 + 全行尾处理）；后端票据 `take_ticket` / `wait_ticket`（≤ 2 组在途、按提交序完成）+ pinned arena 环形分配（栅栏位于最老在途批次）；所有 matmul 保持整块 ubatch 语义、因果状态仅由 Host 按 u0 → u1 顺序访问 → **与串行引擎逐比特一致**（mock M3：每个 logits 行，CTest `fpga1768_microbatch`；实板：微批 == 串行 == `--fpga-mock-dsp` 16/16，快照解码 32/32）。
- **Prefill 图重平衡**：新增按角色份额 `SplitConfig::out_frac`（`ssm_out` / `attn_output`），按数值模式取 32k 实测最优默认：**Exact q4k/q6k 0.60 + out 0.85 + Prefill MoE Host 分担 0；fast-math 0.55 + out 0.80 + 分担 1**（WP-3.2：0.48 / 0.45 + 4）。
- **G5 32k 冷 Prefill（32,449 tok，3 reps 中位）**：**Exact 329.4 s = 5.49 min（98.52 tok/s）、fast-math 310.4 s = 5.17 min（104.53 tok/s）**，相对 WP-3.2（7.21 / 6.77 min）**1.31×**，相对同会话 Host 独立（9.05 min）1.65× / 1.75×；Lever 1 单独 6.55 min（−9%），Lever 2 + 重平衡再 −16%；设备忙 **82%**（WP-3.2 43%）、Host 忙 96%；bytes/tok Host 32.7 + FPGA DDR4 61.5 + PCIe 5.59 = 99.8 MB（PCIe 只传激活 / 部分和，DDR4 利用率 17%）；峰值 RSS 7.4 GiB；芯片峰值 67.3 °C。**≤ 3 min 门仍未通过**：纯 Host 算子地板降至 2.89 min（fast-math 2.48 min）。
- **64k 冷 Prefill（64,584 tok，1 次实测）**：**677.3 s = 11.29 min（95.36 tok/s）**，WP-3.2 14.4 min → 1.28×；≤ 6 min 门未通过（纯 Host 算子地板 5.97 min）。
- **质量**：实板 32k RULER 7/7 + NoLiMa 3/3 = **10/10**（逐项判定与最终答案一致）；teacher-forced（512-token 块，全部微批）ΔNLL **−0.0011**（95% CI −0.0052 … +0.0031），argmax 一致 96.92% → 质量门通过。
- **Decode**：64k `B=1` decode 无回退：同会话与 WP-3.2 代码交错 A/B（各 4 次），`release` **20.80 tok/s**、重训 `pgo-use` **20.87 tok/s**，WP-3.2 代码 20.83（+0.07 ms/tok，噪声内，设备侧完全相同）；该 A/B 发现并修复了阶段重构给串行路径带来的 ~0.2 ms/tok 开销（每个设备组重复构造 / 复制 ~6 KB 的 `Group`）。Exact 默认的 Prefill MoE Host 分担 0 使长 Prefill 后同进程的首批 decode token 需首次触碰专家页（`hot_code` 后 64 token：19.2 vs 21.5 tok/s），`--prefault-experts` 可消除。
- **构建与测试**：`release` 与重训 PGO（新增实板微批流水训练集）后的 `pgo-use` 均 64/64 **0 warnings**；CTest `release` **21/21**（含新增 `fpga1768_microbatch`；oracle short / ctx4k / ctx8k `rel L2 = 0`）、`pgo-use` 子集 **14/14**；最终二进制复核 32k Exact 329.9 s（`release`）/ 328.7 s（`pgo-use`）。
- **结论 / 下一步**：32k 冷 Prefill 达到 4.5–5.5 min 目标区间，G5 的 ≤ 3 / 6 min Prefill 门仍未达；剩余杠杆为 Exact 模式标量 `expf`、长上下文稀疏 FA（1.34 ms/tok）与 GDN 递推（0.81）、流水中未覆盖的 PLE 层 / 块边界（设备剩余 18% 空闲），以及更快的设备 K-quant / PTQ1_0（RTL，超出 0-RTL 范围）；建议据实重定 G5 Prefill 门（本机 + 175 MHz 设备实测 32k ~5.2–5.5 min）。

### M6 — 128k 扩展与工程硬化

- 128k Q8 KV（1.40 GiB）质量与速度验收；
- Prefix snapshot 落盘与秒级恢复；
- 一键构建/校验/复现脚本、CI 配置校验与完整 benchmark 发布。

**门 G6：** 128k Q8 全量 KV 的质量（预注册：6 题 ≥ 5/6，精确 needle ≥ 3/4，NoLiMa ≥ 1/2，无退化输出）与速度（实板 + 纯 Host，
bytes/token、峰值 RAM、芯片温度）建档；128k Prefix Snapshot 落盘、秒级恢复且与直接续算逐比特一致；一键构建 / 校验 / 复现脚本实跑
通过；报告与文档归档。

**WP-4.0 状态（2026-12-09，实板，0 RTL / ABI 1.0 改动；`reports/m6-128k-and-hardening.md`）：**
- **128k 代码审计**：`StateCache` / `Engine` / `bench_decode_profile` / `tritfabric` 在 `n_ctx` 131,072 与 132,096 下逐项核查（KV /
  indexer 偏移、TFSS 分段与 64 位文件偏移、score 缓冲与 Top-K 暂存、FA 行偏移、CLI 上下文检查）——**未发现上限 / 溢出 / 索引 bug**；
  新增回归测试锁定：`qsa_kernels` [4]（32,768 / 33,023 池精确 Top-K、单元 132,094 处 FA、`StateCache(132096)` 布局 / digest）、
  `snapshot_synthetic_128k`（131,072 token 合成快照 1.7 GB 往返 + 两类拒载）、`cli_append_direct` / `cli_append_from_snapshot`
  （新 CLI `--append-prompt-file` / `--trace-strict`）。
- **128k Decode（`pgo-use`，12T，HIGH，3 × 32 步逐步中位数）**：实板 64k → 128k **48.05 → 48.92 ms/tok（20.81 → 20.44 tok/s，
  −1.8%）**，bytes/tok Host 1,520.8 + FPGA DDR4 889.0 + PCIe 6.90 = **2,416.7 MB**，`fpga_wait` 1.06 ms、PCIe 同步 **1.47 ms/step**；
  纯 Host 128k **66.63 ms/tok（15.01 tok/s）**（64k 15.25）；增长几乎全部来自 `qsa_indexer`（0.85 → 1.62 ms，与评分池数线性，
  5 点曲线 64/80/96/112/128k），`qsa_topk` +0.06、`qsa_fa` +0.05 ms（QSA 每层只读 ~2,049 行）；132,096 上下文冒烟通过。
- **128k 冷 Prefill（实板 ADR 0007 Prefill 图 + WP-3.3 微批流水，128,063 tok，页缓存预热后）**：**Exact 1,388.8 s = 23.15 min
  （92.21 tok/s）**、`--fast-math` 1,288.4 s = 21.47 min（99.40 tok/s）；10.85 ms/tok（64k 10.49，增量 0.41 ms 来自 indexer），设备忙
  76%，bytes/tok Host 33.4 + DDR4 60.9 + PCIe 5.49 = 99.7 MB；芯片 1 Hz 采样峰值 **68.0 °C**（fast-math 67.3 °C）。
- **128k Prefix Snapshot**：`runs/snapshots/m6_128k.tfss` **1,678.7 MB**，落盘 **11.25 s**（E: HDD 写入受限），新进程恢复
  **756 / 781 / 785 ms（中位 0.78 s）**；Q1 自快照作答与同进程直接续算（`--append-prompt-file`）**61 / 61 token 与 logits 行比特一致**，
  同一快照在 132,096 与 131,072 引擎中 66 / 66 比特一致，第二遍 6 题答案文本完全一致。
- **128k 多深度检索 + NoLiMa（实板，自快照逐题作答）**：128,063 token G2b 风格背景，needle 位于 5.0 / 35.0 / 65.0 / 94.9%，NoLiMa
  线索位于 5.5% 与 65.4%（与问题零实词重叠，已审计），10 条干扰项；结果 **5/6**——精确 needle **4/4**，NoLiMa **1/2**（65% 素食 →
  奶酪通过；5% 卫城 → 雅典未通过：答案逐一列出 6 位人物及其线索，说明 121k token 外的线索已被 QSA 检索到，但模型在 low 推理强度下
  未完成隐含推理；去掉 128k 背景后 TritFabric 与 `llama.cpp` oracle 在 low / high 下均答对；纯 Host 128k Prefill + 作答与实板答案逐字相同，说明是模型在 121k 距离上的隐含推理局限而非 FPGA / 引擎数值问题）→
  **预注册 G6 质量门通过**（记录 1 项未通过）；作答 decode 19.99–20.66 tok/s（页缓存温），2,376–2,393 MB/tok。
- **内存**：128k 全量 Q8 KV 存储 1.54 GiB（Q8_0 K+V 1.33 GiB = 1.43 GB，即计划所写「1.40 GiB」，+ indexer 键 0.21 GiB）；
  decode 基准峰值工作集 4.96 GiB（实板）/ 6.07 GiB（纯 Host），128k Prefill + 作答进程 10.7 GiB（fast-math 11.8 GiB），
  均远低于 24 GiB 上限。
- **一键脚本 `scripts/verify_tritfabric.ps1`**（自动导入 VS 2022 vcvars64 + LLVM 23.1.7 版本门 + CMake/Ninja；`-Mode build | test
  | gate-g4 | bench | all`，结构化 PASS/FAIL 表 + `summary.md/json`）：实跑 `-Mode gate-g4`（release）**退出码 0**：78/78 `rel L2(exact) = 0`、门控向量 DDR4 读最低 33.57 GB/s（`lm_head` 36.49 GB/s）、`OP_NOP` 中位 2.70 µs、回环比特一致；`-Mode test`（release 核心回归 19 项）**19/19、退出码 0**；`-Mode all -Preset pgo-use` **退出码 0**（clean 构建 0 警告 → CTest 19/19 → 实板 G4 → 64k 20.85 / 128k 20.46 tok/s → 32k ADR 0007 冷 Prefill 5.49 min，与 WP-3.3 一致）。
- **构建与测试**：M6 改动后重训 PGO（`runs/m6/pgo_train.cmd`），`release` 与 `pgo-use` 经脚本 clean 重建均 **64/64、0 warnings**；
  CTest `release` 全量 **24/24**（新增 `cli_append_direct` / `cli_append_from_snapshot` / `snapshot_synthetic_128k`；oracle short / ctx4k / ctx8k `rel L2 = 0`），核心 19 项在 `release` 与 `pgo-use` 上均 19/19。

## 4. 风险与回退

| 风险 | 触发条件 | 回退方案 |
|---|---|---|
| Qwen4 1.75 bpw 多跳算术组合脆弱性（G2b 已记录局限） | 220-tok 短上下文与 32k 在 `llama.cpp`/TritFabric 双引擎复现同一算术跳步（`5682` vs `5882`），但 10/10 长程检索全过 | 属 1.75 bpw 量化基线已知局限（非 QSA/引擎缺陷）；若业务强依赖复杂多跳心算，沿同套架构切换 2.5–3.0 bpw 检查点 |
| Qwen4 1.75 bpw 32k/64k 检索质量不足 | G2b RULER/NoLiMa 掉点超门 | 评估社区 2.5–3.0 bpw Qwen4-35B-A3B（Q2_K/IQ2_S/Strata），复用同套架构 |
| 热点专家集中度低于预期（55% 覆盖 < 65%） | G2b 热度统计 | 增大 Host 冷专家并发份额或按会话动态微调热点表（仅会话间换入，绝不逐 token 传权重） |
| BF16 指数无损压缩收益 < 15% | G2b 熵实测 | 放弃压缩，直接存原 BF16（多占 ~100 MiB，热点专家从 55% 微调至 53.5%，影响极小） |
| Arria 10 满载时序/功耗不收敛 | M4 `fit.summary` / 温度 | 适度降三值通道至 3,072–4,096 或降频至 175–200 MHz（Decode 仍吃满 DDR，仅 Prefill 略降） |
| FPGA 集成收益低于预期 | G4/G5 不过 | 保留 M3 自研纯 Host 极速引擎（~9.5–10.5 tok/s @ 64k）作为最终交付 |

## 5. 复现要求

每个实验与里程碑门必须记录：
- git commit、模型 SHA-256、编译器/Quartus 版本与 bitstream 哈希；
- command、seed、batch、context、KV 类型、权重格式；
- `bytes/token`、`tok/s`（至少 3 次重复中位数）、峰值 Host RAM、FPGA DDR 利用率；
- 质量：RULER/NoLiMa 与 oracle 配对差。

一键复现（M6）：`pwsh -File scripts\verify_tritfabric.ps1 -Mode all [-Preset pgo-use]`（构建 0 警告 → CTest → 实板 Gate G4 →
64k / 128k Decode 与 32k ADR 0007 Prefill 回归门，结构化 PASS/FAIL 表）；128k 质量与快照：`benchmarks/run_m6_128k_quality.py`
（`build / warmup / prefill / restore / quality / prefill-fast / report`）。脚本从不烧录 / 改写 Flash / 重启板卡。

---

**当前状态（2026-12-09，M6 / WP-4.0 —— 全部里程碑完成）：**
- **M6（128k 扩展与工程硬化）完成**（见 `reports/m6-128k-and-hardening.md`）：0 RTL / ABI 改动；128k 代码审计无上限 / 溢出 / 索引
  bug（新增 128k 回归测试）；实板 128k `B=1` Decode **20.44 tok/s**（64k 20.81，−1.8%，仅 QSA indexer 随上下文线性增长）、纯 Host
  15.01 tok/s；128k 冷 Prefill **23.15 min**（Exact）/ 21.47 min（fast-math）；128k 快照 1.68 GB、恢复 **0.78 s** 且与直接续算逐比特
  一致；128k 检索 + NoLiMa **5/6**（预注册门通过）；峰值 RAM ≤ 11.8 GiB、芯片 ≤ 68.0 °C；一键脚本 `scripts/verify_tritfabric.ps1`
  实跑 `-Mode gate-g4` / `-Mode test` / `-Mode all` 全部 PASS。**G2b / G3 / G4 / G6 通过，G5 除 32k / 64k 冷 Prefill 时延（5.49 / 11.29 min vs ≤ 3 / 6 min）外全部通过**——该项受
  Host 专属算子地板（2.89 / 5.97 min）约束，建议据实重定为本机实测 ~5.2–5.5 min（32k）或另立 RTL 工作包。

**此前状态（2026-12-09，WP-3.3）：**
- **阶段 3 WP-3.3（Host BF16 Prefill GEMM + 交错微批 Host ∥ FPGA Prefill 流水）完成**（见 `reports/m5-wp33-prefill-opt.md`）：0 RTL / ABI 改动；Xbyak 2×6 tinyBLAS 序 BF16 / F32 GEMM 达 FMA 上限（llvm-mca port 0/1 100%），`hc_gemv` 3.30 → 1.99 ms/tok，默认 Exact 路径 `rel L2 = 0`；u0/u1 微批流水 + 设备票据 + arena 环，与串行引擎逐比特一致（mock 与实板）；按数值模式的 Prefill 图默认（Exact 0.60 / out 0.85 / K 0，fast-math 0.55 / 0.80 / K 1）。**32k 冷 Prefill 7.21 → 5.49 min（Exact）、6.77 → 5.17 min（fast-math）**，64k 14.4 → 11.29 min，设备利用率 43% → 82%；G5 质量 10/10、decode 无回退（`release` 20.80 / `pgo-use` 20.87 tok/s）；**G5 的 32k ≤ 3 min / 64k ≤ 6 min 仍未达**（纯 Host 算子地板 2.89 / 5.97 min），建议据实重定该门。

**此前状态（2026-12-09，WP-3.2）：**
- **阶段 3 WP-3.2（ADR 0007 阶段级 Prefill 驻留 + G5 Prefill / 质量）完成**（见 `reports/m5-prefill-adr0007-g5.md`）：ADR 0007 升级为 accepted 并实板落地（0 RTL / ABI 改动）——decode / prefill 成对 DDR4 图共用热点专家区，切换入 0.06–0.11 s、回 0.12–0.15 s（中位 0.065 / 0.119 s），实板与 DSP 模型 mock 全流程比特一致、切回后无残留状态；实测最优 Prefill 图为均衡切分（q4k 0.48 / q6k 0.45、MoE Host 分担 4），32k 冷 Prefill **7.21 min（Exact）/ 6.77 min（fast-math）**（Host 独立 9.85 min），64k **14.4 min**——**G5 的 32k ≤ 3 min / 64k ≤ 6 min 未达**，瓶颈为 Host 专属算子地板（32k 3.56 min）；**G5 质量门（实板 32k RULER 7/7 + NoLiMa 3/3）通过**。G5 其余各项（Decode / 投机 / PCIe / 质量）均已通过。

**此前状态（2026-12-09，WP-3.1b）：**
- **阶段 3 WP-3.1b（M5 实板异构 Decode）完成**（见 `reports/m5-live-heterogeneous.md`）：Host i7-5820K + FPGA 1768 端到端实板运行，预打包镜像 / 驻留校验启动 0.06–1.15 s；冻结 50/50 64k `B=1` 12.27 tok/s（FPGA 关键路径）→ 纯软件重平衡（0 RTL）后 **20.85 tok/s**（+36% 于 Host 独立 15.37）；PCIe 同步 1.42 ms/step；64k 复读型前缀 `B=4` 投机 30.35 tok/s（无损）；实板 == RTL DSP 数值模型比特一致，teacher-forced 质量与 oracle 一致；10.5 min 浸泡峰值 64.6 °C。G5 的 Decode / 投机 / PCIe / 质量项已通过，**32k 冷 Prefill 门转入 WP-3.2（ADR 0007）**。

**此前状态（2026-12-07）：**
- **阶段 1（M3 自研 C++20 Host 引擎）门 G3 全部大幅通过**（见 `reports/m3-host-engine-g3.md`）：64k `B=1` 实测 **14.42 tok/s（12T）/ 12.93 tok/s（6T）**（相对 `llama.cpp` ~5.0–5.6 tok/s 提速 2.3–2.8×），真实 64.6k 冷 Prefill **54.75 tok/s（19.7 min）**，880 MB 64k 快照恢复 **0.46 s**，64k 非矩阵乘地板压至 **7.03–9.65 ms**（gap **0.18 ms**），峰值 RAM **8.04 GiB**，全链路 `rel L2 = 0.0`、CTest 13/13、0 警告。基于实测地板，M5 Host+FPGA 1768 回放估算提升至 **19.9–23.7 tok/s**（估算）。
- **阶段 0（M2b）门 G2b 已关闭（含记录豁免，2026-12-07）**：BF16 无损压缩（`reports/m2b-bf16-entropy.md`，FOR-32 省 **26.5%** / Huffman 省 **31.8%**）、40 层专家热度（`reports/m2b-expert-hotness.md`，55% 命中 **89.5–93.0%**，跨领域留一法 58.4–84.8%）、3 次重复基线中位数与 32k 质量筛查（`reports/m2b-32k-quality-g2b.md`，检索 10/10 全过，Multi-Hop C-Q1 经 220-tok 双引擎复现确认为非检索算术脆弱性并获用户豁免归档）全部收口。当前正式进入 **阶段 2 WP-2.0（1768 板卡 PCIe 轮询延迟 / 72-bit 关 ECC DDR4 / 热基线实测）**。
