# TritFabric 计划

> 状态：bootstrap，2026-12-05。先测量，后写 RTL；任何 tok/s 数字都必须同时给出
> `bytes/token`、上下文、batch、权重格式和 host/FPGA 分工。

## 0. 一句话目标

在一台 **2014 年的 i7-5820K + 32 GB DDR4-2133 + Microsoft 1768 FPGA** 上，用
**Bonsai 2.5 27B** 的 **PTQ1_0 + QSA + MTP** 权重，做到：

- **64k 上下文，Q8 全量 KV，单用户；实测回放估算 2.3–3.1 tok/s**（原 10–14
  是带宽 roofline，忽略了 host 非 FFN 的 ~303 ms；见
  `reports/m2-estimate-postmortem.md` 与 ADR 0005，目标待重议）；
- 原 15–20 tok/s stretch 依赖 MTP 1.7+ 和 host/FPGA 重叠，二者实测都不成立；
- 128k 是 gated extension；256k 只做 archival/sparse mode；
- **不训练、不蒸馏、不剪枝、不做 QAT**。

## 1. 硬约束

| 约束 | 内容 |
|---|---|
| 模型 | Bonsai 2.5 27B，64 层 = 48 GDN + 16 full attention，d=5120，FFN=17408 |
| 权重 | PTQ1_0，约 6.0 GB；QSA + MTP 版本 6.00 GiB |
| KV | 全量 Q8；64k ≈ 2.1 GiB，128k ≈ 4.3 GiB，256k ≈ 8.5 GiB |
| GDN state | f32，151 MB/seq；不量化 |
| 注意力 | 64k 用 QSA top_k=2048；不纯滑窗、不永久驱逐 |
| 单用户 | batch=1；MTP 是唯一的“批量”杠杆 |
| host | i7-5820K，6C/12T，AVX2，32 GB DDR4-2133 四通道 |
| FPGA | 1768，4.5 GiB DDR，36.4 GB/s，PCIe x8 Gen3，1,518 DSP，427K ALM，约 8.4 MiB 片上 RAM |
| 训练 | 禁止；只能使用已发布的 QSA indexer / MTP head |

## 2. 目标架构

```text
Host CPU / DRAM
  ├─ QSA indexers (200 MiB)
  ├─ full attention + QSA selection
  ├─ Q8 KV cache (64k ≈ 2.1 GiB)
  ├─ GDN state (151 MB f32)
  ├─ MTP head + prompt n-gram lookup
  └─ FFN host shard
        │  PCIe x8 Gen3: hidden / partial only (10 KiB/layer)
FPGA 1768
  ├─ 4.5 GiB DDR, 36.4 GB/s
  ├─ ~4,000 ternary lanes
  └─ FFN gate/up/down shards (~3.8 GB)
```

**关键原则：**

- 权重 resident 在各自 DDR；**PCIe 不传权重**。
- Host 做 attention/KV/GDN/MTP；FPGA 做 FFN。
- 64k QSA 把 attention 读取从 2.1 GiB/token 降到约 64 MiB/token。
- MTP 同时摊薄权重和 KV；GDN 用“重放”而不是每步 151 MB 快照。
- 64k 冷 prefill 在 CPU+FPGA 上约 25–35 分钟。部署路径必须支持**离线
  prefix cache**；3070 只作为可选的开发/预填对照，不是依赖。

## 3. 里程碑总表

| 里程碑 | 周期 | 交付物 | 通过门 |
|---|---|---|---|
| **M0 Bootstrap** | 完成 | repo、README、计划、manifest、实验骨架 | ✅ G0 2026-12-05 |
| **M1 Baseline** | 第 1–2 周 | host STREAM/GEMV/attention 微基准；QSA 64k CPU；dense A/B | G1 带宽/内核；G2 QSA 质量 |
| **M2 Host runtime** | 第 3–5 周 | 维护 fork + PTQ1_0 loader、多列 GEMV、稀疏 QSA、Q8 KV、GDN f32、MTP | G3 64k 稀疏 + MTP ≥2.0 tok/s；回放 ≤100 ms/token |
| **M3 FPGA FFN** | 第 6–9 周 | 4,000-lane ternary GEMV、DDR tiling、PTQ decode、单层回放 | G4 ≥28 GB/s；bit-exact |
| **M4 Integration** | 第 10–12 周 | host+FPGA FFN 分片、PCIe ring、重叠 | G5 64k Q8+MTP ≥10 tok/s |
| **M5 Full TP** | 第 13–16 周 | QKV/GDN 也分片；全张量并行 | G6 ≥14 tok/s（回放 2.3–3.1，14 不可达；待重议） |
| **M6 Long context** | 第 17–20 周 | 128k QSA；256k sparse + snapshot | G7 128k ≥8 tok/s |
| **M7 Hardening** | 第 21–24 周 | 可复现 benchmark、CI、release | G8 一键复现 |

时间是最初规划，不是承诺；门不过就停在该阶段。

## 4. M0 Bootstrap（第 0 周）

**任务**

- 建立目录、README、AGENTS、LICENSE、`.gitignore`。
- 记录模型：`Ternary-Bonsai-2.5-27B-PTQ1_0-QSA-bonsai-v1-mtp.gguf`，
  6.00 GiB；QSA indexers 200 MiB；MTP head。
- 记录硬件：1768 板卡、host CPU/内存、PCIe 链路；3070 只记录为可选开发设备。
- 建立实验目录与配置模板。
- 确定不训练/不剪枝/不量化 GDN state 的硬约束。

**交付**

- `configs/models/bonsai25-27b-qsa.yaml`
- `configs/hardware/fpga1768.yaml`
- `configs/hardware/host.yaml`
- `experiments/00-baseline/README.md`

**门 G0**

- 模型 SHA256、文件大小、tensor 数、QSA indexer 数、MTP 头存在性记录在 manifest。
- 板卡 IDCODE、DDR 容量/带宽、PCIe 链路宽度、host 内存通道记录。
- 仓库无未说明的大文件；`models/`、`runs/` 被忽略。

**状态（2026-12-05）：通过。**

- 模型 `Ternary-Bonsai-2.5-27B-PTQ1_0-QSA-bonsai-v1-mtp.gguf` 已下载；
  6,442,564,320 B；SHA256 `c800d52b…7b68`；946 tensors；16 个 indexer（80 tensors）；
  `blk.64` MTP。见 `configs/models/bonsai25-27b-qsa.yaml` 与
  `docs/research/model-acquisition.md`。
- 板卡 IDCODE `0x02E060DD`；DDR 4.5 GiB 可达（物理 5 GiB，ECC）；当前 PCIe
  Gen3 x8；host 4 通道 DDR4-2133 全插满。见 `configs/hardware/` 与
  `reports/g0-hardware.md`。
- `models/`、`runs/` 已在 `.gitignore`；仓库无未说明的大文件。

## 5. M1 Baseline（第 1–2 周）

**问题：** 在写任何 runtime/RTL 前，64k Q8 + MTP 的真实上限是多少？QSA 的质量
是否值得？

**任务**

1. **Host 微基准**（空闲时复测，至少 3 次取中位数）：
   - STREAM read/copy/triad；6/12 线程；
   - int8 dot 峰值；
   - PTQ1_0 5-trit 现场解码 GEMV；
   - 2-bit/trit 重排后 GEMV；
   - 1/2/4 行查询批量 GEMV；
   - 64k QSA attention（2048 token）与 dense attention（65536 token）。
2. **QSA 模型基线**：
   - 下载 PTQ1_0 QSA MTP 6.00 GiB；
   - 校验 SHA256；
   - 在 CPU 上跑 64k Q8 + MTP；
   - 可选：在 3070 上跑 32k Q8 / 64k Q4（8 GB 限制），仅作对照；不作为验收；
   - `LLAMA_QSA_DENSE=1` 做 dense A/B；
   - 记录 tok/s、prefill、peak RAM/VRAM、MTP 接受率。
3. **质量基线**：
   - RULER 64k/128k 子集；
   - NoLiMa 64k/128k；
   - LongBench-v2 或项目自有长文档集；
   - 64k PPL（PG-19 / 日文 / 代码）；
   - QSA vs dense 的答案一致率、掉点。
4. **MTP**：
   - 逐位置接受率（draft 2/3/4）；
   - GDN 重放回滚原型；
   - ABCCBA 状态恢复测试。

**门 G1（host 内核）**

- STREAM read ≥ 40 GB/s（当前带后台负载 42 GB/s，目标空闲更高）。
- 重排后 4-query GEMV ≥ **250 GMAC/s**；若 <200，先优化或把更多权重划给 FPGA。
- PCIe 10 KiB 往返 <10 µs；128 次/步 <3 ms。

**状态（2026-12-05）：host 两项部分通过，G1 未闭合。**

- STREAM read 42.80 GB/s（12 线程）；6 线程 39.3–43.1 GB/s，受后台负载影响。
- 重排 + 4-query GEMV **262.9 GMAC/s**（12 线程）；6 线程仅 166.9，
  部署 FFN 必须用满 12 硬件线程。
- 原生 1.75 bpw 格式 4-query 只有 145.2 GMAC/s，**load-time 重排是必需项**。
- int8 峰值修正为 369.9 GMAC/s（旧 1,102 把 `vpmaddwd` 的 16 个乘积重复计入）。
- PCIe 往返延迟尚未测量，因此 G1 不能关闭。数据见
  `docs/research/host-kernel.md` 与 `runs/01-host-kernel/`。

**门 G2（QSA 质量）**

- 64k QSA vs dense：RULER/NoLiMa 掉点 ≤1–2 pp；PPL 恶化 ≤2%。
- 128k 只做记录，不作为主门；若 128k 掉点 >5 pp，128k 降级为实验模式。
- MTP 每步 ≥1.7 token；若 <1.5，10–12 目标下调。

**状态（2026-12-05）：** 模型已锁定，PTQ1_0 + QSA 已合并进
`flufy3d/llama.cpp` master（`18e1fa823`），CPU 4k dense 1.8 tok/s、QSA mask
路径可运行；见 `reports/m1-engine-port.md`。G1 host 两项在 12 线程达标
（read 42.8 GB/s、4-query 262.9 GMAC/s），PCIe 未测，G1 未闭合。

新增两个关键实测（`reports/m1-prefill-mtp.md`）：

- **prefill 只有 2.4 tok/s**：PTQ1_0 的 `vec_dot` 只支持 `nrc==1`，prefill 没有
  权重复用；64k 冷 prefill 约 7.6 小时，不是 25–35 分钟。
- **MTP draft 3 反而更慢**（1.3 vs 1.8 tok/s）：验证 4 行时权重被读 4 次。
  推断接受率约 2.9 token/step，但成本模型失败。4-query 内核是 1.3→~5 tok/s
  的关键，不是可选优化。

64k QSA-mask 单臂基线已完成：**prefill 2.2 tok/s（65k tokens 约 8.2 h）、
decode 1.4 tok/s、峰值 RAM 9.09 GB**；G3 不通过（差 4.3×），但无 OOM、64k Q8
KV 驻留正常。mask 路径按全量 KV 读取，实际 ~8.25 GB/token，QSA 的 64 MiB/token
目标尚未实现。见 `reports/m1-64k-baseline.md`。dense A/B 质量测量等 prefill
内核提速后再做。

多列 PTQ1_0 内核已合并（master `78a862107`）：prefill 2.4→4.1、MTP 1.3→2.1–2.4。
2-bit 重排分支实测 bit-exact 但端到端无收益（4.1→4.3，+21% 内存），不合并；
原因是 prefill 已按 16 token 复用权重，且 263 GMAC/s 依赖 g128 激活折叠、会改变
token。见 `reports/m1-reorder-result.md`。

per-op profile（`reports/m1-cpu-profile.md`）：prefill 89.7% 时间在 MUL_MAT，
decode 78.6%；生产有效 matmul 只有 **106 GMAC/s**（int8 峰值 370）。decode 另有
**87 ms/token** 完全落在 ggml op 之外（graph/plan/sampling）。MAC 构成：FFN
70.1%、GDN 投影 22.8%、attention 投影 6.9%。host-only 6 tok/s 需要 matmul 再快
2–3× 并砍掉 gap；FFN 正是 FPGA 分片要接走的部分。

**失败分支**

- QSA 质量不过 → 回退 dense 64k + 优化 AVX2 attention；目标 9–12。
- host 内核不过 → 扩大 FPGA 分片/全张量并行；目标 10–12。
- MTP 接受率低 → prompt n-gram + 更短 draft；目标 9–11。

## 6. M2 Host runtime（第 3–5 周；基于维护 fork）

**任务**

- 以 `flufy3d/llama.cpp` 为 host runtime 基座；QSA/MTP/FPGA FFN 以最小侵入方式加入，
  保留 upstream patch/merge 能力；记录 pin 的 commit。PTQ1_0（Prism 类型 143）与
  Qwen3.5 QSA 以独立提交移植进该 fork，不保留第二套引擎目录（ADR 0003）。
- PTQ1_0 权重加载：5-trit/byte 解码；Hadamard/scale 融合。
- 加载时无损重排为 2 bit/trit（host 侧多占约 28% 内存，约 3.2 GB）。
- 4-query 批量 GEMV；12 线程；非临时写。
- QSA indexer + top_k=2048 block 选择；Q8 KV 布局 `[layer][head][block][dim]`。
- GDN f32 状态；chunkwise/replay 回滚；不存每步快照。
- MTP：draft 3、min-p 0.1；prompt n-gram 混合。
- Prefix cache：Q8 KV + GDN state + QSA 元数据，按 token 前缀对齐。

**门 G3（host-only）**

- 64k Q8 + **真实稀疏 QSA**（dense-mask 路径不作数）+ MTP draft 3
  **≥2.0 已提交 tok/s**（CPU-only；3070 不计入部署，也不是前置条件）。
- 质量与 M1 的 QSA 基线一致；MTP 不改变分布。
- Peak host RAM ≤24 GB；无 OOM。
- 64k cold prefill 记录实际时间；warm cache ≤15 s。
- **集成前回放门：** 用实测 host 时间 + PCIe 往返（<10 µs）+ 步同步（<3 ms）
  回放 FFN 分片，预测 **≤100 ms/已提交 token** 才进入 M3（ADR 0004）。

## 7. M3 FPGA FFN（第 6–9 周）

**任务**

- 4,000 ternary lanes，150 MHz 量级；目标 0.6 TMAC/s。
- PTQ1_0 5-trit/byte 解码 + Hadamard/scale；权重布局按 burst 对齐。
- 1–2 MiB tile 双缓冲；DDR 36.4 GB/s 目标；PCIe 只传 hidden/partial。
- 单层 FFN 回放：host 参考 vs FPGA，逐元素误差门。
- 资源/时序报告：ALM、DSP、M20K、MLAB、Fmax。

**门 G4**

- 持续 DDR 读取 ≥ **28 GB/s**（36.4 的 77%）。
- 单层输出与 host 参考：相对误差 ≤1e-3（或 bit-exact，按定点规格）。
- 4,000 lane 时序收敛；功耗/温度在板卡安全范围。
- 失败分支：<25 GB/s 先调 tile/布局；<20 GB/s 停止整机 RTL，回到 host-only。

## 8. M4 Integration（第 10–12 周）

**任务**

- Host 与 FPGA 的 FFN 张量并行：按实测带宽/算力分配；每层一次 all-reduce。
- PCIe ring：pinned buffer、doorbell、双缓冲；避免 per-token 中断。
- Host 在 FPGA 算 FFN 时只做同层 FFN 分片/权重预取；B=1 的层间依赖不允许
  跨层 attention/GDN 重叠（原“重叠 ≥80%”假设已作废）。
- 端到端 64k Q8 + MTP；质量回归。

**门 G5**

- 64k Q8 + MTP **≥10 tok/s**；12 是 stretch。
  **状态：实测回放估算 2.3–3.1 tok/s，10 不可达；目标待重议
  （`reports/m2-estimate-postmortem.md`、ADR 0005）。**
- 质量与 host-only 一致（同一 token 序列/同一 seed）。
- PCIe 同步 <3 ms/step；host/FPGA 利用率记录。
- 失败分支：<8 tok/s 先查内核/重叠；仍不过则重议目标或换模型；8–10 也不可达。

## 9. M5 Full TP（第 13–16 周，stretch）

**任务**

- 把 QKV/GDN 投影也按 head 分片；host/FPGA 全程并行。
- 每层 2 次 PCIe 往返；128 次/step；目标 <3 ms。
- 重新配平权重：FPGA 约 3.3–3.4 GB；host 约 2.5–2.6 GB。
- 保持 QSA/KV/GDN 在 host。

**门 G6**

- 64k Q8 + MTP **≥14 tok/s**；15–20 需要 G1/G2 全部超额。
  **状态：回放估算 2.3–3.1 tok/s，14 不可达；待重议（ADR 0005）。**
- 重叠效率 ≥80%；无质量变化。
- 失败分支：保留 M4 的 10–12，不强行全 TP。

## 10. M6 Long context（第 17–20 周）

**任务**

- 128k QSA：KV Q8 4.3 GiB；QSA top_k 不变；质量门。
- 256k QSA：KV Q8 8.5 GiB；全量驻留 host DRAM；snapshot 落盘。
- Prefill：离线 prefix cache 是部署路径；3070 分块/offload 只作可选的开发对照。
  CPU+FPGA 只做 warm cache。
- GDN state + KV + QSA 元数据必须按同一前缀对齐。
- 256k 只作为 archival/sparse 模式；不作为交互承诺。

**门 G7**

- 128k Q8 + QSA + MTP **≥8 tok/s**；RULER/NoLiMa 掉点 ≤2–3 pp。
- 256k decode ≥8 tok/s 且 warm cache ≤15 s；否则 256k 仅文档归档。
- 64k 主目标不回归。

## 11. M7 Hardening（第 21–24 周）

- 一键复现：模型校验、patch、构建、benchmark、质量。
- CI：格式/链接/配置校验；不跑大模型。
- 发布：README、plan、architecture、benchmark 表、已知限制。
- 归档所有实验的 command/seed/hash/结果摘要。

## 12. 门汇总

| 门 | 条件 | 不通过时 |
|---|---|---|
| G0 | 哈希/规格/manifest 完整 | 不开始 baseline |
| G1 | host ≥40 GB/s；4-query ≥250 GMAC/s；PCIe <10 µs | 优化内核或扩大 FPGA 分片 |
| G2 | QSA 64k 掉点 ≤1–2 pp；MTP ≥1.7 | dense fallback；目标 9–12 |
| G3 | 64k 稀疏 + MTP ≥2.0 tok/s；回放 ≤100 ms/token | 继续修 host/稀疏路径；回放不过不写 RTL |
| G4 | FPGA DDR ≥28 GB/s；单层一致 | 调 tile；<20 停止 RTL |
| G5 | 集成 64k ≥10 tok/s（回放 2.3–3.1，待重议） | 重议目标或换模型；8–10 也不可达 |
| G6 | 全 TP ≥14 tok/s（回放 2.3–3.1，待重议） | 保留 M4；目标重议 |
| G7 | 128k ≥8 tok/s；256k 仅 cache | 128k 降级/256k 归档 |
| G8 | 一键复现 | 不发布 |

## 13. 实验矩阵

| 目录 | 问题 | 主要产物 |
|---|---|---|
| `experiments/00-baseline` | host/模型/板卡基线 | STREAM、GEMV、QSA、MTP 表 |
| `experiments/01-host-kernel` | host 重排/批量 GEMV/attention | GMAC/s、tok/s、误差 |
| `experiments/02-qsa` | QSA vs dense 质量/速度 | RULER/NoLiMa/一致率 |
| `experiments/03-mtp` | 接受率/回滚 | token/step、ABCCBA |
| `experiments/04-fpga-ffn` | FFN 内核 | GB/s、Fmax、资源 |
| `experiments/05-integration` | host+FPGA | 端到端 tok/s/重叠 |
| `experiments/06-long-context` | 128k/256k | KV 读取、tok/s、质量 |

## 14. 风险与回退

| 风险 | 触发 | 回退 |
|---|---|---|
| QSA 64k 质量不够 | G2 失败 | dense 64k + 优化 attention；9–12 |
| host GEMV 不够快 | G1 失败 | 2-bit/trit 重排、4-query、更多 FPGA |
| MTP 接受率低 | <1.7 | prompt n-gram、减少 draft、目标 9–11 |
| FPGA DDR 不够 | G4 <28 | 调 tile；再不行降 lane/目标 |
| PCIe 同步慢 | >3 ms/step | ring buffer、批量 all-reduce、减少往返 |
| 64k prefill 太慢 | >35 min | 离线 cache 为主；32k 交互；3070 仅可选对照 |
| 128k 质量差 | G7 | 128k 仅实验；64k 主目标 |
| 板卡/工具链问题 | Quartus/时序 | 用硬件 lab shell；保留 host-only 路径 |
| 社区 QSA 许可/哈希问题 | 校验失败 | 用官方 dense + 自研稀疏；不提交模型 |

## 15. 复现要求

每个实验至少记录：

- git commit、模型文件 SHA256、QSA patch SHA256；
- host 配置、FPGA bitstream/Quartus 版本、PCIe 链路；
- command、seed、batch、context、KV 类型、权重格式；
- `bytes/token`、tok/s（中位数/3 次）、peak RAM/VRAM、FPGA DDR 利用率；
- 质量：RULER/NoLiMa 分数、与 dense 的配对差；
- 失败原因和下一步。

## 16. 开放问题

1. QSA 64k 在中文/代码/长文档任务上的真实掉点是否 ≤2 pp？
2. i7-5820K 空闲时 STREAM 能否稳定 ≥45 GB/s？
3. 2-bit/trit 重排 + 4-query GEMV 能否到 250 GMAC/s？
4. MTP 在 64k 的真实接受率/回滚成本？
5. 64k 冷 prefill 的离线缓存/后台预填流程能否做到用户可接受？3070 只作可选对照。
6. FPGA 8.4 MiB 片上 RAM 下，1–2 MiB tile 是否足够？
7. 128k 是否值得作为产品模式，还是只做研究？
8. `flufy3d/llama.cpp` 的 pin commit 和 QSA/MTP/FPGA 改动的合并策略如何固定？

---

**当前下一步：** 路线已从 27B dense 转向 **Qwen4-35B-A3B ternary**
（AitherZeal v2）。27B dense 的 64k 实测 no-MTP 1.56、draft 1 1.65、draft 3
1.21 tok/s，回放 2.3–3.1，≤100 ms 门不通过（ADR 0005）。

Qwen4 ternary 已跑通：引擎 pin `104431274`（重复 GGUF key、qwen4
tokenizer、隐式 Hadamard 折叠三处修复），2048 和 32k 输出均连贯。32k 实测
**prefill 15.3 tok/s、decode 5.0 tok/s（200 ms/token）、峰值 RSS 8.99 GB**；
2048 decode 6.3 tok/s。32k 的 QSA 稀疏扫描只增加 41 ms/token。有效权重
带宽约 13.2 GB/s，而 host DDR 为 42.8 GB/s——host 是计算/gap 受限，不是
带宽受限。

因此 FPGA 的 10–12 tok/s 估算不成立：FPGA 即使接走 trunk+experts
（81.4 ms），也要与 host 的 ~138 ms 计算/gap 重叠，现实上限约 **7.2
tok/s**；串行则 4.6 tok/s。下一步顺序：先做 32k host profile
（GDN/QSA/PLE/matmul/gap），确认 7 tok/s 能否不改 RTL 达到；再做 32k
质量筛查（RULER/NoLiMa）；FPGA hot-expert cache 等 host 地板降下来再决定。
详见 `reports/m2-qwen4-port-assessment.md` 和
`docs/research/qwen4-ternary.md`。
