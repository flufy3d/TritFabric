# TritFabric 详细开发计划（M2b – M6）

> 状态（2026-12-09，**全部阶段完成**）：阶段 0（G2b）、阶段 1（M3 / G3）、阶段 2（M4 / G4 实板）、阶段 3（M5：WP-3.1a/b、WP-3.2
> ADR 0007、WP-3.3 微批流水；G5 除 32k / 64k 冷 Prefill 时延外通过）与 **M6 / WP-4.0（G6）** 均已关闭——实板 128k `B=1` Decode
> 20.44 tok/s、128k 冷 Prefill 23.15 min、128k 快照 1.68 GB 恢复 0.78 s 且与直接续算逐比特一致、128k 检索 + NoLiMa 5/6、
> 一键脚本 `scripts/verify_tritfabric.ps1`（`reports/m6-128k-and-hardening.md`）。本文件保留为立项时的开发计划原文。
> 架构依据：[ADR 0006](decisions/0006-qwen4-specialized-engine.md)、[architecture.md](architecture.md)、[plan.md](plan.md)。
> 实测基准：[m2-qwen4-port-assessment.md](../reports/m2-qwen4-port-assessment.md)。

---

## 0. 研发模式与监工纪律

- **执行分工**：
  - **监工/架构师（当前会话）**：负责拆单、定义头文件与数值/性能契约、通过 CloudCLI API 派发 **Opus** 编码任务、本地编译与运行测试、做 `llvm-mca` 微架构分析、逐门把关并提交 git。
  - **编码 Worker（Opus）**：按工作包（WP）分级调用：
    - **`opus` (`effort: max`)**：核心算法、Xbyak 微内核、AVX2 热点算子、精确数值对齐、SystemVerilog RTL 与时序/DMA 架构。
    - **`opus` (`effort: medium`)**：GGUF 加载器、CMake/LTO/PGO 构建配置、Oracle 对拍测试框架、质量/热度/熵分析脚本、CLI 与 benchmark 封装。
- **工程铁律**：
  1. **绝不提交密钥、模型、大日志或构建产物**（API Key 仅运行期注入，不落仓库）。
  2. **先对齐 Oracle，再做极致优化**：所有新算子与微内核必须先通过与 `flufy3d/llama.cpp`（`feat/qsa-sparse-decode @ 104431274`）的逐层数值对拍，再谈提速。
  3. **先 Profiling，后手写汇编**：主力为 **C++20 + `clang-cl`/LLVM（ThinLTO + PGO）+ AVX2 Intrinsics + Xbyak**；静态汇编仅用于 `llvm-mca` 与实测 profiling 确认仍有明显收益的 Top 热点。
  4. **单 WP 闭环**：每个工作包必须通过「零警告编译 + 数值门 + 吞吐/带宽门」才合入并启动下一个 WP。

---

## 1. 阶段 0：工具链就绪与 M2b 门收尾（预计 0.5–1 天）

> 目标：装齐编译与 JIT 底座，补齐进入 M3/M4 前的最后 3 个实测数据，并导出黄金 Oracle 真值。

### WP-0.1 工具链安装与构建骨架（监工 + `medium`）
- **安装 LLVM/Clang**：部署 `clang-cl`、`lld-link`、`llvm-profdata`、`llvm-mca`（Windows MSVC ABI 兼容，确保可直连 `llama.dll` 与 Win32 PCIe DMA 驱动）。
- **引入 Xbyak**：将 Xbyak（BSD-3 单头文件库）固定版本放入 `third_party/xbyak/` 并记录于 `third_party/README.md`。
- **建立 `host/CMakeLists.txt`**：
  - C++20，Ninja 生成器，`clang-cl` + `lld-link`；
  - Preset：`release`（`-O3 -march=haswell -flto=thin`）、`pgo-gen`（`-fprofile-instr-generate`）、`pgo-use`（`-fprofile-instr-use`）、`asan-debug`。
- **验收**：编译并运行最小 AVX2 + Xbyak 烟雾测试，确认 `llvm-mca -mcpu=haswell` 与 `llvm-profdata` 可用。

### WP-0.2 数据审计：专家热度分布 & BF16 指数熵（`medium`）
- **BF16 指数无损压缩比实测**：编写 stdlib Python 脚本扫描 `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf` 中全部 40 层 `hc_*`（645 MiB BF16）与 `indexer`/`beta_alpha`，统计 8-bit 指数分布与前缀码无损压缩率（验证 25–35% 带宽节省假设，产出实测报告）。
- **40 层专家激活热度统计**：在长文 + 代码 + 问答混合样本（8k/32k）上记录 40 层 × 256 专家路由频次，绘制 Top-K% 专家覆盖率曲线，**实测确认 55% 常驻专家（3.60 GiB）的真实命中率**。

### WP-0.3 32k 质量筛查 & Golden Oracle 导出（门 G2b，`medium`）
- **32k 质量筛查**：在 `flufy3d/llama.cpp @ 104431274` 上跑 32k RULER（单针/多针/KV 检索）与 NoLiMa 子集，确认 1.75 bpw QAT 模型检索质量过关。
- **基线 3 次重复中位数**：补齐 `llama.cpp`（`-t 6 -tb 8`, Q8 KV, `-fa on`）在 2048、8k、32k 的 3 次重复中位数（tok/s、bytes/token、RSS）。
- **导出 Golden Oracle Fixtures（存入 `runs/oracle/`，git-ignored）**：
  - 短（~20 tok）、4k、8k 三个固定 prompt（`--temp 0`）；
  - 导出逐层关键张量（`hc_pre`、GDN 输出、QSA `top_k` block IDs 与 FA 输出、Router Top-8 IDs & weights、MoE 输出、`lm_head` logits）及前 64 步贪婪 token ID，作为 M3 逐层对拍的绝对真值。

**阶段 0 通过门（G2b）**：
- `clang-cl` + Xbyak + `llvm-mca` 烟雾通过；
- 32k 检索质量无静默崩塌；
- 专家热度与 BF16 压缩比转为实测值；
- Golden Oracle 齐备。

---

## 2. 阶段 1：M3 自研 C++20 特化 Host 引擎（`host/`）

> 目标：打造 Qwen4-35B-A3B 专属纯 Host 引擎，彻底消灭 `ggml` 调度开销、补齐 `kv_rows` 稀疏 GQA-8 FA 与高速 `PTQ1_0` 微内核，做到 **64k `B=1` ≥ 9.0 tok/s（目标 9.5–10.5）**，并天然预留 50/50 TP 与 Hit/Miss MoE 异构回调接口。

### 计划目录布局

```text
host/
  CMakeLists.txt
  include/tritfabric/
    config.hpp           # 编译期固化 Qwen4-35B-A3B 维度常量
    gguf_loader.hpp      # 零拷贝 GGUF v3 读取与 PLE mmap
    tensor_types.hpp     # PTQ1_0 / Q4_K / Q6_K / Q5_0 / Q8_0 / BF16 内存布局
    thread_pool.hpp      # 6 物理核自旋屏障(Decode) / 8-12T(Prefill)
    state_cache.hpp      # Q8 KV(64k=0.70GiB) + f32 GDN(60MiB) + QSA K(40MiB) + Snapshot
    engine.hpp           # 静态零分配前向主循环 + Oracle Dump Hook + FPGA Split Hook
    speculative.hpp      # 零显存 Prompt/Suffix N-gram 草稿与 B=4 验证
  src/
    gguf_loader.cpp
    thread_pool.cpp
    ple_lookup.cpp       # 精确复刻 qwen4exp PLE n-gram hash
    engine.cpp
    kernels/
      norm_rope_hc.cpp   # 融合 RMSNorm / IMRoPE / HC(pre+post) / SwiGLU
      gdn_f32.cpp        # 30 层 Conv4 + f32 DeltaNet 递推（AVX2）
      qsa_sparse_fa.cpp  # 并行 Indexer + Top-512 + 紧凑 kv_rows GQA-8 Q8 FA
      gemv_avx2.cpp      # BF16 / Q6_K / Q4_K / F32 参考与 AVX2 内核
      fwht512.cpp        # AVX2 FWHT-512
    xbyak/
      ptq1_jit.cpp       # Xbyak PTQ1_0 (+可选 2-bit 热冷专家) B=1,4,8,16,32 微内核
      q4k_q6k_jit.cpp    # Xbyak Q4_K / Q6_K B=1,4,16,32 分块 GEMM/GEMV
      bf16_jit.cpp       # Xbyak BF16 (hc_*) B=1,4,16,32 分块 GEMM/GEMV
      gqa8_fa_jit.cpp    # (按需) Xbyak GQA-8 Q8_0 8-head 寄存器驻留内循环
    fpga/
      device_iface.hpp   # 统一加速接口（本地 CPU mock / 1768 PCIe ring）
    main.cpp             # CLI + 基准模式 + Oracle 校验模式
tests/
  test_gguf_and_ple.cpp
  test_kernels_parity.cpp
  test_layer_oracle.cpp  # 逐层对拍 runs/oracle/
  test_end2end_tokens.cpp
```

### 工作包拆分与依赖

| WP | 模块 | Opus 档位 | 核心交付 | 验收门 |
|---|---|---|---|---|
| **WP-1.1** | GGUF 加载 + 静态工作区 + 线程自旋池 | `medium` | 解析 882 张量、校验 SHA/布局、PLE mmap、64B 对齐工作区、无锁自旋屏障（支持 Win32 物理核绑核） | 加载 < 3 s；RSS 与 `llama.cpp` 相当；屏障空转 < 1 µs |
| **WP-1.2** | 全链路参考前向实现（先求 100% 数值一致） | `max` | 完整实现 PLE、HC、30×GDN f32、10×QSA（含紧凑 `kv_rows`）、Router、FWHT-512 + `PTQ1_0` MoE、`lm_head`、采样 | 与 `runs/oracle/` 逐层 rel L2 ≤ `1e-4`；2048/4k/8k 前 64 贪婪 token **100% 一致** |
| **WP-1.3a** | 热点 1：紧凑 `kv_rows` GQA-8 稀疏 FA + 并行 QSA | `max` | 单次读 K/V 并发算 8 个 Q head（AVX2/Xbyak）、6 核并行 `TOP_K`、零拷贝 `pooled` K | 64k 下 10 层稀疏 FA **≤ 5 ms**（对比 `llama.cpp` ~31 ms），QSA 索引+选块 **≤ 6 ms**；数值误差 ≤ `1e-4` |
| **WP-1.3b** | 热点 2：Xbyak `PTQ1_0` + 融合 `FWHT-512` 微内核 | `max` | 固定形状 `2048×512`/`512×2048`，支持 `B=1,4,8,16,32`；用 `llvm-mca -mcpu=haswell` 消 Port 5 瓶颈；评估 2-bit 轻量热缓存 | 40 层 8 专家 `B=1` 从 26.5 ms 压到 **≤ 12–15 ms**；Prefill `B=16/32` ≥ **250 GMAC/s**；与参考 bit-exact |
| **WP-1.3c** | 热点 3：Xbyak Trunk (`BF16/Q6_K/Q4_K`) + 融合 HC/Norm | `max` | 消除中间 `CPY`，支持 `B=1,4,16,32` 与 50/50 TP 切片；`llvm-mca` 验证 Load 端口打满 | 2.13 GB Trunk `B=1` 稳定 **≥ 38 GB/s（≤ 56 ms）**；GDN 30 层 ≤ 4.0 ms；非矩阵乘地板 **≤ 22 ms** |
| **WP-1.4** | Clang ThinLTO + PGO 闭环 & 热点汇编审查 | `medium` (`max` 按需) | 8k/32k decode+prefill 采集 PGO 并重编；QPC 逐算子复盘；仅对确认仍有寄存器溢出/端口失衡的 Top-1/2 内核加静态汇编 | 确认调度/未解释 gap **< 2 ms**；记录 LTO+PGO 前后实测增量 |
| **WP-1.5** | Prefix Snapshot + 零显存投机（N-gram `B=4`）+ G3 验收 | `medium` | KV/GDN/QSA 对齐落盘与秒级恢复；prompt/suffix n-gram 草稿与 `B=4` 验证；64k 3 次重复中位数验收 | **门 G3**：64k `B=1` ≥ **9.0 tok/s**；Peak RAM ≤ 24 GB；与 `llama.cpp` 分布/贪婪一致 |

---

## 3. 阶段 2：板卡前置实测与 M4 特化 FPGA 1768 矩阵核心（`fpga/`）

> **硬门槛**：M2b 质量门 + M3 门 G3 全部通过，且完成 WP-2.0 板卡实测回放后，才启动 RTL 编写。

### WP-2.0 板卡硬件前置实测（1–2 天，复用 `MS-FPGA1768-Hardware-Lab`）
1. **PCIe 轮询延迟门**：在现有 DMA shell 上实测用户态 pinned ring + MMIO doorbell 4 KiB / 8 KiB ping-pong 往返延迟（目标单次 < 10 µs，120 次/token < 2 ms）。
2. **72-bit 关 ECC DDR4 实测**：确认 4.50 GiB 可达且双通道持续读带宽 ≥ 34–36 GB/s。
3. **热基线**：记录满载风扇风道下的芯片结温曲线。
4. **M3+硬件精确回放**：把 M3 实测的非矩阵乘地板与 Host 50% TP 耗时填入回放表，确认 M5 预测 **≥ 16 tok/s** 才开启 WP-2.1。

### WP-2.1 单层硬件规格与黄金向量冻结（`medium`）
- 冻结 4.50 GiB DDR4 内存映射（0.70 GiB 50% Trunk + 0.20 GiB 50% `lm_head` + 3.60 GiB 55% 最热路由专家）；
- 冻结描述符格式（`op_type`, `batch B=1..64`, `ddr_addr`, `M/N/K`, `expert_ids[8]`, `bf16_packed_flag`）；
- 从 M3 引擎导出全格式单层真值向量（供 RTL Verilator/ModelSim 仿真与上板对拍）。

### WP-2.2 Arria 10 10AX115 单一双格式矩阵核心 RTL（`max`）
- **复用 Lab Shell**：PCIe Gen3 x8 + 2 × 72-bit DDR4 EMIF（不碰 QSA/GDN/KV/FA）。
- **核心模块**：
  1. `ddr_burst_streamer.sv`：双通道 576-bit 突发预取 + 片上 M20K 双缓冲；
  2. `ternary_ptq1_core.sv`：4,096–6,144 三值加减通道（~160–200K ALMs @ 200 MHz）+ 硬连线 9 级 `FWHT-512` + 融合 SwiGLU，`B = 1..64`；
  3. `dsp_quant_core.sv`：~1,024–1,280 颗静态定点数 DSP（双 18×18 / 打包 INT8 @ 250 MHz）+ `Q4_K` / `Q6_K` / 无损 `BF16` 指数流式解包器，`B = 1..64`；
  4. `fp32_assist_unit.sv`：~128–256 颗硬 FP32 DSP（组缩放、Router F32、部分和归约、`lm_head` Top-32 过滤）；
  5. `pcie_poll_ring.sv`：用户态轮询描述符环与 4–8 KiB 激活/部分和 DMA。

### WP-2.3 仿真、Quartus 综合与单层上板验收（门 G4）
- 仿真逐元素对齐 M3 黄金向量（三值与无损 BF16 bit-exact，量化矩阵 rel err ≤ `1e-3`）；
- Quartus Prime Pro 25.1 布局布线与时序收敛（`fit.summary` + `sta.summary` 建档）；
- **门 G4**：上板实测持续 DDR4 读 ≥ **30 GB/s**（72-bit raw）、单层精度过门、连续高载温控安全。

---

## 4. 阶段 3：M5 异构集成与 M6 128k 硬化

### WP-3.1 Host + 1768 50/50 TP & 55% 热点专家 Hit/Miss 并发（`max`）
- 在 `host/src/fpga/` 实现 1768 轮询驱动后端，替换本地 mock；
- 启动一次性加载 4.50 GiB 权重到板卡 DDR（~0.7 s）；
- Decode 逐层 50/50 异构 TP + **Hit/Miss 并发 MoE**（FPGA 算命中热点专家 ∥ Host 同时算未命中冷专家 + 共享专家，**PCIe 零权重传输**）。

### WP-3.2 `B = 4..8` 投机验证 & `B = 32..256` 分块冷 Prefill 协同（`max`）
- 打通 `B=4..8` 投机验证（prompt/suffix n-gram 复用同一套矩阵核心）；
- 打通 `B=32..256` 微批冷 Prefill（256 专家按驻留表分流：FPGA 并行算 55% 专家分组，Host 并行算 45% 专家分组，零跨 PCIe 权重传输）。

### WP-3.3 门 G5 / G6 最终验收与归档（`medium`）
- **门 G5（64k Q8 全量 KV，3 次重复中位数）**：
  - 单用户 `B=1` ≥ **16 tok/s**（估算目标 17.5–19 tok/s）；
  - `B=4` 投机 ≥ **28 tok/s**（估算目标 30–36 tok/s）；
  - 32k 冷 Prefill ≤ **3 min**（64k ≤ 6 min）；
  - PCIe 同步 < 2 ms/step；质量（RULER/NoLiMa）与 M3/oracle 一致。
- **门 G6（M6 硬化）**：128k Q8 KV（1.40 GiB）质量与速度建档、一键复现脚本与报告归档。

---

## 5. 开工前待用户确认事项

1. **是否批准按本计划启动阶段 0（装 LLVM/Clang + Xbyak + 跑 M2b 质量/专家热度/BF16 熵门与 Oracle 导出）并随后进入阶段 1（M3 自研 C++20 Host 引擎）？**
2. **本地安装 LLVM/Clang 方式**：默认通过 `winget install LLVM.LLVM` 安装标准 LLVM 工具链（含 `clang-cl`、`lld-link`、`llvm-profdata`、`llvm-mca`），是否同意？
3. **Git 推送**：是否一并将文档同步提交（`32b18c7` 与本开发计划提交）推送到 `origin/main`？
