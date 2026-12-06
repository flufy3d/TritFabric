# M2b WP-0.2 Part A — BF16 exponent entropy & lossless compression audit

> Status: 2026-12-06. Measured from the full GGUF (all 213 BF16 tensors, every
> byte). Deterministic (no sampling, no seed). Round trip verified bit-exact.
> Hardware cost notes (LUT/M20K, Fmax) are **estimates**, not synthesized.

## Question

Can the BF16 tensors that the 1768 would stream (chiefly the 40×4 `hc_*`
Hyper-Connection matrices, 645 MiB, read in full every token) be compressed
**100% losslessly** by ≥ 25% with a coder that fits a single-cycle Arria 10
DDR4 streaming unpacker? Which coder wins?

## Command

```
python benchmarks/audit_bf16_entropy.py models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf --json runs/m2b-bf16-entropy.json
```

- Input: `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf`, 23,550,832,512 B, GGUF v3,
  882 tensors, data section at byte 11,005,312 (alignment 32).
- Stdlib-only Python 3.9.13; 12 worker processes. Scan of 718,864,384 B:
  **17.8 s**; total including round trips: 44.2 s. Output is identical to a
  single-process run.

## Method

A BF16 word is split into two planes: **sign+mantissa** (8 b, stored raw) and
**exponent** (8 b, entropy coded). All ratios below are
`(8 + exp_bits) / 16`, so they count **all** bits needed for exact
reconstruction, including headers and escapes. Global LUT = one table built
from the all-BF16 exponent histogram and shared by every tensor. Per-tensor
LUT = one table per tensor (cost summed). Schemes:

- **Huffman**: static canonical. Unlimited length, or length-limited to
  L ≤ 8/10/12 with package-merge.
- **top-K + escape**: an n-bit index into the K = 2ⁿ−1 most common exponents.
  The escape code is followed by the raw 8-bit exponent (n = 2/3/4/5).
- **FOR-B**: frame of reference per block of B = 32/64 weights. Each block
  stores min exp (8 b), width k (4 b), and B·k-bit offsets. It is lossless for
  any data, and every lane in a block has the same width.
- **win4+patch** *(analytic estimate, not round-tripped)*: a fixed 4-bit
  offset from base exponent 111 (exponents 111..126). Out-of-window exponents
  go to a patch list at an assumed 24 b each (16-bit index + 8-bit exp).

## Results

### Inventory and entropy

| Category | Tensors | Bytes | Elements | Zeros | Subnormal | Exp range | H(exp) b | H(s+m) b | (8+H)/16 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| hc_attn_down (`*_inject`) | 40 | 170,393,600 | 85,196,800 | 0 | 0 | 97..129 | 2.8183 | 7.9722 | 0.6761 |
| hc_attn_up | 40 | 167,772,160 | 83,886,080 | 0 | 0 | 96..129 | 2.8323 | 7.9711 | 0.6770 |
| hc_ffn_down (`*_inject`) | 40 | 170,393,600 | 85,196,800 | 0 | 0 | 94..128 | 2.7900 | 7.9721 | 0.6744 |
| hc_ffn_up | 40 | 167,772,160 | 83,886,080 | 0 | 0 | 95..129 | 2.8298 | 7.9668 | 0.6769 |
| **hc_\* (40×4)** | 160 | **676,331,520** | 338,165,760 | 0 | 0 | 94..129 | **2.8534** | 7.9720 | **0.6783** |
| hc_head_down (`output_hc_down`) | 1 | 4,194,304 | 2,097,152 | 0 | 0 | 99..128 | 2.8726 | 7.9723 | 0.6795 |
| hc_head_up (`output_hc_up`) | 1 | 4,194,304 | 2,097,152 | 0 | 0 | 101..128 | 2.8979 | 7.9659 | 0.6811 |
| indexer_k | 10 | 5,242,880 | 2,621,440 | 0 | 0 | 97..126 | 2.9150 | 7.9719 | 0.6822 |
| indexer_q | 10 | 20,971,520 | 10,485,760 | 0 | 0 | 96..127 | 2.8760 | 7.9718 | 0.6798 |
| eta_alpha (`ssm_beta_alpha`) | 30 | 7,864,320 | 3,932,160 | 0 | 0 | 92..126 | 2.9223 | 7.9720 | 0.6826 |
| ple_conv1d | 1 | 65,536 | 32,768 | 0 | 0 | 100..125 | 3.1121 | 7.9504 | 0.6945 |
| **ALL BF16** | 213 | **718,864,384** | 359,432,192 | 0 | 0 | 92..129 | **2.8915** | 7.9720 | **0.6807** |

- No zeros, subnormals, Inf, or NaN anywhere. Only 38 distinct exponents are
  used model-wide, and 36 in `hc_*`.
- The sign+mantissa plane is incompressible at 7.97 b of 8. All the gain comes
  from the exponent. The **lossless ceiling is 32.2% on `hc_*`**.

`hc_*` exponent histogram (count per exponent):
`94:1 95:1 96:2 97:8 98:8 99:27 100:32 101:93 102:167 103:274 104:668 105:1309
106:2603 107:5043 108:10308 109:20455 110:41092 111:81537 112:163033
113:326186 114:654987 115:1311258 116:2613538 117:5210968 118:10304900
119:19937727 120:37073084 121:62174701 122:83158088 123:73800512
124:33619729 125:6860001 126:741114 127:49262 128:2887 129:157`

### Exponent bits/element (global LUT unless noted)

| Category | H | Huff ∞ | Huff L≤12 | Huff L≤8 | Huff ∞ per-tensor | top-3/2b | top-7/3b | top-15/4b | top-31/5b | FOR-32 | FOR-64 | win4+patch* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hc_attn_down | 2.818 | 2.878 | 2.883 | 3.032 | 2.825 | 4.741 | 3.356 | 4.005 | 5.000 | 3.740 | 3.830 | 4.007 |
| hc_attn_up | 2.832 | 2.866 | 2.888 | 3.039 | 2.848 | 4.755 | 3.397 | 4.005 | 5.000 | 3.799 | 3.896 | 4.009 |
| hc_ffn_down | 2.790 | 2.902 | 2.883 | 3.030 | 2.806 | 4.703 | 3.339 | 4.005 | 5.000 | 3.739 | 3.830 | 4.007 |
| hc_ffn_up | 2.830 | 2.914 | 2.985 | 3.119 | 2.850 | 5.068 | 3.624 | 4.006 | 5.000 | 3.782 | 3.881 | 4.015 |
| **hc_\*** | 2.853 | 2.890 | 2.910 | 3.055 | 2.832 | 4.816 | 3.428 | 4.005 | 5.000 | 3.765 | 3.859 | 4.010 |
| indexer_q | 2.876 | 3.778 | 3.585 | 3.643 | 2.880 | 6.958 | 3.898 | 4.014 | 5.000 | 3.748 | 3.846 | 4.021 |
| eta_alpha | 2.922 | 3.948 | 3.718 | 3.756 | 2.908 | 7.346 | 4.007 | 4.045 | 5.000 | 3.846 | 3.960 | 4.111 |
| **ALL BF16** | 2.892 | 2.936 | 2.945 | 3.085 | 2.836 | 4.927 | 3.454 | 4.006 | 5.000 | 3.767 | 3.861 | 4.011 |

### Total size and savings on `hc_*` (676,331,520 B, all read every token)

| Scheme (global, lossless) | Ratio | Saving | Compressed bytes | Δ bytes/token | Decode shape |
|---|---:|---:|---:|---:|---|
| Entropy bound H(exp) | 0.6783 | 32.2% | — | — | — |
| Huffman unlimited (max len 28) | 0.6806 | 31.9% | 460,320,659 | −216.0 MB | variable 1..28 b |
| **Huffman L≤12** | 0.6818 | **31.8%** | 461,154,234 | −215.2 MB | variable, 4096-entry LUT |
| **Huffman L≤8** | 0.6909 | **30.9%** | 467,291,110 | −209.0 MB | variable, 256-entry LUT |
| top-7 / 3 b + escape | 0.7143 | 28.6% | 483,074,939 | −193.3 MB | 3 or 11 b; 5.35% escapes |
| **FOR-32** | 0.7353 | **26.5%** | 497,302,529 | −179.0 MB | fixed width per 32-block |
| FOR-64 | 0.7412 | 25.9% | 501,292,696 | −175.0 MB | fixed width per 64-block |
| top-15 / 4 b + escape | 0.7503 | 25.0% | 507,464,574 | −168.9 MB | 4 or 12 b; 0.064% escapes |
| win4 + patch* | 0.7506 | 24.9% | 507,651,832 | −168.7 MB | fixed 4 b + 0.040% patches |
| top-3 / 2 b + escape | 0.8010 | 19.9% | — | — | 2 or 10 b; 35.2% escapes |
| top-31 / 5 b + escape | 0.8125 | 18.7% | — | — | 5 b (0 escapes) |

The Huffman L≤8 and FOR-64 byte counts are computed from
`runs/m2b-bf16-entropy.json` as ⌈n·(8 + bits)/8⌉. The other byte counts are
printed by the script. All model BF16 tensors together (718,864,384 B) compress to
491,747,988 B with global Huffman L≤12 (31.6%) and to 528,656,640 B with
FOR-32 (26.5%).

FOR block widths on `hc_*`:
- B = 32: k=2 0.28%, **k=3 60.68%**, **k=4 38.83%**, k=5 0.21%. Max k = 5.
- B = 64: k=3 33.32%, k=4 66.18%, k=5 0.49%.

### Per-layer spread (min / median / max over 40 layers, exp bits/elem)

| Category | H(exp) | Huffman per-tensor | Huffman global | top-7/3b global | top-15/4b global | FOR-32 |
|---|---|---|---|---|---|---|
| hc_attn_down | 2.702 / 2.771 / 2.984 | 2.731 / 2.813 / 3.029 | 2.736 / 2.883 / 3.380 | 3.265 / 3.339 / 3.652 | 4.003 / 4.005 / 4.011 | 3.702 / 3.733 / 3.847 |
| hc_attn_up | 2.724 / 2.805 / 3.026 | 2.759 / 2.835 / 3.073 | 2.763 / 2.859 / 3.103 | 3.297 / 3.385 / 3.707 | 4.003 / 4.005 / 4.009 | 3.726 / 3.797 / 3.888 |
| hc_ffn_down | 2.662 / 2.770 / 3.008 | 2.698 / 2.810 / 3.042 | 2.716 / 2.920 / 3.161 | 3.244 / 3.341 / 3.588 | 4.003 / 4.005 / 4.009 | 3.700 / 3.738 / 3.860 |
| hc_ffn_up | 2.695 / 2.794 / 3.056 | 2.733 / 2.824 / 3.092 | 2.814 / 2.894 / 3.145 | 3.442 / 3.627 / 3.836 | 4.003 / 4.006 / 4.011 | 3.691 / 3.787 / 3.841 |
| indexer_k (10) | 2.769 / 2.840 / 3.047 | 2.793 / 2.870 / 3.084 | 3.117 / 3.643 / 4.450 | 3.437 / 3.804 / 4.629 | 4.006 / 4.012 / 4.027 | 3.744 / 3.805 / 4.026 |
| indexer_q (10) | 2.783 / 2.833 / 2.956 | 2.820 / 2.873 / 2.989 | 3.378 / 3.739 / 4.209 | 3.564 / 3.863 / 4.317 | 4.009 / 4.014 / 4.021 | 3.705 / 3.728 / 3.908 |
| eta_alpha (30) | 2.759 / 2.863 / 3.092 | 2.785 / 2.905 / 3.126 | 3.508 / 3.897 / 4.895 | 3.666 / 3.973 / 5.166 | 4.011 / 4.016 / 4.512 | 3.742 / 3.841 / 3.960 |

- **One global LUT is enough for `hc_*`.** On the `hc_*` aggregate, global
  Huffman costs 2.890 b against 2.832 b per tensor, a 0.058 b/elem gap (0.36%
  of BF16 size). The worst single `hc_*` tensor under the global table is
  3.380 b, which is still a 28.9% saving.
- **The indexer, eta_alpha, and output tensors need their own tables.** Under
  the global Huffman they lose 0.7–1.0 b/elem (`indexer_q` 3.778 vs 2.880).
  These tensors are host-owned (QSA indexer, GDN) and not part of the FPGA
  stream.
- FOR-32 needs no table and is the flattest across layers. Its worst `hc_*`
  layer is 3.888 b, which is still a **25.7%** saving.

### Round trip (real bit-packed encode → decode → rebuild BF16, byte compare)

Global tables, whole tensors. Every case matched the predicted bit count and
was **bit-exact**:

| Tensor (elements) | Huff L≤12 | Huff ∞ per-tensor | top-3/2b | top-7/3b | top-15/4b | top-31/5b | FOR-32 | FOR-64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `blk.0.hc_attn_down_inject` (2,129,920) | 6,944,089 b ✔ | 6,294,538 b ✔ | 12,343,392 b ✔ | 7,778,088 b ✔ | 8,543,144 b ✔ | 10,649,600 b ✔ | 8,194,656 b ✔ | 8,409,408 b ✔ |
| `blk.0.hc_ffn_up` (2,097,152) | 6,613,557 b ✔ | 6,484,292 b ✔ | 11,604,592 b ✔ | 7,807,632 b ✔ | 8,411,664 b ✔ | 10,485,760 b ✔ | 8,055,168 b ✔ | 8,285,696 b ✔ |

The plane split/join itself is also checked to be exactly invertible. win4+patch
and Huffman L≤8/L≤10 were not round-tripped; their sizes are computed from
the histograms.

## Conclusions

1. **Gate: ≥ 25% lossless saving on `hc_*` passes.** The entropy ceiling is
   32.2%. Global Huffman L≤12 reaches 31.8%, Huffman L≤8 30.9%, top-7/3b+esc
   28.6%, and FOR-32 26.5%. The 4-bit dictionary and window schemes land on
   the line (25.0% / 24.9%) and give no margin. Coding only the exponent is
   the right split; the sign+mantissa plane is incompressible (7.972 b/8).
2. **Recommended baseline for the 1768 DDR4 streamer: FOR-32 on the exponent
   plane, with sign+mantissa raw.**
   - It saves 26.5% on `hc_*` (676.3 → 497.3 MB per token, −179.0 MB). The
     worst layer still saves 25.7%.
   - Each 32-weight block is 32 B of sign+mantissa plus a 12-bit header plus
     32·k bits, with k ∈ {2,3,4,5} (k = 3/4 in 99.5% of blocks).
   - All 32 lanes share one width, so the unpacker is a single barrel shift
     plus 32 adds of a base, with no LUT and no cross-lane prefix sum. Only
     the block length varies, and it is known from the header. It is fully
     global with nothing to load per layer.
3. **Ratio upgrade, if decoder area and Fmax allow:** global canonical
   Huffman L≤8 (30.9%) or L≤12 (31.8%), +4.4 / +5.3 pp over FOR-32 (another
   −30 / −36 MB per token).
   - One shared 256-entry table (L≤8) or 4096-entry table (L≤12) covers all
     160 `hc_*` tensors.
   - It needs N independent interleaved substreams with per-lane bit buffers
     to sustain N exponents per cycle. That is materially more RTL than
     FOR-32 (estimate; not synthesized).
4. **Rejected:**
   - top-3/2b: 35% escapes, 19.9%.
   - top-31/5b: 18.7%.
   - top-15/4b+escape and win4+patch: ≤ 25.0%, so they fail the margin, and
     escapes still break fixed rate.
   - top-7/3b+escape: 28.6%, but 5.35% escapes mean about 83% of 32-lane
     beats contain an 11-bit code (1 − 0.9465³², estimate). It is variable
     length in practice, and Huffman L≤8 beats it at similar complexity.
   - Per-tensor tables for `hc_*`: they gain only 0.058 b/elem.

## Not measured here

- End-to-end tok/s, DDR utilization, and Fmax/area of either decoder. These
  belong to M5 RTL.
- Whether `hc_*` is FPGA-resident. This report sizes the stream only.
