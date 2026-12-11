// TritFabric — WP-1.2 reference kernels (AVX2/FMA/F16C), bit-faithful to the
// llama.cpp oracle (flufy3d/llama.cpp @ 104431274, MSVC /O2 /arch:AVX2 build).
//
// Numerical contract (bit-exact vs. the oracle)
// ---------------------------------------------
// Every routine mirrors the exact arithmetic of the ggml-cpu op it replaces:
//   * activations are quantized to the weight's vec_dot type exactly as ggml
//     does (Q8_K for Q4_K/Q6_K, Q8_0 for PTQ1_0/Q8_0, BF16 for BF16 weights);
//   * integer dot products are exact; float accumulation follows the ggml
//     AVX2 lane/order pattern of the kernel the oracle actually dispatches,
//     which depends on the matmul's row count n (the ubatch size):
//       Q4_K  CPU_REPACK q4_K_8x8: gemm (per-64 FMA) for the first n - n%4
//             rows when n > 3, gemv (per-256 FMA) for the rest
//       Q6_K  "tiled" K-quant GEMM when n >= 8 (non-FMA epilogue: MSVC never
//             defines __FMA__ in tiled-kernel.cpp), ggml_vec_dot_q6_K_q8_K else
//       BF16  llamafile tinyBLAS when n >= 2 and rows % 4 == 0, else
//       F32   ggml_vec_dot_bf16 / ggml_vec_dot_f32 (sgemm skips n < 2)
//       PTQ1_0 mul_mat_id: ggml_vec_dot_ptq1_0_q8_0 per (row, token)
//   * scalar code is compiled with FP contraction OFF, matching MSVC
//     /fp:precise (explicit FMA intrinsics only where ggml uses them).
// Each matmul flavour is verified bit-exact against the oracle's ggml CPU
// backend for n = 1..64 (scratch op-parity harness, see the WP-1.2 report).
//
// API shape: every matmul takes a WeightRef + row-major activations
// [n_tok][ld] and writes y[n_tok][ldy]. WP-1.3 Xbyak kernels plug in behind
// the same signatures (see matmul()).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "tritfabric/gguf_loader.hpp"
#include "tritfabric/tensor_types.hpp"

namespace tritfabric {
class ThreadPool;
}

namespace tritfabric::kern {

// ---- Activation block types -------------------------------------------------
struct BlockQ8_K {
    float   d;
    int8_t  qs[QK_K];
    int16_t bsums[QK_K / 16];
};
static_assert(sizeof(BlockQ8_K) == 292);

// ---- Scalar conversions (ggml semantics) -------------------------------------
float    fp16_to_fp32(uint16_t h);          // F16C
uint16_t fp32_to_fp16(float f);             // F16C, round-to-nearest-even
uint16_t fp32_to_bf16(float f);             // ggml_compute_fp32_to_bf16 (RNE, quiet NaN)
inline float bf16_to_fp32(uint16_t b) { return tritfabric::bf16_to_f32(b); }

// ---- Activation quantizers ----------------------------------------------------
void quantize_row_q8_0(const float* x, BlockQ8_0* y, int64_t k);   // x86 AVX2 path of ggml-cpu
void quantize_row_q8_K(const float* x, BlockQ8_K* y, int64_t k);   // quantize_row_q8_K_ref
void convert_row_bf16(const float* x, uint16_t* y, int64_t k);     // ggml_cpu_fp32_to_bf16

// ---- Row dequantizers (ggml reference to_float) ---------------------------------
void dequant_row_q4_K(const BlockQ4_K* x, float* y, int64_t k);
void dequant_row_q6_K(const BlockQ6_K* x, float* y, int64_t k);
void dequant_row_q5_0(const BlockQ5_0* x, float* y, int64_t k);
void dequant_row_q8_0(const BlockQ8_0* x, float* y, int64_t k);
void dequant_row_ptq1_0(const BlockPTQ1_0* x, float* y, int64_t k);

// ---- Dot products (single row x single activation, ggml AVX2 order) -------------
float dot_q4_K_q8_K(int n, const BlockQ4_K* x, const BlockQ8_K* y);
float dot_q6_K_q8_K(int n, const BlockQ6_K* x, const BlockQ8_K* y);
float dot_q8_0_q8_0(int n, const BlockQ8_0* x, const BlockQ8_0* y);
float dot_ptq1_0_q8_0(int n, const BlockPTQ1_0* x, const BlockQ8_0* y);
float dot_bf16_tinyblas(int n, const uint16_t* w, const uint16_t* a);   // llamafile tinyBLAS AVX2 order
float dot_f32_tinyblas(int n, const float* w, const float* a);
float dot_f32_ggml(int n, const float* x, const float* y);              // ggml_vec_dot_f32 (AVX2)

// ---- Matmul driver ------------------------------------------------------------
// A (sub-)matrix with n_out rows of n_in elements, row r at data + r*row_bytes.
struct WeightRef {
    GgmlType    type = GgmlType::F32;
    const void* data = nullptr;
    int64_t     n_in = 0;
    int64_t     n_out = 0;
    size_t      row_bytes = 0;
};
WeightRef weight_ref(const TensorView& t);                       // 2-D (or 1-D -> one row)
WeightRef expert_ref(const TensorView& t, int expert);           // slice e of a 3-D expert tensor

// Scratch for activation quantization. Must hold act_scratch_bytes(type, n_in, n_tok).
struct KernelCtx {
    ThreadPool* pool = nullptr;
    uint8_t*    scratch = nullptr;
    size_t      scratch_bytes = 0;
};
size_t act_row_bytes(GgmlType weight_type, int64_t n_in);
inline size_t act_scratch_bytes(GgmlType weight_type, int64_t n_in, int64_t n_tok) {
    return act_row_bytes(weight_type, n_in) * static_cast<size_t>(n_tok) + 64;
}

// Quantize n_tok activation rows into the vec_dot type of `weight_type`
// (returns a pointer into dst; F32 is passed through without copying).
const void* quantize_acts(GgmlType weight_type, const float* x, int64_t ldx, int64_t n_in, int n_tok,
                          uint8_t* dst, ThreadPool* pool);

// y[t*ldy + r] = W[r,:] . x[t,:]  for r in [0, n_out), t in [0, n_tok).
void matmul(const WeightRef& w, const float* x, int64_t ldx, int n_tok, float* y, int64_t ldy, KernelCtx& ctx);
// Same with pre-quantized activations (act_row_bytes(w.type, w.n_in) apart).
void matmul_preq(const WeightRef& w, const void* xq, int n_tok, float* y, int64_t ldy, ThreadPool* pool);
// Row-range worker (single thread): rows [r0, r1) for all n_tok activations.
// The oracle's arithmetic depends on the ubatch it ran in: n_total is the token count of
// the whole matmul and t_off the global index of local row 0 (Q4_K repack: gemm for the
// first n - n%4 rows when n > 3, gemv otherwise; BF16/F32: tinyBLAS only when n >= 2).
void matmul_rows(const WeightRef& w, const void* xq, int n_tok, int64_t r0, int64_t r1, float* y, int64_t ldy,
                 int n_total = 0, int t_off = 0);
// Gathered row-range worker: activation t at xq[t], output t at y[t][r] (MoE token lists).
void matmul_rows_gather(const WeightRef& w, const void* const* xq, float* const* y, int n_tok, int64_t r0, int64_t r1);

// ---- Fast Walsh-Hadamard (normalized Sylvester, ggml_compute_forward_fwht order) --
void fwht_inplace(float* x, int n);                        // in-register fast path for n in {64..512}
void fwht_inplace_ref(float* x, int n);                    // pass-by-pass reference (any power of 2 >= 8)
void fwht_rows(float* x, int64_t n_elems, int block);      // FWHT every `block` elements

// ---- Norms / activations ---------------------------------------------------------
float rms_scale(const float* x, int n, float eps);                         // 1/sqrt(mean(x^2)+eps), double sum
void  rms_norm(const float* x, float* y, int n, float eps);                // y = x*scale
void  rms_norm_mul(const float* x, const float* w, float* y, int n, float eps);  // y = (x*scale)*w
float silu_scalar(float x);                                                // x/(1+expf(-x))
void  silu_vec(const float* x, float* y, int n);                           // ggml_vec_silu_f32
void  swiglu_vec(const float* g, const float* u, float* y, int n);         // ggml_vec_swiglu_f32
inline float sigmoid_scalar(float x) { return 1.0f / (1.0f + std::exp(-x)); }  // op_sigmoid
void  mul_sigmoid_vec(float* x, const float* gate, int n, bool fast_math = false);  // x[i] *= sigmoid(gate[i])
float softplus_scalar(float x);                                            // op_softplus
void  softmax_vec(const float* x, float* y, int n);                        // ggml soft_max (scale 1, no mask)
// The first k (<= 15) indices of std::sort(idx, idx + n, pr[a] > pr[b]) — the oracle's
// ggml_argsort(DESC) + top-k view (MoE router). A top-(k+1) insertion scan answers whenever the
// k + 1 largest values are strictly decreasing (then any sort orders them identically); ties among
// them or a NaN fall back to the full std::sort.
void  topk_desc(const float* pr, int n, int k, int32_t* sel);

// ---- IMRoPE (text positions: t = h = w = pos), NEOX pair layout -----------------
struct RopeCache {
    float cs[2 * 64];  // [cos, sin] for each rotated pair (n_rot/2 <= 64)
};
void rope_cache_init(RopeCache& c, int32_t pos, int n_rot, float freq_base);
// The general form (an image cell): rotated pair p turns by the temporal position for p % 3 == 0, the
// height for p % 3 == 1, the width for p % 3 == 2 (ggml_mrope_cache_init, interleaved sections
// 11 / 11 / 10 over 32 pairs). With t == h == w it equals rope_cache_init bit for bit.
void rope_cache_init3(RopeCache& c, int32_t pos_t, int32_t pos_h, int32_t pos_w, int n_rot, float freq_base);
// Rotates the first n_rot dims of each of n_heads rows (head_dim apart).
void rope_apply(float* x, int n_heads, int head_dim, int n_rot, const RopeCache& c);

// ---- Hyper-Connections -------------------------------------------------------------
// mixed[i] = scale * sum_s xn[s][i] * sigmoid(gate[s][i])   (ggml_dsv4_hc_pre_gated)
void hc_pre_gated(const float* xn, const float* gate, float* mixed, int n_embd, int hc, float scale);
// out[s][i] = x[i] * post[s] + res[s][i]                  (ggml_dsv4_hc_post, comb = NULL)
void hc_post(const float* x, const float* res, const float* post, float* out, int n_embd, int hc);

// ---- WP-1.3c vectorized / range-restricted forms (bit-identical to the ops above) -----------
// rms_scale() of n_rows <= 4 rows of n floats (`ld` apart): each row keeps the reference's
// sequential double sum of float squares, the rows run as the lanes of one vector chain.
void rms_scale_rows(const float* x, int64_t ld, int n_rows, int n, float eps, float* scale);
// y[s*n + i] = (x[s*n + i] * scale[s]) * w[s*n + i] for the hc streams (rms_norm_mul per stream)
void hc_norm_apply(const float* x, const float* scale, const float* w, float* y, int n_embd, int hc);
// hc_pre_gated for outputs [i0, i1) only (scalar UCRT expf by default; simd::v_expf when fast_math = true)
void hc_pre_gated_range(const float* xn, const float* gate, float* mixed, int n_embd, int hc, float scale, int i0,
                        int i1, bool fast_math = false);
// WP-3.3 tile form of hc_pre_gated_range: mixed[i] for i in [0, n) from xn[s * xn_ld + i] and gate[s * gate_ld + i]
// (the GEMM's per-thread output tile), element for element the same arithmetic
void hc_pre_gated_strided(const float* xn, int64_t xn_ld, const float* gate, int64_t gate_ld, float* mixed, int n, int hc,
                          float scale, bool fast_math = false);
// hc_post for elements [i0, i1) of every stream (out may alias res)
void hc_post_range(const float* x, const float* res, const float* post, float* out, int n_embd, int hc, int i0, int i1);


// ---- Gated DeltaNet (gdn_f32.cpp) ----------------------------------------------------
// Causal depthwise conv (kernel 4) + SiLU over T tokens. state: [3][C] time-major history
// (updated in place), x: [T][ldx] (first C channels), w: [C][4] (GGUF ssm_conv1d), y: [T][C].
void gdn_conv4_silu(const float* x, int64_t ldx, int T, float* state, const float* w, float* y, int C, ThreadPool* pool);
// WP-1.2 scalar form (channel-major, separate SiLU pass); the reference of the vectorized one above.
void gdn_conv4_silu_ref(const float* x, int64_t ldx, int T, float* state, const float* w, float* y, int C,
                        ThreadPool* pool);
void gdn_l2norm(float* x, int n, float eps);  // build_gdn_l2_norm, in place
// One value head over T tokens; s is the transposed 128x128 state (s[j*128+i] = S[i][j]).
void gdn_recurrence_head(float* s, const float* q, const float* k, int64_t qk_ld, const float* v, int64_t v_ld,
                         const float* g, const float* beta, int64_t gb_ld, float* out, int64_t out_ld, int T);
// y = (rms_norm(x) * w) * sigmoid(z), per head of head_dim.
void gdn_gated_norm(const float* x, const float* z, const float* w, float* y, int n_heads, int head_dim, float eps,
                    bool fast_math = false);
// WP-1.3c batched (T > 1) form of gdn_recurrence_head restricted to state rows [j0, j1): row-major
// over tiles of 32 tokens, so each 512-byte state row is loaded once per tile and runs the oracle's
// exact per-token sequence (scale by eg, k-dot, delta, rank-1 update, q-dot) for every token of the
// tile (rows never interact, so the result is bit-identical). eg = exp(g) per token (gb_ld apart).
void gdn_recurrence_rows(float* s, const float* q, const float* k, int64_t qk_ld, const float* v, int64_t v_ld,
                         const float* eg, const float* beta, int64_t gb_ld, float* out, int64_t out_ld, int T, int j0,
                         int j1);

// WP-1.3c decode (T == 1) GDN token mixer of one layer in ONE pool dispatch, bit-identical to
// gates + gdn_conv4_silu + gdn_l2norm + gdn_recurrence_head + gdn_gated_norm:
//   16 items  q/k head h: conv4 + SiLU (+ conv-state update) + L2 norm of q_h and k_h, and the
//             gates beta = sigmoid, g = softplus(alpha + dt) * A, exp(g) of v-heads h and h + 16;
//             published through a per-head ready flag;
//   64 items  half a v-head (64 state rows): conv4 + SiLU of its 64 v channels, then the fused
//             single pass over its rows j (s_j *= exp(g); sk = s_j . k; delta = (v_j - sk) * beta;
//             s_j += k * delta; o_j = (s_j . q) / sqrt(d)) — the 64 KiB head is read and written
//             once instead of four times; the thread finishing a head's second half runs the gated
//             RMSNorm of the head, and the one finishing a 256-wide block of gnorm quantizes it to
//             Q8_K (the ssm_out activation) when gnorm_q8 != nullptr.
struct GdnDecode {
    const float* qkvz = nullptr;     // [12288] q | k | v | z (z = gate of the gated norm)
    const float* ba = nullptr;       // [64]    beta logits | alpha
    const float* dt_bias = nullptr;  // [32]
    const float* a = nullptr;        // [32]    ssm_a
    const float* conv_w = nullptr;   // [8192][4]
    float* conv_state = nullptr;     // [3][8192] time-major history (updated)
    const float* norm_w = nullptr;   // [128]   ssm_norm
    float* state = nullptr;          // [32][128 x 128] transposed f32 state (updated)
    float* conv_out = nullptr;       // [8192]  scratch: conv + SiLU (+ L2) outputs
    float* core = nullptr;           // [4096]  recurrence output
    float* gnorm = nullptr;          // [4096]  gated-norm output
    BlockQ8_K* gnorm_q8 = nullptr;   // [16]    optional Q8_K of gnorm
    float eps = 0.0f;
    int pf_rows = 4;                 // software prefetch distance in state rows (0 = off)
    bool fast_math = false;          // opt-in vectorized simd::v_expf in gated norm
};
void gdn_decode(ThreadPool& pool, const GdnDecode& a);

// ---- PLE n-gram embedding (ple_lookup.cpp) ---------------------------------------------
// 16 table rows for a token and its two predecessors (prev < 0 = missing -> EOS).
void ple_hash_rows(int32_t tok, int32_t prev1, int32_t prev2, int32_t* rows16);
// Gathers + dequantizes the 16 Q5_0 rows into emb[16*128] (head-major).
void ple_gather_rows(const TensorView& table, const int32_t* rows16, float* emb);
// Dilated (3) causal depthwise conv (kernel 4) with BF16 weights + SiLU.
// x: [T][C] f32, hist: [9][C] oldest-first (updated), w: [C][4] bf16, y: [T][C].
void ple_dilated_conv_silu(const float* x, int T, float* hist, const uint16_t* w, float* y, int C, ThreadPool* pool);

// ---- QSA sparse attention (qsa_sparse_fa.cpp) -----------------------------------------
//
// Reference (oracle-literal) kernels. They stay the definition of correctness: the unit test
// compares every optimized path against them bit for bit, and qsa_select_rows is the exact
// fallback whenever a tie straddles the Top-K boundary.
//
// score[p] = sum_h max(q_h . k_p, 0) * w for p < nv (lightning indexer, ggml_vec_dot_f32 order).
void qsa_score_pools(const float* q, int n_heads, int head_dim, const float* pooled, int nv, float w, float* score);
// Top-n_top pools by score (std::partial_sort, oracle tie order) among n_pool_pad scores
// (entries >= nv must be -inf), plus the incomplete tail ending at `pos`. Writes the kept
// KV cells sorted ascending; returns their count (<= 4*n_top + 3).
int qsa_select_rows(const float* score, int n_pool_pad, int n_top, int pos, int kpool, int32_t* idx_scratch,
                    int32_t* rows_out);
// Q8_0 flash attention for one query head over a compact row list (ggml one_chunk order).
// k_head/v_head: block pointers of cell 0 for this KV head, cell stride in blocks.
void fa_q8_sparse_head(const float* q, const BlockQ8_0* k_head, const BlockQ8_0* v_head, size_t cell_stride_blocks,
                       const int32_t* rows, int n_rows, float scale, float* out, int head_dim);

// ---- WP-1.3a optimized QSA indexer (bit-identical to the reference) ----------------------
// Fixed Qwen4 indexer geometry: 4 heads x 128, pooled keys Q8_0 (4 blocks = 136 B per pool).
inline constexpr int kQsaIdxHeads = 4;
inline constexpr int kQsaIdxDim = 128;
inline constexpr int kQsaIdxBlocks = kQsaIdxDim / QK8_0;  // 4
inline constexpr int kQsaScoreTile = 32;                  // pools dequantized per tile (batched path)
inline constexpr int kQsaHistBins = 2048;                 // radix-select histogram (uint32 counters)

// Zero-copy scoring of pools [p0, p1): reads the Q8_0 pooled keys in place (pool p at
// pooled + 4p) and writes score[p]; identical to qsa_score_pools on the dequantized keys.
void qsa_score_pools_q8(const float* q, const BlockQ8_0* pooled, int p0, int p1, float w, float* score);
// Batched variant for n_tok queries (q + t*ldq): token t scores pools [0, nv[t]) into
// score + t*ld_score. Each 32-pool tile is dequantized once into `tile` (kQsaScoreTile*128
// floats) and reused by every token.
void qsa_score_pools_q8_batch(const float* q, int64_t ldq, int n_tok, const int* nv, const BlockQ8_0* pooled, float w,
                              float* score, int64_t ld_score, float* tile);

// Exact parallel Top-K over valid pools [0, nv) (nv > k), in two steps:
//   1. per slice [p0, p1) of the pool range: every pool whose score is >= the slice's k-th
//      largest score becomes a candidate (all ties at that threshold included), written in
//      ascending pool order to cand_key/cand_pool (capacity p1 - p0); returns the count.
//      *bad is set if a score is not a non-negative number (NaN / negative): the caller
//      must then use the reference path.
//   2. merge the slices (in ascending slice order): the global k-th largest score v and the
//      exact counts of scores > v and == v are recovered from the candidates alone. If
//      exactly k pools score >= v, the selection is unique — any tie-breaking rule, the
//      oracle's std::partial_sort included, picks the same set — and the kept rows (4 per
//      pool, ascending, then the incomplete tail ending at pos) are written to rows_out.
//      Otherwise a tie straddles the boundary and -1 is returned: the caller replays the
//      oracle's partial_sort (qsa_select_rows) to reproduce its tie order exactly.
// hist: kQsaHistBins uint32; scratch: >= total candidate count uint32.
int qsa_topk_slice(const float* score, int p0, int p1, int k, uint32_t* hist, uint32_t* cand_key, int32_t* cand_pool,
                   bool* bad);
int qsa_topk_merge(const uint32_t* const* cand_key, const int32_t* const* cand_pool, const int* cand_cnt, int n_slices,
                   int k, int pos, int kpool, uint32_t* hist, uint32_t* scratch, int32_t* rows_out);
// All nv pools kept (nv <= k), ascending, plus the tail; returns the row count.
int qsa_rows_all(int nv, int pos, int kpool, int32_t* rows_out);
// nv <= k with invalid scores: the pools whose score is > -inf (top_k_mask), plus the tail.
int qsa_rows_valid(const float* score, int nv, int pos, int kpool, int32_t* rows_out);
// Exact replay of the oracle's std::partial_sort selection for nv > k (any scores, ties and
// NaN included): MSVC make_heap + the partial_sort replace-top step via std::pop_heap, with a
// vectorized skip test (scalar_scan = true when any score is NaN), no sort_heap, bitmap emission.
// heap: k + 1 int32; bits: (nv + 63) / 64 uint64. Returns the row count.
int qsa_topk_replay(const float* score, int nv, int k, int pos, int kpool, bool scalar_scan, int32_t* heap,
                    uint64_t* bits, int32_t* rows_out);

// ---- WP-1.3a GQA-8 compact-row Q8_0 sparse flash attention (bit-identical) ----------------
// One KV head serves 8 query heads: every selected K row (272 B) and V row (272 B) is
// loaded once and used by all 8 heads. Each head still executes exactly the oracle's
// one_chunk sequence (Q8_0 dot, scale, online softmax in ascending row order with scalar
// expf, vec_scale / vec_mad FMA on the dequantized V), so the result is bit-identical to
// fa_q8_sparse_head. The decode path splits that sequence along exact boundaries:
//   K pass   rows split across threads (independent dot products);
//   softmax  rows split across threads, each chunk seeded with the exact running max of
//            the preceding chunks (the max fold is associative, unlike a log-sum-exp merge);
//   V pass   output blocks split across threads (each output element keeps its own
//            sequential FMA chain), the S recurrence replayed sequentially by each thread.
inline constexpr int kFaGqa = 8;          // query heads per KV head
inline constexpr int kFaHeadDim = 256;
inline constexpr int kFaBlocks = kFaHeadDim / QK8_0;  // 8
inline constexpr int kFaTileRows = 16;    // V rows dequantized per tile
// per-thread scratch floats: acc [8][256] + V tile [16][256] + s/ms/vs [16][8] + mask
inline constexpr size_t kFaThreadFloats =
    static_cast<size_t>(kFaGqa) * kFaHeadDim + static_cast<size_t>(kFaTileRows) * kFaHeadDim + 3 * kFaTileRows * kFaGqa + 32;

struct alignas(64) FaQGroup {
    BlockQ8_0 qq[kFaGqa][kFaBlocks];          // the 8 query heads quantized to Q8_0 (vec_dot_type of K)
    alignas(32) float dq[kFaBlocks][kFaGqa];  // their block scales as f32, [block][head]
};
void fa_prepare_q(const float* q, FaQGroup& g);  // q: 8 heads x 256 contiguous
// s[i*8 + h] = (K[rows[i]] . Q_h) * scale + 0   for i < n   (ggml_vec_dot_q8_0_q8_0 order).
// v_prefetch (optional): the matching V head, whose selected rows are prefetched into L2.
void fa_kdots_gqa8(const BlockQ8_0* k_head, size_t cell_stride_blocks, const int32_t* rows, int n, const FaQGroup& g,
                   float scale, float* s, const BlockQ8_0* v_prefetch = nullptr);
// m8 = fold of the oracle's max update (s > M ? s : M) over rows [0, n) of s (8 heads per row)
void fa_rowmax_gqa8(const float* s, int n, float* m8);
// Online-softmax factors for rows [0, n), continuing from the running max m8 (updated):
//   new max: ms = expf(Mold - s), vs = 1 ; else ms = 1, vs = expf(s - M) ; nm bit h = new max
void fa_softmax_gqa8(const float* s, int n, float* m8, float* ms, float* vs, uint8_t* nm, bool fast_math = false);
// acc[h][32b..32b+32) for blocks b in [b0, b1): replay rows [0, n) (scale on new max, FMA
// with vs on the dequantized V row); s8 (8 heads, may be nullptr) replays S = S*ms + vs.
// tile: kFaTileRows*256 floats.
void fa_vaccum_gqa8(const BlockQ8_0* v_head, size_t cell_stride_blocks, const int32_t* rows, int n, const float* ms,
                    const float* vs, const uint8_t* nm, int b0, int b1, float* acc, float* s8, float* tile);
// s8 (in/out, 8 heads): S = S*ms + vs over rows [0, n) (the oracle's softmax denominator)
void fa_ssum_gqa8(const float* ms, const float* vs, int n, float* s8);
// out[h*ld + j] = acc[h][j] * (S_h == 0 ? 0 : 1/S_h) for j in blocks [b0, b1)
void fa_finish_gqa8(const float* acc, const float* s8, int b0, int b1, float* out, int64_t ld);
// Complete single-thread attention of one token for one KV group (8 heads), row-tiled.
// scratch: kFaThreadFloats floats (64-byte aligned).
void fa_q8_sparse_gqa8(const float* q, const BlockQ8_0* k_head, const BlockQ8_0* v_head, size_t cell_stride_blocks,
                       const int32_t* rows, int n_rows, float scale, float* out, float* scratch, bool fast_math = false);

}  // namespace tritfabric::kern
