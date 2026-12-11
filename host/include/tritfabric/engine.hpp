// TritFabric — WP-1.2 reference forward pass for AitherZeal-35B-v2-PTQ1_0-MoTE
// (Qwen4-35B-A3B, GGUF arch qwen4exp), host-only, zero allocation per token.
//
// Graph (mirrors src/models/qwen4exp.cpp @ 104431274):
//   embd -> hc_init (4 identical streams) -> 40 x {
//       [layer 1: PLE n-gram injection]
//       hc_mix(attn) -> GDN (30 layers) | QSA sparse attention (10 layers) -> hc_combine
//       hc_mix(ffn)  -> MoE (256 PTQ1_0 experts, top-8, FWHT-512 inputs) + shared expert -> hc_combine
//   } -> head hc mixer (= output norm) -> lm_head (Q6_K)
//
// Seams for later work packages:
//   * every trunk / lm_head weight GEMV/GEMM goes through a projection group (Group, run_group):
//     WP-1.3c Xbyak kernels in one fused dispatch per group of projections sharing an input,
//     and the M5 50/50 host/FPGA row split (EngineOptions::accel, fpga_device_iface.hpp) — each
//     matrix's host rows are [host_begin, host_end), the device slice goes out as a descriptor;
//   * OracleHook exposes every intermediate tensor (zero cost when nullptr);
//   * ProfileStats (profiler.hpp) times every op bucket with QPC (zero cost when nullptr);
//   * WP-1.5 speculative verification (verify / accept): B tokens with B = 1 numerics per row and
//     an exact rollback of the recurrent state (shadow GDN bank + conv / PLE replay).
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

#include "tritfabric/bf16_for32.hpp"
#include "tritfabric/config.hpp"
#include "tritfabric/fpga_device_iface.hpp"
#include "tritfabric/gguf_loader.hpp"
#include "tritfabric/kernels.hpp"
#include "tritfabric/moe_ptq1.hpp"
#include "tritfabric/profiler.hpp"
#include "tritfabric/state_cache.hpp"
#include "tritfabric/thread_pool.hpp"
#include "tritfabric/trunk_gemm.hpp"
#include "tritfabric/workspace.hpp"

namespace tritfabric {

// ---- Oracle hook ----------------------------------------------------------------
enum class HookDType : uint8_t { F32, I32 };

struct HookTensor {
    const char* name = nullptr;  // llama.cpp cb() name, e.g. "hc_mixed-3_0", "l_last-39", "result_output"
    const void* data = nullptr;  // n_rows rows of row_elems elements, row_stride elements apart
    int64_t     row_elems = 0;
    int64_t     row_stride = 0;
    int32_t     n_rows = 0;
    int32_t     pos0 = 0;        // sequence position of row 0
    HookDType   dtype = HookDType::F32;
};

struct OracleHook {
    void (*fn)(void* user, const HookTensor& t) = nullptr;
    void* user = nullptr;
};

// ---- Model -------------------------------------------------------------------------
struct Qwen4Model {
    explicit Qwen4Model(const std::filesystem::path& gguf_path);
    Qwen4Model(const Qwen4Model&) = delete;
    Qwen4Model& operator=(const Qwen4Model&) = delete;

    std::unique_ptr<GgufFile> gguf;  // owns the read-only mapping
    ModelHParams hp;
    Qwen4Weights w;                  // views into *gguf
};

// ---- Engine --------------------------------------------------------------------------
struct EngineOptions {
    int  max_ctx = 4096;       // KV / indexer capacity in tokens (multiple of 4)
    int  max_chunk = 512;      // tokens per internal ubatch (llama.cpp n_ubatch)
    int  max_logit_rows = 1;   // logits rows forward() can return at once
    // WP-1.5 speculative verification: largest verify batch B = K + 1 (0 = verify() disabled).
    // Enables the 60 MiB shadow GDN bank and ~8 MiB of rollback scratch; max_logit_rows is
    // raised to at least max_verify.
    int  max_verify = 0;
    int  n_threads = 6;
    bool pin_threads = true;
    // Host-side lossless FOR-32 BF16 decode packing (~73.5% of raw BF16 bytes, 100% bit-exact).
    // Packs only host-owned BF16 rows [host_begin, host_end) once at engine construction.
    bool host_for32 = true;
    // Opt-in vectorized AVX2 expf (simd::v_expf, ~1.5 ULP max error, same polynomial as llama.cpp
    // SiLU/Softmax) in HC pre-gate, QSA FA softmax, QSA output gate, and GDN gated norm.
    // Default false preserves 100% bit-exact oracle parity (rel L2 == 0.0).
    bool fast_math = false;
    // M5 tensor-parallel seam: nullptr (or a NullCpuBackend) = the host computes every row with
    // fused projection groups. A device backend gets the device slices of each group as
    // descriptors (submit/wait around the host dispatch); epilogues then run after wait().
    accel::AcceleratorBackend* accel = nullptr;
    // WP-3.3 interleaved micro-batch prefill (Host || FPGA): a chunk of >= prefill_mb_min tokens runs its layers as
    // two interleaved micro-batches u0 = [0, T0), u1 = [T0, T) (T0 = T / 2 rounded down to a multiple of 4; with
    // crop_before_nextn the last layer up to its token mixer). Device groups are split into begin (device half in
    // flight as a backend ticket, host rows computed) and end (join + epilogues needing every row), scheduled so the
    // device always has the next group queued while the host runs CPU-only stages (HC mixers, GDN recurrence,
    // indexer / Top-K / FA, router, MoE host slots). Causal stages keep u0 -> u1 order, and every matmul keeps the
    // whole chunk's ubatch semantics (n_total = T, t_off), so the result is bit-identical to the serial order.
    // 0 = auto (on while the backend's map keeps those host-only stages free of device rows, i.e. the ADR 0007
    // prefill map), 1 = off, 2 = on whenever a device backend owns rows.
    int prefill_mb = 0;
    int prefill_mb_min = 128;
};

struct ForwardTimings {
    double total_ms = 0;
    int32_t n_tokens = 0;
};

class Qwen4Engine {
public:
    Qwen4Engine(const Qwen4Model& model, const EngineOptions& opt);
    ~Qwen4Engine();
    Qwen4Engine(const Qwen4Engine&) = delete;
    Qwen4Engine& operator=(const Qwen4Engine&) = delete;

    // Appends tokens at positions pos0, pos0+1, ... (pos0 must equal n_past()).
    // Returns the logits of the last token (N_VOCAB floats), or of every token
    // (tokens.size() * N_VOCAB) when compute_all_logits and tokens.size() <= max_logit_rows.
    // The hook (if any) sees every intermediate of every internal chunk.
    // prof (if any) accumulates per-op QPC ticks and bytes over this call (see profiler.hpp).
    std::span<const float> forward(std::span<const int32_t> tokens, int32_t pos0, bool compute_all_logits = false,
                                   const OracleHook* hook = nullptr, ProfileStats* prof = nullptr);

    // Appends the nx * ny cells of one image at n_past(): cell i reads row i of embd (N_EMBD floats,
    // raster order: a vision tower's output, vision.hpp) in place of a token embedding. Everything
    // else follows llama.cpp's embd batch of an M-RoPE image (StateCache::ImageSpan): the cells are
    // the PLE image token to the n-gram lookup, they share one sequence position with their row /
    // column on the spatial RoPE sections, and the image takes max(nx, ny) positions. id names the
    // embeddings in the state (StateCache::sequence_keys). The cells run in chunks of max_chunk like
    // forward()'s tokens; returns the logits after the last cell. Text-only runs never get here.
    std::span<const float> forward_image(std::span<const float> embd, int32_t nx, int32_t ny, uint64_t id,
                                         const OracleHook* hook = nullptr, ProfileStats* prof = nullptr);

    // ---- WP-1.5 speculative decoding ------------------------------------------------------
    // Runs B = tokens.size() (1 <= B <= max_verify) tokens at pos0 = n_past() and returns the
    // logits of every row (B * N_VOCAB). Unlike forward(), every kernel runs the B = 1 decode
    // numerics per token (trunk / lm_head weights are still streamed once per batch), so row i is
    // bit-identical to the logits a B = 1 forward() of tokens[0..i] would return, and the state
    // after the batch is bit-identical to B sequential B = 1 steps. The batch stays pending until
    // accept().
    std::span<const float> verify(std::span<const int32_t> tokens, ProfileStats* prof = nullptr);
    // Keeps the first n_keep (1 <= n_keep <= B) tokens of the pending verify batch. n_keep == B
    // costs nothing; otherwise the pre-batch GDN states (shadow bank), conv4 and PLE histories
    // are restored and only the kept tokens' recurrences are replayed from inputs saved during
    // the batch (no weight GEMV runs again). Afterwards n_past() == pos0 + n_keep and the state is
    // bit-identical to n_keep B = 1 steps.
    void accept(int n_keep, ProfileStats* prof = nullptr);
    bool verify_pending() const;
    double last_rollback_ms() const { return rollback_ms_; }

    void reset();
    int32_t n_past() const { return state_.n_past(); }
    const EngineOptions& options() const { return opt_; }
    const ForwardTimings& last_timings() const { return timings_; }
    size_t workspace_bytes() const { return ws_.capacity(); }
    size_t state_bytes() const { return state_.bytes(); }
    size_t for32_bytes() const { return for32_bytes_; }
    // WP-3.3: chunks that ran as interleaved micro-batches (EngineOptions::prefill_mb) since construction
    uint64_t mb_chunks() const { return mb_chunks_; }
    ThreadPool& pool() { return pool_; }
    // Direct state access for benchmarks and snapshot tooling (synthetic long-context fills).
    StateCache& state() { return state_; }
    const StateCache& state() const { return state_; }

    // Fraction of trunk / lm_head rows the host computes (1.0 without a device backend).
    const accel::RowSplit& split_of(const TensorView& w) const;

    // WP-3.2 (ADR 0007): re-reads every matrix's row split from the backend after it switched its DDR4
    // map (decode <-> long-prefill residency). Call between forward() calls only (no verify batch
    // pending). Host FOR-32 tables stay as packed at construction; a host slice they do not cover runs
    // the raw BF16 kernels (bit-identical by the FOR-32 contract).
    void replan_accel();

private:
    struct Buffers;
    struct Group;
    struct Stage;  // WP-3.3: a device stage between begin (ticket) and end
    struct Verify;  // WP-1.5 rollback inputs of the pending verify batch  // one fused projection group (jobs + device descriptors + epilogue ranges)

    void forward_chunk(const int32_t* tokens, int T, int32_t pos0, int n_out, float* logits_out, const OracleHook* hook);

    // ---- projection groups (the single GEMV/GEMM seam, see header comment) ----
    // input x (T rows, ldx floats apart) in every activation format `need` asks for
    trunk::Acts prepare(const float* x, int64_t ldx, int64_t n_in, int T, unsigned need);
    // y[t * ldy + r] = W[r] . x_t over the matrix's host rows (+ device descriptor for the rest)
    void add_matrix(Group& g, const TensorView& w, const trunk::Acts& a, float* y, int64_t ldy, int epi_tag = -1);
    // n_streams row groups of one matrix (rows s * rows_per + [0, rows_per)) sharing a partition so
    // the epilogue sees all streams of an output index (HC up + pre-gating)
    void add_streams(Group& g, const TensorView& w, const trunk::Acts& a, float* y, int64_t ldy, int n_streams,
                     int epi_tag);
    // two matrices of one shape computed with one partition (shared-expert gate + up -> SwiGLU)
    void add_pair(Group& g, const TensorView& w0, float* y0, const TensorView& w1, float* y1, const trunk::Acts& a,
                  int64_t ldy, int epi_tag);
    // epilogue tag's full logical row range (used when the epilogue cannot run per chunk)
    void set_epi_rows(Group& g, int epi_tag, int64_t rows);
    // WP-3.3: fuse the epilogue per 6-token tile (trunk::Job::tile_epi) when the group is host-only
    void set_tile_epi(Group& g, trunk::Job::TileEpiFn fn, void* ctx);
    template <class Epi>
    void run_group(Group& g, Epi&& epi);
    void run_group(Group& g);
    template <class Epi>
    uint64_t run_group_begin(Group& g, Epi&& epi);  // WP-3.3: submit + host rows; returns the device half's ticket
    template <class Epi>
    void run_group_end(Group& g, uint64_t ticket, Epi&& epi);  // join + epilogues needing every row
    uint64_t group_bytes(const Group& g) const;

    void hc_mix(int T, const TensorView& norm_w, const TensorView& down_inject, const TensorView& up, float* inject);
    void hc_combine(int T, const float* blk, const float* inject);
    void hc_post_coefs(int T, const float* inject);              // b.post = 2 * sigmoid(inject)
    void combine_rows(int T, const float* blk, int64_t r0, int64_t r1);  // fused hc_combine slice
    void ple_block(int T, const LayerWeights& lw);
    // ---- image cells (forward_image): no-ops in every other chunk ----
    void image_embd_rows(int T, int32_t pos0);  // the chunk's input embeddings from the caller's rows
    void image_ple_rows(int T, int32_t pos0);   // n-gram rows of the leading cells of a chunk inside an image
    void rope_at(kern::RopeCache& rc, int32_t cell) const;  // RoPE angles of a cell (text: cell == position)
    // ---- WP-3.3 layer stages: the serial layers below call them in order; forward_chunk_mb interleaves them
    //      over two micro-batches: device stages split into begin (st != nullptr: device half in flight as a ticket,
    //      host rows done) and *_end (join + epilogues), host-only stages run in between ----
    void gdn_layer(int T, int il, bool fuse_combine);  // = gdn_qkv, gdn_rec, gdn_out
    void gdn_qkv(int T, int il, Stage* st);             // device stage: qkv_gate + beta_alpha
    void gdn_qkv_end(Stage& st);
    void gdn_rec(int T, int il, bool fuse_combine);     // host: gates, conv4, L2, recurrence, gated norm (causal)
    void gdn_out(int T, int il, bool fuse_combine, Stage* st);  // device stage: ssm_out (+ residual combine)
    void gdn_out_end(Stage& st);
    // the layers of one chunk, interleaved; with crop_last the last layer only up to its token mixer. Returns the
    // first layer the serial loop still has to (finish to) run (N_LAYERS: none)
    int forward_layers_mb(int T, int32_t pos0, bool crop_last);
    bool use_microbatches(int T, const OracleHook* hook) const;
    // gates + conv4 (+ state update) + L2 norm + recurrence of T tokens (batched form). qkv: rows of
    // the q|k|v conv channels (ldq floats apart), ba: beta|alpha rows (ldba apart). S_out == nullptr
    // updates the active GDN state in place; otherwise the result goes to S_out (verify ping-pong).
    void gdn_core(int T, int g, const LayerWeights& lw, const float* qkv, int64_t ldq, const float* ba, int64_t ldba,
                  float* S_out);
    void qsa_layer(int T, int32_t pos0, int il, const OracleHook* hook, bool fuse_combine);  // = proj, attn, out
    void qsa_proj(int T, int il, Stage* st);  // device stage: indexer k / q, q (+ gate), k, v
    void qsa_proj_end(Stage& st);
    void qsa_attn(int T, int32_t pos0, int il, const OracleHook* hook, bool fuse_combine);  // host: indexer, Top-K, KV, FA
    void qsa_out(int T, int il, bool fuse_combine, Stage* st);  // device stage: output gate, wo (+ residual combine)
    void qsa_out_end(Stage& st);
    void qsa_index_select(int T, int32_t pos0, int qsa_layer, int n_pool);  // scores + exact Top-K -> kv_rows
    void qsa_sparse_fa(int T, int qsa_layer);                               // GQA-8 compact-row Q8_0 FA
    void ffn_layer(int T, int il, const OracleHook* hook);  // = ffn_router, ffn_moe
    void ffn_router(int T, int il, const OracleHook* hook);  // host: router + shared gate / up, softmax, top-8
    void ffn_moe(int T, int il, const OracleHook* hook, Stage* st);  // device stage: routed experts, shared down (+ combine)
    void ffn_moe_end(Stage& st, const OracleHook* hook);
    void shexp_out_rows(int T, int64_t r0, int64_t r1);  // blk = moe + shared down * gate, FFN combine
    // routed experts of layer il -> b.moe (host-only, or WP-3.1 Hit/Miss co-execution with the backend)
    void routed_moe(int T, int il);
    void init_moe_offload();
    void output_head(const float* res_rows, int n_rows, float* logits);

    void emit(const OracleHook* hook, const char* name, const void* data, int64_t row_elems, int64_t row_stride, int n_rows,
              int32_t pos0, HookDType dt = HookDType::F32) const;

    template <class F>
    void par_tokens(int T, F&& fn);

    const Qwen4Model& model_;
    EngineOptions opt_;
    ThreadPool pool_;
    StateCache state_;
    Workspace ws_;
    std::unique_ptr<Buffers> b_;
    // WP-3.3: per-token buffers of the rows being computed (== b_ except inside forward_chunk_mb, where every
    // stage runs on its micro-batch's view), the ubatch the GEMMs reproduce (0 = the call's T rows) and the
    // MoE slot offset of the view
    Buffers* bv_ = nullptr;
    int ub_total_ = 0, ub_off_ = 0;
    size_t slot_off_ = 0;
    bool mb_capable_ = false;  // the backend's map keeps every host-only stage free of device rows
    uint64_t mb_chunks_ = 0;
    std::array<moe::ExpertSet, cfg::N_LAYERS> experts_{};  // routed PTQ1_0 experts per layer
    std::unique_ptr<moe::RoutedMoe> moe_;                  // WP-1.3b Xbyak routed-expert MoE
    std::unique_ptr<Verify> v_;     // WP-1.5 (max_verify > 0)
    bool decode_numerics_ = false;  // inside verify(): B = 1 kernel numerics for every row
    double rollback_ms_ = 0;
    ForwardTimings timings_;
    int32_t cur_pos0_ = 0;          // position of the current chunk's first token
    const float* img_rows_ = nullptr;  // forward_image: the embedding rows of the image being appended
    int32_t img_cell0_ = 0;            //                and its first cell
    ProfileStats* prof_ = nullptr;  // active profiler of the current forward() (or nullptr)
    const for32::Matrix* find_for32(const TensorView& w) const;
    // the FOR-32 table of w only if it holds every row of [r0, r1) (WP-3.2: phase maps change host slices)
    const for32::Matrix* find_for32_rows(const TensorView& w, int64_t r0, int64_t r1) const;
    void register_accel_rows();  // plan_rows of every trunk / lm_head matrix (construction, replan_accel)

    // M5 seam: nullptr unless a device backend owns rows (NullCpuBackend is dropped here)
    accel::AcceleratorBackend* accel_ = nullptr;
    std::unordered_map<const TensorView*, accel::RowSplit> splits_;  // per matrix (device backends only)
    std::unordered_map<const TensorView*, int32_t> matrix_ids_;
    // WP-3.1 Hit/Miss MoE co-execution (backend supports_moe_offload()): per-slot device outputs
    bool moe_offload_ = false;
    std::vector<uint8_t> moe_on_dev_;  // [max_chunk * 8] 1 = the device computes the slot
    std::vector<float> moe_dev_out_;   // [max_chunk * 8 * N_EMBD] unweighted device expert outputs
    std::unordered_map<const TensorView*, for32::Matrix> for32_mats_;
    size_t for32_bytes_ = 0;
};

}  // namespace tritfabric
