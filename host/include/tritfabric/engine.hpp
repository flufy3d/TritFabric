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
//   * every weight GEMV/GEMM goes through Qwen4Engine::linear() — the single point
//     where WP-1.3 Xbyak kernels and the M5 50/50 host/FPGA row split plug in;
//   * OracleHook exposes every intermediate tensor (zero cost when nullptr);
//   * ProfileStats (profiler.hpp) times every op bucket with QPC (zero cost when nullptr).
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

#include "tritfabric/config.hpp"
#include "tritfabric/gguf_loader.hpp"
#include "tritfabric/kernels.hpp"
#include "tritfabric/moe_ptq1.hpp"
#include "tritfabric/profiler.hpp"
#include "tritfabric/state_cache.hpp"
#include "tritfabric/thread_pool.hpp"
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
    int  n_threads = 6;
    bool pin_threads = true;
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

    void reset();
    int32_t n_past() const { return state_.n_past(); }
    const EngineOptions& options() const { return opt_; }
    const ForwardTimings& last_timings() const { return timings_; }
    size_t workspace_bytes() const { return ws_.capacity(); }
    size_t state_bytes() const { return state_.bytes(); }
    ThreadPool& pool() { return pool_; }
    // Direct state access for benchmarks and snapshot tooling (synthetic long-context fills).
    StateCache& state() { return state_; }
    const StateCache& state() const { return state_; }

private:
    struct Buffers;

    void forward_chunk(const int32_t* tokens, int T, int32_t pos0, int n_out, float* logits_out, const OracleHook* hook);

    // y[T][ldy] = W x[T][ldx]  (the single GEMV/GEMM seam, see header comment)
    void linear(const TensorView& w, const float* x, int64_t ldx, int T, float* y, int64_t ldy);
    void linear_ref(const kern::WeightRef& w, const float* x, int64_t ldx, int T, float* y, int64_t ldy);

    void hc_mix(int T, const TensorView& norm_w, const TensorView& down_inject, const TensorView& up, float* inject);
    void hc_combine(int T, const float* blk, const float* inject);
    void ple_block(int T, const LayerWeights& lw);
    void gdn_layer(int T, int il);
    void qsa_layer(int T, int32_t pos0, int il, const OracleHook* hook);
    void qsa_index_select(int T, int32_t pos0, int qsa_layer, int n_pool);  // scores + exact Top-K -> kv_rows
    void qsa_sparse_fa(int T, int qsa_layer);                               // GQA-8 compact-row Q8_0 FA
    void ffn_layer(int T, int il, const OracleHook* hook);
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
    std::array<moe::ExpertSet, cfg::N_LAYERS> experts_{};  // routed PTQ1_0 experts per layer
    std::unique_ptr<moe::RoutedMoe> moe_;                  // WP-1.3b Xbyak routed-expert MoE
    ForwardTimings timings_;
    int32_t cur_pos0_ = 0;          // position of the current chunk's first token
    ProfileStats* prof_ = nullptr;  // active profiler of the current forward() (or nullptr)
};

}  // namespace tritfabric
