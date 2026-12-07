// TritFabric — per-sequence model state for Qwen4-35B-A3B (single sequence, append-only).
//
// Everything is allocated once at construction (sized by max_ctx) and never
// reallocated during inference.
//
//   full-attention KV (10 QSA layers)  Q8_0, [max_ctx][2 kv heads][256] for K and V
//                                      (stored in the Hadamard-rotated basis, exactly as
//                                      llama.cpp's attn_rot Q8_0 cache: K rot 256, V rot 64)
//   QSA indexer keys (10 layers)       raw key per cell, Q8_0 [max_ctx][128]
//                                      pooled key per 4 cells, Q8_0 [max_ctx/4][128]
//                                      (llama.cpp idx_ cache rows key | pooled, type_k = Q8_0)
//   GDN recurrent state (30 layers)    f32 [32 heads][128][128] (transposed like ggml)
//   GDN conv4 history (30 layers)      f32 [3][8192] (time-major)
//   PLE dilated conv history           f32 [9][8192] (time-major, oldest first)
//   token history                      int32 [max_ctx] (PLE n-gram predecessors)
//
// Cells are positions: one sequence starting at position 0, no removal (WP-1.2).
#pragma once

#include <cstddef>
#include <cstdint>

#include "tritfabric/config.hpp"
#include "tritfabric/tensor_types.hpp"
#include "tritfabric/workspace.hpp"

namespace tritfabric {

class StateCache {
public:
    static constexpr int kKvBlocksPerHead = cfg::HEAD_DIM / QK8_0;                 // 8
    static constexpr int kKvBlocksPerCell = cfg::N_KV_HEADS * kKvBlocksPerHead;    // 16
    static constexpr int kIdxBlocks = cfg::QSA_IDX_DIM / QK8_0;                    // 4
    static constexpr int kGdnStateFloats = cfg::GDN_V_HEADS * cfg::GDN_STATE * cfg::GDN_STATE;  // 524288
    static constexpr int kGdnConvFloats = (cfg::GDN_CONV - 1) * cfg::GDN_CONV_CH;              // 24576
    static constexpr int kPleHist = (cfg::PLE_CONV - 1) * cfg::PLE_NGRAM;                       // 9
    static constexpr int kPleHistFloats = kPleHist * cfg::HC_DIM;                               // 73728

    explicit StateCache(int max_ctx);

    StateCache(const StateCache&) = delete;
    StateCache& operator=(const StateCache&) = delete;

    // Resets every recurrent state to zero and the sequence length to 0.
    void clear();

    int max_ctx() const { return max_ctx_; }
    int max_pools() const { return max_ctx_ / cfg::QSA_COMPRESS; }
    int32_t n_past() const { return n_past_; }
    void set_n_past(int32_t n) { n_past_ = n; }

    // Full-attention KV: 16 blocks per cell (kv head h at blocks [8h, 8h+8)).
    BlockQ8_0* k_cell(int qsa_layer, int cell) { return k_ + kv_off(qsa_layer, cell); }
    BlockQ8_0* v_cell(int qsa_layer, int cell) { return v_ + kv_off(qsa_layer, cell); }
    const BlockQ8_0* k_cell(int qsa_layer, int cell) const { return k_ + kv_off(qsa_layer, cell); }
    const BlockQ8_0* v_cell(int qsa_layer, int cell) const { return v_ + kv_off(qsa_layer, cell); }

    // QSA indexer cache.
    BlockQ8_0* idx_raw(int qsa_layer, int cell) {
        return idx_raw_ + (static_cast<size_t>(qsa_layer) * max_ctx_ + cell) * kIdxBlocks;
    }
    BlockQ8_0* idx_pooled(int qsa_layer, int pool) {
        return idx_pooled_ + (static_cast<size_t>(qsa_layer) * max_pools() + pool) * kIdxBlocks;
    }

    float* gdn_state(int gdn_layer) { return gdn_state_ + static_cast<size_t>(gdn_layer) * kGdnStateFloats; }
    float* gdn_conv(int gdn_layer) { return gdn_conv_ + static_cast<size_t>(gdn_layer) * kGdnConvFloats; }
    float* ple_hist() { return ple_hist_; }
    int32_t* tokens() { return tokens_; }
    const int32_t* tokens() const { return tokens_; }

    size_t bytes() const { return arena_.used(); }
    size_t kv_bytes() const { return kv_bytes_; }

    // Recurrent-state snapshot (GDN state + conv history + PLE history), the part of the
    // state that is overwritten in place every token. KV / indexer cells are append-only,
    // so rewinding n_past after restoring this snapshot replays from an identical state.
    static constexpr size_t kRecurrentFloats =
        static_cast<size_t>(cfg::N_GDN_LAYERS) * (kGdnStateFloats + kGdnConvFloats) + kPleHistFloats;
    void save_recurrent(float* dst) const;
    void load_recurrent(const float* src);

private:
    size_t kv_off(int layer, int cell) const {
        return (static_cast<size_t>(layer) * max_ctx_ + static_cast<size_t>(cell)) * kKvBlocksPerCell;
    }

    int max_ctx_ = 0;
    int32_t n_past_ = 0;
    Workspace arena_;
    BlockQ8_0* k_ = nullptr;
    BlockQ8_0* v_ = nullptr;
    BlockQ8_0* idx_raw_ = nullptr;
    BlockQ8_0* idx_pooled_ = nullptr;
    float* gdn_state_ = nullptr;
    float* gdn_conv_ = nullptr;
    float* ple_hist_ = nullptr;
    int32_t* tokens_ = nullptr;
    size_t kv_bytes_ = 0;
};

}  // namespace tritfabric
