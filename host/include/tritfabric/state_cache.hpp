// TritFabric — per-sequence model state for Qwen4-35B-A3B (single sequence).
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
// Cells are positions: one sequence starting at position 0. KV / indexer cells are written
// once per position, so truncating the sequence (rewind_to) only moves n_past back: cells at or
// beyond n_past are never read and are overwritten when the positions are re-run. A pooled
// indexer key is read only once its 4 cells are complete and is recomputed by the chunk that
// completes it, so a stale pool past a rewind point is harmless as well.
//
// WP-1.5 speculative decoding: enable_gdn_shadow() adds a second 60 MiB GDN state bank. A verify
// batch reads the active bank and writes its result into the shadow bank (same DRAM traffic as
// the in-place update), then the banks swap; a partial rejection swaps back to the untouched
// pre-batch states and replays only the accepted tokens (Qwen4Engine::accept). No 60 MiB copy
// is ever made on the accept path.
//
// WP-1.5 prefix snapshot (TFSS, see save_snapshot): the active slice of every cache plus the
// recurrent state, written section by section straight from / into the state memory.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

#include "tritfabric/config.hpp"
#include "tritfabric/tensor_types.hpp"
#include "tritfabric/workspace.hpp"

namespace tritfabric {

class GgufFile;

// Identity of the model a snapshot belongs to: file size, header counts, every tensor's
// name / type / shape / offset and every metadata key / type (~1 ms, touches header pages only).
uint64_t model_fingerprint(const GgufFile& gguf);

// Metadata stored next to the state in a TFSS file.
struct SnapshotMeta {
    uint64_t model_hash = 0;      // model_fingerprint() of the GGUF the state was computed with
    int32_t next_token = -1;      // greedy next token after the last cached position (-1 = none)
    std::vector<float> logits;    // logits of the last cached position (N_VOCAB floats, or empty)
};

struct SnapshotIoStats {
    double ms = 0;                // wall time of the whole save / load
    uint64_t file_bytes = 0;      // bytes of the TFSS file
};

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

    // Truncates the append-only caches (KV, indexer, token history) to target_pos tokens. The
    // recurrent state (GDN state / conv, PLE history) cannot be un-applied: the caller restores
    // it for target_pos first (load_recurrent of a checkpoint taken there, or
    // Qwen4Engine::accept for a speculative batch). Throws if target_pos > n_past.
    void rewind_to(int32_t target_pos);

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

    // Active GDN state bank.
    float* gdn_state(int gdn_layer) { return gdn_bank_[active_] + static_cast<size_t>(gdn_layer) * kGdnStateFloats; }
    // Shadow bank (enable_gdn_shadow() first): target of a speculative verify batch.
    float* gdn_state_shadow(int gdn_layer) {
        return gdn_bank_[active_ ^ 1] + static_cast<size_t>(gdn_layer) * kGdnStateFloats;
    }
    bool has_gdn_shadow() const { return gdn_bank_[1] != nullptr; }
    void enable_gdn_shadow();
    void swap_gdn_banks() { active_ ^= 1; }

    float* gdn_conv(int gdn_layer) { return gdn_conv_ + static_cast<size_t>(gdn_layer) * kGdnConvFloats; }
    float* ple_hist() { return ple_hist_; }
    int32_t* tokens() { return tokens_; }
    const int32_t* tokens() const { return tokens_; }

    size_t bytes() const { return arena_.used() + shadow_.used(); }
    size_t kv_bytes() const { return kv_bytes_; }

    // Recurrent-state snapshot (GDN state + conv history + PLE history), the part of the
    // state that is overwritten in place every token. KV / indexer cells are append-only,
    // so rewinding n_past after restoring this snapshot replays from an identical state.
    static constexpr size_t kRecurrentFloats =
        static_cast<size_t>(cfg::N_GDN_LAYERS) * (kGdnStateFloats + kGdnConvFloats) + kPleHistFloats;
    void save_recurrent(float* dst) const;
    void load_recurrent(const float* src);

    // ---- WP-1.5 prefix snapshot (TFSS v1) ----------------------------------------------------
    // Layout: one 4 KiB header (magic "TFSS", version, model hash, n_kv, shape constants, section
    // table, header checksum), then 4 KiB-aligned sections written straight from the state memory:
    //   tokens [n_kv] | K [10][n_kv] | V [10][n_kv] | indexer raw [10][n_kv] |
    //   indexer pooled [10][n_kv / 4] | GDN state [30] | GDN conv [30] | PLE history | logits.
    // Only the active slice [0, n_kv) of every cache is stored (a 4k-token snapshot is ~115 MB,
    // 64k ~0.87 GB, independent of max_ctx). load_snapshot() refuses a file whose model hash,
    // version or shape constants differ, or whose n_kv exceeds this cache's max_ctx.
    // Both throw std::runtime_error with the reason.
    SnapshotIoStats save_snapshot(const std::filesystem::path& path, const SnapshotMeta& meta) const;
    SnapshotIoStats load_snapshot(const std::filesystem::path& path, uint64_t expected_model_hash, SnapshotMeta* meta);

    // 64-bit digest of the live state at the current n_past (every cache slice the snapshot holds,
    // the active GDN bank, conv and PLE history): two states with the same digest are bit-identical
    // for every byte the forward pass can read.
    uint64_t digest() const;

private:
    size_t kv_off(int layer, int cell) const {
        return (static_cast<size_t>(layer) * max_ctx_ + static_cast<size_t>(cell)) * kKvBlocksPerCell;
    }
    const BlockQ8_0* idx_raw_c(int qsa_layer, int cell) const {
        return idx_raw_ + (static_cast<size_t>(qsa_layer) * max_ctx_ + cell) * kIdxBlocks;
    }
    const BlockQ8_0* idx_pooled_c(int qsa_layer, int pool) const {
        return idx_pooled_ + (static_cast<size_t>(qsa_layer) * max_pools() + pool) * kIdxBlocks;
    }
    const float* gdn_active() const { return gdn_bank_[active_]; }

    int max_ctx_ = 0;
    int32_t n_past_ = 0;
    Workspace arena_;
    Workspace shadow_;
    BlockQ8_0* k_ = nullptr;
    BlockQ8_0* v_ = nullptr;
    BlockQ8_0* idx_raw_ = nullptr;
    BlockQ8_0* idx_pooled_ = nullptr;
    float* gdn_bank_[2] = {nullptr, nullptr};
    int active_ = 0;
    float* gdn_conv_ = nullptr;
    float* ple_hist_ = nullptr;
    int32_t* tokens_ = nullptr;
    size_t kv_bytes_ = 0;
};

}  // namespace tritfabric
