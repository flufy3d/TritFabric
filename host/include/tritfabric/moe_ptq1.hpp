// TritFabric — WP-1.3b routed-expert MoE on the Xbyak PTQ1_0 kernels.
//
// Computes ffn_moe_out for T tokens given the router's top-8 choices, bit-identical to the
// WP-1.2 reference (build_moe_ffn of qwen4exp: implicit Hadamard FWHT-512 on the expert input,
// Q8_0, PTQ1_0 gate/up, SwiGLU, FWHT-512 on the 512-wide activation, Q8_0, PTQ1_0 down, then
// the router-weighted sum in router order with two roundings per term).
//
// Decode (T == 1): ONE thread-pool dispatch per MoE layer. Work items are claimed through an
//   atomic counter: first 8 experts x 16 gate+up items (32 rows of gate and the same 32 rows of
//   up -> SwiGLU in-item); the thread finishing an expert's last item runs its FWHT-512 + Q8_0
//   and publishes it (release flag). Then 64 down items of 32 output rows each consume the 8
//   experts in readiness order and write the router-weighted sum of their rows directly, so
//   no separate SwiGLU / down / sum phases (and barriers) remain.
// Batch (T > 1): (token, slot) pairs are grouped by expert and every expert's rows are decoded
//   once for all its tokens (xjit::gemm): gate+up(+SwiGLU) items, FWHT/Q8_0 per slot, down
//   items, weighted sum — four dispatches, each a large parallel phase.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "tritfabric/config.hpp"
#include "tritfabric/gguf_loader.hpp"
#include "tritfabric/tensor_types.hpp"
#include "tritfabric/xbyak_ptq1.hpp"

namespace tritfabric {
class ThreadPool;
}

namespace tritfabric::moe {

inline constexpr int kE = cfg::N_EMBD;           // 2048 expert input / output width
inline constexpr int kFF = cfg::FFN_EXP;         // 512 expert hidden width
inline constexpr int kTopK = cfg::N_EXPERTS_USED;  // 8
inline constexpr int kNExp = cfg::N_EXPERTS;     // 256
inline constexpr int kGuNb = kE / QK_PTQ1_0;     // 16 PTQ1_0 blocks per gate/up row
inline constexpr int kDnNb = kFF / QK_PTQ1_0;    // 4 PTQ1_0 blocks per down row
inline constexpr int kXq = kE / QK8_0;           // 64 Q8_0 blocks per expert input
inline constexpr int kAq = kFF / QK8_0;          // 16 Q8_0 blocks per expert activation
inline constexpr int kGuRows = 32;               // gate+up rows per work item
inline constexpr int kDnRows = 32;               // down rows per decode work item
inline constexpr int kDnRowsBatch = 128;         // down rows per batch work item

// One layer's routed experts: three 3-D PTQ1_0 tensors [n_in, n_out, 256].
struct ExpertSet {
    const uint8_t* gate = nullptr;
    const uint8_t* up = nullptr;
    const uint8_t* down = nullptr;
    size_t gu_expert_bytes = 0;  // kFF rows x kGuNb blocks
    size_t dn_expert_bytes = 0;  // kE rows x kDnNb blocks
    const uint8_t* gate_e(int e) const { return gate + static_cast<size_t>(e) * gu_expert_bytes; }
    const uint8_t* up_e(int e) const { return up + static_cast<size_t>(e) * gu_expert_bytes; }
    const uint8_t* down_e(int e) const { return down + static_cast<size_t>(e) * dn_expert_bytes; }
};
// Validates types and shapes (throws std::runtime_error).
ExpertSet expert_set(const TensorView& gate, const TensorView& up, const TensorView& down);
inline constexpr uint64_t kExpertBytes = 3ull * kFF * kGuNb * sizeof(BlockPTQ1_0);  // 688,128 B per expert

class RoutedMoe {
public:
    RoutedMoe(int max_tokens, int n_threads);
    ~RoutedMoe();
    RoutedMoe(const RoutedMoe&) = delete;
    RoutedMoe& operator=(const RoutedMoe&) = delete;

    // x: T rows of kE floats (ldx apart), sel / wts: T x kTopK router choices (router order),
    // out: T rows of kE floats (ldo apart). T <= max_tokens.
    void forward(ThreadPool& pool, const ExpertSet& w, int T, const float* x, int64_t ldx, const int32_t* sel,
                 const float* wts, float* out, int64_t ldo);

    // WP-3.1 Hit/Miss co-execution: the host computes only the slots with on_dev[t * kTopK + k] == 0
    // (expert-grouped batch kernels, bit-identical per slot to forward()); then join(join_user) is
    // called (the device's hot experts must be in dev_out afterwards: slot s at dev_out + s * kE)
    // and the router-weighted sum runs over both sources in router order, exactly as forward().
    void forward_split(ThreadPool& pool, const ExpertSet& w, int T, const float* x, int64_t ldx, const int32_t* sel,
                       const float* wts, const uint8_t* on_dev, void (*join)(void*), void* join_user,
                       const float* dev_out, float* out, int64_t ldo);
    // WP-3.3: forward_split in two halves around the device window. _host computes the host slots of T tokens into
    // the slot range [slot_base, slot_base + T * kTopK) of an internal buffer (two micro-batches keep disjoint
    // ranges); _sum runs the router-weighted sum over host and device slots afterwards (same slot_base).
    void forward_split_host(ThreadPool& pool, const ExpertSet& w, int T, const float* x, int64_t ldx, const int32_t* sel,
                            const uint8_t* on_dev, int slot_base);
    void forward_split_sum(ThreadPool& pool, int T, const float* wts, const uint8_t* on_dev, const float* dev_out, float* out,
                           int64_t ldo, int slot_base);

    // Number of distinct experts used by the last forward (for byte accounting).
    int last_experts_used() const { return last_used_; }

private:
    struct Buffers;
    void decode1(ThreadPool& pool, const ExpertSet& w, const float* x, const int32_t* sel, const float* wts,
                 float* out);
    void batch(ThreadPool& pool, const ExpertSet& w, int T, const float* x, int64_t ldx, const int32_t* sel,
               const float* wts, float* out, int64_t ldo);

    int max_tokens_ = 0;
    int n_threads_ = 0;
    int last_used_ = 0;
    std::unique_ptr<Buffers> b_;
};

}  // namespace tritfabric::moe
