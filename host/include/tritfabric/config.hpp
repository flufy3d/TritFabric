// TritFabric — compile-time configuration for the single deployment target
// AitherZeal-35B-v2-PTQ1_0-MoTE (Qwen4-35B-A3B ternary, GGUF arch `qwen4exp`).
//
// Per ADR 0006 the engine is specialized exclusively for this model: every
// shape below is a constexpr so kernels can be fully unrolled / JIT-specialized.
// ModelHParams is the runtime mirror read from GGUF metadata; the loader
// validates it field-by-field against these constants and refuses any other
// model (see read_hparams() in gguf_loader.hpp).
//
// Values verified against the real GGUF header on 2026-12-06
// (configs/models/qwen4-35b-a3b-mote.yaml).
#pragma once

#include <array>
#include <cstdint>

namespace tritfabric::cfg {

// ---- File identity ---------------------------------------------------------
inline constexpr uint64_t GGUF_FILE_SIZE      = 23'550'832'512ull;
inline constexpr uint32_t GGUF_VERSION        = 3;
inline constexpr uint64_t GGUF_TENSOR_COUNT   = 882;
inline constexpr uint64_t GGUF_KV_COUNT_RAW   = 76;  // as written in the header
inline constexpr uint64_t GGUF_KV_DUPLICATES  = 3;   // prism.hadamard.block_size, awzeal.ptq1.group_size, awzeal.quant.policy
inline constexpr uint64_t GGUF_KV_COUNT       = GGUF_KV_COUNT_RAW - GGUF_KV_DUPLICATES;  // 73 unique
inline constexpr uint32_t GGUF_DEFAULT_ALIGNMENT = 32;

// ---- Trunk -----------------------------------------------------------------
inline constexpr int N_LAYERS        = 40;
inline constexpr int N_EMBD          = 2048;
inline constexpr int N_VOCAB         = 248'320;
inline constexpr int N_CTX_TRAIN     = 1'048'576;
inline constexpr float RMS_EPS       = 1e-6f;

// ---- Hyper-Connections (mHC) ------------------------------------------------
inline constexpr int HC_MULT         = 4;
inline constexpr int HC_DIM          = HC_MULT * N_EMBD;        // 8192 residual streams
inline constexpr int HC_LOW_RANK     = 256;
inline constexpr int HC_INJECT       = HC_LOW_RANK + HC_MULT;   // 260 (down_inject cols)

// ---- Full attention (QSA layers) -------------------------------------------
inline constexpr int N_HEADS         = 16;
inline constexpr int N_KV_HEADS      = 2;
inline constexpr int HEAD_DIM        = 256;
inline constexpr int N_GQA           = N_HEADS / N_KV_HEADS;     // 8
inline constexpr int ATTN_Q_OUT      = 2 * N_HEADS * HEAD_DIM;   // 8192 (q + output gate)
inline constexpr int ATTN_KV_OUT     = N_KV_HEADS * HEAD_DIM;    // 512
inline constexpr int ATTN_O_IN       = N_HEADS * HEAD_DIM;       // 4096
inline constexpr int ROPE_DIMS       = 64;                       // partial rotary
inline constexpr float ROPE_THETA    = 10'000'000.0f;
inline constexpr std::array<int, 4> ROPE_SECTIONS = {11, 11, 10, 0};  // IMRoPE (t, h, w, -)

inline constexpr int FULL_ATTN_INTERVAL = 4;
inline constexpr int N_QSA_LAYERS    = N_LAYERS / FULL_ATTN_INTERVAL;  // 10
inline constexpr int N_GDN_LAYERS    = N_LAYERS - N_QSA_LAYERS;        // 30

// ---- QSA sparse indexer ------------------------------------------------------
inline constexpr int QSA_COMPRESS    = 4;
inline constexpr int QSA_TOP_K       = 2048;
inline constexpr int QSA_IDX_HEADS   = 4;
inline constexpr int QSA_IDX_DIM     = 128;
inline constexpr int QSA_IDX_Q_OUT   = QSA_IDX_HEADS * QSA_IDX_DIM;  // 512

// ---- Gated DeltaNet (GDN) layers -------------------------------------------
inline constexpr int GDN_V_HEADS     = 32;   // ssm.time_step_rank
inline constexpr int GDN_K_HEADS     = 16;   // ssm.group_count
inline constexpr int GDN_STATE       = 128;  // ssm.state_size (= head dim)
inline constexpr int GDN_INNER       = 4096; // ssm.inner_size (= V_HEADS * STATE)
inline constexpr int GDN_CONV        = 4;
inline constexpr int GDN_QK_DIM      = GDN_K_HEADS * GDN_STATE;           // 2048
inline constexpr int GDN_CONV_CH     = 2 * GDN_QK_DIM + GDN_INNER;        // 8192 (q|k|v)
inline constexpr int GDN_QKV_GATE    = GDN_CONV_CH + GDN_INNER;           // 12288 (q|k|v|z)
inline constexpr int GDN_BETA_ALPHA  = 2 * GDN_V_HEADS;                   // 64
static_assert(GDN_INNER == GDN_V_HEADS * GDN_STATE);

// ---- MoE ---------------------------------------------------------------------
inline constexpr int N_EXPERTS       = 256;
inline constexpr int N_EXPERTS_USED  = 8;
inline constexpr int FFN_EXP         = 512;
inline constexpr int FFN_SHEXP       = 512;
inline constexpr int FWHT_BLOCK      = 512;   // prism.hadamard.block_size
inline constexpr int PTQ1_GROUP      = 128;   // awzeal.ptq1.group_size

// ---- PLE (per-layer n-gram embedding) ---------------------------------------
inline constexpr int PLE_LAYER          = 1;
inline constexpr int PLE_NGRAM          = 3;
inline constexpr int PLE_HEADS_PER_NGRAM = 8;
inline constexpr int PLE_N_HEADS        = (PLE_NGRAM - 1) * PLE_HEADS_PER_NGRAM;  // 16
inline constexpr int PLE_HEAD_DIM       = 128;   // embedding_length_per_layer_input
inline constexpr int PLE_CONV           = 4;
inline constexpr int PLE_EOS_TOKEN      = 248'044;
inline constexpr int PLE_IMAGE_TOKEN    = 248'056;
inline constexpr int64_t PLE_ROWS       = 160'003'584;  // per_layer_token_embd ne[1]
inline constexpr std::array<uint64_t, PLE_NGRAM> PLE_LAYER_MULTIPLIERS = {
    23'703'573'157'769ull, 20'109'073'645'365ull, 8'052'911'324'071ull};
inline constexpr std::array<uint32_t, PLE_N_HEADS> PLE_HEAD_VOCAB_SIZES = {
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
inline constexpr std::array<uint32_t, PLE_N_HEADS> PLE_HEAD_OFFSETS = {
    0,         10000019,  20000098,  30000201,  40000322,  50000461,  60000602,  70000771,
    80000960,  90001183,  100001412, 110001659, 120001912, 130002173, 140002444, 150002747};

// Offsets are the exclusive prefix sum of the (prime) head vocab sizes.
consteval bool ple_offsets_are_prefix_sum() {
    uint64_t acc = 0;
    for (int h = 0; h < PLE_N_HEADS; ++h) {
        if (PLE_HEAD_OFFSETS[h] != acc) return false;
        acc += PLE_HEAD_VOCAB_SIZES[h];
    }
    return acc <= static_cast<uint64_t>(PLE_ROWS);
}
static_assert(ple_offsets_are_prefix_sum());

// ---- Tokenizer ---------------------------------------------------------------
inline constexpr int EOS_TOKEN       = 248'046;
inline constexpr int PAD_TOKEN       = 248'044;

// ---- Layer schedule ----------------------------------------------------------
// 3 GDN + 1 QSA, repeated 10x: layers 3, 7, ..., 39 are full-attention.
constexpr bool is_full_attn_layer(int il) { return (il + 1) % FULL_ATTN_INTERVAL == 0; }
constexpr bool is_gdn_layer(int il)       { return !is_full_attn_layer(il); }
constexpr bool is_ple_layer(int il)       { return il == PLE_LAYER; }
// Dense index among QSA layers (0..9) / GDN layers (0..29) for state arrays.
constexpr int qsa_index(int il) { return il / FULL_ATTN_INTERVAL; }
constexpr int gdn_index(int il) { return il - il / FULL_ATTN_INTERVAL; }

static_assert(is_full_attn_layer(3) && is_full_attn_layer(39) && !is_full_attn_layer(0));
static_assert(qsa_index(39) == N_QSA_LAYERS - 1 && gdn_index(38) == N_GDN_LAYERS - 1);

}  // namespace tritfabric::cfg

namespace tritfabric {

// Runtime hyper-parameters, populated from GGUF metadata by read_hparams() and
// validated against tritfabric::cfg. Kept as plain data so the forward pass can
// assert that the file it is running matches what the kernels were built for.
struct ModelHParams {
    uint32_t n_layer = 0;
    uint32_t n_embd = 0;
    uint32_t n_vocab = 0;
    uint32_t n_ctx_train = 0;
    uint32_t n_head = 0;
    uint32_t n_head_kv = 0;
    uint32_t head_dim_k = 0;
    uint32_t head_dim_v = 0;
    float    rms_eps = 0.0f;
    float    rope_theta = 0.0f;
    uint32_t rope_dims = 0;
    std::array<int32_t, 4> rope_sections{};

    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t ffn_exp = 0;
    uint32_t ffn_shexp = 0;

    uint32_t hc_mult = 0;
    uint32_t hc_low_rank = 0;

    uint32_t ssm_conv = 0;
    uint32_t ssm_state = 0;
    uint32_t ssm_group = 0;
    uint32_t ssm_dt_rank = 0;
    uint32_t ssm_inner = 0;

    uint32_t full_attn_interval = 0;
    std::array<bool, cfg::N_LAYERS> recurrent{};      // attention.recurrent_layers
    std::array<uint32_t, cfg::N_LAYERS> compress{};   // attention.compress_ratios
    uint32_t idx_heads = 0;
    uint32_t idx_dim = 0;
    uint32_t idx_top_k = 0;

    uint32_t ple_layer = 0;
    uint32_t ple_ngram = 0;
    uint32_t ple_heads_per_ngram = 0;
    uint32_t ple_conv = 0;
    uint32_t ple_head_dim = 0;
    uint32_t ple_eos_token = 0;
    uint32_t ple_image_token = 0;
    std::array<uint64_t, cfg::PLE_NGRAM> ple_multipliers{};
    std::array<uint32_t, cfg::PLE_N_HEADS> ple_head_offsets{};
    std::array<uint32_t, cfg::PLE_N_HEADS> ple_head_vocab{};

    uint32_t hadamard_block = 0;
    uint32_t ptq1_group = 0;
    uint32_t eos_token = 0;
    uint32_t pad_token = 0;
};

}  // namespace tritfabric
