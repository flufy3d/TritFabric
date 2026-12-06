// TritFabric — zero-copy GGUF v3 loader (Win32 memory-mapped).
//
// The whole file is mapped read-only once; metadata keys/strings and tensor
// data are exposed as views into the mapping. Only the ~11 MB header is touched
// at load, so the 13.1 GiB PLE table and all weights stay demand-paged.
//
// Duplicate metadata keys: the GGUF spec requires unique keys, but the
// AitherZeal-35B v2 release repeats three keys with identical values. Following
// llama.cpp 4b09149db, the FIRST occurrence wins; later ones are parsed (to
// keep the stream aligned), recorded in duplicate_keys(), and dropped.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "tritfabric/config.hpp"
#include "tritfabric/tensor_types.hpp"

namespace tritfabric {

enum class GgufValueType : uint32_t {
    U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6, BOOL = 7,
    STRING = 8, ARRAY = 9, U64 = 10, I64 = 11, F64 = 12,
};

struct GgufKV {
    std::string_view key;
    GgufValueType    type = GgufValueType::U8;
    GgufValueType    arr_type = GgufValueType::U8;  // valid when type == ARRAY
    uint64_t         arr_n = 0;                     // valid when type == ARRAY
    const uint8_t*   value = nullptr;  // scalar bytes, string length prefix, or first array element
    uint64_t         index = 0;        // position in the raw KV stream
};

struct TensorView {
    std::string_view name;
    GgmlType         type = GgmlType::F32;
    uint32_t         n_dims = 0;
    int64_t          ne[4] = {1, 1, 1, 1};
    uint64_t         nbytes = 0;
    uint64_t         file_offset = 0;  // absolute offset in the file
    const void*      data = nullptr;   // points into the read-only mapping

    template <class T> const T* as() const { return static_cast<const T*>(data); }
    int64_t nelements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
};

// RAII read-only mapping of a whole file.
class MappedFile {
public:
    MappedFile() = default;
    explicit MappedFile(const std::filesystem::path& path);
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& o) noexcept;
    MappedFile& operator=(MappedFile&& o) noexcept;

    const uint8_t* data() const { return base_; }
    uint64_t size() const { return size_; }

private:
    void close() noexcept;
    void*          file_ = nullptr;     // HANDLE
    void*          mapping_ = nullptr;  // HANDLE
    const uint8_t* base_ = nullptr;
    uint64_t       size_ = 0;
};

class GgufFile {
public:
    // Throws std::runtime_error with a precise reason on any malformed input.
    explicit GgufFile(const std::filesystem::path& path);

    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    uint32_t version() const { return version_; }
    uint64_t file_size() const { return map_.size(); }
    uint32_t alignment() const { return alignment_; }
    uint64_t header_bytes() const { return header_bytes_; }
    uint64_t data_offset() const { return data_offset_; }
    uint64_t n_kv_raw() const { return n_kv_raw_; }
    const std::vector<GgufKV>& kvs() const { return kvs_; }  // unique keys, file order
    const std::vector<GgufKV>& duplicate_keys() const { return dups_; }

    const std::vector<TensorView>& tensors() const { return tensors_; }
    const TensorView* find_tensor(std::string_view name) const;
    std::optional<size_t> tensor_index(std::string_view name) const;

    const GgufKV* find_kv(std::string_view key) const;

    // Typed scalar getters: nullopt if the key is missing or has a different type.
    std::optional<uint32_t>         get_u32(std::string_view key) const;
    std::optional<uint64_t>         get_u64(std::string_view key) const;
    std::optional<int32_t>          get_i32(std::string_view key) const;
    std::optional<float>            get_f32(std::string_view key) const;
    std::optional<bool>             get_bool(std::string_view key) const;
    std::optional<std::string_view> get_str(std::string_view key) const;

    // Copies a numeric/bool array into out[0..n). Returns false if missing,
    // wrong length, or a non-numeric element type. Elements are converted.
    template <class T>
    bool get_arr(std::string_view key, T* out, uint64_t n) const;

    // i-th string of a string array (O(i) walk; for tokenizer use iterate once).
    std::optional<std::string_view> get_arr_str(std::string_view key, uint64_t i) const;

private:
    MappedFile map_;
    uint32_t version_ = 0;
    uint32_t alignment_ = cfg::GGUF_DEFAULT_ALIGNMENT;
    uint64_t n_kv_raw_ = 0;
    uint64_t header_bytes_ = 0;
    uint64_t data_offset_ = 0;
    std::vector<GgufKV> kvs_;
    std::vector<GgufKV> dups_;
    std::unordered_map<std::string_view, uint32_t> kv_index_;
    std::vector<TensorView> tensors_;
    std::unordered_map<std::string_view, uint32_t> tensor_index_;
};

// Reads ModelHParams from metadata and validates every field against
// tritfabric::cfg. Throws std::runtime_error listing all mismatches.
ModelHParams read_hparams(const GgufFile& gguf);

// ---- Typed Qwen4-35B-A3B weight binding ------------------------------------
// Every one of the 882 tensors is bound exactly once; shapes are checked
// against cfg and types against the per-tensor allowed set observed in the
// release (some trunk tensors are Q4_K in some layers and Q6_K in others).

enum class LayerKind : uint8_t { GDN, QSA };

struct LayerWeights {
    LayerKind kind = LayerKind::GDN;
    bool      has_ple = false;

    // Hyper-Connections (all layers)
    const TensorView* hc_attn_norm = nullptr;         // F32  [8192]
    const TensorView* hc_attn_up = nullptr;           // BF16 [256, 8192]
    const TensorView* hc_attn_down_inject = nullptr;  // BF16 [8192, 260]
    const TensorView* hc_ffn_norm = nullptr;          // F32  [8192]
    const TensorView* hc_ffn_up = nullptr;            // BF16 [256, 8192]
    const TensorView* hc_ffn_down_inject = nullptr;   // BF16 [8192, 260]

    // MoE router + shared expert (all layers)
    const TensorView* ffn_gate_inp = nullptr;         // F32  [2048, 256]
    const TensorView* ffn_gate_inp_shexp = nullptr;   // F32  [2048]
    const TensorView* ffn_gate_shexp = nullptr;       // Q4_K [2048, 512]
    const TensorView* ffn_up_shexp = nullptr;         // Q4_K [2048, 512]
    const TensorView* ffn_down_shexp = nullptr;       // Q4_K|Q6_K [512, 2048]

    // Routed experts, PTQ1_0 (all layers)
    const TensorView* ffn_gate_exps = nullptr;        // [2048, 512, 256]
    const TensorView* ffn_up_exps = nullptr;          // [2048, 512, 256]
    const TensorView* ffn_down_exps = nullptr;        // [512, 2048, 256]

    // GDN (30 layers)
    const TensorView* attn_qkv_gate = nullptr;        // Q4_K|Q6_K [2048, 12288]
    const TensorView* ssm_a = nullptr;                // F32  [32]
    const TensorView* ssm_beta_alpha = nullptr;       // BF16 [2048, 64]
    const TensorView* ssm_conv1d = nullptr;           // F32  [4, 8192]
    const TensorView* ssm_dt_bias = nullptr;          // F32  [32]
    const TensorView* ssm_norm = nullptr;             // F32  [128]
    const TensorView* ssm_out = nullptr;              // Q4_K [4096, 2048]

    // QSA full attention (10 layers)
    const TensorView* attn_q = nullptr;               // Q4_K [2048, 8192]
    const TensorView* attn_k = nullptr;               // Q4_K [2048, 512]
    const TensorView* attn_v = nullptr;               // Q4_K|Q6_K [2048, 512]
    const TensorView* attn_output = nullptr;          // Q4_K [4096, 2048]
    const TensorView* attn_q_norm = nullptr;          // F32  [256]
    const TensorView* attn_k_norm = nullptr;          // F32  [256]
    const TensorView* idx_q_proj = nullptr;           // BF16 [2048, 512]
    const TensorView* idx_k_proj = nullptr;           // BF16 [2048, 128]
    const TensorView* idx_q_norm = nullptr;           // F32  [128]
    const TensorView* idx_k_norm = nullptr;           // F32  [128]

    // PLE (layer 1 only)
    const TensorView* ple_conv1d = nullptr;           // BF16 [4, 8192]
    const TensorView* ple_key = nullptr;              // Q4_K [2048, 8192]
    const TensorView* ple_value = nullptr;            // Q4_K [2048, 2048]
    const TensorView* ple_norm_conv = nullptr;        // F32  [8192]
    const TensorView* ple_norm_key = nullptr;         // F32  [8192]
    const TensorView* ple_norm_query = nullptr;       // F32  [8192]
};

struct Qwen4Weights {
    const TensorView* token_embd = nullptr;            // Q4_K [2048, 248320]
    const TensorView* per_layer_token_embd = nullptr;  // Q5_0 [128, 160003584] (13.1 GiB, demand-paged)
    const TensorView* output_hc_norm = nullptr;        // F32  [8192]
    const TensorView* output_hc_down = nullptr;        // BF16 [8192, 256]
    const TensorView* output_hc_up = nullptr;          // BF16 [256, 8192]
    const TensorView* output = nullptr;                // Q6_K [2048, 248320] (lm_head)
    std::array<LayerWeights, cfg::N_LAYERS> layers{};

    uint32_t n_bound = 0;  // == 882 after a successful bind
};

// Throws std::runtime_error listing every missing/misshaped/unbound tensor.
Qwen4Weights bind_qwen4_weights(const GgufFile& gguf);

}  // namespace tritfabric
