// TritFabric — zero-copy GGUF v3 loader. See gguf_loader.hpp.
#include "tritfabric/gguf_loader.hpp"

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace tritfabric {

namespace {

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("gguf: " + msg); }

std::string win32_error(const char* what) {
    return std::string(what) + " failed (GetLastError=" + std::to_string(GetLastError()) + ")";
}

// Bounds-checked little-endian cursor over the mapped header.
class Cursor {
public:
    Cursor(const uint8_t* base, uint64_t size) : base_(base), size_(size) {}

    uint64_t pos() const { return pos_; }
    const uint8_t* ptr() const { return base_ + pos_; }

    void need(uint64_t n, const char* what) const {
        if (n > size_ - pos_) fail(std::string("truncated while reading ") + what + " at offset " +
                                   std::to_string(pos_));
    }
    template <class T> T read(const char* what) {
        need(sizeof(T), what);
        T v;
        std::memcpy(&v, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }
    void skip(uint64_t n, const char* what) {
        need(n, what);
        pos_ += n;
    }
    std::string_view read_str(const char* what) {
        const uint64_t n = read<uint64_t>(what);
        need(n, what);
        std::string_view s(reinterpret_cast<const char*>(base_ + pos_), static_cast<size_t>(n));
        pos_ += n;
        return s;
    }

private:
    const uint8_t* base_;
    uint64_t size_;
    uint64_t pos_ = 0;
};

constexpr uint64_t scalar_size(GgufValueType t) {
    switch (t) {
        case GgufValueType::U8: case GgufValueType::I8: case GgufValueType::BOOL: return 1;
        case GgufValueType::U16: case GgufValueType::I16: return 2;
        case GgufValueType::U32: case GgufValueType::I32: case GgufValueType::F32: return 4;
        case GgufValueType::U64: case GgufValueType::I64: case GgufValueType::F64: return 8;
        case GgufValueType::STRING: case GgufValueType::ARRAY: return 0;
    }
    return 0;
}

bool valid_value_type(uint32_t t) { return t <= static_cast<uint32_t>(GgufValueType::F64); }

// Reads one element of a numeric/bool type and converts to T.
template <class T>
bool load_numeric(GgufValueType t, const uint8_t* p, T& out) {
    auto rd = [p](auto tag) {
        decltype(tag) v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    };
    switch (t) {
        case GgufValueType::U8:   out = static_cast<T>(rd(uint8_t{})); return true;
        case GgufValueType::I8:   out = static_cast<T>(rd(int8_t{})); return true;
        case GgufValueType::U16:  out = static_cast<T>(rd(uint16_t{})); return true;
        case GgufValueType::I16:  out = static_cast<T>(rd(int16_t{})); return true;
        case GgufValueType::U32:  out = static_cast<T>(rd(uint32_t{})); return true;
        case GgufValueType::I32:  out = static_cast<T>(rd(int32_t{})); return true;
        case GgufValueType::F32:  out = static_cast<T>(rd(float{})); return true;
        case GgufValueType::BOOL: out = static_cast<T>(rd(uint8_t{}) != 0); return true;
        case GgufValueType::U64:  out = static_cast<T>(rd(uint64_t{})); return true;
        case GgufValueType::I64:  out = static_cast<T>(rd(int64_t{})); return true;
        case GgufValueType::F64:  out = static_cast<T>(rd(double{})); return true;
        case GgufValueType::STRING: case GgufValueType::ARRAY: return false;
    }
    return false;
}

}  // namespace

// ---------------------------------------------------------------------------
// MappedFile
// ---------------------------------------------------------------------------

MappedFile::MappedFile(const std::filesystem::path& path) {
    HANDLE f = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) fail(win32_error("CreateFileW") + " for " + path.string());
    file_ = f;

    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(f, &sz)) {
        close();
        fail(win32_error("GetFileSizeEx"));
    }
    size_ = static_cast<uint64_t>(sz.QuadPart);
    if (size_ == 0) {
        close();
        fail("empty file: " + path.string());
    }

    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) {
        close();
        fail(win32_error("CreateFileMappingW"));
    }
    mapping_ = m;

    void* v = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!v) {
        close();
        fail(win32_error("MapViewOfFile"));
    }
    base_ = static_cast<const uint8_t*>(v);
}

MappedFile::~MappedFile() { close(); }

MappedFile::MappedFile(MappedFile&& o) noexcept
    : file_(o.file_), mapping_(o.mapping_), base_(o.base_), size_(o.size_) {
    o.file_ = o.mapping_ = nullptr;
    o.base_ = nullptr;
    o.size_ = 0;
}

MappedFile& MappedFile::operator=(MappedFile&& o) noexcept {
    if (this != &o) {
        close();
        file_ = o.file_;
        mapping_ = o.mapping_;
        base_ = o.base_;
        size_ = o.size_;
        o.file_ = o.mapping_ = nullptr;
        o.base_ = nullptr;
        o.size_ = 0;
    }
    return *this;
}

void MappedFile::close() noexcept {
    if (base_) UnmapViewOfFile(base_);
    if (mapping_) CloseHandle(static_cast<HANDLE>(mapping_));
    if (file_) CloseHandle(static_cast<HANDLE>(file_));
    base_ = nullptr;
    mapping_ = file_ = nullptr;
    size_ = 0;
}

// ---------------------------------------------------------------------------
// GgufFile
// ---------------------------------------------------------------------------

GgufFile::GgufFile(const std::filesystem::path& path) : map_(path) {
    Cursor c(map_.data(), map_.size());

    const uint32_t magic = c.read<uint32_t>("magic");
    if (magic != 0x46554747u) fail("bad magic (not a GGUF file)");  // "GGUF"
    version_ = c.read<uint32_t>("version");
    if (version_ != 3) fail("unsupported GGUF version " + std::to_string(version_));
    const uint64_t n_tensors = c.read<uint64_t>("n_tensors");
    n_kv_raw_ = c.read<uint64_t>("n_kv");
    // Each KV needs >= 12 bytes and each tensor info >= 24 bytes; reject absurd counts early.
    if (n_kv_raw_ > map_.size() / 12 || n_tensors > map_.size() / 24) fail("implausible KV/tensor count");

    // ---- metadata ----
    kvs_.reserve(static_cast<size_t>(n_kv_raw_));
    kv_index_.reserve(static_cast<size_t>(n_kv_raw_) * 2);
    for (uint64_t i = 0; i < n_kv_raw_; ++i) {
        GgufKV kv;
        kv.index = i;
        kv.key = c.read_str("kv key");
        if (kv.key.empty()) fail("empty key at KV " + std::to_string(i));
        if (kv.key.find('\0') != std::string_view::npos) fail("key with NUL byte at KV " + std::to_string(i));
        const uint32_t t = c.read<uint32_t>("kv type");
        if (!valid_value_type(t)) fail("bad value type " + std::to_string(t) + " for key " + std::string(kv.key));
        kv.type = static_cast<GgufValueType>(t);
        kv.value = c.ptr();

        if (kv.type == GgufValueType::STRING) {
            (void)c.read_str("kv string value");
        } else if (kv.type == GgufValueType::ARRAY) {
            const uint32_t at = c.read<uint32_t>("array type");
            if (!valid_value_type(at) || at == static_cast<uint32_t>(GgufValueType::ARRAY))
                fail("bad/nested array type for key " + std::string(kv.key));
            kv.arr_type = static_cast<GgufValueType>(at);
            kv.arr_n = c.read<uint64_t>("array length");
            kv.value = c.ptr();
            if (kv.arr_type == GgufValueType::STRING) {
                for (uint64_t j = 0; j < kv.arr_n; ++j) (void)c.read_str("array string");
            } else {
                const uint64_t es = scalar_size(kv.arr_type);
                if (kv.arr_n > (map_.size() - c.pos()) / es) fail("array overruns file: " + std::string(kv.key));
                c.skip(kv.arr_n * es, "array data");
            }
        } else {
            c.skip(scalar_size(kv.type), "scalar value");
        }

        // Keep the FIRST value when a key repeats (llama.cpp 4b09149db).
        auto [it, inserted] = kv_index_.try_emplace(kv.key, static_cast<uint32_t>(kvs_.size()));
        (void)it;
        if (inserted) kvs_.push_back(kv);
        else dups_.push_back(kv);
    }

    if (const GgufKV* a = find_kv("general.alignment")) {
        if (a->type != GgufValueType::U32) fail("general.alignment must be UINT32");
        std::memcpy(&alignment_, a->value, 4);
        if (alignment_ == 0 || (alignment_ & (alignment_ - 1)) != 0)
            fail("general.alignment " + std::to_string(alignment_) + " is not a power of two");
    }

    // ---- tensor infos ----
    tensors_.resize(static_cast<size_t>(n_tensors));
    tensor_index_.reserve(static_cast<size_t>(n_tensors) * 2);
    std::vector<uint64_t> rel_off(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorView& tv = tensors_[static_cast<size_t>(i)];
        tv.name = c.read_str("tensor name");
        if (tv.name.empty()) fail("empty tensor name at index " + std::to_string(i));
        tv.n_dims = c.read<uint32_t>("tensor n_dims");
        if (tv.n_dims == 0 || tv.n_dims > 4) fail("tensor " + std::string(tv.name) + " has n_dims " + std::to_string(tv.n_dims));
        for (uint32_t d = 0; d < tv.n_dims; ++d) {
            const uint64_t ne = c.read<uint64_t>("tensor ne");
            if (ne == 0 || ne > (1ull << 40)) fail("tensor " + std::string(tv.name) + " has bad ne");
            tv.ne[d] = static_cast<int64_t>(ne);
        }
        const uint32_t ty = c.read<uint32_t>("tensor type");
        tv.type = static_cast<GgmlType>(ty);
        if (!ggml_type_known(tv.type)) fail("tensor " + std::string(tv.name) + " has unknown type " + std::to_string(ty));
        rel_off[static_cast<size_t>(i)] = c.read<uint64_t>("tensor offset");
        tv.nbytes = tensor_nbytes(tv.type, tv.ne);
        if (tv.nbytes == 0) fail("tensor " + std::string(tv.name) + ": ne[0] not a multiple of the block size");
        if (!tensor_index_.try_emplace(tv.name, static_cast<uint32_t>(i)).second)
            fail("duplicate tensor name " + std::string(tv.name));
    }

    header_bytes_ = c.pos();
    data_offset_ = (header_bytes_ + alignment_ - 1) / alignment_ * alignment_;
    if (data_offset_ > map_.size()) fail("data section starts past end of file");
    const uint64_t data_size = map_.size() - data_offset_;

    for (size_t i = 0; i < tensors_.size(); ++i) {
        TensorView& tv = tensors_[i];
        const uint64_t off = rel_off[i];
        if (off % alignment_ != 0) fail("tensor " + std::string(tv.name) + " offset not aligned");
        if (off > data_size || tv.nbytes > data_size - off)
            fail("tensor " + std::string(tv.name) + " extends past end of file");
        tv.file_offset = data_offset_ + off;
        tv.data = map_.data() + tv.file_offset;
    }

    // No two tensors may overlap.
    std::vector<uint32_t> order(tensors_.size());
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(),
              [&](uint32_t a, uint32_t b) { return tensors_[a].file_offset < tensors_[b].file_offset; });
    for (size_t i = 1; i < order.size(); ++i) {
        const TensorView& p = tensors_[order[i - 1]];
        const TensorView& q = tensors_[order[i]];
        if (p.file_offset + p.nbytes > q.file_offset)
            fail("tensors " + std::string(p.name) + " and " + std::string(q.name) + " overlap");
    }
}

const TensorView* GgufFile::find_tensor(std::string_view name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

std::optional<size_t> GgufFile::tensor_index(std::string_view name) const {
    auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) return std::nullopt;
    return it->second;
}

const GgufKV* GgufFile::find_kv(std::string_view key) const {
    auto it = kv_index_.find(key);
    return it == kv_index_.end() ? nullptr : &kvs_[it->second];
}

namespace {
template <class T>
std::optional<T> get_scalar(const GgufKV* kv, GgufValueType want) {
    if (!kv || kv->type != want) return std::nullopt;
    T v;
    std::memcpy(&v, kv->value, sizeof(T));
    return v;
}
}  // namespace

std::optional<uint32_t> GgufFile::get_u32(std::string_view k) const { return get_scalar<uint32_t>(find_kv(k), GgufValueType::U32); }
std::optional<uint64_t> GgufFile::get_u64(std::string_view k) const { return get_scalar<uint64_t>(find_kv(k), GgufValueType::U64); }
std::optional<int32_t>  GgufFile::get_i32(std::string_view k) const { return get_scalar<int32_t>(find_kv(k), GgufValueType::I32); }
std::optional<float>    GgufFile::get_f32(std::string_view k) const { return get_scalar<float>(find_kv(k), GgufValueType::F32); }

std::optional<bool> GgufFile::get_bool(std::string_view k) const {
    auto v = get_scalar<uint8_t>(find_kv(k), GgufValueType::BOOL);
    if (!v) return std::nullopt;
    return *v != 0;
}

std::optional<std::string_view> GgufFile::get_str(std::string_view k) const {
    const GgufKV* kv = find_kv(k);
    if (!kv || kv->type != GgufValueType::STRING) return std::nullopt;
    uint64_t n;
    std::memcpy(&n, kv->value, 8);
    return std::string_view(reinterpret_cast<const char*>(kv->value + 8), static_cast<size_t>(n));
}

template <class T>
bool GgufFile::get_arr(std::string_view key, T* out, uint64_t n) const {
    const GgufKV* kv = find_kv(key);
    if (!kv || kv->type != GgufValueType::ARRAY || kv->arr_n != n) return false;
    const uint64_t es = scalar_size(kv->arr_type);
    if (es == 0) return false;
    for (uint64_t i = 0; i < n; ++i)
        if (!load_numeric(kv->arr_type, kv->value + i * es, out[i])) return false;
    return true;
}

template bool GgufFile::get_arr<bool>(std::string_view, bool*, uint64_t) const;
template bool GgufFile::get_arr<int32_t>(std::string_view, int32_t*, uint64_t) const;
template bool GgufFile::get_arr<uint32_t>(std::string_view, uint32_t*, uint64_t) const;
template bool GgufFile::get_arr<uint64_t>(std::string_view, uint64_t*, uint64_t) const;
template bool GgufFile::get_arr<float>(std::string_view, float*, uint64_t) const;

std::optional<std::string_view> GgufFile::get_arr_str(std::string_view key, uint64_t i) const {
    const GgufKV* kv = find_kv(key);
    if (!kv || kv->type != GgufValueType::ARRAY || kv->arr_type != GgufValueType::STRING || i >= kv->arr_n)
        return std::nullopt;
    const uint8_t* p = kv->value;  // already bounds-validated during parse
    for (uint64_t j = 0;; ++j) {
        uint64_t n;
        std::memcpy(&n, p, 8);
        if (j == i) return std::string_view(reinterpret_cast<const char*>(p + 8), static_cast<size_t>(n));
        p += 8 + n;
    }
}

// ---------------------------------------------------------------------------
// Hyper-parameters
// ---------------------------------------------------------------------------

ModelHParams read_hparams(const GgufFile& g) {
    ModelHParams hp;
    std::string errs;
    auto err = [&](const std::string& m) { errs += "\n  " + m; };

    const std::string P = "qwen4exp.";
    if (auto a = g.get_str("general.architecture"); !a || *a != "qwen4exp")
        err("general.architecture != qwen4exp");

    auto u32 = [&](const std::string& key, uint32_t& dst, int64_t expect) {
        auto v = g.get_u32(key);
        if (!v) { err("missing UINT32 " + key); return; }
        dst = *v;
        if (expect >= 0 && static_cast<int64_t>(*v) != expect)
            err(key + " = " + std::to_string(*v) + ", expected " + std::to_string(expect));
    };
    auto f32 = [&](const std::string& key, float& dst, float expect) {
        auto v = g.get_f32(key);
        if (!v) { err("missing FLOAT32 " + key); return; }
        dst = *v;
        if (std::fabs(*v - expect) > 1e-6f * std::fabs(expect))
            err(key + " = " + std::to_string(*v) + ", expected " + std::to_string(expect));
    };

    u32(P + "block_count", hp.n_layer, cfg::N_LAYERS);
    u32(P + "embedding_length", hp.n_embd, cfg::N_EMBD);
    u32(P + "context_length", hp.n_ctx_train, cfg::N_CTX_TRAIN);
    u32(P + "attention.head_count", hp.n_head, cfg::N_HEADS);
    u32(P + "attention.head_count_kv", hp.n_head_kv, cfg::N_KV_HEADS);
    u32(P + "attention.key_length", hp.head_dim_k, cfg::HEAD_DIM);
    u32(P + "attention.value_length", hp.head_dim_v, cfg::HEAD_DIM);
    f32(P + "attention.layer_norm_rms_epsilon", hp.rms_eps, cfg::RMS_EPS);
    f32(P + "rope.freq_base", hp.rope_theta, cfg::ROPE_THETA);
    u32(P + "rope.dimension_count", hp.rope_dims, cfg::ROPE_DIMS);
    if (!g.get_arr(P + "rope.dimension_sections", hp.rope_sections.data(), 4)) err("bad rope.dimension_sections");
    for (int i = 0; i < 4; ++i)
        if (hp.rope_sections[i] != cfg::ROPE_SECTIONS[i]) err("rope.dimension_sections mismatch");

    u32(P + "expert_count", hp.n_expert, cfg::N_EXPERTS);
    u32(P + "expert_used_count", hp.n_expert_used, cfg::N_EXPERTS_USED);
    u32(P + "expert_feed_forward_length", hp.ffn_exp, cfg::FFN_EXP);
    u32(P + "expert_shared_feed_forward_length", hp.ffn_shexp, cfg::FFN_SHEXP);
    u32(P + "hyper_connection.count", hp.hc_mult, cfg::HC_MULT);
    u32(P + "hyper_connection.low_rank", hp.hc_low_rank, cfg::HC_LOW_RANK);

    u32(P + "ssm.conv_kernel", hp.ssm_conv, cfg::GDN_CONV);
    u32(P + "ssm.state_size", hp.ssm_state, cfg::GDN_STATE);
    u32(P + "ssm.group_count", hp.ssm_group, cfg::GDN_K_HEADS);
    u32(P + "ssm.time_step_rank", hp.ssm_dt_rank, cfg::GDN_V_HEADS);
    u32(P + "ssm.inner_size", hp.ssm_inner, cfg::GDN_INNER);

    u32(P + "full_attention_interval", hp.full_attn_interval, cfg::FULL_ATTN_INTERVAL);
    if (!g.get_arr(P + "attention.recurrent_layers", hp.recurrent.data(), cfg::N_LAYERS)) err("bad attention.recurrent_layers");
    if (!g.get_arr(P + "attention.compress_ratios", hp.compress.data(), cfg::N_LAYERS)) err("bad attention.compress_ratios");
    for (int il = 0; il < cfg::N_LAYERS; ++il) {
        const bool full = cfg::is_full_attn_layer(il);
        if (hp.recurrent[il] == full) err("recurrent_layers[" + std::to_string(il) + "] disagrees with schedule");
        if (hp.compress[il] != (full ? static_cast<uint32_t>(cfg::QSA_COMPRESS) : 0u))
            err("compress_ratios[" + std::to_string(il) + "] mismatch");
    }
    u32(P + "attention.indexer.head_count", hp.idx_heads, cfg::QSA_IDX_HEADS);
    u32(P + "attention.indexer.key_length", hp.idx_dim, cfg::QSA_IDX_DIM);
    u32(P + "attention.indexer.top_k", hp.idx_top_k, cfg::QSA_TOP_K);

    uint32_t ple_layers[1] = {0};
    if (!g.get_arr(P + "ple.layers", ple_layers, 1)) err("ple.layers must be a 1-element array");
    hp.ple_layer = ple_layers[0];
    if (hp.ple_layer != static_cast<uint32_t>(cfg::PLE_LAYER)) err("ple.layers[0] mismatch");
    u32(P + "ple.ngram_size", hp.ple_ngram, cfg::PLE_NGRAM);
    u32(P + "ple.heads_per_ngram", hp.ple_heads_per_ngram, cfg::PLE_HEADS_PER_NGRAM);
    u32(P + "ple.conv_kernel", hp.ple_conv, cfg::PLE_CONV);
    u32(P + "ple.eos_token_id", hp.ple_eos_token, cfg::PLE_EOS_TOKEN);
    u32(P + "ple.image_token_id", hp.ple_image_token, cfg::PLE_IMAGE_TOKEN);
    u32(P + "embedding_length_per_layer_input", hp.ple_head_dim, cfg::PLE_HEAD_DIM);
    if (!g.get_arr(P + "ple.layer_multipliers", hp.ple_multipliers.data(), cfg::PLE_NGRAM)) err("bad ple.layer_multipliers");
    // Stored as uint64 in the file; narrowed to the uint32 the gather uses (values checked below).
    std::array<uint64_t, cfg::PLE_N_HEADS> offs{}, vocab{};
    if (!g.get_arr(P + "ple.head_offsets", offs.data(), cfg::PLE_N_HEADS)) err("bad ple.head_offsets");
    if (!g.get_arr(P + "ple.head_vocab_sizes", vocab.data(), cfg::PLE_N_HEADS)) err("bad ple.head_vocab_sizes");
    for (int h = 0; h < cfg::PLE_N_HEADS; ++h) {
        if (offs[h] > INT32_MAX || vocab[h] == 0 || vocab[h] > INT32_MAX || offs[h] + vocab[h] > INT32_MAX)
            err("ple head " + std::to_string(h) + " range overflows int32");
        hp.ple_head_offsets[h] = static_cast<uint32_t>(offs[h]);
        hp.ple_head_vocab[h] = static_cast<uint32_t>(vocab[h]);
        if (hp.ple_head_offsets[h] != cfg::PLE_HEAD_OFFSETS[h]) err("ple.head_offsets[" + std::to_string(h) + "] mismatch");
        if (hp.ple_head_vocab[h] != cfg::PLE_HEAD_VOCAB_SIZES[h]) err("ple.head_vocab_sizes[" + std::to_string(h) + "] mismatch");
    }
    for (int i = 0; i < cfg::PLE_NGRAM; ++i)
        if (hp.ple_multipliers[i] != cfg::PLE_LAYER_MULTIPLIERS[i]) err("ple.layer_multipliers[" + std::to_string(i) + "] mismatch");

    u32("prism.hadamard.block_size", hp.hadamard_block, cfg::FWHT_BLOCK);
    u32("awzeal.ptq1.group_size", hp.ptq1_group, cfg::PTQ1_GROUP);
    u32("tokenizer.ggml.eos_token_id", hp.eos_token, cfg::EOS_TOKEN);
    u32("tokenizer.ggml.padding_token_id", hp.pad_token, cfg::PAD_TOKEN);
    if (const GgufKV* tok = g.find_kv("tokenizer.ggml.tokens");
        tok && tok->type == GgufValueType::ARRAY && tok->arr_type == GgufValueType::STRING) {
        hp.n_vocab = static_cast<uint32_t>(tok->arr_n);
        if (hp.n_vocab != static_cast<uint32_t>(cfg::N_VOCAB)) err("vocab size " + std::to_string(hp.n_vocab) + " mismatch");
    } else {
        err("missing tokenizer.ggml.tokens");
    }

    if (!errs.empty()) fail("hparams do not match the Qwen4-35B-A3B specialization:" + errs);
    return hp;
}

// ---------------------------------------------------------------------------
// Typed weight binding
// ---------------------------------------------------------------------------

namespace {

struct Shape {
    uint32_t n_dims;
    int64_t ne[3];
};

struct Spec {
    const char* suffix;
    const TensorView* LayerWeights::*member;
    GgmlType t0;
    GgmlType t1;  // second allowed type (== t0 when only one is allowed)
    Shape shape;
};

constexpr int64_t E = cfg::N_EMBD;

// clang-format off
constexpr Spec kCommon[] = {
    {"hc_attn_norm.weight",        &LayerWeights::hc_attn_norm,        GgmlType::F32,  GgmlType::F32,  {1, {cfg::HC_DIM}}},
    {"hc_attn_up.weight",          &LayerWeights::hc_attn_up,          GgmlType::BF16, GgmlType::BF16, {2, {cfg::HC_LOW_RANK, cfg::HC_DIM}}},
    {"hc_attn_down_inject.weight", &LayerWeights::hc_attn_down_inject, GgmlType::BF16, GgmlType::BF16, {2, {cfg::HC_DIM, cfg::HC_INJECT}}},
    {"hc_ffn_norm.weight",         &LayerWeights::hc_ffn_norm,         GgmlType::F32,  GgmlType::F32,  {1, {cfg::HC_DIM}}},
    {"hc_ffn_up.weight",           &LayerWeights::hc_ffn_up,           GgmlType::BF16, GgmlType::BF16, {2, {cfg::HC_LOW_RANK, cfg::HC_DIM}}},
    {"hc_ffn_down_inject.weight",  &LayerWeights::hc_ffn_down_inject,  GgmlType::BF16, GgmlType::BF16, {2, {cfg::HC_DIM, cfg::HC_INJECT}}},
    {"ffn_gate_inp.weight",        &LayerWeights::ffn_gate_inp,        GgmlType::F32,  GgmlType::F32,  {2, {E, cfg::N_EXPERTS}}},
    {"ffn_gate_inp_shexp.weight",  &LayerWeights::ffn_gate_inp_shexp,  GgmlType::F32,  GgmlType::F32,  {1, {E}}},
    {"ffn_gate_shexp.weight",      &LayerWeights::ffn_gate_shexp,      GgmlType::Q4_K, GgmlType::Q4_K, {2, {E, cfg::FFN_SHEXP}}},
    {"ffn_up_shexp.weight",        &LayerWeights::ffn_up_shexp,        GgmlType::Q4_K, GgmlType::Q4_K, {2, {E, cfg::FFN_SHEXP}}},
    {"ffn_down_shexp.weight",      &LayerWeights::ffn_down_shexp,      GgmlType::Q4_K, GgmlType::Q6_K, {2, {cfg::FFN_SHEXP, E}}},
    {"ffn_gate_exps.weight",       &LayerWeights::ffn_gate_exps,       GgmlType::PTQ1_0, GgmlType::PTQ1_0, {3, {E, cfg::FFN_EXP, cfg::N_EXPERTS}}},
    {"ffn_up_exps.weight",         &LayerWeights::ffn_up_exps,         GgmlType::PTQ1_0, GgmlType::PTQ1_0, {3, {E, cfg::FFN_EXP, cfg::N_EXPERTS}}},
    {"ffn_down_exps.weight",       &LayerWeights::ffn_down_exps,       GgmlType::PTQ1_0, GgmlType::PTQ1_0, {3, {cfg::FFN_EXP, E, cfg::N_EXPERTS}}},
};
constexpr Spec kGdn[] = {
    {"attn_qkv_gate.weight",  &LayerWeights::attn_qkv_gate,  GgmlType::Q4_K, GgmlType::Q6_K, {2, {E, cfg::GDN_QKV_GATE}}},
    {"ssm_a",                 &LayerWeights::ssm_a,          GgmlType::F32,  GgmlType::F32,  {1, {cfg::GDN_V_HEADS}}},
    {"ssm_beta_alpha.weight", &LayerWeights::ssm_beta_alpha, GgmlType::BF16, GgmlType::BF16, {2, {E, cfg::GDN_BETA_ALPHA}}},
    {"ssm_conv1d.weight",     &LayerWeights::ssm_conv1d,     GgmlType::F32,  GgmlType::F32,  {2, {cfg::GDN_CONV, cfg::GDN_CONV_CH}}},
    {"ssm_dt.bias",           &LayerWeights::ssm_dt_bias,    GgmlType::F32,  GgmlType::F32,  {1, {cfg::GDN_V_HEADS}}},
    {"ssm_norm.weight",       &LayerWeights::ssm_norm,       GgmlType::F32,  GgmlType::F32,  {1, {cfg::GDN_STATE}}},
    {"ssm_out.weight",        &LayerWeights::ssm_out,        GgmlType::Q4_K, GgmlType::Q4_K, {2, {cfg::GDN_INNER, E}}},
};
constexpr Spec kQsa[] = {
    {"attn_q.weight",            &LayerWeights::attn_q,      GgmlType::Q4_K, GgmlType::Q4_K, {2, {E, cfg::ATTN_Q_OUT}}},
    {"attn_k.weight",            &LayerWeights::attn_k,      GgmlType::Q4_K, GgmlType::Q4_K, {2, {E, cfg::ATTN_KV_OUT}}},
    {"attn_v.weight",            &LayerWeights::attn_v,      GgmlType::Q4_K, GgmlType::Q6_K, {2, {E, cfg::ATTN_KV_OUT}}},
    {"attn_output.weight",       &LayerWeights::attn_output, GgmlType::Q4_K, GgmlType::Q4_K, {2, {cfg::ATTN_O_IN, E}}},
    {"attn_q_norm.weight",       &LayerWeights::attn_q_norm, GgmlType::F32,  GgmlType::F32,  {1, {cfg::HEAD_DIM}}},
    {"attn_k_norm.weight",       &LayerWeights::attn_k_norm, GgmlType::F32,  GgmlType::F32,  {1, {cfg::HEAD_DIM}}},
    {"indexer.q_proj.weight",    &LayerWeights::idx_q_proj,  GgmlType::BF16, GgmlType::BF16, {2, {E, cfg::QSA_IDX_Q_OUT}}},
    {"indexer.k_proj.weight",    &LayerWeights::idx_k_proj,  GgmlType::BF16, GgmlType::BF16, {2, {E, cfg::QSA_IDX_DIM}}},
    {"indexer.q_norm.weight",    &LayerWeights::idx_q_norm,  GgmlType::F32,  GgmlType::F32,  {1, {cfg::QSA_IDX_DIM}}},
    {"indexer.k_norm.weight",    &LayerWeights::idx_k_norm,  GgmlType::F32,  GgmlType::F32,  {1, {cfg::QSA_IDX_DIM}}},
};
constexpr Spec kPle[] = {
    {"ple_conv1d.weight",     &LayerWeights::ple_conv1d,     GgmlType::BF16, GgmlType::BF16, {2, {cfg::PLE_CONV, cfg::HC_DIM}}},
    {"ple_key.weight",        &LayerWeights::ple_key,        GgmlType::Q4_K, GgmlType::Q4_K, {2, {E, cfg::HC_DIM}}},
    {"ple_value.weight",      &LayerWeights::ple_value,      GgmlType::Q4_K, GgmlType::Q4_K, {2, {E, E}}},
    {"ple_norm_conv.weight",  &LayerWeights::ple_norm_conv,  GgmlType::F32,  GgmlType::F32,  {1, {cfg::HC_DIM}}},
    {"ple_norm_key.weight",   &LayerWeights::ple_norm_key,   GgmlType::F32,  GgmlType::F32,  {1, {cfg::HC_DIM}}},
    {"ple_norm_query.weight", &LayerWeights::ple_norm_query, GgmlType::F32,  GgmlType::F32,  {1, {cfg::HC_DIM}}},
};
// clang-format on

class Binder {
public:
    explicit Binder(const GgufFile& g) : g_(g), bound_(g.tensors().size(), 0) {}

    const TensorView* bind(std::string_view name, GgmlType t0, GgmlType t1, const Shape& s) {
        auto idx = g_.tensor_index(name);
        if (!idx) {
            err("missing tensor " + std::string(name));
            return nullptr;
        }
        const TensorView& tv = g_.tensors()[*idx];
        if (tv.type != t0 && tv.type != t1)
            err(std::string(name) + ": type " + ggml_type_name(tv.type) + " not allowed (expected " +
                ggml_type_name(t0) + (t0 != t1 ? std::string("|") + ggml_type_name(t1) : std::string()) + ")");
        bool shape_ok = tv.n_dims == s.n_dims;
        for (uint32_t d = 0; shape_ok && d < s.n_dims; ++d) shape_ok = tv.ne[d] == s.ne[d];
        if (!shape_ok) err(std::string(name) + ": shape mismatch");
        if (bound_[*idx]++) err(std::string(name) + ": bound twice");
        return &tv;
    }

    void bind_layer(LayerWeights& lw, int il, const Spec* specs, size_t n) {
        char name[96];
        for (size_t i = 0; i < n; ++i) {
            std::snprintf(name, sizeof(name), "blk.%d.%s", il, specs[i].suffix);
            lw.*(specs[i].member) = bind(name, specs[i].t0, specs[i].t1, specs[i].shape);
        }
    }

    uint32_t finish() {
        uint32_t n = 0;
        for (size_t i = 0; i < bound_.size(); ++i) {
            if (bound_[i]) ++n;
            else err("unbound tensor " + std::string(g_.tensors()[i].name));
        }
        if (!errs_.empty()) fail("Qwen4 weight binding failed:" + errs_);
        return n;
    }

private:
    void err(const std::string& m) { errs_ += "\n  " + m; }
    const GgufFile& g_;
    std::vector<uint8_t> bound_;
    std::string errs_;
};

}  // namespace

Qwen4Weights bind_qwen4_weights(const GgufFile& g) {
    Qwen4Weights w;
    Binder b(g);
    w.token_embd = b.bind("token_embd.weight", GgmlType::Q4_K, GgmlType::Q4_K, {2, {E, cfg::N_VOCAB}});
    w.per_layer_token_embd = b.bind("per_layer_token_embd.weight", GgmlType::Q5_0, GgmlType::Q5_0,
                                    {2, {cfg::PLE_HEAD_DIM, cfg::PLE_ROWS}});
    w.output_hc_norm = b.bind("output_hc_norm.weight", GgmlType::F32, GgmlType::F32, {1, {cfg::HC_DIM}});
    w.output_hc_down = b.bind("output_hc_down.weight", GgmlType::BF16, GgmlType::BF16, {2, {cfg::HC_DIM, cfg::HC_LOW_RANK}});
    w.output_hc_up = b.bind("output_hc_up.weight", GgmlType::BF16, GgmlType::BF16, {2, {cfg::HC_LOW_RANK, cfg::HC_DIM}});
    w.output = b.bind("output.weight", GgmlType::Q6_K, GgmlType::Q6_K, {2, {E, cfg::N_VOCAB}});

    for (int il = 0; il < cfg::N_LAYERS; ++il) {
        LayerWeights& lw = w.layers[il];
        lw.kind = cfg::is_full_attn_layer(il) ? LayerKind::QSA : LayerKind::GDN;
        lw.has_ple = cfg::is_ple_layer(il);
        b.bind_layer(lw, il, kCommon, std::size(kCommon));
        if (lw.kind == LayerKind::GDN) b.bind_layer(lw, il, kGdn, std::size(kGdn));
        else b.bind_layer(lw, il, kQsa, std::size(kQsa));
        if (lw.has_ple) b.bind_layer(lw, il, kPle, std::size(kPle));
    }
    w.n_bound = b.finish();
    return w;
}

}  // namespace tritfabric
