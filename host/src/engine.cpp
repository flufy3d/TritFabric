// TritFabric — WP-1.2 Qwen4-35B-A3B reference forward pass. See engine.hpp.
//
// Every step cites the llama.cpp op it reproduces (src/models/qwen4exp.cpp,
// src/llama-graph.cpp, src/llama-memory-hybrid-idx.cpp @ 104431274). Scalar code
// runs with FP contraction off (simd_avx2.hpp) to match the MSVC /fp:precise oracle.
#include "kernels/simd_avx2.hpp"

#include "tritfabric/engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>

namespace tritfabric {

namespace {

constexpr int E = cfg::N_EMBD;              // 2048
constexpr int HC = cfg::HC_MULT;            // 4
constexpr int HCD = cfg::HC_DIM;            // 8192
constexpr int LR = cfg::HC_LOW_RANK;        // 256
constexpr int INJ = cfg::HC_INJECT;         // 260
constexpr float EPS = cfg::RMS_EPS;
constexpr int NV = cfg::N_VOCAB;

// GDN
constexpr int QKVZ = cfg::GDN_QKV_GATE;     // 12288
constexpr int CONV_CH = cfg::GDN_CONV_CH;   // 8192
constexpr int GDN_D = cfg::GDN_STATE;       // 128
constexpr int GDN_HV = cfg::GDN_V_HEADS;    // 32
constexpr int GDN_HK = cfg::GDN_K_HEADS;    // 16
constexpr int GDN_INNER = cfg::GDN_INNER;   // 4096
constexpr int GDN_QK = cfg::GDN_QK_DIM;     // 2048

// QSA
constexpr int NH = cfg::N_HEADS;            // 16
constexpr int NKV = cfg::N_KV_HEADS;        // 2
constexpr int HD = cfg::HEAD_DIM;           // 256
constexpr int N_ROT = cfg::ROPE_DIMS;       // 64
constexpr int IDX_H = cfg::QSA_IDX_HEADS;   // 4
constexpr int IDX_D = cfg::QSA_IDX_DIM;     // 128
constexpr int KPOOL = cfg::QSA_COMPRESS;    // 4
constexpr int TOPK_POOLS = cfg::QSA_TOP_K / cfg::QSA_COMPRESS;  // 512
constexpr int MAX_KV_ROWS = KPOOL * TOPK_POOLS + KPOOL - 1;     // 2051
constexpr int K_ROT = 256;                  // llama_kv_cache attn_rot: n_rot_k = 256 for head_dim 256
constexpr int V_ROT = 64;                   //                          n_rot_v = 64

// MoE
constexpr int NE = cfg::N_EXPERTS;          // 256
constexpr int NEU = cfg::N_EXPERTS_USED;    // 8
constexpr int FF = cfg::FFN_EXP;            // 512
constexpr int FWHT_B = cfg::FWHT_BLOCK;     // 512
constexpr int XQ_BLOCKS = E / QK8_0;        // 64
constexpr int AQ_BLOCKS = FF / QK8_0;       // 16
constexpr int RB_GU = 32;                   // gate/up rows per MoE work item
constexpr int RB_D = 128;                   // down rows per MoE work item

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

int kpool_pad(int n_pool) {  // llama_memory_hybrid_idx kpool_pad
    const int p = ((n_pool + 1 + 63) / 64) * 64;
    return std::max(64, p);
}

constexpr int kFaChunksPerThread = 4;  // decode FA row chunks per thread (dynamic scheduling granularity)
constexpr int kFaVBlocks = 1;          // 32-wide output blocks per decode V-pass item

// Dynamic work distribution: items are claimed in index order through one atomic counter,
// so a core slowed down by foreign load simply claims fewer items (a static split would make
// every phase wait for it). Item i's computation never depends on which thread runs it.
template <class F>
void run_dynamic(ThreadPool& pool, int n_items, F&& fn) {
    if (n_items <= 0) return;
    std::atomic<int> next{0};
    pool.run([&](int tid, int) {
        for (;;) {
            const int it = next.fetch_add(1, std::memory_order_relaxed);
            if (it >= n_items) break;
            fn(it, tid);
        }
    });
}

// Two-pass carving: pass 1 (base == nullptr) only measures.
struct Carver {
    uint8_t* base = nullptr;
    size_t off = 0;
    template <class T>
    T* take(size_t n) {
        off = (off + kCacheLine - 1) & ~(kCacheLine - 1);
        T* p = base ? reinterpret_cast<T*>(base + off) : nullptr;
        off += n * sizeof(T);
        return p;
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

Qwen4Model::Qwen4Model(const std::filesystem::path& gguf_path)
    : gguf(std::make_unique<GgufFile>(gguf_path)), hp(read_hparams(*gguf)), w(bind_qwen4_weights(*gguf)) {}

// ---------------------------------------------------------------------------
// Static buffer plan
// ---------------------------------------------------------------------------

struct Qwen4Engine::Buffers {
    int Tmax = 0, n_rows_out = 0, n_pool_pad_max = 0, max_pools = 0, n_threads = 0;

    float *emb, *ple_emb, *res, *xn, *lo_inj, *lo, *gate, *mixed, *inj_attn, *inj_ffn, *blk;
    // GDN
    float *qkvz, *ba, *g_beta, *g_gate, *conv_out, *core, *gnorm;
    // QSA
    float *qfull, *kcur, *vcur, *qrot, *kqv, *attn_gate, *idx_q, *idx_k, *scores, *hook_mask;
    int32_t *kv_rows, *kv_nrows, *tok_nv;
    // QSA exact Top-K: per-thread slice candidates, radix histograms, merge scratch
    uint32_t *tk_key, *tk_hist, *tk_scratch;
    int32_t *tk_pool, *tk_heap;
    uint64_t* tk_bits;
    int32_t* tk_cnt;
    uint8_t* tk_bad;
    uint32_t* tk_fallbacks;
    float* idx_tile;  // per-thread dequantized pooled-key tile (batched scoring)
    // GQA-8 sparse FA (decode split): scores / softmax factors per KV group, chunk maxima,
    // quantized query groups, unnormalized outputs and softmax denominators
    float *fa_s, *fa_ms, *fa_vs, *fa_mloc, *fa_thr, *fa_acc, *fa_ssum;
    uint8_t* fa_nm;
    kern::FaQGroup* fa_qg;
    // MoE
    float *router, *probs, *wts, *xrot, *eg, *eu, *act, *edown, *moe;
    int32_t *sel, *ecount, *eoff, *elist, *items;
    BlockQ8_0 *xq, *actq;
    const void** g_x;   // [n_threads][Tmax] gathered activation pointers
    float** g_y0;       // [n_threads][Tmax] gathered output pointers
    float** g_y1;
    // shared expert
    float *su, *sg, *sact, *sdown, *sgate;
    // PLE
    float *pkey, *pval, *pquery, *pgated, *pnorm, *pconv;
    // output head
    float *hxn, *hlo, *hgate, *hres_norm, *logits;
    // activation quantization scratch
    uint8_t* act_scratch;
    size_t act_scratch_bytes = 0;

    void carve(Carver& c) {
        const size_t T = static_cast<size_t>(Tmax);
        const size_t R = static_cast<size_t>(n_rows_out);
        emb = c.take<float>(T * E);
        ple_emb = c.take<float>(T * E);
        res = c.take<float>(T * HCD);
        xn = c.take<float>(T * HCD);
        lo_inj = c.take<float>(T * INJ);
        lo = c.take<float>(T * LR);
        gate = c.take<float>(T * HCD);
        mixed = c.take<float>(T * E);
        inj_attn = c.take<float>(T * HC);
        inj_ffn = c.take<float>(T * HC);
        blk = c.take<float>(T * E);

        qkvz = c.take<float>(T * QKVZ);
        ba = c.take<float>(T * 2 * GDN_HV);
        g_beta = c.take<float>(T * GDN_HV);
        g_gate = c.take<float>(T * GDN_HV);
        conv_out = c.take<float>(T * CONV_CH);
        core = c.take<float>(T * GDN_INNER);
        gnorm = c.take<float>(T * GDN_INNER);

        qfull = c.take<float>(T * cfg::ATTN_Q_OUT);
        kcur = c.take<float>(T * cfg::ATTN_KV_OUT);
        vcur = c.take<float>(T * cfg::ATTN_KV_OUT);
        qrot = c.take<float>(T * cfg::ATTN_O_IN);
        kqv = c.take<float>(T * cfg::ATTN_O_IN);
        attn_gate = c.take<float>(T * cfg::ATTN_O_IN);
        idx_q = c.take<float>(T * cfg::QSA_IDX_Q_OUT);
        idx_k = c.take<float>(T * IDX_D);
        scores = c.take<float>(T * static_cast<size_t>(n_pool_pad_max));
        hook_mask = c.take<float>(static_cast<size_t>(max_pools) * KPOOL);
        kv_rows = c.take<int32_t>(T * MAX_KV_ROWS);
        kv_nrows = c.take<int32_t>(T);
        tok_nv = c.take<int32_t>(T);
        const size_t NTH = static_cast<size_t>(n_threads);
        const size_t MP = static_cast<size_t>(max_pools) + 16;
        tk_key = c.take<uint32_t>(NTH * MP);
        tk_pool = c.take<int32_t>(NTH * MP);
        tk_scratch = c.take<uint32_t>(NTH * MP);
        tk_hist = c.take<uint32_t>(NTH * kern::kQsaHistBins);
        tk_heap = c.take<int32_t>(NTH * (TOPK_POOLS + 16));
        tk_bits = c.take<uint64_t>(NTH * (MP / 64 + 2));
        tk_cnt = c.take<int32_t>(NTH);
        tk_bad = c.take<uint8_t>(NTH);
        tk_fallbacks = c.take<uint32_t>(NTH);
        idx_tile = c.take<float>(NTH * kern::kQsaScoreTile * IDX_D);
        const size_t FR = static_cast<size_t>(MAX_KV_ROWS + 1) * kern::kFaGqa;
        fa_s = c.take<float>(NKV * FR);
        fa_ms = c.take<float>(NKV * FR);
        fa_vs = c.take<float>(NKV * FR);
        fa_nm = c.take<uint8_t>(static_cast<size_t>(NKV) * (MAX_KV_ROWS + 1));
        fa_mloc = c.take<float>(static_cast<size_t>(NKV) * kFaChunksPerThread * NTH * kern::kFaGqa);
        fa_thr = c.take<float>(NTH * kern::kFaThreadFloats);
        fa_acc = c.take<float>(static_cast<size_t>(NKV) * kern::kFaGqa * HD);
        fa_ssum = c.take<float>(static_cast<size_t>(NKV) * kern::kFaGqa);
        fa_qg = c.take<kern::FaQGroup>(NKV);

        router = c.take<float>(T * NE);
        probs = c.take<float>(T * NE);
        wts = c.take<float>(T * NEU);
        xrot = c.take<float>(T * E);
        eg = c.take<float>(T * NEU * FF);
        eu = c.take<float>(T * NEU * FF);
        act = c.take<float>(T * NEU * FF);
        edown = c.take<float>(T * NEU * E);
        moe = c.take<float>(T * E);
        sel = c.take<int32_t>(T * NEU);
        ecount = c.take<int32_t>(NE);
        eoff = c.take<int32_t>(NE + 1);
        elist = c.take<int32_t>(T * NEU);
        items = c.take<int32_t>(static_cast<size_t>(NE) * (E / RB_D + 1));
        xq = c.take<BlockQ8_0>(T * XQ_BLOCKS);
        actq = c.take<BlockQ8_0>(T * NEU * AQ_BLOCKS);
        g_x = c.take<const void*>(static_cast<size_t>(n_threads) * T);
        g_y0 = c.take<float*>(static_cast<size_t>(n_threads) * T);
        g_y1 = c.take<float*>(static_cast<size_t>(n_threads) * T);

        su = c.take<float>(T * cfg::FFN_SHEXP);
        sg = c.take<float>(T * cfg::FFN_SHEXP);
        sact = c.take<float>(T * cfg::FFN_SHEXP);
        sdown = c.take<float>(T * E);
        sgate = c.take<float>(T);

        pkey = c.take<float>(T * HCD);
        pval = c.take<float>(T * E);
        pquery = c.take<float>(T * HCD);
        pgated = c.take<float>(T * HCD);
        pnorm = c.take<float>(T * HCD);
        pconv = c.take<float>(T * HCD);

        hxn = c.take<float>(R * HCD);
        hlo = c.take<float>(R * LR);
        hgate = c.take<float>(R * HCD);
        hres_norm = c.take<float>(R * E);
        logits = c.take<float>(R * NV);

        const size_t rows_q = std::max(T, R);
        act_scratch_bytes = rows_q * static_cast<size_t>(HCD) * 2 + 256;  // largest: BF16 rows of 8192
        act_scratch = c.take<uint8_t>(act_scratch_bytes);
    }
};

// ---------------------------------------------------------------------------
// Engine lifecycle
// ---------------------------------------------------------------------------

Qwen4Engine::Qwen4Engine(const Qwen4Model& model, const EngineOptions& opt)
    : model_(model),
      opt_(opt),
      pool_(ThreadPoolOptions{opt.n_threads, 2000, opt.pin_threads}),
      state_(opt.max_ctx),
      b_(std::make_unique<Buffers>()) {
    if (opt.max_chunk < 1 || opt.max_logit_rows < 1) throw std::invalid_argument("Qwen4Engine: bad options");
    Buffers& b = *b_;
    b.Tmax = opt.max_chunk;
    b.n_rows_out = std::max(1, opt.max_logit_rows);
    b.max_pools = opt.max_ctx / KPOOL;
    b.n_pool_pad_max = kpool_pad(b.max_pools);
    b.n_threads = pool_.n_threads();

    Carver measure;
    b.carve(measure);
    ws_ = Workspace(measure.off + 4 * kCacheLine);
    ws_.prefault();
    Carver real;
    real.base = ws_.base();
    b.carve(real);
    ws_.alloc_bytes(real.off);  // account the plan in the arena (pointers already carved)
}

Qwen4Engine::~Qwen4Engine() = default;

void Qwen4Engine::reset() { state_.clear(); }

template <class F>
void Qwen4Engine::par_tokens(int T, F&& fn) {
    if (T == 1) {
        fn(0);
        return;
    }
    pool_.parallel_for(T, [&](int64_t b, int64_t e, int) {
        for (int64_t t = b; t < e; ++t) fn(static_cast<int>(t));
    });
}

void Qwen4Engine::emit(const OracleHook* hook, const char* name, const void* data, int64_t row_elems, int64_t row_stride,
                       int n_rows, int32_t pos0, HookDType dt) const {
    if (!hook || !hook->fn) return;
    HookTensor t;
    t.name = name;
    t.data = data;
    t.row_elems = row_elems;
    t.row_stride = row_stride;
    t.n_rows = n_rows;
    t.pos0 = pos0;
    t.dtype = dt;
    hook->fn(hook->user, t);
}

// ---------------------------------------------------------------------------
// Linear seam
// ---------------------------------------------------------------------------

void Qwen4Engine::linear(const TensorView& w, const float* x, int64_t ldx, int T, float* y, int64_t ldy) {
    linear_ref(kern::weight_ref(w), x, ldx, T, y, ldy);
}

void Qwen4Engine::linear_ref(const kern::WeightRef& w, const float* x, int64_t ldx, int T, float* y, int64_t ldy) {
    if (prof_) prof_->add_bytes(static_cast<uint64_t>(w.n_out) * w.row_bytes);
    kern::KernelCtx ctx{&pool_, b_->act_scratch, b_->act_scratch_bytes};
    kern::matmul(w, x, ldx, T, y, ldy, ctx);
}

// ---------------------------------------------------------------------------
// forward
// ---------------------------------------------------------------------------

std::span<const float> Qwen4Engine::forward(std::span<const int32_t> tokens, int32_t pos0, bool compute_all_logits,
                                            const OracleHook* hook, ProfileStats* prof) {
    const int n = static_cast<int>(tokens.size());
    if (n == 0) return {};
    prof_ = nullptr;
    if (pos0 != state_.n_past())
        throw std::invalid_argument("Qwen4Engine::forward: pos0 " + std::to_string(pos0) + " != n_past " +
                                    std::to_string(state_.n_past()));
    if (pos0 + n > opt_.max_ctx) throw std::length_error("Qwen4Engine::forward: context overflow");
    if (compute_all_logits && n > opt_.max_logit_rows)
        throw std::length_error("Qwen4Engine::forward: more logit rows than max_logit_rows");
    for (int i = 0; i < n; ++i)
        if (tokens[static_cast<size_t>(i)] < 0 || tokens[static_cast<size_t>(i)] >= NV)
            throw std::out_of_range("Qwen4Engine::forward: token id out of range");

    prof_ = prof;
    const int64_t q0 = prof ? qpc_now() : 0;
    const double t0 = now_ms();
    int done = 0;
    while (done < n) {
        const int T = std::min(opt_.max_chunk, n - done);
        const bool last = done + T == n;
        int n_out = 0;
        float* lo = nullptr;
        if (compute_all_logits) {
            n_out = T;
            lo = b_->logits + static_cast<size_t>(done) * NV;
        } else if (last) {
            n_out = 1;
            lo = b_->logits;
        }
        forward_chunk(tokens.data() + done, T, pos0 + done, n_out, lo, hook);
        done += T;
    }
    timings_.total_ms = now_ms() - t0;
    timings_.n_tokens = n;
    if (prof) {
        prof->total_ticks += qpc_now() - q0;
        prof->n_steps += 1;
        prof->n_tokens += n;
    }
    prof_ = nullptr;
    return compute_all_logits ? std::span<const float>(b_->logits, static_cast<size_t>(n) * NV)
                              : std::span<const float>(b_->logits, static_cast<size_t>(NV));
}

void Qwen4Engine::forward_chunk(const int32_t* tok, int T, int32_t pos0, int n_out, float* logits_out,
                                const OracleHook* hook) {
    Buffers& b = *b_;
    const Qwen4Weights& W = model_.w;
    cur_pos0_ = pos0;
    char name[64];

    int32_t* hist = state_.tokens();
    for (int t = 0; t < T; ++t) hist[pos0 + t] = tok[t];

    // ---- token embedding: get_rows(token_embd Q4_K) -> dequantize_row_q4_K
    {
        TF_PROF(prof_, ple);
        const auto* te = static_cast<const uint8_t*>(W.token_embd->data);
        const size_t rb = static_cast<size_t>(E / QK_K) * sizeof(BlockQ4_K);
        par_tokens(T, [&](int t) {
            kern::dequant_row_q4_K(reinterpret_cast<const BlockQ4_K*>(te + static_cast<size_t>(tok[t]) * rb),
                                   b.emb + static_cast<size_t>(t) * E, E);
        });
        if (prof_) prof_->add_bytes(static_cast<uint64_t>(T) * rb);
    }
    emit(hook, "model.input_embed", b.emb, E, E, T, pos0);

    // ---- PLE n-gram rows (build_inp_ple): predecessors from the token history
    {
        TF_PROF(prof_, ple);
        par_tokens(T, [&](int t) {
            const int32_t p = pos0 + t;
            const int32_t prev1 = p >= 1 ? hist[p - 1] : -1;
            const int32_t prev2 = p >= 2 ? hist[p - 2] : -1;
            int32_t rows[cfg::PLE_N_HEADS];
            kern::ple_hash_rows(tok[t], prev1, prev2, rows);
            kern::ple_gather_rows(*W.per_layer_token_embd, rows, b.ple_emb + static_cast<size_t>(t) * E);
        });
        if (prof_)
            prof_->add_bytes(static_cast<uint64_t>(T) * cfg::PLE_N_HEADS * (cfg::PLE_HEAD_DIM / QK5_0) * sizeof(BlockQ5_0));
    }
    emit(hook, "ple_embd", b.ple_emb, E, E, T, pos0);

    // ---- hc_init: hc identical copies of the embedding
    {
        TF_PROF(prof_, hc_misc);
        par_tokens(T, [&](int t) {
            for (int s = 0; s < HC; ++s)
                std::memcpy(b.res + static_cast<size_t>(t) * HCD + s * E, b.emb + static_cast<size_t>(t) * E,
                            E * sizeof(float));
        });
    }
    emit(hook, "hc_init", b.res, HCD, HCD, T, pos0);

    for (int il = 0; il < cfg::N_LAYERS; ++il) {
        const LayerWeights& lw = W.layers[static_cast<size_t>(il)];

        if (lw.has_ple) {
            {
                TF_PROF(prof_, ple);
                ple_block(T, lw);
            }
            if (hook) {
                std::snprintf(name, sizeof(name), "ple_conv_out-%d", il);
                emit(hook, name, b.pconv, HCD, HCD, T, pos0);
            }
        }

        hc_mix(T, *lw.hc_attn_norm, *lw.hc_attn_down_inject, *lw.hc_attn_up, b.inj_attn);
        if (hook) {
            std::snprintf(name, sizeof(name), "hc_mixed-%d_0", il);
            emit(hook, name, b.mixed, E, E, T, pos0);
        }

        if (lw.kind == LayerKind::GDN) {
            gdn_layer(T, il);
            if (hook) {
                std::snprintf(name, sizeof(name), "linear_attn_out-%d", il);
                emit(hook, name, b.blk, E, E, T, pos0);
            }
        } else {
            qsa_layer(T, pos0, il, hook);
        }

        if (il == cfg::N_LAYERS - 1 && n_out < T) {
            // crop_before_nextn: everything after the last token mixer is per token, so the
            // oracle keeps only the output rows (this also selects the n_out-row kernel paths)
            if (n_out == 0) {
                state_.set_n_past(pos0 + T);
                return;
            }
            const int src = T - n_out;
            TF_PROF(prof_, hc_misc);
            std::memmove(b.res, b.res + static_cast<size_t>(src) * HCD, static_cast<size_t>(n_out) * HCD * sizeof(float));
            std::memmove(b.blk, b.blk + static_cast<size_t>(src) * E, static_cast<size_t>(n_out) * E * sizeof(float));
            std::memmove(b.inj_attn, b.inj_attn + static_cast<size_t>(src) * HC, static_cast<size_t>(n_out) * HC * sizeof(float));
            pos0 += src;
            cur_pos0_ = pos0;
            T = n_out;
        }

        hc_combine(T, b.blk, b.inj_attn);
        if (hook) {
            std::snprintf(name, sizeof(name), "hc_combine-%d_0", il);
            emit(hook, name, b.res, HCD, HCD, T, pos0);
        }

        hc_mix(T, *lw.hc_ffn_norm, *lw.hc_ffn_down_inject, *lw.hc_ffn_up, b.inj_ffn);
        if (hook) {
            std::snprintf(name, sizeof(name), "hc_mixed-%d_1", il);
            emit(hook, name, b.mixed, E, E, T, pos0);
        }

        ffn_layer(T, il, hook);

        hc_combine(T, b.blk, b.inj_ffn);
        if (hook) {
            std::snprintf(name, sizeof(name), "l_last-%d", il);
            emit(hook, name, b.res, HCD, HCD, T, pos0);
            std::snprintf(name, sizeof(name), "hc_combine-%d_1", il);
            emit(hook, name, b.res, HCD, HCD, T, pos0);
        }
    }
    emit(hook, "h_nextn", b.res, HCD, HCD, T, pos0);

    state_.set_n_past(pos0 + T);

    if (n_out > 0) {
        output_head(b.res + static_cast<size_t>(T - n_out) * HCD, n_out, logits_out);
        emit(hook, "result_norm", b.hres_norm, E, E, n_out, pos0 + T - n_out);
        emit(hook, "result_output", logits_out, NV, NV, n_out, pos0 + T - n_out);
    }
}

// ---------------------------------------------------------------------------
// Hyper-Connections (build_hc_mix / build_hc_combine)
// ---------------------------------------------------------------------------

void Qwen4Engine::hc_mix(int T, const TensorView& norm_w, const TensorView& down_inject, const TensorView& up,
                         float* inject) {
    Buffers& b = *b_;
    const float* nw = norm_w.as<float>();
    // grouped RMSNorm over each stream, gamma [n_embd, hc]
    {
        TF_PROF(prof_, hc_misc);
        par_tokens(T, [&](int t) {
            const float* r = b.res + static_cast<size_t>(t) * HCD;
            float* x = b.xn + static_cast<size_t>(t) * HCD;
            for (int s = 0; s < HC; ++s) kern::rms_norm_mul(r + s * E, nw + s * E, x + s * E, E, EPS);
        });
    }
    // one matmul for [hc_down | hc_inject], scaled by 1/hc before the split
    {
        TF_PROF(prof_, hc_gemv);
        linear(down_inject, b.xn, HCD, T, b.lo_inj, INJ);
    }
    {
        TF_PROF(prof_, hc_misc);
        par_tokens(T, [&](int t) {
            float* li = b.lo_inj + static_cast<size_t>(t) * INJ;
            for (int j = 0; j < INJ; ++j) li[j] = li[j] * (1.0f / static_cast<float>(HC));
            kern::silu_vec(li, b.lo + static_cast<size_t>(t) * LR, LR);
            for (int s = 0; s < HC; ++s) inject[t * HC + s] = li[LR + s];
        });
    }
    {
        TF_PROF(prof_, hc_gemv);
        linear(up, b.lo, LR, T, b.gate, HCD);
    }
    // fused dsv4_hc_pre_gated: mean over streams of xn * sigmoid(gate)
    {
        TF_PROF(prof_, hc_misc);
        par_tokens(T, [&](int t) {
            kern::hc_pre_gated(b.xn + static_cast<size_t>(t) * HCD, b.gate + static_cast<size_t>(t) * HCD,
                               b.mixed + static_cast<size_t>(t) * E, E, HC, 1.0f / static_cast<float>(HC));
        });
    }
}

void Qwen4Engine::hc_combine(int T, const float* blk, const float* inject) {
    Buffers& b = *b_;
    TF_PROF(prof_, hc_misc);
    par_tokens(T, [&](int t) {
        float post[HC];
        for (int s = 0; s < HC; ++s) post[s] = kern::sigmoid_scalar(inject[t * HC + s]) * 2.0f;
        float* r = b.res + static_cast<size_t>(t) * HCD;
        kern::hc_post(blk + static_cast<size_t>(t) * E, r, post, r, E, HC);
    });
}

// ---------------------------------------------------------------------------
// PLE block (build_ple, layer 1)
// ---------------------------------------------------------------------------

void Qwen4Engine::ple_block(int T, const LayerWeights& lw) {
    Buffers& b = *b_;
    linear(*lw.ple_key, b.ple_emb, E, T, b.pkey, HCD);
    linear(*lw.ple_value, b.ple_emb, E, T, b.pval, E);
    const float* nk = lw.ple_norm_key->as<float>();
    const float* nq = lw.ple_norm_query->as<float>();
    const float* nc = lw.ple_norm_conv->as<float>();
    const float inv_sqrt_e = 1.0f / std::sqrt(static_cast<float>(E));
    par_tokens(T, [&](int t) {
        float* key = b.pkey + static_cast<size_t>(t) * HCD;
        float* qry = b.pquery + static_cast<size_t>(t) * HCD;
        const float* hid = b.res + static_cast<size_t>(t) * HCD;
        const float* val = b.pval + static_cast<size_t>(t) * E;
        float* gated = b.pgated + static_cast<size_t>(t) * HCD;
        for (int s = 0; s < HC; ++s) {
            kern::rms_norm_mul(key + s * E, nk + s * E, key + s * E, E, EPS);
            kern::rms_norm_mul(hid + s * E, nq + s * E, qry + s * E, E, EPS);
        }
        for (int s = 0; s < HC; ++s) {
            // per-stream dot (sum_rows: double), 1/sqrt(n_embd), signed sqrt, sigmoid
            double sum = 0.0;
            for (int i = 0; i < E; ++i) sum += static_cast<double>(key[s * E + i] * qry[s * E + i]);
            float sv = static_cast<float>(sum);
            sv = sv * inv_sqrt_e;
            float a = std::fabs(sv);
            a = std::max(std::min(a, INFINITY), 1e-6f);
            const float mag = std::sqrt(a);
            const float sg = (sv > 0.f) ? 1.f : ((sv < 0.f) ? -1.f : 0.f);
            const float g = kern::sigmoid_scalar(sg * mag);
            for (int i = 0; i < E; ++i) gated[s * E + i] = val[i] * g;
        }
        float* pn = b.pnorm + static_cast<size_t>(t) * HCD;
        for (int s = 0; s < HC; ++s) kern::rms_norm_mul(gated + s * E, nc + s * E, pn + s * E, E, EPS);
    });
    kern::ple_dilated_conv_silu(b.pnorm, T, state_.ple_hist(), lw.ple_conv1d->as<uint16_t>(), b.pconv, HCD, &pool_);
    par_tokens(T, [&](int t) {
        float* r = b.res + static_cast<size_t>(t) * HCD;
        const float* g = b.pgated + static_cast<size_t>(t) * HCD;
        const float* c = b.pconv + static_cast<size_t>(t) * HCD;
        for (int j = 0; j < HCD; ++j) r[j] = r[j] + (g[j] + c[j]);
    });
}

// ---------------------------------------------------------------------------
// Gated DeltaNet layer (build_layer_attn_linear)
// ---------------------------------------------------------------------------

void Qwen4Engine::gdn_layer(int T, int il) {
    Buffers& b = *b_;
    const LayerWeights& lw = model_.w.layers[static_cast<size_t>(il)];
    const int g = cfg::gdn_index(il);

    {
        TF_PROF(prof_, gdn_gemv);
        linear(*lw.attn_qkv_gate, b.mixed, E, T, b.qkvz, QKVZ);
        linear(*lw.ssm_beta_alpha, b.mixed, E, T, b.ba, 2 * GDN_HV);
    }

    {
        TF_PROF(prof_, gdn_recurrence);
        if (prof_)  // f32 state and conv history: read + written once per chunk
            prof_->add_bytes(2ull * (StateCache::kGdnStateFloats + StateCache::kGdnConvFloats) * sizeof(float));
        const float* dt = lw.ssm_dt_bias->as<float>();
        const float* A = lw.ssm_a->as<float>();
        for (int t = 0; t < T; ++t) {
            const float* ba = b.ba + static_cast<size_t>(t) * 2 * GDN_HV;
            for (int h = 0; h < GDN_HV; ++h) {
                b.g_beta[t * GDN_HV + h] = kern::sigmoid_scalar(ba[h]);
                const float alpha_biased = ba[GDN_HV + h] + dt[h];
                b.g_gate[t * GDN_HV + h] = kern::softplus_scalar(alpha_biased) * A[h];
            }
        }

        kern::gdn_conv4_silu(b.qkvz, QKVZ, T, state_.gdn_conv(g), lw.ssm_conv1d->as<float>(), b.conv_out, CONV_CH,
                             &pool_);

        par_tokens(T, [&](int t) {
            float* c = b.conv_out + static_cast<size_t>(t) * CONV_CH;
            for (int h = 0; h < GDN_HK; ++h) {
                kern::gdn_l2norm(c + h * GDN_D, GDN_D, EPS);
                kern::gdn_l2norm(c + GDN_QK + h * GDN_D, GDN_D, EPS);
            }
        });

        float* S = state_.gdn_state(g);
        pool_.parallel_for(GDN_HV, [&](int64_t hb, int64_t he, int) {
            for (int64_t h = hb; h < he; ++h) {
                const int64_t hk = h % GDN_HK;  // ggml broadcast: iq1 = iv1 % neq1
                kern::gdn_recurrence_head(S + h * GDN_D * GDN_D, b.conv_out + hk * GDN_D,
                                          b.conv_out + GDN_QK + hk * GDN_D, CONV_CH, b.conv_out + 2 * GDN_QK + h * GDN_D,
                                          CONV_CH, b.g_gate + h, b.g_beta + h, GDN_HV, b.core + h * GDN_D, GDN_INNER, T);
            }
        });

        const float* nw = lw.ssm_norm->as<float>();
        par_tokens(T, [&](int t) {
            kern::gdn_gated_norm(b.core + static_cast<size_t>(t) * GDN_INNER,
                                 b.qkvz + static_cast<size_t>(t) * QKVZ + CONV_CH, nw,
                                 b.gnorm + static_cast<size_t>(t) * GDN_INNER, GDN_HV, GDN_D, EPS);
        });
    }
    {
        TF_PROF(prof_, gdn_gemv);
        linear(*lw.ssm_out, b.gnorm, GDN_INNER, T, b.blk, E);
    }
}

// ---------------------------------------------------------------------------
// QSA sparse attention layer (build_qsa_sel + build_layer_attn + build_attn_qsa)
// ---------------------------------------------------------------------------

void Qwen4Engine::qsa_layer(int T, int32_t pos0, int il, const OracleHook* hook) {
    Buffers& b = *b_;
    const LayerWeights& lw = model_.w.layers[static_cast<size_t>(il)];
    const int L = cfg::qsa_index(il);
    char name[64];

    // ---- indexer raw keys -> Q8_0 cache rows (cpy_k of [k_raw | 0])
    {
        TF_PROF(prof_, qsa_proj);
        linear(*lw.idx_k_proj, b.mixed, E, T, b.idx_k, IDX_D);
    }
    const int n_pool = (pos0 + T) / KPOOL;
    {
        TF_PROF(prof_, qsa_indexer);
        for (int t = 0; t < T; ++t)
            kern::quantize_row_q8_0(b.idx_k + static_cast<size_t>(t) * IDX_D, state_.idx_raw(L, pos0 + t), IDX_D);

        // ---- pool the blocks this chunk completes: mean of the dequantized members,
        //      RMSNorm(index_k_norm), RoPE at the first member, Q8_0 scatter
        const int p_lo = pos0 / KPOOL;
        const float* ikn = lw.idx_k_norm->as<float>();
        for (int p = p_lo; p < n_pool; ++p) {
            alignas(32) float r[IDX_D];
            alignas(32) float pooled[IDX_D];
            kern::dequant_row_q8_0(state_.idx_raw(L, p * KPOOL), pooled, IDX_D);
            for (int k = 1; k < KPOOL; ++k) {
                kern::dequant_row_q8_0(state_.idx_raw(L, p * KPOOL + k), r, IDX_D);
                for (int i = 0; i < IDX_D; ++i) pooled[i] = pooled[i] + r[i];
            }
            for (int i = 0; i < IDX_D; ++i) pooled[i] = pooled[i] * (1.0f / static_cast<float>(KPOOL));
            kern::rms_norm_mul(pooled, ikn, pooled, IDX_D, EPS);
            kern::RopeCache rc;
            kern::rope_cache_init(rc, p * KPOOL, N_ROT, cfg::ROPE_THETA);
            kern::rope_apply(pooled, 1, IDX_D, N_ROT, rc);
            kern::quantize_row_q8_0(pooled, state_.idx_pooled(L, p), IDX_D);
        }
    }

    // ---- indexer queries: RMSNorm(index_q_norm) per head, RoPE
    {
        TF_PROF(prof_, qsa_proj);
        linear(*lw.idx_q_proj, b.mixed, E, T, b.idx_q, IDX_H * IDX_D);
    }
    {
        TF_PROF(prof_, qsa_indexer);
        const float* iqn = lw.idx_q_norm->as<float>();
        par_tokens(T, [&](int t) {
            float* q = b.idx_q + static_cast<size_t>(t) * IDX_H * IDX_D;
            for (int h = 0; h < IDX_H; ++h) kern::rms_norm_mul(q + h * IDX_D, iqn, q + h * IDX_D, IDX_D, EPS);
            kern::RopeCache rc;
            kern::rope_cache_init(rc, pos0 + t, N_ROT, cfg::ROPE_THETA);
            kern::rope_apply(q, IDX_H, IDX_D, N_ROT, rc);
        });
    }

    // ---- lightning-indexer scores (zero-copy Q8_0 pooled keys) + exact Top-K -> compact kv_rows
    qsa_index_select(T, pos0, L, n_pool);
    if (hook) {
        const int t = T - 1;
        const int n_kv = pos0 + T;
        for (int c = 0; c < n_kv; ++c) b.hook_mask[c] = -INFINITY;
        const int32_t* rows = b.kv_rows + static_cast<size_t>(t) * MAX_KV_ROWS;
        for (int i = 0; i < b.kv_nrows[t]; ++i) b.hook_mask[rows[i]] = 0.0f;
        std::snprintf(name, sizeof(name), "indexer_sel-%d", il);
        emit(hook, name, b.hook_mask, n_kv, n_kv, 1, pos0 + t);
    }

    // ---- q (+ output gate, interleaved per head), k, v
    {
        TF_PROF(prof_, qsa_proj);
        linear(*lw.attn_q, b.mixed, E, T, b.qfull, cfg::ATTN_Q_OUT);
        linear(*lw.attn_k, b.mixed, E, T, b.kcur, cfg::ATTN_KV_OUT);
        linear(*lw.attn_v, b.mixed, E, T, b.vcur, cfg::ATTN_KV_OUT);
        const float* qn = lw.attn_q_norm->as<float>();
        const float* kn = lw.attn_k_norm->as<float>();
        par_tokens(T, [&](int t) {
            const int pos = pos0 + t;
            const float* qf = b.qfull + static_cast<size_t>(t) * cfg::ATTN_Q_OUT;
            float* q = b.qrot + static_cast<size_t>(t) * cfg::ATTN_O_IN;
            float* g = b.attn_gate + static_cast<size_t>(t) * cfg::ATTN_O_IN;
            float* k = b.kcur + static_cast<size_t>(t) * cfg::ATTN_KV_OUT;
            float* v = b.vcur + static_cast<size_t>(t) * cfg::ATTN_KV_OUT;
            for (int h = 0; h < NH; ++h) {
                kern::rms_norm_mul(qf + h * 2 * HD, qn, q + h * HD, HD, EPS);
                std::memcpy(g + h * HD, qf + h * 2 * HD + HD, HD * sizeof(float));
            }
            for (int h = 0; h < NKV; ++h) kern::rms_norm_mul(k + h * HD, kn, k + h * HD, HD, EPS);
            kern::RopeCache rc;
            kern::rope_cache_init(rc, pos, N_ROT, cfg::ROPE_THETA);
            kern::rope_apply(q, NH, HD, N_ROT, rc);
            kern::rope_apply(k, NKV, HD, N_ROT, rc);
            // attn_rot for the Q8_0 cache: q, k rotated by H_256; v by H_64
            kern::fwht_rows(q, cfg::ATTN_O_IN, K_ROT);
            kern::fwht_rows(k, cfg::ATTN_KV_OUT, K_ROT);
            kern::fwht_rows(v, cfg::ATTN_KV_OUT, V_ROT);
            for (int h = 0; h < NKV; ++h) {
                kern::quantize_row_q8_0(k + h * HD, state_.k_cell(L, pos) + h * StateCache::kKvBlocksPerHead, HD);
                kern::quantize_row_q8_0(v + h * HD, state_.v_cell(L, pos) + h * StateCache::kKvBlocksPerHead, HD);
            }
        });
    }

    // ---- GQA-8 sparse flash attention over the compact rows
    qsa_sparse_fa(T, L);
    if (hook) {
        std::snprintf(name, sizeof(name), "kqv_out-%d", il);
        emit(hook, name, b.kqv, cfg::ATTN_O_IN, cfg::ATTN_O_IN, T, pos0);  // rotated V basis, like the oracle
    }

    // ---- undo the V rotation, sigmoid output gate, wo
    {
        TF_PROF(prof_, qsa_proj);
        par_tokens(T, [&](int t) {
            float* o = b.kqv + static_cast<size_t>(t) * cfg::ATTN_O_IN;
            kern::fwht_rows(o, cfg::ATTN_O_IN, V_ROT);
            const float* g = b.attn_gate + static_cast<size_t>(t) * cfg::ATTN_O_IN;
            for (int i = 0; i < cfg::ATTN_O_IN; ++i) o[i] = o[i] * kern::sigmoid_scalar(g[i]);
        });
        linear(*lw.attn_output, b.kqv, cfg::ATTN_O_IN, T, b.blk, E);
    }
}

// ---------------------------------------------------------------------------
// QSA indexer scoring + exact Top-K (WP-1.3a)
// ---------------------------------------------------------------------------
//
// Decode (T < n_threads): per token, all cores score the valid pools straight from the Q8_0
// pooled-key cache (dynamic chunks), then each thread extracts the local Top-K candidates of
// one contiguous slice and the caller merges the slices (kern::qsa_topk_merge). Prefill
// (T >= n_threads): each thread owns whole tokens, scoring them with tile-shared dequantization
// and running the same exact selection over a single slice. Both paths emit the identical row
// set as the oracle's partial_sort, which is replayed exactly (kern::qsa_topk_replay) whenever
// a tie straddles the boundary or a score is NaN.

void Qwen4Engine::qsa_index_select(int T, int32_t pos0, int L, int n_pool) {
    Buffers& b = *b_;
    const int n_pool_pad = kpool_pad(n_pool);
    const int n_top = std::min(n_pool_pad, TOPK_POOLS);
    const float w_idx = 1.0f / std::sqrt(static_cast<float>(IDX_D));
    const BlockQ8_0* pooled = state_.idx_pooled(L, 0);
    const int nth = pool_.n_threads();
    const size_t ld = static_cast<size_t>(b.n_pool_pad_max);
    const size_t MP = static_cast<size_t>(b.max_pools) + 16;
    for (int t = 0; t < T; ++t) b.tok_nv[t] = std::min(n_pool, (pos0 + t + 1) / KPOOL);
    for (int i = 0; i < nth; ++i) b.tk_fallbacks[i] = 0;

    // Selection of token t once the slices are known. merge(): the candidate merge of the fast
    // path (returns -1 when a tie straddles the boundary). Otherwise the oracle's partial_sort
    // is replayed exactly (kern::qsa_topk_replay), which also covers NaN scores.
    auto finish = [&](int t, int tid, bool bad, auto&& merge) {
        const int nv = b.tok_nv[t];
        const int pos = pos0 + t;
        const float* sc = b.scores + static_cast<size_t>(t) * ld;
        int32_t* rows = b.kv_rows + static_cast<size_t>(t) * MAX_KV_ROWS;
        if (nv <= n_top) return bad ? kern::qsa_rows_valid(sc, nv, pos, KPOOL, rows) : kern::qsa_rows_all(nv, pos, KPOOL, rows);
        if (!bad) {
            const int n = merge();
            if (n >= 0) return n;
        }
        b.tk_fallbacks[tid] += 1;
        return kern::qsa_topk_replay(sc, nv, n_top, pos, KPOOL, bad, b.tk_heap + static_cast<size_t>(tid) * (TOPK_POOLS + 16),
                                     b.tk_bits + static_cast<size_t>(tid) * (MP / 64 + 2), rows);
    };

    if (T >= nth) {
        {
            TF_PROF(prof_, qsa_indexer);
            pool_.parallel_for(T, [&](int64_t tb, int64_t te, int tid) {
                if (tb < te)
                    kern::qsa_score_pools_q8_batch(b.idx_q + tb * IDX_H * IDX_D, IDX_H * IDX_D, static_cast<int>(te - tb),
                                                   b.tok_nv + tb, pooled, w_idx, b.scores + static_cast<size_t>(tb) * ld, ld,
                                                   b.idx_tile + static_cast<size_t>(tid) * kern::kQsaScoreTile * IDX_D);
            });
        }
        TF_PROF(prof_, qsa_topk);
        pool_.parallel_for(T, [&](int64_t tb, int64_t te, int tid) {
            uint32_t* key = b.tk_key + tid * MP;
            int32_t* pp = b.tk_pool + tid * MP;
            uint32_t* hist = b.tk_hist + static_cast<size_t>(tid) * kern::kQsaHistBins;
            for (int64_t ti = tb; ti < te; ++ti) {
                const int t = static_cast<int>(ti);
                const int nv = b.tok_nv[t];
                bool bad = false;
                const int cnt = kern::qsa_topk_slice(b.scores + static_cast<size_t>(t) * ld, 0, nv, n_top, hist, key, pp, &bad);
                b.kv_nrows[t] = finish(t, tid, bad, [&] {
                    const uint32_t* kk = key;
                    const int32_t* kp = pp;
                    return kern::qsa_topk_merge(&kk, &kp, &cnt, 1, n_top, pos0 + t, KPOOL, hist, b.tk_scratch + tid * MP,
                                                b.kv_rows + static_cast<size_t>(t) * MAX_KV_ROWS);
                });
            }
        });
    } else {
        for (int t = 0; t < T; ++t) {
            const int nv = b.tok_nv[t];
            const int pos = pos0 + t;
            float* sc = b.scores + static_cast<size_t>(t) * ld;
            const float* qt = b.idx_q + static_cast<size_t>(t) * IDX_H * IDX_D;
            if (nv > 0) {
                TF_PROF(prof_, qsa_indexer);
                const int chunk = std::max(64, (nv + 4 * nth - 1) / (4 * nth));  // ~4 dynamic chunks per thread
                run_dynamic(pool_, (nv + chunk - 1) / chunk, [&](int c, int) {
                    kern::qsa_score_pools_q8(qt, pooled, c * chunk, std::min(nv, (c + 1) * chunk), w_idx, sc);
                });
            }
            TF_PROF(prof_, qsa_topk);
            constexpr int kMaxSlices = 64;
            const int ns = std::min(nth, kMaxSlices);  // one contiguous slice per active thread
            if (nv > 0)
                pool_.parallel_for(
                    nv,
                    [&](int64_t pb, int64_t pe, int tid) {
                        bool bad = false;
                        b.tk_cnt[tid] = kern::qsa_topk_slice(sc, static_cast<int>(pb), static_cast<int>(pe), n_top,
                                                             b.tk_hist + static_cast<size_t>(tid) * kern::kQsaHistBins,
                                                             b.tk_key + tid * MP, b.tk_pool + tid * MP, &bad);
                        b.tk_bad[tid] = bad ? 1 : 0;
                    },
                    ns);
            bool bad = false;
            for (int i = 0; nv > 0 && i < ns; ++i) bad = bad || b.tk_bad[i] != 0;
            b.kv_nrows[t] = finish(t, 0, bad, [&] {
                const uint32_t* keys[kMaxSlices];
                const int32_t* pools[kMaxSlices];
                for (int i = 0; i < ns; ++i) {
                    keys[i] = b.tk_key + i * MP;
                    pools[i] = b.tk_pool + i * MP;
                }
                return kern::qsa_topk_merge(keys, pools, b.tk_cnt, ns, n_top, pos, KPOOL, b.tk_hist, b.tk_scratch,
                                            b.kv_rows + static_cast<size_t>(t) * MAX_KV_ROWS);
            });
        }
    }
    if (prof_) {
        uint64_t scored = 0;
        for (int t = 0; t < T; ++t) scored += static_cast<uint64_t>(b.tok_nv[t]);
        // pooled keys are streamed once per token on the decode path, once per chunk when batched
        const uint64_t streamed = T >= nth ? static_cast<uint64_t>(n_pool) : scored;
        prof_->bytes[static_cast<int>(ProfOp::qsa_indexer)] += streamed * StateCache::kIdxBlocks * sizeof(BlockQ8_0);
        prof_->qsa_pools_scored += scored;
        prof_->qsa_selects += static_cast<uint64_t>(T);
        for (int i = 0; i < nth; ++i) prof_->qsa_topk_fallbacks += b.tk_fallbacks[i];
    }
}

// ---------------------------------------------------------------------------
// GQA-8 compact-row Q8_0 sparse flash attention (WP-1.3a)
// ---------------------------------------------------------------------------
//
// T >= 3: one (token, KV group) per work item, each running the row-tiled single-thread
// kernel. Decode (T <= 2): per token three exact phases, all dynamically scheduled:
//   A  K pass over CA row chunks per KV group (8 heads per K row load) + chunk running max;
//   B  online-softmax factors over the same chunks, chunk c seeded with the exact max fold
//      of chunks < c (the oracle's running max at that row);
//   C  2 items replaying the S recurrence + 16 V items (KV group x 32-wide output block),
//      each output element keeping its own sequential scale/FMA chain;
// then the 2 x 8 x 256 outputs are normalized. Every head runs the oracle's one_chunk
// sequence bit for bit.

void Qwen4Engine::qsa_sparse_fa(int T, int L) {
    Buffers& b = *b_;
    TF_PROF(prof_, qsa_fa);
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(HD));
    const BlockQ8_0* k0 = state_.k_cell(L, 0);
    const BlockQ8_0* v0 = state_.v_cell(L, 0);
    constexpr size_t CS = StateCache::kKvBlocksPerCell;
    constexpr int GB = StateCache::kKvBlocksPerHead;  // blocks per KV head inside a cell
    constexpr int GQ = kern::kFaGqa * HD;              // floats of one KV group's 8 query heads
    constexpr int G8 = kern::kFaGqa;
    const int nth = pool_.n_threads();

    if (2 * T >= nth) {
        run_dynamic(pool_, T * NKV, [&](int i, int tid) {
            const int t = i / NKV;
            const int g = i % NKV;
            kern::fa_q8_sparse_gqa8(b.qrot + static_cast<size_t>(t) * cfg::ATTN_O_IN + g * GQ, k0 + g * GB, v0 + g * GB, CS,
                                    b.kv_rows + static_cast<size_t>(t) * MAX_KV_ROWS, b.kv_nrows[t], kq_scale,
                                    b.kqv + static_cast<size_t>(t) * cfg::ATTN_O_IN + g * GQ,
                                    b.fa_thr + static_cast<size_t>(tid) * kern::kFaThreadFloats);
        });
    } else {
        const int CA = kFaChunksPerThread * std::max(1, (nth + 1) / 2);  // row chunks per KV group
        const size_t FR = static_cast<size_t>(MAX_KV_ROWS + 1) * G8;
        const size_t NR = static_cast<size_t>(MAX_KV_ROWS + 1);
        for (int t = 0; t < T; ++t) {
            const int n = b.kv_nrows[t];
            const int32_t* rows = b.kv_rows + static_cast<size_t>(t) * MAX_KV_ROWS;
            const float* q = b.qrot + static_cast<size_t>(t) * cfg::ATTN_O_IN;
            float* out = b.kqv + static_cast<size_t>(t) * cfg::ATTN_O_IN;
            for (int g = 0; g < NKV; ++g) kern::fa_prepare_q(q + g * GQ, b.fa_qg[g]);
            auto chunk = [n, CA](int c, int& r0, int& r1) {
                r0 = static_cast<int>(static_cast<int64_t>(n) * c / CA);
                r1 = static_cast<int>(static_cast<int64_t>(n) * (c + 1) / CA);
            };
            // phase A
            run_dynamic(pool_, NKV * CA, [&](int i, int) {
                const int g = i / CA;
                const int c = i % CA;
                int r0, r1;
                chunk(c, r0, r1);
                float* s = b.fa_s + g * FR + static_cast<size_t>(r0) * G8;
                kern::fa_kdots_gqa8(k0 + g * GB, CS, rows + r0, r1 - r0, b.fa_qg[g], kq_scale, s, v0 + g * GB);
                float* m = b.fa_mloc + (static_cast<size_t>(g) * CA + c) * G8;
                for (int h = 0; h < G8; ++h) m[h] = -INFINITY;
                kern::fa_rowmax_gqa8(s, r1 - r0, m);
            });
            // phase B
            run_dynamic(pool_, NKV * CA, [&](int i, int) {
                const int g = i / CA;
                const int c = i % CA;
                int r0, r1;
                chunk(c, r0, r1);
                alignas(32) float m8[G8];
                for (int h = 0; h < G8; ++h) m8[h] = -INFINITY;
                kern::fa_rowmax_gqa8(b.fa_mloc + static_cast<size_t>(g) * CA * G8, c, m8);
                const size_t o = g * FR + static_cast<size_t>(r0) * G8;
                kern::fa_softmax_gqa8(b.fa_s + o, r1 - r0, m8, b.fa_ms + o, b.fa_vs + o, b.fa_nm + g * NR + r0);
            });
            // phase C: items [0, NKV) replay S, the rest accumulate kFaVBlocks output blocks each
            constexpr int VI = kern::kFaBlocks / kFaVBlocks;  // V items per KV group
            run_dynamic(pool_, NKV + NKV * VI, [&](int i, int tid) {
                if (i < NKV) {
                    float* s8 = b.fa_ssum + static_cast<size_t>(i) * G8;
                    for (int h = 0; h < G8; ++h) s8[h] = 0.0f;
                    kern::fa_ssum_gqa8(b.fa_ms + i * FR, b.fa_vs + i * FR, n, s8);
                    return;
                }
                const int g = (i - NKV) / VI;
                const int bb0 = ((i - NKV) % VI) * kFaVBlocks;
                float* acc = b.fa_acc + static_cast<size_t>(g) * GQ;
                for (int h = 0; h < G8; ++h) std::memset(acc + h * HD + bb0 * QK8_0, 0, sizeof(float) * kFaVBlocks * QK8_0);
                kern::fa_vaccum_gqa8(v0 + g * GB, CS, rows, n, b.fa_ms + g * FR, b.fa_vs + g * FR, b.fa_nm + g * NR, bb0,
                                     bb0 + kFaVBlocks, acc, nullptr,
                                     b.fa_thr + static_cast<size_t>(tid) * kern::kFaThreadFloats + G8 * HD);
            });
            for (int g = 0; g < NKV; ++g)
                kern::fa_finish_gqa8(b.fa_acc + static_cast<size_t>(g) * GQ, b.fa_ssum + static_cast<size_t>(g) * G8, 0,
                                     kern::kFaBlocks, out + g * GQ, HD);
        }
    }
    if (prof_) {
        uint64_t rows = 0;
        for (int t = 0; t < T; ++t) rows += static_cast<uint64_t>(b.kv_nrows[t]);
        prof_->qsa_rows += rows;
        // every kept cell: K and V rows (272 B each) of both KV heads, each read once
        prof_->add_bytes(rows * 2ull * NKV * StateCache::kKvBlocksPerHead * sizeof(BlockQ8_0));
    }
}

// ---------------------------------------------------------------------------
// MoE + shared expert (build_layer_ffn / build_moe_ffn / build_ffn)
// ---------------------------------------------------------------------------

void Qwen4Engine::ffn_layer(int T, int il, const OracleHook* hook) {
    Buffers& b = *b_;
    const LayerWeights& lw = model_.w.layers[static_cast<size_t>(il)];
    char name[64];

    // ---- router: softmax over 256 logits, argsort top-8, normalize (clamp 2^-14)
    {
    TF_PROF(prof_, router);
    linear(*lw.ffn_gate_inp, b.mixed, E, T, b.router, NE);
    par_tokens(T, [&](int t) {
        const float* lg = b.router + static_cast<size_t>(t) * NE;
        float* pr = b.probs + static_cast<size_t>(t) * NE;
        kern::softmax_vec(lg, pr, NE);
        int32_t idx[NE];
        std::iota(idx, idx + NE, 0);
        std::sort(idx, idx + NE, [pr](int32_t a, int32_t c) { return pr[a] > pr[c]; });
        int32_t* s = b.sel + static_cast<size_t>(t) * NEU;
        float* w = b.wts + static_cast<size_t>(t) * NEU;
        double sum = 0.0;
        for (int k = 0; k < NEU; ++k) {
            s[k] = idx[k];
            w[k] = pr[idx[k]];
            sum += static_cast<double>(w[k]);
        }
        float fs = static_cast<float>(sum);
        fs = std::max(std::min(fs, INFINITY), 6.103515625e-5f);
        for (int k = 0; k < NEU; ++k) w[k] = w[k] / fs;
    });
    }
    if (hook) {
        std::snprintf(name, sizeof(name), "ffn_moe_topk-%d", il);
        emit(hook, name, b.sel, NEU, NEU, T, cur_pos0_, HookDType::I32);
        std::snprintf(name, sizeof(name), "ffn_moe_weights_norm-%d", il);
        emit(hook, name, b.wts, NEU, NEU, T, cur_pos0_);
    }

    {
    TF_PROF(prof_, moe_ptq1);
    // ---- expert input: implicit Hadamard (FWHT-512 blocks) then Q8_0
    par_tokens(T, [&](int t) {
        float* xr = b.xrot + static_cast<size_t>(t) * E;
        std::memcpy(xr, b.mixed + static_cast<size_t>(t) * E, E * sizeof(float));
        kern::fwht_rows(xr, E, FWHT_B);
        kern::quantize_row_q8_0(xr, b.xq + static_cast<size_t>(t) * XQ_BLOCKS, E);
    });

    // ---- group (token, slot) pairs by expert, token order within an expert
    std::memset(b.ecount, 0, NE * sizeof(int32_t));
    for (int i = 0; i < T * NEU; ++i) b.ecount[b.sel[i]]++;
    b.eoff[0] = 0;
    for (int e = 0; e < NE; ++e) b.eoff[e + 1] = b.eoff[e] + b.ecount[e];
    {
        int32_t fill[NE];
        std::memcpy(fill, b.eoff, NE * sizeof(int32_t));
        for (int i = 0; i < T * NEU; ++i) b.elist[fill[b.sel[i]]++] = i;  // i = t*8 + k
    }
    if (prof_) {  // every routed expert's gate, up and down slices are streamed once per chunk
        const kern::WeightRef g0 = kern::expert_ref(*lw.ffn_gate_exps, 0);
        const kern::WeightRef u0 = kern::expert_ref(*lw.ffn_up_exps, 0);
        const kern::WeightRef d0 = kern::expert_ref(*lw.ffn_down_exps, 0);
        const uint64_t per_expert = static_cast<uint64_t>(g0.n_out) * g0.row_bytes +
                                    static_cast<uint64_t>(u0.n_out) * u0.row_bytes +
                                    static_cast<uint64_t>(d0.n_out) * d0.row_bytes;
        uint64_t used = 0;
        for (int e = 0; e < NE; ++e) used += b.ecount[e] > 0 ? 1u : 0u;
        prof_->add_bytes(used * per_expert);
    }

    auto run_items = [&](int n_items, auto&& work) {
        std::atomic<int> next{0};
        pool_.run([&](int tid, int) {
            for (;;) {
                const int it = next.fetch_add(1, std::memory_order_relaxed);
                if (it >= n_items) break;
                work(it, tid);
            }
        });
    };

    // ---- gate + up (PTQ1_0, 32-row items)
    int n_items = 0;
    for (int e = 0; e < NE; ++e)
        if (b.ecount[e] > 0)
            for (int rb = 0; rb < FF / RB_GU; ++rb) b.items[n_items++] = e * 1024 + rb;
    run_items(n_items, [&](int it, int tid) {
        const int e = b.items[it] / 1024;
        const int rb = b.items[it] % 1024;
        const int ne = b.ecount[e];
        const int32_t* slots = b.elist + b.eoff[e];
        const void** xs = b.g_x + static_cast<size_t>(tid) * b.Tmax;
        float** yg = b.g_y0 + static_cast<size_t>(tid) * b.Tmax;
        float** yu = b.g_y1 + static_cast<size_t>(tid) * b.Tmax;
        for (int j = 0; j < ne; ++j) {
            const int slot = slots[j];
            xs[j] = b.xq + static_cast<size_t>(slot / NEU) * XQ_BLOCKS;
            yg[j] = b.eg + static_cast<size_t>(slot) * FF;
            yu[j] = b.eu + static_cast<size_t>(slot) * FF;
        }
        kern::matmul_rows_gather(kern::expert_ref(*lw.ffn_gate_exps, e), xs, yg, ne, rb * RB_GU, (rb + 1) * RB_GU);
        kern::matmul_rows_gather(kern::expert_ref(*lw.ffn_up_exps, e), xs, yu, ne, rb * RB_GU, (rb + 1) * RB_GU);
    });

    // ---- SwiGLU, implicit Hadamard on the activation, Q8_0
    pool_.parallel_for(static_cast<int64_t>(T) * NEU, [&](int64_t sb, int64_t se, int) {
        for (int64_t s = sb; s < se; ++s) {
            float* a = b.act + s * FF;
            kern::swiglu_vec(b.eg + s * FF, b.eu + s * FF, a, FF);
            kern::fwht_inplace(a, FF);
            kern::quantize_row_q8_0(a, b.actq + s * AQ_BLOCKS, FF);
        }
    });

    // ---- down (PTQ1_0, 128-row items)
    n_items = 0;
    for (int e = 0; e < NE; ++e)
        if (b.ecount[e] > 0)
            for (int rb = 0; rb < E / RB_D; ++rb) b.items[n_items++] = e * 1024 + rb;
    run_items(n_items, [&](int it, int tid) {
        const int e = b.items[it] / 1024;
        const int rb = b.items[it] % 1024;
        const int ne = b.ecount[e];
        const int32_t* slots = b.elist + b.eoff[e];
        const void** xs = b.g_x + static_cast<size_t>(tid) * b.Tmax;
        float** yd = b.g_y0 + static_cast<size_t>(tid) * b.Tmax;
        for (int j = 0; j < ne; ++j) {
            const int slot = slots[j];
            xs[j] = b.actq + static_cast<size_t>(slot) * AQ_BLOCKS;
            yd[j] = b.edown + static_cast<size_t>(slot) * E;
        }
        kern::matmul_rows_gather(kern::expert_ref(*lw.ffn_down_exps, e), xs, yd, ne, rb * RB_D, (rb + 1) * RB_D);
    });

    // ---- weight and sum the experts in router order
    par_tokens(T, [&](int t) {
        float* m = b.moe + static_cast<size_t>(t) * E;
        const float* w = b.wts + static_cast<size_t>(t) * NEU;
        const float* e0 = b.edown + static_cast<size_t>(t) * NEU * E;
        for (int i = 0; i < E; ++i) m[i] = e0[i] * w[0];
        for (int k = 1; k < NEU; ++k) {
            const float* ek = e0 + static_cast<size_t>(k) * E;
            const float wk = w[k];
            for (int i = 0; i < E; ++i) {
                const float p = ek[i] * wk;
                m[i] = m[i] + p;
            }
        }
    });
    }
    if (hook) {
        std::snprintf(name, sizeof(name), "ffn_moe_out-%d", il);
        emit(hook, name, b.moe, E, E, T, cur_pos0_);
    }

    // ---- shared expert (SiLU-gated, sigmoid shared gate)
    {
    TF_PROF(prof_, moe_shexp);
    {
        const kern::WeightRef wu = kern::weight_ref(*lw.ffn_up_shexp);
        const kern::WeightRef wg = kern::weight_ref(*lw.ffn_gate_shexp);
        if (wu.type == wg.type) {
            if (prof_)
                prof_->add_bytes(static_cast<uint64_t>(wu.n_out) * wu.row_bytes +
                                 static_cast<uint64_t>(wg.n_out) * wg.row_bytes);
            const void* xq = kern::quantize_acts(wu.type, b.mixed, E, E, T, b.act_scratch, &pool_);
            kern::matmul_preq(wu, xq, T, b.su, cfg::FFN_SHEXP, &pool_);
            kern::matmul_preq(wg, xq, T, b.sg, cfg::FFN_SHEXP, &pool_);
        } else {
            linear_ref(wu, b.mixed, E, T, b.su, cfg::FFN_SHEXP);
            linear_ref(wg, b.mixed, E, T, b.sg, cfg::FFN_SHEXP);
        }
    }
    par_tokens(T, [&](int t) {
        kern::swiglu_vec(b.sg + static_cast<size_t>(t) * cfg::FFN_SHEXP, b.su + static_cast<size_t>(t) * cfg::FFN_SHEXP,
                         b.sact + static_cast<size_t>(t) * cfg::FFN_SHEXP, cfg::FFN_SHEXP);
    });
    linear(*lw.ffn_down_shexp, b.sact, cfg::FFN_SHEXP, T, b.sdown, E);
    linear(*lw.ffn_gate_inp_shexp, b.mixed, E, T, b.sgate, 1);
    par_tokens(T, [&](int t) {
        const float g = kern::sigmoid_scalar(b.sgate[t]);
        const float* m = b.moe + static_cast<size_t>(t) * E;
        const float* d = b.sdown + static_cast<size_t>(t) * E;
        float* o = b.blk + static_cast<size_t>(t) * E;
        for (int i = 0; i < E; ++i) {
            const float sh = d[i] * g;
            o[i] = m[i] + sh;
        }
    });
    }
    if (hook) {
        std::snprintf(name, sizeof(name), "ffn_out-%d", il);
        emit(hook, name, b.blk, E, E, T, cur_pos0_);
    }
}

// ---------------------------------------------------------------------------
// Output head: the final HC mixer is the output norm, then lm_head (Q6_K)
// ---------------------------------------------------------------------------

void Qwen4Engine::output_head(const float* res_rows, int n_rows, float* logits) {
    Buffers& b = *b_;
    const Qwen4Weights& W = model_.w;
    const float* nw = W.output_hc_norm->as<float>();
    {
        TF_PROF(prof_, hc_misc);
        for (int r = 0; r < n_rows; ++r)
            for (int s = 0; s < HC; ++s)
                kern::rms_norm_mul(res_rows + static_cast<size_t>(r) * HCD + s * E, nw + s * E,
                                   b.hxn + static_cast<size_t>(r) * HCD + s * E, E, EPS);
    }
    {
        TF_PROF(prof_, hc_gemv);
        linear(*W.output_hc_down, b.hxn, HCD, n_rows, b.hlo, LR);
    }
    {
        TF_PROF(prof_, hc_misc);
        for (int r = 0; r < n_rows; ++r) {
            float* lo = b.hlo + static_cast<size_t>(r) * LR;
            for (int j = 0; j < LR; ++j) lo[j] = lo[j] * (1.0f / static_cast<float>(HC));
            kern::silu_vec(lo, lo, LR);
        }
    }
    {
        TF_PROF(prof_, hc_gemv);
        linear(*W.output_hc_up, b.hlo, LR, n_rows, b.hgate, HCD);
    }
    {
        TF_PROF(prof_, hc_misc);
        for (int r = 0; r < n_rows; ++r)
            kern::hc_pre_gated(b.hxn + static_cast<size_t>(r) * HCD, b.hgate + static_cast<size_t>(r) * HCD,
                               b.hres_norm + static_cast<size_t>(r) * E, E, HC, 1.0f / static_cast<float>(HC));
    }
    {
        TF_PROF(prof_, lm_head);
        linear(*W.output, b.hres_norm, E, n_rows, logits, NV);
    }
}

}  // namespace tritfabric
