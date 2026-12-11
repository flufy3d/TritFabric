// TritFabric — Qwen4-35B-A3B forward pass. See engine.hpp.
//
// Every step cites the llama.cpp op it reproduces (src/models/qwen4exp.cpp,
// src/llama-graph.cpp, src/llama-memory-hybrid-idx.cpp @ 104431274). Scalar code
// runs with FP contraction off (simd_avx2.hpp) to match the MSVC /fp:precise oracle.
//
// WP-1.3c: every trunk / lm_head matmul runs inside a projection group (trunk_gemm.hpp): the
// projections that read the same input are computed in ONE pool dispatch with the Xbyak trunk
// kernels, the input is quantized once per format, and per-row post-processing that only needs
// the rows a chunk produced runs as a fused epilogue of that chunk (HC pre-gating after the HC up
// GEMV, the residual combine after every block output projection, SwiGLU after the shared-expert
// gate/up). Decode GDN layers run their whole token mixer in one dispatch (kern::gdn_decode).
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

#include "tritfabric/xbyak_trunk.hpp"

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

// MoE router (the routed experts themselves run in moe::RoutedMoe, moe_ptq1.cpp)
constexpr int NE = cfg::N_EXPERTS;          // 256
constexpr int NEU = cfg::N_EXPERTS_USED;    // 8
constexpr int FS = cfg::FFN_SHEXP;          // 512

// largest inputs per activation format (Q8_K: gnorm / kqv; bf16: the HC streams)
constexpr int64_t kMaxQ8kIn = GDN_INNER;
constexpr int64_t kMaxBf16In = HCD;

// epilogue tags
constexpr int kEpiPreGated = 0;
constexpr int kEpiCombine = 1;
constexpr int kEpiSwiglu = 2;
constexpr int kEpiShexpOut = 3;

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

// WP-3.1b: starts a projection group's deferred device half from the dispatching thread (trunk::run_pre).
void kick_accel(void* backend) { static_cast<accel::AcceleratorBackend*>(backend)->kick(); }

// WP-3.3: consumer of the HC up GEMM's 6-token tiles (batched, host rows): mixed[t][r0, r1) = dsv4_hc_pre_gated of
// the tile's 4 stream slices (tile[(t - t0) * ld + s * (r1 - r0) + i]) and xn while the gate values are still in L1
// (the gate matrix itself is never written); element for element the arithmetic of hc_pre_gated_range.
struct PreGatedTile {
    const float* xn;
    float* mixed;
    float scale;
    bool fast_math;
    static void run(void* ctx, int64_t r0, int64_t r1, int t0, int t1, const float* tile, int64_t ld) {
        const PreGatedTile& p = *static_cast<const PreGatedTile*>(ctx);
        const int64_t n = r1 - r0;
        for (int t = t0; t < t1; ++t)
            kern::hc_pre_gated_strided(p.xn + static_cast<size_t>(t) * HCD + r0, E, tile + static_cast<int64_t>(t - t0) * ld, n,
                                       p.mixed + static_cast<size_t>(t) * E + r0, static_cast<int>(n), HC, p.scale, p.fast_math);
    }
};

// Out-of-line cold helper for --qsa-overlap so hot engine.cpp functions keep unchanged layout/inlining.
#if defined(__clang__) || defined(__GNUC__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
void record_qsa_pool_overlap(ProfileStats& prof, const int32_t* kv_rows, const int32_t* kv_nrows, const int32_t* tok_nv,
                             int T, int n_pool) {
    auto extract_pools = [&](int t, int32_t* dst) {
        const int32_t* rows = kv_rows + static_cast<size_t>(t) * MAX_KV_ROWS;
        const int nr = kv_nrows[t];
        const int nv = tok_nv[t];
        int m = 0;
        int32_t last = -1;
        for (int i = 0; i < nr; ++i) {
            const int32_t p = rows[i] / KPOOL;
            if (p < nv && p != last) {
                dst[m++] = p;
                last = p;
            }
        }
        return m;
    };
    std::vector<int32_t> pa(TOPK_POOLS + 8), pb(TOPK_POOLS + 8);
    int ma = 0;
    bool have_prev = false;
    for (int t = 0; t < T; ++t) {
        if (tok_nv[t] <= TOPK_POOLS) {
            have_prev = false;
            continue;
        }
        const int mb = extract_pools(t, pb.data());
        if (have_prev && ma > 0 && mb > 0) {
            int ia = 0, ib = 0, inter = 0;
            while (ia < ma && ib < mb) {
                if (pa[static_cast<size_t>(ia)] == pb[static_cast<size_t>(ib)]) {
                    ++inter;
                    ++ia;
                    ++ib;
                } else if (pa[static_cast<size_t>(ia)] < pb[static_cast<size_t>(ib)]) {
                    ++ia;
                } else {
                    ++ib;
                }
            }
            const int uni = ma + mb - inter;
            prof.qsa_jaccard_sum += static_cast<double>(inter) / static_cast<double>(uni);
            prof.qsa_jaccard_pairs += 1;
        }
        pa.swap(pb);
        ma = mb;
        have_prev = true;
    }
    const size_t nw = static_cast<size_t>((n_pool + 63) / 64);
    std::vector<uint64_t> bits(nw, 0ull);
    auto measure_win = [&](int W, uint64_t& refs_out, uint64_t& uniq_out) {
        for (int w0 = 0; w0 < T; w0 += W) {
            const int w1 = std::min(T, w0 + W);
            int sparse_toks = 0;
            for (int t = w0; t < w1; ++t) sparse_toks += (tok_nv[t] > TOPK_POOLS);
            if (sparse_toks < W) continue;
            std::fill(bits.begin(), bits.end(), 0ull);
            uint64_t refs = 0, uniq = 0;
            for (int t = w0; t < w1; ++t) {
                const int m = extract_pools(t, pa.data());
                refs += static_cast<uint64_t>(m);
                for (int i = 0; i < m; ++i) {
                    const uint32_t p = static_cast<uint32_t>(pa[static_cast<size_t>(i)]);
                    const uint64_t mask = uint64_t{1} << (p & 63u);
                    if ((bits[p >> 6] & mask) == 0ull) {
                        bits[p >> 6] |= mask;
                        ++uniq;
                    }
                }
            }
            refs_out += refs;
            uniq_out += uniq;
        }
    };
    measure_win(16, prof.qsa_w16_refs, prof.qsa_w16_uniq);
    measure_win(32, prof.qsa_w32_refs, prof.qsa_w32_uniq);
    measure_win(64, prof.qsa_w64_refs, prof.qsa_w64_uniq);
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

    float *emb, *ple_emb, *res, *xn, *lo_inj, *lo, *gate, *mixed, *inj_attn, *inj_ffn, *blk, *post;
    // GDN
    float *qkvz, *ba, *g_beta, *g_gate, *g_eg, *conv_out, *core, *gnorm;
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
    // MoE router outputs and the routed-expert sum
    float *router, *probs, *wts, *moe;
    int32_t* sel;
    // shared expert
    float *su, *sg, *sact, *sdown, *sgate, *shg;
    // PLE
    float *pkey, *pval, *pquery, *pgated, *pnorm, *pconv;
    // output head
    float *hxn, *hlo, *hgate, *hres_norm, *logits;
    // activation formats of the current projection group (trunk::prepare)
    trunk::ActStore act;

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
        post = c.take<float>(T * HC);

        qkvz = c.take<float>(T * QKVZ);
        ba = c.take<float>(T * 2 * GDN_HV);
        g_beta = c.take<float>(T * GDN_HV);
        g_gate = c.take<float>(T * GDN_HV);
        g_eg = c.take<float>(T * GDN_HV);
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
        moe = c.take<float>(T * E);
        sel = c.take<int32_t>(T * NEU);

        su = c.take<float>(T * FS);
        sg = c.take<float>(T * FS);
        sact = c.take<float>(T * FS);
        sdown = c.take<float>(T * E);
        sgate = c.take<float>(T);
        shg = c.take<float>(T);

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

        const int rows_q = static_cast<int>(std::max(T, R));
        act.q8k_bytes = trunk::act_store_q8k_bytes(rows_q, kMaxQ8kIn);
        act.q8k = c.take<uint8_t>(act.q8k_bytes);
        act.bf16_floats = trunk::act_store_bf16_floats(rows_q, kMaxBf16In);
        act.bf16 = c.take<float>(act.bf16_floats);
    }

    // WP-3.3: the same plan seen from token row t0 on (a micro-batch's view of the chunk). Per-thread scratch,
    // decode-only, output-head and activation-store buffers are shared by every view.
    Buffers shifted(int64_t t0) const {
        Buffers v = *this;
        const size_t t = static_cast<size_t>(t0);
        auto sh = [t](auto*& ptr, size_t stride) { ptr += t * stride; };
        sh(v.emb, E), sh(v.ple_emb, E), sh(v.res, HCD), sh(v.xn, HCD), sh(v.lo_inj, INJ), sh(v.lo, LR), sh(v.gate, HCD);
        sh(v.mixed, E), sh(v.inj_attn, HC), sh(v.inj_ffn, HC), sh(v.blk, E), sh(v.post, HC);
        sh(v.qkvz, QKVZ), sh(v.ba, 2 * GDN_HV), sh(v.g_beta, GDN_HV), sh(v.g_gate, GDN_HV), sh(v.g_eg, GDN_HV);
        sh(v.conv_out, CONV_CH), sh(v.core, GDN_INNER), sh(v.gnorm, GDN_INNER);
        sh(v.qfull, cfg::ATTN_Q_OUT), sh(v.kcur, cfg::ATTN_KV_OUT), sh(v.vcur, cfg::ATTN_KV_OUT), sh(v.qrot, cfg::ATTN_O_IN);
        sh(v.kqv, cfg::ATTN_O_IN), sh(v.attn_gate, cfg::ATTN_O_IN), sh(v.idx_q, cfg::QSA_IDX_Q_OUT), sh(v.idx_k, IDX_D);
        sh(v.scores, static_cast<size_t>(n_pool_pad_max)), sh(v.kv_rows, MAX_KV_ROWS), sh(v.kv_nrows, 1), sh(v.tok_nv, 1);
        sh(v.router, NE), sh(v.probs, NE), sh(v.wts, NEU), sh(v.moe, E), sh(v.sel, NEU);
        sh(v.su, FS), sh(v.sg, FS), sh(v.sact, FS), sh(v.sdown, E), sh(v.sgate, 1), sh(v.shg, 1);
        sh(v.pkey, HCD), sh(v.pval, E), sh(v.pquery, HCD), sh(v.pgated, HCD), sh(v.pnorm, HCD), sh(v.pconv, HCD);
        return v;
    }
};

// One fused projection group.
struct Qwen4Engine::Group {
    static constexpr int kMax = 16;
    trunk::Job jobs[kMax];
    int n_jobs = 0;
    accel::MatmulDescriptor dev[kMax];
    int n_dev = 0;
    struct EpiRange {
        int tag;
        int64_t rows;
    };
    EpiRange epi[4];
    int n_epi = 0;
    bool post_epi = false;  // epilogues run after the dispatch (device slices, mixed-type pairs)
};

// WP-3.3: a device stage between its begin (device half submitted as a ticket, host rows computed) and its end
// (ticket joined, epilogues over every row).
struct Qwen4Engine::Stage {
    Group g;
    uint64_t ticket = 0;
    int T = 0, il = 0;
    int n_dev = 0;  // MoE: device slots
};

// WP-1.5: everything accept() needs to rebuild the recurrent state after n_keep < B tokens of a
// verify batch — the pre-batch conv4 / PLE histories and the per-token inputs of the recurrences
// (the pre-batch GDN states themselves stay in the shadow bank).
struct Qwen4Engine::Verify {
    int Bmax = 0;
    Workspace mem;
    float* qkv = nullptr;    // [N_GDN][Bmax][CONV_CH]  q|k|v conv inputs
    float* ba = nullptr;     // [N_GDN][Bmax][2 * GDN_HV] beta|alpha logits
    float* conv0 = nullptr;  // [N_GDN][3 * CONV_CH]   conv4 histories before the batch
    float* ple0 = nullptr;   // [9 * HCD]              PLE conv history before the batch
    float* pnorm = nullptr;  // [Bmax][HCD]            PLE conv inputs
    int32_t pos0 = 0;
    int T = 0;               // pending batch size (0 = none)

    void carve(Carver& c) {
        const size_t B = static_cast<size_t>(Bmax);
        const size_t G = static_cast<size_t>(cfg::N_GDN_LAYERS);
        qkv = c.take<float>(G * B * CONV_CH);
        ba = c.take<float>(G * B * 2 * GDN_HV);
        conv0 = c.take<float>(G * StateCache::kGdnConvFloats);
        ple0 = c.take<float>(StateCache::kPleHistFloats);
        pnorm = c.take<float>(B * HCD);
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
    if (opt.max_chunk < 1 || opt.max_logit_rows < 1 || opt.max_verify < 0)
        throw std::invalid_argument("Qwen4Engine: bad options");
    if (opt.max_verify > opt.max_chunk) throw std::invalid_argument("Qwen4Engine: max_verify exceeds max_chunk");
    opt_.max_logit_rows = std::max(opt_.max_logit_rows, opt_.max_verify);
    Buffers& b = *b_;
    b.Tmax = opt.max_chunk;
    b.n_rows_out = std::max(1, opt_.max_logit_rows);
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
    bv_ = b_.get();

    for (int il = 0; il < cfg::N_LAYERS; ++il) {
        const LayerWeights& lw = model_.w.layers[static_cast<size_t>(il)];
        experts_[static_cast<size_t>(il)] = moe::expert_set(*lw.ffn_gate_exps, *lw.ffn_up_exps, *lw.ffn_down_exps);
    }
    moe_ = std::make_unique<moe::RoutedMoe>(b.Tmax, b.n_threads);

    if (opt.max_verify > 0) {
        v_ = std::make_unique<Verify>();
        v_->Bmax = opt.max_verify;
        Carver vm;
        v_->carve(vm);
        v_->mem = Workspace(vm.off + 4 * kCacheLine);
        v_->mem.prefault();
        Carver vr;
        vr.base = v_->mem.base();
        v_->carve(vr);
        v_->mem.alloc_bytes(vr.off);
        state_.enable_gdn_shadow();
    }

    // M5 seam: a device backend plans its row share of every trunk / lm_head matrix once
    if (opt.accel && !opt.accel->is_null()) {
        accel_ = opt.accel;
        register_accel_rows();
        init_moe_offload();
    }

    // Host-side lossless FOR-32 BF16 decode tables: pack every host-owned BF16 trunk slice once in parallel.
    if (opt_.host_for32) {
        struct Item {
            const TensorView* t;
            int64_t hb, he, n_in;
        };
        std::vector<Item> items;
        auto add_bf16 = [&](const TensorView* t) {
            if (!t || t->type != GgmlType::BF16 || t->n_dims < 2) return;
            const kern::WeightRef wr = kern::weight_ref(*t);
            if (!for32::supported(wr.n_in)) return;
            const accel::RowSplit sp = split_of(*t);
            if (sp.host_end > sp.host_begin) items.push_back({t, sp.host_begin, sp.host_end, wr.n_in});
        };
        const Qwen4Weights& W = model_.w;
        for (const LayerWeights& lw : W.layers) {
            for (const TensorView* t : {lw.hc_attn_down_inject, lw.hc_attn_up, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                                        lw.ffn_gate_inp, lw.ffn_gate_inp_shexp, lw.ffn_gate_shexp, lw.ffn_up_shexp,
                                        lw.ffn_down_shexp, lw.attn_qkv_gate, lw.ssm_beta_alpha, lw.ssm_out, lw.attn_q,
                                        lw.attn_k, lw.attn_v, lw.attn_output, lw.idx_q_proj, lw.idx_k_proj, lw.ple_key,
                                        lw.ple_value})
                add_bf16(t);
        }
        add_bf16(W.output_hc_down);
        add_bf16(W.output_hc_up);
        add_bf16(W.output);

        std::vector<for32::Matrix> packed(items.size());
        pool_.parallel_for(static_cast<int64_t>(items.size()), [&](int64_t b0, int64_t b1, int) {
            for (int64_t i = b0; i < b1; ++i) {
                const Item& it = items[static_cast<size_t>(i)];
                packed[static_cast<size_t>(i)] =
                    for32::pack(it.t->as<uint16_t>(), it.hb, it.he, it.n_in);
            }
        });
        for32_mats_.reserve(items.size());
        for (size_t i = 0; i < items.size(); ++i) {
            for32_bytes_ += packed[i].data.size() + packed[i].row_off.size() * sizeof(uint64_t);
            for32_mats_.emplace(items[i].t, std::move(packed[i]));
        }
    }
}

Qwen4Engine::~Qwen4Engine() = default;

void Qwen4Engine::reset() {
    state_.clear();
    if (v_) v_->T = 0;
}

bool Qwen4Engine::verify_pending() const { return v_ && v_->T != 0; }

const accel::RowSplit& Qwen4Engine::split_of(const TensorView& w) const {
    static thread_local accel::RowSplit full;
    const auto it = splits_.find(&w);
    if (it != splits_.end()) return it->second;
    const int64_t n = w.n_dims >= 2 ? w.ne[1] : 1;
    full = accel::RowSplit{0, n, n, n};
    return full;
}

const for32::Matrix* Qwen4Engine::find_for32(const TensorView& w) const {
    const auto it = for32_mats_.find(&w);
    return it == for32_mats_.end() ? nullptr : &it->second;
}

const for32::Matrix* Qwen4Engine::find_for32_rows(const TensorView& w, int64_t r0, int64_t r1) const {
    const for32::Matrix* fm = find_for32(w);
    return fm && r0 >= fm->row_base && r1 <= fm->row_base + fm->n_rows ? fm : nullptr;
}

void Qwen4Engine::register_accel_rows() {
    int32_t id = 0;
    auto reg = [&](const TensorView* t) {
        if (!t) return;
        const kern::WeightRef wr = kern::weight_ref(*t);
        const std::string name(t->name);
        const accel::RowSplit sp = accel_->plan_rows(name.c_str(), id, t->type, wr.n_out, wr.n_in);
        const bool host_first = sp.host_begin == 0 && sp.host_end == sp.dev_begin && sp.dev_end == wr.n_out;
        const bool dev_first = sp.dev_begin == 0 && sp.dev_end == sp.host_begin && sp.host_end == wr.n_out;
        if (!(host_first || dev_first) || sp.host_begin > sp.host_end || sp.dev_begin > sp.dev_end)
            throw std::invalid_argument("Qwen4Engine: backend row split of " + name + " does not tile [0, n_out)");
        const auto known = matrix_ids_.find(t);
        if (known != matrix_ids_.end() && known->second != id)
            throw std::logic_error("Qwen4Engine: matrix registry order changed (" + name + ")");
        splits_[t] = sp;
        matrix_ids_[t] = id++;
    };
    const Qwen4Weights& W = model_.w;
    for (const LayerWeights& lw : W.layers) {
        for (const TensorView* t : {lw.hc_attn_down_inject, lw.hc_attn_up, lw.hc_ffn_down_inject, lw.hc_ffn_up,
                                    lw.ffn_gate_inp, lw.ffn_gate_inp_shexp, lw.ffn_gate_shexp, lw.ffn_up_shexp,
                                    lw.ffn_down_shexp, lw.attn_qkv_gate, lw.ssm_beta_alpha, lw.ssm_out, lw.attn_q,
                                    lw.attn_k, lw.attn_v, lw.attn_output, lw.idx_q_proj, lw.idx_k_proj, lw.ple_key,
                                    lw.ple_value})
            reg(t);
    }
    reg(W.output_hc_down);
    reg(W.output_hc_up);
    reg(W.output);
    // WP-3.3: the host-only stages the micro-batch pipeline overlaps with device work (HC mixers, router + shared
    // expert) must stay host-only
    bool cap = false;
    for (const auto& kv : splits_) cap = cap || kv.second.device_owns_rows();
    for (const LayerWeights& lw : W.layers)
        for (const TensorView* t : {lw.hc_attn_down_inject, lw.hc_attn_up, lw.hc_ffn_down_inject, lw.hc_ffn_up, lw.ffn_gate_inp,
                                    lw.ffn_gate_inp_shexp, lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp})
            if (t && split_of(*t).device_owns_rows()) cap = false;
    mb_capable_ = cap;
}

void Qwen4Engine::replan_accel() {
    if (!accel_) return;
    if (verify_pending()) throw std::logic_error("Qwen4Engine::replan_accel: a verify batch is pending");
    register_accel_rows();
}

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
// Projection groups (the GEMV/GEMM seam)
// ---------------------------------------------------------------------------

trunk::Acts Qwen4Engine::prepare(const float* x, int64_t ldx, int64_t n_in, int T, unsigned need) {
    // the ubatch of every group is the current chunk (T rows, starting at its first token)
    // decode numerics (verify): every row is its own B = 1 ubatch (n_total = 1)
    // WP-3.3: batched BF16 rows are rounded inside the GEMM's activation packing (no separate T x n_in pass)
    if (T > 1 && !decode_numerics_ && (need & trunk::kNeedBF16)) need = (need & ~trunk::kNeedBF16) | trunk::kNeedBF16Lazy;
    // WP-3.3: a micro-batch's rows keep the whole chunk's ubatch semantics (n_total = chunk, t_off = its first row)
    const int n_total = decode_numerics_ ? 1 : ub_total_ > 0 ? ub_total_ : T;
    const int t_off = decode_numerics_ ? 0 : ub_off_;
    return trunk::prepare(&pool_, x, ldx, n_in, T, n_total, t_off, need, b_->act);
}

void Qwen4Engine::add_matrix(Group& g, const TensorView& w, const trunk::Acts& a, float* y, int64_t ldy, int epi_tag) {
    const kern::WeightRef wr = kern::weight_ref(w);
    int64_t hb = 0, he = wr.n_out;
    if (accel_) {
        const accel::RowSplit& sp = split_of(w);
        hb = sp.host_begin;
        he = sp.host_end;
        if (sp.device_owns_rows()) {
            accel::MatmulDescriptor& d = g.dev[g.n_dev++];
            d = accel::MatmulDescriptor{};
            d.op_type = &w == model_.w.output ? accel::OpType::kLmHead : accel::OpType::kTrunkMatmul;
            d.batch = static_cast<uint32_t>(a.T);
            d.m = sp.dev_end - sp.dev_begin;
            d.n = a.T;
            d.k = wr.n_in;
            d.row_begin = sp.dev_begin;
            d.row_end = sp.dev_end;
            d.n_total = a.n_total;
            d.t_off = a.t_off;
            d.matrix_id = matrix_ids_.at(&w);
            d.act = a.src;
            d.ld_act = a.ld_src;
            d.out = y;
            d.ld_out = ldy;
            d.type = w.type;
            d.weight_host = w.data;
            d.n_out_full = wr.n_out;
            if (epi_tag >= 0) g.post_epi = true;  // device rows arrive after wait(): epilogue after the dispatch
        }
    }
    trunk::Job j = trunk::make_job(wr, &a, y, ldy, hb, he);
    if (const for32::Matrix* fm = find_for32_rows(w, hb, he)) {
        j.sub[0].for32 = fm;
        j.sub[0].for32_row0 = 0;
    }
    j.epi_tag = epi_tag;
    g.jobs[g.n_jobs++] = j;
}

void Qwen4Engine::add_streams(Group& g, const TensorView& w, const trunk::Acts& a, float* y, int64_t ldy, int n_streams,
                              int epi_tag) {
    const kern::WeightRef wr = kern::weight_ref(w);
    const int64_t per = wr.n_out / n_streams;
    set_epi_rows(g, epi_tag, per);
    if (accel_ && split_of(w).device_owns_rows()) {  // the device slice cuts across streams: plain matrix, epilogue after wait()
        add_matrix(g, w, a, y, ldy, epi_tag);
        return;
    }
    trunk::Job j = trunk::make_job(wr, &a, y, ldy, 0, per);
    j.n_sub = n_streams;
    const for32::Matrix* fm = find_for32_rows(w, 0, wr.n_out);
    for (int s = 0; s < n_streams; ++s)
        j.sub[s] = {static_cast<const uint8_t*>(wr.data) + static_cast<size_t>(s * per) * wr.row_bytes, y + s * per,
                    fm, s * per};
    j.epi_tag = epi_tag;
    g.jobs[g.n_jobs++] = j;
}

void Qwen4Engine::add_pair(Group& g, const TensorView& w0, float* y0, const TensorView& w1, float* y1,
                           const trunk::Acts& a, int64_t ldy, int epi_tag) {
    const kern::WeightRef r0 = kern::weight_ref(w0);
    const kern::WeightRef r1 = kern::weight_ref(w1);
    set_epi_rows(g, epi_tag, r0.n_out);
    if ((accel_ && (split_of(w0).device_owns_rows() || split_of(w1).device_owns_rows())) || r0.type != r1.type ||
        r0.n_in != r1.n_in || r0.n_out != r1.n_out) {
        add_matrix(g, w0, a, y0, ldy, -1);
        add_matrix(g, w1, a, y1, ldy, -1);
        g.post_epi = true;
        return;
    }
    trunk::Job j = trunk::make_job(r0, &a, y0, ldy);
    j.n_sub = 2;
    j.sub[0].for32 = find_for32_rows(w0, 0, r0.n_out);
    j.sub[0].for32_row0 = 0;
    j.sub[1] = {static_cast<const uint8_t*>(r1.data), y1, find_for32_rows(w1, 0, r1.n_out), 0};
    j.epi_tag = epi_tag;
    g.jobs[g.n_jobs++] = j;
}

void Qwen4Engine::set_tile_epi(Group& g, trunk::Job::TileEpiFn fn, void* ctx) {
    // WP-3.3: only a host-only single-job group fuses per token tile (device rows arrive after wait(): post_epi)
    if (g.post_epi || g.n_jobs != 1) return;
    g.jobs[0].tile_epi = fn;
    g.jobs[0].tile_ctx = ctx;
}

void Qwen4Engine::set_epi_rows(Group& g, int epi_tag, int64_t rows) {
    if (epi_tag < 0) return;
    for (int i = 0; i < g.n_epi; ++i)
        if (g.epi[i].tag == epi_tag) return;
    g.epi[g.n_epi++] = {epi_tag, rows};
}

uint64_t Qwen4Engine::group_bytes(const Group& g) const {
    uint64_t s = 0;
    for (int i = 0; i < g.n_jobs; ++i) s += trunk::job_bytes(g.jobs[i]);
    return s;
}

template <class Epi>
void Qwen4Engine::run_group(Group& g, Epi&& epi) {
    const bool dev = accel_ && g.n_dev > 0;
    if (dev) accel_->submit(g.dev, g.n_dev);
    // the device half starts (kick) from this thread once the host half is dispatched
    const trunk::PreFn pre = dev ? &kick_accel : nullptr;
    if (!g.post_epi) {
        trunk::run_pre(pool_, g.jobs, g.n_jobs, pre, accel_, epi);
    } else {
        for (int i = 0; i < g.n_jobs; ++i) {
            g.jobs[i].epi_tag = -1;
            g.jobs[i].tile_epi = nullptr;
        }
        trunk::run_pre(pool_, g.jobs, g.n_jobs, pre, accel_);
    }
    if (dev) accel_->wait();
    if (g.post_epi) {
        // every row of the group is final: the epilogues run over their whole ranges
        for (int e = 0; e < g.n_epi; ++e) {
            const int tag = g.epi[e].tag;
            const int64_t rows = g.epi[e].rows;
            constexpr int64_t kStep = 64;
            pool_.parallel_for((rows + kStep - 1) / kStep, [&](int64_t c0, int64_t c1, int tid) {
                for (int64_t c = c0; c < c1; ++c) epi(tag, c * kStep, std::min(rows, (c + 1) * kStep), tid);
            });
        }
    }
}

void Qwen4Engine::run_group(Group& g) {
    run_group(g, [](int, int64_t, int64_t, int) {});
}

// WP-3.3 deep pipeline: run_group() in two halves. begin submits the device half, computes the host rows (fused
// epilogues when no device rows need them) and detaches the device half as a ticket; end waits for it and runs
// the epilogues that need every row (device slices). With a backend without tickets, begin already joins.
template <class Epi>
uint64_t Qwen4Engine::run_group_begin(Group& g, Epi&& epi) {
    const bool dev = accel_ && g.n_dev > 0;
    if (dev) accel_->submit(g.dev, g.n_dev);
    const trunk::PreFn pre = dev ? &kick_accel : nullptr;
    if (!g.post_epi) {
        trunk::run_pre(pool_, g.jobs, g.n_jobs, pre, accel_, epi);
    } else {
        for (int i = 0; i < g.n_jobs; ++i) {
            g.jobs[i].epi_tag = -1;
            g.jobs[i].tile_epi = nullptr;
        }
        trunk::run_pre(pool_, g.jobs, g.n_jobs, pre, accel_);
    }
    return dev ? accel_->take_ticket() : 0;
}

template <class Epi>
void Qwen4Engine::run_group_end(Group& g, uint64_t ticket, Epi&& epi) {
    if (ticket) accel_->wait_ticket(ticket);
    if (g.post_epi) {
        for (int e = 0; e < g.n_epi; ++e) {
            const int tag = g.epi[e].tag;
            const int64_t rows = g.epi[e].rows;
            constexpr int64_t kStep = 64;
            pool_.parallel_for((rows + kStep - 1) / kStep, [&](int64_t c0, int64_t c1, int tid) {
                for (int64_t c = c0; c < c1; ++c) epi(tag, c * kStep, std::min(rows, (c + 1) * kStep), tid);
            });
        }
    }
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
    if (verify_pending()) throw std::logic_error("Qwen4Engine::forward: a verify batch is pending (call accept first)");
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

// ---------------------------------------------------------------------------
// image cells
// ---------------------------------------------------------------------------

std::span<const float> Qwen4Engine::forward_image(std::span<const float> embd, int32_t nx, int32_t ny, uint64_t id,
                                                  const OracleHook* hook, ProfileStats* prof) {
    if (nx <= 0 || ny <= 0 || embd.size() != static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(E))
        throw std::invalid_argument("Qwen4Engine::forward_image: embd must hold nx * ny rows of N_EMBD floats");
    if (verify_pending()) throw std::logic_error("Qwen4Engine::forward_image: a verify batch is pending (call accept first)");
    const int32_t cell0 = state_.n_past();
    state_.begin_image(nx, ny, id);  // the new cells' positions, before any of them is computed
    // the cells are the PLE image token to everything that reads token ids
    const std::vector<int32_t> toks(static_cast<size_t>(nx) * static_cast<size_t>(ny), cfg::PLE_IMAGE_TOKEN);
    img_rows_ = embd.data();
    img_cell0_ = cell0;
    try {
        const std::span<const float> lg = forward(toks, cell0, false, hook, prof);
        img_rows_ = nullptr;
        return lg;
    } catch (...) {
        img_rows_ = nullptr;
        state_.rewind_to(cell0);  // drops the span; the caller resets or restores the recurrent state
        throw;
    }
}

void Qwen4Engine::image_embd_rows(int T, int32_t pos0) {
    if (!img_rows_) return;
    std::memcpy(bv_->emb, img_rows_ + static_cast<size_t>(pos0 - img_cell0_) * E, static_cast<size_t>(T) * E * sizeof(float));
}

// llama.cpp resolves the predecessors of an embd ubatch by order: a cell's predecessor inside the
// ubatch is the image token; one before the ubatch is looked up by position, relative to the
// position all cells of the image share. For the first ubatch of an image that is the token history
// as usual. A later ubatch of the same image therefore sees, for its first two cells, the tokens
// before the image, not the image cells of the previous ubatch.
void Qwen4Engine::image_ple_rows(int T, int32_t pos0) {
    if (!img_rows_ || pos0 == img_cell0_) return;
    const int32_t p_img = state_.pos_of(img_cell0_).t;
    const int32_t before1 = state_.token_at_pos(p_img - 1, img_cell0_);
    const int32_t before2 = state_.token_at_pos(p_img - 2, img_cell0_);
    for (int t = 0; t < T && t < cfg::PLE_NGRAM - 1; ++t) {
        int32_t rows[cfg::PLE_N_HEADS];
        if (t == 0) kern::ple_hash_rows(cfg::PLE_IMAGE_TOKEN, before1, before2, rows);
        else kern::ple_hash_rows(cfg::PLE_IMAGE_TOKEN, cfg::PLE_IMAGE_TOKEN, before1, rows);
        kern::ple_gather_rows(*model_.w.per_layer_token_embd, rows, bv_->ple_emb + static_cast<size_t>(t) * E);
    }
}

void Qwen4Engine::rope_at(kern::RopeCache& rc, int32_t cell) const {
    if (!state_.has_images()) {
        kern::rope_cache_init(rc, cell, N_ROT, cfg::ROPE_THETA);
        return;
    }
    const CellPos p = state_.pos_of(cell);
    kern::rope_cache_init3(rc, p.t, p.h, p.w, N_ROT, cfg::ROPE_THETA);
}

void Qwen4Engine::forward_chunk(const int32_t* tok, int T, int32_t pos0, int n_out, float* logits_out,
                                const OracleHook* hook) {
    Buffers& b = *bv_;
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
    image_embd_rows(T, pos0);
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
    image_ple_rows(T, pos0);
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

    // WP-3.3: the layers as two interleaved micro-batches; with crop_before_nextn the last layer's HC mixer and
    // token mixer run interleaved too and the serial code below continues from its crop
    int il0 = 0;
    bool mixer_done = false;
    if (use_microbatches(T, hook)) {
        il0 = forward_layers_mb(T, pos0, n_out < T);
        mixer_done = il0 < cfg::N_LAYERS;
        ++mb_chunks_;
    }
    for (int il = il0; il < cfg::N_LAYERS; ++il) {
        const LayerWeights& lw = W.layers[static_cast<size_t>(il)];
        // crop_before_nextn: after the last token mixer only the output rows are kept; the
        // residual combine is then run on the cropped rows instead of fused into the block
        const bool crop = il == cfg::N_LAYERS - 1 && n_out < T;
        if (!(il == il0 && mixer_done)) {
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
            gdn_layer(T, il, !crop);
            if (hook) {
                std::snprintf(name, sizeof(name), "linear_attn_out-%d", il);
                emit(hook, name, b.blk, E, E, T, pos0);
            }
        } else {
            qsa_layer(T, pos0, il, hook, !crop);
        }
        }

        if (crop) {
            // everything after the last token mixer is per token, so the oracle keeps only the
            // output rows (this also selects the n_out-row kernel paths)
            if (n_out == 0) {
                state_.set_n_past(pos0 + T);
                return;
            }
            const int src = T - n_out;
            {
                TF_PROF(prof_, hc_misc);
                std::memmove(b.res, b.res + static_cast<size_t>(src) * HCD, static_cast<size_t>(n_out) * HCD * sizeof(float));
                std::memmove(b.blk, b.blk + static_cast<size_t>(src) * E, static_cast<size_t>(n_out) * E * sizeof(float));
                std::memmove(b.inj_attn, b.inj_attn + static_cast<size_t>(src) * HC,
                             static_cast<size_t>(n_out) * HC * sizeof(float));
            }
            pos0 += src;
            cur_pos0_ = pos0;
            T = n_out;
            hc_combine(T, b.blk, b.inj_attn);
        }
        if (hook) {
            std::snprintf(name, sizeof(name), "hc_combine-%d_0", il);
            emit(hook, name, b.res, HCD, HCD, T, pos0);
        }

        hc_mix(T, *lw.hc_ffn_norm, *lw.hc_ffn_down_inject, *lw.hc_ffn_up, b.inj_ffn);
        if (hook) {
            std::snprintf(name, sizeof(name), "hc_mixed-%d_1", il);
            emit(hook, name, b.mixed, E, E, T, pos0);
        }

        ffn_layer(T, il, hook);  // includes the fused residual combine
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
// WP-3.3 interleaved micro-batch prefill (deep Host || FPGA pipeline)
// ---------------------------------------------------------------------------
//
// A chunk of T tokens runs its layers as two micro-batches u0 = rows [0, T0), u1 = [T0, T) (with crop_before_nextn
// the last layer up to its token mixer). Every device stage is split into begin (device half submitted -> ticket,
// host rows computed) and end (wait_ticket, post-epilogue). Begins are issued as early as their inputs exist and ends
// as late as their consumers allow, so the FPGA always has the next group queued (<= 2 tickets in flight, completed
// in submission order) while the host runs CPU-only stages. GDN layer (QSA: projections / attention / wo instead of
// qkv_gate / recurrence / ssm_out):
//
//   host timeline                                   FPGA queue (oldest first)
//   [u0 HC attn; u0 qkv begin]  (previous layer)
//   u1 HC attn; u1 qkv begin                         u0 qkv, u1 qkv
//   u0 qkv end; u0 recurrence; u0 ssm_out begin      u1 qkv, u0 ssm_out
//   u1 qkv end; u1 recurrence; u1 ssm_out begin      u0 ssm_out, u1 ssm_out
//   u0 ssm_out end; u0 HC ffn + router; u0 MoE begin u1 ssm_out, u0 MoE
//   u1 ssm_out end; u1 HC ffn + router; u1 MoE begin u0 MoE, u1 MoE
//   u0 MoE end; u0 HC attn + qkv begin (next layer)  u1 MoE, u0 qkv'
//   u1 MoE end
//
// Causal state (conv4 / GDN states, KV and indexer caches) is only touched by host stages, always u0 before u1.
// Every matmul keeps the chunk's ubatch (n_total = T, t_off = 0 / T0), every other op is per token, so all rows
// are bit-identical to the serial layer order. Layer 1's PLE block runs serially on the whole chunk with nothing in
// flight; with crop_before_nextn the last layer is interleaved up to its token mixer and the caller crops.

bool Qwen4Engine::use_microbatches(int T, const OracleHook* hook) const {
    if (hook || decode_numerics_ || !accel_ || opt_.prefill_mb == 1) return false;
    if (T < std::max(16, opt_.prefill_mb_min)) return false;
    return opt_.prefill_mb == 2 || mb_capable_;
}

int Qwen4Engine::forward_layers_mb(int T, int32_t pos0, bool crop_last) {
    const Qwen4Weights& W = model_.w;
    const int T0 = std::max(4, (T / 2) & ~3);
    struct Mb {
        Buffers buf;
        int T;
        int32_t pos0;
        int off;
    };
    Mb mb[2] = {{b_->shifted(0), T0, pos0, 0}, {b_->shifted(T0), T - T0, pos0 + T0, T0}};
    auto view = [&](int u) {
        bv_ = &mb[u].buf;
        ub_total_ = T;
        ub_off_ = mb[u].off;
        slot_off_ = static_cast<size_t>(mb[u].off) * NEU;
        cur_pos0_ = mb[u].pos0;
    };
    auto gdn = [&](int il) { return W.layers[static_cast<size_t>(il)].kind == LayerKind::GDN; };
    // host-only stages
    auto hc_attn = [&](int u, int il) {
        view(u);
        const LayerWeights& lw = W.layers[static_cast<size_t>(il)];
        hc_mix(mb[u].T, *lw.hc_attn_norm, *lw.hc_attn_down_inject, *lw.hc_attn_up, mb[u].buf.inj_attn);
    };
    auto mixer = [&](int u, int il, bool fuse) {
        view(u);
        if (gdn(il))
            gdn_rec(mb[u].T, il, fuse);
        else
            qsa_attn(mb[u].T, mb[u].pos0, il, nullptr, fuse);
    };
    auto ffn_in = [&](int u, int il) {
        view(u);
        const LayerWeights& lw = W.layers[static_cast<size_t>(il)];
        hc_mix(mb[u].T, *lw.hc_ffn_norm, *lw.hc_ffn_down_inject, *lw.hc_ffn_up, mb[u].buf.inj_ffn);
        ffn_router(mb[u].T, il, nullptr);
    };
    // device stages: begin / end
    Stage s_in[2], s_out[2], s_moe[2];
    auto in_begin = [&](int u, int il) {
        view(u);
        if (gdn(il))
            gdn_qkv(mb[u].T, il, &s_in[u]);
        else
            qsa_proj(mb[u].T, il, &s_in[u]);
    };
    auto in_end = [&](int u, int il) {
        view(u);
        if (gdn(il))
            gdn_qkv_end(s_in[u]);
        else
            qsa_proj_end(s_in[u]);
    };
    auto out_begin = [&](int u, int il, bool fuse) {
        view(u);
        if (gdn(il))
            gdn_out(mb[u].T, il, fuse, &s_out[u]);
        else
            qsa_out(mb[u].T, il, fuse, &s_out[u]);
    };
    auto out_end = [&](int u, int il) {
        view(u);
        if (gdn(il))
            gdn_out_end(s_out[u]);
        else
            qsa_out_end(s_out[u]);
    };
    auto moe_begin = [&](int u, int il) {
        view(u);
        ffn_moe(mb[u].T, il, nullptr, &s_moe[u]);
    };
    auto moe_end = [&](int u) {
        view(u);
        ffn_moe_end(s_moe[u], nullptr);
    };

    // every layer interleaved; with crop_before_nextn the last one only up to its token mixer (no fused combine):
    // the caller's serial code crops to the output rows and runs the rest
    const int n_full = crop_last ? cfg::N_LAYERS - 1 : cfg::N_LAYERS;
    bool u0_in_begun = false;  // u0's HC attn + first device stage of layer il already issued
    for (int il = 0; il < n_full; ++il) {
        const LayerWeights& lw = W.layers[static_cast<size_t>(il)];
        if (lw.has_ple) {  // PLE block (layer 1): the whole chunk at once, nothing in flight (causal conv history)
            bv_ = b_.get();
            ub_total_ = 0;
            ub_off_ = 0;
            slot_off_ = 0;
            cur_pos0_ = pos0;
            TF_PROF(prof_, ple);
            ple_block(T, lw);
            u0_in_begun = false;
        }
        if (!u0_in_begun) {
            hc_attn(0, il);
            in_begin(0, il);
        }
        hc_attn(1, il);
        in_begin(1, il);
        in_end(0, il);
        mixer(0, il, true);
        out_begin(0, il, true);
        in_end(1, il);
        mixer(1, il, true);
        out_begin(1, il, true);
        out_end(0, il);
        ffn_in(0, il);
        moe_begin(0, il);
        out_end(1, il);
        ffn_in(1, il);
        moe_begin(1, il);
        moe_end(0);
        // u0 enters the next layer under u1's MoE unless it starts with the PLE block
        u0_in_begun = il + 1 < cfg::N_LAYERS && !W.layers[static_cast<size_t>(il + 1)].has_ple;
        if (u0_in_begun) {
            hc_attn(0, il + 1);
            in_begin(0, il + 1);
        }
        moe_end(1);
    }
    if (crop_last) {  // the last layer's HC mixer + token mixer, interleaved; no fused combine
        const int il = cfg::N_LAYERS - 1;
        if (!u0_in_begun) {
            hc_attn(0, il);
            in_begin(0, il);
        }
        hc_attn(1, il);
        in_begin(1, il);
        in_end(0, il);
        mixer(0, il, false);
        out_begin(0, il, false);
        in_end(1, il);
        mixer(1, il, false);
        out_begin(1, il, false);
        out_end(0, il);
        out_end(1, il);
    }
    bv_ = b_.get();
    ub_total_ = 0;
    ub_off_ = 0;
    slot_off_ = 0;
    cur_pos0_ = pos0;
    return n_full;
}

// ---------------------------------------------------------------------------
// Hyper-Connections (build_hc_mix / build_hc_combine)
// ---------------------------------------------------------------------------

void Qwen4Engine::hc_mix(int T, const TensorView& norm_w, const TensorView& down_inject, const TensorView& up,
                         float* inject) {
    Buffers& b = *bv_;
    const float* nw = norm_w.as<float>();
    // grouped RMSNorm over each stream, gamma [n_embd, hc]: the 4 streams' exact double sums run
    // as the lanes of one chain
    {
        TF_PROF(prof_, hc_misc);
        par_tokens(T, [&](int t) {
            const float* r = b.res + static_cast<size_t>(t) * HCD;
            float sc[HC];
            kern::rms_scale_rows(r, E, HC, E, EPS, sc);
            kern::hc_norm_apply(r, sc, nw, b.xn + static_cast<size_t>(t) * HCD, E, HC);
        });
    }
    // one matmul for [hc_down | hc_inject], scaled by 1/hc before the split
    {
        TF_PROF(prof_, hc_gemv);
        const trunk::Acts a = prepare(b.xn, HCD, HCD, T, trunk::act_need(down_inject.type));
        Group g;
        add_matrix(g, down_inject, a, b.lo_inj, INJ);
        if (prof_) prof_->add_bytes(group_bytes(g));
        run_group(g);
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
    // up GEMV with the fused dsv4_hc_pre_gated epilogue: a chunk owns output indices [i0, i1) of
    // all 4 streams, so mixed[i0, i1) = mean_s xn * sigmoid(gate) right after its rows exist
    {
        TF_PROF(prof_, hc_gemv);
        const trunk::Acts a = prepare(b.lo, LR, LR, T, trunk::act_need(up.type));
        Group g;
        add_streams(g, up, a, b.gate, HCD, HC, kEpiPreGated);
        if (prof_) prof_->add_bytes(group_bytes(g));
        const float scale = 1.0f / static_cast<float>(HC);
        PreGatedTile pt{b.xn, b.mixed, scale, opt_.fast_math};
        set_tile_epi(g, &PreGatedTile::run, &pt);
        run_group(g, [&](int, int64_t r0, int64_t r1, int) {
            for (int t = 0; t < T; ++t)
                kern::hc_pre_gated_range(b.xn + static_cast<size_t>(t) * HCD, b.gate + static_cast<size_t>(t) * HCD,
                                         b.mixed + static_cast<size_t>(t) * E, E, HC, scale, static_cast<int>(r0),
                                         static_cast<int>(r1), opt_.fast_math);
        });
    }
}

void Qwen4Engine::hc_post_coefs(int T, const float* inject) {
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < HC; ++s) bv_->post[t * HC + s] = kern::sigmoid_scalar(inject[t * HC + s]) * 2.0f;
}

void Qwen4Engine::combine_rows(int T, const float* blk, int64_t r0, int64_t r1) {
    Buffers& b = *bv_;
    for (int t = 0; t < T; ++t) {
        float* r = b.res + static_cast<size_t>(t) * HCD;
        kern::hc_post_range(blk + static_cast<size_t>(t) * E, r, b.post + t * HC, r, E, HC, static_cast<int>(r0),
                            static_cast<int>(r1));
    }
}

void Qwen4Engine::hc_combine(int T, const float* blk, const float* inject) {
    TF_PROF(prof_, hc_misc);
    hc_post_coefs(T, inject);
    par_tokens(T, [&](int t) {
        float* r = bv_->res + static_cast<size_t>(t) * HCD;
        kern::hc_post_range(blk + static_cast<size_t>(t) * E, r, bv_->post + t * HC, r, E, HC, 0, E);
    });
}

// ---------------------------------------------------------------------------
// PLE block (build_ple, layer 1)
// ---------------------------------------------------------------------------

void Qwen4Engine::ple_block(int T, const LayerWeights& lw) {
    Buffers& b = *bv_;
    {
        const trunk::Acts a = prepare(b.ple_emb, E, E, T, trunk::act_need(lw.ple_key->type) | trunk::act_need(lw.ple_value->type));
        Group g;
        add_matrix(g, *lw.ple_key, a, b.pkey, HCD);
        add_matrix(g, *lw.ple_value, a, b.pval, E);
        if (prof_) prof_->add_bytes(group_bytes(g));
        run_group(g);
    }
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
    if (decode_numerics_) {  // verify: PLE history before the batch + the conv inputs (rollback)
        std::memcpy(v_->ple0, state_.ple_hist(), static_cast<size_t>(StateCache::kPleHistFloats) * sizeof(float));
        std::memcpy(v_->pnorm, b.pnorm, static_cast<size_t>(T) * HCD * sizeof(float));
    }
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

void Qwen4Engine::gdn_layer(int T, int il, bool fuse_combine) {
    gdn_qkv(T, il, nullptr);
    gdn_rec(T, il, fuse_combine);
    gdn_out(T, il, fuse_combine, nullptr);
}

void Qwen4Engine::gdn_qkv(int T, int il, Stage* st) {
    Buffers& b = *bv_;
    const LayerWeights& lw = model_.w.layers[static_cast<size_t>(il)];
    TF_PROF(prof_, gdn_gemv);
    const trunk::Acts a =
        prepare(b.mixed, E, E, T, trunk::act_need(lw.attn_qkv_gate->type) | trunk::act_need(lw.ssm_beta_alpha->type));
    Group local;  // serial path: constructed once, as before WP-3.3 (a Group is ~6 KB: no second reset per call)
    Group& grp = st ? st->g : local;
    if (st) grp = Group{};
    add_matrix(grp, *lw.attn_qkv_gate, a, b.qkvz, QKVZ);
    add_matrix(grp, *lw.ssm_beta_alpha, a, b.ba, 2 * GDN_HV);
    if (prof_) prof_->add_bytes(group_bytes(grp));
    if (st) {  // WP-3.3: device half in flight, host rows done; gdn_qkv_end() joins
        st->ticket = run_group_begin(grp, [](int, int64_t, int64_t, int) {});
        return;
    }
    run_group(grp);
}

void Qwen4Engine::gdn_qkv_end(Stage& st) {
    TF_PROF(prof_, gdn_gemv);
    run_group_end(st.g, st.ticket, [](int, int64_t, int64_t, int) {});
}

void Qwen4Engine::gdn_rec(int T, int il, bool fuse_combine) {
    Buffers& b = *bv_;
    const LayerWeights& lw = model_.w.layers[static_cast<size_t>(il)];
    const int g = cfg::gdn_index(il);
    const bool out_q8k = trunk::act_need(lw.ssm_out->type) == trunk::kNeedQ8K;
    // verify batches (decode_numerics_) always take the batched path: it writes the shadow bank
    const bool decode = T == 1 && out_q8k && !decode_numerics_;
    {
        TF_PROF(prof_, gdn_recurrence);
        if (prof_)  // f32 state and conv history: read + written once per chunk
            prof_->add_bytes(2ull * (StateCache::kGdnStateFloats + StateCache::kGdnConvFloats) * sizeof(float));
        if (decode) {
            // one dispatch: conv + SiLU + L2 + gates, fused single-pass recurrence, gated norm,
            // and the Q8_K activation of gnorm for ssm_out
            kern::GdnDecode d;
            d.qkvz = b.qkvz;
            d.ba = b.ba;
            d.dt_bias = lw.ssm_dt_bias->as<float>();
            d.a = lw.ssm_a->as<float>();
            d.conv_w = lw.ssm_conv1d->as<float>();
            d.conv_state = state_.gdn_conv(g);
            d.norm_w = lw.ssm_norm->as<float>();
            d.state = state_.gdn_state(g);
            d.conv_out = b.conv_out;
            d.core = b.core;
            d.gnorm = b.gnorm;
            d.gnorm_q8 = reinterpret_cast<kern::BlockQ8_K*>(b.act.q8k);
            d.eps = EPS;
            d.fast_math = opt_.fast_math;
            kern::gdn_decode(pool_, d);
        } else {
            float* s_out = nullptr;
            if (decode_numerics_) {
                // verify: keep the pre-batch state in the active bank (the batch writes the shadow
                // bank) and save the conv history + per-token inputs for a partial rollback
                Verify& v = *v_;
                std::memcpy(v.conv0 + static_cast<size_t>(g) * StateCache::kGdnConvFloats, state_.gdn_conv(g),
                            static_cast<size_t>(StateCache::kGdnConvFloats) * sizeof(float));
                for (int t = 0; t < T; ++t) {
                    const size_t r = static_cast<size_t>(g) * v.Bmax + static_cast<size_t>(t);
                    std::memcpy(v.qkv + r * CONV_CH, b.qkvz + static_cast<size_t>(t) * QKVZ, CONV_CH * sizeof(float));
                    std::memcpy(v.ba + r * 2 * GDN_HV, b.ba + static_cast<size_t>(t) * 2 * GDN_HV,
                                2 * GDN_HV * sizeof(float));
                }
                s_out = state_.gdn_state_shadow(g);
            }
            gdn_core(T, g, lw, b.qkvz, QKVZ, b.ba, 2 * GDN_HV, s_out);

            const float* nw = lw.ssm_norm->as<float>();
            par_tokens(T, [&](int t) {
                kern::gdn_gated_norm(b.core + static_cast<size_t>(t) * GDN_INNER,
                                     b.qkvz + static_cast<size_t>(t) * QKVZ + CONV_CH, nw,
                                     b.gnorm + static_cast<size_t>(t) * GDN_INNER, GDN_HV, GDN_D, EPS, opt_.fast_math);
            });
        }
    }
    if (fuse_combine) {
        TF_PROF(prof_, hc_misc);
        hc_post_coefs(T, b.inj_attn);
    }
}

void Qwen4Engine::gdn_out(int T, int il, bool fuse_combine, Stage* st) {
    Buffers& b = *bv_;
    const LayerWeights& lw = model_.w.layers[static_cast<size_t>(il)];
    const bool out_q8k = trunk::act_need(lw.ssm_out->type) == trunk::kNeedQ8K;
    const bool decode = T == 1 && out_q8k && !decode_numerics_;
    TF_PROF(prof_, gdn_gemv);
    trunk::Acts a;
    if (decode) {  // gdn_decode already wrote the Q8_K rows of gnorm into the activation store
        a.T = 1;
        a.n_total = 1;
        a.n_in = GDN_INNER;
        a.src = b.gnorm;
        a.ld_src = GDN_INNER;
        a.q8k = {b.act.q8k, static_cast<size_t>(GDN_INNER / QK_K) * sizeof(kern::BlockQ8_K)};
    } else {
        a = prepare(b.gnorm, GDN_INNER, GDN_INNER, T, trunk::act_need(lw.ssm_out->type));
    }
    Group local;
    Group& grp = st ? st->g : local;
    if (st) grp = Group{};
    add_matrix(grp, *lw.ssm_out, a, b.blk, E, fuse_combine ? kEpiCombine : -1);
    set_epi_rows(grp, fuse_combine ? kEpiCombine : -1, E);
    if (prof_) prof_->add_bytes(group_bytes(grp));
    const auto combine = [&](int, int64_t r0, int64_t r1, int) { combine_rows(T, b.blk, r0, r1); };
    if (st) {
        st->T = T;
        st->ticket = run_group_begin(grp, combine);
        return;
    }
    run_group(grp, combine);
}

void Qwen4Engine::gdn_out_end(Stage& st) {
    Buffers& b = *bv_;
    TF_PROF(prof_, gdn_gemv);
    run_group_end(st.g, st.ticket, [&](int, int64_t r0, int64_t r1, int) { combine_rows(st.T, b.blk, r0, r1); });
}

void Qwen4Engine::gdn_core(int T, int g, const LayerWeights& lw, const float* qkv, int64_t ldq, const float* ba_rows,
                           int64_t ldba, float* S_out) {
    Buffers& b = *bv_;
    const float* dt = lw.ssm_dt_bias->as<float>();
    const float* A = lw.ssm_a->as<float>();
    for (int t = 0; t < T; ++t) {
        const float* ba = ba_rows + static_cast<size_t>(t) * ldba;
        for (int h = 0; h < GDN_HV; ++h) {
            b.g_beta[t * GDN_HV + h] = kern::sigmoid_scalar(ba[h]);
            const float alpha_biased = ba[GDN_HV + h] + dt[h];
            b.g_gate[t * GDN_HV + h] = kern::softplus_scalar(alpha_biased) * A[h];
            b.g_eg[t * GDN_HV + h] = std::exp(b.g_gate[t * GDN_HV + h]);  // per token, as the head kernel
        }
    }

    kern::gdn_conv4_silu(qkv, ldq, T, state_.gdn_conv(g), lw.ssm_conv1d->as<float>(), b.conv_out, CONV_CH, &pool_);

    par_tokens(T, [&](int t) {
        float* c = b.conv_out + static_cast<size_t>(t) * CONV_CH;
        for (int h = 0; h < GDN_HK; ++h) {
            kern::gdn_l2norm(c + h * GDN_D, GDN_D, EPS);
            kern::gdn_l2norm(c + GDN_QK + h * GDN_D, GDN_D, EPS);
        }
    });

    // row-major over token tiles: each state row is loaded once per 32 tokens (items: 16-row
    // blocks of a head, dynamically claimed). With S_out the block is first copied there from the
    // active bank (cache-hot), so the out-of-place update moves the same DRAM bytes as in place.
    float* S = state_.gdn_state(g);
    float* D = S_out ? S_out : S;
    constexpr int kRowBlk = 16;
    constexpr int kBlks = GDN_D / kRowBlk;
    constexpr size_t kHeadFloats = static_cast<size_t>(GDN_D) * GDN_D;
    run_dynamic(pool_, GDN_HV * kBlks, [&](int it, int) {
        const int h = it / kBlks;
        const int j0 = (it % kBlks) * kRowBlk;
        const int hk = h % GDN_HK;  // ggml broadcast: iq1 = iv1 % neq1
        float* Dh = D + static_cast<size_t>(h) * kHeadFloats;
        if (S_out)
            std::memcpy(Dh + static_cast<size_t>(j0) * GDN_D, S + static_cast<size_t>(h) * kHeadFloats + static_cast<size_t>(j0) * GDN_D,
                        static_cast<size_t>(kRowBlk) * GDN_D * sizeof(float));
        kern::gdn_recurrence_rows(Dh, b.conv_out + hk * GDN_D, b.conv_out + GDN_QK + hk * GDN_D, CONV_CH,
                                  b.conv_out + 2 * GDN_QK + h * GDN_D, CONV_CH, b.g_eg + h, b.g_beta + h, GDN_HV,
                                  b.core + h * GDN_D, GDN_INNER, T, j0, j0 + kRowBlk);
    });
}

// ---------------------------------------------------------------------------
// WP-1.5 speculative verification + exact rollback
// ---------------------------------------------------------------------------

std::span<const float> Qwen4Engine::verify(std::span<const int32_t> tokens, ProfileStats* prof) {
    if (!v_) throw std::logic_error("Qwen4Engine::verify: engine built with max_verify = 0");
    if (v_->T != 0) throw std::logic_error("Qwen4Engine::verify: the previous batch was not accepted");
    const int T = static_cast<int>(tokens.size());
    if (T < 1 || T > v_->Bmax)
        throw std::length_error("Qwen4Engine::verify: batch of " + std::to_string(T) + " tokens (max_verify " +
                                std::to_string(v_->Bmax) + ")");
    const int32_t pos0 = state_.n_past();
    struct Restore {
        bool& f;
        ~Restore() { f = false; }
    } restore{decode_numerics_};
    decode_numerics_ = true;
    const std::span<const float> lg = forward(tokens, pos0, true, nullptr, prof);
    decode_numerics_ = false;
    state_.swap_gdn_banks();  // the batch result is in the (former) shadow bank
    v_->pos0 = pos0;
    v_->T = T;
    return lg;
}

void Qwen4Engine::accept(int n_keep, ProfileStats* prof) {
    if (!v_ || v_->T == 0) throw std::logic_error("Qwen4Engine::accept: no pending verify batch");
    Verify& v = *v_;
    if (n_keep < 1 || n_keep > v.T)
        throw std::invalid_argument("Qwen4Engine::accept: n_keep " + std::to_string(n_keep) + " outside [1, " +
                                    std::to_string(v.T) + "]");
    rollback_ms_ = 0;
    if (n_keep == v.T) {  // full acceptance: the batch state already is the B = 1 state
        v.T = 0;
        return;
    }
    const double t0 = now_ms();
    prof_ = prof;
    const Qwen4Weights& W = model_.w;
    {
        TF_PROF(prof_, gdn_recurrence);
        state_.swap_gdn_banks();  // back to the untouched pre-batch GDN states
        for (int il = 0; il < cfg::N_LAYERS; ++il) {
            const LayerWeights& lw = W.layers[static_cast<size_t>(il)];
            if (lw.kind != LayerKind::GDN) continue;
            const int g = cfg::gdn_index(il);
            std::memcpy(state_.gdn_conv(g), v.conv0 + static_cast<size_t>(g) * StateCache::kGdnConvFloats,
                        static_cast<size_t>(StateCache::kGdnConvFloats) * sizeof(float));
            const size_t r = static_cast<size_t>(g) * v.Bmax;
            gdn_core(n_keep, g, lw, v.qkv + r * CONV_CH, CONV_CH, v.ba + r * 2 * GDN_HV, 2 * GDN_HV, nullptr);
            if (prof_) prof_->add_bytes(2ull * (StateCache::kGdnStateFloats + StateCache::kGdnConvFloats) * sizeof(float));
        }
    }
    {
        TF_PROF(prof_, ple);
        const LayerWeights& lw = W.layers[static_cast<size_t>(cfg::PLE_LAYER)];
        std::memcpy(state_.ple_hist(), v.ple0, static_cast<size_t>(StateCache::kPleHistFloats) * sizeof(float));
        kern::ple_dilated_conv_silu(v.pnorm, n_keep, state_.ple_hist(), lw.ple_conv1d->as<uint16_t>(), b_->pconv, HCD,
                                    &pool_);
    }
    // KV, indexer and token-history cells past the kept tokens are dead (see state_cache.hpp)
    state_.rewind_to(v.pos0 + n_keep);
    v.T = 0;
    prof_ = nullptr;
    rollback_ms_ = now_ms() - t0;
}

// ---------------------------------------------------------------------------
// QSA sparse attention layer (build_qsa_sel + build_layer_attn + build_attn_qsa)
// ---------------------------------------------------------------------------

void Qwen4Engine::qsa_layer(int T, int32_t pos0, int il, const OracleHook* hook, bool fuse_combine) {
    qsa_proj(T, il, nullptr);
    qsa_attn(T, pos0, il, hook, fuse_combine);
    qsa_out(T, il, fuse_combine, nullptr);
}

void Qwen4Engine::qsa_proj(int T, int il, Stage* st) {
    Buffers& b = *bv_;
    const LayerWeights& lw = model_.w.layers[static_cast<size_t>(il)];
    // ---- every projection of the mixed input in one group: indexer k / q, q (+ output gate), k, v
    {
        TF_PROF(prof_, qsa_proj);
        unsigned need = 0;
        for (const TensorView* t : {lw.idx_k_proj, lw.idx_q_proj, lw.attn_q, lw.attn_k, lw.attn_v})
            need |= trunk::act_need(t->type);
        const trunk::Acts a = prepare(b.mixed, E, E, T, need);
        Group local;
        Group& g = st ? st->g : local;
        if (st) g = Group{};
        add_matrix(g, *lw.idx_k_proj, a, b.idx_k, IDX_D);
        add_matrix(g, *lw.idx_q_proj, a, b.idx_q, IDX_H * IDX_D);
        add_matrix(g, *lw.attn_q, a, b.qfull, cfg::ATTN_Q_OUT);
        add_matrix(g, *lw.attn_k, a, b.kcur, cfg::ATTN_KV_OUT);
        add_matrix(g, *lw.attn_v, a, b.vcur, cfg::ATTN_KV_OUT);
        if (prof_) prof_->add_bytes(group_bytes(g));
        if (st) {  // WP-3.3: device half in flight, host rows done; qsa_proj_end() joins
            st->ticket = run_group_begin(g, [](int, int64_t, int64_t, int) {});
            return;
        }
        run_group(g);
    }
}

void Qwen4Engine::qsa_proj_end(Stage& st) {
    TF_PROF(prof_, qsa_proj);
    run_group_end(st.g, st.ticket, [](int, int64_t, int64_t, int) {});
}

void Qwen4Engine::qsa_attn(int T, int32_t pos0, int il, const OracleHook* hook, bool fuse_combine) {
    Buffers& b = *bv_;
    const LayerWeights& lw = model_.w.layers[static_cast<size_t>(il)];
    const int L = cfg::qsa_index(il);
    char name[64];

    // ---- indexer raw keys -> Q8_0 cache rows (cpy_k of [k_raw | 0])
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
            rope_at(rc, p * KPOOL);
            kern::rope_apply(pooled, 1, IDX_D, N_ROT, rc);
            kern::quantize_row_q8_0(pooled, state_.idx_pooled(L, p), IDX_D);
        }
    }

    // ---- indexer queries: RMSNorm(index_q_norm) per head, RoPE
    {
        TF_PROF(prof_, qsa_indexer);
        const float* iqn = lw.idx_q_norm->as<float>();
        par_tokens(T, [&](int t) {
            float* q = b.idx_q + static_cast<size_t>(t) * IDX_H * IDX_D;
            for (int h = 0; h < IDX_H; ++h) kern::rms_norm_mul(q + h * IDX_D, iqn, q + h * IDX_D, IDX_D, EPS);
            kern::RopeCache rc;
            rope_at(rc, pos0 + t);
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

    // ---- q (+ output gate, interleaved per head), k, v: norms, RoPE, attn_rot, cache writes
    {
        TF_PROF(prof_, qsa_proj);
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
            rope_at(rc, pos);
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

    if (fuse_combine) {
        TF_PROF(prof_, hc_misc);
        hc_post_coefs(T, b.inj_attn);
    }
}

void Qwen4Engine::qsa_out(int T, int il, bool fuse_combine, Stage* st) {
    Buffers& b = *bv_;
    const LayerWeights& lw = model_.w.layers[static_cast<size_t>(il)];
    // ---- undo the V rotation, sigmoid output gate, wo (+ fused residual combine)
    {
        TF_PROF(prof_, qsa_proj);
        const bool q8 = trunk::act_need(lw.attn_output->type) == trunk::kNeedQ8K;
        trunk::Acts a;
        if (T == 1 && q8) {
            // 16 items of 256 values: FWHT-64 x 4, scalar-expf gate, Q8_K block (the wo activation)
            float* o = b.kqv;
            const float* gt = b.attn_gate;
            run_dynamic(pool_, cfg::ATTN_O_IN / QK_K, [&](int c, int) {
                float* oc = o + c * QK_K;
                kern::fwht_rows(oc, QK_K, V_ROT);
                kern::mul_sigmoid_vec(oc, gt + c * QK_K, QK_K, opt_.fast_math);
                xjit::trunk::quantize_q8_K(oc, QK_K, reinterpret_cast<kern::BlockQ8_K*>(b.act.q8k) + c);
            });
            a.T = 1;
            a.n_total = 1;
            a.n_in = cfg::ATTN_O_IN;
            a.src = b.kqv;
            a.ld_src = cfg::ATTN_O_IN;
            a.q8k = {b.act.q8k, static_cast<size_t>(cfg::ATTN_O_IN / QK_K) * sizeof(kern::BlockQ8_K)};
        } else {
            par_tokens(T, [&](int t) {
                float* o = b.kqv + static_cast<size_t>(t) * cfg::ATTN_O_IN;
                kern::fwht_rows(o, cfg::ATTN_O_IN, V_ROT);
                const float* g = b.attn_gate + static_cast<size_t>(t) * cfg::ATTN_O_IN;
                kern::mul_sigmoid_vec(o, g, cfg::ATTN_O_IN, opt_.fast_math);
            });
            a = prepare(b.kqv, cfg::ATTN_O_IN, cfg::ATTN_O_IN, T, trunk::act_need(lw.attn_output->type));
        }
        Group local;
        Group& g = st ? st->g : local;
        if (st) g = Group{};
        add_matrix(g, *lw.attn_output, a, b.blk, E, fuse_combine ? kEpiCombine : -1);
        set_epi_rows(g, fuse_combine ? kEpiCombine : -1, E);
        if (prof_) prof_->add_bytes(group_bytes(g));
        const auto combine = [&](int, int64_t r0, int64_t r1, int) { combine_rows(T, b.blk, r0, r1); };
        if (st) {
            st->T = T;
            st->ticket = run_group_begin(g, combine);
            return;
        }
        run_group(g, combine);
    }
}

void Qwen4Engine::qsa_out_end(Stage& st) {
    Buffers& b = *bv_;
    TF_PROF(prof_, qsa_proj);
    run_group_end(st.g, st.ticket, [&](int, int64_t r0, int64_t r1, int) { combine_rows(st.T, b.blk, r0, r1); });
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
    Buffers& b = *bv_;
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

        if (prof_->track_qsa_overlap && T > 1 && n_pool > TOPK_POOLS)
            record_qsa_pool_overlap(*prof_, b.kv_rows, b.kv_nrows, b.tok_nv, T, n_pool);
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
    Buffers& b = *bv_;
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
                                    b.fa_thr + static_cast<size_t>(tid) * kern::kFaThreadFloats, opt_.fast_math);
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
                kern::fa_softmax_gqa8(b.fa_s + o, r1 - r0, m8, b.fa_ms + o, b.fa_vs + o, b.fa_nm + g * NR + r0,
                                      opt_.fast_math);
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
    ffn_router(T, il, hook);
    ffn_moe(T, il, hook, nullptr);
}

void Qwen4Engine::ffn_router(int T, int il, const OracleHook* hook) {
    Buffers& b = *bv_;
    const LayerWeights& lw = model_.w.layers[static_cast<size_t>(il)];
    char name[64];

    // ---- router + shared-expert gate/up (+ SwiGLU) + shared gate: one group on the mixed input.
    //      The dispatch is memory bound; its time is split between the router and moe_shexp
    //      buckets by the weight bytes each streams.
    {
        auto host_bytes = [&](const TensorView& t) {
            const accel::RowSplit& sp = split_of(t);
            return static_cast<uint64_t>(sp.host_end - sp.host_begin) * kern::weight_ref(t).row_bytes;
        };
        const uint64_t router_bytes = host_bytes(*lw.ffn_gate_inp);
        const uint64_t shexp_bytes =
            host_bytes(*lw.ffn_gate_inp_shexp) + host_bytes(*lw.ffn_gate_shexp) + host_bytes(*lw.ffn_up_shexp);
        ProfSplitScope ps(prof_, ProfOp::router, router_bytes, ProfOp::moe_shexp, shexp_bytes);
        unsigned need = 0;
        for (const TensorView* t : {lw.ffn_gate_inp, lw.ffn_gate_inp_shexp, lw.ffn_gate_shexp, lw.ffn_up_shexp})
            need |= trunk::act_need(t->type);
        const trunk::Acts a = prepare(b.mixed, E, E, T, need);
        Group g;
        add_matrix(g, *lw.ffn_gate_inp, a, b.router, NE);
        add_matrix(g, *lw.ffn_gate_inp_shexp, a, b.sgate, 1);
        add_pair(g, *lw.ffn_gate_shexp, b.sg, *lw.ffn_up_shexp, b.su, a, FS, kEpiSwiglu);
        run_group(g, [&](int, int64_t r0, int64_t r1, int) {
            for (int t = 0; t < T; ++t)
                kern::swiglu_vec(b.sg + static_cast<size_t>(t) * FS + r0, b.su + static_cast<size_t>(t) * FS + r0,
                                 b.sact + static_cast<size_t>(t) * FS + r0, static_cast<int>(r1 - r0));
        });
    }

    // ---- router: softmax over 256 logits, argsort top-8, normalize (clamp 2^-14)
    {
        TF_PROF(prof_, router);
        par_tokens(T, [&](int t) {
            const float* lg = b.router + static_cast<size_t>(t) * NE;
            float* pr = b.probs + static_cast<size_t>(t) * NE;
            kern::softmax_vec(lg, pr, NE);
            int32_t* s = b.sel + static_cast<size_t>(t) * NEU;
            float* w = b.wts + static_cast<size_t>(t) * NEU;
            kern::topk_desc(pr, NE, NEU, s);  // == first 8 of std::sort(DESC) (ggml_argsort_top_k)
            double sum = 0.0;
            for (int k = 0; k < NEU; ++k) {
                w[k] = pr[s[k]];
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
}

void Qwen4Engine::ffn_moe(int T, int il, const OracleHook* hook, Stage* st) {
    Buffers& b = *bv_;
    const LayerWeights& lw = model_.w.layers[static_cast<size_t>(il)];

    // WP-3.2: with the device computing hot experts of a multi-token chunk, the shared-expert down GEMM
    // runs on the host inside the device window (before the MoE join) instead of after it.
    // WP-3.3: that window is a ticket: the begin half below submits the hot experts, computes the host
    // slots and the shared down; ffn_moe_end() joins and runs the weighted sum and the epilogues.
    const bool shexp_overlap = moe_offload_ && T > 1 && !decode_numerics_;
    if (shexp_overlap) {
        Stage local;
        Stage& s = st ? *st : local;
        if (st) s = Stage{};
        s.T = T;
        s.il = il;
        {
            TF_PROF(prof_, moe_ptq1);
            const moe::ExpertSet& es = experts_[static_cast<size_t>(il)];
            uint8_t* on_dev = moe_on_dev_.data() + slot_off_;
            float* dev_out = moe_dev_out_.data() + slot_off_ * static_cast<size_t>(E);
            s.n_dev = accel_->submit_moe_hot_experts(il, T, b.mixed, E, b.sel, on_dev, dev_out);
            s.ticket = s.n_dev > 0 ? accel_->take_ticket() : 0;
            // routed experts (moe_ptq1.cpp): the host's slots (misses + host share), expert-grouped
            moe_->forward_split_host(pool_, es, T, b.mixed, E, b.sel, on_dev, static_cast<int>(slot_off_));
            // shared-expert down GEMM (b.sact -> b.sdown, host rows, no epilogue) inside the device window
            const trunk::Acts a = prepare(b.sact, FS, FS, T, trunk::act_need(lw.ffn_down_shexp->type));
            Group g;
            add_matrix(g, *lw.ffn_down_shexp, a, b.sdown, E);
            if (prof_) prof_->add_bytes(group_bytes(g));
            run_group(g);  // host-only group (the shared expert has no device rows in any map)
            // every used expert's gate, up and down slices are streamed once per chunk
            if (prof_) prof_->add_bytes(static_cast<uint64_t>(moe_->last_experts_used()) * moe::kExpertBytes);
        }
        if (!st) ffn_moe_end(s, hook);
        return;
    }

    {
        TF_PROF(prof_, moe_ptq1);
        // routed experts (moe_ptq1.cpp): FWHT-512 + Q8_0 input, Xbyak PTQ1_0 gate/up + SwiGLU,
        // FWHT-512 + Q8_0 activation, down, router-weighted sum -> b.moe. T == 1 is one dispatch;
        // T > 1 decodes every used expert once for all of its tokens.
        routed_moe(T, il);
        if (prof_) prof_->add_bytes(static_cast<uint64_t>(moe_->last_experts_used()) * moe::kExpertBytes);
    }
    char name[64];
    if (hook) {
        std::snprintf(name, sizeof(name), "ffn_moe_out-%d", il);
        emit(hook, name, b.moe, E, E, T, cur_pos0_);
    }
    {
        TF_PROF(prof_, hc_misc);
        hc_post_coefs(T, b.inj_ffn);
    }
    // ---- shared-expert down + sigmoid shared gate, fused: blk = moe + down * sigmoid(gate) and the
    //      residual combine of the FFN, per chunk of output rows
    {
        TF_PROF(prof_, moe_shexp);
        for (int t = 0; t < T; ++t) b.shg[t] = kern::sigmoid_scalar(b.sgate[t]);
        const trunk::Acts a = prepare(b.sact, FS, FS, T, trunk::act_need(lw.ffn_down_shexp->type));
        Group g;
        add_matrix(g, *lw.ffn_down_shexp, a, b.sdown, E, kEpiShexpOut);
        set_epi_rows(g, kEpiShexpOut, E);
        if (prof_) prof_->add_bytes(group_bytes(g));
        run_group(g, [&](int, int64_t r0, int64_t r1, int) { shexp_out_rows(T, r0, r1); });
    }
    if (hook) {
        std::snprintf(name, sizeof(name), "ffn_out-%d", il);
        emit(hook, name, b.blk, E, E, T, cur_pos0_);
    }
}

// blk = moe + down * sigmoid(gate) (two roundings) and the FFN's residual combine, rows [r0, r1) of every token
void Qwen4Engine::shexp_out_rows(int T, int64_t r0, int64_t r1) {
    Buffers& b = *bv_;
    for (int t = 0; t < T; ++t) {
        const __m256 gv = _mm256_set1_ps(b.shg[t]);
        const float* m = b.moe + static_cast<size_t>(t) * E;
        const float* d = b.sdown + static_cast<size_t>(t) * E;
        float* o = b.blk + static_cast<size_t>(t) * E;
        int64_t i = r0;
        for (; i + 8 <= r1; i += 8)  // sh = d * g; o = m + sh (two roundings)
            _mm256_storeu_ps(o + i, _mm256_add_ps(_mm256_loadu_ps(m + i), _mm256_mul_ps(_mm256_loadu_ps(d + i), gv)));
        for (; i < r1; ++i) {
            const float sh = d[i] * b.shg[t];
            o[i] = m[i] + sh;
        }
    }
    combine_rows(T, b.blk, r0, r1);
}

void Qwen4Engine::ffn_moe_end(Stage& s, const OracleHook* hook) {
    Buffers& b = *bv_;
    const int T = s.T;
    {
        TF_PROF(prof_, moe_ptq1);
        if (s.ticket) accel_->wait_ticket(s.ticket);  // device hot experts are in moe_dev_out_ from here on
        moe_->forward_split_sum(pool_, T, b.wts, moe_on_dev_.data() + slot_off_, moe_dev_out_.data() + slot_off_ * static_cast<size_t>(E),
                                b.moe, E, static_cast<int>(slot_off_));
    }
    char name[64];
    if (hook) {
        std::snprintf(name, sizeof(name), "ffn_moe_out-%d", s.il);
        emit(hook, name, b.moe, E, E, T, cur_pos0_);
    }
    {
        TF_PROF(prof_, hc_misc);
        hc_post_coefs(T, b.inj_ffn);
    }
    {
        // the down rows are final (computed during the device window): same epilogue, element for element
        TF_PROF(prof_, moe_shexp);
        for (int t = 0; t < T; ++t) b.shg[t] = kern::sigmoid_scalar(b.sgate[t]);
        constexpr int64_t kStep = 64;
        pool_.parallel_for((E + kStep - 1) / kStep, [&](int64_t c0, int64_t c1, int) {
            for (int64_t c = c0; c < c1; ++c) shexp_out_rows(T, c * kStep, std::min<int64_t>(E, (c + 1) * kStep));
        });
    }
    if (hook) {
        std::snprintf(name, sizeof(name), "ffn_out-%d", s.il);
        emit(hook, name, b.blk, E, E, T, cur_pos0_);
    }
}

void Qwen4Engine::init_moe_offload() {
    moe_offload_ = accel_ && accel_->supports_moe_offload();
    if (!moe_offload_) return;
    const size_t S = static_cast<size_t>(b_->Tmax) * NEU;
    moe_on_dev_.assign(S, 0);
    moe_dev_out_.assign(S * static_cast<size_t>(E), 0.0f);
}

void Qwen4Engine::routed_moe(int T, int il) {
    Buffers& b = *bv_;
    const moe::ExpertSet& es = experts_[static_cast<size_t>(il)];
    if (!moe_offload_) {
        moe_->forward(pool_, es, T, b.mixed, E, b.sel, b.wts, b.moe, E);
        return;
    }
    // WP-3.1: the device starts the resident hot experts of the top-8 BEFORE the host computes the
    // cold misses; the join runs right after the host's last expert, then the router-weighted sum
    // (router order, host and device slots mixed) is bit-identical to the host-only path.
    uint8_t* on_dev = moe_on_dev_.data() + slot_off_;
    float* dev_out = moe_dev_out_.data() + slot_off_ * static_cast<size_t>(E);
    const int n_dev = accel_->submit_moe_hot_experts(il, T, b.mixed, E, b.sel, on_dev, dev_out);
    struct Join {
        accel::AcceleratorBackend* be;
        static void run(void* u) { static_cast<Join*>(u)->be->wait_moe_hot_experts(); }
    } join{accel_};
    moe_->forward_split(pool_, es, T, b.mixed, E, b.sel, b.wts, on_dev, n_dev > 0 ? &Join::run : nullptr, &join, dev_out, b.moe, E);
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
        for (int r = 0; r < n_rows; ++r) {
            const float* x = res_rows + static_cast<size_t>(r) * HCD;
            float sc[HC];
            kern::rms_scale_rows(x, E, HC, E, EPS, sc);
            kern::hc_norm_apply(x, sc, nw, b.hxn + static_cast<size_t>(r) * HCD, E, HC);
        }
    }
    {
        TF_PROF(prof_, hc_gemv);
        const trunk::Acts a = prepare(b.hxn, HCD, HCD, n_rows, trunk::act_need(W.output_hc_down->type));
        Group g;
        add_matrix(g, *W.output_hc_down, a, b.hlo, LR);
        if (prof_) prof_->add_bytes(group_bytes(g));
        run_group(g);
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
        const trunk::Acts a = prepare(b.hlo, LR, LR, n_rows, trunk::act_need(W.output_hc_up->type));
        Group g;
        add_streams(g, *W.output_hc_up, a, b.hgate, HCD, HC, kEpiPreGated);
        if (prof_) prof_->add_bytes(group_bytes(g));
        const float scale = 1.0f / static_cast<float>(HC);
        PreGatedTile pt{b.hxn, b.hres_norm, scale, opt_.fast_math};
        set_tile_epi(g, &PreGatedTile::run, &pt);
        run_group(g, [&](int, int64_t r0, int64_t r1, int) {
            for (int r = 0; r < n_rows; ++r)
                kern::hc_pre_gated_range(b.hxn + static_cast<size_t>(r) * HCD, b.hgate + static_cast<size_t>(r) * HCD,
                                         b.hres_norm + static_cast<size_t>(r) * E, E, HC, scale, static_cast<int>(r0),
                                         static_cast<int>(r1), opt_.fast_math);
        });
    }
    {
        TF_PROF(prof_, lm_head);
        const trunk::Acts a = prepare(b.hres_norm, E, E, n_rows, trunk::act_need(W.output->type));
        Group g;
        add_matrix(g, *W.output, a, logits, NV);
        if (prof_) prof_->add_bytes(group_bytes(g));
        run_group(g);
    }
}

}  // namespace tritfabric
