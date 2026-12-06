// WP-1.1 acceptance test: GGUF zero-copy loader + Qwen4 weight binding,
// static workspace, and spin-barrier thread pool — on the REAL target model.
//
// Usage: test_gguf_and_pool [path/to/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf]
#include <windows.h>
#include <psapi.h>

#include <intrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include "tritfabric/config.hpp"
#include "tritfabric/gguf_loader.hpp"
#include "tritfabric/tensor_types.hpp"
#include "tritfabric/thread_pool.hpp"
#include "tritfabric/workspace.hpp"

#ifndef TRITFABRIC_MODEL_GGUF
#define TRITFABRIC_MODEL_GGUF "E:/Projects/TritFabric/models/qwen4-ternary/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf"
#endif

// ---- Global allocation counter (proves zero heap use on hot paths) --------
static std::atomic<uint64_t> g_heap_allocs{0};

void* operator new(size_t n) {
    g_heap_allocs.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](size_t n) {
    g_heap_allocs.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }
void operator delete[](void* p, size_t) noexcept { std::free(p); }

using namespace tritfabric;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

double now_ms() {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return static_cast<double>(c.QuadPart) * 1e3 / static_cast<double>(f.QuadPart);
}

struct Mem {
    double ws_mib, peak_ws_mib, private_mib;
};
Mem mem_now() {
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc));
    constexpr double M = 1024.0 * 1024.0;
    return {static_cast<double>(pmc.WorkingSetSize) / M, static_cast<double>(pmc.PeakWorkingSetSize) / M,
            static_cast<double>(pmc.PrivateUsage) / M};
}

double process_cpu_ms() {
    FILETIME c, e, k, u;
    GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u);
    auto t = [](FILETIME f) { return (static_cast<uint64_t>(f.dwHighDateTime) << 32) | f.dwLowDateTime; };
    return static_cast<double>(t(k) + t(u)) / 1e4;
}

// Number of pages among `n` evenly spaced samples of [p, p+bytes) that are in
// this process's working set (i.e. have been faulted in).
size_t resident_samples(const void* p, uint64_t bytes, size_t n) {
    std::vector<PSAPI_WORKING_SET_EX_INFORMATION> info(n);
    const uint64_t stride = bytes / n;
    for (size_t i = 0; i < n; ++i)
        info[i].VirtualAddress = const_cast<uint8_t*>(static_cast<const uint8_t*>(p) + i * stride);
    if (!QueryWorkingSetEx(GetCurrentProcess(), info.data(), static_cast<DWORD>(n * sizeof(info[0])))) return n;
    size_t r = 0;
    for (auto& x : info) r += x.VirtualAttributes.Valid ? 1 : 0;
    return r;
}

// ---------------------------------------------------------------------------
void test_block_layouts() {
    std::printf("[a] block layouts\n");
    std::printf("  PTQ1_0=%zu B/%d  Q4_K=%zu B/%d  Q6_K=%zu B/%d  Q5_0=%zu B/%d  Q8_0=%zu B/%d\n",
                sizeof(BlockPTQ1_0), QK_PTQ1_0, sizeof(BlockQ4_K), QK_K, sizeof(BlockQ6_K), QK_K,
                sizeof(BlockQ5_0), QK5_0, sizeof(BlockQ8_0), QK8_0);
    static_assert(static_cast<uint32_t>(GgmlType::F32) == 0 && static_cast<uint32_t>(GgmlType::F16) == 1);
    static_assert(static_cast<uint32_t>(GgmlType::Q5_0) == 6 && static_cast<uint32_t>(GgmlType::Q8_0) == 8);
    static_assert(static_cast<uint32_t>(GgmlType::Q4_K) == 12 && static_cast<uint32_t>(GgmlType::Q6_K) == 14);
    static_assert(static_cast<uint32_t>(GgmlType::BF16) == 30 && static_cast<uint32_t>(GgmlType::PTQ1_0) == 143);
    constexpr int64_t ne_exp[4] = {2048, 512, 256, 1};
    static_assert(tensor_nbytes(GgmlType::PTQ1_0, ne_exp) == 2048ull / 128 * 28 * 512 * 256);  // 58.7 MB / layer
    static_assert(bf16_to_f32(0x3f80) == 1.0f && bf16_to_f32(0xc000) == -2.0f);
    CHECK(f16_to_f32(0x3c00) == 1.0f);
    CHECK(f16_to_f32(0xc000) == -2.0f);
    CHECK(f16_to_f32(0x7bff) == 65504.0f);
}

// ---------------------------------------------------------------------------
void test_gguf(const char* path) {
    std::printf("[b] zero-copy GGUF load: %s\n", path);
    const Mem m0 = mem_now();
    const double t0 = now_ms();
    GgufFile g(path);
    const double t1 = now_ms();
    const ModelHParams hp = read_hparams(g);
    const double t2 = now_ms();
    const Qwen4Weights w = bind_qwen4_weights(g);
    const double t3 = now_ms();
    const Mem m1 = mem_now();
    const double load_ms = t3 - t0;
    std::printf("  load total %.2f ms (parse+map %.2f, hparams %.3f, bind %.3f)  gate < 3000 ms, target < 1000 ms\n",
                load_ms, t1 - t0, t2 - t1, t3 - t2);
    CHECK(load_ms < 3000.0);

    // File / header shape
    std::printf("  size=%llu B  version=%u  header=%llu B  data_off=%llu  align=%u\n",
                static_cast<unsigned long long>(g.file_size()), g.version(),
                static_cast<unsigned long long>(g.header_bytes()), static_cast<unsigned long long>(g.data_offset()),
                g.alignment());
    CHECK(g.file_size() == cfg::GGUF_FILE_SIZE);
    CHECK(g.version() == cfg::GGUF_VERSION);
    CHECK(g.tensors().size() == cfg::GGUF_TENSOR_COUNT);
    CHECK(w.n_bound == cfg::GGUF_TENSOR_COUNT);

    uint64_t sum = 0;
    for (auto& t : g.tensors()) sum += t.nbytes;
    std::printf("  tensors=%zu bound=%u  tensor bytes=%llu (== file - data_off: %s)\n", g.tensors().size(), w.n_bound,
                static_cast<unsigned long long>(sum), sum == g.file_size() - g.data_offset() ? "yes" : "NO");
    CHECK(sum == g.file_size() - g.data_offset());

    // Duplicate-key, first-wins
    std::printf("  metadata: raw=%llu unique=%zu duplicates=%zu\n", static_cast<unsigned long long>(g.n_kv_raw()),
                g.kvs().size(), g.duplicate_keys().size());
    CHECK(g.n_kv_raw() == cfg::GGUF_KV_COUNT_RAW);
    CHECK(g.kvs().size() == cfg::GGUF_KV_COUNT);
    CHECK(g.duplicate_keys().size() == cfg::GGUF_KV_DUPLICATES);
    for (const GgufKV& d : g.duplicate_keys()) {
        const GgufKV* first = g.find_kv(d.key);
        CHECK(first != nullptr);
        if (!first) continue;
        // The kept entry must be the earlier one, of the same type.
        CHECK(first->index < d.index);
        CHECK(first->type == d.type);
        std::printf("    dup '%.*s': kept KV #%llu, dropped KV #%llu\n", static_cast<int>(d.key.size()), d.key.data(),
                    static_cast<unsigned long long>(first->index), static_cast<unsigned long long>(d.index));
    }
    CHECK(g.get_u32("prism.hadamard.block_size").value_or(0) == 512);
    CHECK(g.get_u32("awzeal.ptq1.group_size").value_or(0) == 128);
    CHECK(g.get_str("awzeal.quant.policy").value_or("") == "qwen4-mote-ptq1-kl-qat");
    CHECK(g.get_str("general.architecture").value_or("") == "qwen4exp");
    CHECK(g.get_arr_str("tokenizer.ggml.tokens", 0).value_or("") == "!");

    // Hparams + PLE hash constants (read_hparams already threw on mismatch)
    CHECK(hp.n_layer == 40 && hp.n_embd == 2048 && hp.n_vocab == 248320);
    CHECK(hp.ple_ngram == 3 && hp.ple_heads_per_ngram == 8 && hp.ple_head_dim == 128);
    CHECK(hp.ple_multipliers[0] == 23703573157769ull && hp.ple_multipliers[1] == 20109073645365ull &&
          hp.ple_multipliers[2] == 8052911324071ull);
    CHECK(hp.ple_head_offsets[15] == 150002747u && hp.ple_head_vocab[15] == 10000339u);
    CHECK(hp.ple_eos_token == 248044u && hp.ple_image_token == 248056u);
    uint64_t acc = 0;
    bool prefix_ok = true;
    for (int h = 0; h < cfg::PLE_N_HEADS; ++h) {
        prefix_ok &= hp.ple_head_offsets[h] == acc;
        acc += hp.ple_head_vocab[h];
    }
    CHECK(prefix_ok);
    CHECK(acc <= static_cast<uint64_t>(w.per_layer_token_embd->ne[1]));
    std::printf("  hparams: eps=%g theta=%g rope_dims=%u sections={%d,%d,%d,%d} PLE mult={%llu,%llu,%llu} rows used %llu/%lld\n",
                static_cast<double>(hp.rms_eps), static_cast<double>(hp.rope_theta), hp.rope_dims, hp.rope_sections[0],
                hp.rope_sections[1], hp.rope_sections[2], hp.rope_sections[3],
                static_cast<unsigned long long>(hp.ple_multipliers[0]), static_cast<unsigned long long>(hp.ple_multipliers[1]),
                static_cast<unsigned long long>(hp.ple_multipliers[2]), static_cast<unsigned long long>(acc),
                static_cast<long long>(w.per_layer_token_embd->ne[1]));

    // Per-kind binding completeness
    using M = const TensorView* LayerWeights::*;
    const M common[] = {&LayerWeights::hc_attn_norm, &LayerWeights::hc_attn_up, &LayerWeights::hc_attn_down_inject,
                        &LayerWeights::hc_ffn_norm, &LayerWeights::hc_ffn_up, &LayerWeights::hc_ffn_down_inject,
                        &LayerWeights::ffn_gate_inp, &LayerWeights::ffn_gate_inp_shexp, &LayerWeights::ffn_gate_shexp,
                        &LayerWeights::ffn_up_shexp, &LayerWeights::ffn_down_shexp, &LayerWeights::ffn_gate_exps,
                        &LayerWeights::ffn_up_exps, &LayerWeights::ffn_down_exps};
    const M gdn[] = {&LayerWeights::attn_qkv_gate, &LayerWeights::ssm_a, &LayerWeights::ssm_beta_alpha,
                     &LayerWeights::ssm_conv1d, &LayerWeights::ssm_dt_bias, &LayerWeights::ssm_norm, &LayerWeights::ssm_out};
    const M qsa[] = {&LayerWeights::attn_q, &LayerWeights::attn_k, &LayerWeights::attn_v, &LayerWeights::attn_output,
                     &LayerWeights::attn_q_norm, &LayerWeights::attn_k_norm, &LayerWeights::idx_q_proj,
                     &LayerWeights::idx_k_proj, &LayerWeights::idx_q_norm, &LayerWeights::idx_k_norm};
    const M ple[] = {&LayerWeights::ple_conv1d, &LayerWeights::ple_key, &LayerWeights::ple_value,
                     &LayerWeights::ple_norm_conv, &LayerWeights::ple_norm_key, &LayerWeights::ple_norm_query};
    auto all_set = [](const LayerWeights& lw, const M* ms, size_t n, bool want) {
        for (size_t i = 0; i < n; ++i)
            if ((lw.*ms[i] != nullptr) != want) return false;
        return true;
    };
    int n_gdn = 0, n_qsa = 0, n_ple = 0, n_moe = 0, n_ptrs = 6;
    bool layout_ok = true;
    for (int il = 0; il < cfg::N_LAYERS; ++il) {
        const LayerWeights& lw = w.layers[il];
        const bool full = cfg::is_full_attn_layer(il);
        layout_ok &= (lw.kind == LayerKind::QSA) == full;
        layout_ok &= all_set(lw, common, std::size(common), true);
        layout_ok &= all_set(lw, gdn, std::size(gdn), !full);
        layout_ok &= all_set(lw, qsa, std::size(qsa), full);
        layout_ok &= all_set(lw, ple, std::size(ple), il == cfg::PLE_LAYER);
        n_moe += lw.ffn_gate_exps && lw.ffn_up_exps && lw.ffn_down_exps && lw.ffn_gate_inp ? 1 : 0;
        n_gdn += lw.attn_qkv_gate ? 1 : 0;
        n_qsa += lw.attn_q ? 1 : 0;
        n_ple += lw.ple_key ? 1 : 0;
        n_ptrs += static_cast<int>(std::size(common)) + (full ? static_cast<int>(std::size(qsa)) : static_cast<int>(std::size(gdn))) +
                  (lw.ple_key ? static_cast<int>(std::size(ple)) : 0);
    }
    const bool globals_ok = w.token_embd && w.per_layer_token_embd && w.output_hc_norm && w.output_hc_down &&
                            w.output_hc_up && w.output;
    std::printf("  layers: GDN=%d QSA=%d PLE=%d MoE=%d  non-null weight pointers=%d  schedule/layout %s\n", n_gdn,
                n_qsa, n_ple, n_moe, n_ptrs, layout_ok && globals_ok ? "ok" : "BAD");
    CHECK(n_gdn == 30 && n_qsa == 10 && n_ple == 1 && n_moe == 40);
    CHECK(n_ptrs == static_cast<int>(cfg::GGUF_TENSOR_COUNT));
    CHECK(layout_ok && globals_ok);

    const TensorView* pe = w.per_layer_token_embd;
    const double ple_gib = static_cast<double>(pe->nbytes) / (1024.0 * 1024.0 * 1024.0);
    std::printf("  per_layer_token_embd: %s [%lld x %lld] %.3f GiB @ file+%llu\n", ggml_type_name(pe->type),
                static_cast<long long>(pe->ne[0]), static_cast<long long>(pe->ne[1]), ple_gib,
                static_cast<unsigned long long>(pe->file_offset));
    CHECK(pe->type == GgmlType::Q5_0);
    CHECK(std::fabs(ple_gib - 13.113) < 0.0005);

    // Type histogram
    uint64_t by_type[256] = {};
    for (auto& t : g.tensors()) by_type[static_cast<uint32_t>(t.type) & 0xff] += t.nbytes;
    std::printf("  bytes by type:");
    for (GgmlType t : {GgmlType::F32, GgmlType::BF16, GgmlType::Q4_K, GgmlType::Q5_0, GgmlType::Q6_K, GgmlType::PTQ1_0})
        std::printf(" %s=%.3fGiB", ggml_type_name(t),
                    static_cast<double>(by_type[static_cast<uint32_t>(t) & 0xff]) / (1024.0 * 1024.0 * 1024.0));
    std::printf("\n");

    // [c] RSS — PLE (and all weights) must still be demand-paged
    std::printf("[c] memory after load\n");
    const size_t kSamples = 4096;
    const size_t ple_res = resident_samples(pe->data, pe->nbytes, kSamples);
    const size_t exp_res = resident_samples(w.layers[0].ffn_up_exps->data, w.layers[0].ffn_up_exps->nbytes, 256);
    std::printf("  working set %.1f MiB (before %.1f), peak WS %.1f MiB, private %.1f MiB  gate < 500 MiB\n", m1.ws_mib,
                m0.ws_mib, m1.peak_ws_mib, m1.private_mib);
    std::printf("  resident PLE pages: %zu/%zu sampled; resident blk.0 up_exps pages: %zu/256\n", ple_res, kSamples, exp_res);
    CHECK(m1.ws_mib < 500.0);
    CHECK(m1.peak_ws_mib < 500.0);
    CHECK(ple_res == 0);

    // Demand-page a handful of PLE rows (one per head) and decode one Q5_0 scale each.
    const uint64_t row_bytes = static_cast<uint64_t>(pe->ne[0]) / QK5_0 * sizeof(BlockQ5_0);  // 88 B
    const auto* base = static_cast<const uint8_t*>(pe->data);
    double scale_sum = 0.0;
    bool finite = true;
    for (int h = 0; h < cfg::PLE_N_HEADS; ++h) {
        const uint64_t row = hp.ple_head_offsets[h] + 12345u % hp.ple_head_vocab[h];
        const auto* blk = reinterpret_cast<const BlockQ5_0*>(base + row * row_bytes);
        const float d = f16_to_f32(blk->d);
        finite &= std::isfinite(d);
        scale_sum += std::fabs(d);
    }
    const Mem m2 = mem_now();
    std::printf("  touched 16 PLE rows: WS %.1f -> %.1f MiB (+%.2f MiB), sum|d|=%.4g\n", m1.ws_mib, m2.ws_mib,
                m2.ws_mib - m1.ws_mib, scale_sum);
    CHECK(finite && scale_sum > 0.0);
    CHECK(m2.ws_mib - m1.ws_mib < 16.0);
}

// ---------------------------------------------------------------------------
void test_workspace() {
    std::printf("[d] workspace\n");
    Workspace lp(4u << 20, /*try_large_pages=*/true);
    std::printf("  large-page request: %s (capacity %zu B)\n", lp.large_pages() ? "granted" : "fallback to 4 KiB pages",
                lp.capacity());
    CHECK(lp.base() != nullptr);

    Workspace ws(64u << 20);
    ws.prefault();
    CHECK((reinterpret_cast<uintptr_t>(ws.base()) & 63) == 0);
    const size_t sizes[] = {1, 3, 63, 64, 65, 1000, 4097, 12288 * 4, 7};
    std::vector<void*> first;
    first.reserve(64);
    const uint64_t allocs0 = g_heap_allocs.load();
    bool aligned = true, deterministic = true;
    void* pass0[std::size(sizes) + 1] = {};
    for (int pass = 0; pass < 1000; ++pass) {
        ws.reset();
        int k = 0;
        for (size_t s : sizes) {
            void* p = ws.alloc_bytes(s);
            aligned &= (reinterpret_cast<uintptr_t>(p) & 63) == 0;
            if (pass == 0) pass0[k] = p;
            else deterministic &= pass0[k] == p;
            ++k;
        }
        float* f = ws.alloc<float>(2048, 4096);
        aligned &= (reinterpret_cast<uintptr_t>(f) & 4095) == 0;
        if (pass == 0) pass0[k] = f;
        else deterministic &= pass0[k] == f;
        const size_t m = ws.mark();
        (void)ws.alloc<double>(100);
        ws.rewind(m);
        deterministic &= ws.mark() == m;
    }
    const uint64_t heap = g_heap_allocs.load() - allocs0;
    CHECK(aligned);
    CHECK(deterministic);
    CHECK(heap == 0);
    ws.reset();
    CHECK(ws.try_alloc_bytes(ws.capacity() + 1) == nullptr);
    CHECK(ws.try_alloc_bytes(ws.capacity()) == ws.base());
    CHECK(ws.try_alloc_bytes(1) == nullptr);
    std::printf("  64B alignment %s, reset determinism %s, heap allocs during 1000 reset cycles: %llu, high water %zu B\n",
                aligned ? "ok" : "BAD", deterministic ? "ok" : "BAD", static_cast<unsigned long long>(heap),
                ws.high_water());
}

// ---------------------------------------------------------------------------
struct LatStats {
    double median, p99, mean, min;
};

LatStats barrier_latency(ThreadPool& pool, int active, int iters) {
    const double tpu = tsc_ticks_per_us();
    std::vector<double> us(static_cast<size_t>(iters));
    auto empty = [](int64_t, int64_t, int) {};
    for (int i = 0; i < 2000; ++i) pool.parallel_for(active, empty, active);  // warm-up
    for (int i = 0; i < iters; ++i) {
        const uint64_t t0 = __rdtsc();
        pool.parallel_for(active, empty, active);
        const uint64_t t1 = __rdtsc();
        us[static_cast<size_t>(i)] = static_cast<double>(t1 - t0) / tpu;
    }
    double mean = 0;
    for (double v : us) mean += v;
    mean /= iters;
    std::sort(us.begin(), us.end());
    return {us[us.size() / 2], us[static_cast<size_t>(iters * 0.99)], mean, us.front()};
}

void test_thread_pool() {
    std::printf("[e] thread pool (TSC %.1f ticks/us)\n", tsc_ticks_per_us());
    {
        ThreadPool pool({.n_threads = 8, .spin_us = 2000, .pin_threads = true});
        std::printf("  pool: %d threads, %d physical cores detected\n", pool.n_threads(), pool.n_physical_cores());
        CHECK(pool.n_physical_cores() == 6);

        const int64_t N = 1'000'003;
        std::vector<uint32_t> hits(static_cast<size_t>(N));
        for (int active : {1, 4, 6, 8}) {
            std::fill(hits.begin(), hits.end(), 0u);
            std::atomic<uint32_t> tid_mask{0};
            for (int rep = 0; rep < 50; ++rep) {
                pool.parallel_for(
                    N,
                    [&](int64_t b, int64_t e, int tid) {
                        tid_mask.fetch_or(1u << tid, std::memory_order_relaxed);
                        for (int64_t i = b; i < e; ++i) hits[static_cast<size_t>(i)] += 1;
                    },
                    active);
            }
            bool exact = std::all_of(hits.begin(), hits.end(), [](uint32_t h) { return h == 50; });
            // Tiny n: some threads get empty ranges, but every item still exactly once.
            std::vector<int> tiny(3, 0);
            pool.parallel_for(3, [&](int64_t b, int64_t e, int) { for (int64_t i = b; i < e; ++i) tiny[static_cast<size_t>(i)]++; }, active);
            exact &= tiny[0] == 1 && tiny[1] == 1 && tiny[2] == 1;
            std::atomic<int> runs{0};
            pool.run([&](int, int n) { if (n == active) runs.fetch_add(1); }, active);
            const uint32_t want_mask = active >= 32 ? ~0u : ((1u << active) - 1);
            std::printf("  active=%d: 50x %lld items exact-once %s, tid coverage 0x%02x %s, run() x%d\n", active,
                        static_cast<long long>(N), exact ? "ok" : "BAD", tid_mask.load(),
                        tid_mask.load() == want_mask ? "ok" : "BAD", runs.load());
            CHECK(exact);
            CHECK(tid_mask.load() == want_mask);
            CHECK(runs.load() == active);
        }

        // Zero heap allocation on the dispatch hot path
        auto empty = [](int64_t, int64_t, int) {};
        const uint64_t a0 = g_heap_allocs.load();
        for (int i = 0; i < 10000; ++i) pool.parallel_for(1 << 20, empty, 1 + i % 8);
        const uint64_t heap = g_heap_allocs.load() - a0;
        std::printf("  heap allocs over 10000 mixed-active dispatches: %llu\n", static_cast<unsigned long long>(heap));
        CHECK(heap == 0);

        // Idle: workers must stop spinning and sleep in WaitOnAddress.
        pool.set_spin_us(200);
        pool.parallel_for(8, empty, 8);
        Sleep(50);  // > spin budget: everyone is now asleep
        const double c0 = process_cpu_ms();
        Sleep(300);
        const double idle_cpu = process_cpu_ms() - c0;
        const uint64_t w0 = pool.wake_count();
        const uint64_t t0 = __rdtsc();
        std::atomic<int> sum{0};
        pool.parallel_for(8, [&](int64_t b, int64_t e, int) { sum.fetch_add(static_cast<int>(e - b)); }, 8);
        const double wake_us = static_cast<double>(__rdtsc() - t0) / tsc_ticks_per_us();
        std::printf("  idle 300 ms: process CPU %.1f ms (spinning would be ~2100 ms); cold wake dispatch %.1f us, wakes %llu\n",
                    idle_cpu, wake_us, static_cast<unsigned long long>(pool.wake_count() - w0));
        CHECK(idle_cpu < 60.0);
        CHECK(sum.load() == 8);
        CHECK(pool.wake_count() - w0 == 1);
    }

    // Latency microbenchmark: dedicated decode-shaped pool (6 threads, 1 per physical core).
    {
        ThreadPool pool6({.n_threads = 6, .spin_us = 2000, .pin_threads = true});
        const LatStats s6 = barrier_latency(pool6, 6, 10000);
        std::printf("  empty barrier round-trip, 6 threads (1/phys core), 10000 iters: median %.3f us  p99 %.3f us  mean %.3f us  min %.3f us  gate median < 1.0 us\n",
                    s6.median, s6.p99, s6.mean, s6.min);
        CHECK(s6.median < 1.0);
        const LatStats s4 = barrier_latency(pool6, 4, 10000);
        std::printf("  empty barrier round-trip, 4 of 6 threads: median %.3f us  p99 %.3f us\n", s4.median, s4.p99);
    }
    {
        ThreadPool pool12({.n_threads = 12, .spin_us = 2000, .pin_threads = true});
        const LatStats s12 = barrier_latency(pool12, 12, 10000);
        std::printf("  empty barrier round-trip, 12 threads (with HT siblings): median %.3f us  p99 %.3f us (info)\n",
                    s12.median, s12.p99);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : TRITFABRIC_MODEL_GGUF;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        test_block_layouts();
        test_gguf(path);
        test_workspace();
        test_thread_pool();
    } catch (const std::exception& e) {
        std::printf("  FAIL: exception: %s\n", e.what());
        ++g_failures;
    }
    std::printf("%s (%d failure%s)\n", g_failures ? "FAILED" : "PASSED", g_failures, g_failures == 1 ? "" : "s");
    return g_failures ? 1 : 0;
}
