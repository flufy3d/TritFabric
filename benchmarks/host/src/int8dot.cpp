// int8 dot throughput: vpmaddubsw + vpmaddwd.
//
// MAC convention used everywhere in this harness: one MAC is one
// (weight, activation) product accumulated into the dot product. One
// vpmaddubsw ymm covers 32 such products; the following vpmaddwd widens the
// 16 int16 pair-sums into int32 lanes and is part of the reduction, not 16
// extra MACs.
//
// Three working-set sizes are measured so the compute ceiling and the DRAM
// ceiling can be told apart:
//   l1    - 32 KiB per thread   (issue-rate ceiling)
//   l3    - 2 MiB per thread    (24 MiB shared at 12 threads)
//   dram  - 16 MiB per thread   (192 MiB shared; 1 MAC/byte, so this is a
//                                pure bandwidth measurement)
#include <cstdio>
#include <cstring>

#include "bench.h"
#include "common.h"

namespace {
volatile int32_t g_sink_i32 = 0;
}

void run_int8(size_t per_thread_bytes, double target_seconds, int nthreads, int reps,
              const char* variant, std::vector<tf::Int8Row>& out) {
    // 8-wide unroll; trim to a multiple of 8 vectors
    size_t vecs = per_thread_bytes / 32;
    vecs -= vecs % 8;
    if (vecs < 60) return;

    // Each thread streams its own private copy, so there is no cross-thread
    // sharing that could turn this into a cache-coherence test.
    std::vector<void*> wbuf((size_t)nthreads, nullptr);
    for (int t = 0; t < nthreads; ++t) {
        wbuf[(size_t)t] = tf::alloc64(vecs * 32);
        uint8_t* p = (uint8_t*)wbuf[(size_t)t];
        tf::SplitMix64 rng(0x1234ull + (uint64_t)t * 7919ull);
        for (size_t i = 0; i < vecs * 32; i += 8) {
            uint64_t r = rng.next();
            std::memcpy(p + i, &r, 8);
        }
        tf::commit_pages(p, vecs * 32);
    }
    alignas(64) static int8_t qbuf[4096];
    {
        tf::SplitMix64 rng(0xBEEFull);
        for (size_t i = 0; i < sizeof(qbuf); i += 8) {
            uint64_t r = rng.next();
            std::memcpy(qbuf + i, &r, 8);
        }
    }

    const __m256i ones = _mm256_set1_epi16(1);

    // Six accumulators with the loads written inline: eight accumulators plus
    // eight preloaded weight vectors exceed the 16 YMM registers, and MSVC then
    // spills every accumulator to the stack (store-forwarding bound). Six
    // chains hide the 5-cycle vpmaddwd latency at one vpmaddubsw per cycle.
    auto pass = [&](int t, uint64_t iters) {
        const uint8_t* w = (const uint8_t*)wbuf[(size_t)t];
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        __m256i a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        for (uint64_t it = 0; it < iters; ++it) {
            for (size_t j = 0; j < vecs; j += 8) {
                const uint8_t* qp = (const uint8_t*)qbuf + ((j & 127) * 32);
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*)(w + (j + 0) * 32)),
                                         _mm256_load_si256((const __m256i*)(qp + 0 * 32))), ones));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*)(w + (j + 1) * 32)),
                                         _mm256_load_si256((const __m256i*)(qp + 1 * 32))), ones));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*)(w + (j + 2) * 32)),
                                         _mm256_load_si256((const __m256i*)(qp + 2 * 32))), ones));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*)(w + (j + 3) * 32)),
                                         _mm256_load_si256((const __m256i*)(qp + 3 * 32))), ones));
                a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*)(w + (j + 4) * 32)),
                                         _mm256_load_si256((const __m256i*)(qp + 4 * 32))), ones));
                a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*)(w + (j + 5) * 32)),
                                         _mm256_load_si256((const __m256i*)(qp + 5 * 32))), ones));
                a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*)(w + (j + 6) * 32)),
                                         _mm256_load_si256((const __m256i*)(qp + 6 * 32))), ones));
                a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*)(w + (j + 7) * 32)),
                                         _mm256_load_si256((const __m256i*)(qp + 7 * 32))), ones));
            }
        }
        __m256i s = _mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3)),
                                     _mm256_add_epi32(_mm256_add_epi32(a4, a5), _mm256_add_epi32(a6, a7)));
        g_sink_i32 += tf::hsum_i32_8(s);
    };

    tf::Int8Row row;
    row.variant = variant;
    row.threads = nthreads;
    row.working_set_bytes = (double)per_thread_bytes * nthreads;

    std::printf("  int8 dot %s: %.1f KiB/thread, %.1f MiB total, target %.2f s\n",
                variant, per_thread_bytes / 1024.0, row.working_set_bytes / 1048576.0,
                target_seconds);

    for (int r = 0; r < reps; ++r) {
        std::atomic<uint64_t> passes{0};
        std::atomic<uint64_t> maddubs{0};
        const double sec = tf::timed_parallel(
            nthreads, (int64_t)nthreads, [&](int t, int64_t, int64_t) {
                // ~64k maddubs between clock reads: QueryPerformanceCounter is
                // slow enough that per-pass timing would dominate a small
                // working set.
                const uint64_t chunk = std::max<uint64_t>(8, 65536 / vecs);
                const double t0 = tf::now_s();
                uint64_t n = 0;
                do {
                    pass(t, chunk);
                    n += chunk;
                } while (tf::now_s() - t0 < target_seconds);
                passes.fetch_add(n, std::memory_order_relaxed);
                maddubs.fetch_add(n * (uint64_t)vecs, std::memory_order_relaxed);
            });

        const double macs_total = (double)maddubs.load() * 32.0;
        const double gmacs = macs_total / sec / 1e9;
        const double gbs   = (double)per_thread_bytes * (double)passes.load() / sec / 1e9;
        row.macs = macs_total;
        row.reps_gmacs.push_back(gmacs);
        row.reps_gbs.push_back(gbs);
        // vpmaddubsw retired per cycle per thread, using the nominal 3.3 GHz.
        row.maddubs_per_cycle_core = (double)maddubs.load() / (double)nthreads / (sec * 3.3e9);

        std::printf("    rep%d  %8.3f s  %8.2f GMAC/s  %7.2f GB/s  (%.2f maddubs/cyc/thread)\n",
                    r + 1, sec, gmacs, gbs, row.maddubs_per_cycle_core);
    }

    for (int t = 0; t < nthreads; ++t) tf::free64(wbuf[(size_t)t]);

    row.median_gmacs = tf::median_of(row.reps_gmacs);
    row.median_gbs   = tf::median_of(row.reps_gbs);
    out.push_back(row);
}
