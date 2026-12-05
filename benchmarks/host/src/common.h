// Shared utilities for the G1 host microbenchmarks.
//
// Measurement harness only: no llama.cpp headers, no llama.cpp linkage.
#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>
#include <powrprof.h>
#pragma comment(lib, "powrprof.lib")
#include <intrin.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <thread>
#include <vector>

namespace tf {

// ---------------------------------------------------------------- timing ---

inline double now_s() {
    static const double inv = [] {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return 1.0 / (double)f.QuadPart;
    }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * inv;
}

// ------------------------------------------------------------- fp16 (F16C) ---
// Same rounding as ggml's GGML_FP16_TO_FP32 / GGML_FP32_TO_FP16 (IEEE
// round-to-nearest-even), which is what F16C implements. MSVC only exposes the
// packed forms, so go through _mm_cvtps_ph / _mm_cvtph_ps.

inline uint16_t f32_to_f16(float f) {
    const __m128i h = _mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT);
    return (uint16_t)_mm_extract_epi16(h, 0);
}
inline float f16_to_f32(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
}

// ------------------------------------------------------------------ simd ---

static inline float hsum8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline int32_t hsum_i32_8(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

// ------------------------------------------------------------- allocation ---

inline void* alloc64(size_t bytes) {
    void* p = _aligned_malloc(bytes, 64);
    if (!p) {
        std::fprintf(stderr, "alloc64 failed: %zu bytes\n", bytes);
        std::exit(2);
    }
    return p;
}
inline void free64(void* p) { _aligned_free(p); }

// Touch one byte per 4 KiB page so the pages are resident before timing.
inline void commit_pages(void* p, size_t bytes) {
    volatile uint8_t* q = (volatile uint8_t*)p;
    for (size_t i = 0; i < bytes; i += 4096) q[i] = 0;
}

// -------------------------------------------------------------------- rng ---

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uniform() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
};

// --------------------------------------------------------------- topology ---
// One entry per physical core, each holding the logical processor indices that
// belong to that core (Hyper-Threading siblings share an entry).

struct Topology {
    std::vector<std::vector<int>> cores;
    int nlps = 0;
};

inline const Topology& topology() {
    static const Topology t = [] {
        Topology r;
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
        std::vector<uint8_t> buf(len ? len : 1);
        if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
                (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len)) {
            return r;
        }
        size_t off = 0;
        while (off < len) {
            auto* p = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf.data() + off);
            if (p->Relationship == RelationProcessorCore) {
                std::vector<int> lps;
                KAFFINITY mask = p->Processor.GroupMask[0].Mask;
                for (int i = 0; i < 64; ++i) {
                    if (mask & ((KAFFINITY)1 << i)) lps.push_back(i);
                }
                if (!lps.empty()) r.cores.push_back(lps);
            }
            if (p->Size == 0) break;
            off += p->Size;
        }
        for (const auto& c : r.cores) r.nlps += (int)c.size();
        return r;
    }();
    return t;
}

// One LP per physical core for n <= cores, otherwise all LPs.
inline std::vector<int> pick_lps(int n) {
    const Topology& t = topology();
    std::vector<int> out;
    if (t.cores.empty()) return out;
    if (n <= (int)t.cores.size()) {
        for (int i = 0; i < n; ++i) out.push_back(t.cores[i][0]);
    } else {
        for (const auto& c : t.cores) {
            for (int lp : c) {
                out.push_back(lp);
                if ((int)out.size() == n) return out;
            }
        }
        // More threads requested than the topology reports: reuse the list.
        const size_t have = out.size();
        for (size_t k = 0; (int)out.size() < n; ++k) out.push_back(out[k % have]);
    }
    return out;
}

// ---------------------------------------------------------- parallel timing ---
// Spawns `nthreads`, pins them, parks them on an event, then times only the
// kernel body. Thread creation and wake-up are the only overhead, and the
// workers block instead of spinning so that on a fully subscribed machine the
// main thread is never starved (a 12-thread spin-wait starves it for a full
// scheduler quantum, which showed up as 30 ms outliers).

template <class F>
inline double timed_parallel(int nthreads, int64_t n, F&& fn, int64_t chunk_align = 1) {
    if (nthreads <= 1) {
        double t0 = now_s();
        fn(0, (int64_t)0, n);
        return now_s() - t0;
    }
    HANDLE start_ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    HANDLE done_ev  = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    std::atomic<int>  ready{0};
    std::atomic<int>  done{0};
    std::vector<std::thread> th;
    th.reserve((size_t)nthreads);
    int64_t per = (n + nthreads - 1) / nthreads;
    if (chunk_align > 1) per = (per / chunk_align) * chunk_align;
    if (per <= 0) per = 1;
    const std::vector<int> lps = pick_lps(nthreads);
    for (int t = 0; t < nthreads; ++t) {
        int64_t b = std::min(n, per * t);
        int64_t e = std::min(n, per * (t + 1));
        th.emplace_back([&, t, b, e] {
            // One worker per logical processor, above normal priority: the
            // resident background services (pm2/opencode, ~19% of the machine
            // while these runs were taken) must not preempt a timed region.
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
            if ((size_t)t < lps.size()) {
                SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << lps[t]);
            }
            ready.fetch_add(1, std::memory_order_release);
            WaitForSingleObject(start_ev, INFINITE);
            fn(t, b, e);
            if (done.fetch_add(1, std::memory_order_acq_rel) + 1 == nthreads) {
                SetEvent(done_ev);
            }
        });
    }
    while (ready.load(std::memory_order_acquire) < nthreads) _mm_pause();
    const double t0 = now_s();
    SetEvent(start_ev);
    WaitForSingleObject(done_ev, INFINITE);
    const double t1 = now_s();
    for (auto& x : th) x.join();
    CloseHandle(start_ev);
    CloseHandle(done_ev);
    return t1 - t0;
}

// Untimed helper for data preparation.
template <class F>
inline void parallel_do(int nthreads, int64_t n, F&& fn) {
    if (nthreads <= 1) {
        fn(0, (int64_t)0, n);
        return;
    }
    const int64_t per = (n + nthreads - 1) / nthreads;
    const std::vector<int> lps = pick_lps(nthreads);
    std::vector<std::thread> th;
    th.reserve((size_t)nthreads);
    for (int t = 0; t < nthreads; ++t) {
        int64_t b = std::min(n, per * t);
        int64_t e = std::min(n, per * (t + 1));
        th.emplace_back([&, t, b, e] {
            if ((size_t)t < lps.size()) {
                SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << lps[t]);
            }
            fn(t, b, e);
        });
    }
    for (auto& x : th) x.join();
}

// ------------------------------------------------------------- machine state ---

// Fraction of total CPU time spent idle, sampled over `seconds`.
inline double cpu_idle_pct(double seconds) {
    auto ft = [](const FILETIME& a, const FILETIME& b) -> uint64_t {
        ULARGE_INTEGER x, y;
        x.LowPart = a.dwLowDateTime; x.HighPart = a.dwHighDateTime;
        y.LowPart = b.dwLowDateTime; y.HighPart = b.dwHighDateTime;
        return y.QuadPart - x.QuadPart;
    };
    FILETIME i0, k0, u0, i1, k1, u1;
    GetSystemTimes(&i0, &k0, &u0);
    Sleep((DWORD)(seconds * 1000.0));
    GetSystemTimes(&i1, &k1, &u1);
    const uint64_t idle  = ft(i0, i1);
    const uint64_t kern  = ft(k0, k1);
    const uint64_t user  = ft(u0, u1);
    const uint64_t total = kern + user;  // kernel time includes idle time
    return total ? 100.0 * (double)idle / (double)total : 100.0;
}

struct ProcCpu {
    std::string name;
    uint32_t    pid = 0;
    double      cpu_pct = 0.0;  // % of whole machine capacity during the window
};

inline bool snapshot_procs(std::vector<std::pair<uint32_t, uint64_t>>& out,
                           std::vector<std::string>& names) {
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return false;
    PROCESSENTRY32W pe{};
    pe.dwSize = sizeof(pe);
    if (!Process32FirstW(snap, &pe)) { CloseHandle(snap); return false; }
    do {
        HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pe.th32ProcessID);
        if (!h) continue;
        FILETIME c, e, k, u;
        if (GetProcessTimes(h, &c, &e, &k, &u)) {
            ULARGE_INTEGER kk, uu;
            kk.LowPart = k.dwLowDateTime; kk.HighPart = k.dwHighDateTime;
            uu.LowPart = u.dwLowDateTime; uu.HighPart = u.dwHighDateTime;
            out.emplace_back(pe.th32ProcessID, kk.QuadPart + uu.QuadPart);
            char narrow[MAX_PATH];
            int n = WideCharToMultiByte(CP_UTF8, 0, pe.szExeFile, -1, narrow, MAX_PATH, nullptr, nullptr);
            names.emplace_back(n > 0 ? narrow : "?");
        }
        CloseHandle(h);
    } while (Process32NextW(snap, &pe));
    CloseHandle(snap);
    return true;
}

// Top CPU consumers over a window. Percentages are of total machine capacity
// (100% == every logical processor busy for the whole window).
inline std::vector<ProcCpu> top_cpu_consumers(double seconds, int topn) {
    std::vector<std::pair<uint32_t, uint64_t>> a, b;
    std::vector<std::string> names, names2;
    if (!snapshot_procs(a, names)) return {};
    const double t0 = now_s();
    Sleep((DWORD)(seconds * 1000.0));
    const double dt = now_s() - t0;
    if (!snapshot_procs(b, names2)) return {};

    const int nlp = std::max(1, topology().nlps);
    std::vector<ProcCpu> out;
    for (size_t i = 0; i < b.size(); ++i) {
        for (size_t j = 0; j < a.size(); ++j) {
            if (a[j].first != b[i].first) continue;
            double d = (double)(b[i].second - a[j].second) * 100e-9;  // 100ns ticks
            double pct = 100.0 * d / (dt * nlp);
            if (pct > 0.05) out.push_back({names2[i], b[i].first, pct});
            break;
        }
    }
    std::sort(out.begin(), out.end(), [](const ProcCpu& x, const ProcCpu& y) {
        return x.cpu_pct > y.cpu_pct;
    });
    if ((int)out.size() > topn) out.resize((size_t)topn);
    return out;
}

inline bool proc_running(const char* exe) {
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return false;
    PROCESSENTRY32W pe{};
    pe.dwSize = sizeof(pe);
    bool found = false;
    if (Process32FirstW(snap, &pe)) {
        do {
            char narrow[MAX_PATH];
            int n = WideCharToMultiByte(CP_UTF8, 0, pe.szExeFile, -1, narrow, MAX_PATH, nullptr, nullptr);
            if (n > 0 && _stricmp(narrow, exe) == 0) { found = true; break; }
        } while (Process32NextW(snap, &pe));
    }
    CloseHandle(snap);
    return found;
}

// Core clock as reported by the Windows power manager. PDH is unavailable on
// this installation (no "Processor Information" counter object), but
// CallNtPowerInformation(ProcessorInformation) returns the requested P-state
// frequency per logical processor, which is what Task Manager's speed readout
// is derived from. Sampled while the benchmark is running.
struct ClockReading { double max_ghz; double mean_ghz; int cores; };

inline ClockReading read_clock_mhz() {
    struct {
        ULONG Number;
        ULONG MaxMhz;
        ULONG CurrentMhz;
        ULONG MhzLimit;
        ULONG MaxIdleState;
        ULONG CurrentIdleState;
    } info[64] = {};
    ClockReading r{0.0, 0.0, 0};
    const LONG st = CallNtPowerInformation(ProcessorInformation, nullptr, 0, info, sizeof(info));
    if (st != 0) return r;
    const int n = std::min<int>(64, (int)topology().nlps);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double ghz = (double)info[i].CurrentMhz / 1000.0;
        r.max_ghz = std::max(r.max_ghz, ghz);
        sum += ghz;
        ++r.cores;
    }
    r.mean_ghz = r.cores ? sum / r.cores : 0.0;
    return r;
}

// TSC frequency (invariant TSC on Haswell-E equals the nominal base clock).
inline double tsc_ghz() {
    const double t0 = now_s();
    const uint64_t c0 = __rdtsc();
    Sleep(100);
    const uint64_t c1 = __rdtsc();
    const double t1 = now_s();
    return (double)(c1 - c0) / (t1 - t0) / 1e9;
}

inline std::string msvc_version() {
    char buf[64];
#if defined(_MSC_VER)
    std::snprintf(buf, sizeof(buf), "%d.%02d.%d", _MSC_VER / 100, _MSC_VER % 100, _MSC_FULL_VER % 100000);
#else
    std::snprintf(buf, sizeof(buf), "non-msvc");
#endif
    return std::string(buf);
}

// ---------------------------------------------------------------- results ---

struct StreamRep { double seconds = 0, gbs = 0; };

struct StreamRow {
    const char* kernel = "";
    int         threads = 0;
    double      bytes_moved = 0;   // logical bytes touched by the kernel
    std::vector<StreamRep> reps;
    double      median_gbs = 0;
};

struct Int8Row {
    const char* variant = "";
    int         threads = 0;
    double      working_set_bytes = 0;
    double      macs = 0;
    std::vector<double> reps_gmacs;
    std::vector<double> reps_gbs;
    double      median_gmacs = 0;
    double      median_gbs = 0;
    double      maddubs_per_cycle_core = 0;  // diagnostic
};

struct GemvRow {
    const char* kernel = "";
    const char* format = "";
    int         nq = 1;
    int         threads = 0;
    double      bytes_per_row = 0;
    double      macs = 0;
    std::vector<double> reps_s;
    double      median_s = 0;
    double      median_gmacs = 0;
    double      median_gbs = 0;
};

struct ParityRow {
    const char* kernel = "";
    int         nq = 1;
    int         nrows = 0;
    double      max_abs = 0;
    double      max_rel = 0;
    bool        finite = true;
    bool        pass = false;
};

inline double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

}  // namespace tf
