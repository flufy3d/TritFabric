// STREAM read / copy / triad on the target host.
//
// Each array is 1 GiB of doubles, so a working set is far above the 15 MB L3
// and the numbers are DRAM-bound. Logical GB/s follows the usual STREAM
// convention: read = 1 array, copy = 2 arrays, triad = 3 arrays. The physical
// DRAM traffic for copy/triad is higher because of write-allocate (RFO); the
// _nt variants use non-temporal stores to show that difference.
#include <cstdio>

#include "bench.h"
#include "common.h"

namespace {

volatile double g_sink = 0.0;

void kernel_read(const double* __restrict a, size_t n, double* sink) {
    __m256d acc = _mm256_setzero_pd();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_add_pd(acc, _mm256_load_pd(a + i));
        acc = _mm256_add_pd(acc, _mm256_load_pd(a + i + 4));
    }
    double s = 0.0;
    for (; i < n; ++i) s += a[i];
    __m128d lo = _mm256_castpd256_pd128(acc);
    __m128d hi = _mm256_extractf128_pd(acc, 1);
    __m128d t  = _mm_add_pd(lo, hi);
    t = _mm_hadd_pd(t, t);
    *sink += s + _mm_cvtsd_f64(t);
}

void kernel_copy(const double* __restrict a, double* __restrict b, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_store_pd(b + i, _mm256_load_pd(a + i));
        _mm256_store_pd(b + i + 4, _mm256_load_pd(a + i + 4));
    }
    for (; i < n; ++i) b[i] = a[i];
}

void kernel_copy_nt(const double* __restrict a, double* __restrict b, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_stream_pd(b + i, _mm256_load_pd(a + i));
        _mm256_stream_pd(b + i + 4, _mm256_load_pd(a + i + 4));
    }
    for (; i < n; ++i) b[i] = a[i];
    _mm_sfence();
}

void kernel_triad(const double* __restrict a, const double* __restrict b,
                  double* __restrict c, size_t n, double s) {
    const __m256d vs = _mm256_set1_pd(s);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256d x0 = _mm256_load_pd(a + i);
        __m256d y0 = _mm256_load_pd(b + i);
        _mm256_store_pd(c + i, _mm256_fmadd_pd(vs, y0, x0));
        __m256d x1 = _mm256_load_pd(a + i + 4);
        __m256d y1 = _mm256_load_pd(b + i + 4);
        _mm256_store_pd(c + i + 4, _mm256_fmadd_pd(vs, y1, x1));
    }
    for (; i < n; ++i) c[i] = a[i] + s * b[i];
}

void kernel_triad_nt(const double* __restrict a, const double* __restrict b,
                     double* __restrict c, size_t n, double s) {
    const __m256d vs = _mm256_set1_pd(s);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256d x0 = _mm256_load_pd(a + i);
        __m256d y0 = _mm256_load_pd(b + i);
        _mm256_stream_pd(c + i, _mm256_fmadd_pd(vs, y0, x0));
        __m256d x1 = _mm256_load_pd(a + i + 4);
        __m256d y1 = _mm256_load_pd(b + i + 4);
        _mm256_stream_pd(c + i + 4, _mm256_fmadd_pd(vs, y1, x1));
    }
    for (; i < n; ++i) c[i] = a[i] + s * b[i];
    _mm_sfence();
}

typedef StreamKind Kind;

const char* kind_name(Kind k) {
    switch (k) {
        case Kind::Read: return "read";
        case Kind::Copy: return "copy";
        case Kind::Triad: return "triad";
        case Kind::CopyNT: return "copy_nt";
        case Kind::TriadNT: return "triad_nt";
    }
    return "?";
}

int kind_streams(Kind k) {
    switch (k) {
        case Kind::Read: return 1;
        case Kind::Copy: return 2;
        case Kind::CopyNT: return 2;
        case Kind::Triad: return 3;
        case Kind::TriadNT: return 3;
    }
    return 1;
}

}  // namespace

void run_stream(size_t n_doubles, int nthreads, int reps,
                const std::vector<StreamKind>& kinds, std::vector<tf::StreamRow>& out) {
    const size_t bytes_each = n_doubles * sizeof(double);
    double* a = (double*)tf::alloc64(bytes_each);
    double* b = (double*)tf::alloc64(bytes_each);
    double* c = (double*)tf::alloc64(bytes_each);

    tf::SplitMix64 rng(0xC0FFEEull);
    for (size_t i = 0; i < n_doubles; ++i) {
        a[i] = rng.uniform();
        b[i] = rng.uniform();
        c[i] = 0.0;
    }

    std::printf("  STREAM: 3 arrays x %.3f GiB = %.3f GiB footprint, %d thread(s)\n",
                bytes_each / 1073741824.0, 3.0 * bytes_each / 1073741824.0, nthreads);

    for (StreamKind kid : kinds) {
        Kind kind = (Kind)kid;
        const int streams = kind_streams(kind);
        tf::StreamRow row;
        row.kernel  = kind_name(kind);
        row.threads = nthreads;
        row.bytes_moved = (double)bytes_each * streams;

        // warmup pass (page-in + prefetcher state)
        auto body = [&](int, int64_t bb, int64_t ee) {
            const size_t nb = (size_t)bb, ne = (size_t)ee;
            switch (kind) {
                case Kind::Read:   kernel_read(a + nb, ne - nb, (double*)&g_sink); break;
                case Kind::Copy:   kernel_copy(a + nb, b + nb, ne - nb); break;
                case Kind::CopyNT: kernel_copy_nt(a + nb, b + nb, ne - nb); break;
                case Kind::Triad:  kernel_triad(a + nb, b + nb, c + nb, ne - nb, 3.0); break;
                case Kind::TriadNT:kernel_triad_nt(a + nb, b + nb, c + nb, ne - nb, 3.0); break;
            }
        };
        tf::timed_parallel(nthreads, (int64_t)n_doubles, body, 8);

        for (int r = 0; r < reps; ++r) {
            const double sec = tf::timed_parallel(nthreads, (int64_t)n_doubles, body, 8);
            tf::StreamRep rep;
            rep.seconds = sec;
            rep.gbs = (double)row.bytes_moved / sec / 1e9;
            row.reps.push_back(rep);
            std::printf("    %-8s t=%2d rep%d  %7.3f ms  %7.2f GB/s\n",
                        row.kernel, nthreads, r + 1, sec * 1e3, rep.gbs);
        }
        std::vector<double> v;
        for (auto& r : row.reps) v.push_back(r.gbs);
        row.median_gbs = tf::median_of(v);
        out.push_back(row);
    }

    // checksum so read results cannot be dead-code eliminated
    g_sink = g_sink + c[0] + b[1];
    tf::free64(a);
    tf::free64(b);
    tf::free64(c);
}
