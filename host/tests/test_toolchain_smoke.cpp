#include <cmath>
#include <cstdint>
#include <cstdio>
#include <immintrin.h>
#include <vector>

#include "xbyak/xbyak.h"
#include "xbyak/xbyak_util.h"

namespace {

// Minimal Xbyak AVX2/FMA kernel: float dot(const float* a, const float* b, size_t n_vec8)
// Windows x64 ABI: rcx = a, rdx = b, r8 = n_vec8, return in xmm0.
struct DotAvx2Jit : Xbyak::CodeGenerator {
    DotAvx2Jit() : Xbyak::CodeGenerator(4096) {
        vxorps(ymm0, ymm0, ymm0);
        vxorps(ymm1, ymm1, ymm1);
        test(r8, r8);
        jz("L_done");

        L("L_loop");
        vmovups(ymm2, ptr[rcx]);
        vfmadd231ps(ymm0, ymm2, ptr[rdx]);
        add(rcx, 32);
        add(rdx, 32);
        dec(r8);
        jnz("L_loop");

        // Horizontal sum of ymm0 -> xmm0[0]
        vextractf128(xmm1, ymm0, 1);
        vaddps(xmm0, xmm0, xmm1);
        vhaddps(xmm0, xmm0, xmm0);
        vhaddps(xmm0, xmm0, xmm0);

        L("L_done");
        vzeroupper();
        ret();
    }
};

float dot_avx2_intrinsics(const float* a, const float* b, size_t n) {
    __m256 acc = _mm256_setzero_ps();
    for (size_t i = 0; i < n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

}  // namespace

int main() {
    Xbyak::util::Cpu cpu;
    const bool has_avx2 = cpu.has(Xbyak::util::Cpu::tAVX2);
    const bool has_fma  = cpu.has(Xbyak::util::Cpu::tFMA);
    const bool has_f16c = cpu.has(Xbyak::util::Cpu::tF16C);
    const bool has_bmi2 = cpu.has(Xbyak::util::Cpu::tBMI2);
    std::printf("CPU ISA: AVX2=%d FMA=%d F16C=%d BMI2=%d\n",
                has_avx2, has_fma, has_f16c, has_bmi2);
    if (!has_avx2 || !has_fma || !has_f16c || !has_bmi2) {
        std::fprintf(stderr, "Missing required Haswell ISA feature!\n");
        return 1;
    }

    constexpr size_t N = 2048;
    std::vector<float> a(N), b(N);
    double ref = 0.0;
    for (size_t i = 0; i < N; ++i) {
        a[i] = std::sin(static_cast<float>(i) * 0.013f);
        b[i] = std::cos(static_cast<float>(i) * 0.017f);
        ref += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }

    const float intr = dot_avx2_intrinsics(a.data(), b.data(), N);

    DotAvx2Jit jit;
    using DotFn = float (*)(const float*, const float*, size_t);
    auto fn = jit.getCode<DotFn>();
    const float jitted = fn(a.data(), b.data(), N / 8);

    const double err_intr = std::fabs(intr - ref);
    const double err_jit  = std::fabs(jitted - ref);
    const double diff_ij  = std::fabs(intr - jitted);
    std::printf("ref=%.6f intr=%.6f jit=%.6f |err_intr|=%.2e |err_jit|=%.2e |diff|=%.2e\n",
                ref, intr, jitted, err_intr, err_jit, diff_ij);

    if (err_intr > 1e-4 || err_jit > 1e-4 || diff_ij > 1e-5) {
        std::fprintf(stderr, "Numerical mismatch!\n");
        return 2;
    }
    std::printf("WP-0.1 toolchain smoke test PASSED.\n");
    return 0;
}
