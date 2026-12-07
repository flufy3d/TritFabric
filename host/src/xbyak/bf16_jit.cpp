// TritFabric — WP-1.3c Xbyak BF16 / F32 trunk microkernels. See xbyak_trunk.hpp for the
// numerical contract.
//
// gemv (B = 1), ggml_vec_dot_bf16 order, 2-row tile (ymm0-3 row 0, ymm4-7 row 1):
//   the oracle keeps four 8-lane chains per row, c1..c4 <- elements 0-7 / 8-15 / 16-23 / 24-31 of
//   every 32-wide step, c_k = mul(w, x) + c_k (two roundings). Here a 32-byte weight load is
//   widened with vpunpck{l,h}wd against zero (bf16 << 16 == f32, no shift uop): the low unpack
//   holds elements {0-3, 8-11}, the high one {4-7, 12-15}. Each accumulator lane therefore still
//   carries exactly one oracle lane (a = [c1 0-3 | c2 0-3], b = [c1 4-7 | c2 4-7], c/d the same
//   for c3/c4) and receives the identical sequence of operations; the activations are stored in
//   the matching "lane-paired" order. The reduction rebuilds (c1 + c3) + (c2 + c4) lane by lane
//   and runs hsum's exact add tree.
//   Port budget per step and row: 4 x vpunpck (p5, micro-fused load) + 4 vmulps + 4 vaddps.
// gemv (B = 1), ggml_vec_dot_f32 order, 2-row tile: four FMA chains per row, weights as FMA
//   memory operands; reduction (s0 + s2) + (s1 + s3), lo + hi, hadd, hadd.
// gemm (B >= 2), llamafile tinyBLAS order: 4 rows x `toks` tokens of single 8-lane FMA
//   accumulators (12 at toks = 3) over k steps of 8, then hsum_float_8 per output. BF16 weights
//   widen with vpmovzxwd + vpslld (in order: tinyBLAS lanes interleave k-steps, so the unpack
//   trick does not apply); activations arrive pre-rounded to bf16 as f32.
#include "trunk_jit_internal.hpp"

#include <algorithm>

namespace tritfabric::xjit::trunk::detail {

namespace {

using Xbyak::Label;
using Xbyak::Reg64;
using Xbyak::Xmm;
using Xbyak::Ymm;

// ---- gemv BF16 -----------------------------------------------------------------------------
// void fn(const uint8_t* w, const float* act, float* y, int64_t n_tiles, const uint8_t* pf_next)
// ymm0-7 acc, 8-11 activations, 12 zero, 13-15 temps
class GemvBf16Jit : public JitBase {
public:
    GemvBf16Jit(int n_in, const Options& o) {
        const int RB = 2 * n_in;          // bytes per row
        const int TB = 2 * RB;            // bytes per 2-row tile
        const int steps = n_in / 32;      // 32-element steps per row
        const int pf_tiles = pf_tiles_for(o, TB);
        Label l_tile, l_step, l_done;
        prologue();
        mov(r12, stack_arg(4));
        test(r9, r9);
        jle(l_done, T_NEAR);
        vpxor(ymm12, ymm12, ymm12);
        mov(rsi, rcx);
        if (o.entry_prefetch && pf_tiles > 0)
            for (int off = 0; off < std::min(pf_tiles * TB, 4096); off += 64) prefetch(ptr[rcx + off], o.pf_hint);

        L(l_tile);
        for (int i = 0; i < 8; ++i) vxorps(Ymm(i), Ymm(i), Ymm(i));
        mov(rax, rsi);
        mov(rbx, rdx);
        if (pf_tiles > 0) {
            // prefetch tile t + pf_tiles; past the last tile the stream continues at pf_next
            lea(rdi, ptr[rsi + TB * pf_tiles]);
            imul(r13, r9, -TB);
            lea(r13, ptr[r12 + r13 + TB * pf_tiles]);
            cmp(r9, pf_tiles);
            cmovle(rdi, r13);
        }
        mov(r11, steps / 2);
        align(32);
        L(l_step);
        loop_begin = getSize();
        for (int u = 0; u < 2; ++u) {
            vmovups(ymm8, ptr[rbx + 128 * u]);
            vmovups(ymm9, ptr[rbx + 128 * u + 32]);
            vmovups(ymm10, ptr[rbx + 128 * u + 64]);
            vmovups(ymm11, ptr[rbx + 128 * u + 96]);
            for (int row = 0; row < 2; ++row) {
                const int off = row * RB + 64 * u;
                const int a = 4 * row;
                vpunpcklwd(ymm13, ymm12, ptr[rax + off]);       // elements {0-3, 8-11}
                vmulps(ymm13, ymm13, ymm8);
                vaddps(Ymm(a + 0), ymm13, Ymm(a + 0));
                vpunpckhwd(ymm14, ymm12, ptr[rax + off]);       // {4-7, 12-15}
                vmulps(ymm14, ymm14, ymm9);
                vaddps(Ymm(a + 1), ymm14, Ymm(a + 1));
                vpunpcklwd(ymm13, ymm12, ptr[rax + off + 32]);  // {16-19, 24-27}
                vmulps(ymm13, ymm13, ymm10);
                vaddps(Ymm(a + 2), ymm13, Ymm(a + 2));
                vpunpckhwd(ymm14, ymm12, ptr[rax + off + 32]);  // {20-23, 28-31}
                vmulps(ymm14, ymm14, ymm11);
                vaddps(Ymm(a + 3), ymm14, Ymm(a + 3));
            }
            if (pf_tiles > 0) {  // the tile streams 128 B per step: 2 lines
                prefetch(ptr[rdi + 128 * u], o.pf_hint);
                prefetch(ptr[rdi + 128 * u + 64], o.pf_hint);
            }
        }
        if (pf_tiles > 0) add(rdi, 256);
        add(rax, 128);
        add(rbx, 256);
        dec(r11);
        jnz(l_step, T_NEAR);
        loop_end = getSize();

        reduce(0);
        vmovss(ptr[r8], xmm13);
        reduce(1);
        vmovss(ptr[r8 + 4], xmm13);
        add(r8, 8);
        add(rsi, TB);
        dec(r9);
        jnz(l_tile, T_NEAR);
        L(l_done);
        epilogue();
        setProtectModeRE();
    }

private:
    // xmm13 <- ggml_vec_dot_bf16 result of `row` (accumulators a b c d = ymm 4row..4row+3)
    void reduce(int row) {
        const Ymm a(4 * row), b(4 * row + 1), c(4 * row + 2), d(4 * row + 3);
        vaddps(ymm13, a, c);            // lo: (c1 + c3)[0..3]   hi: (c2 + c4)[0..3]
        vaddps(ymm14, b, d);            // lo: (c1 + c3)[4..7]   hi: (c2 + c4)[4..7]
        vextractf128(xmm15, ymm13, 1);
        vaddps(xmm13, xmm13, xmm15);    // final lanes 0..3 = (c1 + c3) + (c2 + c4)
        vextractf128(xmm15, ymm14, 1);
        vaddps(xmm14, xmm14, xmm15);    // final lanes 4..7
        vaddps(xmm13, xmm14, xmm13);    // hsum: hi + lo
        vmovhlps(xmm15, xmm13, xmm13);
        vaddps(xmm13, xmm13, xmm15);
        vmovshdup(xmm15, xmm13);
        vaddss(xmm13, xmm13, xmm15);
    }
};

// ---- gemv F32 ------------------------------------------------------------------------------
// void fn(const uint8_t* w, const float* act, float* y, int64_t n_tiles, const uint8_t* pf_next)
// ymm0-7 acc, 8-11 activations, 13-15 temps
class GemvF32Jit : public JitBase {
public:
    GemvF32Jit(int n_in, const Options& o) {
        const int RB = 4 * n_in;
        const int TB = 2 * RB;
        const int steps = n_in / 32;
        const int pf_tiles = pf_tiles_for(o, TB);
        Label l_tile, l_step, l_done;
        prologue();
        mov(r12, stack_arg(4));
        test(r9, r9);
        jle(l_done, T_NEAR);
        mov(rsi, rcx);
        if (o.entry_prefetch && pf_tiles > 0)
            for (int off = 0; off < std::min(pf_tiles * TB, 4096); off += 64) prefetch(ptr[rcx + off], o.pf_hint);

        L(l_tile);
        for (int i = 0; i < 8; ++i) vxorps(Ymm(i), Ymm(i), Ymm(i));
        mov(rax, rsi);
        mov(rbx, rdx);
        if (pf_tiles > 0) {
            lea(rdi, ptr[rsi + TB * pf_tiles]);
            imul(r13, r9, -TB);
            lea(r13, ptr[r12 + r13 + TB * pf_tiles]);
            cmp(r9, pf_tiles);
            cmovle(rdi, r13);
        }
        mov(r11, steps / 2);
        align(32);
        L(l_step);
        loop_begin = getSize();
        for (int u = 0; u < 2; ++u) {
            for (int j = 0; j < 4; ++j) vmovups(Ymm(8 + j), ptr[rbx + 128 * u + 32 * j]);
            for (int row = 0; row < 2; ++row)
                for (int j = 0; j < 4; ++j)
                    vfmadd231ps(Ymm(4 * row + j), Ymm(8 + j), ptr[rax + row * RB + 128 * u + 32 * j]);
            if (pf_tiles > 0)  // 256 B per step: 4 lines
                for (int k = 0; k < 4; ++k) prefetch(ptr[rdi + 256 * u + 64 * k], o.pf_hint);
        }
        if (pf_tiles > 0) add(rdi, 512);
        add(rax, 256);
        add(rbx, 256);
        dec(r11);
        jnz(l_step, T_NEAR);
        loop_end = getSize();

        reduce(0);
        vmovss(ptr[r8], xmm13);
        reduce(1);
        vmovss(ptr[r8 + 4], xmm13);
        add(r8, 8);
        add(rsi, TB);
        dec(r9);
        jnz(l_tile, T_NEAR);
        L(l_done);
        epilogue();
        setProtectModeRE();
    }

private:
    // xmm13 <- ggml_vec_dot_f32 reduction of row `row` (sum[0..3] = ymm 4row..4row+3)
    void reduce(int row) {
        const Ymm s0(4 * row), s1(4 * row + 1), s2(4 * row + 2), s3(4 * row + 3);
        vaddps(s0, s0, s2);
        vaddps(s1, s1, s3);
        vaddps(s0, s0, s1);
        vextractf128(xmm15, s0, 1);
        vaddps(xmm13, Xmm(s0.getIdx()), xmm15);  // lo + hi
        vhaddps(xmm13, xmm13, xmm13);
        vhaddps(xmm13, xmm13, xmm13);
    }
};

// ---- gemm BF16 / F32 (tinyBLAS) ----------------------------------------------------------------
// void fn(const uint8_t* w_tile, const float* const* acts, float* const* ys, int64_t n_groups)
// ymm(r * toks + t) acc, ymm12-14 activations, ymm15 weights.
// acc_mode (k-blocked wide rows): the k loop covers k_elems of rows that are row_elems long; the
// group's 4 x toks accumulators are loaded from / stored back to the block at ys[g * toks]
// (32 B each, index r * toks + t) instead of being zeroed / reduced, so consecutive k-blocks
// continue every lane's FMA chain exactly.
class GemmFpJit : public JitBase {
public:
    GemmFpJit(int row_elems, int k_elems, bool bf16, int toks, bool acc_mode) {
        const int esz = bf16 ? 2 : 4;
        const int RB = esz * row_elems;
        const int ksteps = k_elems / 8;   // even: k_elems % 64 == 0
        const Reg64 ap[3] = {rax, rbx, rsi};
        Label l_grp, l_k, l_done;
        prologue();
        test(r9, r9);
        jle(l_done, T_NEAR);
        L(l_grp);
        for (int t = 0; t < toks; ++t) mov(ap[t], ptr[rdx + 8 * t]);
        if (acc_mode) {
            mov(r15, ptr[r8]);
            for (int i = 0; i < 4 * toks; ++i) vmovups(Ymm(i), ptr[r15 + 32 * i]);
        } else {
            for (int i = 0; i < 4 * toks; ++i) vxorps(Ymm(i), Ymm(i), Ymm(i));
        }
        mov(r10, rcx);
        xor_(r11, r11);
        mov(r13, ksteps / 2);
        align(32);
        L(l_k);
        loop_begin = getSize();
        for (int u = 0; u < 2; ++u) {
            for (int t = 0; t < toks; ++t) vmovups(Ymm(12 + t), ptr[ap[t] + r11 + 32 * u]);
            for (int r = 0; r < 4; ++r) {
                if (bf16) {
                    vpmovzxwd(ymm15, ptr[r10 + r * RB + 16 * u]);
                    vpslld(ymm15, ymm15, 16);
                } else {
                    vmovups(ymm15, ptr[r10 + r * RB + 32 * u]);
                }
                for (int t = 0; t < toks; ++t) vfmadd231ps(Ymm(r * toks + t), ymm15, Ymm(12 + t));
            }
        }
        add(r10, 16 * esz);
        add(r11, 64);
        dec(r13);
        jnz(l_k, T_NEAR);
        loop_end = getSize();
        if (acc_mode) {
            for (int i = 0; i < 4 * toks; ++i) vmovups(ptr[r15 + 32 * i], Ymm(i));
        } else {
            for (int t = 0; t < toks; ++t) {
                mov(r14, ptr[r8 + 8 * t]);
                for (int r = 0; r < 4; ++r) {  // hsum_float_8
                    const int i = r * toks + t;
                    vextractf128(xmm15, Ymm(i), 1);
                    vaddps(xmm15, xmm15, Xmm(i));
                    vmovhlps(xmm14, xmm15, xmm15);
                    vaddps(xmm15, xmm15, xmm14);
                    vmovshdup(xmm14, xmm15);
                    vaddss(xmm15, xmm15, xmm14);
                    vmovss(ptr[r14 + 4 * r], xmm15);
                }
            }
        }
        add(rdx, 8 * toks);
        add(r8, 8 * toks);
        dec(r9);
        jnz(l_grp, T_NEAR);
        L(l_done);
        epilogue();
        setProtectModeRE();
    }
};

}  // namespace

std::unique_ptr<JitBase> make_gemv_bf16(int n_in, const Options& o) { return std::make_unique<GemvBf16Jit>(n_in, o); }
std::unique_ptr<JitBase> make_gemv_f32(int n_in, const Options& o) { return std::make_unique<GemvF32Jit>(n_in, o); }
std::unique_ptr<JitBase> make_gemm_fp(int n_in, bool bf16, int toks) {
    return std::make_unique<GemmFpJit>(n_in, n_in, bf16, toks, false);
}
std::unique_ptr<JitBase> make_gemm_fp_kblock(int row_elems, int k_elems, bool bf16, int toks) {
    return std::make_unique<GemmFpJit>(row_elems, k_elems, bf16, toks, true);
}

}  // namespace tritfabric::xjit::trunk::detail
