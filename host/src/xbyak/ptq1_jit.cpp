// TritFabric — WP-1.3b Xbyak PTQ1_0 x Q8_0 microkernels. See xbyak_ptq1.hpp for the
// numerical contract and the 4-row tile layout.
//
// Port budget per 4-row tile-block (4 rows x 128 weights), Haswell:
//   gemv (B = 1): 16 trit vectors x [vpabsb vpsubusb vpsignb vpsignb | vpmaddubsw vpmaddwd |
//                 vcvtdq2ps vfmadd231ps] + 12 x3 steps (2 x vpaddb) + decode/scales (~28)
//                 = ~180 vector uops over p0/p1/p5 (~60 cycles), vs ~4 x 26.5 for WP-1.2.
//   gemm (B >= 2): the decode (3 uops per trit vector + x3 steps) runs once per tile and is
//                 stored as 16 sign vectors; every token then costs 5 vector uops per trit
//                 vector: vpsignb | vpmaddubsw vpmaddwd | vcvtdq2ps vfmadd231ps (port-0/1 bound
//                 at 2 cycles per 32 MACs, i.e. 16 MAC/cycle/core).
// With mant_madd the gemm folds the fp16 weight-scale significand m (d_w = m * 2^E, |m| < 2^11)
// into vpmaddwd (P' = m * P, exact, < 2^24) and its exponent into the activation scale by an
// integer add on the f32 bits (S' = d_y * 2^E, exact and normal: d_y in [2^-24, 65504] or 1.0),
// so fma(P', S', acc) == fma(P, d_w * d_y, acc) bit for bit while the per-(token, sub-block)
// vmulps (port 0/1) becomes a vpaddd (port 1/5). Assumes finite fp16 weight scales (an Inf/NaN
// d_w would not propagate as in the oracle; set Options::mant_madd = false for such data).
#include "tritfabric/xbyak_ptq1.hpp"

#include "tritfabric/kernels.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wshadow"
#endif
#include "xbyak/xbyak.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

namespace tritfabric::xjit {

namespace {

using Xbyak::Address;
using Xbyak::Label;
using Xbyak::Xmm;
using Xbyak::Ymm;

constexpr int kBlk = static_cast<int>(sizeof(BlockPTQ1_0));  // 28
constexpr int kQ8 = QK8_0;                                    // 32 packed quants per Q8_0 block
constexpr int kQ8Step = kQ8PerBlock * kQ8;                   // 128 B of packed quants per PTQ1_0 block
constexpr int kDyStep = kQ8PerBlock * 4;                      // 16 B of scales per PTQ1_0 block

// gemm scratch layout per PTQ1_0 block of a 4-row tile
constexpr int kScrSigns = 0;    // 16 x 32 B sign vectors (vector 4k + j: sub-block k -> accumulator j)
constexpr int kScrDw = 512;     // 8 x f32  d_w of the lane pairs (rows 0,0,1,1 | 2,2,3,3)
constexpr int kScrM = 544;      // 16 x i16 signed fp16 significands (rows 0x4,1x4 | 2x4,3x4)
constexpr int kScrE = 576;      // 8 x i32  (max(e,1) - 25) << 23
static_assert(kScrE + 32 == static_cast<int>(kScratchBlockBytes));

// Base: Win64 frame (rbx rbp rsi rdi r12-r15 and xmm6-xmm15 are callee-saved) + constants.
class JitBase : public Xbyak::CodeGenerator {
public:
    size_t loop_begin = 0, loop_end = 0;

protected:
    static constexpr int kXmmSave = 160;
    static constexpr int kFrame = 8 * 8 + kXmmSave + 8;  // 8 GPR pushes + xmm6..15 + align

    JitBase() : Xbyak::CodeGenerator(32768, Xbyak::DontSetProtectRWE) {}

    void prologue() {
        push(rbx);
        push(rbp);
        push(rsi);
        push(rdi);
        push(r12);
        push(r13);
        push(r14);
        push(r15);
        sub(rsp, kXmmSave + 8);
        for (int i = 0; i < 10; ++i) vmovdqu(ptr[rsp + 16 * i], Xmm(6 + i));
    }
    void epilogue() {
        vzeroupper();
        for (int i = 0; i < 10; ++i) vmovdqu(Xmm(6 + i), ptr[rsp + 16 * i]);
        add(rsp, kXmmSave + 8);
        pop(r15);
        pop(r14);
        pop(r13);
        pop(r12);
        pop(rdi);
        pop(rsi);
        pop(rbp);
        pop(rbx);
        ret();
    }
    // i-th integer argument (i >= 4 lives on the caller's stack above the shadow space)
    Address stack_arg(int i) { return qword[rsp + kFrame + 8 + 8 * i]; }

    void prefetch(const Address& a, int hint) {
        switch (hint) {
            case 0: prefetcht0(a); break;
            case 1: prefetcht1(a); break;
            case 2: prefetcht2(a); break;
            default: prefetchnta(a); break;
        }
    }

    // ---- constant pool (emitted after the code, RIP-relative) -----------------------------
    Label c80_, c42_, ones8_, ones16_, pd_, ph_, cmul_, m00ff_, mff00_;
    Label w001f_, w03ff_, w0400_, w0001_, w0019_;

    void bytes32(Label& l, uint8_t v) {
        L(l);
        for (int i = 0; i < 32; ++i) db(v);
    }
    void words16(Label& l, const uint16_t (&w)[16]) {
        L(l);
        for (uint16_t x : w) dw(x);
    }
    void emit_constants() {
        align(32);
        bytes32(c80_, 0x80);
        bytes32(c42_, 42);
        bytes32(ones8_, 1);
        {
            const uint16_t w[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
            words16(ones16_, w);
        }
        // d (bytes 2,3 of each row dword [qh0 qh1 d]) -> fp16 words [d0 d0 d1 d1 d2 d2 d3 d3]
        L(pd_);
        for (uint8_t b : {2, 3, 2, 3, 6, 7, 6, 7, 10, 11, 10, 11, 14, 15, 14, 15}) db(b);
        // per qword [qh0 qh1 . . . . . .] -> [qh0 qh1] x 4 (both 128-bit lanes)
        L(ph_);
        for (int lane = 0; lane < 2; ++lane)
            for (uint8_t b : {0, 1, 0, 1, 0, 1, 0, 1, 8, 9, 8, 9, 8, 9, 8, 9}) db(b);
        {
            // qh trit planes 0..3 of both bytes: words x 1, 3, 9, 27 (bytes 120..127 of the block)
            const uint16_t w[16] = {1, 3, 9, 27, 1, 3, 9, 27, 1, 3, 9, 27, 1, 3, 9, 27};
            words16(cmul_, w);
        }
        {
            uint16_t w[16];
            for (auto& x : w) x = 0x00FF;
            words16(m00ff_, w);
            for (auto& x : w) x = 0xFF00;
            words16(mff00_, w);
            for (auto& x : w) x = 0x001F;
            words16(w001f_, w);
            for (auto& x : w) x = 0x03FF;
            words16(w03ff_, w);
            for (auto& x : w) x = 0x0400;
            words16(w0400_, w);
            for (auto& x : w) x = 0x0001;
            words16(w0001_, w);
            for (auto& x : w) x = 25;
            words16(w0019_, w);
        }
    }

    // ---- shared tile decode (rcx + off = row 0 of the block, rows RB bytes apart) ----------
    // xmm13 <- [qh0 qh1 d] dword of rows 0..3
    void load_hd(int RB, int off = 0) {
        vmovd(xmm13, dword[rcx + off + 24]);
        vpinsrd(xmm13, xmm13, dword[rcx + off + RB + 24], 1);
        vpinsrd(xmm13, xmm13, dword[rcx + off + 2 * RB + 24], 2);
        vpinsrd(xmm13, xmm13, dword[rcx + off + 3 * RB + 24], 3);
    }
    // ymm7 <- A_lo, ymm8 <- A_hi, ymm15 <- B   (r domain: q ^ 0x80), clobbers ymm14
    void load_sources(int RB, int off = 0) {
        vmovdqu(xmm14, xword[rcx + off]);
        vinserti128(ymm14, ymm14, xword[rcx + off + 2 * RB], 1);
        vmovdqu(xmm15, xword[rcx + off + RB]);
        vinserti128(ymm15, ymm15, xword[rcx + off + 3 * RB], 1);
        vpunpcklqdq(ymm7, ymm14, ymm15);
        vpunpckhqdq(ymm8, ymm14, ymm15);
        vpxor(ymm7, ymm7, ptr[rip + c80_]);
        vpxor(ymm8, ymm8, ptr[rip + c80_]);
        vmovq(xmm15, qword[rcx + off + 16]);
        vpinsrq(xmm15, xmm15, qword[rcx + off + RB + 16], 1);
        vmovq(xmm14, qword[rcx + off + 2 * RB + 16]);
        vpinsrq(xmm14, xmm14, qword[rcx + off + 3 * RB + 16], 1);
        vinserti128(ymm15, ymm15, xmm14, 1);
        vpxor(ymm15, ymm15, ptr[rip + c80_]);
    }
    // ymm8 <- H: per row [qh0 qh1] x (1, 3, 9, 27) bytewise (r domain), from xmm13; clobbers ymm14
    void h_source() {
        vpmovzxdq(ymm8, xmm13);
        vpshufb(ymm8, ymm8, ptr[rip + ph_]);
        vpxor(ymm8, ymm8, ptr[rip + c80_]);
        vpmullw(ymm14, ymm8, ptr[rip + cmul_]);
        vpand(ymm14, ymm14, ptr[rip + m00ff_]);
        vpand(ymm8, ymm8, ptr[rip + mff00_]);
        vpmullw(ymm8, ymm8, ptr[rip + cmul_]);
        vpor(ymm8, ymm8, ymm14);
    }
    // next trit plane: t <- 3 * t (mod 256 per byte); clobbers ymm11
    void triple(const Ymm& t) {
        vpaddb(ymm11, t, t);
        vpaddb(t, t, ymm11);
    }

    // Visits the 16 trit vectors of a tile-block in accumulation order. vec(t, k, j) consumes
    // trit vector (sub-block k, accumulator j); scale(k) runs before the first vector of k.
    template <class Vec, class Scale>
    void tile_block(int RB, Vec&& vec, Scale&& scale) {
        load_sources(RB);
        visit(vec, scale, [&] { h_source(); });
    }
    // Same visit with the sources already in ymm7 / ymm8 / ymm15; load_h() puts H in ymm8.
    template <class Vec, class Scale, class LoadH>
    void visit(Vec&& vec, Scale&& scale, LoadH&& load_h) {
        scale(0);
        vec(ymm7, 0, 0);  // A_lo plane 0: elements   0..7
        vec(ymm8, 0, 1);  // A_hi plane 0: elements   8..15
        triple(ymm7);
        triple(ymm8);
        vec(ymm7, 0, 2);  // A_lo plane 1: elements  16..23
        vec(ymm8, 0, 3);  // A_hi plane 1: elements  24..31
        triple(ymm7);
        triple(ymm8);
        scale(1);
        vec(ymm7, 1, 0);  // A_lo plane 2: elements  32..39
        vec(ymm8, 1, 1);
        triple(ymm7);
        triple(ymm8);
        vec(ymm7, 1, 2);  // A_lo plane 3: elements  48..55
        vec(ymm8, 1, 3);
        triple(ymm7);
        triple(ymm8);
        scale(2);
        vec(ymm7, 2, 0);  // A_lo plane 4: elements  64..71
        vec(ymm8, 2, 1);  // A_hi plane 4: elements  72..79
        load_h();         // ymm8 (A_hi is done) <- qh planes 0..3
        vec(ymm15, 2, 2);  // B plane 0: elements  80..87
        triple(ymm15);
        vec(ymm15, 2, 3);  // B plane 1: elements  88..95
        triple(ymm15);
        scale(3);
        vec(ymm15, 3, 0);  // B plane 2: elements  96..103
        triple(ymm15);
        vec(ymm15, 3, 1);  // B plane 3: elements 104..111
        triple(ymm15);
        vec(ymm15, 3, 2);  // B plane 4: elements 112..119
        vec(ymm8, 3, 3);   // qh:         elements 120..127
    }

    // xmm(p0) <- [row0 row1 row2 row3] = hsum_float_8 of each row's oracle accumulator, where
    // p_j holds oracle lanes (2j, 2j+1) of rows 0..3 in lane pairs; clobbers p1, p2, p3, t.
    void reduce4(const Ymm& p0, const Ymm& p1, const Ymm& p2, const Ymm& p3, const Ymm& t) {
        vaddps(p0, p0, p2);            // (L0 + L4, L1 + L5)
        vaddps(p1, p1, p3);            // (L2 + L6, L3 + L7)
        vaddps(p0, p0, p1);            // ((L0+L4) + (L2+L6), (L1+L5) + (L3+L7))
        vpermilps(t, p0, 0xB1);
        vaddps(p0, p0, t);             // lanes 0, 2, 4, 6
        vextractf128(Xmm(t.getIdx()), p0, 1);
        vshufps(Xmm(p0.getIdx()), Xmm(p0.getIdx()), Xmm(t.getIdx()), 0x88);
    }
};

// ---- gemv: B = 1 ------------------------------------------------------------------------------
// void fn(const uint8_t* w, const int8_t* qs, const float* dy, float* y, int64_t n_tiles, const uint8_t* pf_next)
// ymm: 0-3 acc, 4 c42, 5 ones8, 6 ones16, 7/8/15 trit sources, 9 scale, 10 d_w, 11 dead zone,
//      12 activation, 13 qh/d dwords, 14 temp
class GemvJit : public JitBase {
public:
    GemvJit(int nb, const Options& o) {
        const int RB = kBlk * nb;
        // prefetch_tiles counts K = 2048 tiles (1792 B); narrower rows keep the same byte distance
        const int pf_tiles = o.prefetch_tiles > 0 ? (o.prefetch_tiles * 16 + nb - 1) / nb : 0;
        const int entry_tiles = o.entry_prefetch > 0 ? std::max(pf_tiles, 1) : 0;
        const bool pipe = o.gemv_pipeline && nb % 2 == 0;
        Label l_tile, l_blk, l_last, l_done;
        prologue();
        mov(r10, stack_arg(4));
        mov(r12, stack_arg(5));  // pf_next: where the prefetch stream continues past the last tile
        test(r10, r10);
        jle(l_done, T_NEAR);
        if (pipe) {  // two 32-byte aligned decode slots of 5 vectors each
            sub(rsp, kSlotFrame);
            lea(rbp, ptr[rsp + 31]);
            and_(rbp, -32);
        }
        mov(rsi, rcx);
        // cold start of a row range: the tiles before the prefetch distance are requested up front
        for (int off = 0; off < entry_tiles * 4 * RB; off += 64) prefetch(ptr[rcx + off], o.prefetch_hint);
        vmovdqa(ymm4, ptr[rip + c42_]);
        vmovdqa(ymm5, ptr[rip + ones8_]);
        vmovdqa(ymm6, ptr[rip + ones16_]);

        L(l_tile);
        vxorps(ymm0, ymm0, ymm0);
        vxorps(ymm1, ymm1, ymm1);
        vxorps(ymm2, ymm2, ymm2);
        vxorps(ymm3, ymm3, ymm3);
        mov(rcx, rsi);
        mov(rax, rdx);
        mov(rbx, r8);
        if (pf_tiles > 0) {
            // prefetch tile t + pf_tiles; past the last tile (r10 = tiles left <= pf_tiles) the
            // stream continues at pf_next, so back-to-back calls never start cold
            const int T = 4 * RB;
            lea(rdi, ptr[rsi + T * pf_tiles]);
            imul(r13, r10, -T);
            lea(r13, ptr[r12 + r13 + T * pf_tiles]);
            cmp(r10, pf_tiles);
            cmovle(rdi, r13);
        }
        auto pf_block = [&] {  // 2 lines per block cover the 4 * RB = 112 * nb bytes of a tile
            if (pf_tiles <= 0) return;
            prefetch(ptr[rdi], o.prefetch_hint);
            prefetch(ptr[rdi + 64], o.prefetch_hint);
            add(rdi, 128);
        };
        auto vec = [&](int blk) {  // dot of one trit vector of block rax + 128 * blk
            return [&, blk](const Ymm& t, int k, int j) {
                vpabsb(ymm11, t);
                vpsubusb(ymm11, ymm11, ymm4);
                vpbroadcastq(ymm12, qword[rax + kQ8Step * blk + kQ8 * k + 8 * j]);
                vpsignb(ymm12, ymm12, t);
                vpsignb(ymm12, ymm12, ymm11);
                vpmaddubsw(ymm12, ymm5, ymm12);
                vpmaddwd(ymm12, ymm12, ymm6);
                vcvtdq2ps(ymm12, ymm12);
                vfmadd231ps(Ymm(j), ymm12, ymm9);
            };
        };
        if (!pipe) {
            mov(r11, nb);
            align(32);
            L(l_blk);
            loop_begin = getSize();
            pf_block();
            load_hd(RB);
            vpshufb(xmm10, xmm13, ptr[rip + pd_]);
            vcvtph2ps(ymm10, xmm10);
            tile_block(RB, vec(0), [&](int k) {
                vbroadcastss(ymm9, dword[rbx + 4 * k]);
                vmulps(ymm9, ymm9, ymm10);
            });
            add(rcx, kBlk);
            add(rax, kQ8Step);
            add(rbx, kDyStep);
            dec(r11);
            jnz(l_blk, T_NEAR);
            loop_end = getSize();
        } else {
            // Software pipeline: the decode of block i + 1 (sources, qh planes, d_w) is parked in
            // the other slot while block i's dot products run from L1, so a block no longer waits
            // for its own ~40-cycle decode chain. Two blocks per iteration (nb is even).
            decode_slot(0, RB, 0);
            mov(r11, nb / 2);
            align(32);
            L(l_blk);
            loop_begin = getSize();
            pf_block();
            decode_slot(1, RB, kBlk);      // block 2m + 1
            compute_slot(0, 0, vec(0));    // block 2m
            pf_block();
            dec(r11);
            jz(l_last, T_NEAR);
            decode_slot(0, RB, 2 * kBlk);  // block 2m + 2
            compute_slot(1, 1, vec(1));    // block 2m + 1
            add(rcx, 2 * kBlk);
            add(rax, 2 * kQ8Step);
            add(rbx, 2 * kDyStep);
            jmp(l_blk, T_NEAR);
            loop_end = getSize();
            L(l_last);
            compute_slot(1, 1, vec(1));    // block nb - 1
        }

        reduce4(ymm0, ymm1, ymm2, ymm3, ymm12);
        vmovups(ptr[r9], xmm0);
        add(r9, 16);
        add(rsi, 4 * RB);
        dec(r10);
        jnz(l_tile, T_NEAR);

        if (pipe) add(rsp, kSlotFrame);
        L(l_done);
        epilogue();
        emit_constants();
        setProtectModeRE();
    }

private:
    static constexpr int kSlotBytes = 160;  // A_lo, A_hi, B, H, d_w
    static constexpr int kSlotFrame = 2 * kSlotBytes + 32;
    Address slot(int s, int field) { return ptr[rbp + kSlotBytes * s + 32 * field]; }

    void decode_slot(int s, int RB, int off) {
        load_hd(RB, off);
        vpshufb(xmm10, xmm13, ptr[rip + pd_]);
        vcvtph2ps(ymm10, xmm10);
        vmovaps(slot(s, 4), ymm10);
        load_sources(RB, off);
        vmovdqa(slot(s, 0), ymm7);
        vmovdqa(slot(s, 1), ymm8);
        vmovdqa(slot(s, 2), ymm15);
        h_source();
        vmovdqa(slot(s, 3), ymm8);
    }
    template <class Vec>
    void compute_slot(int s, int blk, Vec&& vec) {
        vmovdqa(ymm7, slot(s, 0));
        vmovdqa(ymm8, slot(s, 1));
        vmovdqa(ymm15, slot(s, 2));
        visit(
            vec,
            [&](int k) {
                vbroadcastss(ymm9, dword[rbx + kDyStep * blk + 4 * k]);
                vmulps(ymm9, ymm9, slot(s, 4));
            },
            [&] { vmovdqa(ymm8, slot(s, 3)); });
    }
};

// ---- gemm phase 1: decode one 4-row tile into sign vectors + scale forms ---------------------
// void fn(const uint8_t* w_tile, uint8_t* scratch, int64_t nb)
class UnpackJit : public JitBase {
public:
    UnpackJit(int nb, const Options& o) {
        const int RB = kBlk * nb;
        Label l_blk;
        prologue();
        vmovdqa(ymm4, ptr[rip + c42_]);
        mov(r11, r8);
        lea(rdi, ptr[rcx + 4 * RB]);  // next tile: arrives while this tile's tokens are streamed
        align(32);
        L(l_blk);
        loop_begin = getSize();
        if (o.unpack_prefetch) {
            prefetch(ptr[rdi], o.prefetch_hint);
            prefetch(ptr[rdi + 64], o.prefetch_hint);
            add(rdi, 128);
        }
        load_hd(RB);
        // d_w per lane pair (vmulps form) and signed significand / exponent (mant_madd form)
        vpshufb(xmm14, xmm13, ptr[rip + pd_]);
        vcvtph2ps(ymm10, xmm14);
        vmovaps(ptr[rdx + kScrDw], ymm10);
        vpsrlw(xmm12, xmm14, 10);
        vpand(xmm12, xmm12, ptr[rip + w001f_]);   // e
        vpand(xmm11, xmm14, ptr[rip + w03ff_]);   // mantissa bits
        vpxor(xmm9, xmm9, xmm9);
        vpcmpeqw(xmm9, xmm12, xmm9);               // e == 0 (zero / subnormal)
        vpandn(xmm9, xmm9, ptr[rip + w0400_]);     // implicit bit of normal numbers
        vpor(xmm11, xmm11, xmm9);
        vpsignw(xmm11, xmm11, xmm14);              // m: |m| < 2^11, negated for negative d
        vpmaxsw(xmm12, xmm12, ptr[rip + w0001_]);
        vpsubw(xmm12, xmm12, ptr[rip + w0019_]);   // E = max(e, 1) - 25: d = m * 2^E
        vpmovsxwd(ymm12, xmm12);
        vpslld(ymm12, ymm12, 23);
        vmovdqa(ptr[rdx + kScrE], ymm12);
        vpunpcklwd(xmm9, xmm11, xmm11);            // [m0 x4, m1 x4]
        vpunpckhwd(xmm11, xmm11, xmm11);           // [m2 x4, m3 x4]
        vinserti128(ymm9, ymm9, xmm11, 1);
        vmovdqa(ptr[rdx + kScrM], ymm9);
        tile_block(
            RB,
            [&](const Ymm& t, int k, int j) {
                vpabsb(ymm11, t);
                vpsubusb(ymm11, ymm11, ymm4);
                vpsignb(ymm11, t, ymm11);  // r where |r| > 42, else 0: sign(t - 1)
                vmovdqa(ptr[rdx + kScrSigns + 32 * (4 * k + j)], ymm11);
            },
            [&](int) {});
        add(rcx, kBlk);
        add(rdx, static_cast<int>(kScratchBlockBytes));
        dec(r11);
        jnz(l_blk, T_NEAR);
        loop_end = getSize();
        epilogue();
        emit_constants();
        setProtectModeRE();
    }
};

// ---- gemm phase 2: stream tokens over a decoded tile -----------------------------------------
// void fn(const uint8_t* scratch, const ActQ8* x, float* const* y, int64_t n_tok, int64_t r0_bytes)
// Token pairs: ymm 0-3 / 4-7 acc, 8 ones8, 9 ones16 (vmulps form), 10/11 scales, 12 signs, 13/14 acts,
// 15 the block's signed significands M (mant_madd form)
class TokJit : public JitBase {
public:
    TokJit(int nb, bool mant) {
        Label l_pair, l_blk2, l_single, l_blk1, l_done;
        prologue();
        mov(r10, stack_arg(4));
        vmovdqa(ymm8, ptr[rip + ones8_]);
        if (!mant) vmovdqa(ymm9, ptr[rip + ones16_]);
        xor_(r13, r13);

        // ---- two tokens at a time
        L(l_pair);
        lea(rax, ptr[r13 + 2]);
        cmp(rax, r9);
        jg(l_single, T_NEAR);
        mov(r14, r13);
        shl(r14, 4);
        mov(rax, ptr[rdx + r14]);
        mov(rbx, ptr[rdx + r14 + 8]);
        mov(rsi, ptr[rdx + r14 + 16]);
        mov(rdi, ptr[rdx + r14 + 24]);
        mov(r11, rcx);
        mov(r12, nb);
        for (int i = 0; i < 8; ++i) vxorps(Ymm(i), Ymm(i), Ymm(i));
        align(32);
        L(l_blk2);
        loop_begin = getSize();
        if (mant) {  // the block's significands M and exponent shifts E stay in registers
            vmovdqa(ymm15, ptr[r11 + kScrM]);
            vmovdqa(ymm9, ptr[r11 + kScrE]);
        }
        for (int k = 0; k < 4; ++k) {
            scale(ymm10, rbx, k, mant);
            scale(ymm11, rdi, k, mant);
            for (int j = 0; j < 4; ++j) {
                const int v = 4 * k + j;
                vmovdqa(ymm12, ptr[r11 + kScrSigns + 32 * v]);
                vpbroadcastq(ymm13, qword[rax + kQ8 * k + 8 * j]);
                vpbroadcastq(ymm14, qword[rsi + kQ8 * k + 8 * j]);
                vpsignb(ymm13, ymm13, ymm12);
                vpsignb(ymm14, ymm14, ymm12);
                vpmaddubsw(ymm13, ymm8, ymm13);
                vpmaddubsw(ymm14, ymm8, ymm14);
                madd(ymm13, mant);
                madd(ymm14, mant);
                vcvtdq2ps(ymm13, ymm13);
                vcvtdq2ps(ymm14, ymm14);
                vfmadd231ps(Ymm(j), ymm13, ymm10);
                vfmadd231ps(Ymm(4 + j), ymm14, ymm11);
            }
        }
        add(r11, static_cast<int>(kScratchBlockBytes));
        add(rax, kQ8Step);
        add(rsi, kQ8Step);
        add(rbx, kDyStep);
        add(rdi, kDyStep);
        dec(r12);
        jnz(l_blk2, T_NEAR);
        loop_end = getSize();
        reduce4(ymm0, ymm1, ymm2, ymm3, ymm12);
        mov(r15, ptr[r8 + r13 * 8]);
        vmovups(ptr[r15 + r10], xmm0);
        reduce4(ymm4, ymm5, ymm6, ymm7, ymm12);
        mov(r15, ptr[r8 + r13 * 8 + 8]);
        vmovups(ptr[r15 + r10], xmm4);
        add(r13, 2);
        jmp(l_pair, T_NEAR);

        // ---- last odd token
        L(l_single);
        cmp(r13, r9);
        jge(l_done, T_NEAR);
        mov(r14, r13);
        shl(r14, 4);
        mov(rax, ptr[rdx + r14]);
        mov(rbx, ptr[rdx + r14 + 8]);
        mov(r11, rcx);
        mov(r12, nb);
        for (int i = 0; i < 4; ++i) vxorps(Ymm(i), Ymm(i), Ymm(i));
        align(32);
        L(l_blk1);
        if (mant) {
            vmovdqa(ymm15, ptr[r11 + kScrM]);
            vmovdqa(ymm9, ptr[r11 + kScrE]);
        }
        for (int k = 0; k < 4; ++k) {
            scale(ymm10, rbx, k, mant);
            for (int j = 0; j < 4; ++j) {
                const int v = 4 * k + j;
                vpbroadcastq(ymm13, qword[rax + kQ8 * k + 8 * j]);
                vpsignb(ymm13, ymm13, ptr[r11 + kScrSigns + 32 * v]);
                vpmaddubsw(ymm13, ymm8, ymm13);
                madd(ymm13, mant);
                vcvtdq2ps(ymm13, ymm13);
                vfmadd231ps(Ymm(j), ymm13, ymm10);
            }
        }
        add(r11, static_cast<int>(kScratchBlockBytes));
        add(rax, kQ8Step);
        add(rbx, kDyStep);
        dec(r12);
        jnz(l_blk1, T_NEAR);
        reduce4(ymm0, ymm1, ymm2, ymm3, ymm12);
        mov(r15, ptr[r8 + r13 * 8]);
        vmovups(ptr[r15 + r10], xmm0);

        L(l_done);
        epilogue();
        emit_constants();
        setProtectModeRE();
    }

private:
    // s <- per-lane-pair scale of sub-block k for the token whose f32 block scales are at dy
    void scale(const Ymm& s, const Xbyak::Reg64& dy, int k, bool mant) {
        if (mant) {  // d_y * 2^E (exact: integer add on the f32 exponent)
            vpbroadcastd(s, dword[dy + 4 * k]);
            vpaddd(s, s, ymm9);  // E of the block (ymm9: no ones16 in this form)
        } else {     // d_w * d_y (exact product of two fp16 values)
            vbroadcastss(s, dword[dy + 4 * k]);
            vmulps(s, s, ptr[r11 + kScrDw]);
        }
    }
    void madd(const Ymm& y, bool mant) {
        if (mant)
            vpmaddwd(y, y, ymm15);  // m * quad sums (M of the block, loaded once into ymm15)
        else
            vpmaddwd(y, y, ymm9);              // quad sums
    }
};

using GemvFn = void (*)(const uint8_t*, const int8_t*, const float*, float*, int64_t, const uint8_t*);
using UnpackFn = void (*)(const uint8_t*, uint8_t*, int64_t);
using TokFn = void (*)(const uint8_t*, const ActQ8*, float* const*, int64_t, int64_t);

struct ShapeKernels {
    int nb = 0;
    std::unique_ptr<GemvJit> gemv;
    std::unique_ptr<UnpackJit> unpack;
    std::unique_ptr<TokJit> tok;
    GemvFn gemv_fn = nullptr;
    UnpackFn unpack_fn = nullptr;
    TokFn tok_fn = nullptr;
};

constexpr int kShapes[] = {16, 4};  // K = 2048 (gate/up), K = 512 (down)

Options g_opts;
std::unique_ptr<ShapeKernels[]> g_kernels;
std::once_flag g_once;

void build_kernels() {
    auto ks = std::make_unique<ShapeKernels[]>(std::size(kShapes));
    for (size_t i = 0; i < std::size(kShapes); ++i) {
        ShapeKernels& s = ks[i];
        s.nb = kShapes[i];
        s.gemv = std::make_unique<GemvJit>(s.nb, g_opts);
        s.unpack = std::make_unique<UnpackJit>(s.nb, g_opts);
        s.tok = std::make_unique<TokJit>(s.nb, g_opts.mant_madd);
        s.gemv_fn = s.gemv->getCode<GemvFn>();
        s.unpack_fn = s.unpack->getCode<UnpackFn>();
        s.tok_fn = s.tok->getCode<TokFn>();
    }
    g_kernels = std::move(ks);
}

const ShapeKernels& kernels(int nb) {
    std::call_once(g_once, [] {
        if (!g_kernels) build_kernels();
    });
    for (size_t i = 0; i < std::size(kShapes); ++i)
        if (g_kernels[i].nb == nb) return g_kernels[i];
    std::fprintf(stderr, "xjit: no PTQ1_0 kernel for %d blocks per row\n", nb);
    std::abort();
}

}  // namespace

void act_pack(const BlockQ8_0* q, int64_t n_blocks, int8_t* qs, float* dy) {
    for (int64_t k = 0; k < n_blocks; ++k) {
        int8_t* o = qs + k * QK8_0;
        if ((q[k].d & 0x7FFF) == 0) {  // d == +-0: oracle term fma(P, d_w * 0, acc) == acc
            std::memset(o, 0, QK8_0);
            dy[k] = 1.0f;
        } else {
            std::memcpy(o, q[k].qs, QK8_0);
            dy[k] = _cvtsh_ss(q[k].d);
        }
    }
}

void quantize_act(const float* x, int64_t n, int8_t* qs, float* dy) {
    constexpr int64_t kChunk = 64;  // blocks per pass through the reference quantizer
    BlockQ8_0 tmp[kChunk];
    for (int64_t b0 = 0; b0 < n / QK8_0; b0 += kChunk) {
        const int64_t nb = std::min<int64_t>(kChunk, n / QK8_0 - b0);
        kern::quantize_row_q8_0(x + b0 * QK8_0, tmp, nb * QK8_0);  // the oracle's exact arithmetic
        act_pack(tmp, nb, qs + b0 * QK8_0, dy + b0);
    }
}

bool supported(int nb) {
    for (int s : kShapes)
        if (s == nb) return true;
    return false;
}

void gemv(const void* w, int nb, int64_t n_rows, const ActQ8& x, float* y, const void* pf_next) {
    const ShapeKernels& k = kernels(nb);
    const uint8_t* wb = static_cast<const uint8_t*>(w);
    const int64_t n_tiles = n_rows / kTileRows;
    const uint8_t* nx = pf_next ? static_cast<const uint8_t*>(pf_next)
                                : wb + static_cast<size_t>(n_tiles) * kTileRows * kBlk * static_cast<size_t>(nb);
    k.gemv_fn(wb, x.qs, x.dy, y, n_tiles, nx);
}

size_t gemm_scratch_bytes(int nb) { return kScratchBlockBytes * static_cast<size_t>(nb); }

void gemm(const void* w, int nb, int64_t n_rows, int n_tok, const ActQ8* x, float* const* y, void* scratch) {
    if (n_tok <= 0) return;
    if (n_tok == 1) {
        gemv(w, nb, n_rows, x[0], y[0]);
        return;
    }
    const ShapeKernels& k = kernels(nb);
    const uint8_t* wb = static_cast<const uint8_t*>(w);
    uint8_t* scr = static_cast<uint8_t*>(scratch);
    const size_t tile_bytes = static_cast<size_t>(kTileRows) * kBlk * static_cast<size_t>(nb);
    const int64_t n_tiles = n_rows / kTileRows;
    // token chunks keep their activations in L2 while every tile of the row range passes over them
    for (int t0 = 0; t0 < n_tok; t0 += kGemmTokChunk) {
        const int nt = std::min(kGemmTokChunk, n_tok - t0);
        for (int64_t tile = 0; tile < n_tiles; ++tile) {
            k.unpack_fn(wb + static_cast<size_t>(tile) * tile_bytes, scr, nb);
            k.tok_fn(scr, x + t0, y + t0, nt, tile * kTileRows * static_cast<int64_t>(sizeof(float)));
        }
    }
}

void set_options(const Options& o) {
    std::call_once(g_once, [] {});  // later kernels() calls must not rebuild over us
    g_opts = o;
    build_kernels();
}

const Options& options() { return g_opts; }

int code_count() { return static_cast<int>(std::size(kShapes)) * 3; }

CodeInfo code_info(int i) {
    CodeInfo ci;
    if (i < 0 || i >= code_count()) return ci;
    const ShapeKernels& s = kernels(kShapes[i / 3]);
    const JitBase* g = nullptr;
    static const char* const names[] = {"gemv_nb16", "unpack_nb16", "tok_nb16", "gemv_nb4", "unpack_nb4", "tok_nb4"};
    switch (i % 3) {
        case 0: g = s.gemv.get(); break;
        case 1: g = s.unpack.get(); break;
        default: g = s.tok.get(); break;
    }
    ci.name = names[i];
    ci.code = g->getCode();
    ci.size = g->getSize();
    ci.loop_begin = g->loop_begin;
    ci.loop_end = g->loop_end;
    return ci;
}

}  // namespace tritfabric::xjit
