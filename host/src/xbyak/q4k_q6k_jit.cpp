// TritFabric — WP-1.3c Xbyak Q4_K / Q6_K x Q8_K trunk microkernels. See xbyak_trunk.hpp for
// the numerical contract.
//
// Q4_K (CPU_REPACK q4_K_8x8 arithmetic), per output and 256-block:
//   isb_j = sum_{e in sub-blocks 2j, 2j+1} sc_e * q4_e * q8_e    (exact int, j = 0..3)
//   msb_j = m_2j * bsum_2j + m_2j+1 * bsum_2j+1                  (exact int)
//   gemm order: acc = fma(isb_j, d*D, acc), accm = fma(msb_j, dmin*D, accm) for j = 0..3
//   gemv order: acc = fma(sum isb, d*D, acc), accm = fma(sum msb, dmin*D, accm)
//   result acc - accm.
// gemv tile (4 rows): the 16-byte headers [d|dmin, u0, u1, u2] of the 4 rows are transposed so the
//   6-bit scale/min unpacking runs once for all rows in 32-bit lanes; every 32-byte activation
//   vector is loaded once and serves the 4 rows; per row the integer sum stays in one 8-lane
//   vector (vpmaddubsw + vpmaddwd with the vpshufb-broadcast sub-block scale), the 4 row sums and
//   the 4 mins sums are reduced by vphaddd trees and interleaved as [I0 M0 I1 M1 ...] so a single
//   vfmadd231ps against [dd0 dm0 dd1 dm1 ...] advances all 8 scalar chains (acc_r, accm_r) of the
//   oracle per block.
// gemm tile (4 rows x 2 tokens): lane 4t + r carries output (r, t); per sub-block pair the 8 exact
//   sums are reduced with a vphaddd tree and fed to one FMA (gemm order) or summed first (gemv).
//
// Q6_K, per output and 256-block (vec_dot_q6_K_q8_K):
//   sumi (8 int32 lanes, lane L = elements 4L..4L+3 of each 32-vector, scaled) - 32 * madd(bsums,
//   scales) -> acc = fma(D * d, float(lanes), acc) (8 lanes), result hsum_float_8(acc).
//   tiled (n_total >= 8): S = exact block integer, res = d * float(S), acc = acc + res * D.
// gemv tile (4 rows): 4 accumulators, the activation vectors are FMA-free memory operands of
//   vpmaddubsw shared by the rows; gemm tile (4 rows x 2 tokens): the 6-bit decode of a row runs
//   once for both tokens.
#include "trunk_jit_internal.hpp"

#include <algorithm>
#include <cstring>

namespace tritfabric::xjit::trunk::detail {

namespace {

using Xbyak::Label;
using Xbyak::Reg64;
using Xbyak::Xmm;
using Xbyak::Ymm;

constexpr int kQ4Blk = 144;   // sizeof(BlockQ4_K)
constexpr int kQ6Blk = 210;   // sizeof(BlockQ6_K)
constexpr int kQ8Blk = 292;   // sizeof(BlockQ8_K)
constexpr int kQ8Qs = 4;      // BlockQ8_K::qs offset
constexpr int kQ8Bsums = 260; // BlockQ8_K::bsums offset

class QkBase : public JitBase {
protected:
    Label m0f_, km1_, km2_, km3_, ctrl_, c03_, c0c_, c30_, cc0_, q6shuf_, perm_even_, perm_odd_;

    void emit_constants() {
        align(32);
        auto fill32 = [&](Label& l, uint8_t v) {
            uint8_t b[32];
            std::memset(b, v, sizeof(b));
            bytes32(l, b);
        };
        fill32(m0f_, 0x0F);
        fill32(c03_, 0x03);
        fill32(c0c_, 0x0C);
        fill32(c30_, 0x30);
        fill32(cc0_, 0xC0);
        {
            const uint32_t a[8] = {0x3f3f3f3f, 0x3f3f3f3f, 0x3f3f3f3f, 0x3f3f3f3f, 0, 0, 0, 0};
            dwords8(km1_, a);
            const uint32_t b[8] = {0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0, 0, 0, 0};
            dwords8(km2_, b);
            const uint32_t c[8] = {0x03030303, 0x03030303, 0x03030303, 0x03030303, 0, 0, 0, 0};
            dwords8(km3_, c);
            const uint32_t e[8] = {0, 2, 4, 6, 0, 2, 4, 6};
            dwords8(perm_even_, e);
            const uint32_t o[8] = {1, 3, 5, 7, 1, 3, 5, 7};
            dwords8(perm_odd_, o);
        }
        // ctrl(h, k) (32 B each, index 8h + k): int16 lanes = zero-extended byte 8h + k of an
        // 8-byte-per-row scale table [row 2p | row 2p+1] (both 128-bit lanes)
        L(ctrl_);
        for (int h = 0; h < 2; ++h)
            for (int k = 0; k < 8; ++k)
                for (int i = 0; i < 32; ++i) db(i % 2 == 0 ? static_cast<uint8_t>(8 * h + k) : 0x80);
        // k_shuffle_q6 (get_scale_shuffle): row i = [2i x 8, 2i+1 x 8]
        L(q6shuf_);
        for (int i = 0; i < 8; ++i)
            for (int b = 0; b < 16; ++b) db(static_cast<uint8_t>(2 * i + (b >= 8 ? 1 : 0)));
    }
    Xbyak::Address ctrl(int h, int k) { return ptr[rip + ctrl_ + 32 * (8 * h + k)]; }

    // Transposes the 16-byte headers of 4 Q4_K rows at [blk + r*RB] and unpacks the 6-bit
    // scales/mins (kmask1/2/3 sequence of the reference). Outputs:
    //   xD = [r0.(d|dmin), r1, r2, r3] (fp16 pairs), xSc01/xSc23 = 8 scale bytes of rows (0,1)/(2,3),
    //   xMn01/xMn23 = 8 min bytes of rows (0,1)/(2,3). Temps t0..t3. All Xmm.
    void q4k_header4(const Reg64& blk, int RB, const Xmm& xD, const Xmm& xSc01, const Xmm& xSc23, const Xmm& xMn01,
                     const Xmm& xMn23, const Xmm& t0, const Xmm& t1, const Xmm& t2, const Xmm& t3) {
        vmovdqu(t0, ptr[blk]);
        vmovdqu(t1, ptr[blk + RB]);
        vpunpckldq(t2, t0, t1);     // [r0.D, r1.D, r0.u0, r1.u0]
        vpunpckhdq(t3, t0, t1);     // [r0.u1, r1.u1, r0.u2, r1.u2]
        vmovdqu(t0, ptr[blk + 2 * RB]);
        vmovdqu(t1, ptr[blk + 3 * RB]);
        vpunpckldq(xSc01, t0, t1);  // [r2.D, r3.D, r2.u0, r3.u0]
        vpunpckhdq(xSc23, t0, t1);  // [r2.u1, r3.u1, r2.u2, r3.u2]
        vpunpcklqdq(xD, t2, xSc01);     // D
        vpunpckhqdq(t2, t2, xSc01);     // U0
        vpunpcklqdq(t0, t3, xSc23);     // U1
        vpunpckhqdq(t3, t3, xSc23);     // U2
        // utmp3 = ((U2 >> 4) & km2) | (((U1 >> 6) & km3) << 4)        mins 4..7
        vpsrld(t1, t3, 4);
        vpand(t1, t1, ptr[rip + km2_]);
        vpsrld(xMn23, t0, 6);
        vpand(xMn23, xMn23, ptr[rip + km3_]);
        vpslld(xMn23, xMn23, 4);
        vpor(t1, t1, xMn23);
        // utmp2 = U1 & km1                                              mins 0..3
        vpand(t0, t0, ptr[rip + km1_]);
        // utmp1 = (U2 & km2) | (((U0 >> 6) & km3) << 4)                scales 4..7
        vpand(t3, t3, ptr[rip + km2_]);
        vpsrld(xMn01, t2, 6);
        vpand(xMn01, xMn01, ptr[rip + km3_]);
        vpslld(xMn01, xMn01, 4);
        vpor(t3, t3, xMn01);
        // utmp0 = U0 & km1                                              scales 0..3
        vpand(t2, t2, ptr[rip + km1_]);
        vpunpckldq(xSc01, t2, t3);  // rows 0,1: scales 0..7
        vpunpckhdq(xSc23, t2, t3);  // rows 2,3
        vpunpckldq(xMn01, t0, t1);  // rows 0,1: mins 0..7
        vpunpckhdq(xMn23, t0, t1);  // rows 2,3
    }

    // xmm(dst) <- hsum_float_8(src) (tinyBLAS / quants.c order); clobbers t
    void hsum8(const Xmm& dst, const Ymm& src, const Xmm& t) {
        vextractf128(dst, src, 1);
        vaddps(dst, dst, Xmm(src.getIdx()));
        vmovhlps(t, dst, dst);
        vaddps(dst, dst, t);
        vmovshdup(t, dst);
        vaddss(dst, dst, t);
    }

    // Q6_K: q4_0..q4_3 of half j of the row at `row` (ql at +64j, qh at +128+32j) into
    // q[0..3]; m0f = 0x0F register; t0..t2 temps (B1, B2, H)
    void q6k_decode(const Reg64& row, int off, int j, const Ymm (&q)[4], const Ymm& m0f, const Ymm& t0, const Ymm& t1,
                    const Ymm& t2, const Ymm& t3) {
        vmovdqu(t0, ptr[row + off + 64 * j]);        // ql[64j .. +32)
        vmovdqu(t1, ptr[row + off + 64 * j + 32]);   // ql[64j+32 .. +32)
        vmovdqu(t2, ptr[row + off + 128 + 32 * j]);  // qh[32j .. +32)
        vpand(q[0], t2, ptr[rip + c03_]);
        vpsllw(q[0], q[0], 4);
        vpand(t3, t0, m0f);
        vpor(q[0], q[0], t3);                        // (B1 & 15) | ((H & 3) << 4)
        vpand(q[1], t2, ptr[rip + c0c_]);
        vpsllw(q[1], q[1], 2);
        vpand(t3, t1, m0f);
        vpor(q[1], q[1], t3);                        // (B2 & 15) | ((H & 12) << 2)
        vpand(q[2], t2, ptr[rip + c30_]);
        vpsrlw(t0, t0, 4);
        vpand(t0, t0, m0f);
        vpor(q[2], q[2], t0);                        // ((B1 >> 4) & 15) | (H & 48)
        vpand(q[3], t2, ptr[rip + cc0_]);
        vpsrlw(q[3], q[3], 2);
        vpsrlw(t1, t1, 4);
        vpand(t1, t1, m0f);
        vpor(q[3], q[3], t1);                        // ((B2 >> 4) & 15) | ((H & 0xC0) >> 2)
    }

    // standard prefetch-pointer setup of a tile loop: rdi <- tile t + pf_tiles, continuing at
    // pf_next (r12) past the last tile; r9 = tiles left, rsi = tile base; clobbers r13
    void pf_setup(int TB, int pf_tiles) {
        lea(rdi, ptr[rsi + TB * pf_tiles]);
        imul(r13, r9, -TB);
        lea(r13, ptr[r12 + r13 + TB * pf_tiles]);
        cmp(r9, pf_tiles);
        cmovle(rdi, r13);
    }
};

// ---- gemv Q4_K -------------------------------------------------------------------------------
// void fn(const uint8_t* w, const BlockQ8_K* x, float* y, int64_t n_tiles, const uint8_t* pf_next)
// ymm0-3 row integer sums, 4 ACC [acc0 accm0 acc1 accm1 ...], 5 0x0F, 6/7 scale tables rows 01/23,
// 8/9 activation vectors, 10-15 temps. Stack (rbp): Q8S table (32 B per block), M (16 B), DDm (32 B).
class GemvQ4kJit : public QkBase {
public:
    GemvQ4kJit(int nb, const Options& o) {
        const int RB = nb * kQ4Blk;
        const int TB = 4 * RB;
        const int pf_tiles = pf_tiles_for(o, TB);
        const int kQ8S = 0, kM = 32 * nb, kDDm = kM + 32;
        const int kScr = kDDm + 32 + 32;
        Label l_tile, l_blk, l_done;
        prologue();
        mov(r12, stack_arg(4));
        sub(rsp, kScr);
        lea(rbp, ptr[rsp + 31]);
        and_(rbp, -32);
        test(r9, r9);
        jle(l_done, T_NEAR);
        // activation-only: per block the 8 sub-block sums of 32 (hadd of the 16 bsums), both lanes
        for (int i = 0; i < nb; ++i) {
            vmovdqu(xmm0, ptr[rdx + kQ8Blk * i + kQ8Bsums]);
            vphaddw(xmm0, xmm0, ptr[rdx + kQ8Blk * i + kQ8Bsums + 16]);
            vinserti128(ymm0, ymm0, xmm0, 1);
            vmovdqa(ptr[rbp + kQ8S + 32 * i], ymm0);
        }
        vmovdqa(ymm5, ptr[rip + m0f_]);
        mov(rsi, rcx);
        if (o.entry_prefetch && pf_tiles > 0)
            for (int off = 0; off < std::min(pf_tiles * TB, 4096); off += 64) prefetch(ptr[rcx + off], o.pf_hint);

        L(l_tile);
        vxorps(ymm4, ymm4, ymm4);
        mov(rax, rsi);
        mov(rbx, rdx);
        lea(r14, ptr[rbp + kQ8S]);
        if (pf_tiles > 0) pf_setup(TB, pf_tiles);
        mov(r11, nb);
        align(32);
        L(l_blk);
        loop_begin = getSize();
        // ---- A: headers of the 4 rows
        q4k_header4(rax, RB, xmm13, xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm14);
        vcvtph2ps(ymm13, xmm13);              // [d0 dm0 d1 dm1 d2 dm2 d3 dm3]
        vbroadcastss(ymm14, ptr[rbx]);        // D
        vmulps(ymm13, ymm13, ymm14);          // dd = d * D, dm = dmin * D
        vmovaps(ptr[rbp + kDDm], ymm13);
        vinserti128(ymm6, ymm6, xmm6, 1);
        vinserti128(ymm7, ymm7, xmm7, 1);
        vpmovzxbw(ymm8, xmm8);                // [r0 mins | r1 mins] int16
        vpmovzxbw(ymm9, xmm9);                // [r2 mins | r3 mins]
        vpmaddwd(ymm8, ymm8, ptr[r14]);       // [msb r0 | msb r1]
        vpmaddwd(ymm9, ymm9, ptr[r14]);       // [msb r2 | msb r3]
        vphaddd(ymm8, ymm8, ymm9);
        vphaddd(ymm8, ymm8, ymm8);            // lane0 [M0 M2 M0 M2]  lane1 [M1 M3 M1 M3]
        vextracti128(xmm9, ymm8, 1);
        vpunpckldq(xmm9, xmm8, xmm9);         // [M0 M1 M2 M3]
        vmovdqa(ptr[rbp + kM], xmm9);
        // ---- B: integer sums of the 4 rows (activation vectors shared)
        for (int j = 0; j < 4; ++j) {
            vmovdqu(ymm8, ptr[rbx + kQ8Qs + 64 * j]);
            vmovdqu(ymm9, ptr[rbx + kQ8Qs + 64 * j + 32]);
            for (int r = 0; r < 4; ++r) {
                const Ymm& sc = r < 2 ? ymm6 : ymm7;
                const int h = r & 1;
                vmovdqu(ymm10, ptr[rax + r * RB + 16 + 32 * j]);
                vpsrlw(ymm11, ymm10, 4);
                vpand(ymm10, ymm10, ymm5);           // sub-block 2j
                vpand(ymm11, ymm11, ymm5);           // sub-block 2j + 1
                vpmaddubsw(ymm10, ymm10, ymm8);
                vpmaddubsw(ymm11, ymm11, ymm9);
                vpshufb(ymm12, sc, ctrl(h, 2 * j));
                vpmaddwd(ymm10, ymm10, ymm12);
                vpshufb(ymm12, sc, ctrl(h, 2 * j + 1));
                vpmaddwd(ymm11, ymm11, ymm12);
                if (j == 0) {
                    vpaddd(Ymm(r), ymm10, ymm11);
                } else {
                    vpaddd(Ymm(r), Ymm(r), ymm10);
                    vpaddd(Ymm(r), Ymm(r), ymm11);
                }
            }
        }
        // ---- C: [I0 M0 I1 M1 I2 M2 I3 M3] -> one FMA for the 8 oracle chains
        vphaddd(ymm10, ymm0, ymm1);
        vphaddd(ymm11, ymm2, ymm3);
        vphaddd(ymm10, ymm10, ymm11);
        vextracti128(xmm11, ymm10, 1);
        vpaddd(xmm10, xmm10, xmm11);          // I
        vmovdqa(xmm11, ptr[rbp + kM]);
        vpunpckldq(xmm12, xmm10, xmm11);
        vpunpckhdq(xmm13, xmm10, xmm11);
        vinserti128(ymm12, ymm12, xmm13, 1);
        vcvtdq2ps(ymm12, ymm12);
        vfmadd231ps(ymm4, ymm12, ptr[rbp + kDDm]);
        if (pf_tiles > 0) {  // the tile streams 4 x 144 B per block: 9 lines
            for (int k = 0; k < 9; ++k) prefetch(ptr[rdi + 64 * k], o.pf_hint);
            add(rdi, 4 * kQ4Blk);
        }
        add(rax, kQ4Blk);
        add(rbx, kQ8Blk);
        add(r14, 32);
        dec(r11);
        jnz(l_blk, T_NEAR);
        loop_end = getSize();
        // y_r = acc_r - accm_r
        vpermilps(ymm12, ymm4, 0xB1);
        vsubps(ymm12, ymm4, ymm12);
        vextractf128(xmm13, ymm12, 1);
        vshufps(xmm12, xmm12, xmm13, 0x88);
        vmovups(ptr[r8], xmm12);
        add(r8, 16);
        add(rsi, TB);
        dec(r9);
        jnz(l_tile, T_NEAR);
        L(l_done);
        add(rsp, kScr);
        epilogue();
        emit_constants();
        setProtectModeRE();
    }
};

// ---- gemv Q6_K -------------------------------------------------------------------------------
// void fn(const uint8_t* w, const BlockQ8_K* x, float* y, int64_t n_tiles, const uint8_t* pf_next)
// ymm0-3 acc, 4 sumi, 5 q8sclsub, 6 0x0F, 7 scales (xmm), 8-11 q4_k, 12 temp, 13-15 ql/qh
class GemvQ6kJit : public QkBase {
public:
    GemvQ6kJit(int nb, const Options& o) {
        const int RB = nb * kQ6Blk;
        const int TB = 4 * RB;
        const int pf_tiles = pf_tiles_for(o, TB);
        const int lines = (4 * kQ6Blk + 63) / 64;
        Label l_tile, l_blk, l_done;
        prologue();
        mov(r12, stack_arg(4));
        sub(rsp, 64);
        lea(rbp, ptr[rsp + 31]);
        and_(rbp, -32);
        test(r9, r9);
        jle(l_done, T_NEAR);
        vmovdqa(ymm6, ptr[rip + m0f_]);
        mov(rsi, rcx);
        if (o.entry_prefetch && pf_tiles > 0)
            for (int off = 0; off < std::min(pf_tiles * TB, 4096); off += 64) prefetch(ptr[rcx + off], o.pf_hint);

        L(l_tile);
        for (int r = 0; r < 4; ++r) vxorps(Ymm(r), Ymm(r), Ymm(r));
        mov(rax, rsi);
        mov(rbx, rdx);
        if (pf_tiles > 0) pf_setup(TB, pf_tiles);
        mov(r11, nb);
        align(32);
        L(l_blk);
        loop_begin = getSize();
        // d_r = D * xd_r for the 4 rows -> [rbp]
        movzx(r13d, word[rax + 208]);
        movzx(r14d, word[rax + RB + 208]);
        shl(r14, 16);
        or_(r13, r14);
        movzx(r14d, word[rax + 2 * RB + 208]);
        shl(r14, 32);
        or_(r13, r14);
        movzx(r14d, word[rax + 3 * RB + 208]);
        shl(r14, 48);
        or_(r13, r14);
        vmovq(xmm12, r13);
        vcvtph2ps(xmm12, xmm12);
        vbroadcastss(xmm13, ptr[rbx]);
        vmulps(xmm12, xmm13, xmm12);
        vmovaps(ptr[rbp], xmm12);
        const Ymm q[4] = {ymm8, ymm9, ymm10, ymm11};
        for (int r = 0; r < 4; ++r) {
            const int ro = r * RB;
            vmovdqu(xmm7, ptr[rax + ro + 192]);
            vpmovsxbw(ymm12, xmm7);                     // scales_16
            vpmaddwd(ymm12, ymm12, ptr[rbx + kQ8Bsums]);
            vpslld(ymm5, ymm12, 5);                     // q8sclsub
            for (int j = 0; j < 2; ++j) {
                q6k_decode(rax, ro, j, q, ymm6, ymm13, ymm14, ymm15, ymm12);
                for (int k = 0; k < 4; ++k) {
                    vpmaddubsw(q[k], q[k], ptr[rbx + kQ8Qs + 128 * j + 32 * k]);
                    vpshufb(xmm12, xmm7, ptr[rip + q6shuf_ + 16 * (4 * j + k)]);
                    vpmovsxbw(ymm12, xmm12);
                    vpmaddwd(q[k], q[k], ymm12);
                }
                vpaddd(ymm8, ymm8, ymm9);
                vpaddd(ymm10, ymm10, ymm11);
                if (j == 0) {
                    vpaddd(ymm4, ymm8, ymm10);
                } else {
                    vpaddd(ymm4, ymm4, ymm8);
                    vpaddd(ymm4, ymm4, ymm10);
                }
            }
            vpsubd(ymm4, ymm4, ymm5);
            vcvtdq2ps(ymm4, ymm4);
            vbroadcastss(ymm12, ptr[rbp + 4 * r]);
            vfmadd231ps(Ymm(r), ymm12, ymm4);
        }
        if (pf_tiles > 0) {  // the tile streams 4 x 210 B per block
            for (int k = 0; k < lines; ++k) prefetch(ptr[rdi + 64 * k], o.pf_hint);
            add(rdi, 4 * kQ6Blk);
        }
        add(rax, kQ6Blk);
        add(rbx, kQ8Blk);
        dec(r11);
        jnz(l_blk, T_NEAR);
        loop_end = getSize();
        for (int r = 0; r < 4; ++r) {
            hsum8(xmm12, Ymm(r), xmm13);
            vmovss(ptr[r8 + 4 * r], xmm12);
        }
        add(r8, 16);
        add(rsi, TB);
        dec(r9);
        jnz(l_tile, T_NEAR);
        L(l_done);
        add(rsp, 64);
        epilogue();
        emit_constants();
        setProtectModeRE();
    }
};

// ---- gemm Q4_K (B >= 2) -----------------------------------------------------------------------
// void fn(const uint8_t* w_tile, const BlockQ8_K* const* acts, float* const* ys, int64_t n_pairs)
// lane 4t + r = output (row r, token t of the pair)
// ymm0 ACC, 1 ACCM, 2 0x0F, 3/4 scale tables rows 01/23, 5 ISUM (gemv order), 6-15 temps.
// Stack (rbp): V[8] (32 B each), DD, DM.
class GemmQ4kJit : public QkBase {
public:
    GemmQ4kJit(int nb, bool gemm_order) {
        const int RB = nb * kQ4Blk;
        const int kV = 0, kDD = 256, kDM = 288, kScr = 320 + 32;
        Label l_pair, l_blk, l_done;
        prologue();
        sub(rsp, kScr);
        lea(rbp, ptr[rsp + 31]);
        and_(rbp, -32);
        test(r9, r9);
        jle(l_done, T_NEAR);
        vmovdqa(ymm2, ptr[rip + m0f_]);
        L(l_pair);
        mov(rax, ptr[rdx]);
        mov(rbx, ptr[rdx + 8]);
        vxorps(ymm0, ymm0, ymm0);
        vxorps(ymm1, ymm1, ymm1);
        mov(r10, rcx);
        mov(r11, nb);
        align(32);
        L(l_blk);
        loop_begin = getSize();
        // ---- A: headers, DD / DM (lane 4t + r = d_r * D_t), MSB_j
        q4k_header4(r10, RB, xmm6, xmm3, xmm4, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13);
        vcvtph2ps(ymm6, xmm6);                   // [d0 dm0 d1 dm1 d2 dm2 d3 dm3]
        vinserti128(ymm3, ymm3, xmm3, 1);
        vinserti128(ymm4, ymm4, xmm4, 1);
        vbroadcastss(xmm10, ptr[rax]);
        vbroadcastss(xmm11, ptr[rbx]);
        vinsertf128(ymm10, ymm10, xmm11, 1);     // [D_t0 x4 | D_t1 x4]
        vmovaps(ymm11, ptr[rip + perm_even_]);
        vpermps(ymm7, ymm11, ymm6);              // [d0..d3 | d0..d3]
        vmovaps(ymm11, ptr[rip + perm_odd_]);
        vpermps(ymm6, ymm11, ymm6);              // [dm0..dm3 | dm0..dm3]
        vmulps(ymm7, ymm7, ymm10);               // dd = d * D
        vmulps(ymm6, ymm6, ymm10);               // dm = dmin * D
        vmovaps(ptr[rbp + kDD], ymm7);
        vmovaps(ptr[rbp + kDM], ymm6);
        // Q8S of the two tokens: [hadd(bsums) t0 | t1]
        vmovdqu(xmm10, ptr[rax + kQ8Bsums]);
        vphaddw(xmm10, xmm10, ptr[rax + kQ8Bsums + 16]);
        vmovdqu(xmm11, ptr[rbx + kQ8Bsums]);
        vphaddw(xmm11, xmm11, ptr[rbx + kQ8Bsums + 16]);
        vinserti128(ymm10, ymm10, xmm11, 1);
        // Y_r = madd([mins_r | mins_r], [Q8S_t0 | Q8S_t1]) = [msb(r,t0) | msb(r,t1)]
        vpmovzxbw(xmm12, xmm8);                  // row 0
        vinserti128(ymm12, ymm12, xmm12, 1);
        vpmaddwd(ymm12, ymm12, ymm10);
        vpsrldq(xmm13, xmm8, 8);                 // row 1
        vpmovzxbw(xmm13, xmm13);
        vinserti128(ymm13, ymm13, xmm13, 1);
        vpmaddwd(ymm13, ymm13, ymm10);
        vpmovzxbw(xmm14, xmm9);                  // row 2
        vinserti128(ymm14, ymm14, xmm14, 1);
        vpmaddwd(ymm14, ymm14, ymm10);
        vpsrldq(xmm15, xmm9, 8);                 // row 3
        vpmovzxbw(xmm15, xmm15);
        vinserti128(ymm15, ymm15, xmm15, 1);
        vpmaddwd(ymm15, ymm15, ymm10);
        // in-lane 4x4 transpose -> MSB_j (lane 4t + r)
        vpunpckldq(ymm6, ymm12, ymm13);
        vpunpckhdq(ymm7, ymm12, ymm13);
        vpunpckldq(ymm8, ymm14, ymm15);
        vpunpckhdq(ymm9, ymm14, ymm15);
        vpunpcklqdq(ymm10, ymm6, ymm8);          // MSB_0
        vpunpckhqdq(ymm11, ymm6, ymm8);          // MSB_1
        vpunpcklqdq(ymm12, ymm7, ymm9);          // MSB_2
        vpunpckhqdq(ymm13, ymm7, ymm9);          // MSB_3
        if (gemm_order) {
            for (int j = 0; j < 4; ++j) {
                vcvtdq2ps(Ymm(10 + j), Ymm(10 + j));
                vfmadd231ps(ymm1, Ymm(10 + j), ptr[rbp + kDM]);
            }
        } else {
            vpaddd(ymm10, ymm10, ymm11);
            vpaddd(ymm10, ymm10, ymm12);
            vpaddd(ymm10, ymm10, ymm13);
            vcvtdq2ps(ymm10, ymm10);
            vfmadd231ps(ymm1, ymm10, ptr[rbp + kDM]);
        }
        // ---- B: per sub-block pair j the 8 exact sums -> ISB_j
        for (int j = 0; j < 4; ++j) {
            for (int r = 0; r < 4; ++r) {
                const Ymm& sc = r < 2 ? ymm3 : ymm4;
                const int h = r & 1;
                vmovdqu(ymm6, ptr[r10 + r * RB + 16 + 32 * j]);
                vpsrlw(ymm7, ymm6, 4);
                vpand(ymm6, ymm6, ymm2);
                vpand(ymm7, ymm7, ymm2);
                vpshufb(ymm8, sc, ctrl(h, 2 * j));
                vpshufb(ymm9, sc, ctrl(h, 2 * j + 1));
                for (int t = 0; t < 2; ++t) {
                    const Reg64& a = t ? rbx : rax;
                    vpmaddubsw(ymm10, ymm6, ptr[a + kQ8Qs + 64 * j]);
                    vpmaddwd(ymm10, ymm10, ymm8);
                    vpmaddubsw(ymm11, ymm7, ptr[a + kQ8Qs + 64 * j + 32]);
                    vpmaddwd(ymm11, ymm11, ymm9);
                    vpaddd(ymm10, ymm10, ymm11);
                    vmovdqa(ptr[rbp + kV + 32 * (4 * t + r)], ymm10);
                }
            }
            reduce8(ymm10, kV);  // ISB_j
            if (gemm_order) {
                vcvtdq2ps(ymm10, ymm10);
                vfmadd231ps(ymm0, ymm10, ptr[rbp + kDD]);
            } else if (j == 0) {
                vmovdqa(ymm5, ymm10);
            } else {
                vpaddd(ymm5, ymm5, ymm10);
            }
        }
        if (!gemm_order) {
            vcvtdq2ps(ymm5, ymm5);
            vfmadd231ps(ymm0, ymm5, ptr[rbp + kDD]);
        }
        add(r10, kQ4Blk);
        add(rax, kQ8Blk);
        add(rbx, kQ8Blk);
        dec(r11);
        jnz(l_blk, T_NEAR);
        loop_end = getSize();
        vsubps(ymm6, ymm0, ymm1);
        mov(r14, ptr[r8]);
        vmovups(ptr[r14], xmm6);
        mov(r14, ptr[r8 + 8]);
        vextractf128(xmm7, ymm6, 1);
        vmovups(ptr[r14], xmm7);
        add(rdx, 16);
        add(r8, 16);
        dec(r9);
        jnz(l_pair, T_NEAR);
        L(l_done);
        add(rsp, kScr);
        epilogue();
        emit_constants();
        setProtectModeRE();
    }

private:
    // dst <- [hsum V(r,t0) r=0..3 | hsum V(r,t1) r=0..3] from the 8 stack slots (V(r,t) at 4t + r);
    // clobbers ymm11..15
    void reduce8(const Ymm& dst, int kV) {
        for (int t = 0; t < 2; ++t) {
            const Ymm a = t ? ymm12 : dst;
            vmovdqa(a, ptr[rbp + kV + 32 * (4 * t + 0)]);
            vmovdqa(ymm13, ptr[rbp + kV + 32 * (4 * t + 1)]);
            vmovdqa(ymm14, ptr[rbp + kV + 32 * (4 * t + 2)]);
            vmovdqa(ymm15, ptr[rbp + kV + 32 * (4 * t + 3)]);
            vphaddd(a, a, ymm13);
            vphaddd(ymm14, ymm14, ymm15);
            vphaddd(a, a, ymm14);
            vextracti128(xmm11, a, 1);
            vpaddd(Xmm(a.getIdx()), Xmm(a.getIdx()), xmm11);
        }
        vinserti128(dst, dst, xmm12, 1);
    }
};

// ---- gemm Q6_K (B >= 2) -----------------------------------------------------------------------
// void fn(const uint8_t* w_tile, const BlockQ8_K* const* acts, float* const* ys, int64_t n_pairs)
// tiled: lane 4t + r accumulates acc + (d * S) * D;  vec_dot: 8 per-(r, t) 8-lane accumulators on
// the stack. ymm0 0x0F, 1 ACC (tiled), 2-6/8/13-15 decode, 7 scales, 9/10 q8sclsub, 11/12 sumi.
// Stack (rbp): V[8] / ACCV[8] (32 B each), XD8, DT, DDV.
class GemmQ6kJit : public QkBase {
public:
    GemmQ6kJit(int nb, bool tiled) {
        const int RB = nb * kQ6Blk;
        const int kV = 0, kXD = 256, kDT = 288, kDDV = 320, kScr = 352 + 32;
        Label l_pair, l_blk, l_done;
        prologue();
        sub(rsp, kScr);
        lea(rbp, ptr[rsp + 31]);
        and_(rbp, -32);
        test(r9, r9);
        jle(l_done, T_NEAR);
        vmovdqa(ymm0, ptr[rip + m0f_]);
        L(l_pair);
        mov(rax, ptr[rdx]);
        mov(rbx, ptr[rdx + 8]);
        vxorps(ymm1, ymm1, ymm1);
        if (!tiled)
            for (int i = 0; i < 8; ++i) vmovaps(ptr[rbp + kV + 32 * i], ymm1);
        mov(r10, rcx);
        mov(r11, nb);
        align(32);
        L(l_blk);
        loop_begin = getSize();
        // xd of the 4 rows (fp16 at +208)
        movzx(r13d, word[r10 + 208]);
        movzx(r14d, word[r10 + RB + 208]);
        shl(r14, 16);
        or_(r13, r14);
        movzx(r14d, word[r10 + 2 * RB + 208]);
        shl(r14, 32);
        or_(r13, r14);
        movzx(r14d, word[r10 + 3 * RB + 208]);
        shl(r14, 48);
        or_(r13, r14);
        vmovq(xmm2, r13);
        vcvtph2ps(xmm2, xmm2);
        vinsertf128(ymm2, ymm2, xmm2, 1);        // XD8 = [xd0..3 | xd0..3]
        vbroadcastss(xmm3, ptr[rax]);
        vbroadcastss(xmm4, ptr[rbx]);
        vinsertf128(ymm3, ymm3, xmm4, 1);        // DT = [D_t0 x4 | D_t1 x4]
        if (tiled) {
            vmovaps(ptr[rbp + kXD], ymm2);
            vmovaps(ptr[rbp + kDT], ymm3);
        } else {
            vmulps(ymm3, ymm3, ymm2);            // d(r,t) = D_t * xd_r
            vmovaps(ptr[rbp + kDDV], ymm3);
        }
        const Ymm q[4] = {ymm2, ymm3, ymm4, ymm5};
        for (int r = 0; r < 4; ++r) {
            const int ro = r * RB;
            vmovdqu(xmm7, ptr[r10 + ro + 192]);
            vpmovsxbw(ymm8, xmm7);
            vpmaddwd(ymm9, ymm8, ptr[rax + kQ8Bsums]);
            vpslld(ymm9, ymm9, 5);                // q8sclsub t0
            vpmaddwd(ymm10, ymm8, ptr[rbx + kQ8Bsums]);
            vpslld(ymm10, ymm10, 5);              // q8sclsub t1
            for (int j = 0; j < 2; ++j) {
                q6k_decode(r10, ro, j, q, ymm0, ymm13, ymm14, ymm15, ymm6);
                for (int k = 0; k < 4; ++k) {
                    vpshufb(xmm8, xmm7, ptr[rip + q6shuf_ + 16 * (4 * j + k)]);
                    vpmovsxbw(ymm8, xmm8);
                    for (int t = 0; t < 2; ++t) {
                        const Reg64& a = t ? rbx : rax;
                        const Ymm& s = t ? ymm12 : ymm11;
                        vpmaddubsw(ymm6, q[k], ptr[a + kQ8Qs + 128 * j + 32 * k]);
                        vpmaddwd(ymm6, ymm6, ymm8);
                        if (j == 0 && k == 0)
                            vmovdqa(s, ymm6);
                        else
                            vpaddd(s, s, ymm6);
                    }
                }
            }
            vpsubd(ymm11, ymm11, ymm9);
            vpsubd(ymm12, ymm12, ymm10);
            if (tiled) {
                vmovdqa(ptr[rbp + kV + 32 * r], ymm11);
                vmovdqa(ptr[rbp + kV + 32 * (4 + r)], ymm12);
            } else {
                for (int t = 0; t < 2; ++t) {
                    const Ymm& s = t ? ymm12 : ymm11;
                    vcvtdq2ps(s, s);
                    vbroadcastss(ymm8, ptr[rbp + kDDV + 4 * (4 * t + r)]);
                    vmovaps(ymm6, ptr[rbp + kV + 32 * (4 * t + r)]);
                    vfmadd231ps(ymm6, ymm8, s);
                    vmovaps(ptr[rbp + kV + 32 * (4 * t + r)], ymm6);
                }
            }
        }
        if (tiled) {
            // S (lane 4t + r) -> res = xd * float(S); acc = acc + res * D
            for (int t = 0; t < 2; ++t) {
                const Ymm a = t ? ymm12 : ymm2;
                vmovdqa(a, ptr[rbp + kV + 32 * (4 * t + 0)]);
                vmovdqa(ymm13, ptr[rbp + kV + 32 * (4 * t + 1)]);
                vmovdqa(ymm14, ptr[rbp + kV + 32 * (4 * t + 2)]);
                vmovdqa(ymm15, ptr[rbp + kV + 32 * (4 * t + 3)]);
                vphaddd(a, a, ymm13);
                vphaddd(ymm14, ymm14, ymm15);
                vphaddd(a, a, ymm14);
                vextracti128(xmm11, a, 1);
                vpaddd(Xmm(a.getIdx()), Xmm(a.getIdx()), xmm11);
            }
            vinserti128(ymm2, ymm2, xmm12, 1);
            vcvtdq2ps(ymm2, ymm2);
            vmulps(ymm2, ymm2, ptr[rbp + kXD]);   // res = xd * float(S)
            vmulps(ymm2, ymm2, ptr[rbp + kDT]);   // p = res * D
            vaddps(ymm1, ymm1, ymm2);             // acc = acc + p
        }
        add(r10, kQ6Blk);
        add(rax, kQ8Blk);
        add(rbx, kQ8Blk);
        dec(r11);
        jnz(l_blk, T_NEAR);
        loop_end = getSize();
        if (tiled) {
            mov(r14, ptr[r8]);
            vmovups(ptr[r14], xmm1);
            mov(r14, ptr[r8 + 8]);
            vextractf128(xmm2, ymm1, 1);
            vmovups(ptr[r14], xmm2);
        } else {
            for (int t = 0; t < 2; ++t) {
                mov(r14, ptr[r8 + 8 * t]);
                for (int r = 0; r < 4; ++r) {
                    vmovaps(ymm6, ptr[rbp + kV + 32 * (4 * t + r)]);
                    hsum8(xmm2, ymm6, xmm3);
                    vmovss(ptr[r14 + 4 * r], xmm2);
                }
            }
        }
        add(rdx, 16);
        add(r8, 16);
        dec(r9);
        jnz(l_pair, T_NEAR);
        L(l_done);
        add(rsp, kScr);
        epilogue();
        emit_constants();
        setProtectModeRE();
    }
};

}  // namespace

std::unique_ptr<JitBase> make_gemv_q4k(int nb, const Options& o) { return std::make_unique<GemvQ4kJit>(nb, o); }
std::unique_ptr<JitBase> make_gemv_q6k(int nb, const Options& o) { return std::make_unique<GemvQ6kJit>(nb, o); }
std::unique_ptr<JitBase> make_gemm_q4k(int nb, bool gemm_order) { return std::make_unique<GemmQ4kJit>(nb, gemm_order); }
std::unique_ptr<JitBase> make_gemm_q6k(int nb, bool tiled) { return std::make_unique<GemmQ6kJit>(nb, tiled); }

}  // namespace tritfabric::xjit::trunk::detail
