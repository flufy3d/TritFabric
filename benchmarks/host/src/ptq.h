// PTQ1_0 (ggml type 143) block layout and decode rules.
//
// COPIED FROM the maintained host engine fork, pinned at
//   flufy3d/llama.cpp  18e1fa823b8bd2ad9459ad382ae080566ff5c106
//     ggml/src/ggml-common.h               block_ptq1_0, QK_PTQ1_0
//     ggml/src/ggml-quants.c               quantize_row_ptq1_0_ref, dequantize_row_ptq1_0
//     ggml/src/ggml-cpu/arch/x86/quants.c  ggml_vec_dot_ptq1_0_q8_0 (AVX2 path)
//
// This is a standalone re-implementation: the benchmark must not include or link
// llama.cpp. Byte-for-byte agreement with the reference encoder is checked by
// --selftest.
//
// Format (128 weights per block, 28 bytes, 1.75 bpw):
//   qs[24] : base-3 packed, 5 trits per byte (240 codes in 8 bits, ceiling-
//            divided so the decoder recovers the trit exactly).
//            bytes [0,16)  -> 80 values, stage c = 16
//            bytes [16,24) -> 40 values, stage c =  8
//   qh[2]  : 4 trits per byte -> 8 values
//   d      : fp16 scale, one per 128 weights
//
// Element order inside a block (this is what the AVX2 decoder relies on):
//   stage c=16: byte m of qs[0..15], trit n  -> element 16*n + m       (0..79)
//   stage c= 8: byte m of qs[16..23], trit n -> element 80 + 8*n + m   (80..119)
//   qh[h],     trit n                        -> element 120 + 2*n + h (120..127)
// with trit value = ((uint8_t)(byte * 3^n) * 3) >> 8, in {0,1,2}, decoded
// weight = (trit - 1) * d.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "common.h"

namespace ptq {

constexpr int QK = 128;  // QK_PTQ1_0

struct block {
    uint8_t  qs[24];  // 5 trits per byte -> 120 values
    uint8_t  qh[2];   // 4 trits per byte ->   8 values
    uint16_t d;       // ggml_half scale
};
static_assert(sizeof(block) == 28, "block_ptq1_0 is 28 bytes");

// ptq1_0_stages in ggml-quants.c. With sizeof(qs) == 24 only 16 and 8 are
// reachable; 32 is kept so the traversal matches the reference verbatim.
constexpr int kStages[3] = {32, 16, 8};
constexpr int kPow3[6]   = {1, 3, 9, 27, 81, 243};

// ---------------------------------------------------------------- encoder ---
// Verbatim port of quantize_row_ptq1_0_ref(), including the ceiling division
// (243 == 3^5) that spreads the 243 codes over 0..255.
inline void quantize_row_ref(const float* x, block* y, int64_t k) {
    const int64_t nb = k / QK;
    for (int64_t i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (int j = 0; j < QK; ++j) amax = std::max(amax, std::fabs(x[j]));

        const float d  = amax;
        const float id = d ? 1.0f / d : 0.0f;

        y[i].d = tf::f32_to_f16(d);

        size_t j = 0;
        for (size_t s = 0; s < 3; ++s) {
            const size_t c = (size_t)kStages[s];
            for (; j + c <= sizeof(y->qs); j += c) {
                for (size_t m = 0; m < c; ++m) {
                    uint8_t q = 0;
                    for (size_t n = 0; n < 5; ++n) {
                        const int xi = (int)std::lroundf(x[m + n * c] * id) + 1;  // -1,0,1 -> 0,1,2
                        q = (uint8_t)(q * 3 + xi);
                    }
                    q = (uint8_t)(((uint16_t)q * 256 + (243 - 1)) / 243);
                    y[i].qs[j + m] = q;
                }
                x += 5 * c;
            }
        }
        for (size_t h = 0; h < sizeof(y->qh); ++h) {
            uint8_t q = 0;
            for (size_t m = 0; m < 4; ++m) {
                const int xi = (int)std::lroundf(x[h + m * sizeof(y->qh)] * id) + 1;
                q = (uint8_t)(q * 3 + xi);
            }
            q = (uint8_t)(q * 3);  // shift the first value to the most significant trit
            q = (uint8_t)(((uint16_t)q * 256 + (243 - 1)) / 243);
            y[i].qh[h] = q;
        }
        x += 4 * sizeof(y->qh);
    }
}

// ---------------------------------------------------------------- decoder ---
// Verbatim port of dequantize_row_ptq1_0().
inline void dequantize_row(const block* x, float* y, int64_t k) {
    const int64_t nb = k / QK;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = tf::f16_to_f32(x[i].d);
        size_t j = 0;
        for (size_t s = 0; s < 3; ++s) {
            const size_t c = (size_t)kStages[s];
            for (; j + c <= sizeof(x->qs); j += c) {
                for (size_t n = 0; n < 5; ++n) {
                    for (size_t m = 0; m < c; ++m) {
                        const uint8_t q  = (uint8_t)(x[i].qs[j + m] * kPow3[n]);
                        const int16_t xi = (int16_t)(((uint16_t)q * 3) >> 8);
                        *y++ = (float)(xi - 1) * d;
                    }
                }
            }
        }
        for (size_t n = 0; n < 4; ++n) {
            for (size_t h = 0; h < sizeof(x->qh); ++h) {
                const uint8_t q  = (uint8_t)(x[i].qh[h] * kPow3[n]);
                const int16_t xi = (int16_t)(((uint16_t)q * 3) >> 8);
                *y++ = (float)(xi - 1) * d;
            }
        }
    }
}

// Decode one block to trits in {-1,0,1} in the element order above.
inline void block_trits(const block& b, int8_t out[QK]) {
    int o = 0;
    size_t j = 0;
    for (size_t s = 0; s < 3; ++s) {
        const size_t c = (size_t)kStages[s];
        for (; j + c <= sizeof(b.qs); j += c) {
            for (size_t n = 0; n < 5; ++n) {
                for (size_t m = 0; m < c; ++m) {
                    const uint8_t q  = (uint8_t)(b.qs[j + m] * kPow3[n]);
                    const int16_t xi = (int16_t)(((uint16_t)q * 3) >> 8);
                    out[o++] = (int8_t)(xi - 1);
                }
            }
        }
    }
    for (size_t n = 0; n < 4; ++n) {
        for (size_t h = 0; h < sizeof(b.qh); ++h) {
            const uint8_t q  = (uint8_t)(b.qh[h] * kPow3[n]);
            const int16_t xi = (int16_t)(((uint16_t)q * 3) >> 8);
            out[o++] = (int8_t)(xi - 1);
        }
    }
}

// Fast packer used to synthesise a large matrix. It must produce exactly the
// bytes quantize_row_ref() would produce for the same ternary weights; that is
// asserted by --selftest.
inline void pack_from_trits(const int8_t t[QK], uint16_t d, block& b) {
    b.d = d;
    const uint8_t zero = 1;  // code of trit 0
    for (int m = 0; m < 16; ++m) {
        uint8_t q = 0;
        for (int n = 0; n < 5; ++n) q = (uint8_t)(q * 3 + (uint8_t)(t[m + 16 * n] + zero));
        b.qs[m] = (uint8_t)(((uint16_t)q * 256 + (243 - 1)) / 243);
    }
    for (int m = 0; m < 8; ++m) {
        uint8_t q = 0;
        for (int n = 0; n < 5; ++n) q = (uint8_t)(q * 3 + (uint8_t)(t[80 + 8 * n + m] + zero));
        b.qs[16 + m] = (uint8_t)(((uint16_t)q * 256 + (243 - 1)) / 243);
    }
    for (int h = 0; h < 2; ++h) {
        uint8_t q = 0;
        for (int n = 0; n < 4; ++n) q = (uint8_t)(q * 3 + (uint8_t)(t[120 + 2 * n + h] + zero));
        q = (uint8_t)(q * 3);
        b.qh[h] = (uint8_t)(((uint16_t)q * 256 + (243 - 1)) / 243);
    }
}

}  // namespace ptq
