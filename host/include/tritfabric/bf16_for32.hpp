// TritFabric — Host-side lossless FOR-32 BF16 Decode compression & AVX2+BMI2 GEMV kernels.
//
// Compresses BF16 weight rows 100% losslessly (every 16-bit BF16 bit pattern round-trips
// identically) at the exact FPGA FOR-32 density (~73.5% of raw BF16 on Qwen4 hc_* / indexer /
// beta_alpha; -26.5% DRAM traffic per decode token) in a byte-aligned SIMD layout:
//
//   Per 64-weight pair (2 consecutive 32-weight FOR-32 blocks, n_in % 64 == 0):
//     Header (3 bytes): [min_exp0:8, min_exp1:8, (width_k0 | (width_k1 << 4)):8]
//     Block 0: 32 bytes raw_rot (kPerm32 lane-paired order) + 4 * width_k0 bytes delta
//     Block 1: 32 bytes raw_rot (kPerm32 lane-paired order) + 4 * width_k1 bytes delta
//
//   Total bytes per 64 weights = 67 + 4 * (k0 + k1) == exact FPGA FOR-32 bit count.
//
// Numerical contract:
//   gemv() and gemv_multi() reproduce xjit::trunk::gemv(GgmlType::BF16, ...) (ggml_vec_dot_bf16
//   order on lane-paired activations) bit-for-bit (0 ULP, rel L2 == 0.0).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tritfabric::for32 {

struct Matrix {
    int64_t n_rows = 0;    // number of packed rows: [row_base, row_base + n_rows)
    int64_t row_base = 0;  // global row index of local row 0
    int64_t n_in = 0;      // columns per row (multiple of 64)
    std::vector<uint8_t> data;      // packed stream + 64-byte zero tail pad
    std::vector<uint64_t> row_off;  // [n_rows + 1] byte offsets into data

    uint64_t packed_bytes() const { return row_off.empty() ? 0 : row_off.back(); }

    uint64_t slice_bytes(int64_t r0, int64_t r1) const {
        if (r1 <= r0 || row_off.empty()) return 0;
        const size_t i0 = static_cast<size_t>(r0 - row_base);
        const size_t i1 = static_cast<size_t>(r1 - row_base);
        return row_off[i1] - row_off[i0];
    }

    const uint8_t* row_ptr(int64_t r) const {
        return data.data() + row_off[static_cast<size_t>(r - row_base)];
    }
};

inline constexpr bool supported(int64_t n_in) { return n_in > 0 && (n_in % 64 == 0); }

// Losslessly packs rows [row_begin, row_end) of a row-major BF16 matrix (row r at bf16 + r * n_in).
Matrix pack(const uint16_t* bf16, int64_t row_begin, int64_t row_end, int64_t n_in);

// Reconstructs the exact original BF16 rows [r0, r1) (global row indices) into dst
// (row (r - r0) at dst + (r - r0) * n_in). Used for round-trip verification.
void unpack_rows(const Matrix& m, int64_t r0, int64_t r1, uint16_t* dst);

// B = 1 decode GEMV: y[r - r0] = W[r, :] . act for global rows r in [r0, r1).
// `act` is in xjit::trunk::bf16_act(..., lane_paired = true) format.
// `pf_next`: optional next-chunk FOR-32 byte stream for claim-ahead software prefetch.
void gemv(const Matrix& m, int64_t r0, int64_t r1, const float* act, float* y, const uint8_t* pf_next = nullptr);

// WP-1.5 speculative verify (n_total == 1, n_tok >= 1): decode numerics per token while streaming
// each FOR-32 row once for all n_tok tokens. Writes y[t * ldy + (r - r0)].
void gemv_multi(const Matrix& m, int64_t r0, int64_t r1, const void* act, size_t act_ld, int n_tok, float* y,
                int64_t ldy, const uint8_t* pf_next = nullptr);

}  // namespace tritfabric::for32
