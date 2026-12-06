// TritFabric — GGML tensor type IDs and packed block layouts.
//
// Enum values mirror E:\Projects\llama.cpp\ggml\include\ggml.h and block
// structs mirror ggml\src\ggml-common.h byte-for-byte (oracle pin 104431274);
// static_asserts lock sizes and field offsets so a drift cannot go unnoticed.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace tritfabric {

using ggml_half = uint16_t;  // IEEE fp16 bits
using ggml_bf16 = uint16_t;  // bfloat16 bits

enum class GgmlType : uint32_t {
    F32    = 0,
    F16    = 1,
    Q4_0   = 2,
    Q4_1   = 3,
    Q5_0   = 6,
    Q5_1   = 7,
    Q8_0   = 8,
    Q8_1   = 9,
    Q2_K   = 10,
    Q3_K   = 11,
    Q4_K   = 12,
    Q5_K   = 13,
    Q6_K   = 14,
    Q8_K   = 15,
    I8     = 24,
    I16    = 25,
    I32    = 26,
    I64    = 27,
    F64    = 28,
    BF16   = 30,
    TQ1_0  = 34,
    TQ2_0  = 35,
    PTQ1_0 = 143,  // Prism-private ternary, group 128
};

inline constexpr int QK_K      = 256;
inline constexpr int K_SCALE_SIZE = 12;
inline constexpr int QK5_0     = 32;
inline constexpr int QK8_0     = 32;
inline constexpr int QK_PTQ1_0 = 128;

// PTQ1_0: base-3 trit packing (5 trits/byte in qs, 4 trits/byte in qh), fp16 scale.
struct BlockPTQ1_0 {
    uint8_t   qs[(QK_PTQ1_0 - 4 * QK_PTQ1_0 / 64) / 5];  // 24 B -> 120 trits
    uint8_t   qh[QK_PTQ1_0 / 64];                        //  2 B ->   8 trits
    ggml_half d;
};
static_assert(sizeof(BlockPTQ1_0) == 28);
static_assert(offsetof(BlockPTQ1_0, qh) == 24 && offsetof(BlockPTQ1_0, d) == 26);

struct BlockQ4_K {
    ggml_half d;     // super-block scale for quantized scales
    ggml_half dmin;  // super-block scale for quantized mins
    uint8_t   scales[K_SCALE_SIZE];
    uint8_t   qs[QK_K / 2];
};
static_assert(sizeof(BlockQ4_K) == 144);
static_assert(offsetof(BlockQ4_K, scales) == 4 && offsetof(BlockQ4_K, qs) == 16);

struct BlockQ6_K {
    uint8_t   ql[QK_K / 2];
    uint8_t   qh[QK_K / 4];
    int8_t    scales[QK_K / 16];
    ggml_half d;
};
static_assert(sizeof(BlockQ6_K) == 210);
static_assert(offsetof(BlockQ6_K, qh) == 128 && offsetof(BlockQ6_K, scales) == 192 &&
              offsetof(BlockQ6_K, d) == 208);

struct BlockQ5_0 {
    ggml_half d;
    uint8_t   qh[4];
    uint8_t   qs[QK5_0 / 2];
};
static_assert(sizeof(BlockQ5_0) == 22);
static_assert(offsetof(BlockQ5_0, qh) == 2 && offsetof(BlockQ5_0, qs) == 6);

struct BlockQ8_0 {
    ggml_half d;
    int8_t    qs[QK8_0];
};
static_assert(sizeof(BlockQ8_0) == 34);
static_assert(offsetof(BlockQ8_0, qs) == 2);

// Elements per block; 0 for types this engine does not know.
constexpr int64_t ggml_type_block_size(GgmlType t) {
    switch (t) {
        case GgmlType::F32: case GgmlType::F16: case GgmlType::BF16:
        case GgmlType::I8: case GgmlType::I16: case GgmlType::I32:
        case GgmlType::I64: case GgmlType::F64:
            return 1;
        case GgmlType::Q4_0: case GgmlType::Q4_1: case GgmlType::Q5_0:
        case GgmlType::Q5_1: case GgmlType::Q8_0: case GgmlType::Q8_1:
            return 32;
        case GgmlType::Q2_K: case GgmlType::Q3_K: case GgmlType::Q4_K:
        case GgmlType::Q5_K: case GgmlType::Q6_K: case GgmlType::Q8_K:
        case GgmlType::TQ1_0: case GgmlType::TQ2_0:
            return QK_K;
        case GgmlType::PTQ1_0:
            return QK_PTQ1_0;
    }
    return 0;
}

// Bytes per block; 0 for unknown types.
constexpr int64_t ggml_type_byte_size(GgmlType t) {
    switch (t) {
        case GgmlType::F32:    return 4;
        case GgmlType::F16:    return 2;
        case GgmlType::BF16:   return 2;
        case GgmlType::I8:     return 1;
        case GgmlType::I16:    return 2;
        case GgmlType::I32:    return 4;
        case GgmlType::I64:    return 8;
        case GgmlType::F64:    return 8;
        case GgmlType::Q4_0:   return 18;
        case GgmlType::Q4_1:   return 20;
        case GgmlType::Q5_0:   return sizeof(BlockQ5_0);
        case GgmlType::Q5_1:   return 24;
        case GgmlType::Q8_0:   return sizeof(BlockQ8_0);
        case GgmlType::Q8_1:   return 36;
        case GgmlType::Q2_K:   return 84;
        case GgmlType::Q3_K:   return 110;
        case GgmlType::Q4_K:   return sizeof(BlockQ4_K);
        case GgmlType::Q5_K:   return 176;
        case GgmlType::Q6_K:   return sizeof(BlockQ6_K);
        case GgmlType::Q8_K:   return 292;
        case GgmlType::TQ1_0:  return 54;
        case GgmlType::TQ2_0:  return 66;
        case GgmlType::PTQ1_0: return sizeof(BlockPTQ1_0);
    }
    return 0;
}

constexpr const char* ggml_type_name(GgmlType t) {
    switch (t) {
        case GgmlType::F32: return "F32";     case GgmlType::F16: return "F16";
        case GgmlType::BF16: return "BF16";   case GgmlType::Q4_0: return "Q4_0";
        case GgmlType::Q4_1: return "Q4_1";   case GgmlType::Q5_0: return "Q5_0";
        case GgmlType::Q5_1: return "Q5_1";   case GgmlType::Q8_0: return "Q8_0";
        case GgmlType::Q8_1: return "Q8_1";   case GgmlType::Q2_K: return "Q2_K";
        case GgmlType::Q3_K: return "Q3_K";   case GgmlType::Q4_K: return "Q4_K";
        case GgmlType::Q5_K: return "Q5_K";   case GgmlType::Q6_K: return "Q6_K";
        case GgmlType::Q8_K: return "Q8_K";   case GgmlType::I8: return "I8";
        case GgmlType::I16: return "I16";     case GgmlType::I32: return "I32";
        case GgmlType::I64: return "I64";     case GgmlType::F64: return "F64";
        case GgmlType::TQ1_0: return "TQ1_0"; case GgmlType::TQ2_0: return "TQ2_0";
        case GgmlType::PTQ1_0: return "PTQ1_0";
    }
    return "?";
}

constexpr bool ggml_type_known(GgmlType t) { return ggml_type_block_size(t) != 0; }

// Bytes for a contiguous tensor; returns 0 if the type is unknown, any ne is
// negative, or ne[0] is not a whole number of blocks.
constexpr uint64_t tensor_nbytes(GgmlType t, const int64_t ne[4]) {
    const int64_t bs = ggml_type_block_size(t);
    if (bs == 0) return 0;
    for (int i = 0; i < 4; ++i)
        if (ne[i] < 0) return 0;
    if (ne[0] % bs != 0) return 0;
    uint64_t n = static_cast<uint64_t>(ne[0] / bs) * static_cast<uint64_t>(ggml_type_byte_size(t));
    for (int i = 1; i < 4; ++i) n *= static_cast<uint64_t>(ne[i]);
    return n;
}

inline float f16_to_f32(ggml_half h) { return _cvtsh_ss(h); }

constexpr float bf16_to_f32(ggml_bf16 b) {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

}  // namespace tritfabric
