// TritFabric — WP-2.1 72-byte DDR4 packers / unpackers and the frozen FPGA 1768 DDR4 map.
// See fpga_packer.hpp and fpga/spec/ddr4_map_and_abi.md.
#include "tritfabric/fpga_packer.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

#include "tritfabric/json_lite.hpp"
#include "tritfabric/kernels.hpp"
#include "tritfabric/moe_ptq1.hpp"
#include "tritfabric/thread_pool.hpp"

namespace tritfabric::fpga {

namespace {

constexpr uint64_t ceil_div(uint64_t a, uint64_t b) { return (a + b - 1) / b; }
constexpr uint32_t align_up(uint32_t a, uint32_t b) { return (a + b - 1) / b * b; }

[[noreturn]] void fail(const std::string& s) { throw std::runtime_error("fpga_packer: " + s); }

// LSB-first bit writer / reader over a byte buffer (bit p = byte p / 8, bit p % 8).
struct BitWriter {
    uint8_t* buf;
    uint64_t pos = 0;
    void put(uint32_t v, uint32_t n) {
        while (n) {
            const uint32_t off = static_cast<uint32_t>(pos & 7);
            const uint32_t take = std::min(8u - off, n);
            buf[pos >> 3] = static_cast<uint8_t>(buf[pos >> 3] | ((v & ((1u << take) - 1u)) << off));
            v >>= take;
            n -= take;
            pos += take;
        }
    }
};
struct BitReader {
    const uint8_t* buf;
    uint64_t pos = 0;
    uint32_t get(uint32_t n) {
        uint32_t v = 0, got = 0;
        while (got < n) {
            const uint32_t off = static_cast<uint32_t>(pos & 7);
            const uint32_t take = std::min(8u - off, n - got);
            v |= ((static_cast<uint32_t>(buf[pos >> 3]) >> off) & ((1u << take) - 1u)) << got;
            got += take;
            pos += take;
        }
        return v;
    }
};

uint32_t for32_width(const uint16_t* v, uint32_t* min_exp_out) {
    uint32_t lo = 255, hi = 0;
    for (uint32_t i = 0; i < kFor32Block; ++i) {
        const uint32_t e = (v[i] >> 7) & 0xFFu;
        lo = std::min(lo, e);
        hi = std::max(hi, e);
    }
    *min_exp_out = lo;
    return static_cast<uint32_t>(std::bit_width(hi - lo));
}

uint64_t for32_row_bits(const uint16_t* row, int64_t K, For32Stats* st) {
    uint64_t bits = 0;
    for (int64_t j = 0; j < K; j += kFor32Block) {
        uint32_t mn = 0;
        const uint32_t k = for32_width(row + j, &mn);
        bits += for32_block_bits(k);
        if (st) {
            st->blocks++;
            st->width_hist[k]++;
        }
    }
    if (st) st->stream_bits += bits;
    return bits;
}

// PTQ1_0 bundle: 64 blocks, block-major / row-minor, rows [row0, row0 + rpb) (missing rows zero).
void put_ptq1_bundle(const uint8_t* src, size_t row_bytes, int64_t nb, int64_t row0, int64_t rows, uint8_t* dst) {
    const int64_t rpb = kPtq1BundleBlocks / nb;
    std::memset(dst, 0, size_t{kPtq1BundleWords} * kDdrWordBytes);
    for (int64_t j = 0; j < nb; ++j)
        for (int64_t i = 0; i < rpb; ++i) {
            const int64_t r = row0 + i;
            if (r >= rows) continue;
            std::memcpy(dst + static_cast<size_t>(j * rpb + i) * kPtq1BlockBytes,
                        src + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(j) * kPtq1BlockBytes,
                        kPtq1BlockBytes);
        }
}
void get_ptq1_bundle(const uint8_t* w, int64_t nb, int64_t row0, int64_t rows, uint8_t* dst, size_t row_bytes) {
    const int64_t rpb = kPtq1BundleBlocks / nb;
    for (int64_t j = 0; j < nb; ++j)
        for (int64_t i = 0; i < rpb; ++i) {
            const int64_t r = row0 + i;
            const uint8_t* s = w + static_cast<size_t>(j * rpb + i) * kPtq1BlockBytes;
            if (r >= rows) {
                for (uint32_t b = 0; b < kPtq1BlockBytes; ++b)
                    if (s[b]) fail("PTQ1_0 bundle: non-zero filler of a missing row");
                continue;
            }
            std::memcpy(dst + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(j) * kPtq1BlockBytes, s,
                        kPtq1BlockBytes);
        }
    for (size_t b = size_t{kPtq1BundleBlocks} * kPtq1BlockBytes; b < size_t{kPtq1BundleWords} * kDdrWordBytes; ++b)
        if (w[b]) fail("PTQ1_0 bundle: non-zero pad");
}

void check_zero(const uint8_t* p, size_t n, const char* what) {
    for (size_t i = 0; i < n; ++i)
        if (p[i]) fail(std::string(what) + ": non-zero pad byte");
}

}  // namespace

const char* pack_fmt_name(PackFmt f) {
    switch (f) {
        case PackFmt::PTQ1_0: return "PTQ1_0";
        case PackFmt::Q4_K: return "Q4_K";
        case PackFmt::Q6_K: return "Q6_K";
        case PackFmt::BF16_FOR32: return "BF16_FOR32";
        case PackFmt::BF16_RAW: return "BF16_RAW";
        case PackFmt::F32: return "F32";
    }
    return "?";
}

GgmlType pack_fmt_ggml_type(PackFmt f) {
    switch (f) {
        case PackFmt::PTQ1_0: return GgmlType::PTQ1_0;
        case PackFmt::Q4_K: return GgmlType::Q4_K;
        case PackFmt::Q6_K: return GgmlType::Q6_K;
        case PackFmt::BF16_FOR32:
        case PackFmt::BF16_RAW: return GgmlType::BF16;
        case PackFmt::F32: return GgmlType::F32;
    }
    return GgmlType::F32;
}

Op pack_fmt_op(PackFmt f) {
    switch (f) {
        case PackFmt::PTQ1_0: return kOpGemmPtq1;
        case PackFmt::Q4_K: return kOpGemmQ4k;
        case PackFmt::Q6_K: return kOpGemmQ6k;
        case PackFmt::BF16_FOR32: return kOpGemmBf16For32;
        case PackFmt::BF16_RAW: return kOpGemmBf16Raw;
        case PackFmt::F32: return kOpGemmF32;
    }
    return kOpNop;
}

ActFmt pack_fmt_act(PackFmt f) {
    switch (f) {
        case PackFmt::PTQ1_0: return kActQ8_0;
        case PackFmt::Q4_K:
        case PackFmt::Q6_K: return kActQ8_K;
        case PackFmt::BF16_FOR32:
        case PackFmt::BF16_RAW: return kActBf16;
        case PackFmt::F32: return kActF32;
    }
    return kActF32;
}

size_t ggml_row_bytes(GgmlType type, int64_t K) {
    const int64_t bs = ggml_type_block_size(type);
    if (bs <= 0 || K % bs) fail("ggml_row_bytes: bad K for " + std::string(ggml_type_name(type)));
    return static_cast<size_t>(K / bs * ggml_type_byte_size(type));
}

size_t act_row_bytes(ActFmt a, int64_t K) {
    switch (a) {
        case kActF32: return static_cast<size_t>(K) * 4;
        case kActQ8_0: return static_cast<size_t>(K / QK8_0) * sizeof(BlockQ8_0);
        case kActQ8_K: return static_cast<size_t>(K / QK_K) * 292;
        case kActBf16: return static_cast<size_t>(K) * 2;
    }
    return 0;
}

void check_geometry(PackFmt f, int64_t K) {
    const auto bad = [&](const char* why) {
        throw std::invalid_argument(std::string("fpga_packer: ") + pack_fmt_name(f) + " K=" + std::to_string(K) + ": " + why);
    };
    if (K <= 0) bad("K <= 0");
    switch (f) {
        case PackFmt::PTQ1_0:
            if (K % QK_PTQ1_0 || kPtq1BundleBlocks % (K / QK_PTQ1_0)) bad("K / 128 must divide 64");
            break;
        case PackFmt::Q4_K:
        case PackFmt::Q6_K:
            if (K % QK_K) bad("K must be a multiple of 256");
            break;
        case PackFmt::BF16_FOR32:
            if (K % kFor32Block) bad("K must be a multiple of 32");
            break;
        case PackFmt::BF16_RAW:
        case PackFmt::F32: break;
    }
}

int64_t bundle_rows(PackFmt f, int64_t K) {
    check_geometry(f, K);
    if (f == PackFmt::PTQ1_0) return kPtq1BundleBlocks / (K / QK_PTQ1_0);
    if (f == PackFmt::Q6_K) return kQ6kBundleRows;
    return 1;
}

uint64_t packed_words(PackFmt f, int64_t K, int64_t rows) {
    check_geometry(f, K);
    const uint64_t R = static_cast<uint64_t>(rows);
    switch (f) {
        case PackFmt::PTQ1_0: return ceil_div(R, static_cast<uint64_t>(bundle_rows(f, K))) * kPtq1BundleWords;
        case PackFmt::Q4_K: return R * static_cast<uint64_t>(K / QK_K) * 2;
        case PackFmt::Q6_K:
            return ceil_div(R, kQ6kBundleRows) * ceil_div(uint64_t{kQ6kBundleRows} * kQ6kBlockBytes * static_cast<uint64_t>(K / QK_K), kDdrWordBytes);
        case PackFmt::BF16_RAW: return R * ceil_div(static_cast<uint64_t>(K), kBf16PerWord);
        case PackFmt::F32: return R * ceil_div(static_cast<uint64_t>(K), kF32PerWord);
        case PackFmt::BF16_FOR32: break;
    }
    throw std::invalid_argument("fpga_packer: packed_words: BF16_FOR32 is data dependent (use for32_words)");
}

uint64_t for32_words(const uint16_t* bf16, size_t row_elems_stride, int64_t K, int64_t rows, For32Stats* st) {
    check_geometry(PackFmt::BF16_FOR32, K);
    uint64_t bits = 0;
    for (int64_t r = 0; r < rows; ++r) bits += for32_row_bits(bf16 + static_cast<size_t>(r) * row_elems_stride, K, st);
    return for32_dir_words(rows) + ceil_div(bits, kDdrWordBits);
}

void pack_rows(PackFmt f, const uint8_t* src, size_t row_bytes, int64_t K, int64_t rows, std::vector<uint8_t>& out) {
    check_geometry(f, K);
    const size_t base = out.size();
    switch (f) {
        case PackFmt::PTQ1_0: {
            const int64_t nb = K / QK_PTQ1_0, rpb = kPtq1BundleBlocks / nb;
            const int64_t nbund = static_cast<int64_t>(ceil_div(static_cast<uint64_t>(rows), static_cast<uint64_t>(rpb)));
            out.resize(base + static_cast<size_t>(nbund) * kPtq1BundleWords * kDdrWordBytes);
            for (int64_t b = 0; b < nbund; ++b)
                put_ptq1_bundle(src, row_bytes, nb, b * rpb, rows,
                                out.data() + base + static_cast<size_t>(b) * kPtq1BundleWords * kDdrWordBytes);
            return;
        }
        case PackFmt::Q4_K: {
            const size_t rb = static_cast<size_t>(K / QK_K) * kQ4kBlockBytes;  // == 2 words per block
            out.resize(base + rb * static_cast<size_t>(rows));
            for (int64_t r = 0; r < rows; ++r) std::memcpy(out.data() + base + rb * static_cast<size_t>(r), src + row_bytes * static_cast<size_t>(r), rb);
            return;
        }
        case PackFmt::Q6_K: {
            const int64_t nb = K / QK_K;
            const size_t col = size_t{kQ6kBundleRows} * kQ6kBlockBytes;
            const size_t bw = static_cast<size_t>(ceil_div(col * static_cast<size_t>(nb), kDdrWordBytes)) * kDdrWordBytes;
            const int64_t nbund = static_cast<int64_t>(ceil_div(static_cast<uint64_t>(rows), kQ6kBundleRows));
            out.resize(base + bw * static_cast<size_t>(nbund), 0);
            for (int64_t b = 0; b < nbund; ++b) {
                uint8_t* d = out.data() + base + bw * static_cast<size_t>(b);
                for (int64_t j = 0; j < nb; ++j)
                    for (int64_t i = 0; i < kQ6kBundleRows; ++i) {
                        const int64_t r = b * kQ6kBundleRows + i;
                        if (r >= rows) continue;
                        std::memcpy(d + static_cast<size_t>(j) * col + static_cast<size_t>(i) * kQ6kBlockBytes,
                                    src + row_bytes * static_cast<size_t>(r) + static_cast<size_t>(j) * kQ6kBlockBytes, kQ6kBlockBytes);
                    }
            }
            return;
        }
        case PackFmt::BF16_RAW:
        case PackFmt::F32: {
            const size_t eb = f == PackFmt::F32 ? 4 : 2;
            const size_t per = f == PackFmt::F32 ? kF32PerWord : kBf16PerWord;
            const size_t rw = static_cast<size_t>(ceil_div(static_cast<uint64_t>(K), per)) * kDdrWordBytes;
            out.resize(base + rw * static_cast<size_t>(rows), 0);
            for (int64_t r = 0; r < rows; ++r)
                std::memcpy(out.data() + base + rw * static_cast<size_t>(r), src + row_bytes * static_cast<size_t>(r), static_cast<size_t>(K) * eb);
            return;
        }
        case PackFmt::BF16_FOR32: {
            const size_t stride = row_bytes / 2;
            const uint16_t* v = reinterpret_cast<const uint16_t*>(src);
            std::vector<uint64_t> start(static_cast<size_t>(rows) + 1, 0);
            for (int64_t r = 0; r < rows; ++r)
                start[static_cast<size_t>(r) + 1] = start[static_cast<size_t>(r)] + for32_row_bits(v + static_cast<size_t>(r) * stride, K, nullptr);
            const uint64_t total = start.back();
            if (total > std::numeric_limits<uint32_t>::max()) fail("FOR-32 slice exceeds 2^32 bits");
            const uint64_t dirw = for32_dir_words(rows);
            const uint64_t dataw = ceil_div(total, kDdrWordBits);
            out.resize(base + static_cast<size_t>((dirw + dataw) * kDdrWordBytes), 0);
            uint8_t* dir = out.data() + base;
            for (size_t i = 0; i < start.size(); ++i) {
                const uint32_t e = static_cast<uint32_t>(start[i]);
                std::memcpy(dir + (i / kFor32DirPerWord) * kDdrWordBytes + (i % kFor32DirPerWord) * 4, &e, 4);
            }
            BitWriter bw{out.data() + base + static_cast<size_t>(dirw) * kDdrWordBytes};
            for (int64_t r = 0; r < rows; ++r) {
                const uint16_t* row = v + static_cast<size_t>(r) * stride;
                for (int64_t j = 0; j < K; j += kFor32Block) {
                    uint32_t mn = 0;
                    const uint32_t k = for32_width(row + j, &mn);
                    bw.put(mn, 8);
                    bw.put(k, 4);
                    for (uint32_t i = 0; i < kFor32Block; ++i) {
                        const uint16_t x = row[j + i];
                        bw.put(static_cast<uint32_t>(((x >> 8) & 0x80u) | (x & 0x7Fu)), 8);
                    }
                    for (uint32_t i = 0; i < kFor32Block; ++i) bw.put(((row[j + i] >> 7) & 0xFFu) - mn, k);
                }
            }
            if (bw.pos != total) fail("FOR-32 encoder bit count mismatch");
            return;
        }
    }
}

void unpack_rows(PackFmt f, const uint8_t* w, uint64_t n_words, int64_t K, int64_t rows, uint8_t* dst, size_t row_bytes) {
    check_geometry(f, K);
    if (f != PackFmt::BF16_FOR32 && n_words != packed_words(f, K, rows))
        fail(std::string(pack_fmt_name(f)) + ": word count " + std::to_string(n_words) + " != " +
             std::to_string(packed_words(f, K, rows)));
    switch (f) {
        case PackFmt::PTQ1_0: {
            const int64_t nb = K / QK_PTQ1_0, rpb = kPtq1BundleBlocks / nb;
            const int64_t nbund = static_cast<int64_t>(n_words / kPtq1BundleWords);
            for (int64_t b = 0; b < nbund; ++b)
                get_ptq1_bundle(w + static_cast<size_t>(b) * kPtq1BundleWords * kDdrWordBytes, nb, b * rpb, rows, dst, row_bytes);
            return;
        }
        case PackFmt::Q4_K: {
            const size_t rb = static_cast<size_t>(K / QK_K) * kQ4kBlockBytes;
            for (int64_t r = 0; r < rows; ++r) std::memcpy(dst + row_bytes * static_cast<size_t>(r), w + rb * static_cast<size_t>(r), rb);
            return;
        }
        case PackFmt::Q6_K: {
            const int64_t nb = K / QK_K;
            const size_t col = size_t{kQ6kBundleRows} * kQ6kBlockBytes;
            const size_t bw = static_cast<size_t>(ceil_div(col * static_cast<size_t>(nb), kDdrWordBytes)) * kDdrWordBytes;
            const int64_t nbund = static_cast<int64_t>(ceil_div(static_cast<uint64_t>(rows), kQ6kBundleRows));
            for (int64_t b = 0; b < nbund; ++b) {
                const uint8_t* s = w + bw * static_cast<size_t>(b);
                for (int64_t j = 0; j < nb; ++j)
                    for (int64_t i = 0; i < kQ6kBundleRows; ++i) {
                        const int64_t r = b * kQ6kBundleRows + i;
                        const uint8_t* blk = s + static_cast<size_t>(j) * col + static_cast<size_t>(i) * kQ6kBlockBytes;
                        if (r >= rows) {
                            check_zero(blk, kQ6kBlockBytes, "Q6_K tail bundle");
                            continue;
                        }
                        std::memcpy(dst + row_bytes * static_cast<size_t>(r) + static_cast<size_t>(j) * kQ6kBlockBytes, blk, kQ6kBlockBytes);
                    }
                check_zero(s + col * static_cast<size_t>(nb), bw - col * static_cast<size_t>(nb), "Q6_K bundle");
            }
            return;
        }
        case PackFmt::BF16_RAW:
        case PackFmt::F32: {
            const size_t eb = f == PackFmt::F32 ? 4 : 2;
            const size_t per = f == PackFmt::F32 ? kF32PerWord : kBf16PerWord;
            const size_t rw = static_cast<size_t>(ceil_div(static_cast<uint64_t>(K), per)) * kDdrWordBytes;
            for (int64_t r = 0; r < rows; ++r) {
                const uint8_t* s = w + rw * static_cast<size_t>(r);
                std::memcpy(dst + row_bytes * static_cast<size_t>(r), s, static_cast<size_t>(K) * eb);
                check_zero(s + static_cast<size_t>(K) * eb, rw - static_cast<size_t>(K) * eb, pack_fmt_name(f));
            }
            return;
        }
        case PackFmt::BF16_FOR32: {
            const uint64_t dirw = for32_dir_words(rows);
            if (n_words < dirw) fail("FOR-32: shorter than its directory");
            const auto dir = [&](size_t i) {
                uint32_t e;
                std::memcpy(&e, w + (i / kFor32DirPerWord) * kDdrWordBytes + (i % kFor32DirPerWord) * 4, 4);
                return e;
            };
            const uint64_t total = dir(static_cast<size_t>(rows));
            if (n_words != dirw + ceil_div(total, kDdrWordBits)) fail("FOR-32: word count does not match the directory sentinel");
            for (size_t i = static_cast<size_t>(rows) + 1; i < dirw * kFor32DirPerWord; ++i)
                if (dir(i)) fail("FOR-32: non-zero unused directory entry");
            const uint8_t* data = w + static_cast<size_t>(dirw) * kDdrWordBytes;
            BitReader br{data};
            for (int64_t r = 0; r < rows; ++r) {
                if (br.pos != dir(static_cast<size_t>(r))) fail("FOR-32: row " + std::to_string(r) + " start != directory");
                uint16_t* row = reinterpret_cast<uint16_t*>(dst + row_bytes * static_cast<size_t>(r));
                for (int64_t j = 0; j < K; j += kFor32Block) {
                    const uint32_t mn = br.get(8);
                    const uint32_t k = br.get(4);
                    if (k > kFor32MaxWidth) fail("FOR-32: width_k > 8");
                    uint8_t raw[kFor32Block];
                    for (uint32_t i = 0; i < kFor32Block; ++i) raw[i] = static_cast<uint8_t>(br.get(8));
                    for (uint32_t i = 0; i < kFor32Block; ++i) {
                        const uint32_t e = (mn + br.get(k)) & 0xFFu;
                        row[j + i] = static_cast<uint16_t>((static_cast<uint32_t>(raw[i] & 0x80u) << 8) | (e << 7) | (raw[i] & 0x7Fu));
                    }
                }
            }
            if (br.pos != total) fail("FOR-32: stream length != directory sentinel");
            while (br.pos < (n_words - dirw) * kDdrWordBits) {
                const uint32_t take = static_cast<uint32_t>(std::min<uint64_t>(32, (n_words - dirw) * kDdrWordBits - br.pos));
                if (br.get(take)) fail("FOR-32: non-zero tail pad");
            }
            return;
        }
    }
}

ChannelSplit device_split(int64_t M) {
    ChannelSplit s;
    s.M = M;
    s.host_begin = 0;
    s.host_end = M / 2;
    s.dev_begin = s.host_end;
    s.dev_end = M;
    const int64_t D = s.dev_end - s.dev_begin;
    s.ch_rows[0] = (D + 1) / 2;
    s.ch_rows[1] = D - s.ch_rows[0];
    s.ch_begin[0] = s.dev_begin;
    s.ch_begin[1] = s.dev_begin + s.ch_rows[0];
    return s;
}

ChannelSplit device_split_rows(int64_t M, int64_t D) {
    if (M < 0 || D < 0 || D > M || D % 2 != 0)
        throw std::invalid_argument("fpga_packer: device_split_rows: D = " + std::to_string(D) + " of M = " + std::to_string(M) +
                                    " (need an even D in [0, M])");
    ChannelSplit s;
    s.M = M;
    s.host_begin = 0;
    s.host_end = M - D;
    s.dev_begin = s.host_end;
    s.dev_end = M;
    s.ch_rows[0] = s.ch_rows[1] = D / 2;
    s.ch_begin[0] = s.dev_begin;
    s.ch_begin[1] = s.dev_begin + D / 2;
    return s;
}

const char* split_class_name(SplitClass c) {
    switch (c) {
        case SplitClass::Hc: return "hc";
        case SplitClass::Q4K: return "q4k";
        case SplitClass::Q6K: return "q6k";
        case SplitClass::LmHead: return "lm_head";
        case SplitClass::Bf16: return "bf16";
        case SplitClass::F32: return "f32";
        case SplitClass::HcUp: return "hc_up";
    }
    return "?";
}

SplitClass split_class_of(const std::string& n, GgmlType t, bool lm_head) {
    if (lm_head) return SplitClass::LmHead;
    if (t == GgmlType::BF16) {
        if (n.find("hc_") == std::string::npos) return SplitClass::Bf16;
        return n.find("_up.weight") != std::string::npos ? SplitClass::HcUp : SplitClass::Hc;
    }
    if (t == GgmlType::Q4_K) return SplitClass::Q4K;
    if (t == GgmlType::Q6_K) return SplitClass::Q6K;
    return SplitClass::F32;
}

bool SplitConfig::is_default() const {
    for (double f : frac)
        if (f != 0.5) return false;
    return out_frac < 0.0;
}

std::string SplitConfig::describe() const {
    std::string s;
    char b[48];
    for (int i = 0; i < kNumSplitClasses; ++i) {
        std::snprintf(b, sizeof(b), "%s%s=%.3f", i ? " " : "", split_class_name(static_cast<SplitClass>(i)), frac[i]);
        s += b;
    }
    if (out_frac >= 0.0) {
        std::snprintf(b, sizeof(b), " out=%.3f", out_frac);
        s += b;
    }
    return s;
}

int64_t device_rows(int64_t M, double f, PackFmt fmt) {
    if (!(f >= 0.0 && f <= 1.0)) throw std::invalid_argument("fpga_packer: device row fraction outside [0, 1]");
    if (f == 0.5) return M - M / 2;  // the frozen split (device_split)
    const int64_t g = fmt == PackFmt::Q6_K ? 2 * int64_t{kQ6kBundleRows} : 2;
    const int64_t D = static_cast<int64_t>(std::llround(static_cast<double>(M) * f / static_cast<double>(g))) * g;
    return std::clamp<int64_t>(D, 0, M - M % g);
}

void pack_expert(const uint8_t* gate, const uint8_t* up, const uint8_t* down, int ch, std::vector<uint8_t>& out) {
    constexpr int64_t kGuNb = cfg::N_EMBD / QK_PTQ1_0, kDnNb = cfg::FFN_EXP / QK_PTQ1_0;
    constexpr size_t gurb = kGuNb * kPtq1BlockBytes, dnrb = kDnNb * kPtq1BlockBytes;
    constexpr size_t BW = size_t{kPtq1BundleWords} * kDdrWordBytes;
    const size_t base = out.size();
    out.resize(base + size_t{kExpSlotWordsPerCh} * kDdrWordBytes);
    uint8_t* d = out.data() + base;
    const int64_t gu_rows = cfg::FFN_EXP / 2, dn_rows = cfg::N_EMBD / 2;
    const uint8_t* g = gate + static_cast<size_t>(ch * gu_rows) * gurb;
    const uint8_t* u = up + static_cast<size_t>(ch * gu_rows) * gurb;
    const uint8_t* dn = down + static_cast<size_t>(ch * dn_rows) * dnrb;
    const int64_t rpb_gu = kPtq1BundleBlocks / kGuNb, rpb_dn = kPtq1BundleBlocks / kDnNb;
    for (uint32_t b = 0; b < kExpGuBundlesPerCh; ++b) {
        put_ptq1_bundle(g, gurb, kGuNb, b * rpb_gu, gu_rows, d + (2 * b) * BW);
        put_ptq1_bundle(u, gurb, kGuNb, b * rpb_gu, gu_rows, d + (2 * b + 1) * BW);
    }
    for (uint32_t b = 0; b < kExpDnBundlesPerCh; ++b)
        put_ptq1_bundle(dn, dnrb, kDnNb, b * rpb_dn, dn_rows, d + size_t{kExpGuWordsPerCh} * kDdrWordBytes + b * BW);
}

void unpack_expert(const uint8_t* w, int ch, uint8_t* gate, uint8_t* up, uint8_t* down) {
    constexpr int64_t kGuNb = cfg::N_EMBD / QK_PTQ1_0, kDnNb = cfg::FFN_EXP / QK_PTQ1_0;
    constexpr size_t gurb = kGuNb * kPtq1BlockBytes, dnrb = kDnNb * kPtq1BlockBytes;
    constexpr size_t BW = size_t{kPtq1BundleWords} * kDdrWordBytes;
    const int64_t gu_rows = cfg::FFN_EXP / 2, dn_rows = cfg::N_EMBD / 2;
    uint8_t* g = gate + static_cast<size_t>(ch * gu_rows) * gurb;
    uint8_t* u = up + static_cast<size_t>(ch * gu_rows) * gurb;
    uint8_t* dn = down + static_cast<size_t>(ch * dn_rows) * dnrb;
    const int64_t rpb_gu = kPtq1BundleBlocks / kGuNb, rpb_dn = kPtq1BundleBlocks / kDnNb;
    for (uint32_t b = 0; b < kExpGuBundlesPerCh; ++b) {
        get_ptq1_bundle(w + (2 * b) * BW, kGuNb, b * rpb_gu, gu_rows, g, gurb);
        get_ptq1_bundle(w + (2 * b + 1) * BW, kGuNb, b * rpb_gu, gu_rows, u, gurb);
    }
    for (uint32_t b = 0; b < kExpDnBundlesPerCh; ++b)
        get_ptq1_bundle(w + size_t{kExpGuWordsPerCh} * kDdrWordBytes + b * BW, kDnNb, b * rpb_dn, dn_rows, dn, dnrb);
}

// ---- hotness ----------------------------------------------------------------------------------

namespace {
LayerCounts read_counts(const json::Value* v, const char* what) {
    if (!v || !v->is_arr() || v->arr().size() != static_cast<size_t>(cfg::N_LAYERS))
        fail(std::string("hotness: ") + what + " is not a [40][256] array");
    LayerCounts c(cfg::N_LAYERS);
    for (int l = 0; l < cfg::N_LAYERS; ++l) {
        const json::Value& row = v->arr()[static_cast<size_t>(l)];
        if (!row.is_arr() || row.arr().size() != static_cast<size_t>(cfg::N_EXPERTS))
            fail(std::string("hotness: ") + what + " row is not 256 wide");
        for (int e = 0; e < cfg::N_EXPERTS; ++e) c[static_cast<size_t>(l)][static_cast<size_t>(e)] = static_cast<uint64_t>(row.arr()[static_cast<size_t>(e)].num());
    }
    return c;
}
}  // namespace

HotnessData load_hotness(const std::filesystem::path& p) {
    const json::Value j = json::parse_file(p);
    HotnessData h;
    const json::Value* c = j.get("counts");
    if (!c) fail("hotness: missing counts");
    h.prefill = read_counts(c->get("prefill"), "counts.prefill");
    h.decode = read_counts(c->get("decode"), "counts.decode");
    h.total = read_counts(c->get("total"), "counts.total");
    if (const json::Value* t = j.get("totals")) {
        if (const json::Value* x = t->get("prefill_tokens")) h.prefill_tokens = static_cast<uint64_t>(x->num());
        if (const json::Value* x = t->get("decode_tokens")) h.decode_tokens = static_cast<uint64_t>(x->num());
    }
    if (const json::Value* ps = j.get("prompts"); ps && ps->is_arr()) {
        for (const json::Value& pv : ps->arr()) {
            HotnessData::Prompt pr;
            if (const json::Value* f = pv.get("file"); f && f->is_str()) pr.file = f->str();
            pr.prefill = read_counts(pv.get("counts_prefill"), "prompts[].counts_prefill");
            pr.decode = read_counts(pv.get("counts_decode"), "prompts[].counts_decode");
            h.prompts.push_back(std::move(pr));
        }
    }
    if (const json::Value* b = j.get("budget_55"))
        if (const json::Value* g = b->get("global_nonuniform")) {
            if (const json::Value* x = g->get("coverage_total")) h.ref_global55_coverage_total = x->num();
            if (const json::Value* x = g->get("total_experts")) h.ref_global55_experts = static_cast<uint64_t>(x->num());
        }
    for (int l = 0; l < cfg::N_LAYERS; ++l)
        for (int e = 0; e < cfg::N_EXPERTS; ++e)
            if (h.total[static_cast<size_t>(l)][static_cast<size_t>(e)] != h.prefill[static_cast<size_t>(l)][static_cast<size_t>(e)] + h.decode[static_cast<size_t>(l)][static_cast<size_t>(e)])
                fail("hotness: total != prefill + decode");
    return h;
}

std::vector<LE> rank_experts(const LayerCounts& score, const LayerCounts* tie) {
    std::vector<LE> v;
    v.reserve(static_cast<size_t>(cfg::N_LAYERS) * cfg::N_EXPERTS);
    for (int l = 0; l < cfg::N_LAYERS; ++l)
        for (int e = 0; e < cfg::N_EXPERTS; ++e) v.push_back({l, e});
    std::stable_sort(v.begin(), v.end(), [&](const LE& a, const LE& b) {
        const uint64_t sa = score[static_cast<size_t>(a.layer)][static_cast<size_t>(a.expert)];
        const uint64_t sb = score[static_cast<size_t>(b.layer)][static_cast<size_t>(b.expert)];
        if (sa != sb) return sa > sb;
        if (tie) {
            const uint64_t ta = (*tie)[static_cast<size_t>(a.layer)][static_cast<size_t>(a.expert)];
            const uint64_t tb = (*tie)[static_cast<size_t>(b.layer)][static_cast<size_t>(b.expert)];
            if (ta != tb) return ta > tb;
        }
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });
    return v;
}

double hit_rate(const std::vector<std::array<int32_t, cfg::N_EXPERTS>>& resident, const LayerCounts& counts) {
    uint64_t hit = 0, all = 0;
    for (size_t l = 0; l < counts.size(); ++l)
        for (size_t e = 0; e < static_cast<size_t>(cfg::N_EXPERTS); ++e) {
            all += counts[l][e];
            if (resident[l][e] >= 0) hit += counts[l][e];
        }
    return all ? static_cast<double>(hit) / static_cast<double>(all) : 0.0;
}

// ---- DDR4 map ---------------------------------------------------------------------------------

const char* region_kind_name(RegionKind k) {
    switch (k) {
        case RegionKind::Header: return "header";
        case RegionKind::Trunk: return "trunk";
        case RegionKind::LmHead: return "lm_head";
        case RegionKind::Experts: return "experts";
        case RegionKind::Scratch: return "scratch";
    }
    return "?";
}

uint64_t fnv1a64(const void* data, size_t n, uint64_t h) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

namespace {

PackFmt fmt_of(GgmlType t, PackFmt bf16_fmt, const std::string& name) {
    switch (t) {
        case GgmlType::Q4_K: return PackFmt::Q4_K;
        case GgmlType::Q6_K: return PackFmt::Q6_K;
        case GgmlType::BF16: return bf16_fmt;
        case GgmlType::F32: return PackFmt::F32;
        default: fail("no FPGA format for " + name + " (" + ggml_type_name(t) + ")");
    }
}

Region make_region(RegionKind kind, const TensorView& t, int layer, PackFmt bf16_fmt, For32Stats* st, const ChannelSplit& split) {
    Region r;
    r.kind = kind;
    r.name = std::string(t.name);
    r.layer = layer;
    r.type = t.type;
    r.fmt = fmt_of(t.type, bf16_fmt, r.name);
    r.op = kind == RegionKind::LmHead ? kOpLmHeadQ6k : pack_fmt_op(r.fmt);
    r.K = t.ne[0];
    r.M = t.n_dims >= 2 ? t.ne[1] : 1;
    r.tensor = &t;
    r.split = split;
    const size_t rb = ggml_row_bytes(t.type, r.K);
    for (int ch = 0; ch < 2; ++ch) {
        const int64_t rows = r.split.ch_rows[ch];
        r.src_bytes[ch] = rb * static_cast<uint64_t>(rows);
        uint64_t w;
        if (r.fmt == PackFmt::BF16_FOR32)
            w = for32_words(t.as<uint16_t>() + static_cast<size_t>(r.split.ch_begin[ch]) * static_cast<size_t>(r.K), static_cast<size_t>(r.K), r.K, rows, st);
        else
            w = packed_words(r.fmt, r.K, rows);
        if (w > kDdrWordsPerCh) fail("region too large: " + r.name);
        r.words[ch] = static_cast<uint32_t>(w);
    }
    r.reserved = align_up(std::max(r.words[0], r.words[1]), kDdrBurstWords);
    return r;
}

// FPGA-resident trunk matrices of one layer in map order (shared expert stays on the host).
std::vector<const TensorView*> fpga_trunk(const LayerWeights& lw) {
    return {lw.hc_attn_down_inject, lw.hc_attn_up, lw.attn_qkv_gate, lw.ssm_beta_alpha, lw.ssm_out,
            lw.attn_q, lw.attn_k, lw.attn_v, lw.idx_q_proj, lw.idx_k_proj, lw.attn_output,
            lw.ple_key, lw.ple_value, lw.hc_ffn_down_inject, lw.hc_ffn_up, lw.ffn_gate_inp};
}
std::vector<const TensorView*> host_trunk(const LayerWeights& lw) {
    return {lw.ffn_gate_inp_shexp, lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp};
}

void place_experts(DdrMap& m, const HotnessData& hot, uint32_t expert_base, uint32_t scratch_words);

}  // namespace

DdrMap plan_ddr_map(const Qwen4Weights& w, const HotnessData& hot, const PlanOptions& opt) {
    DdrMap m;
    uint32_t cur = 0;
    Region hdr;
    hdr.kind = RegionKind::Header;
    hdr.name = "header";
    hdr.words[0] = hdr.words[1] = opt.header_words;
    hdr.reserved = align_up(opt.header_words, kDdrBurstWords);
    hdr.word_addr = cur;
    cur += hdr.reserved;
    m.regions.push_back(hdr);

    m.split = opt.split;
    m.bf16_fmt = opt.bf16_fmt;
    const auto host_region = [](const TensorView* t, int layer) {
        Region h;
        h.kind = RegionKind::Trunk;
        h.name = std::string(t->name);
        h.layer = layer;
        h.type = t->type;
        h.K = t->ne[0];
        h.M = t->n_dims >= 2 ? t->ne[1] : 1;
        h.split = ChannelSplit{h.M, 0, h.M, h.M, h.M, {h.M, h.M}, {0, 0}};
        h.tensor = t;
        return h;
    };
    // entries in map order; host_only entries keep their position (shared expert after its layer)
    struct Entry {
        RegionKind kind;
        const TensorView* t;
        int layer;
        bool host_only;
        ChannelSplit split;
        Region r;
        For32Stats st;
    };
    std::vector<Entry> ents;
    const auto add = [&](RegionKind kind, const TensorView* t, int layer) {
        if (!t) return;
        const std::string nm(t->name);
        const int64_t M = t->n_dims >= 2 ? t->ne[1] : 1;
        const PackFmt f = fmt_of(t->type, opt.bf16_fmt, nm);
        double frac = opt.split[split_class_of(nm, t->type, kind == RegionKind::LmHead)];
        if (opt.split.out_frac >= 0.0 && (t->type == GgmlType::Q4_K || t->type == GgmlType::Q6_K) &&
            (nm.find("ssm_out.weight") != std::string::npos || nm.find("attn_output.weight") != std::string::npos))
            frac = opt.split.out_frac;  // WP-3.3 per-role prefill share
        Entry e{kind, t, layer, false, {}, {}, {}};
        if (frac == 0.5) {
            e.split = device_split(M);  // frozen WP-2.1 split
        } else {
            const int64_t D = device_rows(M, frac, f);
            e.host_only = D == 0;
            if (D > 0) e.split = device_split_rows(M, D);
        }
        ents.push_back(std::move(e));
    };
    for (int il = 0; il < cfg::N_LAYERS; ++il) {
        const LayerWeights& lw = w.layers[static_cast<size_t>(il)];
        for (const TensorView* t : fpga_trunk(lw)) add(RegionKind::Trunk, t, il);
        for (const TensorView* t : host_trunk(lw))
            if (t) ents.push_back(Entry{RegionKind::Trunk, t, il, true, {}, {}, {}});
    }
    add(RegionKind::Trunk, w.output_hc_down, cfg::N_LAYERS);
    add(RegionKind::Trunk, w.output_hc_up, cfg::N_LAYERS);
    add(RegionKind::LmHead, w.output, cfg::N_LAYERS);
    // size every device region (FOR-32 word counts scan the device rows; independent -> parallel)
    const auto size_one = [&](int64_t i) {
        Entry& e = ents[static_cast<size_t>(i)];
        if (!e.host_only) e.r = make_region(e.kind, *e.t, e.layer, opt.bf16_fmt, &e.st, e.split);
    };
    if (opt.pool)
        opt.pool->parallel_for(static_cast<int64_t>(ents.size()), [&](int64_t b, int64_t e, int) {
            for (int64_t i = b; i < e; ++i) size_one(i);
        });
    else
        for (int64_t i = 0; i < static_cast<int64_t>(ents.size()); ++i) size_one(i);
    for (Entry& e : ents) {
        if (e.host_only) {
            m.host_only.push_back(host_region(e.t, e.layer));
            continue;
        }
        Region& r = e.r;
        r.word_addr = cur;
        cur += r.reserved;
        const uint64_t src = r.src_bytes[0] + r.src_bytes[1];
        const uint64_t pk = (uint64_t{r.words[0]} + r.words[1]) * kDdrWordBytes;
        if (r.kind == RegionKind::LmHead) {
            m.lm_src_bytes += src;
            m.lm_packed_bytes += pk;
        } else {
            m.trunk_src_bytes += src;
            m.trunk_packed_bytes += pk;
        }
        if (r.type == GgmlType::BF16) {
            m.bf16_src_bytes += src;
            m.bf16_packed_bytes += pk;
        }
        m.for32.blocks += e.st.blocks;
        m.for32.stream_bits += e.st.stream_bits;
        for (uint32_t k = 0; k <= kFor32MaxWidth; ++k) m.for32.width_hist[k] += e.st.width_hist[k];
        m.regions.push_back(std::move(r));
    }
    m.bf16_stream_bits = m.for32.stream_bits;
    m.trunk_end = cur;
    place_experts(m, hot, std::max(align_up(cur, kDdrBurstWords), align_up(opt.min_expert_base, kDdrBurstWords)), opt.scratch_words);
    return m;
}

namespace {

// Experts + scratch + statistics + hash of a map whose header / trunk / lm_head regions are final
// (m.regions may already hold an expert / scratch region from an earlier placement: replaced).
void place_experts(DdrMap& m, const HotnessData& hot, uint32_t expert_base, uint32_t scratch_words) {
    while (!m.regions.empty() && (m.regions.back().kind == RegionKind::Experts || m.regions.back().kind == RegionKind::Scratch))
        m.regions.pop_back();
    // experts: hottest (layer, expert) pairs by total invocations fill everything below scratch
    m.expert_base = expert_base;
    m.scratch_base = kDdrWordsPerCh - align_up(scratch_words, kDdrBurstWords);
    if (m.expert_base > m.scratch_base) fail("trunk + lm_head do not fit in DDR4");
    m.n_slots = std::min<uint32_t>((m.scratch_base - m.expert_base) / kExpSlotWordsPerCh,
                                   static_cast<uint32_t>(cfg::N_LAYERS * cfg::N_EXPERTS));
    std::vector<LE> rank = rank_experts(hot.total, &hot.decode);
    rank.resize(m.n_slots);
    std::sort(rank.begin(), rank.end(), [](const LE& a, const LE& b) { return a.layer != b.layer ? a.layer < b.layer : a.expert < b.expert; });
    m.slots = rank;
    m.resident.assign(cfg::N_LAYERS, {});
    for (auto& row : m.resident) row.fill(-1);
    for (uint32_t s = 0; s < m.n_slots; ++s) m.resident[static_cast<size_t>(m.slots[s].layer)][static_cast<size_t>(m.slots[s].expert)] = static_cast<int32_t>(s);

    Region ex;
    ex.kind = RegionKind::Experts;
    ex.name = "experts";
    ex.fmt = PackFmt::PTQ1_0;
    ex.op = kOpGemmPtq1;
    ex.type = GgmlType::PTQ1_0;
    ex.word_addr = m.expert_base;
    ex.words[0] = ex.words[1] = m.n_slots * kExpSlotWordsPerCh;
    ex.reserved = ex.words[0];
    ex.src_bytes[0] = ex.src_bytes[1] = uint64_t{m.n_slots} * moe::kExpertBytes / 2;
    m.regions.push_back(ex);
    m.expert_src_bytes = uint64_t{m.n_slots} * moe::kExpertBytes;
    m.expert_packed_bytes = uint64_t{m.n_slots} * kExpSlotWordsPerCh * 2 * kDdrWordBytes;

    Region sc;
    sc.kind = RegionKind::Scratch;
    sc.name = "scratch";
    sc.word_addr = m.scratch_base;
    sc.reserved = kDdrWordsPerCh - m.scratch_base;
    m.regions.push_back(sc);

    for (int ch = 0; ch < 2; ++ch) {
        m.used_words[ch] = m.expert_base + m.n_slots * kExpSlotWordsPerCh;
        uint64_t p = 0;
        for (const Region& r : m.regions)
            if (r.kind != RegionKind::Scratch) p += r.words[ch];
        m.payload_words[ch] = p;
    }

    uint64_t h = fnv1a64("TFDDR4MAP/1", 11);
    for (const Region& r : m.regions) {
        h = fnv1a64(r.name.data(), r.name.size(), h);
        const uint32_t rec[6] = {r.word_addr, r.words[0], r.words[1], r.reserved, static_cast<uint32_t>(r.fmt), static_cast<uint32_t>(r.op)};
        h = fnv1a64(rec, sizeof(rec), h);
    }
    for (const LE& s : m.slots) {
        const int32_t rec[2] = {s.layer, s.expert};
        h = fnv1a64(rec, sizeof(rec), h);
    }
    if (!m.split.is_default()) {  // WP-3.1b: the row split itself (the frozen 50/50 hash is unchanged)
        h = fnv1a64("SPLIT/1", 7, h);
        for (const Region& r : m.regions)
            if (r.kind == RegionKind::Trunk || r.kind == RegionKind::LmHead) {
                const int64_t he = r.split.host_end;
                h = fnv1a64(&he, sizeof(he), h);
            }
        for (const Region& r : m.host_only) h = fnv1a64(r.name.data(), r.name.size(), h);
    }
    m.hash = h;
}

}  // namespace

SplitConfig prefill_split(double q4k, double q6k, double out) {
    SplitConfig s;
    for (double& f : s.frac) f = 0.0;
    s[SplitClass::Q4K] = q4k;
    s[SplitClass::Q6K] = q6k;
    s.out_frac = out >= 0.0 ? out : -1.0;
    return s;
}

PhaseMaps plan_phase_maps(const Qwen4Weights& w, const HotnessData& hot, const PlanOptions& dec, const SplitConfig& prefill) {
    PhaseMaps pm;
    PlanOptions pd = dec;
    pd.min_expert_base = 0;
    pm.decode = plan_ddr_map(w, hot, pd);
    PlanOptions pp = pd;
    pp.split = prefill;
    pm.prefill = plan_ddr_map(w, hot, pp);
    pm.expert_base = std::max({pm.decode.expert_base, pm.prefill.expert_base, align_up(dec.min_expert_base, kDdrBurstWords)});
    if (pm.decode.expert_base != pm.expert_base) place_experts(pm.decode, hot, pm.expert_base, pd.scratch_words);
    if (pm.prefill.expert_base != pm.expert_base) place_experts(pm.prefill, hot, pm.expert_base, pp.scratch_words);
    if (!same_expert_region(pm.decode, pm.prefill)) fail("plan_phase_maps: the decode and prefill expert regions differ");
    if (pm.decode.hash == pm.prefill.hash) fail("plan_phase_maps: the prefill split equals the decode split");
    return pm;
}

bool same_expert_region(const DdrMap& a, const DdrMap& b) {
    if (a.expert_base != b.expert_base || a.n_slots != b.n_slots || a.slots.size() != b.slots.size() || a.scratch_base != b.scratch_base)
        return false;
    for (size_t s = 0; s < a.slots.size(); ++s)
        if (a.slots[s].layer != b.slots[s].layer || a.slots[s].expert != b.slots[s].expert) return false;
    return true;
}

std::string verify_ddr_map(const DdrMap& m) {
    uint64_t prev_end = 0;
    for (size_t i = 0; i < m.regions.size(); ++i) {
        const Region& r = m.regions[i];
        const std::string id = "region " + std::to_string(i) + " (" + r.name + ")";
        if (r.word_addr < prev_end) return id + " overlaps its predecessor";
        if (r.word_addr % kDdrBurstWords) return id + " is not burst aligned";
        if (uint64_t{r.word_addr} + r.reserved > kDdrWordsPerCh) return id + " exceeds the channel";
        if (r.words[0] > r.reserved || r.words[1] > r.reserved) return id + " packed words exceed reservation";
        if (r.kind == RegionKind::Trunk || r.kind == RegionKind::LmHead) {
            if (r.split.ch_rows[0] + r.split.ch_rows[1] != r.split.dev_end - r.split.dev_begin) return id + " channel rows do not tile the device rows";
            if (r.split.host_end != r.split.dev_begin || r.split.dev_end != r.M) return id + " host/device split does not tile [0, M)";
        }
        prev_end = uint64_t{r.word_addr} + r.reserved;
    }
    if (m.used_words[0] > kDdrWordsPerCh || m.used_words[1] > kDdrWordsPerCh) return "used words exceed the channel";
    if (uint64_t{m.expert_base} + uint64_t{m.n_slots} * kExpSlotWordsPerCh > m.scratch_base) return "expert slots overlap scratch";
    uint32_t n = 0;
    for (const auto& row : m.resident)
        for (int32_t s : row)
            if (s >= 0) {
                if (static_cast<uint32_t>(s) >= m.n_slots) return "resident slot out of range";
                ++n;
            }
    if (n != m.n_slots || m.slots.size() != m.n_slots) return "resident table does not match the slot count";
    for (uint32_t s = 0; s < m.n_slots; ++s)
        if (m.resident[static_cast<size_t>(m.slots[s].layer)][static_cast<size_t>(m.slots[s].expert)] != static_cast<int32_t>(s))
            return "slot table and resident table disagree";
    return "";
}

void pack_region(const Region& r, int ch, std::vector<uint8_t>& out) {
    if (r.kind == RegionKind::Header) {
        const size_t base = out.size();
        out.resize(base + size_t{r.words[ch]} * kDdrWordBytes, 0);
        std::memcpy(out.data() + base, "TFDDR4MP", 8);
        const uint32_t v[2] = {kAbiVersion, static_cast<uint32_t>(ch)};
        std::memcpy(out.data() + base + 8, v, sizeof(v));
        return;
    }
    if (!r.tensor) fail("pack_region: region " + r.name + " has no tensor");
    const size_t rb = ggml_row_bytes(r.type, r.K);
    pack_rows(r.fmt, static_cast<const uint8_t*>(r.tensor->data) + rb * static_cast<size_t>(r.split.ch_begin[ch]), rb, r.K,
              r.split.ch_rows[ch], out);
}

void pack_slot(const Qwen4Weights& w, const DdrMap& m, uint32_t slot, int ch, std::vector<uint8_t>& out) {
    const LE le = m.slots.at(slot);
    const LayerWeights& lw = w.layers[static_cast<size_t>(le.layer)];
    const size_t e = static_cast<size_t>(le.expert);
    pack_expert(lw.ffn_gate_exps->as<uint8_t>() + e * kExpGuBytes, lw.ffn_up_exps->as<uint8_t>() + e * kExpGuBytes,
                lw.ffn_down_exps->as<uint8_t>() + e * kExpDnBytes, ch, out);
}

// ---- JSON -------------------------------------------------------------------------------------

namespace {
std::string jstr(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        o += c;
    }
    return o + "\"";
}
double pct(double a, double b) { return b > 0 ? 100.0 * a / b : 0.0; }
}  // namespace

void write_ddr_map_json(const DdrMap& m, const HotnessData& hot, const std::filesystem::path& out,
                        const std::string& model_path, const std::string& hot_path) {
    std::filesystem::create_directories(out.parent_path());
    FILE* f = std::fopen(out.string().c_str(), "wb");
    if (!f) fail("cannot write " + out.string());
    const double total_words = static_cast<double>(kDdrWordsPerCh);
    std::fprintf(f, "{\n\"tool\":\"fpga_pack_weights\",\"abi_version\":\"0x%08X\",\"map_hash\":\"0x%016llX\",\n", kAbiVersion,
                 static_cast<unsigned long long>(m.hash));
    std::fprintf(f, "\"model\":%s,\n\"hotness\":%s,\n", jstr(model_path).c_str(), jstr(hot_path).c_str());
    std::fprintf(f, "\"split\":{\"default_50_50\":%s", m.split.is_default() ? "true" : "false");
    for (int i = 0; i < kNumSplitClasses; ++i)
        std::fprintf(f, ",\"%s\":%.6f", split_class_name(static_cast<SplitClass>(i)), m.split.frac[i]);
    if (m.split.out_frac >= 0.0) std::fprintf(f, ",\"out\":%.6f", m.split.out_frac);
    std::fprintf(f, "},\"bf16_fmt\":\"%s\",\n", pack_fmt_name(m.bf16_fmt));
    std::fprintf(f,
                 "\"geometry\":{\"channels\":2,\"word_bytes\":%u,\"words_per_ch\":%u,\"bytes_per_ch\":%llu,\"bytes_total\":%llu,"
                 "\"burst_align_words\":%u,\"expert_slot_words_per_ch\":%u},\n",
                 kDdrWordBytes, kDdrWordsPerCh, static_cast<unsigned long long>(kDdrBytesPerCh),
                 static_cast<unsigned long long>(kDdrBytesTotal), kDdrBurstWords, kExpSlotWordsPerCh);
    std::fprintf(f, "\"channels\":[");
    for (int ch = 0; ch < 2; ++ch)
        std::fprintf(f,
                     "%s{\"ch\":%d,\"used_words\":%u,\"payload_words\":%llu,\"free_words_below_scratch\":%u,\"scratch_words\":%u,"
                     "\"utilization_used_pct\":%.6f,\"utilization_payload_pct\":%.6f}",
                     ch ? "," : "", ch, m.used_words[ch], static_cast<unsigned long long>(m.payload_words[ch]),
                     m.scratch_base - m.used_words[ch], kDdrWordsPerCh - m.scratch_base, pct(m.used_words[ch], total_words),
                     pct(static_cast<double>(m.payload_words[ch]), total_words));
    std::fprintf(f, "],\n");
    // hit rates
    std::fprintf(f,
                 "\"experts\":{\"base_word\":%u,\"n_slots\":%u,\"slot_words_per_ch\":%u,\"pct_of_all\":%.6f,"
                 "\"src_bytes\":%llu,\"packed_bytes\":%llu,\"pad_pct\":%.6f,\n",
                 m.expert_base, m.n_slots, kExpSlotWordsPerCh, pct(m.n_slots, cfg::N_LAYERS * cfg::N_EXPERTS),
                 static_cast<unsigned long long>(m.expert_src_bytes), static_cast<unsigned long long>(m.expert_packed_bytes),
                 pct(static_cast<double>(m.expert_packed_bytes - m.expert_src_bytes), static_cast<double>(m.expert_packed_bytes)));
    std::fprintf(f, "  \"ranking\":\"global by counts.total desc, tie counts.decode desc, then layer, expert\",\n");
    std::fprintf(f, "  \"hit_rate\":{\"prefill\":%.9f,\"decode\":%.9f,\"total\":%.9f},\n", hit_rate(m.resident, hot.prefill),
                 hit_rate(m.resident, hot.decode), hit_rate(m.resident, hot.total));
    // leave-one-out: hot set ranked from the other prompts, same slot count
    std::fprintf(f, "  \"leave_one_out\":[");
    for (size_t i = 0; i < hot.prompts.size(); ++i) {
        LayerCounts sc(cfg::N_LAYERS), dc(cfg::N_LAYERS);
        for (size_t j = 0; j < hot.prompts.size(); ++j) {
            if (j == i) continue;
            for (size_t l = 0; l < sc.size(); ++l)
                for (size_t e = 0; e < static_cast<size_t>(cfg::N_EXPERTS); ++e) {
                    sc[l][e] += hot.prompts[j].prefill[l][e] + hot.prompts[j].decode[l][e];
                    dc[l][e] += hot.prompts[j].decode[l][e];
                }
        }
        std::vector<LE> r = rank_experts(sc, &dc);
        r.resize(m.n_slots);
        std::vector<std::array<int32_t, cfg::N_EXPERTS>> res(cfg::N_LAYERS);
        for (auto& row : res) row.fill(-1);
        for (const LE& x : r) res[static_cast<size_t>(x.layer)][static_cast<size_t>(x.expert)] = 0;
        LayerCounts tot(cfg::N_LAYERS);
        for (size_t l = 0; l < tot.size(); ++l)
            for (size_t e = 0; e < static_cast<size_t>(cfg::N_EXPERTS); ++e)
                tot[l][e] = hot.prompts[i].prefill[l][e] + hot.prompts[i].decode[l][e];
        std::fprintf(f, "%s{\"held_out\":%s,\"prefill\":%.9f,\"decode\":%.9f,\"total\":%.9f}", i ? "," : "",
                     jstr(std::filesystem::path(hot.prompts[i].file).filename().string()).c_str(), hit_rate(res, hot.prompts[i].prefill),
                     hit_rate(res, hot.prompts[i].decode), hit_rate(res, tot));
    }
    std::fprintf(f, "],\n");
    if (hot.ref_global55_experts) {
        std::vector<LE> r = rank_experts(hot.total, &hot.decode);
        r.resize(hot.ref_global55_experts);
        std::vector<std::array<int32_t, cfg::N_EXPERTS>> res(cfg::N_LAYERS);
        for (auto& row : res) row.fill(-1);
        for (const LE& x : r) res[static_cast<size_t>(x.layer)][static_cast<size_t>(x.expert)] = 0;
        std::fprintf(f, "  \"crosscheck_budget55_global\":{\"experts\":%llu,\"coverage_total\":%.9f,\"reference\":%.9f},\n",
                     static_cast<unsigned long long>(hot.ref_global55_experts), hit_rate(res, hot.total), hot.ref_global55_coverage_total);
    }
    std::fprintf(f, "  \"per_layer_resident\":[");
    for (int l = 0; l < cfg::N_LAYERS; ++l) {
        int n = 0;
        for (int32_t s : m.resident[static_cast<size_t>(l)]) n += s >= 0;
        std::fprintf(f, "%s%d", l ? "," : "", n);
    }
    std::fprintf(f, "],\n  \"resident\":[\n");
    for (int l = 0; l < cfg::N_LAYERS; ++l) {
        std::fprintf(f, "   [");
        for (int e = 0; e < cfg::N_EXPERTS; ++e) std::fprintf(f, "%s%d", e ? "," : "", m.resident[static_cast<size_t>(l)][static_cast<size_t>(e)]);
        std::fprintf(f, "]%s\n", l + 1 < cfg::N_LAYERS ? "," : "");
    }
    std::fprintf(f, "  ]},\n");
    // FOR-32
    std::fprintf(f,
                 "\"for32\":{\"bf16_src_bytes\":%llu,\"packed_bytes\":%llu,\"ratio_packed\":%.6f,\"saving_packed_pct\":%.4f,"
                 "\"stream_bits\":%llu,\"ratio_stream\":%.6f,\"exp_bits_per_elem\":%.6f,\"blocks\":%llu,\"width_hist\":[",
                 static_cast<unsigned long long>(m.bf16_src_bytes), static_cast<unsigned long long>(m.bf16_packed_bytes),
                 m.bf16_src_bytes ? static_cast<double>(m.bf16_packed_bytes) / static_cast<double>(m.bf16_src_bytes) : 0.0,
                 m.bf16_src_bytes ? 100.0 * (1.0 - static_cast<double>(m.bf16_packed_bytes) / static_cast<double>(m.bf16_src_bytes)) : 0.0,
                 static_cast<unsigned long long>(m.for32.stream_bits),
                 m.bf16_src_bytes ? static_cast<double>(m.for32.stream_bits) / (8.0 * static_cast<double>(m.bf16_src_bytes)) : 0.0,
                 m.for32.blocks ? static_cast<double>(m.for32.stream_bits) / (32.0 * static_cast<double>(m.for32.blocks)) - 8.0 : 0.0,
                 static_cast<unsigned long long>(m.for32.blocks));
    for (uint32_t k = 0; k <= kFor32MaxWidth; ++k) std::fprintf(f, "%s%llu", k ? "," : "", static_cast<unsigned long long>(m.for32.width_hist[k]));
    std::fprintf(f, "]},\n");
    std::fprintf(f,
                 "\"totals\":{\"trunk_src_bytes\":%llu,\"trunk_packed_bytes\":%llu,\"lm_head_src_bytes\":%llu,\"lm_head_packed_bytes\":%llu,"
                 "\"expert_src_bytes\":%llu,\"expert_packed_bytes\":%llu},\n",
                 static_cast<unsigned long long>(m.trunk_src_bytes), static_cast<unsigned long long>(m.trunk_packed_bytes),
                 static_cast<unsigned long long>(m.lm_src_bytes), static_cast<unsigned long long>(m.lm_packed_bytes),
                 static_cast<unsigned long long>(m.expert_src_bytes), static_cast<unsigned long long>(m.expert_packed_bytes));
    std::fprintf(f, "\"regions\":[\n");
    for (size_t i = 0; i < m.regions.size(); ++i) {
        const Region& r = m.regions[i];
        std::fprintf(f, " {\"name\":%s,\"kind\":\"%s\",\"layer\":%d,\"word_addr\":%u,\"reserved_words\":%u", jstr(r.name).c_str(),
                     region_kind_name(r.kind), r.layer, r.word_addr, r.reserved);
        if (r.kind == RegionKind::Trunk || r.kind == RegionKind::LmHead) {
            std::fprintf(f,
                         ",\"fmt\":\"%s\",\"op\":\"0x%02X\",\"ggml_type\":\"%s\",\"K\":%lld,\"M\":%lld,\"host_rows\":[%lld,%lld],"
                         "\"fpga_rows\":[%lld,%lld]",
                         pack_fmt_name(r.fmt), static_cast<unsigned>(r.op), ggml_type_name(r.type), static_cast<long long>(r.K),
                         static_cast<long long>(r.M), static_cast<long long>(r.split.host_begin), static_cast<long long>(r.split.host_end),
                         static_cast<long long>(r.split.dev_begin), static_cast<long long>(r.split.dev_end));
            for (int ch = 0; ch < 2; ++ch) {
                const double pb = static_cast<double>(r.words[ch]) * kDdrWordBytes;
                std::fprintf(f, ",\"ch%d\":{\"row_begin\":%lld,\"rows\":%lld,\"words\":%u,\"src_bytes\":%llu,\"packed_bytes\":%.0f,\"pad_or_gain_pct\":%.4f}",
                             ch, static_cast<long long>(r.split.ch_begin[ch]), static_cast<long long>(r.split.ch_rows[ch]), r.words[ch],
                             static_cast<unsigned long long>(r.src_bytes[ch]), pb, pct(pb - static_cast<double>(r.src_bytes[ch]), pb));
            }
        } else {
            std::fprintf(f, ",\"ch0\":{\"words\":%u},\"ch1\":{\"words\":%u}", r.words[0], r.words[1]);
        }
        std::fprintf(f, "}%s\n", i + 1 < m.regions.size() ? "," : "");
    }
    std::fprintf(f, "],\n\"host_only\":[\n");
    for (size_t i = 0; i < m.host_only.size(); ++i) {
        const Region& r = m.host_only[i];
        std::fprintf(f, " {\"name\":%s,\"layer\":%d,\"ggml_type\":\"%s\",\"K\":%lld,\"M\":%lld,\"bytes\":%llu}%s\n", jstr(r.name).c_str(),
                     r.layer, ggml_type_name(r.type), static_cast<long long>(r.K), static_cast<long long>(r.M),
                     static_cast<unsigned long long>(r.tensor ? r.tensor->nbytes : 0), i + 1 < m.host_only.size() ? "," : "");
    }
    std::fprintf(f, "],\n\"slots\":[");
    for (uint32_t s = 0; s < m.n_slots; ++s) std::fprintf(f, "%s[%d,%d]", s ? "," : "", m.slots[s].layer, m.slots[s].expert);
    std::fprintf(f, "]\n}\n");
    std::fclose(f);
}

// ---- reference compute ------------------------------------------------------------------------

void ref_matmul(GgmlType type, const uint8_t* w, size_t row_bytes, int64_t K, int64_t rows, int64_t n_out_full,
                const uint8_t* act, int B, int n_total, int t_off, float* out) {
    kern::WeightRef wr;
    wr.type = type;
    wr.data = w;
    wr.n_in = K;
    wr.n_out = n_out_full;
    wr.row_bytes = row_bytes;
    kern::matmul_rows(wr, act, B, 0, rows, out, rows, n_total, t_off);
}

std::vector<uint8_t> quantize_act_wire(GgmlType type, const float* x, int64_t K, int B) {
    const size_t rb = kern::act_row_bytes(type, K);
    std::vector<uint8_t> buf(rb * static_cast<size_t>(B) + 64, 0);
    kern::quantize_acts(type, x, K, K, B, buf.data(), nullptr);
    buf.resize(rb * static_cast<size_t>(B));
    return buf;
}

namespace {

void ptq1_trits(const BlockPTQ1_0& b, int8_t* t) {  // element order of kern::dequant_row_ptq1_0
    static constexpr size_t stages[3] = {32, 16, 8};
    static constexpr uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    size_t j = 0, o = 0;
    for (size_t s = 0; s < 3; ++s) {
        const size_t c = stages[s];
        for (; j + c <= sizeof(b.qs); j += c)
            for (size_t n = 0; n < 5; ++n)
                for (size_t m = 0; m < c; ++m) {
                    const uint8_t q = static_cast<uint8_t>(b.qs[j + m] * pow3[n]);
                    t[o++] = static_cast<int8_t>(((static_cast<uint16_t>(q) * 3) >> 8) - 1);
                }
    }
    for (size_t n = 0; n < 4; ++n)
        for (size_t h = 0; h < sizeof(b.qh); ++h) {
            const uint8_t q = static_cast<uint8_t>(b.qh[h] * pow3[n]);
            t[o++] = static_cast<int8_t>(((static_cast<uint16_t>(q) * 3) >> 8) - 1);
        }
}

void scale_min_k4(int j, const uint8_t* q, int* d, int* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

double exact_dot(GgmlType type, const uint8_t* wrow, const uint8_t* act, int64_t K) {
    double s = 0.0;
    switch (type) {
        case GgmlType::F32: {
            const float* a = reinterpret_cast<const float*>(wrow);
            const float* b = reinterpret_cast<const float*>(act);
            for (int64_t i = 0; i < K; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            return s;
        }
        case GgmlType::BF16: {
            const uint16_t* a = reinterpret_cast<const uint16_t*>(wrow);
            const uint16_t* b = reinterpret_cast<const uint16_t*>(act);
            for (int64_t i = 0; i < K; ++i) s += static_cast<double>(bf16_to_f32(a[i])) * static_cast<double>(bf16_to_f32(b[i]));
            return s;
        }
        case GgmlType::Q4_K: {
            const BlockQ4_K* x = reinterpret_cast<const BlockQ4_K*>(wrow);
            const kern::BlockQ8_K* y = reinterpret_cast<const kern::BlockQ8_K*>(act);
            for (int64_t i = 0; i < K / QK_K; ++i) {
                const double d = f16_to_f32(x[i].d), dm = f16_to_f32(x[i].dmin), yd = y[i].d;
                const uint8_t* q = x[i].qs;
                for (int c = 0; c < 4; ++c) {  // 64-element chunk: low nibbles then high nibbles
                    for (int hlf = 0; hlf < 2; ++hlf) {
                        int sc, mn;
                        scale_min_k4(2 * c + hlf, x[i].scales, &sc, &mn);
                        int64_t isum = 0, ysum = 0;
                        for (int l = 0; l < 32; ++l) {
                            const int qq = hlf ? (q[l] >> 4) : (q[l] & 0xF);
                            const int yy = y[i].qs[64 * c + 32 * hlf + l];
                            isum += qq * yy;
                            ysum += yy;
                        }
                        s += (d * sc * static_cast<double>(isum) - dm * mn * static_cast<double>(ysum)) * yd;
                    }
                    q += 32;
                }
            }
            return s;
        }
        case GgmlType::Q6_K: {
            const BlockQ6_K* x = reinterpret_cast<const BlockQ6_K*>(wrow);
            const kern::BlockQ8_K* y = reinterpret_cast<const kern::BlockQ8_K*>(act);
            for (int64_t i = 0; i < K / QK_K; ++i) {
                const double d = f16_to_f32(x[i].d), yd = y[i].d;
                int q6[QK_K];
                const uint8_t* ql = x[i].ql;
                const uint8_t* qh = x[i].qh;
                for (int n = 0; n < QK_K; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        q6[n + l + 0] = ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        q6[n + l + 32] = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        q6[n + l + 64] = ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        q6[n + l + 96] = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    }
                    ql += 64;
                    qh += 32;
                }
                for (int sb = 0; sb < QK_K / 16; ++sb) {  // 16-element sub-blocks, scale sc[sb]
                    int64_t isum = 0;
                    for (int l = 0; l < 16; ++l) isum += q6[16 * sb + l] * y[i].qs[16 * sb + l];
                    s += d * x[i].scales[sb] * static_cast<double>(isum) * yd;
                }
            }
            return s;
        }
        case GgmlType::PTQ1_0: {
            const BlockPTQ1_0* x = reinterpret_cast<const BlockPTQ1_0*>(wrow);
            const BlockQ8_0* y = reinterpret_cast<const BlockQ8_0*>(act);
            int8_t t[QK_PTQ1_0];
            for (int64_t i = 0; i < K / QK_PTQ1_0; ++i) {
                ptq1_trits(x[i], t);
                const double d = f16_to_f32(x[i].d);
                for (int g = 0; g < QK_PTQ1_0 / QK8_0; ++g) {
                    const BlockQ8_0& yb = y[i * (QK_PTQ1_0 / QK8_0) + g];
                    int64_t isum = 0;
                    for (int l = 0; l < QK8_0; ++l) isum += t[g * QK8_0 + l] * yb.qs[l];
                    s += d * static_cast<double>(f16_to_f32(yb.d)) * static_cast<double>(isum);
                }
            }
            return s;
        }
        default: fail(std::string("exact_dot: unsupported type ") + ggml_type_name(type));
    }
}

}  // namespace

void exact_matmul(GgmlType type, const uint8_t* w, size_t row_bytes, int64_t K, int64_t rows, const uint8_t* act, int B,
                  float* out) {
    const size_t arb = kern::act_row_bytes(type, K);
    for (int t = 0; t < B; ++t)
        for (int64_t r = 0; r < rows; ++r)
            out[static_cast<size_t>(t) * static_cast<size_t>(rows) + static_cast<size_t>(r)] =
                static_cast<float>(exact_dot(type, w + row_bytes * static_cast<size_t>(r), act + arb * static_cast<size_t>(t), K));
}

void ref_expert_ffn(const uint8_t* gate, const uint8_t* up, const uint8_t* down, const float* x, int B, float* out,
                    ExpertDbg* dbg, bool exact) {
    constexpr int64_t E = cfg::N_EMBD, F = cfg::FFN_EXP;
    const size_t gurb = ggml_row_bytes(GgmlType::PTQ1_0, E), dnrb = ggml_row_bytes(GgmlType::PTQ1_0, F);
    if (dbg) {
        dbg->xr.assign(static_cast<size_t>(B * E), 0.0f);
        dbg->g.assign(static_cast<size_t>(B * F), 0.0f);
        dbg->u.assign(static_cast<size_t>(B * F), 0.0f);
        dbg->h.assign(static_cast<size_t>(B * F), 0.0f);
    }
    std::vector<float> xr(E), g(F), u(F), a(F);
    for (int t = 0; t < B; ++t) {
        std::memcpy(xr.data(), x + static_cast<size_t>(t) * E, E * sizeof(float));
        kern::fwht_rows(xr.data(), E, cfg::FWHT_BLOCK);
        const std::vector<uint8_t> xq = quantize_act_wire(GgmlType::PTQ1_0, xr.data(), E, 1);
        if (exact) {
            exact_matmul(GgmlType::PTQ1_0, gate, gurb, E, F, xq.data(), 1, g.data());
            exact_matmul(GgmlType::PTQ1_0, up, gurb, E, F, xq.data(), 1, u.data());
        } else {
            ref_matmul(GgmlType::PTQ1_0, gate, gurb, E, F, F, xq.data(), 1, 1, 0, g.data());
            ref_matmul(GgmlType::PTQ1_0, up, gurb, E, F, F, xq.data(), 1, 1, 0, u.data());
        }
        kern::swiglu_vec(g.data(), u.data(), a.data(), static_cast<int>(F));
        kern::fwht_inplace(a.data(), static_cast<int>(F));
        const std::vector<uint8_t> aq = quantize_act_wire(GgmlType::PTQ1_0, a.data(), F, 1);
        float* o = out + static_cast<size_t>(t) * E;
        if (exact)
            exact_matmul(GgmlType::PTQ1_0, down, dnrb, F, E, aq.data(), 1, o);
        else
            ref_matmul(GgmlType::PTQ1_0, down, dnrb, F, E, E, aq.data(), 1, 1, 0, o);
        if (dbg) {
            std::memcpy(dbg->xr.data() + static_cast<size_t>(t) * E, xr.data(), E * sizeof(float));
            std::memcpy(dbg->g.data() + static_cast<size_t>(t) * F, g.data(), F * sizeof(float));
            std::memcpy(dbg->u.data() + static_cast<size_t>(t) * F, u.data(), F * sizeof(float));
            std::memcpy(dbg->h.data() + static_cast<size_t>(t) * F, a.data(), F * sizeof(float));
        }
    }
}

void topk_pairs(const float* logits, int64_t n, int k, uint32_t base, uint8_t* out) {
    std::vector<uint32_t> idx(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) idx[static_cast<size_t>(i)] = static_cast<uint32_t>(i);
    const int kk = static_cast<int>(std::min<int64_t>(k, n));
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](uint32_t a, uint32_t b) {
        return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
    });
    std::memset(out, 0, static_cast<size_t>(k) * 8);
    for (int i = 0; i < kk; ++i) {
        const uint32_t id = base + idx[static_cast<size_t>(i)];
        std::memcpy(out + 8 * static_cast<size_t>(i), &logits[idx[static_cast<size_t>(i)]], 4);
        std::memcpy(out + 8 * static_cast<size_t>(i) + 4, &id, 4);
    }
}

// ---- file helpers -----------------------------------------------------------------------------

void write_bytes_hex(const std::filesystem::path& p, const uint8_t* bytes, size_t n, size_t line_bytes) {
    std::filesystem::create_directories(p.parent_path());
    std::string s;
    static const char* hx = "0123456789abcdef";
    const size_t lines = (n + line_bytes - 1) / line_bytes;
    s.reserve(lines * (2 * line_bytes + 1));
    for (size_t l = 0; l < lines; ++l) {
        for (size_t i = line_bytes; i-- > 0;) {
            const size_t k = l * line_bytes + i;
            const uint8_t b = k < n ? bytes[k] : 0;
            s += hx[b >> 4];
            s += hx[b & 15];
        }
        s += '\n';
    }
    write_bin(p, s.data(), s.size());
}

void write_words_hex(const std::filesystem::path& p, const uint8_t* words, uint64_t n_words) {
    write_bytes_hex(p, words, static_cast<size_t>(n_words) * kDdrWordBytes, kDdrWordBytes);
}

void write_bin(const std::filesystem::path& p, const void* data, size_t n) {
    std::filesystem::create_directories(p.parent_path());
    std::ofstream o(p, std::ios::binary | std::ios::trunc);
    if (!o) fail("cannot write " + p.string());
    o.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
    if (!o) fail("write failed: " + p.string());
}

std::vector<uint8_t> read_bin(const std::filesystem::path& p) {
    std::ifstream i(p, std::ios::binary);
    if (!i) fail("cannot read " + p.string());
    i.seekg(0, std::ios::end);
    const auto n = static_cast<size_t>(i.tellg());
    i.seekg(0);
    std::vector<uint8_t> v(n);
    i.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n));
    return v;
}

std::vector<uint8_t> read_words_hex(const std::filesystem::path& p) {
    const std::vector<uint8_t> t = read_bin(p);
    std::vector<uint8_t> out;
    const auto nib = [](uint8_t c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    size_t i = 0;
    while (i < t.size()) {
        size_t e = i;
        while (e < t.size() && t[e] != '\n') ++e;
        size_t len = e - i;
        if (len && t[i + len - 1] == '\r') --len;
        if (len) {
            if (len != 2 * kDdrWordBytes) fail("hex word line of " + std::to_string(len) + " digits in " + p.string());
            uint8_t w[kDdrWordBytes];
            for (size_t b = 0; b < kDdrWordBytes; ++b) {
                const int hi = nib(t[i + 2 * (kDdrWordBytes - 1 - b)]), lo = nib(t[i + 2 * (kDdrWordBytes - 1 - b) + 1]);
                if (hi < 0 || lo < 0) fail("bad hex digit in " + p.string());
                w[b] = static_cast<uint8_t>(hi << 4 | lo);
            }
            out.insert(out.end(), w, w + kDdrWordBytes);
        }
        i = e + 1;
    }
    return out;
}

}  // namespace tritfabric::fpga
