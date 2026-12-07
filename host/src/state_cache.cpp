// TritFabric — StateCache allocation. See state_cache.hpp.
#include "tritfabric/state_cache.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

namespace tritfabric {

namespace {

constexpr size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

}  // namespace

StateCache::StateCache(int max_ctx) : max_ctx_(max_ctx) {
    if (max_ctx <= 0 || max_ctx % cfg::QSA_COMPRESS != 0)
        throw std::invalid_argument("StateCache: max_ctx must be a positive multiple of 4, got " + std::to_string(max_ctx));

    const size_t n_cells = static_cast<size_t>(max_ctx);
    const size_t kv_blocks = static_cast<size_t>(cfg::N_QSA_LAYERS) * n_cells * kKvBlocksPerCell;
    const size_t idx_raw_blocks = static_cast<size_t>(cfg::N_QSA_LAYERS) * n_cells * kIdxBlocks;
    const size_t idx_pool_blocks = static_cast<size_t>(cfg::N_QSA_LAYERS) * (n_cells / cfg::QSA_COMPRESS) * kIdxBlocks;

    size_t total = 0;
    auto add = [&total](size_t bytes) { total = align_up(total, kCacheLine) + bytes; };
    add(kv_blocks * sizeof(BlockQ8_0));
    add(kv_blocks * sizeof(BlockQ8_0));
    add(idx_raw_blocks * sizeof(BlockQ8_0));
    add(idx_pool_blocks * sizeof(BlockQ8_0));
    add(static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnStateFloats * sizeof(float));
    add(static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnConvFloats * sizeof(float));
    add(static_cast<size_t>(kPleHistFloats) * sizeof(float));
    add(n_cells * sizeof(int32_t));

    arena_ = Workspace(total + 16 * kCacheLine);
    k_ = arena_.alloc<BlockQ8_0>(kv_blocks);
    v_ = arena_.alloc<BlockQ8_0>(kv_blocks);
    idx_raw_ = arena_.alloc<BlockQ8_0>(idx_raw_blocks);
    idx_pooled_ = arena_.alloc<BlockQ8_0>(idx_pool_blocks);
    gdn_state_ = arena_.alloc<float>(static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnStateFloats);
    gdn_conv_ = arena_.alloc<float>(static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnConvFloats);
    ple_hist_ = arena_.alloc<float>(static_cast<size_t>(kPleHistFloats));
    tokens_ = arena_.alloc<int32_t>(n_cells);
    kv_bytes_ = 2 * kv_blocks * sizeof(BlockQ8_0);

    // VirtualAlloc returns zeroed pages: every state starts cleared.
    n_past_ = 0;
}

void StateCache::save_recurrent(float* dst) const {
    const size_t ns = static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnStateFloats;
    const size_t nc = static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnConvFloats;
    std::memcpy(dst, gdn_state_, ns * sizeof(float));
    std::memcpy(dst + ns, gdn_conv_, nc * sizeof(float));
    std::memcpy(dst + ns + nc, ple_hist_, static_cast<size_t>(kPleHistFloats) * sizeof(float));
}

void StateCache::load_recurrent(const float* src) {
    const size_t ns = static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnStateFloats;
    const size_t nc = static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnConvFloats;
    std::memcpy(gdn_state_, src, ns * sizeof(float));
    std::memcpy(gdn_conv_, src + ns, nc * sizeof(float));
    std::memcpy(ple_hist_, src + ns + nc, static_cast<size_t>(kPleHistFloats) * sizeof(float));
}

void StateCache::clear() {
    std::memset(gdn_state_, 0, static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnStateFloats * sizeof(float));
    std::memset(gdn_conv_, 0, static_cast<size_t>(cfg::N_GDN_LAYERS) * kGdnConvFloats * sizeof(float));
    std::memset(ple_hist_, 0, static_cast<size_t>(kPleHistFloats) * sizeof(float));
    // KV / indexer cells at or beyond n_past are never read, so they need no wipe.
    n_past_ = 0;
}

}  // namespace tritfabric
