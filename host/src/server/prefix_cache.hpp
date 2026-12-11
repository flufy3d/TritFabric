// TritFabric server — size-bounded on-disk cache of prefix snapshots (TFSS, state_cache.hpp).
//
// An entry is the engine state after some token prefix: <id>.tfss (the snapshot: full Q8 KV slice, indexer
// keys, f32 GDN state, conv / PLE history, last logits row) plus <id>.tok (the tokens, so the index is
// rebuilt at startup without opening the snapshots). A request whose prompt starts with an entry's tokens
// restores it instead of recomputing that prefix; this survives server restarts.
//
// "Tokens" here are the sequence's keys (StateCache::sequence_keys): token ids, with the cells of an image
// replaced by keys of that image, so a prompt with pictures matches an entry only where both hold the same
// pictures. For a text-only sequence the keys are the token ids.
//
// The cache has a fixed byte budget. When a save takes it over the budget, entries are deleted least
// recently used first (a hit refreshes an entry; the entry just written is never the victim).
//
// Kinds: System = the end of a prompt's leading system block (reasoning effort + tool list + system prompt),
// shared by every conversation of one client setup; Conversation = a conversation's latest prompt, written
// when the engine has to leave it. A newer Conversation entry replaces the ones it extends. Branch = a point
// inside a prompt, just before the place where it parted from a cached prompt (two setups whose system
// prompts differ only at the end, the same document with another question): the next prompt that shares
// that opening starts from it. Like System it is shared, so nothing replaces it.
#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "tritfabric/state_cache.hpp"

namespace tritfabric::srv {

class PrefixCache {
public:
    enum class Kind : uint32_t { System = 0, Conversation = 1, Branch = 2 };
    struct Entry {
        std::string id;
        Kind kind = Kind::System;
        std::vector<int32_t> tokens;
        uint64_t bytes = 0;      // snapshot + token file
        int64_t last_used = 0;   // file time ticks of the token file
    };
    struct Stats {
        size_t entries = 0;
        uint64_t bytes = 0, max_bytes = 0;
        uint64_t saves = 0, loads = 0, evictions = 0;
    };

    // max_bytes == 0 disables the cache (nothing is read or written).
    PrefixCache(std::filesystem::path dir, uint64_t max_bytes, uint64_t model_hash);

    bool enabled() const { return max_bytes_ > 0; }
    // Longest entry whose tokens are a prefix of prompt with at most max_tokens tokens, or nullptr.
    // The pointer is into the index and is valid only until the next save() or failed load(): both erase
    // entries, and a save also evicts and appends. Look the entry up again after either.
    const Entry* best_match(std::span<const int32_t> prompt, int32_t max_tokens) const;
    bool contains(std::span<const int32_t> tokens) const;
    // Length of the longest prefix prompt shares with an entry it then parts from, 0 when there is none. Entries
    // that are a prefix of the prompt (best_match's candidates) or that continue the whole prompt do not count.
    int32_t branch_point(std::span<const int32_t> prompt) const;
    // Marks an entry as just used, so that the next save() does not evict it.
    void refresh(const std::string& id);
    // Writes the state (which must be at tokens.size()) as an entry, then enforces the budget.
    // Returns the I/O stats; throws std::runtime_error when the snapshot cannot be written.
    SnapshotIoStats save(const StateCache& state, std::span<const int32_t> tokens, std::span<const float> logits, Kind kind);
    // Restores an entry into state; *logits receives its logits row. A snapshot that does not hold exactly
    // the entry's tokens is a failure. On failure the entry is dropped and the exception rethrown (the
    // state is then undefined: the caller resets it).
    SnapshotIoStats load(const Entry& e, StateCache& state, std::vector<float>* logits);
    Stats stats() const;
    const std::vector<Entry>& entries() const { return entries_; }
    const std::filesystem::path& dir() const { return dir_; }

    static std::string id_of(std::span<const int32_t> tokens);

private:
    void scan();
    void evict(const std::string& keep_id);
    void remove_at(size_t i);
    std::filesystem::path tfss_path(const std::string& id) const { return dir_ / (id + ".tfss"); }
    std::filesystem::path tok_path(const std::string& id) const { return dir_ / (id + ".tok"); }

    std::filesystem::path dir_;
    uint64_t max_bytes_ = 0;
    uint64_t model_hash_ = 0;
    std::vector<Entry> entries_;
    uint64_t saves_ = 0, loads_ = 0, evictions_ = 0;
};

}  // namespace tritfabric::srv
