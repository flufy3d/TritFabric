// TritFabric server — on-disk prefix snapshot cache. See prefix_cache.hpp.
#include "prefix_cache.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <system_error>

namespace tritfabric::srv {

namespace fs = std::filesystem;

namespace {

// <id>.tok: magic, model hash, kind, token count, tokens
constexpr char kTokMagic[8] = {'T', 'F', 'T', 'O', 'K', '1', 0, 0};

struct TokHeader {
    char magic[8];
    uint64_t model_hash;
    uint32_t kind;
    uint32_t n_tokens;
};

int64_t ticks_of(const fs::path& p) {
    std::error_code ec;
    const auto t = fs::last_write_time(p, ec);
    return ec ? 0 : static_cast<int64_t>(t.time_since_epoch().count());
}

int64_t touch(const fs::path& p) {
    std::error_code ec;
    fs::last_write_time(p, fs::file_time_type::clock::now(), ec);
    return ticks_of(p);
}

uint64_t size_of(const fs::path& p) {
    std::error_code ec;
    const auto n = fs::file_size(p, ec);
    return ec ? 0 : static_cast<uint64_t>(n);
}

bool is_prefix(const std::vector<int32_t>& a, std::span<const int32_t> of) {
    return a.size() <= of.size() && std::memcmp(a.data(), of.data(), a.size() * sizeof(int32_t)) == 0;
}

}  // namespace

std::string PrefixCache::id_of(std::span<const int32_t> tokens) {
    uint64_t h = 0xcbf29ce484222325ull;  // FNV-1a 64 over the token bytes
    const auto* p = reinterpret_cast<const unsigned char*>(tokens.data());
    for (size_t i = 0; i < tokens.size_bytes(); ++i) {
        h ^= p[i];
        h *= 0x100000001b3ull;
    }
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%016llx-%zu", static_cast<unsigned long long>(h), tokens.size());
    return buf;
}

PrefixCache::PrefixCache(fs::path dir, uint64_t max_bytes, uint64_t model_hash)
    : dir_(std::move(dir)), max_bytes_(max_bytes), model_hash_(model_hash) {
    if (!enabled()) return;
    std::error_code ec;
    fs::create_directories(dir_, ec);
    if (ec) throw std::runtime_error("prefix cache: cannot create " + dir_.string() + ": " + ec.message());
    scan();
    evict({});
}

void PrefixCache::scan() {
    entries_.clear();
    std::error_code ec;
    for (const fs::directory_entry& de : fs::directory_iterator(dir_, ec)) {
        const fs::path& p = de.path();
        if (p.extension() == ".tmp") {  // an interrupted save
            fs::remove(p, ec);
            continue;
        }
        if (p.extension() != ".tok") continue;
        Entry e;
        e.id = p.stem().string();
        std::FILE* f = std::fopen(p.string().c_str(), "rb");
        if (!f) continue;
        TokHeader h{};
        bool ok = std::fread(&h, sizeof(h), 1, f) == 1 && std::memcmp(h.magic, kTokMagic, 8) == 0 && h.n_tokens > 0 &&
                  h.n_tokens <= (1u << 24);
        if (ok) {
            e.tokens.resize(h.n_tokens);
            ok = std::fread(e.tokens.data(), sizeof(int32_t), h.n_tokens, f) == h.n_tokens;
        }
        std::fclose(f);
        const fs::path snap = tfss_path(e.id);
        if (!ok || !fs::exists(snap, ec)) {  // unreadable or orphaned: drop both halves
            fs::remove(p, ec);
            fs::remove(snap, ec);
            continue;
        }
        if (h.model_hash != model_hash_) continue;  // another model's entry: not ours to use or delete
        e.kind = h.kind == 1 ? Kind::Conversation : h.kind == 2 ? Kind::Branch : Kind::System;
        e.bytes = size_of(snap) + size_of(p);
        e.last_used = ticks_of(p);
        entries_.push_back(std::move(e));
    }
}

const PrefixCache::Entry* PrefixCache::best_match(std::span<const int32_t> prompt, int32_t max_tokens) const {
    const Entry* best = nullptr;
    for (const Entry& e : entries_) {
        if (static_cast<int64_t>(e.tokens.size()) > max_tokens || !is_prefix(e.tokens, prompt)) continue;
        if (!best || e.tokens.size() > best->tokens.size()) best = &e;
    }
    return best;
}

bool PrefixCache::contains(std::span<const int32_t> tokens) const {
    for (const Entry& e : entries_)
        if (e.tokens.size() == tokens.size() && is_prefix(e.tokens, tokens)) return true;
    return false;
}

int32_t PrefixCache::branch_point(std::span<const int32_t> prompt) const {
    size_t best = 0;
    for (const Entry& e : entries_) {
        const size_t m = std::min(e.tokens.size(), prompt.size());
        size_t c = 0;
        while (c < m && e.tokens[c] == prompt[c]) ++c;
        if (c < m) best = std::max(best, c);  // c == m: one of the two is a prefix of the other, they do not part
    }
    return static_cast<int32_t>(best);
}

void PrefixCache::refresh(const std::string& id) {
    for (Entry& e : entries_)
        if (e.id == id) e.last_used = touch(tok_path(id));
}

void PrefixCache::remove_at(size_t i) {
    std::error_code ec;
    fs::remove(tfss_path(entries_[i].id), ec);
    fs::remove(tok_path(entries_[i].id), ec);
    entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));
}

void PrefixCache::evict(const std::string& keep_id) {
    for (;;) {
        uint64_t total = 0;
        for (const Entry& e : entries_) total += e.bytes;
        if (total <= max_bytes_) return;
        size_t victim = entries_.size();
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].id == keep_id) continue;
            if (victim == entries_.size() || entries_[i].last_used < entries_[victim].last_used) victim = i;
        }
        if (victim == entries_.size()) return;  // only the entry just written is left
        remove_at(victim);
        ++evictions_;
    }
}

SnapshotIoStats PrefixCache::save(const StateCache& state, std::span<const int32_t> tokens, std::span<const float> logits, Kind kind) {
    if (!enabled()) return {};
    if (static_cast<size_t>(state.n_past()) != tokens.size()) throw std::logic_error("prefix cache: state / token count mismatch");
    const std::string id = id_of(tokens);
    const fs::path snap = tfss_path(id), tok = tok_path(id);
    fs::path snap_tmp = snap, tok_tmp = tok;
    snap_tmp += ".tmp";
    tok_tmp += ".tmp";

    SnapshotMeta meta;
    meta.model_hash = model_hash_;
    meta.logits.assign(logits.begin(), logits.end());
    const SnapshotIoStats st = state.save_snapshot(snap_tmp, meta);

    std::error_code ec;
    std::FILE* f = std::fopen(tok_tmp.string().c_str(), "wb");
    TokHeader h{};
    std::memcpy(h.magic, kTokMagic, 8);
    h.model_hash = model_hash_;
    h.kind = static_cast<uint32_t>(kind);
    h.n_tokens = static_cast<uint32_t>(tokens.size());
    const bool ok = f && std::fwrite(&h, sizeof(h), 1, f) == 1 && std::fwrite(tokens.data(), sizeof(int32_t), tokens.size(), f) == tokens.size();
    if (f) std::fclose(f);
    if (!ok) {
        fs::remove(snap_tmp, ec);
        fs::remove(tok_tmp, ec);
        throw std::runtime_error("prefix cache: cannot write " + tok_tmp.string());
    }
    // the snapshot first: an entry exists once its token file does
    fs::rename(snap_tmp, snap, ec);
    if (!ec) fs::rename(tok_tmp, tok, ec);
    if (ec) {
        fs::remove(snap_tmp, ec);
        fs::remove(tok_tmp, ec);
        fs::remove(snap, ec);
        throw std::runtime_error("prefix cache: cannot move the snapshot into place in " + dir_.string());
    }

    for (size_t i = entries_.size(); i-- > 0;) {
        const Entry& e = entries_[i];
        if (e.id == id) {
            entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(i));  // rewritten in place
        } else if (kind == Kind::Conversation && e.kind == Kind::Conversation && e.tokens.size() < tokens.size() &&
                   is_prefix(e.tokens, tokens)) {
            remove_at(i);  // an earlier point of the same conversation
        }
    }
    Entry e;
    e.id = id;
    e.kind = kind;
    e.tokens.assign(tokens.begin(), tokens.end());
    e.bytes = size_of(snap) + size_of(tok);
    e.last_used = touch(tok);
    entries_.push_back(std::move(e));
    ++saves_;
    evict(id);
    return st;
}

SnapshotIoStats PrefixCache::load(const Entry& e, StateCache& state, std::vector<float>* logits) {
    const std::string id = e.id;  // e may be erased below
    try {
        SnapshotMeta meta;
        const SnapshotIoStats st = state.load_snapshot(tfss_path(id), model_hash_, &meta);
        // the file must hold this entry's prefix: a state restored from any other snapshot would be continued as if
        // it were the caller's conversation
        bool same = static_cast<size_t>(state.n_past()) == e.tokens.size();
        if (same && !state.has_images()) {
            same = std::memcmp(state.tokens(), e.tokens.data(), e.tokens.size() * sizeof(int32_t)) == 0;
        } else if (same) {
            std::vector<int32_t> keys;
            state.sequence_keys(keys);
            same = keys == e.tokens;
        }
        if (!same) throw std::runtime_error("prefix cache: snapshot " + id + " does not hold its entry's tokens");
        if (logits) *logits = std::move(meta.logits);
        refresh(id);
        ++loads_;
        return st;
    } catch (...) {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].id == id) {
                remove_at(i);
                break;
            }
        throw;
    }
}

PrefixCache::Stats PrefixCache::stats() const {
    Stats s;
    s.entries = entries_.size();
    for (const Entry& e : entries_) s.bytes += e.bytes;
    s.max_bytes = max_bytes_;
    s.saves = saves_;
    s.loads = loads_;
    s.evictions = evictions_;
    return s;
}

}  // namespace tritfabric::srv
