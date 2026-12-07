// TritFabric — WP-1.5 n-gram drafter + greedy (speculative) generation loop. See speculative.hpp.
#include "tritfabric/speculative.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>

namespace tritfabric::spec {

namespace {

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

size_t pow2_at_least(size_t v) {
    size_t p = 64;
    while (p < v) p <<= 1;
    return p;
}

}  // namespace

int32_t argmax(std::span<const float> row) {
    return static_cast<int32_t>(std::max_element(row.begin(), row.end()) - row.begin());
}

// ---------------------------------------------------------------------------------------------
// NgramDrafter
// ---------------------------------------------------------------------------------------------

NgramDrafter::NgramDrafter(int capacity, NgramOptions o) : opt_(o) {
    if (o.min_n < 1 || o.max_n < o.min_n || o.max_n > 16) throw std::invalid_argument("NgramDrafter: bad n range");
    rebuild(static_cast<size_t>(std::max(capacity, 64)));
}

void NgramDrafter::reset() {
    hist_.clear();
    for (Table& t : tab_) std::fill(t.key.begin(), t.key.end(), 0ull);
    last_n_ = 0;
}

uint64_t NgramDrafter::hash_at(int end, int n) const {
    uint64_t h = 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(n);
    for (int i = end - n + 1; i <= end; ++i) {
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(hist_[static_cast<size_t>(i)])) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 0xff51afd7ed558ccdull;
    }
    h ^= h >> 29;
    return h | 1ull;  // never 0 (the empty-slot marker)
}

void NgramDrafter::insert(Table& t, uint64_t h, int32_t end) {
    for (uint64_t i = h & t.mask;; i = (i + 1) & t.mask) {
        if (t.key[i] == 0 || t.key[i] == h) {
            t.key[i] = h;
            t.end[i] = end;  // most recent occurrence wins
            return;
        }
    }
}

int32_t NgramDrafter::lookup(const Table& t, uint64_t h) const {
    for (uint64_t i = h & t.mask;; i = (i + 1) & t.mask) {
        if (t.key[i] == 0) return -1;
        if (t.key[i] == h) return t.end[i];
    }
}

void NgramDrafter::rebuild(size_t capacity) {
    cap_ = capacity;
    const size_t slots = pow2_at_least(2 * capacity);
    tab_.assign(static_cast<size_t>(opt_.max_n - opt_.min_n + 1), Table{});
    for (Table& t : tab_) {
        t.key.assign(slots, 0ull);
        t.end.assign(slots, -1);
        t.mask = slots - 1;
    }
    hist_.reserve(capacity);
    // re-index the history (n-grams ending at i - 1 for every i: those with a continuation)
    for (int i = 1; i < static_cast<int>(hist_.size()); ++i)
        for (int n = opt_.min_n; n <= opt_.max_n; ++n)
            if (i - 1 >= n - 1) insert(tab_[static_cast<size_t>(n - opt_.min_n)], hash_at(i - 1, n), i - 1);
}

void NgramDrafter::push(int32_t tok) {
    if (hist_.size() + 1 > cap_) {
        hist_.push_back(tok);
        rebuild(cap_ * 2);
        return;
    }
    hist_.push_back(tok);
    // the n-grams ending at the previous token now have a continuation
    const int e = static_cast<int>(hist_.size()) - 2;
    if (e < 0) return;
    for (int n = opt_.min_n; n <= opt_.max_n; ++n)
        if (e >= n - 1) insert(tab_[static_cast<size_t>(n - opt_.min_n)], hash_at(e, n), e);
}

void NgramDrafter::push(std::span<const int32_t> toks) {
    for (const int32_t t : toks) push(t);
}

int NgramDrafter::draft(int32_t* out, int k_max) {
    last_n_ = 0;
    const int L = static_cast<int>(hist_.size());
    if (k_max <= 0) return 0;
    for (int n = std::min(opt_.max_n, L); n >= opt_.min_n; --n) {
        const int32_t j = lookup(tab_[static_cast<size_t>(n - opt_.min_n)], hash_at(L - 1, n));
        if (j < 0) continue;
        bool same = true;  // reject hash collisions
        for (int i = 0; i < n && same; ++i) same = hist_[static_cast<size_t>(j - i)] == hist_[static_cast<size_t>(L - 1 - i)];
        if (!same) continue;
        for (int k = 0; k < k_max; ++k) {
            const int x = j + 1 + k;  // j <= L - 2, so x - L < k: a continuation past L repeats the draft
            out[k] = x < L ? hist_[static_cast<size_t>(x)] : out[x - L];
        }
        last_n_ = n;
        return k_max;
    }
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Generation loop
// ---------------------------------------------------------------------------------------------

GenResult generate(Qwen4Engine& eng, std::span<const float> last_logits, NgramDrafter* drafter, const GenOptions& o) {
    GenResult r;
    if (o.n_gen <= 0) return r;
    if (last_logits.size() < static_cast<size_t>(cfg::N_VOCAB))
        throw std::invalid_argument("spec::generate: last_logits must hold N_VOCAB floats");
    const bool spec = o.spec_k > 0;
    if (spec && o.spec_k + 1 > eng.options().max_verify)
        throw std::invalid_argument("spec::generate: spec_k + 1 = " + std::to_string(o.spec_k + 1) + " exceeds max_verify " +
                                    std::to_string(eng.options().max_verify));
    if (spec && !drafter && !o.draft_fn) throw std::invalid_argument("spec::generate: speculative decoding needs a drafter");
    if (o.spec_k > 15) throw std::invalid_argument("spec::generate: spec_k > 15");

    std::vector<int32_t> hist;  // emitted tokens (for draft_fn: prompt = drafter history if any)
    if (o.draft_fn && drafter) hist.assign(drafter->history().begin(), drafter->history().end());
    auto is_eog = [&](int32_t t) { return std::find(o.eog.begin(), o.eog.end(), t) != o.eog.end(); };
    bool stop = false;
    auto emit = [&](int32_t t) {
        if (stop || static_cast<int>(r.tokens.size()) >= o.n_gen) return;
        r.tokens.push_back(t);
        hist.push_back(t);
        if (drafter) drafter->push(t);
        if (o.on_token) o.on_token(t);
        if (o.stop_at_eog && is_eog(t)) {
            r.hit_eog = true;
            stop = true;
        }
    };

    // ---- cost-aware policy state (adaptive n-gram drafting)
    constexpr int kMaxN = 17;  // suffix match lengths 0..16
    constexpr int kMaxK = 16;
    // conditional acceptance of draft position i (given drafts 0..i-1 accepted) for a suffix match of
    // length n: (accepted, tried). Seeds: (n - 1) / (n + 1) for the first draft (a 2-token suffix
    // match is weak evidence, a 6-token one strong); 9 / 10 for later ones (a copied span that starts
    // matching usually keeps matching: acceptance counts are strongly bimodal).
    std::vector<std::array<double, 2>> acc(static_cast<size_t>(kMaxN * kMaxK));
    for (size_t i = 0; i < acc.size(); ++i) {
        const double n = static_cast<double>(i / kMaxK);
        acc[i] = i % kMaxK == 0 ? std::array<double, 2>{std::max(n - 1.0, 0.0), n + 1.0} : std::array<double, 2>{9.0, 10.0};
    }
    std::array<double, kMaxK + 2> ema_ms{};  // measured engine step time by batch size B (reported)
    std::array<int, kMaxK + 2> ema_n{};
    const auto measured = [&](int B) {
        return ema_n[static_cast<size_t>(B)] > 0 && ema_n[1] > 0 ? ema_ms[static_cast<size_t>(B)] / ema_ms[1] : 0.0;
    };
    // decisions use the deterministic cost model (reproducible step patterns; wall-clock noise from
    // other processes would otherwise steer them)
    const auto ratio = [&](int B) { return o.verify_cost[static_cast<size_t>(std::clamp(B, 1, 16))]; };
    const auto observe = [&](int B, double ms) {
        double& e = ema_ms[static_cast<size_t>(B)];
        e = ema_n[static_cast<size_t>(B)]++ == 0 ? ms : 0.8 * e + 0.2 * ms;
    };
    const auto choose_k = [&](int k_found, int n) {
        double e = 1.0, prod = 1.0;
        double best = 1.0 / ratio(1);
        int best_k = 0;
        for (int i = 0; i < k_found; ++i) {
            const auto& a = acc[static_cast<size_t>(std::min(n, kMaxN - 1) * kMaxK + i)];
            prod *= a[0] / a[1];
            e += prod;
            const double v = e / ratio(i + 2);
            if (v > best * 1.02) {  // require a 2% expected gain per extra draft
                best = v;
                best_k = i + 1;
            }
        }
        return best_k;
    };

    const double t0 = now_ms();
    int32_t cur = argmax(last_logits.first(static_cast<size_t>(cfg::N_VOCAB)));
    emit(cur);
    std::vector<int32_t> batch(static_cast<size_t>(o.spec_k) + 1);
    const size_t NV = static_cast<size_t>(cfg::N_VOCAB);
    while (!stop && static_cast<int>(r.tokens.size()) < o.n_gen) {
        const int32_t pos = eng.n_past();
        const int remaining = o.n_gen - static_cast<int>(r.tokens.size());
        int k = 0, match_n = 0;
        if (spec) {
            const int k_max = std::min({o.spec_k, remaining - 1, eng.options().max_ctx - pos - 1});
            if (k_max > 0) {
                if (o.draft_fn) {
                    k = o.draft_fn(hist, batch.data() + 1, k_max);
                } else {
                    k = drafter->draft(batch.data() + 1, k_max);
                    match_n = drafter->last_match_n();
                    if (k > 0 && o.adaptive) {
                        const int kc = choose_k(k, match_n);
                        if (kc == 0) r.skipped_drafts += 1;
                        k = kc;
                    }
                }
            }
            k = std::clamp(k, 0, std::max(k_max, 0));
        }
        int32_t nxt;
        if (k == 0) {
            const double s0 = now_ms();
            const std::span<const float> lg = eng.forward(std::span<const int32_t>(&cur, 1), pos, false, nullptr, o.prof);
            nxt = argmax(lg);
            observe(1, now_ms() - s0);
            r.steps_b1 += 1;
            r.steps_by_b[1] += 1;
            if (o.on_step) o.on_step(StepInfo{pos, 1, 0, lg.data()});
            emit(nxt);
        } else {
            batch[0] = cur;
            const double s0 = now_ms();
            const std::span<const float> lg = eng.verify(std::span<const int32_t>(batch.data(), static_cast<size_t>(k) + 1), o.prof);
            int m = 0;
            while (m < k && argmax(lg.subspan(static_cast<size_t>(m) * NV, NV)) == batch[static_cast<size_t>(m) + 1]) ++m;
            nxt = argmax(lg.subspan(static_cast<size_t>(m) * NV, NV));
            eng.accept(m + 1, o.prof);
            observe(k + 1, now_ms() - s0);
            if (m < k) {
                r.rollbacks += 1;
                r.rollback_ms += eng.last_rollback_ms();
            }
            if (!o.draft_fn) {  // learn the per-position acceptance of this match length
                const size_t base = static_cast<size_t>(std::min(match_n, kMaxN - 1) * kMaxK);
                for (int i = 0; i < m; ++i) {
                    acc[base + static_cast<size_t>(i)][0] += 1.0;
                    acc[base + static_cast<size_t>(i)][1] += 1.0;
                }
                if (m < k) acc[base + static_cast<size_t>(m)][1] += 1.0;
            }
            r.steps_verify += 1;
            r.steps_by_b[static_cast<size_t>(k) + 1] += 1;
            r.drafted += k;
            r.accepted += m;
            r.accept_hist[static_cast<size_t>(m)] += 1;
            if (o.on_step) o.on_step(StepInfo{pos, m + 1, k, lg.data()});
            for (int i = 0; i < m; ++i) emit(batch[static_cast<size_t>(i) + 1]);
            emit(nxt);
        }
        cur = nxt;
    }
    r.ms = now_ms() - t0;
    for (int B = 1; B <= std::min(o.spec_k + 1, kMaxK); ++B) r.cost_ratio[static_cast<size_t>(B)] = measured(B);
    return r;
}

}  // namespace tritfabric::spec
