// TritFabric — WP-1.5 zero-memory prompt/suffix n-gram speculative decoding.
//
// Drafter: no extra weights. An n-gram index over the token history (prompt + every committed
// token) maps each n-gram (n = min_n .. max_n, default 2 .. 6) to the end position of its most
// recent occurrence that has a continuation. draft() takes the longest suffix of the history
// that occurred before and proposes the up-to-K tokens that followed it (a continuation running
// past the end of the history continues with the draft itself, so periodic text drafts fully).
// Index updates are O(max_n) per token; lookups verify the tokens, so hash collisions only cost a
// missed draft.
//
// Greedy loop (generate): with drafts, the pending token and K drafts run as ONE verify batch
// (B = K + 1, Qwen4Engine::verify: weights streamed once, B = 1 numerics per row), the drafts are
// accepted while they equal the argmax of the previous row (m of K), the argmax of row m is the
// correction / bonus token, and accept(m + 1) leaves the state exactly at the last kept token.
// Every emitted token is therefore the token B = 1 greedy decoding emits (bit-identical logits);
// a step advances by m + 1 tokens. Without a draft the step is a plain B = 1 forward().
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "tritfabric/engine.hpp"
#include "tritfabric/profiler.hpp"

namespace tritfabric::spec {

// Index of the first maximum (the greedy choice used everywhere, B = 1 and speculative alike).
int32_t argmax(std::span<const float> row);

struct NgramOptions {
    int max_n = 6;  // longest suffix tried first
    int min_n = 2;  // shortest suffix accepted
};

class NgramDrafter {
public:
    explicit NgramDrafter(int capacity = 1 << 16, NgramOptions o = {});

    void reset();
    void push(int32_t tok);
    void push(std::span<const int32_t> toks);
    // Up to k_max draft tokens continuing the history; returns how many (0 = no suffix match).
    int draft(int32_t* out, int k_max);
    std::span<const int32_t> history() const { return hist_; }
    int last_match_n() const { return last_n_; }  // suffix length of the last successful draft

private:
    struct Table {
        std::vector<uint64_t> key;  // 0 = empty
        std::vector<int32_t> end;   // end position of the most recent occurrence
        uint64_t mask = 0;
    };
    uint64_t hash_at(int end, int n) const;
    void insert(Table& t, uint64_t h, int32_t end);
    int32_t lookup(const Table& t, uint64_t h) const;
    void rebuild(size_t capacity);

    NgramOptions opt_;
    std::vector<int32_t> hist_;
    std::vector<Table> tab_;  // index n - min_n
    size_t cap_ = 0;
    int last_n_ = 0;
};

// One committed generation step (for parity checks / tracing).
struct StepInfo {
    int32_t pos_first = 0;          // position of the first token fed in this step
    int n_fed = 0;                  // tokens kept from this step's batch (1 for a B = 1 step)
    int n_drafted = 0;              // draft tokens verified (0 for a B = 1 step)
    const float* logits = nullptr;  // n_fed rows of N_VOCAB: row i follows token pos_first + i
};

struct GenOptions {
    int n_gen = 64;          // tokens to emit (including the first one chosen from the prefill logits)
    int spec_k = 0;          // drafts per verify (0 = plain B = 1 greedy); B = spec_k + 1 <= max_verify
    // Cost-aware drafting (n-gram drafter only; draft_fn always verifies what it returns): each step
    // verifies the k <= spec_k drafts maximizing E[tokens emitted] / cost(B = k + 1), where the
    // per-position acceptance is learned online per suffix-match length and cost(B) / cost(1) comes
    // from verify_cost (deterministic, so step patterns are reproducible; GenResult::cost_ratio
    // reports the run's own measurement). k = 0 runs a plain B = 1 step. The emitted tokens never
    // depend on k (every verify is bit-identical to B = 1). false: always verify the full draft.
    bool adaptive = true;
    // cost(B) / cost(1) by B (index B). Default: WP-1.5 dev-box medians (i7-5820K, 6 threads,
    // decode-numerics verify incl. accept): B = 2 / 3 / 4 = 1.7x / 2.3x / 2.5x; larger B
    // extrapolated by +0.3x per token.
    std::array<double, 17> verify_cost = {0.0, 1.0, 1.7, 2.3, 2.5, 2.8, 3.1, 3.4, 3.7, 4.0, 4.3, 4.6, 4.9, 5.2, 5.5, 5.8, 6.1};
    bool stop_at_eog = false;
    std::span<const int32_t> eog;  // end-of-generation ids (with stop_at_eog)
    ProfileStats* prof = nullptr;  // accumulates every forward / verify / rollback
    // Test hooks. draft_fn replaces the n-gram drafter (history = every emitted token so far,
    // prompt included); on_step runs after each committed step with the engine at its new n_past.
    std::function<int(std::span<const int32_t> history, int32_t* out, int k_max)> draft_fn;
    std::function<void(const StepInfo&)> on_step;
    std::function<void(int32_t)> on_token;  // every emitted token, in order (streaming output)
};

struct GenResult {
    std::vector<int32_t> tokens;        // emitted tokens
    double ms = 0;                      // wall time of the whole decode loop
    int steps_b1 = 0;                   // plain B = 1 forward() steps
    int steps_verify = 0;               // verify batches
    int64_t drafted = 0;                // draft tokens verified
    int64_t accepted = 0;               // draft tokens accepted
    std::array<int64_t, 17> accept_hist{};  // verify steps by accepted drafts m
    std::array<int64_t, 17> steps_by_b{};   // engine steps by batch size B (index B; B = 1 included)
    std::array<double, 17> cost_ratio{};    // measured step time EMA ratio cost(B) / cost(1) (0 = not run)
    int skipped_drafts = 0;             // drafts found but not verified (adaptive k = 0)
    double rollback_ms = 0;             // accept() replays (partial rejections)
    int rollbacks = 0;
    bool hit_eog = false;

    double tok_per_s() const { return ms > 0 ? 1000.0 * static_cast<double>(tokens.size()) / ms : 0.0; }
    double acceptance() const { return drafted ? static_cast<double>(accepted) / static_cast<double>(drafted) : 0.0; }
    // tokens emitted per engine step (B = 1 forwards and verify batches)
    double tokens_per_step() const {
        const int s = steps_b1 + steps_verify;
        return s ? static_cast<double>(tokens.size()) / s : 0.0;
    }
};

// Greedy decoding from the engine's current state. last_logits: logits of the last cached token
// (the prefill's last row or a snapshot's). drafter: history must hold the prompt (the cached
// tokens); generate() pushes every emitted token. drafter may be nullptr when spec_k == 0 or
// draft_fn is set.
GenResult generate(Qwen4Engine& eng, std::span<const float> last_logits, NgramDrafter* drafter, const GenOptions& o);

}  // namespace tritfabric::spec
