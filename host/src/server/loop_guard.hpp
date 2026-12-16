// TritFabric server — loop guard: notices a response that circles and ends the circling.
//
// A low-bit model that loses the thread tends not to stop: it emits the same block of tokens again and again
// until the token limit (seen through this server: "5974 + 75 = " 69 times in a row, and an 8,192-token response
// that kept the next request waiting for eight minutes). The server holds one sequence, so everything queues
// behind such a response.
//
// Detection is exact and looks only at the tokens generated in the current part of the response: its tail is one
// block of at most kLoopMaxPeriod tokens repeated back to back, at least kLoopMinRepeats times and over at least
// N tokens. The logits are never touched: until the guard acts, the response is what the sampler produced, and a
// response that does not circle is unchanged by it.
//
// What the guard does depends on where the response is:
//   reasoning (inside <think>)   the block is closed: the next token is forced to </think> and the model goes on
//                                to its answer. N = a quarter of the answer's (closing costs little: the answer
//                                is still written);
//   answer or tool call          the response ends there with finish_reason "length" (it is incomplete).
//
// N for the answer is --loop-guard / the request's "loop_guard" (default kLoopAnswerTokens, 0 = off). It is
// deliberately long: text that legitimately repeats (a table of zeros, "print this 100 times") must fit under it.
// Not caught: a loop that changes a little every round (a counter), and the same tool call sent again in a later
// response.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace tritfabric::srv {

inline constexpr int kLoopMaxPeriod = 512;      // longest repeated block that is recognized, in tokens
inline constexpr int kLoopMinRepeats = 4;       // a block counts once it has been written this many times in a row
inline constexpr int kLoopAnswerTokens = 1024;  // default N for the answer
inline constexpr int kLoopMinTokens = 64;       // smallest N accepted (below it ordinary text trips the guard)

// Online detector of a periodic tail: push() costs O(max_period) comparisons.
class LoopDetector {
public:
    explicit LoopDetector(int max_period = kLoopMaxPeriod) : run_(static_cast<size_t>(std::max(max_period, 1)) + 1, 0) {}

    void reset() {
        hist_.clear();
        std::fill(run_.begin(), run_.end(), 0);
    }

    void push(int32_t token) {
        // run_[p]: how many tokens in a row, up to this one, equal the token p places before them
        const size_t n = hist_.size();
        const size_t top = std::min(n, run_.size() - 1);
        for (size_t p = 1; p <= top; ++p) run_[p] = hist_[n - p] == token ? run_[p] + 1 : 0;
        hist_.push_back(token);
    }

    // Length of the block the sequence ends in, when that block has been repeated back to back at least
    // min_repeats times and the repeats cover at least min_tokens tokens; 0 otherwise. The shortest such block.
    int circling(int min_tokens, int min_repeats = kLoopMinRepeats) const {
        for (size_t p = 1; p < run_.size(); ++p) {
            const int64_t covered = static_cast<int64_t>(run_[p]) + static_cast<int64_t>(p);
            if (covered >= min_tokens && covered >= static_cast<int64_t>(min_repeats) * static_cast<int64_t>(p)) return static_cast<int>(p);
        }
        return 0;
    }

    // Tokens covered by the repeats of a block of this length at the end of the sequence.
    int covered(int period) const { return period > 0 && static_cast<size_t>(period) < run_.size() ? run_[static_cast<size_t>(period)] + period : 0; }

private:
    std::vector<int32_t> hist_;
    std::vector<int32_t> run_;
};

enum class LoopAction : uint8_t {
    None,
    CloseReasoning,  // the caller emits close_token() as the next token instead of sampling one
    Stop,            // the caller ends the response
};

class LoopGuard {
public:
    // answer_tokens: N for the answer, 0 = no guard (1 .. kLoopMinTokens - 1 are raised to kLoopMinTokens);
    // thinking: the response starts inside <think>; the ids of </think> and <tool_call>.
    LoopGuard(int answer_tokens, bool thinking, int32_t id_think_close, int32_t id_tool_open)
        : limit_(answer_tokens <= 0 ? 0 : std::max(answer_tokens, kLoopMinTokens)),
          reasoning_(thinking && id_think_close >= 0),  // without a </think> token there is nothing to close with
          id_think_close_(id_think_close),
          id_tool_open_(id_tool_open) {}

    bool enabled() const { return limit_ > 0; }
    int answer_tokens() const { return limit_; }
    int reasoning_tokens() const { return std::max(limit_ / 4, kLoopMinTokens); }
    int32_t close_token() const { return id_think_close_; }

    // Takes every generated token, in order. The action applies before the token after it is chosen.
    LoopAction push(int32_t token) {
        if (limit_ <= 0) return LoopAction::None;
        if (reasoning_ && (token == id_think_close_ || token == id_tool_open_)) {  // the reasoning is over: the answer starts clean
            reasoning_ = false;
            det_.reset();
            return LoopAction::None;
        }
        det_.push(token);
        const int period = det_.circling(reasoning_ ? reasoning_tokens() : limit_);
        if (period == 0) return LoopAction::None;
        period_ = period;
        covered_ = det_.covered(period);
        if (!reasoning_) return LoopAction::Stop;
        det_.reset();  // the caller's </think> comes next and ends the reasoning part
        return LoopAction::CloseReasoning;
    }

    // The loop that caused the last action: block length and tokens covered by its repeats.
    int period() const { return period_; }
    int covered() const { return covered_; }

private:
    int limit_;
    bool reasoning_;
    int32_t id_think_close_, id_tool_open_;
    LoopDetector det_;
    int period_ = 0, covered_ = 0;
};

}  // namespace tritfabric::srv
