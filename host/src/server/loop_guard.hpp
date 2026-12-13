// TritFabric server — loop guard: notices a response that circles and ends the circling.
//
// A low-bit model that loses the thread tends not to stop: it emits the same block of tokens again and again
// until the token limit (seen through this server: "5974 + 75 = " 69 times in a row, and an 8,192-token response
// that kept the next request waiting for eight minutes). The server holds one sequence, so everything queues
// behind such a response. In agent use it also circles across responses: each response is short and well formed,
// but it is the previous one again, word for word (reasoning and tool call), so the tool result cannot change and
// the agent never moves on.
//
// Detection is exact. Within the current part of the response: its tail is one block of at most kLoopMaxPeriod
// tokens repeated back to back, at least kLoopMinRepeats times and over at least N tokens. Across responses: the
// reasoning has just reproduced kCopyTokens tokens in a row of a previous assistant turn of the same agent task
// (the turns after the user's last message, as the prompt holds them). The logits are never touched: until the
// guard acts, the response is what the sampler produced, and a response that does not circle is unchanged by it.
//
// What the guard does depends on where the response is:
//   reasoning circles              the block is closed: the next token is forced to </think> and the model goes on
//                                  to its answer. N = a quarter of the answer's (closing costs little: the answer is
//                                  still written);
//   reasoning copies a past turn   a note is written into the reasoning ("this is the same step I already took ...
//                                  I will stop here and tell the user ...") and the block is closed: the agent
//                                  reports instead of running the same step again. The note is part of the
//                                  reasoning the client receives;
//   answer or tool call circles    the response ends there with finish_reason "length" (it is incomplete).
// Tried and dropped (2026-12-13, docs/server.md): blocking the token that continues a loop or a copy, and a note
// before the forced </think> of a circling block. Neither helped on the 22 IFEval prompts that loop most; with
// copies, blocking made the model write the note itself over and over and then a counting list up to the limit.
//
// N for the answer is --loop-guard / the request's "loop_guard" (default kLoopAnswerTokens, 0 = off, the copy
// check included). It is deliberately long: text that legitimately repeats (a table of zeros, "print this 100
// times") must fit under it. Not caught: a loop that changes a little every round (a counter), and an answer or
// tool call (outside the reasoning) that repeats a previous turn.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace tritfabric::srv {

inline constexpr int kLoopMaxPeriod = 512;      // longest repeated block that is recognized, in tokens
inline constexpr int kLoopMinRepeats = 4;       // a block counts once it has been written this many times in a row
inline constexpr int kLoopAnswerTokens = 1024;  // default N for the answer
inline constexpr int kLoopMinTokens = 64;       // smallest N accepted (below it ordinary text trips the guard)
inline constexpr int kCopyTokens = 48;          // reasoning tokens copied in a row from a previous turn that count as a copy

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

// Online matcher of the generated tokens against earlier text (the previous turns, -1 between them): push()
// costs O(size of that text). best() is the longest run, ending at the last token, that the text contains.
class CopyMatcher {
public:
    void set(std::vector<int32_t> text) {
        text_ = std::move(text);
        run_.assign(text_.size(), 0);
        best_ = 0;
    }
    bool empty() const { return text_.empty(); }

    void push(int32_t token) {
        best_ = 0;
        for (size_t j = text_.size(); j-- > 0;) {  // descending: run_[j - 1] is still the value before this token
            run_[j] = text_[j] == token ? (j > 0 ? run_[j - 1] : 0) + 1 : 0;
            best_ = std::max(best_, run_[j]);
        }
    }
    int best() const { return best_; }

private:
    std::vector<int32_t> text_;
    std::vector<int32_t> run_;
    int best_ = 0;
};

enum class LoopAction : uint8_t {
    None,
    Inject,  // the caller emits injection() as the next tokens instead of sampling them; it ends with </think>
    Stop,    // the caller ends the response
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

    // The previous assistant turns of this task, as the prompt holds them, -1 between turns, and the note that
    // closes a reasoning block that copies one of them.
    void set_previous_turns(std::vector<int32_t> tokens, std::vector<int32_t> note) {
        copy_.set(std::move(tokens));
        note_copy_ = std::move(note);
    }

    bool enabled() const { return limit_ > 0; }
    int answer_tokens() const { return limit_; }
    int reasoning_tokens() const { return std::max(limit_ / 4, kLoopMinTokens); }
    int32_t close_token() const { return id_think_close_; }

    // Takes every generated token, in order (injected ones included). The action applies before the token after
    // it is chosen; injection() holds the tokens to write.
    LoopAction push(int32_t token) {
        if (limit_ <= 0) return LoopAction::None;
        if (reasoning_ && (token == id_think_close_ || token == id_tool_open_)) {  // the reasoning is over: the answer starts clean
            reasoning_ = false;
            det_.reset();
            pending_ = 0;
            return LoopAction::None;
        }
        if (pending_ > 0) {  // our own note is not judged
            --pending_;
            return LoopAction::None;
        }
        det_.push(token);
        if (reasoning_ && !copy_.empty()) {
            copy_.push(token);
            if (copy_.best() >= kCopyTokens) {  // a step the agent already took: stop it here, the answer reports
                period_ = 0;
                covered_ = copy_.best();
                copy_.set({});
                return close_reasoning(note_copy_);
            }
        }
        const int period = det_.circling(reasoning_ ? reasoning_tokens() : limit_);
        if (period == 0) return LoopAction::None;
        period_ = period;
        covered_ = det_.covered(period);
        if (!reasoning_) return LoopAction::Stop;
        return close_reasoning({});
    }

    const std::vector<int32_t>& injection() const { return inject_; }

    // What caused the last action: a copy of a previous turn (its length in covered()), or a loop of a block of
    // period() tokens whose repeats cover covered() tokens.
    bool copied() const { return period_ == 0; }
    int period() const { return period_; }
    int covered() const { return covered_; }

private:
    LoopAction close_reasoning(const std::vector<int32_t>& note) {
        det_.reset();
        inject_ = note;
        inject_.push_back(id_think_close_);
        pending_ = static_cast<int>(note.size());  // the note is not judged; the </think> after it is taken as itself
        return LoopAction::Inject;
    }

    int limit_;
    bool reasoning_;
    int32_t id_think_close_, id_tool_open_;
    LoopDetector det_;
    CopyMatcher copy_;
    std::vector<int32_t> note_copy_, inject_;
    int pending_ = 0;
    int period_ = 0, covered_ = 0;
};

}  // namespace tritfabric::srv
