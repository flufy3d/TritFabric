// TritFabric server — token sampling (temperature / top-k / top-p) and its defaults per reasoning effort.
//
// Defaults. The GGUF's general.sampling.* keys (temperature 1.0, top-p 0.95, top-k 20) are the BF16 base model's
// thinking-mode values. The served model is a 1.75 bpw student of that model, and sampling the student's
// distribution at temperature 1 costs accuracy (measured through this server, 40 auto-graded tasks per run:
// docs/server.md, "Sampling"). Requests that do not carry their own values therefore get
//   thinking efforts (low / high / xhigh): kThinkingTemp, top-p and top-k from the GGUF;
//   off:                                   kOffTemp / kOffTopP (the base model card's non-thinking values),
//                                          top-k from the GGUF.
// An operator value (--temp / --top-p / --top-k) replaces the default of every effort; a request's own
// temperature / top_p / top_k win over both.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "chat_template.hpp"
#include "tritfabric/speculative.hpp"

namespace tritfabric::srv {

struct SamplerParams {
    double temp = 1.0;
    double top_p = 0.95;
    int top_k = 20;
};

inline constexpr double kThinkingTemp = 0.6;
inline constexpr double kOffTemp = 0.7;
inline constexpr double kOffTopP = 0.8;

struct SamplingDefaults {
    SamplerParams thinking;  // low / high / xhigh
    SamplerParams off;
    const SamplerParams& of(Effort e) const { return e == Effort::Off ? off : thinking; }
};

// gguf: the model's general.sampling.* values; temp / top_p / top_k: the operator's, < 0 when not given.
inline SamplingDefaults make_sampling_defaults(const SamplerParams& gguf, double temp, double top_p, int top_k) {
    SamplingDefaults d;
    d.thinking.temp = temp >= 0 ? temp : kThinkingTemp;
    d.thinking.top_p = top_p >= 0 ? top_p : gguf.top_p;
    d.thinking.top_k = top_k >= 0 ? top_k : gguf.top_k;
    d.off.temp = temp >= 0 ? temp : kOffTemp;
    d.off.top_p = top_p >= 0 ? top_p : kOffTopP;
    d.off.top_k = d.thinking.top_k;
    return d;
}

// Samples from the model's own distribution: the top_k largest logits, temperature, then the smallest head whose
// mass reaches top_p. temp <= 0 is greedy (the argmax of the row, as the CLI decodes).
class Sampler {
public:
    Sampler(const SamplerParams& p, uint64_t seed) : p_(p), rng_(seed) {}
    int32_t pick(std::span<const float> logits) {
        if (p_.temp <= 0.0) return spec::argmax(logits);
        // the k largest logits (a full-vocabulary request is capped: the tail beyond 4096 tokens has no mass)
        const size_t k = static_cast<size_t>(std::clamp(p_.top_k <= 0 ? 4096 : p_.top_k, 1, 4096));
        cand_.clear();
        float floor_v = -INFINITY;
        const auto cmp = [](const Cand& a, const Cand& b) { return a.logit > b.logit || (a.logit == b.logit && a.id < b.id); };
        for (size_t i = 0; i < logits.size(); ++i) {
            const float v = logits[i];
            if (cand_.size() == k && !(v > floor_v)) continue;
            cand_.push_back(Cand{v, static_cast<int32_t>(i)});
            std::push_heap(cand_.begin(), cand_.end(), cmp);  // min-heap on the logit: the weakest candidate on top
            if (cand_.size() > k) {
                std::pop_heap(cand_.begin(), cand_.end(), cmp);
                cand_.pop_back();
            }
            if (cand_.size() == k) floor_v = cand_.front().logit;
        }
        std::sort(cand_.begin(), cand_.end(), cmp);
        prob_.resize(cand_.size());
        const double top = static_cast<double>(cand_.front().logit);
        double sum = 0;
        for (size_t i = 0; i < cand_.size(); ++i) {
            prob_[i] = std::exp((static_cast<double>(cand_[i].logit) - top) / p_.temp);
            sum += prob_[i];
        }
        size_t n = cand_.size();
        if (p_.top_p > 0.0 && p_.top_p < 1.0) {  // smallest head whose mass reaches top_p
            double cum = 0;
            for (size_t i = 0; i < cand_.size(); ++i) {
                cum += prob_[i];
                if (cum >= p_.top_p * sum) {
                    n = i + 1;
                    break;
                }
            }
            sum = 0;
            for (size_t i = 0; i < n; ++i) sum += prob_[i];
        }
        double r = std::uniform_real_distribution<double>(0.0, sum)(rng_);
        for (size_t i = 0; i < n; ++i) {
            r -= prob_[i];
            if (r < 0) return cand_[i].id;
        }
        return cand_[n - 1].id;
    }

private:
    struct Cand {
        float logit;
        int32_t id;
    };
    SamplerParams p_;
    std::mt19937_64 rng_;
    std::vector<Cand> cand_;
    std::vector<double> prob_;
};

}  // namespace tritfabric::srv
