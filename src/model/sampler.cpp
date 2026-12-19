#include "metal_lm/sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace metal_lm {

Sampler::Sampler(SamplingParams params) : params_(params), rng_(params.seed) {}

void Sampler::reset(uint64_t seed) {
    params_.seed = seed;
    rng_.seed(seed);
}

uint32_t Sampler::sample(std::span<const float> logits,
                         std::span<const uint32_t> recent_tokens) {
    const size_t V = logits.size();
    if (V == 0) return 0;

    // Fast path: greedy argmax with no repetition penalty
    if ((params_.temperature <= 0.0f || params_.top_k == 1u) &&
        params_.repeat_penalty == 1.0f) {
        uint32_t best_id = 0;
        float best_val = logits[0];
        for (size_t i = 1; i < V; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = static_cast<uint32_t>(i);
            }
        }
        return best_id;
    }

    candidates_.resize(V);
    for (size_t i = 0; i < V; ++i) {
        candidates_[i] = {logits[i], static_cast<uint32_t>(i)};
    }

    // Apply repetition penalty to recent window
    if (params_.repeat_penalty != 1.0f && !recent_tokens.empty()) {
        const size_t start = (recent_tokens.size() > params_.repeat_last_n)
                                 ? (recent_tokens.size() - params_.repeat_last_n)
                                 : 0;
        for (size_t i = start; i < recent_tokens.size(); ++i) {
            uint32_t tok = recent_tokens[i];
            if (tok < V) {
                float& val = candidates_[tok].first;
                if (val > 0.0f) val /= params_.repeat_penalty;
                else val *= params_.repeat_penalty;
            }
        }
    }

    if (params_.temperature <= 0.0f || params_.top_k == 1u) {
        auto it = std::max_element(candidates_.begin(), candidates_.end(),
                                   [](const auto& a, const auto& b) { return a.first < b.first; });
        return it->second;
    }

    // Top-K partial sort
    size_t k = V;
    if (params_.top_k > 0 && params_.top_k < V) {
        k = params_.top_k;
        std::nth_element(candidates_.begin(), candidates_.begin() + static_cast<ptrdiff_t>(k),
                         candidates_.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        candidates_.resize(k);
    }

    std::sort(candidates_.begin(), candidates_.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    // Softmax with temperature
    const float inv_temp = 1.0f / params_.temperature;
    const float max_logit = candidates_[0].first;
    float sum = 0.0f;
    for (auto& [val, _] : candidates_) {
        val = std::exp((val - max_logit) * inv_temp);
        sum += val;
    }
    const float inv_sum = 1.0f / sum;
    for (auto& [val, _] : candidates_) {
        val *= inv_sum;
    }

    // Top-P (nucleus) truncation
    size_t keep = candidates_.size();
    if (params_.top_p < 1.0f && params_.top_p > 0.0f) {
        float cum = 0.0f;
        for (size_t i = 0; i < candidates_.size(); ++i) {
            cum += candidates_[i].first;
            if (cum >= params_.top_p) {
                keep = i + 1;
                break;
            }
        }
    }

    float kept_sum = 0.0f;
    for (size_t i = 0; i < keep; ++i) kept_sum += candidates_[i].first;

    std::uniform_real_distribution<float> dist(0.0f, kept_sum);
    float r = dist(rng_);
    float acc = 0.0f;
    for (size_t i = 0; i < keep; ++i) {
        acc += candidates_[i].first;
        if (r <= acc) return candidates_[i].second;
    }
    return candidates_[keep - 1].second;
}

} // namespace metal_lm
