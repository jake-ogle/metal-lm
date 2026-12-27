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

    auto sanitize = [](float x) noexcept -> float {
        return std::isfinite(x) ? x : -std::numeric_limits<float>::infinity();
    };

    const bool has_temp = std::isfinite(params_.temperature) && params_.temperature > 0.0f;
    const bool has_repeat_penalty = std::isfinite(params_.repeat_penalty) &&
                                    params_.repeat_penalty > 0.0f &&
                                    params_.repeat_penalty != 1.0f;

    // Fast path: greedy argmax with no repetition penalty
    if ((!has_temp || params_.top_k == 1u) && !has_repeat_penalty) {
        uint32_t best_id = 0;
        float best_val = sanitize(logits[0]);
        for (size_t i = 1; i < V; ++i) {
            const float v = sanitize(logits[i]);
            if (v > best_val) {
                best_val = v;
                best_id = static_cast<uint32_t>(i);
            }
        }
        return best_id;
    }

    candidates_.resize(V);
    for (size_t i = 0; i < V; ++i) {
        candidates_[i] = {sanitize(logits[i]), static_cast<uint32_t>(i)};
    }

    // Apply repetition penalty once per UNIQUE token in the recent window
    // (Keskar et al. 2019 / HuggingFace / llama.cpp semantics).
    if (has_repeat_penalty && params_.repeat_last_n > 0u && !recent_tokens.empty()) {
        const size_t start = (recent_tokens.size() > params_.repeat_last_n)
                                 ? (recent_tokens.size() - params_.repeat_last_n)
                                 : 0;
        unique_recent_.assign(recent_tokens.begin() + static_cast<ptrdiff_t>(start),
                              recent_tokens.end());
        std::sort(unique_recent_.begin(), unique_recent_.end());
        unique_recent_.erase(std::unique(unique_recent_.begin(), unique_recent_.end()),
                             unique_recent_.end());
        for (uint32_t tok : unique_recent_) {
            if (tok < V) {
                float& val = candidates_[tok].first;
                if (std::isfinite(val)) {
                    if (val > 0.0f) val /= params_.repeat_penalty;
                    else val *= params_.repeat_penalty;
                }
            }
        }
    }

    if (!has_temp || params_.top_k == 1u) {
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

    const float max_logit = candidates_[0].first;
    if (!std::isfinite(max_logit)) {
        return candidates_[0].second;
    }

    // Softmax with temperature
    const float inv_temp = 1.0f / params_.temperature;
    float sum = 0.0f;
    for (auto& [val, _] : candidates_) {
        if (!std::isfinite(val)) {
            val = 0.0f;
        } else {
            val = std::exp((val - max_logit) * inv_temp);
            sum += val;
        }
    }
    if (!(sum > 0.0f) || !std::isfinite(sum)) {
        return candidates_[0].second;
    }
    const float inv_sum = 1.0f / sum;
    for (auto& [val, _] : candidates_) {
        val *= inv_sum;
    }

    size_t keep = candidates_.size();

    // Min-P truncation: drop tokens with prob < min_p * max_prob (always keep top-1)
    if (std::isfinite(params_.min_p) && params_.min_p > 0.0f && params_.min_p < 1.0f) {
        const float threshold = params_.min_p * candidates_[0].first;
        size_t min_p_keep = 1;
        while (min_p_keep < keep && candidates_[min_p_keep].first >= threshold) {
            ++min_p_keep;
        }
        keep = min_p_keep;
    }

    // Top-P (nucleus) truncation
    if (std::isfinite(params_.top_p) && params_.top_p < 1.0f && params_.top_p > 0.0f) {
        float cum = 0.0f;
        for (size_t i = 0; i < keep; ++i) {
            cum += candidates_[i].first;
            if (cum >= params_.top_p) {
                keep = i + 1;
                break;
            }
        }
    }

    float kept_sum = 0.0f;
    for (size_t i = 0; i < keep; ++i) kept_sum += candidates_[i].first;
    if (!(kept_sum > 0.0f) || !std::isfinite(kept_sum)) {
        return candidates_[0].second;
    }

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
