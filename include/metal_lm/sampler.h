#pragma once

#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace metal_lm {

struct SamplingParams {
    float temperature = 0.0f;         // 0.0 = greedy argmax
    uint32_t top_k = 40;              // 0 = disabled
    float top_p = 0.95f;              // 1.0 = disabled
    float repeat_penalty = 1.0f;      // 1.0 = disabled
    uint32_t repeat_last_n = 64;
    uint64_t seed = 42;
};

class Sampler {
public:
    explicit Sampler(SamplingParams params = {});

    uint32_t sample(std::span<const float> logits,
                    std::span<const uint32_t> recent_tokens = {});

    void reset(uint64_t seed);
    const SamplingParams& params() const noexcept { return params_; }

private:
    SamplingParams params_;
    std::mt19937_64 rng_;
    std::vector<std::pair<float, uint32_t>> candidates_;
};

} // namespace metal_lm
