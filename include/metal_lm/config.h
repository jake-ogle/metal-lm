#pragma once

#include "metal_lm/types.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace metal_lm {

struct RopeScaling {
    std::string type;  // "", "llama3", "linear", "yarn", etc.
    float factor = 1.0f;
    float low_freq_factor = 1.0f;
    float high_freq_factor = 4.0f;
    float beta_fast = 32.0f;
    float beta_slow = 1.0f;
    float mscale = 0.0f;            // 0 = unset
    float mscale_all_dim = 0.0f;    // 0 = unset
    float attention_factor = 0.0f;  // 0 = unset (computed from mscale/mscale_all_dim for YaRN)
    float llama_4_scaling_beta = 0.0f;
    bool truncate = true;
    uint32_t original_max_position_embeddings = 0;
};

struct QuantizationConfig {
    uint32_t bits = 0;        // 0 = unquantized, 4 or 8
    uint32_t group_size = 64; // 32, 64, or 128

    bool enabled() const noexcept { return bits != 0u; }
};

struct ModelConfig {
    std::string model_type;
    std::string architecture;

    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t num_hidden_layers = 0;
    uint32_t num_attention_heads = 0;
    uint32_t num_key_value_heads = 0;
    uint32_t head_dim = 0;
    uint32_t max_position_embeddings = 0;

    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    RopeScaling rope_scaling;

    bool tie_word_embeddings = false;
    bool attention_bias = false;
    bool qk_norm = false;
    bool is_causal = true;

    DType dtype = DType::BF16;
    QuantizationConfig quantization;

    int32_t bos_token_id = -1;
    std::vector<int32_t> eos_token_ids;
    int32_t mask_token_id = -1;
    int32_t state_end_token_id = -1;

    uint32_t kv_dim() const noexcept { return num_key_value_heads * head_dim; }
    uint32_t q_dim() const noexcept { return num_attention_heads * head_dim; }
    uint32_t gqa_ratio() const noexcept {
        return num_key_value_heads ? (num_attention_heads / num_key_value_heads) : 1;
    }

    static ModelConfig load_from_file(const std::filesystem::path& config_path);
    static ModelConfig load_from_dir(const std::filesystem::path& model_dir);
};

} // namespace metal_lm
