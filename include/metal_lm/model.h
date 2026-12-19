#pragma once

#include "metal_lm/config.h"
#include "metal_lm/safetensors.h"
#include "metal_lm/tensor.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace metal_lm::metal {
class Buffer;
class ComputeEncoder;
class ComputePipeline;
class Device;
class ShaderRegistry;
}

namespace metal_lm {

// Unified linear/embedding weight: dense F16/BF16 or MLX-compatible affine group-quantized
// (U32 packed integers + F16/BF16 per-group scales and biases).
struct QuantLinearWeight {
    TensorView weight;
    TensorView scales;
    TensorView biases;
    uint32_t bits = 0;        // 0 = dense, 4 or 8
    uint32_t group_size = 0;  // 0 = dense, 32/64/128

    bool is_quantized() const noexcept { return bits != 0u; }
    bool valid() const noexcept { return weight.valid(); }
};

// Pre-allocated GPU-private KV cache with head-major layout:
//   K[layer], V[layer]: [num_kv_heads, max_seq_len, head_dim] in model dtype.
class KVCache {
public:
    KVCache(const metal::Device& device, const ModelConfig& config, uint32_t max_seq_len);
    ~KVCache();

    KVCache(const KVCache&) = delete;
    KVCache& operator=(const KVCache&) = delete;
    KVCache(KVCache&&) noexcept;
    KVCache& operator=(KVCache&&) noexcept;

    uint32_t seq_len() const noexcept { return seq_len_; }
    uint32_t max_seq_len() const noexcept { return max_seq_len_; }
    void reset() noexcept { seq_len_ = 0; }
    void truncate(uint32_t new_len) noexcept;
    void advance(uint32_t delta) noexcept { seq_len_ += delta; }

    size_t memory_bytes() const noexcept { return memory_bytes_; }

    const metal::Buffer& k_buffer(uint32_t layer) const;
    const metal::Buffer& v_buffer(uint32_t layer) const;

private:
    struct LayerBuffers;
    std::vector<LayerBuffers> layers_;
    uint32_t max_seq_len_ = 0;
    uint32_t seq_len_ = 0;
    size_t memory_bytes_ = 0;
};

struct ForwardStats {
    uint32_t num_tokens = 0;
    double wall_ms = 0.0;
    double gpu_ms = 0.0;
};

struct ProfileBreakdown {
    double embedding_ms = 0.0;
    double rmsnorm_ms = 0.0;
    double qkv_proj_ms = 0.0;
    double rope_kv_ms = 0.0;
    double attention_ms = 0.0;
    double o_proj_ms = 0.0;
    double residual_add_ms = 0.0;
    double mlp_gate_up_ms = 0.0;
    double swiglu_ms = 0.0;
    double mlp_down_ms = 0.0;
    double lm_head_ms = 0.0;
    double total_gpu_ms = 0.0;
};

// Metal-first decoder-only Transformer execution engine (Qwen2/2.5, Llama 3, Mistral).
class TransformerModel {
public:
    static std::unique_ptr<TransformerModel> load(const metal::Device& device,
                                                  metal::ShaderRegistry& shaders,
                                                  const std::filesystem::path& model_dir);

    ~TransformerModel();
    TransformerModel(const TransformerModel&) = delete;
    TransformerModel& operator=(const TransformerModel&) = delete;

    const ModelConfig& config() const noexcept { return config_; }
    size_t weight_bytes() const noexcept { return weights_.total_mapped_bytes(); }

    KVCache create_kv_cache(uint32_t max_seq_len) const;

    // Runs forward pass for `token_ids` starting at `kv_cache.seq_len()`,
    // updates `kv_cache`, and writes FP32 logits for the last token into `logits()`.
    ForwardStats forward(std::span<const uint32_t> token_ids, KVCache& kv_cache);

    // Convenience overload for single-token decode.
    ForwardStats forward_token(uint32_t token_id, KVCache& kv_cache) {
        return forward(std::span<const uint32_t>(&token_id, 1), kv_cache);
    }

    // Runs one forward pass with per-operator GPU timing (submits per-stage command buffers).
    ProfileBreakdown profile_forward(std::span<const uint32_t> token_ids, KVCache& kv_cache);

    // Valid after forward(). Span of length config().vocab_size.
    std::span<const float> logits() const noexcept;

private:
    struct LayerWeights {
        TensorView input_layernorm;
        QuantLinearWeight q_proj;
        const TensorView* q_bias = nullptr;
        QuantLinearWeight k_proj;
        const TensorView* k_bias = nullptr;
        QuantLinearWeight v_proj;
        const TensorView* v_bias = nullptr;
        QuantLinearWeight o_proj;
        TensorView post_attention_layernorm;
        QuantLinearWeight gate_proj;
        QuantLinearWeight up_proj;
        QuantLinearWeight down_proj;
    };

    struct QuantPipelines {
        const metal::ComputePipeline* embedding = nullptr;
        const metal::ComputePipeline* linear_gemv = nullptr;
        const metal::ComputePipeline* linear_gemv_f32 = nullptr;
        const metal::ComputePipeline* qkv_gemv = nullptr;
        const metal::ComputePipeline* gate_up_swiglu_gemv = nullptr;
        const metal::ComputePipeline* linear_gemm = nullptr;
    };

    struct Pipelines {
        const metal::ComputePipeline* embedding = nullptr;
        const metal::ComputePipeline* rmsnorm = nullptr;
        const metal::ComputePipeline* add_rmsnorm = nullptr;
        const metal::ComputePipeline* rope_kv_append = nullptr;
        const metal::ComputePipeline* attention = nullptr;
        const metal::ComputePipeline* attention_decode_gqa_split = nullptr;
        const metal::ComputePipeline* attention_decode_gqa_reduce = nullptr;
        const metal::ComputePipeline* attention_prefill_tiled = nullptr;
        const metal::ComputePipeline* swiglu = nullptr;
        const metal::ComputePipeline* add_inplace = nullptr;
        const metal::ComputePipeline* linear_gemv = nullptr;
        const metal::ComputePipeline* linear_gemv_f32 = nullptr;
        const metal::ComputePipeline* qkv_gemv = nullptr;
        const metal::ComputePipeline* gate_up_swiglu_gemv = nullptr;
        const metal::ComputePipeline* linear_gemm = nullptr;
        QuantPipelines q4;
        QuantPipelines q8;
    };

    struct Scratchpad;

    TransformerModel(const metal::Device& device,
                     metal::ShaderRegistry& shaders,
                     ModelConfig config,
                     SafetensorsModel weights);

    QuantLinearWeight load_linear_weight(const std::string& prefix,
                                         uint32_t expected_N,
                                         uint32_t expected_K);
    void init_weights();
    void init_pipelines();
    void init_rope_inv_freq();
    void ensure_scratch(uint32_t seq_len);

    void encode_embedding(metal::ComputeEncoder& enc, uint32_t T) const;
    void encode_linear(metal::ComputeEncoder& enc,
                       const metal::Buffer& X_buf,
                       size_t X_off,
                       const QuantLinearWeight& W,
                       const TensorView* bias,
                       const metal::Buffer& Y_buf,
                       uint32_t M,
                       uint32_t N,
                       uint32_t K,
                       bool out_f32) const;
    void encode_qkv_decode(metal::ComputeEncoder& enc,
                           const LayerWeights& lw,
                           uint32_t Q_DIM,
                           uint32_t KV_DIM,
                           uint32_t H) const;
    void encode_gate_up_swiglu_decode(metal::ComputeEncoder& enc,
                                      const LayerWeights& lw,
                                      uint32_t I,
                                      uint32_t H) const;
    void encode_attention(metal::ComputeEncoder& enc,
                          uint32_t layer,
                          uint32_t T,
                          uint32_t pos_offset,
                          const KVCache& kv_cache) const;

    ForwardStats forward_chunk(std::span<const uint32_t> chunk,
                               KVCache& kv_cache,
                               bool compute_logits);

    const metal::Device& device_;
    metal::ShaderRegistry& shaders_;
    ModelConfig config_;
    SafetensorsModel weights_;

    QuantLinearWeight embed_tokens_;
    TensorView final_norm_;
    QuantLinearWeight lm_head_;
    std::vector<LayerWeights> layers_;
    Pipelines pso_;

    std::unique_ptr<metal::Buffer> inv_freq_buf_;
    float rope_mscale_ = 1.0f;
    std::unique_ptr<metal::Buffer> dummy_bias_buf_;
    std::unique_ptr<metal::Buffer> logits_buf_;
    std::unique_ptr<metal::Buffer> attn_partial_o_;
    std::unique_ptr<metal::Buffer> attn_partial_m_;
    std::unique_ptr<metal::Buffer> attn_partial_l_;
    std::unique_ptr<Scratchpad> scratch_;
};

} // namespace metal_lm
