#include "metal_lm/model.h"

#include "metal/metal_context.h"
#include "metal/shader_registry.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace metal_lm {

namespace {

struct EmbedParams {
    uint32_t hidden_size;
    float scale;
};

struct GemvParams {
    uint32_t N;
    uint32_t K;
    uint32_t has_bias;
};

struct QkvGemvParams {
    uint32_t q_dim;
    uint32_t kv_dim;
    uint32_t K;
    uint32_t has_q_bias;
    uint32_t has_k_bias;
    uint32_t has_v_bias;
};

struct GemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t has_bias;
};

struct QuantGemvParams {
    uint32_t N;
    uint32_t K;
    uint32_t group_size;
    uint32_t has_bias;
};

struct QuantQkvGemvParams {
    uint32_t q_dim;
    uint32_t kv_dim;
    uint32_t K;
    uint32_t group_size;
    uint32_t has_q_bias;
    uint32_t has_k_bias;
    uint32_t has_v_bias;
};

struct QuantGemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t group_size;
    uint32_t has_bias;
};

struct QuantEmbedParams {
    uint32_t hidden_size;
    uint32_t group_size;
    float scale;
};

struct RmsNormParams {
    uint32_t rows;
    uint32_t hidden_size;
    float eps;
    float weight_offset;
};

struct HeadRmsNormParams {
    uint32_t seq_len;
    uint32_t num_heads;
    uint32_t head_dim;
    float eps;
    float weight_offset;
};

struct RopeKvParams {
    uint32_t seq_len;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq_len;
    uint32_t pos_offset;
    float rope_mscale;
    float attn_scale_beta;
    uint32_t orig_max_pos;
    uint32_t rotary_dim;
};

struct AttentionParams {
    uint32_t seq_len;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq_len;
    uint32_t pos_offset;
    float scale;
    uint32_t is_causal;
    uint32_t window_size;
    float softcap;
};

struct AttentionSplitParams {
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq_len;
    uint32_t kv_len;
    uint32_t num_splits;
    float scale;
    uint32_t window_size;
    float softcap;
};

struct SoftcapParams {
    uint32_t n;
    float cap;
};

struct MoeRouterParams {
    uint32_t seq_len;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t norm_topk_prob;
};

struct MoeGemvParams {
    uint32_t N;
    uint32_t K;
    uint32_t top_k;
    uint32_t use_gelu;
};

struct QuantMoeGemvParams {
    uint32_t N;
    uint32_t K;
    uint32_t group_size;
    uint32_t top_k;
    uint32_t use_gelu;
};

struct MoeReduceParams {
    uint32_t seq_len;
    uint32_t hidden_size;
    uint32_t top_k;
};

constexpr uint32_t kPrefillChunkSize = 512u;
constexpr uint32_t kMaxAttnSplits = 32u;

inline uint32_t ceil_div(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

size_t checked_mul_size(size_t a, size_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        throw std::overflow_error(std::string("size_t overflow computing ") + what);
    }
    return a * b;
}

// Pick SIMD-group split count for FlashDecoding attention based on kv_len.
inline uint32_t choose_attn_sgs(uint32_t seq_len, uint32_t kv_len, uint32_t head_dim) {
    if (head_dim != 64u && head_dim != 128u && head_dim != 256u) return 1u;
    if (seq_len > 1u) {
        // Prefill already has num_q_heads * seq_len threadgroups
        return (kv_len >= 256u) ? 4u : 2u;
    }
    // Decode: parallelize along kv_len across SIMD-groups inside each threadgroup
    if (kv_len >= 256u) return 8u;
    if (kv_len >= 32u) return 4u;
    return 1u;
}

} // namespace

struct TransformerModel::Scratchpad {
    uint32_t capacity = 0;
    metal::Buffer token_ids;  // Shared: [capacity] u32
    metal::Buffer x;          // Private: [capacity, hidden_size]
    metal::Buffer h;          // Private: [capacity, hidden_size]
    metal::Buffer q;          // Private: [capacity, q_dim]
    metal::Buffer k;          // Private: [capacity, kv_dim]
    metal::Buffer v;          // Private: [capacity, kv_dim]
    metal::Buffer attn_out;   // Private: [capacity, q_dim]
    metal::Buffer proj_out;   // Private: [capacity, hidden_size]
    metal::Buffer gate;       // Private: [capacity, intermediate_size]
    metal::Buffer up;         // Private: [capacity, intermediate_size]
    // Optional MoE scratch buffers (allocated only when config_.is_moe())
    metal::Buffer router_logits;  // Private: [capacity, num_experts]
    metal::Buffer expert_ids;     // Private: [capacity, top_k] u32
    metal::Buffer expert_weights; // Private: [capacity, top_k] f32
    metal::Buffer moe_act;        // Private: [capacity * top_k, moe_intermediate_size]
    metal::Buffer moe_out;        // Private: [capacity * top_k, hidden_size]
};

std::unique_ptr<TransformerModel> TransformerModel::load(const metal::Device& device,
                                                         metal::ShaderRegistry& shaders,
                                                         const std::filesystem::path& model_dir) {
    auto cfg = ModelConfig::load_from_dir(model_dir);
    auto sf = SafetensorsModel::load_from_dir(device, model_dir);
    return std::unique_ptr<TransformerModel>(
        new TransformerModel(device, shaders, std::move(cfg), std::move(sf)));
}

TransformerModel::TransformerModel(const metal::Device& device,
                                   metal::ShaderRegistry& shaders,
                                   ModelConfig config,
                                   SafetensorsModel weights)
    : device_(device),
      shaders_(shaders),
      config_(std::move(config)),
      weights_(std::move(weights)) {
    init_weights();
    init_pipelines();
    init_rope_inv_freq();

    dummy_bias_buf_ =
        std::make_unique<metal::Buffer>(device_.create_buffer(16, metal::StorageMode::Private));
    logits_buf_ = std::make_unique<metal::Buffer>(
        device_.create_buffer(static_cast<size_t>(config_.vocab_size) * sizeof(float),
                              metal::StorageMode::Shared));
    const size_t split_slots = static_cast<size_t>(config_.num_attention_heads) * kMaxAttnSplits;
    attn_partial_o_ = std::make_unique<metal::Buffer>(
        device_.create_buffer(split_slots * config_.head_dim * sizeof(float),
                              metal::StorageMode::Private));
    attn_partial_m_ = std::make_unique<metal::Buffer>(
        device_.create_buffer(split_slots * sizeof(float), metal::StorageMode::Private));
    attn_partial_l_ = std::make_unique<metal::Buffer>(
        device_.create_buffer(split_slots * sizeof(float), metal::StorageMode::Private));
    scratch_ = std::make_unique<Scratchpad>();
    ensure_scratch(1);
}

TransformerModel::~TransformerModel() = default;

QuantLinearWeight TransformerModel::load_linear_weight(const std::string& prefix,
                                                       uint32_t expected_N,
                                                       uint32_t expected_K) {
    if (expected_N == 0u || expected_K == 0u) {
        throw std::runtime_error("Expected linear dimensions must be > 0 for " + prefix);
    }
    QuantLinearWeight qw;
    qw.weight = weights_.get(prefix + ".weight");

    const TensorView* sc = weights_.try_get(prefix + ".scales");
    const TensorView* bi = weights_.try_get(prefix + ".biases");
    if (sc && bi && qw.weight.dtype == DType::U32) {
        if (qw.weight.ndim() != 2 || sc->ndim() != 2 || bi->ndim() != 2) {
            throw std::runtime_error("Quantized tensor must be 2D: " + prefix);
        }
        if (sc->dtype != config_.dtype || bi->dtype != config_.dtype) {
            throw std::runtime_error("Quantized scales/biases dtype mismatch for " + prefix);
        }
        if (qw.weight.dim(0) != static_cast<int64_t>(expected_N) ||
            sc->dim(0) != static_cast<int64_t>(expected_N) ||
            bi->dim(0) != static_cast<int64_t>(expected_N)) {
            throw std::runtime_error("Quantized tensor row count mismatch for " + prefix);
        }
        const int64_t packed_K_i = qw.weight.dim(1);
        const int64_t num_groups_i = sc->dim(1);
        if (packed_K_i <= 0 || num_groups_i <= 0 ||
            packed_K_i > static_cast<int64_t>(expected_K) ||
            num_groups_i > static_cast<int64_t>(expected_K) ||
            bi->dim(1) != num_groups_i) {
            throw std::runtime_error("Invalid quantized shape for " + prefix);
        }
        const uint32_t packed_K = static_cast<uint32_t>(packed_K_i);
        const uint32_t num_groups = static_cast<uint32_t>(num_groups_i);
        if ((expected_K % packed_K) != 0u || (expected_K % num_groups) != 0u) {
            throw std::runtime_error("Invalid quantized shape for " + prefix);
        }
        const uint32_t pack_factor = expected_K / packed_K;
        if (pack_factor != 8u && pack_factor != 4u) {
            throw std::runtime_error("Unsupported quantized packing factor (" +
                                     std::to_string(pack_factor) + ") for " + prefix);
        }
        const uint32_t bits = 32u / pack_factor;
        const uint32_t group_size = expected_K / num_groups;
        if (group_size != 32u && group_size != 64u && group_size != 128u) {
            throw std::runtime_error("Unsupported quantization group_size (" +
                                     std::to_string(group_size) + ") for " + prefix);
        }

        qw.scales = *sc;
        qw.biases = *bi;
        qw.bits = bits;
        qw.group_size = group_size;

        if (!config_.quantization.enabled()) {
            config_.quantization.bits = bits;
            config_.quantization.group_size = group_size;
        }
        return qw;
    }

    if (qw.weight.dtype != config_.dtype) {
        throw std::runtime_error("Weight dtype mismatch for '" + prefix + ".weight' (got " +
                                 std::string(dtype_name(qw.weight.dtype)) + ", expected " +
                                 std::string(dtype_name(config_.dtype)) + ")");
    }
    if (qw.weight.ndim() != 2 ||
        qw.weight.dim(0) != static_cast<int64_t>(expected_N) ||
        qw.weight.dim(1) != static_cast<int64_t>(expected_K)) {
        throw std::runtime_error("Dense weight shape mismatch for '" + prefix + ".weight'");
    }
    return qw;
}

QuantLinearWeight TransformerModel::slice_linear_rows(const QuantLinearWeight& src,
                                                      uint32_t row_offset,
                                                      uint32_t row_count,
                                                      uint32_t K) const {
    if (src.weight.ndim() != 2 || src.weight.dim(0) < 0 ||
        static_cast<uint64_t>(row_offset) + row_count > static_cast<uint64_t>(src.weight.dim(0))) {
        throw std::out_of_range("slice_linear_rows range exceeds source tensor rows");
    }
    auto slice_view = [&](const TensorView& tv, size_t cols) -> TensorView {
        TensorView out = tv;
        const size_t elem_b = dtype_size(tv.dtype);
        out.shape = {static_cast<int64_t>(row_count), static_cast<int64_t>(cols)};
        const size_t off_delta = checked_mul_size(checked_mul_size(row_offset, cols, "slice offset"),
                                                  elem_b, "slice offset");
        out.byte_offset = tv.byte_offset + off_delta;
        out.byte_size = checked_mul_size(checked_mul_size(row_count, cols, "slice size"),
                                         elem_b, "slice size");
        return out;
    };

    QuantLinearWeight out;
    out.bits = src.bits;
    out.group_size = src.group_size;
    if (src.is_quantized()) {
        const uint32_t pack = 32u / src.bits;
        if ((K % pack) != 0u || (K % src.group_size) != 0u) {
            throw std::runtime_error("slice_linear_rows K not divisible by pack/group_size");
        }
        out.weight = slice_view(src.weight, K / pack);
        out.scales = slice_view(src.scales, K / src.group_size);
        out.biases = slice_view(src.biases, K / src.group_size);
    } else {
        out.weight = slice_view(src.weight, K);
    }
    return out;
}

QuantLinearWeight TransformerModel::load_stacked_moe_weight(const std::string& switch_prefix,
                                                            const std::string& experts_prefix,
                                                            const std::string& proj_name,
                                                            uint32_t E,
                                                            uint32_t expected_N,
                                                            uint32_t expected_K) {
    if (E == 0u || expected_N == 0u || expected_K == 0u) {
        throw std::runtime_error("Invalid zero MoE weight dimensions for " + switch_prefix);
    }
    // 1. Prefer MLX stacked 3D layout: `...switch_mlp.<proj>.{weight,scales,biases}`
    const std::string sw = switch_prefix + "." + proj_name;
    if (const TensorView* w3 = weights_.try_get(sw + ".weight")) {
        QuantLinearWeight qw;
        qw.weight = *w3;
        if (w3->ndim() != 3 ||
            w3->dim(0) != static_cast<int64_t>(E) ||
            w3->dim(1) != static_cast<int64_t>(expected_N)) {
            throw std::runtime_error("Invalid 3D stacked MoE tensor shape: " + sw + ".weight");
        }
        const TensorView* sc = weights_.try_get(sw + ".scales");
        const TensorView* bi = weights_.try_get(sw + ".biases");
        if (sc && bi && w3->dtype == DType::U32) {
            if (sc->ndim() != 3 || bi->ndim() != 3 ||
                sc->dtype != config_.dtype || bi->dtype != config_.dtype ||
                sc->dim(0) != static_cast<int64_t>(E) ||
                bi->dim(0) != static_cast<int64_t>(E) ||
                sc->dim(1) != static_cast<int64_t>(expected_N) ||
                bi->dim(1) != static_cast<int64_t>(expected_N) ||
                sc->dim(2) != bi->dim(2)) {
                throw std::runtime_error("Invalid 3D quantized MoE scales/biases for " + sw);
            }
            const int64_t packed_K_i = w3->dim(2);
            const int64_t num_groups_i = sc->dim(2);
            if (packed_K_i <= 0 || num_groups_i <= 0 ||
                packed_K_i > static_cast<int64_t>(expected_K) ||
                num_groups_i > static_cast<int64_t>(expected_K)) {
                throw std::runtime_error("Invalid quantized MoE packing dimensions for " + sw);
            }
            const uint32_t packed_K = static_cast<uint32_t>(packed_K_i);
            const uint32_t num_groups = static_cast<uint32_t>(num_groups_i);
            if ((expected_K % packed_K) != 0u || (expected_K % num_groups) != 0u) {
                throw std::runtime_error("Invalid quantized MoE divisibility for " + sw);
            }
            const uint32_t pack_factor = expected_K / packed_K;
            if (pack_factor != 4u && pack_factor != 8u) {
                throw std::runtime_error("Unsupported quantized MoE pack_factor for " + sw);
            }
            const uint32_t bits = 32u / pack_factor;
            const uint32_t group_size = expected_K / num_groups;
            if (group_size != 32u && group_size != 64u && group_size != 128u) {
                throw std::runtime_error("Unsupported quantized MoE group_size for " + sw);
            }
            qw.scales = *sc;
            qw.biases = *bi;
            qw.bits = bits;
            qw.group_size = group_size;
            if (!config_.quantization.enabled()) {
                config_.quantization.bits = bits;
                config_.quantization.group_size = group_size;
            }
            return qw;
        }
        if (w3->dtype != config_.dtype || w3->dim(2) != static_cast<int64_t>(expected_K)) {
            throw std::runtime_error("Dense 3D stacked MoE mismatch for " + sw);
        }
        return qw;
    }

    // 2. Fallback: HF per-expert 2D tensors (`...experts.<e>.<proj>.weight`), stacked contiguously
    auto load_one = [&](uint32_t e) {
        return load_linear_weight(experts_prefix + "." + std::to_string(e) + "." + proj_name,
                                  expected_N, expected_K);
    };
    QuantLinearWeight first = load_one(0u);
    auto stack_views = [&](auto&& getter, DType dt, const std::vector<int64_t>& shape3) -> TensorView {
        const size_t per_bytes = getter(first).byte_size;
        const size_t total_bytes = checked_mul_size(per_bytes, E, "stacked MoE expert buffer");
        auto buf = std::make_unique<metal::Buffer>(
            device_.create_buffer(total_bytes, metal::StorageMode::Shared));
        uint8_t* dst = static_cast<uint8_t*>(buf->data());
        for (uint32_t e = 0; e < E; ++e) {
            QuantLinearWeight cur = (e == 0u) ? first : load_one(e);
            const TensorView& tv = getter(cur);
            if (tv.byte_size != per_bytes || tv.dtype != dt) {
                throw std::runtime_error("Inconsistent MoE expert tensor size/dtype at expert " +
                                         std::to_string(e));
            }
            const uint8_t* src_bytes = tv.host_bytes();
            if (!src_bytes) {
                throw std::runtime_error("MoE expert tensor is not host-accessible at expert " +
                                         std::to_string(e));
            }
            std::memcpy(dst + static_cast<size_t>(e) * per_bytes, src_bytes, per_bytes);
        }
        TensorView out;
        out.buffer = buf.get();
        out.byte_offset = 0;
        out.byte_size = total_bytes;
        out.dtype = dt;
        out.shape = shape3;
        owned_weight_bufs_.push_back(std::move(buf));
        return out;
    };

    QuantLinearWeight stacked;
    stacked.bits = first.bits;
    stacked.group_size = first.group_size;
    if (first.is_quantized()) {
        const int64_t packed_K = first.weight.dim(1);
        const int64_t num_groups = first.scales.dim(1);
        stacked.weight = stack_views([](const QuantLinearWeight& q) -> const TensorView& { return q.weight; },
                                     DType::U32, {static_cast<int64_t>(E), expected_N, packed_K});
        stacked.scales = stack_views([](const QuantLinearWeight& q) -> const TensorView& { return q.scales; },
                                     config_.dtype, {static_cast<int64_t>(E), expected_N, num_groups});
        stacked.biases = stack_views([](const QuantLinearWeight& q) -> const TensorView& { return q.biases; },
                                     config_.dtype, {static_cast<int64_t>(E), expected_N, num_groups});
    } else {
        stacked.weight = stack_views([](const QuantLinearWeight& q) -> const TensorView& { return q.weight; },
                                     config_.dtype, {static_cast<int64_t>(E), expected_N, expected_K});
    }
    return stacked;
}

void TransformerModel::init_weights() {
    // Support both standard `model.` and Gemma 3 multimodal `language_model.model.` prefixes.
    const std::string m_pfx =
        weights_.has("language_model.model.norm.weight") ? "language_model.model." : "model.";
    const std::string lm_head_pfx =
        weights_.has("language_model.lm_head.weight") ? "language_model.lm_head" : "lm_head";

    // 1D RMSNorm weights are always dense F16/BF16, making them the authoritative
    // activation/compute dtype even when embeddings and projections are quantized.
    final_norm_ = weights_.get(m_pfx + "norm.weight");
    if (final_norm_.dtype == DType::F16 || final_norm_.dtype == DType::BF16) {
        config_.dtype = final_norm_.dtype;
    } else {
        throw std::runtime_error("Only F16 and BF16 model weights are supported (got " +
                                 std::string(dtype_name(final_norm_.dtype)) + ")");
    }

    embed_tokens_ = load_linear_weight(m_pfx + "embed_tokens", config_.vocab_size, config_.hidden_size);

    if (weights_.has(lm_head_pfx + ".weight")) {
        lm_head_ = load_linear_weight(lm_head_pfx, config_.vocab_size, config_.hidden_size);
    } else if (config_.tie_word_embeddings) {
        lm_head_ = embed_tokens_;
    } else {
        throw std::runtime_error("Missing lm_head.weight and tie_word_embeddings is false");
    }

    const uint32_t H = config_.hidden_size;
    const uint32_t I = config_.intermediate_size;
    const uint32_t Q_DIM = config_.q_dim();
    const uint32_t KV_DIM = config_.kv_dim();

    auto check_1d = [&](const TensorView* tv, uint32_t expected_len, const char* what) {
        if (!tv) return;
        if (tv->ndim() != 1 || tv->dim(0) != static_cast<int64_t>(expected_len) ||
            tv->dtype != config_.dtype) {
            throw std::runtime_error(std::string("Invalid 1D tensor shape/dtype for ") + what);
        }
    };
    check_1d(&final_norm_, H, "final_norm");

    layers_.resize(config_.num_hidden_layers);
    for (uint32_t l = 0; l < config_.num_hidden_layers; ++l) {
        const std::string p = m_pfx + "layers." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.input_layernorm = weights_.get(p + "input_layernorm.weight");
        check_1d(&lw.input_layernorm, H, "input_layernorm");

        // Support both split q/k/v_proj and Phi-3/Phi-4 fused qkv_proj (zero-copy row slices).
        if (weights_.has(p + "self_attn.q_proj.weight")) {
            lw.q_proj = load_linear_weight(p + "self_attn.q_proj", Q_DIM, H);
            lw.q_bias = weights_.try_get(p + "self_attn.q_proj.bias");
            lw.k_proj = load_linear_weight(p + "self_attn.k_proj", KV_DIM, H);
            lw.k_bias = weights_.try_get(p + "self_attn.k_proj.bias");
            lw.v_proj = load_linear_weight(p + "self_attn.v_proj", KV_DIM, H);
            lw.v_bias = weights_.try_get(p + "self_attn.v_proj.bias");
            check_1d(lw.q_bias, Q_DIM, "q_bias");
            check_1d(lw.k_bias, KV_DIM, "k_bias");
            check_1d(lw.v_bias, KV_DIM, "v_bias");
        } else if (weights_.has(p + "self_attn.qkv_proj.weight")) {
            QuantLinearWeight fused_qkv =
                load_linear_weight(p + "self_attn.qkv_proj", Q_DIM + 2u * KV_DIM, H);
            lw.q_proj = slice_linear_rows(fused_qkv, 0u, Q_DIM, H);
            lw.k_proj = slice_linear_rows(fused_qkv, Q_DIM, KV_DIM, H);
            lw.v_proj = slice_linear_rows(fused_qkv, Q_DIM + KV_DIM, KV_DIM, H);
        } else {
            throw std::runtime_error("Missing self_attn q/k/v_proj or qkv_proj for layer " +
                                     std::to_string(l));
        }

        lw.q_norm = weights_.try_get(p + "self_attn.q_norm.weight");
        lw.k_norm = weights_.try_get(p + "self_attn.k_norm.weight");
        if (config_.qk_norm && (!lw.q_norm || !lw.k_norm)) {
            throw std::runtime_error("Missing QK-norm weights for layer " + std::to_string(l));
        }
        if (lw.q_norm || lw.k_norm) {
            if (!lw.q_norm || !lw.k_norm) {
                throw std::runtime_error("Incomplete QK-norm weights for layer " + std::to_string(l));
            }
            if (lw.q_norm->dtype != config_.dtype || lw.k_norm->dtype != config_.dtype) {
                throw std::runtime_error("QK-norm dtype mismatch for layer " + std::to_string(l));
            }
            if (lw.q_norm->ndim() != 1 || lw.k_norm->ndim() != 1 ||
                static_cast<uint32_t>(lw.q_norm->dim(0)) != config_.head_dim ||
                static_cast<uint32_t>(lw.k_norm->dim(0)) != config_.head_dim) {
                throw std::runtime_error("QK-norm shape mismatch for layer " + std::to_string(l));
            }
            config_.qk_norm = true;
        }

        lw.o_proj = load_linear_weight(p + "self_attn.o_proj", H, Q_DIM);
        lw.o_bias = weights_.try_get(p + "self_attn.o_proj.bias");
        check_1d(lw.o_bias, H, "o_bias");
        lw.post_attention_layernorm = weights_.get(p + "post_attention_layernorm.weight");
        check_1d(&lw.post_attention_layernorm, H, "post_attention_layernorm");
        lw.pre_feedforward_layernorm = weights_.try_get(p + "pre_feedforward_layernorm.weight");
        lw.post_feedforward_layernorm = weights_.try_get(p + "post_feedforward_layernorm.weight");
        check_1d(lw.pre_feedforward_layernorm, H, "pre_feedforward_layernorm");
        check_1d(lw.post_feedforward_layernorm, H, "post_feedforward_layernorm");
        if (lw.pre_feedforward_layernorm && lw.post_feedforward_layernorm) {
            config_.has_post_norm = true;
        } else if (config_.has_post_norm) {
            throw std::runtime_error("Missing pre/post_feedforward_layernorm for layer " +
                                     std::to_string(l));
        }

        if (config_.is_moe_layer(l)) {
            lw.is_moe = true;
            const uint32_t E = config_.num_experts;
            const uint32_t MI = config_.moe_intermediate_size;
            const bool is_mixtral_names = weights_.has(p + "block_sparse_moe.gate.weight");
            const std::string moe_root = is_mixtral_names ? (p + "block_sparse_moe") : (p + "mlp");
            lw.moe_router = load_linear_weight(moe_root + ".gate", E, H);

            const std::string sw_pfx = moe_root + ".switch_mlp";
            const std::string exp_pfx = moe_root + ".experts";
            if (is_mixtral_names && !weights_.has(sw_pfx + ".gate_proj.weight") &&
                weights_.has(exp_pfx + ".0.w1.weight")) {
                lw.moe_gate_proj = load_stacked_moe_weight(sw_pfx, exp_pfx, "w1", E, MI, H);
                lw.moe_up_proj   = load_stacked_moe_weight(sw_pfx, exp_pfx, "w3", E, MI, H);
                lw.moe_down_proj = load_stacked_moe_weight(sw_pfx, exp_pfx, "w2", E, H, MI);
            } else {
                lw.moe_gate_proj = load_stacked_moe_weight(sw_pfx, exp_pfx, "gate_proj", E, MI, H);
                lw.moe_up_proj   = load_stacked_moe_weight(sw_pfx, exp_pfx, "up_proj", E, MI, H);
                lw.moe_down_proj = load_stacked_moe_weight(sw_pfx, exp_pfx, "down_proj", E, H, MI);
            }
        } else {
            if (weights_.has(p + "mlp.gate_proj.weight")) {
                lw.gate_proj = load_linear_weight(p + "mlp.gate_proj", I, H);
                lw.up_proj = load_linear_weight(p + "mlp.up_proj", I, H);
            } else if (weights_.has(p + "mlp.gate_up_proj.weight")) {
                // Phi-3 / Phi-4 fused gate_up_proj -> zero-copy row slices
                QuantLinearWeight fused_gu = load_linear_weight(p + "mlp.gate_up_proj", 2u * I, H);
                lw.gate_proj = slice_linear_rows(fused_gu, 0u, I, H);
                lw.up_proj = slice_linear_rows(fused_gu, I, I, H);
            } else {
                throw std::runtime_error("Missing mlp gate_proj/up_proj or gate_up_proj for layer " +
                                         std::to_string(l));
            }
            lw.down_proj = load_linear_weight(p + "mlp.down_proj", H, I);
            lw.down_bias = weights_.try_get(p + "mlp.down_proj.bias");
            check_1d(lw.down_bias, H, "down_bias");
        }
    }
}

void TransformerModel::init_pipelines() {
    const std::string suf = (config_.dtype == DType::BF16) ? "_bf16" : "_f16";
    const char* file = "transformer.metal";

    pso_.embedding = &shaders_.get_pipeline(file, "embedding" + suf);
    pso_.rmsnorm = &shaders_.get_pipeline(file, "rmsnorm" + suf);
    pso_.add_rmsnorm = &shaders_.get_pipeline(file, "add_rmsnorm" + suf);
    pso_.head_rmsnorm = &shaders_.get_pipeline(file, "head_rmsnorm" + suf);
    pso_.rope_kv_append = &shaders_.get_pipeline(file, "rope_kv_append" + suf);
    pso_.attention = &shaders_.get_pipeline(file, "attention" + suf);
    pso_.attention_decode_gqa_split =
        &shaders_.get_pipeline(file, "attention_decode_gqa_split" + suf);
    pso_.attention_decode_gqa_reduce =
        &shaders_.get_pipeline(file, "attention_decode_gqa_reduce" + suf);
    pso_.attention_prefill_tiled =
        &shaders_.get_pipeline(file, "attention_prefill_tiled" + suf);
    pso_.swiglu = &shaders_.get_pipeline(file, "swiglu" + suf);
    pso_.geglu = &shaders_.get_pipeline(file, "geglu" + suf);
    pso_.softcap_f32 = &shaders_.get_pipeline(file, "softcap_f32");
    pso_.add_inplace = &shaders_.get_pipeline(file, "add_inplace" + suf);
    pso_.linear_gemv = &shaders_.get_pipeline(file, "linear_gemv" + suf);
    pso_.linear_gemv_f32 = &shaders_.get_pipeline(file, "linear_gemv" + suf + "_to_f32");
    pso_.qkv_gemv = &shaders_.get_pipeline(file, "qkv_gemv" + suf);
    pso_.gate_up_swiglu_gemv = &shaders_.get_pipeline(file, "gate_up_swiglu_gemv" + suf);
    pso_.gate_up_geglu_gemv = &shaders_.get_pipeline(file, "gate_up_geglu_gemv" + suf);
    pso_.linear_gemm = &shaders_.get_pipeline(file, "linear_gemm" + suf);
    if (config_.is_moe()) {
        pso_.moe_router_topk = &shaders_.get_pipeline(file, "moe_router_topk" + suf);
        pso_.moe_gate_up_act_gemv = &shaders_.get_pipeline(file, "moe_gate_up_act_gemv" + suf);
        pso_.moe_down_gemv = &shaders_.get_pipeline(file, "moe_down_gemv" + suf);
        pso_.moe_weighted_reduce = &shaders_.get_pipeline(file, "moe_weighted_reduce" + suf);
    }

    bool has_q4 = false;
    bool has_q8 = false;
    auto mark = [&](const QuantLinearWeight& w) {
        if (w.bits == 4u) has_q4 = true;
        else if (w.bits == 8u) has_q8 = true;
    };
    mark(embed_tokens_);
    mark(lm_head_);
    for (const auto& lw : layers_) {
        mark(lw.q_proj);
        mark(lw.k_proj);
        mark(lw.v_proj);
        mark(lw.o_proj);
        mark(lw.gate_proj);
        mark(lw.up_proj);
        mark(lw.down_proj);
        mark(lw.moe_router);
        mark(lw.moe_gate_proj);
        mark(lw.moe_up_proj);
        mark(lw.moe_down_proj);
    }

    auto load_quant_set = [&](QuantPipelines& qp, const std::string& qtag) {
        const char* qfile = "quant.metal";
        qp.embedding = &shaders_.get_pipeline(qfile, "qembedding_" + qtag + suf);
        qp.linear_gemv = &shaders_.get_pipeline(qfile, "qlinear_gemv_" + qtag + suf);
        qp.linear_gemv_f32 = &shaders_.get_pipeline(qfile, "qlinear_gemv_" + qtag + suf + "_to_f32");
        qp.qkv_gemv = &shaders_.get_pipeline(qfile, "qqkv_gemv_" + qtag + suf);
        qp.gate_up_swiglu_gemv = &shaders_.get_pipeline(qfile, "qgate_up_swiglu_gemv_" + qtag + suf);
        qp.gate_up_geglu_gemv = &shaders_.get_pipeline(qfile, "qgate_up_geglu_gemv_" + qtag + suf);
        qp.linear_gemm = &shaders_.get_pipeline(qfile, "qlinear_gemm_" + qtag + suf);
        if (config_.is_moe()) {
            qp.moe_gate_up_act_gemv =
                &shaders_.get_pipeline(qfile, "qmoe_gate_up_act_gemv_" + qtag + suf);
            qp.moe_down_gemv = &shaders_.get_pipeline(qfile, "qmoe_down_gemv_" + qtag + suf);
        }
    };

    if (has_q4) load_quant_set(pso_.q4, "q4");
    if (has_q8) load_quant_set(pso_.q8, "q8");
}

void TransformerModel::init_rope_inv_freq() {
    const uint32_t rot_dim = config_.effective_rotary_dim();
    const uint32_t half_dim = rot_dim / 2u;
    inv_freq_buf_ = std::make_unique<metal::Buffer>(
        device_.create_buffer(static_cast<size_t>(half_dim) * sizeof(float),
                              metal::StorageMode::Shared));
    float* out = inv_freq_buf_->data_as<float>();
    rope_mscale_ = 1.0f;

    const double theta = static_cast<double>(config_.rope_theta);
    const double dim = static_cast<double>(rot_dim);
    const std::string& rope_type = config_.rope_scaling.type;
    const double factor = static_cast<double>(config_.rope_scaling.factor);

    // Optional Gemma 3 local sliding-window RoPE frequencies (unscaled local base theta)
    if (config_.rope_local_base_freq > 0.0f) {
        inv_freq_local_buf_ = std::make_unique<metal::Buffer>(
            device_.create_buffer(static_cast<size_t>(half_dim) * sizeof(float),
                                  metal::StorageMode::Shared));
        float* local_out = inv_freq_local_buf_->data_as<float>();
        const double local_theta = static_cast<double>(config_.rope_local_base_freq);
        for (uint32_t i = 0; i < half_dim; ++i) {
            local_out[i] = static_cast<float>(
                1.0 / std::pow(local_theta, (2.0 * static_cast<double>(i)) / dim));
        }
    }

    if (rope_type == "yarn") {
        if (!(factor > 0.0) || !std::isfinite(factor)) {
            throw std::runtime_error("YaRN rope_scaling requires finite factor > 0");
        }
        if (!(theta > 1.0) || !std::isfinite(theta)) {
            throw std::runtime_error("YaRN rope_scaling requires finite rope_theta > 1");
        }
        auto get_mscale = [](double scale, double mscale) -> double {
            if (scale <= 1.0) return 1.0;
            return 0.1 * mscale * std::log(scale) + 1.0;
        };

        if (config_.rope_scaling.attention_factor > 0.0f) {
            rope_mscale_ = config_.rope_scaling.attention_factor;
        } else if (config_.rope_scaling.mscale > 0.0f &&
                   config_.rope_scaling.mscale_all_dim > 0.0f) {
            const double denom =
                get_mscale(factor, static_cast<double>(config_.rope_scaling.mscale_all_dim));
            if (!(denom > 0.0) || !std::isfinite(denom)) {
                throw std::runtime_error("YaRN rope_scaling produced invalid mscale denominator");
            }
            rope_mscale_ = static_cast<float>(
                get_mscale(factor, static_cast<double>(config_.rope_scaling.mscale)) / denom);
        } else {
            rope_mscale_ = static_cast<float>(get_mscale(factor, 1.0));
        }

        double orig_ctx = static_cast<double>(config_.rope_scaling.original_max_position_embeddings);
        if (orig_ctx <= 0.0) {
            orig_ctx = static_cast<double>(config_.max_position_embeddings) / factor;
        }
        if (!(orig_ctx > 0.0) || !std::isfinite(orig_ctx)) {
            throw std::runtime_error("YaRN rope_scaling requires positive original_max_position_embeddings");
        }
        const double beta_fast = static_cast<double>(config_.rope_scaling.beta_fast);
        const double beta_slow = static_cast<double>(config_.rope_scaling.beta_slow);
        if (!(beta_fast > 0.0) || !(beta_slow > 0.0)) {
            throw std::runtime_error("YaRN rope_scaling requires beta_fast and beta_slow > 0");
        }

        auto find_correction_dim = [&](double num_rotations) -> double {
            return (dim * std::log(orig_ctx / (num_rotations * 2.0 * M_PI))) /
                   (2.0 * std::log(theta));
        };
        double low = find_correction_dim(beta_fast);
        double high = find_correction_dim(beta_slow);
        if (config_.rope_scaling.truncate) {
            low = std::floor(low);
            high = std::ceil(high);
        }
        low = std::max(low, 0.0);
        high = std::min(high, dim - 1.0);
        if (low == high) {
            high += 0.001;
        }

        for (uint32_t i = 0; i < half_dim; ++i) {
            const double pos_freq = std::pow(theta, (2.0 * static_cast<double>(i)) / dim);
            const double inv_freq_extrap = 1.0 / pos_freq;
            const double inv_freq_interp = 1.0 / (factor * pos_freq);
            const double ramp = std::clamp((static_cast<double>(i) - low) / (high - low), 0.0, 1.0);
            const double extrap_factor = 1.0 - ramp;
            const double freq =
                inv_freq_interp * (1.0 - extrap_factor) + inv_freq_extrap * extrap_factor;
            if (!std::isfinite(freq)) {
                throw std::runtime_error("YaRN RoPE produced non-finite frequency");
            }
            out[i] = static_cast<float>(freq);
        }
        return;
    }

    const bool is_llama3 = (rope_type == "llama3");
    const bool is_linear = (rope_type == "linear");

    for (uint32_t i = 0; i < half_dim; ++i) {
        double freq = 1.0 / std::pow(theta, (2.0 * static_cast<double>(i)) / dim);
        if (is_linear && factor > 0.0) {
            freq /= factor;
        } else if (is_llama3 && config_.rope_scaling.original_max_position_embeddings > 0 &&
                   factor > 0.0) {
            const double orig_ctx =
                static_cast<double>(config_.rope_scaling.original_max_position_embeddings);
            const double low_f = static_cast<double>(config_.rope_scaling.low_freq_factor);
            const double high_f = static_cast<double>(config_.rope_scaling.high_freq_factor);
            if (!(low_f > 0.0) || !(high_f > low_f)) {
                throw std::runtime_error("Invalid llama3 RoPE low_freq_factor/high_freq_factor");
            }
            const double wavelen = 2.0 * M_PI / freq;
            const double low_wavelen = orig_ctx / low_f;
            const double high_wavelen = orig_ctx / high_f;
            if (wavelen > low_wavelen) {
                freq /= factor;
            } else if (wavelen >= high_wavelen) {
                const double smooth =
                    (orig_ctx / wavelen - low_f) / (high_f - low_f);
                freq = (1.0 - smooth) * (freq / factor) + smooth * freq;
            }
        }
        out[i] = static_cast<float>(freq);
    }
}

void TransformerModel::ensure_scratch(uint32_t seq_len) {
    if (seq_len <= scratch_->capacity) return;

    const uint32_t cap = std::max(seq_len, std::min(kPrefillChunkSize, seq_len));
    const size_t eb = dtype_size(config_.dtype);

    auto alloc_2d = [&](size_t rows, size_t cols, size_t elem_b, const char* what) {
        const size_t bytes = checked_mul_size(checked_mul_size(rows, cols, what), elem_b, what);
        return device_.create_buffer(bytes, metal::StorageMode::Private);
    };

    scratch_->capacity = cap;
    scratch_->token_ids =
        device_.create_buffer(checked_mul_size(cap, sizeof(uint32_t), "scratch token_ids"),
                              metal::StorageMode::Shared);
    scratch_->x = alloc_2d(cap, config_.hidden_size, eb, "scratch x");
    scratch_->h = alloc_2d(cap, config_.hidden_size, eb, "scratch h");
    scratch_->q = alloc_2d(cap, config_.q_dim(), eb, "scratch q");
    scratch_->k = alloc_2d(cap, config_.kv_dim(), eb, "scratch k");
    scratch_->v = alloc_2d(cap, config_.kv_dim(), eb, "scratch v");
    scratch_->attn_out = alloc_2d(cap, config_.q_dim(), eb, "scratch attn_out");
    scratch_->proj_out = alloc_2d(cap, config_.hidden_size, eb, "scratch proj_out");
    scratch_->gate = alloc_2d(cap, config_.intermediate_size, eb, "scratch gate");
    scratch_->up = alloc_2d(cap, config_.intermediate_size, eb, "scratch up");
    if (config_.is_moe()) {
        const size_t E = config_.num_experts;
        const size_t K_top = config_.num_experts_per_tok;
        const size_t MI = config_.moe_intermediate_size;
        const size_t cap_ktop = checked_mul_size(cap, K_top, "scratch moe tokens");
        scratch_->router_logits = alloc_2d(cap, E, eb, "scratch router_logits");
        scratch_->expert_ids = alloc_2d(cap, K_top, sizeof(uint32_t), "scratch expert_ids");
        scratch_->expert_weights = alloc_2d(cap, K_top, sizeof(float), "scratch expert_weights");
        scratch_->moe_act = alloc_2d(cap_ktop, MI, eb, "scratch moe_act");
        scratch_->moe_out = alloc_2d(cap_ktop, config_.hidden_size, eb, "scratch moe_out");
    }
}

KVCache TransformerModel::create_kv_cache(uint32_t max_seq_len) const {
    return KVCache(device_, config_, max_seq_len);
}

std::span<const float> TransformerModel::logits() const noexcept {
    return {logits_buf_->data_as<const float>(), config_.vocab_size};
}

ForwardStats TransformerModel::forward(std::span<const uint32_t> token_ids,
                                       KVCache& kv_cache,
                                       const std::function<bool()>& should_cancel) {
    if (token_ids.empty()) {
        throw std::invalid_argument("forward() requires at least 1 token");
    }
    if (kv_cache.seq_len() > kv_cache.max_seq_len() ||
        token_ids.size() > static_cast<size_t>(kv_cache.max_seq_len() - kv_cache.seq_len())) {
        throw std::runtime_error("KV cache overflow: seq_len=" +
                                 std::to_string(kv_cache.seq_len()) + " + " +
                                 std::to_string(token_ids.size()) + " > max_seq_len=" +
                                 std::to_string(kv_cache.max_seq_len()));
    }

    if (!config_.is_causal) {
        // Bidirectional models require full cross-token visibility across the entire input.
        if (should_cancel && should_cancel()) {
            return ForwardStats{};
        }
        return forward_chunk(token_ids, kv_cache, /*compute_logits=*/true);
    }

    ForwardStats total{};

    size_t offset = 0;
    while (offset < token_ids.size()) {
        if (should_cancel && should_cancel()) {
            break;
        }
        const size_t chunk_len = std::min<size_t>(kPrefillChunkSize, token_ids.size() - offset);
        const bool is_last = (offset + chunk_len == token_ids.size());
        auto st = forward_chunk(token_ids.subspan(offset, chunk_len), kv_cache, is_last);
        total.num_tokens += st.num_tokens;
        total.wall_ms += st.wall_ms;
        total.gpu_ms += st.gpu_ms;
        offset += chunk_len;
    }

    return total;
}

void TransformerModel::encode_embedding(metal::ComputeEncoder& enc, uint32_t T) const {
    const uint32_t H = config_.hidden_size;
    if (embed_tokens_.is_quantized()) {
        const auto& qp = (embed_tokens_.bits == 4u) ? pso_.q4 : pso_.q8;
        const uint32_t pack = 32u / embed_tokens_.bits;
        const uint32_t packed_H = H / pack;
        enc.set_pipeline(*qp.embedding);
        enc.set_buffer(0, *embed_tokens_.weight.buffer, embed_tokens_.weight.byte_offset);
        enc.set_buffer(1, *embed_tokens_.scales.buffer, embed_tokens_.scales.byte_offset);
        enc.set_buffer(2, *embed_tokens_.biases.buffer, embed_tokens_.biases.byte_offset);
        enc.set_buffer(3, scratch_->token_ids);
        enc.set_buffer(4, scratch_->x);
        enc.set_value(5, QuantEmbedParams{H, embed_tokens_.group_size, config_.embed_scale});
        enc.dispatch_threads({packed_H, T, 1}, {std::min(packed_H, 256u), 1, 1});
    } else {
        enc.set_pipeline(*pso_.embedding);
        enc.set_buffer(0, *embed_tokens_.weight.buffer, embed_tokens_.weight.byte_offset);
        enc.set_buffer(1, scratch_->token_ids);
        enc.set_buffer(2, scratch_->x);
        enc.set_value(3, EmbedParams{H, config_.embed_scale});
        enc.dispatch_threads({H, T, 1}, {std::min(H, 256u), 1, 1});
    }
}

void TransformerModel::encode_linear(metal::ComputeEncoder& enc,
                                     const metal::Buffer& X_buf,
                                     size_t X_off,
                                     const QuantLinearWeight& W,
                                     const TensorView* bias,
                                     const metal::Buffer& Y_buf,
                                     uint32_t M,
                                     uint32_t N,
                                     uint32_t K,
                                     bool out_f32) const {
    const metal::Buffer& b_buf = bias ? *bias->buffer : *dummy_bias_buf_;
    const size_t b_off = bias ? bias->byte_offset : 0;
    const uint32_t has_bias = bias ? 1u : 0u;

    if (W.is_quantized()) {
        const auto& qp = (W.bits == 4u) ? pso_.q4 : pso_.q8;
        if (M == 1u) {
            enc.set_pipeline(out_f32 ? *qp.linear_gemv_f32 : *qp.linear_gemv);
            enc.set_buffer(0, *W.weight.buffer, W.weight.byte_offset);
            enc.set_buffer(1, *W.scales.buffer, W.scales.byte_offset);
            enc.set_buffer(2, *W.biases.buffer, W.biases.byte_offset);
            enc.set_buffer(3, X_buf, X_off);
            enc.set_buffer(4, b_buf, b_off);
            enc.set_buffer(5, Y_buf, 0);
            enc.set_value(6, QuantGemvParams{N, K, W.group_size, has_bias});

            constexpr uint32_t kSgs = 4u;
            constexpr uint32_t kRowsPerSg = 4u;
            enc.dispatch_threadgroups({ceil_div(N, kSgs * kRowsPerSg), 1, 1}, {32, kSgs, 1});
        } else {
            enc.set_pipeline(*qp.linear_gemm);
            enc.set_buffer(0, X_buf, X_off);
            enc.set_buffer(1, *W.weight.buffer, W.weight.byte_offset);
            enc.set_buffer(2, *W.scales.buffer, W.scales.byte_offset);
            enc.set_buffer(3, *W.biases.buffer, W.biases.byte_offset);
            enc.set_buffer(4, b_buf, b_off);
            enc.set_buffer(5, Y_buf, 0);
            enc.set_value(6, QuantGemmParams{M, N, K, W.group_size, has_bias});
            enc.dispatch_threadgroups({ceil_div(N, 32u), ceil_div(M, 32u), 1}, {32, 4, 1});
        }
        return;
    }

    if (M == 1u) {
        enc.set_pipeline(out_f32 ? *pso_.linear_gemv_f32 : *pso_.linear_gemv);
        enc.set_buffer(0, *W.weight.buffer, W.weight.byte_offset);
        enc.set_buffer(1, X_buf, X_off);
        enc.set_buffer(2, b_buf, b_off);
        enc.set_buffer(3, Y_buf, 0);
        enc.set_value(4, GemvParams{N, K, has_bias});

        constexpr uint32_t kSgs = 4u;
        constexpr uint32_t kRowsPerSg = 4u;
        enc.dispatch_threadgroups({ceil_div(N, kSgs * kRowsPerSg), 1, 1}, {32, kSgs, 1});
    } else {
        enc.set_pipeline(*pso_.linear_gemm);
        enc.set_buffer(0, X_buf, X_off);
        enc.set_buffer(1, *W.weight.buffer, W.weight.byte_offset);
        enc.set_buffer(2, b_buf, b_off);
        enc.set_buffer(3, Y_buf, 0);
        enc.set_value(4, GemmParams{M, N, K, has_bias});
        enc.dispatch_threadgroups({ceil_div(N, 32u), ceil_div(M, 32u), 1}, {32, 4, 1});
    }
}

void TransformerModel::encode_qkv_decode(metal::ComputeEncoder& enc,
                                         const LayerWeights& lw,
                                         uint32_t Q_DIM,
                                         uint32_t KV_DIM,
                                         uint32_t H) const {
    if (!lw.q_proj.is_quantized() && !lw.k_proj.is_quantized() && !lw.v_proj.is_quantized()) {
        enc.set_pipeline(*pso_.qkv_gemv);
        enc.set_buffer(0, scratch_->h);
        enc.set_buffer(1, *lw.q_proj.weight.buffer, lw.q_proj.weight.byte_offset);
        enc.set_buffer(2, lw.q_bias ? *lw.q_bias->buffer : *dummy_bias_buf_,
                       lw.q_bias ? lw.q_bias->byte_offset : 0);
        enc.set_buffer(3, scratch_->q);
        enc.set_buffer(4, *lw.k_proj.weight.buffer, lw.k_proj.weight.byte_offset);
        enc.set_buffer(5, lw.k_bias ? *lw.k_bias->buffer : *dummy_bias_buf_,
                       lw.k_bias ? lw.k_bias->byte_offset : 0);
        enc.set_buffer(6, scratch_->k);
        enc.set_buffer(7, *lw.v_proj.weight.buffer, lw.v_proj.weight.byte_offset);
        enc.set_buffer(8, lw.v_bias ? *lw.v_bias->buffer : *dummy_bias_buf_,
                       lw.v_bias ? lw.v_bias->byte_offset : 0);
        enc.set_buffer(9, scratch_->v);
        enc.set_value(10, QkvGemvParams{Q_DIM, KV_DIM, H,
                                        lw.q_bias ? 1u : 0u,
                                        lw.k_bias ? 1u : 0u,
                                        lw.v_bias ? 1u : 0u});
        constexpr uint32_t kSgs = 4u;
        enc.dispatch_threadgroups({ceil_div(Q_DIM + 2u * KV_DIM, kSgs), 1, 1}, {32, kSgs, 1});
        return;
    }

    const bool same_quant =
        lw.q_proj.is_quantized() &&
        lw.k_proj.bits == lw.q_proj.bits && lw.v_proj.bits == lw.q_proj.bits &&
        lw.k_proj.group_size == lw.q_proj.group_size &&
        lw.v_proj.group_size == lw.q_proj.group_size &&
        ((Q_DIM & 1u) == 0u) && ((KV_DIM & 1u) == 0u);

    if (same_quant) {
        const auto& qp = (lw.q_proj.bits == 4u) ? pso_.q4 : pso_.q8;
        enc.set_pipeline(*qp.qkv_gemv);
        enc.set_buffer(0, scratch_->h);
        enc.set_buffer(1, *lw.q_proj.weight.buffer, lw.q_proj.weight.byte_offset);
        enc.set_buffer(2, *lw.q_proj.scales.buffer, lw.q_proj.scales.byte_offset);
        enc.set_buffer(3, *lw.q_proj.biases.buffer, lw.q_proj.biases.byte_offset);
        enc.set_buffer(4, lw.q_bias ? *lw.q_bias->buffer : *dummy_bias_buf_,
                       lw.q_bias ? lw.q_bias->byte_offset : 0);
        enc.set_buffer(5, scratch_->q);
        enc.set_buffer(6, *lw.k_proj.weight.buffer, lw.k_proj.weight.byte_offset);
        enc.set_buffer(7, *lw.k_proj.scales.buffer, lw.k_proj.scales.byte_offset);
        enc.set_buffer(8, *lw.k_proj.biases.buffer, lw.k_proj.biases.byte_offset);
        enc.set_buffer(9, lw.k_bias ? *lw.k_bias->buffer : *dummy_bias_buf_,
                       lw.k_bias ? lw.k_bias->byte_offset : 0);
        enc.set_buffer(10, scratch_->k);
        enc.set_buffer(11, *lw.v_proj.weight.buffer, lw.v_proj.weight.byte_offset);
        enc.set_buffer(12, *lw.v_proj.scales.buffer, lw.v_proj.scales.byte_offset);
        enc.set_buffer(13, *lw.v_proj.biases.buffer, lw.v_proj.biases.byte_offset);
        enc.set_buffer(14, lw.v_bias ? *lw.v_bias->buffer : *dummy_bias_buf_,
                       lw.v_bias ? lw.v_bias->byte_offset : 0);
        enc.set_buffer(15, scratch_->v);
        enc.set_value(16, QuantQkvGemvParams{Q_DIM, KV_DIM, H, lw.q_proj.group_size,
                                             lw.q_bias ? 1u : 0u,
                                             lw.k_bias ? 1u : 0u,
                                             lw.v_bias ? 1u : 0u});
        constexpr uint32_t kSgs = 4u;
        constexpr uint32_t kRowsPerSg = 2u;
        enc.dispatch_threadgroups({ceil_div(Q_DIM + 2u * KV_DIM, kSgs * kRowsPerSg), 1, 1},
                                  {32, kSgs, 1});
        return;
    }

    encode_linear(enc, scratch_->h, 0, lw.q_proj, lw.q_bias, scratch_->q, 1u, Q_DIM, H, false);
    encode_linear(enc, scratch_->h, 0, lw.k_proj, lw.k_bias, scratch_->k, 1u, KV_DIM, H, false);
    encode_linear(enc, scratch_->h, 0, lw.v_proj, lw.v_bias, scratch_->v, 1u, KV_DIM, H, false);
}

void TransformerModel::encode_gate_up_swiglu_decode(metal::ComputeEncoder& enc,
                                                    const LayerWeights& lw,
                                                    uint32_t I,
                                                    uint32_t H) const {
    if (!lw.gate_proj.is_quantized() && !lw.up_proj.is_quantized()) {
        enc.set_pipeline(config_.use_gelu ? *pso_.gate_up_geglu_gemv : *pso_.gate_up_swiglu_gemv);
        enc.set_buffer(0, *lw.gate_proj.weight.buffer, lw.gate_proj.weight.byte_offset);
        enc.set_buffer(1, *lw.up_proj.weight.buffer, lw.up_proj.weight.byte_offset);
        enc.set_buffer(2, scratch_->h);
        enc.set_buffer(3, scratch_->gate);
        enc.set_value(4, GemvParams{I, H, 0u});
        constexpr uint32_t kSgs = 4u;
        constexpr uint32_t kRowsPerSg = 2u;
        enc.dispatch_threadgroups({ceil_div(I, kSgs * kRowsPerSg), 1, 1}, {32, kSgs, 1});
        return;
    }

    if (lw.gate_proj.is_quantized() &&
        lw.up_proj.bits == lw.gate_proj.bits &&
        lw.up_proj.group_size == lw.gate_proj.group_size) {
        const auto& qp = (lw.gate_proj.bits == 4u) ? pso_.q4 : pso_.q8;
        enc.set_pipeline(config_.use_gelu ? *qp.gate_up_geglu_gemv : *qp.gate_up_swiglu_gemv);
        enc.set_buffer(0, *lw.gate_proj.weight.buffer, lw.gate_proj.weight.byte_offset);
        enc.set_buffer(1, *lw.gate_proj.scales.buffer, lw.gate_proj.scales.byte_offset);
        enc.set_buffer(2, *lw.gate_proj.biases.buffer, lw.gate_proj.biases.byte_offset);
        enc.set_buffer(3, *lw.up_proj.weight.buffer, lw.up_proj.weight.byte_offset);
        enc.set_buffer(4, *lw.up_proj.scales.buffer, lw.up_proj.scales.byte_offset);
        enc.set_buffer(5, *lw.up_proj.biases.buffer, lw.up_proj.biases.byte_offset);
        enc.set_buffer(6, scratch_->h);
        enc.set_buffer(7, scratch_->gate);
        enc.set_value(8, QuantGemvParams{I, H, lw.gate_proj.group_size, 0u});
        constexpr uint32_t kSgs = 4u;
        constexpr uint32_t kRowsPerSg = 2u;
        enc.dispatch_threadgroups({ceil_div(I, kSgs * kRowsPerSg), 1, 1}, {32, kSgs, 1});
        return;
    }

    encode_linear(enc, scratch_->h, 0, lw.gate_proj, nullptr, scratch_->gate, 1u, I, H, false);
    encode_linear(enc, scratch_->h, 0, lw.up_proj, nullptr, scratch_->up, 1u, I, H, false);
    enc.set_pipeline(config_.use_gelu ? *pso_.geglu : *pso_.swiglu);
    enc.set_buffer(0, scratch_->gate);
    enc.set_buffer(1, scratch_->up);
    enc.set_buffer(2, scratch_->gate);
    enc.set_value(3, I);
    enc.dispatch_threads({I, 1, 1}, {256, 1, 1});
}

void TransformerModel::encode_moe(metal::ComputeEncoder& enc,
                                  const LayerWeights& lw,
                                  uint32_t T,
                                  uint32_t H) const {
    const uint32_t E = config_.num_experts;
    const uint32_t K_top = config_.num_experts_per_tok;
    const uint32_t MI = config_.moe_intermediate_size;
    const uint32_t use_gelu = config_.use_gelu ? 1u : 0u;

    // 1. Router projection: router_logits[T, E] = h[T, H] * W_router[E, H]^T
    encode_linear(enc, scratch_->h, 0, lw.moe_router, nullptr, scratch_->router_logits,
                  T, E, H, /*out_f32=*/false);

    // 2. Softmax + Top-K selection -> expert_ids[T, K_top], expert_weights[T, K_top]
    enc.set_pipeline(*pso_.moe_router_topk);
    enc.set_buffer(0, scratch_->router_logits);
    enc.set_buffer(1, scratch_->expert_ids);
    enc.set_buffer(2, scratch_->expert_weights);
    enc.set_value(3, MoeRouterParams{T, E, K_top, config_.norm_topk_prob ? 1u : 0u});
    enc.dispatch_threadgroups({T, 1, 1}, {32, 1, 1});

    // 3. Fused Gate + Up + Activation across all (T, K_top) active experts -> moe_act[T, K_top, MI]
    constexpr uint32_t kSgs = 4u;
    if (lw.moe_gate_proj.is_quantized()) {
        const auto& qp = (lw.moe_gate_proj.bits == 4u) ? pso_.q4 : pso_.q8;
        enc.set_pipeline(*qp.moe_gate_up_act_gemv);
        enc.set_buffer(0, *lw.moe_gate_proj.weight.buffer, lw.moe_gate_proj.weight.byte_offset);
        enc.set_buffer(1, *lw.moe_gate_proj.scales.buffer, lw.moe_gate_proj.scales.byte_offset);
        enc.set_buffer(2, *lw.moe_gate_proj.biases.buffer, lw.moe_gate_proj.biases.byte_offset);
        enc.set_buffer(3, *lw.moe_up_proj.weight.buffer, lw.moe_up_proj.weight.byte_offset);
        enc.set_buffer(4, *lw.moe_up_proj.scales.buffer, lw.moe_up_proj.scales.byte_offset);
        enc.set_buffer(5, *lw.moe_up_proj.biases.buffer, lw.moe_up_proj.biases.byte_offset);
        enc.set_buffer(6, scratch_->h);
        enc.set_buffer(7, scratch_->expert_ids);
        enc.set_buffer(8, scratch_->moe_act);
        enc.set_value(9, QuantMoeGemvParams{MI, H, lw.moe_gate_proj.group_size, K_top, use_gelu});
        enc.dispatch_threadgroups({ceil_div(MI, kSgs * 2u), K_top, T}, {32, kSgs, 1});
    } else {
        enc.set_pipeline(*pso_.moe_gate_up_act_gemv);
        enc.set_buffer(0, *lw.moe_gate_proj.weight.buffer, lw.moe_gate_proj.weight.byte_offset);
        enc.set_buffer(1, *lw.moe_up_proj.weight.buffer, lw.moe_up_proj.weight.byte_offset);
        enc.set_buffer(2, scratch_->h);
        enc.set_buffer(3, scratch_->expert_ids);
        enc.set_buffer(4, scratch_->moe_act);
        enc.set_value(5, MoeGemvParams{MI, H, K_top, use_gelu});
        enc.dispatch_threadgroups({ceil_div(MI, kSgs * 2u), K_top, T}, {32, kSgs, 1});
    }

    // 4. Down projection across all (T, K_top) active experts -> moe_out[T, K_top, H]
    if (lw.moe_down_proj.is_quantized()) {
        const auto& qp = (lw.moe_down_proj.bits == 4u) ? pso_.q4 : pso_.q8;
        enc.set_pipeline(*qp.moe_down_gemv);
        enc.set_buffer(0, *lw.moe_down_proj.weight.buffer, lw.moe_down_proj.weight.byte_offset);
        enc.set_buffer(1, *lw.moe_down_proj.scales.buffer, lw.moe_down_proj.scales.byte_offset);
        enc.set_buffer(2, *lw.moe_down_proj.biases.buffer, lw.moe_down_proj.biases.byte_offset);
        enc.set_buffer(3, scratch_->moe_act);
        enc.set_buffer(4, scratch_->expert_ids);
        enc.set_buffer(5, scratch_->moe_out);
        enc.set_value(6, QuantMoeGemvParams{H, MI, lw.moe_down_proj.group_size, K_top, 0u});
        enc.dispatch_threadgroups({ceil_div(H, kSgs * 4u), K_top, T}, {32, kSgs, 1});
    } else {
        enc.set_pipeline(*pso_.moe_down_gemv);
        enc.set_buffer(0, *lw.moe_down_proj.weight.buffer, lw.moe_down_proj.weight.byte_offset);
        enc.set_buffer(1, scratch_->moe_act);
        enc.set_buffer(2, scratch_->expert_ids);
        enc.set_buffer(3, scratch_->moe_out);
        enc.set_value(4, MoeGemvParams{H, MI, K_top, 0u});
        enc.dispatch_threadgroups({ceil_div(H, kSgs * 4u), K_top, T}, {32, kSgs, 1});
    }

    // 5. Weighted reduction across top_k -> proj_out[T, H]
    enc.set_pipeline(*pso_.moe_weighted_reduce);
    enc.set_buffer(0, scratch_->moe_out);
    enc.set_buffer(1, scratch_->expert_weights);
    enc.set_buffer(2, scratch_->proj_out);
    enc.set_value(3, MoeReduceParams{T, H, K_top});
    enc.dispatch_threads({H, T, 1}, {std::min(H, 256u), 1, 1});
}

void TransformerModel::encode_attention(metal::ComputeEncoder& enc,
                                        uint32_t layer,
                                        uint32_t T,
                                        uint32_t pos_offset,
                                        const KVCache& kv_cache) const {
    const uint32_t HEAD_DIM = config_.head_dim;
    const float attn_denom =
        (config_.query_pre_attn_scalar > 0.0f) ? config_.query_pre_attn_scalar
                                               : static_cast<float>(HEAD_DIM);
    const float attn_scale = 1.0f / std::sqrt(attn_denom);
    const uint32_t kv_len = pos_offset + T;
    const uint32_t win = config_.layer_window(layer);
    const float softcap = config_.attn_logit_softcapping;
    const bool supported_dim = (HEAD_DIM == 64u || HEAD_DIM == 128u || HEAD_DIM == 256u);

    // 1. Decode (T == 1, active_kv >= 128, GQA >= 2): GQA-grouped split-K FlashDecoding
    const uint32_t active_kv = (win > 0u && kv_len > win) ? win : kv_len;
    if (T == 1u && supported_dim && config_.gqa_ratio() >= 2u && active_kv >= 128u) {
        const uint32_t num_splits =
            std::min<uint32_t>(kMaxAttnSplits, std::max<uint32_t>(1u, active_kv / 64u));
        const uint32_t gqa_sgs = std::min<uint32_t>(config_.gqa_ratio(), 8u);
        const AttentionSplitParams sp{
            config_.num_attention_heads,
            config_.num_key_value_heads,
            HEAD_DIM,
            kv_cache.max_seq_len(),
            kv_len,
            num_splits,
            attn_scale,
            win,
            softcap,
        };

        enc.set_pipeline(*pso_.attention_decode_gqa_split);
        enc.set_buffer(0, scratch_->q);
        enc.set_buffer(1, kv_cache.k_buffer(layer));
        enc.set_buffer(2, kv_cache.v_buffer(layer));
        enc.set_buffer(3, *attn_partial_o_);
        enc.set_buffer(4, *attn_partial_m_);
        enc.set_buffer(5, *attn_partial_l_);
        enc.set_value(6, sp);
        enc.dispatch_threadgroups({config_.num_key_value_heads, num_splits, 1}, {32, gqa_sgs, 1});

        enc.set_pipeline(*pso_.attention_decode_gqa_reduce);
        enc.set_buffer(0, *attn_partial_o_);
        enc.set_buffer(1, *attn_partial_m_);
        enc.set_buffer(2, *attn_partial_l_);
        enc.set_buffer(3, scratch_->attn_out);
        enc.set_value(4, sp);
        enc.dispatch_threadgroups({config_.num_attention_heads, 1, 1}, {32, 1, 1});
        return;
    }

    // 2. Prefill (T >= 8, head_dim == 64, 128, or 256): Tiled FlashAttention-2
    if (T >= 8u && supported_dim) {
        enc.set_pipeline(*pso_.attention_prefill_tiled);
        enc.set_buffer(0, scratch_->q);
        enc.set_buffer(1, kv_cache.k_buffer(layer));
        enc.set_buffer(2, kv_cache.v_buffer(layer));
        enc.set_buffer(3, scratch_->attn_out);
        enc.set_value(4, AttentionParams{T, config_.num_attention_heads,
                                         config_.num_key_value_heads, HEAD_DIM,
                                         kv_cache.max_seq_len(), pos_offset, attn_scale,
                                         config_.is_causal ? 1u : 0u, win, softcap});
        enc.dispatch_threadgroups({config_.num_attention_heads, ceil_div(T, 8u), 1}, {32, 8, 1});
        return;
    }

    // 3. Fallback: short-context FlashDecoding / generic head_dim
    const uint32_t attn_sgs = choose_attn_sgs(T, active_kv, HEAD_DIM);
    enc.set_pipeline(*pso_.attention);
    enc.set_buffer(0, scratch_->q);
    enc.set_buffer(1, kv_cache.k_buffer(layer));
    enc.set_buffer(2, kv_cache.v_buffer(layer));
    enc.set_buffer(3, scratch_->attn_out);
    enc.set_value(4, AttentionParams{T, config_.num_attention_heads,
                                     config_.num_key_value_heads, HEAD_DIM,
                                     kv_cache.max_seq_len(), pos_offset, attn_scale,
                                     config_.is_causal ? 1u : 0u, win, softcap});
    enc.dispatch_threadgroups({config_.num_attention_heads, T, 1}, {32, attn_sgs, 1});
}

ForwardStats TransformerModel::forward_chunk(std::span<const uint32_t> chunk,
                                             KVCache& kv_cache,
                                             bool compute_logits) {
    const uint32_t T = static_cast<uint32_t>(chunk.size());
    const uint32_t pos_offset = kv_cache.seq_len();
    const uint32_t H = config_.hidden_size;
    const uint32_t I = config_.intermediate_size;
    const uint32_t Q_DIM = config_.q_dim();
    const uint32_t KV_DIM = config_.kv_dim();
    const uint32_t HEAD_DIM = config_.head_dim;
    const size_t eb = dtype_size(config_.dtype);

    ensure_scratch(T);
    std::memcpy(scratch_->token_ids.data(), chunk.data(), static_cast<size_t>(T) * sizeof(uint32_t));

    const auto wall_t0 = std::chrono::steady_clock::now();
    const float norm_off = config_.rms_norm_add_unit ? 1.0f : 0.0f;
    const uint32_t rot_dim = config_.effective_rotary_dim();
    auto cb = device_.create_command_buffer();
    {
        auto enc = cb.begin_compute();

        // 1. Embedding lookup: x[T, H]
        encode_embedding(enc, T);

        // 2. Transformer layers (serial MTLComputeCommandEncoder handles buffer hazards
        //    automatically without forcing full GPU-wide cache flushes!)
        for (uint32_t l = 0; l < config_.num_hidden_layers; ++l) {
            const auto& lw = layers_[l];

            // Pre-attention RMSNorm (for l > 0, fused with previous layer's MLP residual add!)
            if (l == 0u) {
                enc.set_pipeline(*pso_.rmsnorm);
                enc.set_buffer(0, scratch_->x);
                enc.set_buffer(1, *lw.input_layernorm.buffer, lw.input_layernorm.byte_offset);
                enc.set_buffer(2, scratch_->h);
                enc.set_value(3, RmsNormParams{T, H, config_.rms_norm_eps, norm_off});
                enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});
            } else {
                enc.set_pipeline(*pso_.add_rmsnorm);
                enc.set_buffer(0, scratch_->x);
                enc.set_buffer(1, scratch_->proj_out);
                enc.set_buffer(2, *lw.input_layernorm.buffer, lw.input_layernorm.byte_offset);
                enc.set_buffer(3, scratch_->h);
                enc.set_value(4, RmsNormParams{T, H, config_.rms_norm_eps, norm_off});
                enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});
            }

            // Q, K, V projections
            if (T == 1u) {
                encode_qkv_decode(enc, lw, Q_DIM, KV_DIM, H);
            } else {
                encode_linear(enc, scratch_->h, 0, lw.q_proj, lw.q_bias, scratch_->q, T, Q_DIM, H, false);
                encode_linear(enc, scratch_->h, 0, lw.k_proj, lw.k_bias, scratch_->k, T, KV_DIM, H, false);
                encode_linear(enc, scratch_->h, 0, lw.v_proj, lw.v_bias, scratch_->v, T, KV_DIM, H, false);
            }

            // Optional per-head QK-Norm (Qwen3 / Qwen3-MoE / Gemma 3) in-place before RoPE
            if (lw.q_norm && lw.k_norm) {
                enc.set_pipeline(*pso_.head_rmsnorm);
                enc.set_buffer(0, scratch_->q);
                enc.set_buffer(1, *lw.q_norm->buffer, lw.q_norm->byte_offset);
                enc.set_value(2, HeadRmsNormParams{T, config_.num_attention_heads, HEAD_DIM,
                                                   config_.rms_norm_eps, norm_off});
                enc.dispatch_threadgroups({config_.num_attention_heads, T, 1}, {32, 1, 1});

                enc.set_buffer(0, scratch_->k);
                enc.set_buffer(1, *lw.k_norm->buffer, lw.k_norm->byte_offset);
                enc.set_value(2, HeadRmsNormParams{T, config_.num_key_value_heads, HEAD_DIM,
                                                   config_.rms_norm_eps, norm_off});
                enc.dispatch_threadgroups({config_.num_key_value_heads, T, 1}, {32, 1, 1});
            }

            // Fused RoPE (Q in-place, K rotated into k_cache) + V -> v_cache
            const bool use_local_rope =
                (inv_freq_local_buf_ != nullptr && config_.layer_window(l) > 0u);
            enc.set_pipeline(*pso_.rope_kv_append);
            enc.set_buffer(0, scratch_->q);
            enc.set_buffer(1, scratch_->k);
            enc.set_buffer(2, scratch_->v);
            enc.set_buffer(3, kv_cache.k_buffer(l));
            enc.set_buffer(4, kv_cache.v_buffer(l));
            enc.set_buffer(5, use_local_rope ? *inv_freq_local_buf_ : *inv_freq_buf_);
            enc.set_value(6, RopeKvParams{T, config_.num_attention_heads,
                                          config_.num_key_value_heads, HEAD_DIM,
                                          kv_cache.max_seq_len(), pos_offset,
                                          use_local_rope ? 1.0f : rope_mscale_,
                                          config_.rope_scaling.llama_4_scaling_beta,
                                          config_.rope_scaling.original_max_position_embeddings,
                                          rot_dim});
            enc.dispatch_threads({HEAD_DIM / 2u,
                                  config_.num_attention_heads + config_.num_key_value_heads,
                                  T},
                                 {std::min(HEAD_DIM / 2u, 32u), 1, 1});

            // GQA Attention (GQA-grouped split-K decode / tiled FlashAttention-2 prefill / fallback)
            encode_attention(enc, l, T, pos_offset, kv_cache);

            // O projection -> proj_out
            encode_linear(enc, scratch_->attn_out, 0, lw.o_proj, lw.o_bias, scratch_->proj_out,
                          T, H, Q_DIM, false);

            // Post-attention norm + residual add + pre-MLP norm
            if (config_.has_post_norm && lw.pre_feedforward_layernorm) {
                // Gemma 2/3: proj_out = rmsnorm(proj_out, post_attn_ln); x += proj_out; h = rmsnorm(x, pre_ffn_ln)
                enc.set_pipeline(*pso_.rmsnorm);
                enc.set_buffer(0, scratch_->proj_out);
                enc.set_buffer(1, *lw.post_attention_layernorm.buffer,
                               lw.post_attention_layernorm.byte_offset);
                enc.set_buffer(2, scratch_->proj_out);
                enc.set_value(3, RmsNormParams{T, H, config_.rms_norm_eps, norm_off});
                enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});

                enc.set_pipeline(*pso_.add_rmsnorm);
                enc.set_buffer(0, scratch_->x);
                enc.set_buffer(1, scratch_->proj_out);
                enc.set_buffer(2, *lw.pre_feedforward_layernorm->buffer,
                               lw.pre_feedforward_layernorm->byte_offset);
                enc.set_buffer(3, scratch_->h);
                enc.set_value(4, RmsNormParams{T, H, config_.rms_norm_eps, norm_off});
                enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});
            } else {
                // Standard Pre-Norm: x += proj_out; h = rmsnorm(x, post_attn_ln)
                enc.set_pipeline(*pso_.add_rmsnorm);
                enc.set_buffer(0, scratch_->x);
                enc.set_buffer(1, scratch_->proj_out);
                enc.set_buffer(2, *lw.post_attention_layernorm.buffer,
                               lw.post_attention_layernorm.byte_offset);
                enc.set_buffer(3, scratch_->h);
                enc.set_value(4, RmsNormParams{T, H, config_.rms_norm_eps, norm_off});
                enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});
            }

            // MLP or Mixture-of-Experts -> proj_out
            if (lw.is_moe) {
                encode_moe(enc, lw, T, H);
            } else {
                if (T == 1u) {
                    encode_gate_up_swiglu_decode(enc, lw, I, H);
                } else {
                    encode_linear(enc, scratch_->h, 0, lw.gate_proj, nullptr, scratch_->gate, T, I, H, false);
                    encode_linear(enc, scratch_->h, 0, lw.up_proj, nullptr, scratch_->up, T, I, H, false);

                    const uint32_t ti = T * I;
                    enc.set_pipeline(config_.use_gelu ? *pso_.geglu : *pso_.swiglu);
                    enc.set_buffer(0, scratch_->gate);
                    enc.set_buffer(1, scratch_->up);
                    enc.set_buffer(2, scratch_->gate);
                    enc.set_value(3, ti);
                    enc.dispatch_threads({ti, 1, 1}, {256, 1, 1});
                }

                // Down projection: proj_out = gate @ W_down^T
                encode_linear(enc, scratch_->gate, 0, lw.down_proj, lw.down_bias, scratch_->proj_out,
                              T, H, I, false);
            }

            // Gemma 2/3 post-feedforward RMSNorm (in-place on proj_out before next residual add)
            if (config_.has_post_norm && lw.post_feedforward_layernorm) {
                enc.set_pipeline(*pso_.rmsnorm);
                enc.set_buffer(0, scratch_->proj_out);
                enc.set_buffer(1, *lw.post_feedforward_layernorm->buffer,
                               lw.post_feedforward_layernorm->byte_offset);
                enc.set_buffer(2, scratch_->proj_out);
                enc.set_value(3, RmsNormParams{T, H, config_.rms_norm_eps, norm_off});
                enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});
            }
        }

        // 3. Final Residual Add + Final RMSNorm & LM Head (last token only -> FP32 logits)
        if (compute_logits) {
            const size_t last_off = static_cast<size_t>(T - 1u) * H * eb;

            enc.set_pipeline(*pso_.add_rmsnorm);
            enc.set_buffer(0, scratch_->x, last_off);
            enc.set_buffer(1, scratch_->proj_out, last_off);
            enc.set_buffer(2, *final_norm_.buffer, final_norm_.byte_offset);
            enc.set_buffer(3, scratch_->h, 0);
            enc.set_value(4, RmsNormParams{1u, H, config_.rms_norm_eps, norm_off});
            enc.dispatch_threadgroups({1u, 1, 1}, {256, 1, 1});

            encode_linear(enc, scratch_->h, 0, lm_head_, nullptr, *logits_buf_,
                          1u, config_.vocab_size, H, /*out_f32=*/true);

            if (config_.final_logit_softcapping > 0.0f) {
                enc.set_pipeline(*pso_.softcap_f32);
                enc.set_buffer(0, *logits_buf_);
                enc.set_value(1, SoftcapParams{config_.vocab_size, config_.final_logit_softcapping});
                enc.dispatch_threads({config_.vocab_size, 1, 1}, {256, 1, 1});
            }
        }
    }

    cb.commit();
    cb.wait_until_completed();
    const auto wall_t1 = std::chrono::steady_clock::now();

    kv_cache.advance(T);

    ForwardStats st;
    st.num_tokens = T;
    st.wall_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
    st.gpu_ms = cb.gpu_elapsed_ms();
    return st;
}

ProfileBreakdown TransformerModel::profile_forward(std::span<const uint32_t> token_ids,
                                                   KVCache& kv_cache) {
    if (token_ids.empty() || token_ids.size() > kPrefillChunkSize) {
        throw std::invalid_argument("profile_forward expects 1..512 tokens");
    }
    if (kv_cache.seq_len() > kv_cache.max_seq_len() ||
        token_ids.size() > static_cast<size_t>(kv_cache.max_seq_len() - kv_cache.seq_len())) {
        throw std::runtime_error("KV cache overflow in profile_forward");
    }
    const uint32_t T = static_cast<uint32_t>(token_ids.size());
    const uint32_t pos_offset = kv_cache.seq_len();
    const uint32_t H = config_.hidden_size;
    const uint32_t I = config_.intermediate_size;
    const uint32_t Q_DIM = config_.q_dim();
    const uint32_t KV_DIM = config_.kv_dim();
    const uint32_t HEAD_DIM = config_.head_dim;
    const size_t eb = dtype_size(config_.dtype);
    const float norm_off = config_.rms_norm_add_unit ? 1.0f : 0.0f;
    const uint32_t rot_dim = config_.effective_rotary_dim();

    ensure_scratch(T);
    std::memcpy(scratch_->token_ids.data(), token_ids.data(), static_cast<size_t>(T) * sizeof(uint32_t));

    auto run_timed = [&](auto&& fn) -> double {
        auto cb = device_.create_command_buffer();
        {
            auto enc = cb.begin_compute();
            fn(enc);
        }
        cb.commit();
        cb.wait_until_completed();
        return cb.gpu_elapsed_ms();
    };

    ProfileBreakdown pb{};

    pb.embedding_ms += run_timed([&](metal::ComputeEncoder& enc) {
        encode_embedding(enc, T);
    });

    for (uint32_t l = 0; l < config_.num_hidden_layers; ++l) {
        const auto& lw = layers_[l];
        const uint32_t ti = T * I;

        pb.rmsnorm_ms += run_timed([&](metal::ComputeEncoder& enc) {
            if (l == 0u) {
                enc.set_pipeline(*pso_.rmsnorm);
                enc.set_buffer(0, scratch_->x);
                enc.set_buffer(1, *lw.input_layernorm.buffer, lw.input_layernorm.byte_offset);
                enc.set_buffer(2, scratch_->h);
                enc.set_value(3, RmsNormParams{T, H, config_.rms_norm_eps, norm_off});
                enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});
            } else {
                enc.set_pipeline(*pso_.add_rmsnorm);
                enc.set_buffer(0, scratch_->x);
                enc.set_buffer(1, scratch_->proj_out);
                enc.set_buffer(2, *lw.input_layernorm.buffer, lw.input_layernorm.byte_offset);
                enc.set_buffer(3, scratch_->h);
                enc.set_value(4, RmsNormParams{T, H, config_.rms_norm_eps, norm_off});
                enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});
            }
        });

        pb.qkv_proj_ms += run_timed([&](metal::ComputeEncoder& enc) {
            if (T == 1u) {
                encode_qkv_decode(enc, lw, Q_DIM, KV_DIM, H);
            } else {
                encode_linear(enc, scratch_->h, 0, lw.q_proj, lw.q_bias, scratch_->q, T, Q_DIM, H, false);
                encode_linear(enc, scratch_->h, 0, lw.k_proj, lw.k_bias, scratch_->k, T, KV_DIM, H, false);
                encode_linear(enc, scratch_->h, 0, lw.v_proj, lw.v_bias, scratch_->v, T, KV_DIM, H, false);
            }
        });

        if (lw.q_norm && lw.k_norm) {
            pb.rmsnorm_ms += run_timed([&](metal::ComputeEncoder& enc) {
                enc.set_pipeline(*pso_.head_rmsnorm);
                enc.set_buffer(0, scratch_->q);
                enc.set_buffer(1, *lw.q_norm->buffer, lw.q_norm->byte_offset);
                enc.set_value(2, HeadRmsNormParams{T, config_.num_attention_heads, HEAD_DIM,
                                                   config_.rms_norm_eps, norm_off});
                enc.dispatch_threadgroups({config_.num_attention_heads, T, 1}, {32, 1, 1});

                enc.set_buffer(0, scratch_->k);
                enc.set_buffer(1, *lw.k_norm->buffer, lw.k_norm->byte_offset);
                enc.set_value(2, HeadRmsNormParams{T, config_.num_key_value_heads, HEAD_DIM,
                                                   config_.rms_norm_eps, norm_off});
                enc.dispatch_threadgroups({config_.num_key_value_heads, T, 1}, {32, 1, 1});
            });
        }

        pb.rope_kv_ms += run_timed([&](metal::ComputeEncoder& enc) {
            const bool use_local_rope =
                (inv_freq_local_buf_ != nullptr && config_.layer_window(l) > 0u);
            enc.set_pipeline(*pso_.rope_kv_append);
            enc.set_buffer(0, scratch_->q);
            enc.set_buffer(1, scratch_->k);
            enc.set_buffer(2, scratch_->v);
            enc.set_buffer(3, kv_cache.k_buffer(l));
            enc.set_buffer(4, kv_cache.v_buffer(l));
            enc.set_buffer(5, use_local_rope ? *inv_freq_local_buf_ : *inv_freq_buf_);
            enc.set_value(6, RopeKvParams{T, config_.num_attention_heads,
                                          config_.num_key_value_heads, HEAD_DIM,
                                          kv_cache.max_seq_len(), pos_offset,
                                          use_local_rope ? 1.0f : rope_mscale_,
                                          config_.rope_scaling.llama_4_scaling_beta,
                                          config_.rope_scaling.original_max_position_embeddings,
                                          rot_dim});
            enc.dispatch_threads({HEAD_DIM / 2u,
                                  config_.num_attention_heads + config_.num_key_value_heads,
                                  T},
                                 {std::min(HEAD_DIM / 2u, 32u), 1, 1});
        });

        pb.attention_ms += run_timed([&](metal::ComputeEncoder& enc) {
            encode_attention(enc, l, T, pos_offset, kv_cache);
        });

        pb.o_proj_ms += run_timed([&](metal::ComputeEncoder& enc) {
            encode_linear(enc, scratch_->attn_out, 0, lw.o_proj, lw.o_bias, scratch_->proj_out,
                          T, H, Q_DIM, false);
        });

        pb.rmsnorm_ms += run_timed([&](metal::ComputeEncoder& enc) {
            if (config_.has_post_norm && lw.pre_feedforward_layernorm) {
                enc.set_pipeline(*pso_.rmsnorm);
                enc.set_buffer(0, scratch_->proj_out);
                enc.set_buffer(1, *lw.post_attention_layernorm.buffer,
                               lw.post_attention_layernorm.byte_offset);
                enc.set_buffer(2, scratch_->proj_out);
                enc.set_value(3, RmsNormParams{T, H, config_.rms_norm_eps, norm_off});
                enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});

                enc.set_pipeline(*pso_.add_rmsnorm);
                enc.set_buffer(0, scratch_->x);
                enc.set_buffer(1, scratch_->proj_out);
                enc.set_buffer(2, *lw.pre_feedforward_layernorm->buffer,
                               lw.pre_feedforward_layernorm->byte_offset);
                enc.set_buffer(3, scratch_->h);
                enc.set_value(4, RmsNormParams{T, H, config_.rms_norm_eps, norm_off});
                enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});
            } else {
                enc.set_pipeline(*pso_.add_rmsnorm);
                enc.set_buffer(0, scratch_->x);
                enc.set_buffer(1, scratch_->proj_out);
                enc.set_buffer(2, *lw.post_attention_layernorm.buffer,
                               lw.post_attention_layernorm.byte_offset);
                enc.set_buffer(3, scratch_->h);
                enc.set_value(4, RmsNormParams{T, H, config_.rms_norm_eps, norm_off});
                enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});
            }
        });

        if (lw.is_moe) {
            pb.mlp_gate_up_ms += run_timed([&](metal::ComputeEncoder& enc) {
                encode_moe(enc, lw, T, H);
            });
        } else {
            if (T == 1u) {
                pb.mlp_gate_up_ms += run_timed([&](metal::ComputeEncoder& enc) {
                    encode_gate_up_swiglu_decode(enc, lw, I, H);
                });
            } else {
                pb.mlp_gate_up_ms += run_timed([&](metal::ComputeEncoder& enc) {
                    encode_linear(enc, scratch_->h, 0, lw.gate_proj, nullptr, scratch_->gate, T, I, H, false);
                    encode_linear(enc, scratch_->h, 0, lw.up_proj, nullptr, scratch_->up, T, I, H, false);
                });
                pb.swiglu_ms += run_timed([&](metal::ComputeEncoder& enc) {
                    enc.set_pipeline(config_.use_gelu ? *pso_.geglu : *pso_.swiglu);
                    enc.set_buffer(0, scratch_->gate);
                    enc.set_buffer(1, scratch_->up);
                    enc.set_buffer(2, scratch_->gate);
                    enc.set_value(3, ti);
                    enc.dispatch_threads({ti, 1, 1}, {256, 1, 1});
                });
            }

            pb.mlp_down_ms += run_timed([&](metal::ComputeEncoder& enc) {
                encode_linear(enc, scratch_->gate, 0, lw.down_proj, lw.down_bias, scratch_->proj_out,
                              T, H, I, false);
            });
        }

        if (config_.has_post_norm && lw.post_feedforward_layernorm) {
            pb.rmsnorm_ms += run_timed([&](metal::ComputeEncoder& enc) {
                enc.set_pipeline(*pso_.rmsnorm);
                enc.set_buffer(0, scratch_->proj_out);
                enc.set_buffer(1, *lw.post_feedforward_layernorm->buffer,
                               lw.post_feedforward_layernorm->byte_offset);
                enc.set_buffer(2, scratch_->proj_out);
                enc.set_value(3, RmsNormParams{T, H, config_.rms_norm_eps, norm_off});
                enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});
            });
        }
    }

    const size_t last_off = static_cast<size_t>(T - 1u) * H * eb;
    pb.rmsnorm_ms += run_timed([&](metal::ComputeEncoder& enc) {
        enc.set_pipeline(*pso_.add_rmsnorm);
        enc.set_buffer(0, scratch_->x, last_off);
        enc.set_buffer(1, scratch_->proj_out, last_off);
        enc.set_buffer(2, *final_norm_.buffer, final_norm_.byte_offset);
        enc.set_buffer(3, scratch_->h, 0);
        enc.set_value(4, RmsNormParams{1u, H, config_.rms_norm_eps, norm_off});
        enc.dispatch_threadgroups({1u, 1, 1}, {256, 1, 1});
    });

    pb.lm_head_ms += run_timed([&](metal::ComputeEncoder& enc) {
        encode_linear(enc, scratch_->h, 0, lm_head_, nullptr, *logits_buf_,
                      1u, config_.vocab_size, H, true);
        if (config_.final_logit_softcapping > 0.0f) {
            enc.set_pipeline(*pso_.softcap_f32);
            enc.set_buffer(0, *logits_buf_);
            enc.set_value(1, SoftcapParams{config_.vocab_size, config_.final_logit_softcapping});
            enc.dispatch_threads({config_.vocab_size, 1, 1}, {256, 1, 1});
        }
    });

    kv_cache.advance(T);
    pb.total_gpu_ms = pb.embedding_ms + pb.rmsnorm_ms + pb.qkv_proj_ms + pb.rope_kv_ms +
                      pb.attention_ms + pb.o_proj_ms + pb.residual_add_ms + pb.mlp_gate_up_ms +
                      pb.swiglu_ms + pb.mlp_down_ms + pb.lm_head_ms;
    return pb;
}

} // namespace metal_lm
