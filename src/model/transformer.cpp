#include "metal_lm/model.h"

#include "metal/metal_context.h"
#include "metal/shader_registry.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace metal_lm {

namespace {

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
};

struct RmsNormParams {
    uint32_t rows;
    uint32_t hidden_size;
    float eps;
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
};

struct AttentionSplitParams {
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq_len;
    uint32_t kv_len;
    uint32_t num_splits;
    float scale;
};

constexpr uint32_t kPrefillChunkSize = 512u;
constexpr uint32_t kMaxAttnSplits = 32u;

inline uint32_t ceil_div(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

// Pick SIMD-group split count for FlashDecoding attention based on kv_len.
inline uint32_t choose_attn_sgs(uint32_t seq_len, uint32_t kv_len, uint32_t head_dim) {
    if (head_dim != 64u && head_dim != 128u) return 1u;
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
        if (static_cast<uint32_t>(qw.weight.dim(0)) != expected_N ||
            static_cast<uint32_t>(sc->dim(0)) != expected_N ||
            static_cast<uint32_t>(bi->dim(0)) != expected_N) {
            throw std::runtime_error("Quantized tensor row count mismatch for " + prefix);
        }
        const uint32_t packed_K = static_cast<uint32_t>(qw.weight.dim(1));
        const uint32_t num_groups = static_cast<uint32_t>(sc->dim(1));
        if (packed_K == 0u || num_groups == 0u || (expected_K % packed_K) != 0u ||
            (expected_K % num_groups) != 0u || static_cast<uint32_t>(bi->dim(1)) != num_groups) {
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
    return qw;
}

void TransformerModel::init_weights() {
    // 1D RMSNorm weights are always dense F16/BF16, making them the authoritative
    // activation/compute dtype even when embeddings and projections are quantized.
    final_norm_ = weights_.get("model.norm.weight");
    if (final_norm_.dtype == DType::F16 || final_norm_.dtype == DType::BF16) {
        config_.dtype = final_norm_.dtype;
    } else {
        throw std::runtime_error("Only F16 and BF16 model weights are supported (got " +
                                 std::string(dtype_name(final_norm_.dtype)) + ")");
    }

    embed_tokens_ = load_linear_weight("model.embed_tokens", config_.vocab_size, config_.hidden_size);

    if (weights_.has("lm_head.weight")) {
        lm_head_ = load_linear_weight("lm_head", config_.vocab_size, config_.hidden_size);
    } else if (config_.tie_word_embeddings) {
        lm_head_ = embed_tokens_;
    } else {
        throw std::runtime_error("Missing lm_head.weight and tie_word_embeddings is false");
    }

    const uint32_t H = config_.hidden_size;
    const uint32_t I = config_.intermediate_size;
    const uint32_t Q_DIM = config_.q_dim();
    const uint32_t KV_DIM = config_.kv_dim();

    layers_.resize(config_.num_hidden_layers);
    for (uint32_t l = 0; l < config_.num_hidden_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.input_layernorm = weights_.get(p + "input_layernorm.weight");
        lw.q_proj = load_linear_weight(p + "self_attn.q_proj", Q_DIM, H);
        lw.q_bias = weights_.try_get(p + "self_attn.q_proj.bias");
        lw.k_proj = load_linear_weight(p + "self_attn.k_proj", KV_DIM, H);
        lw.k_bias = weights_.try_get(p + "self_attn.k_proj.bias");
        lw.v_proj = load_linear_weight(p + "self_attn.v_proj", KV_DIM, H);
        lw.v_bias = weights_.try_get(p + "self_attn.v_proj.bias");
        lw.o_proj = load_linear_weight(p + "self_attn.o_proj", H, Q_DIM);
        lw.post_attention_layernorm = weights_.get(p + "post_attention_layernorm.weight");
        lw.gate_proj = load_linear_weight(p + "mlp.gate_proj", I, H);
        lw.up_proj = load_linear_weight(p + "mlp.up_proj", I, H);
        lw.down_proj = load_linear_weight(p + "mlp.down_proj", H, I);
    }
}

void TransformerModel::init_pipelines() {
    const std::string suf = (config_.dtype == DType::BF16) ? "_bf16" : "_f16";
    const char* file = "transformer.metal";

    pso_.embedding = &shaders_.get_pipeline(file, "embedding" + suf);
    pso_.rmsnorm = &shaders_.get_pipeline(file, "rmsnorm" + suf);
    pso_.add_rmsnorm = &shaders_.get_pipeline(file, "add_rmsnorm" + suf);
    pso_.rope_kv_append = &shaders_.get_pipeline(file, "rope_kv_append" + suf);
    pso_.attention = &shaders_.get_pipeline(file, "attention" + suf);
    pso_.attention_decode_gqa_split =
        &shaders_.get_pipeline(file, "attention_decode_gqa_split" + suf);
    pso_.attention_decode_gqa_reduce =
        &shaders_.get_pipeline(file, "attention_decode_gqa_reduce" + suf);
    pso_.attention_prefill_tiled =
        &shaders_.get_pipeline(file, "attention_prefill_tiled" + suf);
    pso_.swiglu = &shaders_.get_pipeline(file, "swiglu" + suf);
    pso_.add_inplace = &shaders_.get_pipeline(file, "add_inplace" + suf);
    pso_.linear_gemv = &shaders_.get_pipeline(file, "linear_gemv" + suf);
    pso_.linear_gemv_f32 = &shaders_.get_pipeline(file, "linear_gemv" + suf + "_to_f32");
    pso_.qkv_gemv = &shaders_.get_pipeline(file, "qkv_gemv" + suf);
    pso_.gate_up_swiglu_gemv = &shaders_.get_pipeline(file, "gate_up_swiglu_gemv" + suf);
    pso_.linear_gemm = &shaders_.get_pipeline(file, "linear_gemm" + suf);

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
    }

    auto load_quant_set = [&](QuantPipelines& qp, const std::string& qtag) {
        const char* qfile = "quant.metal";
        qp.embedding = &shaders_.get_pipeline(qfile, "qembedding_" + qtag + suf);
        qp.linear_gemv = &shaders_.get_pipeline(qfile, "qlinear_gemv_" + qtag + suf);
        qp.linear_gemv_f32 = &shaders_.get_pipeline(qfile, "qlinear_gemv_" + qtag + suf + "_to_f32");
        qp.qkv_gemv = &shaders_.get_pipeline(qfile, "qqkv_gemv_" + qtag + suf);
        qp.gate_up_swiglu_gemv = &shaders_.get_pipeline(qfile, "qgate_up_swiglu_gemv_" + qtag + suf);
        qp.linear_gemm = &shaders_.get_pipeline(qfile, "qlinear_gemm_" + qtag + suf);
    };

    if (has_q4) load_quant_set(pso_.q4, "q4");
    if (has_q8) load_quant_set(pso_.q8, "q8");
}

void TransformerModel::init_rope_inv_freq() {
    const uint32_t half_dim = config_.head_dim / 2u;
    inv_freq_buf_ = std::make_unique<metal::Buffer>(
        device_.create_buffer(static_cast<size_t>(half_dim) * sizeof(float),
                              metal::StorageMode::Shared));
    float* out = inv_freq_buf_->data_as<float>();
    rope_mscale_ = 1.0f;

    const double theta = static_cast<double>(config_.rope_theta);
    const double dim = static_cast<double>(config_.head_dim);
    const std::string& rope_type = config_.rope_scaling.type;
    const double factor = static_cast<double>(config_.rope_scaling.factor);

    if (rope_type == "yarn") {
        auto get_mscale = [](double scale, double mscale) -> double {
            if (scale <= 1.0) return 1.0;
            return 0.1 * mscale * std::log(scale) + 1.0;
        };

        if (config_.rope_scaling.attention_factor > 0.0f) {
            rope_mscale_ = config_.rope_scaling.attention_factor;
        } else if (config_.rope_scaling.mscale > 0.0f &&
                   config_.rope_scaling.mscale_all_dim > 0.0f) {
            rope_mscale_ = static_cast<float>(
                get_mscale(factor, static_cast<double>(config_.rope_scaling.mscale)) /
                get_mscale(factor, static_cast<double>(config_.rope_scaling.mscale_all_dim)));
        } else {
            rope_mscale_ = static_cast<float>(get_mscale(factor, 1.0));
        }

        double orig_ctx = static_cast<double>(config_.rope_scaling.original_max_position_embeddings);
        if (orig_ctx <= 0.0) {
            orig_ctx = (factor > 0.0)
                           ? (static_cast<double>(config_.max_position_embeddings) / factor)
                           : static_cast<double>(config_.max_position_embeddings);
        }
        const double beta_fast = static_cast<double>(config_.rope_scaling.beta_fast);
        const double beta_slow = static_cast<double>(config_.rope_scaling.beta_slow);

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
        } else if (is_llama3 && config_.rope_scaling.original_max_position_embeddings > 0) {
            const double orig_ctx =
                static_cast<double>(config_.rope_scaling.original_max_position_embeddings);
            const double low_f = static_cast<double>(config_.rope_scaling.low_freq_factor);
            const double high_f = static_cast<double>(config_.rope_scaling.high_freq_factor);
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

    scratch_->capacity = cap;
    scratch_->token_ids =
        device_.create_buffer(static_cast<size_t>(cap) * sizeof(uint32_t), metal::StorageMode::Shared);
    scratch_->x = device_.create_buffer(static_cast<size_t>(cap) * config_.hidden_size * eb,
                                        metal::StorageMode::Private);
    scratch_->h = device_.create_buffer(static_cast<size_t>(cap) * config_.hidden_size * eb,
                                        metal::StorageMode::Private);
    scratch_->q = device_.create_buffer(static_cast<size_t>(cap) * config_.q_dim() * eb,
                                        metal::StorageMode::Private);
    scratch_->k = device_.create_buffer(static_cast<size_t>(cap) * config_.kv_dim() * eb,
                                        metal::StorageMode::Private);
    scratch_->v = device_.create_buffer(static_cast<size_t>(cap) * config_.kv_dim() * eb,
                                        metal::StorageMode::Private);
    scratch_->attn_out = device_.create_buffer(static_cast<size_t>(cap) * config_.q_dim() * eb,
                                               metal::StorageMode::Private);
    scratch_->proj_out = device_.create_buffer(static_cast<size_t>(cap) * config_.hidden_size * eb,
                                               metal::StorageMode::Private);
    scratch_->gate =
        device_.create_buffer(static_cast<size_t>(cap) * config_.intermediate_size * eb,
                              metal::StorageMode::Private);
    scratch_->up =
        device_.create_buffer(static_cast<size_t>(cap) * config_.intermediate_size * eb,
                              metal::StorageMode::Private);
}

KVCache TransformerModel::create_kv_cache(uint32_t max_seq_len) const {
    return KVCache(device_, config_, max_seq_len);
}

std::span<const float> TransformerModel::logits() const noexcept {
    return {logits_buf_->data_as<const float>(), config_.vocab_size};
}

ForwardStats TransformerModel::forward(std::span<const uint32_t> token_ids, KVCache& kv_cache) {
    if (token_ids.empty()) {
        throw std::invalid_argument("forward() requires at least 1 token");
    }
    if (kv_cache.seq_len() + token_ids.size() > kv_cache.max_seq_len()) {
        throw std::runtime_error("KV cache overflow: seq_len=" +
                                 std::to_string(kv_cache.seq_len()) + " + " +
                                 std::to_string(token_ids.size()) + " > max_seq_len=" +
                                 std::to_string(kv_cache.max_seq_len()));
    }

    if (!config_.is_causal) {
        // Bidirectional models require full cross-token visibility across the entire input.
        return forward_chunk(token_ids, kv_cache, /*compute_logits=*/true);
    }

    ForwardStats total{};
    total.num_tokens = static_cast<uint32_t>(token_ids.size());

    size_t offset = 0;
    while (offset < token_ids.size()) {
        const size_t chunk_len = std::min<size_t>(kPrefillChunkSize, token_ids.size() - offset);
        const bool is_last = (offset + chunk_len == token_ids.size());
        auto st = forward_chunk(token_ids.subspan(offset, chunk_len), kv_cache, is_last);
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
        enc.set_value(5, QuantEmbedParams{H, embed_tokens_.group_size});
        enc.dispatch_threads({packed_H, T, 1}, {std::min(packed_H, 256u), 1, 1});
    } else {
        enc.set_pipeline(*pso_.embedding);
        enc.set_buffer(0, *embed_tokens_.weight.buffer, embed_tokens_.weight.byte_offset);
        enc.set_buffer(1, scratch_->token_ids);
        enc.set_buffer(2, scratch_->x);
        enc.set_value(3, H);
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
        enc.set_pipeline(*pso_.gate_up_swiglu_gemv);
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
        enc.set_pipeline(*qp.gate_up_swiglu_gemv);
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
    enc.set_pipeline(*pso_.swiglu);
    enc.set_buffer(0, scratch_->gate);
    enc.set_buffer(1, scratch_->up);
    enc.set_buffer(2, scratch_->gate);
    enc.set_value(3, I);
    enc.dispatch_threads({I, 1, 1}, {256, 1, 1});
}

void TransformerModel::encode_attention(metal::ComputeEncoder& enc,
                                        uint32_t layer,
                                        uint32_t T,
                                        uint32_t pos_offset,
                                        const KVCache& kv_cache) const {
    const uint32_t HEAD_DIM = config_.head_dim;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
    const uint32_t kv_len = pos_offset + T;
    const bool supported_dim = (HEAD_DIM == 64u || HEAD_DIM == 128u);

    // 1. Decode (T == 1, kv_len >= 128, GQA >= 2): GQA-grouped split-K FlashDecoding
    //    Loads each K/V tile once into threadgroup SRAM for all GQA Q-heads sharing a KV head.
    if (T == 1u && supported_dim && config_.gqa_ratio() >= 2u && kv_len >= 128u) {
        const uint32_t num_splits =
            std::min<uint32_t>(kMaxAttnSplits, std::max<uint32_t>(1u, kv_len / 64u));
        const uint32_t gqa_sgs = std::min<uint32_t>(config_.gqa_ratio(), 8u);
        const AttentionSplitParams sp{
            config_.num_attention_heads,
            config_.num_key_value_heads,
            HEAD_DIM,
            kv_cache.max_seq_len(),
            kv_len,
            num_splits,
            attn_scale,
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

    // 2. Prefill (T >= 8, head_dim == 64 or 128): Tiled FlashAttention-2 (causal & bidirectional)
    if (T >= 8u && supported_dim) {
        enc.set_pipeline(*pso_.attention_prefill_tiled);
        enc.set_buffer(0, scratch_->q);
        enc.set_buffer(1, kv_cache.k_buffer(layer));
        enc.set_buffer(2, kv_cache.v_buffer(layer));
        enc.set_buffer(3, scratch_->attn_out);
        enc.set_value(4, AttentionParams{T, config_.num_attention_heads,
                                         config_.num_key_value_heads, HEAD_DIM,
                                         kv_cache.max_seq_len(), pos_offset, attn_scale,
                                         config_.is_causal ? 1u : 0u});
        enc.dispatch_threadgroups({config_.num_attention_heads, ceil_div(T, 8u), 1}, {32, 8, 1});
        return;
    }

    // 3. Fallback: short-context FlashDecoding / generic head_dim
    const uint32_t attn_sgs = choose_attn_sgs(T, kv_len, HEAD_DIM);
    enc.set_pipeline(*pso_.attention);
    enc.set_buffer(0, scratch_->q);
    enc.set_buffer(1, kv_cache.k_buffer(layer));
    enc.set_buffer(2, kv_cache.v_buffer(layer));
    enc.set_buffer(3, scratch_->attn_out);
    enc.set_value(4, AttentionParams{T, config_.num_attention_heads,
                                     config_.num_key_value_heads, HEAD_DIM,
                                     kv_cache.max_seq_len(), pos_offset, attn_scale,
                                     config_.is_causal ? 1u : 0u});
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
                enc.set_value(3, RmsNormParams{T, H, config_.rms_norm_eps});
                enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});
            } else {
                enc.set_pipeline(*pso_.add_rmsnorm);
                enc.set_buffer(0, scratch_->x);
                enc.set_buffer(1, scratch_->proj_out);
                enc.set_buffer(2, *lw.input_layernorm.buffer, lw.input_layernorm.byte_offset);
                enc.set_buffer(3, scratch_->h);
                enc.set_value(4, RmsNormParams{T, H, config_.rms_norm_eps});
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

            // Fused RoPE (Q in-place, K rotated into k_cache) + V -> v_cache
            enc.set_pipeline(*pso_.rope_kv_append);
            enc.set_buffer(0, scratch_->q);
            enc.set_buffer(1, scratch_->k);
            enc.set_buffer(2, scratch_->v);
            enc.set_buffer(3, kv_cache.k_buffer(l));
            enc.set_buffer(4, kv_cache.v_buffer(l));
            enc.set_buffer(5, *inv_freq_buf_);
            enc.set_value(6, RopeKvParams{T, config_.num_attention_heads,
                                          config_.num_key_value_heads, HEAD_DIM,
                                          kv_cache.max_seq_len(), pos_offset,
                                          rope_mscale_,
                                          config_.rope_scaling.llama_4_scaling_beta,
                                          config_.rope_scaling.original_max_position_embeddings});
            enc.dispatch_threads({HEAD_DIM / 2u,
                                  config_.num_attention_heads + config_.num_key_value_heads,
                                  T},
                                 {std::min(HEAD_DIM / 2u, 32u), 1, 1});

            // GQA Attention (GQA-grouped split-K decode / tiled FlashAttention-2 prefill / fallback)
            encode_attention(enc, l, T, pos_offset, kv_cache);

            // O projection -> proj_out
            encode_linear(enc, scratch_->attn_out, 0, lw.o_proj, nullptr, scratch_->proj_out,
                          T, H, Q_DIM, false);

            // Fused Residual Add + Post-Attention RMSNorm: x += proj_out; h = rmsnorm(x)
            enc.set_pipeline(*pso_.add_rmsnorm);
            enc.set_buffer(0, scratch_->x);
            enc.set_buffer(1, scratch_->proj_out);
            enc.set_buffer(2, *lw.post_attention_layernorm.buffer,
                           lw.post_attention_layernorm.byte_offset);
            enc.set_buffer(3, scratch_->h);
            enc.set_value(4, RmsNormParams{T, H, config_.rms_norm_eps});
            enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});

            // SwiGLU MLP
            if (T == 1u) {
                encode_gate_up_swiglu_decode(enc, lw, I, H);
            } else {
                encode_linear(enc, scratch_->h, 0, lw.gate_proj, nullptr, scratch_->gate, T, I, H, false);
                encode_linear(enc, scratch_->h, 0, lw.up_proj, nullptr, scratch_->up, T, I, H, false);

                const uint32_t ti = T * I;
                enc.set_pipeline(*pso_.swiglu);
                enc.set_buffer(0, scratch_->gate);
                enc.set_buffer(1, scratch_->up);
                enc.set_buffer(2, scratch_->gate);
                enc.set_value(3, ti);
                enc.dispatch_threads({ti, 1, 1}, {256, 1, 1});
            }

            // Down projection: proj_out = gate @ W_down^T
            encode_linear(enc, scratch_->gate, 0, lw.down_proj, nullptr, scratch_->proj_out,
                          T, H, I, false);
        }

        // 3. Final Residual Add + Final RMSNorm & LM Head (last token only -> FP32 logits)
        if (compute_logits) {
            const size_t last_off = static_cast<size_t>(T - 1u) * H * eb;

            enc.set_pipeline(*pso_.add_rmsnorm);
            enc.set_buffer(0, scratch_->x, last_off);
            enc.set_buffer(1, scratch_->proj_out, last_off);
            enc.set_buffer(2, *final_norm_.buffer, final_norm_.byte_offset);
            enc.set_buffer(3, scratch_->h, 0);
            enc.set_value(4, RmsNormParams{1u, H, config_.rms_norm_eps});
            enc.dispatch_threadgroups({1u, 1, 1}, {256, 1, 1});

            encode_linear(enc, scratch_->h, 0, lm_head_, nullptr, *logits_buf_,
                          1u, config_.vocab_size, H, /*out_f32=*/true);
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
    const uint32_t T = static_cast<uint32_t>(token_ids.size());
    const uint32_t pos_offset = kv_cache.seq_len();
    const uint32_t H = config_.hidden_size;
    const uint32_t I = config_.intermediate_size;
    const uint32_t Q_DIM = config_.q_dim();
    const uint32_t KV_DIM = config_.kv_dim();
    const uint32_t HEAD_DIM = config_.head_dim;
    const size_t eb = dtype_size(config_.dtype);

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
                enc.set_value(3, RmsNormParams{T, H, config_.rms_norm_eps});
                enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});
            } else {
                enc.set_pipeline(*pso_.add_rmsnorm);
                enc.set_buffer(0, scratch_->x);
                enc.set_buffer(1, scratch_->proj_out);
                enc.set_buffer(2, *lw.input_layernorm.buffer, lw.input_layernorm.byte_offset);
                enc.set_buffer(3, scratch_->h);
                enc.set_value(4, RmsNormParams{T, H, config_.rms_norm_eps});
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

        pb.rope_kv_ms += run_timed([&](metal::ComputeEncoder& enc) {
            enc.set_pipeline(*pso_.rope_kv_append);
            enc.set_buffer(0, scratch_->q);
            enc.set_buffer(1, scratch_->k);
            enc.set_buffer(2, scratch_->v);
            enc.set_buffer(3, kv_cache.k_buffer(l));
            enc.set_buffer(4, kv_cache.v_buffer(l));
            enc.set_buffer(5, *inv_freq_buf_);
            enc.set_value(6, RopeKvParams{T, config_.num_attention_heads,
                                          config_.num_key_value_heads, HEAD_DIM,
                                          kv_cache.max_seq_len(), pos_offset,
                                          rope_mscale_,
                                          config_.rope_scaling.llama_4_scaling_beta,
                                          config_.rope_scaling.original_max_position_embeddings});
            enc.dispatch_threads({HEAD_DIM / 2u,
                                  config_.num_attention_heads + config_.num_key_value_heads,
                                  T},
                                 {std::min(HEAD_DIM / 2u, 32u), 1, 1});
        });

        pb.attention_ms += run_timed([&](metal::ComputeEncoder& enc) {
            encode_attention(enc, l, T, pos_offset, kv_cache);
        });

        pb.o_proj_ms += run_timed([&](metal::ComputeEncoder& enc) {
            encode_linear(enc, scratch_->attn_out, 0, lw.o_proj, nullptr, scratch_->proj_out,
                          T, H, Q_DIM, false);
        });

        pb.rmsnorm_ms += run_timed([&](metal::ComputeEncoder& enc) {
            enc.set_pipeline(*pso_.add_rmsnorm);
            enc.set_buffer(0, scratch_->x);
            enc.set_buffer(1, scratch_->proj_out);
            enc.set_buffer(2, *lw.post_attention_layernorm.buffer,
                           lw.post_attention_layernorm.byte_offset);
            enc.set_buffer(3, scratch_->h);
            enc.set_value(4, RmsNormParams{T, H, config_.rms_norm_eps});
            enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});
        });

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
                enc.set_pipeline(*pso_.swiglu);
                enc.set_buffer(0, scratch_->gate);
                enc.set_buffer(1, scratch_->up);
                enc.set_buffer(2, scratch_->gate);
                enc.set_value(3, ti);
                enc.dispatch_threads({ti, 1, 1}, {256, 1, 1});
            });
        }

        pb.mlp_down_ms += run_timed([&](metal::ComputeEncoder& enc) {
            encode_linear(enc, scratch_->gate, 0, lw.down_proj, nullptr, scratch_->proj_out,
                          T, H, I, false);
        });
    }

    const size_t last_off = static_cast<size_t>(T - 1u) * H * eb;
    pb.rmsnorm_ms += run_timed([&](metal::ComputeEncoder& enc) {
        enc.set_pipeline(*pso_.add_rmsnorm);
        enc.set_buffer(0, scratch_->x, last_off);
        enc.set_buffer(1, scratch_->proj_out, last_off);
        enc.set_buffer(2, *final_norm_.buffer, final_norm_.byte_offset);
        enc.set_buffer(3, scratch_->h, 0);
        enc.set_value(4, RmsNormParams{1u, H, config_.rms_norm_eps});
        enc.dispatch_threadgroups({1u, 1, 1}, {256, 1, 1});
    });

    pb.lm_head_ms += run_timed([&](metal::ComputeEncoder& enc) {
        encode_linear(enc, scratch_->h, 0, lm_head_, nullptr, *logits_buf_,
                      1u, config_.vocab_size, H, true);
    });

    kv_cache.advance(T);
    pb.total_gpu_ms = pb.embedding_ms + pb.rmsnorm_ms + pb.qkv_proj_ms + pb.rope_kv_ms +
                      pb.attention_ms + pb.o_proj_ms + pb.residual_add_ms + pb.mlp_gate_up_ms +
                      pb.swiglu_ms + pb.mlp_down_ms + pb.lm_head_ms;
    return pb;
}

} // namespace metal_lm
