#include "metal_lm/inkling2_model.h"

#include "metal/metal_context.h"
#include "metal/shader_registry.h"

#include <yyjson.h>

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace metal_lm {

namespace {

// Keep chunk size at 256 so sliding ring capacity = window + 256 = 1280 (200 MiB fixed across
// 40 sliding slots) and FP32 rel_logits scratch = 24 MiB.
constexpr uint32_t kPrefillChunkSize = 256u;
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

std::string read_file_to_string(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open file: " + p.string());
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    if (in.bad()) {
        throw std::runtime_error("Failed while reading file: " + p.string());
    }
    return ss.str();
}

uint32_t opt_u32(yyjson_val* root, const char* key, uint32_t def) {
    yyjson_val* v = yyjson_obj_get(root, key);
    if (!v || !yyjson_is_uint(v)) return def;
    const uint64_t val = yyjson_get_uint(v);
    if (val > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error(std::string("Integer overflow for key in config.json: ") + key);
    }
    return static_cast<uint32_t>(val);
}

float opt_f32(yyjson_val* root, const char* key, float def) {
    yyjson_val* v = yyjson_obj_get(root, key);
    if (!v || !yyjson_is_num(v)) return def;
    const float val = static_cast<float>(yyjson_get_num(v));
    if (!std::isfinite(val)) {
        throw std::runtime_error(std::string("Non-finite float for key in config.json: ") + key);
    }
    return val;
}

std::string opt_str(yyjson_val* root, const char* key, std::string def = {}) {
    yyjson_val* v = yyjson_obj_get(root, key);
    if (!v || !yyjson_is_str(v)) return def;
    return std::string(yyjson_get_str(v), yyjson_get_len(v));
}

struct DocGuard {
    yyjson_doc* d = nullptr;
    ~DocGuard() {
        if (d) yyjson_doc_free(d);
    }
};

// Existing common.metal parameter structs (reused quant.metal / transformer.metal kernels).
struct EmbedParams {
    uint32_t hidden_size;
    float scale;
};

struct QuantEmbedParams {
    uint32_t hidden_size;
    uint32_t group_size;
    float scale;
};

struct GemvParams {
    uint32_t N;
    uint32_t K;
    uint32_t has_bias;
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

struct QuantGemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t group_size;
    uint32_t has_bias;
};

struct RmsNormParams {
    uint32_t rows;
    uint32_t hidden_size;
    float eps;
    float weight_offset;
};

// Exact parameter structs matching src/kernels/inkling2.metal.
struct Inkling2Nvfp4MoeParams {
    uint32_t seq_len;
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t top_k;
    float gate_softcap;
    float up_softcap;
};

struct Inkling2Q4MoeParams {
    uint32_t seq_len;
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t group_size;
    uint32_t top_k;
    float gate_softcap;
    float up_softcap;
};

struct Inkling2MoeRouterLinearParams {
    uint32_t seq_len;
    uint32_t hidden_size;
    uint32_t num_experts;
    uint32_t top_k;
    float route_scale;
};

struct Inkling2MoeReduceParams {
    uint32_t seq_len;
    uint32_t hidden_size;
    uint32_t top_k;
};

struct Inkling2SconvParams {
    uint32_t seq_len;
    uint32_t channels;
    uint32_t kernel_size;
    float inv_scale;
    uint32_t num_heads;
    uint32_t head_dim;
};

struct Inkling2HeadNormParams {
    uint32_t seq_len;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t pos_offset;
    float threshold;
    float eps;
    uint32_t apply_logscale;
    float log_alpha;
    float log_n_floor;
};

struct Inkling2RelLogitsParams {
    uint32_t seq_len;
    uint32_t num_q_heads;
    uint32_t d_rel;
    uint32_t rel_extent;
};

struct Inkling2KvAppendParams {
    uint32_t seq_len;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t kv_cap;
    uint32_t pos_offset;
    uint32_t is_ring;
};

struct Inkling2AttentionParams {
    uint32_t seq_len;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t kv_cap;
    uint32_t pos_offset;
    uint32_t window_size;
    uint32_t is_ring;
    uint32_t rel_extent;
    float scale;
};

struct Inkling2AttentionSplitParams {
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t kv_cap;
    uint32_t kv_len;
    uint32_t num_splits;
    uint32_t window_size;
    uint32_t is_ring;
    uint32_t rel_extent;
    float scale;
};

struct Inkling2AttnResParams {
    uint32_t seq_len;
    uint32_t hidden_size;
    uint32_t num_blocks;
    uint32_t num_queries;
    float eps;
    float scale;
};

struct Inkling2RmsNormParams {
    uint32_t rows;
    uint32_t hidden_size;
    float eps;
};

struct Inkling2ElemParams {
    uint32_t n;
};

struct Inkling2SoftcapParams {
    uint32_t n;
    float cap;
};

struct Inkling2LayerNormParams {
    uint32_t rows;
    uint32_t hidden_size;
    float eps;
};

struct Inkling2VitPosParams {
    uint32_t num_patches;
    uint32_t grid_h;
    uint32_t grid_w;
    uint32_t hidden_size;
    uint32_t pos_side;
};

struct Inkling2VitRopeParams {
    uint32_t seq_len;
    uint32_t grid_h;
    uint32_t grid_w;
    uint32_t num_heads;
    uint32_t head_dim;
    float rope_theta;
};

struct Inkling2VitAttnParams {
    uint32_t seq_len;
    uint32_t num_heads;
    uint32_t head_dim;
    float scale;
};

struct Inkling2LayerScaleParams {
    uint32_t rows;
    uint32_t hidden_size;
};

struct Inkling2VitMergeParams {
    uint32_t num_tokens;
    uint32_t hidden_size;
};

struct Inkling2SpliceParams {
    uint32_t seq_len;
    uint32_t hidden_size;
};

} // namespace

// ============================================================================
// Inkling2Config
// ============================================================================

bool Inkling2Config::is_inkling2_config(const std::filesystem::path& config_path) {
    if (!std::filesystem::exists(config_path)) return false;
    std::string raw;
    try {
        raw = read_file_to_string(config_path);
    } catch (...) {
        return false;
    }
    yyjson_read_err err{};
    DocGuard guard{yyjson_read_opts(raw.data(), raw.size(), 0, nullptr, &err)};
    if (!guard.d) return false;
    yyjson_val* root = yyjson_doc_get_root(guard.d);
    if (!root || !yyjson_is_obj(root)) return false;

    const std::string mt = opt_str(root, "model_type");
    if (mt == "inkling2_loop" || mt == "inkling2_loop_text") return true;
    if (yyjson_val* tc = yyjson_obj_get(root, "text_config"); tc && yyjson_is_obj(tc)) {
        const std::string tmt = opt_str(tc, "model_type");
        if (tmt == "inkling2_loop" || tmt == "inkling2_loop_text") return true;
    }
    return false;
}

Inkling2Config Inkling2Config::load_from_file(const std::filesystem::path& config_path) {
    std::string raw = read_file_to_string(config_path);
    yyjson_read_err err{};
    DocGuard guard{yyjson_read_opts(raw.data(), raw.size(), 0, nullptr, &err)};
    if (!guard.d) {
        throw std::runtime_error("Failed to parse " + config_path.string() + ": " +
                                 (err.msg ? err.msg : "json error"));
    }
    yyjson_val* root = yyjson_doc_get_root(guard.d);
    if (!root || !yyjson_is_obj(root)) {
        throw std::runtime_error("config.json root is not a JSON object");
    }
    yyjson_val* tc = yyjson_obj_get(root, "text_config");
    yyjson_val* tr = (tc && yyjson_is_obj(tc)) ? tc : root;

    Inkling2Config cfg;
    cfg.model_type = opt_str(root, "model_type", opt_str(tr, "model_type", "inkling2_loop"));
    if (yyjson_val* archs = yyjson_obj_get(root, "architectures");
        archs && yyjson_is_arr(archs) && yyjson_arr_size(archs) > 0) {
        yyjson_val* first = yyjson_arr_get_first(archs);
        if (first && yyjson_is_str(first)) {
            cfg.architecture.assign(yyjson_get_str(first), yyjson_get_len(first));
        }
    }
    cfg.format = opt_str(root, "metal_lm_inkling2_format", "");

    cfg.vocab_size = opt_u32(tr, "vocab_size", cfg.vocab_size);
    cfg.unpadded_vocab_size = opt_u32(tr, "unpadded_vocab_size", cfg.vocab_size);
    cfg.hidden_size = opt_u32(tr, "hidden_size", cfg.hidden_size);
    cfg.num_hidden_layers = opt_u32(tr, "num_hidden_layers", cfg.num_hidden_layers);
    cfg.num_attention_heads = opt_u32(tr, "num_attention_heads", cfg.num_attention_heads);
    cfg.num_key_value_heads = opt_u32(tr, "num_key_value_heads", cfg.num_key_value_heads);
    cfg.head_dim = opt_u32(tr, "head_dim", cfg.head_dim);
    cfg.d_rel = opt_u32(tr, "d_rel", cfg.d_rel);
    cfg.rel_extent = opt_u32(tr, "rel_extent", cfg.rel_extent);
    cfg.sliding_window_size = opt_u32(tr, "sliding_window_size", cfg.sliding_window_size);
    cfg.sconv_kernel_size = opt_u32(tr, "sconv_kernel_size", cfg.sconv_kernel_size);
    cfg.n_layers_per_attn_res_block =
        opt_u32(tr, "n_layers_per_attn_res_block", cfg.n_layers_per_attn_res_block);
    cfg.n_routed_experts = opt_u32(tr, "n_routed_experts", cfg.n_routed_experts);
    cfg.num_experts_per_tok = opt_u32(tr, "num_experts_per_tok", cfg.num_experts_per_tok);
    cfg.intermediate_size = opt_u32(tr, "intermediate_size", cfg.intermediate_size);
    cfg.max_position_embeddings = opt_u32(
        tr, "model_max_length",
        opt_u32(tr, "max_position_embeddings", cfg.max_position_embeddings));

    cfg.log_scaling_n_floor = opt_u32(tr, "log_scaling_n_floor", cfg.log_scaling_n_floor);
    cfg.log_scaling_alpha = opt_f32(tr, "log_scaling_alpha", cfg.log_scaling_alpha);
    cfg.rms_norm_eps = opt_f32(tr, "rms_norm_eps", cfg.rms_norm_eps);
    cfg.qk_l2_clip_threshold = opt_f32(tr, "qk_l2_clip_threshold", cfg.qk_l2_clip_threshold);
    cfg.rel_l2_clip_threshold = opt_f32(tr, "rel_l2_clip_threshold", cfg.rel_l2_clip_threshold);
    cfg.mlp_gate_softcap = opt_f32(tr, "mlp_gate_softcap", cfg.mlp_gate_softcap);
    cfg.mlp_up_softcap = opt_f32(tr, "mlp_up_softcap", cfg.mlp_up_softcap);
    cfg.route_scale = opt_f32(tr, "route_scale", cfg.route_scale);
    cfg.final_logit_softcapping =
        opt_f32(tr, "final_logit_softcapping", cfg.final_logit_softcapping);

    if (yyjson_val* lc = yyjson_obj_get(tr, "loop_config"); lc && yyjson_is_obj(lc)) {
        cfg.loop_start = opt_u32(lc, "core_start", cfg.loop_start);
        cfg.loop_end = opt_u32(lc, "core_end", cfg.loop_end);
        cfg.loop_num_passes = opt_u32(lc, "num_passes", cfg.loop_num_passes);
        cfg.loop_gate_rank = opt_u32(lc, "gate_rank", cfg.loop_gate_rank);
    } else {
        cfg.loop_start = 0u;
        cfg.loop_end = 0u;
        cfg.loop_num_passes = 1u;
    }

    cfg.layer_is_local.assign(cfg.num_hidden_layers, false);
    if (yyjson_val* ids = yyjson_obj_get(tr, "local_layer_ids"); ids && yyjson_is_arr(ids)) {
        size_t idx = 0, max = 0;
        yyjson_val* item = nullptr;
        yyjson_arr_foreach(ids, idx, max, item) {
            if (yyjson_is_uint(item)) {
                const uint64_t lid = yyjson_get_uint(item);
                if (lid < cfg.layer_is_local.size()) cfg.layer_is_local[lid] = true;
            }
        }
    } else {
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            cfg.layer_is_local[l] = cfg.n_layers_per_attn_res_block > 0u &&
                                    ((l + 1u) % cfg.n_layers_per_attn_res_block) != 0u;
        }
    }

    cfg.eos_token_ids.clear();
    yyjson_val* eos = yyjson_obj_get(root, "eos_token_id");
    if (!eos) eos = yyjson_obj_get(tr, "eos_token_id");
    if (eos && yyjson_is_uint(eos)) {
        cfg.eos_token_ids.push_back(static_cast<int32_t>(yyjson_get_uint(eos)));
    } else if (eos && yyjson_is_arr(eos)) {
        size_t idx = 0, max = 0;
        yyjson_val* item = nullptr;
        yyjson_arr_foreach(eos, idx, max, item) {
            if (yyjson_is_uint(item)) {
                cfg.eos_token_ids.push_back(static_cast<int32_t>(yyjson_get_uint(item)));
            }
        }
    }
    if (cfg.eos_token_ids.empty()) {
        cfg.eos_token_ids.push_back(200006);
    }

    if (yyjson_val* bos = yyjson_obj_get(root, "bos_token_id"); bos && yyjson_is_uint(bos)) {
        cfg.bos_token_id = static_cast<int32_t>(yyjson_get_uint(bos));
    }

    if (yyjson_val* vc = yyjson_obj_get(root, "vision_config"); vc && yyjson_is_obj(vc)) {
        auto& v = cfg.vision;
        v.hidden_size = opt_u32(vc, "hidden_size", v.hidden_size);
        v.num_hidden_layers = opt_u32(vc, "num_hidden_layers", v.num_hidden_layers);
        v.num_attention_heads = opt_u32(vc, "num_attention_heads", v.num_attention_heads);
        const float mlp_ratio = opt_f32(vc, "mlp_ratio", 4.0f);
        v.intermediate_size = opt_u32(
            vc, "intermediate_size",
            static_cast<uint32_t>(std::lround(static_cast<double>(v.hidden_size) * mlp_ratio)));
        v.projection_hidden_dim = opt_u32(vc, "projection_hidden_dim", v.projection_hidden_dim);
        v.text_hidden_size = opt_u32(vc, "text_hidden_size", cfg.hidden_size);
        v.patch_size = opt_u32(vc, "native_patch_size",
                               opt_u32(vc, "patch_size", v.patch_size));
        v.spatial_merge_size = opt_u32(vc, "adapter_merge_size",
                                       opt_u32(vc, "spatial_merge_size", v.spatial_merge_size));
        v.posemb_grid_size = opt_u32(vc, "posemb_grid_size", v.posemb_grid_size);
        v.layer_norm_eps = opt_f32(vc, "layer_norm_eps", v.layer_norm_eps);
        v.rope_theta = opt_f32(vc, "rope_theta", v.rope_theta);
    } else {
        cfg.vision.text_hidden_size = cfg.hidden_size;
    }

    if (cfg.hidden_size == 0u || cfg.num_hidden_layers == 0u ||
        cfg.num_attention_heads == 0u || cfg.num_key_value_heads == 0u ||
        cfg.head_dim == 0u || cfg.unpadded_vocab_size == 0u) {
        throw std::runtime_error("Invalid zero dimension in Inkling2 config.json");
    }
    if (cfg.unpadded_vocab_size > cfg.vocab_size) {
        throw std::runtime_error("Inkling2 unpadded_vocab_size exceeds vocab_size");
    }
    if (cfg.num_attention_heads % cfg.num_key_value_heads != 0u) {
        throw std::runtime_error("Inkling2 num_attention_heads not divisible by num_key_value_heads");
    }
    if (cfg.loop_num_passes > 1u &&
        (cfg.loop_start >= cfg.loop_end || cfg.loop_end > cfg.num_hidden_layers)) {
        throw std::runtime_error("Invalid Inkling2 loop_config layer range");
    }
    return cfg;
}

Inkling2Config Inkling2Config::load_from_dir(const std::filesystem::path& model_dir) {
    Inkling2Config cfg = load_from_file(model_dir / "config.json");
    const auto gen_path = model_dir / "generation_config.json";
    if (std::filesystem::exists(gen_path)) {
        try {
            std::string raw = read_file_to_string(gen_path);
            yyjson_read_err err{};
            DocGuard guard{yyjson_read_opts(raw.data(), raw.size(), 0, nullptr, &err)};
            if (guard.d) {
                yyjson_val* root = yyjson_doc_get_root(guard.d);
                if (yyjson_val* eos = yyjson_obj_get(root, "eos_token_id")) {
                    auto add_eos = [&](int32_t id) {
                        if (std::find(cfg.eos_token_ids.begin(), cfg.eos_token_ids.end(), id) ==
                            cfg.eos_token_ids.end()) {
                            cfg.eos_token_ids.push_back(id);
                        }
                    };
                    if (yyjson_is_uint(eos)) {
                        add_eos(static_cast<int32_t>(yyjson_get_uint(eos)));
                    } else if (yyjson_is_arr(eos)) {
                        size_t idx = 0, max = 0;
                        yyjson_val* item = nullptr;
                        yyjson_arr_foreach(eos, idx, max, item) {
                            if (yyjson_is_uint(item)) {
                                add_eos(static_cast<int32_t>(yyjson_get_uint(item)));
                            }
                        }
                    }
                }
            }
        } catch (...) {
        }
    }
    return cfg;
}

ModelConfig Inkling2Config::to_model_config() const {
    ModelConfig mc;
    mc.model_type = model_type;
    mc.architecture = architecture;
    mc.vocab_size = unpadded_vocab_size;
    mc.hidden_size = hidden_size;
    mc.intermediate_size = intermediate_size;
    mc.num_hidden_layers = num_hidden_layers;
    mc.num_attention_heads = num_attention_heads;
    mc.num_key_value_heads = num_key_value_heads;
    mc.head_dim = head_dim;
    mc.max_position_embeddings = max_position_embeddings;
    mc.rms_norm_eps = rms_norm_eps;
    mc.tie_word_embeddings = false;
    mc.is_causal = true;
    mc.final_logit_softcapping = final_logit_softcapping;
    mc.sliding_window = sliding_window_size;
    mc.num_experts = n_routed_experts;
    mc.num_experts_per_tok = num_experts_per_tok;
    mc.moe_intermediate_size = intermediate_size;
    mc.dtype = dtype;
    mc.bos_token_id = bos_token_id;
    mc.eos_token_ids = eos_token_ids;
    return mc;
}

// ============================================================================
// Inkling2Cache (decoupled 48-slot ring KV + FP32 short-conv states)
// ============================================================================

struct Inkling2Cache::SlotBuffers {
    metal::Buffer k;
    metal::Buffer v;
    metal::Buffer conv[4]; // 0:k, 1:v, 2:attn, 3:mlp (FP32 [k-1, C])
    uint32_t capacity = 0;
    bool is_ring = false;
};

Inkling2Cache::Inkling2Cache(const metal::Device& device,
                             const Inkling2Config& config,
                             uint32_t max_seq_len)
    : num_slots_(config.num_logical_layers()),
      max_seq_len_(max_seq_len) {
    if (max_seq_len == 0u) {
        throw std::invalid_argument("Inkling2Cache max_seq_len must be > 0");
    }
    if (config.sconv_kernel_size < 2u) {
        throw std::invalid_argument("Inkling2Cache sconv_kernel_size must be >= 2");
    }

    const size_t elem_b = dtype_size(config.dtype);
    const uint32_t state_len = config.sconv_kernel_size - 1u;
    const size_t kv_conv_bytes =
        checked_mul_size(checked_mul_size(config.kv_dim(), state_len, "kv conv"),
                         sizeof(float), "kv conv");
    const size_t h_conv_bytes =
        checked_mul_size(checked_mul_size(config.hidden_size, state_len, "h conv"),
                         sizeof(float), "h conv");

    slots_.resize(num_slots_);

    // Give ring-buffered sliding slots `window_size + kPrefillChunkSize` headroom so multi-token
    // prefill chunks never overwrite slots still needed by earlier queries in the same chunk.
    const uint32_t ring_cap_target = config.sliding_window_size + kPrefillChunkSize;

    auto alloc_slot = [&](uint32_t slot, bool is_local) {
        const uint32_t cap = is_local
                                 ? std::min<uint32_t>(max_seq_len, ring_cap_target)
                                 : max_seq_len;
        size_t per_kv_buf =
            checked_mul_size(config.num_key_value_heads, cap, "inkling2 kv");
        per_kv_buf = checked_mul_size(per_kv_buf, config.head_dim, "inkling2 kv");
        per_kv_buf = checked_mul_size(per_kv_buf, elem_b, "inkling2 kv");

        auto& sb = slots_.at(slot);
        sb.capacity = cap;
        sb.is_ring = is_local && (cap < max_seq_len);
        sb.k = device.create_buffer(per_kv_buf, metal::StorageMode::Private);
        sb.v = device.create_buffer(per_kv_buf, metal::StorageMode::Private);
        // Shared storage makes reset() a zero-overhead CPU memset (3.66 MiB total across 48 slots).
        sb.conv[0] = device.create_buffer(kv_conv_bytes, metal::StorageMode::Shared);
        sb.conv[1] = device.create_buffer(kv_conv_bytes, metal::StorageMode::Shared);
        sb.conv[2] = device.create_buffer(h_conv_bytes, metal::StorageMode::Shared);
        sb.conv[3] = device.create_buffer(h_conv_bytes, metal::StorageMode::Shared);
        kv_bytes_ += 2u * per_kv_buf;
        conv_bytes_ += 2u * kv_conv_bytes + 2u * h_conv_bytes;
    };

    for (uint32_t l = 0; l < config.num_hidden_layers; ++l) {
        alloc_slot(l, config.is_local_layer(l));
    }
    for (uint32_t p = 1; p < config.loop_num_passes; ++p) {
        for (uint32_t l = config.loop_start; l < config.loop_end; ++l) {
            alloc_slot(config.logical_slot(l, p), config.is_local_layer(l));
        }
    }
    reset();
}

Inkling2Cache::~Inkling2Cache() = default;
Inkling2Cache::Inkling2Cache(Inkling2Cache&&) noexcept = default;
Inkling2Cache& Inkling2Cache::operator=(Inkling2Cache&&) noexcept = default;

void Inkling2Cache::reset() noexcept {
    seq_len_ = 0u;
    for (auto& sb : slots_) {
        for (int c = 0; c < 4; ++c) {
            if (sb.conv[c].valid() && sb.conv[c].data()) {
                std::memset(sb.conv[c].data(), 0, sb.conv[c].size());
            }
        }
    }
}

uint32_t Inkling2Cache::slot_capacity(uint32_t slot) const {
    return slots_.at(slot).capacity;
}

bool Inkling2Cache::slot_is_ring(uint32_t slot) const {
    return slots_.at(slot).is_ring;
}

const metal::Buffer& Inkling2Cache::k_buffer(uint32_t slot) const {
    return slots_.at(slot).k;
}

const metal::Buffer& Inkling2Cache::v_buffer(uint32_t slot) const {
    return slots_.at(slot).v;
}

const metal::Buffer& Inkling2Cache::conv_state(uint32_t slot, uint32_t conv_idx) const {
    return slots_.at(slot).conv[conv_idx];
}

// ============================================================================
// Inkling2Model
// ============================================================================

struct Inkling2Model::Pipelines {
    // Reused from transformer.metal
    const metal::ComputePipeline* embedding_bf16 = nullptr;
    const metal::ComputePipeline* linear_gemv_bf16 = nullptr;
    const metal::ComputePipeline* linear_gemv_bf16_to_f32 = nullptr;
    const metal::ComputePipeline* linear_gemm_bf16 = nullptr;
    // Reused from quant.metal (Q8_G64)
    const metal::ComputePipeline* qembedding_q8_bf16 = nullptr;
    const metal::ComputePipeline* qlinear_gemv_q8_bf16 = nullptr;
    const metal::ComputePipeline* qlinear_gemv_q8_bf16_to_f32 = nullptr;
    const metal::ComputePipeline* qlinear_gemm_q8_bf16 = nullptr;
    // Inkling-2-specific kernels (src/kernels/inkling2.metal)
    const metal::ComputePipeline* nvfp4_moe_w13_situ = nullptr;
    const metal::ComputePipeline* nvfp4_moe_w2 = nullptr;
    const metal::ComputePipeline* q4g64_moe_w13_situ = nullptr;
    const metal::ComputePipeline* q4g64_moe_w2 = nullptr;
    const metal::ComputePipeline* moe_router_linear_topk = nullptr;
    const metal::ComputePipeline* moe_weighted_reduce = nullptr;
    const metal::ComputePipeline* sconv_static = nullptr;
    const metal::ComputePipeline* sconv_dynamic = nullptr;
    const metal::ComputePipeline* qk_norm_logscale = nullptr;
    const metal::ComputePipeline* rel_norm_logscale = nullptr;
    const metal::ComputePipeline* l2_clip = nullptr;
    const metal::ComputePipeline* v_rmsnorm = nullptr;
    const metal::ComputePipeline* rel_logits = nullptr;
    const metal::ComputePipeline* kv_append = nullptr;
    const metal::ComputePipeline* attention = nullptr;
    const metal::ComputePipeline* attention_decode_split = nullptr;
    const metal::ComputePipeline* attention_decode_reduce = nullptr;
    const metal::ComputePipeline* attn_gate = nullptr;
    const metal::ComputePipeline* attn_res = nullptr;
    const metal::ComputePipeline* message_gate_prep = nullptr;
    const metal::ComputePipeline* message_gate = nullptr;
    const metal::ComputePipeline* rmsnorm = nullptr;
    const metal::ComputePipeline* add = nullptr;
    const metal::ComputePipeline* softcap_f32 = nullptr;
    // Vision tower kernels (src/kernels/inkling2.metal)
    const metal::ComputePipeline* layernorm = nullptr;
    const metal::ComputePipeline* vit_pos_add_cls = nullptr;
    const metal::ComputePipeline* vit_rope_2d = nullptr;
    const metal::ComputePipeline* vit_attention = nullptr;
    const metal::ComputePipeline* exact_gelu = nullptr;
    const metal::ComputePipeline* layerscale_add = nullptr;
    const metal::ComputePipeline* vit_merge_concat = nullptr;
    const metal::ComputePipeline* splice_vision = nullptr;
};

struct Inkling2Model::Scratchpad {
    uint32_t capacity = 0;
    metal::Buffer token_ids;       // Shared [cap] u32
    metal::Buffer h;               // Private [cap, H] bf16
    metal::Buffer pre_loop_h;      // Private [cap, H] bf16
    metal::Buffer block_states;    // Private [max_blocks, cap, H] bf16
    metal::Buffer msg_states;      // Private [max_blocks + 1, cap, H] bf16
    metal::Buffer messages;        // Private [4, cap, H] bf16
    metal::Buffer attn_in;         // Private [3, cap, H] bf16
    metal::Buffer h_q;             // Private [cap, H] bf16
    metal::Buffer h_k;             // Private [cap, H] bf16
    metal::Buffer h_v;             // Private [cap, H] bf16
    metal::Buffer q;               // Private [cap, q_dim] bf16
    metal::Buffer k;               // Private [cap, kv_dim] bf16
    metal::Buffer v;               // Private [cap, kv_dim] bf16
    metal::Buffer rel_states;      // Private [cap, rel_dim] bf16
    metal::Buffer rel_logits;      // Private [cap, num_heads, rel_extent] f32
    metal::Buffer sinks;           // Private [cap, num_heads] bf16
    metal::Buffer gate_attn;       // Private [cap, q_dim] bf16
    metal::Buffer attn_out;        // Private [cap, q_dim] bf16
    metal::Buffer attn_partial_o;  // Private [num_heads, kMaxAttnSplits, head_dim] f32
    metal::Buffer attn_partial_m;  // Private [num_heads, kMaxAttnSplits] f32
    metal::Buffer attn_partial_l;  // Private [num_heads, kMaxAttnSplits] f32
    metal::Buffer attn_out_h;      // Private [cap, H] bf16
    metal::Buffer residual;        // Private [cap, H] bf16
    metal::Buffer mlp_in;          // Private [cap, H] bf16
    metal::Buffer mlp_h;           // Private [cap, H] bf16
    metal::Buffer mlp_out_h;       // Private [cap, H] bf16
    metal::Buffer mg_cat;          // Private [cap, 2 * H] bf16
    metal::Buffer mg_u;            // Private [cap, gate_rank] bf16
    metal::Buffer mg_forget;       // Private [cap, H] bf16
    metal::Buffer mg_gain;         // Private [cap, H] bf16
    metal::Buffer mg_tmp;          // Private [cap, H] bf16
    metal::Buffer dyn_w;           // Private [cap, num_kv_heads * k] bf16
    metal::Buffer expert_ids;      // Private [cap, top_k] u32
    metal::Buffer expert_weights;  // Private [cap, top_k] f32
    metal::Buffer moe_act;         // Private [cap * top_k, I] bf16
    metal::Buffer moe_out;         // Private [cap * top_k, H] bf16
    metal::Buffer vis_row_idx;     // Shared [cap] i32
};

std::unique_ptr<Inkling2Model> Inkling2Model::load(const metal::Device& device,
                                                   metal::ShaderRegistry& shaders,
                                                   const std::filesystem::path& model_dir) {
    auto cfg = Inkling2Config::load_from_dir(model_dir);
    auto sf = SafetensorsModel::load_from_dir(device, model_dir);
    return std::unique_ptr<Inkling2Model>(
        new Inkling2Model(device, shaders, std::move(cfg), std::move(sf)));
}

Inkling2Model::Inkling2Model(const metal::Device& device,
                             metal::ShaderRegistry& shaders,
                             Inkling2Config config,
                             SafetensorsModel weights)
    : device_(device),
      shaders_(shaders),
      config_(std::move(config)),
      weights_(std::move(weights)),
      pso_(std::make_unique<Pipelines>()),
      scratch_(std::make_unique<Scratchpad>()) {
    init_weights();
    init_vision_weights();
    init_pipelines();

    dummy_bias_buf_ =
        std::make_unique<metal::Buffer>(device_.create_buffer(16, metal::StorageMode::Private));
    logits_buf_ = std::make_unique<metal::Buffer>(
        device_.create_buffer(static_cast<size_t>(config_.unpadded_vocab_size) * sizeof(float),
                              metal::StorageMode::Shared));
    ensure_scratch(1u);
}

Inkling2Model::~Inkling2Model() = default;

QuantLinearWeight Inkling2Model::load_linear_weight(const std::string& weight_name,
                                                    const std::string& sb_prefix,
                                                    uint32_t expected_N,
                                                    uint32_t expected_K) {
    QuantLinearWeight qw;
    qw.weight = weights_.get(weight_name);

    const TensorView* sc = weights_.try_get(sb_prefix + ".scales");
    const TensorView* bi = weights_.try_get(sb_prefix + ".biases");
    if (sc && bi && qw.weight.dtype == DType::U32) {
        if (qw.weight.ndim() != 2 || sc->ndim() != 2 || bi->ndim() != 2) {
            throw std::runtime_error("Quantized Inkling2 tensor must be 2D: " + weight_name);
        }
        if (qw.weight.dim(0) != static_cast<int64_t>(expected_N) ||
            sc->dim(0) != static_cast<int64_t>(expected_N) ||
            bi->dim(0) != static_cast<int64_t>(expected_N)) {
            throw std::runtime_error("Quantized Inkling2 row mismatch: " + weight_name);
        }
        if (sc->dtype != DType::BF16 || bi->dtype != DType::BF16) {
            throw std::runtime_error("Quantized Inkling2 scales/biases must be BF16: " + weight_name);
        }
        const uint32_t packed_K = static_cast<uint32_t>(qw.weight.dim(1));
        const uint32_t num_groups = static_cast<uint32_t>(sc->dim(1));
        if (packed_K == 0u || num_groups == 0u ||
            (expected_K % packed_K) != 0u || (expected_K % num_groups) != 0u ||
            bi->dim(1) != sc->dim(1)) {
            throw std::runtime_error("Invalid quantized shape for " + weight_name);
        }
        const uint32_t pack = expected_K / packed_K;
        if (pack != 4u && pack != 8u) {
            throw std::runtime_error("Unsupported pack factor for " + weight_name);
        }
        qw.bits = 32u / pack;
        qw.group_size = expected_K / num_groups;
        qw.scales = *sc;
        qw.biases = *bi;
        return qw;
    }

    if (qw.weight.dtype != DType::BF16 || qw.weight.ndim() != 2 ||
        qw.weight.dim(0) != static_cast<int64_t>(expected_N) ||
        qw.weight.dim(1) != static_cast<int64_t>(expected_K)) {
        throw std::runtime_error("Dense Inkling2 BF16 weight mismatch: " + weight_name);
    }
    return qw;
}

Inkling2Model::ExpertWeights Inkling2Model::load_expert_weights(const std::string& pfx,
                                                                uint32_t layer_idx) {
    const uint32_t E = config_.n_routed_experts;
    const uint32_t H = config_.hidden_size;
    const uint32_t I = config_.intermediate_size;
    const std::string ep = pfx + "mlp.experts.";

    ExpertWeights ew;
    ew.w13_weight = weights_.get(ep + "w13_weight");
    ew.w2_weight = weights_.get(ep + "w2_weight");

    if (ew.w13_weight.dtype == DType::U8 && ew.w2_weight.dtype == DType::U8) {
        ew.format = ExpertFormat::NVFP4;
        ew.group_size = 16u;
        ew.w13_scales = weights_.get(ep + "w13_weight_scale");
        ew.w13_amax = weights_.get(ep + "w13_weight_amax");
        ew.w13_outer_scale_denom = weights_.get(ep + "w13_weight_outer_scale_denominator");
        ew.w2_scales = weights_.get(ep + "w2_weight_scale");
        ew.w2_amax = weights_.get(ep + "w2_weight_amax");
        ew.w2_outer_scale_denom = weights_.get(ep + "w2_weight_outer_scale_denominator");

        if (ew.w13_weight.ndim() != 3 || ew.w13_weight.dim(0) != E ||
            ew.w13_weight.dim(1) != 2 * I || ew.w13_weight.dim(2) != H / 2 ||
            ew.w13_scales.dtype != DType::F8_E4M3 ||
            ew.w13_scales.dim(2) != H / 16 ||
            ew.w13_amax.dtype != DType::F32 || ew.w13_amax.dim(0) != E ||
            ew.w13_outer_scale_denom.dtype != DType::F32) {
            throw std::runtime_error("Invalid NVFP4 w13 shapes/dtypes at layer " +
                                     std::to_string(layer_idx));
        }
        if (ew.w2_weight.ndim() != 3 || ew.w2_weight.dim(0) != E ||
            ew.w2_weight.dim(1) != H || ew.w2_weight.dim(2) != I / 2 ||
            ew.w2_scales.dtype != DType::F8_E4M3 ||
            ew.w2_scales.dim(2) != I / 16 ||
            ew.w2_amax.dtype != DType::F32 || ew.w2_amax.dim(0) != E ||
            ew.w2_outer_scale_denom.dtype != DType::F32) {
            throw std::runtime_error("Invalid NVFP4 w2 shapes/dtypes at layer " +
                                     std::to_string(layer_idx));
        }
        return ew;
    }

    if (ew.w13_weight.dtype == DType::U32 && ew.w2_weight.dtype == DType::U32) {
        ew.format = ExpertFormat::Q4_G64;
        ew.group_size = 64u;
        ew.w13_scales = weights_.get(ep + "w13_weight.scales");
        ew.w13_biases = weights_.get(ep + "w13_weight.biases");
        ew.w2_scales = weights_.get(ep + "w2_weight.scales");
        ew.w2_biases = weights_.get(ep + "w2_weight.biases");

        if (ew.w13_weight.ndim() != 3 || ew.w13_weight.dim(0) != E ||
            ew.w13_weight.dim(1) != 2 * I || ew.w13_weight.dim(2) != H / 8 ||
            ew.w13_scales.dtype != DType::BF16 || ew.w13_biases.dtype != DType::BF16 ||
            ew.w13_scales.dim(2) != H / 64 || ew.w13_biases.dim(2) != H / 64) {
            throw std::runtime_error("Invalid Q4_G64 w13 shapes/dtypes at layer " +
                                     std::to_string(layer_idx));
        }
        if (ew.w2_weight.ndim() != 3 || ew.w2_weight.dim(0) != E ||
            ew.w2_weight.dim(1) != H || ew.w2_weight.dim(2) != I / 8 ||
            ew.w2_scales.dtype != DType::BF16 || ew.w2_biases.dtype != DType::BF16 ||
            ew.w2_scales.dim(2) != I / 64 || ew.w2_biases.dim(2) != I / 64) {
            throw std::runtime_error("Invalid Q4_G64 w2 shapes/dtypes at layer " +
                                     std::to_string(layer_idx));
        }
        return ew;
    }

    throw std::runtime_error("Unsupported Inkling2 expert weight dtype at layer " +
                             std::to_string(layer_idx));
}

void Inkling2Model::init_weights() {
    const uint32_t H = config_.hidden_size;
    const uint32_t Q_DIM = config_.q_dim();
    const uint32_t KV_DIM = config_.kv_dim();
    const uint32_t R_DIM = config_.rel_dim();
    const uint32_t E = config_.n_routed_experts;
    const uint32_t R = config_.loop_gate_rank;

    embed_tokens_ = load_linear_weight("model.llm.embed.weight", "model.llm.embed",
                                       config_.vocab_size, H);
    embed_norm_ = weights_.get("model.llm.embed_norm.weight");
    final_norm_ = weights_.get("model.llm.norm.weight");
    output_res_q_ = weights_.get("model.llm.attn_res.output_query");

    // Unembed is sliced to [unpadded_vocab_size, H] in converted checkpoint; also handle raw padded.
    const TensorView& uw = weights_.get("model.llm.unembed.weight");
    const uint32_t uw_rows = static_cast<uint32_t>(uw.dim(0));
    if (uw_rows != config_.unpadded_vocab_size && uw_rows != config_.vocab_size) {
        throw std::runtime_error("Unexpected unembed row count: " + std::to_string(uw_rows));
    }
    unembed_ = load_linear_weight("model.llm.unembed.weight", "model.llm.unembed", uw_rows, H);
    if (uw_rows == config_.vocab_size && config_.unpadded_vocab_size < config_.vocab_size) {
        auto slice_rows = [&](TensorView& tv, size_t cols) {
            tv.shape = {static_cast<int64_t>(config_.unpadded_vocab_size),
                        static_cast<int64_t>(cols)};
            tv.byte_size = static_cast<size_t>(config_.unpadded_vocab_size) * cols *
                           dtype_size(tv.dtype);
        };
        if (unembed_.is_quantized()) {
            slice_rows(unembed_.weight, H / (32u / unembed_.bits));
            slice_rows(unembed_.scales, H / unembed_.group_size);
            slice_rows(unembed_.biases, H / unembed_.group_size);
        } else {
            slice_rows(unembed_.weight, H);
        }
    }

    // Merge cross-pass message queries into [num_loop_layers, 4, H] in [q, k, v, mlp] order.
    const uint32_t n_loop = config_.num_loop_layers();
    if (config_.loop_num_passes > 1u && n_loop > 0u) {
        const TensorView& mq = weights_.get("model.llm.middle_cycle_cross_pass_queries");
        const TensorView& mkv = weights_.get("model.llm.middle_cycle_cross_pass_kv_queries");
        if (mq.dtype != DType::F32 || mkv.dtype != DType::F32 ||
            mq.dim(0) != static_cast<int64_t>(2u * n_loop) || mq.dim(1) != H ||
            mkv.dim(0) != static_cast<int64_t>(2u * n_loop) || mkv.dim(1) != H) {
            throw std::runtime_error("Invalid middle_cycle_cross_pass query shape/dtype");
        }
        const size_t row_bytes = static_cast<size_t>(H) * sizeof(float);
        message_queries_buf_ = std::make_unique<metal::Buffer>(
            device_.create_buffer(static_cast<size_t>(n_loop) * 4u * row_bytes,
                                  metal::StorageMode::Shared));
        const float* src_qm = reinterpret_cast<const float*>(mq.host_bytes());
        const float* src_kv = reinterpret_cast<const float*>(mkv.host_bytes());
        float* dst = message_queries_buf_->data_as<float>();
        for (uint32_t ll = 0; ll < n_loop; ++ll) {
            float* out = dst + static_cast<size_t>(ll) * 4u * H;
            std::memcpy(out + 0u * H, src_qm + static_cast<size_t>(ll * 2u + 0u) * H, row_bytes);
            std::memcpy(out + 1u * H, src_kv + static_cast<size_t>(ll * 2u + 0u) * H, row_bytes);
            std::memcpy(out + 2u * H, src_kv + static_cast<size_t>(ll * 2u + 1u) * H, row_bytes);
            std::memcpy(out + 3u * H, src_qm + static_cast<size_t>(ll * 2u + 1u) * H, row_bytes);
        }
    }

    layers_.resize(config_.num_hidden_layers);
    for (uint32_t l = 0; l < config_.num_hidden_layers; ++l) {
        const std::string p = "model.llm.layers." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        lw.is_local = config_.is_local_layer(l);
        lw.is_loop = config_.is_loop_layer(l);
        lw.is_block_boundary = config_.is_block_boundary(l);

        if (l > 0u) {
            lw.attn_res_q =
                weights_.get("model.llm.attn_res.attn_queries." + std::to_string(l - 1u));
        }
        lw.mlp_res_q = weights_.get("model.llm.attn_res.mlp_queries." + std::to_string(l));
        lw.mlp_norm = weights_.get(p + "mlp_norm.weight");

        if (lw.is_local) {
            lw.attn_norm = weights_.get(p + "attn_norm.weight");
            lw.k_sconv_static.weight = weights_.get(p + "attn.k_sconv.weight");
            lw.v_sconv_static.weight = weights_.get(p + "attn.v_sconv.weight");
        } else {
            lw.q_input_norm = weights_.get(p + "q_input_norm.weight");
            lw.k_input_norm = weights_.get(p + "k_input_norm.weight");
            lw.v_input_norm = weights_.get(p + "v_input_norm.weight");
            lw.k_sconv_dyn.static_w = weights_.get(p + "attn.k_sconv.static_w");
            lw.k_sconv_dyn.weight_proj = weights_.get(p + "attn.k_sconv.weight_proj");
            lw.v_sconv_dyn.static_w = weights_.get(p + "attn.v_sconv.static_w");
            lw.v_sconv_dyn.weight_proj = weights_.get(p + "attn.v_sconv.weight_proj");
        }
        lw.attn_sconv.weight = weights_.get(p + "attn_sconv.weight");
        lw.mlp_sconv.weight = weights_.get(p + "mlp_sconv.weight");

        lw.wq_du = load_linear_weight(p + "attn.wq_du.weight", p + "attn.wq_du", Q_DIM, H);
        lw.wk_dv = load_linear_weight(p + "attn.wk_dv.weight", p + "attn.wk_dv", KV_DIM, H);
        lw.wv_dv = load_linear_weight(p + "attn.wv_dv.weight", p + "attn.wv_dv", KV_DIM, H);
        lw.wo_ud = load_linear_weight(p + "attn.wo_ud.weight", p + "attn.wo_ud", H, Q_DIM);
        lw.gate_attn =
            load_linear_weight(p + "attn.gate_attn.weight", p + "attn.gate_attn", Q_DIM, H);
        lw.wr_du = load_linear_weight(p + "attn.wr_du.weight", p + "attn.wr_du", R_DIM, H);
        lw.attn_sink_proj = weights_.get(p + "attn.attn_sink_proj.weight");
        lw.rel_logits_proj = weights_.get(p + "attn.rel_logits_proj.proj");
        lw.q_l2_clip_scale = weights_.get(p + "attn.q_l2_clip.scale");
        lw.rel_l2_clip_scale = weights_.get(p + "attn.rel_l2_clip.scale");

        if (lw.is_loop) {
            auto load_mg = [&](const std::string& name) -> MessageGateWeights {
                const std::string cp = p + "controllers." + name + ".";
                MessageGateWeights mg;
                mg.down_proj = load_linear_weight(cp + "down_weight", cp + "down_weight", R, 2u * H);
                mg.forget_proj = load_linear_weight(cp + "forget_weight", cp + "forget_weight", H, R);
                mg.gain_proj = load_linear_weight(cp + "gain_weight", cp + "gain_weight", H, R);
                return mg;
            };
            lw.msg_q = load_mg("attn");
            lw.msg_k = load_mg("k");
            lw.msg_v = load_mg("v");
            lw.msg_mlp = load_mg("mlp");
        }

        lw.router_weight = weights_.get(p + "mlp.gate.weight");
        lw.router_bias = weights_.get(p + "mlp.gate.bias");
        if (lw.router_weight.dtype != DType::BF16 || lw.router_weight.dim(0) != E ||
            lw.router_weight.dim(1) != H || lw.router_bias.dtype != DType::F32 ||
            lw.router_bias.dim(0) != E) {
            throw std::runtime_error("Invalid MoE router at layer " + std::to_string(l));
        }
        lw.experts = load_expert_weights(p, l);
    }
}

void Inkling2Model::init_vision_weights() {
    const std::string vp = "model.visual.";
    const std::string bp = vp + "backbone.";
    if (!weights_.has(bp + "embeddings.patch_embedding.weight")) {
        has_vision_ = false;
        return;
    }

    const auto& vc = config_.vision;
    const uint32_t D = vc.hidden_size;
    const uint32_t I_v = vc.intermediate_size;
    const uint32_t patch_dim = vc.patch_dim();
    const uint32_t side = vc.posemb_grid_size;

    auto get_bf16 = [&](const std::string& name) -> TensorView {
        TensorView tv = weights_.get(name);
        if (tv.dtype != DType::BF16) {
            throw std::runtime_error("Vision tensor must be BF16: " + name);
        }
        return tv;
    };

    vision_.patch_embedding = get_bf16(bp + "embeddings.patch_embedding.weight");
    vision_.position_embedding = get_bf16(bp + "embeddings.position_embedding");
    vision_.class_embedding = get_bf16(bp + "embeddings.class_embedding");
    vision_.cls_position_embedding = get_bf16(bp + "embeddings.cls_position_embedding");
    vision_.ln_pre_w = get_bf16(bp + "ln_pre.weight");
    vision_.ln_pre_b = get_bf16(bp + "ln_pre.bias");
    vision_.proj_in = get_bf16(vp + "proj_in.weight");
    vision_.proj_out = get_bf16(vp + "proj_out.weight");

    if (vision_.patch_embedding.dim(0) != D || vision_.patch_embedding.dim(1) != patch_dim) {
        throw std::runtime_error("Vision patch_embedding shape mismatch");
    }
    if (vision_.position_embedding.dim(0) != static_cast<int64_t>(side) * side ||
        vision_.position_embedding.dim(1) != D) {
        throw std::runtime_error("Vision position_embedding shape mismatch");
    }
    if (vision_.proj_in.dim(0) != vc.projection_hidden_dim ||
        vision_.proj_in.dim(1) != vc.merge_dim() ||
        vision_.proj_out.dim(0) != config_.hidden_size ||
        vision_.proj_out.dim(1) != vc.projection_hidden_dim) {
        throw std::runtime_error("Vision projector shape mismatch");
    }

    vision_.layers.resize(vc.num_hidden_layers);
    for (uint32_t l = 0; l < vc.num_hidden_layers; ++l) {
        const std::string lp = bp + "layers." + std::to_string(l) + ".";
        auto& vl = vision_.layers[l];
        vl.ln_1_w = get_bf16(lp + "ln_1.weight");
        vl.ln_1_b = get_bf16(lp + "ln_1.bias");
        vl.q_w = get_bf16(lp + "self_attn.q_proj.weight");
        vl.q_b = get_bf16(lp + "self_attn.q_proj.bias");
        vl.k_w = get_bf16(lp + "self_attn.k_proj.weight");
        vl.k_b = get_bf16(lp + "self_attn.k_proj.bias");
        vl.v_w = get_bf16(lp + "self_attn.v_proj.weight");
        vl.v_b = get_bf16(lp + "self_attn.v_proj.bias");
        vl.out_w = get_bf16(lp + "self_attn.out_proj.weight");
        vl.out_b = get_bf16(lp + "self_attn.out_proj.bias");
        vl.ls_1_gamma = get_bf16(lp + "ls_1.gamma");
        vl.ln_2_w = get_bf16(lp + "ln_2.weight");
        vl.ln_2_b = get_bf16(lp + "ln_2.bias");
        vl.fc1_w = get_bf16(lp + "mlp.c_fc.weight");
        vl.fc1_b = get_bf16(lp + "mlp.c_fc.bias");
        vl.fc2_w = get_bf16(lp + "mlp.c_proj.weight");
        vl.fc2_b = get_bf16(lp + "mlp.c_proj.bias");
        vl.ls_2_gamma = get_bf16(lp + "ls_2.gamma");
        if (vl.fc1_w.dim(0) != I_v || vl.fc1_w.dim(1) != D ||
            vl.fc2_w.dim(0) != D || vl.fc2_w.dim(1) != I_v) {
            throw std::runtime_error("Vision MLP shape mismatch at layer " + std::to_string(l));
        }
    }
    has_vision_ = true;
}

namespace {

struct DecodedRgb {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgb; // packed [height, width, 3]
};

DecodedRgb decode_image_with_imageio(const ImageInput& image) {
    CFDataRef data_ref = nullptr;
    if (image.data && image.data_len > 0) {
        data_ref = CFDataCreateWithBytesNoCopy(
            kCFAllocatorDefault, image.data, static_cast<CFIndex>(image.data_len), kCFAllocatorNull);
    } else if (!image.path.empty()) {
        std::ifstream in(image.path, std::ios::binary | std::ios::ate);
        if (!in) {
            throw std::runtime_error("Failed to open image file: " + image.path);
        }
        const auto sz = in.tellg();
        if (sz <= 0) {
            throw std::runtime_error("Empty or unreadable image file: " + image.path);
        }
        std::vector<uint8_t> bytes(static_cast<size_t>(sz));
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(bytes.data()), sz)) {
            throw std::runtime_error("Failed reading image file: " + image.path);
        }
        data_ref = CFDataCreate(kCFAllocatorDefault, bytes.data(),
                                static_cast<CFIndex>(bytes.size()));
    } else {
        throw std::invalid_argument("ImageInput requires either data or path");
    }
    if (!data_ref) {
        throw std::runtime_error("Failed to create CFDataRef for image");
    }

    CGImageSourceRef src = CGImageSourceCreateWithData(data_ref, nullptr);
    CFRelease(data_ref);
    if (!src) {
        throw std::runtime_error("ImageIO failed to decode image header");
    }

    int exif_orient = 1;
    if (CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr)) {
        if (CFNumberRef orient_num = static_cast<CFNumberRef>(
                CFDictionaryGetValue(props, kCGImagePropertyOrientation))) {
            CFNumberGetValue(orient_num, kCFNumberIntType, &exif_orient);
        }
        CFRelease(props);
    }

    CGImageRef cg_img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!cg_img) {
        throw std::runtime_error("ImageIO failed to decode image pixels");
    }

    const size_t raw_w = CGImageGetWidth(cg_img);
    const size_t raw_h = CGImageGetHeight(cg_img);
    if (raw_w == 0 || raw_h == 0) {
        CGImageRelease(cg_img);
        throw std::runtime_error("Decoded image has zero dimensions");
    }

    const bool swap_wh = (exif_orient >= 5 && exif_orient <= 8);
    const size_t out_w = swap_wh ? raw_h : raw_w;
    const size_t out_h = swap_wh ? raw_w : raw_h;

    const CGImageAlphaInfo ai = CGImageGetAlphaInfo(cg_img);
    const bool may_have_alpha =
        (ai == kCGImageAlphaPremultipliedLast || ai == kCGImageAlphaPremultipliedFirst ||
         ai == kCGImageAlphaLast || ai == kCGImageAlphaFirst || ai == kCGImageAlphaOnly);

    std::vector<uint8_t> rgba(out_w * out_h * 4u, 0u);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        rgba.data(), out_w, out_h, 8, out_w * 4u, cs,
        static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) |
            static_cast<uint32_t>(kCGBitmapByteOrder32Big));
    CGColorSpaceRelease(cs);
    if (!ctx) {
        CGImageRelease(cg_img);
        throw std::runtime_error("CoreGraphics failed to create bitmap context");
    }

    // Apply EXIF orientation in CoreGraphics bottom-left coordinate system.
    CGAffineTransform xform = CGAffineTransformIdentity;
    switch (exif_orient) {
        case 2:
            xform = CGAffineTransformMake(-1, 0, 0, 1, static_cast<CGFloat>(out_w), 0);
            break;
        case 3:
            xform = CGAffineTransformMake(-1, 0, 0, -1, static_cast<CGFloat>(out_w),
                                          static_cast<CGFloat>(out_h));
            break;
        case 4:
            xform = CGAffineTransformMake(1, 0, 0, -1, 0, static_cast<CGFloat>(out_h));
            break;
        case 5:
            xform = CGAffineTransformMake(0, -1, -1, 0, static_cast<CGFloat>(out_w),
                                          static_cast<CGFloat>(out_h));
            break;
        case 6:
            xform = CGAffineTransformMake(0, -1, 1, 0, 0, static_cast<CGFloat>(out_h));
            break;
        case 7:
            xform = CGAffineTransformMake(0, 1, 1, 0, 0, 0);
            break;
        case 8:
            xform = CGAffineTransformMake(0, 1, -1, 0, static_cast<CGFloat>(out_w), 0);
            break;
        default:
            break;
    }
    CGContextConcatCTM(ctx, xform);
    CGContextDrawImage(ctx, CGRectMake(0, 0, static_cast<CGFloat>(raw_w),
                                       static_cast<CGFloat>(raw_h)), cg_img);
    CGContextRelease(ctx);
    CGImageRelease(cg_img);

    bool has_transparency = false;
    if (may_have_alpha) {
        for (size_t i = 0; i < out_w * out_h; ++i) {
            if (rgba[i * 4u + 3u] < 255u) {
                has_transparency = true;
                break;
            }
        }
    }

    DecodedRgb out;
    out.width = static_cast<uint32_t>(out_w);
    out.height = static_cast<uint32_t>(out_h);
    out.rgb.resize(out_w * out_h * 3u);

    for (size_t y = 0; y < out_h; ++y) {
        for (size_t x = 0; x < out_w; ++x) {
            const size_t idx = (y * out_w + x) * 4u;
            const size_t dst = (y * out_w + x) * 3u;
            const uint32_t a = rgba[idx + 3u];
            if (!has_transparency || a == 255u) {
                out.rgb[dst + 0u] = rgba[idx + 0u];
                out.rgb[dst + 1u] = rgba[idx + 1u];
                out.rgb[dst + 2u] = rgba[idx + 2u];
            } else {
                // Exact 8x8 checkerboard compositing: 204 / 153 alternating.
                const uint32_t bg = (((y / 8u) + (x / 8u)) % 2u == 0u) ? 204u : 153u;
                for (size_t c = 0; c < 3u; ++c) {
                    const uint32_t pre = rgba[idx + c];
                    const uint32_t rgb = (a > 0u)
                                             ? std::min<uint32_t>(255u, (pre * 255u + (a / 2u)) / a)
                                             : 0u;
                    out.rgb[dst + c] =
                        static_cast<uint8_t>((rgb * a + bg * (255u - a) + 127u) / 255u);
                }
            }
        }
    }
    return out;
}

} // namespace

PreprocessedImage Inkling2Model::preprocess_image(const ImageInput& image,
                                                  const Inkling2VisionConfig& vc) {
    DecodedRgb img;
    if (image.width > 0u && image.height > 0u) {
        if (!image.data || image.data_len < size_t(image.width) * image.height * 3u) {
            throw std::invalid_argument("Raw RGB8 ImageInput buffer too small");
        }
        img.width = image.width;
        img.height = image.height;
        img.rgb.assign(image.data, image.data + size_t(image.width) * image.height * 3u);
    } else {
        img = decode_image_with_imageio(image);
    }

    const uint32_t P = vc.patch_size;
    const uint32_t M = vc.spatial_merge_size;
    const uint32_t tile = vc.tile_size(); // 40
    const uint32_t patch_dim = vc.patch_dim(); // 1200
    const uint32_t rows = (img.height + tile - 1u) / tile;
    const uint32_t cols = (img.width + tile - 1u) / tile;
    const uint32_t n_tok = rows * cols;
    const uint32_t n_patches = n_tok * M * M;

    // Padding value is -1.0 on the 0..255 float scale -> (-1/255 - 0.5) / 0.5
    const uint16_t pad_bf16 = fp32_to_bf16((-1.0f / 255.0f - 0.5f) / 0.5f);

    PreprocessedImage out;
    out.rows = rows;
    out.cols = cols;
    out.orig_width = img.width;
    out.orig_height = img.height;
    out.patches_bf16.assign(size_t(n_patches) * patch_dim, pad_bf16);

    for (uint32_t br = 0; br < rows; ++br) {
        for (uint32_t bc = 0; bc < cols; ++bc) {
            const uint32_t t_idx = br * cols + bc;
            for (uint32_t ir = 0; ir < M; ++ir) {
                for (uint32_t ic = 0; ic < M; ++ic) {
                    const uint32_t p_idx = t_idx * (M * M) + ir * M + ic;
                    uint16_t* dst = out.patches_bf16.data() + size_t(p_idx) * patch_dim;
                    for (uint32_t py = 0; py < P; ++py) {
                        const uint32_t sy = br * tile + ir * P + py;
                        if (sy >= img.height) continue;
                        for (uint32_t px = 0; px < P; ++px) {
                            const uint32_t sx = bc * tile + ic * P + px;
                            if (sx >= img.width) continue;
                            const size_t src_off = (size_t(sy) * img.width + sx) * 3u;
                            const size_t dst_off = (size_t(py) * P + px) * 3u;
                            for (uint32_t c = 0; c < 3u; ++c) {
                                const float norm =
                                    (static_cast<float>(img.rgb[src_off + c]) / 255.0f - 0.5f) / 0.5f;
                                dst[dst_off + c] = fp32_to_bf16(norm);
                            }
                        }
                    }
                }
            }
        }
    }
    return out;
}

std::vector<uint16_t> Inkling2Model::resample_pos_embed(const uint16_t* pos_emb,
                                                        uint32_t side,
                                                        uint32_t dim,
                                                        uint32_t grid_h,
                                                        uint32_t grid_w) {
    // Bilinear align_corners=False, border clamp [0, side - 1], emitted in 2x2 block-major order!
    const uint32_t rows = grid_h / 2u;
    const uint32_t cols = grid_w / 2u;
    const uint32_t n_patches = grid_h * grid_w;
    std::vector<uint16_t> out(size_t(n_patches) * dim);

    const float f_side = static_cast<float>(side);
    const float f_gh = static_cast<float>(grid_h);
    const float f_gw = static_cast<float>(grid_w);
    const int32_t max_idx = static_cast<int32_t>(side) - 1;

    for (uint32_t br = 0; br < rows; ++br) {
        for (uint32_t bc = 0; bc < cols; ++bc) {
            const uint32_t t_idx = br * cols + bc;
            for (uint32_t ir = 0; ir < 2u; ++ir) {
                for (uint32_t ic = 0; ic < 2u; ++ic) {
                    const uint32_t r = br * 2u + ir;
                    const uint32_t c = bc * 2u + ic;
                    const float src_h = (static_cast<float>(r) + 0.5f) * f_side / f_gh - 0.5f;
                    const float src_w = (static_cast<float>(c) + 0.5f) * f_side / f_gw - 0.5f;
                    const float fh = std::floor(src_h);
                    const float fw = std::floor(src_w);
                    const int32_t h0 = std::clamp(static_cast<int32_t>(fh), 0, max_idx);
                    const int32_t h1 = std::clamp(static_cast<int32_t>(fh) + 1, 0, max_idx);
                    const int32_t w0 = std::clamp(static_cast<int32_t>(fw), 0, max_idx);
                    const int32_t w1 = std::clamp(static_cast<int32_t>(fw) + 1, 0, max_idx);
                    const float wh1 = src_h - fh;
                    const float wh0 = 1.0f - wh1;
                    const float ww1 = src_w - fw;
                    const float ww0 = 1.0f - ww1;

                    const float wt00 = wh0 * ww0;
                    const float wt01 = wh0 * ww1;
                    const float wt10 = wh1 * ww0;
                    const float wt11 = wh1 * ww1;

                    const uint16_t* p00 = pos_emb + size_t(uint32_t(h0) * side + uint32_t(w0)) * dim;
                    const uint16_t* p01 = pos_emb + size_t(uint32_t(h0) * side + uint32_t(w1)) * dim;
                    const uint16_t* p10 = pos_emb + size_t(uint32_t(h1) * side + uint32_t(w0)) * dim;
                    const uint16_t* p11 = pos_emb + size_t(uint32_t(h1) * side + uint32_t(w1)) * dim;
                    uint16_t* dst = out.data() + size_t(t_idx * 4u + ir * 2u + ic) * dim;

                    for (uint32_t d = 0; d < dim; ++d) {
                        const float v = wt00 * bf16_to_fp32(p00[d]) +
                                        wt01 * bf16_to_fp32(p01[d]) +
                                        wt10 * bf16_to_fp32(p10[d]) +
                                        wt11 * bf16_to_fp32(p11[d]);
                        dst[d] = fp32_to_bf16(v);
                    }
                }
            }
        }
    }
    return out;
}

std::vector<uint16_t> Inkling2Model::encode_image(const ImageInput& image) const {
    return encode_preprocessed_image(preprocess_image(image, config_.vision));
}

std::vector<uint16_t> Inkling2Model::encode_preprocessed_image(const PreprocessedImage& pre) const {
    if (!has_vision_) {
        throw std::runtime_error("Model has no vision tower weights");
    }
    const size_t n_tok = pre.num_image_tokens();
    metal::Buffer dst = device_.create_buffer(n_tok * config_.hidden_size * sizeof(uint16_t),
                                              metal::StorageMode::Shared);
    encode_vision_into(pre, dst, 0u);
    std::vector<uint16_t> out(n_tok * config_.hidden_size);
    std::memcpy(out.data(), dst.data(), dst.size());
    return out;
}

void Inkling2Model::encode_vision_into(const PreprocessedImage& pre,
                                       metal::Buffer& dst_buf,
                                       size_t dst_row_offset) const {
    if (!has_vision_) {
        throw std::runtime_error("Model has no vision tower weights");
    }
    const auto& vc = config_.vision;
    const uint32_t D = vc.hidden_size;
    const uint32_t I_v = vc.intermediate_size;
    const uint32_t H_v = vc.num_attention_heads;
    const uint32_t hd = vc.head_dim();
    const uint32_t M_dim = vc.merge_dim();
    const uint32_t P_dim = vc.projection_hidden_dim;
    const uint32_t n_tok = pre.num_image_tokens();
    const uint32_t n_patches = pre.num_patches();
    const uint32_t S = 1u + n_patches;
    const uint32_t grid_h = pre.rows * vc.spatial_merge_size;
    const uint32_t grid_w = pre.cols * vc.spatial_merge_size;
    const size_t eb = sizeof(uint16_t);

    auto mk_priv = [&](size_t elems) {
        return device_.create_buffer(checked_mul_size(elems, eb, "vit scratch"),
                                     metal::StorageMode::Private);
    };

    metal::Buffer pix_buf = device_.create_buffer(
        pre.patches_bf16.size() * eb, metal::StorageMode::Shared);
    std::memcpy(pix_buf.data(), pre.patches_bf16.data(), pix_buf.size());

    metal::Buffer patch_emb = mk_priv(size_t(n_patches) * D);
    metal::Buffer x = mk_priv(size_t(S) * D);
    metal::Buffer u = mk_priv(size_t(S) * D);
    metal::Buffer q = mk_priv(size_t(S) * D);
    metal::Buffer k = mk_priv(size_t(S) * D);
    metal::Buffer v = mk_priv(size_t(S) * D);
    metal::Buffer attn = mk_priv(size_t(S) * D);
    metal::Buffer proj = mk_priv(size_t(S) * D);
    metal::Buffer fc1 = mk_priv(size_t(S) * I_v);
    metal::Buffer merged = mk_priv(size_t(n_tok) * M_dim);
    metal::Buffer mlp_mid = mk_priv(size_t(n_tok) * P_dim);

    auto run_gemm = [&](metal::ComputeEncoder& enc,
                        const metal::Buffer& X,
                        const TensorView& W,
                        const TensorView* bias,
                        const metal::Buffer& Y,
                        size_t Y_off,
                        uint32_t M,
                        uint32_t N,
                        uint32_t K) {
        enc.set_pipeline(*pso_->linear_gemm_bf16);
        enc.set_buffer(0, X, 0);
        enc.set_buffer(1, *W.buffer, W.byte_offset);
        enc.set_buffer(2, bias ? *bias->buffer : *dummy_bias_buf_,
                       bias ? bias->byte_offset : 0);
        enc.set_buffer(3, Y, Y_off);
        enc.set_value(4, GemmParams{M, N, K, bias ? 1u : 0u});
        enc.dispatch_threadgroups({ceil_div(N, 32u), ceil_div(M, 32u), 1}, {32, 4, 1});
    };

    auto run_ln = [&](metal::ComputeEncoder& enc,
                      const metal::Buffer& X,
                      const TensorView& w,
                      const TensorView& b,
                      const metal::Buffer& Y) {
        enc.set_pipeline(*pso_->layernorm);
        enc.set_buffer(0, X, 0);
        enc.set_buffer(1, *w.buffer, w.byte_offset);
        enc.set_buffer(2, *b.buffer, b.byte_offset);
        enc.set_buffer(3, Y, 0);
        enc.set_value(4, Inkling2LayerNormParams{S, D, vc.layer_norm_eps});
        enc.dispatch_threadgroups({S, 1, 1}, {256, 1, 1});
    };

    auto cb = device_.create_command_buffer();
    {
        auto enc = cb.begin_compute();

        // 1. Patch embedding (no bias): [4*N, 1200] -> [4*N, D]
        run_gemm(enc, pix_buf, vision_.patch_embedding, nullptr, patch_emb, 0,
                 n_patches, D, vc.patch_dim());

        // 2. Prepend CLS + bilinear 4-tap resampled pos_embed -> x[S, D]
        enc.set_pipeline(*pso_->vit_pos_add_cls);
        enc.set_buffer(0, patch_emb, 0);
        enc.set_buffer(1, *vision_.position_embedding.buffer, vision_.position_embedding.byte_offset);
        enc.set_buffer(2, *vision_.class_embedding.buffer, vision_.class_embedding.byte_offset);
        enc.set_buffer(3, *vision_.cls_position_embedding.buffer,
                       vision_.cls_position_embedding.byte_offset);
        enc.set_buffer(4, x, 0);
        enc.set_value(5, Inkling2VitPosParams{n_patches, grid_h, grid_w, D, vc.posemb_grid_size});
        enc.dispatch_threads({D, S, 1}, {std::min(D, 256u), 1, 1});

        // 3. ln_pre (in-place safe)
        run_ln(enc, x, vision_.ln_pre_w, vision_.ln_pre_b, x);

        // 4. 23 ViT encoder layers (NO final LayerNorm!)
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        constexpr uint32_t kAttnSgs = 4u;
        for (uint32_t l = 0; l < vc.num_hidden_layers; ++l) {
            const auto& vl = vision_.layers[l];
            run_ln(enc, x, vl.ln_1_w, vl.ln_1_b, u);

            run_gemm(enc, u, vl.q_w, &vl.q_b, q, 0, S, D, D);
            run_gemm(enc, u, vl.k_w, &vl.k_b, k, 0, S, D, D);
            run_gemm(enc, u, vl.v_w, &vl.v_b, v, 0, S, D, D);

            const Inkling2VitRopeParams rp{S, grid_h, grid_w, H_v, hd, vc.rope_theta};
            enc.set_pipeline(*pso_->vit_rope_2d);
            enc.set_buffer(0, q, 0);
            enc.set_value(1, rp);
            enc.dispatch_threads({hd / 2u, H_v, S}, {std::min(hd / 2u, 32u), 1, 1});

            enc.set_buffer(0, k, 0);
            enc.set_value(1, rp);
            enc.dispatch_threads({hd / 2u, H_v, S}, {std::min(hd / 2u, 32u), 1, 1});

            enc.set_pipeline(*pso_->vit_attention);
            enc.set_buffer(0, q, 0);
            enc.set_buffer(1, k, 0);
            enc.set_buffer(2, v, 0);
            enc.set_buffer(3, attn, 0);
            enc.set_value(4, Inkling2VitAttnParams{S, H_v, hd, attn_scale});
            enc.dispatch_threadgroups({H_v, ceil_div(S, kAttnSgs), 1}, {32, kAttnSgs, 1});

            run_gemm(enc, attn, vl.out_w, &vl.out_b, proj, 0, S, D, D);

            enc.set_pipeline(*pso_->layerscale_add);
            enc.set_buffer(0, x, 0);
            enc.set_buffer(1, proj, 0);
            enc.set_buffer(2, *vl.ls_1_gamma.buffer, vl.ls_1_gamma.byte_offset);
            enc.set_buffer(3, x, 0);
            enc.set_value(4, Inkling2LayerScaleParams{S, D});
            enc.dispatch_threads({D, S, 1}, {std::min(D, 256u), 1, 1});

            run_ln(enc, x, vl.ln_2_w, vl.ln_2_b, u);
            run_gemm(enc, u, vl.fc1_w, &vl.fc1_b, fc1, 0, S, I_v, D);

            enc.set_pipeline(*pso_->exact_gelu);
            enc.set_buffer(0, fc1, 0);
            enc.set_buffer(1, fc1, 0);
            enc.set_value(2, Inkling2ElemParams{S * I_v});
            enc.dispatch_threads({S * I_v, 1, 1}, {256, 1, 1});

            run_gemm(enc, fc1, vl.fc2_w, &vl.fc2_b, proj, 0, S, D, I_v);

            enc.set_pipeline(*pso_->layerscale_add);
            enc.set_buffer(0, x, 0);
            enc.set_buffer(1, proj, 0);
            enc.set_buffer(2, *vl.ls_2_gamma.buffer, vl.ls_2_gamma.byte_offset);
            enc.set_buffer(3, x, 0);
            enc.set_value(4, Inkling2LayerScaleParams{S, D});
            enc.dispatch_threads({D, S, 1}, {std::min(D, 256u), 1, 1});
        }

        // 5. Drop CLS + 2x2 merge concat -> [N_tok, 4*D]
        enc.set_pipeline(*pso_->vit_merge_concat);
        enc.set_buffer(0, x, 0);
        enc.set_buffer(1, merged, 0);
        enc.set_value(2, Inkling2VitMergeParams{n_tok, D});
        enc.dispatch_threads({D, n_patches, 1}, {std::min(D, 256u), 1, 1});

        // 6. Merger projector (no biases): proj_out(exact_gelu(proj_in(merged)))
        run_gemm(enc, merged, vision_.proj_in, nullptr, mlp_mid, 0, n_tok, P_dim, M_dim);

        enc.set_pipeline(*pso_->exact_gelu);
        enc.set_buffer(0, mlp_mid, 0);
        enc.set_buffer(1, mlp_mid, 0);
        enc.set_value(2, Inkling2ElemParams{n_tok * P_dim});
        enc.dispatch_threads({n_tok * P_dim, 1, 1}, {256, 1, 1});

        const size_t dst_off = dst_row_offset * config_.hidden_size * eb;
        run_gemm(enc, mlp_mid, vision_.proj_out, nullptr, dst_buf, dst_off,
                 n_tok, config_.hidden_size, P_dim);
    }

    cb.commit();
    cb.wait_until_completed();
}

void Inkling2Model::init_pipelines() {
    pso_->embedding_bf16 = &shaders_.get_pipeline("transformer.metal", "embedding_bf16");
    pso_->linear_gemv_bf16 = &shaders_.get_pipeline("transformer.metal", "linear_gemv_bf16");
    pso_->linear_gemv_bf16_to_f32 =
        &shaders_.get_pipeline("transformer.metal", "linear_gemv_bf16_to_f32");
    pso_->linear_gemm_bf16 = &shaders_.get_pipeline("transformer.metal", "linear_gemm_bf16");

    pso_->qembedding_q8_bf16 = &shaders_.get_pipeline("quant.metal", "qembedding_q8_bf16");
    pso_->qlinear_gemv_q8_bf16 = &shaders_.get_pipeline("quant.metal", "qlinear_gemv_q8_bf16");
    pso_->qlinear_gemv_q8_bf16_to_f32 =
        &shaders_.get_pipeline("quant.metal", "qlinear_gemv_q8_bf16_to_f32");
    pso_->qlinear_gemm_q8_bf16 = &shaders_.get_pipeline("quant.metal", "qlinear_gemm_q8_bf16");

    const char* f = "inkling2.metal";
    pso_->nvfp4_moe_w13_situ = &shaders_.get_pipeline(f, "inkling2_nvfp4_moe_w13_situ_gemv_bf16");
    pso_->nvfp4_moe_w2 = &shaders_.get_pipeline(f, "inkling2_nvfp4_moe_w2_gemv_bf16");
    pso_->q4g64_moe_w13_situ = &shaders_.get_pipeline(f, "inkling2_q4g64_moe_w13_situ_gemv_bf16");
    pso_->q4g64_moe_w2 = &shaders_.get_pipeline(f, "inkling2_q4g64_moe_w2_gemv_bf16");
    pso_->moe_router_linear_topk =
        &shaders_.get_pipeline(f, "inkling2_moe_router_linear_topk_bf16");
    pso_->moe_weighted_reduce = &shaders_.get_pipeline(f, "inkling2_moe_weighted_reduce_bf16");
    pso_->sconv_static = &shaders_.get_pipeline(f, "inkling2_sconv_static_bf16");
    pso_->sconv_dynamic = &shaders_.get_pipeline(f, "inkling2_sconv_dynamic_bf16");
    pso_->qk_norm_logscale = &shaders_.get_pipeline(f, "inkling2_qk_norm_logscale_bf16");
    pso_->rel_norm_logscale = &shaders_.get_pipeline(f, "inkling2_rel_norm_logscale_bf16");
    pso_->l2_clip = &shaders_.get_pipeline(f, "inkling2_l2_clip_bf16");
    pso_->v_rmsnorm = &shaders_.get_pipeline(f, "inkling2_v_rmsnorm_bf16");
    pso_->rel_logits = &shaders_.get_pipeline(f, "inkling2_rel_logits_bf16");
    pso_->kv_append = &shaders_.get_pipeline(f, "inkling2_kv_append_bf16");
    pso_->attention = &shaders_.get_pipeline(f, "inkling2_attention_bf16");
    pso_->attention_decode_split =
        &shaders_.get_pipeline(f, "inkling2_attention_decode_split_bf16");
    pso_->attention_decode_reduce =
        &shaders_.get_pipeline(f, "inkling2_attention_decode_reduce_bf16");
    pso_->attn_gate = &shaders_.get_pipeline(f, "inkling2_attn_gate_bf16");
    pso_->attn_res = &shaders_.get_pipeline(f, "inkling2_attn_res_bf16");
    pso_->message_gate_prep = &shaders_.get_pipeline(f, "inkling2_message_gate_prep_bf16");
    pso_->message_gate = &shaders_.get_pipeline(f, "inkling2_message_gate_bf16");
    pso_->rmsnorm = &shaders_.get_pipeline(f, "inkling2_rmsnorm_bf16");
    pso_->add = &shaders_.get_pipeline(f, "inkling2_add_bf16");
    pso_->softcap_f32 = &shaders_.get_pipeline(f, "inkling2_softcap_f32");

    pso_->layernorm = &shaders_.get_pipeline(f, "inkling2_layernorm_bf16");
    pso_->vit_pos_add_cls = &shaders_.get_pipeline(f, "inkling2_vit_pos_add_cls_bf16");
    pso_->vit_rope_2d = &shaders_.get_pipeline(f, "inkling2_vit_rope_2d_bf16");
    pso_->vit_attention = &shaders_.get_pipeline(f, "inkling2_vit_attention_bf16");
    pso_->exact_gelu = &shaders_.get_pipeline(f, "inkling2_exact_gelu_bf16");
    pso_->layerscale_add = &shaders_.get_pipeline(f, "inkling2_layerscale_add_bf16");
    pso_->vit_merge_concat = &shaders_.get_pipeline(f, "inkling2_vit_merge_concat_bf16");
    pso_->splice_vision = &shaders_.get_pipeline(f, "inkling2_splice_vision_bf16");
}

void Inkling2Model::ensure_scratch(uint32_t seq_len) {
    if (seq_len <= scratch_->capacity) return;

    const uint32_t cap = seq_len;
    const uint32_t H = config_.hidden_size;
    const uint32_t Q_DIM = config_.q_dim();
    const uint32_t KV_DIM = config_.kv_dim();
    const uint32_t R_DIM = config_.rel_dim();
    const uint32_t K_top = config_.num_experts_per_tok;
    const uint32_t I = config_.intermediate_size;
    const uint32_t R = std::max(1u, config_.loop_gate_rank);
    const uint32_t max_blocks = config_.max_attn_res_blocks();
    const size_t eb = sizeof(uint16_t);

    auto alloc = [&](size_t elems, size_t elem_b, const char* what) {
        return device_.create_buffer(checked_mul_size(elems, elem_b, what),
                                     metal::StorageMode::Private);
    };

    scratch_->capacity = cap;
    scratch_->token_ids =
        device_.create_buffer(checked_mul_size(cap, sizeof(uint32_t), "token_ids"),
                              metal::StorageMode::Shared);
    scratch_->h = alloc(size_t(cap) * H, eb, "h");
    scratch_->pre_loop_h = alloc(size_t(cap) * H, eb, "pre_loop_h");
    scratch_->block_states = alloc(size_t(max_blocks) * cap * H, eb, "block_states");
    scratch_->msg_states = alloc(size_t(max_blocks + 1u) * cap * H, eb, "msg_states");
    scratch_->messages = alloc(size_t(4u) * cap * H, eb, "messages");
    scratch_->attn_in = alloc(size_t(3u) * cap * H, eb, "attn_in");
    scratch_->h_q = alloc(size_t(cap) * H, eb, "h_q");
    scratch_->h_k = alloc(size_t(cap) * H, eb, "h_k");
    scratch_->h_v = alloc(size_t(cap) * H, eb, "h_v");
    scratch_->q = alloc(size_t(cap) * Q_DIM, eb, "q");
    scratch_->k = alloc(size_t(cap) * KV_DIM, eb, "k");
    scratch_->v = alloc(size_t(cap) * KV_DIM, eb, "v");
    scratch_->rel_states = alloc(size_t(cap) * R_DIM, eb, "rel_states");
    scratch_->rel_logits = alloc(size_t(cap) * config_.num_attention_heads * config_.rel_extent,
                                 sizeof(float), "rel_logits");
    scratch_->sinks = alloc(size_t(cap) * config_.num_attention_heads, eb, "sinks");
    scratch_->gate_attn = alloc(size_t(cap) * Q_DIM, eb, "gate_attn");
    scratch_->attn_out = alloc(size_t(cap) * Q_DIM, eb, "attn_out");
    const size_t split_slots = size_t(config_.num_attention_heads) * kMaxAttnSplits;
    scratch_->attn_partial_o = alloc(split_slots * config_.head_dim, sizeof(float), "partial_o");
    scratch_->attn_partial_m = alloc(split_slots, sizeof(float), "partial_m");
    scratch_->attn_partial_l = alloc(split_slots, sizeof(float), "partial_l");
    scratch_->attn_out_h = alloc(size_t(cap) * H, eb, "attn_out_h");
    scratch_->residual = alloc(size_t(cap) * H, eb, "residual");
    scratch_->mlp_in = alloc(size_t(cap) * H, eb, "mlp_in");
    scratch_->mlp_h = alloc(size_t(cap) * H, eb, "mlp_h");
    scratch_->mlp_out_h = alloc(size_t(cap) * H, eb, "mlp_out_h");
    scratch_->mg_cat = alloc(size_t(cap) * 2u * H, eb, "mg_cat");
    scratch_->mg_u = alloc(size_t(cap) * R, eb, "mg_u");
    scratch_->mg_forget = alloc(size_t(cap) * H, eb, "mg_forget");
    scratch_->mg_gain = alloc(size_t(cap) * H, eb, "mg_gain");
    scratch_->mg_tmp = alloc(size_t(cap) * H, eb, "mg_tmp");
    scratch_->dyn_w = alloc(size_t(cap) * config_.num_key_value_heads * config_.sconv_kernel_size,
                            eb, "dyn_w");
    scratch_->expert_ids = alloc(size_t(cap) * K_top, sizeof(uint32_t), "expert_ids");
    scratch_->expert_weights = alloc(size_t(cap) * K_top, sizeof(float), "expert_weights");
    scratch_->moe_act = alloc(size_t(cap) * K_top * I, eb, "moe_act");
    scratch_->moe_out = alloc(size_t(cap) * K_top * H, eb, "moe_out");
    scratch_->vis_row_idx =
        device_.create_buffer(checked_mul_size(cap, sizeof(int32_t), "vis_row_idx"),
                              metal::StorageMode::Shared);
}

Inkling2Cache Inkling2Model::create_cache(uint32_t max_seq_len) const {
    return Inkling2Cache(device_, config_, max_seq_len);
}

std::span<const float> Inkling2Model::logits() const noexcept {
    return {logits_buf_->data_as<const float>(), config_.unpadded_vocab_size};
}

void Inkling2Model::encode_embedding(metal::ComputeEncoder& enc, uint32_t T) const {
    const uint32_t H = config_.hidden_size;
    if (embed_tokens_.is_quantized()) {
        const uint32_t pack = 32u / embed_tokens_.bits;
        const uint32_t packed_H = H / pack;
        enc.set_pipeline(*pso_->qembedding_q8_bf16);
        enc.set_buffer(0, *embed_tokens_.weight.buffer, embed_tokens_.weight.byte_offset);
        enc.set_buffer(1, *embed_tokens_.scales.buffer, embed_tokens_.scales.byte_offset);
        enc.set_buffer(2, *embed_tokens_.biases.buffer, embed_tokens_.biases.byte_offset);
        enc.set_buffer(3, scratch_->token_ids);
        enc.set_buffer(4, scratch_->h);
        enc.set_value(5, QuantEmbedParams{H, embed_tokens_.group_size, 1.0f});
        enc.dispatch_threads({packed_H, T, 1}, {std::min(packed_H, 256u), 1, 1});
    } else {
        enc.set_pipeline(*pso_->embedding_bf16);
        enc.set_buffer(0, *embed_tokens_.weight.buffer, embed_tokens_.weight.byte_offset);
        enc.set_buffer(1, scratch_->token_ids);
        enc.set_buffer(2, scratch_->h);
        enc.set_value(3, EmbedParams{H, 1.0f});
        enc.dispatch_threads({H, T, 1}, {std::min(H, 256u), 1, 1});
    }
}

void Inkling2Model::encode_linear(metal::ComputeEncoder& enc,
                                  const metal::Buffer& X_buf,
                                  size_t X_off,
                                  const QuantLinearWeight& W,
                                  const metal::Buffer& Y_buf,
                                  size_t Y_off,
                                  uint32_t M,
                                  uint32_t N,
                                  uint32_t K,
                                  bool out_f32) const {
    if (W.is_quantized()) {
        if (M == 1u) {
            enc.set_pipeline(out_f32 ? *pso_->qlinear_gemv_q8_bf16_to_f32
                                     : *pso_->qlinear_gemv_q8_bf16);
            enc.set_buffer(0, *W.weight.buffer, W.weight.byte_offset);
            enc.set_buffer(1, *W.scales.buffer, W.scales.byte_offset);
            enc.set_buffer(2, *W.biases.buffer, W.biases.byte_offset);
            enc.set_buffer(3, X_buf, X_off);
            enc.set_buffer(4, *dummy_bias_buf_, 0);
            enc.set_buffer(5, Y_buf, Y_off);
            enc.set_value(6, QuantGemvParams{N, K, W.group_size, 0u});
            constexpr uint32_t kSgs = 4u;
            constexpr uint32_t kRowsPerSg = 4u;
            enc.dispatch_threadgroups({ceil_div(N, kSgs * kRowsPerSg), 1, 1}, {32, kSgs, 1});
        } else {
            enc.set_pipeline(*pso_->qlinear_gemm_q8_bf16);
            enc.set_buffer(0, X_buf, X_off);
            enc.set_buffer(1, *W.weight.buffer, W.weight.byte_offset);
            enc.set_buffer(2, *W.scales.buffer, W.scales.byte_offset);
            enc.set_buffer(3, *W.biases.buffer, W.biases.byte_offset);
            enc.set_buffer(4, *dummy_bias_buf_, 0);
            enc.set_buffer(5, Y_buf, Y_off);
            enc.set_value(6, QuantGemmParams{M, N, K, W.group_size, 0u});
            enc.dispatch_threadgroups({ceil_div(N, 32u), ceil_div(M, 32u), 1}, {32, 4, 1});
        }
        return;
    }

    if (M == 1u) {
        enc.set_pipeline(out_f32 ? *pso_->linear_gemv_bf16_to_f32 : *pso_->linear_gemv_bf16);
        enc.set_buffer(0, *W.weight.buffer, W.weight.byte_offset);
        enc.set_buffer(1, X_buf, X_off);
        enc.set_buffer(2, *dummy_bias_buf_, 0);
        enc.set_buffer(3, Y_buf, Y_off);
        enc.set_value(4, GemvParams{N, K, 0u});
        constexpr uint32_t kSgs = 4u;
        constexpr uint32_t kRowsPerSg = 4u;
        enc.dispatch_threadgroups({ceil_div(N, kSgs * kRowsPerSg), 1, 1}, {32, kSgs, 1});
    } else {
        enc.set_pipeline(*pso_->linear_gemm_bf16);
        enc.set_buffer(0, X_buf, X_off);
        enc.set_buffer(1, *W.weight.buffer, W.weight.byte_offset);
        enc.set_buffer(2, *dummy_bias_buf_, 0);
        enc.set_buffer(3, Y_buf, Y_off);
        enc.set_value(4, GemmParams{M, N, K, 0u});
        enc.dispatch_threadgroups({ceil_div(N, 32u), ceil_div(M, 32u), 1}, {32, 4, 1});
    }
}

void Inkling2Model::encode_rmsnorm(metal::ComputeEncoder& enc,
                                   const metal::Buffer& x_buf,
                                   size_t x_off,
                                   const TensorView& w,
                                   const metal::Buffer& out_buf,
                                   size_t out_off,
                                   uint32_t rows) const {
    enc.set_pipeline(*pso_->rmsnorm);
    enc.set_buffer(0, x_buf, x_off);
    enc.set_buffer(1, *w.buffer, w.byte_offset);
    enc.set_buffer(2, out_buf, out_off);
    enc.set_value(3, Inkling2RmsNormParams{rows, config_.hidden_size, config_.rms_norm_eps});
    enc.dispatch_threadgroups({rows, 1, 1}, {256, 1, 1});
}

void Inkling2Model::encode_attn_res(metal::ComputeEncoder& enc,
                                    const metal::Buffer& block_states,
                                    uint32_t num_blocks,
                                    const metal::Buffer& partial,
                                    size_t partial_off,
                                    const metal::Buffer& query_f32,
                                    size_t query_off,
                                    uint32_t num_queries,
                                    const metal::Buffer& out_buf,
                                    uint32_t T) const {
    const uint32_t H = config_.hidden_size;
    enc.set_pipeline(*pso_->attn_res);
    enc.set_buffer(0, block_states, 0);
    enc.set_buffer(1, partial, partial_off);
    enc.set_buffer(2, query_f32, query_off);
    enc.set_buffer(3, out_buf, 0);
    enc.set_value(4, Inkling2AttnResParams{T, H, num_blocks, num_queries, config_.rms_norm_eps,
                                           1.0f / std::sqrt(static_cast<float>(H))});
    enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});
}

void Inkling2Model::encode_message_gate(metal::ComputeEncoder& enc,
                                        const MessageGateWeights& mg,
                                        const metal::Buffer& h_buf,
                                        const metal::Buffer& msg_buf,
                                        size_t msg_off,
                                        const metal::Buffer& out_buf,
                                        uint32_t T) const {
    const uint32_t H = config_.hidden_size;
    const uint32_t R = config_.loop_gate_rank;

    enc.set_pipeline(*pso_->message_gate_prep);
    enc.set_buffer(0, h_buf, 0);
    enc.set_buffer(1, msg_buf, msg_off);
    enc.set_buffer(2, scratch_->mg_cat, 0);
    enc.set_value(3, Inkling2RmsNormParams{T, H, config_.rms_norm_eps});
    enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});

    encode_linear(enc, scratch_->mg_cat, 0, mg.down_proj, scratch_->mg_u, 0, T, R, 2u * H, false);
    encode_linear(enc, scratch_->mg_u, 0, mg.forget_proj, scratch_->mg_forget, 0, T, H, R, false);
    encode_linear(enc, scratch_->mg_u, 0, mg.gain_proj, scratch_->mg_gain, 0, T, H, R, false);

    enc.set_pipeline(*pso_->message_gate);
    enc.set_buffer(0, h_buf, 0);
    enc.set_buffer(1, msg_buf, msg_off);
    enc.set_buffer(2, scratch_->mg_forget, 0);
    enc.set_buffer(3, scratch_->mg_gain, 0);
    enc.set_buffer(4, out_buf, 0);
    enc.set_value(5, Inkling2ElemParams{T * H});
    enc.dispatch_threads({T * H, 1, 1}, {std::min(T * H, 256u), 1, 1});
}

void Inkling2Model::encode_sconv_static(metal::ComputeEncoder& enc,
                                        const metal::Buffer& x_buf,
                                        const TensorView& w,
                                        const metal::Buffer& state_buf,
                                        const metal::Buffer& out_buf,
                                        uint32_t T,
                                        uint32_t C) const {
    const uint32_t k = config_.sconv_kernel_size;
    const float inv_scale = 1.0f / std::sqrt(static_cast<float>(k + 1u));
    enc.set_pipeline(*pso_->sconv_static);
    enc.set_buffer(0, x_buf, 0);
    enc.set_buffer(1, *w.buffer, w.byte_offset);
    enc.set_buffer(2, state_buf, 0);
    enc.set_buffer(3, out_buf, 0);
    enc.set_value(4, Inkling2SconvParams{T, C, k, inv_scale, 0u, 0u});
    enc.dispatch_threads({C, 1, 1}, {std::min(C, 256u), 1, 1});
}

void Inkling2Model::encode_sconv_dynamic(metal::ComputeEncoder& enc,
                                         const metal::Buffer& x_buf,
                                         const metal::Buffer& dyn_in_buf,
                                         const DynamicSconvWeights& sw,
                                         const metal::Buffer& state_buf,
                                         const metal::Buffer& out_buf,
                                         uint32_t T,
                                         uint32_t C) const {
    const uint32_t k = config_.sconv_kernel_size;
    const uint32_t Hkv = config_.num_key_value_heads;
    const uint32_t D = config_.head_dim;
    const float inv_scale = 1.0f / std::sqrt(static_cast<float>(2u * k + 1u));

    QuantLinearWeight wp;
    wp.weight = sw.weight_proj;
    encode_linear(enc, dyn_in_buf, 0, wp, scratch_->dyn_w, 0,
                  T, Hkv * k, config_.hidden_size, false);

    enc.set_pipeline(*pso_->sconv_dynamic);
    enc.set_buffer(0, x_buf, 0);
    enc.set_buffer(1, *sw.static_w.buffer, sw.static_w.byte_offset);
    enc.set_buffer(2, scratch_->dyn_w, 0);
    enc.set_buffer(3, state_buf, 0);
    enc.set_buffer(4, out_buf, 0);
    enc.set_value(5, Inkling2SconvParams{T, C, k, inv_scale, Hkv, D});
    enc.dispatch_threads({C, 1, 1}, {std::min(C, 256u), 1, 1});
}

void Inkling2Model::encode_moe(metal::ComputeEncoder& enc,
                               const LayerWeights& lw,
                               uint32_t T) const {
    const uint32_t H = config_.hidden_size;
    const uint32_t I = config_.intermediate_size;
    const uint32_t E = config_.n_routed_experts;
    const uint32_t K_top = config_.num_experts_per_tok;

    // 1. Fused FP32 router matmul + sigmoid + bias-corrected top-k + normalize * route_scale
    enc.set_pipeline(*pso_->moe_router_linear_topk);
    enc.set_buffer(0, scratch_->mlp_h, 0);
    enc.set_buffer(1, *lw.router_weight.buffer, lw.router_weight.byte_offset);
    enc.set_buffer(2, *lw.router_bias.buffer, lw.router_bias.byte_offset);
    enc.set_buffer(3, scratch_->expert_ids, 0);
    enc.set_buffer(4, scratch_->expert_weights, 0);
    enc.set_value(5, Inkling2MoeRouterLinearParams{T, H, E, K_top, config_.route_scale});
    enc.dispatch_threadgroups({T, 1, 1}, {32, 4, 1});

    // 2. Active experts: w13 + SiTU-GLU -> moe_act[T, K_top, I], then w2 -> moe_out[T, K_top, H]
    constexpr uint32_t kSgs = 4u;
    const auto& ew = lw.experts;
    if (ew.format == ExpertFormat::NVFP4) {
        enc.set_pipeline(*pso_->nvfp4_moe_w13_situ);
        enc.set_buffer(0, *ew.w13_weight.buffer, ew.w13_weight.byte_offset);
        enc.set_buffer(1, *ew.w13_scales.buffer, ew.w13_scales.byte_offset);
        enc.set_buffer(2, *ew.w13_amax.buffer, ew.w13_amax.byte_offset);
        enc.set_buffer(3, *ew.w13_outer_scale_denom.buffer, ew.w13_outer_scale_denom.byte_offset);
        enc.set_buffer(4, scratch_->mlp_h, 0);
        enc.set_buffer(5, scratch_->expert_ids, 0);
        enc.set_buffer(6, scratch_->moe_act, 0);
        enc.set_value(7, Inkling2Nvfp4MoeParams{T, I, H, K_top, config_.mlp_gate_softcap,
                                                config_.mlp_up_softcap});
        enc.dispatch_threadgroups({ceil_div(I, kSgs * 2u), K_top, T}, {32, kSgs, 1});

        enc.set_pipeline(*pso_->nvfp4_moe_w2);
        enc.set_buffer(0, *ew.w2_weight.buffer, ew.w2_weight.byte_offset);
        enc.set_buffer(1, *ew.w2_scales.buffer, ew.w2_scales.byte_offset);
        enc.set_buffer(2, *ew.w2_amax.buffer, ew.w2_amax.byte_offset);
        enc.set_buffer(3, *ew.w2_outer_scale_denom.buffer, ew.w2_outer_scale_denom.byte_offset);
        enc.set_buffer(4, scratch_->moe_act, 0);
        enc.set_buffer(5, scratch_->expert_ids, 0);
        enc.set_buffer(6, scratch_->moe_out, 0);
        enc.set_value(7, Inkling2Nvfp4MoeParams{T, H, I, K_top, 0.0f, 0.0f});
        enc.dispatch_threadgroups({ceil_div(H, kSgs * 4u), K_top, T}, {32, kSgs, 1});
    } else {
        enc.set_pipeline(*pso_->q4g64_moe_w13_situ);
        enc.set_buffer(0, *ew.w13_weight.buffer, ew.w13_weight.byte_offset);
        enc.set_buffer(1, *ew.w13_scales.buffer, ew.w13_scales.byte_offset);
        enc.set_buffer(2, *ew.w13_biases.buffer, ew.w13_biases.byte_offset);
        enc.set_buffer(3, scratch_->mlp_h, 0);
        enc.set_buffer(4, scratch_->expert_ids, 0);
        enc.set_buffer(5, scratch_->moe_act, 0);
        enc.set_value(6, Inkling2Q4MoeParams{T, I, H, ew.group_size, K_top,
                                             config_.mlp_gate_softcap, config_.mlp_up_softcap});
        enc.dispatch_threadgroups({ceil_div(I, kSgs * 2u), K_top, T}, {32, kSgs, 1});

        enc.set_pipeline(*pso_->q4g64_moe_w2);
        enc.set_buffer(0, *ew.w2_weight.buffer, ew.w2_weight.byte_offset);
        enc.set_buffer(1, *ew.w2_scales.buffer, ew.w2_scales.byte_offset);
        enc.set_buffer(2, *ew.w2_biases.buffer, ew.w2_biases.byte_offset);
        enc.set_buffer(3, scratch_->moe_act, 0);
        enc.set_buffer(4, scratch_->expert_ids, 0);
        enc.set_buffer(5, scratch_->moe_out, 0);
        enc.set_value(6, Inkling2Q4MoeParams{T, H, I, ew.group_size, K_top, 0.0f, 0.0f});
        enc.dispatch_threadgroups({ceil_div(H, kSgs * 4u), K_top, T}, {32, kSgs, 1});
    }

    // 3. FP32 weighted reduce across top_k -> mlp_out_h[T, H]
    enc.set_pipeline(*pso_->moe_weighted_reduce);
    enc.set_buffer(0, scratch_->moe_out, 0);
    enc.set_buffer(1, scratch_->expert_weights, 0);
    enc.set_buffer(2, scratch_->mlp_out_h, 0);
    enc.set_value(3, Inkling2MoeReduceParams{T, H, K_top});
    enc.dispatch_threads({H, T, 1}, {std::min(H, 256u), 1, 1});
}

void Inkling2Model::encode_layer(metal::ComputeEncoder& enc,
                                 uint32_t phys_layer,
                                 uint32_t slot,
                                 bool has_messages,
                                 uint32_t loop_layer_idx,
                                 uint32_t num_blocks,
                                 uint32_t T,
                                 uint32_t pos_offset,
                                 Inkling2Cache& cache) const {
    const auto& lw = layers_[phys_layer];
    const uint32_t H = config_.hidden_size;
    const uint32_t Hq = config_.num_attention_heads;
    const uint32_t Hkv = config_.num_key_value_heads;
    const uint32_t D = config_.head_dim;
    const uint32_t Q_DIM = config_.q_dim();
    const uint32_t KV_DIM = config_.kv_dim();
    const uint32_t d_rel = config_.d_rel;
    const uint32_t R_DIM = config_.rel_dim();
    const uint32_t rel_extent = config_.rel_extent;
    const size_t eb = sizeof(uint16_t);
    const size_t th_bytes = size_t(T) * H * eb;
    const uint32_t kv_cap = cache.slot_capacity(slot);
    const uint32_t is_ring = cache.slot_is_ring(slot) ? 1u : 0u;
    const uint32_t win = lw.is_local ? config_.sliding_window_size : 0u;
    const uint32_t apply_logscale = lw.is_local ? 0u : 1u;

    // 1. Attention input attn_res (layer 0 skips attn_res and uses h directly)
    if (phys_layer > 0u) {
        const uint32_t nq = lw.is_local ? 1u : 3u;
        encode_attn_res(enc, scratch_->block_states, num_blocks,
                        scratch_->h, 0,
                        *lw.attn_res_q.buffer, lw.attn_res_q.byte_offset, nq,
                        scratch_->attn_in, T);
    }

    // 2. Cross-pass message retrieval (passes 1 & 2)
    if (has_messages) {
        const uint32_t pre_loop_blocks = config_.num_pre_loop_blocks();
        const uint32_t num_prev_blocks =
            (config_.max_attn_res_blocks() > pre_loop_blocks + 1u)
                ? 1u // matches Inkling-2-Mini [h_12, h_18]; updated below dynamically if needed
                : 0u;
        // Exact prev_blocks count passed via msg_states: forward_chunk populates [0..num_prev) + partial.
        const uint32_t actual_prev_blocks =
            (config_.loop_end > config_.loop_start)
                ? [&]() {
                      uint32_t c = 0u;
                      for (uint32_t l = config_.loop_start; l < config_.loop_end; ++l) {
                          if (config_.is_block_boundary(l)) ++c;
                      }
                      return (c > 0u) ? (c - 1u) : 0u;
                  }()
                : num_prev_blocks;
        const size_t q_off = size_t(loop_layer_idx) * 4u * H * sizeof(float);
        encode_attn_res(enc, scratch_->msg_states, actual_prev_blocks,
                        scratch_->msg_states, size_t(actual_prev_blocks) * th_bytes,
                        *message_queries_buf_, q_off, 4u,
                        scratch_->messages, T);
    }

    // 3. Message gates + input norms -> h_q, h_k, h_v
    const metal::Buffer* k_in_buf = &scratch_->h_k;
    const metal::Buffer* v_in_buf = &scratch_->h_v;

    if (lw.is_local) {
        const metal::Buffer& base_a = (phys_layer == 0u) ? scratch_->h : scratch_->attn_in;
        if (has_messages) {
            encode_message_gate(enc, lw.msg_q, base_a, scratch_->messages, 0u * th_bytes,
                                scratch_->mg_tmp, T);
            encode_rmsnorm(enc, scratch_->mg_tmp, 0, lw.attn_norm, scratch_->h_q, 0, T);

            encode_message_gate(enc, lw.msg_k, base_a, scratch_->messages, 1u * th_bytes,
                                scratch_->mg_tmp, T);
            encode_rmsnorm(enc, scratch_->mg_tmp, 0, lw.attn_norm, scratch_->h_k, 0, T);

            encode_message_gate(enc, lw.msg_v, base_a, scratch_->messages, 2u * th_bytes,
                                scratch_->mg_tmp, T);
            encode_rmsnorm(enc, scratch_->mg_tmp, 0, lw.attn_norm, scratch_->h_v, 0, T);
        } else {
            encode_rmsnorm(enc, base_a, 0, lw.attn_norm, scratch_->h_q, 0, T);
            k_in_buf = &scratch_->h_q;
            v_in_buf = &scratch_->h_q;
        }
    } else {
        // Full layers always have 3 attn_res outputs stored at attn_in[0..2] (layer 0 is sliding).
        if (has_messages) {
            encode_message_gate(enc, lw.msg_q, scratch_->attn_in, scratch_->messages, 0u * th_bytes,
                                scratch_->mg_tmp, T);
            encode_rmsnorm(enc, scratch_->mg_tmp, 0, lw.q_input_norm, scratch_->h_q, 0, T);

            // attn_in[1] and attn_in[2] are at nonzero offsets, copy cleanly via add(0)? Simpler:
            // reuse mg_cat offset? No — message_gate_prep takes buffer offset 0, so copy slice via
            // inkling2_add_bf16? Better: run message_gate_prep with offset helper below.
            auto gate_from_off = [&](const MessageGateWeights& mg,
                                     size_t a_off,
                                     size_t m_off,
                                     const TensorView& norm_w,
                                     const metal::Buffer& dst) {
                const uint32_t R = config_.loop_gate_rank;
                enc.set_pipeline(*pso_->message_gate_prep);
                enc.set_buffer(0, scratch_->attn_in, a_off);
                enc.set_buffer(1, scratch_->messages, m_off);
                enc.set_buffer(2, scratch_->mg_cat, 0);
                enc.set_value(3, Inkling2RmsNormParams{T, H, config_.rms_norm_eps});
                enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});

                encode_linear(enc, scratch_->mg_cat, 0, mg.down_proj, scratch_->mg_u, 0,
                              T, R, 2u * H, false);
                encode_linear(enc, scratch_->mg_u, 0, mg.forget_proj, scratch_->mg_forget, 0,
                              T, H, R, false);
                encode_linear(enc, scratch_->mg_u, 0, mg.gain_proj, scratch_->mg_gain, 0,
                              T, H, R, false);

                enc.set_pipeline(*pso_->message_gate);
                enc.set_buffer(0, scratch_->attn_in, a_off);
                enc.set_buffer(1, scratch_->messages, m_off);
                enc.set_buffer(2, scratch_->mg_forget, 0);
                enc.set_buffer(3, scratch_->mg_gain, 0);
                enc.set_buffer(4, scratch_->mg_tmp, 0);
                enc.set_value(5, Inkling2ElemParams{T * H});
                enc.dispatch_threads({T * H, 1, 1}, {std::min(T * H, 256u), 1, 1});

                encode_rmsnorm(enc, scratch_->mg_tmp, 0, norm_w, dst, 0, T);
            };
            gate_from_off(lw.msg_k, 1u * th_bytes, 1u * th_bytes, lw.k_input_norm, scratch_->h_k);
            gate_from_off(lw.msg_v, 2u * th_bytes, 2u * th_bytes, lw.v_input_norm, scratch_->h_v);
        } else {
            encode_rmsnorm(enc, scratch_->attn_in, 0u * th_bytes, lw.q_input_norm, scratch_->h_q, 0, T);
            encode_rmsnorm(enc, scratch_->attn_in, 1u * th_bytes, lw.k_input_norm, scratch_->h_k, 0, T);
            encode_rmsnorm(enc, scratch_->attn_in, 2u * th_bytes, lw.v_input_norm, scratch_->h_v, 0, T);
        }
    }

    // 4. Q / K / V projections + sconv + L2-clip / LogScale / V-RMSNorm
    encode_linear(enc, scratch_->h_q, 0, lw.wq_du, scratch_->q, 0, T, Q_DIM, H, false);
    enc.set_pipeline(*pso_->qk_norm_logscale);
    enc.set_buffer(0, scratch_->q, 0);
    enc.set_buffer(1, *lw.q_l2_clip_scale.buffer, lw.q_l2_clip_scale.byte_offset);
    enc.set_value(2, Inkling2HeadNormParams{
                         T, Hq, D, pos_offset, config_.qk_l2_clip_threshold, config_.rms_norm_eps,
                         apply_logscale, config_.log_scaling_alpha,
                         static_cast<float>(config_.log_scaling_n_floor)});
    enc.dispatch_threadgroups({Hq, T, 1}, {32, 1, 1});

    encode_linear(enc, *k_in_buf, 0, lw.wk_dv, scratch_->k, 0, T, KV_DIM, H, false);
    if (lw.is_local) {
        encode_sconv_static(enc, scratch_->k, lw.k_sconv_static.weight,
                            cache.conv_state(slot, 0u), scratch_->k, T, KV_DIM);
    } else {
        encode_sconv_dynamic(enc, scratch_->k, *k_in_buf, lw.k_sconv_dyn,
                             cache.conv_state(slot, 0u), scratch_->k, T, KV_DIM);
    }
    enc.set_pipeline(*pso_->l2_clip);
    enc.set_buffer(0, scratch_->k, 0);
    enc.set_value(1, Inkling2HeadNormParams{
                         T, Hkv, D, pos_offset, config_.qk_l2_clip_threshold, config_.rms_norm_eps,
                         0u, 0.0f, 1.0f});
    enc.dispatch_threadgroups({Hkv, T, 1}, {32, 1, 1});

    encode_linear(enc, *v_in_buf, 0, lw.wv_dv, scratch_->v, 0, T, KV_DIM, H, false);
    if (lw.is_local) {
        encode_sconv_static(enc, scratch_->v, lw.v_sconv_static.weight,
                            cache.conv_state(slot, 1u), scratch_->v, T, KV_DIM);
    } else {
        encode_sconv_dynamic(enc, scratch_->v, *v_in_buf, lw.v_sconv_dyn,
                             cache.conv_state(slot, 1u), scratch_->v, T, KV_DIM);
    }
    enc.set_pipeline(*pso_->v_rmsnorm);
    enc.set_buffer(0, scratch_->v, 0);
    enc.set_value(1, Inkling2HeadNormParams{
                         T, Hkv, D, pos_offset, 0.0f, config_.rms_norm_eps, 0u, 0.0f, 1.0f});
    enc.dispatch_threadgroups({Hkv, T, 1}, {32, 1, 1});

    // 5. Append K/V to logical slot cache (ring buffer on sliding layers)
    enc.set_pipeline(*pso_->kv_append);
    enc.set_buffer(0, scratch_->k, 0);
    enc.set_buffer(1, scratch_->v, 0);
    enc.set_buffer(2, cache.k_buffer(slot), 0);
    enc.set_buffer(3, cache.v_buffer(slot), 0);
    enc.set_value(4, Inkling2KvAppendParams{T, Hkv, D, kv_cap, pos_offset, is_ring});
    enc.dispatch_threads({D, Hkv, T}, {std::min(D, 32u), 1, 1});

    // 6. Relative position bias + attention sink logits
    encode_linear(enc, scratch_->h_q, 0, lw.wr_du, scratch_->rel_states, 0, T, R_DIM, H, false);
    enc.set_pipeline(*pso_->rel_norm_logscale);
    enc.set_buffer(0, scratch_->rel_states, 0);
    enc.set_buffer(1, *lw.rel_l2_clip_scale.buffer, lw.rel_l2_clip_scale.byte_offset);
    enc.set_value(2, Inkling2HeadNormParams{
                         T, Hq, d_rel, pos_offset, config_.rel_l2_clip_threshold,
                         config_.rms_norm_eps, apply_logscale, config_.log_scaling_alpha,
                         static_cast<float>(config_.log_scaling_n_floor)});
    enc.dispatch_threadgroups({Hq, T, 1}, {32, 1, 1});

    enc.set_pipeline(*pso_->rel_logits);
    enc.set_buffer(0, scratch_->rel_states, 0);
    enc.set_buffer(1, *lw.rel_logits_proj.buffer, lw.rel_logits_proj.byte_offset);
    enc.set_buffer(2, scratch_->rel_logits, 0);
    enc.set_value(3, Inkling2RelLogitsParams{T, Hq, d_rel, rel_extent});
    enc.dispatch_threads({rel_extent, Hq, T}, {std::min(rel_extent, 128u), 1, 1});

    QuantLinearWeight sink_w;
    sink_w.weight = lw.attn_sink_proj;
    encode_linear(enc, scratch_->h_q, 0, sink_w, scratch_->sinks, 0, T, Hq, H, false);

    // 7. Attention (NO RoPE, ring sliding / full causal, rel bias, FP32 sink)
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
    const uint32_t kv_len = pos_offset + T;
    const uint32_t active_kv = (win > 0u && kv_len > win) ? win : kv_len;

    if (T == 1u && D == 128u && config_.gqa_ratio() >= 2u && active_kv >= 128u) {
        const uint32_t num_splits =
            std::min<uint32_t>(kMaxAttnSplits, std::max<uint32_t>(1u, active_kv / 64u));
        const uint32_t gqa_sgs = std::min<uint32_t>(config_.gqa_ratio(), 8u);
        const Inkling2AttentionSplitParams sp{
            Hq, Hkv, D, kv_cap, kv_len, num_splits, win, is_ring, rel_extent, attn_scale};

        enc.set_pipeline(*pso_->attention_decode_split);
        enc.set_buffer(0, scratch_->q, 0);
        enc.set_buffer(1, cache.k_buffer(slot), 0);
        enc.set_buffer(2, cache.v_buffer(slot), 0);
        enc.set_buffer(3, scratch_->rel_logits, 0);
        enc.set_buffer(4, scratch_->attn_partial_o, 0);
        enc.set_buffer(5, scratch_->attn_partial_m, 0);
        enc.set_buffer(6, scratch_->attn_partial_l, 0);
        enc.set_value(7, sp);
        enc.dispatch_threadgroups({Hkv, num_splits, 1}, {32, gqa_sgs, 1});

        enc.set_pipeline(*pso_->attention_decode_reduce);
        enc.set_buffer(0, scratch_->attn_partial_o, 0);
        enc.set_buffer(1, scratch_->attn_partial_m, 0);
        enc.set_buffer(2, scratch_->attn_partial_l, 0);
        enc.set_buffer(3, scratch_->sinks, 0);
        enc.set_buffer(4, scratch_->attn_out, 0);
        enc.set_value(5, sp);
        enc.dispatch_threadgroups({Hq, 1, 1}, {32, 1, 1});
    } else {
        const uint32_t num_sgs = (D == 128u && active_kv >= 128u) ? 4u : 1u;
        enc.set_pipeline(*pso_->attention);
        enc.set_buffer(0, scratch_->q, 0);
        enc.set_buffer(1, cache.k_buffer(slot), 0);
        enc.set_buffer(2, cache.v_buffer(slot), 0);
        enc.set_buffer(3, scratch_->rel_logits, 0);
        enc.set_buffer(4, scratch_->sinks, 0);
        enc.set_buffer(5, scratch_->attn_out, 0);
        enc.set_value(6, Inkling2AttentionParams{T, Hq, Hkv, D, kv_cap, pos_offset, win, is_ring,
                                                 rel_extent, attn_scale});
        enc.dispatch_threadgroups({Hq, T, 1}, {32, num_sgs, 1});
    }

    // 8. Output sigmoid gate + wo_ud + post-attn sconv
    encode_linear(enc, scratch_->h_q, 0, lw.gate_attn, scratch_->gate_attn, 0, T, Q_DIM, H, false);
    enc.set_pipeline(*pso_->attn_gate);
    enc.set_buffer(0, scratch_->attn_out, 0);
    enc.set_buffer(1, scratch_->gate_attn, 0);
    enc.set_buffer(2, scratch_->attn_out, 0);
    enc.set_value(3, Inkling2ElemParams{T * Q_DIM});
    enc.dispatch_threads({T * Q_DIM, 1, 1}, {std::min(T * Q_DIM, 256u), 1, 1});

    encode_linear(enc, scratch_->attn_out, 0, lw.wo_ud, scratch_->attn_out_h, 0, T, H, Q_DIM, false);
    encode_sconv_static(enc, scratch_->attn_out_h, lw.attn_sconv.weight,
                        cache.conv_state(slot, 2u), scratch_->attn_out_h, T, H);

    // 9. Block-boundary residual split (block_residual was already copied to block_states[num_blocks]
    //    before entering encode_layer on boundary layers).
    const uint32_t local_blocks = lw.is_block_boundary ? (num_blocks + 1u) : num_blocks;
    const metal::Buffer* res_buf = &scratch_->attn_out_h;
    if (!lw.is_block_boundary) {
        enc.set_pipeline(*pso_->add);
        enc.set_buffer(0, scratch_->h, 0);
        enc.set_buffer(1, scratch_->attn_out_h, 0);
        enc.set_buffer(2, scratch_->residual, 0);
        enc.set_value(3, Inkling2ElemParams{T * H});
        enc.dispatch_threads({T * H, 1, 1}, {std::min(T * H, 256u), 1, 1});
        res_buf = &scratch_->residual;
    }

    // 10. MLP attn_res + optional msg_mlp gate + mlp_norm + MoE + post-mlp sconv + residual add
    encode_attn_res(enc, scratch_->block_states, local_blocks,
                    *res_buf, 0,
                    *lw.mlp_res_q.buffer, lw.mlp_res_q.byte_offset, 1u,
                    scratch_->mlp_in, T);
    if (has_messages) {
        encode_message_gate(enc, lw.msg_mlp, scratch_->mlp_in, scratch_->messages, 3u * th_bytes,
                            scratch_->mlp_in, T);
    }
    encode_rmsnorm(enc, scratch_->mlp_in, 0, lw.mlp_norm, scratch_->mlp_h, 0, T);
    encode_moe(enc, lw, T);
    encode_sconv_static(enc, scratch_->mlp_out_h, lw.mlp_sconv.weight,
                        cache.conv_state(slot, 3u), scratch_->mlp_out_h, T, H);

    enc.set_pipeline(*pso_->add);
    enc.set_buffer(0, *res_buf, 0);
    enc.set_buffer(1, scratch_->mlp_out_h, 0);
    enc.set_buffer(2, scratch_->h, 0);
    enc.set_value(3, Inkling2ElemParams{T * H});
    enc.dispatch_threads({T * H, 1, 1}, {std::min(T * H, 256u), 1, 1});
}

ForwardStats Inkling2Model::forward(std::span<const uint32_t> token_ids,
                                    Inkling2Cache& cache,
                                    const std::function<bool()>& should_cancel) {
    return forward_mm(token_ids, nullptr, {}, cache, should_cancel);
}

ForwardStats Inkling2Model::forward_with_images(std::span<const uint32_t> token_ids,
                                                std::span<const PreprocessedImage> images,
                                                std::span<const int32_t> vis_row_idx,
                                                Inkling2Cache& cache,
                                                const std::function<bool()>& should_cancel) {
    if (images.empty()) {
        return forward_mm(token_ids, nullptr, {}, cache, should_cancel);
    }
    if (!has_vision_) {
        throw std::runtime_error("Model has no vision tower weights");
    }
    size_t total_vis_tokens = 0;
    for (const auto& img : images) total_vis_tokens += img.num_image_tokens();
    metal::Buffer vis_buf = device_.create_buffer(
        checked_mul_size(total_vis_tokens * config_.hidden_size, sizeof(uint16_t), "vis_embeds"),
        metal::StorageMode::Private);
    size_t row_off = 0;
    for (const auto& img : images) {
        encode_vision_into(img, vis_buf, row_off);
        row_off += img.num_image_tokens();
    }
    return forward_mm(token_ids, &vis_buf, vis_row_idx, cache, should_cancel);
}

ForwardStats Inkling2Model::forward_mm(std::span<const uint32_t> token_ids,
                                       const metal::Buffer* vis_embeds,
                                       std::span<const int32_t> vis_row_idx,
                                       Inkling2Cache& cache,
                                       const std::function<bool()>& should_cancel) {
    if (token_ids.empty()) {
        throw std::invalid_argument("Inkling2Model::forward requires at least 1 token");
    }
    if (vis_embeds && vis_row_idx.size() != token_ids.size()) {
        throw std::invalid_argument("vis_row_idx size must match token_ids size");
    }
    if (cache.seq_len() > cache.max_seq_len() ||
        token_ids.size() > static_cast<size_t>(cache.max_seq_len() - cache.seq_len())) {
        throw std::runtime_error("Inkling2Cache overflow: seq_len=" +
                                 std::to_string(cache.seq_len()) + " + " +
                                 std::to_string(token_ids.size()) + " > max_seq_len=" +
                                 std::to_string(cache.max_seq_len()));
    }

    ForwardStats total{};
    size_t offset = 0;
    while (offset < token_ids.size()) {
        if (should_cancel && should_cancel()) break;
        const size_t chunk_len = std::min<size_t>(kPrefillChunkSize, token_ids.size() - offset);
        const bool is_last = (offset + chunk_len == token_ids.size());
        std::span<const int32_t> idx_chunk;
        if (vis_embeds) idx_chunk = vis_row_idx.subspan(offset, chunk_len);
        auto st = forward_chunk(token_ids.subspan(offset, chunk_len), vis_embeds, idx_chunk,
                                cache, is_last);
        total.num_tokens += st.num_tokens;
        total.wall_ms += st.wall_ms;
        total.gpu_ms += st.gpu_ms;
        offset += chunk_len;
    }
    return total;
}

ForwardStats Inkling2Model::forward_chunk(std::span<const uint32_t> chunk,
                                          const metal::Buffer* vis_embeds,
                                          std::span<const int32_t> vis_row_idx_chunk,
                                          Inkling2Cache& cache,
                                          bool compute_logits) {
    const uint32_t T = static_cast<uint32_t>(chunk.size());
    const uint32_t pos_offset = cache.seq_len();
    const uint32_t H = config_.hidden_size;
    const size_t eb = sizeof(uint16_t);
    const size_t th_bytes = static_cast<size_t>(T) * H * eb;

    ensure_scratch(T);
    std::memcpy(scratch_->token_ids.data(), chunk.data(), static_cast<size_t>(T) * sizeof(uint32_t));
    bool chunk_has_vision = false;
    if (vis_embeds && !vis_row_idx_chunk.empty()) {
        for (int32_t idx : vis_row_idx_chunk) {
            if (idx >= 0) {
                chunk_has_vision = true;
                break;
            }
        }
        if (chunk_has_vision) {
            std::memcpy(scratch_->vis_row_idx.data(), vis_row_idx_chunk.data(),
                        static_cast<size_t>(T) * sizeof(int32_t));
        }
    }

    const auto wall_t0 = std::chrono::steady_clock::now();
    auto cb = device_.create_command_buffer();
    {
        auto enc = cb.begin_compute();

        auto run_layer_with_boundary = [&](uint32_t phys_layer,
                                           uint32_t slot,
                                           bool has_messages,
                                           uint32_t loop_layer_idx,
                                           uint32_t& num_blocks) {
            if (layers_[phys_layer].is_block_boundary) {
                // Save block_residual into block_states[num_blocks] BEFORE running the layer
                // so mlp_input attends over [block_states[0..num_blocks], attn_out_h].
                enc.end();
                cb.blit_copy(scratch_->h, 0, scratch_->block_states,
                             size_t(num_blocks) * th_bytes, th_bytes);
                enc = cb.begin_compute();
            }
            encode_layer(enc, phys_layer, slot, has_messages, loop_layer_idx,
                         num_blocks, T, pos_offset, cache);
            if (layers_[phys_layer].is_block_boundary) {
                ++num_blocks;
            }
        };

        // 1. Embedding + embed_norm (+ vision splice AFTER embed_norm — image embeddings bypass norm!)
        encode_embedding(enc, T);
        encode_rmsnorm(enc, scratch_->h, 0, embed_norm_, scratch_->h, 0, T);
        if (chunk_has_vision) {
            enc.set_pipeline(*pso_->splice_vision);
            enc.set_buffer(0, scratch_->h, 0);
            enc.set_buffer(1, *vis_embeds, 0);
            enc.set_buffer(2, scratch_->vis_row_idx, 0);
            enc.set_value(3, Inkling2SpliceParams{T, H});
            enc.dispatch_threads({H, T, 1}, {std::min(H, 256u), 1, 1});
        }

        uint32_t num_blocks = 0u;
        const uint32_t loop_start = config_.loop_start;
        const uint32_t loop_end = config_.loop_end;
        const uint32_t num_passes = config_.loop_num_passes;

        // 2. Prelude layers [0 .. loop_start)
        const uint32_t pre_end = (num_passes > 1u) ? loop_start : config_.num_hidden_layers;
        for (uint32_t l = 0; l < pre_end; ++l) {
            run_layer_with_boundary(l, l, false, 0u, num_blocks);
        }

        // 3. Looped core layers [loop_start .. loop_end) x num_passes
        if (num_passes > 1u) {
            const uint32_t pre_loop_blocks = num_blocks;

            enc.end();
            cb.blit_copy(scratch_->h, 0, scratch_->pre_loop_h, 0, th_bytes);
            enc = cb.begin_compute();

            // Pass 0
            for (uint32_t l = loop_start; l < loop_end; ++l) {
                run_layer_with_boundary(l, config_.logical_slot(l, 0u), false, 0u, num_blocks);
            }

            // Passes 1 .. num_passes - 1
            for (uint32_t p = 1u; p < num_passes; ++p) {
                const uint32_t prev_start = pre_loop_blocks + 1u; // skip h_0, h_6
                const uint32_t num_prev = (num_blocks > prev_start) ? (num_blocks - prev_start) : 0u;
                enc.end();
                for (uint32_t bi = 0; bi < num_prev; ++bi) {
                    cb.blit_copy(scratch_->block_states, size_t(prev_start + bi) * th_bytes,
                                 scratch_->msg_states, size_t(bi) * th_bytes, th_bytes);
                }
                cb.blit_copy(scratch_->h, 0, scratch_->msg_states,
                             size_t(num_prev) * th_bytes, th_bytes);
                // Reset to pre_loop state
                cb.blit_copy(scratch_->pre_loop_h, 0, scratch_->h, 0, th_bytes);
                enc = cb.begin_compute();
                num_blocks = pre_loop_blocks;

                for (uint32_t l = loop_start; l < loop_end; ++l) {
                    run_layer_with_boundary(l, config_.logical_slot(l, p), true,
                                            l - loop_start, num_blocks);
                }
            }

            // 4. Coda layers [loop_end .. num_hidden_layers)
            for (uint32_t l = loop_end; l < config_.num_hidden_layers; ++l) {
                run_layer_with_boundary(l, l, false, 0u, num_blocks);
            }
        }

        // 5. Final attn_res + norm + unembed + softcap(30.0) for the last token
        if (compute_logits) {
            // Run final_input across T so [M, T, H] block_states row indices always align cleanly.
            encode_attn_res(enc, scratch_->block_states, num_blocks,
                            scratch_->h, 0,
                            *output_res_q_.buffer, output_res_q_.byte_offset, 1u,
                            scratch_->mlp_in, T);
            const size_t last_off = size_t(T - 1u) * H * eb;
            encode_rmsnorm(enc, scratch_->mlp_in, last_off, final_norm_, scratch_->mlp_h, 0, 1u);
            encode_linear(enc, scratch_->mlp_h, 0, unembed_, *logits_buf_, 0,
                          1u, config_.unpadded_vocab_size, H, /*out_f32=*/true);
            if (config_.final_logit_softcapping > 0.0f) {
                enc.set_pipeline(*pso_->softcap_f32);
                enc.set_buffer(0, *logits_buf_, 0);
                enc.set_buffer(1, *logits_buf_, 0);
                enc.set_value(2, Inkling2SoftcapParams{config_.unpadded_vocab_size,
                                                       config_.final_logit_softcapping});
                enc.dispatch_threads({config_.unpadded_vocab_size, 1, 1}, {256, 1, 1});
            }
        }
    }

    cb.commit();
    cb.wait_until_completed();
    const auto wall_t1 = std::chrono::steady_clock::now();

    cache.advance(T);

    ForwardStats st;
    st.num_tokens = T;
    st.wall_ms = std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
    st.gpu_ms = cb.gpu_elapsed_ms();
    return st;
}

} // namespace metal_lm
