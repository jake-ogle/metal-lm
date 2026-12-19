#include "metal_lm/config.h"

#include <yyjson.h>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace metal_lm {

namespace {

std::string read_file_to_string(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open file: " + p.string());
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

uint32_t req_u32(yyjson_val* root, const char* key) {
    yyjson_val* v = yyjson_obj_get(root, key);
    if (!v || !yyjson_is_num(v)) {
        throw std::runtime_error(std::string("Missing or invalid integer key in config.json: ") +
                                 key);
    }
    return static_cast<uint32_t>(yyjson_get_uint(v));
}

uint32_t opt_u32(yyjson_val* root, const char* key, uint32_t def) {
    yyjson_val* v = yyjson_obj_get(root, key);
    if (!v || !yyjson_is_num(v)) return def;
    return static_cast<uint32_t>(yyjson_get_uint(v));
}

float opt_f32(yyjson_val* root, const char* key, float def) {
    yyjson_val* v = yyjson_obj_get(root, key);
    if (!v || !yyjson_is_num(v)) return def;
    return static_cast<float>(yyjson_get_num(v));
}

bool opt_bool(yyjson_val* root, const char* key, bool def) {
    yyjson_val* v = yyjson_obj_get(root, key);
    if (!v || !yyjson_is_bool(v)) return def;
    return yyjson_get_bool(v);
}

std::string opt_str(yyjson_val* root, const char* key, std::string def = {}) {
    yyjson_val* v = yyjson_obj_get(root, key);
    if (!v || !yyjson_is_str(v)) return def;
    return std::string(yyjson_get_str(v), yyjson_get_len(v));
}

DType parse_torch_dtype(std::string_view s) {
    if (s == "bfloat16") return DType::BF16;
    if (s == "float16") return DType::F16;
    if (s == "float32") return DType::F32;
    return DType::BF16;
}

} // namespace

ModelConfig ModelConfig::load_from_file(const std::filesystem::path& config_path) {
    std::string raw = read_file_to_string(config_path);
    yyjson_read_err err{};
    yyjson_doc* doc = yyjson_read_opts(raw.data(), raw.size(), 0, nullptr, &err);
    if (!doc) {
        throw std::runtime_error("Failed to parse " + config_path.string() + ": " +
                                 (err.msg ? err.msg : "json error"));
    }

    struct DocGuard {
        yyjson_doc* d;
        ~DocGuard() { yyjson_doc_free(d); }
    } guard{doc};

    yyjson_val* root = yyjson_doc_get_root(doc);
    if (!root || !yyjson_is_obj(root)) {
        throw std::runtime_error("config.json root is not a JSON object");
    }

    ModelConfig cfg;
    cfg.model_type = opt_str(root, "model_type", "llama");

    if (yyjson_val* archs = yyjson_obj_get(root, "architectures");
        archs && yyjson_is_arr(archs) && yyjson_arr_size(archs) > 0) {
        yyjson_val* first = yyjson_arr_get_first(archs);
        if (first && yyjson_is_str(first)) {
            cfg.architecture.assign(yyjson_get_str(first), yyjson_get_len(first));
        }
    }

    cfg.vocab_size = req_u32(root, "vocab_size");
    cfg.hidden_size = req_u32(root, "hidden_size");
    cfg.intermediate_size = req_u32(root, "intermediate_size");
    cfg.num_hidden_layers = req_u32(root, "num_hidden_layers");
    cfg.num_attention_heads = req_u32(root, "num_attention_heads");
    cfg.num_key_value_heads = opt_u32(root, "num_key_value_heads", cfg.num_attention_heads);
    cfg.head_dim = opt_u32(root, "head_dim", cfg.hidden_size / cfg.num_attention_heads);
    cfg.max_position_embeddings = opt_u32(root, "max_position_embeddings", 4096);

    cfg.rms_norm_eps = opt_f32(root, "rms_norm_eps", 1e-6f);
    cfg.rope_theta = opt_f32(root, "rope_theta", 10000.0f);
    cfg.tie_word_embeddings = opt_bool(root, "tie_word_embeddings", false);

    // Qwen2 uses QKV bias by default (O projection has no bias).
    bool default_attn_bias = (cfg.model_type == "qwen2");
    cfg.attention_bias = opt_bool(root, "attention_bias", default_attn_bias);
    cfg.qk_norm = (cfg.model_type == "qwen3");
    cfg.is_causal = opt_bool(root, "is_causal", true);

    std::string dtype_str = opt_str(root, "torch_dtype");
    if (dtype_str.empty()) dtype_str = opt_str(root, "dtype", "bfloat16");
    cfg.dtype = parse_torch_dtype(dtype_str);

    if (yyjson_val* bos = yyjson_obj_get(root, "bos_token_id"); bos && yyjson_is_num(bos)) {
        cfg.bos_token_id = static_cast<int32_t>(yyjson_get_sint(bos));
    }
    if (yyjson_val* mask = yyjson_obj_get(root, "mask_token_id"); mask && yyjson_is_num(mask)) {
        cfg.mask_token_id = static_cast<int32_t>(yyjson_get_sint(mask));
    }
    if (yyjson_val* se = yyjson_obj_get(root, "state_end_token_id"); se && yyjson_is_num(se)) {
        cfg.state_end_token_id = static_cast<int32_t>(yyjson_get_sint(se));
    }

    if (yyjson_val* eos = yyjson_obj_get(root, "eos_token_id")) {
        if (yyjson_is_num(eos)) {
            cfg.eos_token_ids.push_back(static_cast<int32_t>(yyjson_get_sint(eos)));
        } else if (yyjson_is_arr(eos)) {
            size_t idx = 0, max = 0;
            yyjson_val* item = nullptr;
            yyjson_arr_foreach(eos, idx, max, item) {
                if (yyjson_is_num(item)) {
                    cfg.eos_token_ids.push_back(static_cast<int32_t>(yyjson_get_sint(item)));
                }
            }
        }
    }

    yyjson_val* rs = yyjson_obj_get(root, "rope_scaling");
    if (!rs || !yyjson_is_obj(rs)) {
        rs = yyjson_obj_get(root, "rope_parameters");
    }
    if (rs && yyjson_is_obj(rs)) {
        cfg.rope_scaling.type = opt_str(rs, "rope_type");
        if (cfg.rope_scaling.type.empty()) cfg.rope_scaling.type = opt_str(rs, "type");
        cfg.rope_theta = opt_f32(rs, "rope_theta", cfg.rope_theta);
        cfg.rope_scaling.factor = opt_f32(rs, "factor", 1.0f);
        cfg.rope_scaling.low_freq_factor = opt_f32(rs, "low_freq_factor", 1.0f);
        cfg.rope_scaling.high_freq_factor = opt_f32(rs, "high_freq_factor", 4.0f);
        cfg.rope_scaling.beta_fast = opt_f32(rs, "beta_fast", 32.0f);
        cfg.rope_scaling.beta_slow = opt_f32(rs, "beta_slow", 1.0f);
        cfg.rope_scaling.mscale = opt_f32(rs, "mscale", 0.0f);
        cfg.rope_scaling.mscale_all_dim = opt_f32(rs, "mscale_all_dim", 0.0f);
        cfg.rope_scaling.attention_factor = opt_f32(rs, "attention_factor", 0.0f);
        cfg.rope_scaling.llama_4_scaling_beta = opt_f32(rs, "llama_4_scaling_beta", 0.0f);
        cfg.rope_scaling.truncate = opt_bool(rs, "truncate", true);
        cfg.rope_scaling.original_max_position_embeddings =
            opt_u32(rs, "original_max_position_embeddings", 0);
    }

    yyjson_val* qcfg = yyjson_obj_get(root, "quantization");
    if (!qcfg || !yyjson_is_obj(qcfg)) {
        yyjson_val* alt = yyjson_obj_get(root, "quantization_config");
        if (alt && yyjson_is_obj(alt)) {
            std::string method = opt_str(alt, "quant_method");
            if (method.empty() || method == "mlx") {
                qcfg = alt;
            }
        }
    }
    if (qcfg && yyjson_is_obj(qcfg)) {
        uint32_t bits = opt_u32(qcfg, "bits", 0u);
        uint32_t group_size = opt_u32(qcfg, "group_size", 64u);
        if (bits != 0u) {
            if (bits != 4u && bits != 8u) {
                throw std::runtime_error("Unsupported quantization bits in config.json: " +
                                         std::to_string(bits) + " (supported: 4, 8)");
            }
            if (group_size != 32u && group_size != 64u && group_size != 128u) {
                throw std::runtime_error("Unsupported quantization group_size in config.json: " +
                                         std::to_string(group_size) + " (supported: 32, 64, 128)");
            }
            cfg.quantization.bits = bits;
            cfg.quantization.group_size = group_size;
        }
    }

    return cfg;
}

ModelConfig ModelConfig::load_from_dir(const std::filesystem::path& model_dir) {
    return load_from_file(model_dir / "config.json");
}

} // namespace metal_lm
