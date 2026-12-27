#include "metal_lm/config.h"

#include <yyjson.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <set>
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
    if (in.bad()) {
        throw std::runtime_error("Failed while reading file: " + p.string());
    }
    return ss.str();
}

uint32_t req_u32(yyjson_val* root, const char* key) {
    yyjson_val* v = yyjson_obj_get(root, key);
    if (!v || !yyjson_is_uint(v)) {
        throw std::runtime_error(std::string("Missing or invalid unsigned integer key in config.json: ") +
                                 key);
    }
    const uint64_t val = yyjson_get_uint(v);
    if (val > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error(std::string("Integer overflow for key in config.json: ") + key);
    }
    return static_cast<uint32_t>(val);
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
        throw std::runtime_error(std::string("Non-finite float value for key in config.json: ") + key);
    }
    return val;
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

    // Gemma 3 multimodal checkpoints nest text parameters inside `text_config`.
    yyjson_val* tc = yyjson_obj_get(root, "text_config");
    yyjson_val* text_root = (tc && yyjson_is_obj(tc) && !yyjson_obj_get(root, "hidden_size"))
                                ? tc
                                : root;

    ModelConfig cfg;
    cfg.model_type = opt_str(text_root, "model_type");
    if (cfg.model_type.empty()) cfg.model_type = opt_str(root, "model_type", "llama");

    if (yyjson_val* archs = yyjson_obj_get(root, "architectures");
        archs && yyjson_is_arr(archs) && yyjson_arr_size(archs) > 0) {
        yyjson_val* first = yyjson_arr_get_first(archs);
        if (first && yyjson_is_str(first)) {
            cfg.architecture.assign(yyjson_get_str(first), yyjson_get_len(first));
        }
    }

    cfg.vocab_size = opt_u32(text_root, "vocab_size", opt_u32(root, "vocab_size", 0u));
    if (cfg.vocab_size == 0u) {
        // Gemma 3 text_config sometimes omits vocab_size (default 262208)
        if (cfg.model_type == "gemma3_text" || cfg.model_type == "gemma3") {
            cfg.vocab_size = 262208u;
        } else {
            cfg.vocab_size = req_u32(text_root, "vocab_size");
        }
    }
    cfg.hidden_size = req_u32(text_root, "hidden_size");
    cfg.intermediate_size = opt_u32(text_root, "intermediate_size", 0u);
    cfg.num_hidden_layers = req_u32(text_root, "num_hidden_layers");
    cfg.num_attention_heads = req_u32(text_root, "num_attention_heads");

    // MoE parameters (Qwen3-MoE / Mixtral)
    cfg.num_experts = opt_u32(text_root, "num_experts",
                              opt_u32(text_root, "num_local_experts", 0u));
    cfg.num_experts_per_tok = opt_u32(text_root, "num_experts_per_tok", 0u);
    cfg.moe_intermediate_size =
        opt_u32(text_root, "moe_intermediate_size", cfg.intermediate_size);
    if (cfg.intermediate_size == 0u && cfg.moe_intermediate_size > 0u) {
        cfg.intermediate_size = cfg.moe_intermediate_size;
    }
    cfg.norm_topk_prob = opt_bool(text_root, "norm_topk_prob", true);

    if (cfg.vocab_size == 0 || cfg.hidden_size == 0 || cfg.intermediate_size == 0 ||
        cfg.num_hidden_layers == 0 || cfg.num_attention_heads == 0) {
        throw std::runtime_error("Model dimensions in config.json must be > 0");
    }
    if (cfg.num_experts > 0u || cfg.num_experts_per_tok > 0u) {
        if (cfg.num_experts == 0u || cfg.num_experts_per_tok == 0u) {
            throw std::runtime_error("MoE config requires both num_experts and num_experts_per_tok > 0");
        }
        if (cfg.num_experts_per_tok > cfg.num_experts) {
            throw std::runtime_error("MoE num_experts_per_tok exceeds num_experts in config.json");
        }
        if (cfg.num_experts_per_tok > 16u) {
            throw std::runtime_error("MoE num_experts_per_tok > 16 is not supported by Metal router kernel");
        }
        if (cfg.moe_intermediate_size == 0u) {
            throw std::runtime_error("MoE config requires moe_intermediate_size > 0");
        }
    }
    cfg.num_key_value_heads = opt_u32(text_root, "num_key_value_heads", cfg.num_attention_heads);
    if (cfg.num_key_value_heads == 0 || (cfg.num_attention_heads % cfg.num_key_value_heads) != 0) {
        throw std::runtime_error("Invalid GQA head configuration in config.json");
    }
    const bool is_gemma_family = (cfg.model_type == "gemma" || cfg.model_type == "gemma2" ||
                                  cfg.model_type == "gemma3" || cfg.model_type == "gemma3_text");
    const bool is_gemma2 = (cfg.model_type == "gemma2");
    const bool is_gemma3 = (cfg.model_type == "gemma3" || cfg.model_type == "gemma3_text");

    const uint32_t default_head_dim =
        is_gemma_family ? 256u : (cfg.hidden_size / cfg.num_attention_heads);
    cfg.head_dim = opt_u32(text_root, "head_dim", default_head_dim);
    if (cfg.head_dim == 0 || (cfg.head_dim % 2u) != 0u) {
        throw std::runtime_error("Invalid head_dim in config.json");
    }
    cfg.max_position_embeddings = opt_u32(text_root, "max_position_embeddings", 4096);

    cfg.rms_norm_eps = opt_f32(text_root, "rms_norm_eps", 1e-6f);
    if (cfg.rms_norm_eps <= 0.0f) {
        throw std::runtime_error("rms_norm_eps must be > 0 in config.json");
    }
    cfg.rope_theta = opt_f32(text_root, "rope_theta", is_gemma3 ? 1000000.0f : 10000.0f);
    if (cfg.rope_theta <= 0.0f) {
        throw std::runtime_error("rope_theta must be > 0 in config.json");
    }
    cfg.rope_local_base_freq =
        opt_f32(text_root, "rope_local_base_freq", is_gemma3 ? 10000.0f : 0.0f);

    const float partial_rotary = opt_f32(text_root, "partial_rotary_factor", 1.0f);
    if (partial_rotary > 0.0f && partial_rotary < 1.0f) {
        uint32_t rdim = static_cast<uint32_t>(
            std::lround(static_cast<double>(cfg.head_dim) * static_cast<double>(partial_rotary)));
        rdim &= ~1u;
        cfg.rotary_dim = std::clamp(rdim, 2u, cfg.head_dim);
    }

    cfg.tie_word_embeddings = opt_bool(text_root, "tie_word_embeddings",
                                       opt_bool(root, "tie_word_embeddings", is_gemma_family));

    // Qwen2 uses QKV bias by default (O projection has no bias).
    bool default_attn_bias = (cfg.model_type == "qwen2");
    cfg.attention_bias = opt_bool(text_root, "attention_bias", default_attn_bias);
    cfg.qk_norm = (cfg.model_type == "qwen3" || cfg.model_type == "qwen3_moe" || is_gemma3);
    cfg.is_causal = opt_bool(text_root, "is_causal", opt_bool(root, "is_causal", true));

    // Gemma 2/3 & GeGLU architecture parameters
    const std::string hidden_act = opt_str(text_root, "hidden_activation",
                                           opt_str(text_root, "hidden_act"));
    cfg.use_gelu = is_gemma_family ||
                   (hidden_act == "gelu_pytorch_tanh" || hidden_act == "gelu" ||
                    hidden_act == "gelu_new" || hidden_act == "gelu_fast");
    cfg.rms_norm_add_unit = is_gemma_family;
    cfg.has_post_norm = (is_gemma2 || is_gemma3);
    cfg.embed_scale = is_gemma_family ? std::sqrt(static_cast<float>(cfg.hidden_size)) : 1.0f;
    cfg.query_pre_attn_scalar =
        opt_f32(text_root, "query_pre_attn_scalar", is_gemma3 ? 256.0f : 0.0f);
    cfg.attn_logit_softcapping = opt_f32(text_root, "attn_logit_softcapping", 0.0f);
    cfg.final_logit_softcapping = opt_f32(text_root, "final_logit_softcapping", 0.0f);

    // Per-layer sliding window attention schedule
    cfg.sliding_window = opt_u32(text_root, "sliding_window", 0u);
    cfg.layer_sliding_windows.assign(cfg.num_hidden_layers, 0u);
    if (cfg.sliding_window > 0u) {
        if (yyjson_val* lt = yyjson_obj_get(text_root, "layer_types");
            lt && yyjson_is_arr(lt) && yyjson_arr_size(lt) == cfg.num_hidden_layers) {
            size_t idx = 0, max = 0;
            yyjson_val* item = nullptr;
            yyjson_arr_foreach(lt, idx, max, item) {
                if (yyjson_is_str(item)) {
                    std::string_view sv(yyjson_get_str(item), yyjson_get_len(item));
                    if (sv == "sliding_attention") {
                        cfg.layer_sliding_windows[idx] = cfg.sliding_window;
                    }
                }
            }
        } else if (is_gemma3) {
            const uint32_t pat = opt_u32(text_root, "sliding_window_pattern", 6u);
            for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
                if (pat > 0u && ((l + 1u) % pat) != 0u) {
                    cfg.layer_sliding_windows[l] = cfg.sliding_window;
                }
            }
        } else if (is_gemma2) {
            // Gemma 2 alternates: even layers (0, 2, 4, ...) use sliding window, odd layers full.
            for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
                if ((l % 2u) == 0u) {
                    cfg.layer_sliding_windows[l] = cfg.sliding_window;
                }
            }
        } else {
            // Mistral / Phi-3 / Qwen2 SWA: apply sliding_window to every layer.
            const uint32_t max_window_layers =
                opt_u32(text_root, "max_window_layers", cfg.num_hidden_layers);
            const bool use_swa = opt_bool(text_root, "use_sliding_window", true);
            if (use_swa) {
                for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
                    if (l >= (cfg.num_hidden_layers - std::min(cfg.num_hidden_layers, max_window_layers))) {
                        cfg.layer_sliding_windows[l] = cfg.sliding_window;
                    }
                }
            }
        }
    }

    // Per-layer MoE schedule
    if (cfg.is_moe()) {
        const uint32_t sparse_step = std::max(1u, opt_u32(text_root, "decoder_sparse_step", 1u));
        std::set<uint32_t> dense_only;
        if (yyjson_val* mol = yyjson_obj_get(text_root, "mlp_only_layers");
            mol && yyjson_is_arr(mol)) {
            size_t idx = 0, max = 0;
            yyjson_val* item = nullptr;
            yyjson_arr_foreach(mol, idx, max, item) {
                if (yyjson_is_num(item)) {
                    dense_only.insert(static_cast<uint32_t>(yyjson_get_uint(item)));
                }
            }
        }
        cfg.layer_is_moe.resize(cfg.num_hidden_layers, false);
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            cfg.layer_is_moe[l] =
                (((l + 1u) % sparse_step) == 0u) && (dense_only.find(l) == dense_only.end());
        }
    }

    std::string dtype_str = opt_str(text_root, "torch_dtype");
    if (dtype_str.empty()) dtype_str = opt_str(root, "torch_dtype");
    if (dtype_str.empty()) dtype_str = opt_str(text_root, "dtype");
    if (dtype_str.empty()) dtype_str = opt_str(root, "dtype", "bfloat16");
    cfg.dtype = parse_torch_dtype(dtype_str);

    auto read_token_id = [&](const char* key, int32_t& dst) {
        yyjson_val* v = yyjson_obj_get(text_root, key);
        if (!v) v = yyjson_obj_get(root, key);
        if (v && yyjson_is_int(v)) {
            const int64_t val = yyjson_get_sint(v);
            if (val >= std::numeric_limits<int32_t>::min() &&
                val <= std::numeric_limits<int32_t>::max()) {
                dst = static_cast<int32_t>(val);
            }
        }
    };
    read_token_id("bos_token_id", cfg.bos_token_id);
    read_token_id("mask_token_id", cfg.mask_token_id);
    read_token_id("state_end_token_id", cfg.state_end_token_id);

    yyjson_val* eos = yyjson_obj_get(text_root, "eos_token_id");
    if (!eos) eos = yyjson_obj_get(root, "eos_token_id");
    if (eos) {
        if (yyjson_is_int(eos)) {
            const int64_t val = yyjson_get_sint(eos);
            if (val >= 0 && val <= std::numeric_limits<int32_t>::max()) {
                cfg.eos_token_ids.push_back(static_cast<int32_t>(val));
            }
        } else if (yyjson_is_arr(eos)) {
            size_t idx = 0, max = 0;
            yyjson_val* item = nullptr;
            yyjson_arr_foreach(eos, idx, max, item) {
                if (yyjson_is_int(item)) {
                    const int64_t val = yyjson_get_sint(item);
                    if (val >= 0 && val <= std::numeric_limits<int32_t>::max()) {
                        cfg.eos_token_ids.push_back(static_cast<int32_t>(val));
                    }
                }
            }
        }
    }

    yyjson_val* rs = yyjson_obj_get(text_root, "rope_scaling");
    if (!rs || !yyjson_is_obj(rs)) rs = yyjson_obj_get(text_root, "rope_parameters");
    if (!rs || !yyjson_is_obj(rs)) rs = yyjson_obj_get(root, "rope_scaling");
    if (!rs || !yyjson_is_obj(rs)) rs = yyjson_obj_get(root, "rope_parameters");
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
    ModelConfig cfg = load_from_file(model_dir / "config.json");

    // Merge optional generation_config.json (HF / MLX checkpoints frequently put
    // chat-turn stop tokens like <|im_end|> or <|eot_id|> only in generation_config.json).
    const auto gen_cfg_path = model_dir / "generation_config.json";
    if (std::filesystem::exists(gen_cfg_path)) {
        try {
            std::string raw = read_file_to_string(gen_cfg_path);
            yyjson_read_err err{};
            yyjson_doc* doc = yyjson_read_opts(raw.data(), raw.size(), 0, nullptr, &err);
            if (doc) {
                struct DocGuard {
                    yyjson_doc* d;
                    ~DocGuard() { yyjson_doc_free(d); }
                } guard{doc};
                yyjson_val* root = yyjson_doc_get_root(doc);
                if (root && yyjson_is_obj(root)) {
                    auto add_eos = [&](int32_t id) {
                        if (id >= 0 &&
                            std::find(cfg.eos_token_ids.begin(), cfg.eos_token_ids.end(), id) ==
                                cfg.eos_token_ids.end()) {
                            cfg.eos_token_ids.push_back(id);
                        }
                    };
                    if (yyjson_val* eos = yyjson_obj_get(root, "eos_token_id")) {
                        if (yyjson_is_num(eos)) {
                            add_eos(static_cast<int32_t>(yyjson_get_sint(eos)));
                        } else if (yyjson_is_arr(eos)) {
                            size_t idx = 0, max = 0;
                            yyjson_val* item = nullptr;
                            yyjson_arr_foreach(eos, idx, max, item) {
                                if (yyjson_is_num(item)) {
                                    add_eos(static_cast<int32_t>(yyjson_get_sint(item)));
                                }
                            }
                        }
                    }
                    if (cfg.bos_token_id < 0) {
                        if (yyjson_val* bos = yyjson_obj_get(root, "bos_token_id");
                            bos && yyjson_is_num(bos)) {
                            cfg.bos_token_id = static_cast<int32_t>(yyjson_get_sint(bos));
                        }
                    }
                }
            }
        } catch (...) {
            // Optional file: ignore unreadable generation_config.json
        }
    }

    return cfg;
}

} // namespace metal_lm
