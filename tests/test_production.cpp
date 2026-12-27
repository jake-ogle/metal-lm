#include "metal_lm/c_api.h"
#include "metal_lm/config.h"
#include "metal_lm/model.h"
#include "metal_lm/quantizer.h"
#include "metal_lm/safetensors.h"
#include "metal_lm/sampler.h"
#include "metal_lm/tensor.h"
#include "metal_lm/tokenizer.h"
#include "metal_lm/types.h"

#include "metal/metal_context.h"
#include "metal/shader_registry.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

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

struct KvAppendParams {
    uint32_t seq_len;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq_len;
    uint32_t pos_offset;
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

struct GemvParams {
    uint32_t N;
    uint32_t K;
    uint32_t has_bias;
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

inline float cpu_gelu_tanh(float x) {
    constexpr float kS = 0.7978845608028654f;
    return 0.5f * x * (1.0f + std::tanh(kS * (x + 0.044715f * x * x * x)));
}

void test_sampler_repeat_penalty_dedup() {
    // Token 0 has logit 2.0, token 1 has logit 1.5.
    // With repeat_penalty=1.2 applied ONCE, token 0 becomes 2.0/1.2 = 1.6667 > 1.5 (still wins).
    // With the old bug (applied 5 times for 5 duplicates), 2.0/(1.2^5) = 0.804 < 1.5 (wrongly loses).
    std::vector<float> logits = {2.0f, 1.5f, -1.0f, 0.0f};
    std::vector<uint32_t> recent = {0, 0, 0, 0, 0};

    metal_lm::SamplingParams p;
    p.temperature = 0.0f;
    p.repeat_penalty = 1.2f;
    p.repeat_last_n = 64;

    metal_lm::Sampler sampler(p);
    const uint32_t picked = sampler.sample(logits, recent);
    CHECK(picked == 0u);

    // With repeat_penalty=1.5 applied once, 2.0/1.5 = 1.333 < 1.5 -> token 1 wins.
    p.repeat_penalty = 1.5f;
    metal_lm::Sampler sampler2(p);
    CHECK(sampler2.sample(logits, recent) == 1u);

    std::printf("[PASS] test_sampler_repeat_penalty_dedup\n");
}

void test_sampler_min_p_and_nan_safety() {
    // Logits: tok 0 = 5.0 (dominant), tok 1 = 4.5 (strong), tok 2..7 = 0.0 (tail ~0.4% of max).
    // With min_p = 0.2, only tok 0 and tok 1 survive across all samples.
    std::vector<float> logits = {5.0f, 4.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    metal_lm::SamplingParams p;
    p.temperature = 1.0f;
    p.top_k = 0;
    p.top_p = 1.0f;
    p.min_p = 0.2f;
    p.seed = 12345;

    metal_lm::Sampler sampler(p);
    uint32_t count0 = 0, count1 = 0;
    for (int i = 0; i < 200; ++i) {
        uint32_t t = sampler.sample(logits);
        CHECK(t == 0u || t == 1u);
        if (t == 0u) ++count0;
        else ++count1;
    }
    CHECK(count0 > 0 && count1 > 0);

    // NaN / Inf safety
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    std::vector<float> bad_logits = {nan_v, inf_v, -inf_v, 3.25f, 1.0f};

    metal_lm::SamplingParams greedy;
    greedy.temperature = 0.0f;
    metal_lm::Sampler s_greedy(greedy);
    CHECK(s_greedy.sample(bad_logits) == 3u);

    metal_lm::SamplingParams stoch;
    stoch.temperature = 0.8f;
    stoch.top_p = 0.95f;
    stoch.min_p = 0.05f;
    metal_lm::Sampler s_stoch(stoch);
    const uint32_t t = s_stoch.sample(bad_logits);
    CHECK(t == 3u || t == 4u);

    std::printf("[PASS] test_sampler_min_p_and_nan_safety\n");
}

void test_generation_config_merge_and_validation() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "metal_lm_test_cfg_merge";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    {
        std::ofstream out(tmp / "config.json");
        out << R"({
            "model_type": "qwen3",
            "vocab_size": 1024,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "eos_token_id": 151643
        })";
    }
    {
        std::ofstream out(tmp / "generation_config.json");
        out << R"({
            "bos_token_id": 151643,
            "eos_token_id": [151645, 151643]
        })";
    }

    auto cfg = metal_lm::ModelConfig::load_from_dir(tmp);
    CHECK(cfg.model_type == "qwen3");
    CHECK(cfg.qk_norm == true);
    CHECK(cfg.bos_token_id == 151643);
    CHECK(cfg.eos_token_ids.size() == 2u);
    CHECK(cfg.eos_token_ids[0] == 151643);
    CHECK(cfg.eos_token_ids[1] == 151645);

    // Invalid zero-head config must throw cleanly instead of dividing by zero
    {
        std::ofstream out(tmp / "config.json");
        out << R"({
            "model_type": "llama",
            "vocab_size": 1024,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 2,
            "num_attention_heads": 0
        })";
    }
    bool threw = false;
    try {
        (void)metal_lm::ModelConfig::load_from_dir(tmp);
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);

    fs::remove_all(tmp);
    std::printf("[PASS] test_generation_config_merge_and_validation\n");
}

void test_safetensors_path_traversal_rejected(const metal_lm::metal::Device& dev) {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "metal_lm_test_st_traversal";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    {
        std::ofstream out(tmp / "model.safetensors.index.json");
        out << R"({"weight_map": {"w": "../escape.safetensors"}})";
    }

    bool threw = false;
    try {
        (void)metal_lm::SafetensorsModel::load_from_dir(dev, tmp);
    } catch (const std::exception& e) {
        threw = std::string(e.what()).find("Path traversal") != std::string::npos;
    }
    CHECK(threw);

    fs::remove_all(tmp);
    std::printf("[PASS] test_safetensors_path_traversal_rejected\n");
}

void test_head_rmsnorm_kernel(const metal_lm::metal::Device& dev,
                              metal_lm::metal::ShaderRegistry& shaders) {
    const uint32_t T = 3;
    const uint32_t H = 4;
    const float eps = 1e-6f;

    for (uint32_t D : {64u, 128u}) {
        const size_t n_elems = static_cast<size_t>(T) * H * D;
        std::vector<float> x_f32(n_elems);
        std::vector<float> w_f32(D);
        for (size_t i = 0; i < n_elems; ++i) {
            x_f32[i] = std::sin(static_cast<float>(i) * 0.13f) * 2.0f;
        }
        for (uint32_t d = 0; d < D; ++d) {
            w_f32[d] = 0.75f + 0.5f * std::cos(static_cast<float>(d) * 0.21f);
        }

        // Test both standard (offset=0) and Gemma (offset=1) across F16 & BF16
        for (float weight_off : {0.0f, 1.0f}) {
            std::vector<float> ref(n_elems);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < H; ++h) {
                    const size_t base = (static_cast<size_t>(t) * H + h) * D;
                    double sq = 0.0;
                    for (uint32_t d = 0; d < D; ++d) sq += double(x_f32[base + d]) * double(x_f32[base + d]);
                    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / D) + eps);
                    for (uint32_t d = 0; d < D; ++d) {
                        ref[base + d] = (x_f32[base + d] * inv_rms) * (w_f32[d] + weight_off);
                    }
                }
            }

            for (bool is_bf16 : {false, true}) {
                auto x_buf = dev.create_buffer(n_elems * sizeof(uint16_t), metal_lm::metal::StorageMode::Shared);
                auto w_buf = dev.create_buffer(D * sizeof(uint16_t), metal_lm::metal::StorageMode::Shared);
                auto* x_ptr = x_buf.data_as<uint16_t>();
                auto* w_ptr = w_buf.data_as<uint16_t>();
                for (size_t i = 0; i < n_elems; ++i) {
                    x_ptr[i] = is_bf16 ? metal_lm::fp32_to_bf16(x_f32[i]) : metal_lm::fp32_to_fp16(x_f32[i]);
                }
                for (uint32_t d = 0; d < D; ++d) {
                    w_ptr[d] = is_bf16 ? metal_lm::fp32_to_bf16(w_f32[d]) : metal_lm::fp32_to_fp16(w_f32[d]);
                }

                const auto& pso = shaders.get_pipeline(
                    "transformer.metal", is_bf16 ? "head_rmsnorm_bf16" : "head_rmsnorm_f16");
                auto cb = dev.create_command_buffer();
                {
                    auto enc = cb.begin_compute();
                    enc.set_pipeline(pso);
                    enc.set_buffer(0, x_buf);
                    enc.set_buffer(1, w_buf);
                    enc.set_value(2, HeadRmsNormParams{T, H, D, eps, weight_off});
                    enc.dispatch_threadgroups({H, T, 1}, {32, 1, 1});
                }
                cb.commit();
                cb.wait_until_completed();

                float max_err = 0.0f;
                for (size_t i = 0; i < n_elems; ++i) {
                    float got = is_bf16 ? metal_lm::bf16_to_fp32(x_ptr[i]) : metal_lm::fp16_to_fp32(x_ptr[i]);
                    max_err = std::max(max_err, std::abs(got - ref[i]));
                }
                const float tol = is_bf16 ? 0.05f : 0.008f;
                CHECK(max_err < tol);
            }
        }
    }

    std::printf("[PASS] test_head_rmsnorm_kernel (F16 & BF16, offset=0/1, head_dim=64 & 128)\n");
}

void test_geglu_and_softcap_kernels(const metal_lm::metal::Device& dev,
                                    metal_lm::metal::ShaderRegistry& shaders) {
    // 1. gate_up_geglu_gemv_bf16
    const uint32_t N = 67, K = 128;
    auto wg = dev.create_buffer(N * K * 2);
    auto wu = dev.create_buffer(N * K * 2);
    auto x = dev.create_buffer(K * 2);
    auto out = dev.create_buffer(N * 2);
    auto* wgp = wg.data_as<uint16_t>();
    auto* wup = wu.data_as<uint16_t>();
    auto* xp = x.data_as<uint16_t>();
    for (uint32_t i = 0; i < N * K; ++i) {
        wgp[i] = metal_lm::fp32_to_bf16(std::sin(float(i) * 0.07f) * 0.25f);
        wup[i] = metal_lm::fp32_to_bf16(std::cos(float(i) * 0.05f) * 0.25f);
    }
    for (uint32_t k = 0; k < K; ++k) xp[k] = metal_lm::fp32_to_bf16(std::sin(float(k) * 0.11f));

    auto cb = dev.create_command_buffer();
    {
        auto enc = cb.begin_compute();
        enc.set_pipeline(shaders.get_pipeline("transformer.metal", "gate_up_geglu_gemv_bf16"));
        enc.set_buffer(0, wg);
        enc.set_buffer(1, wu);
        enc.set_buffer(2, x);
        enc.set_buffer(3, out);
        enc.set_value(4, GemvParams{N, K, 0u});
        enc.dispatch_threadgroups({(N + 7u) / 8u, 1, 1}, {32, 4, 1});
    }
    cb.commit();
    cb.wait_until_completed();

    const auto* op = out.data_as<uint16_t>();
    float max_err = 0.0f;
    for (uint32_t r = 0; r < N; ++r) {
        float g = 0.0f, u = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            float xv = metal_lm::bf16_to_fp32(xp[k]);
            g += metal_lm::bf16_to_fp32(wgp[r * K + k]) * xv;
            u += metal_lm::bf16_to_fp32(wup[r * K + k]) * xv;
        }
        float ref = cpu_gelu_tanh(g) * u;
        max_err = std::max(max_err, std::abs(metal_lm::bf16_to_fp32(op[r]) - ref));
    }
    CHECK(max_err < 0.03f);

    // 2. softcap_f32
    const uint32_t V = 1024;
    const float cap = 30.0f;
    auto logits = dev.create_buffer(V * sizeof(float));
    auto* lp = logits.data_as<float>();
    std::vector<float> orig(V);
    for (uint32_t i = 0; i < V; ++i) {
        orig[i] = (float(i) - 512.0f) * 0.25f;
        lp[i] = orig[i];
    }
    auto cb2 = dev.create_command_buffer();
    {
        auto enc = cb2.begin_compute();
        enc.set_pipeline(shaders.get_pipeline("transformer.metal", "softcap_f32"));
        enc.set_buffer(0, logits);
        enc.set_value(1, SoftcapParams{V, cap});
        enc.dispatch_threads({V, 1, 1}, {256, 1, 1});
    }
    cb2.commit();
    cb2.wait_until_completed();

    for (uint32_t i = 0; i < V; ++i) {
        float ref = cap * std::tanh(orig[i] / cap);
        CHECK(std::abs(lp[i] - ref) < 1e-4f);
    }
    std::printf("[PASS] test_geglu_and_softcap_kernels (geglu max_err=%.5f)\n", max_err);
}

void test_partial_rope_kernel(const metal_lm::metal::Device& dev,
                              metal_lm::metal::ShaderRegistry& shaders) {
    // Phi-3 / GLM partial RoPE: head_dim=128, rotary_dim=64 (dims 64..127 must pass through untouched)
    const uint32_t T = 2, QH = 2, KVH = 1, D = 128, ROT_D = 64, MAX_S = 16, POS_OFF = 5;
    auto q = dev.create_buffer(T * QH * D * 2);
    auto k = dev.create_buffer(T * KVH * D * 2);
    auto v = dev.create_buffer(T * KVH * D * 2);
    auto kc = dev.create_buffer(KVH * MAX_S * D * 2);
    auto vc = dev.create_buffer(KVH * MAX_S * D * 2);
    auto inv_f = dev.create_buffer((ROT_D / 2u) * sizeof(float));

    std::vector<uint16_t> q0(T * QH * D), k0(T * KVH * D);
    auto* qp = q.data_as<uint16_t>();
    auto* kp = k.data_as<uint16_t>();
    auto* vp = v.data_as<uint16_t>();
    auto* fp = inv_f.data_as<float>();
    for (uint32_t i = 0; i < T * QH * D; ++i) qp[i] = q0[i] = metal_lm::fp32_to_bf16(std::sin(float(i) * 0.17f));
    for (uint32_t i = 0; i < T * KVH * D; ++i) {
        kp[i] = k0[i] = metal_lm::fp32_to_bf16(std::cos(float(i) * 0.13f));
        vp[i] = metal_lm::fp32_to_bf16(std::sin(float(i) * 0.19f));
    }
    for (uint32_t i = 0; i < ROT_D / 2u; ++i) {
        fp[i] = 1.0f / std::pow(10000.0f, (2.0f * float(i)) / float(ROT_D));
    }

    auto cb = dev.create_command_buffer();
    {
        auto enc = cb.begin_compute();
        enc.set_pipeline(shaders.get_pipeline("transformer.metal", "rope_kv_append_bf16"));
        enc.set_buffer(0, q);
        enc.set_buffer(1, k);
        enc.set_buffer(2, v);
        enc.set_buffer(3, kc);
        enc.set_buffer(4, vc);
        enc.set_buffer(5, inv_f);
        enc.set_value(6, RopeKvParams{T, QH, KVH, D, MAX_S, POS_OFF, 1.0f, 0.0f, 0u, ROT_D});
        enc.dispatch_threads({D / 2u, QH + KVH, T}, {32, 1, 1});
    }
    cb.commit();
    cb.wait_until_completed();

    const auto* kcp = kc.data_as<uint16_t>();
    const auto* vcp = vc.data_as<uint16_t>();
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t pos = POS_OFF + t;
        // Unrotated tail [64..127] must be bit-identical for both Q and K_cache
        for (uint32_t d = ROT_D; d < D; ++d) {
            CHECK(qp[(t * QH) * D + d] == q0[(t * QH) * D + d]);
            CHECK(kcp[pos * D + d] == k0[t * D + d]);
            CHECK(vcp[pos * D + d] == vp[t * D + d]);
        }
        // Rotated prefix [0..63] must match exact RoPE formula
        for (uint32_t i = 0; i < ROT_D / 2u; ++i) {
            const float ang = float(pos) * fp[i];
            const float c = std::cos(ang), s = std::sin(ang);
            const float x0 = metal_lm::bf16_to_fp32(k0[t * D + i]);
            const float x1 = metal_lm::bf16_to_fp32(k0[t * D + i + ROT_D / 2u]);
            CHECK(std::abs(metal_lm::bf16_to_fp32(kcp[pos * D + i]) - (x0 * c - x1 * s)) < 0.02f);
            CHECK(std::abs(metal_lm::bf16_to_fp32(kcp[pos * D + i + ROT_D / 2u]) - (x1 * c + x0 * s)) < 0.02f);
        }
    }
    std::printf("[PASS] test_partial_rope_kernel (D=%u, rotary_dim=%u)\n", D, ROT_D);
}

void test_swa_softcap_and_d256_attention(const metal_lm::metal::Device& dev,
                                         metal_lm::metal::ShaderRegistry& shaders) {
    // Gemma 2/3 geometry: head_dim=256, GQA 4:1, sliding_window=19, softcap=50.0
    const uint32_t QH = 8, KVH = 2, D = 256, WIN = 19, MAX_S = 200;
    const float scale = 1.0f / std::sqrt(float(D));
    const float softcap = 50.0f;

    // 1. Prefill T=17 at pos_offset=20 (attention_prefill_tiled_bf16 with D=256, SWA, softcap)
    {
        const uint32_t T = 17, POS_OFF = 20, TOTAL = POS_OFF + T;
        auto q = dev.create_buffer(T * QH * D * 2);
        auto k = dev.create_buffer(TOTAL * KVH * D * 2);
        auto v = dev.create_buffer(TOTAL * KVH * D * 2);
        auto kc = dev.create_buffer(KVH * MAX_S * D * 2);
        auto vc = dev.create_buffer(KVH * MAX_S * D * 2);
        auto out = dev.create_buffer(T * QH * D * 2);

        auto* qp = q.data_as<uint16_t>();
        auto* kp = k.data_as<uint16_t>();
        auto* vp = v.data_as<uint16_t>();
        for (uint32_t i = 0; i < T * QH * D; ++i) qp[i] = metal_lm::fp32_to_bf16(std::sin(float(i) * 0.03f) * 0.4f);
        for (uint32_t i = 0; i < TOTAL * KVH * D; ++i) {
            kp[i] = metal_lm::fp32_to_bf16(std::cos(float(i) * 0.05f) * 0.4f);
            vp[i] = metal_lm::fp32_to_bf16(std::sin(float(i) * 0.07f) * 0.4f);
        }

        auto cb = dev.create_command_buffer();
        {
            auto enc = cb.begin_compute();
            enc.set_pipeline(shaders.get_pipeline("transformer.metal", "kv_append_bf16"));
            enc.set_buffer(0, k);
            enc.set_buffer(1, v);
            enc.set_buffer(2, kc);
            enc.set_buffer(3, vc);
            enc.set_value(4, KvAppendParams{TOTAL, KVH, D, MAX_S, 0u});
            enc.dispatch_threads({D, KVH, TOTAL}, {64, 1, 1});

            enc.set_pipeline(shaders.get_pipeline("transformer.metal", "attention_prefill_tiled_bf16"));
            enc.set_buffer(0, q);
            enc.set_buffer(1, kc);
            enc.set_buffer(2, vc);
            enc.set_buffer(3, out);
            enc.set_value(4, AttentionParams{T, QH, KVH, D, MAX_S, POS_OFF, scale, 1u, WIN, softcap});
            enc.dispatch_threadgroups({QH, (T + 7u) / 8u, 1}, {32, 8, 1});
        }
        cb.commit();
        cb.wait_until_completed();

        const auto* op = out.data_as<uint16_t>();
        float max_err = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t kv_end = POS_OFF + t + 1u;
            const uint32_t kv_start = (kv_end > WIN) ? (kv_end - WIN) : 0u;
            for (uint32_t qh = 0; qh < QH; ++qh) {
                const uint32_t kvh = qh / (QH / KVH);
                std::vector<float> scores(kv_end - kv_start);
                float max_s = -1e30f;
                for (uint32_t s = kv_start; s < kv_end; ++s) {
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < D; ++d) {
                        dot += metal_lm::bf16_to_fp32(qp[(t * QH + qh) * D + d]) *
                               metal_lm::bf16_to_fp32(kp[(s * KVH + kvh) * D + d]);
                    }
                    float sc = softcap * std::tanh((dot * scale) / softcap);
                    scores[s - kv_start] = sc;
                    max_s = std::max(max_s, sc);
                }
                float sum = 0.0f;
                for (float& sc : scores) { sc = std::exp(sc - max_s); sum += sc; }
                for (uint32_t d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (uint32_t s = kv_start; s < kv_end; ++s) {
                        acc += (scores[s - kv_start] / sum) * metal_lm::bf16_to_fp32(vp[(s * KVH + kvh) * D + d]);
                    }
                    max_err = std::max(max_err, std::abs(metal_lm::bf16_to_fp32(op[(t * QH + qh) * D + d]) - acc));
                }
            }
        }
        CHECK(max_err < 0.02f);
    }

    // 2. Decode split-K with D=256, kv_len=160, window_size=95, softcap=50.0
    {
        const uint32_t KV_LEN = 160, DWIN = 95, SPLITS = 4;
        auto q = dev.create_buffer(QH * D * 2);
        auto k = dev.create_buffer(KV_LEN * KVH * D * 2);
        auto v = dev.create_buffer(KV_LEN * KVH * D * 2);
        auto kc = dev.create_buffer(KVH * MAX_S * D * 2);
        auto vc = dev.create_buffer(KVH * MAX_S * D * 2);
        auto po = dev.create_buffer(QH * SPLITS * D * sizeof(float));
        auto pm = dev.create_buffer(QH * SPLITS * sizeof(float));
        auto pl = dev.create_buffer(QH * SPLITS * sizeof(float));
        auto out = dev.create_buffer(QH * D * 2);

        auto* qp = q.data_as<uint16_t>();
        auto* kp = k.data_as<uint16_t>();
        auto* vp = v.data_as<uint16_t>();
        for (uint32_t i = 0; i < QH * D; ++i) qp[i] = metal_lm::fp32_to_bf16(std::sin(float(i) * 0.04f) * 0.4f);
        for (uint32_t i = 0; i < KV_LEN * KVH * D; ++i) {
            kp[i] = metal_lm::fp32_to_bf16(std::cos(float(i) * 0.06f) * 0.4f);
            vp[i] = metal_lm::fp32_to_bf16(std::sin(float(i) * 0.08f) * 0.4f);
        }

        const AttentionSplitParams sp{QH, KVH, D, MAX_S, KV_LEN, SPLITS, scale, DWIN, softcap};
        auto cb = dev.create_command_buffer();
        {
            auto enc = cb.begin_compute();
            enc.set_pipeline(shaders.get_pipeline("transformer.metal", "kv_append_bf16"));
            enc.set_buffer(0, k);
            enc.set_buffer(1, v);
            enc.set_buffer(2, kc);
            enc.set_buffer(3, vc);
            enc.set_value(4, KvAppendParams{KV_LEN, KVH, D, MAX_S, 0u});
            enc.dispatch_threads({D, KVH, KV_LEN}, {64, 1, 1});

            enc.set_pipeline(shaders.get_pipeline("transformer.metal", "attention_decode_gqa_split_bf16"));
            enc.set_buffer(0, q);
            enc.set_buffer(1, kc);
            enc.set_buffer(2, vc);
            enc.set_buffer(3, po);
            enc.set_buffer(4, pm);
            enc.set_buffer(5, pl);
            enc.set_value(6, sp);
            enc.dispatch_threadgroups({KVH, SPLITS, 1}, {32, 4, 1});

            enc.set_pipeline(shaders.get_pipeline("transformer.metal", "attention_decode_gqa_reduce_bf16"));
            enc.set_buffer(0, po);
            enc.set_buffer(1, pm);
            enc.set_buffer(2, pl);
            enc.set_buffer(3, out);
            enc.set_value(4, sp);
            enc.dispatch_threadgroups({QH, 1, 1}, {32, 1, 1});
        }
        cb.commit();
        cb.wait_until_completed();

        const auto* op = out.data_as<uint16_t>();
        const uint32_t s_start = KV_LEN - DWIN;
        float max_err = 0.0f;
        for (uint32_t qh = 0; qh < QH; ++qh) {
            const uint32_t kvh = qh / (QH / KVH);
            std::vector<float> scores(DWIN);
            float max_s = -1e30f;
            for (uint32_t s = s_start; s < KV_LEN; ++s) {
                float dot = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    dot += metal_lm::bf16_to_fp32(qp[qh * D + d]) *
                           metal_lm::bf16_to_fp32(kp[(s * KVH + kvh) * D + d]);
                }
                float sc = softcap * std::tanh((dot * scale) / softcap);
                scores[s - s_start] = sc;
                max_s = std::max(max_s, sc);
            }
            float sum = 0.0f;
            for (float& sc : scores) { sc = std::exp(sc - max_s); sum += sc; }
            for (uint32_t d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (uint32_t s = s_start; s < KV_LEN; ++s) {
                    acc += (scores[s - s_start] / sum) * metal_lm::bf16_to_fp32(vp[(s * KVH + kvh) * D + d]);
                }
                max_err = std::max(max_err, std::abs(metal_lm::bf16_to_fp32(op[qh * D + d]) - acc));
            }
        }
        CHECK(max_err < 0.02f);
    }

    std::printf("[PASS] test_swa_softcap_and_d256_attention (D=256, SWA, softcap=50.0)\n");
}

void test_moe_dense_and_quantized_kernels(const metal_lm::metal::Device& dev,
                                          metal_lm::metal::ShaderRegistry& shaders) {
    // Full MoE pipeline parity: router_topk + stacked gate/up/swiglu + stacked down + weighted reduce
    const uint32_t T = 3, E = 8, K_TOP = 2, H = 64, MI = 64;
    auto router_logits = dev.create_buffer(T * E * 2);
    auto expert_ids = dev.create_buffer(T * K_TOP * sizeof(uint32_t));
    auto expert_weights = dev.create_buffer(T * K_TOP * sizeof(float));
    auto x = dev.create_buffer(T * H * 2);
    auto wg = dev.create_buffer(E * MI * H * 2);
    auto wu = dev.create_buffer(E * MI * H * 2);
    auto wd = dev.create_buffer(E * H * MI * 2);
    auto moe_act = dev.create_buffer(T * K_TOP * MI * 2);
    auto moe_out = dev.create_buffer(T * K_TOP * H * 2);
    auto out = dev.create_buffer(T * H * 2);

    auto* rlp = router_logits.data_as<uint16_t>();
    auto* xp = x.data_as<uint16_t>();
    auto* wgp = wg.data_as<uint16_t>();
    auto* wup = wu.data_as<uint16_t>();
    auto* wdp = wd.data_as<uint16_t>();
    for (uint32_t i = 0; i < T * E; ++i) rlp[i] = metal_lm::fp32_to_bf16(std::sin(float(i) * 1.13f) * 2.0f);
    for (uint32_t i = 0; i < T * H; ++i) xp[i] = metal_lm::fp32_to_bf16(std::cos(float(i) * 0.21f) * 0.5f);
    for (uint32_t i = 0; i < E * MI * H; ++i) {
        wgp[i] = metal_lm::fp32_to_bf16(std::sin(float(i) * 0.07f) * 0.2f);
        wup[i] = metal_lm::fp32_to_bf16(std::cos(float(i) * 0.09f) * 0.2f);
        wdp[i] = metal_lm::fp32_to_bf16(std::sin(float(i) * 0.11f) * 0.2f);
    }

    auto cb = dev.create_command_buffer();
    {
        auto enc = cb.begin_compute();
        enc.set_pipeline(shaders.get_pipeline("transformer.metal", "moe_router_topk_bf16"));
        enc.set_buffer(0, router_logits);
        enc.set_buffer(1, expert_ids);
        enc.set_buffer(2, expert_weights);
        enc.set_value(3, MoeRouterParams{T, E, K_TOP, 1u});
        enc.dispatch_threadgroups({T, 1, 1}, {32, 1, 1});

        enc.set_pipeline(shaders.get_pipeline("transformer.metal", "moe_gate_up_act_gemv_bf16"));
        enc.set_buffer(0, wg);
        enc.set_buffer(1, wu);
        enc.set_buffer(2, x);
        enc.set_buffer(3, expert_ids);
        enc.set_buffer(4, moe_act);
        enc.set_value(5, MoeGemvParams{MI, H, K_TOP, 0u});
        enc.dispatch_threadgroups({(MI + 7u) / 8u, K_TOP, T}, {32, 4, 1});

        enc.set_pipeline(shaders.get_pipeline("transformer.metal", "moe_down_gemv_bf16"));
        enc.set_buffer(0, wd);
        enc.set_buffer(1, moe_act);
        enc.set_buffer(2, expert_ids);
        enc.set_buffer(3, moe_out);
        enc.set_value(4, MoeGemvParams{H, MI, K_TOP, 0u});
        enc.dispatch_threadgroups({(H + 15u) / 16u, K_TOP, T}, {32, 4, 1});

        enc.set_pipeline(shaders.get_pipeline("transformer.metal", "moe_weighted_reduce_bf16"));
        enc.set_buffer(0, moe_out);
        enc.set_buffer(1, expert_weights);
        enc.set_buffer(2, out);
        enc.set_value(3, MoeReduceParams{T, H, K_TOP});
        enc.dispatch_threads({H, T, 1}, {64, 1, 1});
    }
    cb.commit();
    cb.wait_until_completed();

    // CPU reference check
    const auto* ids_got = expert_ids.data_as<uint32_t>();
    const auto* w_got = expert_weights.data_as<float>();
    const auto* out_got = out.data_as<uint16_t>();
    float max_err = 0.0f;

    for (uint32_t t = 0; t < T; ++t) {
        std::vector<std::pair<float, uint32_t>> sc(E);
        float max_r = -1e30f;
        for (uint32_t e = 0; e < E; ++e) {
            float v = metal_lm::bf16_to_fp32(rlp[t * E + e]);
            sc[e] = {v, e};
            max_r = std::max(max_r, v);
        }
        float sm_sum = 0.0f;
        for (auto& p : sc) sm_sum += std::exp(p.first - max_r);
        std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });

        float w_sum = 0.0f;
        std::vector<float> rw(K_TOP);
        for (uint32_t k = 0; k < K_TOP; ++k) {
            CHECK(ids_got[t * K_TOP + k] == sc[k].second);
            rw[k] = std::exp(sc[k].first - max_r) / sm_sum;
            w_sum += rw[k];
        }
        for (uint32_t k = 0; k < K_TOP; ++k) {
            rw[k] /= w_sum;
            CHECK(std::abs(w_got[t * K_TOP + k] - rw[k]) < 1e-4f);
        }

        std::vector<float> ref_h(H, 0.0f);
        for (uint32_t k = 0; k < K_TOP; ++k) {
            const uint32_t e = sc[k].second;
            std::vector<float> act(MI);
            for (uint32_t m = 0; m < MI; ++m) {
                float g = 0.0f, u = 0.0f;
                for (uint32_t j = 0; j < H; ++j) {
                    float xv = metal_lm::bf16_to_fp32(xp[t * H + j]);
                    g += metal_lm::bf16_to_fp32(wgp[(e * MI + m) * H + j]) * xv;
                    u += metal_lm::bf16_to_fp32(wup[(e * MI + m) * H + j]) * xv;
                }
                act[m] = (g / (1.0f + std::exp(-g))) * u;
            }
            for (uint32_t h = 0; h < H; ++h) {
                float d_acc = 0.0f;
                for (uint32_t m = 0; m < MI; ++m) {
                    d_acc += metal_lm::bf16_to_fp32(wdp[(e * H + h) * MI + m]) * act[m];
                }
                ref_h[h] += rw[k] * d_acc;
            }
        }
        for (uint32_t h = 0; h < H; ++h) {
            max_err = std::max(max_err, std::abs(metal_lm::bf16_to_fp32(out_got[t * H + h]) - ref_h[h]));
        }
    }
    CHECK(max_err < 0.02f);

    // Also verify Q4 quantized MoE kernels compile and run accurately against exact dequant!
    const uint32_t GS = 32u, PACK_H = H / 8u, GRP_H = H / GS;
    auto qg_w = dev.create_buffer(E * MI * PACK_H * sizeof(uint32_t));
    auto qg_s = dev.create_buffer(E * MI * GRP_H * 2);
    auto qg_b = dev.create_buffer(E * MI * GRP_H * 2);
    auto qu_w = dev.create_buffer(E * MI * PACK_H * sizeof(uint32_t));
    auto qu_s = dev.create_buffer(E * MI * GRP_H * 2);
    auto qu_b = dev.create_buffer(E * MI * GRP_H * 2);
    auto qd_w = dev.create_buffer(E * H * (MI / 8u) * sizeof(uint32_t));
    auto qd_s = dev.create_buffer(E * H * (MI / GS) * 2);
    auto qd_b = dev.create_buffer(E * H * (MI / GS) * 2);
    // Constant packed value q=2, scale=0.1, bias=-0.1 -> dequantized w = +0.1 everywhere
    std::fill_n(qg_w.data_as<uint32_t>(), E * MI * PACK_H, 0x22222222u);
    std::fill_n(qu_w.data_as<uint32_t>(), E * MI * PACK_H, 0x22222222u);
    std::fill_n(qd_w.data_as<uint32_t>(), E * H * (MI / 8u), 0x22222222u);
    const uint16_t s16 = metal_lm::fp32_to_bf16(0.1f);
    const uint16_t b16 = metal_lm::fp32_to_bf16(-0.1f);
    std::fill_n(qg_s.data_as<uint16_t>(), E * MI * GRP_H, s16);
    std::fill_n(qg_b.data_as<uint16_t>(), E * MI * GRP_H, b16);
    std::fill_n(qu_s.data_as<uint16_t>(), E * MI * GRP_H, s16);
    std::fill_n(qu_b.data_as<uint16_t>(), E * MI * GRP_H, b16);
    std::fill_n(qd_s.data_as<uint16_t>(), E * H * (MI / GS), s16);
    std::fill_n(qd_b.data_as<uint16_t>(), E * H * (MI / GS), b16);

    auto cbq = dev.create_command_buffer();
    {
        auto enc = cbq.begin_compute();
        enc.set_pipeline(shaders.get_pipeline("quant.metal", "qmoe_gate_up_act_gemv_q4_bf16"));
        enc.set_buffer(0, qg_w); enc.set_buffer(1, qg_s); enc.set_buffer(2, qg_b);
        enc.set_buffer(3, qu_w); enc.set_buffer(4, qu_s); enc.set_buffer(5, qu_b);
        enc.set_buffer(6, x);
        enc.set_buffer(7, expert_ids);
        enc.set_buffer(8, moe_act);
        enc.set_value(9, QuantMoeGemvParams{MI, H, GS, K_TOP, 0u});
        enc.dispatch_threadgroups({(MI + 7u) / 8u, K_TOP, T}, {32, 4, 1});

        enc.set_pipeline(shaders.get_pipeline("quant.metal", "qmoe_down_gemv_q4_bf16"));
        enc.set_buffer(0, qd_w); enc.set_buffer(1, qd_s); enc.set_buffer(2, qd_b);
        enc.set_buffer(3, moe_act);
        enc.set_buffer(4, expert_ids);
        enc.set_buffer(5, moe_out);
        enc.set_value(6, QuantMoeGemvParams{H, MI, GS, K_TOP, 0u});
        enc.dispatch_threadgroups({(H + 15u) / 16u, K_TOP, T}, {32, 4, 1});
    }
    cbq.commit();
    cbq.wait_until_completed();

    const float w_deq = 2.0f * metal_lm::bf16_to_fp32(s16) + metal_lm::bf16_to_fp32(b16);
    float sx0 = 0.0f;
    for (uint32_t j = 0; j < H; ++j) sx0 += metal_lm::bf16_to_fp32(xp[j]);
    const float g_val = w_deq * sx0;
    const float act_val = (g_val / (1.0f + std::exp(-g_val))) * g_val;
    const float expected_down = MI * w_deq * act_val;
    const float got_down = metal_lm::bf16_to_fp32(moe_out.data_as<uint16_t>()[0]);
    CHECK(std::abs(got_down - expected_down) < 0.05f);

    std::printf("[PASS] test_moe_dense_and_quantized_kernels (dense max_err=%.5f, q4_down=%.4f vs %.4f)\n",
                max_err, got_down, expected_down);
}

void test_extended_model_configs() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "metal_lm_test_ext_cfgs";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    // 1. Gemma 3 nested text_config + SWA pattern + dual RoPE + 4-norm + GeGLU
    {
        std::ofstream out(tmp / "config.json");
        out << R"({
            "model_type": "gemma3",
            "architectures": ["Gemma3ForConditionalGeneration"],
            "text_config": {
                "model_type": "gemma3_text",
                "hidden_size": 2560,
                "intermediate_size": 10240,
                "num_hidden_layers": 6,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "sliding_window": 1024,
                "sliding_window_pattern": 6,
                "query_pre_attn_scalar": 256
            }
        })";
    }
    auto g3 = metal_lm::ModelConfig::load_from_dir(tmp);
    CHECK(g3.model_type == "gemma3_text");
    CHECK(g3.use_gelu && g3.rms_norm_add_unit && g3.has_post_norm && g3.qk_norm);
    CHECK(std::abs(g3.embed_scale - std::sqrt(2560.0f)) < 1e-3f);
    CHECK(g3.rope_local_base_freq == 10000.0f);
    CHECK(g3.layer_window(0) == 1024u);
    CHECK(g3.layer_window(4) == 1024u);
    CHECK(g3.layer_window(5) == 0u);  // every 6th layer is global full attention

    // 2. Qwen3-MoE config
    {
        std::ofstream out(tmp / "config.json");
        out << R"({
            "model_type": "qwen3_moe",
            "vocab_size": 151936,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "moe_intermediate_size": 768,
            "num_hidden_layers": 4,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "mlp_only_layers": [0]
        })";
    }
    auto qm = metal_lm::ModelConfig::load_from_dir(tmp);
    CHECK(qm.is_moe() && qm.qk_norm);
    CHECK(!qm.is_moe_layer(0));
    CHECK(qm.is_moe_layer(1) && qm.is_moe_layer(3));
    CHECK(qm.num_experts == 128u && qm.num_experts_per_tok == 8u && qm.moe_intermediate_size == 768u);

    // 3. Phi-3 partial RoPE config
    {
        std::ofstream out(tmp / "config.json");
        out << R"({
            "model_type": "phi3",
            "vocab_size": 32064,
            "hidden_size": 3072,
            "intermediate_size": 8192,
            "num_hidden_layers": 2,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "partial_rotary_factor": 0.5,
            "sliding_window": 2048
        })";
    }
    auto phi = metal_lm::ModelConfig::load_from_dir(tmp);
    CHECK(phi.head_dim == 96u);
    CHECK(phi.effective_rotary_dim() == 48u);
    CHECK(phi.layer_window(0) == 2048u);

    fs::remove_all(tmp);
    std::printf("[PASS] test_extended_model_configs (Gemma3, Qwen3-MoE, Phi3)\n");
}

void test_byte_fallback_tokenizer() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "metal_lm_test_sp_tok";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    // Build a minimal SentencePiece-style ByteFallback tokenizer.json (like Gemma 3).
    {
        std::ofstream out(tmp / "tokenizer.json");
        out << R"({
            "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"},
            "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
            "decoder": {"type": "Sequence", "decoders": [
                {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"}
            ]},
            "added_tokens": [
                {"id": 0, "content": "<pad>", "special": true},
                {"id": 1, "content": "<eos>", "special": true},
                {"id": 2, "content": "<bos>", "special": true},
                {"id": 3, "content": "<unk>", "special": true},
                {"id": 4, "content": "\u2581\u2581\u2581\u2581", "special": false},
                {"id": 5, "content": "<start_of_turn>", "special": true},
                {"id": 6, "content": "<end_of_turn>", "special": true},
                {"id": 7, "content": "\n", "special": false}
            ],
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "fuse_unk": true,
                "byte_fallback": true,
                "vocab": {
                    "<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3,
                    "\u2581\u2581\u2581\u2581": 4, "<start_of_turn>": 5, "<end_of_turn>": 6, "\n": 7,
                    "\u2581": 8, "\u2581\u2581": 9, "\u2581\u2581\u2581": 10,
                    "a": 11, "b": 12, "ab": 13, "\u2581a": 14, "\u2581ab": 15,
                    "c": 16, "d": 17, "e": 18, "f": 19,
                    "<0x0D>": 20, "<0xF0>": 21, "<0x9F>": 22, "<0x9A>": 23, "<0x80>": 24,
                    "<0x90>": 25
                },
                "merges": [
                    ["\u2581\u2581\u2581", "\u2581"],
                    ["\u2581\u2581", "\u2581\u2581"],
                    ["\u2581\u2581", "\u2581"],
                    ["\u2581", "\u2581"],
                    ["\u2581", "a"],
                    ["\u2581a", "b"],
                    ["a", "b"]
                ]
            }
        })";
    }

    auto tok = metal_lm::Tokenizer::load_from_dir(tmp);
    CHECK(tok.token_to_id("<bos>") == 2);
    CHECK(tok.is_special_token(2));
    CHECK(!tok.is_special_token(4));

    // Exact merges + special tokens + non-special added whitespace (▁▁▁▁ -> 4 spaces)
    {
        auto ids = tok.encode("<bos><start_of_turn>    ab\r\ncdef<end_of_turn>", /*parse_special=*/true);
        // Expected: <bos>(2), <start_of_turn>(5), ▁▁▁▁(4), ab(13), <0x0D>(20), \n(7), c(16), d(17), e(18), f(19), <end_of_turn>(6)
        const std::vector<uint32_t> expected = {2, 5, 4, 13, 20, 7, 16, 17, 18, 19, 6};
        CHECK(ids == expected);
        CHECK(tok.decode(ids, /*skip_special_tokens=*/false) == "<bos><start_of_turn>    ab\r\ncdef<end_of_turn>");
        CHECK(tok.decode(ids, /*skip_special_tokens=*/true) == "    ab\r\ncdef");
    }

    // Multi-byte UTF-8 via <0xXX> byte fallback + StreamDecoder buffering
    {
        const std::string rocket = "🚀";  // F0 9F 9A 80
        auto ids = tok.encode(rocket, /*parse_special=*/true);
        const std::vector<uint32_t> expected = {21, 22, 23, 24};
        CHECK(ids == expected);
        metal_lm::Tokenizer::StreamDecoder sd(tok, /*skip_special=*/false);
        std::string streamed;
        for (size_t i = 0; i < ids.size(); ++i) {
            std::string piece = sd.push(ids[i]);
            if (i < 3) CHECK(piece.empty());  // must buffer incomplete UTF-8
            streamed += piece;
        }
        streamed += sd.flush();
        CHECK(streamed == rocket);
    }

    // Large chunk (>64 symbols) exercises O(N log N) heap BPE path
    {
        std::string long_text;
        for (int i = 0; i < 40; ++i) long_text += " ab";
        auto ids = tok.encode(long_text, /*parse_special=*/true);
        CHECK(ids.size() == 40u);
        for (uint32_t id : ids) CHECK(id == 15u);  // "▁ab"
        CHECK(tok.decode(ids, /*skip_special_tokens=*/true) == long_text);
    }

    fs::remove_all(tmp);
    std::printf("[PASS] test_byte_fallback_tokenizer\n");
}

void test_c_api_device_info() {
    MetalLMDeviceInfo dev_info{};
    CHECK(metal_lm_get_device_info(&dev_info) == 0);
    CHECK(std::strlen(dev_info.device_name) > 0);
    CHECK(dev_info.recommended_max_working_set_bytes > 0);
    CHECK(dev_info.page_size > 0);
    CHECK(dev_info.has_unified_memory == 1u);
    std::printf("[PASS] test_c_api_device_info (%s, working_set=%.1f GB)\n",
                dev_info.device_name,
                static_cast<double>(dev_info.recommended_max_working_set_bytes) / (1024.0 * 1024.0 * 1024.0));
}

void test_tensor_numel_overflow_and_negative() {
    metal_lm::TensorView tv;
    tv.shape = {4, -2};
    CHECK(tv.numel() == 0u);

    tv.shape = {static_cast<int64_t>(std::numeric_limits<int64_t>::max()), 4};
    CHECK(tv.numel() == 0u);

    tv.shape = {3, 5, 7};
    CHECK(tv.numel() == 105u);
    std::printf("[PASS] test_tensor_numel_overflow_and_negative\n");
}

void test_sampler_invalid_params_safety() {
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    std::vector<float> logits = {2.0f, 1.5f, 0.5f, -1.0f};
    std::vector<uint32_t> recent = {0, 1};

    // repeat_penalty == 0 or negative or NaN must be ignored (no div-by-zero -> +inf!)
    for (float bad_rp : {0.0f, -1.5f, nan_v, inf_v}) {
        metal_lm::SamplingParams p;
        p.temperature = 0.0f;
        p.repeat_penalty = bad_rp;
        metal_lm::Sampler s(p);
        CHECK(s.sample(logits, recent) == 0u);
    }

    // NaN/Inf temperature falls back cleanly to greedy argmax
    for (float bad_t : {nan_v, inf_v, -0.5f}) {
        metal_lm::SamplingParams p;
        p.temperature = bad_t;
        p.top_p = nan_v;
        p.min_p = nan_v;
        metal_lm::Sampler s(p);
        CHECK(s.sample(logits, recent) == 0u);
    }

    std::printf("[PASS] test_sampler_invalid_params_safety\n");
}

void test_model_config_hardening() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "metal_lm_test_cfg_harden";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    auto expect_throw = [&](const char* json) {
        {
            std::ofstream out(tmp / "config.json");
            out << json;
        }
        bool threw = false;
        try {
            (void)metal_lm::ModelConfig::load_from_dir(tmp);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    };

    // Negative integer field
    expect_throw(R"({"vocab_size": -10, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1, "num_attention_heads": 2})");
    // Float for integer field
    expect_throw(R"({"vocab_size": 100.5, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1, "num_attention_heads": 2})");
    // uint32 overflow
    expect_throw(R"({"vocab_size": 9999999999, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1, "num_attention_heads": 2})");
    // Zero rms_norm_eps / rope_theta
    expect_throw(R"({"vocab_size": 100, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1, "num_attention_heads": 2, "rms_norm_eps": 0.0})");
    expect_throw(R"({"vocab_size": 100, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1, "num_attention_heads": 2, "rope_theta": -10000.0})");
    // MoE top_k > 16 (would overflow Metal picked[16] stack array)
    expect_throw(R"({"model_type": "qwen3_moe", "vocab_size": 100, "hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2, "num_experts": 32, "num_experts_per_tok": 20})");
    // MoE top_k > num_experts
    expect_throw(R"({"model_type": "qwen3_moe", "vocab_size": 100, "hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2, "num_experts": 4, "num_experts_per_tok": 8})");

    fs::remove_all(tmp);
    std::printf("[PASS] test_model_config_hardening\n");
}

void test_tokenizer_hardening() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "metal_lm_test_tok_harden";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    // 1. Corrupt huge token ID must throw instead of OOM-resizing id_to_token_
    {
        std::ofstream out(tmp / "tokenizer.json");
        out << R"({
            "model": {
                "type": "BPE",
                "byte_fallback": true,
                "vocab": {"a": 0, "boom": 99999999}
            }
        })";
    }
    bool threw = false;
    try {
        (void)metal_lm::Tokenizer::load_from_dir(tmp);
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);

    // 2. Empty added_tokens content must be skipped (no infinite loop in encode)
    {
        std::ofstream out(tmp / "tokenizer.json");
        out << R"({
            "added_tokens": [{"id": 1, "content": "", "special": true}],
            "model": {
                "type": "BPE",
                "byte_fallback": true,
                "vocab": {"a": 0, "<unk>": 2},
                "unk_token": "<unk>"
            }
        })";
    }
    auto tok = metal_lm::Tokenizer::load_from_dir(tmp);
    auto ids = tok.encode("aaa", true);
    CHECK(ids.size() == 3u);

    fs::remove_all(tmp);
    std::printf("[PASS] test_tokenizer_hardening\n");
}

void test_quantizer_hardening_and_config_cleanup() {
    namespace fs = std::filesystem;
    const fs::path in_dir = fs::temp_directory_path() / "metal_lm_test_q_harden_in";
    const fs::path out_dir = fs::temp_directory_path() / "metal_lm_test_q_harden_out";
    fs::remove_all(in_dir);
    fs::remove_all(out_dir);
    fs::create_directories(in_dir);

    // 1. Header length overflow (UINT64_MAX - 2) must throw cleanly without crash
    {
        std::ofstream out(in_dir / "config.json");
        out << R"({"model_type": "llama", "vocab_size": 32, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2})";
    }
    {
        std::ofstream out(in_dir / "model.safetensors", std::ios::binary);
        uint64_t bad_len = std::numeric_limits<uint64_t>::max() - 2u;
        out.write(reinterpret_cast<const char*>(&bad_len), sizeof(bad_len));
        const char pad[16] = {};
        out.write(pad, sizeof(pad));
    }
    bool threw = false;
    try {
        (void)metal_lm::quantize_model(in_dir, out_dir, 4, 32, true);
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);

    // 2. Valid tiny safetensors with NaN weight + stale quantization_config must succeed
    //    and remove quantization_config from output config.json
    {
        std::ofstream out(in_dir / "config.json");
        out << R"({"model_type": "llama", "vocab_size": 4, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2, "quantization_config": {"quant_method": "stale", "bits": 8}})";
    }
    {
        const uint32_t N = 4, K = 32;
        std::vector<uint16_t> w(N * K, metal_lm::fp32_to_bf16(0.25f));
        w[0] = 0x7FC0u; // BF16 quiet NaN
        w[1] = 0x7F80u; // BF16 +Inf
        const size_t data_bytes = w.size() * sizeof(uint16_t);
        std::string hdr = "{\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[4,32],\"data_offsets\":[0," +
                          std::to_string(data_bytes) + "]}}";
        while ((8u + hdr.size()) % 16u != 0u) hdr.push_back(' ');
        uint64_t hlen = hdr.size();
        std::ofstream out(in_dir / "model.safetensors", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
        out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        out.write(reinterpret_cast<const char*>(w.data()), static_cast<std::streamsize>(data_bytes));
    }
    auto res = metal_lm::quantize_model(in_dir, out_dir, 4, 32, true);
    CHECK(res.num_tensors_quantized == 1u);
    {
        std::ifstream in(out_dir / "config.json");
        std::string cfg_txt((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        CHECK(cfg_txt.find("quantization_config") == std::string::npos);
        CHECK(cfg_txt.find("\"quantization\"") != std::string::npos);
    }

    fs::remove_all(in_dir);
    fs::remove_all(out_dir);
    std::printf("[PASS] test_quantizer_hardening_and_config_cleanup\n");
}

void test_c_api_validation_cpu() {
    CHECK(metal_lm_engine_load(nullptr) == nullptr);
    CHECK(std::strlen(metal_lm_last_error()) > 0);
    CHECK(metal_lm_engine_load("") == nullptr);
    CHECK(metal_lm_get_device_info(nullptr) == -1);
    CHECK(metal_lm_session_create(nullptr, 128) == nullptr);
    CHECK(metal_lm_session_generate_ex(nullptr, "hi", nullptr, nullptr, nullptr, nullptr, nullptr) == -1);
    CHECK(metal_lm_quantize_model("", "/tmp/x", 4, 64, 1, nullptr) == -1);
    std::printf("[PASS] test_c_api_validation_cpu\n");
}

void test_safetensors_overflow_and_symlink_escape(const metal_lm::metal::Device& dev) {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "metal_lm_test_st_harden";
    const fs::path outside = fs::temp_directory_path() / "metal_lm_test_st_outside.safetensors";
    fs::remove_all(tmp);
    fs::remove(outside);
    fs::create_directories(tmp);

    // 1. Header length overflow (UINT64_MAX - 2)
    {
        std::ofstream out(tmp / "model.safetensors", std::ios::binary);
        uint64_t bad_len = std::numeric_limits<uint64_t>::max() - 2u;
        out.write(reinterpret_cast<const char*>(&bad_len), sizeof(bad_len));
        const char pad[16] = {};
        out.write(pad, sizeof(pad));
    }
    bool threw = false;
    try {
        (void)metal_lm::SafetensorsModel::load_single_file(dev, tmp / "model.safetensors");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);

    // 2. Symlink escaping model_dir in index.json must be rejected
    fs::remove(tmp / "model.safetensors");
    {
        std::ofstream out(outside, std::ios::binary);
        const char pad[16] = {};
        out.write(pad, sizeof(pad));
    }
    fs::create_symlink(outside, tmp / "link.safetensors");
    {
        std::ofstream out(tmp / "model.safetensors.index.json");
        out << R"({"weight_map": {"w": "link.safetensors"}})";
    }
    threw = false;
    try {
        (void)metal_lm::SafetensorsModel::load_from_dir(dev, tmp);
    } catch (const std::exception& e) {
        threw = std::string(e.what()).find("escapes model_dir") != std::string::npos;
    }
    CHECK(threw);

    fs::remove_all(tmp);
    fs::remove(outside);
    std::printf("[PASS] test_safetensors_overflow_and_symlink_escape\n");
}

void test_kv_cache_overflow_rejected(const metal_lm::metal::Device& dev) {
    metal_lm::ModelConfig cfg;
    cfg.num_hidden_layers = 4;
    cfg.num_key_value_heads = 8;
    cfg.head_dim = 128;
    cfg.dtype = metal_lm::DType::BF16;

    bool threw = false;
    try {
        metal_lm::KVCache kv(dev, cfg, std::numeric_limits<uint32_t>::max());
        (void)kv;
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
    std::printf("[PASS] test_kv_cache_overflow_rejected\n");
}

} // namespace

int main() {
    try {
        test_sampler_repeat_penalty_dedup();
        test_sampler_min_p_and_nan_safety();
        test_sampler_invalid_params_safety();
        test_tensor_numel_overflow_and_negative();
        test_generation_config_merge_and_validation();
        test_model_config_hardening();
        test_extended_model_configs();
        test_byte_fallback_tokenizer();
        test_tokenizer_hardening();
        test_quantizer_hardening_and_config_cleanup();
        test_c_api_validation_cpu();

        auto dev = metal_lm::metal::Device::create_default();
        metal_lm::metal::ShaderRegistry shaders(*dev);
        test_safetensors_path_traversal_rejected(*dev);
        test_safetensors_overflow_and_symlink_escape(*dev);
        test_kv_cache_overflow_rejected(*dev);
        test_head_rmsnorm_kernel(*dev, shaders);
        test_geglu_and_softcap_kernels(*dev, shaders);
        test_partial_rope_kernel(*dev, shaders);
        test_swa_softcap_and_d256_attention(*dev, shaders);
        test_moe_dense_and_quantized_kernels(*dev, shaders);
        test_c_api_device_info();

        std::printf("All production C++ unit tests passed!\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "TEST EXCEPTION: " << e.what() << "\n";
        return 1;
    }
}
