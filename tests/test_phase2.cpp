#include "metal/metal_context.h"
#include "metal/shader_registry.h"
#include "metal_lm/model.h"
#include "metal_lm/sampler.h"
#include "metal_lm/tokenizer.h"
#include "metal_lm/types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct RmsNormParams { uint32_t rows; uint32_t hidden_size; float eps; float weight_offset; };
struct RopeParams { uint32_t seq_len; uint32_t num_heads; uint32_t head_dim; uint32_t pos_offset; };
struct RopeKvParams { uint32_t seq_len; uint32_t num_q_heads; uint32_t num_kv_heads; uint32_t head_dim; uint32_t max_seq_len; uint32_t pos_offset; float rope_mscale; float attn_scale_beta; uint32_t orig_max_pos; uint32_t rotary_dim; };
struct KvAppendParams { uint32_t seq_len; uint32_t num_kv_heads; uint32_t head_dim; uint32_t max_seq_len; uint32_t pos_offset; };
struct AttentionParams { uint32_t seq_len; uint32_t num_q_heads; uint32_t num_kv_heads; uint32_t head_dim; uint32_t max_seq_len; uint32_t pos_offset; float scale; uint32_t is_causal; uint32_t window_size; float softcap; };
struct AttentionSplitParams { uint32_t num_q_heads; uint32_t num_kv_heads; uint32_t head_dim; uint32_t max_seq_len; uint32_t kv_len; uint32_t num_splits; float scale; uint32_t window_size; float softcap; };
struct GemmParams { uint32_t M; uint32_t N; uint32_t K; uint32_t has_bias; };

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

void test_rmsnorm(metal_lm::metal::Device& dev, metal_lm::metal::ShaderRegistry& shaders) {
    const uint32_t R = 5, H = 896;
    const float eps = 1e-6f;
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    auto x = dev.create_buffer(R * H * 2);
    auto w = dev.create_buffer(H * 2);
    auto out = dev.create_buffer(R * H * 2);

    auto* xp = x.data_as<uint16_t>();
    auto* wp = w.data_as<uint16_t>();
    for (uint32_t i = 0; i < R * H; ++i) xp[i] = metal_lm::fp32_to_bf16(dist(rng));
    for (uint32_t i = 0; i < H; ++i) wp[i] = metal_lm::fp32_to_bf16(0.5f + 0.5f * dist(rng));

    const auto& pso = shaders.get_pipeline("transformer.metal", "rmsnorm_bf16");
    auto cb = dev.create_command_buffer();
    {
        auto enc = cb.begin_compute();
        enc.set_pipeline(pso);
        enc.set_buffer(0, x);
        enc.set_buffer(1, w);
        enc.set_buffer(2, out);
        enc.set_value(3, RmsNormParams{R, H, eps, 0.0f});
        enc.dispatch_threadgroups({R, 1, 1}, {256, 1, 1});
    }
    cb.commit();
    cb.wait_until_completed();

    const auto* op = out.data_as<uint16_t>();
    float max_err = 0.0f;
    for (uint32_t r = 0; r < R; ++r) {
        float sum_sq = 0.0f;
        for (uint32_t i = 0; i < H; ++i) {
            float v = metal_lm::bf16_to_fp32(xp[r * H + i]);
            sum_sq += v * v;
        }
        float inv_rms = 1.0f / std::sqrt(sum_sq / float(H) + eps);
        for (uint32_t i = 0; i < H; ++i) {
            float norm_v = metal_lm::bf16_to_fp32(
                metal_lm::fp32_to_bf16(metal_lm::bf16_to_fp32(xp[r * H + i]) * inv_rms));
            float ref = metal_lm::bf16_to_fp32(
                metal_lm::fp32_to_bf16(norm_v * metal_lm::bf16_to_fp32(wp[i])));
            float got = metal_lm::bf16_to_fp32(op[r * H + i]);
            max_err = std::max(max_err, std::fabs(got - ref));
        }
    }
    CHECK(max_err <= 2e-2f);
    std::printf("[PASS] test_rmsnorm (bf16, max_err=%.6f)\n", max_err);
}

void test_gemm_with_bias(metal_lm::metal::Device& dev, metal_lm::metal::ShaderRegistry& shaders) {
    const uint32_t M = 37, N = 131, K = 89;
    std::mt19937 rng(2);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    auto X = dev.create_buffer(M * K * 2);
    auto W = dev.create_buffer(N * K * 2);
    auto B = dev.create_buffer(N * 2);
    auto Y = dev.create_buffer(M * N * 2);

    auto* xp = X.data_as<uint16_t>();
    auto* wp = W.data_as<uint16_t>();
    auto* bp = B.data_as<uint16_t>();
    for (uint32_t i = 0; i < M * K; ++i) xp[i] = metal_lm::fp32_to_bf16(dist(rng));
    for (uint32_t i = 0; i < N * K; ++i) wp[i] = metal_lm::fp32_to_bf16(dist(rng));
    for (uint32_t i = 0; i < N; ++i) bp[i] = metal_lm::fp32_to_bf16(dist(rng));

    const auto& pso = shaders.get_pipeline("transformer.metal", "linear_gemm_bf16");
    auto cb = dev.create_command_buffer();
    {
        auto enc = cb.begin_compute();
        enc.set_pipeline(pso);
        enc.set_buffer(0, X);
        enc.set_buffer(1, W);
        enc.set_buffer(2, B);
        enc.set_buffer(3, Y);
        enc.set_value(4, GemmParams{M, N, K, 1u});
        enc.dispatch_threadgroups({(N + 31) / 32, (M + 31) / 32, 1}, {32, 4, 1});
    }
    cb.commit();
    cb.wait_until_completed();

    const auto* yp = Y.data_as<uint16_t>();
    float max_err = 0.0f;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            float acc = metal_lm::bf16_to_fp32(bp[n]);
            for (uint32_t k = 0; k < K; ++k) {
                acc += metal_lm::bf16_to_fp32(xp[m * K + k]) * metal_lm::bf16_to_fp32(wp[n * K + k]);
            }
            float ref = metal_lm::bf16_to_fp32(metal_lm::fp32_to_bf16(acc));
            float got = metal_lm::bf16_to_fp32(yp[m * N + n]);
            max_err = std::max(max_err, std::fabs(got - ref));
        }
    }
    CHECK(max_err <= 2e-2f);
    std::printf("[PASS] test_gemm_with_bias (bf16 %ux%ux%u, max_err=%.6f)\n", M, N, K, max_err);
}

void test_gqa_causal_attention(metal_lm::metal::Device& dev, metal_lm::metal::ShaderRegistry& shaders) {
    const uint32_t T = 7, QH = 14, KVH = 2, D = 64, MAX_S = 16;
    const float scale = 1.0f / std::sqrt(float(D));
    std::mt19937 rng(3);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    auto q = dev.create_buffer(T * QH * D * 2);
    auto k = dev.create_buffer(T * KVH * D * 2);
    auto v = dev.create_buffer(T * KVH * D * 2);
    auto kc = dev.create_buffer(KVH * MAX_S * D * 2);
    auto vc = dev.create_buffer(KVH * MAX_S * D * 2);
    auto out = dev.create_buffer(T * QH * D * 2);

    auto* qp = q.data_as<uint16_t>();
    auto* kp = k.data_as<uint16_t>();
    auto* vp = v.data_as<uint16_t>();
    for (uint32_t i = 0; i < T * QH * D; ++i) qp[i] = metal_lm::fp32_to_bf16(dist(rng));
    for (uint32_t i = 0; i < T * KVH * D; ++i) {
        kp[i] = metal_lm::fp32_to_bf16(dist(rng));
        vp[i] = metal_lm::fp32_to_bf16(dist(rng));
    }

    auto cb = dev.create_command_buffer();
    {
        auto enc = cb.begin_compute();
        enc.set_pipeline(shaders.get_pipeline("transformer.metal", "kv_append_bf16"));
        enc.set_buffer(0, k);
        enc.set_buffer(1, v);
        enc.set_buffer(2, kc);
        enc.set_buffer(3, vc);
        enc.set_value(4, KvAppendParams{T, KVH, D, MAX_S, 0u});
        enc.dispatch_threads({D, KVH, T}, {64, 1, 1});

        enc.memory_barrier_buffers();
        enc.set_pipeline(shaders.get_pipeline("transformer.metal", "attention_bf16"));
        enc.set_buffer(0, q);
        enc.set_buffer(1, kc);
        enc.set_buffer(2, vc);
        enc.set_buffer(3, out);
        enc.set_value(4, AttentionParams{T, QH, KVH, D, MAX_S, 0u, scale, 1u, 0u, 0.0f});
        enc.dispatch_threadgroups({QH, T, 1}, {32, 4, 1});
    }
    cb.commit();
    cb.wait_until_completed();

    const auto* op = out.data_as<uint16_t>();
    const uint32_t gqa = QH / KVH;
    float max_err = 0.0f;

    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t qh = 0; qh < QH; ++qh) {
            const uint32_t kvh = qh / gqa;
            std::vector<float> scores(t + 1);
            float max_s = -1e30f;
            for (uint32_t s = 0; s <= t; ++s) {
                float dot = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    dot += metal_lm::bf16_to_fp32(qp[(t * QH + qh) * D + d]) *
                           metal_lm::bf16_to_fp32(kp[(s * KVH + kvh) * D + d]);
                }
                scores[s] = dot * scale;
                max_s = std::max(max_s, scores[s]);
            }
            float sum = 0.0f;
            for (float& sc : scores) { sc = std::exp(sc - max_s); sum += sc; }
            for (uint32_t d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (uint32_t s = 0; s <= t; ++s) {
                    acc += (scores[s] / sum) * metal_lm::bf16_to_fp32(vp[(s * KVH + kvh) * D + d]);
                }
                float got = metal_lm::bf16_to_fp32(op[(t * QH + qh) * D + d]);
                max_err = std::max(max_err, std::fabs(got - acc));
            }
        }
    }
    CHECK(max_err <= 1e-2f);
    std::printf("[PASS] test_gqa_causal_attention (bf16, T=%u QH=%u KVH=%u D=%u, max_err=%.6f)\n",
                T, QH, KVH, D, max_err);
}

void test_gqa_bidirectional_attention(metal_lm::metal::Device& dev,
                                      metal_lm::metal::ShaderRegistry& shaders) {
    // Ministral3 / Nemotron-3.5-Decision geometry: head_dim=128, GQA 4:1, is_causal=0
    const uint32_t T = 9, QH = 8, KVH = 2, D = 128, MAX_S = 16;
    const float scale = 1.0f / std::sqrt(float(D));
    std::mt19937 rng(31);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    auto q = dev.create_buffer(T * QH * D * 2);
    auto k = dev.create_buffer(T * KVH * D * 2);
    auto v = dev.create_buffer(T * KVH * D * 2);
    auto kc = dev.create_buffer(KVH * MAX_S * D * 2);
    auto vc = dev.create_buffer(KVH * MAX_S * D * 2);
    auto out = dev.create_buffer(T * QH * D * 2);

    auto* qp = q.data_as<uint16_t>();
    auto* kp = k.data_as<uint16_t>();
    auto* vp = v.data_as<uint16_t>();
    for (uint32_t i = 0; i < T * QH * D; ++i) qp[i] = metal_lm::fp32_to_bf16(dist(rng));
    for (uint32_t i = 0; i < T * KVH * D; ++i) {
        kp[i] = metal_lm::fp32_to_bf16(dist(rng));
        vp[i] = metal_lm::fp32_to_bf16(dist(rng));
    }

    auto cb = dev.create_command_buffer();
    {
        auto enc = cb.begin_compute();
        enc.set_pipeline(shaders.get_pipeline("transformer.metal", "kv_append_bf16"));
        enc.set_buffer(0, k);
        enc.set_buffer(1, v);
        enc.set_buffer(2, kc);
        enc.set_buffer(3, vc);
        enc.set_value(4, KvAppendParams{T, KVH, D, MAX_S, 0u});
        enc.dispatch_threads({D, KVH, T}, {64, 1, 1});

        enc.set_pipeline(shaders.get_pipeline("transformer.metal", "attention_bf16"));
        enc.set_buffer(0, q);
        enc.set_buffer(1, kc);
        enc.set_buffer(2, vc);
        enc.set_buffer(3, out);
        enc.set_value(4, AttentionParams{T, QH, KVH, D, MAX_S, 0u, scale, /*is_causal=*/0u, 0u, 0.0f});
        enc.dispatch_threadgroups({QH, T, 1}, {32, 4, 1});
    }
    cb.commit();
    cb.wait_until_completed();

    const auto* op = out.data_as<uint16_t>();
    const uint32_t gqa = QH / KVH;
    float max_err = 0.0f;

    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t qh = 0; qh < QH; ++qh) {
            const uint32_t kvh = qh / gqa;
            std::vector<float> scores(T);
            float max_s = -1e30f;
            for (uint32_t s = 0; s < T; ++s) {
                float dot = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    dot += metal_lm::bf16_to_fp32(qp[(t * QH + qh) * D + d]) *
                           metal_lm::bf16_to_fp32(kp[(s * KVH + kvh) * D + d]);
                }
                scores[s] = dot * scale;
                max_s = std::max(max_s, scores[s]);
            }
            float sum = 0.0f;
            for (float& sc : scores) { sc = std::exp(sc - max_s); sum += sc; }
            for (uint32_t d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (uint32_t s = 0; s < T; ++s) {
                    acc += (scores[s] / sum) * metal_lm::bf16_to_fp32(vp[(s * KVH + kvh) * D + d]);
                }
                float got = metal_lm::bf16_to_fp32(op[(t * QH + qh) * D + d]);
                max_err = std::max(max_err, std::fabs(got - acc));
            }
        }
    }
    CHECK(max_err <= 1e-2f);
    std::printf("[PASS] test_gqa_bidirectional_attention (bf16, T=%u QH=%u KVH=%u D=%u, max_err=%.6f)\n",
                T, QH, KVH, D, max_err);
}

void test_rope_llama4_scaling(metal_lm::metal::Device& dev,
                              metal_lm::metal::ShaderRegistry& shaders) {
    // Verify rope_kv_append with Llama-4 query attention scaling at pos >= orig_max_pos
    const uint32_t T = 3, QH = 2, KVH = 1, D = 128, HALF_D = 64, MAX_S = 20010, POS_OFF = 16383;
    const float beta = 0.1f;
    const uint32_t orig_max = 16384u;
    const float mscale = 1.05f;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    auto q = dev.create_buffer(T * QH * D * 2);
    auto k = dev.create_buffer(T * KVH * D * 2);
    auto v = dev.create_buffer(T * KVH * D * 2);
    auto kc = dev.create_buffer(KVH * MAX_S * D * 2);
    auto vc = dev.create_buffer(KVH * MAX_S * D * 2);
    auto inv_f = dev.create_buffer(HALF_D * sizeof(float));

    std::vector<uint16_t> q_orig(T * QH * D);
    auto* qp = q.data_as<uint16_t>();
    auto* kp = k.data_as<uint16_t>();
    auto* vp = v.data_as<uint16_t>();
    auto* fp = inv_f.data_as<float>();
    for (uint32_t i = 0; i < T * QH * D; ++i) {
        q_orig[i] = metal_lm::fp32_to_bf16(dist(rng));
        qp[i] = q_orig[i];
    }
    for (uint32_t i = 0; i < T * KVH * D; ++i) {
        kp[i] = metal_lm::fp32_to_bf16(dist(rng));
        vp[i] = metal_lm::fp32_to_bf16(dist(rng));
    }
    for (uint32_t i = 0; i < HALF_D; ++i) {
        fp[i] = 1.0f / std::pow(5000000.0f, (2.0f * float(i)) / float(D));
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
        enc.set_value(6, RopeKvParams{T, QH, KVH, D, MAX_S, POS_OFF, mscale, beta, orig_max, D});
        enc.dispatch_threads({HALF_D, QH + KVH, T}, {32, 1, 1});
    }
    cb.commit();
    cb.wait_until_completed();

    float max_q_err = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t pos = POS_OFF + t;
        const float q_scale = 1.0f + beta * std::log(1.0f + std::floor(float(pos) / float(orig_max)));
        for (uint32_t h = 0; h < QH; ++h) {
            for (uint32_t i = 0; i < HALF_D; ++i) {
                const float angle = float(pos) * fp[i];
                const float c = std::cos(angle) * mscale;
                const float s = std::sin(angle) * mscale;
                const size_t base = (t * QH + h) * D;
                const float x0 = metal_lm::bf16_to_fp32(q_orig[base + i]);
                const float x1 = metal_lm::bf16_to_fp32(q_orig[base + i + HALF_D]);
                const float ref0 = (x0 * c - x1 * s) * q_scale;
                const float ref1 = (x1 * c + x0 * s) * q_scale;
                max_q_err = std::max(max_q_err, std::fabs(metal_lm::bf16_to_fp32(qp[base + i]) - ref0));
                max_q_err = std::max(max_q_err, std::fabs(metal_lm::bf16_to_fp32(qp[base + i + HALF_D]) - ref1));
            }
        }
    }
    CHECK(max_q_err <= 2e-2f);
    std::printf("[PASS] test_rope_llama4_scaling (bf16, pos=%u..%u, max_q_err=%.6f)\n",
                POS_OFF, POS_OFF + T - 1, max_q_err);
}

void test_gqa_decode_split_k(metal_lm::metal::Device& dev,
                             metal_lm::metal::ShaderRegistry& shaders) {
    // Qwen2.5-3B geometry (8:1 GQA, D=128) with odd kv_len=523 across 8 splits
    const uint32_t QH = 16, KVH = 2, D = 128, KV_LEN = 523, MAX_S = 600, SPLITS = 8;
    const float scale = 1.0f / std::sqrt(float(D));
    std::mt19937 rng(77);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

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
    for (uint32_t i = 0; i < QH * D; ++i) qp[i] = metal_lm::fp32_to_bf16(dist(rng));
    for (uint32_t i = 0; i < KV_LEN * KVH * D; ++i) {
        kp[i] = metal_lm::fp32_to_bf16(dist(rng));
        vp[i] = metal_lm::fp32_to_bf16(dist(rng));
    }

    const AttentionSplitParams sp{QH, KVH, D, MAX_S, KV_LEN, SPLITS, scale, 0u, 0.0f};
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
        enc.dispatch_threadgroups({KVH, SPLITS, 1}, {32, 8, 1});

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
    const uint32_t gqa = QH / KVH;
    float max_err = 0.0f;
    for (uint32_t qh = 0; qh < QH; ++qh) {
        const uint32_t kvh = qh / gqa;
        std::vector<float> scores(KV_LEN);
        float max_s = -1e30f;
        for (uint32_t s = 0; s < KV_LEN; ++s) {
            float dot = 0.0f;
            for (uint32_t d = 0; d < D; ++d) {
                dot += metal_lm::bf16_to_fp32(qp[qh * D + d]) *
                       metal_lm::bf16_to_fp32(kp[(s * KVH + kvh) * D + d]);
            }
            scores[s] = dot * scale;
            max_s = std::max(max_s, scores[s]);
        }
        float sum = 0.0f;
        for (float& sc : scores) { sc = std::exp(sc - max_s); sum += sc; }
        for (uint32_t d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (uint32_t s = 0; s < KV_LEN; ++s) {
                acc += (scores[s] / sum) * metal_lm::bf16_to_fp32(vp[(s * KVH + kvh) * D + d]);
            }
            max_err = std::max(max_err, std::fabs(metal_lm::bf16_to_fp32(op[qh * D + d]) - acc));
        }
    }
    CHECK(max_err <= 1e-2f);
    std::printf("[PASS] test_gqa_decode_split_k (bf16, QH=%u KVH=%u D=%u kv=%u splits=%u, max_err=%.6f)\n",
                QH, KVH, D, KV_LEN, SPLITS, max_err);
}

void test_prefill_tiled_attention(metal_lm::metal::Device& dev,
                                  metal_lm::metal::ShaderRegistry& shaders) {
    // Non-multiple T=29, pos_offset=17, D=128, tested in both causal & bidirectional modes
    const uint32_t T = 29, POS_OFF = 17, TOTAL = POS_OFF + T, QH = 16, KVH = 2, D = 128, MAX_S = 64;
    const float scale = 1.0f / std::sqrt(float(D));
    std::mt19937 rng(88);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    auto q = dev.create_buffer(T * QH * D * 2);
    auto k = dev.create_buffer(TOTAL * KVH * D * 2);
    auto v = dev.create_buffer(TOTAL * KVH * D * 2);
    auto kc = dev.create_buffer(KVH * MAX_S * D * 2);
    auto vc = dev.create_buffer(KVH * MAX_S * D * 2);
    auto out = dev.create_buffer(T * QH * D * 2);

    auto* qp = q.data_as<uint16_t>();
    auto* kp = k.data_as<uint16_t>();
    auto* vp = v.data_as<uint16_t>();
    for (uint32_t i = 0; i < T * QH * D; ++i) qp[i] = metal_lm::fp32_to_bf16(dist(rng));
    for (uint32_t i = 0; i < TOTAL * KVH * D; ++i) {
        kp[i] = metal_lm::fp32_to_bf16(dist(rng));
        vp[i] = metal_lm::fp32_to_bf16(dist(rng));
    }

    for (uint32_t is_causal : {1u, 0u}) {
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
            enc.set_value(4, AttentionParams{T, QH, KVH, D, MAX_S, POS_OFF, scale, is_causal, 0u, 0.0f});
            enc.dispatch_threadgroups({QH, (T + 7u) / 8u, 1}, {32, 8, 1});
        }
        cb.commit();
        cb.wait_until_completed();

        const auto* op = out.data_as<uint16_t>();
        const uint32_t gqa = QH / KVH;
        float max_err = 0.0f;
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t kv_lim = is_causal ? (POS_OFF + t + 1u) : TOTAL;
            for (uint32_t qh = 0; qh < QH; ++qh) {
                const uint32_t kvh = qh / gqa;
                std::vector<float> scores(kv_lim);
                float max_s = -1e30f;
                for (uint32_t s = 0; s < kv_lim; ++s) {
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < D; ++d) {
                        dot += metal_lm::bf16_to_fp32(qp[(t * QH + qh) * D + d]) *
                               metal_lm::bf16_to_fp32(kp[(s * KVH + kvh) * D + d]);
                    }
                    scores[s] = dot * scale;
                    max_s = std::max(max_s, scores[s]);
                }
                float sum = 0.0f;
                for (float& sc : scores) { sc = std::exp(sc - max_s); sum += sc; }
                for (uint32_t d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (uint32_t s = 0; s < kv_lim; ++s) {
                        acc += (scores[s] / sum) * metal_lm::bf16_to_fp32(vp[(s * KVH + kvh) * D + d]);
                    }
                    max_err = std::max(max_err, std::fabs(metal_lm::bf16_to_fp32(op[(t * QH + qh) * D + d]) - acc));
                }
            }
        }
        CHECK(max_err <= 1e-2f);
        std::printf("[PASS] test_prefill_tiled_attention (bf16, is_causal=%u, T=%u off=%u D=%u, max_err=%.6f)\n",
                    is_causal, T, POS_OFF, D, max_err);
    }
}

// Parity CLI mode invoked by scripts/verify_phase2.py:
//   metal_lm_phase2_tests --parity <model_dir> <num_gen> <logits_bin_path> <prompt>
int run_parity_cli(const std::string& model_dir,
                   uint32_t num_gen,
                   const std::string& logits_path,
                   const std::string& prompt) {
    auto dev = metal_lm::metal::Device::create_default();
    metal_lm::metal::ShaderRegistry shaders(*dev);
    auto tok = metal_lm::Tokenizer::load_from_dir(model_dir);
    auto model = metal_lm::TransformerModel::load(*dev, shaders, model_dir);
    auto kv = model->create_kv_cache(1024);

    auto prompt_ids = tok.encode(prompt, /*parse_special=*/true);
    model->forward(prompt_ids, kv);

    // Dump first-token FP32 logits to binary file
    auto logits = model->logits();
    {
        std::ofstream out(logits_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(logits.data()),
                  static_cast<std::streamsize>(logits.size() * sizeof(float)));
    }

    metal_lm::Sampler sampler;  // default greedy
    std::vector<uint32_t> generated;
    generated.reserve(num_gen);
    uint32_t next = sampler.sample(logits);
    for (uint32_t i = 0; i < num_gen; ++i) {
        generated.push_back(next);
        if (i + 1 < num_gen) {
            model->forward_token(next, kv);
            next = sampler.sample(model->logits());
        }
    }

    // Print prompt_ids on line 1, generated_ids on line 2
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        if (i) std::putchar(' ');
        std::printf("%u", prompt_ids[i]);
    }
    std::putchar('\n');
    for (size_t i = 0; i < generated.size(); ++i) {
        if (i) std::putchar(' ');
        std::printf("%u", generated[i]);
    }
    std::putchar('\n');
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 6 && std::string_view(argv[1]) == "--parity") {
            return run_parity_cli(argv[2],
                                  static_cast<uint32_t>(std::stoul(argv[3])),
                                  argv[4],
                                  argv[5]);
        }

        auto dev = metal_lm::metal::Device::create_default();
        metal_lm::metal::ShaderRegistry shaders(*dev);

        test_rmsnorm(*dev, shaders);
        test_gemm_with_bias(*dev, shaders);
        test_gqa_causal_attention(*dev, shaders);
        test_gqa_bidirectional_attention(*dev, shaders);
        test_rope_llama4_scaling(*dev, shaders);
        test_gqa_decode_split_k(*dev, shaders);
        test_prefill_tiled_attention(*dev, shaders);

        // Verify prefill-vs-sequential-decode equivalence on real Qwen2.5-0.5B!
        const std::string model_dir = "models/Qwen2.5-0.5B-Instruct";
        if (std::filesystem::exists(model_dir + "/config.json")) {
            auto tok = metal_lm::Tokenizer::load_from_dir(model_dir);
            auto model = metal_lm::TransformerModel::load(*dev, shaders, model_dir);
            auto ids = tok.encode("The capital of France is", /*parse_special=*/true);

            auto kv_prefill = model->create_kv_cache(128);
            model->forward(ids, kv_prefill);
            std::vector<float> logits_prefill(model->logits().begin(), model->logits().end());

            auto kv_seq = model->create_kv_cache(128);
            for (uint32_t id : ids) model->forward_token(id, kv_seq);
            std::vector<float> logits_seq(model->logits().begin(), model->logits().end());

            float max_diff = 0.0f;
            double dot = 0.0, n1 = 0.0, n2 = 0.0;
            for (size_t i = 0; i < logits_prefill.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(logits_prefill[i] - logits_seq[i]));
                dot += double(logits_prefill[i]) * double(logits_seq[i]);
                n1 += double(logits_prefill[i]) * double(logits_prefill[i]);
                n2 += double(logits_seq[i]) * double(logits_seq[i]);
            }
            const double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2));
            metal_lm::Sampler s;
            CHECK(s.sample(logits_prefill) == s.sample(logits_seq));
            CHECK(cos_sim > 0.9995);
            CHECK(max_diff < 0.35f);
            std::printf("[PASS] test_prefill_vs_decode_consistency (top1=%u, cos=%.6f, max_logit_diff=%.4f)\n",
                        s.sample(logits_prefill), cos_sim, max_diff);
        }

        std::printf("All Phase 2 tests passed!\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "TEST EXCEPTION: " << e.what() << "\n";
        return 1;
    }
}
