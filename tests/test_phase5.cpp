#include "metal/metal_context.h"
#include "metal/shader_registry.h"
#include "metal_lm/c_api.h"
#include "metal_lm/engine.h"
#include "metal_lm/quantizer.h"
#include "metal_lm/types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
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

inline uint32_t ceil_div(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

inline uint16_t f32_to_16(float x, metal_lm::DType dt) {
    return (dt == metal_lm::DType::F16) ? metal_lm::fp32_to_fp16(x) : metal_lm::fp32_to_bf16(x);
}

inline float f16_to_32(uint16_t h, metal_lm::DType dt) {
    return (dt == metal_lm::DType::F16) ? metal_lm::fp16_to_fp32(h) : metal_lm::bf16_to_fp32(h);
}

struct CpuQuantMatrix {
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t bits = 4;
    uint32_t group_size = 64;
    metal_lm::DType dt = metal_lm::DType::BF16;

    std::vector<uint32_t> q_packed;
    std::vector<uint16_t> scales;
    std::vector<uint16_t> biases;
    std::vector<float> deq_ref;  // exact dequantized FP32 [N, K]
};

CpuQuantMatrix make_quant_matrix(uint32_t N,
                                 uint32_t K,
                                 uint32_t bits,
                                 uint32_t group_size,
                                 metal_lm::DType dt,
                                 std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    const uint32_t pack = 32u / bits;
    const uint32_t packed_K = K / pack;
    const uint32_t num_groups = K / group_size;
    const uint32_t q_max_u = (1u << bits) - 1u;
    const float q_max_f = static_cast<float>(q_max_u);

    CpuQuantMatrix m;
    m.N = N;
    m.K = K;
    m.bits = bits;
    m.group_size = group_size;
    m.dt = dt;
    m.q_packed.assign(static_cast<size_t>(N) * packed_K, 0u);
    m.scales.assign(static_cast<size_t>(N) * num_groups, 0u);
    m.biases.assign(static_cast<size_t>(N) * num_groups, 0u);
    m.deq_ref.assign(static_cast<size_t>(N) * K, 0.0f);

    std::vector<float> grp(group_size);
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t g = 0; g < num_groups; ++g) {
            float w_min = std::numeric_limits<float>::infinity();
            float w_max = -std::numeric_limits<float>::infinity();
            for (uint32_t i = 0; i < group_size; ++i) {
                float v = dist(rng);
                grp[i] = v;
                w_min = std::min(w_min, v);
                w_max = std::max(w_max, v);
            }
            float raw_s = (w_max > w_min) ? ((w_max - w_min) / q_max_f) : 0.0f;
            uint16_t s_h = f32_to_16(raw_s, dt);
            uint16_t b_h = f32_to_16(w_min, dt);
            m.scales[static_cast<size_t>(r) * num_groups + g] = s_h;
            m.biases[static_cast<size_t>(r) * num_groups + g] = b_h;

            float s_f = f16_to_32(s_h, dt);
            float b_f = f16_to_32(b_h, dt);
            float inv_s = (s_f > 0.0f) ? (1.0f / s_f) : 0.0f;

            const uint32_t k0 = g * group_size;
            const uint32_t words_in_g = group_size / pack;
            for (uint32_t w = 0; w < words_in_g; ++w) {
                uint32_t packed = 0u;
                for (uint32_t sub = 0; sub < pack; ++sub) {
                    const uint32_t idx = w * pack + sub;
                    long ql = std::lrintf((grp[idx] - b_f) * inv_s);
                    uint32_t q = 0u;
                    if (ql > 0) {
                        q = (static_cast<uint32_t>(ql) > q_max_u) ? q_max_u : static_cast<uint32_t>(ql);
                    }
                    packed |= (q << (sub * bits));
                    m.deq_ref[static_cast<size_t>(r) * K + k0 + idx] =
                        static_cast<float>(q) * s_f + b_f;
                }
                m.q_packed[static_cast<size_t>(r) * packed_K + (k0 / pack) + w] = packed;
            }
        }
    }
    return m;
}

void test_qlinear_gemv_kernel(metal_lm::metal::Device& dev,
                              metal_lm::metal::ShaderRegistry& shaders,
                              uint32_t bits,
                              uint32_t group_size,
                              metal_lm::DType dt,
                              bool out_f32) {
    std::mt19937 rng(1000u + bits * 100u + group_size + (dt == metal_lm::DType::F16 ? 1u : 2u));
    const uint32_t N = 133u;  // intentionally not a multiple of 16
    const uint32_t K = 384u;  // divisible by 32, 64, 128

    auto qm = make_quant_matrix(N, K, bits, group_size, dt, rng);

    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<uint16_t> x_16(K), bias_16(N);
    std::vector<float> x_f32(K), bias_f32(N);
    for (uint32_t k = 0; k < K; ++k) {
        x_16[k] = f32_to_16(xdist(rng), dt);
        x_f32[k] = f16_to_32(x_16[k], dt);
    }
    for (uint32_t n = 0; n < N; ++n) {
        bias_16[n] = f32_to_16(xdist(rng) * 0.2f, dt);
        bias_f32[n] = f16_to_32(bias_16[n], dt);
    }

    auto buf_q = dev.create_buffer(qm.q_packed.size() * sizeof(uint32_t));
    auto buf_s = dev.create_buffer(qm.scales.size() * sizeof(uint16_t));
    auto buf_b = dev.create_buffer(qm.biases.size() * sizeof(uint16_t));
    auto buf_x = dev.create_buffer(x_16.size() * sizeof(uint16_t));
    auto buf_bias = dev.create_buffer(bias_16.size() * sizeof(uint16_t));
    auto buf_y = dev.create_buffer(N * (out_f32 ? sizeof(float) : sizeof(uint16_t)));

    std::memcpy(buf_q.data(), qm.q_packed.data(), buf_q.size());
    std::memcpy(buf_s.data(), qm.scales.data(), buf_s.size());
    std::memcpy(buf_b.data(), qm.biases.data(), buf_b.size());
    std::memcpy(buf_x.data(), x_16.data(), buf_x.size());
    std::memcpy(buf_bias.data(), bias_16.data(), buf_bias.size());

    const std::string kname = "qlinear_gemv_q" + std::to_string(bits) +
                              (dt == metal_lm::DType::F16 ? "_f16" : "_bf16") +
                              (out_f32 ? "_to_f32" : "");
    const auto& pso = shaders.get_pipeline("quant.metal", kname);

    auto cb = dev.create_command_buffer();
    {
        auto enc = cb.begin_compute();
        enc.set_pipeline(pso);
        enc.set_buffer(0, buf_q);
        enc.set_buffer(1, buf_s);
        enc.set_buffer(2, buf_b);
        enc.set_buffer(3, buf_x);
        enc.set_buffer(4, buf_bias);
        enc.set_buffer(5, buf_y);
        enc.set_value(6, QuantGemvParams{N, K, group_size, 1u});
        enc.dispatch_threadgroups({ceil_div(N, 16u), 1, 1}, {32, 4, 1});
    }
    cb.commit();
    cb.wait_until_completed();

    float max_err = 0.0f;
    for (uint32_t n = 0; n < N; ++n) {
        double ref = bias_f32[n];
        for (uint32_t k = 0; k < K; ++k) {
            ref += static_cast<double>(qm.deq_ref[static_cast<size_t>(n) * K + k]) *
                   static_cast<double>(x_f32[k]);
        }
        float got = out_f32 ? buf_y.data_as<const float>()[n]
                            : f16_to_32(buf_y.data_as<const uint16_t>()[n], dt);
        float err = std::fabs(got - static_cast<float>(ref));
        max_err = std::max(max_err, err);
    }

    CHECK(max_err < 2e-2f);
    std::printf("[PASS] %-28s G=%-3u max_err=%.6f\n", kname.c_str(), group_size, max_err);
}

void test_qlinear_gemm_kernel(metal_lm::metal::Device& dev,
                              metal_lm::metal::ShaderRegistry& shaders,
                              uint32_t bits,
                              uint32_t group_size,
                              metal_lm::DType dt) {
    std::mt19937 rng(2000u + bits * 100u + group_size + (dt == metal_lm::DType::F16 ? 1u : 2u));
    const uint32_t M = 37u;   // intentionally not a multiple of 32
    const uint32_t N = 71u;   // intentionally not a multiple of 32
    const uint32_t K = 256u;  // divisible by 32, 64, 128

    auto qm = make_quant_matrix(N, K, bits, group_size, dt, rng);

    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::vector<uint16_t> x_16(static_cast<size_t>(M) * K), bias_16(N);
    std::vector<float> x_f32(static_cast<size_t>(M) * K), bias_f32(N);
    for (size_t i = 0; i < x_16.size(); ++i) {
        x_16[i] = f32_to_16(xdist(rng), dt);
        x_f32[i] = f16_to_32(x_16[i], dt);
    }
    for (uint32_t n = 0; n < N; ++n) {
        bias_16[n] = f32_to_16(xdist(rng) * 0.2f, dt);
        bias_f32[n] = f16_to_32(bias_16[n], dt);
    }

    auto buf_x = dev.create_buffer(x_16.size() * sizeof(uint16_t));
    auto buf_q = dev.create_buffer(qm.q_packed.size() * sizeof(uint32_t));
    auto buf_s = dev.create_buffer(qm.scales.size() * sizeof(uint16_t));
    auto buf_b = dev.create_buffer(qm.biases.size() * sizeof(uint16_t));
    auto buf_bias = dev.create_buffer(bias_16.size() * sizeof(uint16_t));
    auto buf_y = dev.create_buffer(static_cast<size_t>(M) * N * sizeof(uint16_t));

    std::memcpy(buf_x.data(), x_16.data(), buf_x.size());
    std::memcpy(buf_q.data(), qm.q_packed.data(), buf_q.size());
    std::memcpy(buf_s.data(), qm.scales.data(), buf_s.size());
    std::memcpy(buf_b.data(), qm.biases.data(), buf_b.size());
    std::memcpy(buf_bias.data(), bias_16.data(), buf_bias.size());

    const std::string kname = "qlinear_gemm_q" + std::to_string(bits) +
                              (dt == metal_lm::DType::F16 ? "_f16" : "_bf16");
    const auto& pso = shaders.get_pipeline("quant.metal", kname);

    auto cb = dev.create_command_buffer();
    {
        auto enc = cb.begin_compute();
        enc.set_pipeline(pso);
        enc.set_buffer(0, buf_x);
        enc.set_buffer(1, buf_q);
        enc.set_buffer(2, buf_s);
        enc.set_buffer(3, buf_b);
        enc.set_buffer(4, buf_bias);
        enc.set_buffer(5, buf_y);
        enc.set_value(6, QuantGemmParams{M, N, K, group_size, 1u});
        enc.dispatch_threadgroups({ceil_div(N, 32u), ceil_div(M, 32u), 1}, {32, 4, 1});
    }
    cb.commit();
    cb.wait_until_completed();

    const uint16_t* y_ptr = buf_y.data_as<const uint16_t>();
    float max_err = 0.0f;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double ref = bias_f32[n];
            for (uint32_t k = 0; k < K; ++k) {
                ref += static_cast<double>(x_f32[static_cast<size_t>(m) * K + k]) *
                       static_cast<double>(qm.deq_ref[static_cast<size_t>(n) * K + k]);
            }
            float got = f16_to_32(y_ptr[static_cast<size_t>(m) * N + n], dt);
            max_err = std::max(max_err, std::fabs(got - static_cast<float>(ref)));
        }
    }

    CHECK(max_err < 2e-2f);
    std::printf("[PASS] %-28s G=%-3u max_err=%.6f\n", kname.c_str(), group_size, max_err);
}

void test_qembedding_kernel(metal_lm::metal::Device& dev,
                            metal_lm::metal::ShaderRegistry& shaders,
                            uint32_t bits,
                            uint32_t group_size,
                            metal_lm::DType dt) {
    std::mt19937 rng(3000u + bits * 100u + group_size);
    const uint32_t vocab = 64u;
    const uint32_t H = 256u;
    const std::vector<uint32_t> toks = {0u, 7u, 19u, 63u, 42u};

    auto qm = make_quant_matrix(vocab, H, bits, group_size, dt, rng);

    auto buf_q = dev.create_buffer(qm.q_packed.size() * sizeof(uint32_t));
    auto buf_s = dev.create_buffer(qm.scales.size() * sizeof(uint16_t));
    auto buf_b = dev.create_buffer(qm.biases.size() * sizeof(uint16_t));
    auto buf_toks = dev.create_buffer(toks.size() * sizeof(uint32_t));
    auto buf_out = dev.create_buffer(toks.size() * H * sizeof(uint16_t));

    std::memcpy(buf_q.data(), qm.q_packed.data(), buf_q.size());
    std::memcpy(buf_s.data(), qm.scales.data(), buf_s.size());
    std::memcpy(buf_b.data(), qm.biases.data(), buf_b.size());
    std::memcpy(buf_toks.data(), toks.data(), buf_toks.size());

    const std::string kname = "qembedding_q" + std::to_string(bits) +
                              (dt == metal_lm::DType::F16 ? "_f16" : "_bf16");
    const auto& pso = shaders.get_pipeline("quant.metal", kname);
    const uint32_t packed_H = H / (32u / bits);

    auto cb = dev.create_command_buffer();
    {
        auto enc = cb.begin_compute();
        enc.set_pipeline(pso);
        enc.set_buffer(0, buf_q);
        enc.set_buffer(1, buf_s);
        enc.set_buffer(2, buf_b);
        enc.set_buffer(3, buf_toks);
        enc.set_buffer(4, buf_out);
        enc.set_value(5, QuantEmbedParams{H, group_size, 1.0f});
        enc.dispatch_threads({packed_H, static_cast<uint32_t>(toks.size()), 1},
                             {std::min(packed_H, 256u), 1, 1});
    }
    cb.commit();
    cb.wait_until_completed();

    const uint16_t* out_ptr = buf_out.data_as<const uint16_t>();
    float max_err = 0.0f;
    for (size_t t = 0; t < toks.size(); ++t) {
        const uint32_t tok = toks[t];
        for (uint32_t d = 0; d < H; ++d) {
            float got = f16_to_32(out_ptr[t * H + d], dt);
            float ref = qm.deq_ref[static_cast<size_t>(tok) * H + d];
            max_err = std::max(max_err, std::fabs(got - ref));
        }
    }

    CHECK(max_err < 2e-2f);
    std::printf("[PASS] %-28s G=%-3u max_err=%.6f\n", kname.c_str(), group_size, max_err);
}

void test_fused_quant_decode_kernels(metal_lm::metal::Device& dev,
                                     metal_lm::metal::ShaderRegistry& shaders,
                                     uint32_t bits,
                                     metal_lm::DType dt) {
    std::mt19937 rng(4000u + bits * 100u + (dt == metal_lm::DType::F16 ? 1u : 2u));
    const uint32_t group_size = 64u;
    const uint32_t K = 256u;
    const uint32_t I = 99u;      // test odd N for qgate_up_swiglu
    const uint32_t Q_DIM = 128u;
    const uint32_t KV_DIM = 64u;

    std::uniform_real_distribution<float> xdist(-0.6f, 0.6f);
    std::vector<uint16_t> x_16(K);
    std::vector<float> x_f32(K);
    for (uint32_t k = 0; k < K; ++k) {
        x_16[k] = f32_to_16(xdist(rng), dt);
        x_f32[k] = f16_to_32(x_16[k], dt);
    }
    auto buf_x = dev.create_buffer(K * sizeof(uint16_t));
    std::memcpy(buf_x.data(), x_16.data(), buf_x.size());

    // 1. qgate_up_swiglu_gemv
    {
        auto wg = make_quant_matrix(I, K, bits, group_size, dt, rng);
        auto wu = make_quant_matrix(I, K, bits, group_size, dt, rng);
        auto bg_q = dev.create_buffer(wg.q_packed.size() * 4);
        auto bg_s = dev.create_buffer(wg.scales.size() * 2);
        auto bg_b = dev.create_buffer(wg.biases.size() * 2);
        auto bu_q = dev.create_buffer(wu.q_packed.size() * 4);
        auto bu_s = dev.create_buffer(wu.scales.size() * 2);
        auto bu_b = dev.create_buffer(wu.biases.size() * 2);
        auto b_out = dev.create_buffer(I * 2);

        std::memcpy(bg_q.data(), wg.q_packed.data(), bg_q.size());
        std::memcpy(bg_s.data(), wg.scales.data(), bg_s.size());
        std::memcpy(bg_b.data(), wg.biases.data(), bg_b.size());
        std::memcpy(bu_q.data(), wu.q_packed.data(), bu_q.size());
        std::memcpy(bu_s.data(), wu.scales.data(), bu_s.size());
        std::memcpy(bu_b.data(), wu.biases.data(), bu_b.size());

        const std::string kname = "qgate_up_swiglu_gemv_q" + std::to_string(bits) +
                                  (dt == metal_lm::DType::F16 ? "_f16" : "_bf16");
        const auto& pso = shaders.get_pipeline("quant.metal", kname);

        auto cb = dev.create_command_buffer();
        {
            auto enc = cb.begin_compute();
            enc.set_pipeline(pso);
            enc.set_buffer(0, bg_q);
            enc.set_buffer(1, bg_s);
            enc.set_buffer(2, bg_b);
            enc.set_buffer(3, bu_q);
            enc.set_buffer(4, bu_s);
            enc.set_buffer(5, bu_b);
            enc.set_buffer(6, buf_x);
            enc.set_buffer(7, b_out);
            enc.set_value(8, QuantGemvParams{I, K, group_size, 0u});
            enc.dispatch_threadgroups({ceil_div(I, 8u), 1, 1}, {32, 4, 1});
        }
        cb.commit();
        cb.wait_until_completed();

        float max_err = 0.0f;
        const uint16_t* out_p = b_out.data_as<const uint16_t>();
        for (uint32_t r = 0; r < I; ++r) {
            double g = 0.0, u = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                g += static_cast<double>(wg.deq_ref[static_cast<size_t>(r) * K + k]) * x_f32[k];
                u += static_cast<double>(wu.deq_ref[static_cast<size_t>(r) * K + k]) * x_f32[k];
            }
            float ref = static_cast<float>((g / (1.0 + std::exp(-g))) * u);
            float got = f16_to_32(out_p[r], dt);
            max_err = std::max(max_err, std::fabs(got - ref));
        }
        CHECK(max_err < 2e-2f);
        std::printf("[PASS] %-28s G=%-3u max_err=%.6f\n", kname.c_str(), group_size, max_err);
    }

    // 2. qqkv_gemv
    {
        auto wq = make_quant_matrix(Q_DIM, K, bits, group_size, dt, rng);
        auto wk = make_quant_matrix(KV_DIM, K, bits, group_size, dt, rng);
        auto wv = make_quant_matrix(KV_DIM, K, bits, group_size, dt, rng);

        std::vector<uint16_t> bq_16(Q_DIM), bk_16(KV_DIM), bv_16(KV_DIM);
        for (auto& v : bq_16) v = f32_to_16(xdist(rng) * 0.2f, dt);
        for (auto& v : bk_16) v = f32_to_16(xdist(rng) * 0.2f, dt);
        for (auto& v : bv_16) v = f32_to_16(xdist(rng) * 0.2f, dt);

        auto upload = [&](const void* p, size_t n) {
            auto b = dev.create_buffer(n);
            std::memcpy(b.data(), p, n);
            return b;
        };

        auto mq = upload(wq.q_packed.data(), wq.q_packed.size() * 4);
        auto sq = upload(wq.scales.data(), wq.scales.size() * 2);
        auto bq_g = upload(wq.biases.data(), wq.biases.size() * 2);
        auto bq_b = upload(bq_16.data(), bq_16.size() * 2);
        auto oq = dev.create_buffer(Q_DIM * 2);

        auto mk = upload(wk.q_packed.data(), wk.q_packed.size() * 4);
        auto sk = upload(wk.scales.data(), wk.scales.size() * 2);
        auto bk_g = upload(wk.biases.data(), wk.biases.size() * 2);
        auto bk_b = upload(bk_16.data(), bk_16.size() * 2);
        auto ok = dev.create_buffer(KV_DIM * 2);

        auto mv = upload(wv.q_packed.data(), wv.q_packed.size() * 4);
        auto sv = upload(wv.scales.data(), wv.scales.size() * 2);
        auto bv_g = upload(wv.biases.data(), wv.biases.size() * 2);
        auto bv_b = upload(bv_16.data(), bv_16.size() * 2);
        auto ov = dev.create_buffer(KV_DIM * 2);

        const std::string kname = "qqkv_gemv_q" + std::to_string(bits) +
                                  (dt == metal_lm::DType::F16 ? "_f16" : "_bf16");
        const auto& pso = shaders.get_pipeline("quant.metal", kname);

        auto cb = dev.create_command_buffer();
        {
            auto enc = cb.begin_compute();
            enc.set_pipeline(pso);
            enc.set_buffer(0, buf_x);
            enc.set_buffer(1, mq);
            enc.set_buffer(2, sq);
            enc.set_buffer(3, bq_g);
            enc.set_buffer(4, bq_b);
            enc.set_buffer(5, oq);
            enc.set_buffer(6, mk);
            enc.set_buffer(7, sk);
            enc.set_buffer(8, bk_g);
            enc.set_buffer(9, bk_b);
            enc.set_buffer(10, ok);
            enc.set_buffer(11, mv);
            enc.set_buffer(12, sv);
            enc.set_buffer(13, bv_g);
            enc.set_buffer(14, bv_b);
            enc.set_buffer(15, ov);
            enc.set_value(16, QuantQkvGemvParams{Q_DIM, KV_DIM, K, group_size, 1u, 1u, 1u});
            enc.dispatch_threadgroups({ceil_div(Q_DIM + 2u * KV_DIM, 8u), 1, 1}, {32, 4, 1});
        }
        cb.commit();
        cb.wait_until_completed();

        auto check_mat = [&](const CpuQuantMatrix& wm, const std::vector<uint16_t>& b16,
                             const metal_lm::metal::Buffer& out_buf) -> float {
            float err = 0.0f;
            const uint16_t* op = out_buf.data_as<const uint16_t>();
            for (uint32_t r = 0; r < wm.N; ++r) {
                double ref = f16_to_32(b16[r], dt);
                for (uint32_t k = 0; k < K; ++k) {
                    ref += static_cast<double>(wm.deq_ref[static_cast<size_t>(r) * K + k]) * x_f32[k];
                }
                err = std::max(err, std::fabs(f16_to_32(op[r], dt) - static_cast<float>(ref)));
            }
            return err;
        };

        float max_err = std::max({check_mat(wq, bq_16, oq),
                                  check_mat(wk, bk_16, ok),
                                  check_mat(wv, bv_16, ov)});
        CHECK(max_err < 2e-2f);
        std::printf("[PASS] %-28s G=%-3u max_err=%.6f\n", kname.c_str(), group_size, max_err);
    }
}

double cosine_similarity(std::span<const float> a, std::span<const float> b) {
    CHECK(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

struct DirCleanupGuard {
    std::vector<std::filesystem::path> paths;
    ~DirCleanupGuard() {
        for (const auto& p : paths) {
            std::error_code ec;
            std::filesystem::remove_all(p, ec);
        }
    }
};

void test_e2e_quantized_qwen(const std::filesystem::path& bf16_dir) {
    const std::filesystem::path q8_dir = "/tmp/metal_lm_test_q8";
    const std::filesystem::path q4_dir = "/tmp/metal_lm_test_q4";
    DirCleanupGuard cleanup{{q8_dir, q4_dir}};

    std::error_code ec;
    std::filesystem::remove_all(q8_dir, ec);
    std::filesystem::remove_all(q4_dir, ec);

    // 1. Quantize to Q8 via C++ API and Q4 via C-ABI
    auto r8 = metal_lm::quantize_model(bf16_dir, q8_dir, /*bits=*/8, /*group_size=*/64,
                                     /*quantize_embeddings=*/true);
    CHECK(r8.num_tensors_quantized > 100);
    CHECK(r8.output_bytes < r8.input_bytes * 60 / 100);
    std::printf("[PASS] quantize_model Q8_G64: %.1f MB -> %.1f MB (%.2fx) in %.1f ms\n",
                r8.input_bytes / (1024.0 * 1024.0),
                r8.output_bytes / (1024.0 * 1024.0),
                static_cast<double>(r8.input_bytes) / static_cast<double>(r8.output_bytes),
                r8.elapsed_ms);

    MetalLMQuantizeResult r4_c{};
    CHECK(metal_lm_quantize_model(bf16_dir.c_str(), q4_dir.c_str(), 4u, 64u, 1, &r4_c) == 0);
    CHECK(r4_c.num_tensors_quantized == r8.num_tensors_quantized);
    CHECK(r4_c.output_bytes < r4_c.input_bytes * 35 / 100);
    std::printf("[PASS] metal_lm_quantize_model Q4_G64: %.1f MB -> %.1f MB (%.2fx) in %.1f ms\n",
                r4_c.input_bytes / (1024.0 * 1024.0),
                r4_c.output_bytes / (1024.0 * 1024.0),
                static_cast<double>(r4_c.input_bytes) / static_cast<double>(r4_c.output_bytes),
                r4_c.elapsed_ms);

    // 2. Load BF16 reference logits
    std::vector<float> bf16_logits;
    std::vector<float> bf16_logits_plain;
    std::vector<uint32_t> prompt_ids;
    std::vector<uint32_t> plain_ids;
    std::string chat_prompt;
    {
        auto eng = metal_lm::Engine::load(bf16_dir);
        CHECK(eng->info().quant_bits == 0u);
        CHECK(eng->info().dtype_str == "BF16");
        chat_prompt = eng->format_chat(
            {
                {"system", "You are a concise assistant."},
                {"user", "What is the capital of France? Answer in one short sentence."},
            },
            true);
        prompt_ids = eng->tokenizer().encode(chat_prompt, /*parse_special=*/true);
        plain_ids = eng->tokenizer().encode("The capital of France is", /*parse_special=*/false);
        auto kv = eng->model().create_kv_cache(256);
        eng->model().forward(prompt_ids, kv);
        bf16_logits.assign(eng->model().logits().begin(), eng->model().logits().end());
        kv.reset();
        eng->model().forward(plain_ids, kv);
        bf16_logits_plain.assign(eng->model().logits().begin(), eng->model().logits().end());
    }

    // 3. Verify Q8 logits & greedy generation
    {
        auto eng = metal_lm::Engine::load(q8_dir);
        CHECK(eng->info().quant_bits == 8u);
        CHECK(eng->info().quant_group_size == 64u);
        CHECK(eng->info().dtype_str == "Q8_G64 (BF16)");
        CHECK(eng->info().weight_bytes < r8.input_bytes * 60 / 100);

        auto kv = eng->model().create_kv_cache(256);
        eng->model().forward(prompt_ids, kv);
        const double cos_q8 = cosine_similarity(bf16_logits, eng->model().logits());
        CHECK(cos_q8 > 0.999);

        auto sess = eng->create_session(256);
        metal_lm::GenerationOptions opts;
        opts.max_tokens = 24;
        opts.sampling.temperature = 0.0f;
        std::string out;
        auto st = sess->generate(chat_prompt, opts, [&](std::string_view s, uint32_t) {
            out.append(s);
            return true;
        });
        CHECK(st.generated_tokens > 0);
        CHECK(out.find("Paris") != std::string::npos);
        std::printf("[PASS] Q8_G64 E2E: logits_cos=%.6f | output=\"%s\"\n", cos_q8, out.c_str());
    }

    // 4. Verify Q4 logits, C-ABI EngineInfo, & greedy generation
    {
        MetalLMEngine* c_eng = metal_lm_engine_load(q4_dir.c_str());
        CHECK(c_eng != nullptr);
        MetalLMEngineInfo c_info{};
        CHECK(metal_lm_engine_get_info(c_eng, &c_info) == 0);
        CHECK(c_info.quant_bits == 4u);
        CHECK(c_info.quant_group_size == 64u);
        CHECK(std::string(c_info.dtype) == "Q4_G64 (BF16)");
        metal_lm_engine_free(c_eng);

        auto eng = metal_lm::Engine::load(q4_dir);
        CHECK(eng->info().quant_bits == 4u);
        CHECK(eng->info().quant_group_size == 64u);
        CHECK(eng->info().dtype_str == "Q4_G64 (BF16)");

        auto kv = eng->model().create_kv_cache(256);
        eng->model().forward(prompt_ids, kv);
        std::vector<float> q4_prefill(eng->model().logits().begin(), eng->model().logits().end());
        const double cos_q4_chat = cosine_similarity(bf16_logits, q4_prefill);

        kv.reset();
        eng->model().forward(plain_ids, kv);
        const double cos_q4_plain = cosine_similarity(bf16_logits_plain, eng->model().logits());

        // Verify step-by-step decode (GEMV) vs prefill (GEMM) equivalence on Q4
        auto kv_step = eng->model().create_kv_cache(256);
        for (uint32_t tid : prompt_ids) {
            eng->model().forward_token(tid, kv_step);
        }
        const double cos_gemm_gemv = cosine_similarity(q4_prefill, eng->model().logits());
        CHECK(cos_gemm_gemv > 0.999);

        // Verify top-1 token matches BF16 and logits cosine similarity is high for 0.5B Q4_G64
        metal_lm::Sampler greedy;
        CHECK(greedy.sample(bf16_logits) == greedy.sample(q4_prefill));
        CHECK(cos_q4_chat > 0.94);
        CHECK(cos_q4_plain > 0.95);

        auto sess = eng->create_session(256);
        metal_lm::GenerationOptions opts;
        opts.max_tokens = 24;
        opts.sampling.temperature = 0.0f;
        std::string out;
        auto st = sess->generate(chat_prompt, opts, [&](std::string_view s, uint32_t) {
            out.append(s);
            return true;
        });
        CHECK(st.generated_tokens > 0);
        CHECK(out.find("Paris") != std::string::npos);
        std::printf("[PASS] Q4_G64 E2E: chat_cos=%.6f plain_cos=%.6f gemm/gemv=%.6f | output=\"%s\"\n",
                    cos_q4_chat, cos_q4_plain, cos_gemm_gemv, out.c_str());
    }

    // 5. Verify mixed precision (quantized linear layers + unquantized BF16 embeddings/lm_head)
    {
        const std::filesystem::path q4_noemb_dir = "/tmp/metal_lm_test_q4_noemb";
        DirCleanupGuard mixed_cleanup{{q4_noemb_dir}};
        std::filesystem::remove_all(q4_noemb_dir, ec);

        auto rm = metal_lm::quantize_model(bf16_dir, q4_noemb_dir, /*bits=*/4, /*group_size=*/64,
                                         /*quantize_embeddings=*/false);
        CHECK(rm.num_tensors_quantized == r8.num_tensors_quantized - 1u);
        auto eng = metal_lm::Engine::load(q4_noemb_dir);
        CHECK(eng->info().quant_bits == 4u);
        CHECK(eng->info().quant_group_size == 64u);
        auto sess = eng->create_session(256);
        metal_lm::GenerationOptions opts;
        opts.max_tokens = 24;
        opts.sampling.temperature = 0.0f;
        std::string out;
        sess->generate(chat_prompt, opts, [&](std::string_view s, uint32_t) {
            out.append(s);
            return true;
        });
        CHECK(out.find("Paris") != std::string::npos);
        std::printf("[PASS] Q4_G64 mixed (BF16 embeddings): %.1f MB | output=\"%s\"\n",
                    rm.output_bytes / (1024.0 * 1024.0), out.c_str());
    }

    // 6. Test streaming out-of-core sharded output (100 MB cap -> 3 shards + index.json)
    //    and progress callback monotonicity + exact logits match vs single-shard Q4!
    {
        const std::filesystem::path sharded_dir = "/tmp/metal_lm_test_q4_sharded";
        DirCleanupGuard cleanup_sharded{{sharded_dir}};
        std::filesystem::remove_all(sharded_dir, ec);

        size_t cb_calls = 0;
        size_t last_done = 0;
        size_t last_total = 0;
        size_t last_bytes = 0;

        metal_lm::QuantizeOptions qopts;
        qopts.bits = 4u;
        qopts.group_size = 64u;
        qopts.quantize_embeddings = true;
        qopts.max_shard_bytes = 100ull * 1024 * 1024;  // Force 3 output shards (~265 MB total)
        qopts.on_progress = [&](size_t done, size_t total, size_t bytes_written, std::string_view) {
            CHECK(done == last_done + 1u);
            CHECK(bytes_written >= last_bytes);
            last_done = done;
            last_total = total;
            last_bytes = bytes_written;
            ++cb_calls;
        };

        auto rs = metal_lm::quantize_model(bf16_dir, sharded_dir, qopts);
        CHECK(rs.num_output_shards >= 3u);
        CHECK(cb_calls == rs.num_tensors_total);
        CHECK(last_done == last_total);
        CHECK(std::filesystem::exists(sharded_dir / "model.safetensors.index.json"));
        CHECK(std::filesystem::exists(sharded_dir / "model-00001-of-00003.safetensors"));

        // Load sharded output on Metal GPU and verify identical logits to single-shard Q4!
        auto eng_single = metal_lm::Engine::load(q4_dir);
        auto kv_single = eng_single->model().create_kv_cache(256);
        eng_single->model().forward(prompt_ids, kv_single);
        std::vector<float> logits_single(eng_single->model().logits().begin(),
                                         eng_single->model().logits().end());

        auto eng_sharded = metal_lm::Engine::load(sharded_dir);
        auto kv_sharded = eng_sharded->model().create_kv_cache(256);
        eng_sharded->model().forward(prompt_ids, kv_sharded);
        const double cos_sharded = cosine_similarity(logits_single, eng_sharded->model().logits());
        CHECK(cos_sharded > 0.999999);

        std::printf("[PASS] Q4_G64 streaming sharded (%zu shards, %zu progress callbacks, logits_cos=%.7f)\n",
                    rs.num_output_shards, cb_calls, cos_sharded);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        auto dev = metal_lm::metal::Device::create_default();
        metal_lm::metal::ShaderRegistry shaders(*dev);

        std::printf("Running Phase 5 quantized Metal kernel unit tests on %s...\n",
                    dev->info().name.c_str());

        const metal_lm::DType dtypes[] = {metal_lm::DType::F16, metal_lm::DType::BF16};
        const uint32_t bits_list[] = {4u, 8u};
        const uint32_t group_sizes[] = {32u, 64u, 128u};

        for (metal_lm::DType dt : dtypes) {
            if (dt == metal_lm::DType::BF16 && !dev->info().supports_bfloat16) continue;
            for (uint32_t bits : bits_list) {
                for (uint32_t gs : group_sizes) {
                    test_qlinear_gemv_kernel(*dev, shaders, bits, gs, dt, /*out_f32=*/false);
                    test_qlinear_gemv_kernel(*dev, shaders, bits, gs, dt, /*out_f32=*/true);
                    test_qlinear_gemm_kernel(*dev, shaders, bits, gs, dt);
                    test_qembedding_kernel(*dev, shaders, bits, gs, dt);
                }
                test_fused_quant_decode_kernels(*dev, shaders, bits, dt);
            }
        }

        const std::filesystem::path model_dir =
            (argc >= 2) ? std::filesystem::path(argv[1])
                        : std::filesystem::path("models/Qwen2.5-0.5B-Instruct");
        if (std::filesystem::exists(model_dir / "config.json")) {
            test_e2e_quantized_qwen(model_dir);
        } else {
            std::printf("[SKIP] E2E quantized model test (not found: %s)\n", model_dir.c_str());
        }

        std::printf("All Phase 5 quantization tests passed!\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "TEST EXCEPTION: " << e.what() << "\n";
        return 1;
    }
}
