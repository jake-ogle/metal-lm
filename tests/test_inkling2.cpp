#include "metal/metal_context.h"
#include "metal/shader_registry.h"
#include "metal_lm/engine.h"
#include "metal_lm/inkling2_model.h"
#include "metal_lm/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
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

struct Inkling2Nvfp4MoeParams { uint32_t seq_len, out_dim, in_dim, top_k; float gate_softcap, up_softcap; };
struct Inkling2Q4MoeParams { uint32_t seq_len, out_dim, in_dim, group_size, top_k; float gate_softcap, up_softcap; };
struct Inkling2MoeRouterLinearParams { uint32_t seq_len, hidden_size, num_experts, top_k; float route_scale; };
struct Inkling2SconvParams { uint32_t seq_len, channels, kernel_size; float inv_scale; uint32_t num_heads, head_dim; };
struct Inkling2HeadNormParams { uint32_t seq_len, num_heads, head_dim, pos_offset; float threshold, eps; uint32_t apply_logscale; float log_alpha, log_n_floor; };
struct Inkling2RelLogitsParams { uint32_t seq_len, num_q_heads, d_rel, rel_extent; };
struct Inkling2KvAppendParams { uint32_t seq_len, num_kv_heads, head_dim, kv_cap, pos_offset, is_ring; };
struct Inkling2AttentionParams { uint32_t seq_len, num_q_heads, num_kv_heads, head_dim, kv_cap, pos_offset, window_size, is_ring, rel_extent; float scale; };
struct Inkling2AttentionSplitParams { uint32_t num_q_heads, num_kv_heads, head_dim, kv_cap, kv_len, num_splits, window_size, is_ring, rel_extent; float scale; };
struct Inkling2AttnResParams { uint32_t seq_len, hidden_size, num_blocks, num_queries; float eps, scale; };
struct Inkling2RmsNormParams { uint32_t rows, hidden_size; float eps; };
struct Inkling2ElemParams { uint32_t n; };
struct Inkling2LayerNormParams { uint32_t rows, hidden_size; float eps; };
struct Inkling2VitPosParams { uint32_t num_patches, grid_h, grid_w, hidden_size, pos_side; };
struct Inkling2VitRopeParams { uint32_t seq_len, grid_h, grid_w, num_heads, head_dim; float rope_theta; };
struct Inkling2VitAttnParams { uint32_t seq_len, num_heads, head_dim; float scale; };
struct Inkling2LayerScaleParams { uint32_t rows, hidden_size; };
struct Inkling2VitMergeParams { uint32_t num_tokens, hidden_size; };
struct Inkling2SpliceParams { uint32_t seq_len, hidden_size; };
struct QuantGemvParams { uint32_t N, K, group_size, has_bias; };

constexpr std::array<float, 16> kE2M1 = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

float f8_e4m3_to_f32(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    float v = 0.0f;
    if (e == 0u) {
        v = std::ldexp(static_cast<float>(m), -9);
    } else if (e == 15u && m == 7u) {
        return std::numeric_limits<float>::quiet_NaN();
    } else {
        v = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
    }
    return s ? -v : v;
}

uint8_t f32_to_f8_e4m3(float x) {
    if (x <= 0.0f) return 0x00u;
    uint8_t best = 0x08u;
    float best_err = 1e30f;
    for (uint32_t b = 1; b < 127; ++b) {
        const float err = std::fabs(f8_e4m3_to_f32(static_cast<uint8_t>(b)) - x);
        if (err < best_err) {
            best_err = err;
            best = static_cast<uint8_t>(b);
        }
    }
    return best;
}

uint8_t f32_to_e2m1(float x) {
    uint8_t best = 0u;
    float best_err = 1e30f;
    for (uint8_t c = 0; c < 16; ++c) {
        const float err = std::fabs(kE2M1[c] - x);
        if (err < best_err) {
            best_err = err;
            best = c;
        }
    }
    return best;
}

float situ_glu_ref(float g, float u, float gate_cap, float up_cap) {
    const float sg = gate_cap * std::tanh(g / gate_cap) * (1.0f / (1.0f + std::exp(-g)));
    const float su = up_cap * std::tanh(u / up_cap);
    return sg * su;
}

void fill_bf16(metal_lm::metal::Buffer& buf, const std::vector<float>& vals) {
    auto* dst = buf.data_as<uint16_t>();
    for (size_t i = 0; i < vals.size(); ++i) dst[i] = metal_lm::fp32_to_bf16(vals[i]);
}

std::vector<float> read_bf16(const metal_lm::metal::Buffer& buf, size_t n) {
    const auto* src = buf.data_as<const uint16_t>();
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = metal_lm::bf16_to_fp32(src[i]);
    return out;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK(a.size() == b.size());
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]) && std::isfinite(b[i]));
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

struct PackedQuant {
    std::vector<uint32_t> q;
    std::vector<uint16_t> scales;
    std::vector<uint16_t> biases;
};

PackedQuant quantize_affine(const std::vector<float>& w,
                            size_t rows,
                            size_t cols,
                            uint32_t bits,
                            uint32_t group_size) {
    const uint32_t pack = 32u / bits;
    const uint32_t qmax = (1u << bits) - 1u;
    const size_t ng = cols / group_size;
    const size_t pk = cols / pack;
    PackedQuant out;
    out.q.assign(rows * pk, 0u);
    out.scales.assign(rows * ng, 0u);
    out.biases.assign(rows * ng, 0u);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t g = 0; g < ng; ++g) {
            const size_t c0 = g * group_size;
            float mn = w[r * cols + c0], mx = mn;
            for (uint32_t i = 1; i < group_size; ++i) {
                float v = w[r * cols + c0 + i];
                mn = std::min(mn, v);
                mx = std::max(mx, v);
            }
            float s = (mx > mn) ? (mx - mn) / static_cast<float>(qmax) : 1.0f;
            float b = mn;
            out.scales[r * ng + g] = metal_lm::fp32_to_bf16(s);
            out.biases[r * ng + g] = metal_lm::fp32_to_bf16(b);
            s = metal_lm::bf16_to_fp32(out.scales[r * ng + g]);
            b = metal_lm::bf16_to_fp32(out.biases[r * ng + g]);
            for (uint32_t i = 0; i < group_size; ++i) {
                size_t c = c0 + i;
                uint32_t qv = static_cast<uint32_t>(
                    std::clamp(std::round((w[r * cols + c] - b) / s), 0.0f, static_cast<float>(qmax)));
                out.q[r * pk + c / pack] |= (qv << ((c % pack) * bits));
            }
        }
    }
    return out;
}

struct PackedNvfp4 {
    std::vector<uint8_t> w;
    std::vector<uint8_t> s;
    std::vector<float> amax;
    std::vector<float> outer_denom;
};

PackedNvfp4 pack_nvfp4(const std::vector<float>& src, size_t E, size_t M, size_t K) {
    PackedNvfp4 out;
    out.w.assign(E * M * (K / 2), 0u);
    out.s.assign(E * M * (K / 16), 0u);
    out.amax.assign(E, 1.0f);
    out.outer_denom.assign(1, 2688.0f);
    const float denom = out.outer_denom[0];
    for (size_t e = 0; e < E; ++e) {
        float am = 1e-6f;
        for (size_t i = 0; i < M * K; ++i) am = std::max(am, std::fabs(src[e * M * K + i]));
        out.amax[e] = am;
        const float outer = am / denom;
        for (size_t m = 0; m < M; ++m) {
            for (size_t g = 0; g < K / 16; ++g) {
                float bm = 0.0f;
                for (size_t i = 0; i < 16; ++i) {
                    bm = std::max(bm, std::fabs(src[e * M * K + m * K + g * 16 + i]));
                }
                const float desired_s = (outer > 0.0f) ? (bm / (6.0f * outer)) : 0.0f;
                const uint8_t sb = f32_to_f8_e4m3(desired_s);
                out.s[e * M * (K / 16) + m * (K / 16) + g] = sb;
                const float sf = f8_e4m3_to_f32(sb) * outer;
                for (size_t i = 0; i < 16; i += 2) {
                    const float v0 = src[e * M * K + m * K + g * 16 + i];
                    const float v1 = src[e * M * K + m * K + g * 16 + i + 1];
                    const uint8_t c0 = (sf > 0.0f) ? f32_to_e2m1(v0 / sf) : 0u;
                    const uint8_t c1 = (sf > 0.0f) ? f32_to_e2m1(v1 / sf) : 0u;
                    out.w[e * M * (K / 2) + m * (K / 2) + (g * 16 + i) / 2] =
                        static_cast<uint8_t>((c0 & 0xFu) | ((c1 & 0xFu) << 4));
                }
            }
        }
    }
    return out;
}

void run_cb(metal_lm::metal::Device& dev, auto&& fn) {
    auto cb = dev.create_command_buffer();
    {
        auto enc = cb.begin_compute();
        fn(enc);
    }
    cb.commit();
    cb.wait_until_completed();
}

// ----------------------------------------------------------------------------
// 1. NVFP4 & Q4_G64 MoE + Router top-k
// ----------------------------------------------------------------------------
void test_moe_and_router(metal_lm::metal::Device& dev, metal_lm::metal::ShaderRegistry& shaders) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const uint32_t T = 2, E = 8, Ktop = 2, H = 64, I = 64;
    std::vector<float> x(T * H), w13(E * 2 * I * H), w2(E * H * I);
    for (auto& v : x) v = dist(rng);
    for (auto& v : w13) v = dist(rng);
    for (auto& v : w2) v = dist(rng);

    auto x_buf = dev.create_buffer(x.size() * 2);
    fill_bf16(x_buf, x);
    auto x_q = read_bf16(x_buf, x.size());

    // Router: verify selection bias affects ONLY selection, NOT weighting
    std::vector<float> rw(E * H), rb(E, 0.0f);
    for (auto& v : rw) v = dist(rng);
    rb[5] = 10.0f; // force expert 5 into top-k
    auto rw_buf = dev.create_buffer(rw.size() * 2);
    fill_bf16(rw_buf, rw);
    auto rb_buf = dev.create_buffer(E * 4);
    std::memcpy(rb_buf.data(), rb.data(), E * 4);
    auto eids_buf = dev.create_buffer(T * Ktop * 4);
    auto ewts_buf = dev.create_buffer(T * Ktop * 4);

    auto& p_router = shaders.get_pipeline("inkling2.metal", "inkling2_moe_router_linear_topk_bf16");
    run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
        enc.set_pipeline(p_router);
        enc.set_buffer(0, x_buf);
        enc.set_buffer(1, rw_buf);
        enc.set_buffer(2, rb_buf);
        enc.set_buffer(3, eids_buf);
        enc.set_buffer(4, ewts_buf);
        enc.set_value(5, Inkling2MoeRouterLinearParams{T, H, E, Ktop, 8.0f});
        enc.dispatch_threadgroups({T, 1, 1}, {32, 4, 1});
    });

    const auto* eids = eids_buf.data_as<const uint32_t>();
    const auto* ewts = ewts_buf.data_as<const float>();
    for (uint32_t t = 0; t < T; ++t) {
        CHECK(eids[t * Ktop] == 5u || eids[t * Ktop + 1] == 5u);
        std::vector<float> scores(E);
        for (uint32_t e = 0; e < E; ++e) {
            float s = 0.0f;
            for (uint32_t k = 0; k < H; ++k) s += x_q[t * H + k] * metal_lm::bf16_to_fp32(metal_lm::fp32_to_bf16(rw[e * H + k]));
            scores[e] = 1.0f / (1.0f + std::exp(-s));
        }
        float sum = scores[eids[t * Ktop]] + scores[eids[t * Ktop + 1]];
        CHECK(std::fabs((ewts[t * Ktop] + ewts[t * Ktop + 1]) - 8.0f) < 1e-4f);
        for (uint32_t j = 0; j < Ktop; ++j) {
            float ref_w = 8.0f * scores[eids[t * Ktop + j]] / (sum + 1e-20f);
            CHECK(std::fabs(ewts[t * Ktop + j] - ref_w) < 1e-3f);
        }
    }

    // NVFP4 w13_situ + w2
    auto nv13 = pack_nvfp4(w13, E, 2 * I, H);
    auto nv2 = pack_nvfp4(w2, E, H, I);
    auto nw13 = dev.create_buffer(nv13.w.size()); std::memcpy(nw13.data(), nv13.w.data(), nv13.w.size());
    auto ns13 = dev.create_buffer(nv13.s.size()); std::memcpy(ns13.data(), nv13.s.data(), nv13.s.size());
    auto na13 = dev.create_buffer(nv13.amax.size() * 4); std::memcpy(na13.data(), nv13.amax.data(), nv13.amax.size() * 4);
    auto nd13 = dev.create_buffer(4); std::memcpy(nd13.data(), nv13.outer_denom.data(), 4);
    auto act_buf = dev.create_buffer(T * Ktop * I * 2);
    auto& p_nv13 = shaders.get_pipeline("inkling2.metal", "inkling2_nvfp4_moe_w13_situ_gemv_bf16");
    run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
        enc.set_pipeline(p_nv13);
        enc.set_buffer(0, nw13); enc.set_buffer(1, ns13); enc.set_buffer(2, na13); enc.set_buffer(3, nd13);
        enc.set_buffer(4, x_buf); enc.set_buffer(5, eids_buf); enc.set_buffer(6, act_buf);
        enc.set_value(7, Inkling2Nvfp4MoeParams{T, I, H, Ktop, 4.0f, 25.0f});
        enc.dispatch_threadgroups({(I + 7u) / 8u, Ktop, T}, {32, 4, 1});
    });
    auto got_act = read_bf16(act_buf, T * Ktop * I);
    auto deq_nv13 = [&](size_t e, size_t m, size_t k) {
        uint8_t byte = nv13.w[e * (2 * I) * (H / 2) + m * (H / 2) + k / 2];
        uint8_t c = (k & 1u) ? (byte >> 4) : (byte & 0xFu);
        float sf = f8_e4m3_to_f32(nv13.s[e * (2 * I) * (H / 16) + m * (H / 16) + k / 16]);
        return kE2M1[c] * sf * (nv13.amax[e] / nv13.outer_denom[0]);
    };
    std::vector<float> ref_act(T * Ktop * I);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t j = 0; j < Ktop; ++j) {
            uint32_t e = eids[t * Ktop + j];
            for (uint32_t i = 0; i < I; ++i) {
                float g = 0.0f, u = 0.0f;
                for (uint32_t k = 0; k < H; ++k) {
                    g += x_q[t * H + k] * deq_nv13(e, 2 * i, k);
                    u += x_q[t * H + k] * deq_nv13(e, 2 * i + 1, k);
                }
                ref_act[(t * Ktop + j) * I + i] = situ_glu_ref(g, u, 4.0f, 25.0f);
            }
        }
    }
    CHECK(max_abs_diff(got_act, ref_act) < 0.05f);

    // Q4_G64 w13_situ
    auto q13 = quantize_affine(w13, E * 2 * I, H, 4u, 64u);
    auto qw13 = dev.create_buffer(q13.q.size() * 4); std::memcpy(qw13.data(), q13.q.data(), q13.q.size() * 4);
    auto qs13 = dev.create_buffer(q13.scales.size() * 2); std::memcpy(qs13.data(), q13.scales.data(), q13.scales.size() * 2);
    auto qb13 = dev.create_buffer(q13.biases.size() * 2); std::memcpy(qb13.data(), q13.biases.data(), q13.biases.size() * 2);
    auto& p_q13 = shaders.get_pipeline("inkling2.metal", "inkling2_q4g64_moe_w13_situ_gemv_bf16");
    run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
        enc.set_pipeline(p_q13);
        enc.set_buffer(0, qw13); enc.set_buffer(1, qs13); enc.set_buffer(2, qb13);
        enc.set_buffer(3, x_buf); enc.set_buffer(4, eids_buf); enc.set_buffer(5, act_buf);
        enc.set_value(6, Inkling2Q4MoeParams{T, I, H, 64u, Ktop, 4.0f, 25.0f});
        enc.dispatch_threadgroups({(I + 7u) / 8u, Ktop, T}, {32, 4, 1});
    });
    auto got_qact = read_bf16(act_buf, T * Ktop * I);
    for (float v : got_qact) CHECK(std::isfinite(v));
    // Verify against dequantized Q4_G64 reference
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t j = 0; j < Ktop; ++j) {
            uint32_t e = eids[t * Ktop + j];
            for (uint32_t i = 0; i < I; ++i) {
                auto deq = [&](size_t row, size_t k) {
                    uint32_t word = q13.q[(e * 2 * I + row) * (H / 8) + k / 8];
                    float qv = static_cast<float>((word >> ((k % 8) * 4)) & 0xFu);
                    float s = metal_lm::bf16_to_fp32(q13.scales[(e * 2 * I + row) * (H / 64) + k / 64]);
                    float b = metal_lm::bf16_to_fp32(q13.biases[(e * 2 * I + row) * (H / 64) + k / 64]);
                    return qv * s + b;
                };
                float g = 0.0f, u = 0.0f;
                for (uint32_t k = 0; k < H; ++k) {
                    g += x_q[t * H + k] * deq(2 * i, k);
                    u += x_q[t * H + k] * deq(2 * i + 1, k);
                }
                CHECK(std::fabs(got_qact[(t * Ktop + j) * I + i] - situ_glu_ref(g, u, 4.0f, 25.0f)) < 0.05f);
            }
        }
    }

    // Q8_G64 GEMV to F32
    auto q8 = quantize_affine(rw, E, H, 8u, 64u);
    auto q8w = dev.create_buffer(q8.q.size() * 4); std::memcpy(q8w.data(), q8.q.data(), q8.q.size() * 4);
    auto q8s = dev.create_buffer(q8.scales.size() * 2); std::memcpy(q8s.data(), q8.scales.data(), q8.scales.size() * 2);
    auto q8b = dev.create_buffer(q8.biases.size() * 2); std::memcpy(q8b.data(), q8.biases.data(), q8.biases.size() * 2);
    auto dummy = dev.create_buffer(16);
    auto q8y = dev.create_buffer(E * 4);
    auto& p_q8 = shaders.get_pipeline("quant.metal", "qlinear_gemv_q8_bf16_to_f32");
    run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
        enc.set_pipeline(p_q8);
        enc.set_buffer(0, q8w); enc.set_buffer(1, q8s); enc.set_buffer(2, q8b);
        enc.set_buffer(3, x_buf); enc.set_buffer(4, dummy); enc.set_buffer(5, q8y);
        enc.set_value(6, QuantGemvParams{E, H, 64u, 0u});
        enc.dispatch_threadgroups({1, 1, 1}, {32, 4, 1});
    });
    for (uint32_t e = 0; e < E; ++e) {
        float ref = 0.0f;
        for (uint32_t k = 0; k < H; ++k) ref += x_q[k] * rw[e * H + k];
        CHECK(std::fabs(q8y.data_as<const float>()[e] - ref) < 0.05f);
    }
    std::printf("PASS test_moe_and_router\n");
}

// ----------------------------------------------------------------------------
// 2. sconv static & dynamic chunking parity
// ----------------------------------------------------------------------------
void test_sconv(metal_lm::metal::Device& dev, metal_lm::metal::ShaderRegistry& shaders) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const uint32_t T = 6, C = 16, K = 4, Hkv = 2, D = 8;
    std::vector<float> x(T * C), w_stat(C * K), w_dyn_s(K * C), dw(T * Hkv * K);
    for (auto& v : x) v = dist(rng);
    for (auto& v : w_stat) v = dist(rng);
    for (auto& v : w_dyn_s) v = dist(rng);
    for (auto& v : dw) v = dist(rng) * 0.2f;

    auto x_full = dev.create_buffer(T * C * 2); fill_bf16(x_full, x);
    auto ws_buf = dev.create_buffer(C * K * 2); fill_bf16(ws_buf, w_stat);
    auto st_full = dev.create_buffer((K - 1) * C * 4); std::memset(st_full.data(), 0, st_full.size());
    auto out_full = dev.create_buffer(T * C * 2);

    auto& p_stat = shaders.get_pipeline("inkling2.metal", "inkling2_sconv_static_bf16");
    run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
        enc.set_pipeline(p_stat);
        enc.set_buffer(0, x_full); enc.set_buffer(1, ws_buf); enc.set_buffer(2, st_full); enc.set_buffer(3, out_full);
        enc.set_value(4, Inkling2SconvParams{T, C, K, 1.0f / std::sqrt(5.0f), 0, 0});
        enc.dispatch_threads({C, 1, 1}, {C, 1, 1});
    });
    auto got_full = read_bf16(out_full, T * C);

    // Chunked: 3 + 2 + 1
    auto st_chk = dev.create_buffer((K - 1) * C * 4); std::memset(st_chk.data(), 0, st_chk.size());
    std::vector<float> got_chk;
    for (auto [off, len] : std::vector<std::pair<uint32_t, uint32_t>>{{0, 3}, {3, 2}, {5, 1}}) {
        auto xb = dev.create_buffer(len * C * 2);
        fill_bf16(xb, std::vector<float>(x.begin() + off * C, x.begin() + (off + len) * C));
        auto ob = dev.create_buffer(len * C * 2);
        run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
            enc.set_pipeline(p_stat);
            enc.set_buffer(0, xb); enc.set_buffer(1, ws_buf); enc.set_buffer(2, st_chk); enc.set_buffer(3, ob);
            enc.set_value(4, Inkling2SconvParams{len, C, K, 1.0f / std::sqrt(5.0f), 0, 0});
            enc.dispatch_threads({C, 1, 1}, {C, 1, 1});
        });
        auto v = read_bf16(ob, len * C);
        got_chk.insert(got_chk.end(), v.begin(), v.end());
    }
    CHECK(max_abs_diff(got_full, got_chk) < 1e-4f);

    // Dynamic sconv chunking parity
    auto wd_buf = dev.create_buffer(K * C * 2); fill_bf16(wd_buf, w_dyn_s);
    auto dw_buf = dev.create_buffer(dw.size() * 2); fill_bf16(dw_buf, dw);
    std::memset(st_full.data(), 0, st_full.size());
    auto& p_dyn = shaders.get_pipeline("inkling2.metal", "inkling2_sconv_dynamic_bf16");
    run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
        enc.set_pipeline(p_dyn);
        enc.set_buffer(0, x_full); enc.set_buffer(1, wd_buf); enc.set_buffer(2, dw_buf);
        enc.set_buffer(3, st_full); enc.set_buffer(4, out_full);
        enc.set_value(5, Inkling2SconvParams{T, C, K, 1.0f / 3.0f, Hkv, D});
        enc.dispatch_threads({C, 1, 1}, {C, 1, 1});
    });
    auto got_dfull = read_bf16(out_full, T * C);
    std::memset(st_chk.data(), 0, st_chk.size());
    std::vector<float> got_dchk;
    for (auto [off, len] : std::vector<std::pair<uint32_t, uint32_t>>{{0, 2}, {2, 3}, {5, 1}}) {
        auto xb = dev.create_buffer(len * C * 2);
        fill_bf16(xb, std::vector<float>(x.begin() + off * C, x.begin() + (off + len) * C));
        auto db = dev.create_buffer(len * Hkv * K * 2);
        fill_bf16(db, std::vector<float>(dw.begin() + off * Hkv * K, dw.begin() + (off + len) * Hkv * K));
        auto ob = dev.create_buffer(len * C * 2);
        run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
            enc.set_pipeline(p_dyn);
            enc.set_buffer(0, xb); enc.set_buffer(1, wd_buf); enc.set_buffer(2, db);
            enc.set_buffer(3, st_chk); enc.set_buffer(4, ob);
            enc.set_value(5, Inkling2SconvParams{len, C, K, 1.0f / 3.0f, Hkv, D});
            enc.dispatch_threads({C, 1, 1}, {C, 1, 1});
        });
        auto v = read_bf16(ob, len * C);
        got_dchk.insert(got_dchk.end(), v.begin(), v.end());
    }
    CHECK(max_abs_diff(got_dfull, got_dchk) < 1e-4f);
    std::printf("PASS test_sconv\n");
}

// ----------------------------------------------------------------------------
// 3. LogScale + L2-clip + V-RMSNorm + attn_res + MessageGate
// ----------------------------------------------------------------------------
void test_norms_attnres_msggate(metal_lm::metal::Device& dev, metal_lm::metal::ShaderRegistry& shaders) {
    const uint32_t H = 16, D = 16, pos = 16383; // (pos+1)/8192 = 2.0 -> tau = 1 + 0.1*ln(2)
    std::vector<float> q(D, 2.0f), sc(D, 1.0f);
    auto qb = dev.create_buffer(D * 2); fill_bf16(qb, q);
    auto sb = dev.create_buffer(D * 2); fill_bf16(sb, sc);
    auto& p_qk = shaders.get_pipeline("inkling2.metal", "inkling2_qk_norm_logscale_bf16");
    run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
        enc.set_pipeline(p_qk);
        enc.set_buffer(0, qb); enc.set_buffer(1, sb);
        enc.set_value(2, Inkling2HeadNormParams{1, 1, D, pos, 4.0f, 1e-6f, 1u, 0.1f, 8192.0f});
        enc.dispatch_threadgroups({1, 1, 1}, {32, 1, 1});
    });
    // ||q|| = sqrt(16*4)=8 > 4 -> clipped to norm 4 (each 1.0), then * tau
    const float tau = 1.0f + 0.1f * std::log(2.0f);
    for (float v : read_bf16(qb, D)) CHECK(std::fabs(v - tau) < 0.02f);

    // attn_res: M=2 blocks, Q=3 queries
    const uint32_t T = 2, M = 2, Q = 3;
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> bs(M * T * H), part(T * H), qry(Q * H);
    for (auto& v : bs) v = dist(rng);
    for (auto& v : part) v = dist(rng);
    for (auto& v : qry) v = dist(rng);
    auto bsb = dev.create_buffer(bs.size() * 2); fill_bf16(bsb, bs);
    auto ptb = dev.create_buffer(part.size() * 2); fill_bf16(ptb, part);
    auto qrb = dev.create_buffer(qry.size() * 4); std::memcpy(qrb.data(), qry.data(), qry.size() * 4);
    auto aob = dev.create_buffer(Q * T * H * 2);
    auto& p_ar = shaders.get_pipeline("inkling2.metal", "inkling2_attn_res_bf16");
    run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
        enc.set_pipeline(p_ar);
        enc.set_buffer(0, bsb); enc.set_buffer(1, ptb); enc.set_buffer(2, qrb); enc.set_buffer(3, aob);
        enc.set_value(4, Inkling2AttnResParams{T, H, M, Q, 1e-6f, 1.0f / std::sqrt(static_cast<float>(H))});
        enc.dispatch_threadgroups({T, 1, 1}, {256, 1, 1});
    });
    auto got_ar = read_bf16(aob, Q * T * H);
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<std::vector<float>> normed(M + 1, std::vector<float>(H));
        for (uint32_t m = 0; m <= M; ++m) {
            float ss = 0.0f;
            for (uint32_t d = 0; d < H; ++d) {
                float v = (m < M) ? metal_lm::bf16_to_fp32(metal_lm::fp32_to_bf16(bs[(m * T + t) * H + d]))
                                  : metal_lm::bf16_to_fp32(metal_lm::fp32_to_bf16(part[t * H + d]));
                normed[m][d] = v; ss += v * v;
            }
            float inv = 1.0f / std::sqrt(ss / H + 1e-6f);
            for (uint32_t d = 0; d < H; ++d) normed[m][d] *= inv;
        }
        for (uint32_t q_i = 0; q_i < Q; ++q_i) {
            std::vector<float> logits(M + 1, 0.0f);
            float mx = -1e30f;
            for (uint32_t m = 0; m <= M; ++m) {
                for (uint32_t d = 0; d < H; ++d) logits[m] += qry[q_i * H + d] * normed[m][d];
                logits[m] /= std::sqrt(static_cast<float>(H));
                mx = std::max(mx, logits[m]);
            }
            float sum = 0.0f;
            for (auto& l : logits) { l = std::exp(l - mx); sum += l; }
            for (uint32_t d = 0; d < H; ++d) {
                float acc = 0.0f;
                for (uint32_t m = 0; m <= M; ++m) acc += (logits[m] / sum) * normed[m][d];
                CHECK(std::fabs(got_ar[(q_i * T + t) * H + d] - acc) < 0.02f);
            }
        }
    }

    // MessageGate formula
    std::vector<float> h(H, 1.5f), msg(H, -2.0f), f_log(H, 0.7f), g_log(H, -0.3f);
    auto hb = dev.create_buffer(H * 2); fill_bf16(hb, h);
    auto mb = dev.create_buffer(H * 2); fill_bf16(mb, msg);
    auto fb = dev.create_buffer(H * 2); fill_bf16(fb, f_log);
    auto gb = dev.create_buffer(H * 2); fill_bf16(gb, g_log);
    auto ob = dev.create_buffer(H * 2);
    auto& p_mg = shaders.get_pipeline("inkling2.metal", "inkling2_message_gate_bf16");
    run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
        enc.set_pipeline(p_mg);
        enc.set_buffer(0, hb); enc.set_buffer(1, mb); enc.set_buffer(2, fb); enc.set_buffer(3, gb); enc.set_buffer(4, ob);
        enc.set_value(5, Inkling2ElemParams{H});
        enc.dispatch_threads({H, 1, 1}, {H, 1, 1});
    });
    const float ref_mg = (1.0f - std::tanh(0.7f)) * 1.5f + std::tanh(-0.3f) * (-2.0f);
    for (float v : read_bf16(ob, H)) CHECK(std::fabs(v - ref_mg) < 0.03f);
    std::printf("PASS test_norms_attnres_msggate\n");
}

// ----------------------------------------------------------------------------
// 4. Relative-pos-bias attention + sink + ring buffer + split decode parity
// ----------------------------------------------------------------------------
void test_attention_ring(metal_lm::metal::Device& dev, metal_lm::metal::ShaderRegistry& shaders) {
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const uint32_t Hq = 4, Hkv = 2, D = 128, win = 8, kv_cap = 12, rel_ext = 8, total = 18;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));

    auto kc = dev.create_buffer(Hkv * kv_cap * D * 2, metal_lm::metal::StorageMode::Private);
    auto vc = dev.create_buffer(Hkv * kv_cap * D * 2, metal_lm::metal::StorageMode::Private);
    auto& p_app = shaders.get_pipeline("inkling2.metal", "inkling2_kv_append_bf16");
    auto& p_attn = shaders.get_pipeline("inkling2.metal", "inkling2_attention_bf16");
    auto& p_sp = shaders.get_pipeline("inkling2.metal", "inkling2_attention_decode_split_bf16");
    auto& p_rd = shaders.get_pipeline("inkling2.metal", "inkling2_attention_decode_reduce_bf16");

    std::vector<float> all_k(total * Hkv * D), all_v(total * Hkv * D);
    for (auto& x : all_k) x = dist(rng);
    for (auto& x : all_v) x = dist(rng);
    auto kb = dev.create_buffer(all_k.size() * 2); fill_bf16(kb, all_k);
    auto vb = dev.create_buffer(all_v.size() * 2); fill_bf16(vb, all_v);

    // Append all 18 tokens (wraps ring buffer of cap 12!)
    for (uint32_t t = 0; t < total; ++t) {
        run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
            enc.set_pipeline(p_app);
            enc.set_buffer(0, kb, t * Hkv * D * 2);
            enc.set_buffer(1, vb, t * Hkv * D * 2);
            enc.set_buffer(2, kc); enc.set_buffer(3, vc);
            enc.set_value(4, Inkling2KvAppendParams{1, Hkv, D, kv_cap, t, 1u});
            enc.dispatch_threads({D, Hkv, 1}, {32, 1, 1});
        });
    }

    std::vector<float> q(Hq * D), rl(Hq * rel_ext), sk(Hq);
    for (auto& x : q) x = dist(rng);
    for (auto& x : rl) x = dist(rng) * 0.5f;
    for (auto& x : sk) x = 0.3f;
    auto qb = dev.create_buffer(q.size() * 2); fill_bf16(qb, q);
    auto rlb = dev.create_buffer(rl.size() * 4); std::memcpy(rlb.data(), rl.data(), rl.size() * 4);
    auto skb = dev.create_buffer(sk.size() * 2); fill_bf16(skb, sk);
    auto out1 = dev.create_buffer(Hq * D * 2);
    auto out2 = dev.create_buffer(Hq * D * 2);

    run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
        enc.set_pipeline(p_attn);
        enc.set_buffer(0, qb); enc.set_buffer(1, kc); enc.set_buffer(2, vc);
        enc.set_buffer(3, rlb); enc.set_buffer(4, skb); enc.set_buffer(5, out1);
        enc.set_value(6, Inkling2AttentionParams{1, Hq, Hkv, D, kv_cap, total - 1, win, 1u, rel_ext, scale});
        enc.dispatch_threadgroups({Hq, 1, 1}, {32, 1, 1});
    });

    auto po = dev.create_buffer(Hq * 4 * D * 4, metal_lm::metal::StorageMode::Private);
    auto pm = dev.create_buffer(Hq * 4 * 4, metal_lm::metal::StorageMode::Private);
    auto pl = dev.create_buffer(Hq * 4 * 4, metal_lm::metal::StorageMode::Private);
    run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
        Inkling2AttentionSplitParams sp{Hq, Hkv, D, kv_cap, total, 4, win, 1u, rel_ext, scale};
        enc.set_pipeline(p_sp);
        enc.set_buffer(0, qb); enc.set_buffer(1, kc); enc.set_buffer(2, vc); enc.set_buffer(3, rlb);
        enc.set_buffer(4, po); enc.set_buffer(5, pm); enc.set_buffer(6, pl); enc.set_value(7, sp);
        enc.dispatch_threadgroups({Hkv, 4, 1}, {32, 2, 1});
        enc.set_pipeline(p_rd);
        enc.set_buffer(0, po); enc.set_buffer(1, pm); enc.set_buffer(2, pl);
        enc.set_buffer(3, skb); enc.set_buffer(4, out2); enc.set_value(5, sp);
        enc.dispatch_threadgroups({Hq, 1, 1}, {32, 1, 1});
    });

    CHECK(max_abs_diff(read_bf16(out1, Hq * D), read_bf16(out2, Hq * D)) < 0.02f);
    std::printf("PASS test_attention_ring\n");
}

// ----------------------------------------------------------------------------
// 5. Tiny synthetic full Inkling2Model + Engine dispatch + prefill/decode parity
// ----------------------------------------------------------------------------
void write_safetensors(const std::filesystem::path& path,
                       const std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>>& tensors) {
    std::string hdr = "{";
    size_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& [name, dt, shape, data] = tensors[i];
        off = (off + 15u) & ~size_t(15u);
        size_t end = off + data.size();
        if (i > 0) hdr += ",";
        hdr += "\"" + name + "\":{\"dtype\":\"" + dt + "\",\"shape\":[";
        for (size_t s = 0; s < shape.size(); ++s) {
            if (s > 0) hdr += ",";
            hdr += std::to_string(shape[s]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr += "}";
    while ((8u + hdr.size()) % 16u != 0u) hdr.push_back(' ');

    std::ofstream f(path, std::ios::binary);
    uint64_t hlen = hdr.size();
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    size_t cur = 0;
    for (const auto& [name, dt, shape, data] : tensors) {
        (void)name; (void)dt; (void)shape;
        size_t aligned = (cur + 15u) & ~size_t(15u);
        while (cur < aligned) { char z = 0; f.write(&z, 1); ++cur; }
        f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        cur += data.size();
    }
}

void test_full_synthetic_model() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "metal_lm_test_inkling2";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    // 8 physical layers, block=2 -> full at 1,3,5,7; loop core 2..6 x 3 passes -> 16 logical slots!
    const uint32_t V = 264, UV = 260, H = 128, L = 8, Hq = 4, Hkv = 2, D = 128;
    const uint32_t d_rel = 16, rel_ext = 8, win = 8, k_sconv = 4, E = 8, I = 64, R = 64;
    const uint32_t Q_DIM = Hq * D, KV_DIM = Hkv * D, R_DIM = Hq * d_rel;

    // Write config.json
    {
        std::ofstream f(tmp / "config.json");
        f << R"({
  "model_type": "inkling2_loop",
  "architectures": ["Inkling2LoopForConditionalGeneration"],
  "metal_lm_inkling2_format": "nvfp4-q4g64-q8g64",
  "eos_token_id": 259,
  "text_config": {
    "model_type": "inkling2_loop_text",
    "vocab_size": 264,
    "unpadded_vocab_size": 260,
    "hidden_size": 128,
    "num_hidden_layers": 8,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "d_rel": 16,
    "rel_extent": 8,
    "sliding_window_size": 8,
    "sconv_kernel_size": 4,
    "n_layers_per_attn_res_block": 2,
    "n_routed_experts": 8,
    "num_experts_per_tok": 2,
    "intermediate_size": 64,
    "local_layer_ids": [0, 2, 4, 6],
    "loop_config": {"core_start": 2, "core_end": 6, "num_passes": 3, "gate_rank": 64}
  }
})";
    }

    // Minimal valid ByteLevel tokenizer.json with all 256 byte symbols + Inkling-2 chat tokens.
    {
        auto append_utf8 = [](std::string& s, uint32_t cp) {
            if (cp < 0x80u) {
                if (cp == '\\') s += "\\\\";
                else if (cp == '"') s += "\\\"";
                else s.push_back(static_cast<char>(cp));
            } else {
                s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
            }
        };
        std::vector<uint32_t> b2u(256, 0u);
        std::vector<bool> keep(256, false);
        for (uint32_t b = 33; b <= 126; ++b) keep[b] = true;
        for (uint32_t b = 161; b <= 172; ++b) keep[b] = true;
        for (uint32_t b = 174; b <= 255; ++b) keep[b] = true;
        uint32_t extra = 0;
        for (uint32_t b = 0; b < 256; ++b) b2u[b] = keep[b] ? b : (256u + extra++);

        std::ofstream f(tmp / "tokenizer.json");
        f << "{\"version\":\"1.0\",\"model\":{\"type\":\"BPE\",\"vocab\":{";
        for (uint32_t b = 0; b < 256; ++b) {
            if (b > 0) f << ",";
            std::string sym;
            append_utf8(sym, b2u[b]);
            f << "\"" << sym << "\":" << b;
        }
        f << "},\"merges\":[]},\"added_tokens\":["
          << "{\"id\":256,\"content\":\"<|message_user|>\",\"special\":true},"
          << "{\"id\":257,\"content\":\"<|content_text|>\",\"special\":true},"
          << "{\"id\":258,\"content\":\"<|end_message|>\",\"special\":true},"
          << "{\"id\":259,\"content\":\"<|content_model_end_sampling|>\",\"special\":true}"
          << "],\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false},"
          << "\"decoder\":{\"type\":\"ByteLevel\"}}";
    }

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> ts;

    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng);
        return v;
    };
    auto add_bf16 = [&](const std::string& name, std::vector<int64_t> sh, const std::vector<float>& vals) {
        std::vector<uint8_t> bytes(vals.size() * 2);
        auto* p = reinterpret_cast<uint16_t*>(bytes.data());
        for (size_t i = 0; i < vals.size(); ++i) p[i] = metal_lm::fp32_to_bf16(vals[i]);
        ts.emplace_back(name, "BF16", std::move(sh), std::move(bytes));
    };
    auto add_f32 = [&](const std::string& name, std::vector<int64_t> sh, const std::vector<float>& vals) {
        std::vector<uint8_t> bytes(vals.size() * 4);
        std::memcpy(bytes.data(), vals.data(), bytes.size());
        ts.emplace_back(name, "F32", std::move(sh), std::move(bytes));
    };
    auto add_u32 = [&](const std::string& name, std::vector<int64_t> sh, const std::vector<uint32_t>& vals) {
        std::vector<uint8_t> bytes(vals.size() * 4);
        std::memcpy(bytes.data(), vals.data(), bytes.size());
        ts.emplace_back(name, "U32", std::move(sh), std::move(bytes));
    };
    auto add_u16 = [&](const std::string& name, std::vector<int64_t> sh, const std::vector<uint16_t>& vals) {
        std::vector<uint8_t> bytes(vals.size() * 2);
        std::memcpy(bytes.data(), vals.data(), bytes.size());
        ts.emplace_back(name, "BF16", std::move(sh), std::move(bytes));
    };
    auto add_q8_ok = [&](const std::string& wname, const std::string& sb, uint32_t N, uint32_t K) {
        auto pq = quantize_affine(rand_vec(size_t(N) * K), N, K, 8u, 64u);
        add_u32(wname, {N, K / 4}, pq.q);
        add_u16(sb + ".scales", {N, K / 64}, pq.scales);
        add_u16(sb + ".biases", {N, K / 64}, pq.biases);
    };

    add_q8_ok("model.llm.embed.weight", "model.llm.embed", V, H);
    add_q8_ok("model.llm.unembed.weight", "model.llm.unembed", UV, H);
    add_bf16("model.llm.embed_norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_bf16("model.llm.norm.weight", {H}, std::vector<float>(H, 1.0f));
    add_f32("model.llm.attn_res.output_query", {H}, rand_vec(H));
    add_f32("model.llm.middle_cycle_cross_pass_queries", {2 * 4, H}, rand_vec(2 * 4 * H));
    add_f32("model.llm.middle_cycle_cross_pass_kv_queries", {2 * 4, H}, rand_vec(2 * 4 * H));

    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = "model.llm.layers." + std::to_string(l) + ".";
        const bool is_local = ((l % 2u) == 0u);
        const bool is_loop = (l >= 2u && l < 6u);
        if (l > 0u) {
            add_f32("model.llm.attn_res.attn_queries." + std::to_string(l - 1u),
                    is_local ? std::vector<int64_t>{H} : std::vector<int64_t>{3, H},
                    rand_vec((is_local ? 1u : 3u) * H));
        }
        add_f32("model.llm.attn_res.mlp_queries." + std::to_string(l), {H}, rand_vec(H));
        add_bf16(p + "mlp_norm.weight", {H}, std::vector<float>(H, 1.0f));
        if (is_local) {
            add_bf16(p + "attn_norm.weight", {H}, std::vector<float>(H, 1.0f));
            add_bf16(p + "attn.k_sconv.weight", {KV_DIM, 1, k_sconv}, rand_vec(KV_DIM * k_sconv));
            add_bf16(p + "attn.v_sconv.weight", {KV_DIM, 1, k_sconv}, rand_vec(KV_DIM * k_sconv));
        } else {
            add_bf16(p + "q_input_norm.weight", {H}, std::vector<float>(H, 1.0f));
            add_bf16(p + "k_input_norm.weight", {H}, std::vector<float>(H, 1.0f));
            add_bf16(p + "v_input_norm.weight", {H}, std::vector<float>(H, 1.0f));
            add_bf16(p + "attn.k_sconv.static_w", {k_sconv, KV_DIM}, rand_vec(k_sconv * KV_DIM));
            add_bf16(p + "attn.k_sconv.weight_proj", {Hkv * k_sconv, H}, rand_vec(Hkv * k_sconv * H));
            add_bf16(p + "attn.v_sconv.static_w", {k_sconv, KV_DIM}, rand_vec(k_sconv * KV_DIM));
            add_bf16(p + "attn.v_sconv.weight_proj", {Hkv * k_sconv, H}, rand_vec(Hkv * k_sconv * H));
        }
        add_bf16(p + "attn_sconv.weight", {H, 1, k_sconv}, rand_vec(H * k_sconv));
        add_bf16(p + "mlp_sconv.weight", {H, 1, k_sconv}, rand_vec(H * k_sconv));

        add_q8_ok(p + "attn.wq_du.weight", p + "attn.wq_du", Q_DIM, H);
        add_q8_ok(p + "attn.wk_dv.weight", p + "attn.wk_dv", KV_DIM, H);
        add_q8_ok(p + "attn.wv_dv.weight", p + "attn.wv_dv", KV_DIM, H);
        add_q8_ok(p + "attn.wo_ud.weight", p + "attn.wo_ud", H, Q_DIM);
        add_q8_ok(p + "attn.gate_attn.weight", p + "attn.gate_attn", Q_DIM, H);
        add_q8_ok(p + "attn.wr_du.weight", p + "attn.wr_du", R_DIM, H);
        add_bf16(p + "attn.attn_sink_proj.weight", {Hq, H}, rand_vec(Hq * H));
        add_bf16(p + "attn.rel_logits_proj.proj", {d_rel, rel_ext}, rand_vec(d_rel * rel_ext));
        add_bf16(p + "attn.q_l2_clip.scale", {Hq, D}, std::vector<float>(Hq * D, 1.0f));
        add_bf16(p + "attn.rel_l2_clip.scale", {Hq, d_rel}, std::vector<float>(Hq * d_rel, 1.0f));

        if (is_loop) {
            for (const char* cn : {"attn", "k", "v", "mlp"}) {
                std::string cp = p + "controllers." + cn + ".";
                add_q8_ok(cp + "down_weight", cp + "down_weight", R, 2 * H);
                add_q8_ok(cp + "forget_weight", cp + "forget_weight", H, R);
                add_q8_ok(cp + "gain_weight", cp + "gain_weight", H, R);
            }
        }

        add_bf16(p + "mlp.gate.weight", {E, H}, rand_vec(E * H));
        add_f32(p + "mlp.gate.bias", {E}, rand_vec(E));
        if (l < 6u) {
            auto n13 = pack_nvfp4(rand_vec(E * 2 * I * H), E, 2 * I, H);
            auto n2 = pack_nvfp4(rand_vec(E * H * I), E, H, I);
            ts.emplace_back(p + "mlp.experts.w13_weight", "U8", std::vector<int64_t>{E, 2 * I, H / 2}, n13.w);
            ts.emplace_back(p + "mlp.experts.w13_weight_scale", "F8_E4M3", std::vector<int64_t>{E, 2 * I, H / 16}, n13.s);
            add_f32(p + "mlp.experts.w13_weight_amax", {E}, n13.amax);
            add_f32(p + "mlp.experts.w13_weight_outer_scale_denominator", {1}, n13.outer_denom);
            ts.emplace_back(p + "mlp.experts.w2_weight", "U8", std::vector<int64_t>{E, H, I / 2}, n2.w);
            ts.emplace_back(p + "mlp.experts.w2_weight_scale", "F8_E4M3", std::vector<int64_t>{E, H, I / 16}, n2.s);
            add_f32(p + "mlp.experts.w2_weight_amax", {E}, n2.amax);
            add_f32(p + "mlp.experts.w2_weight_outer_scale_denominator", {1}, n2.outer_denom);
        } else {
            auto q13 = quantize_affine(rand_vec(E * 2 * I * H), E * 2 * I, H, 4u, 64u);
            auto q2 = quantize_affine(rand_vec(E * H * I), E * H, I, 4u, 64u);
            add_u32(p + "mlp.experts.w13_weight", {E, 2 * I, H / 8}, q13.q);
            add_u16(p + "mlp.experts.w13_weight.scales", {E, 2 * I, H / 64}, q13.scales);
            add_u16(p + "mlp.experts.w13_weight.biases", {E, 2 * I, H / 64}, q13.biases);
            add_u32(p + "mlp.experts.w2_weight", {E, H, I / 8}, q2.q);
            add_u16(p + "mlp.experts.w2_weight.scales", {E, H, I / 64}, q2.scales);
            add_u16(p + "mlp.experts.w2_weight.biases", {E, H, I / 64}, q2.biases);
        }
    }

    write_safetensors(tmp / "model.safetensors", ts);

    auto engine = metal_lm::Engine::load(tmp);
    CHECK(engine->is_inkling2());
    CHECK(engine->info().chat_template == metal_lm::ChatTemplate::Inkling2);
    CHECK(engine->info().vocab_size == UV);
    CHECK(engine->inkling2_model().config().num_logical_layers() == 16u);

    auto& mdl = engine->inkling2_model();
    auto c1 = mdl.create_cache(32);
    auto c2 = mdl.create_cache(32);
    CHECK(c1.num_slots() == 16u);
    {
        auto cring = mdl.create_cache(300);
        CHECK(cring.slot_is_ring(0u));
        CHECK(cring.slot_capacity(0u) == win + 256u);
        CHECK(!cring.slot_is_ring(1u));
        CHECK(cring.slot_capacity(1u) == 300u);
    }

    // Full prefill vs chunked prefill + 1-token decode parity
    std::vector<uint32_t> toks = {0, 1, 2, 1, 0, 2, 1};
    mdl.forward(toks, c1);
    std::vector<float> logits_full(mdl.logits().begin(), mdl.logits().end());
    CHECK(logits_full.size() == UV);
    for (float v : logits_full) CHECK(std::isfinite(v) && std::fabs(v) <= 30.001f);

    mdl.forward(std::span<const uint32_t>(toks.data(), 4), c2);
    mdl.forward_token(toks[4], c2);
    mdl.forward_token(toks[5], c2);
    mdl.forward_token(toks[6], c2);
    std::vector<float> logits_dec(mdl.logits().begin(), mdl.logits().end());
    const float diff = max_abs_diff(logits_full, logits_dec);
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < logits_full.size(); ++i) {
        dot += double(logits_full[i]) * double(logits_dec[i]);
        na += double(logits_full[i]) * double(logits_full[i]);
        nb += double(logits_dec[i]) * double(logits_dec[i]);
    }
    const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("  full vs prefill+decode: max_abs_diff=%.6f cos_sim=%.6f\n", diff, cos_sim);

    // Also test 4+3 chunked prefill vs 7 single-pass prefill
    auto c3 = mdl.create_cache(32);
    mdl.forward(std::span<const uint32_t>(toks.data(), 4), c3);
    mdl.forward(std::span<const uint32_t>(toks.data() + 4, 3), c3);
    std::vector<float> logits_chk(mdl.logits().begin(), mdl.logits().end());
    const float diff_chk = max_abs_diff(logits_full, logits_chk);
    std::printf("  full vs 4+3 chunked:    max_abs_diff=%.6f\n", diff_chk);
    CHECK(cos_sim > 0.99);
    CHECK(diff < 0.5f);

    // Session generation smoke test
    auto sess = engine->create_session(32);
    metal_lm::GenerationOptions gopt;
    gopt.max_tokens = 4;
    gopt.sampling.temperature = 0.0f;
    auto st = sess->generate_tokens(toks, gopt);
    CHECK(st.prompt_tokens == toks.size());
    CHECK(st.generated_tokens <= 4u);

    fs::remove_all(tmp);
    std::printf("PASS test_full_synthetic_model\n");
}

// ----------------------------------------------------------------------------
// 6. Phase 3 Vision: preprocessing, ViT kernels, splice-after-embed_norm
// ----------------------------------------------------------------------------
void test_vision_kernels_and_preprocess(metal_lm::metal::Device& dev,
                                        metal_lm::metal::ShaderRegistry& shaders) {
    // 1. Preprocessing: non-multiple-of-40 (50x30) right/bottom -1.0 fill pad
    metal_lm::Inkling2VisionConfig vc;
    const uint32_t W = 50, H_img = 30;
    std::vector<uint8_t> rgb(W * H_img * 3, 255u); // all white (maps to +1.0)
    metal_lm::ImageInput raw_in;
    raw_in.data = rgb.data();
    raw_in.data_len = rgb.size();
    raw_in.width = W;
    raw_in.height = H_img;
    auto pre = metal_lm::Inkling2Model::preprocess_image(raw_in, vc);
    CHECK(pre.rows == 1u && pre.cols == 2u); // ceil(30/40)=1, ceil(50/40)=2
    CHECK(pre.num_image_tokens() == 2u);
    CHECK(pre.num_patches() == 8u);
    const float expected_pad = (-1.0f / 255.0f - 0.5f) / 0.5f;
    // Tile 0 (col 0, in_row 0, in_col 0) pixel (0,0) = white (+1.0)
    CHECK(std::fabs(metal_lm::bf16_to_fp32(pre.patches_bf16[0]) - 1.0f) < 0.01f);
    // Tile 1 (col 1, in_row 1, in_col 1 => y in [20,40), x in [60,80)) is pure padding
    const size_t pad_patch = 7u;
    CHECK(std::fabs(metal_lm::bf16_to_fp32(pre.patches_bf16[pad_patch * 1200u]) - expected_pad) < 0.01f);
    // Bottom padding inside tile 0, in_row 1 (y=35 >= 30, x=0 < 50)
    const size_t bot_patch = 2u;
    CHECK(std::fabs(metal_lm::bf16_to_fp32(pre.patches_bf16[bot_patch * 1200u + 15u * 20u * 3u]) - expected_pad) < 0.01f);

    // Also verify ImageIO PNG decode + 8x8 alpha checkerboard if test asset exists
    const std::filesystem::path alpha_png =
        "/Users/jacobogle/Development/inkling-2-mini-silicon/test_images/alpha_80x80.png";
    if (std::filesystem::exists(alpha_png)) {
        metal_lm::ImageInput ai;
        ai.path = alpha_png.string();
        auto apre = metal_lm::Inkling2Model::preprocess_image(ai, vc);
        CHECK(apre.rows == 2u && apre.cols == 2u);
        for (uint16_t v : apre.patches_bf16) {
            CHECK(std::isfinite(metal_lm::bf16_to_fp32(v)));
        }
    }

    // 2. Exact erf GELU vs std::erff
    {
        const uint32_t N = 257;
        std::vector<float> x(N);
        for (uint32_t i = 0; i < N; ++i) x[i] = -8.0f + 16.0f * (static_cast<float>(i) / (N - 1));
        auto xb = dev.create_buffer(N * 2); fill_bf16(xb, x);
        auto& p = shaders.get_pipeline("inkling2.metal", "inkling2_exact_gelu_bf16");
        run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
            enc.set_pipeline(p);
            enc.set_buffer(0, xb, 0);
            enc.set_buffer(1, xb, 0);
            enc.set_value(2, Inkling2ElemParams{N});
            enc.dispatch_threads({N, 1, 1}, {256, 1, 1});
        });
        auto got = read_bf16(xb, N);
        for (uint32_t i = 0; i < N; ++i) {
            float xq = metal_lm::bf16_to_fp32(metal_lm::fp32_to_bf16(x[i]));
            float ref = 0.5f * xq * (1.0f + std::erff(xq * static_cast<float>(M_SQRT1_2)));
            CHECK(std::fabs(got[i] - ref) < 0.05f);
        }
    }

    // 3. LayerNorm (eps=1e-5) + LayerScale add
    {
        const uint32_t R = 3, D = 64;
        std::mt19937 rng(77);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        std::vector<float> x(R * D), w(D), b(D), y(R * D), g(D);
        for (auto& v : x) v = dist(rng);
        for (auto& v : w) v = dist(rng);
        for (auto& v : b) v = dist(rng);
        for (auto& v : y) v = dist(rng);
        for (auto& v : g) v = dist(rng);
        auto xb = dev.create_buffer(R * D * 2); fill_bf16(xb, x);
        auto wb = dev.create_buffer(D * 2); fill_bf16(wb, w);
        auto bb = dev.create_buffer(D * 2); fill_bf16(bb, b);
        auto ob = dev.create_buffer(R * D * 2);
        auto& p_ln = shaders.get_pipeline("inkling2.metal", "inkling2_layernorm_bf16");
        run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
            enc.set_pipeline(p_ln);
            enc.set_buffer(0, xb, 0); enc.set_buffer(1, wb, 0); enc.set_buffer(2, bb, 0);
            enc.set_buffer(3, ob, 0);
            enc.set_value(4, Inkling2LayerNormParams{R, D, 1e-5f});
            enc.dispatch_threadgroups({R, 1, 1}, {256, 1, 1});
        });
        auto got_ln = read_bf16(ob, R * D);
        auto xq = read_bf16(xb, R * D), wq = read_bf16(wb, D), bq = read_bf16(bb, D);
        for (uint32_t r = 0; r < R; ++r) {
            float m = 0.0f, v = 0.0f;
            for (uint32_t d = 0; d < D; ++d) m += xq[r * D + d];
            m /= D;
            for (uint32_t d = 0; d < D; ++d) { float z = xq[r * D + d] - m; v += z * z; }
            float inv = 1.0f / std::sqrt(v / D + 1e-5f);
            for (uint32_t d = 0; d < D; ++d) {
                float ref = (xq[r * D + d] - m) * inv * wq[d] + bq[d];
                CHECK(std::fabs(got_ln[r * D + d] - ref) < 0.03f);
            }
        }
        auto yb = dev.create_buffer(R * D * 2); fill_bf16(yb, y);
        auto gb = dev.create_buffer(D * 2); fill_bf16(gb, g);
        auto& p_ls = shaders.get_pipeline("inkling2.metal", "inkling2_layerscale_add_bf16");
        run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
            enc.set_pipeline(p_ls);
            enc.set_buffer(0, xb, 0); enc.set_buffer(1, yb, 0); enc.set_buffer(2, gb, 0);
            enc.set_buffer(3, ob, 0);
            enc.set_value(4, Inkling2LayerScaleParams{R, D});
            enc.dispatch_threads({D, R, 1}, {D, 1, 1});
        });
        auto got_ls = read_bf16(ob, R * D);
        auto yq = read_bf16(yb, R * D), gq = read_bf16(gb, D);
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t d = 0; d < D; ++d) {
                CHECK(std::fabs(got_ls[r * D + d] - (xq[r * D + d] + gq[d] * yq[r * D + d])) < 0.04f);
            }
        }
    }

    // 4. Splice vision (exact bit-for-bit replacement of idx >= 0 rows only)
    {
        const uint32_t T = 5, D = 32, NV = 2;
        std::vector<float> h(T * D, 1.0f), vis(NV * D);
        for (uint32_t i = 0; i < NV * D; ++i) vis[i] = 10.0f + static_cast<float>(i) * 0.1f;
        std::vector<int32_t> ridx = {-1, 0, -1, 1, -1};
        auto hb = dev.create_buffer(T * D * 2); fill_bf16(hb, h);
        auto vb = dev.create_buffer(NV * D * 2); fill_bf16(vb, vis);
        auto ib = dev.create_buffer(T * 4); std::memcpy(ib.data(), ridx.data(), T * 4);
        auto& p_sp = shaders.get_pipeline("inkling2.metal", "inkling2_splice_vision_bf16");
        run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
            enc.set_pipeline(p_sp);
            enc.set_buffer(0, hb, 0); enc.set_buffer(1, vb, 0); enc.set_buffer(2, ib, 0);
            enc.set_value(3, Inkling2SpliceParams{T, D});
            enc.dispatch_threads({D, T, 1}, {D, 1, 1});
        });
        auto got = read_bf16(hb, T * D);
        auto vq = read_bf16(vb, NV * D);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < D; ++d) {
                float ref = (ridx[t] >= 0) ? vq[size_t(ridx[t]) * D + d] : 1.0f;
                CHECK(got[t * D + d] == ref);
            }
        }
    }

    // 5. ViT merge concat (drops CLS, packs 4 patches per token)
    {
        const uint32_t N = 2, D = 16, S = 1 + 4 * N;
        std::vector<float> x(S * D);
        for (uint32_t s = 0; s < S; ++s)
            for (uint32_t d = 0; d < D; ++d) x[s * D + d] = static_cast<float>(s * 100 + d);
        auto xb = dev.create_buffer(S * D * 2); fill_bf16(xb, x);
        auto ob = dev.create_buffer(N * 4 * D * 2);
        auto& p_mg = shaders.get_pipeline("inkling2.metal", "inkling2_vit_merge_concat_bf16");
        run_cb(dev, [&](metal_lm::metal::ComputeEncoder& enc) {
            enc.set_pipeline(p_mg);
            enc.set_buffer(0, xb, 0); enc.set_buffer(1, ob, 0);
            enc.set_value(2, Inkling2VitMergeParams{N, D});
            enc.dispatch_threads({D, 4 * N, 1}, {D, 1, 1});
        });
        auto got = read_bf16(ob, N * 4 * D);
        auto xq = read_bf16(xb, S * D);
        for (uint32_t i = 0; i < N * 4 * D; ++i) {
            CHECK(got[i] == xq[D + i]);
        }
    }

    std::printf("PASS test_vision_kernels_and_preprocess\n");
}

} // namespace

int main() {
    auto dev = metal_lm::metal::Device::create_default();
    metal_lm::metal::ShaderRegistry shaders(*dev);
    test_moe_and_router(*dev, shaders);
    test_sconv(*dev, shaders);
    test_norms_attnres_msggate(*dev, shaders);
    test_attention_ring(*dev, shaders);
    test_full_synthetic_model();
    test_vision_kernels_and_preprocess(*dev, shaders);
    std::printf("ALL INKLING2 TESTS PASSED\n");
    return 0;
}
