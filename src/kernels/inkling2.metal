// Inkling-2-Mini (inkling2_loop) Metal Compute Kernels
// Auto-prepended with common.metal and compiled with fast_math=true by ShaderRegistry.
// All activations are bfloat (BF16) with FP32 accumulation.
//
// Quantization layout:
//   - L0-19 routed experts : native NVFP4 (U8 packed E2M1 low=even/high=odd,
//                            F8_E4M3 block scale per 16 along K, F32 amax[E],
//                            F32 outer_scale_denom[1]; w13 row-interleaved 0::2=gate, 1::2=up).
//   - L20-23 routed experts: metal-lm affine Q4_G64 (U32 packed 8x4-bit LE,
//                            BF16 scales/biases per group along K; w13 row-interleaved).
//   - Large 2D dense projs : reuse qembedding_q8_bf16 / qlinear_gemv_q8_bf16 /
//                            qlinear_gemv_q8_bf16_to_f32 / qlinear_gemm_q8_bf16 from quant.metal.

// ============================================================================
// Parameter Structs (all 4-byte aligned uint/float fields — zero padding surprises)
// ============================================================================

struct Inkling2Nvfp4MoeParams {
    uint  seq_len;
    uint  out_dim;       // I (=1152) for w13_situ; H (=2304) for w2
    uint  in_dim;        // K: H (=2304) for w13_situ; I (=1152) for w2 (multiple of 16)
    uint  top_k;         // 8
    float gate_softcap;  // 4.0 (w13_situ only)
    float up_softcap;    // 25.0 (w13_situ only)
};

struct Inkling2Q4MoeParams {
    uint  seq_len;
    uint  out_dim;       // I (=1152) for w13_situ; H (=2304) for w2
    uint  in_dim;        // K: H (=2304) for w13_situ; I (=1152) for w2 (multiple of group_size)
    uint  group_size;    // 64 (supports 32, 64, 128)
    uint  top_k;         // 8
    float gate_softcap;  // 4.0 (w13_situ only)
    float up_softcap;    // 25.0 (w13_situ only)
};

struct Inkling2MoeRouterParams {
    uint  seq_len;
    uint  num_experts;   // 128
    uint  top_k;         // 8 (supports <= 16)
    float route_scale;   // 8.0
};

struct Inkling2MoeRouterLinearParams {
    uint  seq_len;
    uint  hidden_size;   // 2304
    uint  num_experts;   // 128
    uint  top_k;         // 8 (supports <= 16)
    float route_scale;   // 8.0
};

struct Inkling2MoeReduceParams {
    uint seq_len;
    uint hidden_size;
    uint top_k;
};

struct Inkling2SconvParams {
    uint  seq_len;       // T (>= 1)
    uint  channels;      // C (1024 for k/v, 2304 for attn/mlp)
    uint  kernel_size;   // 4 (supports 1..8)
    float inv_scale;     // 1/sqrt(5) for static k=4; 1/3 for dynamic k=4
    uint  num_heads;     // 8 for dynamic (ignored for static)
    uint  head_dim;      // 128 for dynamic (ignored for static)
};

struct Inkling2HeadNormParams {
    uint  seq_len;
    uint  num_heads;
    uint  head_dim;       // 128 for Q/K/V, 16 for rel_states
    uint  pos_offset;     // 0-indexed starting position for LogScale
    float threshold;      // 16*sqrt(2)=22.627416997969522 for Q/K; 8.0 for rel_states
    float eps;            // 1e-6
    uint  apply_logscale; // 1 on full-attn layers (5,11,17,23) for Q and rel_states; 0 otherwise
    float log_alpha;      // 0.1
    float log_n_floor;    // 8192.0
};

struct Inkling2RelLogitsParams {
    uint seq_len;
    uint num_q_heads;    // 24
    uint d_rel;          // 16
    uint rel_extent;     // 1024
};

struct Inkling2KvAppendParams {
    uint seq_len;
    uint num_kv_heads;   // 8
    uint head_dim;       // 128
    uint kv_cap;         // ring capacity (e.g. 1024 or 1536) for local; max_seq_len for full
    uint pos_offset;
    uint is_ring;        // 1 = slot = pos % kv_cap; 0 = slot = pos
};

struct Inkling2AttentionParams {
    uint  seq_len;
    uint  num_q_heads;   // 24
    uint  num_kv_heads;  // 8
    uint  head_dim;      // 128
    uint  kv_cap;        // ring capacity for local; max_seq_len for full
    uint  pos_offset;
    uint  window_size;   // 1024 for sliding; 0 for full causal
    uint  is_ring;       // 1 = slot = k_pos % kv_cap; 0 = slot = k_pos
    uint  rel_extent;    // 1024 (0 disables rel bias)
    float scale;         // 1/sqrt(128) = 0.08838834764831845
};

struct Inkling2AttentionSplitParams {
    uint  num_q_heads;   // 24
    uint  num_kv_heads;  // 8
    uint  head_dim;      // 128
    uint  kv_cap;
    uint  kv_len;        // pos_offset + 1 (decode T == 1)
    uint  num_splits;
    uint  window_size;   // 1024 for sliding; 0 for full causal
    uint  is_ring;
    uint  rel_extent;    // 1024 (0 disables rel bias)
    float scale;         // 1/sqrt(128)
};

struct Inkling2AttnResParams {
    uint  seq_len;
    uint  hidden_size;   // 2304
    uint  num_blocks;    // M (0..15; total states S = M + 1 <= 16)
    uint  num_queries;   // 1 (sliding/mlp/final), 3 (full q/k/v), 4 (message q/k/v/mlp)
    float eps;           // 1e-6
    float scale;         // 1/sqrt(hidden_size)
};

struct Inkling2RmsNormParams {
    uint  rows;
    uint  hidden_size;
    float eps;
};

struct Inkling2ElemParams {
    uint n;
};

struct Inkling2SoftcapParams {
    uint  n;
    float cap;           // 30.0 for final logits
};

// ============================================================================
// Fast-Math-Safe Inline Helpers & Quantization Decoders
// ============================================================================

inline float ink_tanh(float x) {
    // Under fast_math=true, tanh(x) may lower to exp(2x), overflowing to NaN for |x| >= ~44.
    // Clamp saturation threshold at +/-10 (|tanh(10) - 1| = 4.1e-9 < fp32 eps).
    if (x >= 10.0f) return 1.0f;
    if (x <= -10.0f) return -1.0f;
    return tanh(x);
}

inline float ink_sigmoid(float x) {
    // exp() is always called on [-80, 0], so output stays in [0, 1] and never overflows.
    if (x >= 0.0f) {
        const float z = exp(-min(x, 80.0f));
        return 1.0f / (1.0f + z);
    } else {
        const float z = exp(max(x, -80.0f));
        return z / (1.0f + z);
    }
}

inline float ink_situ_glu(float g, float u, float gate_cap, float up_cap) {
    // SiTU reads uncapped g in sigmoid, softcapped g in linear factor.
    const float g_lin = (gate_cap > 0.0f) ? (gate_cap * ink_tanh(g / gate_cap)) : g;
    const float situ  = g_lin * ink_sigmoid(g);
    const float u_cap = (up_cap > 0.0f) ? (up_cap * ink_tanh(u / up_cap)) : u;
    return situ * u_cap;
}

inline float ink_softcap(float x, float cap) {
    return (cap > 0.0f) ? (cap * ink_tanh(x / cap)) : x;
}

inline float ink_safe_exp_neg(float delta) {
    // delta is expected <= 0 (score - m).
    return exp(max(delta, -88.0f));
}

inline uint ink_kv_slot(uint k_pos, uint kv_cap, uint is_ring, bool cap_pow2, uint cap_mask) {
    if (is_ring == 0u) return k_pos;
    return cap_pow2 ? (k_pos & cap_mask) : (k_pos % kv_cap);
}

// E2M1 FP4 decode LUT: index 0..15
constant float kInkE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Bit-exact float8_e4m3fn (U8) -> IEEE float32
inline float ink_f8_e4m3_to_f32(uchar bits) {
    const uint s = (uint(bits) & 0x80u) << 24u;
    const uint e = (uint(bits) >> 3u) & 0xFu;
    const uint m = uint(bits) & 0x7u;
    if (e == 0u) {
        // Subnormal: (-1)^s * m * 2^-9 (0.001953125 = exact 2^-9)
        const float v = float(m) * 0.001953125f;
        return (s != 0u) ? -v : v;
    }
    if (e == 15u && m == 7u) {
        return as_type<float>(s | 0x7FC00000u);
    }
    const uint f = s | ((e + 120u) << 23u) | (m << 20u);
    return as_type<float>(f);
}

// Dot product of 16 NVFP4 weights (8 bytes = uint2, low nibble=even, high=odd)
// with 16 FP32 activations, multiplied by the block's decoded F8_E4M3 scale.
inline float ink_nvfp4_dot16(uint2 wp, float4 x0, float4 x1, float4 x2, float4 x3, float block_scale) {
    const uint w0 = wp.x;
    const uint w1 = wp.y;
    const float4 q0 = float4(kInkE2M1[w0 & 0xFu],
                             kInkE2M1[(w0 >> 4u) & 0xFu],
                             kInkE2M1[(w0 >> 8u) & 0xFu],
                             kInkE2M1[(w0 >> 12u) & 0xFu]);
    const float4 q1 = float4(kInkE2M1[(w0 >> 16u) & 0xFu],
                             kInkE2M1[(w0 >> 20u) & 0xFu],
                             kInkE2M1[(w0 >> 24u) & 0xFu],
                             kInkE2M1[(w0 >> 28u) & 0xFu]);
    const float4 q2 = float4(kInkE2M1[w1 & 0xFu],
                             kInkE2M1[(w1 >> 4u) & 0xFu],
                             kInkE2M1[(w1 >> 8u) & 0xFu],
                             kInkE2M1[(w1 >> 12u) & 0xFu]);
    const float4 q3 = float4(kInkE2M1[(w1 >> 16u) & 0xFu],
                             kInkE2M1[(w1 >> 20u) & 0xFu],
                             kInkE2M1[(w1 >> 24u) & 0xFu],
                             kInkE2M1[(w1 >> 28u) & 0xFu]);
    const float qx = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3);
    return qx * block_scale;
}

// Affine Q4 dot product of 16 weights (8 bytes = uint2, 8x4-bit LE per uint).
inline float ink_q4_dot16(uint2 wp, float4 x0, float4 x1, float4 x2, float4 x3,
                          float sx, float s, float b) {
    const uint w0 = wp.x;
    const uint w1 = wp.y;
    const float4 q0 = float4(float(w0 & 0xFu),
                             float((w0 >> 4u) & 0xFu),
                             float((w0 >> 8u) & 0xFu),
                             float((w0 >> 12u) & 0xFu));
    const float4 q1 = float4(float((w0 >> 16u) & 0xFu),
                             float((w0 >> 20u) & 0xFu),
                             float((w0 >> 24u) & 0xFu),
                             float((w0 >> 28u) & 0xFu));
    const float4 q2 = float4(float(w1 & 0xFu),
                             float((w1 >> 4u) & 0xFu),
                             float((w1 >> 8u) & 0xFu),
                             float((w1 >> 12u) & 0xFu));
    const float4 q3 = float4(float((w1 >> 16u) & 0xFu),
                             float((w1 >> 20u) & 0xFu),
                             float((w1 >> 24u) & 0xFu),
                             float((w1 >> 28u) & 0xFu));
    const float qx = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3);
    return fma(s, qx, b * sx);
}

// ============================================================================
// 1. NVFP4 MoE w13 (row-interleaved: 2*r=gate, 2*r+1=up) + SiTU-GLU
//    w13_weight : [E, 2*I, K/2] U8 (must be 8-byte aligned; K % 16 == 0)
//    w13_scale  : [E, 2*I, K/16] F8_E4M3 (uchar)
//    w13_amax   : [E] F32
//    outer_denom: [1] F32
//    x          : [T, K] BF16
//    expert_ids : [T, top_k] uint
//    out        : [T, top_k, I] BF16
//    Launch: threadgroups = (ceil(I / (sgs * 2)), top_k, T), threads = (32, sgs, 1)
// ============================================================================
kernel void inkling2_nvfp4_moe_w13_situ_gemv_bf16(
    device const uchar*             w13_weight   [[buffer(0)]],
    device const uchar*             w13_scale    [[buffer(1)]],
    device const float*             w13_amax     [[buffer(2)]],
    device const float*             outer_denom  [[buffer(3)]],
    device const bfloat*            x            [[buffer(4)]],
    device const uint*              expert_ids   [[buffer(5)]],
    device bfloat*                  out          [[buffer(6)]],
    constant Inkling2Nvfp4MoeParams& p           [[buffer(7)]],
    uint3                           tgpig        [[threadgroup_position_in_grid]],
    uint                            sg_id        [[simdgroup_index_in_threadgroup]],
    uint                            lane_id      [[thread_index_in_simdgroup]],
    uint                            sgs_per_tg   [[simdgroups_per_threadgroup]])
{
    constexpr uint ROWS_PER_SG = 2u;
    const uint row0 = (tgpig.x * sgs_per_tg + sg_id) * ROWS_PER_SG;
    const uint slot = tgpig.y;
    const uint t    = tgpig.z;
    if (row0 >= p.out_dim || slot >= p.top_k || t >= p.seq_len) return;

    const bool has1 = (row0 + 1u) < p.out_dim;
    const uint expert = expert_ids[static_cast<ulong>(t) * p.top_k + slot];
    const float denom = outer_denom[0];
    const float expert_factor = (denom != 0.0f) ? (w13_amax[expert] / denom) : 0.0f;

    const uint num_blocks = p.in_dim >> 4u;       // K / 16 blocks (each block = 8 bytes = uint2)
    const ulong total_rows = static_cast<ulong>(p.out_dim) * 2ul;
    const ulong expert_blk_base = static_cast<ulong>(expert) * total_rows * num_blocks;

    const ulong rg0 = static_cast<ulong>(row0) * 2ul;
    const ulong ru0 = rg0 + 1ul;
    const ulong rg1 = has1 ? (rg0 + 2ul) : rg0;
    const ulong ru1 = has1 ? (rg0 + 3ul) : rg0;

    device const uint2* wg0 = reinterpret_cast<device const uint2*>(w13_weight) + (expert_blk_base + rg0 * num_blocks);
    device const uint2* wu0 = reinterpret_cast<device const uint2*>(w13_weight) + (expert_blk_base + ru0 * num_blocks);
    device const uint2* wg1 = reinterpret_cast<device const uint2*>(w13_weight) + (expert_blk_base + rg1 * num_blocks);
    device const uint2* wu1 = reinterpret_cast<device const uint2*>(w13_weight) + (expert_blk_base + ru1 * num_blocks);

    device const uchar* sg0 = w13_scale + (expert_blk_base + rg0 * num_blocks);
    device const uchar* su0 = w13_scale + (expert_blk_base + ru0 * num_blocks);
    device const uchar* sg1 = w13_scale + (expert_blk_base + rg1 * num_blocks);
    device const uchar* su1 = w13_scale + (expert_blk_base + ru1 * num_blocks);

    device const bfloat4* x_v = reinterpret_cast<device const bfloat4*>(x + static_cast<ulong>(t) * p.in_dim);

    float g0 = 0.0f, u0 = 0.0f;
    float g1 = 0.0f, u1 = 0.0f;

    if (has1) {
        for (uint blk = lane_id; blk < num_blocks; blk += 32u) {
            const uint x_idx = blk << 2u;
            const float4 x0 = float4(x_v[x_idx]);
            const float4 x1 = float4(x_v[x_idx + 1u]);
            const float4 x2 = float4(x_v[x_idx + 2u]);
            const float4 x3 = float4(x_v[x_idx + 3u]);

            g0 += ink_nvfp4_dot16(wg0[blk], x0, x1, x2, x3, ink_f8_e4m3_to_f32(sg0[blk]));
            u0 += ink_nvfp4_dot16(wu0[blk], x0, x1, x2, x3, ink_f8_e4m3_to_f32(su0[blk]));
            g1 += ink_nvfp4_dot16(wg1[blk], x0, x1, x2, x3, ink_f8_e4m3_to_f32(sg1[blk]));
            u1 += ink_nvfp4_dot16(wu1[blk], x0, x1, x2, x3, ink_f8_e4m3_to_f32(su1[blk]));
        }
    } else {
        for (uint blk = lane_id; blk < num_blocks; blk += 32u) {
            const uint x_idx = blk << 2u;
            const float4 x0 = float4(x_v[x_idx]);
            const float4 x1 = float4(x_v[x_idx + 1u]);
            const float4 x2 = float4(x_v[x_idx + 2u]);
            const float4 x3 = float4(x_v[x_idx + 3u]);

            g0 += ink_nvfp4_dot16(wg0[blk], x0, x1, x2, x3, ink_f8_e4m3_to_f32(sg0[blk]));
            u0 += ink_nvfp4_dot16(wu0[blk], x0, x1, x2, x3, ink_f8_e4m3_to_f32(su0[blk]));
        }
    }

    g0 = simd_sum(g0) * expert_factor;
    u0 = simd_sum(u0) * expert_factor;
    if (has1) {
        g1 = simd_sum(g1) * expert_factor;
        u1 = simd_sum(u1) * expert_factor;
    }

    if (lane_id == 0u) {
        device bfloat* dst = out + (static_cast<ulong>(t) * p.top_k + slot) * p.out_dim;
        dst[row0] = bfloat(ink_situ_glu(g0, u0, p.gate_softcap, p.up_softcap));
        if (has1) {
            dst[row0 + 1u] = bfloat(ink_situ_glu(g1, u1, p.gate_softcap, p.up_softcap));
        }
    }
}

// ============================================================================
// 2. NVFP4 MoE w2 Down Projection
//    w2_weight  : [E, H, I/2] U8 (must be 8-byte aligned; I % 16 == 0)
//    w2_scale   : [E, H, I/16] F8_E4M3 (uchar)
//    w2_amax    : [E] F32
//    outer_denom: [1] F32
//    x          : [T, top_k, I] BF16
//    expert_ids : [T, top_k] uint
//    out        : [T, top_k, H] BF16
//    Launch: threadgroups = (ceil(H / (sgs * 4)), top_k, T), threads = (32, sgs, 1)
// ============================================================================
kernel void inkling2_nvfp4_moe_w2_gemv_bf16(
    device const uchar*             w2_weight    [[buffer(0)]],
    device const uchar*             w2_scale     [[buffer(1)]],
    device const float*             w2_amax      [[buffer(2)]],
    device const float*             outer_denom  [[buffer(3)]],
    device const bfloat*            x            [[buffer(4)]],
    device const uint*              expert_ids   [[buffer(5)]],
    device bfloat*                  out          [[buffer(6)]],
    constant Inkling2Nvfp4MoeParams& p           [[buffer(7)]],
    uint3                           tgpig        [[threadgroup_position_in_grid]],
    uint                            sg_id        [[simdgroup_index_in_threadgroup]],
    uint                            lane_id      [[thread_index_in_simdgroup]],
    uint                            sgs_per_tg   [[simdgroups_per_threadgroup]])
{
    constexpr uint ROWS_PER_SG = 4u;
    const uint row0 = (tgpig.x * sgs_per_tg + sg_id) * ROWS_PER_SG;
    const uint slot = tgpig.y;
    const uint t    = tgpig.z;
    if (row0 >= p.out_dim || slot >= p.top_k || t >= p.seq_len) return;

    const uint rem = p.out_dim - row0;
    const bool has1 = rem > 1u;
    const bool has2 = rem > 2u;
    const bool has3 = rem > 3u;

    const uint expert = expert_ids[static_cast<ulong>(t) * p.top_k + slot];
    const float denom = outer_denom[0];
    const float expert_factor = (denom != 0.0f) ? (w2_amax[expert] / denom) : 0.0f;

    const uint num_blocks = p.in_dim >> 4u;
    const ulong expert_blk_base = static_cast<ulong>(expert) * p.out_dim * num_blocks;
    const ulong r0 = static_cast<ulong>(row0) * num_blocks;

    device const uint2* w_base = reinterpret_cast<device const uint2*>(w2_weight) + expert_blk_base + r0;
    device const uint2* w0 = w_base;
    device const uint2* w1 = has1 ? (w_base + num_blocks) : w0;
    device const uint2* w2 = has2 ? (w_base + 2ul * num_blocks) : w0;
    device const uint2* w3 = has3 ? (w_base + 3ul * num_blocks) : w0;

    device const uchar* s_base = w2_scale + expert_blk_base + r0;
    device const uchar* s0 = s_base;
    device const uchar* s1 = has1 ? (s_base + num_blocks) : s0;
    device const uchar* s2 = has2 ? (s_base + 2ul * num_blocks) : s0;
    device const uchar* s3 = has3 ? (s_base + 3ul * num_blocks) : s0;

    device const bfloat4* x_v = reinterpret_cast<device const bfloat4*>(
        x + (static_cast<ulong>(t) * p.top_k + slot) * p.in_dim);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (rem >= 4u) {
        for (uint blk = lane_id; blk < num_blocks; blk += 32u) {
            const uint x_idx = blk << 2u;
            const float4 x0 = float4(x_v[x_idx]);
            const float4 x1 = float4(x_v[x_idx + 1u]);
            const float4 x2 = float4(x_v[x_idx + 2u]);
            const float4 x3 = float4(x_v[x_idx + 3u]);

            acc0 += ink_nvfp4_dot16(w0[blk], x0, x1, x2, x3, ink_f8_e4m3_to_f32(s0[blk]));
            acc1 += ink_nvfp4_dot16(w1[blk], x0, x1, x2, x3, ink_f8_e4m3_to_f32(s1[blk]));
            acc2 += ink_nvfp4_dot16(w2[blk], x0, x1, x2, x3, ink_f8_e4m3_to_f32(s2[blk]));
            acc3 += ink_nvfp4_dot16(w3[blk], x0, x1, x2, x3, ink_f8_e4m3_to_f32(s3[blk]));
        }
    } else {
        for (uint blk = lane_id; blk < num_blocks; blk += 32u) {
            const uint x_idx = blk << 2u;
            const float4 x0 = float4(x_v[x_idx]);
            const float4 x1 = float4(x_v[x_idx + 1u]);
            const float4 x2 = float4(x_v[x_idx + 2u]);
            const float4 x3 = float4(x_v[x_idx + 3u]);

            acc0 += ink_nvfp4_dot16(w0[blk], x0, x1, x2, x3, ink_f8_e4m3_to_f32(s0[blk]));
            if (has1) acc1 += ink_nvfp4_dot16(w1[blk], x0, x1, x2, x3, ink_f8_e4m3_to_f32(s1[blk]));
            if (has2) acc2 += ink_nvfp4_dot16(w2[blk], x0, x1, x2, x3, ink_f8_e4m3_to_f32(s2[blk]));
            if (has3) acc3 += ink_nvfp4_dot16(w3[blk], x0, x1, x2, x3, ink_f8_e4m3_to_f32(s3[blk]));
        }
    }

    acc0 = simd_sum(acc0) * expert_factor;
    if (has1) acc1 = simd_sum(acc1) * expert_factor;
    if (has2) acc2 = simd_sum(acc2) * expert_factor;
    if (has3) acc3 = simd_sum(acc3) * expert_factor;

    if (lane_id == 0u) {
        device bfloat* dst = out + (static_cast<ulong>(t) * p.top_k + slot) * p.out_dim;
        dst[row0] = bfloat(acc0);
        if (has1) dst[row0 + 1u] = bfloat(acc1);
        if (has2) dst[row0 + 2u] = bfloat(acc2);
        if (has3) dst[row0 + 3u] = bfloat(acc3);
    }
}

// ============================================================================
// 3. Affine Q4_G64 MoE w13 (row-interleaved: 2*r=gate, 2*r+1=up) + SiTU-GLU
//    w13_q      : [E, 2*I, K/8] uint32 (8x4-bit LE per word)
//    w13_scales : [E, 2*I, K/group_size] BF16
//    w13_biases : [E, 2*I, K/group_size] BF16
//    x          : [T, K] BF16
//    expert_ids : [T, top_k] uint
//    out        : [T, top_k, I] BF16
//    Launch: threadgroups = (ceil(I / (sgs * 2)), top_k, T), threads = (32, sgs, 1)
// ============================================================================
kernel void inkling2_q4g64_moe_w13_situ_gemv_bf16(
    device const uint*           w13_q       [[buffer(0)]],
    device const bfloat*         w13_scales  [[buffer(1)]],
    device const bfloat*         w13_biases  [[buffer(2)]],
    device const bfloat*         x           [[buffer(3)]],
    device const uint*           expert_ids  [[buffer(4)]],
    device bfloat*               out         [[buffer(5)]],
    constant Inkling2Q4MoeParams& p          [[buffer(6)]],
    uint3                        tgpig       [[threadgroup_position_in_grid]],
    uint                         sg_id       [[simdgroup_index_in_threadgroup]],
    uint                         lane_id     [[thread_index_in_simdgroup]],
    uint                         sgs_per_tg  [[simdgroups_per_threadgroup]])
{
    constexpr uint ROWS_PER_SG = 2u;
    const uint row0 = (tgpig.x * sgs_per_tg + sg_id) * ROWS_PER_SG;
    const uint slot = tgpig.y;
    const uint t    = tgpig.z;
    if (row0 >= p.out_dim || slot >= p.top_k || t >= p.seq_len) return;

    const bool has1 = (row0 + 1u) < p.out_dim;
    const uint expert = expert_ids[static_cast<ulong>(t) * p.top_k + slot];

    const uint packed_K = p.in_dim >> 3u;
    const uint packed_K2 = packed_K >> 1u;
    const uint num_groups = p.in_dim / p.group_size;
    const uint g_shift = ctz(p.group_size >> 4u);  // 1 (G=32), 2 (G=64), 3 (G=128)

    const ulong total_rows = static_cast<ulong>(p.out_dim) * 2ul;
    const ulong expert_w_base = static_cast<ulong>(expert) * total_rows * packed_K;
    const ulong expert_g_base = static_cast<ulong>(expert) * total_rows * num_groups;

    const ulong rg0 = static_cast<ulong>(row0) * 2ul;
    const ulong ru0 = rg0 + 1ul;
    const ulong rg1 = has1 ? (rg0 + 2ul) : rg0;
    const ulong ru1 = has1 ? (rg0 + 3ul) : rg0;

    device const uint2* wg0 = reinterpret_cast<device const uint2*>(w13_q + expert_w_base + rg0 * packed_K);
    device const uint2* wu0 = reinterpret_cast<device const uint2*>(w13_q + expert_w_base + ru0 * packed_K);
    device const uint2* wg1 = reinterpret_cast<device const uint2*>(w13_q + expert_w_base + rg1 * packed_K);
    device const uint2* wu1 = reinterpret_cast<device const uint2*>(w13_q + expert_w_base + ru1 * packed_K);

    device const bfloat* sg0 = w13_scales + expert_g_base + rg0 * num_groups;
    device const bfloat* su0 = w13_scales + expert_g_base + ru0 * num_groups;
    device const bfloat* sg1 = w13_scales + expert_g_base + rg1 * num_groups;
    device const bfloat* su1 = w13_scales + expert_g_base + ru1 * num_groups;

    device const bfloat* bg0 = w13_biases + expert_g_base + rg0 * num_groups;
    device const bfloat* bu0 = w13_biases + expert_g_base + ru0 * num_groups;
    device const bfloat* bg1 = w13_biases + expert_g_base + rg1 * num_groups;
    device const bfloat* bu1 = w13_biases + expert_g_base + ru1 * num_groups;

    device const bfloat4* x_v = reinterpret_cast<device const bfloat4*>(x + static_cast<ulong>(t) * p.in_dim);

    float g0 = 0.0f, u0 = 0.0f;
    float g1 = 0.0f, u1 = 0.0f;

    if (has1) {
        for (uint w2_idx = lane_id; w2_idx < packed_K2; w2_idx += 32u) {
            const uint g = w2_idx >> g_shift;
            const uint x_idx = w2_idx << 2u;
            const float4 x0 = float4(x_v[x_idx]);
            const float4 x1 = float4(x_v[x_idx + 1u]);
            const float4 x2 = float4(x_v[x_idx + 2u]);
            const float4 x3 = float4(x_v[x_idx + 3u]);
            const float4 xsum4 = (x0 + x1) + (x2 + x3);
            const float sx = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

            g0 += ink_q4_dot16(wg0[w2_idx], x0, x1, x2, x3, sx, float(sg0[g]), float(bg0[g]));
            u0 += ink_q4_dot16(wu0[w2_idx], x0, x1, x2, x3, sx, float(su0[g]), float(bu0[g]));
            g1 += ink_q4_dot16(wg1[w2_idx], x0, x1, x2, x3, sx, float(sg1[g]), float(bg1[g]));
            u1 += ink_q4_dot16(wu1[w2_idx], x0, x1, x2, x3, sx, float(su1[g]), float(bu1[g]));
        }
    } else {
        for (uint w2_idx = lane_id; w2_idx < packed_K2; w2_idx += 32u) {
            const uint g = w2_idx >> g_shift;
            const uint x_idx = w2_idx << 2u;
            const float4 x0 = float4(x_v[x_idx]);
            const float4 x1 = float4(x_v[x_idx + 1u]);
            const float4 x2 = float4(x_v[x_idx + 2u]);
            const float4 x3 = float4(x_v[x_idx + 3u]);
            const float4 xsum4 = (x0 + x1) + (x2 + x3);
            const float sx = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

            g0 += ink_q4_dot16(wg0[w2_idx], x0, x1, x2, x3, sx, float(sg0[g]), float(bg0[g]));
            u0 += ink_q4_dot16(wu0[w2_idx], x0, x1, x2, x3, sx, float(su0[g]), float(bu0[g]));
        }
    }

    g0 = simd_sum(g0);
    u0 = simd_sum(u0);
    if (has1) {
        g1 = simd_sum(g1);
        u1 = simd_sum(u1);
    }

    if (lane_id == 0u) {
        device bfloat* dst = out + (static_cast<ulong>(t) * p.top_k + slot) * p.out_dim;
        dst[row0] = bfloat(ink_situ_glu(g0, u0, p.gate_softcap, p.up_softcap));
        if (has1) {
            dst[row0 + 1u] = bfloat(ink_situ_glu(g1, u1, p.gate_softcap, p.up_softcap));
        }
    }
}

// ============================================================================
// 4. Affine Q4_G64 MoE w2 Down Projection
//    w2_q       : [E, H, I/8] uint32
//    w2_scales  : [E, H, I/group_size] BF16
//    w2_biases  : [E, H, I/group_size] BF16
//    x          : [T, top_k, I] BF16
//    expert_ids : [T, top_k] uint
//    out        : [T, top_k, H] BF16
//    Launch: threadgroups = (ceil(H / (sgs * 4)), top_k, T), threads = (32, sgs, 1)
// ============================================================================
kernel void inkling2_q4g64_moe_w2_gemv_bf16(
    device const uint*           w2_q        [[buffer(0)]],
    device const bfloat*         w2_scales   [[buffer(1)]],
    device const bfloat*         w2_biases   [[buffer(2)]],
    device const bfloat*         x           [[buffer(3)]],
    device const uint*           expert_ids  [[buffer(4)]],
    device bfloat*               out         [[buffer(5)]],
    constant Inkling2Q4MoeParams& p          [[buffer(6)]],
    uint3                        tgpig       [[threadgroup_position_in_grid]],
    uint                         sg_id       [[simdgroup_index_in_threadgroup]],
    uint                         lane_id     [[thread_index_in_simdgroup]],
    uint                         sgs_per_tg  [[simdgroups_per_threadgroup]])
{
    constexpr uint ROWS_PER_SG = 4u;
    const uint row0 = (tgpig.x * sgs_per_tg + sg_id) * ROWS_PER_SG;
    const uint slot = tgpig.y;
    const uint t    = tgpig.z;
    if (row0 >= p.out_dim || slot >= p.top_k || t >= p.seq_len) return;

    const uint rem = p.out_dim - row0;
    const bool has1 = rem > 1u;
    const bool has2 = rem > 2u;
    const bool has3 = rem > 3u;

    const uint expert = expert_ids[static_cast<ulong>(t) * p.top_k + slot];
    const uint packed_K = p.in_dim >> 3u;
    const uint packed_K2 = packed_K >> 1u;
    const uint num_groups = p.in_dim / p.group_size;
    const uint g_shift = ctz(p.group_size >> 4u);

    const ulong expert_w_base = static_cast<ulong>(expert) * p.out_dim * packed_K;
    const ulong expert_g_base = static_cast<ulong>(expert) * p.out_dim * num_groups;

    device const uint2* w0 = reinterpret_cast<device const uint2*>(w2_q + expert_w_base + static_cast<ulong>(row0) * packed_K);
    device const uint2* w1 = has1 ? reinterpret_cast<device const uint2*>(w2_q + expert_w_base + static_cast<ulong>(row0 + 1u) * packed_K) : w0;
    device const uint2* w2 = has2 ? reinterpret_cast<device const uint2*>(w2_q + expert_w_base + static_cast<ulong>(row0 + 2u) * packed_K) : w0;
    device const uint2* w3 = has3 ? reinterpret_cast<device const uint2*>(w2_q + expert_w_base + static_cast<ulong>(row0 + 3u) * packed_K) : w0;

    device const bfloat* s0 = w2_scales + expert_g_base + static_cast<ulong>(row0) * num_groups;
    device const bfloat* s1 = has1 ? (s0 + num_groups) : s0;
    device const bfloat* s2 = has2 ? (s0 + 2ul * num_groups) : s0;
    device const bfloat* s3 = has3 ? (s0 + 3ul * num_groups) : s0;

    device const bfloat* b0 = w2_biases + expert_g_base + static_cast<ulong>(row0) * num_groups;
    device const bfloat* b1 = has1 ? (b0 + num_groups) : b0;
    device const bfloat* b2 = has2 ? (b0 + 2ul * num_groups) : b0;
    device const bfloat* b3 = has3 ? (b0 + 3ul * num_groups) : b0;

    device const bfloat4* x_v = reinterpret_cast<device const bfloat4*>(
        x + (static_cast<ulong>(t) * p.top_k + slot) * p.in_dim);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (rem >= 4u) {
        for (uint w2_idx = lane_id; w2_idx < packed_K2; w2_idx += 32u) {
            const uint g = w2_idx >> g_shift;
            const uint x_idx = w2_idx << 2u;
            const float4 x0 = float4(x_v[x_idx]);
            const float4 x1 = float4(x_v[x_idx + 1u]);
            const float4 x2 = float4(x_v[x_idx + 2u]);
            const float4 x3 = float4(x_v[x_idx + 3u]);
            const float4 xsum4 = (x0 + x1) + (x2 + x3);
            const float sx = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

            acc0 += ink_q4_dot16(w0[w2_idx], x0, x1, x2, x3, sx, float(s0[g]), float(b0[g]));
            acc1 += ink_q4_dot16(w1[w2_idx], x0, x1, x2, x3, sx, float(s1[g]), float(b1[g]));
            acc2 += ink_q4_dot16(w2[w2_idx], x0, x1, x2, x3, sx, float(s2[g]), float(b2[g]));
            acc3 += ink_q4_dot16(w3[w2_idx], x0, x1, x2, x3, sx, float(s3[g]), float(b3[g]));
        }
    } else {
        for (uint w2_idx = lane_id; w2_idx < packed_K2; w2_idx += 32u) {
            const uint g = w2_idx >> g_shift;
            const uint x_idx = w2_idx << 2u;
            const float4 x0 = float4(x_v[x_idx]);
            const float4 x1 = float4(x_v[x_idx + 1u]);
            const float4 x2 = float4(x_v[x_idx + 2u]);
            const float4 x3 = float4(x_v[x_idx + 3u]);
            const float4 xsum4 = (x0 + x1) + (x2 + x3);
            const float sx = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

            acc0 += ink_q4_dot16(w0[w2_idx], x0, x1, x2, x3, sx, float(s0[g]), float(b0[g]));
            if (has1) acc1 += ink_q4_dot16(w1[w2_idx], x0, x1, x2, x3, sx, float(s1[g]), float(b1[g]));
            if (has2) acc2 += ink_q4_dot16(w2[w2_idx], x0, x1, x2, x3, sx, float(s2[g]), float(b2[g]));
            if (has3) acc3 += ink_q4_dot16(w3[w2_idx], x0, x1, x2, x3, sx, float(s3[g]), float(b3[g]));
        }
    }

    acc0 = simd_sum(acc0);
    if (has1) acc1 = simd_sum(acc1);
    if (has2) acc2 = simd_sum(acc2);
    if (has3) acc3 = simd_sum(acc3);

    if (lane_id == 0u) {
        device bfloat* dst = out + (static_cast<ulong>(t) * p.top_k + slot) * p.out_dim;
        dst[row0] = bfloat(acc0);
        if (has1) dst[row0 + 1u] = bfloat(acc1);
        if (has2) dst[row0 + 2u] = bfloat(acc2);
        if (has3) dst[row0 + 3u] = bfloat(acc3);
    }
}

// ============================================================================
// 5. MoE Sigmoid Router + Biased Top-K Selection (bias affects selection ONLY!)
//    scores = sigmoid(logits)
//    idx    = topk(scores + e_score_correction_bias, k=8)
//    w[j]   = route_scale * scores[idx[j]] / (sum_m scores[idx[m]] + 1e-20)
//    Launch: threadgroups = (seq_len, 1, 1), threads = (32, 1, 1)
// ============================================================================
template <typename LogitT>
inline void ink_moe_router_topk_impl(
    device const LogitT*              router_logits,   // [T, E]
    device const float*               correction_bias, // [E] F32 (selection only)
    device uint*                      expert_ids,      // [T, K]
    device float*                     expert_weights,  // [T, K]
    constant Inkling2MoeRouterParams& p,
    uint                              t,
    uint                              lane)
{
    if (t >= p.seq_len) return;
    const uint E = p.num_experts;
    const uint K = p.top_k;
    if (E == 0u || K == 0u || K > 16u || K > E) return;

    device const LogitT* row = router_logits + static_cast<ulong>(t) * E;
    device uint*  out_ids = expert_ids + static_cast<ulong>(t) * K;
    device float* out_w   = expert_weights + static_cast<ulong>(t) * K;

    uint  picked[16];
    float picked_prob[16];
    float w_sum = 0.0f;

    for (uint k = 0u; k < K; ++k) {
        float best_sel  = -INFINITY;
        float best_prob = 0.0f;
        uint  best_idx  = 0xFFFFFFFFu;

        for (uint e = lane; e < E; e += 32u) {
            bool already = false;
            for (uint prev = 0u; prev < k; ++prev) {
                if (picked[prev] == e) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                const float logit = float(row[e]);
                const float prob  = isfinite(logit) ? ink_sigmoid(logit) : 0.0f;
                const float sel   = isfinite(logit) ? (prob + correction_bias[e]) : -INFINITY;
                if (sel > best_sel || (sel == best_sel && e < best_idx)) {
                    best_sel  = sel;
                    best_prob = prob;
                    best_idx  = e;
                }
            }
        }

        const float global_max = simd_max(best_sel);
        const uint  cand = (best_sel == global_max) ? best_idx : 0xFFFFFFFFu;
        uint winner = simd_min(cand);
        if (winner >= E) winner = k % E;
        const float win_prob = simd_max((best_idx == winner) ? best_prob : -1.0f);
        const float final_prob = (win_prob >= 0.0f) ? win_prob : 0.0f;

        picked[k] = winner;
        picked_prob[k] = final_prob;
        w_sum += final_prob;
    }

    if (lane == 0u) {
        const float scale = p.route_scale / (w_sum + 1e-20f);
        for (uint k = 0u; k < K; ++k) {
            out_ids[k] = picked[k];
            out_w[k]   = picked_prob[k] * scale;
        }
    }
}

kernel void inkling2_moe_router_topk_bf16(
    device const bfloat*              router_logits   [[buffer(0)]],
    device const float*               correction_bias [[buffer(1)]],
    device uint*                      expert_ids      [[buffer(2)]],
    device float*                     expert_weights  [[buffer(3)]],
    constant Inkling2MoeRouterParams& p               [[buffer(4)]],
    uint                              t               [[threadgroup_position_in_grid]],
    uint                              lane            [[thread_index_in_simdgroup]])
{
    ink_moe_router_topk_impl<bfloat>(router_logits, correction_bias, expert_ids, expert_weights, p, t, lane);
}

kernel void inkling2_moe_router_topk_f32(
    device const float*               router_logits   [[buffer(0)]],
    device const float*               correction_bias [[buffer(1)]],
    device uint*                      expert_ids      [[buffer(2)]],
    device float*                     expert_weights  [[buffer(3)]],
    constant Inkling2MoeRouterParams& p               [[buffer(4)]],
    uint                              t               [[threadgroup_position_in_grid]],
    uint                              lane            [[thread_index_in_simdgroup]])
{
    ink_moe_router_topk_impl<float>(router_logits, correction_bias, expert_ids, expert_weights, p, t, lane);
}

// Fused FP32 router matmul + sigmoid + biased top-K + unbiased norm * route_scale.
// Exact match to Inkling2LoopTopKRouter.forward (runs matmul in FP32 with BF16 weights).
// Launch: threadgroups = (seq_len, 1, 1), threads = (32, 4, 1)  (max E = 256)
kernel void inkling2_moe_router_linear_topk_bf16(
    device const bfloat*                    x               [[buffer(0)]],  // [T, H]
    device const bfloat*                    gate_weight     [[buffer(1)]],  // [E, H]
    device const float*                     correction_bias [[buffer(2)]],  // [E]
    device uint*                            expert_ids      [[buffer(3)]],  // [T, K]
    device float*                           expert_weights  [[buffer(4)]],  // [T, K]
    constant Inkling2MoeRouterLinearParams& p               [[buffer(5)]],
    uint                                    t               [[threadgroup_position_in_grid]],
    uint                                    sg_id           [[simdgroup_index_in_threadgroup]],
    uint                                    lane            [[thread_index_in_simdgroup]],
    uint                                    num_sgs         [[simdgroups_per_threadgroup]])
{
    if (t >= p.seq_len) return;
    const uint E = p.num_experts;
    const uint K = p.top_k;
    const uint H = p.hidden_size;
    if (E == 0u || E > 256u || K == 0u || K > 16u || K > E) return;

    threadgroup float probs[256];
    threadgroup float sels[256];

    device const bfloat* x_row = x + static_cast<ulong>(t) * H;
    const uint H4 = H >> 2u;
    const bool align4 = ((H & 3u) == 0u);

    for (uint e = sg_id; e < E; e += num_sgs) {
        device const bfloat* w_row = gate_weight + static_cast<ulong>(e) * H;
        float acc = 0.0f;
        if (align4) {
            device const bfloat4* w_v = reinterpret_cast<device const bfloat4*>(w_row);
            device const bfloat4* x_v = reinterpret_cast<device const bfloat4*>(x_row);
            for (uint i = lane; i < H4; i += 32u) {
                acc += dot(float4(w_v[i]), float4(x_v[i]));
            }
        } else {
            for (uint i = lane; i < H; i += 32u) {
                acc += float(w_row[i]) * float(x_row[i]);
            }
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            const float prob = isfinite(acc) ? ink_sigmoid(acc) : 0.0f;
            probs[e] = prob;
            sels[e]  = isfinite(acc) ? (prob + correction_bias[e]) : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint  picked[16];
        float picked_prob[16];
        float w_sum = 0.0f;

        for (uint k = 0u; k < K; ++k) {
            float best_sel = -INFINITY;
            uint  best_idx = 0xFFFFFFFFu;
            for (uint e = lane; e < E; e += 32u) {
                bool already = false;
                for (uint prev = 0u; prev < k; ++prev) {
                    if (picked[prev] == e) {
                        already = true;
                        break;
                    }
                }
                if (!already) {
                    const float sel = sels[e];
                    if (sel > best_sel || (sel == best_sel && e < best_idx)) {
                        best_sel = sel;
                        best_idx = e;
                    }
                }
            }
            const float global_max = simd_max(best_sel);
            const uint  cand = (best_sel == global_max) ? best_idx : 0xFFFFFFFFu;
            uint winner = simd_min(cand);
            if (winner >= E) winner = k % E;
            const float prob = probs[winner];
            picked[k] = winner;
            picked_prob[k] = prob;
            w_sum += prob;
        }

        if (lane == 0u) {
            device uint*  out_ids = expert_ids + static_cast<ulong>(t) * K;
            device float* out_w   = expert_weights + static_cast<ulong>(t) * K;
            const float scale = p.route_scale / (w_sum + 1e-20f);
            for (uint k = 0u; k < K; ++k) {
                out_ids[k] = picked[k];
                out_w[k]   = picked_prob[k] * scale;
            }
        }
    }
}

// ============================================================================
// 6. MoE Weighted Reduce across top_k experts (FP32 accumulation)
//    expert_out     : [T, top_k, H] BF16
//    expert_weights : [T, top_k] F32
//    out            : [T, H] BF16
//    Launch: threads = (H, T, 1)
// ============================================================================
kernel void inkling2_moe_weighted_reduce_bf16(
    device const bfloat*              expert_out     [[buffer(0)]],
    device const float*               expert_weights [[buffer(1)]],
    device bfloat*                    out            [[buffer(2)]],
    constant Inkling2MoeReduceParams& p              [[buffer(3)]],
    uint2                             gid            [[thread_position_in_grid]])
{
    const uint h = gid.x;
    const uint t = gid.y;
    if (h >= p.hidden_size || t >= p.seq_len) return;

    const ulong w_base = static_cast<ulong>(t) * p.top_k;
    float acc = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        const ulong idx = (w_base + k) * p.hidden_size + h;
        acc = fma(expert_weights[w_base + k], float(expert_out[idx]), acc);
    }
    out[static_cast<ulong>(t) * p.hidden_size + h] = bfloat(acc);
}

// ============================================================================
// 7. Static Causal Depthwise Short Convolution (k=4, FP32 state & accumulation)
//    PyTorch F.conv1d tap order:
//      weight[c, K-1] multiplies lag=0 (current token t)
//      weight[c, K-2] multiplies lag=1 (t-1)
//      ...
//      weight[c, 0]   multiplies lag=K-1 (t-(K-1))
//    y_t[c] = (x_t[c] + sum_{lag=0}^{K-1} weight[c, K-1-lag] * x_{t-lag}[c]) * inv_scale
//    (inv_scale = 1/sqrt(K+1) = 1/sqrt(5) for K=4)
//    conv_state : [K-1, C] FP32 (row 0 = oldest, row K-2 = most recent t-1), updated in-place.
//    x, out     : [T, C] BF16 (in-place out == x is safe).
//    weight     : [C, K] BF16 (checkpoint [C, 1, K] flattened).
//    Launch: threads = (C, 1, 1)  (1 thread per channel, processes t = 0..T-1 sequentially)
// ============================================================================
kernel void inkling2_sconv_static_bf16(
    device const bfloat*         x          [[buffer(0)]],
    device const bfloat*         weight     [[buffer(1)]],
    device float*                conv_state [[buffer(2)]],
    device bfloat*               out        [[buffer(3)]],
    constant Inkling2SconvParams& p         [[buffer(4)]],
    uint                         c          [[thread_position_in_grid]])
{
    if (c >= p.channels) return;
    const uint K = p.kernel_size;
    if (K == 0u || K > 8u) return;
    const uint state_len = K - 1u;
    const uint C = p.channels;

    // Load prior state into registers: hist[0] = lag 1 (newest), hist[state_len-1] = lag K-1 (oldest).
    float hist[7];
    for (uint lag = 1u; lag <= state_len; ++lag) {
        hist[lag - 1u] = conv_state[(state_len - lag) * C + c];
    }

    // Load static weights in lag order: w[lag] = weight[c * K + (K - 1 - lag)].
    float w[8];
    const ulong w_base = static_cast<ulong>(c) * K;
    for (uint lag = 0u; lag < K; ++lag) {
        w[lag] = float(weight[w_base + (K - 1u - lag)]);
    }

    for (uint t = 0u; t < p.seq_len; ++t) {
        const ulong idx = static_cast<ulong>(t) * C + c;
        const float x_t = float(x[idx]);
        float acc = w[0] * x_t;
        for (uint lag = 1u; lag < K; ++lag) {
            acc = fma(w[lag], hist[lag - 1u], acc);
        }
        out[idx] = bfloat((x_t + acc) * p.inv_scale);

        for (uint j = state_len; j > 1u; --j) {
            hist[j - 1u] = hist[j - 2u];
        }
        if (state_len > 0u) {
            hist[0] = x_t;
        }
    }

    // Write updated state back: row 0 = oldest, row state_len-1 = newest.
    for (uint lag = 1u; lag <= state_len; ++lag) {
        conv_state[(state_len - lag) * C + c] = hist[lag - 1u];
    }
}

// ============================================================================
// 8. Dynamic Causal Depthwise Short Convolution (k=4, full-attn layers 5,11,17,23)
//    OPPOSITE tap order from static!
//      static_w[lag * C + c] multiplies lag (0 = current token t, 3 = t-3)
//      delta_w[(t * num_heads + h) * K + lag] added per KV head h = c / head_dim
//    y_t[c] = (x_t[c] + sum_{lag=0}^{K-1} (static_w[lag, c] + delta_w[t, h, lag]) * x_{t-lag}[c]) * inv_scale
//    (inv_scale = 1/sqrt(2*K+1) = 1/3 for K=4)
//    conv_state : [K-1, C] FP32 (row 0 = oldest, row K-2 = newest), updated in-place.
//    static_w   : [K, C] BF16
//    delta_w    : [T, num_heads, K] BF16 (output of weight_proj(k/v_input_normed))
//    x, out     : [T, C] BF16 (in-place out == x is safe).
//    Launch: threads = (C, 1, 1)
// ============================================================================
kernel void inkling2_sconv_dynamic_bf16(
    device const bfloat*         x          [[buffer(0)]],
    device const bfloat*         static_w   [[buffer(1)]],
    device const bfloat*         delta_w    [[buffer(2)]],
    device float*                conv_state [[buffer(3)]],
    device bfloat*               out        [[buffer(4)]],
    constant Inkling2SconvParams& p         [[buffer(5)]],
    uint                         c          [[thread_position_in_grid]])
{
    if (c >= p.channels) return;
    const uint K = p.kernel_size;
    if (K == 0u || K > 8u || p.head_dim == 0u) return;
    const uint state_len = K - 1u;
    const uint C = p.channels;
    const uint h = c / p.head_dim;

    float hist[7];
    for (uint lag = 1u; lag <= state_len; ++lag) {
        hist[lag - 1u] = conv_state[(state_len - lag) * C + c];
    }

    // Dynamic static_w tap order: index IS lag (0 = current token).
    float sw[8];
    for (uint lag = 0u; lag < K; ++lag) {
        sw[lag] = float(static_w[static_cast<ulong>(lag) * C + c]);
    }

    for (uint t = 0u; t < p.seq_len; ++t) {
        const ulong idx = static_cast<ulong>(t) * C + c;
        const ulong dw_base = (static_cast<ulong>(t) * p.num_heads + h) * K;
        const float x_t = float(x[idx]);
        float acc = (sw[0] + float(delta_w[dw_base])) * x_t;
        for (uint lag = 1u; lag < K; ++lag) {
            const float w_eff = sw[lag] + float(delta_w[dw_base + lag]);
            acc = fma(w_eff, hist[lag - 1u], acc);
        }
        out[idx] = bfloat((x_t + acc) * p.inv_scale);

        for (uint j = state_len; j > 1u; --j) {
            hist[j - 1u] = hist[j - 2u];
        }
        if (state_len > 0u) {
            hist[0] = x_t;
        }
    }

    for (uint lag = 1u; lag <= state_len; ++lag) {
        conv_state[(state_len - lag) * C + c] = hist[lag - 1u];
    }
}

// ============================================================================
// 9. Per-Head L2 Clip, Scaled L2 Clip + LogScale, and Weightless V RMSNorm
//    LogScale (full layers only): tau(p) = 1 + log_alpha * ln(max((p + 1)/log_n_floor, 1))
//    Launch: threadgroups = (num_heads, seq_len, 1), threads = (32, 1, 1)
// ============================================================================
inline void ink_scaled_l2_clip_logscale_impl(
    device bfloat*                    x,
    device const bfloat*              scale,
    constant Inkling2HeadNormParams&  p,
    uint2                             tgp,
    uint                              lane)
{
    const uint h = tgp.x;
    const uint t = tgp.y;
    if (h >= p.num_heads || t >= p.seq_len) return;

    const uint D = p.head_dim;
    device bfloat* row = x + (static_cast<ulong>(t) * p.num_heads + h) * D;
    device const bfloat* sc = scale + static_cast<ulong>(h) * D;

    float sum_sq = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
        const float v = float(row[d]) * float(sc[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    const float norm = sqrt(simd_sum(sum_sq));
    const float clip = min(1.0f, p.threshold / (norm + 1e-6f));

    float log_tau = 1.0f;
    if (p.apply_logscale != 0u && p.log_n_floor > 0.0f) {
        const uint pos = p.pos_offset + t;
        const float ratio = max(float(pos + 1u) / p.log_n_floor, 1.0f);
        log_tau = 1.0f + p.log_alpha * log(ratio);
    }
    const float mul = clip * log_tau;

    for (uint d = lane; d < D; d += 32u) {
        row[d] = bfloat((float(row[d]) * float(sc[d])) * mul);
    }
}

kernel void inkling2_qk_norm_logscale_bf16(
    device bfloat*                   x     [[buffer(0)]],
    device const bfloat*             scale [[buffer(1)]],
    constant Inkling2HeadNormParams& p     [[buffer(2)]],
    uint2                            tgp   [[threadgroup_position_in_grid]],
    uint                             lane  [[thread_index_in_simdgroup]])
{
    ink_scaled_l2_clip_logscale_impl(x, scale, p, tgp, lane);
}

kernel void inkling2_rel_norm_logscale_bf16(
    device bfloat*                   x     [[buffer(0)]],
    device const bfloat*             scale [[buffer(1)]],
    constant Inkling2HeadNormParams& p     [[buffer(2)]],
    uint2                            tgp   [[threadgroup_position_in_grid]],
    uint                             lane  [[thread_index_in_simdgroup]])
{
    ink_scaled_l2_clip_logscale_impl(x, scale, p, tgp, lane);
}

// Unweighted per-head L2 clip (used for K with threshold = 16*sqrt(2)).
kernel void inkling2_l2_clip_bf16(
    device bfloat*                   x    [[buffer(0)]],
    constant Inkling2HeadNormParams& p    [[buffer(1)]],
    uint2                            tgp  [[threadgroup_position_in_grid]],
    uint                             lane [[thread_index_in_simdgroup]])
{
    const uint h = tgp.x;
    const uint t = tgp.y;
    if (h >= p.num_heads || t >= p.seq_len) return;

    const uint D = p.head_dim;
    device bfloat* row = x + (static_cast<ulong>(t) * p.num_heads + h) * D;

    float sum_sq = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
        const float v = float(row[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    const float norm = sqrt(simd_sum(sum_sq));
    const float clip = min(1.0f, p.threshold / (norm + 1e-6f));

    for (uint d = lane; d < D; d += 32u) {
        row[d] = bfloat(float(row[d]) * clip);
    }
}

// Weightless per-head RMSNorm (used for V with eps = 1e-6).
kernel void inkling2_v_rmsnorm_bf16(
    device bfloat*                   x    [[buffer(0)]],
    constant Inkling2HeadNormParams& p    [[buffer(1)]],
    uint2                            tgp  [[threadgroup_position_in_grid]],
    uint                             lane [[thread_index_in_simdgroup]])
{
    const uint h = tgp.x;
    const uint t = tgp.y;
    if (h >= p.num_heads || t >= p.seq_len) return;

    const uint D = p.head_dim;
    device bfloat* row = x + (static_cast<ulong>(t) * p.num_heads + h) * D;

    float sum_sq = 0.0f;
    for (uint d = lane; d < D; d += 32u) {
        const float v = float(row[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    const float inv_rms = rsqrt(simd_sum(sum_sq) / float(D) + p.eps);

    for (uint d = lane; d < D; d += 32u) {
        row[d] = bfloat(float(row[d]) * inv_rms);
    }
}

// ============================================================================
// 10a. Hidden-State Conditioned Relative Position Bias Logits
//      rel_logits[t, h, d] = sum_{r=0}^{d_rel-1} rel_states[t, h, r] * rel_proj[r, d]
//      rel_states : [T, Hq, d_rel] BF16 (after rel_norm_logscale)
//      rel_proj   : [d_rel, rel_extent] BF16 ([16, 1024])
//      rel_logits : [T, Hq, rel_extent] FP32
//      Launch: threadgroups = (ceil(rel_extent / 128), num_q_heads, seq_len), threads = (128, 1, 1)
// ============================================================================
kernel void inkling2_rel_logits_bf16(
    device const bfloat*             rel_states [[buffer(0)]],
    device const bfloat*             rel_proj   [[buffer(1)]],
    device float*                    rel_logits [[buffer(2)]],
    constant Inkling2RelLogitsParams& p         [[buffer(3)]],
    uint3                            gid        [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    if (d >= p.rel_extent || h >= p.num_q_heads || t >= p.seq_len) return;

    device const bfloat* r_row = rel_states + (static_cast<ulong>(t) * p.num_q_heads + h) * p.d_rel;
    float acc = 0.0f;
    for (uint r = 0u; r < p.d_rel; ++r) {
        acc = fma(float(r_row[r]), float(rel_proj[static_cast<ulong>(r) * p.rel_extent + d]), acc);
    }
    rel_logits[(static_cast<ulong>(t) * p.num_q_heads + h) * p.rel_extent + d] = acc;
}

// ============================================================================
// 10b. Ring-Aware KV Append (BF16 cache layout: [num_kv_heads, kv_cap, head_dim])
//      For local slots: is_ring=1 -> slot = (pos_offset + t) % kv_cap.
//      For full slots : is_ring=0 -> slot = pos_offset + t.
//      NOTE: for sliding ring buffers during chunked prefill, callers must ensure
//      kv_cap >= window_size + max_chunk_size (or run chunk <= kv_cap - window_size)
//      so appending the chunk does not overwrite keys still needed by earlier tokens
//      in the same chunk!
//      Launch: threads = (head_dim, num_kv_heads, seq_len)
// ============================================================================
kernel void inkling2_kv_append_bf16(
    device const bfloat*             k_in    [[buffer(0)]],
    device const bfloat*             v_in    [[buffer(1)]],
    device bfloat*                   k_cache [[buffer(2)]],
    device bfloat*                   v_cache [[buffer(3)]],
    constant Inkling2KvAppendParams& p       [[buffer(4)]],
    uint3                            gid     [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    if (d >= p.head_dim || h >= p.num_kv_heads || t >= p.seq_len) return;

    const bool cap_pow2 = (p.kv_cap & (p.kv_cap - 1u)) == 0u;
    const uint cap_mask = p.kv_cap - 1u;
    const uint pos = p.pos_offset + t;
    const uint slot = ink_kv_slot(pos, p.kv_cap, p.is_ring, cap_pow2, cap_mask);

    const ulong src_idx = (static_cast<ulong>(t) * p.num_kv_heads + h) * p.head_dim + d;
    const ulong dst_idx = (static_cast<ulong>(h) * p.kv_cap + slot) * p.head_dim + d;

    k_cache[dst_idx] = k_in[src_idx];
    v_cache[dst_idx] = v_in[src_idx];
}

// ============================================================================
// 10c. Inkling-2 Attention (NO RoPE, ring-buffered sliding window,
//      hidden-state relative position bias, per-token attention sink in FP32)
//      q          : [T, Hq, D] BF16
//      k_cache    : [Hkv, kv_cap, D] BF16
//      v_cache    : [Hkv, kv_cap, D] BF16
//      rel_logits : [T, Hq, rel_extent] FP32 (ignored when rel_extent == 0)
//      sinks      : [T, Hq] BF16
//      out        : [T, Hq, D] BF16
//      Launch: threadgroups = (num_q_heads, seq_len, 1), threads = (32, NUM_SGS, 1) (NUM_SGS <= 8)
// ============================================================================
kernel void inkling2_attention_bf16(
    device const bfloat*              q          [[buffer(0)]],
    device const bfloat*              k_cache    [[buffer(1)]],
    device const bfloat*              v_cache    [[buffer(2)]],
    device const float*               rel_logits [[buffer(3)]],
    device const bfloat*              sinks      [[buffer(4)]],
    device bfloat*                    out        [[buffer(5)]],
    constant Inkling2AttentionParams& p          [[buffer(6)]],
    uint2                             tgpig      [[threadgroup_position_in_grid]],
    uint                              sg_id      [[simdgroup_index_in_threadgroup]],
    uint                              lane       [[thread_index_in_simdgroup]],
    uint                              num_sgs    [[simdgroups_per_threadgroup]])
{
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8 * 128];

    const uint qh = tgpig.x;
    const uint t  = tgpig.y;
    if (qh >= p.num_q_heads || t >= p.seq_len) return;

    const uint gqa_ratio = p.num_q_heads / p.num_kv_heads;
    const uint kvh = qh / gqa_ratio;
    const uint D = p.head_dim;

    const uint q_pos = p.pos_offset + t;
    const uint kv_len = q_pos + 1u;
    const uint k_start = (p.window_size > 0u && kv_len > p.window_size)
                             ? (kv_len - p.window_size)
                             : 0u;

    const bool cap_pow2 = (p.kv_cap & (p.kv_cap - 1u)) == 0u;
    const uint cap_mask = p.kv_cap - 1u;

    device const bfloat* q_ptr   = q + (static_cast<ulong>(t) * p.num_q_heads + qh) * D;
    device const bfloat* k_base  = k_cache + (static_cast<ulong>(kvh) * p.kv_cap) * D;
    device const bfloat* v_base  = v_cache + (static_cast<ulong>(kvh) * p.kv_cap) * D;
    device const float*  rel_row = (p.rel_extent > 0u)
                                       ? (rel_logits + (static_cast<ulong>(t) * p.num_q_heads + qh) * p.rel_extent)
                                       : nullptr;
    const float sink_val = float(sinks[static_cast<ulong>(t) * p.num_q_heads + qh]);
    device bfloat* o_ptr = out + (static_cast<ulong>(t) * p.num_q_heads + qh) * D;

    if (D == 128u) {
        device const bfloat4* q_v = reinterpret_cast<device const bfloat4*>(q_ptr);
        const float4 q_reg = float4(q_v[lane]);
        float4 o_reg = float4(0.0f);

        // Single SIMD-group seeds online softmax directly with the sink logit (V=0).
        float m = (num_sgs == 1u) ? sink_val : -INFINITY;
        float l_sum = (num_sgs == 1u) ? 1.0f : 0.0f;

        for (uint k_pos = k_start + sg_id; k_pos < kv_len; k_pos += num_sgs) {
            const uint slot = ink_kv_slot(k_pos, p.kv_cap, p.is_ring, cap_pow2, cap_mask);
            device const bfloat4* k_row = reinterpret_cast<device const bfloat4*>(k_base + static_cast<ulong>(slot) * 128u);
            device const bfloat4* v_row = reinterpret_cast<device const bfloat4*>(v_base + static_cast<ulong>(slot) * 128u);

            float score = simd_sum(dot(q_reg, float4(k_row[lane]))) * p.scale;
            const uint dist = q_pos - k_pos;
            if (dist < p.rel_extent) {
                score += rel_row[dist];
            }

            if (l_sum == 0.0f) {
                m = score;
                l_sum = 1.0f;
                o_reg = float4(v_row[lane]);
            } else {
                const float new_m = max(m, score);
                const float exp_old = ink_safe_exp_neg(m - new_m);
                const float exp_new = ink_safe_exp_neg(score - new_m);
                l_sum = l_sum * exp_old + exp_new;
                m = new_m;
                o_reg = o_reg * exp_old + exp_new * float4(v_row[lane]);
            }
        }

        if (num_sgs == 1u) {
            const float inv_l = 1.0f / l_sum;
            device bfloat* dst = o_ptr + 4u * lane;
            dst[0] = bfloat(o_reg.x * inv_l);
            dst[1] = bfloat(o_reg.y * inv_l);
            dst[2] = bfloat(o_reg.z * inv_l);
            dst[3] = bfloat(o_reg.w * inv_l);
            return;
        }

        if (lane == 0u) {
            tg_m[sg_id] = m;
            tg_l[sg_id] = l_sum;
        }
        threadgroup float* o_dst = tg_o + sg_id * 128u + 4u * lane;
        o_dst[0] = o_reg.x;
        o_dst[1] = o_reg.y;
        o_dst[2] = o_reg.z;
        o_dst[3] = o_reg.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            float m_all = sink_val;
            for (uint s = 0u; s < num_sgs; ++s) {
                if (tg_l[s] > 0.0f) m_all = max(m_all, tg_m[s]);
            }
            float l_all = ink_safe_exp_neg(sink_val - m_all);
            float4 o_all = float4(0.0f);
            for (uint s = 0u; s < num_sgs; ++s) {
                if (tg_l[s] > 0.0f) {
                    const float w = ink_safe_exp_neg(tg_m[s] - m_all);
                    l_all += tg_l[s] * w;
                    threadgroup const float* src = tg_o + s * 128u + 4u * lane;
                    o_all += float4(src[0], src[1], src[2], src[3]) * w;
                }
            }
            const float inv_l = 1.0f / l_all;
            device bfloat* dst = o_ptr + 4u * lane;
            dst[0] = bfloat(o_all.x * inv_l);
            dst[1] = bfloat(o_all.y * inv_l);
            dst[2] = bfloat(o_all.z * inv_l);
            dst[3] = bfloat(o_all.w * inv_l);
        }
        return;
    }

    // Generic fallback for arbitrary head_dim <= 256 (e.g. small unit tests).
    if (sg_id != 0u) return;
    float q_reg[8];
    float o_reg[8];
    const uint n_reg = (D + 31u) / 32u;
    for (uint r = 0u; r < n_reg; ++r) {
        const uint d = r * 32u + lane;
        q_reg[r] = (d < D) ? float(q_ptr[d]) : 0.0f;
        o_reg[r] = 0.0f;
    }
    float m = sink_val;
    float l_sum = 1.0f;
    for (uint k_pos = k_start; k_pos < kv_len; ++k_pos) {
        const uint slot = ink_kv_slot(k_pos, p.kv_cap, p.is_ring, cap_pow2, cap_mask);
        device const bfloat* k_row = k_base + static_cast<ulong>(slot) * D;
        device const bfloat* v_row = v_base + static_cast<ulong>(slot) * D;

        float dot_val = 0.0f;
        for (uint r = 0u; r < n_reg; ++r) {
            const uint d = r * 32u + lane;
            if (d < D) dot_val = fma(q_reg[r], float(k_row[d]), dot_val);
        }
        float score = simd_sum(dot_val) * p.scale;
        const uint dist = q_pos - k_pos;
        if (dist < p.rel_extent) {
            score += rel_row[dist];
        }
        const float new_m = max(m, score);
        const float exp_old = ink_safe_exp_neg(m - new_m);
        const float exp_new = ink_safe_exp_neg(score - new_m);
        l_sum = l_sum * exp_old + exp_new;
        m = new_m;
        for (uint r = 0u; r < n_reg; ++r) {
            const uint d = r * 32u + lane;
            if (d < D) o_reg[r] = o_reg[r] * exp_old + exp_new * float(v_row[d]);
        }
    }
    const float inv_l = 1.0f / l_sum;
    for (uint r = 0u; r < n_reg; ++r) {
        const uint d = r * 32u + lane;
        if (d < D) o_ptr[d] = bfloat(o_reg[r] * inv_l);
    }
}

// ============================================================================
// 10d. GQA-Grouped Split-K FlashDecoding for Inkling-2 (Decode T == 1, D == 128)
//      Pass 1: threadgroups = (num_kv_heads, num_splits, 1), threads = (32, min(gqa_ratio, 8), 1)
//      Pass 2: threadgroups = (num_q_heads, 1, 1), threads = (32, 1, 1)
// ============================================================================
kernel void inkling2_attention_decode_split_bf16(
    device const bfloat*                   q          [[buffer(0)]],
    device const bfloat*                   k_cache    [[buffer(1)]],
    device const bfloat*                   v_cache    [[buffer(2)]],
    device const float*                    rel_logits [[buffer(3)]],
    device float*                          partial_o  [[buffer(4)]], // [Hq, num_splits, 128]
    device float*                          partial_m  [[buffer(5)]], // [Hq, num_splits]
    device float*                          partial_l  [[buffer(6)]], // [Hq, num_splits]
    constant Inkling2AttentionSplitParams& p          [[buffer(7)]],
    uint2                                  tgpig      [[threadgroup_position_in_grid]],
    uint                                   sg_id      [[simdgroup_index_in_threadgroup]],
    uint                                   lane       [[thread_index_in_simdgroup]],
    uint                                   num_sgs    [[simdgroups_per_threadgroup]])
{
    constexpr uint BKV = 16u;
    threadgroup bfloat Ks[BKV * 128];
    threadgroup bfloat Vs[BKV * 128];

    const uint kvh = tgpig.x;
    const uint split_id = tgpig.y;
    if (kvh >= p.num_kv_heads || split_id >= p.num_splits || p.head_dim != 128u || p.kv_len == 0u) return;

    const uint gqa_ratio = p.num_q_heads / p.num_kv_heads;
    const uint q_pos = p.kv_len - 1u;
    const uint win_start = (p.window_size > 0u && p.kv_len > p.window_size)
                               ? (p.kv_len - p.window_size)
                               : 0u;
    const uint active_len = p.kv_len - win_start;
    const uint chunk = (active_len + p.num_splits - 1u) / p.num_splits;
    const uint s_start = win_start + split_id * chunk;
    const uint s_end   = min(s_start + chunk, p.kv_len);

    if (s_start >= s_end) {
        for (uint g = sg_id; g < gqa_ratio; g += num_sgs) {
            const uint qh = kvh * gqa_ratio + g;
            if (lane == 0u) {
                partial_m[qh * p.num_splits + split_id] = -INFINITY;
                partial_l[qh * p.num_splits + split_id] = 0.0f;
            }
        }
        return;
    }

    const bool cap_pow2 = (p.kv_cap & (p.kv_cap - 1u)) == 0u;
    const uint cap_mask = p.kv_cap - 1u;
    device const bfloat* k_base = k_cache + static_cast<ulong>(kvh) * p.kv_cap * 128ul;
    device const bfloat* v_base = v_cache + static_cast<ulong>(kvh) * p.kv_cap * 128ul;

    const uint tid = sg_id * 32u + lane;
    const uint tg_threads = num_sgs * 32u;

    for (uint g_base = 0u; g_base < gqa_ratio; g_base += num_sgs) {
        const uint g = g_base + sg_id;
        const bool active_q = (g < gqa_ratio);
        const uint qh = kvh * gqa_ratio + min(g, gqa_ratio - 1u);
        device const bfloat4* q_v = reinterpret_cast<device const bfloat4*>(q + static_cast<ulong>(qh) * 128u);
        const float4 q_reg = active_q ? float4(q_v[lane]) : float4(0.0f);
        device const float* rel_row = (p.rel_extent > 0u)
                                          ? (rel_logits + static_cast<ulong>(qh) * p.rel_extent)
                                          : nullptr;

        float4 o_reg = float4(0.0f);
        float m = -INFINITY;
        float l_sum = 0.0f;

        for (uint s0 = s_start; s0 < s_end; s0 += BKV) {
            const uint tile_len = min(BKV, s_end - s0);
            const uint total_v4 = tile_len * 32u;
            for (uint idx = tid; idx < total_v4; idx += tg_threads) {
                const uint row = idx >> 5u;
                const uint col = idx & 31u;
                const uint slot = ink_kv_slot(s0 + row, p.kv_cap, p.is_ring, cap_pow2, cap_mask);
                device const bfloat4* k_src = reinterpret_cast<device const bfloat4*>(k_base + static_cast<ulong>(slot) * 128u);
                device const bfloat4* v_src = reinterpret_cast<device const bfloat4*>(v_base + static_cast<ulong>(slot) * 128u);
                reinterpret_cast<threadgroup bfloat4*>(Ks + row * 128u)[col] = k_src[col];
                reinterpret_cast<threadgroup bfloat4*>(Vs + row * 128u)[col] = v_src[col];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_q) {
                for (uint j = 0u; j < tile_len; ++j) {
                    const uint k_pos = s0 + j;
                    threadgroup const bfloat4* k_row = reinterpret_cast<threadgroup const bfloat4*>(Ks + j * 128u);
                    threadgroup const bfloat4* v_row = reinterpret_cast<threadgroup const bfloat4*>(Vs + j * 128u);

                    float score = simd_sum(dot(q_reg, float4(k_row[lane]))) * p.scale;
                    const uint dist = q_pos - k_pos;
                    if (dist < p.rel_extent) {
                        score += rel_row[dist];
                    }

                    if (l_sum == 0.0f) {
                        m = score;
                        l_sum = 1.0f;
                        o_reg = float4(v_row[lane]);
                    } else {
                        const float new_m = max(m, score);
                        const float exp_old = ink_safe_exp_neg(m - new_m);
                        const float exp_new = ink_safe_exp_neg(score - new_m);
                        l_sum = l_sum * exp_old + exp_new;
                        m = new_m;
                        o_reg = o_reg * exp_old + exp_new * float4(v_row[lane]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_q) {
            if (lane == 0u) {
                partial_m[qh * p.num_splits + split_id] = m;
                partial_l[qh * p.num_splits + split_id] = l_sum;
            }
            device float* o_dst = partial_o + (static_cast<ulong>(qh) * p.num_splits + split_id) * 128u + 4u * lane;
            o_dst[0] = o_reg.x;
            o_dst[1] = o_reg.y;
            o_dst[2] = o_reg.z;
            o_dst[3] = o_reg.w;
        }
    }
}

kernel void inkling2_attention_decode_reduce_bf16(
    device const float*                    partial_o [[buffer(0)]],
    device const float*                    partial_m [[buffer(1)]],
    device const float*                    partial_l [[buffer(2)]],
    device const bfloat*                   sinks     [[buffer(3)]], // [Hq] BF16
    device bfloat*                         out       [[buffer(4)]], // [Hq, 128] BF16
    constant Inkling2AttentionSplitParams& p         [[buffer(5)]],
    uint                                   qh        [[threadgroup_position_in_grid]],
    uint                                   lane      [[thread_index_in_simdgroup]])
{
    if (qh >= p.num_q_heads || p.head_dim != 128u) return;

    const float sink_val = float(sinks[qh]);
    float m_all = sink_val;
    for (uint s = 0u; s < p.num_splits; ++s) {
        if (partial_l[qh * p.num_splits + s] > 0.0f) {
            m_all = max(m_all, partial_m[qh * p.num_splits + s]);
        }
    }

    float l_all = ink_safe_exp_neg(sink_val - m_all);
    float4 o_all = float4(0.0f);
    for (uint s = 0u; s < p.num_splits; ++s) {
        const float ls = partial_l[qh * p.num_splits + s];
        if (ls > 0.0f) {
            const float w = ink_safe_exp_neg(partial_m[qh * p.num_splits + s] - m_all);
            l_all += ls * w;
            device const float* src = partial_o + (static_cast<ulong>(qh) * p.num_splits + s) * 128u + 4u * lane;
            o_all += float4(src[0], src[1], src[2], src[3]) * w;
        }
    }

    const float inv_l = 1.0f / l_all;
    device bfloat* dst = out + static_cast<ulong>(qh) * 128u + 4u * lane;
    dst[0] = bfloat(o_all.x * inv_l);
    dst[1] = bfloat(o_all.y * inv_l);
    dst[2] = bfloat(o_all.z * inv_l);
    dst[3] = bfloat(o_all.w * inv_l);
}

// ============================================================================
// 11. Attention Sigmoid Output Gate
//     out[i] = bfloat(float(attn_out[i]) * sigmoid(float(gate_logits[i])))
//     In-place (out == attn_out) is safe.
//     Launch: threads = (n, 1, 1)
// ============================================================================
kernel void inkling2_attn_gate_bf16(
    device const bfloat*       attn_out    [[buffer(0)]],
    device const bfloat*       gate_logits [[buffer(1)]],
    device bfloat*             out         [[buffer(2)]],
    constant Inkling2ElemParams& p         [[buffer(3)]],
    uint                       gid         [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    const float g = ink_sigmoid(float(gate_logits[gid]));
    out[gid] = bfloat(float(attn_out[gid]) * g);
}

// ============================================================================
// 12. Block Attention Residuals (attn_res) & Loop Message Retrieval
//     Stacks S = num_blocks + 1 states: [block_states[0..M-1], partial_state].
//     Applies weightless RMSNorm_0 in FP32 to each state, attends using learned
//     F32 queries (Q in {1, 3, 4}) scaled by 1/sqrt(H), softmax over S, outputs
//     out[q_idx, t, d] = bfloat(sum_s prob[q_idx, s] * norm_s[d]).
//     block_states  : [M, T, H] BF16 (may be dummy when M == 0)
//     partial_state : [T, H] BF16
//     queries       : [Q, H] F32
//     out           : [Q, T, H] BF16
//     Launch: threadgroups = (seq_len, 1, 1), threads = (256, 1, 1)
// ============================================================================
kernel void inkling2_attn_res_bf16(
    device const bfloat*          block_states  [[buffer(0)]],
    device const bfloat*          partial_state [[buffer(1)]],
    device const float*           queries       [[buffer(2)]],
    device bfloat*                out           [[buffer(3)]],
    constant Inkling2AttnResParams& p           [[buffer(4)]],
    uint                          t             [[threadgroup_position_in_grid]],
    uint                          tid           [[thread_index_in_threadgroup]],
    uint                          tg_size       [[threads_per_threadgroup]],
    uint                          sg_id         [[simdgroup_index_in_threadgroup]],
    uint                          lane_id       [[thread_index_in_simdgroup]],
    uint                          num_sgs       [[simdgroups_per_threadgroup]])
{
    if (t >= p.seq_len) return;
    const uint M = p.num_blocks;
    const uint S = M + 1u;
    const uint Q = p.num_queries;
    const uint H = p.hidden_size;
    if (S > 16u || Q == 0u || Q > 4u || H == 0u) return;

    threadgroup float tg_inv_rms[16];
    threadgroup float tg_weights[4 * 16];
    threadgroup float tg_red[32];

    const ulong T = static_cast<ulong>(p.seq_len);

    // 1. Compute per-state weightless RMSNorm scale & query dot products in FP32.
    for (uint s = 0u; s < S; ++s) {
        device const bfloat* src = (s < M)
            ? (block_states + (static_cast<ulong>(s) * T + t) * H)
            : (partial_state + static_cast<ulong>(t) * H);

        float sum_sq = 0.0f;
        for (uint d = tid; d < H; d += tg_size) {
            const float v = float(src[d]);
            sum_sq = fma(v, v, sum_sq);
        }
        sum_sq = simd_sum(sum_sq);
        if (lane_id == 0u) tg_red[sg_id] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            float total = (lane_id < num_sgs) ? tg_red[lane_id] : 0.0f;
            total = simd_sum(total);
            if (lane_id == 0u) {
                tg_inv_rms[s] = rsqrt(total / float(H) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = tg_inv_rms[s];

        for (uint q_idx = 0u; q_idx < Q; ++q_idx) {
            device const float* q_ptr = queries + static_cast<ulong>(q_idx) * H;
            float dot_val = 0.0f;
            for (uint d = tid; d < H; d += tg_size) {
                dot_val = fma(float(src[d]) * inv_rms, q_ptr[d], dot_val);
            }
            dot_val = simd_sum(dot_val);
            if (lane_id == 0u) tg_red[sg_id] = dot_val;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_id == 0u) {
                float total = (lane_id < num_sgs) ? tg_red[lane_id] : 0.0f;
                total = simd_sum(total);
                if (lane_id == 0u) {
                    tg_weights[q_idx * 16u + s] = total * p.scale;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 2. Softmax over S for each query (in single SIMD-group 0).
    if (sg_id == 0u && lane_id == 0u) {
        for (uint q_idx = 0u; q_idx < Q; ++q_idx) {
            threadgroup float* row = tg_weights + q_idx * 16u;
            float max_v = -INFINITY;
            for (uint s = 0u; s < S; ++s) max_v = max(max_v, row[s]);
            float sum_e = 0.0f;
            for (uint s = 0u; s < S; ++s) {
                const float e = ink_safe_exp_neg(row[s] - max_v);
                row[s] = e;
                sum_e += e;
            }
            const float inv_sum = 1.0f / sum_e;
            for (uint s = 0u; s < S; ++s) row[s] *= inv_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Weighted sum of RMSNorm_0(state[s]) in FP32, cast once to BF16.
    for (uint d = tid; d < H; d += tg_size) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint s = 0u; s < S; ++s) {
            device const bfloat* src = (s < M)
                ? (block_states + (static_cast<ulong>(s) * T + t) * H)
                : (partial_state + static_cast<ulong>(t) * H);
            const float v = float(src[d]) * tg_inv_rms[s];
            for (uint q_idx = 0u; q_idx < Q; ++q_idx) {
                acc[q_idx] = fma(tg_weights[q_idx * 16u + s], v, acc[q_idx]);
            }
        }
        for (uint q_idx = 0u; q_idx < Q; ++q_idx) {
            out[(static_cast<ulong>(q_idx) * T + t) * H + d] = bfloat(acc[q_idx]);
        }
    }
}

// ============================================================================
// 13. Loop Message Gate
//     Prep: out[t, 0..H-1] = RMSNorm_0(h[t]), out[t, H..2H-1] = RMSNorm_0(msg[t])
//     Mix : out = (1 - tanh(forget_logits)) * h + tanh(gain_logits) * msg
//     (fast_math-safe clamped tanh; all arithmetic in FP32, cast once to BF16)
// ============================================================================
kernel void inkling2_message_gate_prep_bf16(
    device const bfloat*          h       [[buffer(0)]], // [T, H]
    device const bfloat*          msg     [[buffer(1)]], // [T, H]
    device bfloat*                out     [[buffer(2)]], // [T, 2*H]
    constant Inkling2RmsNormParams& p     [[buffer(3)]],
    uint                          t       [[threadgroup_position_in_grid]],
    uint                          tid     [[thread_index_in_threadgroup]],
    uint                          tg_size [[threads_per_threadgroup]],
    uint                          sg_id   [[simdgroup_index_in_threadgroup]],
    uint                          lane_id [[thread_index_in_simdgroup]],
    uint                          num_sgs [[simdgroups_per_threadgroup]])
{
    if (t >= p.rows) return;
    const uint H = p.hidden_size;
    threadgroup float tg_red[32];
    threadgroup float tg_inv_h;
    threadgroup float tg_inv_m;

    device const bfloat* h_row = h + static_cast<ulong>(t) * H;
    device const bfloat* m_row = msg + static_cast<ulong>(t) * H;
    device bfloat* o_row = out + static_cast<ulong>(t) * (2ul * H);

    float sq_h = 0.0f;
    float sq_m = 0.0f;
    for (uint d = tid; d < H; d += tg_size) {
        const float hv = float(h_row[d]);
        const float mv = float(m_row[d]);
        sq_h = fma(hv, hv, sq_h);
        sq_m = fma(mv, mv, sq_m);
    }
    sq_h = simd_sum(sq_h);
    if (lane_id == 0u) tg_red[sg_id] = sq_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = (lane_id < num_sgs) ? tg_red[lane_id] : 0.0f;
        tot = simd_sum(tot);
        if (lane_id == 0u) tg_inv_h = rsqrt(tot / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sq_m = simd_sum(sq_m);
    if (lane_id == 0u) tg_red[sg_id] = sq_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = (lane_id < num_sgs) ? tg_red[lane_id] : 0.0f;
        tot = simd_sum(tot);
        if (lane_id == 0u) tg_inv_m = rsqrt(tot / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_h = tg_inv_h;
    const float inv_m = tg_inv_m;
    for (uint d = tid; d < H; d += tg_size) {
        o_row[d]     = bfloat(float(h_row[d]) * inv_h);
        o_row[H + d] = bfloat(float(m_row[d]) * inv_m);
    }
}

kernel void inkling2_message_gate_bf16(
    device const bfloat*       h             [[buffer(0)]], // [T, H]
    device const bfloat*       msg           [[buffer(1)]], // [T, H]
    device const bfloat*       forget_logits [[buffer(2)]], // [T, H]
    device const bfloat*       gain_logits   [[buffer(3)]], // [T, H]
    device bfloat*             out           [[buffer(4)]], // [T, H] (in-place out==h safe)
    constant Inkling2ElemParams& p           [[buffer(5)]],
    uint                       gid           [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    const float f = ink_tanh(float(forget_logits[gid]));
    const float g = ink_tanh(float(gain_logits[gid]));
    out[gid] = bfloat((1.0f - f) * float(h[gid]) + g * float(msg[gid]));
}

kernel void inkling2_message_gate_f32logits_bf16(
    device const bfloat*       h             [[buffer(0)]], // [T, H]
    device const bfloat*       msg           [[buffer(1)]], // [T, H]
    device const float*        forget_logits [[buffer(2)]], // [T, H] F32
    device const float*        gain_logits   [[buffer(3)]], // [T, H] F32
    device bfloat*             out           [[buffer(4)]], // [T, H] (in-place out==h safe)
    constant Inkling2ElemParams& p           [[buffer(5)]],
    uint                       gid           [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    const float f = ink_tanh(forget_logits[gid]);
    const float g = ink_tanh(gain_logits[gid]);
    out[gid] = bfloat((1.0f - f) * float(h[gid]) + g * float(msg[gid]));
}

// ============================================================================
// 14. Utility Helpers (FP32-accurate RMSNorm, Weightless RMSNorm, Add, Softcap)
// ============================================================================

// Exact Inkling2LoopRMSNorm: computes (x * rsqrt(mean(x^2)+eps)) * weight in FP32,
// casts ONCE to BF16 (unlike transformer.metal::rmsnorm_bf16 which rounds twice).
// Launch: threadgroups = (rows, 1, 1), threads = (256, 1, 1)
kernel void inkling2_rmsnorm_bf16(
    device const bfloat*            x       [[buffer(0)]],
    device const bfloat*            weight  [[buffer(1)]],
    device bfloat*                  out     [[buffer(2)]],
    constant Inkling2RmsNormParams& p       [[buffer(3)]],
    uint                            row     [[threadgroup_position_in_grid]],
    uint                            tid     [[thread_index_in_threadgroup]],
    uint                            tg_size [[threads_per_threadgroup]],
    uint                            sg_id   [[simdgroup_index_in_threadgroup]],
    uint                            lane_id [[thread_index_in_simdgroup]],
    uint                            num_sgs [[simdgroups_per_threadgroup]])
{
    if (row >= p.rows) return;
    const uint H = p.hidden_size;
    threadgroup float tg_red[32];
    device const bfloat* x_row = x + static_cast<ulong>(row) * H;
    device bfloat* o_row = out + static_cast<ulong>(row) * H;

    float sum_sq = 0.0f;
    for (uint d = tid; d < H; d += tg_size) {
        const float v = float(x_row[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane_id == 0u) tg_red[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float total = (lane_id < num_sgs) ? tg_red[lane_id] : 0.0f;
        total = simd_sum(total);
        if (lane_id == 0u) tg_red[0] = rsqrt(total / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = tg_red[0];
    for (uint d = tid; d < H; d += tg_size) {
        o_row[d] = bfloat((float(x_row[d]) * inv_rms) * float(weight[d]));
    }
}

// Weightless RMSNorm_0 across hidden_size.
// Launch: threadgroups = (rows, 1, 1), threads = (256, 1, 1)
kernel void inkling2_unweighted_rmsnorm_bf16(
    device const bfloat*            x       [[buffer(0)]],
    device bfloat*                  out     [[buffer(1)]],
    constant Inkling2RmsNormParams& p       [[buffer(2)]],
    uint                            row     [[threadgroup_position_in_grid]],
    uint                            tid     [[thread_index_in_threadgroup]],
    uint                            tg_size [[threads_per_threadgroup]],
    uint                            sg_id   [[simdgroup_index_in_threadgroup]],
    uint                            lane_id [[thread_index_in_simdgroup]],
    uint                            num_sgs [[simdgroups_per_threadgroup]])
{
    if (row >= p.rows) return;
    const uint H = p.hidden_size;
    threadgroup float tg_red[32];
    device const bfloat* x_row = x + static_cast<ulong>(row) * H;
    device bfloat* o_row = out + static_cast<ulong>(row) * H;

    float sum_sq = 0.0f;
    for (uint d = tid; d < H; d += tg_size) {
        const float v = float(x_row[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane_id == 0u) tg_red[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float total = (lane_id < num_sgs) ? tg_red[lane_id] : 0.0f;
        total = simd_sum(total);
        if (lane_id == 0u) tg_red[0] = rsqrt(total / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = tg_red[0];
    for (uint d = tid; d < H; d += tg_size) {
        o_row[d] = bfloat(float(x_row[d]) * inv_rms);
    }
}

// Elementwise BF16 add with FP32 intermediate (in-place safe).
// Launch: threads = (n, 1, 1)
kernel void inkling2_add_bf16(
    device const bfloat*         a   [[buffer(0)]],
    device const bfloat*         b   [[buffer(1)]],
    device bfloat*               out [[buffer(2)]],
    constant Inkling2ElemParams& p   [[buffer(3)]],
    uint                         gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    out[gid] = bfloat(float(a[gid]) + float(b[gid]));
}

// Final logit softcap: out[i] = cap * tanh(x[i] / cap) (in-place safe, cap=30.0).
// Launch: threads = (n, 1, 1)
kernel void inkling2_softcap_f32(
    device const float*             x   [[buffer(0)]],
    device float*                   out [[buffer(1)]],
    constant Inkling2SoftcapParams& p   [[buffer(2)]],
    uint                            gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    out[gid] = ink_softcap(x[gid], p.cap);
}

kernel void inkling2_softcap_bf16_to_f32(
    device const bfloat*            x   [[buffer(0)]],
    device float*                   out [[buffer(1)]],
    constant Inkling2SoftcapParams& p   [[buffer(2)]],
    uint                            gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    out[gid] = ink_softcap(float(x[gid]), p.cap);
}


// ============================================================================
// Phase 3: Inkling-2-Mini Vision Tower (ViT) Kernels
// Auto-prepended with common.metal, compiled with fast_math=true.
// All activations BF16, FP32 accumulation.
// ============================================================================

struct Inkling2LayerNormParams {
    uint  rows;
    uint  hidden_size;
    float eps;           // 1e-5 for Inkling-2 ViT
};

struct Inkling2VitPosParams {
    uint num_patches;    // 4 * rows * cols
    uint grid_h;         // 2 * rows
    uint grid_w;         // 2 * cols
    uint hidden_size;    // 1024
    uint pos_side;       // 32
};

struct Inkling2VitRopeParams {
    uint  seq_len;       // 1 + 4 * rows * cols (CLS at index 0)
    uint  grid_h;        // 2 * rows
    uint  grid_w;        // 2 * cols
    uint  num_heads;     // 16
    uint  head_dim;      // 64 (must be multiple of 4)
    float rope_theta;    // 10000.0
};

struct Inkling2VitAttnParams {
    uint  seq_len;       // 1 + 4 * rows * cols
    uint  num_heads;     // 16
    uint  head_dim;      // 64
    float scale;         // 1/sqrt(64) = 0.125
};

struct Inkling2LayerScaleParams {
    uint rows;           // seq_len
    uint hidden_size;    // 1024
};

struct Inkling2VitMergeParams {
    uint num_tokens;     // rows * cols
    uint hidden_size;    // 1024 (output row width = 4 * hidden_size)
};

struct Inkling2SpliceParams {
    uint seq_len;        // T
    uint hidden_size;    // H (2304)
};

// Accurate, fast_math-safe erf(x) (Abramowitz & Stegun 7.1.26, max |err| < 1.5e-7).
inline float ink_erf(float x) {
    if (x >= 6.0f) return 1.0f;
    if (x <= -6.0f) return -1.0f;
    const float ax = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                         - 0.284496736f) * t + 0.254829592f) * t;
    const float e = 1.0f - poly * exp(-ax * ax);
    return (x < 0.0f) ? -e : e;
}

inline float ink_exact_gelu(float x) {
    if (x >= 8.0f) return x;
    if (x <= -8.0f) return 0.0f;
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + ink_erf(x * kInvSqrt2));
}

// ============================================================================
// V1. Standard LayerNorm (two-pass FP32 mean/variance, weight + bias)
//     out[t, d] = bfloat(((x[t, d] - mean) * rsqrt(var + eps)) * weight[d] + bias[d])
//     In-place (out == x) is safe.
//     Launch: threadgroups = (rows, 1, 1), threads = (256, 1, 1)
// ============================================================================
kernel void inkling2_layernorm_bf16(
    device const bfloat*              x       [[buffer(0)]],
    device const bfloat*              weight  [[buffer(1)]],
    device const bfloat*              bias    [[buffer(2)]],
    device bfloat*                    out     [[buffer(3)]],
    constant Inkling2LayerNormParams& p       [[buffer(4)]],
    uint                              row     [[threadgroup_position_in_grid]],
    uint                              tid     [[thread_index_in_threadgroup]],
    uint                              tg_size [[threads_per_threadgroup]],
    uint                              sg_id   [[simdgroup_index_in_threadgroup]],
    uint                              lane_id [[thread_index_in_simdgroup]],
    uint                              num_sgs [[simdgroups_per_threadgroup]])
{
    if (row >= p.rows || p.hidden_size == 0u) return;
    const uint H = p.hidden_size;
    const float inv_H = 1.0f / float(H);
    threadgroup float tg_red[32];
    threadgroup float tg_mean;
    threadgroup float tg_inv_std;

    device const bfloat* x_row = x + static_cast<ulong>(row) * H;
    device bfloat* o_row = out + static_cast<ulong>(row) * H;

    float sum = 0.0f;
    for (uint d = tid; d < H; d += tg_size) {
        sum += float(x_row[d]);
    }
    sum = simd_sum(sum);
    if (lane_id == 0u) tg_red[sg_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = (lane_id < num_sgs) ? tg_red[lane_id] : 0.0f;
        tot = simd_sum(tot);
        if (lane_id == 0u) tg_mean = tot * inv_H;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = tg_mean;

    float sum_sq = 0.0f;
    for (uint d = tid; d < H; d += tg_size) {
        const float diff = float(x_row[d]) - mean;
        sum_sq = fma(diff, diff, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane_id == 0u) tg_red[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        float tot = (lane_id < num_sgs) ? tg_red[lane_id] : 0.0f;
        tot = simd_sum(tot);
        if (lane_id == 0u) tg_inv_std = rsqrt(tot * inv_H + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = tg_inv_std;

    for (uint d = tid; d < H; d += tg_size) {
        const float n = (float(x_row[d]) - mean) * inv_std;
        o_row[d] = bfloat(fma(n, float(weight[d]), float(bias[d])));
    }
}

// ============================================================================
// V2. Prepend CLS + Add Bilinear-Interpolated 2D Position Embedding
//     align_corners=False, border-clamped, block-major 2x2 patch ordering.
//     patch_embeds  : [4*N_tok, D] BF16
//     pos_emb_table : [pos_side*pos_side, D] BF16
//     class_embed   : [D] BF16
//     cls_pos_embed : [D] BF16
//     out           : [1 + 4*N_tok, D] BF16
//     Launch: threadgroups = (ceil(D / 256), 1 + num_patches, 1), threads = (256, 1, 1)
// ============================================================================
kernel void inkling2_vit_pos_add_cls_bf16(
    device const bfloat*          patch_embeds  [[buffer(0)]],
    device const bfloat*          pos_emb_table [[buffer(1)]],
    device const bfloat*          class_embed   [[buffer(2)]],
    device const bfloat*          cls_pos_embed [[buffer(3)]],
    device bfloat*                out           [[buffer(4)]],
    constant Inkling2VitPosParams& p            [[buffer(5)]],
    uint2                         gid           [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    const uint total_tokens = 1u + p.num_patches;
    if (d >= p.hidden_size || t >= total_tokens) return;

    const uint D = p.hidden_size;
    if (t == 0u) {
        out[d] = bfloat(float(class_embed[d]) + float(cls_pos_embed[d]));
        return;
    }

    const uint within = t - 1u;
    const uint block_w = p.grid_w >> 1u;
    const uint in_col = within & 1u;
    const uint in_row = (within >> 1u) & 1u;
    const uint blk = within >> 2u;
    const uint block_col = blk % block_w;
    const uint block_row = blk / block_w;
    const uint row = (block_row << 1u) + in_row;
    const uint col = (block_col << 1u) + in_col;

    const int side = int(p.pos_side);
    const int side_m1 = side - 1;
    const float src_h = (float(row) + 0.5f) * float(side) / float(p.grid_h) - 0.5f;
    const float src_w = (float(col) + 0.5f) * float(side) / float(p.grid_w) - 0.5f;
    const float fh = floor(src_h);
    const float fw = floor(src_w);

    const int h0 = clamp(int(fh), 0, side_m1);
    const int h1 = clamp(int(fh) + 1, 0, side_m1);
    const int w0 = clamp(int(fw), 0, side_m1);
    const int w1 = clamp(int(fw) + 1, 0, side_m1);

    const float dh = src_h - fh;
    const float dw = src_w - fw;
    const float wh0 = max(1.0f - dh, 0.0f);
    const float wh1 = max(dh, 0.0f);
    const float ww0 = max(1.0f - dw, 0.0f);
    const float ww1 = max(dw, 0.0f);

    const float p00 = float(pos_emb_table[static_cast<ulong>(h0 * side + w0) * D + d]);
    const float p01 = float(pos_emb_table[static_cast<ulong>(h0 * side + w1) * D + d]);
    const float p10 = float(pos_emb_table[static_cast<ulong>(h1 * side + w0) * D + d]);
    const float p11 = float(pos_emb_table[static_cast<ulong>(h1 * side + w1) * D + d]);

    const float pos_val = (wh0 * ww0) * p00 + (wh0 * ww1) * p01
                        + (wh1 * ww0) * p10 + (wh1 * ww1) * p11;

    out[static_cast<ulong>(t) * D + d] = bfloat(float(patch_embeds[static_cast<ulong>(within) * D + d]) + pos_val);
}

// ============================================================================
// V3. Axial 2D RoPE (in-place on [seq_len, num_heads, head_dim])
//     CLS token 0 at (0,0) -> unchanged.
//     Patches 1..4*rows*cols are 2x2 block-major, 1-indexed: (row+1, col+1).
//     Order: freq_w FIRST, then freq_h, repeat_interleave(2), interleaved pairs (-x_{2k+1}, x_{2k}).
//     Launch: threads = (head_dim / 2, num_heads, seq_len)
// ============================================================================
kernel void inkling2_vit_rope_2d_bf16(
    device bfloat*                 x [[buffer(0)]],
    constant Inkling2VitRopeParams& p [[buffer(1)]],
    uint3                          gid [[thread_position_in_grid]])
{
    const uint k = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    const uint half_dim = p.head_dim >> 1u;
    if (k >= half_dim || h >= p.num_heads || t >= p.seq_len) return;
    if (t == 0u) return;  // CLS at (0,0) -> cos=1, sin=0

    const uint within = t - 1u;
    const uint block_w = p.grid_w >> 1u;
    const uint in_col = within & 1u;
    const uint in_row = (within >> 1u) & 1u;
    const uint blk = within >> 2u;
    const uint block_col = blk % block_w;
    const uint block_row = blk / block_w;
    const uint h_pos = (block_row << 1u) + in_row + 1u;  // 1-indexed
    const uint w_pos = (block_col << 1u) + in_col + 1u;  // 1-indexed

    const uint spatial_dim = half_dim;         // head_dim / 2 (=32)
    const uint num_freqs   = half_dim >> 1u;   // head_dim / 4 (=16)
    const bool is_h = (k >= num_freqs);
    const uint fi   = is_h ? (k - num_freqs) : k;
    const float pos = float(is_h ? h_pos : w_pos);

    const float inv_freq = exp(-log(p.rope_theta) * (float(fi * 2u) / float(spatial_dim)));
    const float angle = pos * inv_freq;
    const float c = cos(angle);
    const float s = sin(angle);

    const ulong base = (static_cast<ulong>(t) * p.num_heads + h) * p.head_dim + (k << 1u);
    const float x0 = float(x[base]);
    const float x1 = float(x[base + 1u]);
    x[base]      = bfloat(x0 * c - x1 * s);
    x[base + 1u] = bfloat(x0 * s + x1 * c);
}

// ============================================================================
// V4. Bidirectional ViT Multi-Head Self-Attention (zero-spill SRAM-tiled K/V)
//     q, k, v, out : [seq_len, num_heads, head_dim] BF16
//     NO causal mask, NO RoPE, NO sink, NO rel bias.
//     Fast D == 64 path tiles BKV=16 K/V rows in threadgroup SRAM, shared across
//     all `num_sgs` query rows in the threadgroup.
//     Launch: threadgroups = (num_heads, ceil(seq_len / num_sgs), 1),
//             threads      = (32, num_sgs, 1)  (recommended num_sgs = 4 or 8)
// ============================================================================
kernel void inkling2_vit_attention_bf16(
    device const bfloat*           q       [[buffer(0)]],
    device const bfloat*           k       [[buffer(1)]],
    device const bfloat*           v       [[buffer(2)]],
    device bfloat*                 out     [[buffer(3)]],
    constant Inkling2VitAttnParams& p      [[buffer(4)]],
    uint2                          tgpig   [[threadgroup_position_in_grid]],
    uint                           sg_id   [[simdgroup_index_in_threadgroup]],
    uint                           lane    [[thread_index_in_simdgroup]],
    uint                           num_sgs [[simdgroups_per_threadgroup]])
{
    constexpr uint BKV = 16u;
    threadgroup bfloat Ks[BKV * 64];
    threadgroup bfloat Vs[BKV * 64];

    const uint h = tgpig.x;
    const uint q_idx = tgpig.y * num_sgs + sg_id;
    if (h >= p.num_heads) return;
    const bool active_q = (q_idx < p.seq_len);
    const uint D = p.head_dim;
    const uint S = p.seq_len;
    const uint H = p.num_heads;

    if (D == 64u) {
        float2 q_reg = float2(0.0f);
        if (active_q) {
            device const bfloat2* q_ptr = reinterpret_cast<device const bfloat2*>(
                q + (static_cast<ulong>(q_idx) * H + h) * 64ul);
            q_reg = float2(q_ptr[lane]);
        }

        float2 o_reg = float2(0.0f);
        float m = -INFINITY;
        float l_sum = 0.0f;

        const uint tid = sg_id * 32u + lane;
        const uint tg_threads = num_sgs * 32u;

        for (uint k0 = 0u; k0 < S; k0 += BKV) {
            const uint tile_len = min(BKV, S - k0);
            const uint total_v2 = tile_len * 32u;
            for (uint idx = tid; idx < total_v2; idx += tg_threads) {
                const uint r = idx >> 5u;
                const uint c = idx & 31u;
                const ulong kv_off = (static_cast<ulong>(k0 + r) * H + h) * 64ul;
                reinterpret_cast<threadgroup bfloat2*>(Ks + r * 64u)[c] =
                    reinterpret_cast<device const bfloat2*>(k + kv_off)[c];
                reinterpret_cast<threadgroup bfloat2*>(Vs + r * 64u)[c] =
                    reinterpret_cast<device const bfloat2*>(v + kv_off)[c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_q) {
                for (uint j = 0u; j < tile_len; ++j) {
                    threadgroup const bfloat2* k_row = reinterpret_cast<threadgroup const bfloat2*>(Ks + j * 64u);
                    threadgroup const bfloat2* v_row = reinterpret_cast<threadgroup const bfloat2*>(Vs + j * 64u);
                    const float score = simd_sum(dot(q_reg, float2(k_row[lane]))) * p.scale;
                    if (l_sum == 0.0f) {
                        m = score;
                        l_sum = 1.0f;
                        o_reg = float2(v_row[lane]);
                    } else {
                        const float new_m = max(m, score);
                        const float exp_old = ink_safe_exp_neg(m - new_m);
                        const float exp_new = ink_safe_exp_neg(score - new_m);
                        l_sum = l_sum * exp_old + exp_new;
                        m = new_m;
                        o_reg = o_reg * exp_old + exp_new * float2(v_row[lane]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_q && l_sum > 0.0f) {
            const float inv_l = 1.0f / l_sum;
            device bfloat* o_ptr = out + (static_cast<ulong>(q_idx) * H + h) * 64ul + 2u * lane;
            o_ptr[0] = bfloat(o_reg.x * inv_l);
            o_ptr[1] = bfloat(o_reg.y * inv_l);
        }
        return;
    }

    // Generic fallback for head_dim != 64 (supports D <= 256).
    if (!active_q) return;
    float q_reg[8];
    float o_reg[8];
    const uint n_reg = (D + 31u) / 32u;
    device const bfloat* q_ptr = q + (static_cast<ulong>(q_idx) * H + h) * D;
    for (uint r = 0u; r < n_reg; ++r) {
        const uint d = r * 32u + lane;
        q_reg[r] = (d < D) ? float(q_ptr[d]) : 0.0f;
        o_reg[r] = 0.0f;
    }
    float m = -INFINITY;
    float l_sum = 0.0f;
    for (uint k_idx = 0u; k_idx < S; ++k_idx) {
        device const bfloat* k_row = k + (static_cast<ulong>(k_idx) * H + h) * D;
        device const bfloat* v_row = v + (static_cast<ulong>(k_idx) * H + h) * D;
        float dot_val = 0.0f;
        for (uint r = 0u; r < n_reg; ++r) {
            const uint d = r * 32u + lane;
            if (d < D) dot_val = fma(q_reg[r], float(k_row[d]), dot_val);
        }
        const float score = simd_sum(dot_val) * p.scale;
        if (l_sum == 0.0f) {
            m = score;
            l_sum = 1.0f;
            for (uint r = 0u; r < n_reg; ++r) {
                const uint d = r * 32u + lane;
                if (d < D) o_reg[r] = float(v_row[d]);
            }
        } else {
            const float new_m = max(m, score);
            const float exp_old = ink_safe_exp_neg(m - new_m);
            const float exp_new = ink_safe_exp_neg(score - new_m);
            l_sum = l_sum * exp_old + exp_new;
            m = new_m;
            for (uint r = 0u; r < n_reg; ++r) {
                const uint d = r * 32u + lane;
                if (d < D) o_reg[r] = o_reg[r] * exp_old + exp_new * float(v_row[d]);
            }
        }
    }
    if (l_sum > 0.0f) {
        const float inv_l = 1.0f / l_sum;
        device bfloat* o_ptr = out + (static_cast<ulong>(q_idx) * H + h) * D;
        for (uint r = 0u; r < n_reg; ++r) {
            const uint d = r * 32u + lane;
            if (d < D) o_ptr[d] = bfloat(o_reg[r] * inv_l);
        }
    }
}

// ============================================================================
// V5. Exact erf GELU (in-place out == x safe)
//     out[i] = bfloat(0.5 * x[i] * (1 + erf(x[i] / sqrt(2))))
//     Launch: threads = (n, 1, 1)
// ============================================================================
kernel void inkling2_exact_gelu_bf16(
    device const bfloat*         x   [[buffer(0)]],
    device bfloat*               out [[buffer(1)]],
    constant Inkling2ElemParams& p   [[buffer(2)]],
    uint                         gid [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    out[gid] = bfloat(ink_exact_gelu(float(x[gid])));
}

// ============================================================================
// V6. LayerScale Residual Add (in-place out == x safe)
//     out[t, d] = bfloat(float(x[t, d]) + float(gamma[d]) * float(y[t, d]))
//     Launch: threads = (hidden_size, rows, 1)
// ============================================================================
kernel void inkling2_layerscale_add_bf16(
    device const bfloat*               x     [[buffer(0)]],
    device const bfloat*               y     [[buffer(1)]],
    device const bfloat*               gamma [[buffer(2)]],
    device bfloat*                     out   [[buffer(3)]],
    constant Inkling2LayerScaleParams& p     [[buffer(4)]],
    uint2                              gid   [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.hidden_size || t >= p.rows) return;
    const ulong idx = static_cast<ulong>(t) * p.hidden_size + d;
    out[idx] = bfloat(fma(float(gamma[d]), float(y[idx]), float(x[idx])));
}

// ============================================================================
// V7. ViT 2x2 Spatial Merge Concat (drops CLS token 0)
//     Input patches are already 2x2 block-major (tl, tr, bl, br) at rows 1..4*N_tok.
//     x   : [1 + 4*N_tok, D] BF16
//     out : [N_tok, 4*D] BF16
//     Launch: threads = (hidden_size, 4 * num_tokens, 1)
// ============================================================================
kernel void inkling2_vit_merge_concat_bf16(
    device const bfloat*             x   [[buffer(0)]],
    device bfloat*                   out [[buffer(1)]],
    constant Inkling2VitMergeParams& p   [[buffer(2)]],
    uint2                            gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint p_idx = gid.y;
    if (d >= p.hidden_size || p_idx >= (p.num_tokens << 2u)) return;
    out[static_cast<ulong>(p_idx) * p.hidden_size + d] =
        x[static_cast<ulong>(p_idx + 1u) * p.hidden_size + d];
}

// ============================================================================
// V8. Vision Embedding Splice (call AFTER embed_norm, BEFORE layer 0!)
//     Replaces h[t, :] with vis_embeds[vis_row_idx[t], :] whenever vis_row_idx[t] >= 0.
//     h           : [T, H] BF16 (updated in-place)
//     vis_embeds  : [total_vis_tokens, H] BF16
//     vis_row_idx : [T] int32 (-1 = keep text embedding; >=0 = row in vis_embeds)
//     Launch: threads = (hidden_size, seq_len, 1)
// ============================================================================
kernel void inkling2_splice_vision_bf16(
    device bfloat*                 h           [[buffer(0)]],
    device const bfloat*           vis_embeds  [[buffer(1)]],
    device const int*              vis_row_idx [[buffer(2)]],
    constant Inkling2SpliceParams& p           [[buffer(3)]],
    uint2                          gid         [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.hidden_size || t >= p.seq_len) return;
    const int vr = vis_row_idx[t];
    if (vr < 0) return;
    h[static_cast<ulong>(t) * p.hidden_size + d] =
        vis_embeds[static_cast<ulong>(vr) * p.hidden_size + d];
}
