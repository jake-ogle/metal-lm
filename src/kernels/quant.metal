// Phase 5: Affine Group Quantized Metal Compute Kernels (MLX-compatible Q4 & Q8).
// Layout:
//   W_q    : [N, K / (32 / bits)] uint32 (little-endian packed unsigned ints)
//   scales : [N, K / group_size]  half / bfloat
//   biases : [N, K / group_size]  half / bfloat
// Dequantization: w = float(q) * float(scale) + float(bias)
// Group sizes supported: 32, 64, 128 (K must be a multiple of group_size).

// ============================================================================
// Inline Unpack + Group Dot-Product Helpers
// ============================================================================

inline float q_gelu_tanh(float x) {
    // Avoid fast-math tanh overflow (exp(2z) = inf -> NaN) for |x| >= ~10.
    if (x >= 8.0f) return x;
    if (x <= -8.0f) return 0.0f;
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

inline float q4_dot16(uint2 wp, float4 x0, float4 x1, float4 x2, float4 x3,
                      float sx, float s, float b)
{
    uint w0 = wp.x;
    uint w1 = wp.y;
    float4 q0 = float4(float(w0 & 0xFu),
                       float((w0 >> 4u) & 0xFu),
                       float((w0 >> 8u) & 0xFu),
                       float((w0 >> 12u) & 0xFu));
    float4 q1 = float4(float((w0 >> 16u) & 0xFu),
                       float((w0 >> 20u) & 0xFu),
                       float((w0 >> 24u) & 0xFu),
                       float((w0 >> 28u) & 0xFu));
    float4 q2 = float4(float(w1 & 0xFu),
                       float((w1 >> 4u) & 0xFu),
                       float((w1 >> 8u) & 0xFu),
                       float((w1 >> 12u) & 0xFu));
    float4 q3 = float4(float((w1 >> 16u) & 0xFu),
                       float((w1 >> 20u) & 0xFu),
                       float((w1 >> 24u) & 0xFu),
                       float((w1 >> 28u) & 0xFu));
    float qx = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3);
    return fma(s, qx, b * sx);
}

inline float q8_dot8(uint2 wp, float4 x0, float4 x1, float sx, float s, float b)
{
    uint w0 = wp.x;
    uint w1 = wp.y;
    float4 q0 = float4(float(w0 & 0xFFu),
                       float((w0 >> 8u) & 0xFFu),
                       float((w0 >> 16u) & 0xFFu),
                       float((w0 >> 24u) & 0xFFu));
    float4 q1 = float4(float(w1 & 0xFFu),
                       float((w1 >> 8u) & 0xFFu),
                       float((w1 >> 16u) & 0xFFu),
                       float((w1 >> 24u) & 0xFFu));
    float qx = dot(q0, x0) + dot(q1, x1);
    return fma(s, qx, b * sx);
}

// ============================================================================
// 1. Quantized Embedding Lookup: out[t, d] = dequant(table[token_ids[t], d])
//    Grid: (hidden_size / (32 / BITS), seq_len, 1)
// ============================================================================

template <typename T, uint BITS>
inline void qembedding_impl(
    device const uint*        table_q,
    device const T*           scales,
    device const T*           biases,
    device const uint*        token_ids,
    device T*                 out,
    constant QuantEmbedParams& p,
    uint2                     gid)
{
    constexpr uint PACK = 32u / BITS;
    constexpr uint MASK = (1u << BITS) - 1u;

    const uint w = gid.x;
    const uint t = gid.y;
    const uint packed_H = p.hidden_size / PACK;
    if (w >= packed_H) return;

    const uint tok = token_ids[t];
    const uint word = table_q[static_cast<ulong>(tok) * packed_H + w];
    const uint d0 = w * PACK;
    const uint num_groups = p.hidden_size / p.group_size;
    const uint g = d0 / p.group_size;

    const float s = float(scales[static_cast<ulong>(tok) * num_groups + g]);
    const float b = float(biases[static_cast<ulong>(tok) * num_groups + g]);

    device T* dst = out + static_cast<ulong>(t) * p.hidden_size + d0;
    #pragma unroll
    for (uint i = 0u; i < PACK; ++i) {
        float q = float((word >> (i * BITS)) & MASK);
        float val = fma(q, s, b);
        if (p.scale != 1.0f) val *= p.scale;
        dst[i] = T(val);
    }
}

kernel void qembedding_q4_f16(
    device const uint*         table_q   [[buffer(0)]],
    device const half*         scales    [[buffer(1)]],
    device const half*         biases    [[buffer(2)]],
    device const uint*         token_ids [[buffer(3)]],
    device half*               out       [[buffer(4)]],
    constant QuantEmbedParams& p         [[buffer(5)]],
    uint2                      gid       [[thread_position_in_grid]])
{
    qembedding_impl<half, 4u>(table_q, scales, biases, token_ids, out, p, gid);
}

kernel void qembedding_q4_bf16(
    device const uint*         table_q   [[buffer(0)]],
    device const bfloat*       scales    [[buffer(1)]],
    device const bfloat*       biases    [[buffer(2)]],
    device const uint*         token_ids [[buffer(3)]],
    device bfloat*             out       [[buffer(4)]],
    constant QuantEmbedParams& p         [[buffer(5)]],
    uint2                      gid       [[thread_position_in_grid]])
{
    qembedding_impl<bfloat, 4u>(table_q, scales, biases, token_ids, out, p, gid);
}

kernel void qembedding_q8_f16(
    device const uint*         table_q   [[buffer(0)]],
    device const half*         scales    [[buffer(1)]],
    device const half*         biases    [[buffer(2)]],
    device const uint*         token_ids [[buffer(3)]],
    device half*               out       [[buffer(4)]],
    constant QuantEmbedParams& p         [[buffer(5)]],
    uint2                      gid       [[thread_position_in_grid]])
{
    qembedding_impl<half, 8u>(table_q, scales, biases, token_ids, out, p, gid);
}

kernel void qembedding_q8_bf16(
    device const uint*         table_q   [[buffer(0)]],
    device const bfloat*       scales    [[buffer(1)]],
    device const bfloat*       biases    [[buffer(2)]],
    device const uint*         token_ids [[buffer(3)]],
    device bfloat*             out       [[buffer(4)]],
    constant QuantEmbedParams& p         [[buffer(5)]],
    uint2                      gid       [[thread_position_in_grid]])
{
    qembedding_impl<bfloat, 8u>(table_q, scales, biases, token_ids, out, p, gid);
}

// ============================================================================
// 2. Quantized Decode GEMV (M = 1): y = dequant(W_q, scales, biases) * x + bias
//    4 rows per SIMD-group, coalesced uint2 loads (16 weights/step Q4, 8 weights/step Q8),
//    sharing x and sum(x) across all 4 rows.
//    Launch: threadgroups = (ceil(N / (sgs_per_tg * 4)), 1, 1), threads = (32, sgs_per_tg, 1)
// ============================================================================

template <typename T, typename T4, typename OutT>
inline void qlinear_gemv_q4_impl(
    device const uint*        W_q,
    device const T*           scales,
    device const T*           biases,
    device const T*           x,
    device const T*           bias,
    device OutT*              y,
    constant QuantGemvParams& p,
    uint                      tgpig,
    uint                      sg_id,
    uint                      lane_id,
    uint                      sgs_per_tg)
{
    constexpr uint ROWS_PER_SG = 4u;
    const uint row0 = (tgpig * sgs_per_tg + sg_id) * ROWS_PER_SG;
    if (row0 >= p.N) return;

    const uint rem = p.N - row0;
    const bool has1 = rem > 1u;
    const bool has2 = rem > 2u;
    const bool has3 = rem > 3u;

    const uint packed_K = p.K >> 3u;           // K / 8 uint32 words
    const uint packed_K2 = packed_K >> 1u;     // K / 16 uint2 pairs
    const uint num_groups = p.K / p.group_size;
    const uint g_shift = ctz(p.group_size >> 4u); // group_size / 16 -> shift (1, 2, or 3)

    device const uint2* w0 = reinterpret_cast<device const uint2*>(W_q + static_cast<ulong>(row0) * packed_K);
    device const uint2* w1 = has1 ? reinterpret_cast<device const uint2*>(W_q + static_cast<ulong>(row0 + 1u) * packed_K) : w0;
    device const uint2* w2 = has2 ? reinterpret_cast<device const uint2*>(W_q + static_cast<ulong>(row0 + 2u) * packed_K) : w0;
    device const uint2* w3 = has3 ? reinterpret_cast<device const uint2*>(W_q + static_cast<ulong>(row0 + 3u) * packed_K) : w0;

    device const T* s0 = scales + static_cast<ulong>(row0) * num_groups;
    device const T* s1 = has1 ? (s0 + num_groups) : s0;
    device const T* s2 = has2 ? (s0 + 2ul * num_groups) : s0;
    device const T* s3 = has3 ? (s0 + 3ul * num_groups) : s0;

    device const T* b0 = biases + static_cast<ulong>(row0) * num_groups;
    device const T* b1 = has1 ? (b0 + num_groups) : b0;
    device const T* b2 = has2 ? (b0 + 2ul * num_groups) : b0;
    device const T* b3 = has3 ? (b0 + 3ul * num_groups) : b0;

    device const T4* x_v = reinterpret_cast<device const T4*>(x);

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

            acc0 += q4_dot16(w0[w2_idx], x0, x1, x2, x3, sx, float(s0[g]), float(b0[g]));
            acc1 += q4_dot16(w1[w2_idx], x0, x1, x2, x3, sx, float(s1[g]), float(b1[g]));
            acc2 += q4_dot16(w2[w2_idx], x0, x1, x2, x3, sx, float(s2[g]), float(b2[g]));
            acc3 += q4_dot16(w3[w2_idx], x0, x1, x2, x3, sx, float(s3[g]), float(b3[g]));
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

            acc0 += q4_dot16(w0[w2_idx], x0, x1, x2, x3, sx, float(s0[g]), float(b0[g]));
            if (has1) acc1 += q4_dot16(w1[w2_idx], x0, x1, x2, x3, sx, float(s1[g]), float(b1[g]));
            if (has2) acc2 += q4_dot16(w2[w2_idx], x0, x1, x2, x3, sx, float(s2[g]), float(b2[g]));
            if (has3) acc3 += q4_dot16(w3[w2_idx], x0, x1, x2, x3, sx, float(s3[g]), float(b3[g]));
        }
    }

    acc0 = simd_sum(acc0);
    if (has1) acc1 = simd_sum(acc1);
    if (has2) acc2 = simd_sum(acc2);
    if (has3) acc3 = simd_sum(acc3);

    if (lane_id == 0u) {
        if (p.has_bias) {
            acc0 += float(bias[row0]);
            if (has1) acc1 += float(bias[row0 + 1u]);
            if (has2) acc2 += float(bias[row0 + 2u]);
            if (has3) acc3 += float(bias[row0 + 3u]);
        }
        y[row0] = OutT(acc0);
        if (has1) y[row0 + 1u] = OutT(acc1);
        if (has2) y[row0 + 2u] = OutT(acc2);
        if (has3) y[row0 + 3u] = OutT(acc3);
    }
}

template <typename T, typename T4, typename OutT>
inline void qlinear_gemv_q8_impl(
    device const uint*        W_q,
    device const T*           scales,
    device const T*           biases,
    device const T*           x,
    device const T*           bias,
    device OutT*              y,
    constant QuantGemvParams& p,
    uint                      tgpig,
    uint                      sg_id,
    uint                      lane_id,
    uint                      sgs_per_tg)
{
    constexpr uint ROWS_PER_SG = 4u;
    const uint row0 = (tgpig * sgs_per_tg + sg_id) * ROWS_PER_SG;
    if (row0 >= p.N) return;

    const uint rem = p.N - row0;
    const bool has1 = rem > 1u;
    const bool has2 = rem > 2u;
    const bool has3 = rem > 3u;

    const uint packed_K = p.K >> 2u;           // K / 4 uint32 words
    const uint packed_K2 = packed_K >> 1u;     // K / 8 uint2 pairs
    const uint num_groups = p.K / p.group_size;
    const uint g_shift = ctz(p.group_size >> 3u); // group_size / 8 -> shift (2, 3, or 4)

    device const uint2* w0 = reinterpret_cast<device const uint2*>(W_q + static_cast<ulong>(row0) * packed_K);
    device const uint2* w1 = has1 ? reinterpret_cast<device const uint2*>(W_q + static_cast<ulong>(row0 + 1u) * packed_K) : w0;
    device const uint2* w2 = has2 ? reinterpret_cast<device const uint2*>(W_q + static_cast<ulong>(row0 + 2u) * packed_K) : w0;
    device const uint2* w3 = has3 ? reinterpret_cast<device const uint2*>(W_q + static_cast<ulong>(row0 + 3u) * packed_K) : w0;

    device const T* s0 = scales + static_cast<ulong>(row0) * num_groups;
    device const T* s1 = has1 ? (s0 + num_groups) : s0;
    device const T* s2 = has2 ? (s0 + 2ul * num_groups) : s0;
    device const T* s3 = has3 ? (s0 + 3ul * num_groups) : s0;

    device const T* b0 = biases + static_cast<ulong>(row0) * num_groups;
    device const T* b1 = has1 ? (b0 + num_groups) : b0;
    device const T* b2 = has2 ? (b0 + 2ul * num_groups) : b0;
    device const T* b3 = has3 ? (b0 + 3ul * num_groups) : b0;

    device const T4* x_v = reinterpret_cast<device const T4*>(x);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (rem >= 4u) {
        for (uint w2_idx = lane_id; w2_idx < packed_K2; w2_idx += 32u) {
            const uint g = w2_idx >> g_shift;
            const uint x_idx = w2_idx << 1u;
            const float4 x0 = float4(x_v[x_idx]);
            const float4 x1 = float4(x_v[x_idx + 1u]);
            const float4 xsum4 = x0 + x1;
            const float sx = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

            acc0 += q8_dot8(w0[w2_idx], x0, x1, sx, float(s0[g]), float(b0[g]));
            acc1 += q8_dot8(w1[w2_idx], x0, x1, sx, float(s1[g]), float(b1[g]));
            acc2 += q8_dot8(w2[w2_idx], x0, x1, sx, float(s2[g]), float(b2[g]));
            acc3 += q8_dot8(w3[w2_idx], x0, x1, sx, float(s3[g]), float(b3[g]));
        }
    } else {
        for (uint w2_idx = lane_id; w2_idx < packed_K2; w2_idx += 32u) {
            const uint g = w2_idx >> g_shift;
            const uint x_idx = w2_idx << 1u;
            const float4 x0 = float4(x_v[x_idx]);
            const float4 x1 = float4(x_v[x_idx + 1u]);
            const float4 xsum4 = x0 + x1;
            const float sx = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

            acc0 += q8_dot8(w0[w2_idx], x0, x1, sx, float(s0[g]), float(b0[g]));
            if (has1) acc1 += q8_dot8(w1[w2_idx], x0, x1, sx, float(s1[g]), float(b1[g]));
            if (has2) acc2 += q8_dot8(w2[w2_idx], x0, x1, sx, float(s2[g]), float(b2[g]));
            if (has3) acc3 += q8_dot8(w3[w2_idx], x0, x1, sx, float(s3[g]), float(b3[g]));
        }
    }

    acc0 = simd_sum(acc0);
    if (has1) acc1 = simd_sum(acc1);
    if (has2) acc2 = simd_sum(acc2);
    if (has3) acc3 = simd_sum(acc3);

    if (lane_id == 0u) {
        if (p.has_bias) {
            acc0 += float(bias[row0]);
            if (has1) acc1 += float(bias[row0 + 1u]);
            if (has2) acc2 += float(bias[row0 + 2u]);
            if (has3) acc3 += float(bias[row0 + 3u]);
        }
        y[row0] = OutT(acc0);
        if (has1) y[row0 + 1u] = OutT(acc1);
        if (has2) y[row0 + 2u] = OutT(acc2);
        if (has3) y[row0 + 3u] = OutT(acc3);
    }
}

kernel void qlinear_gemv_q4_f16(
    device const uint*        W_q        [[buffer(0)]],
    device const half*        scales     [[buffer(1)]],
    device const half*        biases     [[buffer(2)]],
    device const half*        x          [[buffer(3)]],
    device const half*        bias       [[buffer(4)]],
    device half*              y          [[buffer(5)]],
    constant QuantGemvParams& p          [[buffer(6)]],
    uint                      tgpig      [[threadgroup_position_in_grid]],
    uint                      sg_id      [[simdgroup_index_in_threadgroup]],
    uint                      lane_id    [[thread_index_in_simdgroup]],
    uint                      sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qlinear_gemv_q4_impl<half, half4, half>(W_q, scales, biases, x, bias, y, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qlinear_gemv_q4_bf16(
    device const uint*        W_q        [[buffer(0)]],
    device const bfloat*      scales     [[buffer(1)]],
    device const bfloat*      biases     [[buffer(2)]],
    device const bfloat*      x          [[buffer(3)]],
    device const bfloat*      bias       [[buffer(4)]],
    device bfloat*            y          [[buffer(5)]],
    constant QuantGemvParams& p          [[buffer(6)]],
    uint                      tgpig      [[threadgroup_position_in_grid]],
    uint                      sg_id      [[simdgroup_index_in_threadgroup]],
    uint                      lane_id    [[thread_index_in_simdgroup]],
    uint                      sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qlinear_gemv_q4_impl<bfloat, bfloat4, bfloat>(W_q, scales, biases, x, bias, y, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qlinear_gemv_q4_f16_to_f32(
    device const uint*        W_q        [[buffer(0)]],
    device const half*        scales     [[buffer(1)]],
    device const half*        biases     [[buffer(2)]],
    device const half*        x          [[buffer(3)]],
    device const half*        bias       [[buffer(4)]],
    device float*             y          [[buffer(5)]],
    constant QuantGemvParams& p          [[buffer(6)]],
    uint                      tgpig      [[threadgroup_position_in_grid]],
    uint                      sg_id      [[simdgroup_index_in_threadgroup]],
    uint                      lane_id    [[thread_index_in_simdgroup]],
    uint                      sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qlinear_gemv_q4_impl<half, half4, float>(W_q, scales, biases, x, bias, y, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qlinear_gemv_q4_bf16_to_f32(
    device const uint*        W_q        [[buffer(0)]],
    device const bfloat*      scales     [[buffer(1)]],
    device const bfloat*      biases     [[buffer(2)]],
    device const bfloat*      x          [[buffer(3)]],
    device const bfloat*      bias       [[buffer(4)]],
    device float*             y          [[buffer(5)]],
    constant QuantGemvParams& p          [[buffer(6)]],
    uint                      tgpig      [[threadgroup_position_in_grid]],
    uint                      sg_id      [[simdgroup_index_in_threadgroup]],
    uint                      lane_id    [[thread_index_in_simdgroup]],
    uint                      sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qlinear_gemv_q4_impl<bfloat, bfloat4, float>(W_q, scales, biases, x, bias, y, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qlinear_gemv_q8_f16(
    device const uint*        W_q        [[buffer(0)]],
    device const half*        scales     [[buffer(1)]],
    device const half*        biases     [[buffer(2)]],
    device const half*        x          [[buffer(3)]],
    device const half*        bias       [[buffer(4)]],
    device half*              y          [[buffer(5)]],
    constant QuantGemvParams& p          [[buffer(6)]],
    uint                      tgpig      [[threadgroup_position_in_grid]],
    uint                      sg_id      [[simdgroup_index_in_threadgroup]],
    uint                      lane_id    [[thread_index_in_simdgroup]],
    uint                      sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qlinear_gemv_q8_impl<half, half4, half>(W_q, scales, biases, x, bias, y, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qlinear_gemv_q8_bf16(
    device const uint*        W_q        [[buffer(0)]],
    device const bfloat*      scales     [[buffer(1)]],
    device const bfloat*      biases     [[buffer(2)]],
    device const bfloat*      x          [[buffer(3)]],
    device const bfloat*      bias       [[buffer(4)]],
    device bfloat*            y          [[buffer(5)]],
    constant QuantGemvParams& p          [[buffer(6)]],
    uint                      tgpig      [[threadgroup_position_in_grid]],
    uint                      sg_id      [[simdgroup_index_in_threadgroup]],
    uint                      lane_id    [[thread_index_in_simdgroup]],
    uint                      sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qlinear_gemv_q8_impl<bfloat, bfloat4, bfloat>(W_q, scales, biases, x, bias, y, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qlinear_gemv_q8_f16_to_f32(
    device const uint*        W_q        [[buffer(0)]],
    device const half*        scales     [[buffer(1)]],
    device const half*        biases     [[buffer(2)]],
    device const half*        x          [[buffer(3)]],
    device const half*        bias       [[buffer(4)]],
    device float*             y          [[buffer(5)]],
    constant QuantGemvParams& p          [[buffer(6)]],
    uint                      tgpig      [[threadgroup_position_in_grid]],
    uint                      sg_id      [[simdgroup_index_in_threadgroup]],
    uint                      lane_id    [[thread_index_in_simdgroup]],
    uint                      sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qlinear_gemv_q8_impl<half, half4, float>(W_q, scales, biases, x, bias, y, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qlinear_gemv_q8_bf16_to_f32(
    device const uint*        W_q        [[buffer(0)]],
    device const bfloat*      scales     [[buffer(1)]],
    device const bfloat*      biases     [[buffer(2)]],
    device const bfloat*      x          [[buffer(3)]],
    device const bfloat*      bias       [[buffer(4)]],
    device float*             y          [[buffer(5)]],
    constant QuantGemvParams& p          [[buffer(6)]],
    uint                      tgpig      [[threadgroup_position_in_grid]],
    uint                      sg_id      [[simdgroup_index_in_threadgroup]],
    uint                      lane_id    [[thread_index_in_simdgroup]],
    uint                      sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qlinear_gemv_q8_impl<bfloat, bfloat4, float>(W_q, scales, biases, x, bias, y, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

// ============================================================================
// 3. Fused Quantized Q+K+V Decode GEMV (2 rows per SIMD-group; requires even q_dim & kv_dim)
// ============================================================================

template <typename T, typename T4, uint BITS>
inline void qqkv_gemv_impl(
    device const T*              x,
    device const uint*           Wq_q,
    device const T*              Wq_s,
    device const T*              Wq_b,
    device const T*              bq,
    device T*                    q_out,
    device const uint*           Wk_q,
    device const T*              Wk_s,
    device const T*              Wk_b,
    device const T*              bk,
    device T*                    k_out,
    device const uint*           Wv_q,
    device const T*              Wv_s,
    device const T*              Wv_b,
    device const T*              bv,
    device T*                    v_out,
    constant QuantQkvGemvParams& p,
    uint                         tgpig,
    uint                         sg_id,
    uint                         lane_id,
    uint                         sgs_per_tg)
{
    const uint row0 = (tgpig * sgs_per_tg + sg_id) * 2u;
    const uint total_rows = p.q_dim + 2u * p.kv_dim;
    if (row0 >= total_rows) return;

    device const uint* W_base = nullptr;
    device const T*    S_base = nullptr;
    device const T*    B_base = nullptr;
    device const T*    b_ptr  = nullptr;
    device T*          y_out  = nullptr;
    uint local_row = 0u;
    bool has_b = false;

    if (row0 < p.q_dim) {
        local_row = row0;
        W_base = Wq_q; S_base = Wq_s; B_base = Wq_b;
        b_ptr = bq; y_out = q_out; has_b = (p.has_q_bias != 0u);
    } else if (row0 < p.q_dim + p.kv_dim) {
        local_row = row0 - p.q_dim;
        W_base = Wk_q; S_base = Wk_s; B_base = Wk_b;
        b_ptr = bk; y_out = k_out; has_b = (p.has_k_bias != 0u);
    } else {
        local_row = row0 - p.q_dim - p.kv_dim;
        W_base = Wv_q; S_base = Wv_s; B_base = Wv_b;
        b_ptr = bv; y_out = v_out; has_b = (p.has_v_bias != 0u);
    }

    const uint num_groups = p.K / p.group_size;
    device const T4* x_v = reinterpret_cast<device const T4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (BITS == 4u) {
        const uint packed_K = p.K >> 3u;
        const uint packed_K2 = packed_K >> 1u;
        const uint g_shift = ctz(p.group_size >> 4u);

        device const uint2* w0 = reinterpret_cast<device const uint2*>(W_base + static_cast<ulong>(local_row) * packed_K);
        device const uint2* w1 = reinterpret_cast<device const uint2*>(W_base + static_cast<ulong>(local_row + 1u) * packed_K);
        device const T* s0 = S_base + static_cast<ulong>(local_row) * num_groups;
        device const T* s1 = s0 + num_groups;
        device const T* b0 = B_base + static_cast<ulong>(local_row) * num_groups;
        device const T* b1 = b0 + num_groups;

        for (uint w2_idx = lane_id; w2_idx < packed_K2; w2_idx += 32u) {
            const uint g = w2_idx >> g_shift;
            const uint x_idx = w2_idx << 2u;
            const float4 x0 = float4(x_v[x_idx]);
            const float4 x1 = float4(x_v[x_idx + 1u]);
            const float4 x2 = float4(x_v[x_idx + 2u]);
            const float4 x3 = float4(x_v[x_idx + 3u]);
            const float4 xsum4 = (x0 + x1) + (x2 + x3);
            const float sx = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

            acc0 += q4_dot16(w0[w2_idx], x0, x1, x2, x3, sx, float(s0[g]), float(b0[g]));
            acc1 += q4_dot16(w1[w2_idx], x0, x1, x2, x3, sx, float(s1[g]), float(b1[g]));
        }
    } else {
        const uint packed_K = p.K >> 2u;
        const uint packed_K2 = packed_K >> 1u;
        const uint g_shift = ctz(p.group_size >> 3u);

        device const uint2* w0 = reinterpret_cast<device const uint2*>(W_base + static_cast<ulong>(local_row) * packed_K);
        device const uint2* w1 = reinterpret_cast<device const uint2*>(W_base + static_cast<ulong>(local_row + 1u) * packed_K);
        device const T* s0 = S_base + static_cast<ulong>(local_row) * num_groups;
        device const T* s1 = s0 + num_groups;
        device const T* b0 = B_base + static_cast<ulong>(local_row) * num_groups;
        device const T* b1 = b0 + num_groups;

        for (uint w2_idx = lane_id; w2_idx < packed_K2; w2_idx += 32u) {
            const uint g = w2_idx >> g_shift;
            const uint x_idx = w2_idx << 1u;
            const float4 x0 = float4(x_v[x_idx]);
            const float4 x1 = float4(x_v[x_idx + 1u]);
            const float4 xsum4 = x0 + x1;
            const float sx = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

            acc0 += q8_dot8(w0[w2_idx], x0, x1, sx, float(s0[g]), float(b0[g]));
            acc1 += q8_dot8(w1[w2_idx], x0, x1, sx, float(s1[g]), float(b1[g]));
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);

    if (lane_id == 0u) {
        if (has_b) {
            acc0 += float(b_ptr[local_row]);
            acc1 += float(b_ptr[local_row + 1u]);
        }
        y_out[local_row]      = T(acc0);
        y_out[local_row + 1u] = T(acc1);
    }
}

kernel void qqkv_gemv_q4_f16(
    device const half*           x          [[buffer(0)]],
    device const uint*           Wq_q       [[buffer(1)]],
    device const half*           Wq_s       [[buffer(2)]],
    device const half*           Wq_b       [[buffer(3)]],
    device const half*           bq         [[buffer(4)]],
    device half*                 q_out      [[buffer(5)]],
    device const uint*           Wk_q       [[buffer(6)]],
    device const half*           Wk_s       [[buffer(7)]],
    device const half*           Wk_b       [[buffer(8)]],
    device const half*           bk         [[buffer(9)]],
    device half*                 k_out      [[buffer(10)]],
    device const uint*           Wv_q       [[buffer(11)]],
    device const half*           Wv_s       [[buffer(12)]],
    device const half*           Wv_b       [[buffer(13)]],
    device const half*           bv         [[buffer(14)]],
    device half*                 v_out      [[buffer(15)]],
    constant QuantQkvGemvParams& p          [[buffer(16)]],
    uint                         tgpig      [[threadgroup_position_in_grid]],
    uint                         sg_id      [[simdgroup_index_in_threadgroup]],
    uint                         lane_id    [[thread_index_in_simdgroup]],
    uint                         sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qqkv_gemv_impl<half, half4, 4u>(x, Wq_q, Wq_s, Wq_b, bq, q_out, Wk_q, Wk_s, Wk_b, bk, k_out,
                                    Wv_q, Wv_s, Wv_b, bv, v_out, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qqkv_gemv_q4_bf16(
    device const bfloat*         x          [[buffer(0)]],
    device const uint*           Wq_q       [[buffer(1)]],
    device const bfloat*         Wq_s       [[buffer(2)]],
    device const bfloat*         Wq_b       [[buffer(3)]],
    device const bfloat*         bq         [[buffer(4)]],
    device bfloat*               q_out      [[buffer(5)]],
    device const uint*           Wk_q       [[buffer(6)]],
    device const bfloat*         Wk_s       [[buffer(7)]],
    device const bfloat*         Wk_b       [[buffer(8)]],
    device const bfloat*         bk         [[buffer(9)]],
    device bfloat*               k_out      [[buffer(10)]],
    device const uint*           Wv_q       [[buffer(11)]],
    device const bfloat*         Wv_s       [[buffer(12)]],
    device const bfloat*         Wv_b       [[buffer(13)]],
    device const bfloat*         bv         [[buffer(14)]],
    device bfloat*               v_out      [[buffer(15)]],
    constant QuantQkvGemvParams& p          [[buffer(16)]],
    uint                         tgpig      [[threadgroup_position_in_grid]],
    uint                         sg_id      [[simdgroup_index_in_threadgroup]],
    uint                         lane_id    [[thread_index_in_simdgroup]],
    uint                         sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qqkv_gemv_impl<bfloat, bfloat4, 4u>(x, Wq_q, Wq_s, Wq_b, bq, q_out, Wk_q, Wk_s, Wk_b, bk, k_out,
                                        Wv_q, Wv_s, Wv_b, bv, v_out, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qqkv_gemv_q8_f16(
    device const half*           x          [[buffer(0)]],
    device const uint*           Wq_q       [[buffer(1)]],
    device const half*           Wq_s       [[buffer(2)]],
    device const half*           Wq_b       [[buffer(3)]],
    device const half*           bq         [[buffer(4)]],
    device half*                 q_out      [[buffer(5)]],
    device const uint*           Wk_q       [[buffer(6)]],
    device const half*           Wk_s       [[buffer(7)]],
    device const half*           Wk_b       [[buffer(8)]],
    device const half*           bk         [[buffer(9)]],
    device half*                 k_out      [[buffer(10)]],
    device const uint*           Wv_q       [[buffer(11)]],
    device const half*           Wv_s       [[buffer(12)]],
    device const half*           Wv_b       [[buffer(13)]],
    device const half*           bv         [[buffer(14)]],
    device half*                 v_out      [[buffer(15)]],
    constant QuantQkvGemvParams& p          [[buffer(16)]],
    uint                         tgpig      [[threadgroup_position_in_grid]],
    uint                         sg_id      [[simdgroup_index_in_threadgroup]],
    uint                         lane_id    [[thread_index_in_simdgroup]],
    uint                         sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qqkv_gemv_impl<half, half4, 8u>(x, Wq_q, Wq_s, Wq_b, bq, q_out, Wk_q, Wk_s, Wk_b, bk, k_out,
                                    Wv_q, Wv_s, Wv_b, bv, v_out, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qqkv_gemv_q8_bf16(
    device const bfloat*         x          [[buffer(0)]],
    device const uint*           Wq_q       [[buffer(1)]],
    device const bfloat*         Wq_s       [[buffer(2)]],
    device const bfloat*         Wq_b       [[buffer(3)]],
    device const bfloat*         bq         [[buffer(4)]],
    device bfloat*               q_out      [[buffer(5)]],
    device const uint*           Wk_q       [[buffer(6)]],
    device const bfloat*         Wk_s       [[buffer(7)]],
    device const bfloat*         Wk_b       [[buffer(8)]],
    device const bfloat*         bk         [[buffer(9)]],
    device bfloat*               k_out      [[buffer(10)]],
    device const uint*           Wv_q       [[buffer(11)]],
    device const bfloat*         Wv_s       [[buffer(12)]],
    device const bfloat*         Wv_b       [[buffer(13)]],
    device const bfloat*         bv         [[buffer(14)]],
    device bfloat*               v_out      [[buffer(15)]],
    constant QuantQkvGemvParams& p          [[buffer(16)]],
    uint                         tgpig      [[threadgroup_position_in_grid]],
    uint                         sg_id      [[simdgroup_index_in_threadgroup]],
    uint                         lane_id    [[thread_index_in_simdgroup]],
    uint                         sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qqkv_gemv_impl<bfloat, bfloat4, 8u>(x, Wq_q, Wq_s, Wq_b, bq, q_out, Wk_q, Wk_s, Wk_b, bk, k_out,
                                        Wv_q, Wv_s, Wv_b, bv, v_out, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

// ============================================================================
// 4. Fused Quantized gate_proj + up_proj + SwiGLU Decode GEMV
//    2 rows per SIMD-group (4 dot products sharing x and sx).
// ============================================================================

template <typename T, typename T4, uint BITS, bool USE_GELU>
inline void qgate_up_act_gemv_impl(
    device const uint*        Wg_q,
    device const T*           Wg_s,
    device const T*           Wg_b,
    device const uint*        Wu_q,
    device const T*           Wu_s,
    device const T*           Wu_b,
    device const T*           x,
    device T*                 out,
    constant QuantGemvParams& p,
    uint                      tgpig,
    uint                      sg_id,
    uint                      lane_id,
    uint                      sgs_per_tg)
{
    constexpr uint ROWS_PER_SG = 2u;
    const uint row0 = (tgpig * sgs_per_tg + sg_id) * ROWS_PER_SG;
    if (row0 >= p.N) return;

    const bool has1 = (row0 + 1u) < p.N;
    const uint num_groups = p.K / p.group_size;
    device const T4* x_v = reinterpret_cast<device const T4*>(x);

    float g0 = 0.0f, g1 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f;

    if (BITS == 4u) {
        const uint packed_K = p.K >> 3u;
        const uint packed_K2 = packed_K >> 1u;
        const uint g_shift = ctz(p.group_size >> 4u);

        device const uint2* wg0 = reinterpret_cast<device const uint2*>(Wg_q + static_cast<ulong>(row0) * packed_K);
        device const uint2* wg1 = has1 ? reinterpret_cast<device const uint2*>(Wg_q + static_cast<ulong>(row0 + 1u) * packed_K) : wg0;
        device const uint2* wu0 = reinterpret_cast<device const uint2*>(Wu_q + static_cast<ulong>(row0) * packed_K);
        device const uint2* wu1 = has1 ? reinterpret_cast<device const uint2*>(Wu_q + static_cast<ulong>(row0 + 1u) * packed_K) : wu0;

        device const T* sg0 = Wg_s + static_cast<ulong>(row0) * num_groups;
        device const T* sg1 = has1 ? (sg0 + num_groups) : sg0;
        device const T* bg0 = Wg_b + static_cast<ulong>(row0) * num_groups;
        device const T* bg1 = has1 ? (bg0 + num_groups) : bg0;

        device const T* su0 = Wu_s + static_cast<ulong>(row0) * num_groups;
        device const T* su1 = has1 ? (su0 + num_groups) : su0;
        device const T* bu0 = Wu_b + static_cast<ulong>(row0) * num_groups;
        device const T* bu1 = has1 ? (bu0 + num_groups) : bu0;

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

                g0 += q4_dot16(wg0[w2_idx], x0, x1, x2, x3, sx, float(sg0[g]), float(bg0[g]));
                g1 += q4_dot16(wg1[w2_idx], x0, x1, x2, x3, sx, float(sg1[g]), float(bg1[g]));
                u0 += q4_dot16(wu0[w2_idx], x0, x1, x2, x3, sx, float(su0[g]), float(bu0[g]));
                u1 += q4_dot16(wu1[w2_idx], x0, x1, x2, x3, sx, float(su1[g]), float(bu1[g]));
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

                g0 += q4_dot16(wg0[w2_idx], x0, x1, x2, x3, sx, float(sg0[g]), float(bg0[g]));
                u0 += q4_dot16(wu0[w2_idx], x0, x1, x2, x3, sx, float(su0[g]), float(bu0[g]));
            }
        }
    } else {
        const uint packed_K = p.K >> 2u;
        const uint packed_K2 = packed_K >> 1u;
        const uint g_shift = ctz(p.group_size >> 3u);

        device const uint2* wg0 = reinterpret_cast<device const uint2*>(Wg_q + static_cast<ulong>(row0) * packed_K);
        device const uint2* wg1 = has1 ? reinterpret_cast<device const uint2*>(Wg_q + static_cast<ulong>(row0 + 1u) * packed_K) : wg0;
        device const uint2* wu0 = reinterpret_cast<device const uint2*>(Wu_q + static_cast<ulong>(row0) * packed_K);
        device const uint2* wu1 = has1 ? reinterpret_cast<device const uint2*>(Wu_q + static_cast<ulong>(row0 + 1u) * packed_K) : wu0;

        device const T* sg0 = Wg_s + static_cast<ulong>(row0) * num_groups;
        device const T* sg1 = has1 ? (sg0 + num_groups) : sg0;
        device const T* bg0 = Wg_b + static_cast<ulong>(row0) * num_groups;
        device const T* bg1 = has1 ? (bg0 + num_groups) : bg0;

        device const T* su0 = Wu_s + static_cast<ulong>(row0) * num_groups;
        device const T* su1 = has1 ? (su0 + num_groups) : su0;
        device const T* bu0 = Wu_b + static_cast<ulong>(row0) * num_groups;
        device const T* bu1 = has1 ? (bu0 + num_groups) : bu0;

        if (has1) {
            for (uint w2_idx = lane_id; w2_idx < packed_K2; w2_idx += 32u) {
                const uint g = w2_idx >> g_shift;
                const uint x_idx = w2_idx << 1u;
                const float4 x0 = float4(x_v[x_idx]);
                const float4 x1 = float4(x_v[x_idx + 1u]);
                const float4 xsum4 = x0 + x1;
                const float sx = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

                g0 += q8_dot8(wg0[w2_idx], x0, x1, sx, float(sg0[g]), float(bg0[g]));
                g1 += q8_dot8(wg1[w2_idx], x0, x1, sx, float(sg1[g]), float(bg1[g]));
                u0 += q8_dot8(wu0[w2_idx], x0, x1, sx, float(su0[g]), float(bu0[g]));
                u1 += q8_dot8(wu1[w2_idx], x0, x1, sx, float(su1[g]), float(bu1[g]));
            }
        } else {
            for (uint w2_idx = lane_id; w2_idx < packed_K2; w2_idx += 32u) {
                const uint g = w2_idx >> g_shift;
                const uint x_idx = w2_idx << 1u;
                const float4 x0 = float4(x_v[x_idx]);
                const float4 x1 = float4(x_v[x_idx + 1u]);
                const float4 xsum4 = x0 + x1;
                const float sx = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

                g0 += q8_dot8(wg0[w2_idx], x0, x1, sx, float(sg0[g]), float(bg0[g]));
                u0 += q8_dot8(wu0[w2_idx], x0, x1, sx, float(su0[g]), float(bu0[g]));
            }
        }
    }

    g0 = simd_sum(g0);
    u0 = simd_sum(u0);
    if (has1) {
        g1 = simd_sum(g1);
        u1 = simd_sum(u1);
    }

    if (lane_id == 0u) {
        out[row0] = USE_GELU ? T(q_gelu_tanh(g0) * u0) : T((g0 / (1.0f + exp(-g0))) * u0);
        if (has1) {
            out[row0 + 1u] = USE_GELU ? T(q_gelu_tanh(g1) * u1) : T((g1 / (1.0f + exp(-g1))) * u1);
        }
    }
}

kernel void qgate_up_swiglu_gemv_q4_f16(
    device const uint*        Wg_q       [[buffer(0)]],
    device const half*        Wg_s       [[buffer(1)]],
    device const half*        Wg_b       [[buffer(2)]],
    device const uint*        Wu_q       [[buffer(3)]],
    device const half*        Wu_s       [[buffer(4)]],
    device const half*        Wu_b       [[buffer(5)]],
    device const half*        x          [[buffer(6)]],
    device half*              out        [[buffer(7)]],
    constant QuantGemvParams& p          [[buffer(8)]],
    uint                      tgpig      [[threadgroup_position_in_grid]],
    uint                      sg_id      [[simdgroup_index_in_threadgroup]],
    uint                      lane_id    [[thread_index_in_simdgroup]],
    uint                      sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qgate_up_act_gemv_impl<half, half4, 4u, false>(Wg_q, Wg_s, Wg_b, Wu_q, Wu_s, Wu_b, x, out, p,
                                                   tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qgate_up_swiglu_gemv_q4_bf16(
    device const uint*        Wg_q       [[buffer(0)]],
    device const bfloat*      Wg_s       [[buffer(1)]],
    device const bfloat*      Wg_b       [[buffer(2)]],
    device const uint*        Wu_q       [[buffer(3)]],
    device const bfloat*      Wu_s       [[buffer(4)]],
    device const bfloat*      Wu_b       [[buffer(5)]],
    device const bfloat*      x          [[buffer(6)]],
    device bfloat*            out        [[buffer(7)]],
    constant QuantGemvParams& p          [[buffer(8)]],
    uint                      tgpig      [[threadgroup_position_in_grid]],
    uint                      sg_id      [[simdgroup_index_in_threadgroup]],
    uint                      lane_id    [[thread_index_in_simdgroup]],
    uint                      sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qgate_up_act_gemv_impl<bfloat, bfloat4, 4u, false>(Wg_q, Wg_s, Wg_b, Wu_q, Wu_s, Wu_b, x, out, p,
                                                       tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qgate_up_swiglu_gemv_q8_f16(
    device const uint*        Wg_q       [[buffer(0)]],
    device const half*        Wg_s       [[buffer(1)]],
    device const half*        Wg_b       [[buffer(2)]],
    device const uint*        Wu_q       [[buffer(3)]],
    device const half*        Wu_s       [[buffer(4)]],
    device const half*        Wu_b       [[buffer(5)]],
    device const half*        x          [[buffer(6)]],
    device half*              out        [[buffer(7)]],
    constant QuantGemvParams& p          [[buffer(8)]],
    uint                      tgpig      [[threadgroup_position_in_grid]],
    uint                      sg_id      [[simdgroup_index_in_threadgroup]],
    uint                      lane_id    [[thread_index_in_simdgroup]],
    uint                      sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qgate_up_act_gemv_impl<half, half4, 8u, false>(Wg_q, Wg_s, Wg_b, Wu_q, Wu_s, Wu_b, x, out, p,
                                                   tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qgate_up_swiglu_gemv_q8_bf16(
    device const uint*        Wg_q       [[buffer(0)]],
    device const bfloat*      Wg_s       [[buffer(1)]],
    device const bfloat*      Wg_b       [[buffer(2)]],
    device const uint*        Wu_q       [[buffer(3)]],
    device const bfloat*      Wu_s       [[buffer(4)]],
    device const bfloat*      Wu_b       [[buffer(5)]],
    device const bfloat*      x          [[buffer(6)]],
    device bfloat*            out        [[buffer(7)]],
    constant QuantGemvParams& p          [[buffer(8)]],
    uint                      tgpig      [[threadgroup_position_in_grid]],
    uint                      sg_id      [[simdgroup_index_in_threadgroup]],
    uint                      lane_id    [[thread_index_in_simdgroup]],
    uint                      sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qgate_up_act_gemv_impl<bfloat, bfloat4, 8u, false>(Wg_q, Wg_s, Wg_b, Wu_q, Wu_s, Wu_b, x, out, p,
                                                       tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qgate_up_geglu_gemv_q4_f16(
    device const uint*        Wg_q       [[buffer(0)]],
    device const half*        Wg_s       [[buffer(1)]],
    device const half*        Wg_b       [[buffer(2)]],
    device const uint*        Wu_q       [[buffer(3)]],
    device const half*        Wu_s       [[buffer(4)]],
    device const half*        Wu_b       [[buffer(5)]],
    device const half*        x          [[buffer(6)]],
    device half*              out        [[buffer(7)]],
    constant QuantGemvParams& p          [[buffer(8)]],
    uint                      tgpig      [[threadgroup_position_in_grid]],
    uint                      sg_id      [[simdgroup_index_in_threadgroup]],
    uint                      lane_id    [[thread_index_in_simdgroup]],
    uint                      sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qgate_up_act_gemv_impl<half, half4, 4u, true>(Wg_q, Wg_s, Wg_b, Wu_q, Wu_s, Wu_b, x, out, p,
                                                  tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qgate_up_geglu_gemv_q4_bf16(
    device const uint*        Wg_q       [[buffer(0)]],
    device const bfloat*      Wg_s       [[buffer(1)]],
    device const bfloat*      Wg_b       [[buffer(2)]],
    device const uint*        Wu_q       [[buffer(3)]],
    device const bfloat*      Wu_s       [[buffer(4)]],
    device const bfloat*      Wu_b       [[buffer(5)]],
    device const bfloat*      x          [[buffer(6)]],
    device bfloat*            out        [[buffer(7)]],
    constant QuantGemvParams& p          [[buffer(8)]],
    uint                      tgpig      [[threadgroup_position_in_grid]],
    uint                      sg_id      [[simdgroup_index_in_threadgroup]],
    uint                      lane_id    [[thread_index_in_simdgroup]],
    uint                      sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qgate_up_act_gemv_impl<bfloat, bfloat4, 4u, true>(Wg_q, Wg_s, Wg_b, Wu_q, Wu_s, Wu_b, x, out, p,
                                                      tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qgate_up_geglu_gemv_q8_f16(
    device const uint*        Wg_q       [[buffer(0)]],
    device const half*        Wg_s       [[buffer(1)]],
    device const half*        Wg_b       [[buffer(2)]],
    device const uint*        Wu_q       [[buffer(3)]],
    device const half*        Wu_s       [[buffer(4)]],
    device const half*        Wu_b       [[buffer(5)]],
    device const half*        x          [[buffer(6)]],
    device half*              out        [[buffer(7)]],
    constant QuantGemvParams& p          [[buffer(8)]],
    uint                      tgpig      [[threadgroup_position_in_grid]],
    uint                      sg_id      [[simdgroup_index_in_threadgroup]],
    uint                      lane_id    [[thread_index_in_simdgroup]],
    uint                      sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qgate_up_act_gemv_impl<half, half4, 8u, true>(Wg_q, Wg_s, Wg_b, Wu_q, Wu_s, Wu_b, x, out, p,
                                                  tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qgate_up_geglu_gemv_q8_bf16(
    device const uint*        Wg_q       [[buffer(0)]],
    device const bfloat*      Wg_s       [[buffer(1)]],
    device const bfloat*      Wg_b       [[buffer(2)]],
    device const uint*        Wu_q       [[buffer(3)]],
    device const bfloat*      Wu_s       [[buffer(4)]],
    device const bfloat*      Wu_b       [[buffer(5)]],
    device const bfloat*      x          [[buffer(6)]],
    device bfloat*            out        [[buffer(7)]],
    constant QuantGemvParams& p          [[buffer(8)]],
    uint                      tgpig      [[threadgroup_position_in_grid]],
    uint                      sg_id      [[simdgroup_index_in_threadgroup]],
    uint                      lane_id    [[thread_index_in_simdgroup]],
    uint                      sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qgate_up_act_gemv_impl<bfloat, bfloat4, 8u, true>(Wg_q, Wg_s, Wg_b, Wu_q, Wu_s, Wu_b, x, out, p,
                                                      tgpig, sg_id, lane_id, sgs_per_tg);
}

// ============================================================================
// 5. Quantized Prefill Hardware simdgroup_matrix Tiled GEMM (M > 1)
//    Y[M, N] = X[M, K] * dequant(W_q, scales, biases)^T + bias[N]
//    Tile size: BM = 32, BN = 32, BK = 32
//    Launch: threadsPerThreadgroup = (32, 4, 1)  (4 SIMD-groups arranged 2x2)
//            threadgroupsPerGrid   = (ceil(N/32), ceil(M/32), 1)
//    Unpacks U32 weight tile + scales + biases directly into threadgroup T Ws[32*32]
//    on-the-fly, then runs hardware 8x8x8 simdgroup_multiply_accumulate -> FP32!
// ============================================================================

template <typename T, uint BITS>
inline void qlinear_gemm_sg_impl(
    device const T*           X,
    device const uint*        W_q,
    device const T*           scales,
    device const T*           biases,
    device const T*           bias,
    device T*                 Y,
    constant QuantGemmParams& p,
    uint2                     tg_pos,
    uint                      sg_id,
    uint                      lane_id,
    threadgroup T*            Xs,   // [32 * 32]
    threadgroup T*            Ws,   // [32 * 32]
    threadgroup float*        Cs)   // [32 * 32]
{
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;

    const uint tid = sg_id * 32u + lane_id;  // 0..127
    const uint m_base = tg_pos.y * BM;
    const uint n_base = tg_pos.x * BN;

    const uint sg_m = sg_id >> 1u;
    const uint sg_n = sg_id & 1u;

    simdgroup_matrix<float, 8, 8> acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 128 threads load 8 elements each per 32x32 tile -> 100% coalesced along K.
    const uint load_row = tid >> 2u;         // 0..31
    const uint load_col = (tid & 3u) << 3u;  // 0, 8, 16, 24

    const uint num_tiles = (p.K + BK - 1u) / BK;
    const uint num_groups = p.K / p.group_size;
    const uint packed_K = (BITS == 4u) ? (p.K >> 3u) : (p.K >> 2u);
    const uint g_shift = ctz(p.group_size);  // 5 (G=32), 6 (G=64), 7 (G=128)

    const bool m_in_bounds = (m_base + load_row) < p.M;
    const bool n_in_bounds = (n_base + load_row) < p.N;
    const ulong n_idx = static_cast<ulong>(n_base + load_row);

    for (uint tk = 0u; tk < num_tiles; ++tk) {
        const uint k_base = tk * BK;
        const uint k0 = k_base + load_col;

        // Load X tile [32, 32]
        threadgroup T* x_dst = Xs + load_row * BK + load_col;
        if (m_in_bounds && (k0 + 7u < p.K)) {
            device const T* x_src = X + static_cast<ulong>(m_base + load_row) * p.K + k0;
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) x_dst[c] = x_src[c];
        } else {
            device const T* x_src = X + static_cast<ulong>(m_base + load_row) * p.K;
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                uint kc = k0 + c;
                x_dst[c] = (m_in_bounds && kc < p.K) ? x_src[kc] : T(0.0f);
            }
        }

        // Unpack & dequantize W tile [32, 32] on-the-fly directly into threadgroup Ws!
        threadgroup T* w_dst = Ws + load_row * BK + load_col;
        if (n_in_bounds && (k0 < p.K)) {
            const uint g = k0 >> g_shift;
            const float s = float(scales[n_idx * num_groups + g]);
            const float b = float(biases[n_idx * num_groups + g]);

            if (BITS == 4u) {
                const uint w_pack = W_q[n_idx * packed_K + (k0 >> 3u)];
                #pragma unroll
                for (uint c = 0u; c < 8u; ++c) {
                    float q = float((w_pack >> (c * 4u)) & 0xFu);
                    w_dst[c] = T(fma(q, s, b));
                }
            } else {
                const uint word_idx = k0 >> 2u;
                const uint w_lo = W_q[n_idx * packed_K + word_idx];
                const uint w_hi = W_q[n_idx * packed_K + word_idx + 1u];
                w_dst[0] = T(fma(float(w_lo & 0xFFu), s, b));
                w_dst[1] = T(fma(float((w_lo >> 8u) & 0xFFu), s, b));
                w_dst[2] = T(fma(float((w_lo >> 16u) & 0xFFu), s, b));
                w_dst[3] = T(fma(float((w_lo >> 24u) & 0xFFu), s, b));
                w_dst[4] = T(fma(float(w_hi & 0xFFu), s, b));
                w_dst[5] = T(fma(float((w_hi >> 8u) & 0xFFu), s, b));
                w_dst[6] = T(fma(float((w_hi >> 16u) & 0xFFu), s, b));
                w_dst[7] = T(fma(float((w_hi >> 24u) & 0xFFu), s, b));
            }
        } else {
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) w_dst[c] = T(0.0f);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4 K-steps of 8 each inside BK=32 using hardware 8x8x8 MMA
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_matrix<T, 8, 8> A0, A1, B0, B1;
            simdgroup_load(A0, Xs + (sg_m * 16u) * BK + kk, BK, ulong2(0), false);
            simdgroup_load(A1, Xs + (sg_m * 16u + 8u) * BK + kk, BK, ulong2(0), false);
            simdgroup_load(B0, Ws + (sg_n * 16u) * BK + kk, BK, ulong2(0), true);
            simdgroup_load(B1, Ws + (sg_n * 16u + 8u) * BK + kk, BK, ulong2(0), true);

            simdgroup_multiply_accumulate(acc[0][0], A0, B0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], A0, B1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], A1, B0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], A1, B1, acc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], Cs + (sg_m * 16u) * BN + (sg_n * 16u),           BN, ulong2(0), false);
    simdgroup_store(acc[0][1], Cs + (sg_m * 16u) * BN + (sg_n * 16u + 8u),      BN, ulong2(0), false);
    simdgroup_store(acc[1][0], Cs + (sg_m * 16u + 8u) * BN + (sg_n * 16u),      BN, ulong2(0), false);
    simdgroup_store(acc[1][1], Cs + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 8u), BN, ulong2(0), false);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_r = m_base + load_row;
    if (out_r < p.M) {
        device T* y_row = Y + static_cast<ulong>(out_r) * p.N;
        threadgroup const float* c_row = Cs + load_row * BN + load_col;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            uint out_c = n_base + load_col + c;
            if (out_c < p.N) {
                float val = c_row[c];
                if (p.has_bias) val += float(bias[out_c]);
                y_row[out_c] = T(val);
            }
        }
    }
}

kernel void qlinear_gemm_q4_f16(
    device const half*        X       [[buffer(0)]],
    device const uint*        W_q     [[buffer(1)]],
    device const half*        scales  [[buffer(2)]],
    device const half*        biases  [[buffer(3)]],
    device const half*        bias    [[buffer(4)]],
    device half*              Y       [[buffer(5)]],
    constant QuantGemmParams& p       [[buffer(6)]],
    uint2                     tg_pos  [[threadgroup_position_in_grid]],
    uint                      sg_id   [[simdgroup_index_in_threadgroup]],
    uint                      lane_id [[thread_index_in_simdgroup]])
{
    threadgroup half  Xs[32 * 32];
    threadgroup half  Ws[32 * 32];
    threadgroup float Cs[32 * 32];
    qlinear_gemm_sg_impl<half, 4u>(X, W_q, scales, biases, bias, Y, p, tg_pos, sg_id, lane_id, Xs, Ws, Cs);
}

kernel void qlinear_gemm_q4_bf16(
    device const bfloat*      X       [[buffer(0)]],
    device const uint*        W_q     [[buffer(1)]],
    device const bfloat*      scales  [[buffer(2)]],
    device const bfloat*      biases  [[buffer(3)]],
    device const bfloat*      bias    [[buffer(4)]],
    device bfloat*            Y       [[buffer(5)]],
    constant QuantGemmParams& p       [[buffer(6)]],
    uint2                     tg_pos  [[threadgroup_position_in_grid]],
    uint                      sg_id   [[simdgroup_index_in_threadgroup]],
    uint                      lane_id [[thread_index_in_simdgroup]])
{
    threadgroup bfloat Xs[32 * 32];
    threadgroup bfloat Ws[32 * 32];
    threadgroup float  Cs[32 * 32];
    qlinear_gemm_sg_impl<bfloat, 4u>(X, W_q, scales, biases, bias, Y, p, tg_pos, sg_id, lane_id, Xs, Ws, Cs);
}

kernel void qlinear_gemm_q8_f16(
    device const half*        X       [[buffer(0)]],
    device const uint*        W_q     [[buffer(1)]],
    device const half*        scales  [[buffer(2)]],
    device const half*        biases  [[buffer(3)]],
    device const half*        bias    [[buffer(4)]],
    device half*              Y       [[buffer(5)]],
    constant QuantGemmParams& p       [[buffer(6)]],
    uint2                     tg_pos  [[threadgroup_position_in_grid]],
    uint                      sg_id   [[simdgroup_index_in_threadgroup]],
    uint                      lane_id [[thread_index_in_simdgroup]])
{
    threadgroup half  Xs[32 * 32];
    threadgroup half  Ws[32 * 32];
    threadgroup float Cs[32 * 32];
    qlinear_gemm_sg_impl<half, 8u>(X, W_q, scales, biases, bias, Y, p, tg_pos, sg_id, lane_id, Xs, Ws, Cs);
}

kernel void qlinear_gemm_q8_bf16(
    device const bfloat*      X       [[buffer(0)]],
    device const uint*        W_q     [[buffer(1)]],
    device const bfloat*      scales  [[buffer(2)]],
    device const bfloat*      biases  [[buffer(3)]],
    device const bfloat*      bias    [[buffer(4)]],
    device bfloat*            Y       [[buffer(5)]],
    constant QuantGemmParams& p       [[buffer(6)]],
    uint2                     tg_pos  [[threadgroup_position_in_grid]],
    uint                      sg_id   [[simdgroup_index_in_threadgroup]],
    uint                      lane_id [[thread_index_in_simdgroup]])
{
    threadgroup bfloat Xs[32 * 32];
    threadgroup bfloat Ws[32 * 32];
    threadgroup float  Cs[32 * 32];
    qlinear_gemm_sg_impl<bfloat, 8u>(X, W_q, scales, biases, bias, Y, p, tg_pos, sg_id, lane_id, Xs, Ws, Cs);
}

// ============================================================================
// 6. Quantized Stacked MoE Kernels (MLX Q4/Q8 3D [E, N, K_packed] weights)
//    - qmoe_gate_up_act_gemv: fused gate+up+SwiGLU/GeGLU for all (token, top_k)
//    - qmoe_down_gemv:        expert down projection for all (token, top_k)
// ============================================================================

template <typename T, typename T4, uint BITS>
inline void qmoe_gate_up_act_gemv_impl(
    device const uint*           Wg_q,
    device const T*              Wg_s,
    device const T*              Wg_b,
    device const uint*           Wu_q,
    device const T*              Wu_s,
    device const T*              Wu_b,
    device const T*              x,
    device const uint*           expert_ids,
    device T*                    out,
    constant QuantMoeGemvParams& p,
    uint3                        tgpig,
    uint                         sg_id,
    uint                         lane_id,
    uint                         sgs_per_tg)
{
    constexpr uint ROWS_PER_SG = 2u;
    const uint row0 = (tgpig.x * sgs_per_tg + sg_id) * ROWS_PER_SG;
    const uint slot = tgpig.y;
    const uint t    = tgpig.z;
    if (row0 >= p.N || slot >= p.top_k) return;

    const uint expert = expert_ids[static_cast<ulong>(t) * p.top_k + slot];
    const bool has1 = (row0 + 1u) < p.N;
    const uint num_groups = p.K / p.group_size;
    const ulong expert_grp_stride = static_cast<ulong>(p.N) * num_groups;

    device const T4* x_v = reinterpret_cast<device const T4*>(x + static_cast<ulong>(t) * p.K);

    float g0 = 0.0f, g1 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f;

    if (BITS == 4u) {
        const uint packed_K = p.K >> 3u;
        const uint packed_K2 = packed_K >> 1u;
        const uint g_shift = ctz(p.group_size >> 4u);
        const ulong expert_w_stride = static_cast<ulong>(p.N) * packed_K;

        device const uint2* wg0 = reinterpret_cast<device const uint2*>(
            Wg_q + static_cast<ulong>(expert) * expert_w_stride + static_cast<ulong>(row0) * packed_K);
        device const uint2* wg1 = has1 ? reinterpret_cast<device const uint2*>(
            Wg_q + static_cast<ulong>(expert) * expert_w_stride + static_cast<ulong>(row0 + 1u) * packed_K) : wg0;
        device const uint2* wu0 = reinterpret_cast<device const uint2*>(
            Wu_q + static_cast<ulong>(expert) * expert_w_stride + static_cast<ulong>(row0) * packed_K);
        device const uint2* wu1 = has1 ? reinterpret_cast<device const uint2*>(
            Wu_q + static_cast<ulong>(expert) * expert_w_stride + static_cast<ulong>(row0 + 1u) * packed_K) : wu0;

        device const T* sg0 = Wg_s + static_cast<ulong>(expert) * expert_grp_stride + static_cast<ulong>(row0) * num_groups;
        device const T* sg1 = has1 ? (sg0 + num_groups) : sg0;
        device const T* bg0 = Wg_b + static_cast<ulong>(expert) * expert_grp_stride + static_cast<ulong>(row0) * num_groups;
        device const T* bg1 = has1 ? (bg0 + num_groups) : bg0;
        device const T* su0 = Wu_s + static_cast<ulong>(expert) * expert_grp_stride + static_cast<ulong>(row0) * num_groups;
        device const T* su1 = has1 ? (su0 + num_groups) : su0;
        device const T* bu0 = Wu_b + static_cast<ulong>(expert) * expert_grp_stride + static_cast<ulong>(row0) * num_groups;
        device const T* bu1 = has1 ? (bu0 + num_groups) : bu0;

        for (uint w2_idx = lane_id; w2_idx < packed_K2; w2_idx += 32u) {
            const uint g = w2_idx >> g_shift;
            const uint x_idx = w2_idx << 2u;
            const float4 x0 = float4(x_v[x_idx]);
            const float4 x1 = float4(x_v[x_idx + 1u]);
            const float4 x2 = float4(x_v[x_idx + 2u]);
            const float4 x3 = float4(x_v[x_idx + 3u]);
            const float4 xsum4 = (x0 + x1) + (x2 + x3);
            const float sx = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

            g0 += q4_dot16(wg0[w2_idx], x0, x1, x2, x3, sx, float(sg0[g]), float(bg0[g]));
            u0 += q4_dot16(wu0[w2_idx], x0, x1, x2, x3, sx, float(su0[g]), float(bu0[g]));
            if (has1) {
                g1 += q4_dot16(wg1[w2_idx], x0, x1, x2, x3, sx, float(sg1[g]), float(bg1[g]));
                u1 += q4_dot16(wu1[w2_idx], x0, x1, x2, x3, sx, float(su1[g]), float(bu1[g]));
            }
        }
    } else {
        const uint packed_K = p.K >> 2u;
        const uint packed_K2 = packed_K >> 1u;
        const uint g_shift = ctz(p.group_size >> 3u);
        const ulong expert_w_stride = static_cast<ulong>(p.N) * packed_K;

        device const uint2* wg0 = reinterpret_cast<device const uint2*>(
            Wg_q + static_cast<ulong>(expert) * expert_w_stride + static_cast<ulong>(row0) * packed_K);
        device const uint2* wg1 = has1 ? reinterpret_cast<device const uint2*>(
            Wg_q + static_cast<ulong>(expert) * expert_w_stride + static_cast<ulong>(row0 + 1u) * packed_K) : wg0;
        device const uint2* wu0 = reinterpret_cast<device const uint2*>(
            Wu_q + static_cast<ulong>(expert) * expert_w_stride + static_cast<ulong>(row0) * packed_K);
        device const uint2* wu1 = has1 ? reinterpret_cast<device const uint2*>(
            Wu_q + static_cast<ulong>(expert) * expert_w_stride + static_cast<ulong>(row0 + 1u) * packed_K) : wu0;

        device const T* sg0 = Wg_s + static_cast<ulong>(expert) * expert_grp_stride + static_cast<ulong>(row0) * num_groups;
        device const T* sg1 = has1 ? (sg0 + num_groups) : sg0;
        device const T* bg0 = Wg_b + static_cast<ulong>(expert) * expert_grp_stride + static_cast<ulong>(row0) * num_groups;
        device const T* bg1 = has1 ? (bg0 + num_groups) : bg0;
        device const T* su0 = Wu_s + static_cast<ulong>(expert) * expert_grp_stride + static_cast<ulong>(row0) * num_groups;
        device const T* su1 = has1 ? (su0 + num_groups) : su0;
        device const T* bu0 = Wu_b + static_cast<ulong>(expert) * expert_grp_stride + static_cast<ulong>(row0) * num_groups;
        device const T* bu1 = has1 ? (bu0 + num_groups) : bu0;

        for (uint w2_idx = lane_id; w2_idx < packed_K2; w2_idx += 32u) {
            const uint g = w2_idx >> g_shift;
            const uint x_idx = w2_idx << 1u;
            const float4 x0 = float4(x_v[x_idx]);
            const float4 x1 = float4(x_v[x_idx + 1u]);
            const float4 xsum4 = x0 + x1;
            const float sx = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

            g0 += q8_dot8(wg0[w2_idx], x0, x1, sx, float(sg0[g]), float(bg0[g]));
            u0 += q8_dot8(wu0[w2_idx], x0, x1, sx, float(su0[g]), float(bu0[g]));
            if (has1) {
                g1 += q8_dot8(wg1[w2_idx], x0, x1, sx, float(sg1[g]), float(bg1[g]));
                u1 += q8_dot8(wu1[w2_idx], x0, x1, sx, float(su1[g]), float(bu1[g]));
            }
        }
    }

    g0 = simd_sum(g0);
    u0 = simd_sum(u0);
    if (has1) {
        g1 = simd_sum(g1);
        u1 = simd_sum(u1);
    }

    if (lane_id == 0u) {
        device T* dst = out + (static_cast<ulong>(t) * p.top_k + slot) * p.N;
        dst[row0] = (p.use_gelu != 0u) ? T(q_gelu_tanh(g0) * u0) : T((g0 / (1.0f + exp(-g0))) * u0);
        if (has1) {
            dst[row0 + 1u] = (p.use_gelu != 0u) ? T(q_gelu_tanh(g1) * u1) : T((g1 / (1.0f + exp(-g1))) * u1);
        }
    }
}

kernel void qmoe_gate_up_act_gemv_q4_f16(
    device const uint*           Wg_q       [[buffer(0)]],
    device const half*           Wg_s       [[buffer(1)]],
    device const half*           Wg_b       [[buffer(2)]],
    device const uint*           Wu_q       [[buffer(3)]],
    device const half*           Wu_s       [[buffer(4)]],
    device const half*           Wu_b       [[buffer(5)]],
    device const half*           x          [[buffer(6)]],
    device const uint*           expert_ids [[buffer(7)]],
    device half*                 out        [[buffer(8)]],
    constant QuantMoeGemvParams& p          [[buffer(9)]],
    uint3                        tgpig      [[threadgroup_position_in_grid]],
    uint                         sg_id      [[simdgroup_index_in_threadgroup]],
    uint                         lane_id    [[thread_index_in_simdgroup]],
    uint                         sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qmoe_gate_up_act_gemv_impl<half, half4, 4u>(Wg_q, Wg_s, Wg_b, Wu_q, Wu_s, Wu_b, x, expert_ids, out, p,
                                                tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qmoe_gate_up_act_gemv_q4_bf16(
    device const uint*           Wg_q       [[buffer(0)]],
    device const bfloat*         Wg_s       [[buffer(1)]],
    device const bfloat*         Wg_b       [[buffer(2)]],
    device const uint*           Wu_q       [[buffer(3)]],
    device const bfloat*         Wu_s       [[buffer(4)]],
    device const bfloat*         Wu_b       [[buffer(5)]],
    device const bfloat*         x          [[buffer(6)]],
    device const uint*           expert_ids [[buffer(7)]],
    device bfloat*               out        [[buffer(8)]],
    constant QuantMoeGemvParams& p          [[buffer(9)]],
    uint3                        tgpig      [[threadgroup_position_in_grid]],
    uint                         sg_id      [[simdgroup_index_in_threadgroup]],
    uint                         lane_id    [[thread_index_in_simdgroup]],
    uint                         sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qmoe_gate_up_act_gemv_impl<bfloat, bfloat4, 4u>(Wg_q, Wg_s, Wg_b, Wu_q, Wu_s, Wu_b, x, expert_ids, out, p,
                                                    tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qmoe_gate_up_act_gemv_q8_f16(
    device const uint*           Wg_q       [[buffer(0)]],
    device const half*           Wg_s       [[buffer(1)]],
    device const half*           Wg_b       [[buffer(2)]],
    device const uint*           Wu_q       [[buffer(3)]],
    device const half*           Wu_s       [[buffer(4)]],
    device const half*           Wu_b       [[buffer(5)]],
    device const half*           x          [[buffer(6)]],
    device const uint*           expert_ids [[buffer(7)]],
    device half*                 out        [[buffer(8)]],
    constant QuantMoeGemvParams& p          [[buffer(9)]],
    uint3                        tgpig      [[threadgroup_position_in_grid]],
    uint                         sg_id      [[simdgroup_index_in_threadgroup]],
    uint                         lane_id    [[thread_index_in_simdgroup]],
    uint                         sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qmoe_gate_up_act_gemv_impl<half, half4, 8u>(Wg_q, Wg_s, Wg_b, Wu_q, Wu_s, Wu_b, x, expert_ids, out, p,
                                                tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qmoe_gate_up_act_gemv_q8_bf16(
    device const uint*           Wg_q       [[buffer(0)]],
    device const bfloat*         Wg_s       [[buffer(1)]],
    device const bfloat*         Wg_b       [[buffer(2)]],
    device const uint*           Wu_q       [[buffer(3)]],
    device const bfloat*         Wu_s       [[buffer(4)]],
    device const bfloat*         Wu_b       [[buffer(5)]],
    device const bfloat*         x          [[buffer(6)]],
    device const uint*           expert_ids [[buffer(7)]],
    device bfloat*               out        [[buffer(8)]],
    constant QuantMoeGemvParams& p          [[buffer(9)]],
    uint3                        tgpig      [[threadgroup_position_in_grid]],
    uint                         sg_id      [[simdgroup_index_in_threadgroup]],
    uint                         lane_id    [[thread_index_in_simdgroup]],
    uint                         sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qmoe_gate_up_act_gemv_impl<bfloat, bfloat4, 8u>(Wg_q, Wg_s, Wg_b, Wu_q, Wu_s, Wu_b, x, expert_ids, out, p,
                                                    tgpig, sg_id, lane_id, sgs_per_tg);
}

template <typename T, typename T4, uint BITS>
inline void qmoe_down_gemv_impl(
    device const uint*           W_q,
    device const T*              scales,
    device const T*              biases,
    device const T*              x,
    device const uint*           expert_ids,
    device T*                    out,
    constant QuantMoeGemvParams& p,
    uint3                        tgpig,
    uint                         sg_id,
    uint                         lane_id,
    uint                         sgs_per_tg)
{
    constexpr uint ROWS_PER_SG = 4u;
    const uint row0 = (tgpig.x * sgs_per_tg + sg_id) * ROWS_PER_SG;
    const uint slot = tgpig.y;
    const uint t    = tgpig.z;
    if (row0 >= p.N || slot >= p.top_k) return;

    const uint expert = expert_ids[static_cast<ulong>(t) * p.top_k + slot];
    const uint rem = p.N - row0;
    const bool has1 = rem > 1u;
    const bool has2 = rem > 2u;
    const bool has3 = rem > 3u;
    const uint num_groups = p.K / p.group_size;
    const ulong expert_grp_stride = static_cast<ulong>(p.N) * num_groups;

    device const T4* x_v = reinterpret_cast<device const T4*>(
        x + (static_cast<ulong>(t) * p.top_k + slot) * p.K);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if (BITS == 4u) {
        const uint packed_K = p.K >> 3u;
        const uint packed_K2 = packed_K >> 1u;
        const uint g_shift = ctz(p.group_size >> 4u);
        const ulong expert_w_stride = static_cast<ulong>(p.N) * packed_K;

        device const uint2* w0 = reinterpret_cast<device const uint2*>(
            W_q + static_cast<ulong>(expert) * expert_w_stride + static_cast<ulong>(row0) * packed_K);
        device const uint2* w1 = has1 ? reinterpret_cast<device const uint2*>(
            W_q + static_cast<ulong>(expert) * expert_w_stride + static_cast<ulong>(row0 + 1u) * packed_K) : w0;
        device const uint2* w2 = has2 ? reinterpret_cast<device const uint2*>(
            W_q + static_cast<ulong>(expert) * expert_w_stride + static_cast<ulong>(row0 + 2u) * packed_K) : w0;
        device const uint2* w3 = has3 ? reinterpret_cast<device const uint2*>(
            W_q + static_cast<ulong>(expert) * expert_w_stride + static_cast<ulong>(row0 + 3u) * packed_K) : w0;

        device const T* s0 = scales + static_cast<ulong>(expert) * expert_grp_stride + static_cast<ulong>(row0) * num_groups;
        device const T* s1 = has1 ? (s0 + num_groups) : s0;
        device const T* s2 = has2 ? (s0 + 2ul * num_groups) : s0;
        device const T* s3 = has3 ? (s0 + 3ul * num_groups) : s0;
        device const T* b0 = biases + static_cast<ulong>(expert) * expert_grp_stride + static_cast<ulong>(row0) * num_groups;
        device const T* b1 = has1 ? (b0 + num_groups) : b0;
        device const T* b2 = has2 ? (b0 + 2ul * num_groups) : b0;
        device const T* b3 = has3 ? (b0 + 3ul * num_groups) : b0;

        for (uint w2_idx = lane_id; w2_idx < packed_K2; w2_idx += 32u) {
            const uint g = w2_idx >> g_shift;
            const uint x_idx = w2_idx << 2u;
            const float4 x0 = float4(x_v[x_idx]);
            const float4 x1 = float4(x_v[x_idx + 1u]);
            const float4 x2 = float4(x_v[x_idx + 2u]);
            const float4 x3 = float4(x_v[x_idx + 3u]);
            const float4 xsum4 = (x0 + x1) + (x2 + x3);
            const float sx = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

            acc0 += q4_dot16(w0[w2_idx], x0, x1, x2, x3, sx, float(s0[g]), float(b0[g]));
            if (has1) acc1 += q4_dot16(w1[w2_idx], x0, x1, x2, x3, sx, float(s1[g]), float(b1[g]));
            if (has2) acc2 += q4_dot16(w2[w2_idx], x0, x1, x2, x3, sx, float(s2[g]), float(b2[g]));
            if (has3) acc3 += q4_dot16(w3[w2_idx], x0, x1, x2, x3, sx, float(s3[g]), float(b3[g]));
        }
    } else {
        const uint packed_K = p.K >> 2u;
        const uint packed_K2 = packed_K >> 1u;
        const uint g_shift = ctz(p.group_size >> 3u);
        const ulong expert_w_stride = static_cast<ulong>(p.N) * packed_K;

        device const uint2* w0 = reinterpret_cast<device const uint2*>(
            W_q + static_cast<ulong>(expert) * expert_w_stride + static_cast<ulong>(row0) * packed_K);
        device const uint2* w1 = has1 ? reinterpret_cast<device const uint2*>(
            W_q + static_cast<ulong>(expert) * expert_w_stride + static_cast<ulong>(row0 + 1u) * packed_K) : w0;
        device const uint2* w2 = has2 ? reinterpret_cast<device const uint2*>(
            W_q + static_cast<ulong>(expert) * expert_w_stride + static_cast<ulong>(row0 + 2u) * packed_K) : w0;
        device const uint2* w3 = has3 ? reinterpret_cast<device const uint2*>(
            W_q + static_cast<ulong>(expert) * expert_w_stride + static_cast<ulong>(row0 + 3u) * packed_K) : w0;

        device const T* s0 = scales + static_cast<ulong>(expert) * expert_grp_stride + static_cast<ulong>(row0) * num_groups;
        device const T* s1 = has1 ? (s0 + num_groups) : s0;
        device const T* s2 = has2 ? (s0 + 2ul * num_groups) : s0;
        device const T* s3 = has3 ? (s0 + 3ul * num_groups) : s0;
        device const T* b0 = biases + static_cast<ulong>(expert) * expert_grp_stride + static_cast<ulong>(row0) * num_groups;
        device const T* b1 = has1 ? (b0 + num_groups) : b0;
        device const T* b2 = has2 ? (b0 + 2ul * num_groups) : b0;
        device const T* b3 = has3 ? (b0 + 3ul * num_groups) : b0;

        for (uint w2_idx = lane_id; w2_idx < packed_K2; w2_idx += 32u) {
            const uint g = w2_idx >> g_shift;
            const uint x_idx = w2_idx << 1u;
            const float4 x0 = float4(x_v[x_idx]);
            const float4 x1 = float4(x_v[x_idx + 1u]);
            const float4 xsum4 = x0 + x1;
            const float sx = (xsum4.x + xsum4.y) + (xsum4.z + xsum4.w);

            acc0 += q8_dot8(w0[w2_idx], x0, x1, sx, float(s0[g]), float(b0[g]));
            if (has1) acc1 += q8_dot8(w1[w2_idx], x0, x1, sx, float(s1[g]), float(b1[g]));
            if (has2) acc2 += q8_dot8(w2[w2_idx], x0, x1, sx, float(s2[g]), float(b2[g]));
            if (has3) acc3 += q8_dot8(w3[w2_idx], x0, x1, sx, float(s3[g]), float(b3[g]));
        }
    }

    acc0 = simd_sum(acc0);
    if (has1) acc1 = simd_sum(acc1);
    if (has2) acc2 = simd_sum(acc2);
    if (has3) acc3 = simd_sum(acc3);

    if (lane_id == 0u) {
        device T* dst = out + (static_cast<ulong>(t) * p.top_k + slot) * p.N;
        dst[row0] = T(acc0);
        if (has1) dst[row0 + 1u] = T(acc1);
        if (has2) dst[row0 + 2u] = T(acc2);
        if (has3) dst[row0 + 3u] = T(acc3);
    }
}

kernel void qmoe_down_gemv_q4_f16(
    device const uint*           W_q        [[buffer(0)]],
    device const half*           scales     [[buffer(1)]],
    device const half*           biases     [[buffer(2)]],
    device const half*           x          [[buffer(3)]],
    device const uint*           expert_ids [[buffer(4)]],
    device half*                 out        [[buffer(5)]],
    constant QuantMoeGemvParams& p          [[buffer(6)]],
    uint3                        tgpig      [[threadgroup_position_in_grid]],
    uint                         sg_id      [[simdgroup_index_in_threadgroup]],
    uint                         lane_id    [[thread_index_in_simdgroup]],
    uint                         sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qmoe_down_gemv_impl<half, half4, 4u>(W_q, scales, biases, x, expert_ids, out, p,
                                         tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qmoe_down_gemv_q4_bf16(
    device const uint*           W_q        [[buffer(0)]],
    device const bfloat*         scales     [[buffer(1)]],
    device const bfloat*         biases     [[buffer(2)]],
    device const bfloat*         x          [[buffer(3)]],
    device const uint*           expert_ids [[buffer(4)]],
    device bfloat*               out        [[buffer(5)]],
    constant QuantMoeGemvParams& p          [[buffer(6)]],
    uint3                        tgpig      [[threadgroup_position_in_grid]],
    uint                         sg_id      [[simdgroup_index_in_threadgroup]],
    uint                         lane_id    [[thread_index_in_simdgroup]],
    uint                         sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qmoe_down_gemv_impl<bfloat, bfloat4, 4u>(W_q, scales, biases, x, expert_ids, out, p,
                                             tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qmoe_down_gemv_q8_f16(
    device const uint*           W_q        [[buffer(0)]],
    device const half*           scales     [[buffer(1)]],
    device const half*           biases     [[buffer(2)]],
    device const half*           x          [[buffer(3)]],
    device const uint*           expert_ids [[buffer(4)]],
    device half*                 out        [[buffer(5)]],
    constant QuantMoeGemvParams& p          [[buffer(6)]],
    uint3                        tgpig      [[threadgroup_position_in_grid]],
    uint                         sg_id      [[simdgroup_index_in_threadgroup]],
    uint                         lane_id    [[thread_index_in_simdgroup]],
    uint                         sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qmoe_down_gemv_impl<half, half4, 8u>(W_q, scales, biases, x, expert_ids, out, p,
                                         tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qmoe_down_gemv_q8_bf16(
    device const uint*           W_q        [[buffer(0)]],
    device const bfloat*         scales     [[buffer(1)]],
    device const bfloat*         biases     [[buffer(2)]],
    device const bfloat*         x          [[buffer(3)]],
    device const uint*           expert_ids [[buffer(4)]],
    device bfloat*               out        [[buffer(5)]],
    constant QuantMoeGemvParams& p          [[buffer(6)]],
    uint3                        tgpig      [[threadgroup_position_in_grid]],
    uint                         sg_id      [[simdgroup_index_in_threadgroup]],
    uint                         lane_id    [[thread_index_in_simdgroup]],
    uint                         sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qmoe_down_gemv_impl<bfloat, bfloat4, 8u>(W_q, scales, biases, x, expert_ids, out, p,
                                             tgpig, sg_id, lane_id, sgs_per_tg);
}
