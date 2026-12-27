// Optimized Transformer compute kernels (FP16 & BF16, float32 accumulation).
// Phase 3: Fused add+rmsnorm, fused rope+kv_append, fused qkv_gemv,
//          fused gate_up_swiglu_gemv, zero-spill FlashDecoding attention,
//          and hardware simdgroup_matrix tiled prefill GEMM.

// ============================================================================
// 1. Embedding Lookup: out[t, d] = table[token_ids[t], d] * scale
// ============================================================================
template <typename T>
inline void embedding_impl(
    device const T*       table,
    device const uint*    token_ids,
    device T*             out,
    constant EmbedParams& p,
    uint2                 gid)
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.hidden_size) return;
    uint tok = token_ids[t];
    T val = table[static_cast<ulong>(tok) * p.hidden_size + d];
    if (p.scale != 1.0f) {
        val = T(float(val) * p.scale);
    }
    out[static_cast<ulong>(t) * p.hidden_size + d] = val;
}

kernel void embedding_f16(
    device const half*    table     [[buffer(0)]],
    device const uint*    token_ids [[buffer(1)]],
    device half*          out       [[buffer(2)]],
    constant EmbedParams& p         [[buffer(3)]],
    uint2                 gid       [[thread_position_in_grid]])
{
    embedding_impl<half>(table, token_ids, out, p, gid);
}

kernel void embedding_bf16(
    device const bfloat*  table     [[buffer(0)]],
    device const uint*    token_ids [[buffer(1)]],
    device bfloat*        out       [[buffer(2)]],
    constant EmbedParams& p         [[buffer(3)]],
    uint2                 gid       [[thread_position_in_grid]])
{
    embedding_impl<bfloat>(table, token_ids, out, p, gid);
}

// ============================================================================
// 2. RMSNorm & Fused Residual-Add + RMSNorm
// Launch: 1 threadgroup (256 threads) per row.
// ============================================================================
template <typename T, bool FUSED_ADD>
inline void rmsnorm_core_impl(
    device T*               x,
    device const T*         residual,
    device const T*         weight,
    device T*               out,
    constant RmsNormParams& p,
    uint                    row,
    uint                    tid,
    uint                    tg_size,
    uint                    sg_id,
    uint                    lane_id,
    uint                    num_sgs,
    threadgroup float*      shared_sums)
{
    if (row >= p.rows) return;
    const uint H = p.hidden_size;
    device T*       x_row = x + static_cast<ulong>(row) * H;
    device const T* r_row = FUSED_ADD ? (residual + static_cast<ulong>(row) * H) : nullptr;
    device T*       o_row = out + static_cast<ulong>(row) * H;

    float sum_sq = 0.0f;
    for (uint i = tid; i < H; i += tg_size) {
        float v = float(x_row[i]);
        if (FUSED_ADD) {
            v = float(T(v + float(r_row[i])));
            x_row[i] = T(v);
        }
        sum_sq += v * v;
    }

    sum_sq = simd_sum(sum_sq);
    if (lane_id == 0u) {
        shared_sums[sg_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float total = (lane_id < num_sgs) ? shared_sums[lane_id] : 0.0f;
        total = simd_sum(total);
        if (lane_id == 0u) {
            shared_sums[0] = rsqrt(total / float(H) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = shared_sums[0];
    for (uint i = tid; i < H; i += tg_size) {
        T norm_val = T(float(x_row[i]) * inv_rms);
        o_row[i] = T(float(norm_val) * (float(weight[i]) + p.weight_offset));
    }
}

kernel void rmsnorm_f16(
    device half*            x       [[buffer(0)]],
    device const half*      weight  [[buffer(1)]],
    device half*            out     [[buffer(2)]],
    constant RmsNormParams& p       [[buffer(3)]],
    uint                    row     [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    tg_size [[threads_per_threadgroup]],
    uint                    sg_id   [[simdgroup_index_in_threadgroup]],
    uint                    lane_id [[thread_index_in_simdgroup]],
    uint                    num_sgs [[simdgroups_per_threadgroup]])
{
    threadgroup float shared_sums[32];
    rmsnorm_core_impl<half, false>(x, nullptr, weight, out, p, row, tid, tg_size, sg_id, lane_id, num_sgs, shared_sums);
}

kernel void rmsnorm_bf16(
    device bfloat*          x       [[buffer(0)]],
    device const bfloat*    weight  [[buffer(1)]],
    device bfloat*          out     [[buffer(2)]],
    constant RmsNormParams& p       [[buffer(3)]],
    uint                    row     [[threadgroup_position_in_grid]],
    uint                    tid     [[thread_index_in_threadgroup]],
    uint                    tg_size [[threads_per_threadgroup]],
    uint                    sg_id   [[simdgroup_index_in_threadgroup]],
    uint                    lane_id [[thread_index_in_simdgroup]],
    uint                    num_sgs [[simdgroups_per_threadgroup]])
{
    threadgroup float shared_sums[32];
    rmsnorm_core_impl<bfloat, false>(x, nullptr, weight, out, p, row, tid, tg_size, sg_id, lane_id, num_sgs, shared_sums);
}

kernel void add_rmsnorm_f16(
    device half*            x        [[buffer(0)]],
    device const half*      residual [[buffer(1)]],
    device const half*      weight   [[buffer(2)]],
    device half*            out      [[buffer(3)]],
    constant RmsNormParams& p        [[buffer(4)]],
    uint                    row      [[threadgroup_position_in_grid]],
    uint                    tid      [[thread_index_in_threadgroup]],
    uint                    tg_size  [[threads_per_threadgroup]],
    uint                    sg_id    [[simdgroup_index_in_threadgroup]],
    uint                    lane_id  [[thread_index_in_simdgroup]],
    uint                    num_sgs  [[simdgroups_per_threadgroup]])
{
    threadgroup float shared_sums[32];
    rmsnorm_core_impl<half, true>(x, residual, weight, out, p, row, tid, tg_size, sg_id, lane_id, num_sgs, shared_sums);
}

kernel void add_rmsnorm_bf16(
    device bfloat*          x        [[buffer(0)]],
    device const bfloat*    residual [[buffer(1)]],
    device const bfloat*    weight   [[buffer(2)]],
    device bfloat*          out      [[buffer(3)]],
    constant RmsNormParams& p        [[buffer(4)]],
    uint                    row      [[threadgroup_position_in_grid]],
    uint                    tid      [[thread_index_in_threadgroup]],
    uint                    tg_size  [[threads_per_threadgroup]],
    uint                    sg_id    [[simdgroup_index_in_threadgroup]],
    uint                    lane_id  [[thread_index_in_simdgroup]],
    uint                    num_sgs  [[simdgroups_per_threadgroup]])
{
    threadgroup float shared_sums[32];
    rmsnorm_core_impl<bfloat, true>(x, residual, weight, out, p, row, tid, tg_size, sg_id, lane_id, num_sgs, shared_sums);
}

// ============================================================================
// 2b. Per-Head RMSNorm (Qwen3 QK-Norm: in-place over [seq_len, num_heads, head_dim])
// Launch: threadgroupsPerGrid   = (num_heads, seq_len, 1)
//         threadsPerThreadgroup = (32, 1, 1)  (1 SIMD-group per head, zero barrier)
// ============================================================================
template <typename T>
inline void head_rmsnorm_impl(
    device T*                   x,
    device const T*             weight,
    constant HeadRmsNormParams& p,
    uint2                       tgp,
    uint                        lane_id)
{
    const uint h = tgp.x;
    const uint t = tgp.y;
    if (h >= p.num_heads || t >= p.seq_len) return;

    const uint D = p.head_dim;
    device T* row = x + (static_cast<ulong>(t) * p.num_heads + h) * D;

    float sum_sq = 0.0f;
    for (uint d = lane_id; d < D; d += 32u) {
        float v = float(row[d]);
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    const float inv_rms = rsqrt(sum_sq / float(D) + p.eps);

    for (uint d = lane_id; d < D; d += 32u) {
        T norm_val = T(float(row[d]) * inv_rms);
        row[d] = T(float(norm_val) * (float(weight[d]) + p.weight_offset));
    }
}

kernel void head_rmsnorm_f16(
    device half*                x       [[buffer(0)]],
    device const half*          weight  [[buffer(1)]],
    constant HeadRmsNormParams& p       [[buffer(2)]],
    uint2                       tgp     [[threadgroup_position_in_grid]],
    uint                        lane_id [[thread_index_in_simdgroup]])
{
    head_rmsnorm_impl<half>(x, weight, p, tgp, lane_id);
}

kernel void head_rmsnorm_bf16(
    device bfloat*              x       [[buffer(0)]],
    device const bfloat*        weight  [[buffer(1)]],
    constant HeadRmsNormParams& p       [[buffer(2)]],
    uint2                       tgp     [[threadgroup_position_in_grid]],
    uint                        lane_id [[thread_index_in_simdgroup]])
{
    head_rmsnorm_impl<bfloat>(x, weight, p, tgp, lane_id);
}

// ============================================================================
// 3. Fused RoPE (Q in-place + K rotated directly into k_cache) + V -> v_cache
// Grid: (head_dim / 2, num_q_heads + num_kv_heads, seq_len)
// ============================================================================
template <typename T>
inline void rope_kv_append_impl(
    device T*              q,
    device const T*        k_in,
    device const T*        v_in,
    device T*              k_cache,
    device T*              v_cache,
    device const float*    inv_freq,
    constant RopeKvParams& p,
    uint3                  gid)
{
    const uint half_dim = p.head_dim / 2u;
    const uint i = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    if (i >= half_dim || h >= (p.num_q_heads + p.num_kv_heads) || t >= p.seq_len) return;

    const uint rot_dim = (p.rotary_dim > 0u && p.rotary_dim < p.head_dim) ? p.rotary_dim : p.head_dim;
    const uint rot_half = rot_dim / 2u;
    const uint pos = p.pos_offset + t;
    const bool apply_q_scale = (p.attn_scale_beta > 0.0f && p.orig_max_pos > 0u);
    const float q_scale = apply_q_scale
                              ? (1.0f + p.attn_scale_beta *
                                            log(1.0f + floor(float(pos) / float(p.orig_max_pos))))
                              : 1.0f;

    if (i < rot_half) {
        const float angle = float(pos) * inv_freq[i];
        const float c = cos(angle) * p.rope_mscale;
        const float s = sin(angle) * p.rope_mscale;

        if (h < p.num_q_heads) {
            const ulong base = (static_cast<ulong>(t) * p.num_q_heads + h) * p.head_dim;
            const float x0 = float(q[base + i]);
            const float x1 = float(q[base + i + rot_half]);
            float rq0 = (x0 * c - x1 * s) * q_scale;
            float rq1 = (x1 * c + x0 * s) * q_scale;
            q[base + i]            = T(rq0);
            q[base + i + rot_half] = T(rq1);
        } else {
            const uint kvh = h - p.num_q_heads;
            const ulong src_base = (static_cast<ulong>(t) * p.num_kv_heads + kvh) * p.head_dim;
            const ulong dst_base = (static_cast<ulong>(kvh) * p.max_seq_len + pos) * p.head_dim;

            const float k0 = float(k_in[src_base + i]);
            const float k1 = float(k_in[src_base + i + rot_half]);
            k_cache[dst_base + i]            = T(k0 * c - k1 * s);
            k_cache[dst_base + i + rot_half] = T(k1 * c + k0 * s);

            v_cache[dst_base + i]            = v_in[src_base + i];
            v_cache[dst_base + i + rot_half] = v_in[src_base + i + rot_half];
        }
    } else {
        // Partial RoPE pass-through for channels [rot_dim .. head_dim - 1]
        const uint d0 = rot_dim + 2u * (i - rot_half);
        const uint d1 = d0 + 1u;
        if (h < p.num_q_heads) {
            if (apply_q_scale) {
                const ulong base = (static_cast<ulong>(t) * p.num_q_heads + h) * p.head_dim;
                q[base + d0] = T(float(q[base + d0]) * q_scale);
                q[base + d1] = T(float(q[base + d1]) * q_scale);
            }
        } else {
            const uint kvh = h - p.num_q_heads;
            const ulong src_base = (static_cast<ulong>(t) * p.num_kv_heads + kvh) * p.head_dim;
            const ulong dst_base = (static_cast<ulong>(kvh) * p.max_seq_len + pos) * p.head_dim;
            k_cache[dst_base + d0] = k_in[src_base + d0];
            k_cache[dst_base + d1] = k_in[src_base + d1];
            v_cache[dst_base + d0] = v_in[src_base + d0];
            v_cache[dst_base + d1] = v_in[src_base + d1];
        }
    }
}

kernel void rope_kv_append_f16(
    device half*           q        [[buffer(0)]],
    device const half*     k_in     [[buffer(1)]],
    device const half*     v_in     [[buffer(2)]],
    device half*           k_cache  [[buffer(3)]],
    device half*           v_cache  [[buffer(4)]],
    device const float*    inv_freq [[buffer(5)]],
    constant RopeKvParams& p        [[buffer(6)]],
    uint3                  gid      [[thread_position_in_grid]])
{
    rope_kv_append_impl<half>(q, k_in, v_in, k_cache, v_cache, inv_freq, p, gid);
}

kernel void rope_kv_append_bf16(
    device bfloat*         q        [[buffer(0)]],
    device const bfloat*   k_in     [[buffer(1)]],
    device const bfloat*   v_in     [[buffer(2)]],
    device bfloat*         k_cache  [[buffer(3)]],
    device bfloat*         v_cache  [[buffer(4)]],
    device const float*    inv_freq [[buffer(5)]],
    constant RopeKvParams& p        [[buffer(6)]],
    uint3                  gid      [[thread_position_in_grid]])
{
    rope_kv_append_impl<bfloat>(q, k_in, v_in, k_cache, v_cache, inv_freq, p, gid);
}

// Standalone kv_append retained for unit tests
template <typename T>
inline void kv_append_impl(
    device const T*          k_in,
    device const T*          v_in,
    device T*                k_cache,
    device T*                v_cache,
    constant KvAppendParams& p,
    uint3                    gid)
{
    const uint d = gid.x;
    const uint h = gid.y;
    const uint t = gid.z;
    if (d >= p.head_dim || h >= p.num_kv_heads || t >= p.seq_len) return;

    const ulong src_idx = (static_cast<ulong>(t) * p.num_kv_heads + h) * p.head_dim + d;
    const ulong dst_pos = p.pos_offset + t;
    const ulong dst_idx = (static_cast<ulong>(h) * p.max_seq_len + dst_pos) * p.head_dim + d;

    k_cache[dst_idx] = k_in[src_idx];
    v_cache[dst_idx] = v_in[src_idx];
}

kernel void kv_append_f16(
    device const half*       k_in    [[buffer(0)]],
    device const half*       v_in    [[buffer(1)]],
    device half*             k_cache [[buffer(2)]],
    device half*             v_cache [[buffer(3)]],
    constant KvAppendParams& p       [[buffer(4)]],
    uint3                    gid     [[thread_position_in_grid]])
{
    kv_append_impl<half>(k_in, v_in, k_cache, v_cache, p, gid);
}

kernel void kv_append_bf16(
    device const bfloat*     k_in    [[buffer(0)]],
    device const bfloat*     v_in    [[buffer(1)]],
    device bfloat*           k_cache [[buffer(2)]],
    device bfloat*           v_cache [[buffer(3)]],
    constant KvAppendParams& p       [[buffer(4)]],
    uint3                    gid     [[thread_position_in_grid]])
{
    kv_append_impl<bfloat>(k_in, v_in, k_cache, v_cache, p, gid);
}

// ============================================================================
// 4. Zero-Spill Multi-SIMD-Group FlashDecoding Causal GQA Attention
// Launch: threadgroupsPerGrid   = (num_q_heads, seq_len, 1)
//         threadsPerThreadgroup = (32, NUM_SGS, 1)  (NUM_SGS <= 8, typically 4)
// Specialized register-only paths for head_dim == 64 (float2) and 128 (float4).
// ============================================================================
inline float apply_softcap(float score, float cap) {
    return (cap > 0.0f) ? (cap * tanh(clamp(score / cap, -10.0f, 10.0f))) : score;
}

inline float gelu_tanh(float x) {
    // Avoid fast-math tanh overflow (exp(2z) = inf -> NaN) for |x| >= ~10.
    if (x >= 8.0f) return x;
    if (x <= -8.0f) return 0.0f;
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

template <typename T, typename T2, typename T4>
inline void attention_flash_impl(
    device const T*           q,
    device const T*           k_cache,
    device const T*           v_cache,
    device T*                 out,
    constant AttentionParams& p,
    uint2                     tgpig,
    uint                      sg_id,
    uint                      lane,
    uint                      num_sgs,
    threadgroup float*        tg_m,
    threadgroup float*        tg_l,
    threadgroup float*        tg_o)  // [8 * 256]
{
    const uint qh = tgpig.x;
    const uint t  = tgpig.y;
    if (qh >= p.num_q_heads || t >= p.seq_len) return;

    const uint gqa_ratio = p.num_q_heads / p.num_kv_heads;
    const uint kvh = qh / gqa_ratio;
    const uint D = p.head_dim;
    const uint kv_len = (p.is_causal != 0u) ? (p.pos_offset + t + 1u) : (p.pos_offset + p.seq_len);
    const uint s_start = (p.is_causal != 0u && p.window_size > 0u && kv_len > p.window_size)
                             ? (kv_len - p.window_size)
                             : 0u;

    device const T* q_ptr  = q + (static_cast<ulong>(t) * p.num_q_heads + qh) * D;
    device const T* k_base = k_cache + (static_cast<ulong>(kvh) * p.max_seq_len) * D;
    device const T* v_base = v_cache + (static_cast<ulong>(kvh) * p.max_seq_len) * D;
    device T*       o_ptr  = out + (static_cast<ulong>(t) * p.num_q_heads + qh) * D;

    if (D == 64u) {
        // Each lane owns 2 contiguous elements: indices (2*lane, 2*lane+1) -> coalesced T2 loads!
        const device T2* q_v = reinterpret_cast<device const T2*>(q_ptr);
        const float2 q_reg = float2(q_v[lane]);
        float2 o_reg = float2(0.0f);
        float m = -INFINITY;
        float l_sum = 0.0f;

        for (uint s = s_start + sg_id; s < kv_len; s += num_sgs) {
            const device T2* k_row = reinterpret_cast<device const T2*>(k_base + static_cast<ulong>(s) * 64u);
            const device T2* v_row = reinterpret_cast<device const T2*>(v_base + static_cast<ulong>(s) * 64u);

            float score = apply_softcap(simd_sum(dot(q_reg, float2(k_row[lane]))) * p.scale, p.softcap);
            float new_m = max(m, score);
            float exp_old = exp(m - new_m);
            float exp_new = exp(score - new_m);
            l_sum = l_sum * exp_old + exp_new;
            m = new_m;
            o_reg = o_reg * exp_old + exp_new * float2(v_row[lane]);
        }

        if (num_sgs == 1u) {
            float inv_l = 1.0f / l_sum;
            o_ptr[2u * lane]      = T(o_reg.x * inv_l);
            o_ptr[2u * lane + 1u] = T(o_reg.y * inv_l);
            return;
        }

        if (lane == 0u) {
            tg_m[sg_id] = m;
            tg_l[sg_id] = l_sum;
        }
        tg_o[sg_id * 64u + 2u * lane]      = o_reg.x;
        tg_o[sg_id * 64u + 2u * lane + 1u] = o_reg.y;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            float m_all = -INFINITY;
            for (uint s = 0u; s < num_sgs; ++s) {
                if (tg_l[s] > 0.0f) m_all = max(m_all, tg_m[s]);
            }
            float l_all = 0.0f;
            float2 o_all = float2(0.0f);
            for (uint s = 0u; s < num_sgs; ++s) {
                if (tg_l[s] > 0.0f) {
                    float w = exp(tg_m[s] - m_all);
                    l_all += tg_l[s] * w;
                    o_all.x += tg_o[s * 64u + 2u * lane] * w;
                    o_all.y += tg_o[s * 64u + 2u * lane + 1u] * w;
                }
            }
            float inv_l = 1.0f / l_all;
            o_ptr[2u * lane]      = T(o_all.x * inv_l);
            o_ptr[2u * lane + 1u] = T(o_all.y * inv_l);
        }
        return;
    }

    if (D == 128u) {
        // Each lane owns 4 contiguous elements: coalesced T4 loads!
        const device T4* q_v = reinterpret_cast<device const T4*>(q_ptr);
        const float4 q_reg = float4(q_v[lane]);
        float4 o_reg = float4(0.0f);
        float m = -INFINITY;
        float l_sum = 0.0f;

        for (uint s = s_start + sg_id; s < kv_len; s += num_sgs) {
            const device T4* k_row = reinterpret_cast<device const T4*>(k_base + static_cast<ulong>(s) * 128u);
            const device T4* v_row = reinterpret_cast<device const T4*>(v_base + static_cast<ulong>(s) * 128u);

            float score = apply_softcap(simd_sum(dot(q_reg, float4(k_row[lane]))) * p.scale, p.softcap);
            float new_m = max(m, score);
            float exp_old = exp(m - new_m);
            float exp_new = exp(score - new_m);
            l_sum = l_sum * exp_old + exp_new;
            m = new_m;
            o_reg = o_reg * exp_old + exp_new * float4(v_row[lane]);
        }

        if (num_sgs == 1u) {
            float inv_l = 1.0f / l_sum;
            device T* dst = o_ptr + 4u * lane;
            dst[0] = T(o_reg.x * inv_l);
            dst[1] = T(o_reg.y * inv_l);
            dst[2] = T(o_reg.z * inv_l);
            dst[3] = T(o_reg.w * inv_l);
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
            float m_all = -INFINITY;
            for (uint s = 0u; s < num_sgs; ++s) {
                if (tg_l[s] > 0.0f) m_all = max(m_all, tg_m[s]);
            }
            float l_all = 0.0f;
            float4 o_all = float4(0.0f);
            for (uint s = 0u; s < num_sgs; ++s) {
                if (tg_l[s] > 0.0f) {
                    float w = exp(tg_m[s] - m_all);
                    l_all += tg_l[s] * w;
                    threadgroup const float* src = tg_o + s * 128u + 4u * lane;
                    o_all += float4(src[0], src[1], src[2], src[3]) * w;
                }
            }
            float inv_l = 1.0f / l_all;
            device T* dst = o_ptr + 4u * lane;
            dst[0] = T(o_all.x * inv_l);
            dst[1] = T(o_all.y * inv_l);
            dst[2] = T(o_all.z * inv_l);
            dst[3] = T(o_all.w * inv_l);
        }
        return;
    }

    if (D == 256u) {
        // Each lane owns 8 elements as two float4s (Gemma 2/3 head_dim=256).
        const device T4* q_v = reinterpret_cast<device const T4*>(q_ptr);
        const float4 q0 = float4(q_v[lane]);
        const float4 q1 = float4(q_v[lane + 32u]);
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);
        float m = -INFINITY;
        float l_sum = 0.0f;

        for (uint s = s_start + sg_id; s < kv_len; s += num_sgs) {
            const device T4* k_row = reinterpret_cast<device const T4*>(k_base + static_cast<ulong>(s) * 256u);
            const device T4* v_row = reinterpret_cast<device const T4*>(v_base + static_cast<ulong>(s) * 256u);

            float dsum = dot(q0, float4(k_row[lane])) + dot(q1, float4(k_row[lane + 32u]));
            float score = apply_softcap(simd_sum(dsum) * p.scale, p.softcap);
            float new_m = max(m, score);
            float exp_old = exp(m - new_m);
            float exp_new = exp(score - new_m);
            l_sum = l_sum * exp_old + exp_new;
            m = new_m;
            o0 = o0 * exp_old + exp_new * float4(v_row[lane]);
            o1 = o1 * exp_old + exp_new * float4(v_row[lane + 32u]);
        }

        if (num_sgs == 1u) {
            float inv_l = 1.0f / l_sum;
            device T* d0 = o_ptr + 4u * lane;
            device T* d1 = o_ptr + 4u * (lane + 32u);
            d0[0] = T(o0.x * inv_l); d0[1] = T(o0.y * inv_l); d0[2] = T(o0.z * inv_l); d0[3] = T(o0.w * inv_l);
            d1[0] = T(o1.x * inv_l); d1[1] = T(o1.y * inv_l); d1[2] = T(o1.z * inv_l); d1[3] = T(o1.w * inv_l);
            return;
        }

        if (lane == 0u) {
            tg_m[sg_id] = m;
            tg_l[sg_id] = l_sum;
        }
        threadgroup float* od0 = tg_o + sg_id * 256u + 4u * lane;
        threadgroup float* od1 = tg_o + sg_id * 256u + 4u * (lane + 32u);
        od0[0] = o0.x; od0[1] = o0.y; od0[2] = o0.z; od0[3] = o0.w;
        od1[0] = o1.x; od1[1] = o1.y; od1[2] = o1.z; od1[3] = o1.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            float m_all = -INFINITY;
            for (uint s = 0u; s < num_sgs; ++s) {
                if (tg_l[s] > 0.0f) m_all = max(m_all, tg_m[s]);
            }
            float l_all = 0.0f;
            float4 oa0 = float4(0.0f);
            float4 oa1 = float4(0.0f);
            for (uint s = 0u; s < num_sgs; ++s) {
                if (tg_l[s] > 0.0f) {
                    float w = exp(tg_m[s] - m_all);
                    l_all += tg_l[s] * w;
                    threadgroup const float* s0 = tg_o + s * 256u + 4u * lane;
                    threadgroup const float* s1 = tg_o + s * 256u + 4u * (lane + 32u);
                    oa0 += float4(s0[0], s0[1], s0[2], s0[3]) * w;
                    oa1 += float4(s1[0], s1[1], s1[2], s1[3]) * w;
                }
            }
            float inv_l = 1.0f / l_all;
            device T* d0 = o_ptr + 4u * lane;
            device T* d1 = o_ptr + 4u * (lane + 32u);
            d0[0] = T(oa0.x * inv_l); d0[1] = T(oa0.y * inv_l); d0[2] = T(oa0.z * inv_l); d0[3] = T(oa0.w * inv_l);
            d1[0] = T(oa1.x * inv_l); d1[1] = T(oa1.y * inv_l); d1[2] = T(oa1.z * inv_l); d1[3] = T(oa1.w * inv_l);
        }
        return;
    }

    // Generic fallback (head_dim != 64, 128, 256): single SIMD-group 0 runs sequentially.
    if (sg_id != 0u) return;
    float q_reg[8];
    float o_reg[8];
    const uint n_reg = (D + 31u) / 32u;
    for (uint r = 0u; r < n_reg; ++r) {
        uint d = r * 32u + lane;
        q_reg[r] = (d < D) ? float(q_ptr[d]) : 0.0f;
        o_reg[r] = 0.0f;
    }
    float m = -INFINITY;
    float l_sum = 0.0f;
    for (uint s = s_start; s < kv_len; ++s) {
        device const T* k_row = k_base + static_cast<ulong>(s) * D;
        device const T* v_row = v_base + static_cast<ulong>(s) * D;
        float dot_val = 0.0f;
        for (uint r = 0u; r < n_reg; ++r) {
            uint d = r * 32u + lane;
            if (d < D) dot_val += q_reg[r] * float(k_row[d]);
        }
        float score = apply_softcap(simd_sum(dot_val) * p.scale, p.softcap);
        float new_m = max(m, score);
        float exp_old = exp(m - new_m);
        float exp_new = exp(score - new_m);
        l_sum = l_sum * exp_old + exp_new;
        m = new_m;
        for (uint r = 0u; r < n_reg; ++r) {
            uint d = r * 32u + lane;
            if (d < D) o_reg[r] = o_reg[r] * exp_old + exp_new * float(v_row[d]);
        }
    }
    float inv_l = 1.0f / l_sum;
    for (uint r = 0u; r < n_reg; ++r) {
        uint d = r * 32u + lane;
        if (d < D) o_ptr[d] = T(o_reg[r] * inv_l);
    }
}

kernel void attention_f16(
    device const half*        q       [[buffer(0)]],
    device const half*        k_cache [[buffer(1)]],
    device const half*        v_cache [[buffer(2)]],
    device half*              out     [[buffer(3)]],
    constant AttentionParams& p       [[buffer(4)]],
    uint2                     tgpig   [[threadgroup_position_in_grid]],
    uint                      sg_id   [[simdgroup_index_in_threadgroup]],
    uint                      lane    [[thread_index_in_simdgroup]],
    uint                      num_sgs [[simdgroups_per_threadgroup]])
{
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8 * 256];
    attention_flash_impl<half, half2, half4>(q, k_cache, v_cache, out, p, tgpig, sg_id, lane, num_sgs, tg_m, tg_l, tg_o);
}

kernel void attention_bf16(
    device const bfloat*      q       [[buffer(0)]],
    device const bfloat*      k_cache [[buffer(1)]],
    device const bfloat*      v_cache [[buffer(2)]],
    device bfloat*            out     [[buffer(3)]],
    constant AttentionParams& p       [[buffer(4)]],
    uint2                     tgpig   [[threadgroup_position_in_grid]],
    uint                      sg_id   [[simdgroup_index_in_threadgroup]],
    uint                      lane    [[thread_index_in_simdgroup]],
    uint                      num_sgs [[simdgroups_per_threadgroup]])
{
    threadgroup float tg_m[8];
    threadgroup float tg_l[8];
    threadgroup float tg_o[8 * 256];
    attention_flash_impl<bfloat, bfloat2, bfloat4>(q, k_cache, v_cache, out, p, tgpig, sg_id, lane, num_sgs, tg_m, tg_l, tg_o);
}

// ============================================================================
// 4b. GQA-Grouped Split-K FlashDecoding (Decode T == 1, head_dim == 64 or 128)
//     1 threadgroup per (kv_head, kv_split). All GQA Q-heads sharing a KV head
//     read K/V from threadgroup SRAM (loaded once per tile), cutting KV DRAM
//     bandwidth by gqa_ratio (e.g. 7x-8x on Qwen2.5-0.5B/3B/7B)!
//     Launch pass 1: threadgroupsPerGrid   = (num_kv_heads, num_splits, 1)
//                    threadsPerThreadgroup = (32, min(gqa_ratio, 8), 1)
//     Launch pass 2: threadgroupsPerGrid   = (num_q_heads, 1, 1)
//                    threadsPerThreadgroup = (32, 1, 1)
// ============================================================================
template <typename T, typename T2, typename T4>
inline void attention_decode_gqa_split_impl(
    device const T*                q,
    device const T*                k_cache,
    device const T*                v_cache,
    device float*                  partial_o,  // [num_q_heads, num_splits, head_dim]
    device float*                  partial_m,  // [num_q_heads, num_splits]
    device float*                  partial_l,  // [num_q_heads, num_splits]
    constant AttentionSplitParams& p,
    uint2                          tgpig,
    uint                           sg_id,
    uint                           lane,
    uint                           num_sgs,
    threadgroup T*                 Ks,         // [16 * 128]
    threadgroup T*                 Vs)         // [16 * 128]
{
    constexpr uint BKV = 16u;
    const uint kvh = tgpig.x;
    const uint split_id = tgpig.y;
    if (kvh >= p.num_kv_heads || split_id >= p.num_splits) return;

    const uint gqa_ratio = p.num_q_heads / p.num_kv_heads;
    const uint D = p.head_dim;

    const uint win_start = (p.window_size > 0u && p.kv_len > p.window_size)
                               ? (p.kv_len - p.window_size)
                               : 0u;
    const uint active_len = p.kv_len - win_start;
    const uint chunk = (active_len + p.num_splits - 1u) / p.num_splits;
    const uint s_start = win_start + split_id * chunk;
    const uint s_end = min(s_start + chunk, p.kv_len);

    // If this split is empty, write sentinel l = 0 and return.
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

    device const T* k_base = k_cache + (static_cast<ulong>(kvh) * p.max_seq_len) * D;
    device const T* v_base = v_cache + (static_cast<ulong>(kvh) * p.max_seq_len) * D;

    const uint tid = sg_id * 32u + lane;
    const uint tg_threads = num_sgs * 32u;

    // Loop over Q-head batches of size `num_sgs` (usually 1 iteration since gqa_ratio <= 8).
    for (uint g_base = 0u; g_base < gqa_ratio; g_base += num_sgs) {
        const uint g = g_base + sg_id;
        const bool active_q = (g < gqa_ratio);
        const uint qh = kvh * gqa_ratio + min(g, gqa_ratio - 1u);
        device const T* q_ptr = q + static_cast<ulong>(qh) * D;

        if (D == 256u) {
            constexpr uint BKV_256 = 8u;  // 8 * 256 == 16 * 128 SRAM elements
            const device T4* q_v = reinterpret_cast<device const T4*>(q_ptr);
            const float4 q0 = active_q ? float4(q_v[lane]) : float4(0.0f);
            const float4 q1 = active_q ? float4(q_v[lane + 32u]) : float4(0.0f);
            float4 o0 = float4(0.0f);
            float4 o1 = float4(0.0f);
            float m = -INFINITY;
            float l_sum = 0.0f;

            for (uint s0 = s_start; s0 < s_end; s0 += BKV_256) {
                const uint tile_len = min(BKV_256, s_end - s0);
                const uint total_v4 = tile_len * 64u;
                for (uint idx = tid; idx < total_v4; idx += tg_threads) {
                    const uint row = idx >> 6u;
                    const uint col = idx & 63u;
                    const device T4* k_src = reinterpret_cast<device const T4*>(k_base + static_cast<ulong>(s0 + row) * 256u);
                    const device T4* v_src = reinterpret_cast<device const T4*>(v_base + static_cast<ulong>(s0 + row) * 256u);
                    reinterpret_cast<threadgroup T4*>(Ks + row * 256u)[col] = k_src[col];
                    reinterpret_cast<threadgroup T4*>(Vs + row * 256u)[col] = v_src[col];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (active_q) {
                    for (uint j = 0u; j < tile_len; ++j) {
                        threadgroup const T4* k_row = reinterpret_cast<threadgroup const T4*>(Ks + j * 256u);
                        threadgroup const T4* v_row = reinterpret_cast<threadgroup const T4*>(Vs + j * 256u);
                        const float dsum = dot(q0, float4(k_row[lane])) + dot(q1, float4(k_row[lane + 32u]));
                        const float score = apply_softcap(simd_sum(dsum) * p.scale, p.softcap);
                        const float new_m = max(m, score);
                        const float exp_old = exp(m - new_m);
                        const float exp_new = exp(score - new_m);
                        l_sum = l_sum * exp_old + exp_new;
                        m = new_m;
                        o0 = o0 * exp_old + exp_new * float4(v_row[lane]);
                        o1 = o1 * exp_old + exp_new * float4(v_row[lane + 32u]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (active_q) {
                const ulong slot = static_cast<ulong>(qh) * p.num_splits + split_id;
                if (lane == 0u) {
                    partial_m[slot] = m;
                    partial_l[slot] = l_sum;
                }
                device float* d0 = partial_o + slot * 256u + 4u * lane;
                device float* d1 = partial_o + slot * 256u + 4u * (lane + 32u);
                d0[0] = o0.x; d0[1] = o0.y; d0[2] = o0.z; d0[3] = o0.w;
                d1[0] = o1.x; d1[1] = o1.y; d1[2] = o1.z; d1[3] = o1.w;
            }
        } else if (D == 128u) {
            const float4 q_reg = active_q ? float4(reinterpret_cast<device const T4*>(q_ptr)[lane]) : float4(0.0f);
            float4 o_reg = float4(0.0f);
            float m = -INFINITY;
            float l_sum = 0.0f;

            for (uint s0 = s_start; s0 < s_end; s0 += BKV) {
                const uint tile_len = min(BKV, s_end - s0);
                // Cooperatively load [tile_len, 128] K and V into threadgroup SRAM via coalesced T4 loads.
                const uint total_v4 = tile_len * 32u;
                for (uint idx = tid; idx < total_v4; idx += tg_threads) {
                    const uint row = idx >> 5u;
                    const uint col = idx & 31u;
                    const device T4* k_src = reinterpret_cast<device const T4*>(k_base + static_cast<ulong>(s0 + row) * 128u);
                    const device T4* v_src = reinterpret_cast<device const T4*>(v_base + static_cast<ulong>(s0 + row) * 128u);
                    reinterpret_cast<threadgroup T4*>(Ks + row * 128u)[col] = k_src[col];
                    reinterpret_cast<threadgroup T4*>(Vs + row * 128u)[col] = v_src[col];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (active_q) {
                    for (uint j = 0u; j < tile_len; ++j) {
                        const float4 k_reg = float4(reinterpret_cast<threadgroup const T4*>(Ks + j * 128u)[lane]);
                        const float4 v_reg = float4(reinterpret_cast<threadgroup const T4*>(Vs + j * 128u)[lane]);
                        const float score = apply_softcap(simd_sum(dot(q_reg, k_reg)) * p.scale, p.softcap);
                        const float new_m = max(m, score);
                        const float exp_old = exp(m - new_m);
                        const float exp_new = exp(score - new_m);
                        l_sum = l_sum * exp_old + exp_new;
                        m = new_m;
                        o_reg = o_reg * exp_old + exp_new * v_reg;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (active_q) {
                const ulong slot = static_cast<ulong>(qh) * p.num_splits + split_id;
                if (lane == 0u) {
                    partial_m[slot] = m;
                    partial_l[slot] = l_sum;
                }
                device float* dst = partial_o + slot * 128u + 4u * lane;
                dst[0] = o_reg.x;
                dst[1] = o_reg.y;
                dst[2] = o_reg.z;
                dst[3] = o_reg.w;
            }
        } else if (D == 64u) {
            const float2 q_reg = active_q ? float2(reinterpret_cast<device const T2*>(q_ptr)[lane]) : float2(0.0f);
            float2 o_reg = float2(0.0f);
            float m = -INFINITY;
            float l_sum = 0.0f;

            for (uint s0 = s_start; s0 < s_end; s0 += BKV) {
                const uint tile_len = min(BKV, s_end - s0);
                const uint total_v2 = tile_len * 32u;
                for (uint idx = tid; idx < total_v2; idx += tg_threads) {
                    const uint row = idx >> 5u;
                    const uint col = idx & 31u;
                    const device T2* k_src = reinterpret_cast<device const T2*>(k_base + static_cast<ulong>(s0 + row) * 64u);
                    const device T2* v_src = reinterpret_cast<device const T2*>(v_base + static_cast<ulong>(s0 + row) * 64u);
                    reinterpret_cast<threadgroup T2*>(Ks + row * 64u)[col] = k_src[col];
                    reinterpret_cast<threadgroup T2*>(Vs + row * 64u)[col] = v_src[col];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (active_q) {
                    for (uint j = 0u; j < tile_len; ++j) {
                        const float2 k_reg = float2(reinterpret_cast<threadgroup const T2*>(Ks + j * 64u)[lane]);
                        const float2 v_reg = float2(reinterpret_cast<threadgroup const T2*>(Vs + j * 64u)[lane]);
                        const float score = apply_softcap(simd_sum(dot(q_reg, k_reg)) * p.scale, p.softcap);
                        const float new_m = max(m, score);
                        const float exp_old = exp(m - new_m);
                        const float exp_new = exp(score - new_m);
                        l_sum = l_sum * exp_old + exp_new;
                        m = new_m;
                        o_reg = o_reg * exp_old + exp_new * v_reg;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (active_q) {
                const ulong slot = static_cast<ulong>(qh) * p.num_splits + split_id;
                if (lane == 0u) {
                    partial_m[slot] = m;
                    partial_l[slot] = l_sum;
                }
                device float* dst = partial_o + slot * 64u + 2u * lane;
                dst[0] = o_reg.x;
                dst[1] = o_reg.y;
            }
        }
    }
}

kernel void attention_decode_gqa_split_f16(
    device const half*             q         [[buffer(0)]],
    device const half*             k_cache   [[buffer(1)]],
    device const half*             v_cache   [[buffer(2)]],
    device float*                  partial_o [[buffer(3)]],
    device float*                  partial_m [[buffer(4)]],
    device float*                  partial_l [[buffer(5)]],
    constant AttentionSplitParams& p         [[buffer(6)]],
    uint2                          tgpig     [[threadgroup_position_in_grid]],
    uint                           sg_id     [[simdgroup_index_in_threadgroup]],
    uint                           lane      [[thread_index_in_simdgroup]],
    uint                           num_sgs   [[simdgroups_per_threadgroup]])
{
    threadgroup half Ks[16 * 128];
    threadgroup half Vs[16 * 128];
    attention_decode_gqa_split_impl<half, half2, half4>(q, k_cache, v_cache, partial_o, partial_m, partial_l, p, tgpig, sg_id, lane, num_sgs, Ks, Vs);
}

kernel void attention_decode_gqa_split_bf16(
    device const bfloat*           q         [[buffer(0)]],
    device const bfloat*           k_cache   [[buffer(1)]],
    device const bfloat*           v_cache   [[buffer(2)]],
    device float*                  partial_o [[buffer(3)]],
    device float*                  partial_m [[buffer(4)]],
    device float*                  partial_l [[buffer(5)]],
    constant AttentionSplitParams& p         [[buffer(6)]],
    uint2                          tgpig     [[threadgroup_position_in_grid]],
    uint                           sg_id     [[simdgroup_index_in_threadgroup]],
    uint                           lane      [[thread_index_in_simdgroup]],
    uint                           num_sgs   [[simdgroups_per_threadgroup]])
{
    threadgroup bfloat Ks[16 * 128];
    threadgroup bfloat Vs[16 * 128];
    attention_decode_gqa_split_impl<bfloat, bfloat2, bfloat4>(q, k_cache, v_cache, partial_o, partial_m, partial_l, p, tgpig, sg_id, lane, num_sgs, Ks, Vs);
}

template <typename T>
inline void attention_decode_gqa_reduce_impl(
    device const float*            partial_o,
    device const float*            partial_m,
    device const float*            partial_l,
    device T*                      out,
    constant AttentionSplitParams& p,
    uint                           qh,
    uint                           lane)
{
    if (qh >= p.num_q_heads) return;
    const uint D = p.head_dim;
    const ulong base_slot = static_cast<ulong>(qh) * p.num_splits;

    float m_all = -INFINITY;
    for (uint s = 0u; s < p.num_splits; ++s) {
        if (partial_l[base_slot + s] > 0.0f) {
            m_all = max(m_all, partial_m[base_slot + s]);
        }
    }

    float l_all = 0.0f;
    if (D == 256u) {
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);
        for (uint s = 0u; s < p.num_splits; ++s) {
            const float ls = partial_l[base_slot + s];
            if (ls > 0.0f) {
                const float w = exp(partial_m[base_slot + s] - m_all);
                l_all += ls * w;
                device const float* src0 = partial_o + (base_slot + s) * 256u + 4u * lane;
                device const float* src1 = partial_o + (base_slot + s) * 256u + 4u * (lane + 32u);
                o0 += float4(src0[0], src0[1], src0[2], src0[3]) * w;
                o1 += float4(src1[0], src1[1], src1[2], src1[3]) * w;
            }
        }
        const float inv_l = 1.0f / l_all;
        device T* d0 = out + static_cast<ulong>(qh) * 256u + 4u * lane;
        device T* d1 = out + static_cast<ulong>(qh) * 256u + 4u * (lane + 32u);
        d0[0] = T(o0.x * inv_l); d0[1] = T(o0.y * inv_l); d0[2] = T(o0.z * inv_l); d0[3] = T(o0.w * inv_l);
        d1[0] = T(o1.x * inv_l); d1[1] = T(o1.y * inv_l); d1[2] = T(o1.z * inv_l); d1[3] = T(o1.w * inv_l);
    } else if (D == 128u) {
        float4 o_all = float4(0.0f);
        for (uint s = 0u; s < p.num_splits; ++s) {
            const float ls = partial_l[base_slot + s];
            if (ls > 0.0f) {
                const float w = exp(partial_m[base_slot + s] - m_all);
                l_all += ls * w;
                device const float* src = partial_o + (base_slot + s) * 128u + 4u * lane;
                o_all += float4(src[0], src[1], src[2], src[3]) * w;
            }
        }
        const float inv_l = 1.0f / l_all;
        device T* dst = out + static_cast<ulong>(qh) * 128u + 4u * lane;
        dst[0] = T(o_all.x * inv_l);
        dst[1] = T(o_all.y * inv_l);
        dst[2] = T(o_all.z * inv_l);
        dst[3] = T(o_all.w * inv_l);
    } else if (D == 64u) {
        float2 o_all = float2(0.0f);
        for (uint s = 0u; s < p.num_splits; ++s) {
            const float ls = partial_l[base_slot + s];
            if (ls > 0.0f) {
                const float w = exp(partial_m[base_slot + s] - m_all);
                l_all += ls * w;
                device const float* src = partial_o + (base_slot + s) * 64u + 2u * lane;
                o_all += float2(src[0], src[1]) * w;
            }
        }
        const float inv_l = 1.0f / l_all;
        device T* dst = out + static_cast<ulong>(qh) * 64u + 2u * lane;
        dst[0] = T(o_all.x * inv_l);
        dst[1] = T(o_all.y * inv_l);
    }
}

kernel void attention_decode_gqa_reduce_f16(
    device const float*            partial_o [[buffer(0)]],
    device const float*            partial_m [[buffer(1)]],
    device const float*            partial_l [[buffer(2)]],
    device half*                   out       [[buffer(3)]],
    constant AttentionSplitParams& p         [[buffer(4)]],
    uint                           qh        [[threadgroup_position_in_grid]],
    uint                           lane      [[thread_index_in_simdgroup]])
{
    attention_decode_gqa_reduce_impl<half>(partial_o, partial_m, partial_l, out, p, qh, lane);
}

kernel void attention_decode_gqa_reduce_bf16(
    device const float*            partial_o [[buffer(0)]],
    device const float*            partial_m [[buffer(1)]],
    device const float*            partial_l [[buffer(2)]],
    device bfloat*                 out       [[buffer(3)]],
    constant AttentionSplitParams& p         [[buffer(4)]],
    uint                           qh        [[threadgroup_position_in_grid]],
    uint                           lane      [[thread_index_in_simdgroup]])
{
    attention_decode_gqa_reduce_impl<bfloat>(partial_o, partial_m, partial_l, out, p, qh, lane);
}

// ============================================================================
// 4c. Tiled FlashAttention-2 Prefill (T > 1, head_dim == 64 or 128, causal & bidirectional)
//     BQ = 8 query tokens per threadgroup (1 SIMD-group per query token) sharing
//     BKV = 16 key/value rows loaded cooperatively into threadgroup SRAM once per tile.
//     Launch: threadgroupsPerGrid   = (num_q_heads, ceil_div(seq_len, 8), 1)
//             threadsPerThreadgroup = (32, 8, 1)
// ============================================================================
template <typename T, typename T2, typename T4>
inline void attention_prefill_tiled_impl(
    device const T*           q,
    device const T*           k_cache,
    device const T*           v_cache,
    device T*                 out,
    constant AttentionParams& p,
    uint2                     tgpig,
    uint                      sg_id,
    uint                      lane,
    threadgroup T*            Ks,   // [16 * 128]
    threadgroup T*            Vs)   // [16 * 128]
{
    constexpr uint BQ = 8u;
    constexpr uint BKV = 16u;

    const uint qh = tgpig.x;
    const uint q_base = tgpig.y * BQ;
    if (qh >= p.num_q_heads || q_base >= p.seq_len) return;

    const uint t = q_base + sg_id;
    const bool valid_t = (t < p.seq_len);

    const uint gqa_ratio = p.num_q_heads / p.num_kv_heads;
    const uint kvh = qh / gqa_ratio;
    const uint D = p.head_dim;

    const uint q_max_t = min(q_base + BQ - 1u, p.seq_len - 1u);
    const uint block_kv_len = (p.is_causal != 0u) ? (p.pos_offset + q_max_t + 1u)
                                                  : (p.pos_offset + p.seq_len);
    const uint my_kv_len = (p.is_causal != 0u) ? (p.pos_offset + t + 1u)
                                               : (p.pos_offset + p.seq_len);
    const uint my_s_start = (p.is_causal != 0u && p.window_size > 0u && my_kv_len > p.window_size)
                                ? (my_kv_len - p.window_size)
                                : 0u;
    const uint q_min_kv_len = (p.is_causal != 0u) ? (p.pos_offset + q_base + 1u)
                                                  : (p.pos_offset + p.seq_len);
    const uint block_s_start = (p.is_causal != 0u && p.window_size > 0u && q_min_kv_len > p.window_size)
                                   ? (q_min_kv_len - p.window_size)
                                   : 0u;

    device const T* q_ptr  = q + (static_cast<ulong>(min(t, p.seq_len - 1u)) * p.num_q_heads + qh) * D;
    device const T* k_base = k_cache + (static_cast<ulong>(kvh) * p.max_seq_len) * D;
    device const T* v_base = v_cache + (static_cast<ulong>(kvh) * p.max_seq_len) * D;
    device T*       o_ptr  = out + (static_cast<ulong>(min(t, p.seq_len - 1u)) * p.num_q_heads + qh) * D;

    const uint tid = sg_id * 32u + lane;  // 0..255

    if (D == 256u) {
        constexpr uint BKV_256 = 8u;
        const device T4* q_v = reinterpret_cast<device const T4*>(q_ptr);
        const float4 q0 = valid_t ? float4(q_v[lane]) : float4(0.0f);
        const float4 q1 = valid_t ? float4(q_v[lane + 32u]) : float4(0.0f);
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);
        float m = -INFINITY;
        float l_sum = 0.0f;

        for (uint s0 = block_s_start; s0 < block_kv_len; s0 += BKV_256) {
            const uint tile_len = min(BKV_256, block_kv_len - s0);
            const uint total_v4 = tile_len * 64u;
            for (uint idx = tid; idx < total_v4; idx += 256u) {
                const uint row = idx >> 6u;
                const uint col = idx & 63u;
                const device T4* k_src = reinterpret_cast<device const T4*>(k_base + static_cast<ulong>(s0 + row) * 256u);
                const device T4* v_src = reinterpret_cast<device const T4*>(v_base + static_cast<ulong>(s0 + row) * 256u);
                reinterpret_cast<threadgroup T4*>(Ks + row * 256u)[col] = k_src[col];
                reinterpret_cast<threadgroup T4*>(Vs + row * 256u)[col] = v_src[col];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid_t && s0 < my_kv_len && (s0 + tile_len) > my_s_start) {
                const uint j_start = (my_s_start > s0) ? (my_s_start - s0) : 0u;
                const uint j_end = min(tile_len, my_kv_len - s0);
                for (uint j = j_start; j < j_end; ++j) {
                    threadgroup const T4* k_row = reinterpret_cast<threadgroup const T4*>(Ks + j * 256u);
                    threadgroup const T4* v_row = reinterpret_cast<threadgroup const T4*>(Vs + j * 256u);
                    const float dsum = dot(q0, float4(k_row[lane])) + dot(q1, float4(k_row[lane + 32u]));
                    const float score = apply_softcap(simd_sum(dsum) * p.scale, p.softcap);
                    const float new_m = max(m, score);
                    const float exp_old = exp(m - new_m);
                    const float exp_new = exp(score - new_m);
                    l_sum = l_sum * exp_old + exp_new;
                    m = new_m;
                    o0 = o0 * exp_old + exp_new * float4(v_row[lane]);
                    o1 = o1 * exp_old + exp_new * float4(v_row[lane + 32u]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (valid_t) {
            const float inv_l = 1.0f / l_sum;
            device T* d0 = o_ptr + 4u * lane;
            device T* d1 = o_ptr + 4u * (lane + 32u);
            d0[0] = T(o0.x * inv_l); d0[1] = T(o0.y * inv_l); d0[2] = T(o0.z * inv_l); d0[3] = T(o0.w * inv_l);
            d1[0] = T(o1.x * inv_l); d1[1] = T(o1.y * inv_l); d1[2] = T(o1.z * inv_l); d1[3] = T(o1.w * inv_l);
        }
    } else if (D == 128u) {
        const float4 q_reg = valid_t ? float4(reinterpret_cast<device const T4*>(q_ptr)[lane]) : float4(0.0f);
        float4 o_reg = float4(0.0f);
        float m = -INFINITY;
        float l_sum = 0.0f;

        for (uint s0 = block_s_start; s0 < block_kv_len; s0 += BKV) {
            const uint tile_len = min(BKV, block_kv_len - s0);
            const uint total_v4 = tile_len * 32u;
            for (uint idx = tid; idx < total_v4; idx += 256u) {
                const uint row = idx >> 5u;
                const uint col = idx & 31u;
                const device T4* k_src = reinterpret_cast<device const T4*>(k_base + static_cast<ulong>(s0 + row) * 128u);
                const device T4* v_src = reinterpret_cast<device const T4*>(v_base + static_cast<ulong>(s0 + row) * 128u);
                reinterpret_cast<threadgroup T4*>(Ks + row * 128u)[col] = k_src[col];
                reinterpret_cast<threadgroup T4*>(Vs + row * 128u)[col] = v_src[col];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid_t && s0 < my_kv_len && (s0 + tile_len) > my_s_start) {
                const uint j_start = (my_s_start > s0) ? (my_s_start - s0) : 0u;
                const uint j_end = min(tile_len, my_kv_len - s0);
                for (uint j = j_start; j < j_end; ++j) {
                    const float4 k_reg = float4(reinterpret_cast<threadgroup const T4*>(Ks + j * 128u)[lane]);
                    const float4 v_reg = float4(reinterpret_cast<threadgroup const T4*>(Vs + j * 128u)[lane]);
                    const float score = apply_softcap(simd_sum(dot(q_reg, k_reg)) * p.scale, p.softcap);
                    const float new_m = max(m, score);
                    const float exp_old = exp(m - new_m);
                    const float exp_new = exp(score - new_m);
                    l_sum = l_sum * exp_old + exp_new;
                    m = new_m;
                    o_reg = o_reg * exp_old + exp_new * v_reg;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (valid_t) {
            const float inv_l = 1.0f / l_sum;
            device T* dst = o_ptr + 4u * lane;
            dst[0] = T(o_reg.x * inv_l);
            dst[1] = T(o_reg.y * inv_l);
            dst[2] = T(o_reg.z * inv_l);
            dst[3] = T(o_reg.w * inv_l);
        }
    } else if (D == 64u) {
        const float2 q_reg = valid_t ? float2(reinterpret_cast<device const T2*>(q_ptr)[lane]) : float2(0.0f);
        float2 o_reg = float2(0.0f);
        float m = -INFINITY;
        float l_sum = 0.0f;

        for (uint s0 = block_s_start; s0 < block_kv_len; s0 += BKV) {
            const uint tile_len = min(BKV, block_kv_len - s0);
            const uint total_v2 = tile_len * 32u;
            for (uint idx = tid; idx < total_v2; idx += 256u) {
                const uint row = idx >> 5u;
                const uint col = idx & 31u;
                const device T2* k_src = reinterpret_cast<device const T2*>(k_base + static_cast<ulong>(s0 + row) * 64u);
                const device T2* v_src = reinterpret_cast<device const T2*>(v_base + static_cast<ulong>(s0 + row) * 64u);
                reinterpret_cast<threadgroup T2*>(Ks + row * 64u)[col] = k_src[col];
                reinterpret_cast<threadgroup T2*>(Vs + row * 64u)[col] = v_src[col];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid_t && s0 < my_kv_len && (s0 + tile_len) > my_s_start) {
                const uint j_start = (my_s_start > s0) ? (my_s_start - s0) : 0u;
                const uint j_end = min(tile_len, my_kv_len - s0);
                for (uint j = j_start; j < j_end; ++j) {
                    const float2 k_reg = float2(reinterpret_cast<threadgroup const T2*>(Ks + j * 64u)[lane]);
                    const float2 v_reg = float2(reinterpret_cast<threadgroup const T2*>(Vs + j * 64u)[lane]);
                    const float score = apply_softcap(simd_sum(dot(q_reg, k_reg)) * p.scale, p.softcap);
                    const float new_m = max(m, score);
                    const float exp_old = exp(m - new_m);
                    const float exp_new = exp(score - new_m);
                    l_sum = l_sum * exp_old + exp_new;
                    m = new_m;
                    o_reg = o_reg * exp_old + exp_new * v_reg;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (valid_t) {
            const float inv_l = 1.0f / l_sum;
            o_ptr[2u * lane]      = T(o_reg.x * inv_l);
            o_ptr[2u * lane + 1u] = T(o_reg.y * inv_l);
        }
    }
}

kernel void attention_prefill_tiled_f16(
    device const half*        q       [[buffer(0)]],
    device const half*        k_cache [[buffer(1)]],
    device const half*        v_cache [[buffer(2)]],
    device half*              out     [[buffer(3)]],
    constant AttentionParams& p       [[buffer(4)]],
    uint2                     tgpig   [[threadgroup_position_in_grid]],
    uint                      sg_id   [[simdgroup_index_in_threadgroup]],
    uint                      lane    [[thread_index_in_simdgroup]])
{
    threadgroup half Ks[16 * 128];
    threadgroup half Vs[16 * 128];
    attention_prefill_tiled_impl<half, half2, half4>(q, k_cache, v_cache, out, p, tgpig, sg_id, lane, Ks, Vs);
}

kernel void attention_prefill_tiled_bf16(
    device const bfloat*      q       [[buffer(0)]],
    device const bfloat*      k_cache [[buffer(1)]],
    device const bfloat*      v_cache [[buffer(2)]],
    device bfloat*            out     [[buffer(3)]],
    constant AttentionParams& p       [[buffer(4)]],
    uint2                     tgpig   [[threadgroup_position_in_grid]],
    uint                      sg_id   [[simdgroup_index_in_threadgroup]],
    uint                      lane    [[thread_index_in_simdgroup]])
{
    threadgroup bfloat Ks[16 * 128];
    threadgroup bfloat Vs[16 * 128];
    attention_prefill_tiled_impl<bfloat, bfloat2, bfloat4>(q, k_cache, v_cache, out, p, tgpig, sg_id, lane, Ks, Vs);
}

// ============================================================================
// 5. Elementwise: SwiGLU (prefill) & Residual Add
// ============================================================================
template <typename T>
inline void swiglu_impl(
    device const T* gate,
    device const T* up,
    device T*       out,
    constant uint&  n,
    uint            gid)
{
    if (gid >= n) return;
    float g = float(gate[gid]);
    float u = float(up[gid]);
    out[gid] = T((g / (1.0f + exp(-g))) * u);
}

kernel void swiglu_f16(
    device const half* gate [[buffer(0)]],
    device const half* up   [[buffer(1)]],
    device half*       out  [[buffer(2)]],
    constant uint&     n    [[buffer(3)]],
    uint               gid  [[thread_position_in_grid]])
{
    swiglu_impl<half>(gate, up, out, n, gid);
}

kernel void swiglu_bf16(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up   [[buffer(1)]],
    device bfloat*       out  [[buffer(2)]],
    constant uint&       n    [[buffer(3)]],
    uint                 gid  [[thread_position_in_grid]])
{
    swiglu_impl<bfloat>(gate, up, out, n, gid);
}

template <typename T>
inline void geglu_impl(
    device const T* gate,
    device const T* up,
    device T*       out,
    constant uint&  n,
    uint            gid)
{
    if (gid >= n) return;
    float g = float(gate[gid]);
    float u = float(up[gid]);
    out[gid] = T(gelu_tanh(g) * u);
}

kernel void geglu_f16(
    device const half* gate [[buffer(0)]],
    device const half* up   [[buffer(1)]],
    device half*       out  [[buffer(2)]],
    constant uint&     n    [[buffer(3)]],
    uint               gid  [[thread_position_in_grid]])
{
    geglu_impl<half>(gate, up, out, n, gid);
}

kernel void geglu_bf16(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up   [[buffer(1)]],
    device bfloat*       out  [[buffer(2)]],
    constant uint&       n    [[buffer(3)]],
    uint                 gid  [[thread_position_in_grid]])
{
    geglu_impl<bfloat>(gate, up, out, n, gid);
}

kernel void softcap_f32(
    device float*           data [[buffer(0)]],
    constant SoftcapParams& p    [[buffer(1)]],
    uint                    gid  [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    data[gid] = p.cap * tanh(clamp(data[gid] / p.cap, -10.0f, 10.0f));
}

template <typename T>
inline void add_inplace_impl(
    device T*       dst,
    device const T* src,
    constant uint&  n,
    uint            gid)
{
    if (gid >= n) return;
    dst[gid] = T(float(dst[gid]) + float(src[gid]));
}

kernel void add_inplace_f16(
    device half*       dst [[buffer(0)]],
    device const half* src [[buffer(1)]],
    constant uint&     n   [[buffer(2)]],
    uint               gid [[thread_position_in_grid]])
{
    add_inplace_impl<half>(dst, src, n, gid);
}

kernel void add_inplace_bf16(
    device bfloat*       dst [[buffer(0)]],
    device const bfloat* src [[buffer(1)]],
    constant uint&       n   [[buffer(2)]],
    uint                 gid [[thread_position_in_grid]])
{
    add_inplace_impl<bfloat>(dst, src, n, gid);
}

// ============================================================================
// 6. Decode GEMV Kernels (M = 1)
//    - linear_gemv: 4 rows per SIMD-group, 2x unrolled float4 loads (reuses x 4x in regs)
//    - qkv_gemv:    fused Q+K+V projection in a single launch (2 rows/SG)
//    - gate_up_swiglu_gemv: fused gate_proj + up_proj + SwiGLU (2 rows/SG, 2x unrolled)
// ============================================================================
template <typename T, typename T4, typename OutT>
inline void linear_gemv_impl(
    device const T*      W,
    device const T*      x,
    device const T*      bias,
    device OutT*         y,
    constant GemvParams& p,
    uint                 tgpig,
    uint                 sg_id,
    uint                 lane_id,
    uint                 sgs_per_tg)
{
    constexpr uint ROWS_PER_SG = 4;
    const uint row0 = (tgpig * sgs_per_tg + sg_id) * ROWS_PER_SG;
    if (row0 >= p.N) return;

    const uint rem = p.N - row0;
    const bool has1 = rem > 1u;
    const bool has2 = rem > 2u;
    const bool has3 = rem > 3u;

    const uint K = p.K;
    const uint K4 = K / 4u;

    device const T* w0_ptr = W + static_cast<ulong>(row0) * K;
    device const T* w1_ptr = has1 ? (w0_ptr + K) : w0_ptr;
    device const T* w2_ptr = has2 ? (w0_ptr + 2ul * K) : w0_ptr;
    device const T* w3_ptr = has3 ? (w0_ptr + 3ul * K) : w0_ptr;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if ((K & 3u) == 0u) {
        device const T4* w0_v = reinterpret_cast<device const T4*>(w0_ptr);
        device const T4* w1_v = reinterpret_cast<device const T4*>(w1_ptr);
        device const T4* w2_v = reinterpret_cast<device const T4*>(w2_ptr);
        device const T4* w3_v = reinterpret_cast<device const T4*>(w3_ptr);
        device const T4* x_v  = reinterpret_cast<device const T4*>(x);

        if (rem >= 4u) {
            uint k = lane_id;
            for (; k + 32u < K4; k += 64u) {
                float4 xv0 = float4(x_v[k]);
                float4 xv1 = float4(x_v[k + 32u]);
                acc0 += dot(float4(w0_v[k]), xv0) + dot(float4(w0_v[k + 32u]), xv1);
                acc1 += dot(float4(w1_v[k]), xv0) + dot(float4(w1_v[k + 32u]), xv1);
                acc2 += dot(float4(w2_v[k]), xv0) + dot(float4(w2_v[k + 32u]), xv1);
                acc3 += dot(float4(w3_v[k]), xv0) + dot(float4(w3_v[k + 32u]), xv1);
            }
            for (; k < K4; k += 32u) {
                float4 xv = float4(x_v[k]);
                acc0 += dot(float4(w0_v[k]), xv);
                acc1 += dot(float4(w1_v[k]), xv);
                acc2 += dot(float4(w2_v[k]), xv);
                acc3 += dot(float4(w3_v[k]), xv);
            }
        } else {
            for (uint k = lane_id; k < K4; k += 32u) {
                float4 xv = float4(x_v[k]);
                acc0 += dot(float4(w0_v[k]), xv);
                if (has1) acc1 += dot(float4(w1_v[k]), xv);
                if (has2) acc2 += dot(float4(w2_v[k]), xv);
                if (has3) acc3 += dot(float4(w3_v[k]), xv);
            }
        }
    } else {
        for (uint k = lane_id; k < K; k += 32u) {
            float xv = float(x[k]);
            acc0 += float(w0_ptr[k]) * xv;
            if (has1) acc1 += float(w1_ptr[k]) * xv;
            if (has2) acc2 += float(w2_ptr[k]) * xv;
            if (has3) acc3 += float(w3_ptr[k]) * xv;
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

kernel void linear_gemv_f16(
    device const half*   W          [[buffer(0)]],
    device const half*   x          [[buffer(1)]],
    device const half*   bias       [[buffer(2)]],
    device half*         y          [[buffer(3)]],
    constant GemvParams& p          [[buffer(4)]],
    uint                 tgpig      [[threadgroup_position_in_grid]],
    uint                 sg_id      [[simdgroup_index_in_threadgroup]],
    uint                 lane_id    [[thread_index_in_simdgroup]],
    uint                 sgs_per_tg [[simdgroups_per_threadgroup]])
{
    linear_gemv_impl<half, half4, half>(W, x, bias, y, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void linear_gemv_bf16(
    device const bfloat* W          [[buffer(0)]],
    device const bfloat* x          [[buffer(1)]],
    device const bfloat* bias       [[buffer(2)]],
    device bfloat*       y          [[buffer(3)]],
    constant GemvParams& p          [[buffer(4)]],
    uint                 tgpig      [[threadgroup_position_in_grid]],
    uint                 sg_id      [[simdgroup_index_in_threadgroup]],
    uint                 lane_id    [[thread_index_in_simdgroup]],
    uint                 sgs_per_tg [[simdgroups_per_threadgroup]])
{
    linear_gemv_impl<bfloat, bfloat4, bfloat>(W, x, bias, y, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void linear_gemv_f16_to_f32(
    device const half*   W          [[buffer(0)]],
    device const half*   x          [[buffer(1)]],
    device const half*   bias       [[buffer(2)]],
    device float*        y          [[buffer(3)]],
    constant GemvParams& p          [[buffer(4)]],
    uint                 tgpig      [[threadgroup_position_in_grid]],
    uint                 sg_id      [[simdgroup_index_in_threadgroup]],
    uint                 lane_id    [[thread_index_in_simdgroup]],
    uint                 sgs_per_tg [[simdgroups_per_threadgroup]])
{
    linear_gemv_impl<half, half4, float>(W, x, bias, y, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void linear_gemv_bf16_to_f32(
    device const bfloat* W          [[buffer(0)]],
    device const bfloat* x          [[buffer(1)]],
    device const bfloat* bias       [[buffer(2)]],
    device float*        y          [[buffer(3)]],
    constant GemvParams& p          [[buffer(4)]],
    uint                 tgpig      [[threadgroup_position_in_grid]],
    uint                 sg_id      [[simdgroup_index_in_threadgroup]],
    uint                 lane_id    [[thread_index_in_simdgroup]],
    uint                 sgs_per_tg [[simdgroups_per_threadgroup]])
{
    linear_gemv_impl<bfloat, bfloat4, float>(W, x, bias, y, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

// Fused Q+K+V Decode GEMV: 1 row per SIMD-group for higher occupancy across small Q/K/V dims
template <typename T, typename T4>
inline void qkv_gemv_impl(
    device const T*         x,
    device const T*         Wq,
    device const T*         bq,
    device T*               q_out,
    device const T*         Wk,
    device const T*         bk,
    device T*               k_out,
    device const T*         Wv,
    device const T*         bv,
    device T*               v_out,
    constant QkvGemvParams& p,
    uint                    tgpig,
    uint                    sg_id,
    uint                    lane_id,
    uint                    sgs_per_tg)
{
    const uint global_row = tgpig * sgs_per_tg + sg_id;
    const uint total_rows = p.q_dim + 2u * p.kv_dim;
    if (global_row >= total_rows) return;

    device const T* w_row = nullptr;
    device const T* b_ptr = nullptr;
    device T*       y_out = nullptr;
    uint local_row = 0u;
    bool has_b = false;

    if (global_row < p.q_dim) {
        local_row = global_row;
        w_row = Wq + static_cast<ulong>(local_row) * p.K;
        b_ptr = bq;
        y_out = q_out;
        has_b = (p.has_q_bias != 0u);
    } else if (global_row < p.q_dim + p.kv_dim) {
        local_row = global_row - p.q_dim;
        w_row = Wk + static_cast<ulong>(local_row) * p.K;
        b_ptr = bk;
        y_out = k_out;
        has_b = (p.has_k_bias != 0u);
    } else {
        local_row = global_row - p.q_dim - p.kv_dim;
        w_row = Wv + static_cast<ulong>(local_row) * p.K;
        b_ptr = bv;
        y_out = v_out;
        has_b = (p.has_v_bias != 0u);
    }

    const uint K4 = p.K / 4u;
    float acc = 0.0f;
    if ((p.K & 3u) == 0u) {
        device const T4* w_v = reinterpret_cast<device const T4*>(w_row);
        device const T4* x_v = reinterpret_cast<device const T4*>(x);
        uint k = lane_id;
        for (; k + 32u < K4; k += 64u) {
            acc += dot(float4(w_v[k]), float4(x_v[k])) +
                   dot(float4(w_v[k + 32u]), float4(x_v[k + 32u]));
        }
        for (; k < K4; k += 32u) {
            acc += dot(float4(w_v[k]), float4(x_v[k]));
        }
    } else {
        for (uint k = lane_id; k < p.K; k += 32u) {
            acc += float(w_row[k]) * float(x[k]);
        }
    }

    acc = simd_sum(acc);
    if (lane_id == 0u) {
        if (has_b) acc += float(b_ptr[local_row]);
        y_out[local_row] = T(acc);
    }
}

kernel void qkv_gemv_f16(
    device const half*      x          [[buffer(0)]],
    device const half*      Wq         [[buffer(1)]],
    device const half*      bq         [[buffer(2)]],
    device half*            q_out      [[buffer(3)]],
    device const half*      Wk         [[buffer(4)]],
    device const half*      bk         [[buffer(5)]],
    device half*            k_out      [[buffer(6)]],
    device const half*      Wv         [[buffer(7)]],
    device const half*      bv         [[buffer(8)]],
    device half*            v_out      [[buffer(9)]],
    constant QkvGemvParams& p          [[buffer(10)]],
    uint                    tgpig      [[threadgroup_position_in_grid]],
    uint                    sg_id      [[simdgroup_index_in_threadgroup]],
    uint                    lane_id    [[thread_index_in_simdgroup]],
    uint                    sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qkv_gemv_impl<half, half4>(x, Wq, bq, q_out, Wk, bk, k_out, Wv, bv, v_out, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void qkv_gemv_bf16(
    device const bfloat*    x          [[buffer(0)]],
    device const bfloat*    Wq         [[buffer(1)]],
    device const bfloat*    bq         [[buffer(2)]],
    device bfloat*          q_out      [[buffer(3)]],
    device const bfloat*    Wk         [[buffer(4)]],
    device const bfloat*    bk         [[buffer(5)]],
    device bfloat*          k_out      [[buffer(6)]],
    device const bfloat*    Wv         [[buffer(7)]],
    device const bfloat*    bv         [[buffer(8)]],
    device bfloat*          v_out      [[buffer(9)]],
    constant QkvGemvParams& p          [[buffer(10)]],
    uint                    tgpig      [[threadgroup_position_in_grid]],
    uint                    sg_id      [[simdgroup_index_in_threadgroup]],
    uint                    lane_id    [[thread_index_in_simdgroup]],
    uint                    sgs_per_tg [[simdgroups_per_threadgroup]])
{
    qkv_gemv_impl<bfloat, bfloat4>(x, Wq, bq, q_out, Wk, bk, k_out, Wv, bv, v_out, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

// Fused gate_proj + up_proj + SwiGLU / GeGLU Decode GEMV:
// 2 rows per SIMD-group (reuses x across 4 dot products: gate0, gate1, up0, up1)
// with 2x unrolled vectorized loads.
template <typename T, typename T4, bool USE_GELU>
inline void gate_up_act_gemv_impl(
    device const T*      W_gate,
    device const T*      W_up,
    device const T*      x,
    device T*            out,
    constant GemvParams& p,
    uint                 tgpig,
    uint                 sg_id,
    uint                 lane_id,
    uint                 sgs_per_tg)
{
    constexpr uint ROWS_PER_SG = 2;
    const uint row0 = (tgpig * sgs_per_tg + sg_id) * ROWS_PER_SG;
    if (row0 >= p.N) return;

    const bool has1 = (row0 + 1u) < p.N;
    const uint K = p.K;
    const uint K4 = K / 4u;

    device const T* wg0 = W_gate + static_cast<ulong>(row0) * K;
    device const T* wg1 = has1 ? (wg0 + K) : wg0;
    device const T* wu0 = W_up + static_cast<ulong>(row0) * K;
    device const T* wu1 = has1 ? (wu0 + K) : wu0;

    float g0 = 0.0f, g1 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f;

    if ((K & 3u) == 0u) {
        device const T4* wg0_v = reinterpret_cast<device const T4*>(wg0);
        device const T4* wg1_v = reinterpret_cast<device const T4*>(wg1);
        device const T4* wu0_v = reinterpret_cast<device const T4*>(wu0);
        device const T4* wu1_v = reinterpret_cast<device const T4*>(wu1);
        device const T4* x_v   = reinterpret_cast<device const T4*>(x);

        if (has1) {
            uint k = lane_id;
            for (; k + 32u < K4; k += 64u) {
                float4 xv0 = float4(x_v[k]);
                float4 xv1 = float4(x_v[k + 32u]);
                g0 += dot(float4(wg0_v[k]), xv0) + dot(float4(wg0_v[k + 32u]), xv1);
                g1 += dot(float4(wg1_v[k]), xv0) + dot(float4(wg1_v[k + 32u]), xv1);
                u0 += dot(float4(wu0_v[k]), xv0) + dot(float4(wu0_v[k + 32u]), xv1);
                u1 += dot(float4(wu1_v[k]), xv0) + dot(float4(wu1_v[k + 32u]), xv1);
            }
            for (; k < K4; k += 32u) {
                float4 xv = float4(x_v[k]);
                g0 += dot(float4(wg0_v[k]), xv);
                g1 += dot(float4(wg1_v[k]), xv);
                u0 += dot(float4(wu0_v[k]), xv);
                u1 += dot(float4(wu1_v[k]), xv);
            }
        } else {
            for (uint k = lane_id; k < K4; k += 32u) {
                float4 xv = float4(x_v[k]);
                g0 += dot(float4(wg0_v[k]), xv);
                u0 += dot(float4(wu0_v[k]), xv);
            }
        }
    } else {
        for (uint k = lane_id; k < K; k += 32u) {
            float xv = float(x[k]);
            g0 += float(wg0[k]) * xv;
            u0 += float(wu0[k]) * xv;
            if (has1) {
                g1 += float(wg1[k]) * xv;
                u1 += float(wu1[k]) * xv;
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
        out[row0] = USE_GELU ? T(gelu_tanh(g0) * u0) : T((g0 / (1.0f + exp(-g0))) * u0);
        if (has1) {
            out[row0 + 1u] = USE_GELU ? T(gelu_tanh(g1) * u1) : T((g1 / (1.0f + exp(-g1))) * u1);
        }
    }
}

kernel void gate_up_swiglu_gemv_f16(
    device const half*   W_gate     [[buffer(0)]],
    device const half*   W_up       [[buffer(1)]],
    device const half*   x          [[buffer(2)]],
    device half*         out        [[buffer(3)]],
    constant GemvParams& p          [[buffer(4)]],
    uint                 tgpig      [[threadgroup_position_in_grid]],
    uint                 sg_id      [[simdgroup_index_in_threadgroup]],
    uint                 lane_id    [[thread_index_in_simdgroup]],
    uint                 sgs_per_tg [[simdgroups_per_threadgroup]])
{
    gate_up_act_gemv_impl<half, half4, false>(W_gate, W_up, x, out, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void gate_up_swiglu_gemv_bf16(
    device const bfloat* W_gate     [[buffer(0)]],
    device const bfloat* W_up       [[buffer(1)]],
    device const bfloat* x          [[buffer(2)]],
    device bfloat*       out        [[buffer(3)]],
    constant GemvParams& p          [[buffer(4)]],
    uint                 tgpig      [[threadgroup_position_in_grid]],
    uint                 sg_id      [[simdgroup_index_in_threadgroup]],
    uint                 lane_id    [[thread_index_in_simdgroup]],
    uint                 sgs_per_tg [[simdgroups_per_threadgroup]])
{
    gate_up_act_gemv_impl<bfloat, bfloat4, false>(W_gate, W_up, x, out, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void gate_up_geglu_gemv_f16(
    device const half*   W_gate     [[buffer(0)]],
    device const half*   W_up       [[buffer(1)]],
    device const half*   x          [[buffer(2)]],
    device half*         out        [[buffer(3)]],
    constant GemvParams& p          [[buffer(4)]],
    uint                 tgpig      [[threadgroup_position_in_grid]],
    uint                 sg_id      [[simdgroup_index_in_threadgroup]],
    uint                 lane_id    [[thread_index_in_simdgroup]],
    uint                 sgs_per_tg [[simdgroups_per_threadgroup]])
{
    gate_up_act_gemv_impl<half, half4, true>(W_gate, W_up, x, out, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void gate_up_geglu_gemv_bf16(
    device const bfloat* W_gate     [[buffer(0)]],
    device const bfloat* W_up       [[buffer(1)]],
    device const bfloat* x          [[buffer(2)]],
    device bfloat*       out        [[buffer(3)]],
    constant GemvParams& p          [[buffer(4)]],
    uint                 tgpig      [[threadgroup_position_in_grid]],
    uint                 sg_id      [[simdgroup_index_in_threadgroup]],
    uint                 lane_id    [[thread_index_in_simdgroup]],
    uint                 sgs_per_tg [[simdgroups_per_threadgroup]])
{
    gate_up_act_gemv_impl<bfloat, bfloat4, true>(W_gate, W_up, x, out, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

// ============================================================================
// 7. Prefill Hardware simdgroup_matrix Tiled GEMM: Y[M, N] = X[M, K] * W[N, K]^T + bias[N]
//    Tile size: BM = 32, BN = 32, BK = 32
//    Launch: threadsPerThreadgroup = (32, 4, 1)  (4 SIMD-groups arranged 2x2)
//            threadgroupsPerGrid   = (ceil(N/32), ceil(M/32), 1)
//    Each SIMD-group computes a 16x16 output block (2x2 of 8x8 simdgroup_matrix).
//    Uses native half/bfloat simdgroup_matrix MMA -> float32 accumulation!
// ============================================================================
template <typename T>
inline void linear_gemm_sg_impl(
    device const T*      X,
    device const T*      W,
    device const T*      bias,
    device T*            Y,
    constant GemmParams& p,
    uint2                tg_pos,
    uint                 sg_id,
    uint                 lane_id,
    threadgroup T*       Xs,   // [32 * 32]
    threadgroup T*       Ws,   // [32 * 32]
    threadgroup float*   Cs)   // [32 * 32]
{
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;

    const uint tid = sg_id * 32u + lane_id;  // 0..127
    const uint m_base = tg_pos.y * BM;
    const uint n_base = tg_pos.x * BN;

    // 4 SIMD-groups arranged as 2x2 covering 32x32 output:
    // sg_m in {0, 1} -> rows [sg_m*16 .. sg_m*16+15]
    // sg_n in {0, 1} -> cols [sg_n*16 .. sg_n*16+15]
    const uint sg_m = sg_id >> 1u;
    const uint sg_n = sg_id & 1u;

    simdgroup_matrix<float, 8, 8> acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Each of 128 threads loads 8 elements per 32x32 tile (128 * 8 = 1024 = 32*32).
    // Map tid -> (row_tile = tid / 4, col_chunk = (tid % 4) * 8) -> 100% coalesced along K!
    const uint load_row = tid >> 2u;         // 0..31
    const uint load_col = (tid & 3u) << 3u;  // 0, 8, 16, 24

    const uint num_tiles = (p.K + BK - 1u) / BK;
    const bool m_in_bounds = (m_base + load_row) < p.M;
    const bool n_in_bounds = (n_base + load_row) < p.N;

    for (uint tk = 0u; tk < num_tiles; ++tk) {
        const uint k_base = tk * BK;
        const uint k0 = k_base + load_col;

        // Load X tile [32, 32]
        if (m_in_bounds && (k0 + 7u < p.K)) {
            device const T* x_src = X + static_cast<ulong>(m_base + load_row) * p.K + k0;
            threadgroup T*  x_dst = Xs + load_row * BK + load_col;
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) x_dst[c] = x_src[c];
        } else {
            threadgroup T* x_dst = Xs + load_row * BK + load_col;
            device const T* x_src = X + static_cast<ulong>(m_base + load_row) * p.K;
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                uint kc = k0 + c;
                x_dst[c] = (m_in_bounds && kc < p.K) ? x_src[kc] : T(0.0f);
            }
        }

        // Load W tile [32, 32] (row = n, col = k)
        if (n_in_bounds && (k0 + 7u < p.K)) {
            device const T* w_src = W + static_cast<ulong>(n_base + load_row) * p.K + k0;
            threadgroup T*  w_dst = Ws + load_row * BK + load_col;
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) w_dst[c] = w_src[c];
        } else {
            threadgroup T* w_dst = Ws + load_row * BK + load_col;
            device const T* w_src = W + static_cast<ulong>(n_base + load_row) * p.K;
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                uint kc = k0 + c;
                w_dst[c] = (n_in_bounds && kc < p.K) ? w_src[kc] : T(0.0f);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4 K-steps of 8 each inside BK=32 using hardware 8x8x8 MMA!
        #pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_matrix<T, 8, 8> A0, A1, B0, B1;
            simdgroup_load(A0, Xs + (sg_m * 16u) * BK + kk, BK, ulong2(0), false);
            simdgroup_load(A1, Xs + (sg_m * 16u + 8u) * BK + kk, BK, ulong2(0), false);
            // Transpose Ws[n, k] -> [k, n] in hardware during simdgroup_load!
            simdgroup_load(B0, Ws + (sg_n * 16u) * BK + kk, BK, ulong2(0), true);
            simdgroup_load(B1, Ws + (sg_n * 16u + 8u) * BK + kk, BK, ulong2(0), true);

            simdgroup_multiply_accumulate(acc[0][0], A0, B0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], A0, B1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], A1, B0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], A1, B1, acc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store 4 8x8 accumulators to threadgroup Cs[32, 32], add bias, write out cleanly with bounds check
    simdgroup_store(acc[0][0], Cs + (sg_m * 16u) * BN + (sg_n * 16u),           BN, ulong2(0), false);
    simdgroup_store(acc[0][1], Cs + (sg_m * 16u) * BN + (sg_n * 16u + 8u),      BN, ulong2(0), false);
    simdgroup_store(acc[1][0], Cs + (sg_m * 16u + 8u) * BN + (sg_n * 16u),      BN, ulong2(0), false);
    simdgroup_store(acc[1][1], Cs + (sg_m * 16u + 8u) * BN + (sg_n * 16u + 8u), BN, ulong2(0), false);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads write 8 elements each = all 1024 output elements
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

kernel void linear_gemm_f16(
    device const half*   X       [[buffer(0)]],
    device const half*   W       [[buffer(1)]],
    device const half*   bias    [[buffer(2)]],
    device half*         Y       [[buffer(3)]],
    constant GemmParams& p       [[buffer(4)]],
    uint2                tg_pos  [[threadgroup_position_in_grid]],
    uint                 sg_id   [[simdgroup_index_in_threadgroup]],
    uint                 lane_id [[thread_index_in_simdgroup]])
{
    threadgroup half  Xs[32 * 32];
    threadgroup half  Ws[32 * 32];
    threadgroup float Cs[32 * 32];
    linear_gemm_sg_impl<half>(X, W, bias, Y, p, tg_pos, sg_id, lane_id, Xs, Ws, Cs);
}

kernel void linear_gemm_bf16(
    device const bfloat* X       [[buffer(0)]],
    device const bfloat* W       [[buffer(1)]],
    device const bfloat* bias    [[buffer(2)]],
    device bfloat*       Y       [[buffer(3)]],
    constant GemmParams& p       [[buffer(4)]],
    uint2                tg_pos  [[threadgroup_position_in_grid]],
    uint                 sg_id   [[simdgroup_index_in_threadgroup]],
    uint                 lane_id [[thread_index_in_simdgroup]])
{
    threadgroup bfloat Xs[32 * 32];
    threadgroup bfloat Ws[32 * 32];
    threadgroup float  Cs[32 * 32];
    linear_gemm_sg_impl<bfloat>(X, W, bias, Y, p, tg_pos, sg_id, lane_id, Xs, Ws, Cs);
}

// ============================================================================
// 8. Mixture-of-Experts (MoE) Kernels (Qwen3-MoE, Mixtral)
//    - moe_router_topk: softmax + top-K selection with optional renormalization
//    - moe_gate_up_act_gemv: stacked 3D [E, I, H] fused gate+up+SwiGLU/GeGLU
//    - moe_down_gemv:        stacked 3D [E, H, I] expert down projection
//    - moe_weighted_reduce:  weighted sum across top_k experts -> [T, H]
// ============================================================================

template <typename T>
inline void moe_router_topk_impl(
    device const T*           router_logits,  // [T, E]
    device uint*              expert_ids,     // [T, top_k]
    device float*             expert_weights, // [T, top_k]
    constant MoeRouterParams& p,
    uint                      t,
    uint                      lane)
{
    if (t >= p.seq_len) return;
    const uint E = p.num_experts;
    const uint K = p.top_k;
    if (E == 0u || K == 0u || K > 16u || K > E) return;
    device const T* row = router_logits + static_cast<ulong>(t) * E;
    device uint* out_ids = expert_ids + static_cast<ulong>(t) * K;
    device float* out_w  = expert_weights + static_cast<ulong>(t) * K;

    // 1. Softmax max & sum in FP32 across arbitrary E via SIMD reductions
    float local_max = -INFINITY;
    for (uint e = lane; e < E; e += 32u) {
        float v = float(row[e]);
        if (isfinite(v)) local_max = max(local_max, v);
    }
    const float max_v = simd_max(local_max);
    if (!isfinite(max_v)) {
        if (lane == 0u) {
            const float u = (p.norm_topk_prob != 0u) ? (1.0f / float(K)) : 0.0f;
            for (uint k = 0u; k < K; ++k) {
                out_ids[k] = k;
                out_w[k] = u;
            }
        }
        return;
    }

    float local_sum = 0.0f;
    for (uint e = lane; e < E; e += 32u) {
        float v = float(row[e]);
        if (isfinite(v)) local_sum += exp(v - max_v);
    }
    const float total_sum = simd_sum(local_sum);
    const float inv_sum = (total_sum > 0.0f && isfinite(total_sum)) ? (1.0f / total_sum) : 0.0f;

    // 2. Iterative Top-K selection across arbitrary E (exact deterministic tie-break on low index)
    uint picked[16];  // supports top_k <= 16 (Qwen3-MoE uses 8, Mixtral uses 2)
    float picked_w[16];
    float w_sum = 0.0f;

    for (uint k = 0u; k < K; ++k) {
        float best_val = -INFINITY;
        uint best_idx = 0xFFFFFFFFu;
        for (uint e = lane; e < E; e += 32u) {
            bool already = false;
            for (uint prev = 0u; prev < k; ++prev) {
                if (picked[prev] == e) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                float v = float(row[e]);
                if (!isfinite(v)) v = -INFINITY;
                if (v > best_val || (v == best_val && e < best_idx)) {
                    best_val = v;
                    best_idx = e;
                }
            }
        }
        const float global_max = simd_max(best_val);
        const uint cand = (best_val == global_max) ? best_idx : 0xFFFFFFFFu;
        uint winner = simd_min(cand);
        if (winner >= E) winner = k % E;
        const float prob = (isfinite(global_max) && inv_sum > 0.0f)
                               ? (exp(global_max - max_v) * inv_sum)
                               : 0.0f;
        picked[k] = winner;
        picked_w[k] = prob;
        w_sum += prob;
    }

    if (lane == 0u) {
        const float norm = (p.norm_topk_prob != 0u && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        for (uint k = 0u; k < K; ++k) {
            out_ids[k] = picked[k];
            out_w[k] = picked_w[k] * norm;
        }
    }
}

kernel void moe_router_topk_f16(
    device const half*        router_logits  [[buffer(0)]],
    device uint*              expert_ids     [[buffer(1)]],
    device float*             expert_weights [[buffer(2)]],
    constant MoeRouterParams& p              [[buffer(3)]],
    uint                      t              [[threadgroup_position_in_grid]],
    uint                      lane           [[thread_index_in_simdgroup]])
{
    moe_router_topk_impl<half>(router_logits, expert_ids, expert_weights, p, t, lane);
}

kernel void moe_router_topk_bf16(
    device const bfloat*      router_logits  [[buffer(0)]],
    device uint*              expert_ids     [[buffer(1)]],
    device float*             expert_weights [[buffer(2)]],
    constant MoeRouterParams& p              [[buffer(3)]],
    uint                      t              [[threadgroup_position_in_grid]],
    uint                      lane           [[thread_index_in_simdgroup]])
{
    moe_router_topk_impl<bfloat>(router_logits, expert_ids, expert_weights, p, t, lane);
}

// Dense Stacked MoE Gate+Up+Activation GEMV:
// W_gate, W_up: [E, N, K], x: [T, K], expert_ids: [T, top_k], out: [T, top_k, N]
// Launch: threadgroups = (ceil(N / (sgs * 2)), top_k, T), threads = (32, sgs, 1)
template <typename T, typename T4>
inline void moe_gate_up_act_gemv_impl(
    device const T*         W_gate,
    device const T*         W_up,
    device const T*         x,
    device const uint*      expert_ids,
    device T*               out,
    constant MoeGemvParams& p,
    uint3                   tgpig,
    uint                    sg_id,
    uint                    lane_id,
    uint                    sgs_per_tg)
{
    constexpr uint ROWS_PER_SG = 2u;
    const uint row0 = (tgpig.x * sgs_per_tg + sg_id) * ROWS_PER_SG;
    const uint slot = tgpig.y;
    const uint t    = tgpig.z;
    if (row0 >= p.N || slot >= p.top_k) return;

    const uint expert = expert_ids[static_cast<ulong>(t) * p.top_k + slot];
    const ulong expert_stride = static_cast<ulong>(p.N) * p.K;
    const bool has1 = (row0 + 1u) < p.N;
    const uint K = p.K;
    const uint K4 = K / 4u;

    device const T* x_row = x + static_cast<ulong>(t) * K;
    device const T* wg0 = W_gate + static_cast<ulong>(expert) * expert_stride + static_cast<ulong>(row0) * K;
    device const T* wg1 = has1 ? (wg0 + K) : wg0;
    device const T* wu0 = W_up + static_cast<ulong>(expert) * expert_stride + static_cast<ulong>(row0) * K;
    device const T* wu1 = has1 ? (wu0 + K) : wu0;

    float g0 = 0.0f, g1 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f;

    if ((K & 3u) == 0u) {
        device const T4* wg0_v = reinterpret_cast<device const T4*>(wg0);
        device const T4* wg1_v = reinterpret_cast<device const T4*>(wg1);
        device const T4* wu0_v = reinterpret_cast<device const T4*>(wu0);
        device const T4* wu1_v = reinterpret_cast<device const T4*>(wu1);
        device const T4* x_v   = reinterpret_cast<device const T4*>(x_row);
        if (has1) {
            for (uint k = lane_id; k < K4; k += 32u) {
                float4 xv = float4(x_v[k]);
                g0 += dot(float4(wg0_v[k]), xv);
                g1 += dot(float4(wg1_v[k]), xv);
                u0 += dot(float4(wu0_v[k]), xv);
                u1 += dot(float4(wu1_v[k]), xv);
            }
        } else {
            for (uint k = lane_id; k < K4; k += 32u) {
                float4 xv = float4(x_v[k]);
                g0 += dot(float4(wg0_v[k]), xv);
                u0 += dot(float4(wu0_v[k]), xv);
            }
        }
    } else {
        for (uint k = lane_id; k < K; k += 32u) {
            float xv = float(x_row[k]);
            g0 += float(wg0[k]) * xv;
            u0 += float(wu0[k]) * xv;
            if (has1) {
                g1 += float(wg1[k]) * xv;
                u1 += float(wu1[k]) * xv;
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
        dst[row0] = (p.use_gelu != 0u) ? T(gelu_tanh(g0) * u0) : T((g0 / (1.0f + exp(-g0))) * u0);
        if (has1) {
            dst[row0 + 1u] = (p.use_gelu != 0u) ? T(gelu_tanh(g1) * u1) : T((g1 / (1.0f + exp(-g1))) * u1);
        }
    }
}

kernel void moe_gate_up_act_gemv_f16(
    device const half*      W_gate     [[buffer(0)]],
    device const half*      W_up       [[buffer(1)]],
    device const half*      x          [[buffer(2)]],
    device const uint*      expert_ids [[buffer(3)]],
    device half*            out        [[buffer(4)]],
    constant MoeGemvParams& p          [[buffer(5)]],
    uint3                   tgpig      [[threadgroup_position_in_grid]],
    uint                    sg_id      [[simdgroup_index_in_threadgroup]],
    uint                    lane_id    [[thread_index_in_simdgroup]],
    uint                    sgs_per_tg [[simdgroups_per_threadgroup]])
{
    moe_gate_up_act_gemv_impl<half, half4>(W_gate, W_up, x, expert_ids, out, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void moe_gate_up_act_gemv_bf16(
    device const bfloat*    W_gate     [[buffer(0)]],
    device const bfloat*    W_up       [[buffer(1)]],
    device const bfloat*    x          [[buffer(2)]],
    device const uint*      expert_ids [[buffer(3)]],
    device bfloat*          out        [[buffer(4)]],
    constant MoeGemvParams& p          [[buffer(5)]],
    uint3                   tgpig      [[threadgroup_position_in_grid]],
    uint                    sg_id      [[simdgroup_index_in_threadgroup]],
    uint                    lane_id    [[thread_index_in_simdgroup]],
    uint                    sgs_per_tg [[simdgroups_per_threadgroup]])
{
    moe_gate_up_act_gemv_impl<bfloat, bfloat4>(W_gate, W_up, x, expert_ids, out, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

// Dense Stacked MoE Down GEMV:
// W_down: [E, N, K], x: [T, top_k, K], expert_ids: [T, top_k], out: [T, top_k, N]
// Launch: threadgroups = (ceil(N / (sgs * 4)), top_k, T), threads = (32, sgs, 1)
template <typename T, typename T4>
inline void moe_down_gemv_impl(
    device const T*         W_down,
    device const T*         x,
    device const uint*      expert_ids,
    device T*               out,
    constant MoeGemvParams& p,
    uint3                   tgpig,
    uint                    sg_id,
    uint                    lane_id,
    uint                    sgs_per_tg)
{
    constexpr uint ROWS_PER_SG = 4u;
    const uint row0 = (tgpig.x * sgs_per_tg + sg_id) * ROWS_PER_SG;
    const uint slot = tgpig.y;
    const uint t    = tgpig.z;
    if (row0 >= p.N || slot >= p.top_k) return;

    const uint expert = expert_ids[static_cast<ulong>(t) * p.top_k + slot];
    const ulong expert_stride = static_cast<ulong>(p.N) * p.K;
    const uint rem = p.N - row0;
    const bool has1 = rem > 1u;
    const bool has2 = rem > 2u;
    const bool has3 = rem > 3u;
    const uint K = p.K;
    const uint K4 = K / 4u;

    device const T* x_row = x + (static_cast<ulong>(t) * p.top_k + slot) * K;
    device const T* w0 = W_down + static_cast<ulong>(expert) * expert_stride + static_cast<ulong>(row0) * K;
    device const T* w1 = has1 ? (w0 + K) : w0;
    device const T* w2 = has2 ? (w0 + 2ul * K) : w0;
    device const T* w3 = has3 ? (w0 + 3ul * K) : w0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if ((K & 3u) == 0u) {
        device const T4* w0_v = reinterpret_cast<device const T4*>(w0);
        device const T4* w1_v = reinterpret_cast<device const T4*>(w1);
        device const T4* w2_v = reinterpret_cast<device const T4*>(w2);
        device const T4* w3_v = reinterpret_cast<device const T4*>(w3);
        device const T4* x_v  = reinterpret_cast<device const T4*>(x_row);
        if (rem >= 4u) {
            for (uint k = lane_id; k < K4; k += 32u) {
                float4 xv = float4(x_v[k]);
                acc0 += dot(float4(w0_v[k]), xv);
                acc1 += dot(float4(w1_v[k]), xv);
                acc2 += dot(float4(w2_v[k]), xv);
                acc3 += dot(float4(w3_v[k]), xv);
            }
        } else {
            for (uint k = lane_id; k < K4; k += 32u) {
                float4 xv = float4(x_v[k]);
                acc0 += dot(float4(w0_v[k]), xv);
                if (has1) acc1 += dot(float4(w1_v[k]), xv);
                if (has2) acc2 += dot(float4(w2_v[k]), xv);
                if (has3) acc3 += dot(float4(w3_v[k]), xv);
            }
        }
    } else {
        for (uint k = lane_id; k < K; k += 32u) {
            float xv = float(x_row[k]);
            acc0 += float(w0[k]) * xv;
            if (has1) acc1 += float(w1[k]) * xv;
            if (has2) acc2 += float(w2[k]) * xv;
            if (has3) acc3 += float(w3[k]) * xv;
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

kernel void moe_down_gemv_f16(
    device const half*      W_down     [[buffer(0)]],
    device const half*      x          [[buffer(1)]],
    device const uint*      expert_ids [[buffer(2)]],
    device half*            out        [[buffer(3)]],
    constant MoeGemvParams& p          [[buffer(4)]],
    uint3                   tgpig      [[threadgroup_position_in_grid]],
    uint                    sg_id      [[simdgroup_index_in_threadgroup]],
    uint                    lane_id    [[thread_index_in_simdgroup]],
    uint                    sgs_per_tg [[simdgroups_per_threadgroup]])
{
    moe_down_gemv_impl<half, half4>(W_down, x, expert_ids, out, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void moe_down_gemv_bf16(
    device const bfloat*    W_down     [[buffer(0)]],
    device const bfloat*    x          [[buffer(1)]],
    device const uint*      expert_ids [[buffer(2)]],
    device bfloat*          out        [[buffer(3)]],
    constant MoeGemvParams& p          [[buffer(4)]],
    uint3                   tgpig      [[threadgroup_position_in_grid]],
    uint                    sg_id      [[simdgroup_index_in_threadgroup]],
    uint                    lane_id    [[thread_index_in_simdgroup]],
    uint                    sgs_per_tg [[simdgroups_per_threadgroup]])
{
    moe_down_gemv_impl<bfloat, bfloat4>(W_down, x, expert_ids, out, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

// Weighted Reduce across top_k experts: out[t, h] = sum_k weights[t, k] * expert_out[t, k, h]
// Launch: threads = (hidden_size, seq_len, 1)
template <typename T>
inline void moe_weighted_reduce_impl(
    device const T*           expert_out,
    device const float*       expert_weights,
    device T*                 out,
    constant MoeReduceParams& p,
    uint2                     gid)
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
    out[static_cast<ulong>(t) * p.hidden_size + h] = T(acc);
}

kernel void moe_weighted_reduce_f16(
    device const half*        expert_out     [[buffer(0)]],
    device const float*       expert_weights [[buffer(1)]],
    device half*              out            [[buffer(2)]],
    constant MoeReduceParams& p              [[buffer(3)]],
    uint2                     gid            [[thread_position_in_grid]])
{
    moe_weighted_reduce_impl<half>(expert_out, expert_weights, out, p, gid);
}

kernel void moe_weighted_reduce_bf16(
    device const bfloat*      expert_out     [[buffer(0)]],
    device const float*       expert_weights [[buffer(1)]],
    device bfloat*            out            [[buffer(2)]],
    constant MoeReduceParams& p              [[buffer(3)]],
    uint2                     gid            [[thread_position_in_grid]])
{
    moe_weighted_reduce_impl<bfloat>(expert_out, expert_weights, out, p, gid);
}
