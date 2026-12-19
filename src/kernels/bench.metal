// Phase 0 sanity and memory-bandwidth microbenchmark kernels.

struct BenchGemvParams {
    uint N;
    uint K;
};

kernel void vector_add_f32(
    device const float* a   [[buffer(0)]],
    device const float* b   [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant uint&      n   [[buffer(3)]],
    uint gid                [[thread_position_in_grid]])
{
    if (gid < n) {
        out[gid] = a[gid] + b[gid];
    }
}

// Vectorized 128-bit streaming copy (4 x uint4 = 64 bytes per thread)
// for measuring raw unified memory bandwidth.
kernel void memcpy_uint4(
    device const uint4* src      [[buffer(0)]],
    device uint4*       dst      [[buffer(1)]],
    constant uint&      num_vec4 [[buffer(2)]],
    uint gid                     [[thread_position_in_grid]])
{
    uint base = gid * 4u;
    if (base + 3u < num_vec4) {
        dst[base + 0u] = src[base + 0u];
        dst[base + 1u] = src[base + 1u];
        dst[base + 2u] = src[base + 2u];
        dst[base + 3u] = src[base + 3u];
    } else {
        for (uint i = base; i < min(base + 4u, num_vec4); ++i) {
            dst[i] = src[i];
        }
    }
}

// Bandwidth-optimized decode GEMV template: y[N] = W[N, K] * x[K]
// Launch: threadsPerThreadgroup = (32, SG_PER_TG, 1),
//         threadgroupsPerGrid   = (ceil(N / (SG_PER_TG * ROWS_PER_SG)), 1, 1)
// Each SIMD-group computes 2 rows simultaneously to reuse x in registers.
template <typename T, typename T4>
inline void gemv_impl(
    device const T*      W,
    device const T*      x,
    device T*            y,
    constant BenchGemvParams& p,
    uint                 tgpig,
    uint                 sg_id,
    uint                 lane_id,
    uint                 sgs_per_tg)
{
    constexpr uint ROWS_PER_SG = 2;
    const uint row0 = (tgpig * sgs_per_tg + sg_id) * ROWS_PER_SG;
    if (row0 >= p.N) return;

    const bool has_row1 = (row0 + 1u) < p.N;
    const uint K = p.K;
    const uint K4 = K / 4u;

    device const T* w0_ptr = W + static_cast<ulong>(row0) * K;
    device const T* w1_ptr = has_row1 ? (w0_ptr + K) : w0_ptr;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if ((K & 3u) == 0u) {
        device const T4* w0_v = reinterpret_cast<device const T4*>(w0_ptr);
        device const T4* w1_v = reinterpret_cast<device const T4*>(w1_ptr);
        device const T4* x_v  = reinterpret_cast<device const T4*>(x);

        // Unroll 2x along K4 (8 elements = 16 bytes per lane per step)
        uint k = lane_id;
        for (; k + 32u < K4; k += 64u) {
            float4 xv0 = float4(x_v[k]);
            float4 xv1 = float4(x_v[k + 32u]);

            float4 w0a = float4(w0_v[k]);
            float4 w0b = float4(w0_v[k + 32u]);
            acc0 += dot(w0a, xv0) + dot(w0b, xv1);

            if (has_row1) {
                float4 w1a = float4(w1_v[k]);
                float4 w1b = float4(w1_v[k + 32u]);
                acc1 += dot(w1a, xv0) + dot(w1b, xv1);
            }
        }
        for (; k < K4; k += 32u) {
            float4 xv = float4(x_v[k]);
            acc0 += dot(float4(w0_v[k]), xv);
            if (has_row1) {
                acc1 += dot(float4(w1_v[k]), xv);
            }
        }
    } else {
        for (uint k = lane_id; k < K; k += 32u) {
            float xv = float(x[k]);
            acc0 += float(w0_ptr[k]) * xv;
            if (has_row1) {
                acc1 += float(w1_ptr[k]) * xv;
            }
        }
    }

    acc0 = simd_sum(acc0);
    if (has_row1) {
        acc1 = simd_sum(acc1);
    }

    if (lane_id == 0u) {
        y[row0] = T(acc0);
        if (has_row1) {
            y[row0 + 1u] = T(acc1);
        }
    }
}

kernel void gemv_f16(
    device const half*   W          [[buffer(0)]],
    device const half*   x          [[buffer(1)]],
    device half*         y          [[buffer(2)]],
    constant BenchGemvParams& p          [[buffer(3)]],
    uint                 tgpig      [[threadgroup_position_in_grid]],
    uint                 sg_id      [[simdgroup_index_in_threadgroup]],
    uint                 lane_id    [[thread_index_in_simdgroup]],
    uint                 sgs_per_tg [[simdgroups_per_threadgroup]])
{
    gemv_impl<half, half4>(W, x, y, p, tgpig, sg_id, lane_id, sgs_per_tg);
}

kernel void gemv_bf16(
    device const bfloat* W          [[buffer(0)]],
    device const bfloat* x          [[buffer(1)]],
    device bfloat*       y          [[buffer(2)]],
    constant BenchGemvParams& p          [[buffer(3)]],
    uint                 tgpig      [[threadgroup_position_in_grid]],
    uint                 sg_id      [[simdgroup_index_in_threadgroup]],
    uint                 lane_id    [[thread_index_in_simdgroup]],
    uint                 sgs_per_tg [[simdgroups_per_threadgroup]])
{
    gemv_impl<bfloat, bfloat4>(W, x, y, p, tgpig, sg_id, lane_id, sgs_per_tg);
}
