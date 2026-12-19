# Metal Kernels Reference

All compute kernels live in `src/kernels/` and are compiled at runtime with Metal Shading Language (MSL 3.2 on macOS 15+, MSL 3.1 fallback) and fast-math enabled via `ShaderRegistry`. `common.metal` is automatically prepended to `transformer.metal` and `bench.metal`.

Every Transformer kernel is instantiated for both **`half` (`_f16`)** and **`bfloat` (`_bf16`)**, performing all reductions, dot products, softmax, RoPE rotations, and matrix-multiply accumulations in **FP32** before rounding to the output dtype.

---

## 1. Shared Parameter Structs (`common.metal`)

Defined in [src/kernels/common.metal](../src/kernels/common.metal) and mirrored identically in [src/model/transformer.cpp](../src/model/transformer.cpp):

| Struct | Fields | Used By |
| :--- | :--- | :--- |
| `GemvParams` | `uint N, K, has_bias` | `linear_gemv_*`, `gate_up_swiglu_gemv_*` |
| `QkvGemvParams` | `uint q_dim, kv_dim, K, has_q_bias, has_k_bias, has_v_bias` | `qkv_gemv_*` |
| `GemmParams` | `uint M, N, K, has_bias` | `linear_gemm_*` |
| `RmsNormParams` | `uint rows, hidden_size; float eps` | `rmsnorm_*`, `add_rmsnorm_*` |
| `RopeKvParams` | `uint seq_len, num_q_heads, num_kv_heads, head_dim, max_seq_len, pos_offset; float rope_mscale, attn_scale_beta; uint orig_max_pos` | `rope_kv_append_*` |
| `KvAppendParams` | `uint seq_len, num_kv_heads, head_dim, max_seq_len, pos_offset` | `kv_append_*` (unit tests) |
| `AttentionParams` | `uint seq_len, num_q_heads, num_kv_heads, head_dim, max_seq_len, pos_offset; float scale; uint is_causal` | `attention_*` |
| `QuantGemvParams` | `uint N, K, group_size, has_bias` | `qlinear_gemv_*`, `qgate_up_swiglu_gemv_*` |
| `QuantQkvGemvParams` | `uint q_dim, kv_dim, K, group_size, has_q_bias, has_k_bias, has_v_bias` | `qqkv_gemv_*` |
| `QuantGemmParams` | `uint M, N, K, group_size, has_bias` | `qlinear_gemm_*` |
| `QuantEmbedParams` | `uint hidden_size, group_size` | `qembedding_*` |
| `RopeParams` | `uint seq_len, num_heads, head_dim, pos_offset` | Reserved / unit-test helper struct |
| `BenchGemvParams` | `uint N, K` | `gemv_f16`, `gemv_bf16` in `bench.metal` |

---

## 2. Transformer Kernels (`transformer.metal`)

Source: [src/kernels/transformer.metal](../src/kernels/transformer.metal)

### 2.1 Embedding Lookup

- **Kernels:** `embedding_f16`, `embedding_bf16`
- **Formula:** $\text{out}[t, d] = \text{table}[\text{token\_ids}[t], d]$
- **Bindings:**
  - `buffer(0)`: `table` `[vocab_size, H]` (`const T*`)
  - `buffer(1)`: `token_ids` `[T]` (`const uint*`)
  - `buffer(2)`: `out` `[T, H]` (`T*`)
  - `buffer(3)`: `hidden_size` (`constant uint&`)
- **Dispatch:** `dispatch_threads({H, T, 1}, {min(H, 256), 1, 1})`

---

### 2.2 RMSNorm & Fused Residual-Add + RMSNorm

- **Kernels:** `rmsnorm_f16`, `rmsnorm_bf16`, `add_rmsnorm_f16`, `add_rmsnorm_bf16`
- **Formula:**
  - Standalone (`FUSED_ADD = false`):
    $$\text{inv\_rms} = \text{rsqrt}\!\left(\frac{1}{H}\sum_{i=0}^{H-1} x_i^2 + \varepsilon\right), \quad \text{out}_i = T\!\left(T(x_i \cdot \text{inv\_rms}) \cdot w_i\right)$$
  - Fused (`FUSED_ADD = true`):
    $$x_i \leftarrow T(x_i + r_i) \quad\text{(in-place)}, \quad \text{out}_i = T\!\left(T(x_i \cdot \text{inv\_rms}) \cdot w_i\right)$$
    Intermediate rounding (`T(x_i * inv_rms)`) matches PyTorch/HuggingFace BF16/FP16 RMSNorm semantics.
- **Bindings (`rmsnorm_*`):**
  - `buffer(0)`: `x` `[rows, H]` (`T*`)
  - `buffer(1)`: `weight` `[H]` (`const T*`)
  - `buffer(2)`: `out` `[rows, H]` (`T*`)
  - `buffer(3)`: `RmsNormParams`
- **Bindings (`add_rmsnorm_*`):**
  - `buffer(0)`: `x` `[rows, H]` (`T*`, updated in-place)
  - `buffer(1)`: `residual` `[rows, H]` (`const T*`)
  - `buffer(2)`: `weight` `[H]` (`const T*`)
  - `buffer(3)`: `out` `[rows, H]` (`T*`)
  - `buffer(4)`: `RmsNormParams`
- **Dispatch:** `dispatch_threadgroups({rows, 1, 1}, {256, 1, 1})` (1 threadgroup of 8 SIMD-groups per row).
- **Reduction:** Each thread strides `i += 256` accumulating `sum_sq`, reduces within its SIMD-group with `simd_sum()`, stores to `threadgroup float shared_sums[32]`, and SIMD-group 0 completes the final `simd_sum()` and broadcasts `inv_rms`.

---

### 2.3 Fused RoPE (YaRN + Llama-4 Query Scaling) + KV-Cache Append

- **Kernels:** `rope_kv_append_f16`, `rope_kv_append_bf16` (plus standalone `kv_append_f16`, `kv_append_bf16` retained for unit tests)
- **Formula (NeoX / split-half RoPE):** For half-index $i \in [0, D/2)$ and position $\text{pos} = \text{pos\_offset} + t$:
  $$\theta = \text{pos} \cdot \text{inv\_freq}[i], \quad c = \cos(\theta)\cdot\text{rope\_mscale}, \quad s = \sin(\theta)\cdot\text{rope\_mscale}$$
  $$y_i = x_i c - x_{i + D/2} s, \quad y_{i + D/2} = x_{i + D/2} c + x_i s$$
  - For $h < \text{num\_q\_heads}$: rotates `q[t, h, :]` **in-place**, and when `attn_scale_beta > 0` (`ministral3` / Llama-4 scaling), multiplies the rotated query by $1 + \beta \ln(1 + \lfloor \text{pos} / \text{orig\_max\_pos} \rfloor)$.
  - For $h \ge \text{num\_q\_heads}$ ($\text{kvh} = h - \text{num\_q\_heads}$): rotates `k_in[t, kvh, :]` **directly into** head-major `k_cache[kvh, pos, :]` and copies `v_in[t, kvh, :]` directly into `v_cache[kvh, pos, :]` in the same thread, eliminating intermediate writes and separate KV-append launches.
- **Bindings (`rope_kv_append_*`):**
  - `buffer(0)`: `q` `[T, num_q_heads, D]` (`T*`)
  - `buffer(1)`: `k_in` `[T, num_kv_heads, D]` (`const T*`)
  - `buffer(2)`: `v_in` `[T, num_kv_heads, D]` (`const T*`)
  - `buffer(3)`: `k_cache` `[num_kv_heads, max_seq_len, D]` (`T*`, head-major)
  - `buffer(4)`: `v_cache` `[num_kv_heads, max_seq_len, D]` (`T*`, head-major)
  - `buffer(5)`: `inv_freq` `[D / 2]` (`const float*`)
  - `buffer(6)`: `RopeKvParams`
- **Dispatch:** `dispatch_threads({D / 2, num_q_heads + num_kv_heads, T}, {min(D / 2, 32), 1, 1})`

---

### 2.4 Zero-Spill Multi-SIMD-Group FlashDecoding GQA Attention (Causal & Bidirectional)

- **Kernels:** `attention_f16`, `attention_bf16`
- **Formula:** For query head $\text{qh}$, token $t$, KV head $\text{kvh} = \lfloor \text{qh} / (\text{num\_q\_heads} / \text{num\_kv\_heads}) \rfloor$, $\text{scale} = 1/\sqrt{D}$, and effective key length $\text{kv\_len} = (\text{is\_causal} \neq 0)\; ?\; (\text{pos\_offset} + t + 1) : (\text{pos\_offset} + \text{seq\_len})$:
  $$\text{out}[t, \text{qh}, :] = \sum_{s=0}^{\text{kv\_len}-1} \text{softmax}_s\!\left(\text{scale} \cdot q[t, \text{qh}, :] \cdot K[\text{kvh}, s, :]\right) V[\text{kvh}, s, :]$$
- **Bindings:**
  - `buffer(0)`: `q` `[T, num_q_heads, D]` (`const T*`)
  - `buffer(1)`: `k_cache` `[num_kv_heads, max_seq_len, D]` (`const T*`)
  - `buffer(2)`: `v_cache` `[num_kv_heads, max_seq_len, D]` (`const T*`)
  - `buffer(3)`: `out` `[T, num_q_heads, D]` (`T*`)
  - `buffer(4)`: `AttentionParams`
- **Dispatch:** `dispatch_threadgroups({num_q_heads, T, 1}, {32, attn_sgs, 1})`
  where `choose_attn_sgs(seq_len, kv_len, head_dim)` picks `attn_sgs`:
  - `head_dim != 64 && head_dim != 128`: `1` (generic fallback)
  - Prefill (`seq_len > 1`): `4` if `kv_len >= 256`, else `2`
  - Decode (`seq_len == 1`): `8` if `kv_len >= 256`, `4` if `kv_len >= 32`, else `1`
- **Register-Only Vector Paths & Threadgroup Merge:**
  - **`D == 64`:** Each of the 32 lanes owns 2 contiguous elements (`float2 q_reg`, `float2 o_reg`) loaded via coalesced `T2` (`half2`/`bfloat2`) loads.
  - **`D == 128`:** Each lane owns 4 contiguous elements (`float4 q_reg`, `float4 o_reg`) loaded via coalesced `T4` (`half4`/`bfloat4`) loads.
  - Each SIMD-group `sg_id` stripes over keys `s = sg_id; s < kv_len; s += num_sgs`, computing `score = simd_sum(dot(q_reg, k_reg)) * scale` and maintaining online-softmax state `(m, l_sum, o_reg)`.
  - When `num_sgs > 1`, each SIMD-group writes `(m, l_sum)` to `tg_m[8]`/`tg_l[8]` and its partial accumulator to `tg_o[8 * 128]` (4,160 bytes total threadgroup memory). After a `threadgroup_barrier`, SIMD-group 0 merges all active partitions via numerically stable rescaling $w_s = \exp(m_s - m_{\text{all}})$ and writes `o_all / l_all` directly to `out`.

- **Long-Context & GQA Fast Paths (`TransformerModel::encode_attention`):**
  - **GQA-Grouped Split-K FlashDecoding (`attention_decode_gqa_split_*` + `attention_decode_gqa_reduce_*`):** Used for decode (`T == 1`, `kv_len >= 128`, `gqa_ratio >= 2`, `D ∈ {64, 128}`). Launches `(num_kv_heads, num_splits)` threadgroups (`num_splits <= 32`) with `min(gqa_ratio, 8)` SIMD-groups per threadgroup, cooperatively loading `BKV = 16` K/V rows into `threadgroup` SRAM once so all Q heads sharing a KV head reuse the same K/V tile (cutting KV DRAM traffic by `gqa_ratio`, e.g., **8×** on `Qwen2.5-3B`).
  - **Tiled FlashAttention-2 Prefill (`attention_prefill_tiled_*`):** Used for prefill (`T >= 8`, `D ∈ {64, 128}`, both causal and bidirectional). Launches `(num_q_heads, ceil(T / 8))` threadgroups (`BQ = 8` query tokens per threadgroup, 1 SIMD-group per query) sharing cooperatively loaded `BKV = 16` K/V tiles in `threadgroup` SRAM with causal early-exit skipping.

---

### 2.5 Elementwise Prefill SwiGLU & Residual Add

- **Kernels:** `swiglu_f16`, `swiglu_bf16`, `add_inplace_f16`, `add_inplace_bf16`
- **Formulas:**
  - `swiglu`: $\text{out}[i] = T\!\left(\frac{g_i}{1 + e^{-g_i}} \cdot u_i\right)$ (used during prefill `T > 1`; decode fuses SwiGLU into `gate_up_swiglu_gemv`)
  - `add_inplace`: $\text{dst}[i] = T(\text{dst}[i] + \text{src}[i])$ (available in `Pipelines`; layer residuals in `forward_chunk` are fused into `add_rmsnorm`)
- **Bindings (`swiglu_*`):** `buffer(0)` `gate`, `buffer(1)` `up`, `buffer(2)` `out`, `buffer(3)` `constant uint& n`
- **Dispatch:** `dispatch_threads({T * I, 1, 1}, {256, 1, 1})`

---

### 2.6 Decode GEMV Family (`M = 1`)

During single-token decode, LLM inference is strictly memory-bandwidth bound. All three decode GEMV kernels use 1 SIMD-group (32 lanes) per output-row group, `T4` vectorized 64-bit loads with `2×` K-loop unrolling (`k += 64` over `K4 = K / 4`), FP32 accumulation, and a single `simd_sum()` reduction per row.

#### A. General Decode Linear (`linear_gemv_*` and `linear_gemv_*_to_f32`)
- **Kernels:** `linear_gemv_f16`, `linear_gemv_bf16`, `linear_gemv_f16_to_f32`, `linear_gemv_bf16_to_f32`
- **Formula:** $y[n] = \sum_{k=0}^{K-1} W[n, k] \cdot x[k] + (\text{has\_bias} ? b[n] : 0)$
- **Role:** Used for `o_proj`, `down_proj`, and `lm_head` (`_to_f32` writes FP32 logits directly into shared `logits_buf_`).
- **Tiling:** **4 rows per SIMD-group** (`ROWS_PER_SG = 4`), **4 SIMD-groups per threadgroup** (16 rows/TG). Each `float4 xv0, xv1` load from `x` is reused across 4 dot products in registers, cutting `x` bandwidth by 4×.
- **Bindings:** `buffer(0)` `W [N, K]`, `buffer(1)` `x [K]`, `buffer(2)` `bias [N]`, `buffer(3)` `y [N]`, `buffer(4)` `GemvParams`
- **Dispatch:** `dispatch_threadgroups({ceil_div(N, 16), 1, 1}, {32, 4, 1})`

#### B. Fused Q+K+V Decode Projection (`qkv_gemv_*`)
- **Kernels:** `qkv_gemv_f16`, `qkv_gemv_bf16`
- **Role:** Projects `q_out`, `k_out`, and `v_out` from shared `h` in a **single kernel launch**, removing 2 launches per layer.
- **Tiling:** **1 row per SIMD-group** (4 SIMD-groups/TG) across `total_rows = q_dim + 2 * kv_dim` to maximize GPU occupancy on smaller attention projections (e.g., `896 + 2 * 128 = 1152` rows on Qwen2.5-0.5B). Each SIMD-group branches once on `global_row` to select `(Wq, bq, q_out)`, `(Wk, bk, k_out)`, or `(Wv, bv, v_out)`.
- **Bindings:**
  - `buffer(0)`: `x [K]`
  - `buffer(1..3)`: `Wq`, `bq`, `q_out`
  - `buffer(4..6)`: `Wk`, `bk`, `k_out`
  - `buffer(7..9)`: `Wv`, `bv`, `v_out`
  - `buffer(10)`: `QkvGemvParams`
- **Dispatch:** `dispatch_threadgroups({ceil_div(q_dim + 2 * kv_dim, 4), 1, 1}, {32, 4, 1})`

#### C. Fused Gate + Up + SwiGLU Decode MLP (`gate_up_swiglu_gemv_*`)
- **Kernels:** `gate_up_swiglu_gemv_f16`, `gate_up_swiglu_gemv_bf16`
- **Formula:** $\text{out}[n] = T\!\left(\text{SiLU}(W_{\text{gate}}[n, :] \cdot x) \cdot (W_{\text{up}}[n, :] \cdot x)\right)$
- **Role:** Replaces `gate_proj` GEMV + `up_proj` GEMV + `swiglu` elementwise kernel with a single launch and eliminates writing/reading intermediate `gate` and `up` vectors to DRAM.
- **Tiling:** **2 rows per SIMD-group** (`ROWS_PER_SG = 2`), **4 SIMD-groups/TG** (8 rows/TG). Each `float4` load of `x` is reused across 4 dot products (`g0`, `g1`, `u0`, `u1`) in registers.
- **Bindings:** `buffer(0)` `W_gate [I, H]`, `buffer(1)` `W_up [I, H]`, `buffer(2)` `x [H]`, `buffer(3)` `out [I]`, `buffer(4)` `GemvParams`
- **Dispatch:** `dispatch_threadgroups({ceil_div(I, 8), 1, 1}, {32, 4, 1})`

---

### 2.7 Prefill Hardware `simdgroup_matrix` Tiled GEMM

- **Kernels:** `linear_gemm_f16`, `linear_gemm_bf16`
- **Formula:** $Y[M, N] = X[M, K] \cdot W[N, K]^T + (\text{has\_bias} ? \text{bias}[N] : 0)$
- **Bindings:** `buffer(0)` `X [M, K]`, `buffer(1)` `W [N, K]`, `buffer(2)` `bias [N]`, `buffer(3)` `Y [M, N]`, `buffer(4)` `GemmParams`
- **Tile & Dispatch Geometry:**
  - Block tile: `BM = 32`, `BN = 32`, `BK = 32`
  - Threadgroup: `{32, 4, 1}` (128 threads = 4 SIMD-groups arranged as a `2×2` grid; each SIMD-group owns a `16×16` output sub-tile held in four `simdgroup_matrix<float, 8, 8>` register accumulators `acc[2][2]`).
  - Grid: `dispatch_threadgroups({ceil_div(N, 32), ceil_div(M, 32), 1}, {32, 4, 1})`
- **Threadgroup Shared Memory (8 KB total):**
  - `Xs[32 * 32]` (2 KB), `Ws[32 * 32]` (2 KB), `Cs[32 * 32]` (4 KB FP32 staging buffer).
- **Execution Flow:**
  1. **100% Coalesced Tile Load:** Thread `tid = 0..127` maps to `load_row = tid >> 2` (`0..31`) and `load_col = (tid & 3) << 3` (`0, 8, 16, 24`), copying 8 contiguous elements along `K` into `Xs` and `Ws` (with zero-padded bounds handling for partial edge tiles).
  2. **Hardware MMA + Hardware Transpose:** Loops `kk = 0, 8, 16, 24`:
     - Loads `A0`, `A1` (`8×8`) from `Xs` with `transpose = false`.
     - Loads `B0`, `B1` (`8×8`) from `Ws` with **`transpose = true`** (`simdgroup_load(B, ptr, BK, ulong2(0), true)`), performing the `[n, k] -> [k, n]` weight transpose in hardware with zero extra shared-memory shuffles.
     - Executes four `simdgroup_multiply_accumulate` instructions (`half`/`bfloat` inputs → FP32 accumulators).
  3. **Epilogue:** Each SIMD-group stores its four `8×8` FP32 accumulators to `Cs[32, 32]`; after a `threadgroup_barrier`, all 128 threads cooperatively add optional `bias[out_c]`, round to `T`, and write coalesced 8-element slices to `Y` with exact `(M, N)` bounds checks.

---

## 3. Microbenchmark Kernels (`bench.metal`)

Source: [src/kernels/bench.metal](../src/kernels/bench.metal)

| Kernel | Purpose | Bindings | Dispatch |
| :--- | :--- | :--- | :--- |
| `vector_add_f32` | Sanity / zero-copy `mmap` test (`out = a + b`) | `(0) a`, `(1) b`, `(2) out`, `(3) uint n` | `dispatch_threads({n, 1, 1}, {256, 1, 1})` |
| `memcpy_uint4` | Raw unified memory bandwidth (4 × `uint4` = 64 B/thread) | `(0) src`, `(1) dst`, `(2) uint num_vec4` | `dispatch_threads({ceil_div(num_vec4, 4), 1, 1}, {256, 1, 1})` |
| `gemv_f16`, `gemv_bf16` | Bandwidth microbenchmark GEMV (2 rows/SG, `2×` unrolled `T4`) | `(0) W`, `(1) x`, `(2) y`, `(3) BenchGemvParams` | `dispatch_threadgroups({ceil_div(N, 8), 1, 1}, {32, 4, 1})` |

---

## 4. Quantized Compute Kernels (`quant.metal`)

Source: [src/kernels/quant.metal](../src/kernels/quant.metal) (lazily compiled by `ShaderRegistry` only when a model contains quantized weights).

### Affine Group Quantization Layout & Register Math

Compatible with HuggingFace `mlx-community/*` safetensors checkpoints:
- `<proj>.weight`: `U32`, shape `[N, K / (32 / bits)]` — packs `8` 4-bit or `4` 8-bit unsigned integers in little-endian bit order per `uint32_t`.
- `<proj>.scales` & `<proj>.biases`: `F16` or `BF16`, shape `[N, K / group_size]` (`group_size` in `{32, 64, 128}`).
- Dequantization: $w = q \cdot s + b$.

To minimize ALU work and preserve FP32 accuracy, decode GEMV kernels apply the group-factored dot product identity directly in registers:

$$\sum_{i \in g} (q_i \cdot s_g + b_g) \, x_i = s_g \sum_{i \in g} q_i x_i + b_g \sum_{i \in g} x_i$$

Because $x$ and $\sum x_i$ are shared across rows within a SIMD-group, unpacking happens purely in registers with zero expanded weight buffers in memory.

### Kernel Summary

| Kernel Family | Instantiations | Strategy & Dispatch |
| :--- | :--- | :--- |
| `qlinear_gemv` & `_to_f32` | `q{4,8}_{f16,bf16}` (+ `_to_f32` for `lm_head`) | 4 rows/SIMD-group, coalesced `uint2` packed loads, group-factored `s * dot(q, x) + b * sum(x)` reduction via `simd_sum`. |
| `qqkv_gemv` | `q{4,8}_{f16,bf16}` | Fused Q+K+V quantized decode projection (2 rows/SG, optional biases) in one dispatch. |
| `qgate_up_swiglu_gemv` | `q{4,8}_{f16,bf16}` | Fused `gate_proj` + `up_proj` + `SwiGLU` (2 rows/SG, 4 quantized dot products sharing `x` and `sum(x)`). |
| `qlinear_gemm` | `q{4,8}_{f16,bf16}` | `32×32×32` hardware `simdgroup_matrix<T, 8, 8>` prefill GEMM: unpacks `U32` + `scales` + `biases` directly into `threadgroup T Ws[32 * 32]` on-the-fly before `8×8×8` MMA with hardware transpose. |
| `qembedding` | `q{4,8}_{f16,bf16}` | On-the-fly dequantizing token embedding lookup when `embed_tokens.weight` is quantized. |

---

## 5. Apple Silicon M4 Profiling Lessons Learned

Developing and profiling `metal-lm` across Phases 0–4 on an Apple M4 (Apple9 GPU) surfaced several concrete Metal performance lessons that directly shaped the final kernels:

1. **Let Serial `MTLComputeCommandEncoder` Track Hazards — Avoid `memoryBarrierWithScope:` Between Serial Dispatches**
   - Early prototypes emitted explicit `[enc memoryBarrierWithScope:MTLBarrierScopeBuffers]` calls between every kernel inside a serial compute encoder.
   - On Apple Silicon GPUs, a default (serial) `MTLComputeCommandEncoder` already guarantees read-after-write hazard tracking between dispatches; explicit buffer-scope barriers force unnecessary GPU-wide L1/L2 cache invalidations and pipeline drains. Removing redundant barriers inside `forward_chunk` immediately recovered substantial decode latency.
2. **Eliminate Dynamic-Array Register Stack Spills in Attention (~10.7× Speedup)**
   - Indexing a local array `float q_reg[8]; float o_reg[8];` with a runtime loop bound `r < n_reg` prevents the Metal compiler from promoting the arrays to scalar registers, silently spilling them to thread-private device memory on every KV step.
   - Specializing `D == 64` (`float2`) and `D == 128` (`float4`) with explicit vector registers and coalesced `T2`/`T4` loads — combined with multi-SIMD-group KV partitioning and threadgroup online-softmax merge — dropped `ctx=128` decode attention from **5.61 ms → 0.51 ms** (~10.7×).
3. **Reuse `x` in Registers Across Rows & Fuse Memory-Bound Decode Ops**
   - Moving `linear_gemv` to **4 rows/SIMD-group** with `2×` K-loop unrolling cut `x` memory reads 4× and improved instruction-level parallelism.
   - Fusing `gate_proj` + `up_proj` + `SwiGLU` into `gate_up_swiglu_gemv` (reusing `x` across 4 dot products per step), fusing `Q+K+V` into `qkv_gemv`, fusing RoPE + KV write into `rope_kv_append`, and fusing residual additions into `add_rmsnorm` pushed peak BF16 decode from **47.6 tok/s (47.8 GB/s)** to **95.2 tok/s (94.1 GB/s, 78.4% of M4 peak bandwidth)**.
4. **Use Hardware `simdgroup_matrix` with `simdgroup_load(..., transpose=true)` for Prefill (~5.7–9.6× Speedup)**
   - Replacing scalar tiled GEMM with `32×32×32` `simdgroup_matrix<T, 8, 8>` MMA and letting `simdgroup_load` transpose `W[n, k]` tiles in hardware boosted prefill throughput from **261.5 tok/s → 2,517.0 tok/s** on `pp128` (~9.6×).
5. **Keep Scratchpads & KV Caches in `StorageMode::Private`**
   - Unlike weights (which must be `StorageMode::Shared` for zero-copy `mmap`), intermediate activations and KV caches never need CPU access. Allocating them as `StorageMode::Private` enables Apple Silicon's hardware lossless memory compression and avoids CPU/GPU cache-coherency traffic.
