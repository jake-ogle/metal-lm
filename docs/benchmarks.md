# Benchmarks & Numerical Parity

All numbers below were recorded on an **Apple M4 (24 GB unified memory, Apple9 GPU family, 120 GB/s theoretical DRAM bandwidth, fanless MacBook Air on battery)** running `Qwen2.5-0.5B-Instruct` (**942.3 MB BF16** weights, 24 layers, `H=896`, `I=4864`, 14 Q heads / 2 KV heads, `head_dim=64`, tied embeddings).

---

## 1. Phase 0: Raw Unified Memory & GEMV Microbenchmarks

Measured with `./build/release/metal-lm-bench` (`memcpy_uint4` over 128 MB buffers and `gemv_f16` / `gemv_bf16` over LLM projection shapes):

- **Peak Decode GEMV Bandwidth:** Up to **104.9 GB/s** on `14336×4096` (`~87.4%` of M4's 120 GB/s peak DRAM bandwidth) using 2-row/SIMD-group vectorized `T4` loads with `2×` K-loop unrolling.
- **`memcpy_uint4` (Shared vs Private):** Establishes the raw streaming copy ceiling for `StorageMode::Shared` (CPU+GPU UMA) and `StorageMode::Private` (GPU-only with Apple Silicon lossless compression).

---

## 2. End-to-End Transformer Progression (Phases 2 → 3/4)

Model: `Qwen2.5-0.5B-Instruct` (942.3 MB BF16).

- **Phase 2 Baseline:** Functional BF16/FP16 Transformer with naive tiled GEMM, single-SIMD-group register-spilling attention, unfused Q/K/V and MLP projections, and explicit inter-dispatch memory barriers.
- **Phase 3/4 Optimized:** `32×32×32` hardware `simdgroup_matrix` prefill GEMM (with hardware weight transpose), zero-spill multi-SIMD-group FlashDecoding (`float2`/`float4` vector registers), fused `add_rmsnorm` / `rope_kv_append` / `qkv_gemv` / `gate_up_swiglu_gemv`, 4-row/SG decode GEMV, serial encoder hazard tracking (no redundant barriers), and `StorageMode::Private` KV cache & scratchpads.

| Benchmark | Phase 2 Baseline | Phase 3/4 Optimized | Speedup | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **Prefill `pp32`** | 241.8 tok/s | **1,813.2 tok/s** | **7.5×** | Hardware `simdgroup_matrix` |
| **Prefill `pp128`** | 261.5 tok/s | **2,517.0 tok/s** | **9.6×** | Peak prefill utilization |
| **Prefill `pp512`** | 253.8 tok/s | **1,442.1 tok/s** | **5.7×** | Chunked `kPrefillChunkSize=512` |
| **Decode Attention (`ctx=128`)** | 5.61 ms | **0.51 ms** | **10.7×** | Zero-spill `float2` FlashDecoding |
| **Decode Peak Burst** | 47.6 tok/s (20.7 ms/tok, 47.8 GB/s) | **95.2 tok/s (10.50 ms/tok, 94.1 GB/s)** | **2.0×** | **78.4%** of M4 120 GB/s peak |
| **Decode Sustained (battery)** | — | **~54.0 tok/s** | — | Fanless MacBook Air thermal equilibrium |

```mermaid
xychart-beta
    title "Qwen2.5-0.5B-Instruct Prefill Throughput (tok/s)"
    x-axis ["pp32", "pp128", "pp512"]
    y-axis "Tokens / sec" 0 --> 2800
    bar [241.8, 261.5, 253.8]
    bar [1813.2, 2517.0, 1442.1]
```

> **Note on Sustained vs. Peak Burst Decode:** On a fanless MacBook Air running on battery, the first burst of decode tokens runs at full GPU clocks (**10.50 ms/tok, 95.2 tok/s, 94.1 GB/s**), after which macOS power/thermal management settles GPU clocks to a sustained **~54.0 tok/s**. Running `metal-lm-bench --profile` reports `min/p50/p90` GPU latency and the first 8 vs. last 8 token GPU times so thermal scaling is directly observable.

---

## 3. Phase 5: Quantized Throughput & Compression (BF16 vs. Q8 vs. Q4)

Apples-to-apples Apple M4 benchmarks on `Qwen2.5-0.5B-Instruct` via `uv run metal-lm bench --pp 32,128 --tg 64` (MLX-compatible affine group quantization, `group_size=64`, quantized offline with `uv run metal-lm quantize` in **~240 ms** for Q4 / **~335 ms** for Q8):

| Precision | Weights | Compression | `pp32` (tok/s) | `pp128` (tok/s) | `tg64` Sustained (tok/s) | `tg64` Peak Burst (tok/s) | Eff. BW p50 / Peak (GB/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BF16** | 942.3 MB | 1.00× | 1,677.9 | 1,393.1 | 54.4 | 93.2 | 56.1 / 92.1 |
| **Q8\_G64 (BF16)** | 500.7 MB | 1.88× | 1,855.8 | 1,923.3 | 95.0 | 152.4 | 51.6 / 80.0 |
| **Q4\_G64 (BF16)** | 265.2 MB | **3.55×** | **2,096.5** | **2,091.8** | **146.4** | **198.5** | 46.8 / 55.2 |

```mermaid
xychart-beta
    title "Qwen2.5-0.5B-Instruct Decode Throughput by Precision (tok/s)"
    x-axis ["BF16", "Q8_G64", "Q4_G64"]
    y-axis "Tokens / sec" 0 --> 220
    bar [54.4, 95.0, 146.4]
    bar [93.2, 152.4, 198.5]
```

*(Series 1: Sustained on battery; Series 2: Peak GPU burst. Running `./build/release/metal-lm-bench --e2e-only --profile` on Q4\_G64 reaches **227.8 tok/s** peak burst at 4.39 ms/tok, with the quantized Q4 `lm_head` GEMV alone achieving **95.3 GB/s**.)*

---

## 4. Numerical Parity & Correctness Verification

Every optimization is gated against reference HuggingFace / PyTorch implementations and deterministic C++ tests.

| Verification Suite | Scope | Recorded Result |
| :--- | :--- | :--- |
| [scripts/verify_phase1.py](../scripts/verify_phase1.py) | Native C++20 BPE Tokenizer vs. HuggingFace `AutoTokenizer` (contractions, numbers, whitespace, newlines, code, JSON, NFC decomposed Unicode, CJK, emoji, Arabic/Greek/Cyrillic, ChatML special tokens) | **20 / 20 exact token-ID match (100%)** |
| [scripts/verify_phase1.py](../scripts/verify_phase1.py) | Zero-copy `mmap` safetensors loader vs. `safetensors` PyTorch loader (`FNV-1a 64-bit` raw byte hashes across 7 representative weights/biases) | **7 / 7 bit-exact hash match** |
| [scripts/verify_phase2.py](../scripts/verify_phase2.py) | Full 24-layer `Qwen2.5-0.5B-Instruct` logits parity vs. PyTorch BF16 & FP32 | **Cosine `0.9998319` vs. BF16**, **`0.9998189` vs. FP32**, **5 / 5 exact top-5 match** |
| [tests/test_phase2.cpp](../tests/test_phase2.cpp) | Kernel unit tests (`rmsnorm_bf16`, `linear_gemm_bf16` with bias, `attention_bf16` causal GQA & bidirectional `head_dim=128` GQA, `rope_kv_append_bf16` with YaRN `mscale` + Llama-4 query scaling) + prefill-vs-sequential-decode equivalence | **Pass** (identical top-1 token, `cos > 0.9995`, bidirectional & Llama-4 `max_err <= 2e-2`) |
| `ministral3` / `NemotronForDecision` parity | Tekken BPE tokenizer vs. HuggingFace `AutoTokenizer` (`NVIDIA-Nemotron-3.5-Decision-8B-BF16`), YaRN `inv_freq` & Llama-4 `q_scale` vs. PyTorch `Ministral3RotaryEmbedding` | **18 / 18 exact token-ID match**, YaRN `inv_freq` `max_err = 4.05e-8`, Llama-4 `q_scale` `max_err = 2.58e-8` |
| [tests/test_phase4.cpp](../tests/test_phase4.cpp) | Multi-turn `Session` KV-cache prefix reuse vs. fresh single-shot prefill, stop sequences, callback cancellation, C-ABI roundtrip | **KV reuse logits cosine `1.0000000`**, identical greedy token, all checks pass |
| [tests/test_phase5.cpp](../tests/test_phase5.cpp) | 56 quantized kernel unit tests (`qlinear_gemv`, `_to_f32`, `qlinear_gemm`, `qembedding`, `qgate_up_swiglu_gemv`, `qqkv_gemv` across Q4/Q8, F16/BF16, G=32/64/128) + E2E Q8/Q4/mixed `Qwen2.5-0.5B-Instruct` | **56 / 56 kernels pass (`max_err <= 0.0138`, `0.000000` on `_to_f32`)**, Q8 `logits_cos = 0.999772`, Q4 `gemm_vs_gemv_cos = 0.999870`, exact top-1 match |
| [tests/test_python_cli.py](../tests/test_python_cli.py) | Python `ctypes` bindings, `info/run/chat/bench/quantize/decide/models`, live telemetry JSONL, headless Textual TUI, Hub compatibility, `~/.metal-lm/models` short-name resolution, tool-call streaming parser & OpenAI-compatible ASGI server (SSE + KV reuse) | **13 / 13 pytest integration tests pass** |

---

## 5. Reproducing Benchmarks & Parity Checks

### Build & Download Model

```bash
cmake --preset release && cmake --build --preset release -j
uv sync
uv run --project scripts scripts/download_model.py \
  --repo Qwen/Qwen2.5-0.5B-Instruct \
  --out models/Qwen2.5-0.5B-Instruct
```

### Run Microbenchmarks & End-to-End Profiler

```bash
# Phase 0 microbenchmarks + E2E prefill/decode
./build/release/metal-lm-bench

# E2E with per-operator GPU breakdown (pp128 & decode @ ctx=128)
./build/release/metal-lm-bench \
  --model models/Qwen2.5-0.5B-Instruct \
  --e2e-only --profile --tg 128

# CLI benchmark table via libmetal_lm.dylib
uv run metal-lm bench models/Qwen2.5-0.5B-Instruct --pp 32,128,512 --tg 64
```

### Run Automated Test Suites & Reference Parity Scripts

```bash
# C++ CTest suite (5/5: metal, phase1, phase2, phase4, phase5)
ctest --preset release --output-on-failure

# Python bindings & CLI integration tests (13/13)
uv run pytest

# Quantize and benchmark Q8 & Q4 locally
uv run metal-lm quantize models/Qwen2.5-0.5B-Instruct /tmp/qwen-q4 --bits 4 --group-size 64
uv run metal-lm bench /tmp/qwen-q4 --pp 32,128 --tg 64

# Phase 1: HuggingFace tokenizer & safetensors bit-exact parity
uv run --project scripts scripts/verify_phase1.py

# Phase 2: PyTorch FP32 & BF16 full-model logits parity
uv run --project scripts scripts/verify_phase2.py
```
