# metal-lm

**metal-lm** is a lightweight, Metal-first LLM inference engine for Apple Silicon, built in C++20 with a design philosophy of **production-grade minimalism**: zero external ML framework dependencies, zero-copy unified memory loading, hand-tuned Metal compute kernels, a clean C-ABI shared library, and an ergonomic `uv`-managed Python CLI.

---

## Key Capabilities

- **Zero-Copy Unified Memory Loading** — Loads single-file and sharded HuggingFace `.safetensors` checkpoints directly via `mmap` + 16 KB page alignment + `MTLDevice::newBufferWithBytesNoCopy`, letting the GPU read weights straight from the OS page cache with an automatic 16-byte alignment fallback only when required.
- **Runtime MSL 3.2 Compilation (No Full Xcode Needed)** — `.metal` shaders are embedded into a generated C++ header at CMake build time and compiled on demand via `newLibraryWithSource:` (MSL 3.2 with fast math on macOS 15+, falling back to MSL 3.1 on older macOS). Only Apple Command Line Tools are required.
- **Native C++20 Byte-Level BPE Tokenizer** — Parses HuggingFace `tokenizer.json` directly with `yyjson`, supporting both the 7-branch `cl100k`/Qwen2/Llama-3 pre-tokenizer and the Mistral3/Tekken case-splitting pre-tokenizer (`[\p{Lu}\p{Lt}...]*[\p{Ll}...]+`), auto-generated Unicode range tables, CoreFoundation NFC normalization, O(1) first-byte added-token indexing, integer-keyed BPE merges, and a UTF-8-safe `StreamDecoder` (100% parity with HuggingFace `AutoTokenizer`).
- **Hardware-Accelerated Metal Kernels** — Dual FP16 & BF16 pipelines with FP32 accumulation:
  - `32×32×32` hardware `simdgroup_matrix` tiled GEMM with hardware weight transpose for prefill.
  - Zero-spill multi-SIMD-group FlashDecoding GQA attention supporting both **causal** and **bidirectional** (`is_causal: false`) attention (`float2` for `head_dim=64`, `float4` for `head_dim=128`), plus YaRN RoPE and Llama-4 position-dependent query scaling (`ministral3` / `NemotronForDecision`).
  - Fused decode kernels (`add_rmsnorm`, `rope_kv_append`, `qkv_gemv`, `gate_up_swiglu_gemv`) and 4-row/SIMD-group decode GEMV.
  - Single `MTLCommandBuffer` per forward pass with `StorageMode::Private` KV caches and scratchpads.
- **MLX-Compatible Q4 & Q8 Quantization** — Affine group quantization (`bits=4|8`, `group_size=32|64|128`, packed `U32` weights + `scales` + `biases` in standard `.safetensors`) with on-the-fly register dequantization in Metal (Q4/Q8 decode GEMV, fused `qqkv_gemv` & `qgate_up_swiglu_gemv`, `32×32×32` `simdgroup_matrix` quantized prefill GEMM, quantized embeddings), mixed-precision layer support, and a multi-threaded native C++ quantizer (`uv run metal-lm quantize`).
- **Automatic Multi-Turn KV-Cache Prefix Reuse** — Stateful `Session` tracks cached token IDs against the GPU KV cache, computing the longest common prefix (LCP) on each turn so repeated system prompts and conversation history are never re-prefilled.
- **Layered API Surface** — `libmetal_lm_core.a` (C++20) → `libmetal_lm.dylib` (stable C-ABI for Python/Rust/Swift) → `metal_lm` (`ctypes` + Typer/Rich CLI).

> **Supported Models:** Decoder-only, bidirectional, and Mixture-of-Experts (MoE) Transformers with RoPE/YaRN/Partial-RoPE, RMSNorm (standard, zero-centered Gemma, & QK-Norm), SwiGLU/GeGLU MLP, GQA (`head_dim=64/128/256`), sliding-window attention, and logit softcapping — covering **Qwen2/2.5/3**, **Qwen3-MoE** (e.g. `Qwen3-30B-A3B`), **Llama 3/3.1/3.2**, **Gemma 2/3**, **Phi-3/3.5/4**, **Mistral/Mixtral**, and **Ministral3 / `NemotronForDecision`** in FP16, BF16, or MLX-compatible affine group-quantized Q4/Q8 safetensors format.

---

## Requirements

- **Hardware:** Apple Silicon Mac (M1–M4; BF16 requires Apple7+ GPU family, Apple9+ recommended)
- **OS:** macOS 14+ (macOS 15+ enables MSL 3.2 and `MTLMathModeFast`)
- **Build Tools:** Apple Command Line Tools (`xcode-select --install`), CMake 3.25+
- **Python Tooling:** [`uv`](https://docs.astral.sh/uv/) (Python 3.11+ managed automatically by `uv`)

---

## Quick Start

### 1. Build the C++ Engine and Shared Library

```bash
cmake --preset release
cmake --build --preset release -j
```

This builds:
- `build/release/libmetal_lm_core.a` — C++20 static core library
- `build/release/libmetal_lm.dylib` — C-ABI shared library
- `build/release/metal-lm` — direct C++ inference binary
- `build/release/metal-lm-bench` — Metal microbenchmark & E2E profiler binary

### 2. Install as a Global CLI (`uv tool` / `uvx`) or Local Dev Env

`pyproject.toml` uses **`scikit-build-core`** to automatically compile and bundle `libmetal_lm.dylib` inside the Python wheel (only Apple Command Line Tools + CMake are needed — no full Xcode):

```bash
# Run ephemerally from anywhere via uvx
uvx --from /path/to/metal-lm metal-lm models

# Or install globally once and run `metal-lm` from any terminal
uv tool install /path/to/metal-lm

# Or sync for local in-repo development
uv sync
```

### 3. Pull Models into `~/.metal-lm/models`

Models are stored in **`~/.metal-lm/models`** by default (overridable via `METAL_LM_MODELS_DIR` or `METAL_LM_HOME`) and can be referenced by short name from any directory:

```bash
# Pull a BF16 model or a ready-to-run 4-bit MLX model into ~/.metal-lm/models
metal-lm pull Qwen/Qwen2.5-0.5B-Instruct
metal-lm pull mlx-community/Qwen2.5-7B-Instruct-4bit

# Or pull BF16 and stream-quantize to Q4 in one step (dropping BF16 source afterwards)
metal-lm pull Qwen/Qwen2.5-3B-Instruct --quantize 4 --drop-source

# Pull a bidirectional Nemotron decision model and stream-quantize to Q4 (~4.7 GB)
metal-lm pull nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 --quantize 4 --drop-source
metal-lm decide NVIDIA-Nemotron-3.5-Decision-8B-BF16-Q4 \
  --state "Customer reports order #1234 was double-charged." \
  --question "Is this a billing issue?"

# Check Apple Silicon Metal GPU, native library, and model store health
metal-lm doctor

# List compatible models sized for your Mac's Apple Silicon GPU & unified memory
metal-lm catalog
metal-lm catalog --task code --ctx 16384

# List or remove downloaded models in ~/.metal-lm/models
metal-lm models
metal-lm rm Qwen2.5-0.5B-Instruct --yes
```

### 4. Run Inference, Chat, TUI, Decision Scoring, and Benchmarks

All subcommands accept either a short model name in `~/.metal-lm/models` or an explicit directory path:

```bash
# Inspect model metadata, GQA/attention mode, and zero-copy load time
metal-lm info Qwen2.5-0.5B-Instruct

# Single-shot streaming inference (or pipe text via stdin)
metal-lm run Qwen2.5-0.5B-Instruct \
  -p "Explain Apple Silicon unified memory in two concise sentences."

# Interactive multi-turn chat REPL with automatic KV-cache prefix reuse
metal-lm chat Qwen2.5-0.5B-Instruct

# Full-screen TUI with live Apple Silicon Metal telemetry & sparklines
metal-lm tui Qwen2.5-0.5B-Instruct

# End-to-end prefill & decode benchmarks
metal-lm bench Qwen2.5-0.5B-Instruct

# Start an OpenAI-compatible & Decision local/production server (multi-slot KV cache, Prometheus /metrics)
metal-lm serve Qwen2.5-Coder-7B-Instruct-4bit --port 8080 --max-ctx 16384 --kv-slots 2

# Quantize any BF16/FP16 model to 4-bit or 8-bit MLX-compatible safetensors (~240 ms)
metal-lm quantize Qwen2.5-0.5B-Instruct Qwen2.5-0.5B-Q4 --bits 4 --group-size 64
metal-lm run Qwen2.5-0.5B-Q4 -p "Explain Apple Silicon unified memory in two sentences."
```

### 5. Using `metal-lm` with Agent Harnesses (`pi`, OpenAI SDKs, etc.)

Start the local OpenAI-compatible server (supports SSE streaming, Qwen/Llama/Mistral tool calling, disconnect cancellation, and automatic LCP KV-cache prefix reuse across agent turns):

```bash
metal-lm serve Qwen2.5-Coder-7B-Instruct-4bit --port 8080 --max-ctx 16384
```

Then configure `pi` in `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "metal-lm": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "metal-lm",
      "models": [
        {
          "id": "Qwen2.5-Coder-7B-Instruct-4bit",
          "name": "Qwen2.5 Coder 7B (metal-lm M4)",
          "contextWindow": 16384,
          "maxTokens": 4096
        }
      ]
    }
  }
}
```

See [docs/cli-and-api.md](docs/cli-and-api.md#metal-lm-serve) for full endpoint details, tool-calling formats, and `curl` / Python SDK examples.

---

## Architecture Overview

```mermaid
flowchart TD
    CLI["metal-lm CLI (Typer + Rich)"] --> PY["metal_lm.native (ctypes)"]
    PY --> CABI["libmetal_lm.dylib (C-ABI: include/metal_lm/c_api.h)"]
    CPPBIN["C++ Binaries (metal-lm, metal-lm-bench)"] --> ENGINE

    subgraph CORE["libmetal_lm_core.a (C++20)"]
        CABI --> ENGINE["Engine & Session (LCP KV Prefix Reuse, Stop Buffering)"]
        ENGINE --> TOK["Native Byte-Level BPE Tokenizer (yyjson + CoreFoundation NFC)"]
        ENGINE --> MODEL["TransformerModel + KVCache + Sampler"]
        MODEL --> LOADER["SafetensorsModel + ModelConfig (mmap + 16 KB wrap_nocopy)"]
        MODEL --> SHADERS["ShaderRegistry (Embedded MSL -> Runtime MSL 3.2 Compile)"]
        LOADER --> METAL["Metal Context Bridge (metal_context.mm ARC -> C++20 RAII)"]
        SHADERS --> METAL
    end

    METAL --> GPU["Apple Silicon Metal GPU (Unified Memory + StorageModePrivate)"]
```

---

## Repository Layout

```text
metal-lm/
├── CMakeLists.txt               # CMake 3.25+ build (C++20 + ObjC++ ARC + shader embedding)
├── CMakePresets.json            # release / debug configure, build, and test presets
├── cmake/
│   └── embed_shaders.cmake      # Embeds src/kernels/*.metal into generated embedded_shaders.h
├── include/metal_lm/              # Public C++20 & C-ABI headers
│   ├── types.h                  # DType enum, IEEE-754 FP16/BF16 <-> FP32 helpers
│   ├── config.h                 # ModelConfig & RopeScaling (HF config.json)
│   ├── tensor.h                 # Non-owning TensorView over Metal buffers
│   ├── safetensors.h            # Zero-copy single/sharded safetensors loader
│   ├── quantizer.h              # Native multi-threaded affine Q4/Q8 safetensors quantizer
│   ├── tokenizer.h              # Native BPE Tokenizer + StreamDecoder
│   ├── sampler.h                # Greedy / Top-K / Top-P / temperature / repeat-penalty sampler
│   ├── model.h                  # KVCache, TransformerModel, ForwardStats, ProfileBreakdown
│   ├── engine.h                 # Engine, Session (LCP prefix reuse), ChatTemplate, BenchmarkResult
│   └── c_api.h                  # Stable C-ABI for libmetal_lm.dylib
├── src/
│   ├── metal/                   # Thin ObjC++ ARC Metal bridge & runtime ShaderRegistry
│   ├── kernels/                 # MSL 3.2 shaders (common.metal, transformer.metal, quant.metal, bench.metal)
│   ├── loader/                  # model_config.cpp, safetensors.cpp, quantizer.cpp
│   ├── tokenizer/               # bpe.cpp, auto-generated unicode_tables.h
│   ├── model/                   # kv_cache.cpp, sampler.cpp, transformer.cpp, engine.cpp
│   ├── api/                     # c_api.cpp (libmetal_lm.dylib implementation)
│   └── cli/                     # main.cpp (metal-lm), bench.cpp (metal-lm-bench)
├── python/metal_lm/             # Python CLI, TUI, OpenAI server, telemetry, hub, decision & ctypes FFI
│   ├── native.py                # ctypes wrapper around bundled libmetal_lm.dylib
│   ├── cli.py                   # Typer/Rich CLI (info/run/chat/tui/serve/decide/bench/quantize/pull/models)
│   ├── server.py                # OpenAI-compatible ASGI server (SSE streaming, KV reuse, cancellation)
│   ├── tools.py                 # ChatML / Llama-3 / Mistral tool-call formatter & streaming parser
│   ├── tui.py                   # Full-screen Textual chat + live Metal telemetry TUI
│   ├── telemetry.py             # Rolling metrics, sparkline buffers & JSONL logger
│   ├── hub.py                   # HuggingFace Hub pulling, compatibility checks & ~/.metal-lm/models store
│   └── decision.py              # NemotronForDecision / System One single-pass decision scoring
├── pyproject.toml               # scikit-build-core wheel packaging (bundles libmetal_lm.dylib for uvx)
├── scripts/                     # Model downloader, Unicode table generator, PyTorch/HF parity scripts
├── tests/                       # CTest C++ unit/integration tests + pytest CLI/bindings suite
├── third_party/yyjson/          # Vendored C99 single-pair JSON parser
└── docs/                        # Deep-dive technical documentation
```

---

## Apple M4 Benchmark Highlights

Measured on an **Apple M4 (24 GB unified memory, Apple9, MacBook Air on battery)** running `Qwen2.5-0.5B-Instruct` (24 layers, `H=896`, `I=4864`, 14 Q / 2 KV heads, `head_dim=64`) via `uv run metal-lm bench --pp 32,128 --tg 64`:

| Precision | Weights | Compression | `pp32` | `pp128` | `tg64` Sustained | `tg64` Peak Burst |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BF16** | 942.3 MB | 1.00× | 1,677.9 tok/s | 1,393.1 tok/s | 54.4 tok/s | **93.2 tok/s** (92.1 GB/s) |
| **Q8\_G64 (BF16)** | 500.7 MB | 1.88× | 1,855.8 tok/s | 1,923.3 tok/s | 95.0 tok/s | **152.4 tok/s** (80.0 GB/s) |
| **Q4\_G64 (BF16)** | 265.2 MB | **3.55×** | **2,096.5 tok/s** | **2,091.8 tok/s** | **146.4 tok/s** | **198.5 tok/s** (up to 227.8 tok/s) |

Peak BF16 decode reaches **94–95 tok/s** (**~78%** of Apple M4's 120 GB/s theoretical DRAM ceiling), raw `gemv_bf16` hits **104.9 GB/s**, and Q4\_G64 pushes sustained battery decode to **146.4 tok/s** (**198–228 tok/s** peak burst) while shrinking weights **3.55×**. See [docs/benchmarks.md](docs/benchmarks.md) for full Phase 0–5 tables and parity numbers.

---

## Testing & Verification

```bash
# C++ unit & integration test suite (Metal, loader/tokenizer, kernels, Session/C-ABI)
ctest --preset release --output-on-failure

# Python ctypes bindings & CLI integration tests
uv run pytest

# Phase 1 parity: 100% exact tokenizer match (20/20 cases) + bit-exact safetensors hashes vs HF
uv run --project scripts scripts/verify_phase1.py

# Phase 2 parity: FP32 & BF16 logits cosine similarity + top-5 match vs PyTorch
uv run --project scripts scripts/verify_phase2.py
```

---

## Documentation

- **[Architecture Deep Dive](docs/architecture.md)** — Zero-copy `mmap` loading, ObjC++ ARC bridge, runtime MSL compilation, native `cl100k`/Tekken BPE tokenizer, causal & bidirectional execution graph, automatic KV-cache prefix reuse, and `scikit-build-core` packaging.
- **[Metal Kernels Reference](docs/kernels.md)** — Formulas, buffer bindings, threadgroup/grid dispatch geometry, YaRN/Llama-4 RoPE, causal & bidirectional FlashDecoding, Q4/Q8 kernels, and M4 profiling lessons learned.
- **[CLI & API Reference](docs/cli-and-api.md)** — `uvx` / `uv tool` install, `~/.metal-lm/models` store, all CLI commands & REPL slash commands, C++ binaries, Python library, C++20 API, and C-ABI (`libmetal_lm.dylib`) FFI guide.
- **[Benchmarks & Numerical Parity](docs/benchmarks.md)** — Phase 0–5 M4 microbenchmarks, E2E BF16/Q8/Q4 throughput, numerical verification metrics (including `ministral3` YaRN & Tekken parity), and exact reproduction commands.
