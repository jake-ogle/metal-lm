# Architecture Deep Dive

`metal-lm` is organized as a strict stack of narrow, zero-overhead abstractions tailored to Apple Silicon's unified memory architecture (UMA) and Metal compute model. Every layer keeps memory ownership explicit, avoids redundant host–device copies, and isolates platform-specific Objective-C++ behind pure C++20 interfaces.

```mermaid
flowchart LR
    subgraph Disk["HuggingFace Checkpoint on Disk"]
        CFG["config.json"]
        TOKJ["tokenizer.json"]
        SF["*.safetensors (mmap)"]
    end

    subgraph Core["libmetal_lm_core.a (C++20)"]
        MC["ModelConfig"]
        BPE["Tokenizer + StreamDecoder"]
        SFL["SafetensorsModel (TensorView)"]
        SR["ShaderRegistry (MSL 3.2)"]
        TM["TransformerModel + KVCache + Sampler"]
        ENG["Engine + Session (LCP Prefix Reuse)"]
    end

    subgraph Bridge["Metal Bridge (metal_context.mm)"]
        MTL["Device / Buffer / CommandBuffer / ComputeEncoder"]
    end

    subgraph Surface["External Surfaces"]
        CAPI["libmetal_lm.dylib (C-ABI)"]
        CLI["metal_lm (Python ctypes + Typer)"]
        BIN["metal-lm / metal-lm-bench (C++)"]
    end

    CFG --> MC --> TM
    TOKJ --> BPE --> ENG
    SF --> SFL --> TM
    SR --> MTL
    SFL --> MTL
    TM --> MTL
    TM --> ENG
    ENG --> CAPI --> CLI
    ENG --> BIN
```

---

## 1. Zero-Copy Unified Memory Model Loading

**Files:** [include/metal_lm/config.h](../include/metal_lm/config.h), [include/metal_lm/tensor.h](../include/metal_lm/tensor.h), [include/metal_lm/safetensors.h](../include/metal_lm/safetensors.h), [src/loader/model_config.cpp](../src/loader/model_config.cpp), [src/loader/safetensors.cpp](../src/loader/safetensors.cpp)

On Apple Silicon, CPU and GPU share the same physical DRAM pool. Instead of allocating a second copy of multi-gigabyte weights, `SafetensorsModel` maps `.safetensors` files directly into virtual memory and hands the page-aligned mapping to Metal with zero copies:

1. **Shard Discovery (`SafetensorsModel::load_from_dir`)**
   - Checks `model.safetensors.index.json` first, deduplicating shard filenames from `weight_map`.
   - Falls back to `model.safetensors`, then to all `*.safetensors` files in sorted alphabetical order.
2. **Page-Aligned `mmap` + `wrap_nocopy` (`SafetensorsModel::load_shard`)**
   - Opens the shard read-only, queries `fstat` for `file_size`, and rounds up to a multiple of `device.info().page_size` (16,384 bytes on Apple Silicon):
     ```cpp
     const size_t mapped_len = align_up(file_size, page_size);
     void* mapped = ::mmap(nullptr, mapped_len, PROT_READ, MAP_PRIVATE, fd, 0);
     ::madvise(mapped, file_size, MADV_WILLNEED);
     ```
   - Wraps the mapping directly into an `MTLBuffer` via `Device::wrap_nocopy`, which calls `newBufferWithBytesNoCopy:length:options:MTLResourceStorageModeShared deallocator:`. The Objective-C deallocator block invokes `::munmap(mapped, mapped_len)` automatically when the last Metal reference to the buffer is released.
3. **Header Parsing & `TensorView` Construction**
   - Reads the 8-byte little-endian header length at offset `0`, computes `data_offset = 8 + header_len`, and parses the JSON header in-place using vendored C99 `yyjson`.
   - Each tensor entry becomes a lightweight, non-owning `TensorView` storing `{const metal::Buffer* buffer, size_t byte_offset, size_t byte_size, DType dtype, std::vector<int64_t> shape}`, validating `byte_size == numel() * dtype_size(dtype)` and file bounds.
4. **16-Byte Alignment Fallback**
   - Metal's vectorized loads (`half4`, `bfloat4`, `float4`) require buffer offsets aligned to 4–16 bytes. Real HuggingFace safetensors files are normally 8/16-byte aligned, but arbitrary header lengths can produce unaligned `data_offset + begin_off`.
   - Whenever `tv.byte_size > 0 && (tv.byte_offset % 16) != 0`, `load_shard` allocates a `StorageMode::Shared` fallback buffer in `aligned_fallbacks_`, copies only that misaligned tensor, and rebinds `tv.buffer` with `tv.byte_offset = 0`. Aligned tensors remain 100% zero-copy.
5. **Model Configuration (`ModelConfig::load_from_file`)**
   - Parses `config.json` with `yyjson`: dimensions (`vocab_size`, `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`), `rms_norm_eps`, `rope_theta`, `rope_scaling` and `rope_parameters` (`llama3`, `linear`, `yarn`, including `beta_fast`, `beta_slow`, `mscale`, `mscale_all_dim`, `llama_4_scaling_beta`, `original_max_position_embeddings`), `tie_word_embeddings`, `attention_bias` (defaults `true` for `qwen2`), `is_causal` (`true` for decoder-only LLMs, `false` for bidirectional models such as `NemotronForDecision` / `ministral3`), `bos_token_id`, `mask_token_id`, `state_end_token_id`, and scalar or array `eos_token_id`.
   - Authoritative compute/activation precision (`F16` or `BF16`) is verified from `model.norm.weight` (always dense 1D weights, even when embeddings and projections are Q4/Q8 quantized) during `TransformerModel::init_weights()`.

---

## 2. Thin Objective-C++ ARC Metal Bridge

**Files:** [src/metal/metal_context.h](../src/metal/metal_context.h), [src/metal/metal_context.mm](../src/metal/metal_context.mm)

Only a single translation unit in the entire repository (`src/metal/metal_context.mm`) compiles as Objective-C++ (`-fobjc-arc`). Everything else — including `TransformerModel`, `KVCache`, `SafetensorsModel`, `Engine`, and all tests — is pure C++20.

### Move-Only RAII Wrapper Types

| C++20 Type | Underlying Metal Object | Key Responsibilities |
| :--- | :--- | :--- |
| `metal::Device` | `id<MTLDevice>` + `id<MTLCommandQueue>` | Queries `DeviceInfo` (name, working set, threadgroup memory, `page_size`, `hasUnifiedMemory`, Apple7 BF16 & Apple9 support); creates buffers, libraries, command buffers. |
| `metal::Buffer` | `id<MTLBuffer>` | Owns `StorageMode::Shared` (CPU+GPU pointer via `data()`) or `StorageMode::Private` (GPU-only, enables Apple Silicon lossless compression). |
| `metal::ShaderLibrary` | `id<MTLLibrary>` | Thread-safe (`std::mutex`) cache mapping kernel function names to `ComputePipeline` objects. |
| `metal::ComputePipeline` | `id<MTLComputePipelineState>` | Exposes `max_total_threads_per_threadgroup()` and `thread_execution_width()`. |
| `metal::CommandBuffer` | `id<MTLCommandBuffer>` | Opens `ComputeEncoder`, encodes `blit_copy`, commits, waits, and reports hardware GPU timing (`(GPUEndTime - GPUStartTime) * 1000.0` ms). |
| `metal::ComputeEncoder` | `id<MTLComputeCommandEncoder>` | Binds pipelines, buffers with offsets, inline constants (`set_bytes`/`set_value`), threadgroup memory, barriers, and dispatches; auto-calls `endEncoding` in destructor. |

### ARC Hygiene & Bridging

- Retained Metal handles are transferred across the C++ header boundary as opaque `void*` via `CFBridgingRetain`, borrowed with `(__bridge ...)` for calls, and released deterministically via `CFBridgingRelease` in move-only destructors.
- Every Metal factory and wait method wraps Objective-C allocations inside `@autoreleasepool { ... }` so long generation loops never accumulate autoreleased Cocoa objects.

---

## 3. Build-Time Shader Embedding & Runtime MSL Compilation

**Files:** [cmake/embed_shaders.cmake](../cmake/embed_shaders.cmake), [src/metal/shader_registry.h](../src/metal/shader_registry.h), [src/metal/shader_registry.cpp](../src/metal/shader_registry.cpp)

Standard Metal projects invoke `xcrun metal` and `xcrun metallib`, which require a full Xcode installation (~12 GB). `metal-lm` avoids that dependency entirely:

1. **Build-Time Embedding:** CMake runs `cmake/embed_shaders.cmake` whenever `common.metal`, `bench.metal`, `transformer.metal`, or `quant.metal` changes, generating `${CMAKE_CURRENT_BINARY_DIR}/generated/embedded_shaders.h` containing `constexpr std::string_view` raw string literals (`R"METAL_LM_MSL(...)METAL_LM_MSL"`) and a `find_shader()` lookup helper. The file is only rewritten if its content changed, avoiding spurious rebuilds.
2. **Runtime Compilation (`ShaderRegistry`):**
   - On first request for a shader file (e.g., `"transformer.metal"`), `ShaderRegistry::get_library` prepends `common.metal` (shared parameter structs and `<metal_stdlib>`) to the shader source and invokes `Device::compile_source(combined, /*fast_math=*/true)`.
   - On macOS 15+, `MTLCompileOptions` selects `MTLLanguageVersion3_2` and `MTLMathModeFast` (falling back to `MTLLanguageVersion3_1` and `fastMathEnabled = YES` on earlier macOS).
   - Compiled `ShaderLibrary` instances and individual `ComputePipeline` states are cached under mutexes for the lifetime of the `Engine`.

---

## 4. Native C++20 Byte-Level BPE Tokenizer

**Files:** [include/metal_lm/tokenizer.h](../include/metal_lm/tokenizer.h), [src/tokenizer/bpe.cpp](../src/tokenizer/bpe.cpp), [src/tokenizer/unicode_tables.h](../src/tokenizer/unicode_tables.h), [scripts/gen_unicode_tables.py](../scripts/gen_unicode_tables.py)

`Tokenizer` loads HuggingFace `tokenizer.json` directly with `yyjson` and reproduces HuggingFace `AutoTokenizer` output token-for-token with zero Python or Rust dependencies.

### Encoding Pipeline

```mermaid
flowchart LR
    IN["Input UTF-8 Text"] --> ADD["Split Added/Special Tokens (Longest-First + lstrip/rstrip)"]
    ADD --> NFC["Optional NFC Normalization (CoreFoundation, ASCII Fast Path)"]
    NFC --> PRE["Auto-Detected Pre-Tokenizer (cl100k/Qwen2/Llama-3 or Mistral3/Tekken)"]
    PRE --> B2U["Byte -> GPT-2 Token ID (byte_token_id_[256])"]
    B2U --> MERGE["Integer-Keyed BPE Merge Loop ((left << 32) | right)"]
    MERGE --> IDS["Token IDs (uint32_t[])"]
```

1. **Added/Special Token Splitting (O(1) First-Byte Indexed):** Added tokens from `added_tokens` are sorted longest-first and bucketed into `added_by_first_byte_[256]`, enabling fast scanning even with 1,000+ special tokens (such as Nemotron's `<SPECIAL_0>`..`<SPECIAL_999>`). `encode(text, parse_special)` finds the earliest occurrence (longest match breaks ties), honors `lstrip`/`rstrip` whitespace trimming, emits the token ID directly, and forwards non-special segments to `encode_segment()`. Passing `parse_special=false` treats all control tokens as literal text (used for untrusted-input sanitization in `metal-lm decide`).
2. **NFC Normalization:** When `normalizer.type == "NFC"` (e.g., Qwen2/2.5), non-ASCII segments are normalized via macOS `CoreFoundation` (`CFStringNormalize(..., kCFStringNormalizationFormC)`). Pure-ASCII segments bypass CoreFoundation entirely.
3. **Auto-Detected Pre-Tokenizer (`pretokenize_cl100k` & `pretokenize_tekken`):**
   - **`cl100k` / Qwen2 / Llama-3 (`pretokenize_cl100k`):** Hand-written UTF-8 codepoint state machine matching the exact 7-branch regex:
     1. English contractions: `(?i:'s|'t|'re|'ve|'m|'ll|'d)`
     2. Optional non-newline/letter/number prefix + letters: `[^\r\n\p{L}\p{N}]?\p{L}+`
     3. Numbers: `\p{N}{1,max_number_len}` (`1` for Qwen2, `3` for Llama-3, auto-detected from `tokenizer.json`)
     4. Optional space + punctuation + trailing newlines: ` ?[^\s\p{L}\p{N}]+[\r\n]*`
     5. Whitespace containing newlines: `\s*[\r\n]+`
     6. Whitespace not followed by non-whitespace: `\s+(?!\S)`
     7. Remaining single whitespace: `\s+`
   - **`Mistral3` / Tekken (`pretokenize_tekken`):** Auto-detected when the `Split` regex contains `\p{Lu}` and `\p{Ll}`. Implements exact greedy backtracking for case-splitting letter + combining mark runs (`[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+` and `U+ L*`), single digits `\p{N}`, and punctuation with trailing `[\r\n/]*`.
   - Unicode categories (`\p{L}`, `\p{N}`, `\s`, plus Tekken upper/lower+mark sets) use ASCII fast paths plus binary search over `constexpr` `UnicodeRange` tables in `unicode_tables.h` generated by `scripts/gen_unicode_tables.py` using Python's `regex` engine.
4. **Integer-Keyed BPE Merge Loop (`bpe_encode_chunk`):**
   - Each byte maps directly to its single-byte vocab token ID via `byte_token_id_[256]`.
   - Merge rules (supporting both `"a b"` string and `["a", "b"]` array formats in `tokenizer.json`) are pre-indexed into `unordered_map<uint64_t, MergeResult>` keyed by `(uint64_t(left_id) << 32) | right_id` → `{rank, merged_id}`.
   - The inner loop performs pure integer lookups with zero string allocations, merging all non-overlapping left-to-right occurrences of the lowest-rank pair per pass.
5. **Streaming UTF-8 Decoding (`Tokenizer::StreamDecoder`):**
   - Multi-byte characters (CJK, emoji, accented text) often span multiple BPE byte tokens. `StreamDecoder::push(token_id)` decodes each token through the inverse `cp_to_byte_[512]` table, checks `incomplete_utf8_tail_len()`, holds any trailing incomplete UTF-8 bytes in `pending_`, and emits only valid complete UTF-8 chunks. `flush()` releases any remainder at end of generation.

---

## 5. Transformer Execution Graph, KV Cache & Sampler

**Files:** [include/metal_lm/model.h](../include/metal_lm/model.h), [include/metal_lm/sampler.h](../include/metal_lm/sampler.h), [src/model/kv_cache.cpp](../src/model/kv_cache.cpp), [src/model/transformer.cpp](../src/model/transformer.cpp), [src/model/sampler.cpp](../src/model/sampler.cpp)

### Memory Layouts & `StorageMode::Private`

- **KV Cache (`KVCache`):** Pre-allocates two `StorageMode::Private` buffers per layer (`K[layer]` and `V[layer]`) in **head-major layout**:
  ```text
  [num_kv_heads, max_seq_len, head_dim]   (in model dtype: F16 or BF16)
  ```
  Head-major layout makes every attention head's sequential scan over `s = 0 .. kv_len - 1` contiguous in memory, maximizing cache-line utilization and enabling Apple Silicon lossless compression on private buffers.
- **Activation Scratchpad (`TransformerModel::Scratchpad`):** Lazily grown up to `kPrefillChunkSize = 512` tokens for causal models (or full input length `T` for bidirectional models). All activation buffers (`x`, `h`, `q`, `k`, `v`, `attn_out`, `proj_out`, `gate`, `up`) are `StorageMode::Private`. Only `token_ids` (input `uint32_t[]`) and `logits_buf_` (output FP32 `[vocab_size]`) are `StorageMode::Shared` so the CPU can write token IDs and read logits without blit copies.
- **RoPE Inverse Frequencies & Scaling (`inv_freq_buf_`, `rope_mscale_`):** Precomputed once at load time in FP64 and stored in FP32, supporting standard RoPE (`1 / theta^(2i/D)`), linear scaling, Llama-3 smooth wavelength scaling, and exact HuggingFace **YaRN** (`beta_fast`, `beta_slow`, `mscale`/`mscale_all_dim`) plus **Llama-4 position-dependent query scaling** (`llama_4_scaling_beta`, `original_max_position_embeddings`) fused into `rope_kv_append`.

### Single-Command-Buffer Forward Pass (Causal & Bidirectional)

`TransformerModel::forward()` splits causal prompts longer than `kPrefillChunkSize = 512` into chunks and executes each chunk (`forward_chunk`) inside a **single `MTLCommandBuffer` and a single serial `MTLComputeCommandEncoder`**. When `config_.is_causal == false` (bidirectional models such as `NemotronForDecision`), the full sequence executes in a single unchunked pass with `AttentionParams.is_causal = 0`, giving every token full visibility across `0 .. T - 1` before projecting the final readout position (e.g., `<SPECIAL_100>`) through `lm_head` to FP32 `logits()`.

```mermaid
flowchart TD
    EMB["1. embedding: token_ids -> x (T x H)"] --> L0
    subgraph LAYER["Per Layer l = 0 .. L-1"]
        L0{"l == 0?"}
        L0 -->|Yes| RN0["rmsnorm(x) -> h"]
        L0 -->|No| ARN0["add_rmsnorm(x += proj_out) -> h"]
        RN0 --> QKV
        ARN0 --> QKV
        QKV{"T == 1 (Decode)?"}
        QKV -->|Yes| QKV1["qkv_gemv (fused Q, K, V)"]
        QKV -->|No| QKVM["3x linear_gemm (32x32x32 simdgroup_matrix)"]
        QKV1 --> ROPE["rope_kv_append (Q in-place, K/V -> KVCache)"]
        QKVM --> ROPE
        ROPE --> ATTN["attention (Zero-Spill FlashDecoding GQA)"]
        ATTN --> OPROJ["o_proj (linear_gemv or linear_gemm) -> proj_out"]
        OPROJ --> ARN1["add_rmsnorm(x += proj_out) -> h"]
        ARN1 --> MLP{"T == 1 (Decode)?"}
        MLP -->|Yes| MLP1["gate_up_swiglu_gemv (fused gate+up+SwiGLU) -> gate"]
        MLP -->|No| MLPM["2x linear_gemm + swiglu -> gate"]
        MLP1 --> DOWN["down_proj (linear_gemv or linear_gemm) -> proj_out"]
        MLPM --> DOWN
    end
    DOWN --> FINAL["Final add_rmsnorm (last token row only) -> h[0]"]
    FINAL --> LMH["lm_head (linear_gemv_f32) -> logits_buf_ (FP32 Shared)"]
```

- **Fused Cross-Layer Residuals:** Layer `l`'s MLP `down_proj` output stays in `proj_out` and is fused into Layer `l+1`'s `input_layernorm` via `add_rmsnorm` (and into `final_norm_` after layer `L-1`), eliminating standalone residual-add kernel launches across the entire network.
- **No Redundant Barriers:** Because `MTLComputeCommandEncoder` uses default serial dispatch type, Metal automatically tracks read-after-write buffer hazards between consecutive dispatches without needing `memoryBarrierWithScope:` (which would force expensive GPU-wide cache flushes).
- **Last-Token Logits Only:** During prefill, `final_norm_` and `lm_head_` execute only on row `T - 1` (`compute_logits == true` on the final chunk), avoiding `T × vocab_size` wasted projection work.
- **Per-Stage Profiling (`profile_forward`):** Submits one command buffer per stage to break down GPU time across `embedding`, `rmsnorm`, `qkv_proj`, `rope_kv`, `attention`, `o_proj`, `residual_add`, `mlp_gate_up`, `swiglu`, `mlp_down`, and `lm_head`.

### CPU Sampler (`Sampler::sample`)

Operates directly on the shared FP32 `logits()` span:
1. **Greedy Fast Path:** If `(temperature <= 0 || top_k == 1)` and `repeat_penalty == 1.0`, runs a single linear scan argmax with zero copies or allocations.
2. **Repetition Penalty:** Applies HuggingFace-style multiplicative/divisive scaling (`val /= p` if `val > 0`, `val *= p` otherwise) over the trailing `repeat_last_n` tokens.
3. **Top-K → Temperature Softmax → Top-P (Nucleus):** Partial-sorts the top `k` candidates with `std::nth_element`, sorts them descending, computes numerically stable softmax with `1 / temperature`, truncates at cumulative probability `top_p`, and draws from `std::mt19937_64`.

---

## 6. Stateful `Session`: Automatic KV-Cache Prefix Reuse, Stops & Cancellation

**Files:** [include/metal_lm/engine.h](../include/metal_lm/engine.h), [src/model/engine.cpp](../src/model/engine.cpp)

`Engine` owns the immutable runtime (`Device`, `ShaderRegistry`, `Tokenizer`, `TransformerModel`, `EngineInfo` including auto-detected `ChatTemplate`: `ChatML`, `Llama3`, `Mistral`, or `Raw`). `Session` owns a mutable `KVCache` and a `std::vector<uint32_t> cached_tokens_` history.

### LCP Prefix-Reuse Invariant

`Session` maintains the invariant:

```text
cached_tokens_.size() == kv_.seq_len()
```

Every time `Session::generate()` or `Session::generate_tokens()` is called with `prompt_tokens`:

1. For causal models, computes the **Longest Common Prefix (`lcp`)** between `cached_tokens_` and `prompt_tokens`. (For bidirectional models where `is_causal == false`, `lcp` is forced to `0` since earlier tokens attend to later tokens.)
2. **Fresh-Logits Rule:** If `lcp == prompt_tokens.size() && lcp > 0`, decrements `lcp` by 1 so at least one suffix token is always evaluated through `forward()`, ensuring `model.logits()` is fresh.
3. Truncates the KV cache logically (`kv_.truncate(lcp)`, O(1) cursor update) and resizes `cached_tokens_.resize(lcp)`.
4. Prefills only the uncached suffix `prompt_tokens.subspan(lcp)` and appends it to `cached_tokens_`.
5. During autoregressive decode, each generated non-EOS token is fed back via `forward_token()` and pushed onto `cached_tokens_`, keeping the KV cache synced with the full assistant reply. When the next chat turn formats `[system, user_1, assistant_1, user_2]`, `lcp` matches all of Turn 1's prompt + generated tokens automatically — achieving **1.0000000** logits cosine similarity versus a fresh single-shot prefill.

### Single-Pass Decision Scoring & Live Metal Telemetry

- **Decision Scoring (`Session::score_candidates`):** Resets the KV cache, runs a single forward pass on `token_ids`, and extracts FP32 logits at the final readout token for a requested list of `candidate_token_ids`. Used by `metal-lm decide` ([python/metal_lm/decision.py](../python/metal_lm/decision.py)) to evaluate `choice`, `noul` (boolean), and `score` questions in the System One schema with zero autoregressive decode overhead.
- **Live Telemetry (`TelemetrySnapshot` / `TelemetryCallback`):** Emitted after prefill and on every decode step, reporting rolling `tok/s`, GPU `min/p50/p90` latency, effective DRAM bandwidth (`GB/s`), KV utilization, live `[MTLDevice currentAllocatedSize]`, recommended working-set budget, and macOS Mach `task_vm_info.phys_footprint`. Consumed by the Textual TUI (`metal-lm tui`) and optional `--telemetry-log` JSONL recorder.

### Stop-Sequence Lookback Buffering & Cancellation

- When `options.stop_sequences` is non-empty, `Session` accumulates decoded UTF-8 pieces into `pending_out`.
  - If any stop sequence appears at `earliest`, only `pending_out.substr(0, earliest)` is emitted to `on_token`, `StopReason::StopSequence` is recorded, and the stop text itself never leaks into output.
  - Otherwise, `longest_partial_stop_suffix()` computes the longest suffix of `pending_out` that is a prefix of any stop sequence and holds only those bytes until the next token resolves whether a match completes.
- **Cancellation:** `on_token` returns `bool` (`false` cancels immediately, setting `StopReason::Cancelled`). In Python (`metal_lm.native`), `Session.generate` installs a temporary `SIGINT` handler during native execution so pressing `Ctrl+C` cleanly returns `0` from the C callback and exits generation without killing the chat REPL or corrupting the session.

---

## 7. Layered API Boundary

**Files:** [include/metal_lm/c_api.h](../include/metal_lm/c_api.h), [src/api/c_api.cpp](../src/api/c_api.cpp), [python/metal_lm/native.py](../python/metal_lm/native.py), [python/metal_lm/cli.py](../python/metal_lm/cli.py)

```text
metal_lm (Typer/Rich CLI + Python dataclasses)
    │  ctypes FFI + SIGINT cancellation
    ▼
libmetal_lm.dylib (src/api/c_api.cpp, CXX_VISIBILITY_PRESET hidden)
    │  Opaque handles (MetalLMEngine*, MetalLMSession*), METAL_LM_API exports,
    │  C++ exceptions caught at boundary -> thread_local metal_lm_last_error()
    ▼
libmetal_lm_core.a (C++20 static library)
```

- **ABI Stability & Encapsulation:** `metal_lm_shared` compiles with `-fvisibility=hidden`; only functions marked `METAL_LM_API` (`__attribute__((visibility("default")))`) are exported. No C++ types, STL containers, or exceptions cross the ABI boundary.
- **`scikit-build-core` Wheel Packaging & `$HOME` Model Store:** `pyproject.toml` uses `scikit-build-core` (`build.targets = ["metal_lm_shared"]`, `wheel.py-api = "py3"`) to compile and bundle `libmetal_lm.dylib` directly inside the `metal_lm` wheel (`~291 KB` `py3-none-macosx_*_arm64.whl`), enabling standalone execution via `uvx --from ... metal-lm` or `uv tool install`. Models default to `~/.metal-lm/models` (overridable via `METAL_LM_MODELS_DIR` or `METAL_LM_HOME`), and `python/metal_lm/native.py` loads `libmetal_lm.dylib` via stdlib `ctypes` with zero Cython/pybind11 dependency.

---

## 8. MLX-Compatible Affine Group Quantization & Native Quantizer

**Files:** [include/metal_lm/config.h](../include/metal_lm/config.h), [include/metal_lm/quantizer.h](../include/metal_lm/quantizer.h), [src/loader/quantizer.cpp](../src/loader/quantizer.cpp), [src/kernels/quant.metal](../src/kernels/quant.metal), [src/model/transformer.cpp](../src/model/transformer.cpp)

- **Format & Dynamic Mixed-Precision Dispatch:** `ModelConfig` parses optional `"quantization"` (or `"quantization_config"`) metadata (`bits` ∈ `{4, 8}`, `group_size` ∈ `{32, 64, 128}`) from `config.json`. At load time, `TransformerModel` wraps each projection in `QuantLinearWeight` and detects quantization dynamically per tensor by checking whether `U32` `<proj>.weight` is paired with `<proj>.scales` and `<proj>.biases`. Unquantized norms, attention biases, or mixed-precision layers (such as `--no-quantize-embeddings`) dispatch transparently alongside quantized layers in the same forward pass.
- **Lazy Quantized Shader Compilation:** `quant.metal` is only compiled by `ShaderRegistry` when at least one quantized tensor is present, keeping dense FP16/BF16 cold-start latency unaffected.
- **Two-Pass Out-of-Core Streaming Quantizer (`metal_lm::quantize_model`):** Uses `O(largest_tensor)` RAM regardless of total model size (enabling 14B–32B+ BF16 models to be quantized on a 24 GB Mac using <300 MB RAM):
  - **Pass 1 (Header-Only Plan):** `pread`s only the JSON headers of each input shard (never touching weight pages) to compute exact output tensor shapes, byte sizes, and 16-byte-aligned output shard assignments.
  - **Pass 2 (Streaming Quantize + Evict):** `mmap`s one input shard at a time, quantizes each tensor in parallel across CPU threads into reusable scratch buffers (`scale = (w_max - w_min) / ((1 << bits) - 1)`, `bias = w_min`, packed little-endian `uint32_t`), streams directly to disk, calls `madvise(..., MADV_DONTNEED)` on finished interior pages to keep RSS flat, and emits per-tensor progress callbacks.
  - **Automatic Sharding & Metadata Preservation:** Writes single `model.safetensors` when output fits within `max_shard_bytes` (default `4 GiB`, safely below `MTLDevice::maxBufferLength`), or automatically splits into HuggingFace-standard `model-00001-of-0000N.safetensors` + `model.safetensors.index.json` when larger, while copying tokenizer files, `generation_config.json`, `decision.json`, and `decision_template.jinja`. Exposed via C++ (`metal_lm::quantize_model`), C-ABI (`metal_lm_quantize_model_ex`), Python (`metal_lm.quantize_model`), and CLI (`metal-lm quantize`).
