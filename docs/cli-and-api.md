# CLI & API Reference

`metal-lm` exposes four user and developer interfaces backed by the same Metal engine:
1. **Python CLI (`uv run metal-lm`)** — Typer + Rich command-line tool and interactive chat REPL.
2. **Direct C++ Binaries** — `build/release/metal-lm` and `build/release/metal-lm-bench`.
3. **Python Library (`metal_lm`)** — Zero-compile `ctypes` wrapper around `libmetal_lm.dylib`.
4. **C++20 Static Library (`metal_lm_core`) & C-ABI (`libmetal_lm.dylib`)** — Native C++ integration and stable C FFI for Rust, Swift, C, or Go.

---

## 1. Python CLI (`uv run metal-lm`)

Implemented in [python/metal_lm/cli.py](../python/metal_lm/cli.py) and [python/metal_lm/native.py](../python/metal_lm/native.py).

### Installation (`uvx` / `uv tool` / Local Dev)

`pyproject.toml` builds a self-contained Apple Silicon wheel (`py3-none-macosx_*_arm64.whl`) via `scikit-build-core` that compiles and embeds `libmetal_lm.dylib` directly inside the package:

```bash
# Run ephemerally from any directory
uvx --from /path/to/metal-lm metal-lm models
uvx --from /path/to/metal-lm metal-lm tui Qwen2.5-7B-Instruct-4bit

# Or install globally once
uv tool install /path/to/metal-lm
metal-lm --help

# Or build a distributable wheel (dist/metal_lm-0.1.0-py3-none-macosx_*_arm64.whl)
uv build --wheel
```

### Library Discovery (`METAL_LM_LIB_PATH`) & Model Store (`~/.metal-lm/models`)

When packaged with `scikit-build-core` (`uvx --from . metal-lm`, `uv tool install .`, or `uv build`), `libmetal_lm.dylib` is compiled and bundled directly inside the `metal_lm` wheel. `metal_lm.native` locates `libmetal_lm.dylib` in this order:
1. `METAL_LM_LIB_PATH` environment variable (if set; raises `MetalLMError` if missing).
2. In-tree CMake build (`<repo_root>/build/{release,debug}/libmetal_lm.dylib`) when running inside a source checkout.
3. Bundled wheel / package location (`metal_lm/libmetal_lm.dylib`).
4. `<cwd>/build/{release,debug}/libmetal_lm.dylib`.

Models default to **`~/.metal-lm/models`** (override with `METAL_LM_MODELS_DIR` or `METAL_LM_HOME`). Every subcommand accepts either a short model name in `~/.metal-lm/models` (e.g., `Qwen2.5-7B-Instruct-4bit`) or an explicit directory path (`./models/...`, `/abs/path/...`).

```bash
export METAL_LM_LIB_PATH=/custom/path/to/libmetal_lm.dylib
export METAL_LM_MODELS_DIR=/Volumes/SSD/metal-lm-models
```

### `metal-lm info`

Inspects a HuggingFace model directory, prints Apple Silicon device info, architecture, GQA ratio, vocab/context size, `mmap` weight size, and zero-copy load latency.

```bash
uv run metal-lm info models/Qwen2.5-0.5B-Instruct
```

### `metal-lm run`

Single-shot streaming inference. Accepts `--prompt`/`-p` or reads from piped `stdin`. Streams tokens to `stdout` and prints performance stats to `stderr` (unless `--no-stats` is passed). Press `Ctrl+C` to cancel generation cleanly.

```bash
uv run metal-lm run models/Qwen2.5-0.5B-Instruct \
  -p "Explain unified memory in one paragraph." \
  --max-tokens 128 --temp 0.0

# Pipe prompt via stdin cleanly (stats suppressed)
echo "Summarize why GQA shrinks KV cache." | \
  uv run metal-lm run models/Qwen2.5-0.5B-Instruct -n 96 --no-stats
```

| Option | Short | Default | Description |
| :--- | :---: | :--- | :--- |
| `MODEL` | — | *(required)* | Path to HuggingFace model directory |
| `--prompt` | `-p` | `None` | Prompt text (reads from `stdin` if omitted and not a TTY) |
| `--system` | `-s` | `"You are a helpful assistant."` | System prompt (ignored when `--raw` is set) |
| `--raw` | — | `False` | Pass prompt verbatim without applying chat template |
| `--max-tokens` | `-n` | `256` | Maximum tokens to generate |
| `--max-ctx` | — | `4096` | KV cache maximum context length |
| `--temp` | — | `0.0` | Sampling temperature (`0.0` = greedy argmax) |
| `--top-k` | — | `40` | Top-K cutoff (`0` = disabled) |
| `--top-p` | — | `0.95` | Top-P nucleus probability threshold |
| `--min-p` | — | `0.0` | Min-P probability cutoff (`0.0` = disabled) |
| `--repeat-penalty` | — | `1.0` | Repetition penalty (`1.0` = disabled) |
| `--seed` | — | `42` | PRNG seed |
| `--stop` | — | `None` | Stop sequence (repeatable, e.g. `--stop "###" --stop "\n\n"`) |
| `--no-stats` | — | `False` | Suppress `stderr` model header and timing summary |
| `--telemetry-log` | — | `None` | Write per-token telemetry events to JSONL file |

### `metal-lm chat`

Interactive multi-turn chat REPL with **automatic KV-cache prefix reuse** across turns, per-turn PRNG seed advancement (`seed + total_turns`), `Ctrl+C` reply cancellation (cancels only the active reply without exiting the REPL), and scripted non-TTY stdin support.

```bash
uv run metal-lm chat models/Qwen2.5-0.5B-Instruct --temp 0.7 --max-tokens 512
```

| Option | Short | Default | Description |
| :--- | :---: | :--- | :--- |
| `MODEL` | — | *(required)* | Path to HuggingFace model directory |
| `--system` | `-s` | `"You are a helpful assistant."` | Initial system prompt |
| `--max-tokens` | `-n` | `512` | Maximum tokens per assistant reply |
| `--max-ctx` | — | `4096` | KV cache maximum context length |
| `--temp` | — | `0.7` | Sampling temperature (`0.0` = greedy) |
| `--top-k` | — | `40` | Top-K sampling cutoff |
| `--top-p` | — | `0.9` | Top-P nucleus threshold |
| `--min-p` | — | `0.0` | Min-P probability cutoff (`0.0` = disabled) |
| `--repeat-penalty` | — | `1.05` | Repetition penalty |
| `--seed` | — | `42` | Base PRNG seed (incremented per turn) |
| `--telemetry-log` | — | `None` | Write per-token telemetry events to JSONL file |

#### REPL Slash Commands

| Command | Action |
| :--- | :--- |
| `/help` | List all available slash commands |
| `/reset` | Clear conversation history and reset the GPU KV cache |
| `/stats` | Print turn count, KV cache utilization (`kv_used/max_ctx`), cumulative prefix-reuse hit rate, and last-turn throughput |
| `/system <prompt>` | Update the system prompt and reset history + KV cache |
| `/temp <float>` | Update sampling temperature (`0` = greedy) |
| `/max-tokens <n>` | Update max tokens per reply |
| `/top-p <float>` | Update Top-P nucleus threshold |
| `/min-p <float>` | Update Min-P probability cutoff (`0` = disabled) |
| `/top-k <n>` | Update Top-K cutoff |
| `/quit` (`/exit`, `/q`) | Exit the chat REPL |

### `metal-lm tui`

Full-screen Textual terminal UI pairing a multi-turn streaming chat transcript with a **live Apple Silicon Metal telemetry sidebar**:
- **Throughput & GPU Latency**: instantaneous/average/peak `tok/s`, GPU `ms/tok` (`last / min / p50 / p90`), effective DRAM bandwidth (`GB/s`), and real-time `tok/s` & GPU latency sparklines.
- **Prefill & KV Cache**: `TTFT`, prefill `tok/s`, prefix-reuse hit rate `%`, and KV utilization progress bar (`used / max_ctx`).
- **Unified Memory**: `Weights (mmap)`, `KV Cache (Private)`, live `[MTLDevice currentAllocatedSize]` vs. working-set budget, and macOS Mach `phys_footprint` RSS.
- **Controls**: `Esc` cancels active generation, `Ctrl+L` resets KV cache, `Ctrl+T` toggles the telemetry pane, `Ctrl+S` exports JSONL telemetry, `Ctrl+Q` quits.

```bash
uv run metal-lm tui models/Qwen2.5-0.5B-Instruct --telemetry-log telemetry.jsonl
```

Both `metal-lm run` and `metal-lm chat` also accept `--telemetry-log <path.jsonl>` to record per-token telemetry events to JSONL.

### `metal-lm bench`

Runs warmup, multi-length prefill (`--pp`), and sustained + peak-burst decode (`--tg`) benchmarks in a formatted Rich table.

```bash
uv run metal-lm bench models/Qwen2.5-0.5B-Instruct --pp 32,128,512 --tg 64 --max-ctx 2048
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `MODEL` | *(required)* | Path to HuggingFace model directory |
| `--pp` | `"32,128,512"` | Comma-separated prefill prompt lengths |
| `--tg` | `64` | Number of decode tokens to generate |
| `--max-ctx` | `2048` | KV cache max context length |

### `metal-lm quantize`

Quantizes any local BF16/FP16 HuggingFace safetensors model directory into MLX-compatible affine group-quantized `.safetensors` using the native multi-threaded C++ quantizer (`~240 ms` for Qwen2.5-0.5B Q4 on M4).

```bash
# Quantize to 4-bit (group_size=64, ~3.55x smaller)
uv run metal-lm quantize models/Qwen2.5-0.5B-Instruct models/Qwen2.5-0.5B-Q4 \
  --bits 4 --group-size 64

# Quantize to 8-bit keeping embeddings in native BF16
uv run metal-lm quantize models/Qwen2.5-0.5B-Instruct models/Qwen2.5-0.5B-Q8 \
  --bits 8 --group-size 64 --no-quantize-embeddings
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `INPUT_DIR` | *(required)* | Source FP16/BF16 HuggingFace model directory |
| `OUTPUT_DIR` | *(required)* | Destination directory for quantized `model.safetensors`, updated `config.json`, and tokenizer files |
| `--bits` | `4` | Quantization bit width (`4` or `8`) |
| `--group-size` | `64` | Elements per affine quantization group (`32`, `64`, or `128`) |
| `--quantize-embeddings` / `--no-quantize-embeddings` | `True` | Whether to quantize `embed_tokens` / `lm_head` in addition to layer linear projections |
| `--max-shard-gb` | `4.0` | Maximum output shard size in GiB before automatically writing sharded `model-00001-of-0000N.safetensors` + `model.safetensors.index.json` |

### `metal-lm serve`

Starts a local **OpenAI-compatible HTTP / SSE server** ([python/metal_lm/server.py](../python/metal_lm/server.py), [python/metal_lm/tools.py](../python/metal_lm/tools.py)) designed for coding-agent harnesses like **`pi`**, Aider, OpenCode, Continue, Cline, or standard OpenAI Python/TypeScript SDKs.

Key features:
- **Prefix-Routed Multi-Slot KV Cache (`--kv-slots`):** Keeps one or more persistent `Session`s across requests and automatically routes incoming prompts to the slot with the longest matching prefix, reporting `usage.prompt_tokens_details.cached_tokens` without thrashing concurrent agents.
- **Tool / Function Calling (`<think>`-Safe):** Formats OpenAI `tools`, `tool_choice`, `assistant.tool_calls`, and `role: "tool"` messages into native ChatML/Qwen2.5/Qwen3 (`<tools>`, `<tool_call>`, `<tool_response>`), Llama-3, or Mistral (`[AVAILABLE_TOOLS]`, `[TOOL_CALLS]`, `[TOOL_RESULTS]`) formats, incrementally parsing streamed tool calls while shielding `<think>...</think>` reasoning blocks.
- **Cooperative Disconnect Cancellation & Backpressure:** Detects HTTP client disconnect both in queue and mid-stream, immediately cancelling multi-chunk prefill or decode via `metal_lm_session_cancel`, and enforces `--max-queue` with HTTP `503` + `Retry-After`.
- **Production Observability & Decision Serving:** Exposes `GET /metrics` (Prometheus text format), `GET /v1/telemetry`, `GET /v1/models/{id}`, `POST /v1/decisions` (single-pass bidirectional decision scoring), `X-Request-Id` correlation, constant-time Bearer auth (`--api-key` / `METAL_LM_API_KEY`), and proper HTTP `400` `context_length_exceeded` errors.

```bash
# Serve a 4-bit coding model locally on port 8080 with 16k context & 2 KV slots
metal-lm serve Qwen2.5-Coder-7B-Instruct-4bit --port 8080 --max-ctx 16384 --kv-slots 2

# Production auth via env var, restricted CORS, and JSONL telemetry
METAL_LM_API_KEY=my-secret metal-lm serve Qwen2.5-Coder-7B-Instruct-4bit \
  --cors-origin http://localhost:3000 --telemetry-log serve.jsonl
```

| Option | Short | Default | Description |
| :--- | :---: | :--- | :--- |
| `MODEL` | — | *(required)* | Model name in `~/.metal-lm/models` or path to directory |
| `--host` | `-H` | `127.0.0.1` | Bind address (local loopback by default; warns if non-loopback without auth) |
| `--port` | `-p` | `8080` | Listening TCP port |
| `--max-ctx` | — | `16384` | Persistent KV cache maximum context length per slot |
| `--max-tokens` | `-n` | `2048` | Default `max_tokens` when omitted by the client |
| `--kv-slots` | — | `1` | Number of prefix-routed persistent KV cache slots |
| `--max-queue` | — | `32` | Max queued requests before returning HTTP `503` (`server_overloaded`) |
| `--served-model-name` | — | `<folder name>` | Model ID advertised on `GET /v1/models` |
| `--api-key` | — | `$METAL_LM_API_KEY` | Optional Bearer token enforced on `/v1/*` and `/metrics` |
| `--cors-origin` | — | `*` | Allowed CORS origin (repeatable) |
| `--telemetry-log` | — | `None` | Write per-token telemetry events to JSONL file |
| `--log-level` | — | `info` | Uvicorn log level (`info`, `warning`, `error`) |

#### HTTP Endpoints

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Readiness, loaded model ID, Apple Silicon device, `kv_slots`, queue depth, and uptime |
| `GET /metrics` | Prometheus text exposition metrics (requests, tokens, KV usage, Metal & RSS bytes) |
| `GET /v1/models` | OpenAI `ModelList` advertising the loaded model and context window |
| `GET /v1/models/{id}` | Retrieve single OpenAI `Model` object (`404` if unknown) |
| `POST /v1/chat/completions` | OpenAI Chat Completions (`stream`, `tools`, `tool_choice`, `min_p`, `stream_options.include_usage`, `cached_tokens`) |
| `POST /v1/completions` | OpenAI legacy raw text completions (`stream`, `min_p`, `stream_options.include_usage`) |
| `POST /v1/decisions` | Single-pass bidirectional decision scoring (`{state, questions, temperature?}`) |
| `GET /v1/telemetry` | Live Metal GPU allocation, Mach `phys_footprint`, KV utilization, and latency stats |

#### Connecting `pi` (`~/.pi/agent/models.json`)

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

#### Quick `curl` Smoke Test

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen2.5-Coder-7B-Instruct-4bit",
    "messages": [{"role": "user", "content": "Say hello in one sentence."}],
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

### `metal-lm decide`

Single-pass bidirectional decision scoring for `NemotronForDecision` (and compatible `ministral3` / bidirectional checkpoints). Supports System One JSON requests (`--request <file.json>`) or inline `--state` + `--question` flags for boolean (`noul`), multi-class (`choice`), and ordered (`score`) evaluations, using the native C++ Tekken tokenizer with untrusted-input control-token sanitization.

```bash
# Inline boolean (noul) decision (resolves from ~/.metal-lm/models)
metal-lm decide NVIDIA-Nemotron-3.5-Decision-8B-BF16-Q4 \
  --state "Customer reports order #1234 was double-charged." \
  --question "Is this a billing issue?"

# Inline multi-choice routing
metal-lm decide NVIDIA-Nemotron-3.5-Decision-8B-BF16-Q4 \
  --state "App crashes with SIGSEGV on launch." \
  --question "Which team should handle this ticket?" \
  --option billing:"Invoices, refunds, payments" \
  --option engineering:"Crashes, bugs, stack traces"

# Ordered score rubric (returns expected level index)
metal-lm decide NVIDIA-Nemotron-3.5-Decision-8B-BF16-Q4 \
  --state "Production database is unreachable for all customers." \
  --question "Rate incident severity." \
  --score "Low impact" --score "Moderate impact" --score "Critical outage"

# Full System One JSON request with JSON output
metal-lm decide NVIDIA-Nemotron-3.5-Decision-8B-BF16-Q4 \
  --request request.json --json
```

| Option | Short | Default | Description |
| :--- | :---: | :--- | :--- |
| `MODEL` | — | *(required)* | Model name in `~/.metal-lm/models` or path to directory |
| `--request` | `-r` | `None` | Path to System One JSON request (`{state, questions}`), or `-` for `stdin` |
| `--state` | `-s` | `None` | Inline state / evidence text (used with `--question`) |
| `--question` | `-q` | `None` | Inline question instructions (defaults to `noul` boolean if neither `--option` nor `--score` is passed) |
| `--option` | `-o` | `None` | Choice option as `label:meaning` (repeatable; requires `>= 2`) |
| `--score` | — | `None` | Ordered score criterion description (repeatable; requires `>= 2`) |
| `--temp` | — | `decision.json` | Optional softmax calibration temperature override |
| `--max-ctx` | — | `4096` | Max sequence length for bidirectional forward pass |
| `--json` | — | `False` | Emit machine-readable JSON output |

### `metal-lm pull`

Downloads a model directly from HuggingFace Hub into `~/.metal-lm/models/<name>` (or `--out`). Fetches and validates `config.json` *before* downloading multi-GB weights so unsupported architectures fail fast unless `--force` is specified.

```bash
# Pull a ready-to-run 4-bit MLX checkpoint into ~/.metal-lm/models
metal-lm pull mlx-community/Qwen2.5-7B-Instruct-4bit

# Pull BF16 and immediately stream-quantize to Q4, deleting the BF16 source afterwards
metal-lm pull nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 --quantize 4 --drop-source
```

| Option | Short | Default | Description |
| :--- | :---: | :--- | :--- |
| `REPO` | — | *(required)* | HuggingFace repo ID (`org/model-name`) |
| `--out` | `-o` | `~/.metal-lm/models/<name>` | Destination directory |
| `--revision` | — | `None` | Optional HuggingFace branch, tag, or commit hash |
| `--token` | — | `$HF_TOKEN` | HuggingFace access token for gated repos |
| `--force` | — | `False` | Download even if architecture is unsupported by `metal-lm` |
| `--quantize` | `-q` | `None` | Immediately stream-quantize after download (`4` or `8`) |
| `--group-size` | `-g` | `64` | Group size when `--quantize` is set (`32`, `64`, `128`) |
| `--drop-source` | — | `False` | Delete the unquantized download directory after `--quantize` finishes |

### `metal-lm catalog`, `metal-lm models`, `metal-lm rm`, & `metal-lm doctor`

Discover hardware-compatible models, manage local models in `~/.metal-lm/models`, and verify Apple Silicon GPU / Metal readiness:

```bash
metal-lm catalog                       # Curated models sized for your GPU working set
metal-lm catalog --task code           # Filter by task: fast, chat, code, reasoning, moe, decision
metal-lm catalog --ctx 16384 --all     # Size KV cache for 16K ctx and show larger models too
metal-lm catalog --search qwen3        # Live HuggingFace Hub search filtered for your GPU
metal-lm catalog --ram-gb 64 --json    # Simulate another Mac's RAM / emit JSON
metal-lm doctor                        # Check GPU, working-set budget, libmetal_lm.dylib, and disk space
metal-lm doctor --json                 # Machine-readable health output
metal-lm models                        # List installed models in ~/.metal-lm/models
metal-lm models --dir ./models
metal-lm rm Qwen2.5-0.5B-Instruct --yes
```

---

## 2. Direct C++ Binaries

Built by `cmake --build --preset release -j`:

### `build/release/metal-lm` ([src/cli/main.cpp](../src/cli/main.cpp))

Direct zero-Python C++ runner linking `libmetal_lm_core.a`:

```bash
./build/release/metal-lm \
  --model models/Qwen2.5-0.5B-Instruct \
  --prompt "Explain Apple Silicon unified memory in two concise sentences." \
  --max-tokens 128 --temp 0.0
```

Flags: `--model`/`-m` *(required)*, `--prompt`/`-p`, `--system`/`-s`, `--raw`, `--max-tokens`/`-n` *(default `128`)*, `--max-ctx` *(default `4096`)*, `--temp` *(default `0.0`)*, `--top-k` *(default `40`)*, `--top-p` *(default `0.95`)*, `--min-p` *(default `0.0`)*, `--repeat-penalty` *(default `1.0`)*, `--stop` *(repeatable)*, `--seed` *(default `42`)*, `--help`/`-h`.

### `build/release/metal-lm-bench` ([src/cli/bench.cpp](../src/cli/bench.cpp))

Runs Phase 0 streaming memory & GEMV microbenchmarks plus end-to-end Transformer prefill/decode benchmarks and optional per-operator GPU profiling:

```bash
# Full microbenchmarks + E2E (auto-detects models/Qwen2.5-0.5B-Instruct if present)
./build/release/metal-lm-bench

# E2E only with per-operator GPU profiler breakdown (pp128 & decode @ ctx=128)
./build/release/metal-lm-bench --model models/Qwen2.5-0.5B-Instruct --e2e-only --profile --tg 128
```

Flags: `--model`/`-m <dir>`, `--e2e-only` (skip `memcpy_uint4` & GEMV microbenchmarks), `--profile` (run `profile_forward` breakdown and print first/last 8 token GPU times), `--tg <N>` *(default `128`)*.

---

## 3. Python Library API (`metal_lm`)

Exported from [python/metal_lm/__init__.py](../python/metal_lm/__init__.py):
- **Core Runtime:** `Engine`, `Session`, `EngineInfo`, `DeviceInfo`, `ChatMessage`, `GenOptions`, `GenStats`, `BenchResult`, `QuantizeResult`, `get_device_info`, `find_library_path`, `quantize_model`, `MetalLMError`
- **Telemetry:** `TelemetrySnapshot`, `TelemetryRecorder`
- **OpenAI Server & Tool Calling:** `create_app`, `format_openai_messages`, `ToolCallStreamParser`, `ParsedToolCall`
- **Decision Scoring:** `DecisionConfig`, `PreparedQuestion`, `QuestionResult`, `prepare_decision_questions`, `evaluate_decisions`
- **Hub & Model Store:** `get_models_dir`, `resolve_model_path`, `resolve_output_model_path`, `pull_model`, `list_local_models`, `remove_local_model`, `check_config_compatibility`, `PullResult`, `LocalModelInfo`
- **Hardware Catalog:** `CURATED_CATALOG`, `CatalogModel`, `HardwareProfile`, `ModelRecommendation`, `VALID_TASKS`, `detect_hardware_profile`, `evaluate_catalog_model`, `recommend_models`, `search_hub_compatible_models`

```python
from metal_lm import ChatMessage, Engine, GenOptions

with Engine.load("models/Qwen2.5-0.5B-Instruct") as engine:
    print(f"Loaded on {engine.info.device_name} in {engine.info.load_ms:.1f} ms")

    with engine.create_session(max_ctx=2048) as session:
        history = [
            ChatMessage("system", "You are a concise assistant."),
            ChatMessage("user", "Remember the code word: ALBATROSS. Reply OK."),
        ]
        prompt1 = engine.format_chat(history, add_generation_prompt=True)
        opts = GenOptions(max_tokens=64, temperature=0.0, stop_sequences=["###"])

        reply1, stats1 = session.generate(
            prompt1,
            options=opts,
            on_token=lambda text, _tid: (print(text, end="", flush=True) or True),
        )
        print(f"\n[Turn 1] prefill={stats1.prefill_tokens} cached={stats1.cached_prefix_tokens}")

        # Turn 2 reuses Turn 1's entire prompt + reply from the GPU KV cache automatically
        history.append(ChatMessage("assistant", reply1))
        history.append(ChatMessage("user", "What was the code word?"))
        prompt2 = engine.format_chat(history, add_generation_prompt=True)

        reply2, stats2 = session.generate(prompt2, options=opts)
        print(f"[Turn 2] {reply2} (reused {stats2.cached_prefix_tokens}/{stats2.prompt_tokens} tok)")
```

---

## 4. C++20 Library API (`metal_lm_core`)

Public headers live under `include/metal_lm/` ([engine.h](../include/metal_lm/engine.h), [model.h](../include/metal_lm/model.h), [tokenizer.h](../include/metal_lm/tokenizer.h), [sampler.h](../include/metal_lm/sampler.h), [safetensors.h](../include/metal_lm/safetensors.h), [config.h](../include/metal_lm/config.h)). Link your CMake target against `metal_lm_core`.

```cpp
#include "metal_lm/engine.h"

#include <cstdio>
#include <string>
#include <vector>

int main() {
    auto engine = metal_lm::Engine::load("models/Qwen2.5-0.5B-Instruct");
    auto session = engine->create_session(/*max_ctx=*/4096);

    std::vector<metal_lm::ChatMessage> messages = {
        {"system", "You are a concise assistant."},
        {"user", "Explain zero-copy mmap in one sentence."},
    };
    std::string prompt = engine->format_chat(messages, /*add_generation_prompt=*/true);

    metal_lm::GenerationOptions opts;
    opts.max_tokens = 128;
    opts.sampling.temperature = 0.0f;

    auto stats = session->generate(prompt, opts, [](std::string_view chunk, uint32_t) {
        std::fwrite(chunk.data(), 1, chunk.size(), stdout);
        std::fflush(stdout);
        return true;  // return false to cancel
    });

    std::printf("\n[prefill %.1f tok/s | decode %.1f tok/s | stop=%s]\n",
                stats.prefill_tok_per_s(),
                stats.decode_tok_per_s(),
                metal_lm::stop_reason_name(stats.stop_reason));
    return 0;
}
```

---

## 5. C-ABI Reference (`include/metal_lm/c_api.h` / `libmetal_lm.dylib`)

Designed for direct FFI from **C, Rust (`bindgen`/`extern "C"`), Swift, or Go** with opaque handles (`MetalLMEngine*`, `MetalLMSession*`) and thread-local error reporting.

### Exported Functions

| Function | Signature Summary |
| :--- | :--- |
| `metal_lm_last_error` | `const char* metal_lm_last_error(void)` — thread-local last error string (empty if none) |
| `metal_lm_get_device_info` | `int metal_lm_get_device_info(MetalLMDeviceInfo* out_info)` — queries Apple Silicon Metal GPU capabilities without loading a model |
| `metal_lm_engine_load` | `MetalLMEngine* metal_lm_engine_load(const char* model_dir)` — returns `NULL` on error |
| `metal_lm_engine_free` | `void metal_lm_engine_free(MetalLMEngine* engine)` |
| `metal_lm_engine_get_info` | `int metal_lm_engine_get_info(const MetalLMEngine*, MetalLMEngineInfo*)` — returns `0` / `-1` |
| `metal_lm_engine_format_chat` | `int64_t metal_lm_engine_format_chat(..., char* out_buf, size_t out_cap)` — returns required byte length (excluding NUL) or `-1`; pass `NULL, 0` first to query size |
| `metal_lm_engine_encode` | `int64_t metal_lm_engine_encode(const MetalLMEngine*, const char* text, int32_t parse_special, uint32_t* out_ids, size_t out_cap)` — native tokenizer encoding; returns token count or `-1` |
| `metal_lm_engine_benchmark` | `int metal_lm_engine_benchmark(MetalLMEngine*, uint32_t pp, uint32_t tg, uint32_t max_ctx, MetalLMBenchResult*)` |
| `metal_lm_session_create` | `MetalLMSession* metal_lm_session_create(MetalLMEngine*, uint32_t max_ctx)` |
| `metal_lm_session_free` | `void metal_lm_session_free(MetalLMSession*)` |
| `metal_lm_session_reset` | `void metal_lm_session_reset(MetalLMSession*)` |
| `metal_lm_session_cancel` | `void metal_lm_session_cancel(MetalLMSession*)` — thread-safe cooperative cancellation for in-flight prefill/decode |
| `metal_lm_session_cached_tokens` | `uint32_t metal_lm_session_cached_tokens(const MetalLMSession*)` |
| `metal_lm_session_kv_bytes` | `uint64_t metal_lm_session_kv_bytes(const MetalLMSession*)` |
| `metal_lm_gen_options_default` | `void metal_lm_gen_options_default(MetalLMGenOptions* out_opts)` |
| `metal_lm_session_generate` | `int metal_lm_session_generate(MetalLMSession*, const char* prompt, const MetalLMGenOptions*, metal_lm_token_cb cb, void* user_data, MetalLMGenStats* out_stats)` |
| `metal_lm_session_generate_ex` | `int metal_lm_session_generate_ex(MetalLMSession*, const char* prompt, const MetalLMGenOptions*, metal_lm_token_cb cb, metal_lm_telemetry_cb tel_cb, void* user_data, MetalLMGenStats* out_stats)` |
| `metal_lm_session_score_candidates` | `int metal_lm_session_score_candidates(MetalLMSession*, const uint32_t* token_ids, size_t num_tokens, const uint32_t* candidate_ids, size_t num_candidates, float* out_scores, double* out_wall_ms, double* out_gpu_ms)` |
| `metal_lm_session_get_telemetry` | `int metal_lm_session_get_telemetry(const MetalLMSession*, MetalLMTelemetry* out_telemetry)` |
| `metal_lm_quantize_model` | `int metal_lm_quantize_model(const char* input_dir, const char* output_dir, uint32_t bits, uint32_t group_size, int32_t quantize_embeddings, MetalLMQuantizeResult* out_result)` |
| `metal_lm_quantize_model_ex` | `int metal_lm_quantize_model_ex(const char* input_dir, const char* output_dir, uint32_t bits, uint32_t group_size, int32_t quantize_embeddings, uint64_t max_shard_bytes, metal_lm_quantize_progress_cb cb, void* user_data, MetalLMQuantizeResult* out_result)` |

### Minimal C Example

```c
#include "metal_lm/c_api.h"
#include <stdio.h>
#include <stdlib.h>

static int on_token(const char* text, size_t len, uint32_t token_id, void* ud) {
    (void)token_id;
    (void)ud;
    fwrite(text, 1, len, stdout);
    fflush(stdout);
    return 1; // return 0 to cancel generation
}

int main(void) {
    MetalLMEngine* eng = metal_lm_engine_load("models/Qwen2.5-0.5B-Instruct");
    if (!eng) {
        fprintf(stderr, "Load failed: %s\n", metal_lm_last_error());
        return 1;
    }

    MetalLMChatMessage msgs[2] = {
        {"system", "Be concise."},
        {"user", "Say hello in one word."},
    };
    int64_t needed = metal_lm_engine_format_chat(eng, msgs, 2, 1, NULL, 0);
    char* prompt = malloc((size_t)needed + 1);
    metal_lm_engine_format_chat(eng, msgs, 2, 1, prompt, (size_t)needed + 1);

    MetalLMSession* sess = metal_lm_session_create(eng, 2048);
    MetalLMGenOptions opts;
    metal_lm_gen_options_default(&opts);
    opts.max_tokens = 32;

    MetalLMGenStats stats;
    if (metal_lm_session_generate(sess, prompt, &opts, on_token, NULL, &stats) != 0) {
        fprintf(stderr, "Generate failed: %s\n", metal_lm_last_error());
    }
    printf("\n[generated=%u stop=%s]\n", stats.generated_tokens, stats.stop_reason);

    free(prompt);
    metal_lm_session_free(sess);
    metal_lm_engine_free(eng);
    return 0;
}
```

Compile and link against `libmetal_lm.dylib`:

```bash
clang -Iinclude example.c -Lbuild/release -lmetal_lm -Wl,-rpath,@executable_path/build/release -o example
```
