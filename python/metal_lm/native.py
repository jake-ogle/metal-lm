"""ctypes wrapper around libmetal_lm.dylib (C-ABI for the C++20/Metal metal-lm engine)."""

from __future__ import annotations

import ctypes
import os
import signal
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence


class MetalLMError(RuntimeError):
    """Raised when the native metal-lm engine reports an error."""


# ============================================================================
# C Struct Mirrors (must match include/metal_lm/c_api.h)
# ============================================================================


class _CMetalLMEngineInfo(ctypes.Structure):
    _fields_ = [
        ("device_name", ctypes.c_char * 128),
        ("model_type", ctypes.c_char * 64),
        ("architecture", ctypes.c_char * 64),
        ("dtype", ctypes.c_char * 32),
        ("chat_template", ctypes.c_char * 32),
        ("vocab_size", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("intermediate_size", ctypes.c_uint32),
        ("num_hidden_layers", ctypes.c_uint32),
        ("num_attention_heads", ctypes.c_uint32),
        ("num_key_value_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("max_position_embeddings", ctypes.c_uint32),
        ("quant_bits", ctypes.c_uint32),
        ("quant_group_size", ctypes.c_uint32),
        ("weight_bytes", ctypes.c_uint64),
        ("load_ms", ctypes.c_double),
        ("is_causal", ctypes.c_uint32),
    ]


class _CMetalLMQuantizeResult(ctypes.Structure):
    _fields_ = [
        ("num_tensors_total", ctypes.c_uint64),
        ("num_tensors_quantized", ctypes.c_uint64),
        ("num_output_shards", ctypes.c_uint64),
        ("input_bytes", ctypes.c_uint64),
        ("output_bytes", ctypes.c_uint64),
        ("elapsed_ms", ctypes.c_double),
    ]


class _CMetalLMChatMessage(ctypes.Structure):
    _fields_ = [
        ("role", ctypes.c_char_p),
        ("content", ctypes.c_char_p),
    ]


class _CMetalLMGenOptions(ctypes.Structure):
    _fields_ = [
        ("max_tokens", ctypes.c_uint32),
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_uint32),
        ("top_p", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("repeat_last_n", ctypes.c_uint32),
        ("seed", ctypes.c_uint64),
        ("skip_special_tokens", ctypes.c_int32),
        ("stop_sequences", ctypes.POINTER(ctypes.c_char_p)),
        ("num_stop_sequences", ctypes.c_size_t),
    ]


class _CMetalLMGenStats(ctypes.Structure):
    _fields_ = [
        ("prompt_tokens", ctypes.c_uint32),
        ("cached_prefix_tokens", ctypes.c_uint32),
        ("prefill_tokens", ctypes.c_uint32),
        ("generated_tokens", ctypes.c_uint32),
        ("prefill_ms", ctypes.c_double),
        ("prefill_gpu_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("decode_gpu_ms", ctypes.c_double),
        ("ttft_ms", ctypes.c_double),
        ("stop_reason", ctypes.c_char * 32),
    ]


class _CMetalLMBenchResult(ctypes.Structure):
    _fields_ = [
        ("pp_tokens", ctypes.c_uint32),
        ("tg_tokens", ctypes.c_uint32),
        ("pp_wall_ms", ctypes.c_double),
        ("pp_gpu_ms", ctypes.c_double),
        ("pp_tok_per_s", ctypes.c_double),
        ("tg_wall_ms", ctypes.c_double),
        ("tg_gpu_min_ms", ctypes.c_double),
        ("tg_gpu_p50_ms", ctypes.c_double),
        ("tg_gpu_p90_ms", ctypes.c_double),
        ("tg_tok_per_s", ctypes.c_double),
        ("tg_peak_tok_per_s", ctypes.c_double),
        ("tg_eff_gbps_p50", ctypes.c_double),
        ("tg_eff_gbps_peak", ctypes.c_double),
    ]


class _CMetalLMTelemetry(ctypes.Structure):
    _fields_ = [
        ("turn_index", ctypes.c_uint32),
        ("token_index", ctypes.c_uint32),
        ("kv_used_tokens", ctypes.c_uint32),
        ("kv_max_ctx", ctypes.c_uint32),
        ("prompt_tokens", ctypes.c_uint32),
        ("cached_prefix_tokens", ctypes.c_uint32),
        ("prefill_tokens", ctypes.c_uint32),
        ("ttft_ms", ctypes.c_double),
        ("prefill_ms", ctypes.c_double),
        ("prefill_tok_per_s", ctypes.c_double),
        ("last_token_wall_ms", ctypes.c_double),
        ("last_token_gpu_ms", ctypes.c_double),
        ("inst_tok_per_s", ctypes.c_double),
        ("avg_tok_per_s", ctypes.c_double),
        ("peak_tok_per_s", ctypes.c_double),
        ("gpu_min_ms", ctypes.c_double),
        ("gpu_p50_ms", ctypes.c_double),
        ("gpu_p90_ms", ctypes.c_double),
        ("inst_eff_gbps", ctypes.c_double),
        ("weight_bytes", ctypes.c_uint64),
        ("kv_bytes", ctypes.c_uint64),
        ("metal_allocated_bytes", ctypes.c_uint64),
        ("metal_max_working_set_bytes", ctypes.c_uint64),
        ("process_footprint_bytes", ctypes.c_uint64),
        ("total_tokens_generated", ctypes.c_uint64),
        ("total_cached_prefix_tokens", ctypes.c_uint64),
        ("total_prompt_tokens", ctypes.c_uint64),
    ]


_TOKEN_CB_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_size_t,
    ctypes.c_uint32,
    ctypes.c_void_p,
)

_TELEMETRY_CB_TYPE = ctypes.CFUNCTYPE(
    None,
    ctypes.POINTER(_CMetalLMTelemetry),
    ctypes.c_void_p,
)

_QUANT_PROGRESS_CB_TYPE = ctypes.CFUNCTYPE(
    None,
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.c_char_p,
    ctypes.c_void_p,
)


# ============================================================================
# Library Loader
# ============================================================================

_LIB: ctypes.CDLL | None = None


def _find_library() -> Path:
    env_path = os.environ.get("METAL_LM_LIB_PATH")
    if env_path:
        p = Path(env_path).expanduser()
        if p.exists():
            return p
        raise MetalLMError(f"METAL_LM_LIB_PATH does not exist: {p}")

    candidates: list[Path] = []
    here = Path(__file__).resolve().parent
    pkg_root = here.parents[1] if len(here.parents) >= 2 else here

    # In a local source checkout, prefer a fresh CMake build if present so C++ edits apply immediately.
    if (pkg_root / "CMakeLists.txt").exists():
        candidates.extend(
            [
                pkg_root / "build" / "release" / "libmetal_lm.dylib",
                pkg_root / "build" / "debug" / "libmetal_lm.dylib",
            ]
        )

    # Bundled wheel / scikit-build-core install location (including PEP 660 editable redirect paths).
    candidates.append(here / "libmetal_lm.dylib")
    try:
        import metal_lm as _pkg

        for p_entry in getattr(_pkg, "__path__", ()):
            candidates.append(Path(p_entry) / "libmetal_lm.dylib")
    except Exception:
        pass

    # Fallback to build/ in current working directory.
    candidates.extend(
        [
            Path.cwd() / "build" / "release" / "libmetal_lm.dylib",
            Path.cwd() / "build" / "debug" / "libmetal_lm.dylib",
        ]
    )

    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if cand.exists():
            return cand

    raise MetalLMError(
        "Could not locate libmetal_lm.dylib. Build the C++ engine first with:\n"
        "  cmake --preset release && cmake --build --preset release -j\n"
        "Or set METAL_LM_LIB_PATH=/path/to/libmetal_lm.dylib"
    )


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    lib_path = _find_library()
    lib = ctypes.CDLL(str(lib_path))

    lib.metal_lm_last_error.argtypes = []
    lib.metal_lm_last_error.restype = ctypes.c_char_p

    lib.metal_lm_engine_load.argtypes = [ctypes.c_char_p]
    lib.metal_lm_engine_load.restype = ctypes.c_void_p

    lib.metal_lm_engine_free.argtypes = [ctypes.c_void_p]
    lib.metal_lm_engine_free.restype = None

    lib.metal_lm_engine_get_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_CMetalLMEngineInfo),
    ]
    lib.metal_lm_engine_get_info.restype = ctypes.c_int

    lib.metal_lm_engine_format_chat.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_CMetalLMChatMessage),
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.metal_lm_engine_format_chat.restype = ctypes.c_int64

    lib.metal_lm_engine_encode.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
    ]
    lib.metal_lm_engine_encode.restype = ctypes.c_int64

    lib.metal_lm_engine_benchmark.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_CMetalLMBenchResult),
    ]
    lib.metal_lm_engine_benchmark.restype = ctypes.c_int

    lib.metal_lm_session_create.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.metal_lm_session_create.restype = ctypes.c_void_p

    lib.metal_lm_session_free.argtypes = [ctypes.c_void_p]
    lib.metal_lm_session_free.restype = None

    lib.metal_lm_session_reset.argtypes = [ctypes.c_void_p]
    lib.metal_lm_session_reset.restype = None

    lib.metal_lm_session_cached_tokens.argtypes = [ctypes.c_void_p]
    lib.metal_lm_session_cached_tokens.restype = ctypes.c_uint32

    lib.metal_lm_session_kv_bytes.argtypes = [ctypes.c_void_p]
    lib.metal_lm_session_kv_bytes.restype = ctypes.c_uint64

    lib.metal_lm_gen_options_default.argtypes = [ctypes.POINTER(_CMetalLMGenOptions)]
    lib.metal_lm_gen_options_default.restype = None

    lib.metal_lm_session_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(_CMetalLMGenOptions),
        _TOKEN_CB_TYPE,
        ctypes.c_void_p,
        ctypes.POINTER(_CMetalLMGenStats),
    ]
    lib.metal_lm_session_generate.restype = ctypes.c_int

    lib.metal_lm_session_generate_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(_CMetalLMGenOptions),
        _TOKEN_CB_TYPE,
        _TELEMETRY_CB_TYPE,
        ctypes.c_void_p,
        ctypes.POINTER(_CMetalLMGenStats),
    ]
    lib.metal_lm_session_generate_ex.restype = ctypes.c_int

    lib.metal_lm_session_score_candidates.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.metal_lm_session_score_candidates.restype = ctypes.c_int

    lib.metal_lm_session_get_telemetry.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_CMetalLMTelemetry),
    ]
    lib.metal_lm_session_get_telemetry.restype = ctypes.c_int

    lib.metal_lm_quantize_model.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.POINTER(_CMetalLMQuantizeResult),
    ]
    lib.metal_lm_quantize_model.restype = ctypes.c_int

    lib.metal_lm_quantize_model_ex.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_uint64,
        _QUANT_PROGRESS_CB_TYPE,
        ctypes.c_void_p,
        ctypes.POINTER(_CMetalLMQuantizeResult),
    ]
    lib.metal_lm_quantize_model_ex.restype = ctypes.c_int

    _LIB = lib
    return lib


def _last_error(lib: ctypes.CDLL) -> str:
    msg = lib.metal_lm_last_error()
    return msg.decode("utf-8", errors="replace") if msg else "unknown metal-lm error"


# ============================================================================
# Pythonic Data Models & Wrappers
# ============================================================================


@dataclass(frozen=True)
class EngineInfo:
    device_name: str
    model_type: str
    architecture: str
    dtype: str
    chat_template: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    quant_bits: int
    quant_group_size: int
    weight_bytes: int
    load_ms: float
    is_causal: bool = True

    @property
    def weight_mb(self) -> float:
        return self.weight_bytes / (1024.0 * 1024.0)


@dataclass(frozen=True)
class QuantizeResult:
    num_tensors_total: int
    num_tensors_quantized: int
    num_output_shards: int
    input_bytes: int
    output_bytes: int
    elapsed_ms: float

    @property
    def input_mb(self) -> float:
        return self.input_bytes / (1024.0 * 1024.0)

    @property
    def output_mb(self) -> float:
        return self.output_bytes / (1024.0 * 1024.0)

    @property
    def compression_ratio(self) -> float:
        return (self.input_bytes / self.output_bytes) if self.output_bytes > 0 else 0.0


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


@dataclass
class GenOptions:
    max_tokens: int = 256
    temperature: float = 0.0
    top_k: int = 40
    top_p: float = 0.95
    repeat_penalty: float = 1.0
    repeat_last_n: int = 64
    seed: int = 42
    skip_special_tokens: bool = True
    stop_sequences: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class GenStats:
    prompt_tokens: int
    cached_prefix_tokens: int
    prefill_tokens: int
    generated_tokens: int
    prefill_ms: float
    prefill_gpu_ms: float
    decode_ms: float
    decode_gpu_ms: float
    ttft_ms: float
    stop_reason: str

    @property
    def prefill_tok_per_s(self) -> float:
        if self.prefill_tokens > 0 and self.prefill_ms > 0.0:
            return self.prefill_tokens / (self.prefill_ms / 1e3)
        return 0.0

    @property
    def decode_steps(self) -> int:
        return max(0, self.generated_tokens - 1)

    @property
    def decode_tok_per_s(self) -> float:
        steps = self.decode_steps
        if steps > 0 and self.decode_ms > 0.0:
            return steps / (self.decode_ms / 1e3)
        return 0.0

    @property
    def decode_gpu_ms_per_tok(self) -> float:
        steps = self.decode_steps
        return (self.decode_gpu_ms / steps) if steps > 0 else 0.0


@dataclass(frozen=True)
class BenchResult:
    pp_tokens: int
    tg_tokens: int
    pp_wall_ms: float
    pp_gpu_ms: float
    pp_tok_per_s: float
    tg_wall_ms: float
    tg_gpu_min_ms: float
    tg_gpu_p50_ms: float
    tg_gpu_p90_ms: float
    tg_tok_per_s: float
    tg_peak_tok_per_s: float
    tg_eff_gbps_p50: float
    tg_eff_gbps_peak: float


@dataclass(frozen=True)
class TelemetrySnapshot:
    turn_index: int
    token_index: int
    kv_used_tokens: int
    kv_max_ctx: int
    prompt_tokens: int
    cached_prefix_tokens: int
    prefill_tokens: int
    ttft_ms: float
    prefill_ms: float
    prefill_tok_per_s: float
    last_token_wall_ms: float
    last_token_gpu_ms: float
    inst_tok_per_s: float
    avg_tok_per_s: float
    peak_tok_per_s: float
    gpu_min_ms: float
    gpu_p50_ms: float
    gpu_p90_ms: float
    inst_eff_gbps: float
    weight_bytes: int
    kv_bytes: int
    metal_allocated_bytes: int
    metal_max_working_set_bytes: int
    process_footprint_bytes: int
    total_tokens_generated: int
    total_cached_prefix_tokens: int
    total_prompt_tokens: int

    @property
    def kv_utilization_pct(self) -> float:
        return (100.0 * self.kv_used_tokens / self.kv_max_ctx) if self.kv_max_ctx > 0 else 0.0

    @property
    def prefix_reuse_pct(self) -> float:
        return (
            100.0 * self.total_cached_prefix_tokens / self.total_prompt_tokens
            if self.total_prompt_tokens > 0
            else 0.0
        )

    @property
    def weight_mb(self) -> float:
        return self.weight_bytes / (1024.0 * 1024.0)

    @property
    def kv_mb(self) -> float:
        return self.kv_bytes / (1024.0 * 1024.0)

    @property
    def metal_allocated_mb(self) -> float:
        return self.metal_allocated_bytes / (1024.0 * 1024.0)

    @property
    def metal_max_working_set_mb(self) -> float:
        return self.metal_max_working_set_bytes / (1024.0 * 1024.0)

    @property
    def process_footprint_mb(self) -> float:
        return self.process_footprint_bytes / (1024.0 * 1024.0)

    @classmethod
    def _from_c(cls, c: _CMetalLMTelemetry) -> TelemetrySnapshot:
        return cls(
            turn_index=int(c.turn_index),
            token_index=int(c.token_index),
            kv_used_tokens=int(c.kv_used_tokens),
            kv_max_ctx=int(c.kv_max_ctx),
            prompt_tokens=int(c.prompt_tokens),
            cached_prefix_tokens=int(c.cached_prefix_tokens),
            prefill_tokens=int(c.prefill_tokens),
            ttft_ms=float(c.ttft_ms),
            prefill_ms=float(c.prefill_ms),
            prefill_tok_per_s=float(c.prefill_tok_per_s),
            last_token_wall_ms=float(c.last_token_wall_ms),
            last_token_gpu_ms=float(c.last_token_gpu_ms),
            inst_tok_per_s=float(c.inst_tok_per_s),
            avg_tok_per_s=float(c.avg_tok_per_s),
            peak_tok_per_s=float(c.peak_tok_per_s),
            gpu_min_ms=float(c.gpu_min_ms),
            gpu_p50_ms=float(c.gpu_p50_ms),
            gpu_p90_ms=float(c.gpu_p90_ms),
            inst_eff_gbps=float(c.inst_eff_gbps),
            weight_bytes=int(c.weight_bytes),
            kv_bytes=int(c.kv_bytes),
            metal_allocated_bytes=int(c.metal_allocated_bytes),
            metal_max_working_set_bytes=int(c.metal_max_working_set_bytes),
            process_footprint_bytes=int(c.process_footprint_bytes),
            total_tokens_generated=int(c.total_tokens_generated),
            total_cached_prefix_tokens=int(c.total_cached_prefix_tokens),
            total_prompt_tokens=int(c.total_prompt_tokens),
        )


class Session:
    """Stateful inference session owning a Metal KV cache with automatic prefix reuse."""

    def __init__(self, engine: Engine, handle: int, max_ctx: int) -> None:
        self._engine = engine
        self._lib = engine._lib
        self._handle: int | None = handle
        self._max_ctx = max_ctx

    def close(self) -> None:
        if self._handle:
            self._lib.metal_lm_session_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> Session:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _check(self) -> int:
        if not self._handle:
            raise MetalLMError("Session is closed")
        return self._handle

    def reset(self) -> None:
        self._lib.metal_lm_session_reset(self._check())

    @property
    def max_ctx(self) -> int:
        return self._max_ctx

    @property
    def cached_tokens(self) -> int:
        return int(self._lib.metal_lm_session_cached_tokens(self._check()))

    @property
    def kv_bytes(self) -> int:
        return int(self._lib.metal_lm_session_kv_bytes(self._check()))

    def telemetry(self) -> TelemetrySnapshot:
        """Query live session, Metal GPU, and process memory telemetry."""
        c_tel = _CMetalLMTelemetry()
        rc = self._lib.metal_lm_session_get_telemetry(self._check(), ctypes.byref(c_tel))
        if rc != 0:
            raise MetalLMError(_last_error(self._lib))
        return TelemetrySnapshot._from_c(c_tel)

    def score_candidates(
        self,
        token_ids: Sequence[int],
        candidate_ids: Sequence[int],
    ) -> tuple[list[float], float, float]:
        """Run a single forward pass on `token_ids` and return `(scores, wall_ms, gpu_ms)`
        for `candidate_ids` at the final token position."""
        handle = self._check()
        if not token_ids or not candidate_ids:
            raise MetalLMError("score_candidates requires non-empty token_ids and candidate_ids")
        tok_arr = (ctypes.c_uint32 * len(token_ids))(*token_ids)
        cand_arr = (ctypes.c_uint32 * len(candidate_ids))(*candidate_ids)
        out_arr = (ctypes.c_float * len(candidate_ids))()
        wall_ms = ctypes.c_double(0.0)
        gpu_ms = ctypes.c_double(0.0)
        rc = self._lib.metal_lm_session_score_candidates(
            handle,
            tok_arr,
            len(token_ids),
            cand_arr,
            len(candidate_ids),
            out_arr,
            ctypes.byref(wall_ms),
            ctypes.byref(gpu_ms),
        )
        if rc != 0:
            raise MetalLMError(_last_error(self._lib))
        return [float(out_arr[i]) for i in range(len(candidate_ids))], float(wall_ms.value), float(gpu_ms.value)

    def generate(
        self,
        prompt: str,
        options: GenOptions | None = None,
        on_token: Callable[[str, int], bool | None] | None = None,
        on_telemetry: Callable[[TelemetrySnapshot], None] | None = None,
    ) -> tuple[str, GenStats]:
        """Run generation, streaming decoded UTF-8 deltas to `on_token` and live
        telemetry snapshots to `on_telemetry`.

        Pressing Ctrl+C cancels generation cleanly after the current token.
        Returns `(full_generated_text, stats)`.
        """
        handle = self._check()
        opts = options or GenOptions()

        c_opts = _CMetalLMGenOptions()
        self._lib.metal_lm_gen_options_default(ctypes.byref(c_opts))
        c_opts.max_tokens = opts.max_tokens
        c_opts.temperature = opts.temperature
        c_opts.top_k = opts.top_k
        c_opts.top_p = opts.top_p
        c_opts.repeat_penalty = opts.repeat_penalty
        c_opts.repeat_last_n = opts.repeat_last_n
        c_opts.seed = opts.seed
        c_opts.skip_special_tokens = 1 if opts.skip_special_tokens else 0

        encoded_stops = [s.encode("utf-8") for s in opts.stop_sequences if s]
        stop_arr = None
        if encoded_stops:
            stop_arr = (ctypes.c_char_p * len(encoded_stops))(*encoded_stops)
            c_opts.stop_sequences = stop_arr
            c_opts.num_stop_sequences = len(encoded_stops)

        chunks: list[str] = []
        cancelled = False

        # Catch SIGINT gracefully while native C++ is executing so Ctrl+C cancels cleanly.
        prev_handler = None
        try:
            def _handle_sigint(_signum: int, _frame: object) -> None:
                nonlocal cancelled
                cancelled = True

            prev_handler = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _handle_sigint)
        except ValueError:
            # Not in main thread; skip signal override
            prev_handler = None

        @_TOKEN_CB_TYPE
        def _cb(ptr: bytes, length: int, tok_id: int, _ud: int) -> int:
            nonlocal cancelled
            if cancelled:
                return 0
            text = ctypes.string_at(ptr, length).decode("utf-8", errors="replace") if length else ""
            if text:
                chunks.append(text)
            if on_token is not None:
                try:
                    cont = on_token(text, int(tok_id))
                    if cont is False:
                        cancelled = True
                        return 0
                except KeyboardInterrupt:
                    cancelled = True
                    return 0
            return 0 if cancelled else 1

        c_tel_cb = _TELEMETRY_CB_TYPE()
        if on_telemetry is not None:
            @_TELEMETRY_CB_TYPE
            def _tel_cb(ptr: ctypes.POINTER(_CMetalLMTelemetry), _ud: int) -> None:
                if ptr:
                    on_telemetry(TelemetrySnapshot._from_c(ptr.contents))

            c_tel_cb = _tel_cb

        c_stats = _CMetalLMGenStats()
        try:
            rc = self._lib.metal_lm_session_generate_ex(
                handle,
                prompt.encode("utf-8"),
                ctypes.byref(c_opts),
                _cb,
                c_tel_cb,
                None,
                ctypes.byref(c_stats),
            )
        finally:
            if prev_handler is not None:
                signal.signal(signal.SIGINT, prev_handler)

        if rc != 0:
            raise MetalLMError(_last_error(self._lib))

        stats = GenStats(
            prompt_tokens=int(c_stats.prompt_tokens),
            cached_prefix_tokens=int(c_stats.cached_prefix_tokens),
            prefill_tokens=int(c_stats.prefill_tokens),
            generated_tokens=int(c_stats.generated_tokens),
            prefill_ms=float(c_stats.prefill_ms),
            prefill_gpu_ms=float(c_stats.prefill_gpu_ms),
            decode_ms=float(c_stats.decode_ms),
            decode_gpu_ms=float(c_stats.decode_gpu_ms),
            ttft_ms=float(c_stats.ttft_ms),
            stop_reason=c_stats.stop_reason.decode("utf-8", errors="replace"),
        )
        return "".join(chunks), stats


class Engine:
    """Loaded Apple Silicon Metal LLM inference engine."""

    def __init__(self, lib: ctypes.CDLL, handle: int, info: EngineInfo) -> None:
        self._lib = lib
        self._handle: int | None = handle
        self._info = info

    @classmethod
    def load(cls, model_dir: str | Path) -> Engine:
        lib = _get_lib()
        path_str = str(Path(model_dir).expanduser())
        handle = lib.metal_lm_engine_load(path_str.encode("utf-8"))
        if not handle:
            raise MetalLMError(_last_error(lib))

        c_info = _CMetalLMEngineInfo()
        if lib.metal_lm_engine_get_info(handle, ctypes.byref(c_info)) != 0:
            err = _last_error(lib)
            lib.metal_lm_engine_free(handle)
            raise MetalLMError(err)

        info = EngineInfo(
            device_name=c_info.device_name.decode("utf-8"),
            model_type=c_info.model_type.decode("utf-8"),
            architecture=c_info.architecture.decode("utf-8"),
            dtype=c_info.dtype.decode("utf-8"),
            chat_template=c_info.chat_template.decode("utf-8"),
            vocab_size=int(c_info.vocab_size),
            hidden_size=int(c_info.hidden_size),
            intermediate_size=int(c_info.intermediate_size),
            num_hidden_layers=int(c_info.num_hidden_layers),
            num_attention_heads=int(c_info.num_attention_heads),
            num_key_value_heads=int(c_info.num_key_value_heads),
            head_dim=int(c_info.head_dim),
            max_position_embeddings=int(c_info.max_position_embeddings),
            quant_bits=int(c_info.quant_bits),
            quant_group_size=int(c_info.quant_group_size),
            weight_bytes=int(c_info.weight_bytes),
            load_ms=float(c_info.load_ms),
            is_causal=bool(c_info.is_causal),
        )
        return cls(lib, handle, info)

    def close(self) -> None:
        if self._handle:
            self._lib.metal_lm_engine_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _check(self) -> int:
        if not self._handle:
            raise MetalLMError("Engine is closed")
        return self._handle

    @property
    def info(self) -> EngineInfo:
        return self._info

    def create_session(self, max_ctx: int = 4096) -> Session:
        handle = self._lib.metal_lm_session_create(self._check(), max_ctx)
        if not handle:
            raise MetalLMError(_last_error(self._lib))
        return Session(self, handle, max_ctx)

    def format_chat(
        self,
        messages: Sequence[ChatMessage],
        add_generation_prompt: bool = True,
    ) -> str:
        handle = self._check()
        encoded = [(m.role.encode("utf-8"), m.content.encode("utf-8")) for m in messages]
        arr = (_CMetalLMChatMessage * len(encoded))(
            *[_CMetalLMChatMessage(role=r, content=c) for r, c in encoded]
        )
        needed = self._lib.metal_lm_engine_format_chat(
            handle, arr, len(encoded), 1 if add_generation_prompt else 0, None, 0
        )
        if needed < 0:
            raise MetalLMError(_last_error(self._lib))
        buf = ctypes.create_string_buffer(needed + 1)
        rc = self._lib.metal_lm_engine_format_chat(
            handle, arr, len(encoded), 1 if add_generation_prompt else 0, buf, needed + 1
        )
        if rc < 0:
            raise MetalLMError(_last_error(self._lib))
        return buf.value.decode("utf-8")

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        """Encode UTF-8 text into token IDs using the engine's native C++ tokenizer."""
        handle = self._check()
        raw = text.encode("utf-8")
        needed = self._lib.metal_lm_engine_encode(
            handle, raw, 1 if parse_special else 0, None, 0
        )
        if needed < 0:
            raise MetalLMError(_last_error(self._lib))
        if needed == 0:
            return []
        buf = (ctypes.c_uint32 * needed)()
        rc = self._lib.metal_lm_engine_encode(
            handle, raw, 1 if parse_special else 0, buf, needed
        )
        if rc < 0:
            raise MetalLMError(_last_error(self._lib))
        return [int(buf[i]) for i in range(needed)]

    def benchmark(
        self,
        pp_tokens: int = 128,
        tg_tokens: int = 64,
        max_ctx: int = 2048,
    ) -> BenchResult:
        c_res = _CMetalLMBenchResult()
        rc = self._lib.metal_lm_engine_benchmark(
            self._check(), pp_tokens, tg_tokens, max_ctx, ctypes.byref(c_res)
        )
        if rc != 0:
            raise MetalLMError(_last_error(self._lib))
        return BenchResult(
            pp_tokens=int(c_res.pp_tokens),
            tg_tokens=int(c_res.tg_tokens),
            pp_wall_ms=float(c_res.pp_wall_ms),
            pp_gpu_ms=float(c_res.pp_gpu_ms),
            pp_tok_per_s=float(c_res.pp_tok_per_s),
            tg_wall_ms=float(c_res.tg_wall_ms),
            tg_gpu_min_ms=float(c_res.tg_gpu_min_ms),
            tg_gpu_p50_ms=float(c_res.tg_gpu_p50_ms),
            tg_gpu_p90_ms=float(c_res.tg_gpu_p90_ms),
            tg_tok_per_s=float(c_res.tg_tok_per_s),
            tg_peak_tok_per_s=float(c_res.tg_peak_tok_per_s),
            tg_eff_gbps_p50=float(c_res.tg_eff_gbps_p50),
            tg_eff_gbps_peak=float(c_res.tg_eff_gbps_peak),
        )


def quantize_model(
    input_dir: str | Path,
    output_dir: str | Path,
    bits: int = 4,
    group_size: int = 64,
    quantize_embeddings: bool = True,
    max_shard_bytes: int = 0,
    on_progress: Callable[[int, int, int, str], None] | None = None,
) -> QuantizeResult:
    """Two-pass out-of-core streaming quantizer (O(largest_tensor) RAM).

    Converts a BF16/FP16 HuggingFace model directory to MLX-compatible affine group Q4/Q8.
    Automatically shards output into `model-00001-of-0000N.safetensors` + index.json
    when output exceeds `max_shard_bytes` (default 4 GiB when 0).
    """
    lib = _get_lib()
    in_str = str(Path(input_dir).expanduser())
    out_str = str(Path(output_dir).expanduser())
    c_res = _CMetalLMQuantizeResult()

    c_cb = _QUANT_PROGRESS_CB_TYPE()
    if on_progress is not None:
        @_QUANT_PROGRESS_CB_TYPE
        def _cb(done: int, total: int, written: int, name_ptr: bytes, _ud: int) -> None:
            name = name_ptr.decode("utf-8", errors="replace") if name_ptr else ""
            on_progress(int(done), int(total), int(written), name)

        c_cb = _cb

    rc = lib.metal_lm_quantize_model_ex(
        in_str.encode("utf-8"),
        out_str.encode("utf-8"),
        int(bits),
        int(group_size),
        1 if quantize_embeddings else 0,
        int(max_shard_bytes),
        c_cb,
        None,
        ctypes.byref(c_res),
    )
    if rc != 0:
        raise MetalLMError(_last_error(lib))
    return QuantizeResult(
        num_tensors_total=int(c_res.num_tensors_total),
        num_tensors_quantized=int(c_res.num_tensors_quantized),
        num_output_shards=int(c_res.num_output_shards),
        input_bytes=int(c_res.input_bytes),
        output_bytes=int(c_res.output_bytes),
        elapsed_ms=float(c_res.elapsed_ms),
    )
