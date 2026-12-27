"""OpenAI-compatible & Decision local/production HTTP / SSE server for metal-lm."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import math
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Route

from .decision import DecisionConfig, evaluate_decisions
from .native import Engine, GenOptions, GenStats, MetalLMError, Session, TelemetrySnapshot
from .telemetry import TelemetryRecorder
from .tools import ParsedToolCall, ToolCallStreamParser, format_openai_messages_mm

logger = logging.getLogger("metal_lm.server")

DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB
_UINT32_MAX = 0xFFFFFFFF
_UINT64_MAX = 0xFFFFFFFFFFFFFFFF
_MAX_STOP_SEQUENCES = 64
_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def _finish_reason(stats: GenStats, has_tool_calls: bool) -> str:
    if has_tool_calls:
        return "tool_calls"
    if stats.stop_reason in ("max_tokens", "max_context"):
        return "length"
    return "stop"


def _usage_dict(stats: GenStats) -> dict[str, Any]:
    return {
        "prompt_tokens": stats.prompt_tokens,
        "completion_tokens": stats.generated_tokens,
        "total_tokens": stats.prompt_tokens + stats.generated_tokens,
        "prompt_tokens_details": {
            "cached_tokens": stats.cached_prefix_tokens,
        },
    }


def _parse_stop_sequences(raw_stop: Any) -> list[str]:
    if raw_stop is None:
        return []
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else []
    if isinstance(raw_stop, list):
        if len(raw_stop) > _MAX_STOP_SEQUENCES:
            raise ValueError(f"'stop' may contain at most {_MAX_STOP_SEQUENCES} sequences.")
        out: list[str] = []
        for s in raw_stop:
            if not isinstance(s, str):
                raise ValueError("'stop' entries must be strings.")
            if "\x00" in s:
                raise ValueError("'stop' entries must not contain NUL bytes.")
            if s:
                out.append(s)
        return out
    raise ValueError("'stop' must be a string or array of strings.")


def _parse_bool(body: dict[str, Any], key: str, default: bool = False) -> bool:
    raw = body.get(key)
    if raw is None:
        return default
    if not isinstance(raw, bool):
        raise ValueError(f"'{key}' must be a boolean.")
    return raw


def _parse_finite_float(body: dict[str, Any], key: str, default: float) -> float:
    raw = body.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"'{key}' must be a number.")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"'{key}' must be a finite number.")
    return val


def _parse_int(body: dict[str, Any], key: str, default: int) -> int:
    raw = body.get(key)
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"'{key}' must be an integer.")
    return raw


def _build_gen_options(body: dict[str, Any], default_max_tokens: int) -> GenOptions:
    raw_max = body.get("max_completion_tokens")
    if raw_max is None:
        raw_max = body.get("max_tokens")
    if raw_max is None:
        max_tokens = default_max_tokens
    elif isinstance(raw_max, bool) or not isinstance(raw_max, int):
        raise ValueError("'max_tokens' must be an integer.")
    else:
        max_tokens = raw_max
    if max_tokens < 1 or max_tokens > _UINT32_MAX:
        raise ValueError(f"'max_tokens' must be in [1, {_UINT32_MAX}].")

    temperature = _parse_finite_float(body, "temperature", 0.7)
    if temperature < 0.0:
        raise ValueError("'temperature' must be >= 0.")

    top_p = _parse_finite_float(body, "top_p", 0.95)
    if top_p <= 0.0 or top_p > 1.0:
        raise ValueError("'top_p' must be in (0, 1].")

    min_p = _parse_finite_float(body, "min_p", 0.0)
    if min_p < 0.0 or min_p >= 1.0:
        raise ValueError("'min_p' must be in [0, 1).")

    top_k = _parse_int(body, "top_k", 40)
    if top_k < 0 or top_k > _UINT32_MAX:
        raise ValueError(f"'top_k' must be in [0, {_UINT32_MAX}].")

    rep_key = "repetition_penalty" if "repetition_penalty" in body else "repeat_penalty"
    repeat_penalty = _parse_finite_float(body, rep_key, 1.0)
    if repeat_penalty <= 0.0:
        raise ValueError(f"'{rep_key}' must be > 0.")

    if body.get("seed") is not None:
        seed = _parse_int(body, "seed", 0)
        if seed < 0 or seed > _UINT64_MAX:
            raise ValueError(f"'seed' must be in [0, {_UINT64_MAX}].")
    else:
        seed = int(time.time_ns() & 0x7FFFFFFF)
    stops = _parse_stop_sequences(body.get("stop"))

    return GenOptions(
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        repeat_penalty=repeat_penalty,
        seed=seed,
        skip_special_tokens=True,
        stop_sequences=stops,
    )


def _openai_error(
    message: str,
    status_code: int = 400,
    err_type: str = "invalid_request_error",
    code: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": err_type, "param": None, "code": code}},
        status_code=status_code,
        headers=headers,
    )


def _classify_engine_error(exc: Exception, req_id: str) -> JSONResponse:
    msg = str(exc)
    low = msg.lower()
    hdrs = {"X-Request-Id": req_id}
    if (
        "exceeds session max_ctx" in low
        or "kv cache overflow" in low
        or "exceed limit" in low
        or "must not contain nul bytes" in low
        or "does not support image" in low
        or "failed to decode image" in low
        or "image placeholder" in low
    ):
        return _openai_error(
            msg,
            status_code=400,
            err_type="invalid_request_error",
            code="context_length_exceeded" if "context" in low or "max_ctx" in low or "kv cache" in low else "invalid_request",
            headers=hdrs,
        )
    logger.exception("Inference error req_id=%s", req_id, exc_info=exc)
    return _openai_error(
        "Internal inference error.",
        status_code=500,
        err_type="server_error",
        code="internal_error",
        headers=hdrs,
    )


async def _read_json_body(
    request: Request,
    max_body_bytes: int,
    req_id: str,
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    hdrs = {"X-Request-Id": req_id}
    cl_header = request.headers.get("content-length")
    if cl_header is not None:
        try:
            cl = int(cl_header)
        except ValueError:
            return None, _openai_error("Invalid Content-Length header.", headers=hdrs)
        if cl < 0:
            return None, _openai_error("Invalid Content-Length header.", headers=hdrs)
        if cl > max_body_bytes:
            return None, _openai_error(
                f"Request body exceeds limit of {max_body_bytes} bytes.",
                status_code=413,
                err_type="invalid_request_error",
                code="payload_too_large",
                headers=hdrs,
            )

    buf = bytearray()
    async for chunk in request.stream():
        if not chunk:
            continue
        if len(buf) + len(chunk) > max_body_bytes:
            return None, _openai_error(
                f"Request body exceeds limit of {max_body_bytes} bytes.",
                status_code=413,
                err_type="invalid_request_error",
                code="payload_too_large",
                headers=hdrs,
            )
        buf.extend(chunk)

    try:
        body = json.loads(bytes(buf))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, _openai_error("Invalid JSON body.", headers=hdrs)
    if not isinstance(body, dict):
        return None, _openai_error("Request body must be a JSON object.", headers=hdrs)
    return body, None


def _common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    # Fast chunked scan for long prompts
    step = 256
    while i + step <= limit and a[i : i + step] == b[i : i + step]:
        i += step
    while i < limit and a[i] == b[i]:
        i += 1
    return i


@dataclass
class _KVSlot:
    slot_id: int
    session: Session
    last_prompt: str = ""
    last_used: float = 0.0
    last_telemetry: TelemetrySnapshot | None = None
    last_cached_tokens: int = 0
    last_kv_bytes: int = 0


class ServerRuntime:
    """Owns the loaded Metal Engine, prefix-routed KV Session pool, and request metrics."""

    def __init__(
        self,
        engine: Engine,
        served_model_name: str,
        max_ctx: int = 16384,
        default_max_tokens: int = 2048,
        api_key: str | None = None,
        telemetry_log: Path | None = None,
        kv_slots: int = 1,
        max_queue: int = 32,
        decision_config: DecisionConfig | None = None,
        owns_engine: bool = True,
    ) -> None:
        self.engine = engine
        self.served_model_name = served_model_name
        self.max_ctx = max_ctx
        self.default_max_tokens = default_max_tokens
        self.api_key = api_key
        self.max_queue = max(1, int(max_queue))
        self.decision_config = decision_config or DecisionConfig()
        self._owns_engine = owns_engine
        self.created_at = int(time.time())
        self.started_monotonic = time.monotonic()
        self.shutting_down = False
        self._telemetry_lock = threading.Lock()
        self._latest_telemetry: TelemetrySnapshot | None = None

        n_slots = max(1, int(kv_slots))
        self.slots: list[_KVSlot] = []
        self.recorder: TelemetryRecorder | None = None
        try:
            for idx in range(n_slots):
                sess = engine.create_session(max_ctx=max_ctx)
                snap = sess.telemetry()
                slot = _KVSlot(
                    slot_id=idx,
                    session=sess,
                    last_telemetry=snap,
                    last_cached_tokens=int(sess.cached_tokens),
                    last_kv_bytes=int(sess.kv_bytes),
                )
                self.slots.append(slot)
                self._latest_telemetry = snap
            # Primary slot alias preserved for backwards compatibility
            self.session: Session = self.slots[0].session
            self.recorder = (
                TelemetryRecorder(engine.info, log_path=telemetry_log) if telemetry_log else None
            )
        except BaseException:
            for s in self.slots:
                s.session.close()
            self.slots.clear()
            raise
        self.gpu_lock = asyncio.Lock()

        # Operational metrics (updated on event loop)
        self.in_flight: int = 0
        self.queued: int = 0
        self.requests_total: int = 0
        self.errors_total: int = 0
        self.cancelled_total: int = 0
        self.rejected_overloaded_total: int = 0
        self.total_prompt_tokens: int = 0
        self.total_cached_tokens: int = 0
        self.total_generated_tokens: int = 0
        self.last_ttft_ms: float = 0.0
        self.last_decode_tok_per_s: float = 0.0

    def select_slot(self, prompt: str) -> _KVSlot:
        """Select the KV cache slot with the longest genuine prefix match, else least-recently used.

        Requires either a substantial shared prefix (>= 128 chars, e.g. shared system prompt)
        or a strong continuation of a shorter turn (>= 48 chars and >= 60% of the slot's
        cached prompt) so chat-template headers like `<|im_start|>system\\n` never cause false
        prefix collisions across distinct conversations.
        """
        if len(self.slots) == 1:
            return self.slots[0]
        best_slot: _KVSlot | None = None
        best_lcp = 0
        for slot in self.slots:
            if not slot.last_prompt:
                continue
            lcp = _common_prefix_len(slot.last_prompt, prompt)
            is_hit = (lcp >= 128) or (
                lcp >= 48 and lcp >= int(0.6 * len(slot.last_prompt))
            )
            if is_hit and lcp > best_lcp:
                best_lcp = lcp
                best_slot = slot
        if best_slot is not None:
            return best_slot
        return min(self.slots, key=lambda s: s.last_used)

    def mark_slot_used(self, slot: _KVSlot, full_text: str) -> None:
        slot.last_prompt = full_text
        slot.last_used = time.monotonic()
        self.refresh_slot_telemetry(slot)

    def select_lru_slot(self) -> _KVSlot:
        return min(self.slots, key=lambda s: s.last_used)

    def refresh_slot_telemetry(self, slot: _KVSlot) -> None:
        """Refresh cached telemetry for `slot`. Must only be called when `slot` is idle."""
        snap = slot.session.telemetry()
        cached_toks = int(slot.session.cached_tokens)
        kv_bytes = int(slot.session.kv_bytes)
        with self._telemetry_lock:
            slot.last_telemetry = snap
            slot.last_cached_tokens = cached_toks
            slot.last_kv_bytes = kv_bytes
            self._latest_telemetry = snap

    def record_completion_stats(self, stats: GenStats) -> None:
        self.total_prompt_tokens += stats.prompt_tokens
        self.total_cached_tokens += stats.cached_prefix_tokens
        self.total_generated_tokens += stats.generated_tokens
        self.last_ttft_ms = stats.ttft_ms
        if stats.decode_tok_per_s > 0.0:
            self.last_decode_tok_per_s = stats.decode_tok_per_s
        if stats.stop_reason == "cancelled":
            self.cancelled_total += 1

    def active_telemetry(self) -> TelemetrySnapshot:
        """Return cached telemetry from the most recently active KV slot without racing GPU calls."""
        slot = max(self.slots, key=lambda s: s.last_used)
        with self._telemetry_lock:
            if slot.last_telemetry is not None:
                return slot.last_telemetry
            if self._latest_telemetry is not None:
                return self._latest_telemetry
        return slot.session.telemetry()

    def cached_kv_totals(self) -> tuple[int, int]:
        with self._telemetry_lock:
            used = sum(s.last_cached_tokens for s in self.slots)
            kv_bytes = sum(s.last_kv_bytes for s in self.slots)
        return used, kv_bytes

    def close(self) -> None:
        self.shutting_down = True
        for slot in self.slots:
            slot.session.cancel()
        if self.recorder is not None:
            self.recorder.close()
            self.recorder = None
        for slot in self.slots:
            slot.session.close()
        if self._owns_engine:
            self.engine.close()

    def record_telemetry(self, snap: TelemetrySnapshot) -> None:
        with self._telemetry_lock:
            self._latest_telemetry = snap
        if self.recorder is not None:
            self.recorder.record(snap, event="prefill" if snap.token_index == 0 else "decode")

    def model_object(self) -> dict[str, Any]:
        i = self.engine.info
        return {
            "id": self.served_model_name,
            "object": "model",
            "created": self.created_at,
            "owned_by": "metal-lm",
            "context_window": self.max_ctx,
            "max_model_len": i.max_position_embeddings,
            "dtype": i.dtype,
            "architecture": i.architecture or i.model_type,
            "is_causal": i.is_causal,
            "has_vision": i.has_vision,
        }


def _request_id(request: Request, prefix: str) -> str:
    client_id = (request.headers.get("x-request-id") or "").strip()
    if client_id and _SAFE_REQUEST_ID_RE.match(client_id):
        return client_id
    return f"{prefix}-{uuid.uuid4().hex[:24]}"


def create_app(
    model_dir: Path | None = None,
    *,
    engine: Engine | None = None,
    served_model_name: str | None = None,
    max_ctx: int = 16384,
    default_max_tokens: int = 2048,
    api_key: str | None = None,
    telemetry_log: Path | None = None,
    kv_slots: int = 1,
    max_queue: int = 32,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    cors_origins: Sequence[str] = ("*",),
) -> Starlette:
    """Create the OpenAI-compatible Starlette ASGI app backed by `metal-lm`."""
    if engine is None and model_dir is None:
        raise ValueError("Provide either model_dir or an already-loaded Engine.")
    if api_key is not None and not api_key.strip():
        raise ValueError("api_key must be non-empty when provided (omit or pass None to disable auth).")
    if max_body_bytes < 1024:
        raise ValueError("max_body_bytes must be >= 1024.")
    if max_ctx < 1:
        raise ValueError("max_ctx must be >= 1.")
    if default_max_tokens < 1:
        raise ValueError("default_max_tokens must be >= 1.")

    model_label = served_model_name or (model_dir.name if model_dir is not None else "metal-lm")
    dec_cfg = DecisionConfig.from_dir(model_dir) if model_dir is not None else DecisionConfig()
    runtime_holder: dict[str, ServerRuntime] = {}

    def _get_runtime() -> ServerRuntime | None:
        return runtime_holder.get("rt")

    def _not_ready_response(req_id: str | None = None) -> JSONResponse:
        hdrs = {"X-Request-Id": req_id} if req_id else None
        return _openai_error(
            "Server is not ready.",
            status_code=503,
            err_type="server_error",
            code="server_not_ready",
            headers=hdrs,
        )

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        owns = engine is None
        eng = engine if engine is not None else Engine.load(model_dir)  # type: ignore[arg-type]
        try:
            rt = ServerRuntime(
                engine=eng,
                served_model_name=model_label,
                max_ctx=max_ctx,
                default_max_tokens=default_max_tokens,
                api_key=api_key,
                telemetry_log=telemetry_log,
                kv_slots=kv_slots,
                max_queue=max_queue,
                decision_config=dec_cfg,
                owns_engine=owns,
            )
        except BaseException:
            if owns:
                eng.close()
            raise
        runtime_holder["rt"] = rt
        try:
            yield
        finally:
            rt.shutting_down = True
            for slot in rt.slots:
                slot.session.cancel()
            # Wait briefly for any in-flight GPU work to finish before closing Metal resources.
            try:
                await asyncio.wait_for(rt.gpu_lock.acquire(), timeout=15.0)
                try:
                    rt.close()
                finally:
                    rt.gpu_lock.release()
            except asyncio.TimeoutError:
                logger.warning("Timed out waiting for in-flight GPU request during shutdown.")
                rt.close()
            runtime_holder.pop("rt", None)

    def _check_auth(request: Request, rt: ServerRuntime) -> JSONResponse | None:
        if not rt.api_key:
            return None
        auth = request.headers.get("authorization") or ""
        expected = f"Bearer {rt.api_key}"
        if not hmac.compare_digest(auth.encode("utf-8"), expected.encode("utf-8")):
            return _openai_error(
                "Invalid API key.",
                status_code=401,
                err_type="authentication_error",
                code="invalid_api_key",
            )
        return None

    def _check_capacity(rt: ServerRuntime, req_id: str) -> JSONResponse | None:
        if rt.shutting_down:
            return _openai_error(
                "Server is shutting down.",
                status_code=503,
                err_type="server_error",
                code="server_shutting_down",
                headers={"X-Request-Id": req_id},
            )
        # Allow 1 active + up to max_queue waiting requests.
        if (rt.in_flight + rt.queued) >= (rt.max_queue + 1):
            rt.rejected_overloaded_total += 1
            return _openai_error(
                f"Server overloaded ({rt.queued} queued, {rt.in_flight} in-flight). Retry shortly.",
                status_code=503,
                err_type="server_error",
                code="server_overloaded",
                headers={"Retry-After": "1", "X-Request-Id": req_id},
            )
        return None

    async def health(_request: Request) -> JSONResponse:
        rt = _get_runtime()
        if rt is None or rt.shutting_down:
            return JSONResponse({"status": "starting" if rt is None else "stopping", "ready": False}, status_code=503)
        i = rt.engine.info
        return JSONResponse(
            {
                "status": "ok",
                "ready": True,
                "model": rt.served_model_name,
                "device": i.device_name,
                "architecture": i.architecture or i.model_type,
                "dtype": i.dtype,
                "max_ctx": rt.max_ctx,
                "kv_slots": len(rt.slots),
                "is_causal": i.is_causal,
                "has_vision": i.has_vision,
                "in_flight": rt.in_flight,
                "queued": rt.queued,
                "requests_total": rt.requests_total,
                "uptime_s": round(time.monotonic() - rt.started_monotonic, 2),
            }
        )

    async def list_models(request: Request) -> JSONResponse:
        rt = _get_runtime()
        if rt is None:
            return _not_ready_response()
        if err := _check_auth(request, rt):
            return err
        return JSONResponse({"object": "list", "data": [rt.model_object()]})

    async def retrieve_model(request: Request) -> JSONResponse:
        rt = _get_runtime()
        if rt is None:
            return _not_ready_response()
        if err := _check_auth(request, rt):
            return err
        requested_id = request.path_params.get("model_id", "")
        if requested_id != rt.served_model_name:
            return _openai_error(
                f"The model '{requested_id}' does not exist.",
                status_code=404,
                err_type="invalid_request_error",
                code="model_not_found",
            )
        return JSONResponse(rt.model_object())

    async def get_telemetry(request: Request) -> JSONResponse:
        rt = _get_runtime()
        if rt is None:
            return _not_ready_response()
        if err := _check_auth(request, rt):
            return err
        snap = rt.active_telemetry()
        payload = asdict(snap)
        payload["kv_utilization_pct"] = round(snap.kv_utilization_pct, 2)
        payload["prefix_reuse_pct"] = round(snap.prefix_reuse_pct, 2)
        payload["weight_mb"] = round(snap.weight_mb, 2)
        payload["kv_mb"] = round(snap.kv_mb, 2)
        payload["metal_allocated_mb"] = round(snap.metal_allocated_mb, 2)
        payload["metal_max_working_set_mb"] = round(snap.metal_max_working_set_mb, 2)
        payload["process_footprint_mb"] = round(snap.process_footprint_mb, 2)
        payload["kv_slots"] = len(rt.slots)
        payload["in_flight"] = rt.in_flight
        payload["queued"] = rt.queued
        payload["requests_total"] = rt.requests_total
        payload["errors_total"] = rt.errors_total
        payload["cancelled_total"] = rt.cancelled_total
        payload["rejected_overloaded_total"] = rt.rejected_overloaded_total
        return JSONResponse(payload)

    async def get_metrics(request: Request) -> Response:
        rt = _get_runtime()
        if rt is None:
            return _not_ready_response()
        if err := _check_auth(request, rt):
            return err
        snap = rt.active_telemetry()
        uptime = time.monotonic() - rt.started_monotonic
        total_kv_used, total_kv_bytes = rt.cached_kv_totals()
        total_kv_max = rt.max_ctx * len(rt.slots)
        lines = [
            "# HELP metal_lm_uptime_seconds Seconds since server start.",
            "# TYPE metal_lm_uptime_seconds gauge",
            f"metal_lm_uptime_seconds {uptime:.3f}",
            "# HELP metal_lm_requests_total Total inference requests handled.",
            "# TYPE metal_lm_requests_total counter",
            f"metal_lm_requests_total {rt.requests_total}",
            "# HELP metal_lm_errors_total Total server inference errors.",
            "# TYPE metal_lm_errors_total counter",
            f"metal_lm_errors_total {rt.errors_total}",
            "# HELP metal_lm_cancelled_total Total cancelled requests.",
            "# TYPE metal_lm_cancelled_total counter",
            f"metal_lm_cancelled_total {rt.cancelled_total}",
            "# HELP metal_lm_rejected_overloaded_total Requests rejected with 503 due to queue cap.",
            "# TYPE metal_lm_rejected_overloaded_total counter",
            f"metal_lm_rejected_overloaded_total {rt.rejected_overloaded_total}",
            "# HELP metal_lm_requests_in_flight Currently executing GPU requests.",
            "# TYPE metal_lm_requests_in_flight gauge",
            f"metal_lm_requests_in_flight {rt.in_flight}",
            "# HELP metal_lm_requests_queued Requests waiting for GPU execution.",
            "# TYPE metal_lm_requests_queued gauge",
            f"metal_lm_requests_queued {rt.queued}",
            "# HELP metal_lm_prompt_tokens_total Cumulative prompt tokens processed.",
            "# TYPE metal_lm_prompt_tokens_total counter",
            f"metal_lm_prompt_tokens_total {rt.total_prompt_tokens}",
            "# HELP metal_lm_cached_prefix_tokens_total Cumulative prompt tokens served from KV cache.",
            "# TYPE metal_lm_cached_prefix_tokens_total counter",
            f"metal_lm_cached_prefix_tokens_total {rt.total_cached_tokens}",
            "# HELP metal_lm_tokens_generated_total Cumulative completion tokens generated.",
            "# TYPE metal_lm_tokens_generated_total counter",
            f"metal_lm_tokens_generated_total {rt.total_generated_tokens}",
            "# HELP metal_lm_last_ttft_milliseconds Time to first token of the last request.",
            "# TYPE metal_lm_last_ttft_milliseconds gauge",
            f"metal_lm_last_ttft_milliseconds {rt.last_ttft_ms:.3f}",
            "# HELP metal_lm_last_decode_tok_per_sec Decode speed of the last request.",
            "# TYPE metal_lm_last_decode_tok_per_sec gauge",
            f"metal_lm_last_decode_tok_per_sec {rt.last_decode_tok_per_s:.3f}",
            "# HELP metal_lm_kv_used_tokens Cached tokens currently held across KV slots.",
            "# TYPE metal_lm_kv_used_tokens gauge",
            f"metal_lm_kv_used_tokens {total_kv_used}",
            "# HELP metal_lm_kv_max_tokens Total KV cache token capacity across slots.",
            "# TYPE metal_lm_kv_max_tokens gauge",
            f"metal_lm_kv_max_tokens {total_kv_max}",
            "# HELP metal_lm_kv_bytes Total GPU-private KV cache bytes.",
            "# TYPE metal_lm_kv_bytes gauge",
            f"metal_lm_kv_bytes {total_kv_bytes}",
            "# HELP metal_lm_metal_allocated_bytes Current Metal device allocated bytes.",
            "# TYPE metal_lm_metal_allocated_bytes gauge",
            f"metal_lm_metal_allocated_bytes {snap.metal_allocated_bytes}",
            "# HELP metal_lm_process_footprint_bytes Process physical memory footprint (Mach).",
            "# TYPE metal_lm_process_footprint_bytes gauge",
            f"metal_lm_process_footprint_bytes {snap.process_footprint_bytes}",
        ]
        return PlainTextResponse(
            "\n".join(lines) + "\n",
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    async def chat_completions(request: Request) -> Response:
        req_id = _request_id(request, "chatcmpl")
        rt = _get_runtime()
        if rt is None:
            return _not_ready_response(req_id)
        if err := _check_auth(request, rt):
            return err

        body, body_err = await _read_json_body(request, max_body_bytes, req_id)
        if body_err is not None or body is None:
            return body_err or _openai_error("Invalid JSON body.", headers={"X-Request-Id": req_id})

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return _openai_error("'messages' must be a non-empty array.", headers={"X-Request-Id": req_id})
        if any(not isinstance(m, dict) for m in messages):
            return _openai_error("Each item in 'messages' must be an object.", headers={"X-Request-Id": req_id})

        tools = body.get("tools")
        if tools is not None and (not isinstance(tools, list) or any(not isinstance(t, dict) for t in tools)):
            return _openai_error("'tools' must be an array of objects.", headers={"X-Request-Id": req_id})
        tool_choice = body.get("tool_choice")
        has_tools = bool(tools) and tool_choice != "none"
        allowed_tool_names: list[str] = []
        if has_tools:
            for t in tools or ():
                fn = t.get("function") if isinstance(t.get("function"), dict) else t
                name = fn.get("name")
                if isinstance(name, str) and name.strip():
                    allowed_tool_names.append(name.strip())

        try:
            stream = _parse_bool(body, "stream", False)
            stream_options = body.get("stream_options")
            if stream_options is None:
                include_usage = False
            elif isinstance(stream_options, dict):
                include_usage = _parse_bool(stream_options, "include_usage", False)
            else:
                raise ValueError("'stream_options' must be an object.")
            opts = _build_gen_options(body, rt.default_max_tokens)
            prompt, images = format_openai_messages_mm(
                chat_template=rt.engine.info.chat_template,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                add_generation_prompt=True,
            )
            if images and not rt.engine.info.has_vision:
                return _openai_error(
                    "This model does not support image inputs.",
                    status_code=400,
                    err_type="invalid_request_error",
                    code="vision_not_supported",
                    headers={"X-Request-Id": req_id},
                )
            if "\x00" in prompt:
                raise ValueError("Prompt must not contain NUL bytes.")
        except ValueError as exc:
            return _openai_error(str(exc), headers={"X-Request-Id": req_id})
        except Exception as exc:
            logger.exception("Failed to prepare chat prompt req_id=%s", req_id, exc_info=exc)
            return _openai_error(
                "Failed to prepare prompt/options.",
                headers={"X-Request-Id": req_id},
            )

        if overloaded := _check_capacity(rt, req_id):
            return overloaded

        created = int(time.time())
        model_id = str(body.get("model") or rt.served_model_name)

        if not stream:
            rt.requests_total += 1
            rt.queued += 1
            acquired = False
            try:
                async with rt.gpu_lock:
                    rt.queued -= 1
                    acquired = True
                    if await request.is_disconnected():
                        rt.cancelled_total += 1
                        return Response(status_code=499, headers={"X-Request-Id": req_id})
                    rt.in_flight += 1
                    slot = rt.select_slot(prompt)
                    try:
                        if images:
                            raw_text, stats = await asyncio.to_thread(
                                slot.session.generate_mm,
                                prompt,
                                images,
                                opts,
                                None,
                                rt.record_telemetry if rt.recorder is not None else None,
                            )
                        else:
                            raw_text, stats = await asyncio.to_thread(
                                slot.session.generate,
                                prompt,
                                opts,
                                None,
                                rt.record_telemetry if rt.recorder is not None else None,
                            )
                        rt.mark_slot_used(slot, prompt + raw_text)
                        rt.record_completion_stats(stats)
                    except MetalLMError as exc:
                        rt.errors_total += 1
                        return _classify_engine_error(exc, req_id)
                    finally:
                        rt.in_flight -= 1
            finally:
                if not acquired:
                    rt.queued = max(0, rt.queued - 1)

            parser = ToolCallStreamParser(enabled=has_tools, allowed_names=allowed_tool_names)
            t1, c1 = parser.feed(raw_text)
            t2, c2 = parser.finalize()
            content_text = (t1 + t2).strip() if (c1 or c2) else (t1 + t2)
            all_calls = c1 + c2

            logger.info(
                "chat_completion req_id=%s slot=%d prompt=%d cached=%d gen=%d ttft_ms=%.1f decode_tps=%.1f stop=%s",
                req_id,
                slot.slot_id,
                stats.prompt_tokens,
                stats.cached_prefix_tokens,
                stats.generated_tokens,
                stats.ttft_ms,
                stats.decode_tok_per_s,
                stats.stop_reason,
            )

            msg_obj: dict[str, Any] = {
                "role": "assistant",
                "content": content_text if content_text else (None if all_calls else ""),
            }
            if all_calls:
                msg_obj["tool_calls"] = [tc.to_openai_dict() for tc in all_calls]

            return JSONResponse(
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": msg_obj,
                            "finish_reason": _finish_reason(stats, bool(all_calls)),
                        }
                    ],
                    "usage": _usage_dict(stats),
                },
                headers={"X-Request-Id": req_id},
            )

        # Streaming SSE response with real-time tool-call parsing & cooperative cancellation
        async def _sse_stream() -> AsyncIterator[str]:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
            cancel_event = threading.Event()
            parser = ToolCallStreamParser(enabled=has_tools, allowed_names=allowed_tool_names)

            def _emit_chunk(delta: dict[str, Any], finish: str | None = None) -> str:
                payload = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": finish,
                        }
                    ],
                }
                return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            def _emit_tool_calls(calls: list[ParsedToolCall]) -> list[str]:
                frames: list[str] = []
                for tc in calls:
                    frames.append(
                        _emit_chunk(
                            {
                                "tool_calls": [
                                    {
                                        "index": tc.index,
                                        "id": tc.id,
                                        "type": "function",
                                        "function": {
                                            "name": tc.name,
                                            "arguments": tc.arguments,
                                        },
                                    }
                                ]
                            }
                        )
                    )
                return frames

            rt.requests_total += 1
            rt.queued += 1
            acquired = False
            try:
                async with rt.gpu_lock:
                    rt.queued -= 1
                    acquired = True
                    if await request.is_disconnected():
                        rt.cancelled_total += 1
                        return
                    rt.in_flight += 1
                    slot = rt.select_slot(prompt)
                    generated_parts: list[str] = []
                    try:
                        # Initial role frame per OpenAI SSE convention
                        yield _emit_chunk({"role": "assistant", "content": ""})

                        def _worker() -> None:
                            def _push(item: tuple[str, Any]) -> bool:
                                try:
                                    loop.call_soon_threadsafe(queue.put_nowait, item)
                                    return True
                                except RuntimeError:
                                    cancel_event.set()
                                    return False

                            def _on_token(chunk: str, _tid: int) -> bool:
                                if cancel_event.is_set():
                                    return False
                                if chunk:
                                    generated_parts.append(chunk)
                                    if not _push(("token", chunk)):
                                        return False
                                return not cancel_event.is_set()

                            try:
                                if images:
                                    _, stats = slot.session.generate_mm(
                                        prompt,
                                        images,
                                        options=opts,
                                        on_token=_on_token,
                                        on_telemetry=rt.record_telemetry if rt.recorder is not None else None,
                                    )
                                else:
                                    _, stats = slot.session.generate(
                                        prompt,
                                        options=opts,
                                        on_token=_on_token,
                                        on_telemetry=rt.record_telemetry if rt.recorder is not None else None,
                                    )
                                _push(("done", stats))
                            except MetalLMError as exc:
                                low = str(exc).lower()
                                if "exceeds session max_ctx" in low or "kv cache overflow" in low or "exceed limit" in low:
                                    _push(("error", ("invalid_request_error", "context_length_exceeded", str(exc))))
                                elif (
                                    "does not support image" in low
                                    or "failed to decode image" in low
                                    or "image placeholder" in low
                                ):
                                    _push(("error", ("invalid_request_error", "invalid_request", str(exc))))
                                else:
                                    logger.exception("Streaming inference error req_id=%s", req_id, exc_info=exc)
                                    _push(("error", ("server_error", "internal_error", "Internal inference error.")))
                            except Exception as exc:
                                logger.exception("Streaming worker error req_id=%s", req_id, exc_info=exc)
                                _push(("error", ("server_error", "internal_error", "Internal server error.")))

                        thread = threading.Thread(target=_worker, daemon=True)
                        thread.start()

                        try:
                            while True:
                                if await request.is_disconnected():
                                    cancel_event.set()
                                    slot.session.cancel()
                                    rt.cancelled_total += 1
                                    break
                                try:
                                    kind, payload = await asyncio.wait_for(queue.get(), timeout=0.1)
                                except asyncio.TimeoutError:
                                    continue

                                if kind == "token":
                                    safe_text, calls = parser.feed(payload)
                                    if safe_text:
                                        yield _emit_chunk({"content": safe_text})
                                    for frame in _emit_tool_calls(calls):
                                        yield frame
                                elif kind == "done":
                                    rem_text, rem_calls = parser.finalize()
                                    if rem_text:
                                        yield _emit_chunk({"content": rem_text})
                                    for frame in _emit_tool_calls(rem_calls):
                                        yield frame
                                    stats_obj: GenStats = payload
                                    rt.mark_slot_used(slot, prompt + "".join(generated_parts))
                                    rt.record_completion_stats(stats_obj)
                                    logger.info(
                                        "chat_completion_stream req_id=%s slot=%d prompt=%d cached=%d gen=%d ttft_ms=%.1f decode_tps=%.1f stop=%s",
                                        req_id,
                                        slot.slot_id,
                                        stats_obj.prompt_tokens,
                                        stats_obj.cached_prefix_tokens,
                                        stats_obj.generated_tokens,
                                        stats_obj.ttft_ms,
                                        stats_obj.decode_tok_per_s,
                                        stats_obj.stop_reason,
                                    )
                                    yield _emit_chunk(
                                        {},
                                        finish=_finish_reason(stats_obj, bool(parser.tool_calls)),
                                    )
                                    if include_usage:
                                        usage_chunk = {
                                            "id": req_id,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": model_id,
                                            "choices": [],
                                            "usage": _usage_dict(stats_obj),
                                        }
                                        yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"
                                    yield "data: [DONE]\n\n"
                                    break
                                elif kind == "error":
                                    err_type, err_code, err_msg = payload
                                    if err_type == "server_error":
                                        rt.errors_total += 1
                                    err_chunk = {
                                        "error": {
                                            "message": err_msg,
                                            "type": err_type,
                                            "param": None,
                                            "code": err_code,
                                        }
                                    }
                                    yield f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\n"
                                    yield "data: [DONE]\n\n"
                                    break
                        finally:
                            cancel_event.set()
                            slot.session.cancel()
                            while thread.is_alive():
                                try:
                                    await asyncio.to_thread(thread.join, 1.0)
                                except asyncio.CancelledError:
                                    continue
                    finally:
                        rt.in_flight -= 1
            finally:
                if not acquired:
                    rt.queued = max(0, rt.queued - 1)

        return StreamingResponse(
            _sse_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Request-Id": req_id,
            },
        )

    async def text_completions(request: Request) -> Response:
        req_id = _request_id(request, "cmpl")
        rt = _get_runtime()
        if rt is None:
            return _not_ready_response(req_id)
        if err := _check_auth(request, rt):
            return err

        body, body_err = await _read_json_body(request, max_body_bytes, req_id)
        if body_err is not None or body is None:
            return body_err or _openai_error("Invalid JSON body.", headers={"X-Request-Id": req_id})

        raw_prompt = body.get("prompt")
        if isinstance(raw_prompt, str):
            prompt = raw_prompt
        elif isinstance(raw_prompt, list):
            if len(raw_prompt) != 1 or not isinstance(raw_prompt[0], str):
                return _openai_error(
                    "'prompt' array must contain exactly one string.",
                    headers={"X-Request-Id": req_id},
                )
            prompt = raw_prompt[0]
        else:
            return _openai_error(
                "'prompt' must be a non-empty string.",
                headers={"X-Request-Id": req_id},
            )
        if not prompt:
            return _openai_error("'prompt' must be a non-empty string.", headers={"X-Request-Id": req_id})
        if "\x00" in prompt:
            return _openai_error("'prompt' must not contain NUL bytes.", headers={"X-Request-Id": req_id})

        try:
            stream = _parse_bool(body, "stream", False)
            stream_options = body.get("stream_options")
            if stream_options is None:
                include_usage = False
            elif isinstance(stream_options, dict):
                include_usage = _parse_bool(stream_options, "include_usage", False)
            else:
                raise ValueError("'stream_options' must be an object.")
            opts = _build_gen_options(body, rt.default_max_tokens)
        except ValueError as exc:
            return _openai_error(str(exc), headers={"X-Request-Id": req_id})

        if overloaded := _check_capacity(rt, req_id):
            return overloaded

        created = int(time.time())
        model_id = str(body.get("model") or rt.served_model_name)

        if not stream:
            rt.requests_total += 1
            rt.queued += 1
            acquired = False
            try:
                async with rt.gpu_lock:
                    rt.queued -= 1
                    acquired = True
                    if await request.is_disconnected():
                        rt.cancelled_total += 1
                        return Response(status_code=499, headers={"X-Request-Id": req_id})
                    rt.in_flight += 1
                    slot = rt.select_slot(prompt)
                    try:
                        text, stats = await asyncio.to_thread(
                            slot.session.generate,
                            prompt,
                            opts,
                            None,
                            rt.record_telemetry if rt.recorder is not None else None,
                        )
                        rt.mark_slot_used(slot, prompt + text)
                        rt.record_completion_stats(stats)
                    except MetalLMError as exc:
                        rt.errors_total += 1
                        return _classify_engine_error(exc, req_id)
                    finally:
                        rt.in_flight -= 1
            finally:
                if not acquired:
                    rt.queued = max(0, rt.queued - 1)

            return JSONResponse(
                {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "text": text,
                            "index": 0,
                            "finish_reason": _finish_reason(stats, False),
                        }
                    ],
                    "usage": _usage_dict(stats),
                },
                headers={"X-Request-Id": req_id},
            )

        async def _sse_cmpl() -> AsyncIterator[str]:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
            cancel_event = threading.Event()

            def _frame(text: str, finish: str | None = None) -> str:
                return (
                    "data: "
                    + json.dumps(
                        {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{"text": text, "index": 0, "finish_reason": finish}],
                        },
                        ensure_ascii=False,
                    )
                    + "\n\n"
                )

            rt.requests_total += 1
            rt.queued += 1
            acquired = False
            try:
                async with rt.gpu_lock:
                    rt.queued -= 1
                    acquired = True
                    if await request.is_disconnected():
                        rt.cancelled_total += 1
                        return
                    rt.in_flight += 1
                    slot = rt.select_slot(prompt)
                    generated_parts: list[str] = []
                    try:
                        def _worker() -> None:
                            def _push(item: tuple[str, Any]) -> bool:
                                try:
                                    loop.call_soon_threadsafe(queue.put_nowait, item)
                                    return True
                                except RuntimeError:
                                    cancel_event.set()
                                    return False

                            def _on_token(chunk: str, _tid: int) -> bool:
                                if cancel_event.is_set():
                                    return False
                                if chunk:
                                    generated_parts.append(chunk)
                                    if not _push(("token", chunk)):
                                        return False
                                return not cancel_event.is_set()

                            try:
                                _, stats = slot.session.generate(
                                    prompt,
                                    options=opts,
                                    on_token=_on_token,
                                    on_telemetry=rt.record_telemetry if rt.recorder is not None else None,
                                )
                                _push(("done", stats))
                            except MetalLMError as exc:
                                low = str(exc).lower()
                                if "exceeds session max_ctx" in low or "kv cache overflow" in low or "exceed limit" in low:
                                    _push(("error", ("invalid_request_error", "context_length_exceeded", str(exc))))
                                else:
                                    logger.exception("Streaming completion error req_id=%s", req_id, exc_info=exc)
                                    _push(("error", ("server_error", "internal_error", "Internal inference error.")))
                            except Exception as exc:
                                logger.exception("Streaming completion worker error req_id=%s", req_id, exc_info=exc)
                                _push(("error", ("server_error", "internal_error", "Internal server error.")))

                        thread = threading.Thread(target=_worker, daemon=True)
                        thread.start()
                        try:
                            while True:
                                if await request.is_disconnected():
                                    cancel_event.set()
                                    slot.session.cancel()
                                    rt.cancelled_total += 1
                                    break
                                try:
                                    kind, payload = await asyncio.wait_for(queue.get(), timeout=0.1)
                                except asyncio.TimeoutError:
                                    continue

                                if kind == "token":
                                    yield _frame(payload)
                                elif kind == "done":
                                    stats_obj: GenStats = payload
                                    rt.mark_slot_used(slot, prompt + "".join(generated_parts))
                                    rt.record_completion_stats(stats_obj)
                                    yield _frame("", finish=_finish_reason(stats_obj, False))
                                    if include_usage:
                                        usage_chunk = {
                                            "id": req_id,
                                            "object": "text_completion",
                                            "created": created,
                                            "model": model_id,
                                            "choices": [],
                                            "usage": _usage_dict(stats_obj),
                                        }
                                        yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"
                                    yield "data: [DONE]\n\n"
                                    break
                                elif kind == "error":
                                    err_type, err_code, err_msg = payload
                                    if err_type == "server_error":
                                        rt.errors_total += 1
                                    err_chunk = {
                                        "error": {
                                            "message": err_msg,
                                            "type": err_type,
                                            "param": None,
                                            "code": err_code,
                                        }
                                    }
                                    yield f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\n"
                                    yield "data: [DONE]\n\n"
                                    break
                        finally:
                            cancel_event.set()
                            slot.session.cancel()
                            while thread.is_alive():
                                try:
                                    await asyncio.to_thread(thread.join, 1.0)
                                except asyncio.CancelledError:
                                    continue
                    finally:
                        rt.in_flight -= 1
            finally:
                if not acquired:
                    rt.queued = max(0, rt.queued - 1)

        return StreamingResponse(
            _sse_cmpl(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Request-Id": req_id,
            },
        )

    async def decisions_endpoint(request: Request) -> Response:
        req_id = _request_id(request, "dec")
        rt = _get_runtime()
        if rt is None:
            return _not_ready_response(req_id)
        if err := _check_auth(request, rt):
            return err

        body, body_err = await _read_json_body(request, max_body_bytes, req_id)
        if body_err is not None or body is None:
            return body_err or _openai_error("Invalid JSON body.", headers={"X-Request-Id": req_id})

        temp_override: float | None = None
        if body.get("temperature") is not None:
            try:
                temp_override = _parse_finite_float(body, "temperature", 1.0)
                if temp_override <= 0.0:
                    raise ValueError("'temperature' must be positive.")
            except ValueError as exc:
                return _openai_error(str(exc), headers={"X-Request-Id": req_id})

        if overloaded := _check_capacity(rt, req_id):
            return overloaded

        rt.requests_total += 1
        rt.queued += 1
        acquired = False
        try:
            async with rt.gpu_lock:
                rt.queued -= 1
                acquired = True
                if await request.is_disconnected():
                    rt.cancelled_total += 1
                    return Response(status_code=499, headers={"X-Request-Id": req_id})
                rt.in_flight += 1
                slot = rt.select_lru_slot()
                slot.last_prompt = ""
                try:
                    summary, details = await asyncio.to_thread(
                        evaluate_decisions,
                        rt.engine,
                        slot.session,
                        body,
                        rt.decision_config,
                        temp_override,
                    )
                    slot.last_used = time.monotonic()
                    rt.refresh_slot_telemetry(slot)
                    rt.total_prompt_tokens += int(summary["usage"]["input_tokens"])
                except MetalLMError as exc:
                    msg = str(exc)
                    if (
                        "Decision request" in msg
                        or "Question '" in msg
                        or "Option label '" in msg
                        or "Temperature must be" in msg
                        or "must not contain NUL bytes" in msg
                        or "readout_token_id" in msg
                        or "state_end_token_id" in msg
                    ):
                        return _openai_error(msg, status_code=400, headers={"X-Request-Id": req_id})
                    rt.errors_total += 1
                    return _classify_engine_error(exc, req_id)
                finally:
                    rt.in_flight -= 1
        finally:
            if not acquired:
                rt.queued = max(0, rt.queued - 1)

        return JSONResponse(
            {
                "id": req_id,
                "object": "decision",
                "model": rt.served_model_name,
                **summary,
                "details": {
                    d.name: {
                        "type": d.kind,
                        "answer": d.answer,
                        "confidence": round(d.confidence, 6),
                        "probabilities": {k: round(v, 6) for k, v in d.probabilities.items()},
                        "input_tokens": d.input_tokens,
                        "wall_ms": round(d.wall_ms, 2),
                        "gpu_ms": round(d.gpu_ms, 2),
                    }
                    for d in details
                },
            },
            headers={"X-Request-Id": req_id},
        )

    async def _unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
        req_id = _request_id(request, "err")
        logger.exception("Unhandled server exception req_id=%s", req_id, exc_info=exc)
        return _openai_error(
            "Internal server error.",
            status_code=500,
            err_type="server_error",
            code="internal_error",
            headers={"X-Request-Id": req_id},
        )

    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/metrics", get_metrics, methods=["GET"]),
        Route("/v1/models", list_models, methods=["GET"]),
        Route("/v1/models/{model_id:path}", retrieve_model, methods=["GET"]),
        Route("/v1/telemetry", get_telemetry, methods=["GET"]),
        Route("/v1/chat/completions", chat_completions, methods=["POST"]),
        Route("/v1/completions", text_completions, methods=["POST"]),
        Route("/v1/decisions", decisions_endpoint, methods=["POST"]),
    ]
    app = Starlette(
        routes=routes,
        lifespan=lifespan,
        exception_handlers={Exception: _unhandled_exception},
    )

    class _SecurityHeadersMiddleware:
        def __init__(self, asgi_app: Any) -> None:
            self.app = asgi_app

        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            if scope["type"] != "http":
                await self.app(scope, receive, send)
                return

            async def _send_with_headers(message: Any) -> None:
                if message["type"] == "http.response.start":
                    headers = list(message.get("headers") or [])
                    if not any(k.lower() == b"x-content-type-options" for k, _ in headers):
                        headers.append((b"x-content-type-options", b"nosniff"))
                    message = {**message, "headers": headers}
                await send(message)

            await self.app(scope, receive, _send_with_headers)

    app.add_middleware(_SecurityHeadersMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-Id"],
        expose_headers=["X-Request-Id"],
    )
    return app
