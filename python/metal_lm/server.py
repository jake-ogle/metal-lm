"""OpenAI-compatible local HTTP / SSE server for agent harnesses (pi, Aider, OpenCode, SDKs)."""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, AsyncIterator

from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .native import Engine, GenOptions, GenStats, MetalLMError, Session, TelemetrySnapshot
from .telemetry import TelemetryRecorder
from .tools import ParsedToolCall, ToolCallStreamParser, format_openai_messages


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
        return [str(s) for s in raw_stop if s]
    return []


def _build_gen_options(body: dict[str, Any], default_max_tokens: int) -> GenOptions:
    raw_max = body.get("max_completion_tokens")
    if raw_max is None:
        raw_max = body.get("max_tokens")
    max_tokens = int(raw_max) if raw_max is not None else default_max_tokens
    max_tokens = max(1, max_tokens)

    temperature = float(body.get("temperature", 0.7))
    top_p = float(body.get("top_p", 0.95))
    top_k = int(body.get("top_k", 40))
    repeat_penalty = float(body.get("repetition_penalty", body.get("repeat_penalty", 1.0)))
    seed = int(body["seed"]) if body.get("seed") is not None else int(time.time_ns() & 0x7FFFFFFF)
    stops = _parse_stop_sequences(body.get("stop"))

    return GenOptions(
        max_tokens=max_tokens,
        temperature=max(0.0, temperature),
        top_k=max(0, top_k),
        top_p=min(1.0, max(0.01, top_p)),
        repeat_penalty=max(0.1, repeat_penalty),
        seed=seed,
        skip_special_tokens=True,
        stop_sequences=stops,
    )


def _openai_error(message: str, status_code: int = 400, err_type: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": err_type, "param": None, "code": None}},
        status_code=status_code,
    )


class ServerRuntime:
    """Owns the loaded Metal Engine, persistent KV-reusing Session, and serialization lock."""

    def __init__(
        self,
        engine: Engine,
        served_model_name: str,
        max_ctx: int = 16384,
        default_max_tokens: int = 2048,
        api_key: str | None = None,
        telemetry_log: Path | None = None,
        owns_engine: bool = True,
    ) -> None:
        self.engine = engine
        self.served_model_name = served_model_name
        self.max_ctx = max_ctx
        self.default_max_tokens = default_max_tokens
        self.api_key = api_key
        self._owns_engine = owns_engine
        self.created_at = int(time.time())

        self.session: Session = engine.create_session(max_ctx=max_ctx)
        self.recorder: TelemetryRecorder | None = (
            TelemetryRecorder(engine.info, log_path=telemetry_log) if telemetry_log else None
        )
        self.gpu_lock = asyncio.Lock()

    def close(self) -> None:
        if self.recorder is not None:
            self.recorder.close()
            self.recorder = None
        self.session.close()
        if self._owns_engine:
            self.engine.close()

    def record_telemetry(self, snap: TelemetrySnapshot) -> None:
        if self.recorder is not None:
            self.recorder.record(snap, event="prefill" if snap.token_index == 0 else "decode")


def create_app(
    model_dir: Path | None = None,
    *,
    engine: Engine | None = None,
    served_model_name: str | None = None,
    max_ctx: int = 16384,
    default_max_tokens: int = 2048,
    api_key: str | None = None,
    telemetry_log: Path | None = None,
) -> Starlette:
    """Create the OpenAI-compatible Starlette ASGI app backed by `metal-lm`."""
    if engine is None and model_dir is None:
        raise ValueError("Provide either model_dir or an already-loaded Engine.")

    model_label = served_model_name or (model_dir.name if model_dir is not None else "metal-lm")
    runtime_holder: dict[str, ServerRuntime] = {}

    def _get_runtime() -> ServerRuntime:
        return runtime_holder["rt"]

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        owns = engine is None
        eng = engine if engine is not None else Engine.load(model_dir)  # type: ignore[arg-type]
        rt = ServerRuntime(
            engine=eng,
            served_model_name=model_label,
            max_ctx=max_ctx,
            default_max_tokens=default_max_tokens,
            api_key=api_key,
            telemetry_log=telemetry_log,
            owns_engine=owns,
        )
        runtime_holder["rt"] = rt
        try:
            yield
        finally:
            rt.close()
            runtime_holder.pop("rt", None)

    def _check_auth(request: Request, rt: ServerRuntime) -> JSONResponse | None:
        if not rt.api_key:
            return None
        auth = request.headers.get("authorization") or ""
        if auth != f"Bearer {rt.api_key}":
            return _openai_error("Invalid API key.", status_code=401, err_type="authentication_error")
        return None

    async def health(_request: Request) -> JSONResponse:
        rt = _get_runtime()
        i = rt.engine.info
        return JSONResponse(
            {
                "status": "ok",
                "model": rt.served_model_name,
                "device": i.device_name,
                "architecture": i.architecture or i.model_type,
                "dtype": i.dtype,
                "max_ctx": rt.max_ctx,
                "is_causal": i.is_causal,
            }
        )

    async def list_models(request: Request) -> JSONResponse:
        rt = _get_runtime()
        if err := _check_auth(request, rt):
            return err
        i = rt.engine.info
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": rt.served_model_name,
                        "object": "model",
                        "created": rt.created_at,
                        "owned_by": "metal-lm",
                        "context_window": rt.max_ctx,
                        "max_model_len": i.max_position_embeddings,
                        "dtype": i.dtype,
                        "architecture": i.architecture or i.model_type,
                    }
                ],
            }
        )

    async def get_telemetry(request: Request) -> JSONResponse:
        rt = _get_runtime()
        if err := _check_auth(request, rt):
            return err
        snap = rt.session.telemetry()
        payload = asdict(snap)
        payload["kv_utilization_pct"] = round(snap.kv_utilization_pct, 2)
        payload["prefix_reuse_pct"] = round(snap.prefix_reuse_pct, 2)
        payload["weight_mb"] = round(snap.weight_mb, 2)
        payload["kv_mb"] = round(snap.kv_mb, 2)
        payload["metal_allocated_mb"] = round(snap.metal_allocated_mb, 2)
        payload["metal_max_working_set_mb"] = round(snap.metal_max_working_set_mb, 2)
        payload["process_footprint_mb"] = round(snap.process_footprint_mb, 2)
        return JSONResponse(payload)

    async def chat_completions(request: Request) -> Response:
        rt = _get_runtime()
        if err := _check_auth(request, rt):
            return err

        try:
            body = await request.json()
        except Exception as exc:
            return _openai_error(f"Invalid JSON body: {exc}")

        if not isinstance(body, dict):
            return _openai_error("Request body must be a JSON object.")

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return _openai_error("'messages' must be a non-empty array.")

        tools = body.get("tools")
        tool_choice = body.get("tool_choice")
        has_tools = bool(tools) and tool_choice != "none"
        stream = bool(body.get("stream", False))
        stream_options = body.get("stream_options") or {}
        include_usage = bool(stream_options.get("include_usage", False))

        try:
            opts = _build_gen_options(body, rt.default_max_tokens)
            prompt = format_openai_messages(
                chat_template=rt.engine.info.chat_template,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                add_generation_prompt=True,
            )
        except Exception as exc:
            return _openai_error(f"Failed to prepare prompt/options: {exc}")

        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        model_id = str(body.get("model") or rt.served_model_name)

        if not stream:
            async with rt.gpu_lock:
                try:
                    raw_text, stats = await asyncio.to_thread(
                        rt.session.generate,
                        prompt,
                        opts,
                        None,
                        rt.record_telemetry if rt.recorder is not None else None,
                    )
                except MetalLMError as exc:
                    return _openai_error(str(exc), status_code=500, err_type="server_error")

            parser = ToolCallStreamParser(enabled=has_tools)
            t1, c1 = parser.feed(raw_text)
            t2, c2 = parser.finalize()
            content_text = (t1 + t2).strip() if (c1 or c2) else (t1 + t2)
            all_calls = c1 + c2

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
                }
            )

        # Streaming SSE response with real-time tool-call parsing & disconnect cancellation
        async def _sse_stream() -> AsyncIterator[str]:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
            cancel_event = threading.Event()
            parser = ToolCallStreamParser(enabled=has_tools)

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

            async with rt.gpu_lock:
                # Initial role frame per OpenAI SSE convention
                yield _emit_chunk({"role": "assistant", "content": ""})

                def _worker() -> None:
                    def _on_token(chunk: str, _tid: int) -> bool:
                        if cancel_event.is_set():
                            return False
                        if chunk:
                            loop.call_soon_threadsafe(queue.put_nowait, ("token", chunk))
                        return not cancel_event.is_set()

                    try:
                        _, stats = rt.session.generate(
                            prompt,
                            options=opts,
                            on_token=_on_token,
                            on_telemetry=rt.record_telemetry if rt.recorder is not None else None,
                        )
                        loop.call_soon_threadsafe(queue.put_nowait, ("done", stats))
                    except Exception as exc:
                        loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))

                thread = threading.Thread(target=_worker, daemon=True)
                thread.start()

                try:
                    while True:
                        if await request.is_disconnected():
                            cancel_event.set()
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
                            err_chunk = {"error": {"message": payload, "type": "server_error"}}
                            yield f"data: {json.dumps(err_chunk, ensure_ascii=False)}\n\n"
                            yield "data: [DONE]\n\n"
                            break
                finally:
                    cancel_event.set()
                    await asyncio.to_thread(thread.join)

        return StreamingResponse(
            _sse_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def text_completions(request: Request) -> Response:
        rt = _get_runtime()
        if err := _check_auth(request, rt):
            return err

        try:
            body = await request.json()
        except Exception as exc:
            return _openai_error(f"Invalid JSON body: {exc}")

        raw_prompt = body.get("prompt")
        if isinstance(raw_prompt, list):
            prompt = str(raw_prompt[0]) if raw_prompt else ""
        else:
            prompt = str(raw_prompt or "")
        if not prompt:
            return _openai_error("'prompt' must be a non-empty string.")

        stream = bool(body.get("stream", False))
        opts = _build_gen_options(body, rt.default_max_tokens)
        req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        model_id = str(body.get("model") or rt.served_model_name)

        if not stream:
            async with rt.gpu_lock:
                try:
                    text, stats = await asyncio.to_thread(
                        rt.session.generate,
                        prompt,
                        opts,
                        None,
                        rt.record_telemetry if rt.recorder is not None else None,
                    )
                except MetalLMError as exc:
                    return _openai_error(str(exc), status_code=500, err_type="server_error")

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
                }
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

            async with rt.gpu_lock:
                def _worker() -> None:
                    def _on_token(chunk: str, _tid: int) -> bool:
                        if cancel_event.is_set():
                            return False
                        if chunk:
                            loop.call_soon_threadsafe(queue.put_nowait, ("token", chunk))
                        return not cancel_event.is_set()

                    try:
                        _, stats = rt.session.generate(
                            prompt,
                            options=opts,
                            on_token=_on_token,
                            on_telemetry=rt.record_telemetry if rt.recorder is not None else None,
                        )
                        loop.call_soon_threadsafe(queue.put_nowait, ("done", stats))
                    except Exception as exc:
                        loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))

                thread = threading.Thread(target=_worker, daemon=True)
                thread.start()
                try:
                    while True:
                        if await request.is_disconnected():
                            cancel_event.set()
                            break
                        try:
                            kind, payload = await asyncio.wait_for(queue.get(), timeout=0.1)
                        except asyncio.TimeoutError:
                            continue

                        if kind == "token":
                            yield _frame(payload)
                        elif kind == "done":
                            yield _frame("", finish=_finish_reason(payload, False))
                            yield "data: [DONE]\n\n"
                            break
                        elif kind == "error":
                            yield f"data: {json.dumps({'error': {'message': payload}})}\n\n"
                            yield "data: [DONE]\n\n"
                            break
                finally:
                    cancel_event.set()
                    await asyncio.to_thread(thread.join)

        return StreamingResponse(
            _sse_cmpl(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/v1/models", list_models, methods=["GET"]),
        Route("/v1/telemetry", get_telemetry, methods=["GET"]),
        Route("/v1/chat/completions", chat_completions, methods=["POST"]),
        Route("/v1/completions", text_completions, methods=["POST"]),
    ]
    app = Starlette(routes=routes, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app
