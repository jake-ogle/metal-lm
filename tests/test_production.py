"""Offline-capable unit & HTTP tests for local/production server, tools, telemetry, and hub."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Callable, Sequence

import pytest
from starlette.testclient import TestClient

from metal_lm import (
    EngineInfo,
    GenOptions,
    GenStats,
    MetalLMError,
    TelemetryRecorder,
    TelemetrySnapshot,
    ToolCallStreamParser,
    check_config_compatibility,
    create_app,
    remove_local_model,
)


def _sample_engine_info(*, is_causal: bool = True) -> EngineInfo:
    return EngineInfo(
        device_name="Apple M4",
        model_type="qwen3",
        architecture="Qwen3ForCausalLM",
        dtype="Q4_G64 (BF16)",
        chat_template="chatml",
        vocab_size=151936,
        hidden_size=2560,
        intermediate_size=6912,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=32768,
        quant_bits=4,
        quant_group_size=64,
        weight_bytes=2_500_000_000,
        load_ms=42.0,
        is_causal=is_causal,
    )


def _sample_telemetry(kv_used: int = 12, max_ctx: int = 1024) -> TelemetrySnapshot:
    return TelemetrySnapshot(
        turn_index=1,
        token_index=4,
        kv_used_tokens=kv_used,
        kv_max_ctx=max_ctx,
        prompt_tokens=10,
        cached_prefix_tokens=4,
        prefill_tokens=6,
        ttft_ms=12.5,
        prefill_ms=10.0,
        prefill_tok_per_s=600.0,
        last_token_wall_ms=8.0,
        last_token_gpu_ms=7.5,
        inst_tok_per_s=125.0,
        avg_tok_per_s=120.0,
        peak_tok_per_s=140.0,
        gpu_min_ms=7.0,
        gpu_p50_ms=7.5,
        gpu_p90_ms=8.2,
        inst_eff_gbps=85.0,
        weight_bytes=2_500_000_000,
        kv_bytes=16_777_216,
        metal_allocated_bytes=3_000_000_000,
        metal_max_working_set_bytes=16_000_000_000,
        process_footprint_bytes=3_200_000_000,
        total_tokens_generated=10,
        total_cached_prefix_tokens=4,
        total_prompt_tokens=10,
    )


class _FakeSession:
    def __init__(self, slot_idx: int, max_ctx: int, delay_s: float = 0.0) -> None:
        self.slot_idx = slot_idx
        self.max_ctx = max_ctx
        self.delay_s = delay_s
        self.cached_tokens = 0
        self.kv_bytes = 16 * 1024 * 1024
        self.cancelled = False
        self.last_options: GenOptions | None = None
        self.calls: list[str] = []

    def cancel(self) -> None:
        self.cancelled = True

    def reset(self) -> None:
        self.cached_tokens = 0

    def close(self) -> None:
        pass

    def telemetry(self) -> TelemetrySnapshot:
        return _sample_telemetry(kv_used=self.cached_tokens, max_ctx=self.max_ctx)

    def generate(
        self,
        prompt: str,
        options: GenOptions | None = None,
        on_token: Callable[[str, int], bool | None] | None = None,
        on_telemetry: Callable[[TelemetrySnapshot], None] | None = None,
    ) -> tuple[str, GenStats]:
        self.cancelled = False
        self.last_options = options
        self.calls.append(prompt)

        if len(prompt) > self.max_ctx:
            raise MetalLMError(
                f"Prompt length ({len(prompt)}) exceeds session max_ctx ({self.max_ctx})"
            )

        if self.delay_s > 0.0:
            time.sleep(self.delay_s)

        reply = f"slot={self.slot_idx} reply"
        if on_token is not None:
            for part in (f"slot={self.slot_idx} ", "reply"):
                if on_token(part, 1) is False:
                    break
        self.cached_tokens = min(self.max_ctx, len(prompt.split()) + 2)
        stats = GenStats(
            prompt_tokens=max(1, len(prompt.split())),
            cached_prefix_tokens=0,
            prefill_tokens=max(1, len(prompt.split())),
            generated_tokens=2,
            prefill_ms=5.0,
            prefill_gpu_ms=4.5,
            decode_ms=10.0,
            decode_gpu_ms=9.0,
            ttft_ms=5.5,
            stop_reason="cancelled" if self.cancelled else "eos",
        )
        if on_telemetry is not None:
            on_telemetry(self.telemetry())
        return reply, stats

    def score_candidates(
        self,
        token_ids: Sequence[int],
        candidate_ids: Sequence[int],
    ) -> tuple[list[float], float, float]:
        # Higher score for second option (index 1 -> "true" for noul, second choice for choice)
        scores = [float(i) * 2.0 for i in range(len(candidate_ids))]
        return scores, 3.2, 2.8


class _FakeEngine:
    def __init__(self, *, delay_s: float = 0.0, is_causal: bool = True) -> None:
        self.info = _sample_engine_info(is_causal=is_causal)
        self.delay_s = delay_s
        self.sessions: list[_FakeSession] = []

    def create_session(self, max_ctx: int = 4096) -> _FakeSession:
        sess = _FakeSession(len(self.sessions), max_ctx=max_ctx, delay_s=self.delay_s)
        self.sessions.append(sess)
        return sess

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        if len(text) == 1:
            return [ord(text)]
        return [10 + (i % 50) for i in range(max(1, len(text.split())))]

    def close(self) -> None:
        pass


def test_telemetry_recorder_bounded_memory(tmp_path: Path) -> None:
    log_file = tmp_path / "tel.jsonl"
    rec = TelemetryRecorder(_sample_engine_info(), max_points=10, max_events=5, log_path=log_file)
    snap = _sample_telemetry()
    for _ in range(20):
        rec.record(snap, event="decode")
    rec.close()

    assert rec.total_events == 20
    assert len(rec.events) == 5
    assert len(rec.tok_s_series) == 10
    # Full stream still written to disk
    assert len(log_file.read_text(encoding="utf-8").splitlines()) == 20


def test_tool_parser_shields_think_blocks_and_recovers_mistral() -> None:
    sample = (
        "<think>I should emit <tool_call>{\"name\": \"fake\"}</tool_call> later.</think>\n"
        "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"README.md\"}}\n</tool_call>"
    )
    parser = ToolCallStreamParser(enabled=True)
    text_parts: list[str] = []
    calls = []
    for ch in sample:
        t, c = parser.feed(ch)
        if t:
            text_parts.append(t)
        calls.extend(c)
    t_end, c_end = parser.finalize()
    if t_end:
        text_parts.append(t_end)
    calls.extend(c_end)

    full_text = "".join(text_parts)
    assert "<think>" in full_text
    assert "</think>" in full_text
    assert len(calls) == 1
    assert calls[0].name == "read_file"
    assert json.loads(calls[0].arguments) == {"path": "README.md"}

    # Mistral [TOOL_CALLS] followed by non-JSON text should not hang or drop content
    p_mis = ToolCallStreamParser(enabled=True)
    t1, c1 = p_mis.feed("[TOOL_CALLS] sorry, no tools needed.")
    t2, c2 = p_mis.finalize()
    assert not c1 and not c2
    assert "sorry, no tools needed." in (t1 + t2)


def test_hub_qwen3_compat_and_remove_model(tmp_path: Path) -> None:
    from metal_lm import format_openai_messages

    ok, note = check_config_compatibility(
        {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "torch_dtype": "bfloat16"}
    )
    assert ok and "qwen3" in note

    ok_g3, note_g3 = check_config_compatibility(
        {
            "model_type": "gemma3",
            "architectures": ["Gemma3ForConditionalGeneration"],
            "text_config": {"model_type": "gemma3_text", "torch_dtype": "bfloat16"},
            "quantization": {"bits": 4, "group_size": 64},
        }
    )
    assert ok_g3 and "gemma3" in note_g3 and "Q4_G64" in note_g3

    ok_moe, note_moe = check_config_compatibility(
        {
            "model_type": "qwen3_moe",
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "quantization": {"bits": 4, "group_size": 64},
        }
    )
    assert ok_moe and "MoE 128x top-8" in note_moe

    for mt in ("gemma2", "phi3", "mixtral"):
        ok_m, _ = check_config_compatibility({"model_type": mt})
        assert ok_m

    # Verify Gemma & Phi chat templates
    msgs = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
    ]
    p_gemma = format_openai_messages("gemma", msgs)
    assert "<bos><start_of_turn>user\nBe brief.\n\nHi<end_of_turn>\n<start_of_turn>model\n" == p_gemma
    p_phi = format_openai_messages("phi", msgs)
    assert "<|system|>\nBe brief.<|end|>\n<|user|>\nHi<|end|>\n<|assistant|>\n" == p_phi

    store = tmp_path / "models"
    model_dir = store / "Qwen3-4B-Q4"
    model_dir.mkdir(parents=True)
    (model_dir / "model.safetensors").write_bytes(b"\x00" * 128)

    # Path traversal must be rejected
    with pytest.raises(MetalLMError, match="Invalid model name"):
        remove_local_model("../outside", models_dir=store)

    removed, freed = remove_local_model("Qwen3-4B-Q4", models_dir=store)
    assert removed == model_dir.resolve()
    assert freed == 128
    assert not model_dir.exists()


def test_server_production_endpoints_errors_and_metrics() -> None:
    eng = _FakeEngine()
    app = create_app(
        engine=eng,  # type: ignore[arg-type]
        served_model_name="qwen3-prod",
        max_ctx=256,
        default_max_tokens=64,
        api_key="top-secret",
        kv_slots=2,
        max_queue=4,
    )

    with TestClient(app) as client:
        # 1. Enriched /health (public)
        h = client.get("/health")
        assert h.status_code == 200
        hd = h.json()
        assert hd["ready"] is True
        assert hd["kv_slots"] == 2
        assert "uptime_s" in hd

        # 2. Constant-time auth on /v1/* and /metrics
        assert client.get("/v1/models").status_code == 401
        assert client.get("/metrics").status_code == 401
        hdrs = {"Authorization": "Bearer top-secret", "X-Request-Id": "req-custom-42"}

        # 3. GET /v1/models/{id} (200 and 404)
        assert client.get("/v1/models/qwen3-prod", headers=hdrs).status_code == 200
        r404 = client.get("/v1/models/missing-model", headers=hdrs)
        assert r404.status_code == 404
        assert r404.json()["error"]["code"] == "model_not_found"

        # 4. Chat completion forwards min_p and echoes X-Request-Id
        r_ok = client.post(
            "/v1/chat/completions",
            headers=hdrs,
            json={
                "model": "qwen3-prod",
                "messages": [{"role": "user", "content": "Hello"}],
                "min_p": 0.05,
                "temperature": 0.6,
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.headers["x-request-id"] == "req-custom-42"
        assert eng.sessions[0].last_options is not None
        assert eng.sessions[0].last_options.min_p == pytest.approx(0.05)

        # 5. Context overflow returns HTTP 400 with code=context_length_exceeded (not 500!)
        r_ctx = client.post(
            "/v1/chat/completions",
            headers=hdrs,
            json={
                "model": "qwen3-prod",
                "messages": [{"role": "user", "content": "x" * 400}],
            },
        )
        assert r_ctx.status_code == 400
        assert r_ctx.json()["error"]["code"] == "context_length_exceeded"

        # 6. Malformed /v1/completions body & invalid params return 400 (not 500)
        assert client.post("/v1/completions", headers=hdrs, json=["not-a-dict"]).status_code == 400
        assert (
            client.post(
                "/v1/completions",
                headers=hdrs,
                json={"prompt": "hi", "temperature": -1.0},
            ).status_code
            == 400
        )

        # 7. Streaming /v1/completions with stream_options.include_usage
        with client.stream(
            "POST",
            "/v1/completions",
            headers=hdrs,
            json={"prompt": "hi", "stream": True, "stream_options": {"include_usage": True}},
        ) as resp:
            assert resp.status_code == 200
            frames = [
                line[len("data: ") :]
                for line in resp.iter_lines()
                if line.startswith("data: ")
            ]
            assert frames[-1] == "[DONE]"
            parsed_frames = [json.loads(f) for f in frames[:-1]]
            assert any("usage" in f for f in parsed_frames)

        # 8. Multi-slot prefix routing (two distinct conversations stay on separate slots!)
        sys_a = "System Prompt Alpha for Agent A with unique instructions."
        sys_b = "System Prompt Beta for Agent B with completely different rules."
        r_a1 = client.post(
            "/v1/chat/completions",
            headers=hdrs,
            json={"messages": [{"role": "system", "content": sys_a}, {"role": "user", "content": "t1"}]},
        )
        r_b1 = client.post(
            "/v1/chat/completions",
            headers=hdrs,
            json={"messages": [{"role": "system", "content": sys_b}, {"role": "user", "content": "t1"}]},
        )
        slot_a = r_a1.json()["choices"][0]["message"]["content"]
        slot_b = r_b1.json()["choices"][0]["message"]["content"]
        assert slot_a != slot_b

        # Follow-up for A must route back to A's slot (preserving KV prefix!)
        r_a2 = client.post(
            "/v1/chat/completions",
            headers=hdrs,
            json={
                "messages": [
                    {"role": "system", "content": sys_a},
                    {"role": "user", "content": "t1"},
                    {"role": "assistant", "content": slot_a},
                    {"role": "user", "content": "t2"},
                ]
            },
        )
        assert r_a2.json()["choices"][0]["message"]["content"] == slot_a

        # 9. POST /v1/decisions endpoint
        r_dec = client.post(
            "/v1/decisions",
            headers=hdrs,
            json={
                "state": "Order #1234 was double-charged.",
                "questions": {
                    "is_billing": {"type": "noul", "instructions": "Is this a billing issue?"},
                },
            },
        )
        assert r_dec.status_code == 200
        dec_data = r_dec.json()
        assert dec_data["object"] == "decision"
        assert dec_data["answers"]["is_billing"] is True
        assert "is_billing" in dec_data["details"]

        # Invalid decision payload returns 400
        assert client.post("/v1/decisions", headers=hdrs, json={"state": "x"}).status_code == 400

        # 10. Prometheus /metrics endpoint
        m = client.get("/metrics", headers=hdrs)
        assert m.status_code == 200
        assert "text/plain" in m.headers["content-type"]
        assert "metal_lm_requests_total" in m.text
        assert "metal_lm_tokens_generated_total" in m.text
        assert "metal_lm_metal_allocated_bytes" in m.text


def test_server_backpressure_returns_503() -> None:
    eng = _FakeEngine(delay_s=0.25)
    app = create_app(
        engine=eng,  # type: ignore[arg-type]
        served_model_name="qwen3-busy",
        max_ctx=256,
        max_queue=1,
    )

    statuses: list[int] = []

    def _fire(client: TestClient) -> None:
        r = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "slow"}]},
        )
        statuses.append(r.status_code)

    with TestClient(app) as client:
        threads = [threading.Thread(target=_fire, args=(client,)) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert 200 in statuses
    assert 503 in statuses


def test_cli_rm_and_doctor_commands(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    store = tmp_path / "models"
    dummy = store / "Dummy-Q4"
    dummy.mkdir(parents=True)
    (dummy / "model.safetensors").write_bytes(b"\x00" * 64)

    env = dict(os.environ)
    env["METAL_LM_MODELS_DIR"] = str(store)

    proc_rm = subprocess.run(
        [sys.executable, "-m", "metal_lm.cli", "rm", "Dummy-Q4", "--yes"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Removed" in proc_rm.stdout
    assert not dummy.exists()

    # `doctor --json` always emits valid JSON report (ok=True when Metal GPU is accessible)
    proc_doc = subprocess.run(
        [sys.executable, "-m", "metal_lm.cli", "doctor", "--json"],
        env=env,
        capture_output=True,
        text=True,
    )
    report = json.loads(proc_doc.stdout)
    assert report["models_dir"] == str(store)
    assert "qwen3" in report["supported_model_types"]
    assert report["library_path"] is not None


def test_hardware_catalog_sizing_and_cli(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    from metal_lm import HardwareProfile, detect_hardware_profile, recommend_models

    # 1. Small 8 GB Mac excludes 14B/32B/70B models by default
    hw_8g = detect_hardware_profile(ram_gb_override=8.0)
    recs_8g = recommend_models(hw_8g, ctx=4096, models_dir=tmp_path)
    assert len(recs_8g) >= 3
    assert all(r.compatible for r in recs_8g)
    assert all(r.model.params_b < 10.0 for r in recs_8g)

    # 2. 24 GB Mac comfortably fits 7B-14B models, hides 70B unless include_all=True
    hw_24g = detect_hardware_profile(ram_gb_override=24.0)
    recs_24g = recommend_models(hw_24g, ctx=8192, models_dir=tmp_path)
    ids_24g = {r.model.repo_id for r in recs_24g}
    assert "mlx-community/Qwen3-14B-4bit" in ids_24g
    assert "mlx-community/phi-4-4bit" in ids_24g
    assert "mlx-community/Llama-3.3-70B-Instruct-4bit" not in ids_24g

    recs_24g_all = recommend_models(hw_24g, ctx=8192, include_all=True, models_dir=tmp_path)
    llama70 = next(r for r in recs_24g_all if "70B" in r.model.repo_id)
    assert llama70.fit == "too_large"
    assert not llama70.compatible

    # 3. 64 GB Mac fits 30B MoE and 70B models
    hw_64g = detect_hardware_profile(ram_gb_override=64.0)
    ids_64g = {r.model.repo_id for r in recommend_models(hw_64g, ctx=8192, models_dir=tmp_path)}
    assert "mlx-community/Qwen3-30B-A3B-4bit" in ids_64g
    assert "mlx-community/Llama-3.3-70B-Instruct-4bit" in ids_64g

    # 4. Task filtering + installed badge detection
    fake_installed = tmp_path / "Qwen2.5-Coder-7B-Instruct-4bit"
    fake_installed.mkdir()
    (fake_installed / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    (fake_installed / "model.safetensors").write_bytes(b"\x00" * 64)

    code_recs = recommend_models(hw_24g, ctx=8192, task="code", models_dir=tmp_path)
    assert code_recs and all("code" in r.model.tasks for r in code_recs)
    coder7 = next(r for r in code_recs if r.model.repo_id.endswith("Qwen2.5-Coder-7B-Instruct-4bit"))
    assert coder7.installed is True

    # 5. Non-BF16 GPU flags BF16 models as unsupported
    hw_no_bf16 = HardwareProfile("Legacy GPU", 32.0, supports_bfloat16=False, supports_apple9=False)
    assert recommend_models(hw_no_bf16, ctx=4096, models_dir=tmp_path) == []

    # 6. CLI `metal-lm catalog --ram-gb 24 --task code --json`
    env = dict(os.environ)
    env["METAL_LM_MODELS_DIR"] = str(tmp_path)
    proc = subprocess.run(
        [sys.executable, "-m", "metal_lm.cli", "catalog", "--ram-gb", "24", "--task", "code", "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["hardware"]["is_override"] is True
    assert data["count"] >= 3
    assert all("code" in m["tasks"] for m in data["models"])




def test_server_hardening_limits_validation_and_error_sanitization() -> None:
    class _FailingSession(_FakeSession):
        def __init__(self, slot_idx: int, max_ctx: int, delay_s: float = 0.0) -> None:
            super().__init__(slot_idx, max_ctx, delay_s)
            self.score_calls = 0

        def generate(
            self,
            prompt: str,
            options: GenOptions | None = None,
            on_token: Callable[[str, int], bool | None] | None = None,
            on_telemetry: Callable[[TelemetrySnapshot], None] | None = None,
        ) -> tuple[str, GenStats]:
            if "__secret_boom__" in prompt:
                raise MetalLMError("/private/secret/internal/crash trace")
            return super().generate(prompt, options=options, on_token=on_token, on_telemetry=on_telemetry)

        def score_candidates(
            self,
            token_ids: Sequence[int],
            candidate_ids: Sequence[int],
        ) -> tuple[list[float], float, float]:
            self.score_calls += 1
            return super().score_candidates(token_ids, candidate_ids)

    class _FailingEngine(_FakeEngine):
        def create_session(self, max_ctx: int = 4096) -> _FakeSession:
            sess = _FailingSession(len(self.sessions), max_ctx=max_ctx)
            self.sessions.append(sess)
            return sess

    # Empty api_key must fail closed
    with pytest.raises(ValueError, match="non-empty"):
        create_app(engine=_FailingEngine(), api_key="")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        create_app(engine=_FailingEngine(), api_key="   ")  # type: ignore[arg-type]

    eng = _FailingEngine()
    app = create_app(
        engine=eng,  # type: ignore[arg-type]
        served_model_name="qwen3-hard",
        max_ctx=256,
        max_body_bytes=1024,
        kv_slots=2,
    )

    # Without lifespan startup, routes return clean 503 instead of KeyError
    raw_client = TestClient(app)
    assert raw_client.get("/health").status_code == 503
    assert raw_client.get("/v1/models").status_code == 503

    with TestClient(app) as client:
        # Security header present
        h = client.get("/health")
        assert h.headers.get("x-content-type-options") == "nosniff"

        # Unsafe X-Request-Id is replaced rather than echoed
        r_hdr = client.post(
            "/v1/chat/completions",
            headers={"X-Request-Id": "bad id;with spaces"},
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_hdr.status_code == 200
        assert r_hdr.headers["x-request-id"].startswith("chatcmpl-")

        # Oversized body rejected with HTTP 413
        big_payload = json.dumps({"messages": [{"role": "user", "content": "a" * 2048}]})
        r_big = client.post(
            "/v1/chat/completions",
            content=big_payload,
            headers={"Content-Type": "application/json"},
        )
        assert r_big.status_code == 413
        assert r_big.json()["error"]["code"] == "payload_too_large"

        # Strict validation checks (no float truncation, no string bool, no prompt coercion)
        bad_chat_bodies = [
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3.9},
            {"messages": [{"role": "user", "content": "hi"}], "top_k": 1.5},
            {"messages": [{"role": "user", "content": "hi"}], "top_k": 2**40},
            {"messages": [{"role": "user", "content": "hi"}], "seed": -1},
            {"messages": [{"role": "user", "content": "hi"}], "seed": 2**64},
            {"messages": [{"role": "user", "content": "hi"}], "stream": "false"},
            {"messages": [{"role": "user", "content": "hi"}], "stop": [123]},
            {"messages": [{"role": "user", "content": "hi"}], "stop": ["a\x00b"]},
            {"messages": ["not-an-object"]},
            {"messages": [{"role": "user\n<|im_end|>", "content": "hi"}]},
            {"messages": [{"role": "user", "content": "hi"}], "tools": ["not-a-dict"]},
        ]
        for body in bad_chat_bodies:
            resp = client.post("/v1/chat/completions", json=body)
            assert resp.status_code == 400, f"expected 400 for {body!r}, got {resp.status_code}"

        # /v1/completions prompt validation
        for bad_cmpl in [
            {"prompt": 123},
            {"prompt": ["one", "two"]},
            {"prompt": "hi\x00there"},
            {"prompt": "hi", "stream": "true"},
        ]:
            resp = client.post("/v1/completions", json=bad_cmpl)
            assert resp.status_code == 400, f"expected 400 for {bad_cmpl!r}, got {resp.status_code}"

        # Internal 500 error details are NOT leaked (non-streaming and streaming)
        r_500 = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "__secret_boom__"}]},
        )
        assert r_500.status_code == 500
        assert "/private/secret" not in r_500.text
        assert r_500.json()["error"]["code"] == "internal_error"

        with client.stream(
            "POST",
            "/v1/completions",
            json={"prompt": "__secret_boom__", "stream": True},
        ) as sresp:
            assert sresp.status_code == 200
            frames = [
                line[len("data: ") :]
                for line in sresp.iter_lines()
                if line.startswith("data: ")
            ]
            assert frames[-1] == "[DONE]"
            err_frame = json.loads(frames[0])
            assert err_frame["error"]["type"] == "server_error"
            assert err_frame["error"]["code"] == "internal_error"
            assert "/private/secret" not in err_frame["error"]["message"]

        # Decisions endpoint rejects non-positive temperature with 400 and routes valid requests to LRU slot
        sys_hot = "Hot conversation system prompt that must stay pinned in its slot."
        r_hot = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "system", "content": sys_hot}, {"role": "user", "content": "1"}]},
        )
        hot_slot_id = r_hot.json()["choices"][0]["message"]["content"]
        # Repeat hot chat so its slot is MRU and the other slot is LRU
        client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "system", "content": sys_hot}, {"role": "user", "content": "2"}]},
        )
        hot_idx = int(hot_slot_id.split("=")[1].split()[0])
        cold_idx = 1 - hot_idx
        r_dec_bad = client.post(
            "/v1/decisions",
            json={
                "state": "Disk full alert.",
                "questions": {"urgent": {"type": "noul", "instructions": "Urgent?"}},
                "temperature": -1.0,
            },
        )
        assert r_dec_bad.status_code == 400

        r_dec_ok = client.post(
            "/v1/decisions",
            json={
                "state": "Disk full alert.",
                "questions": {"urgent": {"type": "noul", "instructions": "Urgent?"}},
                "temperature": 1.0,
            },
        )
        assert r_dec_ok.status_code == 200
        assert eng.sessions[cold_idx].score_calls == 1  # type: ignore[attr-defined]
        assert eng.sessions[hot_idx].score_calls == 0  # type: ignore[attr-defined]


def test_hub_catalog_decision_telemetry_tools_and_native_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import huggingface_hub
    from metal_lm import (
        DecisionConfig,
        detect_hardware_profile,
        quantize_model,
    )
    from metal_lm.catalog import CURATED_CATALOG
    from metal_lm.decision import _softmax
    from metal_lm.hub import default_model_dir, pull_model, resolve_model_path, resolve_output_model_path
    from metal_lm.native import _encode_c_string, _find_library, _validate_uint32, _validate_uint64
    from metal_lm.tools import format_openai_messages

    # 1. hub path traversal and partial dir cleanup
    for bad_repo in ("..", "org/..", ".", "/abs/path", "a/b/c", "org\\name", "org/a\x00b"):
        with pytest.raises(MetalLMError):
            default_model_dir(bad_repo, base_dir=tmp_path)
    with pytest.raises(MetalLMError):
        resolve_output_model_path("", models_dir=tmp_path)
    with pytest.raises(MetalLMError):
        resolve_output_model_path("foo\\bar", models_dir=tmp_path)
    with pytest.raises(MetalLMError):
        resolve_model_path("\x00bad", models_dir=tmp_path)

    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **_kw: str(cfg_file))

    def _boom_snapshot(**_kw: object) -> str:
        raise RuntimeError("network dropped")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _boom_snapshot)
    target = tmp_path / "failed_pull"
    with pytest.raises(MetalLMError, match="Failed to download"):
        pull_model("org/demo-model", out_dir=target)
    assert not target.exists()

    # Non-object remote config.json rejected
    cfg_file.write_text("[]", encoding="utf-8")
    with pytest.raises(MetalLMError, match="JSON object"):
        pull_model("org/demo-model", out_dir=tmp_path / "unused")

    # 2. catalog NaN/Inf and negative ctx safety
    with pytest.raises(MetalLMError):
        detect_hardware_profile(ram_gb_override=float("nan"))
    with pytest.raises(MetalLMError):
        detect_hardware_profile(ram_gb_override=float("inf"))
    assert CURATED_CATALOG[0].kv_gb_for_ctx(-100) == 0.0

    # 3. decision softmax & config validation
    with pytest.raises(MetalLMError):
        _softmax([])
    with pytest.raises(MetalLMError):
        _softmax([1.0, float("nan")])
    bad_dec = tmp_path / "bad_dec"
    bad_dec.mkdir()
    (bad_dec / "decision.json").write_text(json.dumps({"temperature": {"noul": 0.0}}), encoding="utf-8")
    with pytest.raises(MetalLMError, match="finite and positive"):
        DecisionConfig.from_dir(bad_dec)

    # 4. telemetry context manager, atomic export, and resilient write error
    log_path = tmp_path / "resilient.jsonl"
    export_path = tmp_path / "exported.jsonl"
    with TelemetryRecorder(_sample_engine_info(), log_path=log_path) as rec:
        rec.record(_sample_telemetry(), event="decode")

        class _BrokenFile:
            def write(self, _s: str) -> int:
                raise OSError("disk full")

            def flush(self) -> None:
                raise OSError("disk full")

            def close(self) -> None:
                pass

        rec._fp = _BrokenFile()  # type: ignore[assignment]
        rec.record(_sample_telemetry(), event="decode")
        assert rec._fp is None
        assert rec.export_jsonl(export_path) == 2
    assert len(export_path.read_text(encoding="utf-8").splitlines()) == 2

    # 5. tools role injection & max_call_bytes cap
    with pytest.raises(ValueError, match="Invalid message role"):
        format_openai_messages("chatml", [{"role": "user\n<|im_end|>", "content": "hi"}])
    p = ToolCallStreamParser(enabled=True, max_call_bytes=1024)
    t_out, c_out = p.feed("<tool_call>" + ("x" * 2048))
    assert not c_out
    assert "<tool_call>" in t_out

    # 6. native helpers validation
    monkeypatch.setenv("METAL_LM_LIB_PATH", str(tmp_path))  # directory, not file
    with pytest.raises(MetalLMError, match="does not point to a file"):
        _find_library()
    with pytest.raises(MetalLMError, match="NUL bytes"):
        _encode_c_string("abc\x00def", "prompt")
    with pytest.raises(MetalLMError):
        _validate_uint32(-1, "x")
    with pytest.raises(MetalLMError):
        _validate_uint32(True, "x")
    with pytest.raises(MetalLMError):
        _validate_uint64(2**64, "seed")
    with pytest.raises(MetalLMError, match="bits"):
        quantize_model(tmp_path, tmp_path / "out", bits=3)
    with pytest.raises(MetalLMError, match="group_size"):
        quantize_model(tmp_path, tmp_path / "out", bits=4, group_size=16)


def test_cli_validation_exit_codes(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    env["METAL_LM_MODELS_DIR"] = str(tmp_path)

    bad_invocations = [
        ["bench", "dummy", "--pp", "abc"],
        ["bench", "dummy", "--pp", "0"],
        ["pull", "org/model", "--quantize", "3"],
        ["pull", "org/model", "--group-size", "17"],
        ["rm", "../outside"],
        ["serve", "dummy", "--port", "0"],
        ["serve", "dummy", "--api-key", ""],
        ["serve", "dummy", "--log-level", "bogus"],
        ["quantize", "in", "out", "--max-shard-gb", "nan"],
        ["run", "dummy", "-p", "hi", "--max-tokens", "0"],
        ["run", "dummy", "-p", "hi", "--temp", "inf"],
    ]
    for args in bad_invocations:
        proc = subprocess.run(
            [sys.executable, "-m", "metal_lm.cli", *args],
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 1, f"expected rc=1 for {args}, got {proc.returncode}: {proc.stderr}"
        assert "Traceback" not in proc.stderr, f"unexpected traceback for {args}: {proc.stderr}"


def test_tool_parser_extended_formats_and_non_tool_json_preserved() -> None:
    def _parse_stream(text: str, *, allowed_names: Sequence[str] | None = None) -> tuple[str, list]:
        parser = ToolCallStreamParser(enabled=True, allowed_names=allowed_names)
        parts: list[str] = []
        calls = []
        for ch in text:
            t, c = parser.feed(ch)
            if t:
                parts.append(t)
            calls.extend(c)
        t_end, c_end = parser.finalize()
        if t_end:
            parts.append(t_end)
        calls.extend(c_end)
        return "".join(parts), calls

    # 1. Plural <tool_calls> and <function_call>
    txt, calls = _parse_stream(
        'Checking.\n<tool_calls>[{"name": "read_file", "arguments": {"path": "a.py"}}]</tool_calls>\n'
        '<function_call>{"name": "bash", "parameters": {"command": "ls"}}</function_call>'
    )
    assert "<tool_calls>" not in txt and "<function_call>" not in txt
    assert [c.name for c in calls] == ["read_file", "bash"]
    assert json.loads(calls[0].arguments) == {"path": "a.py"}

    # 2. Fenced JSON inside <tool_call>
    txt, calls = _parse_stream(
        '<tool_call>\n```json\n{"name": "read_file", "arguments": {"path": "b.py"}}\n```\n</tool_call>'
    )
    assert txt.strip() == ""
    assert len(calls) == 1 and calls[0].name == "read_file"

    # 3. Llama-3 <|python_tag|>
    txt, calls = _parse_stream('<|python_tag|>{"name": "grep", "parameters": {"pattern": "TODO"}}')
    assert txt.strip() == ""
    assert len(calls) == 1 and calls[0].name == "grep"

    # 4. Fenced ```tool_call block works even without allowed_names
    txt, calls = _parse_stream('```tool_call\n{"tool": "read_file", "args": {"path": "c.py"}}\n```')
    assert txt.strip() == ""
    assert len(calls) == 1 and calls[0].name == "read_file"
    assert json.loads(calls[0].arguments) == {"path": "c.py"}

    # 5. Fenced ```json and bare JSON parsed when matching allowed_names
    txt, calls = _parse_stream(
        'Let me inspect.\n```json\n{"name": "read_file", "arguments": {"path": "d.py"}}\n```',
        allowed_names=["read_file"],
    )
    assert "```" not in txt and "read_file" not in txt
    assert len(calls) == 1 and calls[0].name == "read_file"

    txt, calls = _parse_stream(
        'Sure:\n{"name": "read_file", "arguments": {"path": "e.py"}}\n',
        allowed_names=["read_file"],
    )
    assert "{" not in txt
    assert len(calls) == 1 and calls[0].name == "read_file"

    # 6. Non-tool JSON / unknown name / prose code blocks are PRESERVED verbatim
    sample_json = 'Here is the config:\n```json\n{"name": "my-app", "arguments": {"debug": true}}\n```\n'
    txt, calls = _parse_stream(sample_json, allowed_names=["read_file"])
    assert not calls
    assert '"my-app"' in txt and "```json" in txt

    bare_non_tool = 'Example:\n{"name": "Alice", "age": 30}\n'
    txt, calls = _parse_stream(bare_non_tool, allowed_names=["read_file"])
    assert not calls
    assert '{"name": "Alice", "age": 30}' in txt

    # 7. <think> blocks still shield bare JSON and tags
    think_sample = (
        '<think>\nMaybe I will output {"name": "read_file", "arguments": {"path": "x"}}\n</think>\n'
        '{"name": "read_file", "arguments": {"path": "real.py"}}\n'
    )
    txt, calls = _parse_stream(think_sample, allowed_names=["read_file"])
    assert "<think>" in txt and '"x"' in txt
    assert len(calls) == 1 and json.loads(calls[0].arguments) == {"path": "real.py"}

    # 8. Exact live repro from gemma-3-12b-it-4bit (Ottawa Lake weather query): ```xml fence wrapping <tool_call>
    gemma_weather = (
        "Okay, I can help you with that! I'll use a web search to find the current weather conditions "
        "in Ottawa Lake, Michigan.\n\n"
        "```xml\n"
        "<tool_call>\n"
        '{"name": "web_search", "arguments": {"query": "current weather Ottawa Lake, Michigan"}}\n'
        "</tool_call>\n"
        "```"
    )
    txt, calls = _parse_stream(gemma_weather, allowed_names=["web_search", "web_fetch"])
    assert "```" not in txt
    assert "<tool_call>" not in txt
    assert "web_search" not in txt
    assert "Ottawa Lake, Michigan." in txt
    assert len(calls) == 1
    assert calls[0].name == "web_search"
    assert json.loads(calls[0].arguments) == {"query": "current weather Ottawa Lake, Michigan"}

    # 9. Ordinary ```xml code block is preserved verbatim
    plain_xml = "```xml\n<note><to>Alice</to></note>\n```"
    txt, calls = _parse_stream(plain_xml, allowed_names=["web_search"])
    assert not calls
    assert txt == plain_xml

    # 10. Exact live repro from Qwen3-1.7B-4bit (Ottawa Lake weather query)
    qwen_weather = (
        "<think>\nI should use web_search for Ottawa Lake, Michigan.\n</think>\n\n"
        "<tool_call>\n"
        '{"name": "web_search", "arguments": {"query": "current weather in Ottawa Lake, Michigan"}}\n'
        "</tool_call>"
    )
    txt, calls = _parse_stream(qwen_weather, allowed_names=["web_search", "web_fetch"])
    assert "<tool_call>" not in txt
    assert len(calls) == 1
    assert calls[0].name == "web_search"
    assert json.loads(calls[0].arguments) == {"query": "current weather in Ottawa Lake, Michigan"}

    # 11. Code fences (e.g. ```python) must NOT be hijacked even if they contain matching JSON
    py_fence = 'Example:\n```python\n{\n  "name": "web_search",\n  "arguments": {"query": "example"}\n}\n```\n'
    txt, calls = _parse_stream(py_fence, allowed_names=["web_search"])
    assert not calls
    assert txt == py_fence

    # 12. Gemma ```tool_code fence suppresses the entire fence cleanly
    tool_code = '```tool_code\n{"name": "web_search", "arguments": {"query": "weather"}}\n```'
    txt, calls = _parse_stream(tool_code, allowed_names=["web_search"])
    assert txt == ""
    assert len(calls) == 1 and calls[0].name == "web_search"

    # 13. Backticks inside JSON string arguments do NOT terminate a ```xml fence prematurely
    backtick_xml = (
        "```xml\n"
        "<tool_call>\n"
        '{"name": "web_search", "arguments": {"query": "a```b"}}\n'
        "</tool_call>\n"
        "```"
    )
    txt, calls = _parse_stream(backtick_xml, allowed_names=["web_search"])
    assert txt == ""
    assert len(calls) == 1
    assert json.loads(calls[0].arguments) == {"query": "a```b"}


def test_default_system_prompt_grounding_and_caller_preservation() -> None:
    from metal_lm.tools import DEFAULT_SYSTEM_PROMPT, format_openai_messages

    low_default = DEFAULT_SYSTEM_PROMPT.lower()
    assert "accuracy" in low_default
    assert "cannot be found or verified" in low_default
    assert "fabricat" in low_default

    # 1. Caller-supplied system message without tools is preserved verbatim (never mutated)
    custom_sys = "You are a pirate."
    plain_prompt = format_openai_messages(
        "chatml",
        [
            {"role": "system", "content": custom_sys},
            {"role": "user", "content": "Ahoy"},
        ],
    )
    assert plain_prompt == f"<|im_start|>system\n{custom_sys}<|im_end|>\n<|im_start|>user\nAhoy<|im_end|>\n<|im_start|>assistant\n"

    # 2. When tools are supplied without a system message, DEFAULT_SYSTEM_PROMPT + tool grounding are injected
    tools = [
        {
            "type": "function",
            "function": {"name": "web_search", "description": "Search", "parameters": {"type": "object"}},
        }
    ]
    for tpl in ("chatml", "llama3", "phi"):
        rendered = format_openai_messages(
            tpl,
            [{"role": "user", "content": "Weather?"}],
            tools=tools,
        )
        assert DEFAULT_SYSTEM_PROMPT in rendered
        assert "cannot be found or verified" in rendered
        assert "repeating the same failed call" in rendered
