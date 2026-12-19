"""Integration tests for the Python bindings (metal_lm.native) and `uv run metal-lm` CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from metal_lm import ChatMessage, Engine, GenOptions

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")

pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "config.json").exists(),
    reason=f"Model directory not found: {MODEL_DIR}",
)


def test_python_bindings_prefix_reuse_and_stops() -> None:
    with Engine.load(MODEL_DIR) as engine:
        info = engine.info
        assert info.model_type == "qwen2"
        assert info.chat_template == "chatml"
        assert info.num_hidden_layers == 24
        assert info.weight_bytes > 0

        with engine.create_session(max_ctx=512) as sess:
            history = [
                ChatMessage("system", "You are a concise assistant."),
                ChatMessage("user", "Remember the secret word: NARWHAL. Reply OK."),
            ]
            p1 = engine.format_chat(history, add_generation_prompt=True)
            r1, st1 = sess.generate(p1, GenOptions(max_tokens=20, temperature=0.0))
            assert st1.cached_prefix_tokens == 0
            assert st1.generated_tokens > 0

            history.append(ChatMessage("assistant", r1))
            history.append(ChatMessage("user", "What is the secret word?"))
            p2 = engine.format_chat(history, add_generation_prompt=True)
            r2, st2 = sess.generate(p2, GenOptions(max_tokens=24, temperature=0.0))

            assert st2.cached_prefix_tokens == st1.prompt_tokens + st1.generated_tokens
            assert st2.prefill_tokens == st2.prompt_tokens - st2.cached_prefix_tokens
            assert "NARWHAL" in r2

            # Verify fresh session also recalls NARWHAL cleanly
            with engine.create_session(max_ctx=512) as fresh:
                r2_fresh, st2_fresh = fresh.generate(p2, GenOptions(max_tokens=24, temperature=0.0))
                assert st2_fresh.cached_prefix_tokens == 0
                assert "NARWHAL" in r2_fresh

            # Verify callback cancellation on a multi-token prompt
            sess.reset()
            assert sess.cached_tokens == 0
            seen = 0

            def stop_after_3(_chunk: str, _tid: int) -> bool:
                nonlocal seen
                seen += 1
                return seen < 3

            p_long = engine.format_chat(
                [ChatMessage("user", "Count from 1 to 10 with words.")],
                add_generation_prompt=True,
            )
            _, st_cancel = sess.generate(
                p_long, GenOptions(max_tokens=32, temperature=0.0), on_token=stop_after_3
            )
            assert st_cancel.stop_reason == "cancelled"
            assert st_cancel.generated_tokens == 3


def test_cli_info() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "metal_lm.cli", "info", str(MODEL_DIR)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Apple M4" in proc.stdout or "Apple" in proc.stdout
    assert "qwen2" in proc.stdout
    assert "chatml" in proc.stdout


def test_cli_run_and_stdin() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "metal_lm.cli",
            "run",
            str(MODEL_DIR),
            "-p",
            "What is 2+2? Reply with just the number.",
            "-n",
            "16",
            "--temp",
            "0.0",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "4" in proc.stdout
    assert "decode:" in proc.stderr

    # Piped stdin test
    proc_stdin = subprocess.run(
        [
            sys.executable,
            "-m",
            "metal_lm.cli",
            "run",
            str(MODEL_DIR),
            "-n",
            "12",
            "--no-stats",
        ],
        input="Say hello in one word.\n",
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc_stdin.stdout.strip()
    assert proc_stdin.stderr.strip() == ""


def test_cli_chat_multiturn_kv_reuse() -> None:
    script = (
        "Remember the code word: TITANIUM. Reply OK.\n"
        "What was the code word?\n"
        "/stats\n"
        "/reset\n"
        "/quit\n"
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "metal_lm.cli",
            "chat",
            str(MODEL_DIR),
            "-n",
            "24",
            "--temp",
            "0.0",
        ],
        input=script,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "TITANIUM" in proc.stdout
    assert "cached=" in proc.stderr
    assert "prefix_reuse=" in proc.stderr
    assert "Conversation and KV cache reset." in proc.stderr


def test_cli_bench() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "metal_lm.cli",
            "bench",
            str(MODEL_DIR),
            "--pp",
            "32",
            "--tg",
            "16",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "pp32" in proc.stdout
    assert "tg16" in proc.stdout
    assert "tok/s" in proc.stdout


def test_cli_quantize_and_run(tmp_path: Path) -> None:
    q4_dir = tmp_path / "qwen25-q4"

    # 1. Quantize to Q4_G64 via CLI
    proc_q = subprocess.run(
        [
            sys.executable,
            "-m",
            "metal_lm.cli",
            "quantize",
            str(MODEL_DIR),
            str(q4_dir),
            "--bits",
            "4",
            "--group-size",
            "64",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Q4_G64" in proc_q.stdout
    assert (q4_dir / "model.safetensors").exists()
    assert (q4_dir / "config.json").exists()
    assert (q4_dir / "tokenizer.json").exists()

    # 2. Inspect quantized model with `metal-lm info`
    proc_info = subprocess.run(
        [sys.executable, "-m", "metal_lm.cli", "info", str(q4_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Q4_G64" in proc_info.stdout
    assert "Affine Group Q4" in proc_info.stdout

    # 3. Run single-shot inference on Q4 model
    proc_run = subprocess.run(
        [
            sys.executable,
            "-m",
            "metal_lm.cli",
            "run",
            str(q4_dir),
            "-p",
            "What is the capital of France? Answer in one short sentence.",
            "-n",
            "20",
            "--temp",
            "0.0",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Paris" in proc_run.stdout
    assert "Q4_G64" in proc_run.stderr

    # 4. Run benchmark on Q4 model
    proc_bench = subprocess.run(
        [
            sys.executable,
            "-m",
            "metal_lm.cli",
            "bench",
            str(q4_dir),
            "--pp",
            "32",
            "--tg",
            "16",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Q4_G64" in proc_bench.stdout
    assert "pp32" in proc_bench.stdout
    assert "tg16" in proc_bench.stdout
    assert "tok/s" in proc_bench.stdout


def test_telemetry_bindings_and_jsonl(tmp_path: Path) -> None:
    import json
    from metal_lm import TelemetryRecorder, TelemetrySnapshot

    log_file = tmp_path / "telemetry.jsonl"
    with Engine.load(MODEL_DIR) as engine:
        with engine.create_session(max_ctx=512) as sess:
            idle = sess.telemetry()
            assert idle.metal_allocated_bytes > 0
            assert idle.metal_max_working_set_bytes > 0
            assert idle.process_footprint_bytes > 0
            assert idle.kv_used_tokens == 0

            snaps: list[TelemetrySnapshot] = []
            recorder = TelemetryRecorder(engine.info, log_path=log_file)
            prompt = engine.format_chat(
                [ChatMessage("user", "Count from 1 to 5 in one line.")],
                add_generation_prompt=True,
            )
            _, stats = sess.generate(
                prompt,
                GenOptions(max_tokens=16, temperature=0.0),
                on_telemetry=lambda s: (snaps.append(s), recorder.record(s)),
            )
            recorder.close()

            assert stats.generated_tokens >= 5
            assert len(snaps) >= 5
            assert any(s.last_token_gpu_ms > 0.0 for s in snaps)
            assert any(s.inst_eff_gbps > 0.0 for s in snaps)
            assert snaps[-1].gpu_p50_ms > 0.0
            assert snaps[-1].peak_tok_per_s > 0.0

    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) >= 5
    assert lines[-1]["metal_allocated_bytes"] > 0
    assert lines[-1]["process_footprint_bytes"] > 0

    # Also test `metal-lm run --telemetry-log`
    cli_log = tmp_path / "cli_tel.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "metal_lm.cli",
            "run",
            str(MODEL_DIR),
            "-p",
            "What is 2+2? Reply with just the number.",
            "-n",
            "12",
            "--telemetry-log",
            str(cli_log),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "4" in proc.stdout
    assert cli_log.exists()
    assert len(cli_log.read_text(encoding="utf-8").splitlines()) >= 1


def test_tui_headless_live_telemetry(tmp_path: Path) -> None:
    import asyncio
    from textual.widgets import Input, ProgressBar, Sparkline
    from metal_lm.tui import MessageWidget, MetalLMTUI

    export_path = tmp_path / "tui_telemetry.jsonl"

    async def _run() -> None:
        app = MetalLMTUI(
            model_dir=MODEL_DIR,
            system_prompt="You are concise.",
            max_tokens=20,
            max_ctx=512,
            temperature=0.0,
            telemetry_log=export_path,
        )
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            # Submit a prompt via the Input widget
            inp = app.query_one("#prompt-input", Input)
            inp.value = "Count from 1 to 5 on one line."
            await pilot.press("enter")

            # Wait for background Metal worker to finish generating
            for _ in range(100):
                await pilot.pause(0.05)
                if not app._generating and app._turn_counter >= 1:
                    break

            assert app._turn_counter == 1
            assert not app._generating
            assert app.recorder is not None
            assert len(app.recorder.tok_s_series) > 0
            assert len(app.recorder.gpu_ms_series) > 0

            # Verify live telemetry widgets updated with real Apple Silicon metrics
            spark_tps = app.query_one("#spark-tps", Sparkline)
            spark_gpu = app.query_one("#spark-gpu", Sparkline)
            kv_bar = app.query_one("#kv-bar", ProgressBar)
            mem_bar = app.query_one("#mem-bar", ProgressBar)
            assert len(spark_tps.data) > 0
            assert len(spark_gpu.data) > 0
            assert kv_bar.progress > 0
            assert mem_bar.progress > 0

            # Verify assistant message rendered
            assistant_msgs = [w for w in app.query(MessageWidget) if w.role == "assistant"]
            assert len(assistant_msgs) == 1
            assert "1" in assistant_msgs[0]._text

            # Test Ctrl+S export and Ctrl+L reset bindings
            await pilot.press("ctrl+s")
            await pilot.pause()
            assert export_path.exists()
            assert len(export_path.read_text(encoding="utf-8").splitlines()) >= 2

            await pilot.press("ctrl+l")
            await pilot.pause()
            assert app.session is not None
            assert app.session.cached_tokens == 0

    asyncio.run(_run())


def test_cli_models_and_hub_compatibility(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import huggingface_hub
    from metal_lm import MetalLMError, check_config_compatibility, pull_model

    # 1. Compatibility checks
    ok, _ = check_config_compatibility(
        {"model_type": "qwen2", "torch_dtype": "bfloat16", "quantization": {"bits": 4, "group_size": 64}}
    )
    assert ok

    ok_nemotron, msg_nem = check_config_compatibility(
        {"model_type": "ministral3", "architectures": ["NemotronForDecision"], "is_causal": False}
    )
    assert ok_nemotron
    assert "bidirectional" in msg_nem

    bad_mamba, msg = check_config_compatibility(
        {"model_type": "mamba2", "architectures": ["Mamba2ForCausalLM"]}
    )
    assert not bad_mamba
    assert "Unsupported model_type" in msg

    # 2. `metal-lm models` lists real local Qwen2.5-0.5B-Instruct
    proc = subprocess.run(
        [sys.executable, "-m", "metal_lm.cli", "models", "--dir", str(MODEL_DIR.parent)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Qwen2.5-0.5B-Instruct" in proc.stdout
    assert "BF16" in proc.stdout
    assert "ready" in proc.stdout

    # 3. Mocked `pull_model` accepts NemotronForDecision, rejects unsupported model without --force
    nem_cfg = tmp_path / "nemotron_config.json"
    nem_cfg.write_text(
        json.dumps({"model_type": "ministral3", "architectures": ["NemotronForDecision"], "is_causal": False}),
        encoding="utf-8",
    )

    def _fake_snapshot(local_dir: str, **_kw: object) -> str:
        d = Path(local_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(nem_cfg.read_text(encoding="utf-8"), encoding="utf-8")
        (d / "model.safetensors").write_bytes(b"\x00" * 64)
        return local_dir

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **_kw: str(nem_cfg))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot)

    res_ok = pull_model("nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16", out_dir=tmp_path / "nemotron")
    assert res_ok.compatible
    assert not res_ok.is_causal
    assert res_ok.total_bytes == 64

    bad_cfg = tmp_path / "bad_config.json"
    bad_cfg.write_text(
        json.dumps({"model_type": "mamba2", "architectures": ["Mamba2ForCausalLM"]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **_kw: str(bad_cfg))

    with pytest.raises(MetalLMError, match="--force"):
        pull_model("org/unsupported-mamba2", out_dir=tmp_path / "mamba")

    res_forced = pull_model(
        "org/unsupported-mamba2",
        out_dir=tmp_path / "mamba",
        force=True,
    )
    assert not res_forced.compatible
    assert res_forced.total_bytes == 64


def test_decision_scoring_and_cli(tmp_path: Path) -> None:
    import json
    from metal_lm import DecisionConfig, evaluate_decisions

    with Engine.load(MODEL_DIR) as engine:
        assert engine.info.is_causal is True
        ids = engine.encode("Hello world", parse_special=False)
        assert len(ids) >= 2
        id_a = engine.encode("A", parse_special=False)
        id_b = engine.encode("B", parse_special=False)
        assert len(id_a) == 1 and len(id_b) == 1

        with engine.create_session(max_ctx=512) as sess:
            scores, wall_ms, gpu_ms = sess.score_candidates(ids, [id_a[0], id_b[0]])
            assert len(scores) == 2
            assert wall_ms > 0.0
            assert gpu_ms >= 0.0

            dec_cfg = DecisionConfig(state_end_token_id=None, readout_token_id=ids[-1])
            req = {
                "state": "Customer reports order #991 was double-charged.",
                "questions": {
                    "is_billing": {"type": "noul", "instructions": "Is this a billing issue?"},
                    "route": {
                        "type": "choice",
                        "instructions": "Pick queue.",
                        "criteria": {"billing": "Payment issues", "tech": "Software bugs"},
                    },
                    "urgency": {
                        "type": "score",
                        "instructions": "Rate urgency.",
                        "criteria": ["Low", "Medium", "High"],
                    },
                },
            }
            summary, details = evaluate_decisions(engine, sess, req, dec_cfg)
            assert set(summary["answers"].keys()) == {"is_billing", "route", "urgency"}
            assert isinstance(summary["answers"]["is_billing"], bool)
            assert summary["answers"]["route"] in ("billing", "tech")
            assert 0.0 <= summary["answers"]["urgency"] <= 2.0
            assert len(details) == 3
            assert all(abs(sum(d.probabilities.values()) - 1.0) < 1e-4 for d in details)

    # Also test `metal-lm decide --json` CLI end-to-end
    req_path = tmp_path / "req.json"
    req_path.write_text(
        json.dumps(
            {
                "state": "System health OK.",
                "questions": {
                    "ok": {"type": "noul", "instructions": "Is the system healthy?"},
                },
            }
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "metal_lm.cli",
            "decide",
            str(MODEL_DIR),
            "--request",
            str(req_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    assert "answers" in parsed and "ok" in parsed["answers"]
    assert isinstance(parsed["answers"]["ok"], bool)
    assert parsed["usage"]["input_tokens"] > 0


def test_home_model_store_and_short_name_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    from metal_lm import (
        MetalLMError,
        get_models_dir,
        resolve_model_path,
        resolve_output_model_path,
    )

    store = tmp_path / "home_store" / "models"
    store.mkdir(parents=True)
    # Symlink real local model into the simulated $HOME model store
    link = store / "qwen-short"
    link.symlink_to(MODEL_DIR.resolve())

    monkeypatch.delenv("METAL_LM_MODELS_DIR", raising=False)
    monkeypatch.setenv("METAL_LM_HOME", str(tmp_path / "home_store"))
    assert get_models_dir() == store
    assert resolve_model_path("qwen-short") == link
    assert resolve_model_path("org/qwen-short") == link
    assert resolve_output_model_path("qwen-q4") == store / "qwen-q4"
    assert resolve_output_model_path("./explicit-out") == Path("./explicit-out")

    with pytest.raises(MetalLMError, match="Model not found"):
        resolve_model_path("does-not-exist-xyz")

    # Verify CLI resolves short name from METAL_LM_MODELS_DIR even when run from /tmp
    env = dict(os.environ)
    env["METAL_LM_MODELS_DIR"] = str(store)
    proc = subprocess.run(
        [sys.executable, "-m", "metal_lm.cli", "info", "qwen-short"],
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "qwen2" in proc.stdout
    assert "qwen-short" in proc.stdout

    proc_models = subprocess.run(
        [sys.executable, "-m", "metal_lm.cli", "models"],
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "qwen-short" in proc_models.stdout


def test_tool_formatting_and_streaming_parser() -> None:
    import json
    from metal_lm import ToolCallStreamParser, format_openai_messages

    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from disk",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]
    msgs = [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": [{"type": "text", "text": "Read main.py"}]},
        {
            "role": "assistant",
            "content": "Let me read that.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "main.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "print('hi')"},
    ]

    prompt_chatml = format_openai_messages("chatml", msgs, tools=tools)
    assert "<tools>" in prompt_chatml
    assert '"read_file"' in prompt_chatml
    assert "<tool_call>" in prompt_chatml
    assert "<tool_response>\nprint('hi')\n</tool_response>" in prompt_chatml
    assert prompt_chatml.endswith("<|im_start|>assistant\n")

    prompt_mistral = format_openai_messages("mistral", msgs, tools=tools)
    assert "[AVAILABLE_TOOLS]" in prompt_mistral
    assert "[TOOL_CALLS]" in prompt_mistral
    assert "[TOOL_RESULTS]" in prompt_mistral

    # Incremental character-by-character streaming test: no raw XML leaks into content!
    stream_sample = (
        'I will check main.py (1 < 2).\n'
        '<tool_call>\n{"name": "read_file", "arguments": {"path": "main.py"}}\n</tool_call>\n'
        '<tool_call>{"name": "bash", "arguments": {"cmd": "ls"}}</tool_call>'
    )
    parser = ToolCallStreamParser(enabled=True)
    text_parts: list[str] = []
    calls = []
    for ch in stream_sample:
        t, c = parser.feed(ch)
        if t:
            text_parts.append(t)
        calls.extend(c)
    t_end, c_end = parser.finalize()
    if t_end:
        text_parts.append(t_end)
    calls.extend(c_end)

    full_text = "".join(text_parts)
    assert "<tool_call>" not in full_text
    assert "</tool_call>" not in full_text
    assert "I will check main.py (1 < 2)." in full_text
    assert len(calls) == 2
    assert calls[0].name == "read_file"
    assert json.loads(calls[0].arguments) == {"path": "main.py"}
    assert calls[1].name == "bash"
    assert calls[1].index == 1

    # Mistral [TOOL_CALLS] parser test
    m_parser = ToolCallStreamParser(enabled=True)
    mt, mc = m_parser.feed('[TOOL_CALLS] [{"name": "read_file", "arguments": {"path": "a.txt"}}]')
    mt2, mc2 = m_parser.finalize()
    assert (mt + mt2).strip() == ""
    all_mc = mc + mc2
    assert len(all_mc) == 1 and all_mc[0].name == "read_file"


def test_openai_server_endpoints_streaming_and_kv_cache() -> None:
    import json
    from starlette.testclient import TestClient
    from metal_lm import create_app

    app = create_app(
        model_dir=MODEL_DIR,
        served_model_name="qwen25-test",
        max_ctx=1024,
        default_max_tokens=32,
        api_key="secret-token",
    )

    with TestClient(app) as client:
        # 1. Health & auth checks
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"
        assert r_health.json()["model"] == "qwen25-test"

        assert client.get("/v1/models").status_code == 401
        headers = {"Authorization": "Bearer secret-token"}

        r_models = client.get("/v1/models", headers=headers)
        assert r_models.status_code == 200
        assert r_models.json()["data"][0]["id"] == "qwen25-test"

        # 2. Non-streaming chat completion + multi-turn LCP KV prefix reuse
        turn1_msgs = [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Remember the secret code: COBALT. Reply OK."},
        ]
        r1 = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": "qwen25-test", "messages": turn1_msgs, "temperature": 0.0, "max_tokens": 16},
        )
        assert r1.status_code == 200
        d1 = r1.json()
        reply1 = d1["choices"][0]["message"]["content"]
        assert reply1.strip()
        assert d1["usage"]["prompt_tokens"] > 0
        assert d1["usage"]["prompt_tokens_details"]["cached_tokens"] == 0

        turn2_msgs = [
            *turn1_msgs,
            {"role": "assistant", "content": reply1},
            {"role": "user", "content": "What was the secret code?"},
        ]
        r2 = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": "qwen25-test", "messages": turn2_msgs, "temperature": 0.0, "max_tokens": 20},
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert "COBALT" in d2["choices"][0]["message"]["content"]
        assert d2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0

        # 3. Streaming SSE chat completion with usage chunk
        with client.stream(
            "POST",
            "/v1/chat/completions",
            headers=headers,
            json={
                "model": "qwen25-test",
                "messages": [{"role": "user", "content": "What is 2+2? Reply with only the number."}],
                "temperature": 0.0,
                "max_tokens": 12,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            chunks = []
            saw_done = False
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data = line[len("data: ") :]
                if data == "[DONE]":
                    saw_done = True
                    break
                chunks.append(json.loads(data))

            assert saw_done
            streamed_text = "".join(
                c["choices"][0]["delta"].get("content", "")
                for c in chunks
                if c.get("choices")
            )
            assert "4" in streamed_text
            usage_frames = [c for c in chunks if c.get("usage")]
            assert len(usage_frames) == 1
            assert usage_frames[0]["usage"]["completion_tokens"] > 0

        # 4. Raw /v1/completions + /v1/telemetry
        r_cmpl = client.post(
            "/v1/completions",
            headers=headers,
            json={"model": "qwen25-test", "prompt": "The capital of France is", "temperature": 0.0, "max_tokens": 8},
        )
        assert r_cmpl.status_code == 200
        assert "Paris" in r_cmpl.json()["choices"][0]["text"]

        r_tel = client.get("/v1/telemetry", headers=headers)
        assert r_tel.status_code == 200
        tel = r_tel.json()
        assert tel["metal_allocated_mb"] > 0
        assert tel["process_footprint_mb"] > 0
        assert tel["total_tokens_generated"] > 0
