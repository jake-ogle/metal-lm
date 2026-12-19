"""metal-lm — Apple Silicon Metal LLM inference CLI (powered by libmetal_lm.dylib)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .decision import DecisionConfig, evaluate_decisions
from .hub import (
    default_model_dir,
    get_models_dir,
    list_local_models,
    pull_model,
    resolve_model_path,
    resolve_output_model_path,
)
from .native import (
    ChatMessage,
    Engine,
    EngineInfo,
    GenOptions,
    GenStats,
    MetalLMError,
    TelemetrySnapshot,
    quantize_model,
)
from .telemetry import TelemetryRecorder

app = typer.Typer(
    name="metal-lm",
    help="Apple Silicon Metal-first LLM inference engine.",
    no_args_is_help=True,
    add_completion=False,
)

err_console = Console(stderr=True)
out_console = Console()


def _format_stats_line(info: EngineInfo, stats: GenStats) -> str:
    steps = stats.decode_steps
    eff_gbps = (
        ((info.weight_bytes * steps) / 1e9) / (stats.decode_gpu_ms / 1e3)
        if steps > 0 and stats.decode_gpu_ms > 0.0
        else 0.0
    )
    cache_note = f", cached={stats.cached_prefix_tokens}" if stats.cached_prefix_tokens > 0 else ""
    return (
        f"[dim]prefill: {stats.prefill_tokens}/{stats.prompt_tokens} tok "
        f"({stats.prefill_tok_per_s:.1f} tok/s, ttft {stats.ttft_ms:.0f} ms{cache_note}) | "
        f"decode: {stats.generated_tokens} tok ({stats.decode_tok_per_s:.1f} tok/s, "
        f"GPU {stats.decode_gpu_ms_per_tok:.2f} ms/tok, {eff_gbps:.1f} GB/s) | "
        f"stop={stats.stop_reason}[/dim]"
    )


def _resolve_or_exit(model_ref: str | Path) -> Path:
    try:
        return resolve_model_path(model_ref)
    except MetalLMError as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


def _load_or_exit(model_dir: Path) -> Engine:
    try:
        return Engine.load(model_dir)
    except MetalLMError as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def info(
    model: Annotated[str, typer.Argument(help="Model name in ~/.metal-lm/models or path to directory")],
) -> None:
    """Inspect a HuggingFace model directory and Apple Silicon GPU metadata."""
    model_dir = _resolve_or_exit(model)
    with _load_or_exit(model_dir) as engine:
        i = engine.info
        table = Table(title=f"metal-lm Model Info — {model_dir.name}", show_header=False, box=None)
        table.add_column("Key", style="bold cyan", no_wrap=True)
        table.add_column("Value")

        table.add_row("Device", i.device_name)
        table.add_row("Architecture", f"{i.architecture or i.model_type} ({i.model_type})")
        table.add_row("Precision", i.dtype)
        if i.quant_bits > 0:
            table.add_row(
                "Quantization",
                f"Affine Group Q{i.quant_bits} (group_size={i.quant_group_size}, MLX-compatible)",
            )
        table.add_row("Chat Template", i.chat_template)
        table.add_row(
            "Dimensions",
            f"{i.num_hidden_layers} layers | hidden={i.hidden_size} | "
            f"intermediate={i.intermediate_size} | head_dim={i.head_dim}",
        )
        table.add_row(
            "Attention (GQA)",
            f"{i.num_attention_heads} Q heads / {i.num_key_value_heads} KV heads "
            f"(ratio {i.num_attention_heads // max(1, i.num_key_value_heads)}:1, "
            f"{'causal' if i.is_causal else 'bidirectional'})",
        )
        table.add_row("Vocab Size", f"{i.vocab_size:,}")
        table.add_row("Max Context", f"{i.max_position_embeddings:,} tokens")
        table.add_row("Weights (mmap)", f"{i.weight_mb:.1f} MB ({i.weight_bytes:,} bytes)")
        table.add_row("Zero-Copy Load", f"{i.load_ms:.1f} ms")
        out_console.print(table)


@app.command()
def run(
    model: Annotated[str, typer.Argument(help="Model name in ~/.metal-lm/models or path to directory")],
    prompt: Annotated[
        Optional[str],
        typer.Option("--prompt", "-p", help="Prompt text (or pipe via stdin)"),
    ] = None,
    system: Annotated[
        str,
        typer.Option("--system", "-s", help="System prompt (ignored with --raw)"),
    ] = "You are a helpful assistant.",
    raw: Annotated[
        bool,
        typer.Option("--raw", help="Pass prompt verbatim without chat template"),
    ] = False,
    max_tokens: Annotated[
        int,
        typer.Option("--max-tokens", "-n", help="Maximum tokens to generate"),
    ] = 256,
    max_ctx: Annotated[
        int,
        typer.Option("--max-ctx", help="KV cache max context length"),
    ] = 4096,
    temp: Annotated[
        float,
        typer.Option("--temp", help="Sampling temperature (0 = greedy)"),
    ] = 0.0,
    top_k: Annotated[
        int,
        typer.Option("--top-k", help="Top-K sampling (0 = disabled)"),
    ] = 40,
    top_p: Annotated[
        float,
        typer.Option("--top-p", help="Top-P nucleus sampling"),
    ] = 0.95,
    repeat_penalty: Annotated[
        float,
        typer.Option("--repeat-penalty", help="Repetition penalty (1.0 = off)"),
    ] = 1.0,
    seed: Annotated[
        int,
        typer.Option("--seed", help="PRNG seed"),
    ] = 42,
    stop: Annotated[
        Optional[list[str]],
        typer.Option("--stop", help="Stop sequence (may be repeated)"),
    ] = None,
    no_stats: Annotated[
        bool,
        typer.Option("--no-stats", help="Suppress stderr stats summary"),
    ] = False,
    telemetry_log: Annotated[
        Optional[Path],
        typer.Option("--telemetry-log", help="Write per-token telemetry events to JSONL file"),
    ] = None,
) -> None:
    """Run single-shot streaming inference on a prompt."""
    if prompt is None:
        if not sys.stdin.isatty():
            prompt = sys.stdin.read().strip()
        if not prompt:
            err_console.print("[bold red]Error:[/bold red] Provide --prompt/-p or pipe text via stdin.")
            raise typer.Exit(code=1)

    model_dir = _resolve_or_exit(model)
    with _load_or_exit(model_dir) as engine:
        with engine.create_session(max_ctx=max_ctx) as session:
            i = engine.info
            if not no_stats:
                err_console.print(
                    f"[dim][metal-lm] {i.device_name} | {i.model_type} "
                    f"({i.num_hidden_layers}L, {i.dtype}, tpl={i.chat_template}) | "
                    f"load {i.load_ms:.0f} ms | weights {i.weight_mb:.1f} MB | "
                    f"KV {session.kv_bytes / (1024 * 1024):.1f} MB[/dim]"
                )

            if raw:
                full_prompt = prompt
            else:
                msgs: list[ChatMessage] = []
                if system:
                    msgs.append(ChatMessage("system", system))
                msgs.append(ChatMessage("user", prompt))
                full_prompt = engine.format_chat(msgs, add_generation_prompt=True)

            opts = GenOptions(
                max_tokens=max_tokens,
                temperature=temp,
                top_k=top_k,
                top_p=top_p,
                repeat_penalty=repeat_penalty,
                seed=seed,
                stop_sequences=list(stop) if stop else [],
            )

            def _stream(chunk: str, _tok_id: int) -> bool:
                if chunk:
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
                return True

            recorder = TelemetryRecorder(i, log_path=telemetry_log) if telemetry_log else None

            def _on_tel(snap: TelemetrySnapshot) -> None:
                if recorder is not None:
                    recorder.record(snap, event="prefill" if snap.token_index == 0 else "decode")

            try:
                _, stats = session.generate(
                    full_prompt,
                    options=opts,
                    on_token=_stream,
                    on_telemetry=_on_tel if recorder is not None else None,
                )
            finally:
                if recorder is not None:
                    recorder.close()
            sys.stdout.write("\n")
            sys.stdout.flush()

            if not no_stats:
                err_console.print(_format_stats_line(i, stats))


@app.command()
def chat(
    model: Annotated[str, typer.Argument(help="Model name in ~/.metal-lm/models or path to directory")],
    system: Annotated[
        str,
        typer.Option("--system", "-s", help="System prompt"),
    ] = "You are a helpful assistant.",
    max_tokens: Annotated[
        int,
        typer.Option("--max-tokens", "-n", help="Max tokens per assistant reply"),
    ] = 512,
    max_ctx: Annotated[
        int,
        typer.Option("--max-ctx", help="KV cache max context length"),
    ] = 4096,
    temp: Annotated[
        float,
        typer.Option("--temp", help="Sampling temperature (0 = greedy)"),
    ] = 0.7,
    top_k: Annotated[
        int,
        typer.Option("--top-k", help="Top-K sampling"),
    ] = 40,
    top_p: Annotated[
        float,
        typer.Option("--top-p", help="Top-P nucleus sampling"),
    ] = 0.9,
    repeat_penalty: Annotated[
        float,
        typer.Option("--repeat-penalty", help="Repetition penalty"),
    ] = 1.05,
    seed: Annotated[
        int,
        typer.Option("--seed", help="PRNG seed"),
    ] = 42,
    telemetry_log: Annotated[
        Optional[Path],
        typer.Option("--telemetry-log", help="Write per-token telemetry events to JSONL file"),
    ] = None,
) -> None:
    """Interactive multi-turn chat REPL with automatic KV-cache prefix reuse."""
    model_dir = _resolve_or_exit(model)
    with _load_or_exit(model_dir) as engine:
        with engine.create_session(max_ctx=max_ctx) as session:
            i = engine.info
            is_tty = sys.stdin.isatty()
            recorder = TelemetryRecorder(i, log_path=telemetry_log) if telemetry_log else None

            opts = GenOptions(
                max_tokens=max_tokens,
                temperature=temp,
                top_k=top_k,
                top_p=top_p,
                repeat_penalty=repeat_penalty,
                seed=seed,
            )

            sys_prompt = system
            history: list[ChatMessage] = []
            if sys_prompt:
                history.append(ChatMessage("system", sys_prompt))

            last_stats: GenStats | None = None
            total_turns = 0
            total_cached_hits = 0
            total_prompt_toks = 0

            err_console.print(
                Panel.fit(
                    f"[bold]{model_dir.name}[/bold] on [cyan]{i.device_name}[/cyan]\n"
                    f"{i.model_type} ({i.num_hidden_layers}L, {i.dtype}, template={i.chat_template}) | "
                    f"weights {i.weight_mb:.1f} MB | KV {session.kv_bytes / (1024 * 1024):.1f} MB ({max_ctx} ctx)\n"
                    f"[dim]Commands: /help, /reset, /stats, /system <text>, /temp <f>, /max-tokens <n>, /quit | Ctrl+C cancels reply[/dim]",
                    title="metal-lm chat",
                    border_style="cyan",
                )
            )

            while True:
                try:
                    if is_tty:
                        err_console.print("\n[bold green]you>[/bold green] ", end="")
                        user_input = input()
                    else:
                        line = sys.stdin.readline()
                        if not line:
                            break
                        user_input = line.rstrip("\r\n")
                except (EOFError, KeyboardInterrupt):
                    err_console.print("\n[dim]Bye.[/dim]")
                    break

                text = user_input.strip()
                if not text:
                    continue

                if text.startswith("/"):
                    parts = text.split(maxsplit=1)
                    cmd = parts[0].lower()
                    arg = parts[1].strip() if len(parts) > 1 else ""

                    if cmd in ("/quit", "/exit", "/q"):
                        err_console.print("[dim]Bye.[/dim]")
                        break
                    elif cmd == "/help":
                        err_console.print(
                            "[cyan]/reset[/cyan]            Clear history and KV cache\n"
                            "[cyan]/stats[/cyan]            Show KV cache & session stats\n"
                            "[cyan]/system <prompt>[/cyan]  Change system prompt (resets KV cache)\n"
                            "[cyan]/temp <float>[/cyan]     Set sampling temperature (0 = greedy)\n"
                            "[cyan]/max-tokens <n>[/cyan]   Set max tokens per reply\n"
                            "[cyan]/top-p <float>[/cyan]    Set top-p nucleus threshold\n"
                            "[cyan]/top-k <n>[/cyan]        Set top-k cutoff\n"
                            "[cyan]/quit[/cyan]             Exit chat"
                        )
                    elif cmd == "/reset":
                        session.reset()
                        history = [ChatMessage("system", sys_prompt)] if sys_prompt else []
                        last_stats = None
                        err_console.print("[yellow]Conversation and KV cache reset.[/yellow]")
                    elif cmd == "/system":
                        sys_prompt = arg
                        session.reset()
                        history = [ChatMessage("system", sys_prompt)] if sys_prompt else []
                        err_console.print(
                            f"[yellow]System prompt updated and KV cache reset.[/yellow]"
                        )
                    elif cmd == "/temp" and arg:
                        opts.temperature = float(arg)
                        err_console.print(f"[dim]temperature = {opts.temperature}[/dim]")
                    elif cmd == "/max-tokens" and arg:
                        opts.max_tokens = int(arg)
                        err_console.print(f"[dim]max_tokens = {opts.max_tokens}[/dim]")
                    elif cmd == "/top-p" and arg:
                        opts.top_p = float(arg)
                        err_console.print(f"[dim]top_p = {opts.top_p}[/dim]")
                    elif cmd == "/top-k" and arg:
                        opts.top_k = int(arg)
                        err_console.print(f"[dim]top_k = {opts.top_k}[/dim]")
                    elif cmd == "/stats":
                        used = session.cached_tokens
                        pct = 100.0 * used / max(1, session.max_ctx)
                        hit_pct = (
                            100.0 * total_cached_hits / total_prompt_toks
                            if total_prompt_toks > 0
                            else 0.0
                        )
                        err_console.print(
                            f"[cyan]turns={total_turns} | kv_used={used}/{session.max_ctx} ({pct:.1f}%) | "
                            f"prefix_reuse={total_cached_hits}/{total_prompt_toks} tok ({hit_pct:.1f}%)[/cyan]"
                        )
                        if last_stats is not None:
                            err_console.print(_format_stats_line(i, last_stats))
                    else:
                        err_console.print(f"[red]Unknown command:[/red] {cmd} (try /help)")
                    continue

                history.append(ChatMessage("user", text))
                prompt = engine.format_chat(history, add_generation_prompt=True)

                if is_tty:
                    err_console.print("[bold blue]metal-lm>[/bold blue] ", end="")

                # Advance PRNG seed per turn when sampling so replies vary naturally
                turn_opts = GenOptions(
                    max_tokens=opts.max_tokens,
                    temperature=opts.temperature,
                    top_k=opts.top_k,
                    top_p=opts.top_p,
                    repeat_penalty=opts.repeat_penalty,
                    repeat_last_n=opts.repeat_last_n,
                    seed=opts.seed + total_turns,
                    skip_special_tokens=True,
                )

                def _stream(chunk: str, _tok_id: int) -> bool:
                    if chunk:
                        sys.stdout.write(chunk)
                        sys.stdout.flush()
                    return True

                def _on_tel(snap: TelemetrySnapshot) -> None:
                    if recorder is not None:
                        recorder.record(
                            snap, event="prefill" if snap.token_index == 0 else "decode"
                        )

                try:
                    reply, stats = session.generate(
                        prompt,
                        options=turn_opts,
                        on_token=_stream,
                        on_telemetry=_on_tel if recorder is not None else None,
                    )
                except MetalLMError as exc:
                    err_console.print(f"\n[bold red]Error:[/bold red] {exc}")
                    history.pop()
                    continue

                sys.stdout.write("\n")
                sys.stdout.flush()

                history.append(ChatMessage("assistant", reply))
                last_stats = stats
                total_turns += 1
                total_cached_hits += stats.cached_prefix_tokens
                total_prompt_toks += stats.prompt_tokens

                err_console.print(_format_stats_line(i, stats))

            if recorder is not None:
                recorder.close()


@app.command()
def tui(
    model: Annotated[str, typer.Argument(help="Model name in ~/.metal-lm/models or path to directory")],
    system: Annotated[
        str,
        typer.Option("--system", "-s", help="System prompt"),
    ] = "You are a helpful assistant.",
    max_tokens: Annotated[
        int,
        typer.Option("--max-tokens", "-n", help="Max tokens per assistant reply"),
    ] = 512,
    max_ctx: Annotated[
        int,
        typer.Option("--max-ctx", help="KV cache max context length"),
    ] = 4096,
    temp: Annotated[
        float,
        typer.Option("--temp", help="Sampling temperature (0 = greedy)"),
    ] = 0.7,
    top_k: Annotated[
        int,
        typer.Option("--top-k", help="Top-K sampling"),
    ] = 40,
    top_p: Annotated[
        float,
        typer.Option("--top-p", help="Top-P nucleus sampling"),
    ] = 0.9,
    repeat_penalty: Annotated[
        float,
        typer.Option("--repeat-penalty", help="Repetition penalty"),
    ] = 1.05,
    seed: Annotated[
        int,
        typer.Option("--seed", help="PRNG seed"),
    ] = 42,
    telemetry_log: Annotated[
        Optional[Path],
        typer.Option("--telemetry-log", help="Continuously log telemetry events to JSONL file"),
    ] = None,
) -> None:
    """Launch the interactive full-screen TUI with live Apple Silicon Metal telemetry."""
    from .tui import run_tui

    model_dir = _resolve_or_exit(model)
    try:
        run_tui(
            model_dir=model_dir,
            system_prompt=system,
            max_tokens=max_tokens,
            max_ctx=max_ctx,
            temperature=temp,
            top_k=top_k,
            top_p=top_p,
            repeat_penalty=repeat_penalty,
            seed=seed,
            telemetry_log=telemetry_log,
        )
    except MetalLMError as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def bench(
    model: Annotated[str, typer.Argument(help="Model name in ~/.metal-lm/models or path to directory")],
    pp: Annotated[
        str,
        typer.Option("--pp", help="Comma-separated prefill prompt lengths"),
    ] = "32,128,512",
    tg: Annotated[
        int,
        typer.Option("--tg", help="Decode tokens to generate"),
    ] = 64,
    max_ctx: Annotated[
        int,
        typer.Option("--max-ctx", help="KV cache max context length"),
    ] = 2048,
) -> None:
    """Run end-to-end Apple Silicon prefill and decode benchmarks."""
    pp_lengths = [int(x.strip()) for x in pp.split(",") if x.strip()]
    model_dir = _resolve_or_exit(model)

    with _load_or_exit(model_dir) as engine:
        i = engine.info
        table = Table(
            title=f"metal-lm Benchmark — {model_dir.name} on {i.device_name} ({i.dtype}, {i.weight_mb:.1f} MB)"
        )
        table.add_column("Test", style="bold cyan")
        table.add_column("Wall (ms)", justify="right")
        table.add_column("GPU (ms)", justify="right")
        table.add_column("Throughput", justify="right", style="bold green")
        table.add_column("Notes", style="dim")

        tg_done = False
        for idx, pp_len in enumerate(pp_lengths):
            run_tg = tg if idx == len(pp_lengths) - 1 else 1
            res = engine.benchmark(pp_tokens=pp_len, tg_tokens=run_tg, max_ctx=max_ctx)
            table.add_row(
                f"pp{pp_len}",
                f"{res.pp_wall_ms:.2f}",
                f"{res.pp_gpu_ms:.2f}",
                f"{res.pp_tok_per_s:,.1f} tok/s",
                "simdgroup_matrix prefill",
            )
            if idx == len(pp_lengths) - 1:
                tg_done = True
                table.add_row(
                    f"tg{tg} (sustained)",
                    f"{res.tg_wall_ms:.2f}",
                    f"{res.tg_gpu_p50_ms:.2f}/tok",
                    f"{res.tg_tok_per_s:,.1f} tok/s",
                    f"p50 BW {res.tg_eff_gbps_p50:.1f} GB/s (min/p50/p90: "
                    f"{res.tg_gpu_min_ms:.2f}/{res.tg_gpu_p50_ms:.2f}/{res.tg_gpu_p90_ms:.2f} ms)",
                )
                table.add_row(
                    f"tg{tg} (peak burst)",
                    "—",
                    f"{res.tg_gpu_min_ms:.2f}/tok",
                    f"{res.tg_peak_tok_per_s:,.1f} tok/s",
                    f"peak BW {res.tg_eff_gbps_peak:.1f} GB/s",
                )

        if not tg_done:
            res = engine.benchmark(pp_tokens=32, tg_tokens=tg, max_ctx=max_ctx)
            table.add_row(
                f"tg{tg}",
                f"{res.tg_wall_ms:.2f}",
                f"{res.tg_gpu_p50_ms:.2f}/tok",
                f"{res.tg_tok_per_s:,.1f} tok/s",
                f"peak {res.tg_peak_tok_per_s:,.1f} tok/s ({res.tg_eff_gbps_peak:.1f} GB/s)",
            )

        out_console.print(table)


@app.command()
def quantize(
    input_dir: Annotated[
        str, typer.Argument(help="Input BF16/FP16 model name in ~/.metal-lm/models or path")
    ],
    output_dir: Annotated[
        str,
        typer.Argument(
            help="Output model name (saved to ~/.metal-lm/models/<name>) or explicit path"
        ),
    ],
    bits: Annotated[
        int, typer.Option("--bits", "-b", help="Quantization bit-width (4 or 8)")
    ] = 4,
    group_size: Annotated[
        int, typer.Option("--group-size", "-g", help="Group size (32, 64, or 128)")
    ] = 64,
    quantize_embeddings: Annotated[
        bool,
        typer.Option(
            "--quantize-embeddings/--no-quantize-embeddings",
            help="Also quantize embed_tokens and lm_head",
        ),
    ] = True,
    max_shard_gb: Annotated[
        float,
        typer.Option(
            "--max-shard-gb",
            help="Max output shard size in GiB before automatic HuggingFace sharding (default: 4.0)",
        ),
    ] = 4.0,
) -> None:
    """Out-of-core streaming quantizer (O(largest_tensor) RAM) for BF16/FP16 -> MLX Q4/Q8."""
    from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn

    in_path = _resolve_or_exit(input_dir)
    out_path = resolve_output_model_path(output_dir)
    max_shard_bytes = max(1, int(max_shard_gb * (1024**3)))
    try:
        with Progress(
            TextColumn("[cyan]Quantizing[/cyan]"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total} tensors"),
            TextColumn("[dim]{task.fields[mb]:.1f} MB[/dim]"),
            TimeElapsedColumn(),
            console=err_console,
            transient=True,
        ) as progress:
            task_id = progress.add_task("quantize", total=1, mb=0.0)

            def _on_progress(done: int, total: int, written: int, _name: str) -> None:
                progress.update(
                    task_id,
                    total=max(1, total),
                    completed=done,
                    mb=written / (1024.0 * 1024.0),
                )

            res = quantize_model(
                input_dir=in_path,
                output_dir=out_path,
                bits=bits,
                group_size=group_size,
                quantize_embeddings=quantize_embeddings,
                max_shard_bytes=max_shard_bytes,
                on_progress=_on_progress,
            )
    except MetalLMError as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"metal-lm Quantize — Q{bits}_G{group_size}", show_header=False, box=None)
    table.add_column("Key", style="bold cyan", no_wrap=True)
    table.add_column("Value")
    table.add_row("Input", str(in_path))
    table.add_row("Output", str(out_path))
    table.add_row(
        "Scheme",
        f"Affine Group Q{bits} (group_size={group_size}, embeddings={'yes' if quantize_embeddings else 'no'})",
    )
    table.add_row(
        "Tensors",
        f"{res.num_tensors_quantized} quantized / {res.num_tensors_total} total "
        f"({res.num_output_shards} output shard{'s' if res.num_output_shards != 1 else ''})",
    )
    table.add_row(
        "Size",
        f"{res.input_mb:.1f} MB -> {res.output_mb:.1f} MB ({res.compression_ratio:.2f}x smaller)",
    )
    table.add_row("Elapsed", f"{res.elapsed_ms:.1f} ms")
    out_console.print(table)


@app.command()
def pull(
    repo: Annotated[
        str,
        typer.Argument(help="HuggingFace repo ID (e.g. mlx-community/Qwen2.5-7B-Instruct-4bit)"),
    ],
    out: Annotated[
        Optional[Path],
        typer.Option(
            "--out",
            "-o",
            help="Destination directory (default: ~/.metal-lm/models/<repo-name>)",
        ),
    ] = None,
    revision: Annotated[
        Optional[str],
        typer.Option("--revision", help="Optional branch, tag, or commit hash"),
    ] = None,
    token: Annotated[
        Optional[str],
        typer.Option("--token", help="HuggingFace access token (or set HF_TOKEN)"),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Download even if architecture is not yet supported by metal-lm"),
    ] = False,
    quantize_bits: Annotated[
        Optional[int],
        typer.Option(
            "--quantize",
            "-q",
            help="Immediately stream-quantize after download (4 or 8 bits)",
        ),
    ] = None,
    group_size: Annotated[
        int,
        typer.Option("--group-size", "-g", help="Group size when --quantize is set (32, 64, 128)"),
    ] = 64,
    drop_source: Annotated[
        bool,
        typer.Option(
            "--drop-source",
            help="Delete the unquantized download directory after --quantize completes",
        ),
    ] = False,
) -> None:
    """Download a model from HuggingFace Hub with pre-download compatibility checks."""
    import shutil

    target = out if out is not None else default_model_dir(repo)
    err_console.print(f"[dim]Checking config.json and pulling {repo} -> {target} ...[/dim]")
    try:
        res = pull_model(
            repo_id=repo,
            out_dir=target,
            revision=revision,
            token=token,
            force=force,
        )
    except MetalLMError as exc:
        err_console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    final_dir = res.local_dir
    final_precision = res.precision
    final_mb = res.total_mb

    if quantize_bits is not None:
        q_dir = Path(f"{res.local_dir}-Q{quantize_bits}")
        err_console.print(
            f"[dim]Stream-quantizing {res.local_dir} -> {q_dir} (Q{quantize_bits}_G{group_size})...[/dim]"
        )
        try:
            q_res = quantize_model(
                input_dir=res.local_dir,
                output_dir=q_dir,
                bits=quantize_bits,
                group_size=group_size,
            )
        except MetalLMError as exc:
            err_console.print(f"[bold red]Quantize error:[/bold red] {exc}")
            raise typer.Exit(code=1) from exc

        if drop_source and res.local_dir.exists():
            shutil.rmtree(res.local_dir)
        final_dir = q_dir
        final_precision = f"Q{quantize_bits}_G{group_size}"
        final_mb = q_res.output_mb

    table = Table(title=f"metal-lm Pull — {repo}", show_header=False, box=None)
    table.add_column("Key", style="bold cyan", no_wrap=True)
    table.add_column("Value")
    table.add_row("Directory", str(final_dir))
    table.add_row("Architecture", f"{res.architecture or res.model_type} ({res.model_type})")
    table.add_row("Precision", final_precision)
    size_str = f"{final_mb / 1024.0:.2f} GB" if final_mb >= 1024.0 else f"{final_mb:.1f} MB"
    table.add_row("Weights Size", size_str)
    compat_label = (
        f"[green]{res.compatibility_note}[/green]"
        if res.compatible
        else f"[yellow]{res.compatibility_note}[/yellow]"
    )
    table.add_row("Compatibility", compat_label)
    in_default_store = final_dir.parent.resolve() == get_models_dir().resolve()
    next_ref = final_dir.name if in_default_store else str(final_dir)
    next_cmd = (
        f"metal-lm decide {next_ref} --state '...' --question '...'"
        if not res.is_causal
        else f"metal-lm tui {next_ref}"
    )
    table.add_row("Next", next_cmd)
    out_console.print(table)


@app.command()
def decide(
    model: Annotated[
        str,
        typer.Argument(help="Decision model name in ~/.metal-lm/models or path to directory"),
    ],
    request_file: Annotated[
        Optional[Path],
        typer.Option(
            "--request",
            "-r",
            help="Path to System One JSON request file ({state, questions}), or '-' for stdin",
        ),
    ] = None,
    state: Annotated[
        Optional[str],
        typer.Option("--state", "-s", help="Inline state text/evidence (used with --question)"),
    ] = None,
    question: Annotated[
        Optional[str],
        typer.Option("--question", "-q", help="Inline question instructions (default: boolean noul)"),
    ] = None,
    option: Annotated[
        Optional[list[str]],
        typer.Option(
            "--option",
            "-o",
            help="Choice option as 'label:meaning' (repeat >=2 times for choice question)",
        ),
    ] = None,
    score_level: Annotated[
        Optional[list[str]],
        typer.Option(
            "--score",
            help="Ordered score criterion description (repeat >=2 times for score question)",
        ),
    ] = None,
    temperature: Annotated[
        Optional[float],
        typer.Option("--temp", help="Optional override temperature for softmax calibration"),
    ] = None,
    max_ctx: Annotated[
        int,
        typer.Option("--max-ctx", help="Max sequence length for bidirectional forward pass"),
    ] = 4096,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON output"),
    ] = False,
) -> None:
    """Run single-pass bidirectional decision scoring (choice / boolean noul / expected score)."""
    if request_file is not None:
        try:
            raw_text = (
                sys.stdin.read()
                if str(request_file) == "-"
                else request_file.read_text(encoding="utf-8")
            )
            req = json.loads(raw_text)
        except Exception as exc:
            err_console.print(f"[bold red]Error reading request JSON:[/bold red] {exc}")
            raise typer.Exit(code=1) from exc
    else:
        if state is None or question is None:
            err_console.print(
                "[bold red]Error:[/bold red] Provide --request <file.json> or both --state and --question."
            )
            raise typer.Exit(code=1)
        if option and score_level:
            err_console.print(
                "[bold red]Error:[/bold red] Specify either --option (choice) or --score (score), not both."
            )
            raise typer.Exit(code=1)

        if option:
            criteria_map: dict[str, str] = {}
            for item in option:
                if ":" in item:
                    k, v = item.split(":", 1)
                    criteria_map[k.strip()] = v.strip()
                else:
                    criteria_map[item.strip()] = item.strip()
            q_obj = {"type": "choice", "instructions": question, "criteria": criteria_map}
        elif score_level:
            q_obj = {"type": "score", "instructions": question, "criteria": list(score_level)}
        else:
            q_obj = {"type": "noul", "instructions": question}
        req = {"state": state, "questions": {"decision": q_obj}}

    model_dir = _resolve_or_exit(model)
    dec_cfg = DecisionConfig.from_dir(model_dir)
    with _load_or_exit(model_dir) as engine:
        with engine.create_session(max_ctx=max_ctx) as session:
            try:
                summary, details = evaluate_decisions(
                    engine, session, req, dec_cfg, temperature_override=temperature
                )
            except MetalLMError as exc:
                err_console.print(f"[bold red]Error:[/bold red] {exc}")
                raise typer.Exit(code=1) from exc

            if as_json:
                payload = {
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
                }
                sys.stdout.write(json.dumps(payload, indent=2) + "\n")
                return

            i = engine.info
            table = Table(
                title=f"metal-lm Decide — {model_dir.name} on {i.device_name} ({i.dtype}, "
                f"{'bidirectional' if not i.is_causal else 'causal'})"
            )
            table.add_column("Question", style="bold cyan", no_wrap=True)
            table.add_column("Type", no_wrap=True)
            table.add_column("Answer", style="bold green")
            table.add_column("Probabilities")
            table.add_column("Latency", justify="right", style="dim", no_wrap=True)

            for d in details:
                ans_str = (
                    f"{d.answer:.3f}" if isinstance(d.answer, float) else str(d.answer)
                )
                prob_str = ", ".join(
                    f"{k}={v * 100.0:.1f}%" for k, v in d.probabilities.items()
                )
                table.add_row(
                    d.name,
                    d.kind,
                    ans_str,
                    prob_str,
                    f"{d.wall_ms:.1f} ms ({d.input_tokens} tok)",
                )
            out_console.print(table)


@app.command("models")
def list_models_cmd(
    directory: Annotated[
        Optional[Path],
        typer.Option(
            "--dir",
            "-d",
            help="Directory containing model folders (default: ~/.metal-lm/models or METAL_LM_MODELS_DIR)",
        ),
    ] = None,
) -> None:
    """List locally downloaded HuggingFace models ready for metal-lm."""
    target_dir = directory.expanduser() if directory is not None else get_models_dir()
    items = list_local_models(target_dir)
    if not items:
        err_console.print(
            f"[yellow]No models found in {target_dir}.[/yellow] "
            f"Pull one with: [cyan]metal-lm pull mlx-community/Qwen2.5-7B-Instruct-4bit[/cyan]"
        )
        return

    table = Table(title=f"Local Models ({target_dir})")
    table.add_column("Name", style="bold cyan", no_wrap=True)
    table.add_column("Type", no_wrap=True)
    table.add_column("Precision", style="green", no_wrap=True)
    table.add_column("Weights", justify="right", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Path", style="dim", overflow="fold")

    for m in items:
        size_str = (
            f"{m.total_mb / 1024.0:.2f} GB" if m.total_mb >= 1024.0 else f"{m.total_mb:.1f} MB"
        )
        status = "[green]ready[/green]" if m.compatible else "[yellow]unsupported[/yellow]"
        table.add_row(m.name, m.model_type, m.precision, size_str, status, str(m.path))
    out_console.print(table)


@app.command()
def serve(
    model: Annotated[
        str,
        typer.Argument(help="Model name in ~/.metal-lm/models or path to directory"),
    ],
    host: Annotated[
        str,
        typer.Option("--host", "-H", help="Bind address (default: 127.0.0.1 local-only)"),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", "-p", help="Listening TCP port"),
    ] = 8080,
    max_ctx: Annotated[
        int,
        typer.Option("--max-ctx", help="KV cache max context length"),
    ] = 16384,
    default_max_tokens: Annotated[
        int,
        typer.Option("--max-tokens", "-n", help="Default max_tokens when omitted by client"),
    ] = 2048,
    served_model_name: Annotated[
        Optional[str],
        typer.Option("--served-model-name", help="Model ID advertised on /v1/models (default: folder name)"),
    ] = None,
    api_key: Annotated[
        Optional[str],
        typer.Option("--api-key", help="Optional Bearer token required on /v1/* endpoints"),
    ] = None,
    telemetry_log: Annotated[
        Optional[Path],
        typer.Option("--telemetry-log", help="Write per-token telemetry events to JSONL file"),
    ] = None,
    log_level: Annotated[
        str,
        typer.Option("--log-level", help="Uvicorn log level (info, warning, error)"),
    ] = "info",
) -> None:
    """Start an OpenAI-compatible HTTP/SSE server for agent harnesses (pi, Aider, OpenCode, SDKs)."""
    import uvicorn

    from .server import create_app

    model_dir = _resolve_or_exit(model)
    model_id = served_model_name or model_dir.name

    with _load_or_exit(model_dir) as engine:
        i = engine.info
        base_url = f"http://{host}:{port}/v1"
        err_console.print(
            Panel.fit(
                f"[bold]{model_id}[/bold] on [cyan]{i.device_name}[/cyan]\n"
                f"{i.architecture or i.model_type} ({i.num_hidden_layers}L, {i.dtype}, "
                f"tpl={i.chat_template}) | weights {i.weight_mb:.1f} MB | max_ctx {max_ctx:,}\n"
                f"[green]Base URL:[/green]  {base_url}\n"
                f"[dim]Endpoints: GET /v1/models | POST /v1/chat/completions | "
                f"POST /v1/completions | GET /v1/telemetry | GET /health[/dim]\n"
                f"[dim]pi config: ~/.pi/agent/models.json -> api=\"openai-completions\", "
                f"baseUrl=\"{base_url}\", id=\"{model_id}\"[/dim]",
                title="metal-lm serve (OpenAI-compatible)",
                border_style="cyan",
            )
        )

        asgi_app = create_app(
            model_dir=model_dir,
            engine=engine,
            served_model_name=model_id,
            max_ctx=max_ctx,
            default_max_tokens=default_max_tokens,
            api_key=api_key,
            telemetry_log=telemetry_log,
        )
        uvicorn.run(asgi_app, host=host, port=port, log_level=log_level)


if __name__ == "__main__":
    app()
