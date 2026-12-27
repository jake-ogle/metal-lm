"""Interactive Textual TUI with live Apple Silicon Metal telemetry for metal-lm."""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

from rich.markup import escape as rich_escape
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Footer, Header, Input, Label, ProgressBar, Sparkline, Static

from .native import (
    ChatMessage,
    Engine,
    GenOptions,
    GenStats,
    Session,
    MetalLMError,
    TelemetrySnapshot,
)
from .telemetry import TelemetryRecorder
from .tools import DEFAULT_SYSTEM_PROMPT


def _fmt_mb(mb: float) -> str:
    if mb >= 1024.0:
        return f"{mb / 1024.0:.2f} GB"
    return f"{mb:.1f} MB"


class MessageWidget(Static):
    """Styled chat bubble inside the scrollable transcript."""

    def __init__(self, role: str, text: str = "", **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.role = role
        self._text = text
        self.add_class(f"msg-{role}")

    def on_mount(self) -> None:
        self._render_body()

    def set_text(self, text: str) -> None:
        self._text = text
        self._render_body()

    def append_text(self, delta: str) -> None:
        self._text += delta
        self._render_body()

    def _render_body(self) -> None:
        if self.role == "user":
            prefix = "[bold green]you>[/bold green] "
        elif self.role == "assistant":
            prefix = "[bold cyan]metal-lm>[/bold cyan] "
        else:
            prefix = "[bold yellow]sys>[/bold yellow] "
        # Escape Rich markup inside model/user content so brackets never break rendering
        safe = rich_escape(self._text)
        self.update(f"{prefix}{safe}")


class TelemetryPanel(VerticalScroll):
    """Live Apple Silicon Metal & KV-cache telemetry sidebar."""

    def compose(self) -> ComposeResult:
        yield Label("TELEMETRY", classes="panel-title")

        with Vertical(classes="card"):
            yield Label("Throughput & GPU Latency", classes="card-title")
            yield Static("Waiting for first token...", id="tel-throughput", classes="card-body")
            yield Label("Decode tok/s", classes="spark-label")
            yield Sparkline([], id="spark-tps", summary_function=max)
            yield Label("GPU ms/tok", classes="spark-label")
            yield Sparkline([], id="spark-gpu", summary_function=min)

        with Vertical(classes="card"):
            yield Label("Prefill & KV Cache", classes="card-title")
            yield Static("KV: 0 / 0 tokens", id="tel-kv", classes="card-body")
            yield ProgressBar(total=100, show_eta=False, id="kv-bar")

        with Vertical(classes="card"):
            yield Label("Unified Memory (Apple Silicon)", classes="card-title")
            yield Static("Loading memory stats...", id="tel-mem", classes="card-body")
            yield ProgressBar(total=100, show_eta=False, id="mem-bar")

        with Vertical(classes="card"):
            yield Label("Session & Sampling", classes="card-title")
            yield Static("Status: IDLE", id="tel-session", classes="card-body")

    def update_snapshot(
        self,
        snap: TelemetrySnapshot,
        recorder: TelemetryRecorder,
        opts: GenOptions,
        status: str,
        last_stop: str = "",
    ) -> None:
        # Card 1: Throughput & GPU Latency
        tps_text = (
            f"[bold green]Inst:[/bold green] {snap.inst_tok_per_s:6.1f} tok/s  "
            f"[bold]Avg:[/bold] {snap.avg_tok_per_s:6.1f}  "
            f"[bold cyan]Peak:[/bold cyan] {snap.peak_tok_per_s:6.1f}\n"
            f"[bold]GPU/tok:[/bold] {snap.last_token_gpu_ms:5.2f} ms  "
            f"[dim](min {snap.gpu_min_ms:.2f} / p50 {snap.gpu_p50_ms:.2f} / p90 {snap.gpu_p90_ms:.2f})[/dim]\n"
            f"[bold]Eff BW:[/bold]  {snap.inst_eff_gbps:5.1f} GB/s  "
            f"[dim](wall {snap.last_token_wall_ms:.2f} ms/tok)[/dim]"
        )
        self.query_one("#tel-throughput", Static).update(tps_text)

        if recorder.tok_s_series:
            self.query_one("#spark-tps", Sparkline).data = list(recorder.tok_s_series)
        else:
            self.query_one("#spark-tps", Sparkline).data = []

        if recorder.gpu_ms_series:
            self.query_one("#spark-gpu", Sparkline).data = list(recorder.gpu_ms_series)
        else:
            self.query_one("#spark-gpu", Sparkline).data = []

        # Card 2: Prefill & KV Cache
        kv_text = (
            f"[bold]TTFT:[/bold]    {snap.ttft_ms:6.1f} ms  "
            f"[bold]Prefill:[/bold] {snap.prefill_tok_per_s:7.1f} tok/s\n"
            f"[bold]Turn:[/bold]    {snap.prefill_tokens}/{snap.prompt_tokens} new  "
            f"[cyan]cached {snap.cached_prefix_tokens}[/cyan] "
            f"[dim](hit {snap.prefix_reuse_pct:.1f}%)[/dim]\n"
            f"[bold]KV Used:[/bold] {snap.kv_used_tokens:,} / {snap.kv_max_ctx:,} "
            f"({snap.kv_utilization_pct:.1f}%)"
        )
        self.query_one("#tel-kv", Static).update(kv_text)
        kv_bar = self.query_one("#kv-bar", ProgressBar)
        kv_bar.update(total=max(1, snap.kv_max_ctx), progress=snap.kv_used_tokens)

        # Card 3: Unified Memory
        ws_mb = max(1.0, snap.metal_max_working_set_mb)
        alloc_pct = 100.0 * snap.metal_allocated_mb / ws_mb
        mem_text = (
            f"[bold]Weights (mmap):[/bold] {_fmt_mb(snap.weight_mb)}  "
            f"[bold]KV (Priv):[/bold] {_fmt_mb(snap.kv_mb)}\n"
            f"[bold]Metal Alloc:[/bold]    {_fmt_mb(snap.metal_allocated_mb)} / "
            f"{_fmt_mb(snap.metal_max_working_set_mb)} ({alloc_pct:.1f}%)\n"
            f"[bold]Process RSS:[/bold]    {_fmt_mb(snap.process_footprint_mb)}"
        )
        self.query_one("#tel-mem", Static).update(mem_text)
        mem_bar = self.query_one("#mem-bar", ProgressBar)
        mem_bar.update(
            total=max(1, int(snap.metal_max_working_set_mb)),
            progress=min(int(snap.metal_max_working_set_mb), int(snap.metal_allocated_mb)),
        )

        # Card 4: Session & Sampling
        status_style = "bold green" if status == "GENERATING" else "bold cyan"
        stop_part = f"  [dim]last={last_stop}[/dim]" if last_stop else ""
        sess_text = (
            f"[{status_style}]{status}[/{status_style}]{stop_part}\n"
            f"[bold]Turns:[/bold] {snap.turn_index}  "
            f"[bold]Total Gen:[/bold] {snap.total_tokens_generated:,} tok  "
            f"[bold]Events:[/bold] {recorder.total_events}\n"
            f"[dim]temp={opts.temperature:.2f} top_p={opts.top_p:.2f} "
            f"min_p={opts.min_p:.2f} top_k={opts.top_k} max={opts.max_tokens}[/dim]"
        )
        self.query_one("#tel-session", Static).update(sess_text)


class MetalLMTUI(App[None]):
    """Full-screen interactive chat & live Metal telemetry TUI for metal-lm."""

    CSS = """
    Screen {
        layout: vertical;
    }
    #main-split {
        height: 1fr;
    }
    #chat-pane {
        width: 2fr;
        min-width: 40;
        height: 1fr;
        border-right: solid $primary-background-lighten-2;
    }
    #transcript {
        height: 1fr;
        padding: 1 2;
    }
    #prompt-input {
        dock: bottom;
        margin: 0 1 1 1;
    }
    #telemetry-pane {
        width: 1fr;
        min-width: 40;
        max-width: 56;
        height: 1fr;
        padding: 0 1;
        background: $surface;
    }
    #telemetry-pane.hidden {
        display: none;
    }
    .panel-title {
        text-style: bold;
        color: $accent;
        padding: 1 1 0 1;
    }
    .card {
        border: round $primary-background-lighten-2;
        padding: 0 1;
        margin-bottom: 1;
        height: auto;
    }
    .card-title {
        text-style: bold;
        color: $secondary;
        margin-bottom: 0;
    }
    .card-body {
        height: auto;
        margin-bottom: 0;
    }
    .spark-label {
        color: $text-muted;
        margin-top: 1;
    }
    Sparkline {
        height: 2;
        margin-bottom: 0;
    }
    #spark-tps > .sparkline--max-color {
        color: $success;
    }
    #spark-tps > .sparkline--min-color {
        color: $primary;
    }
    #spark-gpu > .sparkline--max-color {
        color: $warning;
    }
    #spark-gpu > .sparkline--min-color {
        color: $success;
    }
    ProgressBar {
        margin: 0 0 1 0;
    }
    .msg-user {
        margin: 0 0 1 0;
        padding: 0 1;
        background: $boost;
    }
    .msg-assistant {
        margin: 0 0 1 0;
        padding: 0 1;
    }
    .msg-system {
        margin: 0 0 1 0;
        padding: 0 1;
        color: $text-muted;
    }
    """

    BINDINGS = [
        Binding("escape", "cancel_generation", "Cancel", show=True),
        Binding("ctrl+l", "reset_session", "Reset KV", show=True),
        Binding("ctrl+t", "toggle_telemetry", "Telemetry", show=True),
        Binding("ctrl+s", "export_telemetry", "Export JSONL", show=True),
        Binding("ctrl+q", "quit_app", "Quit", show=True),
    ]

    def __init__(
        self,
        model_dir: Path,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_tokens: int = 512,
        max_ctx: int = 4096,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        min_p: float = 0.0,
        repeat_penalty: float = 1.05,
        seed: int = 42,
        telemetry_log: Path | None = None,
    ) -> None:
        super().__init__()
        self.model_dir = model_dir
        self.system_prompt = system_prompt
        self.max_ctx = max_ctx
        self.opts = GenOptions(
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repeat_penalty=repeat_penalty,
            seed=seed,
        )
        self.telemetry_log = telemetry_log

        self.engine: Engine | None = None
        self.session: Session | None = None
        self.recorder: TelemetryRecorder | None = None
        self.history: list[ChatMessage] = []
        self._cancel_event = threading.Event()
        self._gen_done_event = threading.Event()
        self._gen_done_event.set()
        self._generating = False
        self._turn_counter = 0
        self._last_stop = ""

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal(id="main-split"):
            with Vertical(id="chat-pane"):
                yield VerticalScroll(id="transcript")
                yield Input(
                    placeholder="Message metal-lm... (/help, /reset, /temp 0.0, /export path.jsonl)",
                    id="prompt-input",
                )
            yield TelemetryPanel(id="telemetry-pane")
        yield Footer()

    def on_mount(self) -> None:
        try:
            self.engine = Engine.load(self.model_dir)
            self.session = self.engine.create_session(max_ctx=self.max_ctx)
            self.recorder = TelemetryRecorder(self.engine.info, log_path=self.telemetry_log)
        except BaseException:
            if self.recorder is not None:
                self.recorder.close()
                self.recorder = None
            if self.session is not None:
                self.session.close()
                self.session = None
            if self.engine is not None:
                self.engine.close()
                self.engine = None
            raise

        info = self.engine.info
        self.title = f"metal-lm — {self.model_dir.name}"
        self.sub_title = f"{info.device_name} | {info.dtype} | {info.weight_mb:.1f} MB"

        if self.system_prompt:
            self.history = [ChatMessage("system", self.system_prompt)]

        self._add_message(
            "system",
            f"Loaded {self.model_dir.name} ({info.model_type}, {info.num_hidden_layers}L, "
            f"{info.dtype}, tpl={info.chat_template}) in {info.load_ms:.0f} ms on {info.device_name}.",
        )
        self._refresh_idle_telemetry()
        self.set_interval(1.0, self._refresh_idle_telemetry)
        self.query_one("#prompt-input", Input).focus()

    def on_unmount(self) -> None:
        self._cancel_event.set()
        if self.session is not None:
            self.session.cancel()
        # Wait for any active generation worker to exit C++ before freeing Metal resources.
        self._gen_done_event.wait(timeout=15.0)
        if self.recorder is not None:
            self.recorder.close()
            self.recorder = None
        if self.session is not None:
            self.session.close()
            self.session = None
        if self.engine is not None:
            self.engine.close()
            self.engine = None

    def _add_message(self, role: str, text: str) -> MessageWidget:
        transcript = self.query_one("#transcript", VerticalScroll)
        widget = MessageWidget(role, text)
        transcript.mount(widget)
        transcript.scroll_end(animate=False)
        return widget

    def _refresh_idle_telemetry(self) -> None:
        if self._generating or self.session is None or self.recorder is None:
            return
        snap = self.session.telemetry()
        self.query_one("#telemetry-pane", TelemetryPanel).update_snapshot(
            snap, self.recorder, self.opts, status="IDLE", last_stop=self._last_stop
        )

    def action_toggle_telemetry(self) -> None:
        self.query_one("#telemetry-pane", TelemetryPanel).toggle_class("hidden")

    def action_cancel_generation(self) -> None:
        if self._generating:
            self._cancel_event.set()
            if self.session is not None:
                self.session.cancel()

    def action_reset_session(self) -> None:
        if self._generating or self.session is None or self.recorder is None:
            return
        self.session.reset()
        self.recorder.clear_series()
        self.history = [ChatMessage("system", self.system_prompt)] if self.system_prompt else []
        self._turn_counter = 0
        self._last_stop = ""
        self._add_message("system", "Conversation history and KV cache reset.")
        self._refresh_idle_telemetry()

    def action_export_telemetry(self) -> None:
        if self.recorder is None:
            return
        out_path = self.telemetry_log or Path("metal_lm_telemetry.jsonl")
        try:
            n = self.recorder.export_jsonl(out_path)
            self._add_message("system", f"Exported {n} telemetry events to {out_path}")
        except OSError as exc:
            self._add_message("system", f"Export failed: {exc}")

    def action_quit_app(self) -> None:
        self._cancel_event.set()
        if self.session is not None:
            self.session.cancel()
        self.exit()

    @on(Input.Submitted, "#prompt-input")
    def handle_submit(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if not text:
            return
        if self._generating:
            self._add_message("system", "Generation in progress — press Esc to cancel.")
            return

        if text.startswith("/"):
            self._handle_slash_command(text)
            return

        self._add_message("user", text)
        assistant_widget = self._add_message("assistant", "")
        self.history.append(ChatMessage("user", text))
        self._run_generation(assistant_widget)

    def _handle_slash_command(self, text: str) -> None:
        parts = text.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/quit", "/exit", "/q"):
            self.action_quit_app()
        elif cmd == "/help":
            self._add_message(
                "system",
                "Commands: /reset, /system <prompt>, /temp <f>, /max-tokens <n>, "
                "/top-p <f>, /min-p <f>, /top-k <n>, /export <path.jsonl>, /quit",
            )
        elif cmd == "/reset":
            self.action_reset_session()
        elif cmd == "/system":
            self.system_prompt = arg
            self.action_reset_session()
            self._add_message("system", f"System prompt updated: {arg or '(empty)'}")
        elif cmd in ("/temp", "/max-tokens", "/top-p", "/min-p", "/top-k"):
            if not arg:
                self._add_message("system", f"Usage: {cmd} <number>")
                return
            try:
                if cmd == "/temp":
                    val = float(arg)
                    if not math.isfinite(val) or val < 0.0:
                        raise ValueError("must be finite and >= 0")
                    self.opts.temperature = val
                    self._add_message("system", f"temperature = {self.opts.temperature}")
                elif cmd == "/max-tokens":
                    ival = int(arg)
                    if ival < 1:
                        raise ValueError("must be >= 1")
                    self.opts.max_tokens = ival
                    self._add_message("system", f"max_tokens = {self.opts.max_tokens}")
                elif cmd == "/top-p":
                    val = float(arg)
                    if not math.isfinite(val) or val <= 0.0 or val > 1.0:
                        raise ValueError("must be in (0, 1]")
                    self.opts.top_p = val
                    self._add_message("system", f"top_p = {self.opts.top_p}")
                elif cmd == "/min-p":
                    val = float(arg)
                    if not math.isfinite(val) or val < 0.0 or val >= 1.0:
                        raise ValueError("must be in [0, 1)")
                    self.opts.min_p = val
                    self._add_message("system", f"min_p = {self.opts.min_p}")
                elif cmd == "/top-k":
                    ival = int(arg)
                    if ival < 0:
                        raise ValueError("must be >= 0")
                    self.opts.top_k = ival
                    self._add_message("system", f"top_k = {self.opts.top_k}")
                self._refresh_idle_telemetry()
            except ValueError:
                self._add_message("system", f"Invalid numeric argument for {cmd}: {arg}")
        elif cmd == "/export":
            if self.recorder is not None:
                path = Path(arg) if arg else (self.telemetry_log or Path("metal_lm_telemetry.jsonl"))
                try:
                    n = self.recorder.export_jsonl(path)
                    self._add_message("system", f"Exported {n} telemetry events to {path}")
                except OSError as exc:
                    self._add_message("system", f"Export failed: {exc}")
        else:
            self._add_message("system", f"Unknown command: {cmd} (try /help)")

    @work(thread=True, exclusive=True)
    def _run_generation(self, assistant_widget: MessageWidget) -> None:
        assert self.engine is not None
        assert self.session is not None
        assert self.recorder is not None

        self._generating = True
        self._cancel_event.clear()
        self._gen_done_event.clear()

        prompt_pushed = len(self.history) > 0 and self.history[-1].role == "user"
        last_ui_refresh = 0.0
        latest_snap: TelemetrySnapshot | None = None

        def _push_chunk(chunk: str) -> None:
            assistant_widget.append_text(chunk)
            self.query_one("#transcript", VerticalScroll).scroll_end(animate=False)

        def _push_telemetry(snap: TelemetrySnapshot, status: str, stop_reason: str = "") -> None:
            if self.recorder is None:
                return
            self.query_one("#telemetry-pane", TelemetryPanel).update_snapshot(
                snap, self.recorder, self.opts, status=status, last_stop=stop_reason
            )

        def _on_token(chunk: str, _tid: int) -> bool:
            if self._cancel_event.is_set():
                return False
            if chunk:
                self.call_from_thread(_push_chunk, chunk)
            return not self._cancel_event.is_set()

        def _on_telemetry(snap: TelemetrySnapshot) -> None:
            nonlocal last_ui_refresh, latest_snap
            if self.recorder is None:
                return
            event_name = "prefill" if snap.token_index == 0 else "decode"
            self.recorder.record(snap, event=event_name)
            latest_snap = snap
            now = time.monotonic()
            if snap.token_index == 0 or (now - last_ui_refresh) >= 0.04:
                last_ui_refresh = now
                self.call_from_thread(_push_telemetry, snap, "GENERATING", "")

        try:
            prompt = self.engine.format_chat(self.history, add_generation_prompt=True)
            turn_opts = GenOptions(
                max_tokens=self.opts.max_tokens,
                temperature=self.opts.temperature,
                top_k=self.opts.top_k,
                top_p=self.opts.top_p,
                min_p=self.opts.min_p,
                repeat_penalty=self.opts.repeat_penalty,
                repeat_last_n=self.opts.repeat_last_n,
                seed=self.opts.seed + self._turn_counter,
                skip_special_tokens=True,
            )
            reply, stats = self.session.generate(
                prompt,
                options=turn_opts,
                on_token=_on_token,
                on_telemetry=_on_telemetry,
            )
            self.history.append(ChatMessage("assistant", reply))
            self._turn_counter += 1
            self._last_stop = stats.stop_reason
            final_snap = latest_snap or self.session.telemetry()
            if not self._cancel_event.is_set():
                self.call_from_thread(_push_telemetry, final_snap, "IDLE", stats.stop_reason)
        except Exception as exc:
            if prompt_pushed and self.history and self.history[-1].role == "user":
                self.history.pop()
            if not self._cancel_event.is_set():
                self.call_from_thread(self._add_message, "system", f"Error: {exc}")
        finally:
            self._generating = False
            self._gen_done_event.set()


def run_tui(
    model_dir: Path,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_tokens: int = 512,
    max_ctx: int = 4096,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    min_p: float = 0.0,
    repeat_penalty: float = 1.05,
    seed: int = 42,
    telemetry_log: Path | None = None,
) -> None:
    app = MetalLMTUI(
        model_dir=model_dir,
        system_prompt=system_prompt,
        max_tokens=max_tokens,
        max_ctx=max_ctx,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        repeat_penalty=repeat_penalty,
        seed=seed,
        telemetry_log=telemetry_log,
    )
    app.run()
