"""Telemetry history tracking and JSONL export for metal-lm."""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import TextIO

from .native import EngineInfo, TelemetrySnapshot


class TelemetryRecorder:
    """Maintains rolling per-token telemetry series for sparklines and optional JSONL export."""

    def __init__(
        self,
        info: EngineInfo,
        max_points: int = 80,
        log_path: Path | str | None = None,
    ) -> None:
        self.info = info
        self.max_points = max_points
        self.tok_s_series: deque[float] = deque(maxlen=max_points)
        self.gpu_ms_series: deque[float] = deque(maxlen=max_points)
        self.gbps_series: deque[float] = deque(maxlen=max_points)
        self.events: list[dict[str, object]] = []
        self._fp: TextIO | None = None
        self._log_path: Path | None = Path(log_path) if log_path else None
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = self._log_path.open("a", encoding="utf-8")

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def clear_series(self) -> None:
        self.tok_s_series.clear()
        self.gpu_ms_series.clear()
        self.gbps_series.clear()

    def record(self, snap: TelemetrySnapshot, event: str = "step") -> None:
        if snap.inst_tok_per_s > 0.0:
            self.tok_s_series.append(snap.inst_tok_per_s)
        if snap.last_token_gpu_ms > 0.0:
            self.gpu_ms_series.append(snap.last_token_gpu_ms)
        if snap.inst_eff_gbps > 0.0:
            self.gbps_series.append(snap.inst_eff_gbps)

        payload: dict[str, object] = {
            "ts": time.time(),
            "event": event,
            "device": self.info.device_name,
            "model_type": self.info.model_type,
            "dtype": self.info.dtype,
            **asdict(snap),
        }
        self.events.append(payload)
        if self._fp is not None:
            self._fp.write(json.dumps(payload) + "\n")
            self._fp.flush()

    def export_jsonl(self, path: Path | str) -> int:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fp:
            for ev in self.events:
                fp.write(json.dumps(ev) + "\n")
        return len(self.events)
