"""Telemetry history tracking and JSONL export for metal-lm."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import TextIO

from .native import EngineInfo, TelemetrySnapshot

logger = logging.getLogger("metal_lm.telemetry")


class TelemetryRecorder:
    """Maintains bounded rolling per-token telemetry series for sparklines and JSONL export."""

    def __init__(
        self,
        info: EngineInfo,
        max_points: int = 80,
        max_events: int = 10_000,
        log_path: Path | str | None = None,
    ) -> None:
        self.info = info
        self.max_points = max_points
        self.max_events = max(1, max_events)
        self.tok_s_series: deque[float] = deque(maxlen=max_points)
        self.gpu_ms_series: deque[float] = deque(maxlen=max_points)
        self.gbps_series: deque[float] = deque(maxlen=max_points)
        # Bounded ring buffer so long-running `metal-lm serve` processes stay O(1) RAM.
        self.events: deque[dict[str, object]] = deque(maxlen=self.max_events)
        self.total_events: int = 0
        self._lock = threading.Lock()
        self._fp: TextIO | None = None
        self._log_path: Path | None = Path(log_path) if log_path else None
        if self._log_path is not None:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._fp = self._log_path.open("a", encoding="utf-8")

    def close(self) -> None:
        with self._lock:
            if self._fp is not None:
                try:
                    self._fp.close()
                except OSError:
                    pass
                self._fp = None

    def __enter__(self) -> TelemetryRecorder:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def clear_series(self) -> None:
        with self._lock:
            self.tok_s_series.clear()
            self.gpu_ms_series.clear()
            self.gbps_series.clear()

    def record(self, snap: TelemetrySnapshot, event: str = "step") -> None:
        payload: dict[str, object] = {
            "ts": time.time(),
            "event": event,
            "device": self.info.device_name,
            "model_type": self.info.model_type,
            "dtype": self.info.dtype,
            **asdict(snap),
        }
        with self._lock:
            if snap.inst_tok_per_s > 0.0:
                self.tok_s_series.append(snap.inst_tok_per_s)
            if snap.last_token_gpu_ms > 0.0:
                self.gpu_ms_series.append(snap.last_token_gpu_ms)
            if snap.inst_eff_gbps > 0.0:
                self.gbps_series.append(snap.inst_eff_gbps)

            self.events.append(payload)
            self.total_events += 1
            if self._fp is not None:
                try:
                    self._fp.write(json.dumps(payload) + "\n")
                    self._fp.flush()
                except OSError as exc:
                    logger.warning("Disabling telemetry log after write failure: %s", exc)
                    try:
                        self._fp.close()
                    except OSError:
                        pass
                    self._fp = None

    def export_jsonl(self, path: Path | str) -> int:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            snapshot = list(self.events)
        fd, tmp_name = tempfile.mkstemp(prefix=".metal_lm_tel_", suffix=".tmp", dir=str(out.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                for ev in snapshot:
                    fp.write(json.dumps(ev) + "\n")
                fp.flush()
                os.fsync(fp.fileno())
            os.replace(tmp_path, out)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return len(snapshot)
