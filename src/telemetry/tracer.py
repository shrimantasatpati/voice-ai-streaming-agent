"""Per-turn telemetry logger (JSONL + summary percentile statistics)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class TraceRecorder:
    """Writes per-turn voice pipeline latency spans to JSONL and summarizes P50/P95."""

    def __init__(self, trace_dir: Path | str) -> None:
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.trace_dir / "voice_traces.jsonl"

    def write(self, trace: dict[str, Any]) -> None:
        with self.jsonl_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(trace) + "\n")

    @staticmethod
    def summarize_latencies(traces: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
        metrics = {}
        for field in ("stt_ms", "llm_ttft_ms", "tts_ttfb_ms", "e2e_ttfa_ms", "barge_in_cancel_ms"):
            vals = [float(t[field]) for t in traces if t.get(field) is not None and float(t[field]) > 0]
            if vals:
                arr = np.asarray(vals, dtype=float)
                metrics[field] = {
                    "count": float(len(vals)),
                    "p50": round(float(np.percentile(arr, 50)), 2),
                    "p95": round(float(np.percentile(arr, 95)), 2),
                    "mean": round(float(np.mean(arr)), 2),
                }
        return metrics
