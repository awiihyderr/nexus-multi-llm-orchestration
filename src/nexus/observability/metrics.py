"""In-process metrics registry (counters / histograms).

Intentionally dependency-free: the point is to expose the same *shape* of data a
Prometheus exporter would serve (``/metrics`` on the API) without pulling a
client library into a local portfolio build. ``snapshot()`` is what the
``/v1/admin/metrics`` endpoint and the eval harness read.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Histogram:
    """Minimal summary statistic holder (count/sum/min/max + percentiles)."""

    values: list[float] = field(default_factory=list)

    def observe(self, value: float) -> None:
        self.values.append(float(value))

    def summary(self) -> dict[str, float]:
        if not self.values:
            return {"count": 0, "sum": 0.0, "avg": 0.0, "min": 0.0, "max": 0.0, "p95": 0.0}
        ordered = sorted(self.values)
        idx = min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))
        total = sum(ordered)
        return {
            "count": len(ordered),
            "sum": round(total, 6),
            "avg": round(total / len(ordered), 4),
            "min": round(ordered[0], 4),
            "max": round(ordered[-1], 4),
            "p95": round(ordered[idx], 4),
        }


class MetricsRegistry:
    """Thread-safe counter + histogram registry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, float] = defaultdict(float)
        self._histograms: dict[str, Histogram] = defaultdict(Histogram)

    @staticmethod
    def _key(name: str, labels: dict[str, Any] | None) -> str:
        if not labels:
            return name
        rendered = ",".join(f"{k}={v}" for k, v in sorted(labels.items()))
        return f"{name}{{{rendered}}}"

    def increment(self, name: str, value: float = 1.0, **labels: Any) -> None:
        with self._lock:
            self._counters[self._key(name, labels)] += value

    def observe(self, name: str, value: float, **labels: Any) -> None:
        with self._lock:
            self._histograms[self._key(name, labels)].observe(value)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "counters": {k: round(v, 6) for k, v in sorted(self._counters.items())},
                "histograms": {k: h.summary() for k, h in sorted(self._histograms.items())},
            }

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._histograms.clear()


METRICS = MetricsRegistry()
"""Process-wide metrics registry."""
