"""Content-addressed response cache.

The cache key is a SHA-256 digest over everything that can change a completion:
model slug, every message (role + content), temperature, token ceiling and JSON
mode. Two consequences matter for this build:

* **Repeated runs are free.** Once a live response is recorded, re-running the
  eval harness or the test suite replays from disk at ``$0.00`` and
  ``source="cache"``, so the ledger stays flat.
* **Live results stay reproducible.** A cached live response is a durable
  artefact of a real API call, which is what lets the portfolio brief quote
  genuine model output without re-spending to regenerate it.

Storage is a single JSON file (atomic rewrite), appropriate for a local build;
the interface is narrow enough to swap for Redis without touching callers.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nexus.observability import get_logger
from nexus.observability.metrics import METRICS
from nexus.schemas.llm import ChatMessage

log = get_logger(__name__)


def cache_key(
    *,
    model_id: str,
    messages: list[ChatMessage],
    temperature: float,
    max_output_tokens: int,
    json_mode: bool,
) -> str:
    """Deterministic digest of all response-affecting request parameters."""
    payload = {
        "model": model_id,
        "messages": [{"role": m.role, "content": m.content} for m in messages],
        "temperature": round(temperature, 4),
        "max_tokens": max_output_tokens,
        "json_mode": json_mode,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ResponseCache:
    """Thread-safe JSON-file cache for completion responses."""

    def __init__(self, path: str | Path, enabled: bool = True) -> None:
        self.path = Path(path)
        self.enabled = enabled
        self._lock = threading.RLock()
        self._store: dict[str, dict[str, Any]] = {}
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._store = {k: v for k, v in raw.items() if isinstance(v, dict)}
        except (json.JSONDecodeError, OSError) as exc:
            log.warning("cache.load_failed", path=str(self.path), error=str(exc))
            self._store = {}

    def _flush(self) -> None:
        """Atomic write: temp file + replace, so a crash cannot corrupt the cache."""
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(self._store, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def get(self, key: str) -> dict[str, Any] | None:
        """Return a cached entry, or ``None`` on a miss / when disabled."""
        if not self.enabled:
            return None
        with self._lock:
            hit = self._store.get(key)
        METRICS.increment("llm_cache_total", result="hit" if hit else "miss")
        return dict(hit) if hit else None

    def put(
        self,
        key: str,
        *,
        content: str,
        model_id: str,
        usage: dict[str, Any],
        finish_reason: str = "stop",
        latency_ms: float = 0.0,
    ) -> None:
        """Record a response. No-ops when the cache is disabled."""
        if not self.enabled:
            return
        with self._lock:
            self._store[key] = {
                "content": content,
                "model_id": model_id,
                "usage": usage,
                "finish_reason": finish_reason,
                "origin_latency_ms": round(latency_ms, 3),
                "cached_at": datetime.now(timezone.utc).isoformat(),
            }
            self._flush()
        log.debug("cache.stored", key=key[:12], model=model_id)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            models: dict[str, int] = {}
            for entry in self._store.values():
                mid = str(entry.get("model_id", "unknown"))
                models[mid] = models.get(mid, 0) + 1
            return {
                "enabled": self.enabled,
                "path": str(self.path),
                "entries": len(self._store),
                "by_model": models,
            }

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            if self.enabled and self.path.exists():
                self._flush()
