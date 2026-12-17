"""OpenRouter HTTP client with retries and a per-model circuit breaker.

OpenRouter is the single egress point for every model in this build, so this
module is the only place in the codebase that performs outbound LLM I/O. That
containment is deliberate: cost accounting, retry policy, timeout policy and
failure classification all live in one auditable file.

Reliability behaviour
---------------------
* **Classified failures.** 408/409/429/5xx and transport errors are retryable
  (:class:`UpstreamTransientError`); 400/401/403/404/422 are not.
* **Bounded exponential backoff** with deterministic jitter derived from the
  attempt number -- no ``random`` calls, so retry timing stays reproducible.
* **Per-model circuit breaker.** After ``threshold`` consecutive failures a
  model is tripped open for a cooldown window; the gateway then fails over to
  the next model in the routing fallback chain instead of hammering a dead
  provider.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from nexus.errors import (
    CircuitOpenError,
    ConfigurationError,
    UpstreamLLMError,
    UpstreamTransientError,
)
from nexus.observability import get_logger
from nexus.observability.metrics import METRICS
from nexus.schemas.llm import ChatMessage

log = get_logger(__name__)

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 522, 524}


@dataclass
class _BreakerState:
    failures: int = 0
    opened_at: float | None = None


@dataclass
class CircuitBreaker:
    """Per-model consecutive-failure breaker."""

    threshold: int = 3
    cooldown_s: float = 30.0
    _states: dict[str, _BreakerState] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def is_open(self, model_id: str) -> bool:
        with self._lock:
            state = self._states.get(model_id)
            if state is None or state.opened_at is None:
                return False
            if time.monotonic() - state.opened_at >= self.cooldown_s:
                # Cooldown elapsed: half-open, give the model another chance.
                state.opened_at = None
                state.failures = 0
                return False
            return True

    def record_success(self, model_id: str) -> None:
        with self._lock:
            self._states[model_id] = _BreakerState()

    def record_failure(self, model_id: str) -> None:
        with self._lock:
            state = self._states.setdefault(model_id, _BreakerState())
            state.failures += 1
            if state.failures >= self.threshold and state.opened_at is None:
                state.opened_at = time.monotonic()
                METRICS.increment("circuit_opened_total", model=model_id)
                log.warning(
                    "circuit.opened",
                    model=model_id,
                    failures=state.failures,
                    cooldown_s=self.cooldown_s,
                )

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                model: {
                    "failures": s.failures,
                    "open": s.opened_at is not None,
                }
                for model, s in self._states.items()
            }

    def reset(self) -> None:
        with self._lock:
            self._states.clear()


class OpenRouterClient:
    """Thin, synchronous OpenRouter chat-completions client."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        app_title: str = "NEXUS Orchestrator",
        referer: str = "http://localhost:8000",
        timeout_s: float = 60.0,
        max_retries: int = 2,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.app_title = app_title
        self.referer = referer
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.breaker = breaker or CircuitBreaker()
        self._client: httpx.Client | None = None
        self._client_lock = threading.Lock()

    # --- Plumbing -----------------------------------------------------------
    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise ConfigurationError(
                "OPENROUTER_API_KEY is not set; cannot make live calls "
                "(set MOCK_LLM=true for offline operation)"
            )
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            # OpenRouter attribution headers.
            "HTTP-Referer": self.referer,
            "X-Title": self.app_title,
        }

    def _http(self) -> httpx.Client:
        with self._client_lock:
            if self._client is None:
                self._client = httpx.Client(timeout=self.timeout_s)
            return self._client

    def close(self) -> None:
        with self._client_lock:
            if self._client is not None:
                self._client.close()
                self._client = None

    @staticmethod
    def _backoff_seconds(attempt: int) -> float:
        """Exponential backoff with deterministic jitter (0.5s, 1.15s, 2.45s...)."""
        return min(8.0, (2**attempt) * 0.5 + (attempt * 0.15))

    # --- API ----------------------------------------------------------------
    def list_models(self) -> list[dict[str, Any]]:
        """``GET /models`` -- used by the catalog drift probe."""
        response = self._http().get(f"{self.base_url}/models", headers=self._headers())
        response.raise_for_status()
        payload = response.json()
        return list(payload.get("data", []))

    def chat_completion(
        self,
        *,
        model_id: str,
        messages: list[ChatMessage],
        max_output_tokens: int,
        temperature: float = 0.0,
        json_mode: bool = False,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call ``POST /chat/completions`` with retries and breaker protection.

        Returns:
            ``{"content", "usage", "finish_reason", "model", "attempts", "raw"}``.

        Raises:
            CircuitOpenError: the breaker for ``model_id`` is open.
            UpstreamTransientError: all retries exhausted on a retryable failure.
            UpstreamLLMError: non-retryable provider error.
        """
        if self.breaker.is_open(model_id):
            raise CircuitOpenError(
                f"Circuit breaker is open for model '{model_id}'", model_id=model_id
            )

        body: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "max_tokens": max_output_tokens,
            "temperature": temperature,
            # Explicitly opt out of upstream usage accounting surprises: we want
            # the token counts in the response body.
            "usage": {"include": True},
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if extra_body:
            body.update(extra_body)

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                started = time.perf_counter()
                response = self._http().post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=body,
                )
                elapsed_ms = (time.perf_counter() - started) * 1000.0

                if response.status_code in RETRYABLE_STATUS:
                    raise UpstreamTransientError(
                        f"OpenRouter returned retryable status {response.status_code}",
                        status_code=response.status_code,
                        model_id=model_id,
                        body=response.text[:400],
                    )
                if response.status_code >= 400:
                    raise UpstreamLLMError(
                        f"OpenRouter returned status {response.status_code}",
                        status_code=response.status_code,
                        model_id=model_id,
                        body=response.text[:400],
                    )

                parsed = self._parse(response.json(), model_id)
                parsed["attempts"] = attempt + 1
                parsed["latency_ms"] = round(elapsed_ms, 3)
                self.breaker.record_success(model_id)
                METRICS.increment("llm_upstream_total", model=model_id, result="ok")
                return parsed

            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = UpstreamTransientError(
                    f"Transport failure calling OpenRouter: {exc}", model_id=model_id
                )
            except UpstreamTransientError as exc:
                last_error = exc
            except UpstreamLLMError:
                # Non-retryable: fail fast, but still count against the breaker.
                self.breaker.record_failure(model_id)
                METRICS.increment("llm_upstream_total", model=model_id, result="error")
                raise

            self.breaker.record_failure(model_id)
            METRICS.increment("llm_upstream_total", model=model_id, result="retry")
            if attempt < self.max_retries:
                delay = self._backoff_seconds(attempt)
                log.warning(
                    "llm.retry",
                    model=model_id,
                    attempt=attempt + 1,
                    delay_s=delay,
                    error=str(last_error)[:200],
                )
                time.sleep(delay)

        assert last_error is not None
        raise last_error

    # --- Response normalisation --------------------------------------------
    @staticmethod
    def _parse(payload: dict[str, Any], model_id: str) -> dict[str, Any]:
        """Normalise an OpenAI-compatible response body."""
        choices = payload.get("choices") or []
        if not choices:
            raise UpstreamLLMError(
                "OpenRouter response contained no choices",
                model_id=model_id,
                payload_keys=sorted(payload),
            )
        message = choices[0].get("message") or {}
        finish_reason = choices[0].get("finish_reason", "stop") or "stop"
        content = message.get("content")
        if content is None:
            content = choices[0].get("text", "")
        content = (content or "").strip()

        if not content:
            # Reasoning models emit a separate chain-of-thought channel and can
            # return empty `content` when the completion budget is consumed
            # before any answer is produced. That is a usable-response failure,
            # not a success: raising a *retryable* error makes the gateway fail
            # over to the next model in the chain instead of handing a caller an
            # empty answer.
            reasoning_chars = len(str(message.get("reasoning") or ""))
            raise UpstreamTransientError(
                "Model returned no answer content"
                + (
                    f"; the completion budget was consumed by {reasoning_chars} "
                    f"characters of reasoning (finish_reason={finish_reason})"
                    if reasoning_chars
                    else f" (finish_reason={finish_reason})"
                ),
                model_id=model_id,
                finish_reason=finish_reason,
                reasoning_chars=reasoning_chars,
            )

        usage = payload.get("usage") or {}
        return {
            "content": content,
            "usage": {
                "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                "total_tokens": int(usage.get("total_tokens", 0) or 0),
            },
            "finish_reason": finish_reason,
            "model": payload.get("model", model_id),
            "raw": payload,
        }
