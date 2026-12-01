"""The single entry point for every LLM call (CLAUDE.md §8).

``LLMClient`` owns retries, timeouts and ``calls.jsonl`` logging. The actual transport is an
injected ``Backend``: ``LiteLLMBackend`` for real calls, ``MockBackend`` / ``ReplayBackend``
(see ``mock.py`` / ``replay.py``) for tests and smoke runs. Nothing else in the codebase imports
``litellm``, and this module only imports it lazily inside ``LiteLLMBackend``.
"""

import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

# Key-looking tokens (sk-..., sk-ant-..., xai-...), incl. LiteLLM masks like sk-ab****cd.
_KEY_FRAGMENT = re.compile(r"\b(?:sk|xai)-[A-Za-z0-9_*.-]{4,}")

# One lock for every ``calls.jsonl`` append in the process: games run concurrently, each with
# its own ``LLMClient``, and all of them write to the same file.
_LOG_LOCK = threading.Lock()

# LiteLLM model-string prefix -> env var holding that provider's key (CLAUDE.md §8).
API_KEY_ENV_VARS: dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "xai": "XAI_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
}


def _redact(text: str, environ: Mapping[str, str] | None = None) -> str:
    """Remove provider API key material from ``text``.

    Replaces the actual value of each provider key env var (when set and non-empty) and any
    key-looking ``sk-``/``xai-`` fragment with ``[REDACTED]``.
    """
    env = os.environ if environ is None else environ
    for var in API_KEY_ENV_VARS.values():
        value = env.get(var)
        if value:
            text = text.replace(value, "[REDACTED]")
    return _KEY_FRAGMENT.sub("[REDACTED]", text)


class LLMError(Exception):
    """Base class for LLM-layer failures. Not retried."""


class TransientLLMError(LLMError):
    """A failure worth retrying (rate limit, timeout, connection or 5xx error)."""


class MissingAPIKeyError(LLMError):
    """The provider API key env var for a model is unset or empty."""


@dataclass(frozen=True)
class LLMRequest:
    """One chat-completion request as seen by a backend."""

    model: str
    messages: tuple[Mapping[str, str], ...]
    temperature: float
    role: str
    max_tokens: int | None = None
    timeout: float | None = None

    def key(self) -> str:
        """Stable hash of what determines a response (model, messages, temperature).

        ``role``, ``max_tokens`` and ``timeout`` are excluded so cassettes survive relabelling.
        """
        payload = json.dumps(
            [self.model, [dict(m) for m in self.messages], self.temperature], sort_keys=True
        )
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class BackendResponse:
    """What a backend returns. ``cost_usd`` is ``None`` when no price is known."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float | None = None


@dataclass(frozen=True)
class Completion:
    """What callers of ``LLMClient.complete`` get back."""

    text: str
    model: str
    role: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float | None
    latency_s: float
    attempts: int


class Backend(Protocol):
    def complete(self, request: LLMRequest) -> BackendResponse:
        """Perform one attempt. Raise ``TransientLLMError`` to ask for a retry."""
        ...


def require_api_key(model: str, environ: Mapping[str, str] | None = None) -> None:
    """Raise ``MissingAPIKeyError`` naming the env var if ``model``'s provider key is unset.

    Models whose prefix is not one of the five known providers are not checked.
    """
    env = os.environ if environ is None else environ
    var = API_KEY_ENV_VARS.get(model.split("/", 1)[0])
    if var is not None and not env.get(var):
        raise MissingAPIKeyError(f"Model {model!r} needs the {var} environment variable to be set.")


class LiteLLMBackend:
    """Real transport. ``litellm`` is imported on first use, never at module import."""

    def __init__(self, environ: Mapping[str, str] | None = None) -> None:
        self._environ = environ

    def _redacted(self, exc: Exception) -> str:
        return _redact(f"{type(exc).__name__}: {exc}", self._environ)

    def complete(self, request: LLMRequest) -> BackendResponse:
        require_api_key(request.model, self._environ)
        import litellm

        kwargs: dict[str, Any] = {
            "model": request.model,
            "messages": [dict(m) for m in request.messages],
            "temperature": request.temperature,
            "num_retries": 0,  # retries are LLMClient's job
        }
        if request.timeout is not None:
            kwargs["timeout"] = request.timeout
        if request.max_tokens is not None:
            kwargs["max_tokens"] = request.max_tokens
        transient = (
            litellm.RateLimitError,
            litellm.Timeout,
            litellm.APIConnectionError,
            litellm.ServiceUnavailableError,
            litellm.InternalServerError,
            litellm.BadGatewayError,
        )
        try:
            response = litellm.completion(**kwargs)
        except transient as exc:
            raise TransientLLMError(self._redacted(exc)) from exc
        except Exception as exc:
            raise LLMError(self._redacted(exc)) from exc

        try:
            text = response.choices[0].message.content or ""
        except Exception as exc:  # empty choices, missing message: not worth a retry
            raise LLMError(f"malformed response: {self._redacted(exc)}") from exc
        if not isinstance(text, str):
            raise LLMError(f"malformed response: content is {type(text).__name__}, not str")
        usage = getattr(response, "usage", None)
        try:
            cost: float | None = float(litellm.completion_cost(completion_response=response))
        except Exception:  # no price for this model: log None rather than crash a game
            cost = None
        return BackendResponse(
            text=text,
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            cost_usd=cost,
        )


class LLMClient:
    """Retrying, logging wrapper around a ``Backend``.

    ``calls_log`` is appended to (one JSON line per ``complete`` call, including failures);
    pass ``None`` to disable logging. ``sleep`` and ``clock`` are injectable so tests neither
    wait nor depend on wall time.
    """

    def __init__(
        self,
        backend: Backend,
        calls_log: Path | None = None,
        *,
        max_retries: int = 3,
        timeout: float = 120.0,
        backoff_base: float = 1.0,
        backoff_max: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self._backend = backend
        self._calls_log = Path(calls_log) if calls_log is not None else None
        self._max_retries = max_retries
        self._timeout = timeout
        self._backoff_base = backoff_base
        self._backoff_max = backoff_max
        self._sleep = sleep
        self._clock = clock

    def complete(
        self,
        model: str,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float,
        role: str,
        max_tokens: int | None = None,
    ) -> Completion:
        """Run one completion. ``role`` ("agent", "normalizer", ...) is used for logging
        and for role-specific mock responders."""
        request = LLMRequest(
            model=model,
            messages=tuple(dict(m) for m in messages),
            temperature=temperature,
            role=role,
            max_tokens=max_tokens,
            timeout=self._timeout,
        )
        start = self._clock()
        attempts = 0
        while True:
            attempts += 1
            try:
                resp = self._backend.complete(request)
            except TransientLLMError as exc:
                if attempts > self._max_retries:
                    self._log(request, attempts, self._clock() - start, error=exc)
                    raise
                self._sleep(min(self._backoff_base * 2 ** (attempts - 1), self._backoff_max))
            except Exception as exc:
                self._log(request, attempts, self._clock() - start, error=exc)
                raise
            else:
                latency = self._clock() - start
                completion = Completion(
                    text=resp.text,
                    model=model,
                    role=role,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    cost_usd=resp.cost_usd,
                    latency_s=latency,
                    attempts=attempts,
                )
                self._log(request, attempts, latency, completion=completion)
                return completion

    def _log(
        self,
        request: LLMRequest,
        attempts: int,
        latency: float,
        *,
        completion: Completion | None = None,
        error: Exception | None = None,
    ) -> None:
        if self._calls_log is None:
            return
        record: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "model": request.model,
            "role": request.role,
            "ok": error is None,
            "attempts": attempts,
            "latency_s": round(latency, 6),
            "prompt_tokens": completion.prompt_tokens if completion else 0,
            "completion_tokens": completion.completion_tokens if completion else 0,
            "cost_usd": completion.cost_usd if completion else None,
            "error": None if error is None else _redact(f"{type(error).__name__}: {error}"),
        }
        line = json.dumps(record, sort_keys=True)
        with _LOG_LOCK:
            self._calls_log.parent.mkdir(parents=True, exist_ok=True)
            with self._calls_log.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
