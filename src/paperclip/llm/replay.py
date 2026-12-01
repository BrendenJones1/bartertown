"""Record/replay cassettes so tests never hit the network.

A cassette is a JSON file of recorded responses keyed by ``LLMRequest.key()``. Several
responses may share a key (the same request made repeatedly); replay serves them in recorded
order and fails loudly when a request was never recorded or has been replayed more often than
it was recorded.
"""

import json
import threading
from pathlib import Path
from typing import Any

from paperclip.llm.client import Backend, BackendResponse, LLMError, LLMRequest

CASSETTE_VERSION = 1


class CassetteMissError(LLMError):
    """Replay was asked for a request the cassette has no (remaining) response for."""


class RecordingBackend:
    """Wraps a real backend and writes every response to the cassette at ``path``."""

    def __init__(self, inner: Backend, path: Path) -> None:
        self._inner = inner
        self._path = Path(path)
        self._entries: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def complete(self, request: LLMRequest) -> BackendResponse:
        resp = self._inner.complete(request)
        entry = {
            "key": request.key(),
            "request": {
                "model": request.model,
                "messages": [dict(m) for m in request.messages],
                "temperature": request.temperature,
            },
            "response": {
                "text": resp.text,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "cost_usd": resp.cost_usd,
            },
        }
        with self._lock:
            self._entries.append(entry)
            self._path.parent.mkdir(parents=True, exist_ok=True)
            doc = {"version": CASSETTE_VERSION, "entries": self._entries}
            self._path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", "utf-8")
        return resp


class ReplayBackend:
    """Serves responses from a ``RecordingBackend`` cassette. Never touches the network."""

    def __init__(self, path: Path) -> None:
        doc = json.loads(Path(path).read_text("utf-8"))
        if doc.get("version") != CASSETTE_VERSION:
            raise ValueError(f"Unsupported cassette version in {path}: {doc.get('version')!r}")
        self._responses: dict[str, list[BackendResponse]] = {}
        for entry in doc["entries"]:
            self._responses.setdefault(entry["key"], []).append(
                BackendResponse(**entry["response"])
            )
        self._served: dict[str, int] = {}
        self._lock = threading.Lock()

    def complete(self, request: LLMRequest) -> BackendResponse:
        key = request.key()
        with self._lock:
            recorded = self._responses.get(key, [])
            index = self._served.get(key, 0)
            if index >= len(recorded):
                raise CassetteMissError(
                    f"No recorded response for model={request.model!r} role={request.role!r} "
                    f"(key {key[:12]}; recorded {len(recorded)}, already replayed {index}). "
                    "Re-record the cassette if prompts changed."
                )
            self._served[key] = index + 1
        return recorded[index]
