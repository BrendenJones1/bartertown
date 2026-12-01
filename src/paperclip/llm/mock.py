"""Deterministic mock provider for tests and CI smoke runs: no network, no API keys."""

import json
import random
from collections.abc import Callable

from paperclip.llm.client import BackendResponse, LLMRequest
from paperclip.rng import rng_for

# A responder turns (request, rng) into the reply text. ``rng`` is derived from the mock's
# seed and the request, so the same request always sees the same random stream.
Responder = Callable[[LLMRequest, random.Random], str]


def pass_responder(request: LLMRequest, rng: random.Random) -> str:
    """Default reply: a JSON "pass" action (CLAUDE.md §6 treats unparseable replies as pass)."""
    return json.dumps({"action": "pass"})


class MockBackend:
    """Same request -> same response. Replies come from a responder chosen by request role.

    Register per-role responders (e.g. ``"agent"``, ``"normalizer"``, ``"crafting_judge"``,
    ``"final_judge"``) to return valid JSON for that phase; other roles use ``default``.
    """

    def __init__(self, seed: int = 0, default: Responder = pass_responder) -> None:
        self._seed = seed
        self._default = default
        self._by_role: dict[str, Responder] = {}

    def register(self, role: str, responder: Responder) -> None:
        self._by_role[role] = responder

    def complete(self, request: LLMRequest) -> BackendResponse:
        rng = rng_for(self._seed, f"mock:{request.key()}")
        text = self._by_role.get(request.role, self._default)(request, rng)
        prompt_chars = sum(len(m.get("content", "")) for m in request.messages)
        return BackendResponse(
            text=text,
            prompt_tokens=max(1, prompt_chars // 4),
            completion_tokens=max(1, len(text) // 4),
            cost_usd=0.0,
        )
