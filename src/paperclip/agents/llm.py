"""LLM-backed agent (CLAUDE.md §6): prompts from ``agents.prompts``, calls via ``LLMClient``.

Each ``act`` is stateless: one system + one user message built from the observation (which
already carries the agent's own history). A reply that is not a valid action gets ONE retry
quoting the validation error; a second failure, or a provider error, is a pass.
"""

import itertools
import json
import re
from collections import Counter
from collections.abc import Iterator, Sequence

from paperclip.actions import DEFAULTS, ActionError, Phase, parse_action
from paperclip.agents.prompts import build_messages, retry_prompt
from paperclip.config import Seat
from paperclip.llm.client import LLMClient, LLMError
from paperclip.observation import Observation

AGENT_ROLE = "agent"
MAX_ATTEMPTS = 2  # the first reply plus one retry (CLAUDE.md §6)
MAX_ECHO_CHARS = 2000  # cap on a bad reply quoted back in the retry, to bound tokens

_DECODER = json.JSONDecoder()
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


_NOTHING = object()


def _decode(text: str, start: int = 0, *, whole: bool = False) -> object:
    """The JSON value in ``text`` (all of it if ``whole``, else from ``start``), or _NOTHING."""
    try:
        return json.loads(text) if whole else _DECODER.raw_decode(text, start)[0]
    except ValueError:
        return _NOTHING


def _candidates(text: str) -> Iterator[object]:
    """JSON values found in ``text``: the whole reply, fenced blocks, then each ``{...}``."""
    chunks = [text.strip(), *(m.strip() for m in _FENCE.findall(text))]
    found = (_decode(chunk, whole=True) for chunk in chunks)
    found_inline = (_decode(text, i) for i, ch in enumerate(text) if ch == "{")
    for value in itertools.chain(found, found_inline):
        if value is not _NOTHING:
            yield value


def parse_reply(phase: Phase, text: str) -> object:
    """The first JSON value in ``text`` that is a valid ``phase`` action.

    Tolerates prose and code fences around the JSON. Raises ``ActionError`` with the first
    candidate's validation error, or a "no JSON" error if the reply contains none.
    """
    first_error: ActionError | None = None
    for candidate in _candidates(text):
        try:
            return parse_action(phase, candidate)
        except ActionError as e:
            first_error = first_error or e
    raise first_error or ActionError("the reply contains no JSON object")


class LLMAgent:
    """Implements ``agents.base.Agent`` by asking ``model`` through ``client``.

    ``stats`` counts calls, retries, fallbacks to pass after two bad replies, and provider
    errors (``LLMError`` after the client's own retries), which also become a pass.
    """

    def __init__(
        self,
        client: LLMClient,
        model: str,
        temperature: float,
        *,
        max_tokens: int | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.stats: Counter[str] = Counter()

    def act(self, observation: Observation, phase: Phase) -> object:
        messages = build_messages(observation)
        for attempt in range(MAX_ATTEMPTS):
            if attempt:
                self.stats["retries"] += 1
            self.stats["calls"] += 1
            try:
                text = self.client.complete(
                    self.model,
                    messages,
                    temperature=self.temperature,
                    role=AGENT_ROLE,
                    max_tokens=self.max_tokens,
                ).text
            except LLMError:
                self.stats["llm_errors"] += 1
                return DEFAULTS[phase]
            try:
                return parse_reply(phase, text)
            except ActionError as e:
                messages = [
                    *messages,
                    {"role": "assistant", "content": text[:MAX_ECHO_CHARS]},
                    {"role": "user", "content": retry_prompt(phase, str(e))},
                ]
        self.stats["fallbacks"] += 1
        return DEFAULTS[phase]


def make_llm_agents(
    seats: Sequence[Seat], client: LLMClient, temperature: float, *, max_tokens: int | None = None
) -> list[LLMAgent]:
    """One agent per seat position, each playing that seat's model."""
    return [LLMAgent(client, s.model, temperature, max_tokens=max_tokens) for s in seats]
