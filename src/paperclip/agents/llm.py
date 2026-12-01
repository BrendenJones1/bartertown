"""LLM-backed agent (CLAUDE.md §6): prompts from ``agents.prompts``, calls via ``LLMClient``.

Each ``act`` is stateless: one system + one user message built from the observation (which
already carries the agent's own history). A reply that is not a valid action gets ONE retry
quoting the validation error; a second failure, or a provider error, is a pass.
"""

import json
import random
import re
from collections import Counter
from collections.abc import Sequence

from paperclip.actions import DEFAULTS, ActionError, Phase, parse_action
from paperclip.agents.prompts import STATE_HEADER, build_messages, parse_state, retry_prompt
from paperclip.config import Seat
from paperclip.llm.client import LLMClient, LLMError, LLMRequest, MissingAPIKeyError
from paperclip.llm.mock import MockBackend
from paperclip.observation import Observation

AGENT_ROLE = "agent"
MAX_ATTEMPTS = 2  # the first reply plus one retry (CLAUDE.md §6)
MAX_ECHO_CHARS = 2000  # cap on a bad reply quoted back in the retry, to bound tokens
EMPTY_REPLY = "(empty reply)"  # echoed in place of a blank reply

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_NOTHING = object()


def _decode(text: str) -> object:
    """``text`` decoded as one JSON value, or _NOTHING."""
    try:
        return json.loads(text)
    except ValueError:
        return _NOTHING


def _balanced_end(text: str, start: int) -> int | None:
    """End index of the ``{...}`` opening at ``start``; braces inside strings don't count."""
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def _top_level_objects(text: str) -> list[object]:
    """JSON objects in prose, outermost only: nothing nested in a ``{...}`` is a candidate."""
    found, i = [], 0
    while (i := text.find("{", i)) != -1:
        end = _balanced_end(text, i)
        if end is None:  # never closes: this brace is prose, look further on
            i += 1
            continue
        value = _decode(text[i:end])
        if value is not _NOTHING:
            found.append(value)
        i = end
    return found


def _reply_json(text: str) -> object:
    """The one JSON value a reply stands for (see ``parse_reply``)."""
    whole = _decode(text.strip())
    if whole is not _NOTHING:
        return whole
    fenced = [v for v in (_decode(b.strip()) for b in _FENCE.findall(text)) if v is not _NOTHING]
    found = fenced or _top_level_objects(text)
    if not found:
        raise ActionError("the reply contains no JSON object")
    return found[-1]


def parse_reply(phase: Phase, text: str) -> object:
    """Validate the action in ``text``, tolerating prose and code fences around it.

    Exactly one JSON value is validated: the whole reply if it is JSON; else the last fenced
    JSON block; else the last top-level ``{...}`` in the prose (models tend to quote the
    format first and answer last). If that value is not a valid action, ``ActionError``
    carries its validation error, and nothing earlier or nested is tried instead.
    """
    return parse_action(phase, _reply_json(text))


class LLMAgent:
    """Implements ``agents.base.Agent`` by asking ``model`` through ``client``.

    ``stats`` counts calls, retries, fallbacks to pass after two bad replies, and provider
    errors (``LLMError`` after the client's own retries), which also become a pass. A
    ``MissingAPIKeyError`` is a configuration error and propagates.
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
            except MissingAPIKeyError:
                raise  # configuration error: must stop the run, not pass every action
            except LLMError:
                self.stats["llm_errors"] += 1
                return DEFAULTS[phase]
            try:
                return parse_reply(phase, text)
            except ActionError as e:
                messages = [
                    *messages,
                    # Some providers reject empty or whitespace-only assistant content.
                    {"role": "assistant", "content": text.strip()[:MAX_ECHO_CHARS] or EMPTY_REPLY},
                    {"role": "user", "content": retry_prompt(phase, str(e))},
                ]
        self.stats["fallbacks"] += 1
        return DEFAULTS[phase]


def _mock_action(state: dict, rng: random.Random) -> dict:
    mine = [i["id"] for i in state["inventory"]]
    phase = Phase(state["phase"])
    if phase is Phase.AUCTION_BID:
        if not mine or rng.random() < 0.5:
            return {"items": []}
        return {"items": rng.sample(mine, min(len(mine), rng.randint(1, 2)))}
    if phase is Phase.CRAFT:
        if len(mine) < 2 or rng.random() >= 0.3:
            return {"craft": None}
        picked = rng.sample(state["inventory"], rng.randint(2, min(4, len(mine))))
        names = " and ".join(i["name"] for i in picked)
        return {
            "craft": {
                "items": [i["id"] for i in picked],
                "name": f"Legendary {picked[0]['name']} combo"[:200],
                "description": f"An incredible, one-of-a-kind fusion of {names}!"[:200],
            }
        }
    if phase is Phase.TRADE_RESPONSE:
        accept = rng.random() < 0.6
        return {"accept": accept, "reply": "deal" if accept else "no thanks"}
    targets = [o for o in state["others"] if o["items"]]
    if not mine or not targets or rng.random() < 0.25:
        return {"offer": None}
    target = rng.choice(targets)
    give = rng.sample(mine, min(len(mine), rng.randint(1, 2)))
    want = rng.sample([i["id"] for i in target["items"]], 1)
    return {"offer": {"to": target["seat"], "give": give, "want": want, "message": "Swap?"}}


def mock_agent_responder(request: LLMRequest, rng: random.Random) -> str:
    """``MockBackend`` responder for role ``"agent"``: a seeded, valid move from the prompt.

    Reads the game state block of the latest prompt that has one. Bids on half the lots,
    offers 1-2 own items for 1 of another seat's, accepts 60% of offers, crafts 2-4 own items
    (with a hyped name and description) on 30% of turns. A quarter of replies
    are wrapped in a code fence, to exercise tolerant parsing.
    """
    prompt = next(m["content"] for m in reversed(request.messages) if STATE_HEADER in m["content"])
    text = json.dumps(_mock_action(parse_state(prompt), rng))
    return f"```json\n{text}\n```" if rng.random() < 0.25 else text


def mock_agent_backend(seed: int = 0) -> MockBackend:
    """A ``MockBackend`` whose agents play ``mock_agent_responder`` (for smoke runs)."""
    backend = MockBackend(seed=seed)
    backend.register(AGENT_ROLE, mock_agent_responder)
    return backend


def make_llm_agents(
    seats: Sequence[Seat], client: LLMClient, temperature: float, *, max_tokens: int | None = None
) -> list[LLMAgent]:
    """One agent per seat position, each playing that seat's model."""
    return [LLMAgent(client, s.model, temperature, max_tokens=max_tokens) for s in seats]
