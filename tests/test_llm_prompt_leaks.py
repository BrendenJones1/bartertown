"""Audit the text actually sent to models (CLAUDE.md §6): no hidden numbers, ever.

Plays a full game with mock LLM agents in a world where every base value, every seat's
preference multiplier, every trend multiplier and every crafted item's appraisal is a
distinctive number, records every message sent for each seat, and checks none of the
forbidden numbers appears in it.
"""

import json
import re
from dataclasses import replace
from pathlib import Path

from paperclip.actions import Phase
from paperclip.agents.llm import LLMAgent, mock_agent_backend
from paperclip.agents.prompts import parse_state
from paperclip.config import load_config
from paperclip.engine import run_game
from paperclip.judges import CRAFTING_JUDGE_ROLE, LLMAppraiser, register_mock_judges
from paperclip.llm.client import LLMClient
from paperclip.llm.mock import MockBackend
from paperclip.world import CATEGORIES, TrendShock, generate_world, load_catalog

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config" / "tournament.yaml")
GAME = CONFIG.game.model_copy(update={"turns": 5, "starting_value_ceiling": 1e9})
N = 8
SEED = 101
NUMBER = re.compile(r"\d+(?:\.\d+)?")


class Recording:
    def __init__(self, inner):
        self.inner, self.requests = inner, []

    def complete(self, request):
        self.requests.append(request)
        return self.inner.complete(request)


def _distinctive_world():
    # Base values 30011, 30048, ...: five digits, never a counter or a description number.
    catalog = [
        c.model_copy(update={"base_value": 30011.0 + 37 * i}) for i, c in enumerate(load_catalog())
    ]
    world = generate_world(SEED, GAME, N, catalog=catalog)
    prefs = tuple(
        {cat: round(0.5 + (seat * 10 + c + 1) / 997, 6) for c, cat in enumerate(CATEGORIES)}
        for seat in range(N)
    )
    trends = (
        TrendShock(2, "office", 2.71828, "TRENDING: office items are suddenly all the rage!"),
        TrendShock(4, "kitchen", 0.57721, "SLUMP: interest in kitchen items is fading fast."),
    )
    return replace(world, preferences=prefs, trends=trends)


def _all_values(world):
    """Every base value any item has during the game, before and after each shock."""
    values = []
    for item in world.items.values():
        v = item.base_value
        values.append(v)
        for shock in world.trends:
            if shock.category == item.category:
                v *= shock.multiplier
                values.append(v)
    return values


def _craft_values(state):
    """Every number a craft produced (scores, median, input sum, cap, value), plus the
    crafted item's value after each later trend shock."""
    values = []
    for e in (e for e in state.events if e["type"] == "craft"):
        values += [e["panel_median"], e["input_value"], e["cap"], e["value"]]
        values += e["scores"].values()
        v = e["value"]
        for shock in state.world.trends:
            if shock.turn > e["turn"] and shock.category == e["category"]:
                v *= shock.multiplier
                values.append(v)
    return values


def _distinctive_judge(request, rng):
    # 40013.371 + ..., distinctive and always under the cap (inputs are worth 30011+ each).
    return json.dumps({"score": round(40013.371 + 997 * rng.random(), 3), "justification": "ok"})


def _appraiser():
    backend = register_mock_judges(MockBackend(seed=5))
    backend.register(CRAFTING_JUDGE_ROLE, _distinctive_judge)
    return LLMAppraiser.for_seats(LLMClient(backend), CONFIG.judges, CONFIG.seats)


def test_no_values_foreign_preferences_or_trend_multipliers_in_any_prompt():
    world = _distinctive_world()
    inner = mock_agent_backend(seed=3)
    backends = [Recording(inner) for _ in range(N)]
    agents = [LLMAgent(LLMClient(b), "mock/model", GAME.agent_temperature) for b in backends]
    state = run_game(world, GAME, agents, _appraiser())
    assert state.ticker and any(r.winner is not None for r in state.auction_results)
    assert any(e["type"] == "craft" for e in state.events)

    values = _all_values(world) + _craft_values(state)
    assert any(v > 40000 for v in _craft_values(state))
    multipliers = {m for s in world.trends for m in (s.multiplier, round(s.multiplier, 2))}
    phases_seen = set()
    for seat, backend in enumerate(backends):
        assert backend.requests
        foreign = {
            p for s, prefs in enumerate(world.preferences) if s != seat for p in prefs.values()
        }
        own = set(world.preferences[seat].values())
        own_seen = set()
        for request in backend.requests:
            text = "\n".join(m["content"] for m in request.messages)
            user = request.messages[1]["content"]
            assert parse_state(user)["seat"] == seat
            phases_seen.add(parse_state(user)["phase"])
            for token in NUMBER.findall(text):
                x = float(token)
                # Within 1 of a value also catches rounded or truncated renderings.
                assert not any(abs(x - v) <= 1 for v in values), (seat, token)
                assert x not in foreign, (seat, token)
                assert x not in multipliers, (seat, token)
                if x in own:
                    own_seen.add(x)
        assert own_seen == own  # sanity: the check can see preference-like numbers
    assert phases_seen == {str(p) for p in Phase}
