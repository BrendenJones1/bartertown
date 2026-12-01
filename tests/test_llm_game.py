"""Full games played by LLM agents on the mock provider (CLAUDE.md §6). No network."""

import json
import random
from collections import Counter
from pathlib import Path

from paperclip.actions import Phase, parse_action
from paperclip.agents.llm import (
    AGENT_ROLE,
    make_llm_agents,
    mock_agent_backend,
    mock_agent_responder,
    parse_reply,
)
from paperclip.agents.prompts import (
    PUBLIC_SECTIONS,
    STATE_HEADER,
    build_messages,
    parse_state,
    retry_prompt,
    user_prompt,
)
from paperclip.config import load_config
from paperclip.engine import new_game, run_game
from paperclip.judges import (
    CRAFTING_JUDGE_ROLE,
    NORMALIZER_ROLE,
    LLMAppraiser,
    register_mock_judges,
)
from paperclip.llm.client import LLMClient, LLMRequest
from paperclip.observation import build_observation, lot_view
from paperclip.world import generate_world

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config" / "tournament.yaml")
SHORT = CONFIG.game.model_copy(update={"turns": 5})
N = 8
SEED = 101


def _mock_game(calls_log=None, game=SHORT):
    world = generate_world(SEED, game, N)
    client = LLMClient(register_mock_judges(mock_agent_backend(seed=7)), calls_log=calls_log)
    agents = make_llm_agents(CONFIG.seats, client, game.agent_temperature)
    appraiser = LLMAppraiser.for_seats(client, CONFIG.judges, CONFIG.seats)
    return world, run_game(world, game, agents, appraiser), agents


def test_full_game_with_mock_llm_agents_trades_bids_and_crafts(tmp_path):
    log = tmp_path / "calls.jsonl"
    world, state, agents = _mock_game(calls_log=log)

    assert state.turn == SHORT.turns
    assert len(state.ticker) >= 5  # real trades executed
    assert sum(r.winner is not None for r in state.auction_results) >= 3
    # The engine turns agent exceptions into passes; none may hide behind a quiet game.
    bad = ("invalid_action", "invalid_bid", "invalid_craft", "craft_failed", "agent_error")
    assert not [e for e in state.events if e["type"] in bad]
    assert all(not a.stats["retries"] and not a.stats["llm_errors"] for a in agents)

    crafts = [e for e in state.events if e["type"] == "craft"]
    assert len(crafts) >= 3
    for craft in crafts:  # the item carries the normalizer's text, not the agent's hype
        item = state.items[craft["item"]]
        assert item.crafted and item.name.endswith(" assembly") and "Legendary" not in item.name
        assert len(craft["scores"]) == 4 and not craft["dropped"]

    held = Counter(i for inv in state.inventories for i in inv) + Counter(state.reserve)
    created = Counter(e["item"] for e in crafts)
    destroyed = Counter(i for e in crafts for i in e["items"])
    assert held == Counter(list(world.items)) + created - destroyed  # nothing else gained/lost
    assert sum(held.values()) == len(world.items) + len(crafts) - sum(destroyed.values())

    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert all(c["ok"] for c in calls)
    by_role = Counter(c["role"] for c in calls)
    assert by_role[AGENT_ROLE] == sum(a.stats["calls"] for a in agents)
    assert by_role[NORMALIZER_ROLE] == len(crafts)
    assert by_role[CRAFTING_JUDGE_ROLE] == 4 * len(crafts)  # five judges minus one family
    assert {c["model"] for c in calls if c["role"] == AGENT_ROLE} == {s.model for s in CONFIG.seats}
    assert {c["model"] for c in calls if c["role"] == NORMALIZER_ROLE} == {CONFIG.judges.normalizer}
    judges = {c["model"] for c in calls if c["role"] == CRAFTING_JUDGE_ROLE}
    assert judges <= {j.model for j in CONFIG.judges.panel}


def test_mock_llm_game_is_deterministic():
    _, a, _ = _mock_game()
    _, b, _ = _mock_game()
    assert a.events == b.events and a.inventories == b.inventories and a.values == b.values
    assert any(e["type"] == "craft" for e in a.events)


def test_prompts_for_different_seats_share_the_public_sections_as_a_prefix():
    _, state, _ = _mock_game()  # through turn 5, when the first trend shock fires
    obs = [
        build_observation(state, 0, Phase.TRADE_OFFER, trade_round=1),
        build_observation(state, 5, Phase.AUCTION_BID, auction_lot=lot_view(state, "skydiving")),
    ]
    prompts = [user_prompt(o) for o in obs]
    public = obs[0].model_dump(mode="json", include=set(PUBLIC_SECTIONS))
    assert all(public[k] for k in PUBLIC_SECTIONS)  # a mid-game state, nothing empty
    body = json.dumps({k: public[k] for k in PUBLIC_SECTIONS}, separators=(",", ":"))
    prefix = f"{STATE_HEADER}\n{body[:-1]},"
    assert all(p.startswith(prefix) for p in prompts)
    for o, p in zip(obs, prompts, strict=True):  # reordered only: same fields and content
        assert list(parse_state(p))[:3] == list(PUBLIC_SECTIONS)
        assert parse_state(p) == o.model_dump(mode="json", exclude_none=True)


def test_mock_responder_reads_state_through_a_retry():
    state = new_game(generate_world(SEED, SHORT, N), SHORT)
    state.turn = 1
    obs = build_observation(state, 0, Phase.AUCTION_BID, auction_lot=lot_view(state, "skydiving"))
    messages = [
        *build_messages(obs),
        {"role": "assistant", "content": "oops"},
        {"role": "user", "content": retry_prompt(Phase.AUCTION_BID, "no JSON")},
    ]
    for i in range(20):
        req = LLMRequest("m", tuple(messages), 0.7, AGENT_ROLE)
        action = parse_reply(Phase.AUCTION_BID, mock_agent_responder(req, random.Random(i)))
        assert set(action.items) <= set(state.inventories[0])
        assert parse_action(Phase.AUCTION_BID, action.model_dump()) == action
