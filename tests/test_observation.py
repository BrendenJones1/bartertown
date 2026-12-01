"""Audit what agents receive (CLAUDE.md §6): no base values, no other seats' preferences."""

import copy
import json
from pathlib import Path

from pydantic import BaseModel

from paperclip.actions import Phase
from paperclip.agents.scripted import RandomTrader
from paperclip.appraisal import FixedAppraiser
from paperclip.config import load_config
from paperclip.engine import auction_phase, new_game, run_game
from paperclip.observation import build_observation, lot_view
from paperclip.world import generate_world

ROOT = Path(__file__).resolve().parents[1]
GAME = load_config(ROOT / "config" / "tournament.yaml").game
N = 8
SEED = 101

# Every key that may appear anywhere in an observation. A new field must be added here
# deliberately, after checking it does not leak hidden information.
ALLOWED_KEYS = {
    # Observation
    "seat", "turn", "total_turns", "phase", "trade_round", "trade_rounds_per_turn",
    "inventory", "preferences", "others", "news", "auction_results", "trade_ticker",
    "history", "pending_offer", "auction_lot",
    # items, news, inventories
    "id", "name", "category", "description", "headline", "items",
    # auction results, ticker, offers, history
    "lot", "winner", "winning_bid", "round", "from_seat", "to_seat", "gave", "got",
    "give", "want", "message", "kind", "outcome", "reply", "reason", "text",
}  # fmt: skip


class Recorder:
    def __init__(self, inner):
        self.inner, self.seen = inner, []

    def act(self, observation, phase):
        self.seen.append((observation, phase))
        return self.inner.act(observation, phase)


def _play(game=GAME, appraiser=None):
    world = generate_world(SEED, game, N)
    agents = [Recorder(RandomTrader(SEED, i)) for i in range(N)]
    state = run_game(world, game, agents, appraiser)
    return world, state, agents


def _walk(node, path=()):
    """Yield (path, key-or-None, leaf) for every dict key and scalar leaf."""
    if isinstance(node, dict):
        for k, v in node.items():
            yield path, k, None
            yield from _walk(v, (*path, k))
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v, path)
    else:
        yield path, None, node


def test_observations_contain_no_values_or_foreign_preferences():
    world, state, agents = _play(appraiser=FixedAppraiser(4321.5))
    assert any(e["type"] == "craft" for e in state.events)
    assert {p for a in agents for _, p in a.seen} == set(Phase)
    for seat, agent in enumerate(agents):
        assert agent.seen
        for obs, phase in agent.seen:
            assert obs.seat == seat and obs.phase is phase
            data = obs.model_dump(mode="json")
            assert data["preferences"] == world.preferences[seat]
            for path, key, leaf in _walk(data):
                if key is not None:
                    assert key in ALLOWED_KEYS or path == ("preferences",), (path, key)
                elif isinstance(leaf, float):
                    # The only non-integer numbers an agent sees are its own preferences.
                    assert path[:1] == ("preferences",), (path, leaf)
            # Turn/round/seat counters are the only integers.
            ints = [x for _, k, x in _walk(data) if k is None and type(x) is int]
            assert all(0 <= x <= max(GAME.turns, N) for x in ints)
    assert any(state.values[i] != it.base_value for i, it in world.items.items())


def test_other_inventories_show_names_and_categories_only():
    _, state, _ = _play()
    obs = build_observation(state, 0, Phase.TRADE_OFFER)
    assert [o.seat for o in obs.others] == list(range(1, N))
    for other in obs.others:
        assert [i.id for i in other.items] == state.inventories[other.seat]
        for item in other.items:
            assert set(item.model_dump()) == {"id", "name", "category"}
    assert [i.id for i in obs.inventory] == state.inventories[0]
    assert all(i.description for i in obs.inventory)


def test_history_is_own_and_truncated_to_window():
    game = GAME.model_copy(update={"history_window": 3})
    _, state, agents = _play(game)
    for seat, agent in enumerate(agents):
        for obs, _ in agent.seen:
            assert len(obs.history) <= 3
            for entry in obs.history:
                assert seat in (entry.from_seat, entry.to_seat)
        assert len(state.history[seat]) > 3
    last, _ = agents[0].seen[-1]
    assert last.history[-1] in state.history[0]


def test_pending_offer_only_when_responding():
    _, _, agents = _play()
    for agent in agents:
        for obs, phase in agent.seen:
            assert (obs.pending_offer is not None) == (phase is Phase.TRADE_RESPONSE)
            if obs.pending_offer is not None:
                assert obs.pending_offer.to_seat == obs.seat


def test_bid_phase_observation_leaks_no_values_totals_or_other_bids():
    world = generate_world(SEED, GAME, N)
    state = new_game(world, GAME.model_copy(update={"auction_items_per_turn": 1}))
    state.turn = 1
    lot = world.reserve[0]
    bid0 = list(world.inventories[0][:2])
    state.values.update({lot: 987.654, bid0[0]: 111.111, bid0[1]: 222.222})
    seen = {}

    class Bidder:
        def __init__(self, seat):
            self.seat = seat

        def act(self, observation, phase):
            seen[self.seat] = observation
            return {"items": bid0} if self.seat == 0 else {"items": []}

    auction_phase(state, [Bidder(s) for s in range(N)])
    assert state.auction_results[0].winner == 0 and state.values[lot] == 987.654
    assert sorted(seen) == list(range(N))
    for obs in seen.values():
        assert obs.phase is Phase.AUCTION_BID and obs.auction_lot.id == lot
        data = obs.model_dump(mode="json")
        text = json.dumps(data)
        for secret in ("987.654", "111.111", "222.222", "333.333"):
            assert secret not in text
        for path, key, leaf in _walk(data):
            if key is not None:
                assert key in ALLOWED_KEYS or path == ("preferences",), (path, key)
            elif isinstance(leaf, float):
                assert path[:1] == ("preferences",), (path, leaf)
        # Sealed: the current lot has no result yet, and nothing says what seat 0 bid.
        assert data["auction_results"] == [] and data["history"] == []
        assert data["auction_lot"].keys() == {"id", "name", "category", "description"}


# --- observations never alias game state --------------------------------------


def _mutate_everything(node, seen=None) -> int:
    """Clear and pollute every list/dict reachable from ``node``; return how many it hit."""
    seen = set() if seen is None else seen
    if id(node) in seen:
        return 0
    seen.add(id(node))
    hit = 0
    if isinstance(node, BaseModel):
        children = list(vars(node).values())
    elif isinstance(node, list):
        children = list(node)
    elif isinstance(node, dict):
        children = list(node.values())
    else:
        return 0
    for child in children:
        hit += _mutate_everything(child, seen)
    if isinstance(node, list):
        node.clear()
        node.append("polluted")
        hit += 1
    elif isinstance(node, dict):
        node.clear()
        node["polluted"] = 1.0
        hit += 1
    return hit


class Mutator:
    """Plays like ``inner``, then vandalises the observation it was given."""

    def __init__(self, inner):
        self.inner, self.hits = inner, 0

    def act(self, observation, phase):
        action = self.inner.act(observation, phase)
        self.hits += _mutate_everything(observation)
        return action


def test_mutating_an_observation_never_changes_game_state():
    _, state, _ = _play()
    assert state.ticker and state.news and state.auction_results and state.history[0]
    before = copy.deepcopy(
        (state.ticker, state.news, state.auction_results, state.history, state.inventories)
    )
    before += copy.deepcopy((state.reserve, state.values, state.events))
    offer = next(e for e in state.history[0] if hasattr(e, "give"))
    for seat in range(N):
        for phase in Phase:
            pending = offer if phase is Phase.TRADE_RESPONSE else None
            lot = lot_view(state, state.reserve[0]) if phase is Phase.AUCTION_BID else None
            obs = build_observation(state, seat, phase, pending_offer=pending, auction_lot=lot)
            assert obs.trade_ticker and obs.news and obs.auction_results and obs.history
            assert _mutate_everything(obs) > 10
    after = (state.ticker, state.news, state.auction_results, state.history, state.inventories)
    after += (state.reserve, state.values, state.events)
    assert after == before
    assert offer.give and offer.want  # the pending offer's own lists survived too


def test_agents_that_vandalise_observations_do_not_change_the_game():
    world = generate_world(SEED, GAME, N)
    plain = run_game(world, GAME, [RandomTrader(SEED, i) for i in range(N)], FixedAppraiser())
    vandals = [Mutator(RandomTrader(SEED, i)) for i in range(N)]
    played = run_game(world, GAME, vandals, FixedAppraiser())
    assert sum(v.hits for v in vandals) > 1000  # not vacuous
    assert played.events == plain.events
    assert played.inventories == plain.inventories
    assert played.ticker == plain.ticker and played.history == plain.history
    assert played.news == plain.news and played.auction_results == plain.auction_results
