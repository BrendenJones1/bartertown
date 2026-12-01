import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from paperclip.actions import AuctionBidAction, Phase, json_schema, parse_action
from paperclip.agents.scripted import RandomTrader, ScriptedAgent
from paperclip.config import load_config
from paperclip.engine import auction_phase, new_game, run_game, run_turn
from paperclip.observation import AuctionResult, Notice
from paperclip.world import TrendShock, generate_world

ROOT = Path(__file__).resolve().parents[1]
GAME = load_config(ROOT / "config" / "tournament.yaml").game
ONE_LOT = GAME.model_copy(update={"auction_items_per_turn": 1})
ONE_TURN = ONE_LOT.model_copy(update={"turns": 1, "trade_rounds_per_turn": 0})
N = 8
SEED = 101


def _world(seed: int = SEED):
    return generate_world(seed, GAME, N)


def _agents(**scripted: ScriptedAgent) -> list[ScriptedAgent]:
    """Pass-only agents, with overrides keyed ``s<seat>``."""
    return [scripted.get(f"s{i}", ScriptedAgent()) for i in range(N)]


def _bid(*items):
    return {"items": list(items)}


def _auction(bids: dict[int, object], values=None, game=ONE_LOT, seed=SEED):
    """One turn-1 auction of a single lot. ``bids`` maps seat -> scripted bid action."""
    w = _world(seed)
    state = new_game(w, game)
    state.turn = 1
    state.values.update(values or {})
    agents = _agents(**{f"s{s}": ScriptedAgent(bids=[b]) for s, b in bids.items()})
    auction_phase(state, agents)
    return w, state, agents


def _held(state):
    return Counter([i for inv in state.inventories for i in inv] + state.reserve)


def _auctions(state):
    return [e for e in state.events if e["type"] == "auction"]


# --- action schema -----------------------------------------------------------


def test_bid_schema_accepts_pass_and_one_to_three_items():
    assert parse_action(Phase.AUCTION_BID, {}).items == []
    assert parse_action(Phase.AUCTION_BID, '{"items": ["a", "b", "c"]}').items == ["a", "b", "c"]
    assert parse_action(Phase.AUCTION_BID, AuctionBidAction(items=["a"])).items == ["a"]
    assert json_schema(Phase.AUCTION_BID)["properties"]["items"]["maxItems"] == 3


# --- resolution --------------------------------------------------------------


def test_highest_value_bundle_wins_and_everything_moves_correctly():
    w = _world()
    lot = w.reserve[0]
    a, b, c = w.inventories[0][0], w.inventories[1][0], w.inventories[2][0]
    bids = {0: _bid(a), 1: _bid(b), 2: _bid(c)}
    _, state, _ = _auction(bids, values={a: 5.0, b: 50.0, c: 20.0})

    assert lot in state.inventories[1] and b not in state.inventories[1]
    assert state.reserve[-1] == b and lot not in state.reserve  # winning bundle recycled
    assert a in state.inventories[0] and c in state.inventories[2]  # losing bids returned
    assert _held(state) == _held(new_game(w, ONE_LOT))
    [result] = state.auction_results
    assert isinstance(result, AuctionResult) and result.turn == 1 and result.winner == 1
    assert result.lot.id == lot and [r.id for r in result.winning_bid] == [b]
    [event] = _auctions(state)
    assert event["winner"] == 1 and event["winning_bid"] == [b] and event["winning_total"] == 50.0
    assert event["bids"] == {"0": [a], "1": [b], "2": [c]}


def test_result_is_public_to_later_observations_without_values():
    w = _world()
    a, b = w.inventories[0][0], w.inventories[1][0]
    game = ONE_LOT.model_copy(update={"trade_rounds_per_turn": 1})
    state = new_game(w, game)
    state.values.update({a: 5.0, b: 50.0})
    agents = _agents(s0=ScriptedAgent(bids=[_bid(a)]), s1=ScriptedAgent(bids=[_bid(b)]))
    run_turn(state, agents)
    obs = agents[2].seen[-1]  # a trade-phase observation, after the auction
    [result] = obs.auction_results
    assert result.winner == 1 and [r.id for r in result.winning_bid] == [b]
    assert set(result.lot.model_dump()) == {"id", "name", "category"}


def test_bundle_is_compared_by_total_value():
    w = _world()
    a1, a2, b = w.inventories[0][0], w.inventories[0][1], w.inventories[1][0]
    values = {a1: 30.0, a2: 30.0, b: 50.0}
    _, state, _ = _auction({0: _bid(a1, a2), 1: _bid(b)}, values)
    assert state.auction_results[0].winner == 0
    assert [r.id for r in state.auction_results[0].winning_bid] == [a1, a2]
    assert state.reserve[-2:] == [a1, a2]
    assert b in state.inventories[1]


def test_current_trend_adjusted_values_decide_the_winner():
    w = _world()
    a = w.inventories[0][1]
    b = next(i for i in w.inventories[1] if w.items[i].category != w.items[a].category)
    shock = TrendShock(turn=1, category=w.items[a].category, multiplier=3.0, headline="Hot!")
    state = new_game(replace(w, trends=(shock,)), ONE_TURN)
    state.values.update({a: 10.0, b: 20.0})  # 10 < 20 on base value, 30 > 20 after the shock
    agents = _agents(s0=ScriptedAgent(bids=[_bid(a)]), s1=ScriptedAgent(bids=[_bid(b)]))
    run_turn(state, agents)
    assert state.auction_results[0].winner == 0


def test_tie_is_broken_by_seeded_rng_and_is_reproducible():
    winners = set()
    for seed in range(1, 31):
        w = _world(seed)
        a, b = w.inventories[0][0], w.inventories[1][0]
        bids = {0: _bid(a), 1: _bid(b)}
        vals = {a: 7.0, b: 7.0}
        winner = _auction(bids, vals, seed=seed)[1].auction_results[0].winner
        assert _auction(bids, vals, seed=seed)[1].auction_results[0].winner == winner
        # Unrelated activity (an invalid bid from another seat) does not move the tie-break.
        noisy = {**bids, 5: _bid("no-such-item")}
        assert _auction(noisy, vals, seed=seed)[1].auction_results[0].winner == winner
        winners.add(winner)
    assert winners == {0, 1}


def test_totals_equal_up_to_float_rounding_are_a_tie():
    assert math.fsum([0.1, 0.2]) != 0.3  # the premise: exact == would see a difference
    winners = set()
    for seed in range(1, 31):
        w = _world(seed)
        a1, a2, b = w.inventories[0][0], w.inventories[0][1], w.inventories[1][0]
        bids = {0: _bid(a1, a2), 1: _bid(b)}
        vals = {a1: 0.1, a2: 0.2, b: 0.3}
        _, state, _ = _auction(bids, vals, seed=seed)
        winner = state.auction_results[0].winner
        # Seeded like any other tie: reproducible, and independent of which total rounds higher.
        assert _auction(bids, vals, seed=seed)[1].auction_results[0].winner == winner
        winners.add(winner)
        [event] = _auctions(state)
        assert event["winner"] == winner and event["winning_total"] == pytest.approx(0.3)
    assert winners == {0, 1}  # both seats win for some seed: not decided by rounding


def test_totals_that_differ_beyond_tolerance_are_not_a_tie():
    for seed in range(1, 11):
        w = _world(seed)
        a, b = w.inventories[0][0], w.inventories[1][0]
        _, state, _ = _auction({0: _bid(a), 1: _bid(b)}, {a: 7.0, b: 7.0 * (1 + 1e-6)}, seed=seed)
        assert state.auction_results[0].winner == 1


def test_three_way_tie_only_picks_among_tied_seats():
    w = _world()
    ids = [w.inventories[s][0] for s in range(4)]
    vals = {ids[0]: 9.0, ids[1]: 9.0, ids[2]: 9.0, ids[3]: 1.0}
    _, state, _ = _auction({s: _bid(ids[s]) for s in range(4)}, vals)
    assert state.auction_results[0].winner in (0, 1, 2)


def test_everyone_passing_returns_the_lot_to_the_reserve():
    w = _world()
    _, state, _ = _auction({})
    assert state.reserve == list(w.reserve[1:]) + [w.reserve[0]]
    assert state.inventories == [list(inv) for inv in w.inventories]
    [result] = state.auction_results
    assert result.winner is None and result.winning_bid == [] and result.lot.id == w.reserve[0]
    assert _auctions(state)[0]["winner"] is None


# --- invalid bids ------------------------------------------------------------


def _invalid_bids(w):
    other, mine = w.inventories[1][0], w.inventories[0]
    return {
        "other seat's item": _bid(other),
        "unknown id": _bid("no-such-item"),
        "reserve item": _bid(w.reserve[5]),
        "the lot itself": _bid(w.reserve[0]),
        "partly owned": _bid(mine[0], other),
        "duplicates": _bid(mine[0], mine[0]),
        "four items": _bid(*mine[:4], other),
        "malformed json": "{not json",
        "wrong type": {"items": "paperclip-1"},
    }


@pytest.mark.parametrize("name", list(_invalid_bids(_world())))
def test_invalid_bid_is_a_logged_pass_and_never_crashes(name):
    w = _world()
    bad = _invalid_bids(w)[name]
    low = w.inventories[1][1]
    _, state, _ = _auction({0: bad, 1: _bid(low)})
    # Seat 0's bid did not count: seat 1's bid wins the lot unopposed.
    assert state.auction_results[0].winner == 1
    assert _held(state) == _held(new_game(w, ONE_LOT))
    logged = [e for e in state.events if e["type"] in ("invalid_bid", "invalid_action")]
    assert [e["seat"] for e in logged] == [0]
    [notice] = state.history[0]
    assert isinstance(notice, Notice) and "invalid" in notice.text
    assert state.history[1] == []
    assert _auctions(state)[0]["bids"] == {"1": [low]}


def test_invalid_bid_alone_means_everyone_passed():
    w = _world()
    _, state, _ = _auction({0: _bid(w.inventories[1][0])})
    assert state.auction_results[0].winner is None


def test_item_won_with_on_lot_one_is_gone_when_bid_again_on_lot_two():
    w = _world()
    lot1, lot2 = w.reserve[:2]
    x, y = w.inventories[0][0], w.inventories[1][0]
    state = new_game(w, GAME)  # two lots per turn
    state.turn = 1
    agents = _agents(
        s0=ScriptedAgent(bids=[_bid(x), _bid(x)]),  # wins lot 1 with x, then bids x again
        s1=ScriptedAgent(bids=[_bid(), _bid(y)]),  # passes on lot 1, bids y on lot 2
    )
    auction_phase(state, agents)

    first, second = state.auction_results
    assert (first.lot.id, first.winner) == (lot1, 0) and [r.id for r in first.winning_bid] == [x]
    # Seat 0 no longer owns x (it was recycled), so the second bid is an invalid pass...
    [bad] = [e for e in state.events if e["type"] == "invalid_bid"]
    assert (bad["seat"], bad["lot"], bad["items"]) == (0, lot2, [x])
    [notice] = state.history[0]
    assert isinstance(notice, Notice) and "invalid" in notice.text
    # ...so seat 1's bid wins lot 2 unopposed.
    assert (second.lot.id, second.winner) == (lot2, 1)
    assert _auctions(state)[1]["bids"] == {"1": [y]}
    assert x in state.reserve and x not in state.inventories[0]
    assert lot1 in state.inventories[0] and lot2 in state.inventories[1]
    assert _held(state) == _held(new_game(w, GAME))


def test_bidding_a_won_with_item_again_alone_leaves_lot_two_unsold():
    w = _world()
    x = w.inventories[0][0]
    state = new_game(w, GAME)
    state.turn = 1
    auction_phase(state, _agents(s0=ScriptedAgent(bids=[_bid(x), _bid(x)])))
    assert [r.winner for r in state.auction_results] == [0, None]
    assert [e["type"] for e in state.events] == ["auction", "invalid_bid", "auction"]


def test_invalid_bid_feedback_does_not_reveal_unseen_items():
    w = _world()
    ghost, hidden, other = "no-such-item", w.reserve[5], w.inventories[1][0]
    texts = []
    for bad in (ghost, hidden, other):
        _, state, _ = _auction({0: _bid(bad)})
        [notice] = state.history[0]
        for name in (w.items[hidden].name, w.items[hidden].description, w.items[other].name):
            assert name not in notice.text
        [event] = [e for e in state.events if e["type"] == "invalid_bid"]
        assert event["reason"] == f"{bad!r} is not in your inventory"
        texts.append(notice.text.replace(repr(bad), "<id>"))
    # A real-but-unseen item, a nonexistent one and another seat's one look the same.
    assert len(set(texts)) == 1


# --- drawing lots, sealing ---------------------------------------------------


def test_lots_come_from_the_front_of_the_reserve_in_order():
    w = _world()
    _, state, _ = _auction({}, game=GAME)  # 2 lots, nobody bids
    assert [r.lot.id for r in state.auction_results] == list(w.reserve[:2])
    assert [e["lot_index"] for e in _auctions(state)] == [0, 1]
    assert len(state.reserve) == len(w.reserve)


def test_reserve_shorter_than_lot_count_runs_fewer_auctions():
    state = new_game(_world(), GAME)
    state.turn = 1
    state.reserve[:] = state.reserve[:1]
    auction_phase(state, _agents())
    assert len(state.auction_results) == 1
    empty = new_game(_world(), GAME)
    empty.reserve.clear()
    auction_phase(empty, _agents())
    assert empty.auction_results == []


def test_zero_lots_per_turn_skips_the_auction():
    game = GAME.model_copy(update={"auction_items_per_turn": 0})
    agents = _agents()
    state = run_game(_world(), game, agents)
    assert state.auction_results == []
    assert all(o.phase is not Phase.AUCTION_BID for a in agents for o in a.seen)


def test_bids_are_sealed_until_every_seat_has_bid():
    w = _world()
    state = new_game(w, ONE_LOT)
    state.turn = 1
    results_seen, asked = [], []

    class Spy(ScriptedAgent):
        def act(self, observation, phase):
            results_seen.append(len(state.auction_results))
            asked.append(observation.seat)
            assert observation.history == [] and observation.auction_results == []
            assert observation.auction_lot.id == w.reserve[0]
            return super().act(observation, phase)

    auction_phase(state, [Spy(bids=[_bid(w.inventories[s][0])]) for s in range(N)])
    assert asked == list(range(N)) and results_seen == [0] * N
    assert len(state.auction_results) == 1


def test_lot_observation_has_name_category_description_only():
    w = _world()
    state = new_game(w, ONE_LOT)
    state.turn = 1
    agents = _agents()
    auction_phase(state, agents)
    obs = agents[0].seen[0]
    lot = w.items[w.reserve[0]]
    assert obs.phase is Phase.AUCTION_BID and obs.trade_round is None
    assert obs.auction_lot.model_dump() == {
        "id": lot.id,
        "name": lot.name,
        "category": lot.category,
        "description": lot.description,
    }
    assert obs.pending_offer is None


# --- whole games -------------------------------------------------------------


def _random_game(seed: int = SEED, game=GAME):
    return run_game(generate_world(seed, game, N), game, [RandomTrader(seed, i) for i in range(N)])


@pytest.mark.parametrize("seed", [1, 2, 3, 101])
def test_items_are_conserved_every_turn_with_random_bidders(seed):
    w = generate_world(seed, GAME, N)
    state = new_game(w, GAME)
    start = _held(state)
    agents = [RandomTrader(seed, i) for i in range(N)]
    for _ in range(GAME.turns):
        run_turn(state, agents)
        assert _held(state) == start
    assert max(start.values()) == 1
    winners = [r.winner for r in state.auction_results]
    assert len(winners) == GAME.turns * GAME.auction_items_per_turn
    assert any(x is not None for x in winners)  # non-vacuous


def test_game_with_auctions_is_deterministic_and_seed_dependent():
    a, b = _random_game(), _random_game()
    assert a.events == b.events and a.auction_results == b.auction_results
    assert _random_game(seed=202).events != a.events


def _digest(events) -> str:
    return hashlib.sha256(json.dumps(events, sort_keys=True).encode()).hexdigest()


def test_event_log_is_identical_across_python_hash_seeds():
    code = (
        "from tests.test_auction import _random_game, _digest;print(_digest(_random_game().events))"
    )
    digests = set()
    for hash_seed in ("0", "1", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(ROOT)}
        out = subprocess.run(
            [sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True
        )
        assert out.returncode == 0, out.stderr
        digests.add(out.stdout.strip())
    assert digests == {_digest(_random_game().events)}
