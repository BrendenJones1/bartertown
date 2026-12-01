"""Satisfaction, win rate and Bradley-Terry (CLAUDE.md §1, §5.5, §7). Pure arithmetic."""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from paperclip.config import load_config
from paperclip.engine import new_game, news_phase
from paperclip.scoring import (
    Outcome,
    PairResult,
    bradley_terry,
    game_scores,
    satisfaction,
    win_rates,
)
from paperclip.world import Item, TrendShock, generate_world

ROOT = Path(__file__).resolve().parents[1]
GAME = load_config(ROOT / "config" / "tournament.yaml").game


def _state():
    world = generate_world(101, GAME, 8)
    return new_game(world, GAME)


# --- satisfaction -------------------------------------------------------------------


def test_satisfaction_is_value_times_own_preference_summed_over_the_inventory():
    state = _state()
    prefs = {c: 1.0 for c in state.world.preferences[0]}
    prefs.update(office=2.0, music=0.5)
    state.world = replace(state.world, preferences=(prefs, *state.world.preferences[1:]))
    state.items.update(
        {
            "a": Item("a", "a", "A", "office", 10.0, "x"),
            "b": Item("b", "b", "B", "music", 40.0, "x"),
            "c": Item("c", "c", "C", "tech", 7.0, "x"),
        }
    )
    state.values.update(a=10.0, b=40.0, c=7.0)
    state.inventories[0] = ["a", "b", "c"]
    assert satisfaction(state)[0] == pytest.approx(10 * 2.0 + 40 * 0.5 + 7 * 1.0)


def test_satisfaction_uses_post_trend_values_and_each_seats_own_preferences():
    state = _state()
    cat = state.items[state.inventories[0][0]].category
    state.inventories = [list(state.inventories[0]) for _ in range(8)]  # same hand everywhere
    before = satisfaction(state)
    state.world = replace(state.world, trends=(TrendShock(1, cat, 3.0, "h"),))
    state.turn = 1
    news_phase(state)
    after = satisfaction(state)
    held = state.inventories[0]
    for seat in range(8):
        expect = sum(
            state.values[i] * state.world.preferences[seat][state.items[i].category] for i in held
        )
        assert after[seat] == pytest.approx(expect)
        assert after[seat] >= before[seat]
    assert len(set(after)) > 1  # preferences differ, so the same hand scores differently


def test_satisfaction_counts_crafted_items_at_their_capped_value_and_empty_is_zero():
    state = _state()
    crafted = Item("crafted-t2-s0", "crafted-t2-s0", "Lamp", "office", 12.5, "d", True, 0, ("x",))
    state.items[crafted.id] = crafted
    state.values[crafted.id] = 12.5
    state.inventories[0] = [crafted.id]
    state.inventories[1] = []
    scores = satisfaction(state)
    assert scores[0] == pytest.approx(12.5 * state.world.preferences[0]["office"])
    assert scores[1] == 0.0


# --- win rate -------------------------------------------------------------------------


def test_win_rate_is_wins_plus_half_ties_over_opponents():
    outcomes = [Outcome(0, 1, 1.0), Outcome(0, 2, 0.5), Outcome(0, 3, 0.0), Outcome(1, 2, 0.0)]
    rates = win_rates(outcomes, range(4))
    assert rates[0] == pytest.approx((1 + 0.5) / 3)
    assert rates[1] == 0.0  # lost to 0 and to 2
    assert rates[2] == pytest.approx((0.5 + 1) / 2)
    assert rates[3] == 1.0


def test_win_rate_without_comparisons_is_neutral_and_players_default_to_those_seen():
    assert win_rates([], [7]) == {7: 0.5}
    assert win_rates([Outcome("m1", "m2", 1.0)]) == {"m1": 1.0, "m2": 0.0}


# --- Bradley-Terry --------------------------------------------------------------------


def _round_robin(order):
    """Seat order[0] beats everyone below it, and so on."""
    return [Outcome(a, b, 1.0) for n, a in enumerate(order) for b in order[n + 1 :]]


def test_bradley_terry_orders_by_record_and_is_normalised():
    strengths = bradley_terry(_round_robin([2, 0, 1]), [0, 1, 2])
    assert strengths[2] > strengths[0] > strengths[1]
    assert math.fsum(math.log(s) for s in strengths.values()) == pytest.approx(0, abs=1e-9)


def test_bradley_terry_symmetric_records_give_equal_strengths():
    outcomes = [Outcome(i, j, 0.5) for i in range(4) for j in range(i + 1, 4)]
    strengths = bradley_terry(outcomes, range(4))
    assert all(s == pytest.approx(1.0) for s in strengths.values())
    cycle = [Outcome(0, 1, 1.0), Outcome(1, 2, 1.0), Outcome(2, 0, 1.0)]
    cyc = bradley_terry(cycle, range(3))
    assert cyc[0] == pytest.approx(cyc[1]) == pytest.approx(cyc[2])


def test_bradley_terry_is_finite_for_undefeated_winless_and_disconnected_players():
    outcomes = _round_robin(list(range(8)))  # seat 0 undefeated, seat 7 winless
    outcomes += [Outcome(8, 9, 1.0)]  # a component with no link to the others
    strengths = bradley_terry(outcomes, range(11))  # player 10 never plays
    assert all(math.isfinite(s) and s > 0 for s in strengths.values())
    assert strengths[0] > strengths[1] > strengths[7]
    assert 10 in strengths
    assert bradley_terry([], []) == {}


def test_bradley_terry_is_deterministic_and_matches_the_two_player_closed_form():
    outcomes = [Outcome(0, 1, 1.0), Outcome(0, 1, 1.0), Outcome(0, 1, 0.0)]
    first = bradley_terry(outcomes, [0, 1])
    assert first == bradley_terry(list(outcomes), [0, 1])
    # Plain MLE says 2 (two wins to one); the phantom-opponent prior pulls it toward 1.
    assert 1 < first[0] / first[1] < 2


# --- GameScores -----------------------------------------------------------------------


def test_game_scores_are_json_serialisable_and_expose_outcomes():
    state = _state()
    pairs = [
        PairResult(0, 1, 1.0, {"openai": 1}, {"openai": ["A", "B"]}),
        PairResult(0, 2, 0.5, note="no judges"),
    ]
    scores = game_scores(state, pairs)
    assert scores.outcomes == [Outcome(0, 1, 1.0), Outcome(0, 2, 0.5)]
    assert len(scores.satisfaction) == len(scores.win_rate) == len(scores.bradley_terry) == 8
    assert scores.win_rate[:3] == [0.75, 0.0, 0.5]
    assert json.loads(json.dumps(scores.to_dict()))["pairs"][1]["note"] == "no judges"
