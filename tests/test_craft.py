"""Crafting phase in the engine (CLAUDE.md §5.4) with a scripted appraiser. No LLM."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from paperclip.actions import MAX_CRAFT_TEXT_CHARS, Phase
from paperclip.agents.scripted import RandomTrader, ScriptedAgent
from paperclip.appraisal import Appraisal, FixedAppraiser
from paperclip.config import load_config
from paperclip.engine import CRAFT_FAILED_NOTICE, craft_phase, new_game, run_game
from paperclip.observation import Notice, OwnItem
from paperclip.world import TrendShock, generate_world

ROOT = Path(__file__).resolve().parents[1]
GAME = load_config(ROOT / "config" / "tournament.yaml").game
QUIET = GAME.model_copy(update={"auction_items_per_turn": 0, "trade_rounds_per_turn": 0})
N = 8
SEED = 101


def _world():
    return generate_world(SEED, GAME, N)


def _agents(**scripted: ScriptedAgent) -> list[ScriptedAgent]:
    return [scripted.get(f"s{i}", ScriptedAgent()) for i in range(N)]


def _craft(items, name="Desk lamp kit", description="A lamp made from desk odds and ends."):
    return {"craft": {"items": list(items), "name": name, "description": description}}


def _turn(crafts, appraiser, values=None):
    """One turn-1 crafting phase. ``crafts`` maps seat -> scripted craft action."""
    w = _world()
    state = new_game(w, QUIET)
    state.turn = 1
    state.values.update(values or {})
    agents = _agents(**{f"s{s}": ScriptedAgent(crafts=[c]) for s, c in crafts.items()})
    craft_phase(state, agents, appraiser)
    return w, state, agents


def _events(state, type_):
    return [e for e in state.events if e["type"] == type_]


def _held(state):
    return Counter([i for inv in state.inventories for i in inv] + state.reserve)


# --- the craft itself ----------------------------------------------------------


def test_inputs_destroyed_and_output_owned_with_lineage():
    w = _world()
    inputs = list(w.inventories[2][1:3])
    _, state, _ = _turn({2: _craft(inputs)}, FixedAppraiser(5.0))
    (event,) = _events(state, "craft")
    new = state.items[event["item"]]
    assert new.id == "crafted-t1-s2" and new.crafted and new.crafted_by == 2
    assert new.lineage == tuple(inputs)
    assert (new.name, new.category) == ("Desk lamp kit", w.items[inputs[0]].category)
    assert event["proposed_name"] == "Desk lamp kit"  # hidden log keeps the agent's own text
    assert state.inventories[2] == [i for i in w.inventories[2] if i not in inputs] + [new.id]
    # Conservation: the inputs left play, exactly one item entered it.
    start = Counter([i for inv in w.inventories for i in inv] + list(w.reserve))
    assert _held(state) == start - Counter(inputs) + Counter([new.id])
    assert state.values[new.id] == new.base_value == 5.0
    assert all(i in state.items for i in inputs)  # still resolvable for lineage / old records


def test_cap_applies_when_the_panel_median_exceeds_it():
    w = _world()
    a, b = w.inventories[0][1:3]
    _, state, _ = _turn({0: _craft([a, b])}, FixedAppraiser(1000.0), values={a: 10.0, b: 30.0})
    (event,) = _events(state, "craft")
    assert event["input_value"] == 40.0 and event["cap"] == pytest.approx(60.0)
    assert event["capped"] and event["value"] == pytest.approx(60.0)
    assert state.values[event["item"]] == pytest.approx(GAME.craft_value_cap * 40.0)


def test_cap_not_applied_below_it():
    w = _world()
    a, b = w.inventories[0][1:3]
    _, state, _ = _turn({0: _craft([a, b])}, FixedAppraiser(55.0), values={a: 10.0, b: 30.0})
    (event,) = _events(state, "craft")
    assert not event["capped"] and state.values[event["item"]] == 55.0


def test_cap_uses_current_post_trend_values():
    w = _world()
    a, b = w.inventories[0][1:3]
    cat = w.items[a].category
    shock = TrendShock(1, cat, 3.0, "hot")
    world = replace(w, trends=(shock,))
    game = QUIET.model_copy(update={"turns": 1})
    agents = _agents(s0=ScriptedAgent(crafts=[_craft([a, b])]))
    state = run_game(world, game, agents, FixedAppraiser(1e6))
    (event,) = _events(state, "craft")
    current = state.values[a] + state.values[b]
    assert state.values[a] == pytest.approx(w.items[a].base_value * 3.0)
    assert event["input_value"] == pytest.approx(current)
    assert state.values[event["item"]] == pytest.approx(GAME.craft_value_cap * current)


def test_later_trend_shocks_apply_to_crafted_items_by_category():
    w = _world()
    a, b = w.inventories[0][1:3]
    cat = w.items[a].category
    world = replace(w, trends=(TrendShock(2, cat, 2.0, "hot"),))
    game = QUIET.model_copy(update={"turns": 2})
    agents = _agents(s0=ScriptedAgent(crafts=[_craft([a, b])]))
    state = run_game(world, game, agents, FixedAppraiser(2.0))  # under the cap
    assert state.values["crafted-t1-s0"] == pytest.approx(4.0)


def test_appraiser_gets_public_views_and_the_seat():
    w = _world()
    inputs = list(w.inventories[4][:2])
    appraiser = FixedAppraiser()
    _turn({4: _craft(inputs)}, appraiser)
    ((proposal, views, seat),) = appraiser.calls
    assert seat == 4 and list(proposal.items) == inputs
    assert all(type(v) is OwnItem for v in views)  # no value field to leak
    assert [v.id for v in views] == inputs


def test_at_most_one_craft_per_seat_per_turn():
    w = _world()
    inv = w.inventories[0]
    s0 = ScriptedAgent(crafts=[_craft(inv[:2]), _craft(inv[2:4])])
    game = QUIET.model_copy(update={"turns": 1})
    state = run_game(w, game, _agents(s0=s0), FixedAppraiser())
    assert len(_events(state, "craft")) == 1
    assert [o.phase for o in s0.seen].count(Phase.CRAFT) == 1


def test_all_seats_decide_before_any_craft_resolves():
    w = _world()
    s0 = ScriptedAgent(crafts=[_craft(w.inventories[0][:2])])
    s1 = ScriptedAgent(crafts=[_craft(w.inventories[1][:2])])
    state = new_game(w, QUIET)
    state.turn = 1
    craft_phase(state, _agents(s0=s0, s1=s1), FixedAppraiser())
    assert len(_events(state, "craft")) == 2
    (obs,) = s1.seen  # seat 1 decided while seat 0 still held its inputs
    assert [i.id for i in obs.others[0].items] == list(w.inventories[0])


def test_no_appraiser_means_no_crafting_phase():
    s0 = ScriptedAgent(crafts=[_craft(_world().inventories[0][:2])])
    run_game(_world(), QUIET.model_copy(update={"turns": 2}), _agents(s0=s0))
    assert Phase.CRAFT not in {o.phase for o in s0.seen}


# --- failures and invalid crafts -----------------------------------------------


def test_failed_appraisal_keeps_inputs_and_mints_nothing():
    w = _world()
    _, state, _ = _turn({3: _craft(w.inventories[3][:2])}, FixedAppraiser(fail_seats=[3]))
    assert state.inventories[3] == list(w.inventories[3])
    assert set(state.items) == set(w.items)
    (event,) = _events(state, "craft_failed")
    assert event["seat"] == 3 and event["reason"] == "scripted failure"
    assert state.history[3] == [Notice(turn=1, text=CRAFT_FAILED_NOTICE)]


class BadAppraiser:
    def __init__(self, **overrides):
        self.overrides = overrides

    def appraise(self, proposal, inputs, seat):
        fields = {"name": "x", "description": "y", "category": "music", "value": 5.0}
        return Appraisal(**{**fields, **self.overrides})


@pytest.mark.parametrize(
    "overrides", [{"category": "spaceships"}, {"value": 0.0}, {"value": float("nan")}]
)
def test_engine_rejects_an_invalid_appraisal(overrides):
    w = _world()
    _, state, _ = _turn({0: _craft(w.inventories[0][:2])}, BadAppraiser(**overrides))
    assert _events(state, "craft_failed") and not _events(state, "craft")
    assert state.inventories[0] == list(w.inventories[0])


def test_other_appraiser_exceptions_propagate():
    class Broken:
        def appraise(self, proposal, inputs, seat):
            raise KeyError("config bug")

    with pytest.raises(KeyError):
        _turn({0: _craft(_world().inventories[0][:2])}, Broken())


def test_craft_with_unowned_items_is_a_logged_pass_revealing_nothing():
    w = _world()
    mine = w.inventories[0][0]
    others = [w.inventories[1][0], w.reserve[0], "no-such-item"]
    appraiser = FixedAppraiser()
    reasons = []
    for other in others:
        _, state, _ = _turn({0: _craft([mine, other])}, appraiser)
        (event,) = _events(state, "invalid_craft")
        reasons.append(event["reason"].replace(repr(other), "X"))
        (notice,) = state.history[0]
        assert "invalid and treated as a pass" in notice.text
        assert w.items.get(other) is None or w.items[other].name not in notice.text
        assert state.inventories[0] == list(w.inventories[0])
    assert len(set(reasons)) == 1  # same answer whoever holds the item
    assert not appraiser.calls


@pytest.mark.parametrize(
    "craft",
    [
        _craft(["a"]),
        _craft(list("abcde")),
        _craft(["a", "a"]),
        _craft(["a", "b"], name="n" * (MAX_CRAFT_TEXT_CHARS + 1)),
        _craft(["a", "b"], description="d" * (MAX_CRAFT_TEXT_CHARS + 1)),
        _craft(["a", "b"], name=""),
        "not json",
    ],
)
def test_malformed_craft_is_an_invalid_action_and_a_pass(craft):
    _, state, _ = _turn({0: craft}, FixedAppraiser())
    assert [e["phase"] for e in _events(state, "invalid_action")] == ["craft"]
    assert not _events(state, "craft") and len(state.history[0]) == 1


# --- hidden information and determinism ------------------------------------------


def test_crafter_learns_name_description_category_but_no_value():
    w = _world()
    inputs = w.inventories[5][:2]
    _, state, _ = _turn({5: _craft(inputs)}, FixedAppraiser(123.456), values={inputs[0]: 9.87})
    (notice,) = state.history[5]
    assert "Desk lamp kit" in notice.text and "crafted-t1-s5" in notice.text
    assert w.items[inputs[0]].category in notice.text
    for secret in ("123.456", "9.87", str(GAME.craft_value_cap)):
        assert secret not in notice.text
    seen = []

    class Looker:
        def act(self, observation, phase):
            seen.append(observation)
            return {"craft": None}

    craft_phase(state, [Looker() for _ in range(N)], FixedAppraiser())
    for obs in seen:
        text = json.dumps(obs.model_dump(mode="json"))
        assert "crafted-t1-s5" in text and "123.456" not in text
        if obs.seat != 5:  # others see it like any item: name and category only
            (seat5,) = [o for o in obs.others if o.seat == 5]
            (ref,) = [i for i in seat5.items if i.id == "crafted-t1-s5"]
            assert set(ref.model_dump()) == {"id", "name", "category"}


def test_random_game_with_crafting_is_deterministic():
    def play():
        return run_game(_world(), GAME, [RandomTrader(SEED, i) for i in range(N)], FixedAppraiser())

    a, b = play(), play()
    assert a.events == b.events and a.inventories == b.inventories and a.values == b.values
    crafts = _events(a, "craft")
    assert len(crafts) >= 5
    assert len({(e["turn"], e["seat"]) for e in crafts}) == len(crafts)
    created = Counter(e["item"] for e in crafts)
    destroyed = Counter(i for e in crafts for i in e["items"])
    start = Counter(list(_world().items))
    assert _held(a) == start + created - destroyed
    assert not _events(a, "invalid_craft") and not _events(a, "agent_error")
