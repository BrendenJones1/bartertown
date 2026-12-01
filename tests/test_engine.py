import json
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from paperclip.actions import Phase
from paperclip.agents.scripted import RandomTrader, ScriptedAgent
from paperclip.appraisal import FixedAppraiser
from paperclip.config import load_config
from paperclip.engine import ERROR_MESSAGE_CHARS, new_game, run_game, run_turn, trade_order
from paperclip.observation import NewsItem, Notice, OfferRecord, build_observation
from paperclip.world import TrendShock, generate_world

ROOT = Path(__file__).resolve().parents[1]
GAME = load_config(ROOT / "config" / "tournament.yaml").game
ONE_TURN = GAME.model_copy(update={"turns": 1, "trade_rounds_per_turn": 1})
N = 8
SEED = 101


def _world(seed: int = SEED):
    return generate_world(seed, GAME, N)


def _agents(**scripted: ScriptedAgent) -> list[ScriptedAgent]:
    """Pass-only agents, with overrides keyed ``s<seat>``."""
    return [scripted.get(f"s{i}", ScriptedAgent()) for i in range(N)]


def _offer(to, give, want, message=""):
    return {"offer": {"to": to, "give": list(give), "want": list(want), "message": message}}


def _random_game(seed: int = SEED, game=GAME):
    return run_game(_world(seed), game, [RandomTrader(seed, i) for i in range(N)])


def _offers(state):
    return [e for e in state.events if e["type"] == "offer"]


# --- full game ---------------------------------------------------------------


def test_full_scripted_game_is_deterministic():
    a, b = _random_game(), _random_game()
    assert a.events == b.events
    assert a.inventories == b.inventories
    assert a.values == b.values
    outcomes = Counter(e["outcome"] for e in _offers(a))
    assert outcomes["accepted"] > 0 and outcomes["rejected"] > 0  # the test is not vacuous
    assert a.turn == GAME.turns
    assert _random_game(seed=202).events != a.events


def test_trades_conserve_items():
    world = _world()
    state = _random_game()
    held = [i for inv in state.inventories for i in inv] + state.reserve
    start = [i for inv in world.inventories for i in inv] + list(world.reserve)
    assert sorted(held) == sorted(start)
    assert len(set(held)) == len(held)
    assert state.inventories != [list(inv) for inv in world.inventories]


def test_run_game_requires_one_agent_per_seat():
    with pytest.raises(ValueError, match="need 8 agents"):
        run_game(_world(), GAME, _agents()[:7])


def test_engine_does_not_import_litellm():
    code = "import sys, paperclip.engine; sys.exit('litellm' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


# --- trading -----------------------------------------------------------------


def test_trade_order_rotates_with_turn():
    assert trade_order(1, 4) == [0, 1, 2, 3]
    assert trade_order(3, 4) == [2, 3, 0, 1]
    assert trade_order(5, 4) == [0, 1, 2, 3]
    state = new_game(_world(), GAME)
    state.turn = 2  # run_turn advances to turn 3
    run_turn(state, _agents())
    passes = [e["seat"] for e in state.events if e["type"] == "pass"]
    assert passes == trade_order(3, N) * GAME.trade_rounds_per_turn


def test_accepted_many_for_one_trade_moves_items_and_is_public():
    w = _world()
    give, want = w.inventories[0][:2], w.inventories[1][:1]
    s0 = ScriptedAgent(offers=[_offer(1, give, want, "two for one?")])
    s1 = ScriptedAgent(responses=[{"accept": True, "reply": "sure"}])
    state = run_game(w, ONE_TURN, _agents(s0=s0, s1=s1))

    assert set(want) <= set(state.inventories[0]) and not set(give) & set(state.inventories[0])
    assert set(give) <= set(state.inventories[1]) and not set(want) & set(state.inventories[1])
    [trade] = state.ticker
    assert (trade.from_seat, trade.to_seat) == (0, 1)
    assert [r.id for r in trade.gave] == list(give) and [r.id for r in trade.got] == list(want)
    [record] = state.history[0]
    assert state.history[1] == [record]
    assert record.outcome == "accepted" and record.message == "two for one?"
    assert record.reply == "sure"
    # The recipient saw the pending offer when deciding.
    [resp_obs] = [o for o in s1.seen if o.phase is Phase.TRADE_RESPONSE]
    assert resp_obs.pending_offer.from_seat == 0
    assert [r.id for r in resp_obs.pending_offer.give] == list(give)


def test_rejected_trade_changes_nothing():
    w = _world()
    s0 = ScriptedAgent(offers=[_offer(1, w.inventories[0][:1], w.inventories[1][:1])])
    s1 = ScriptedAgent(responses=[{"accept": False, "reply": "no"}])
    state = run_game(w, ONE_TURN, _agents(s0=s0, s1=s1))
    assert state.inventories == [list(inv) for inv in w.inventories]
    assert state.ticker == []
    assert [e["outcome"] for e in _offers(state)] == ["rejected"]
    assert state.history[1][0].reply == "no"


@pytest.mark.parametrize(
    ("make_offer", "reason"),
    [
        (lambda w: _offer(1, w.inventories[2][:1], w.inventories[1][:1]), "not currently held"),
        (lambda w: _offer(1, w.inventories[0][:1], w.inventories[2][:1]), "not currently held"),
        (lambda w: _offer(1, ["no-such-item"], w.inventories[1][:1]), "not currently held"),
        (lambda w: _offer(1, w.inventories[0][:1], [w.reserve[0]]), "not currently held"),
        (lambda w: _offer(0, w.inventories[0][:1], w.inventories[0][1:2]), "yourself"),
        (lambda w: _offer(99, w.inventories[0][:1], w.inventories[1][:1]), "no seat 99"),
    ],
)
def test_unexecutable_offers_are_rejected_and_logged(make_offer, reason):
    w = _world()
    s1 = ScriptedAgent(responses=[{"accept": True}])
    state = run_game(w, ONE_TURN, _agents(s0=ScriptedAgent(offers=[make_offer(w)]), s1=s1))
    [event] = _offers(state)
    assert event["outcome"] == "invalid" and reason in event["reason"]
    assert state.inventories == [list(inv) for inv in w.inventories]
    assert state.ticker == []
    assert isinstance(state.history[0][0], OfferRecord) and reason in state.history[0][0].reason
    assert Phase.TRADE_RESPONSE not in {o.phase for o in s1.seen}  # recipient never asked
    assert state.history[1] == []


def _hidden_probe_game(w, hidden: str, side: str):
    """Seat 0 names ``hidden`` on one side of an offer to seat 1; run two trade rounds."""
    own, theirs = w.inventories[0][0], w.inventories[1][0]
    bad = _offer(1, [hidden], [theirs]) if side == "give" else _offer(1, [own], [hidden])
    s0 = ScriptedAgent(offers=[bad])
    game = ONE_TURN.model_copy(update={"trade_rounds_per_turn": 2, "auction_items_per_turn": 0})
    state = run_game(w, game, _agents(s0=s0, s1=ScriptedAgent(responses=[{"accept": True}])))
    return state, s0


@pytest.mark.parametrize("side", ["give", "want"])
def test_offers_naming_unseen_ids_get_identical_feedback_and_leak_nothing(side):
    w = _world()
    seen_ids = {i for inv in w.inventories for i in inv}
    # A reserve item whose name and description appear nowhere in what seat 0 normally sees.
    baseline = json.dumps(build_observation(new_game(w, GAME), 0, Phase.TRADE_OFFER).model_dump())
    secret = next(
        w.items[i]
        for i in w.reserve
        if i not in seen_ids
        and w.items[i].name not in baseline
        and w.items[i].description not in baseline
    )
    third = w.inventories[2][0]  # held by a third seat, visible to seat 0 in `others`
    outcomes = []
    for hidden in (secret.id, "no-such-item", third):
        state, s0 = _hidden_probe_game(w, hidden, side)
        [event] = _offers(state)
        [record] = state.history[0]
        assert event["outcome"] == record.outcome == "invalid"
        assert Phase.TRADE_RESPONSE not in {o.phase for o in s0.seen}
        later = [o for o in s0.seen if o.history]  # observation after the invalid offer
        assert later and later[-1].history == [record]
        dumped = json.dumps([record.model_dump(), later[-1].model_dump(mode="json")["history"]])
        outcomes.append(
            (event["reason"].replace(repr(hidden), "<id>"), dumped.replace(hidden, "<id>"))
        )
        final = json.dumps(build_observation(state, 0, Phase.TRADE_OFFER).model_dump())
        for text in (secret.name, secret.description):
            assert text not in dumped and text not in final
        if hidden == secret.id:
            assert secret.category not in json.dumps(
                record.model_dump()["give" if side == "give" else "want"]
            )
    reasons = {reason for reason, _ in outcomes}
    assert len(reasons) == 1 and "not currently held" in reasons.pop()
    # The recorded offer views (what the sender sees in its history) are identical too.
    assert len({dumped for _, dumped in outcomes}) == 1


@pytest.mark.parametrize(
    "raw",
    [
        lambda w: _offer(1, ["a", "b", "c", "d", "e", "f"], w.inventories[1][:1]),
        lambda w: _offer(1, [], w.inventories[1][:1]),
        lambda w: _offer(1, w.inventories[0][:1], [], "gift"),
        lambda w: "{not json",
        lambda w: {"offer": {"to": 1}},
    ],
)
def test_malformed_offers_are_logged_and_treated_as_pass(raw):
    w = _world()
    state = run_game(w, ONE_TURN, _agents(s0=ScriptedAgent(offers=[raw(w)])))
    [event] = [e for e in state.events if e["type"] == "invalid_action"]
    assert event["seat"] == 0 and event["phase"] == "trade_offer" and event["error"]
    [notice] = state.history[0]
    assert isinstance(notice, Notice) and "invalid" in notice.text
    assert _offers(state) == []
    assert state.inventories == [list(inv) for inv in w.inventories]


def test_item_traded_away_earlier_in_round_is_rejected():
    w = _world()
    x = w.inventories[0][0]
    s0 = ScriptedAgent(offers=[_offer(1, [x], w.inventories[1][:1])])
    s1 = ScriptedAgent(responses=[{"accept": True}])
    # Seat 2 acts after seat 0 in turn 1 and asks seat 0 for x, which seat 0 no longer has.
    s2 = ScriptedAgent(offers=[_offer(0, w.inventories[2][:1], [x])])
    state = run_game(w, ONE_TURN, _agents(s0=s0, s1=s1, s2=s2))
    first, second = _offers(state)
    assert first["outcome"] == "accepted"
    assert second["outcome"] == "invalid" and "not currently held" in second["reason"]
    assert x in state.inventories[1]


def test_malformed_response_is_logged_and_treated_as_reject():
    w = _world()
    s0 = ScriptedAgent(offers=[_offer(1, w.inventories[0][:1], w.inventories[1][:1])])
    s1 = ScriptedAgent(responses=[{"accept": "maybe"}])
    state = run_game(w, ONE_TURN, _agents(s0=s0, s1=s1))
    assert [e["phase"] for e in state.events if e["type"] == "invalid_action"] == ["trade_response"]
    assert [e["outcome"] for e in _offers(state)] == ["rejected"]
    assert state.inventories == [list(inv) for inv in w.inventories]


# --- agent exceptions --------------------------------------------------------


class Raiser(RandomTrader):
    """A trader that raises ``error`` in the given phases and plays normally otherwise."""

    def __init__(self, seed, seat, phases, error=None):
        super().__init__(seed, seat)
        self.phases, self.error = set(phases), error or RuntimeError("boom " + "x" * 1000)

    def act(self, observation, phase):
        if phase in self.phases:
            raise self.error
        return super().act(observation, phase)


def _game_with_raiser(phases, seat=3, error=None):
    agents = [RandomTrader(SEED, i) for i in range(N)]
    agents[seat] = Raiser(SEED, seat, phases, error)
    return run_game(_world(), GAME, agents, FixedAppraiser())


@pytest.mark.parametrize("phase", list(Phase))
def test_agent_exception_is_logged_and_treated_as_pass(phase):
    state = _game_with_raiser([phase])
    assert state.turn == GAME.turns
    errors = [e for e in state.events if e["type"] == "agent_error"]
    assert errors and {(e["seat"], e["phase"]) for e in errors} == {(3, str(phase))}
    assert all(
        e["error_type"] == "RuntimeError" and e["message"].startswith("boom") for e in errors
    )
    assert all(0 < len(e["message"]) <= ERROR_MESSAGE_CHARS for e in errors)  # truncated
    # Treated as the phase's pass: seat 3 never offers / accepts / bids in that phase.
    if phase is Phase.TRADE_OFFER:
        assert not [e for e in _offers(state) if e["from_seat"] == 3]
    elif phase is Phase.TRADE_RESPONSE:
        assert not [e for e in _offers(state) if e["to_seat"] == 3 and e["outcome"] == "accepted"]
        assert any(e["to_seat"] == 3 and e["outcome"] == "rejected" for e in _offers(state))
    elif phase is Phase.AUCTION_BID:
        assert not [e for e in state.events if e["type"] == "auction" and "3" in e["bids"]]
    else:
        assert not [e for e in state.events if e["type"] == "craft" and e["seat"] == 3]
        assert any(e["type"] == "craft" for e in state.events)
    assert _game_with_raiser([phase]).events == state.events  # deterministic


def test_agent_raising_in_every_phase_still_completes_deterministically():
    a, b = _game_with_raiser(list(Phase)), _game_with_raiser(list(Phase))
    assert a.events == b.events and a.turn == GAME.turns
    assert {e["phase"] for e in a.events if e["type"] == "agent_error"} == {str(p) for p in Phase}


@pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(1)])
def test_base_exceptions_are_not_swallowed(error):
    with pytest.raises(type(error)):
        _game_with_raiser([Phase.TRADE_OFFER], error=error)


# --- news / trend shocks -----------------------------------------------------


def test_trend_shock_fires_on_its_turn_for_its_category_only():
    shock = TrendShock(turn=2, category="music", multiplier=2.5, headline="Music is hot!")
    w = replace(_world(), trends=(shock,))
    state = new_game(w, GAME)
    base = {i: it.base_value for i, it in w.items.items()}
    music = {i for i, it in w.items.items() if it.category == "music"}
    assert music & set(w.reserve)  # shocks reach reserve items too

    agents = _agents()
    run_turn(state, agents)
    assert state.values == base and state.news == []

    run_turn(state, agents)
    for i, v in state.values.items():
        assert v == (base[i] * 2.5 if i in music else base[i])
    assert state.news == [NewsItem(turn=2, headline="Music is hot!")]
    [event] = [e for e in state.events if e["type"] == "news"]
    assert event == {
        "type": "news",
        "turn": 2,
        "category": "music",
        "multiplier": 2.5,
        "headline": "Music is hot!",
    }
    # Announced to agents from that turn on.
    assert agents[0].seen[-1].news == [NewsItem(turn=2, headline="Music is hot!")]

    run_turn(state, agents)
    assert state.values[next(iter(music))] == base[next(iter(music))] * 2.5


def test_generated_trend_schedule_is_applied_over_a_full_game():
    w = _world()
    state = _random_game()
    assert [(n.turn, n.headline) for n in state.news] == [(t.turn, t.headline) for t in w.trends]
    for item_id, item in w.items.items():
        expected = item.base_value
        for t in w.trends:
            if t.category == item.category:
                expected *= t.multiplier
        assert state.values[item_id] == pytest.approx(expected)
