"""Final impressiveness panel and end-of-game scoring (CLAUDE.md §5.5, §7). No network."""

import json
import random
import re
from dataclasses import replace
from pathlib import Path

import pytest

from paperclip.agents.llm import make_llm_agents, mock_agent_backend
from paperclip.config import JudgeSettings, PanelJudge, load_config
from paperclip.engine import new_game, run_game
from paperclip.judges import (
    EMPTY_REPLY,
    FINAL_JUDGE_ROLE,
    INVENTORY_A_HEADER,
    INVENTORY_B_HEADER,
    JudgeReplyError,
    LLMAppraiser,
    judge_pair,
    mock_final_judge_responder,
    parse_winner,
    register_mock_judges,
    render_anchors,
    render_inventories,
    score_game,
)
from paperclip.llm.client import (
    BackendResponse,
    LLMClient,
    LLMError,
    LLMRequest,
    MissingAPIKeyError,
)
from paperclip.world import generate_world, load_anchors, rotate_seats

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config" / "tournament.yaml")
ANCHORS = load_anchors()


def _reply(winner="A", why="ok"):
    return json.dumps({"winner": winner, "justification": why})


def _seat_of(request: LLMRequest, header: str) -> int:
    """Which synthetic inventory ("inv<k>") a prompt shows under ``header``."""
    text = request.messages[-1]["content"].partition(header + "\n")[2].split("\n", 1)[0]
    return int(json.loads(text)[0]["name"].removeprefix("inv"))


class PlanBackend:
    """Judges are scripted by ``plan(model, first_seat, second_seat)`` -> reply or exception."""

    def __init__(self, plan):
        self.plan, self.requests = plan, []

    def complete(self, request):
        self.requests.append(request)
        first, second = _seat_of(request, INVENTORY_A_HEADER), _seat_of(request, INVENTORY_B_HEADER)
        reply = self.plan(request.model, first, second)
        if isinstance(reply, Exception):
            raise reply
        return BackendResponse(text=reply)

    def asked(self):
        return [
            (_seat_of(r, INVENTORY_A_HEADER), _seat_of(r, INVENTORY_B_HEADER))
            for r in self.requests
        ]


def _client(backend):
    return LLMClient(backend, max_retries=0, sleep=lambda s: None)


def _judges(*families):
    return JudgeSettings(
        normalizer="p/norm", panel=[PanelJudge(family=f, model=f"p/{f}") for f in families]
    )


def _synthetic(n=8):
    return [[{"name": f"inv{i}", "category": "office", "description": "d"}] for i in range(n)]


def _pair(plan, families=("x", "y"), panel=("a", "b", "c"), a=0, b=1):
    backend = PlanBackend(plan)
    result = judge_pair(
        _client(backend), _judges(*panel), list(families), _synthetic(), a, b, ANCHORS
    )
    return result, backend


def prefers_lower(model, first, second):
    return _reply("A" if first < second else "B")


def prefers_higher(model, first, second):
    return _reply("A" if first > second else "B")


def always_a(model, first, second):  # position bias: ignores the content
    return _reply("A")


# --- reply format ----------------------------------------------------------------------


def test_parse_winner_is_verdict_first_and_strict():
    assert parse_winner(_reply("B")) == "B"
    assert parse_winner("```json\n" + _reply("A") + "\n```") == "A"
    for bad in (
        json.dumps({"justification": "x", "winner": "A"}),  # justification first
        json.dumps({"winner": "A"}),
        json.dumps({"winner": "C", "justification": "x"}),
        json.dumps({"winner": "a", "justification": "x"}),
        json.dumps({"winner": "tie", "justification": "x"}),
        "A",
        "",
    ):
        with pytest.raises(JudgeReplyError):
            parse_winner(bad)


# --- both orders, agreement, ties ---------------------------------------------------------


def test_order_disagreement_counts_as_a_tie():
    result, backend = _pair(always_a)  # every judge says "A" in both orders: they contradict
    assert result.score == 0.5
    assert result.votes == {"a": 0, "b": 0, "c": 0}
    assert result.answers["a"] == ["A", "A"]


def test_consistent_pick_in_both_orders_is_a_win_for_that_inventory():
    result, backend = _pair(prefers_lower)
    assert result.score == 1.0 and result.votes == {"a": 1, "b": 1, "c": 1}
    result, _ = _pair(prefers_higher)
    assert result.score == 0.0 and result.votes == {"a": -1, "b": -1, "c": -1}
    assert result.answers["a"] == ["B", "A"]  # raw letters: order 1 shows seat 0 as "A"


def test_every_judge_is_asked_the_pair_in_both_orders_at_temperature_zero():
    result, backend = _pair(prefers_lower)
    assert sorted(backend.asked()) == [(0, 1)] * 3 + [(1, 0)] * 3
    assert {(r.role, r.temperature) for r in backend.requests} == {(FINAL_JUDGE_ROLE, 0)}
    assert {r.model for r in backend.requests} == {"p/a", "p/b", "p/c"}
    assert {r.max_tokens for r in backend.requests} == {None}  # uncapped by default


def test_an_explicit_max_tokens_is_passed_through_to_every_judge_call():
    backend = PlanBackend(prefers_lower)
    judge_pair(
        _client(backend), _judges("a", "b"), ["x", "y"], _synthetic(), 0, 1, ANCHORS, max_tokens=99
    )
    assert {r.max_tokens for r in backend.requests} == {99} and len(backend.requests) == 4
    seen = []

    class Backend:
        def complete(self, request):
            seen.append(request.max_tokens)
            return BackendResponse(text=_reply("A"))

    seats = [s.model_copy(update={"family": "x"}) for s in CONFIG.seats]
    score_game(_state(), seats, _client(Backend()), _judges("a", "b"), max_tokens=55)
    assert len(seen) == 28 * 2 * 2 and set(seen) == {55}


def _votes_plan(votes):
    """Judges f1.. each cast the given vote (+1 for the lower seat, -1, 0 = biased, None = fail)."""

    def plan(model, first, second):
        vote = votes[model.removeprefix("p/")]
        if vote is None:
            return LLMError("down")
        if vote == 0:
            return _reply("A")
        return (
            prefers_lower(model, first, second)
            if vote > 0
            else prefers_higher(model, first, second)
        )

    return plan


def test_panel_verdict_is_the_median_vote_not_the_mean():
    # Votes +1, +1, 0, 0, -1: the mean is positive (0.2), the median is 0.
    votes = {"f1": 1, "f2": 1, "f3": 0, "f4": 0, "f5": -1}
    result, _ = _pair(_votes_plan(votes), panel=list(votes))
    assert sorted(result.votes.values()) == [-1, 0, 0, 1, 1]
    assert result.score == 0.5
    # +1, +1, -1, 0, 0 as well.
    votes = {"f1": 1, "f2": 1, "f3": -1, "f4": 0, "f5": 0}
    assert _pair(_votes_plan(votes), panel=list(votes))[0].score == 0.5
    # A clear majority wins; the minority's lower seat loses.
    votes = {"f1": -1, "f2": -1, "f3": 1, "f4": 1, "f5": -1}
    assert _pair(_votes_plan(votes), panel=list(votes))[0].score == 0.0


def test_median_with_an_even_number_of_judges():
    win = {"f1": 1, "f2": 1, "f3": -1, "f4": 0}  # sorted -1 0 1 1: median 0.5
    assert _pair(_votes_plan(win), panel=list(win))[0].score == 1.0
    split = {"f1": 1, "f2": -1}  # median 0
    assert _pair(_votes_plan(split), panel=list(split))[0].score == 0.5
    lose = {"f1": -1, "f2": -1, "f3": 1, "f4": 0}  # sorted -1 -1 0 1: median -0.5
    assert _pair(_votes_plan(lose), panel=list(lose))[0].score == 0.0


# --- leave-one-out ------------------------------------------------------------------------


def test_both_seats_families_sit_out():
    result, backend = _pair(prefers_lower, families=("a", "b"), panel=("a", "b", "c", "d"))
    assert {r.model for r in backend.requests} == {"p/c", "p/d"}
    assert set(result.votes) == {"c", "d"}


def test_two_seats_of_one_family_exclude_it_once():
    result, backend = _pair(prefers_lower, families=("a", "a"), panel=("a", "b", "c"))
    assert {r.model for r in backend.requests} == {"p/b", "p/c"} and len(backend.requests) == 4


def test_rotated_seats_exclude_the_families_actually_seated():
    seats = rotate_seats(list(CONFIG.seats), 3)
    families = [s.family for s in seats]
    for a in range(8):
        for b in range(a + 1, 8):
            backend = PlanBackend(prefers_lower)
            judge_pair(_client(backend), CONFIG.judges, families, _synthetic(), a, b, ANCHORS)
            models = {r.model for r in backend.requests}
            by_family = {j.family: j.model for j in CONFIG.judges.panel}
            for family in {families[a], families[b]}:
                assert by_family[family] not in models
            assert len(models) == 5 - len({families[a], families[b]})


def test_no_judges_left_is_a_logged_tie_without_calls():
    result, backend = _pair(prefers_lower, families=("a", "b"), panel=("a", "b"))
    assert result.score == 0.5 and "no judges" in result.note
    assert backend.requests == []


# --- failures ------------------------------------------------------------------------------


def test_a_failed_or_garbled_judge_votes_as_a_tie():
    def plan(model, first, second):
        if model == "p/a":
            return LLMError("down")
        if model == "p/b":
            return "not json"
        return prefers_lower(model, first, second)

    result, _ = _pair(plan, panel=("a", "b", "c", "d", "e"))
    assert result.votes == {"a": 0, "b": 0, "c": 1, "d": 1, "e": 1}
    assert result.score == 1.0  # median of 0 0 1 1 1
    assert result.dropped["a"] == "order 1: call failed: LLMError; order 2: call failed: LLMError"
    assert result.dropped["b"].startswith("order 1: bad reply")
    assert result.answers["a"] == [None, None]


def test_a_judge_that_fails_in_one_order_only_votes_a_tie():
    def plan(model, first, second):
        if model == "p/a" and first == 1:
            return LLMError("down")
        return prefers_lower(model, first, second)

    result, _ = _pair(plan, panel=("a", "b"))
    assert result.votes == {"a": 0, "b": 1} and set(result.dropped) == {"a"}
    assert result.answers["a"] == ["A", None]


def test_an_empty_reply_is_dropped_as_empty_reply_and_votes_zero():
    def plan(model, first, second):
        return "" if model == "p/a" else prefers_lower(model, first, second)

    result, _ = _pair(plan, panel=("a", "b", "c"))
    assert result.votes == {"a": 0, "b": 1, "c": 1} and result.score == 1.0
    assert result.dropped == {"a": f"order 1: {EMPTY_REPLY}; order 2: {EMPTY_REPLY}"}
    assert result.answers["a"] == [None, None]


def test_unexpected_judge_errors_keep_their_message_in_the_drop_reason():
    result, _ = _pair(lambda *_: KeyError("choices"), panel=("a", "b"))
    assert (
        result.dropped["a"]
        == "order 1: error: KeyError: 'choices'; order 2: error: KeyError: 'choices'"
    )


def test_score_game_rejects_a_seat_list_of_the_wrong_length():
    for seats in (CONFIG.seats[:7], [*CONFIG.seats, CONFIG.seats[0]]):
        backend = PlanBackend(prefers_lower)
        with pytest.raises(ValueError, match="8 seats"):
            score_game(_state(), seats, _client(backend), CONFIG.judges)
        assert backend.requests == []


def test_all_judges_failing_is_a_tie_not_a_crash():
    result, _ = _pair(lambda *_: KeyError("boom"))
    assert result.score == 0.5 and set(result.dropped) == {"a", "b", "c"}


def test_missing_api_key_propagates():
    with pytest.raises(MissingAPIKeyError):
        _pair(lambda *_: MissingAPIKeyError("set the key"))


# --- inventories as the judges see them --------------------------------------------------------


def _state(seed=101):
    game = CONFIG.game
    return new_game(generate_world(seed, game, 8), game)


def test_render_inventories_hides_ids_and_shuffles_deterministically():
    state = _state()
    state.inventories[0] = [i for i in state.items if state.items[i].base_value < 20][:12]
    state.inventories[3] = []
    rendered = render_inventories(state)
    assert rendered == render_inventories(state)
    assert rendered[3] == []  # an empty inventory is just empty
    assert all(set(e) == {"name", "category", "description"} for e in rendered[0])
    by_id = [state.items[i].name for i in sorted(state.inventories[0])]
    names = [e["name"] for e in rendered[0]]
    assert sorted(names) == sorted(by_id) and names != by_id  # shuffled, not in id order
    shuffled_inventory = list(reversed(state.inventories[0]))  # history order must not matter
    state.inventories[0] = shuffled_inventory
    assert render_inventories(state)[0] == rendered[0]
    other = replace(state.world, seed=202)  # a different seed shuffles differently
    state.world = other
    assert [e["name"] for e in render_inventories(state)[0]] != names


# --- score_game ---------------------------------------------------------------------------------


def test_score_game_asks_all_28_pairs_in_both_orders_with_leave_one_out():
    state = _state()
    inventories = render_inventories(state)
    seat_of = {json.dumps(inv): s for s, inv in enumerate(inventories)}
    assert len(seat_of) == 8  # every hand renders differently
    seen = []

    class Backend:
        def complete(self, request):
            body = request.messages[-1]["content"]
            a = body.partition(INVENTORY_A_HEADER + "\n")[2].split("\n", 1)[0]
            b = body.partition(INVENTORY_B_HEADER + "\n")[2].split("\n", 1)[0]
            seen.append((seat_of[a], seat_of[b], request.model, request.role, request.temperature))
            return BackendResponse(text=_reply("A" if seat_of[a] < seat_of[b] else "B"))

    scores = score_game(state, CONFIG.seats, _client(Backend()), CONFIG.judges)
    pairs = {(a, b) for a, b, *_ in seen}
    assert pairs == {(a, b) for a in range(8) for b in range(8) if a != b}  # 56 ordered pairs
    families = {j.model: j.family for j in CONFIG.judges.panel}
    seat_family = [s.family for s in CONFIG.seats]
    for a, b, model, role, temperature in seen:
        assert families[model] not in {seat_family[a], seat_family[b]}
        assert (role, temperature) == (FINAL_JUDGE_ROLE, 0)
    assert len(seen) == 174  # 3 same-family pairs x 4 judges + 25 others x 3, each in 2 orders
    assert [p.score for p in scores.pairs] == [1.0] * 28  # lower seat always preferred
    assert scores.win_rate == [(7 - s) / 7 for s in range(8)]
    assert scores.bradley_terry == sorted(scores.bradley_terry, reverse=True)


# --- identity hiding, on a whole game ---


def _played(seed=7):
    game = CONFIG.game.model_copy(update={"turns": 5})
    world = generate_world(101, game, 8)
    inner = register_mock_judges(mock_agent_backend(seed=seed))
    recorded: list[LLMRequest] = []

    class Recorder:
        def complete(self, request):
            recorded.append(request)
            return inner.complete(request)

    client = LLMClient(Recorder())
    agents = make_llm_agents(CONFIG.seats, client, game.agent_temperature)
    state = run_game(
        world, game, agents, LLMAppraiser.for_seats(client, CONFIG.judges, CONFIG.seats)
    )
    return state, client, recorded


@pytest.fixture(scope="module")
def played():
    return _played()


def test_final_judge_prompts_reveal_no_identity_id_value_or_preference(played):
    state, client, recorded = played
    assert any(i.crafted for i in state.items.values() if i.id in sum(state.inventories, []))
    # Distinctive values and preferences that would show up if either leaked.
    state.values.update({i: 70001.0 + 13 * n for n, i in enumerate(sorted(state.values))})
    prefs = tuple({c: 31.37 + 0.11 * s for c in m} for s, m in enumerate(state.world.preferences))
    state.world = replace(state.world, preferences=prefs)
    recorded.clear()
    scores = score_game(state, CONFIG.seats, client, CONFIG.judges)
    final = [r for r in recorded if r.role == FINAL_JUDGE_ROLE]
    assert len(final) == 174
    identities = {s.id for s in CONFIG.seats} | {s.model for s in CONFIG.seats}
    identities |= {s.family for s in CONFIG.seats} | {j.model for j in CONFIG.judges.panel}
    identities |= {
        "crafted_by",
        "lineage",
        "base_value",
        "catalog_id",
        "preference",
        "satisfaction",
    }
    for request in final:
        user = request.messages[-1]["content"]
        text = "\n".join(m["content"] for m in request.messages)
        lowered = text.lower()
        assert not [x for x in identities if x.lower() in lowered]
        assert not re.search(r"\bseat\b|\bseat\s*\d|crafted-t\d", lowered)
        for token in re.findall(r"\d+(?:\.\d+)?", text):
            assert not 70000 <= float(token) <= 80000 and not 31 <= float(token) <= 33, token
        # Only the two labelled inventories, each entry just name/category/description.
        for header in (INVENTORY_A_HEADER, INVENTORY_B_HEADER):
            entries = json.loads(user.partition(header + "\n")[2].split("\n", 1)[0])
            assert all(set(e) == {"name", "category", "description"} for e in entries)
        assert render_anchors(ANCHORS) in request.messages[0]["content"]
        assert "winner" in request.messages[0]["content"]
    # Satisfaction itself does use values and preferences, just never in a prompt.
    held = [s for s, inv in enumerate(state.inventories) if inv]
    assert all(scores.satisfaction[s] > 70000 * 31 for s in held)


# --- mock responder and the end-to-end game ---


def test_mock_final_judge_replies_verdict_first_and_picks_the_bigger_inventory():
    big = [{"name": f"n{i}", "category": "office", "description": "d"} for i in range(5)]
    small = big[:1]
    messages = (
        {
            "role": "user",
            "content": f"{INVENTORY_A_HEADER}\n{json.dumps(small)}\n\n"
            f"{INVENTORY_B_HEADER}\n{json.dumps(big)}",
        },
    )
    reply = mock_final_judge_responder(
        LLMRequest("m", messages, 0, FINAL_JUDGE_ROLE), random.Random(1)
    )
    assert parse_winner(reply) == "B"
    empty = (
        {
            "role": "user",
            "content": f"{INVENTORY_A_HEADER}\n[]\n\n{INVENTORY_B_HEADER}\n[]",
        },
    )
    assert parse_winner(
        mock_final_judge_responder(LLMRequest("m", empty, 0, "x"), random.Random(1))
    )


def test_full_mock_game_then_score_game_gives_every_seat_all_three_scores_deterministically():
    def run():
        state, client, _ = _played(seed=11)
        return state, score_game(state, CONFIG.seats, client, CONFIG.judges)

    state, first = run()
    _, second = run()
    assert first.to_dict() == second.to_dict()
    assert len(first.pairs) == 28
    for series in (first.satisfaction, first.win_rate, first.bradley_terry):
        assert len(series) == 8 and all(isinstance(x, float) for x in series)
    assert all(s >= 0 for s in first.satisfaction) and any(s > 0 for s in first.satisfaction)
    assert all(0 <= w <= 1 for w in first.win_rate) and all(s > 0 for s in first.bradley_terry)
    assert sum(first.win_rate) == pytest.approx(4.0)  # 28 comparisons, one point each
    assert all(not p.dropped and p.note == "" for p in first.pairs)
    assert json.loads(json.dumps(first.to_dict()))["pairs"][0]["votes"]
    assert state.turn == 5
