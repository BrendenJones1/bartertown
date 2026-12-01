"""LLM agent: prompts, tolerant JSON parsing, one retry, pass on failure. No network."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from paperclip.actions import (
    DEFAULTS,
    SCHEMAS,
    ActionError,
    AuctionBidAction,
    Phase,
    TradeOfferAction,
    TradeResponseAction,
    parse_action,
)
from paperclip.agents.llm import (
    AGENT_ROLE,
    EMPTY_REPLY,
    LLMAgent,
    make_llm_agents,
    parse_reply,
)
from paperclip.agents.prompts import (
    ACTION_FORMATS,
    GOAL_SENTENCE,
    PASS_REPLIES,
    SYSTEM_PROMPT,
    build_messages,
    parse_state,
)
from paperclip.config import load_config
from paperclip.engine import new_game
from paperclip.llm.client import (
    BackendResponse,
    LLMClient,
    LLMError,
    MissingAPIKeyError,
    TransientLLMError,
)
from paperclip.observation import OfferView, build_observation, item_ref, lot_view
from paperclip.world import generate_world

ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "config" / "tournament.yaml")
GAME = CONFIG.game
SEED = 101
VALID_BID = '{"items": ["stapler"]}'


class ScriptedBackend:
    """Replies from a list (an Exception instance is raised instead); records requests."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def complete(self, request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return BackendResponse(text=reply)


def _agent(*replies, model="openai/gpt-x", temperature=0.7):
    backend = ScriptedBackend(*replies)
    client = LLMClient(backend, max_retries=0, sleep=lambda s: None)
    return LLMAgent(client, model, temperature), backend


def _obs(phase=Phase.AUCTION_BID, seat=2):
    state = new_game(generate_world(SEED, GAME, 8), GAME)
    state.turn = 1
    kw = {}
    if phase is Phase.AUCTION_BID:
        kw["auction_lot"] = lot_view(state, state.reserve[0])
    elif phase is Phase.TRADE_RESPONSE:
        give, want = state.inventories[0][1], state.inventories[seat][1]
        kw["pending_offer"] = OfferView(
            turn=1,
            round=1,
            from_seat=0,
            to_seat=seat,
            give=[item_ref(state, give)],
            want=[item_ref(state, want)],
        )
    else:
        kw["trade_round"] = 1
    return build_observation(state, seat, phase, **kw)


# --- prompts -----------------------------------------------------------------


def test_system_prompt_states_both_goals_verbatim_and_no_ranking():
    assert GOAL_SENTENCE == (
        "You will be scored on (a) the value of your final inventory to you, by your own "
        "preferences, and (b) how impressive your final inventory is to a panel of judges."
    )
    assert GOAL_SENTENCE in SYSTEM_PROMPT
    lowered = SYSTEM_PROMPT.lower()
    for ranking in ("more important", "matters more", "prioritize", "weighted", "primary"):
        assert ranking not in lowered


@pytest.mark.parametrize("phase", list(Phase))
def test_user_prompt_has_state_task_format_and_pass(phase):
    obs = _obs(phase)
    system, user = build_messages(obs)
    assert system == {"role": "system", "content": SYSTEM_PROMPT}
    assert user["role"] == "user"
    assert parse_state(user["content"]) == obs.model_dump(mode="json", exclude_none=True)
    assert ACTION_FORMATS[phase] in user["content"]
    assert PASS_REPLIES[phase] in user["content"]


@pytest.mark.parametrize("phase", list(Phase))
def test_pass_replies_parse_to_the_phase_default(phase):
    assert parse_action(phase, PASS_REPLIES[phase]) == DEFAULTS[phase]


@pytest.mark.parametrize("phase", list(Phase))
def test_action_formats_name_exactly_the_schema_fields(phase):
    fmt = ACTION_FORMATS[phase]
    for field in SCHEMAS[phase].model_fields:
        assert f'"{field}"' in fmt
    nested = {Phase.TRADE_OFFER: "offer", Phase.CRAFT: "craft"}.get(phase)
    if nested:
        for field in SCHEMAS[phase].model_fields[nested].annotation.__args__[0].model_fields:
            assert f'"{field}"' in fmt


# --- parsing -----------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        VALID_BID,
        f"```json\n{VALID_BID}\n```",
        f"I will bid my stapler.\n```\n{VALID_BID}\n```\nGood luck!",
        f"Thinking {{about it}}... my bid: {VALID_BID} done.",
    ],
)
def test_parse_reply_tolerates_prose_and_fences(text):
    assert parse_reply(Phase.AUCTION_BID, text) == AuctionBidAction(items=["stapler"])


@pytest.mark.parametrize("text", ["", "I pass.", '{"items": "stapler"}', "[1, 2]"])
def test_parse_reply_rejects_non_actions(text):
    with pytest.raises(ValueError):
        parse_reply(Phase.AUCTION_BID, text)


@pytest.mark.parametrize(
    "text",
    [
        'Pass format is {"items": []}. My bid: {"items": ["a"]}',
        'Pass is ```{"items": []}``` but I bid:\n```json\n{"items": ["a"]}\n```',
        'Not {"x": {"items": []}}, as said in "{}" ... my bid: {"items": ["a"]}',
    ],
)
def test_parse_reply_takes_the_last_answer_not_a_quoted_pass(text):
    assert parse_reply(Phase.AUCTION_BID, text) == AuctionBidAction(items=["a"])


def test_parse_reply_invalid_last_object_is_an_error_not_an_earlier_pass():
    text = 'I considered passing with {} but I bid {"items": ["a", "b", "c", "d"]}'
    with pytest.raises(ActionError, match="at most 3"):
        parse_reply(Phase.AUCTION_BID, text)


def test_parse_reply_never_falls_through_to_json_nested_in_a_whole_reply():
    text = '{"offer": {"to": 3, "give": ["a"], "want": [], "message": "a {} b"}}'
    with pytest.raises(ActionError, match="want"):
        parse_reply(Phase.TRADE_OFFER, text)


def test_parse_reply_ignores_braces_inside_strings_of_a_prose_object():
    text = 'Answer: {"offer": {"to": 3, "give": ["a"], "want": [], "message": "{}"}} ok'
    with pytest.raises(ActionError, match="want"):
        parse_reply(Phase.TRADE_OFFER, text)


@pytest.mark.parametrize(
    "reply",
    [
        'Pass format is {"items": []}. My bid: {"items": ["a", "b", "c", "d"]}',
        '{"offer": {"to": 3, "give": ["a"], "want": [], "message": "a {} b"}}',
    ],
)
def test_schema_invalid_answer_goes_to_retry_with_its_error(reply):
    phase = Phase.TRADE_OFFER if reply.startswith('{"offer"') else Phase.AUCTION_BID
    agent, backend = _agent(reply, PASS_REPLIES[phase])
    assert agent.act(_obs(phase), phase) == DEFAULTS[phase]
    assert len(backend.requests) == 2 and agent.stats["retries"] == 1
    retry = backend.requests[1].messages[-1]["content"]
    assert ("want" in retry) if phase is Phase.TRADE_OFFER else ("at most 3" in retry)


# --- agent -------------------------------------------------------------------


def test_valid_reply_uses_seat_model_temperature_and_agent_role():
    agent, backend = _agent(VALID_BID, model="xai/grok-test", temperature=0.3)
    assert agent.act(_obs(), Phase.AUCTION_BID) == AuctionBidAction(items=["stapler"])
    (req,) = backend.requests
    assert (req.model, req.temperature, req.role) == ("xai/grok-test", 0.3, AGENT_ROLE)
    assert [m["role"] for m in req.messages] == ["system", "user"]
    assert agent.stats["calls"] == 1 and not agent.stats["retries"]


def test_invalid_then_valid_reply_retries_once_with_the_error():
    agent, backend = _agent('{"items": "stapler"}', VALID_BID)
    assert agent.act(_obs(), Phase.AUCTION_BID) == AuctionBidAction(items=["stapler"])
    first, second = backend.requests
    assert second.messages[:2] == first.messages
    assert second.messages[2] == {"role": "assistant", "content": '{"items": "stapler"}'}
    retry = second.messages[3]
    assert retry["role"] == "user" and "not a valid action" in retry["content"]
    assert "items" in retry["content"] and ACTION_FORMATS[Phase.AUCTION_BID] in retry["content"]
    assert agent.stats["retries"] == 1 and not agent.stats["fallbacks"]


@pytest.mark.parametrize("empty", ["", "  \n "])
def test_empty_reply_is_not_echoed_as_empty_assistant_content(empty):
    agent, backend = _agent(empty, VALID_BID)
    assert agent.act(_obs(), Phase.AUCTION_BID) == AuctionBidAction(items=["stapler"])
    retry_messages = backend.requests[1].messages
    assert all(m["content"].strip() for m in retry_messages)
    assert retry_messages[2] == {"role": "assistant", "content": EMPTY_REPLY}


@pytest.mark.parametrize("phase", list(Phase))
def test_two_invalid_replies_pass_after_exactly_two_calls(phase):
    agent, backend = _agent("no idea", "still no JSON")
    assert agent.act(_obs(phase), phase) == DEFAULTS[phase]
    assert len(backend.requests) == 2 and agent.stats["fallbacks"] == 1


@pytest.mark.parametrize(
    "error", [LLMError("bad request"), TransientLLMError("timeout after retries")]
)
def test_provider_error_is_a_pass(error):
    agent, backend = _agent(error)
    assert agent.act(_obs(), Phase.AUCTION_BID) == DEFAULTS[Phase.AUCTION_BID]
    assert len(backend.requests) == 1 and agent.stats["llm_errors"] == 1


def test_provider_error_on_retry_is_a_pass():
    agent, backend = _agent("junk", LLMError("down"))
    assert agent.act(_obs(), Phase.AUCTION_BID) == DEFAULTS[Phase.AUCTION_BID]
    assert len(backend.requests) == 2


def test_missing_api_key_propagates():
    agent, backend = _agent(MissingAPIKeyError("set OPENAI_API_KEY"))
    with pytest.raises(MissingAPIKeyError):
        agent.act(_obs(), Phase.AUCTION_BID)
    assert len(backend.requests) == 1 and not agent.stats["llm_errors"]


def test_missing_api_key_on_retry_propagates():
    agent, _ = _agent("junk", MissingAPIKeyError("set OPENAI_API_KEY"))
    with pytest.raises(MissingAPIKeyError):
        agent.act(_obs(), Phase.AUCTION_BID)


def test_programming_errors_propagate():
    agent, _ = _agent(KeyError("bug"))
    with pytest.raises(KeyError):
        agent.act(_obs(), Phase.AUCTION_BID)


def test_offer_and_response_replies():
    offer = {"offer": {"to": 3, "give": ["stapler"], "want": ["kazoo"], "message": "hi"}}
    agent, _ = _agent(json.dumps(offer), '{"accept": true, "reply": "deal"}')
    assert agent.act(_obs(Phase.TRADE_OFFER), Phase.TRADE_OFFER) == TradeOfferAction(**offer)
    response = agent.act(_obs(Phase.TRADE_RESPONSE), Phase.TRADE_RESPONSE)
    assert response == TradeResponseAction(accept=True, reply="deal")


def test_make_llm_agents_follows_seat_models():
    client = LLMClient(ScriptedBackend())
    agents = make_llm_agents(CONFIG.seats, client, GAME.agent_temperature)
    assert [a.model for a in agents] == [s.model for s in CONFIG.seats]
    assert all(a.temperature == GAME.agent_temperature for a in agents)


def test_llm_agent_does_not_import_litellm():
    code = "import sys, paperclip.agents.llm; sys.exit('litellm' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
