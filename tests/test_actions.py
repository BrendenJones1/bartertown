import pytest

from paperclip.actions import (
    ActionError,
    Phase,
    TradeOfferAction,
    TradeResponseAction,
    json_schema,
    parse_action,
)


def _offer(**kw):
    base = {"to": 1, "give": ["a"], "want": ["b"]}
    return {"offer": {**base, **kw}}


def test_parse_offer_from_dict_json_and_instance():
    a = parse_action(Phase.TRADE_OFFER, _offer(give=["a", "c"], message="hi"))
    assert isinstance(a, TradeOfferAction)
    assert a.offer.give == ["a", "c"] and a.offer.message == "hi"
    assert parse_action(Phase.TRADE_OFFER, a.model_dump_json()) == a
    assert parse_action(Phase.TRADE_OFFER, a) == a


def test_pass_is_null_offer():
    assert parse_action(Phase.TRADE_OFFER, {}).offer is None
    assert parse_action(Phase.TRADE_OFFER, {"offer": None}).offer is None


def test_many_for_one_up_to_five_per_side():
    a = parse_action(Phase.TRADE_OFFER, _offer(give=list("abcde"), want=["z"]))
    assert len(a.offer.give) == 5


@pytest.mark.parametrize(
    "raw",
    [
        _offer(give=list("abcdef")),  # > 5 items
        _offer(want=list("abcdef")),
        _offer(give=[]),  # empty side
        _offer(want=[]),
        _offer(give=["a", "a"]),  # duplicate id
        _offer(message="x" * 281),
        _offer(extra="nope"),
        {"offer": {"give": ["a"], "want": ["b"]}},  # no recipient
        "not json",
        42,
    ],
)
def test_invalid_offers_raise_action_error(raw):
    with pytest.raises(ActionError):
        parse_action(Phase.TRADE_OFFER, raw)


def test_response_schema():
    r = parse_action(Phase.TRADE_RESPONSE, {"accept": True, "reply": "deal"})
    assert isinstance(r, TradeResponseAction) and r.accept
    with pytest.raises(ActionError):
        parse_action(Phase.TRADE_RESPONSE, {"reply": "missing accept"})
    with pytest.raises(ActionError):
        parse_action(Phase.TRADE_RESPONSE, {"accept": True, "reply": "x" * 281})


def test_wrong_schema_instance_is_rejected():
    with pytest.raises(ActionError):
        parse_action(Phase.TRADE_RESPONSE, TradeOfferAction())


def test_json_schema_exposes_limits():
    s = json_schema(Phase.TRADE_OFFER)
    offer = s["$defs"]["Offer"]["properties"]
    assert offer["give"]["maxItems"] == 5
    assert offer["message"]["maxLength"] == 280
