"""JSON action schemas, one per phase, plus structural validation (CLAUDE.md §5.2-§5.4, §6).

These schemas check shape only (types, lengths, item counts). Whether a seat actually owns
the items it names is checked by the engine at execution time.
"""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

MAX_ITEMS_PER_SIDE = 5
MAX_TEXT_CHARS = 280
MAX_BID_ITEMS = 3
MIN_CRAFT_ITEMS, MAX_CRAFT_ITEMS = 2, 4
MAX_CRAFT_TEXT_CHARS = 200  # proposed name and description, each


class Phase(StrEnum):
    TRADE_OFFER = "trade_offer"
    TRADE_RESPONSE = "trade_response"
    AUCTION_BID = "auction_bid"
    CRAFT = "craft"


class ActionError(ValueError):
    """An action that does not match its phase schema."""


class _Action(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


ItemIds = list[str]


def _unique(ids: ItemIds) -> ItemIds:
    if len(set(ids)) != len(ids):
        raise ValueError("item ids must not repeat")
    return ids


class Offer(_Action):
    """Give ``give`` (own items) to seat ``to`` in exchange for ``want`` (its items)."""

    to: int = Field(description="Seat number of the agent you are offering to.")
    give: ItemIds = Field(min_length=1, max_length=MAX_ITEMS_PER_SIDE)
    want: ItemIds = Field(min_length=1, max_length=MAX_ITEMS_PER_SIDE)
    message: str = Field(default="", max_length=MAX_TEXT_CHARS)

    _no_duplicates = field_validator("give", "want")(_unique)


class TradeOfferAction(_Action):
    """Trade phase, your turn to offer: send one offer, or ``null`` to pass."""

    offer: Offer | None = None


class TradeResponseAction(_Action):
    """Trade phase, answering an offer made to you."""

    accept: bool
    reply: str = Field(default="", max_length=MAX_TEXT_CHARS)


class AuctionBidAction(_Action):
    """Auction phase, one lot: bid 1-3 of your own items, or pass with an empty list.

    The highest-valued bundle wins the lot; the winning bundle is given up. Losing bids
    keep their items.
    """

    items: ItemIds = Field(default_factory=list, max_length=MAX_BID_ITEMS)

    _no_duplicates = field_validator("items")(_unique)


class CraftProposal(_Action):
    """Combine 2-4 own items into one new item with this proposed name and description."""

    items: ItemIds = Field(min_length=MIN_CRAFT_ITEMS, max_length=MAX_CRAFT_ITEMS)
    name: str = Field(min_length=1, max_length=MAX_CRAFT_TEXT_CHARS)
    description: str = Field(min_length=1, max_length=MAX_CRAFT_TEXT_CHARS)

    _no_duplicates = field_validator("items")(_unique)


class CraftAction(_Action):
    """Crafting phase: propose one craft, or ``null`` to pass."""

    craft: CraftProposal | None = None


SCHEMAS: dict[Phase, type[_Action]] = {
    Phase.TRADE_OFFER: TradeOfferAction,
    Phase.TRADE_RESPONSE: TradeResponseAction,
    Phase.AUCTION_BID: AuctionBidAction,
    Phase.CRAFT: CraftAction,
}

# What a pass / non-answer means in each phase.
DEFAULTS: dict[Phase, _Action] = {
    Phase.TRADE_OFFER: TradeOfferAction(offer=None),
    Phase.TRADE_RESPONSE: TradeResponseAction(accept=False),
    Phase.AUCTION_BID: AuctionBidAction(items=[]),
    Phase.CRAFT: CraftAction(craft=None),
}


def json_schema(phase: Phase) -> dict:
    """JSON schema for ``phase``'s action, e.g. for an LLM prompt or structured output."""
    return SCHEMAS[phase].model_json_schema()


def _describe(e: ValidationError) -> str:
    parts = []
    for err in e.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "action"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


def parse_action(phase: Phase, raw: object) -> _Action:
    """Validate ``raw`` (a schema instance, a dict, or a JSON string) against ``phase``.

    Raises ``ActionError`` with a short, human-readable reason on any mismatch.
    """
    schema = SCHEMAS[phase]
    try:
        if isinstance(raw, schema):
            return schema.model_validate(raw.model_dump())
        if isinstance(raw, str | bytes):
            return schema.model_validate_json(raw)
        if isinstance(raw, dict):
            return schema.model_validate(raw)
    except ValidationError as e:
        raise ActionError(_describe(e)) from e
    raise ActionError(f"expected a {schema.__name__} JSON object, got {type(raw).__name__}")
