"""What an agent may see (CLAUDE.md §6). The ONLY place observations are built.

Audit rule: nothing here may expose base values (``Item.base_value`` or ``GameState.values``),
other seats' preferences, or judge scores. The only numbers an agent receives are turn/round/
seat counters and its own preference multipliers.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from paperclip.actions import Phase

if TYPE_CHECKING:
    from paperclip.engine import GameState


class _View(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ItemRef(_View):
    """Public facts about an item: anyone may see these for any item in play."""

    id: str
    name: str
    category: str


class OwnItem(ItemRef):
    description: str


class LotView(OwnItem):
    """The item up for auction: name, category and description, never its value."""


class NewsItem(_View):
    turn: int
    headline: str


class AuctionResult(_View):
    """Public outcome of one auction lot (filled in by the auction phase)."""

    turn: int
    lot: ItemRef
    winner: int | None  # seat; None if everyone passed
    winning_bid: list[ItemRef]


class TradeRecord(_View):
    """Public ticker entry: ``from_seat`` gave ``gave`` to ``to_seat`` and got ``got``."""

    turn: int
    round: int
    from_seat: int
    to_seat: int
    gave: list[ItemRef]
    got: list[ItemRef]


class OfferView(_View):
    """An offer as seen by its sender and recipient."""

    turn: int
    round: int
    from_seat: int
    to_seat: int
    give: list[ItemRef]
    want: list[ItemRef]
    message: str = ""


class OfferRecord(OfferView):
    """A resolved offer, kept in the private history of the seats involved."""

    kind: Literal["offer"] = "offer"
    outcome: Literal["accepted", "rejected", "invalid"]
    reply: str = ""
    reason: str = ""  # why the engine rejected it, for invalid offers


class Notice(_View):
    """A private engine message to one seat, e.g. that its action was malformed."""

    kind: Literal["notice"] = "notice"
    turn: int
    round: int | None = None  # trade round; None outside the trading phase
    text: str


HistoryEntry = OfferRecord | Notice


class SeatInventory(_View):
    seat: int
    items: list[ItemRef]


class Observation(_View):
    seat: int
    turn: int
    total_turns: int
    phase: Phase
    trade_round: int | None = None
    trade_rounds_per_turn: int
    inventory: list[OwnItem]
    preferences: dict[str, float]  # own private multipliers, category -> multiplier
    others: list[SeatInventory]
    news: list[NewsItem]
    auction_results: list[AuctionResult]
    trade_ticker: list[TradeRecord]
    history: list[HistoryEntry]  # own, last ``history_window`` entries
    pending_offer: OfferView | None = None  # set only in the trade_response phase
    auction_lot: LotView | None = None  # set only in the auction_bid phase


def item_ref(state: GameState, item_id: str) -> ItemRef:
    item = state.items.get(item_id)
    if item is None:
        return ItemRef(id=item_id, name="unknown item", category="unknown")
    return ItemRef(id=item.id, name=item.name, category=item.category)


def visible_item_ref(state: GameState, item_id: str, seats: Sequence[int]) -> ItemRef:
    """``item_id``'s public facts if one of ``seats`` holds it right now, else a bare id.

    Used for offers an agent composes itself: an id it names that is nonexistent, in the hidden
    reserve or held by a third seat must not echo that item's name or category back.
    """
    held = any(0 <= s < state.num_seats and item_id in state.inventories[s] for s in seats)
    if held:
        return item_ref(state, item_id)
    return ItemRef(id=item_id, name="unknown item", category="unknown")


def own_item(state: GameState, item_id: str) -> OwnItem:
    item = state.items[item_id]
    return OwnItem(id=item.id, name=item.name, category=item.category, description=item.description)


def lot_view(state: GameState, item_id: str) -> LotView:
    item = state.items[item_id]
    return LotView(id=item.id, name=item.name, category=item.category, description=item.description)


def _copy[V: _View](view: V) -> V:
    """A copy of ``view`` with its own lists, so an agent cannot mutate the game's copy.

    Views are frozen and nest only frozen models (``ItemRef``), so copying each list field
    one level deep is enough (and much cheaper than a deepcopy per observation).
    """
    lists = {name: list(v) for name, v in vars(view).items() if isinstance(v, list)}
    return view.model_copy(update=lists)


def _copies[V: _View](views: Sequence[V]) -> list[V]:
    return [_copy(v) for v in views]


def build_observation(
    state: GameState,
    seat: int,
    phase: Phase,
    *,
    trade_round: int | None = None,
    pending_offer: OfferView | None = None,
    auction_lot: LotView | None = None,
) -> Observation:
    window = state.game.history_window
    return Observation(
        seat=seat,
        turn=state.turn,
        total_turns=state.game.turns,
        phase=phase,
        trade_round=trade_round,
        trade_rounds_per_turn=state.game.trade_rounds_per_turn,
        inventory=[own_item(state, i) for i in state.inventories[seat]],
        preferences=dict(state.world.preferences[seat]),
        others=[
            SeatInventory(seat=s, items=[item_ref(state, i) for i in inv])
            for s, inv in enumerate(state.inventories)
            if s != seat
        ],
        news=_copies(state.news),
        auction_results=_copies(state.auction_results),
        trade_ticker=_copies(state.ticker),
        history=_copies(state.history[seat][-window:]),
        pending_offer=_copy(pending_offer) if pending_offer else None,
        auction_lot=_copy(auction_lot) if auction_lot else None,
    )
