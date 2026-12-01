"""Pure, deterministic game engine (CLAUDE.md §5, §8).

NO network, NO LLM imports. Agents are injected and only ever see ``Observation`` objects
built by ``paperclip.observation``. The only randomness is the seeded auction tie-break.

A game is a ``GameState`` advanced by ``run_turn``; each turn runs the phase functions in
CLAUDE.md §5 order: §5.1 news, §5.2 auction, §5.3 trading, §5.4 crafting. Crafting values come
from an injected ``Appraiser`` (judges); the engine applies the cap and mints the item.
End-of-game scoring (§5.5) runs on the state ``run_game`` returns.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from paperclip.actions import DEFAULTS, ActionError, CraftProposal, Offer, Phase, parse_action
from paperclip.agents.base import Agent
from paperclip.appraisal import AppraisalError, Appraiser
from paperclip.config import GameSettings
from paperclip.observation import (
    AuctionResult,
    HistoryEntry,
    NewsItem,
    Notice,
    OfferRecord,
    OfferView,
    TradeRecord,
    build_observation,
    item_ref,
    lot_view,
    own_item,
    visible_item_ref,
)
from paperclip.rng import rng_for
from paperclip.world import CATEGORIES, Item, World

ERROR_MESSAGE_CHARS = 300  # longest agent exception message kept in the event log


@dataclass
class GameState:
    """Mutable state of one game. ``world`` is the immutable starting point.

    Hidden: ``values`` (current base values, after trend shocks) and ``events`` (the full
    log). Public: ``news``, ``auction_results``, ``ticker``, and inventories as names and
    categories. ``history`` is private per seat.
    """

    world: World
    game: GameSettings
    items: dict[str, Item]  # every item instance in play or in reserve
    values: dict[str, float]  # item id -> current base value
    inventories: list[list[str]]  # per seat, item ids
    reserve: list[str]  # item ids, in drip order
    turn: int = 0  # 1-indexed once the game starts
    news: list[NewsItem] = field(default_factory=list)
    auction_results: list[AuctionResult] = field(default_factory=list)
    ticker: list[TradeRecord] = field(default_factory=list)
    history: list[list[HistoryEntry]] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)

    @property
    def num_seats(self) -> int:
        return len(self.inventories)

    def log(self, type_: str, **fields) -> None:
        self.events.append({"type": type_, "turn": self.turn, **fields})


def new_game(world: World, game: GameSettings) -> GameState:
    return GameState(
        world=world,
        game=game,
        items=dict(world.items),
        values={i: it.base_value for i, it in world.items.items()},
        inventories=[list(inv) for inv in world.inventories],
        reserve=list(world.reserve),
        history=[[] for _ in world.inventories],
    )


# --- §5.1 News ---------------------------------------------------------------


def news_phase(state: GameState) -> None:
    """Fire this turn's trend shocks: announce the headline, scale the category's values."""
    for shock in state.world.trends:
        if shock.turn != state.turn:
            continue
        for item_id, item in state.items.items():
            if item.category == shock.category:
                state.values[item_id] *= shock.multiplier
        state.news.append(NewsItem(turn=state.turn, headline=shock.headline))
        state.log(
            "news",
            category=shock.category,
            multiplier=shock.multiplier,
            headline=shock.headline,
        )


# --- §5.2 Auction ------------------------------------------------------------


def ownership_problem(state: GameState, seat: int, items: Sequence[str]) -> str | None:
    """Why ``seat`` cannot bid or craft with ``items`` right now, or None if it can.

    Unknown ids and ids held by someone else (or in the reserve) get the same answer, so the
    feedback reveals nothing about items the seat cannot see.
    """
    for item_id in items:
        if item_id not in state.inventories[seat]:
            return f"{item_id[:40]!r} is not in your inventory"
    return None


def auction_phase(state: GameState, agents: Sequence[Agent]) -> None:
    """Draw this turn's lots from the front of the reserve, then auction them one by one."""
    count = min(state.game.auction_items_per_turn, len(state.reserve))
    lots = [state.reserve.pop(0) for _ in range(count)]
    for index, lot in enumerate(lots):
        _auction_lot(state, agents, index, lot)


def _auction_lot(state: GameState, agents: Sequence[Agent], index: int, lot: str) -> None:
    # Sealed: every seat bids before anything is resolved or revealed.
    bids: dict[int, list[str]] = {}
    for seat in range(state.num_seats):
        bid = _collect_bid(state, agents, seat, lot)
        if bid:
            bids[seat] = bid
    if not bids:
        state.reserve.append(lot)
        _announce(state, index, lot, None, [], {})
        return
    totals = {seat: math.fsum(state.values[i] for i in ids) for seat, ids in bids.items()}
    best = max(totals.values())
    # Totals equal up to float rounding (10 * 1.3 vs 13) count as ties.
    tied = sorted(s for s, total in totals.items() if math.isclose(total, best, rel_tol=1e-9))
    # A tie-break stream per (seed, turn, lot): independent of any other call history.
    rng = rng_for(state.world.seed, f"auction-tie:{state.turn}:{index}")
    winner = tied[0] if len(tied) == 1 else rng.choice(tied)
    for item_id in bids[winner]:
        state.inventories[winner].remove(item_id)
    state.reserve.extend(bids[winner])  # the winning bundle is recycled
    state.inventories[winner].append(lot)
    _announce(state, index, lot, winner, bids[winner], bids, total=best)


def _collect_bid(state: GameState, agents: Sequence[Agent], seat: int, lot: str) -> list[str]:
    """``seat``'s bid on ``lot`` as item ids; empty for a pass or an invalid bid."""
    action = _act(state, agents, seat, Phase.AUCTION_BID, None, auction_lot=lot_view(state, lot))
    problem = ownership_problem(state, seat, action.items)
    if problem is not None:
        state.log("invalid_bid", seat=seat, lot=lot, items=list(action.items), reason=problem)
        text = f"Your bid on {state.items[lot].name!r} was invalid and treated as a pass: {problem}"
        state.history[seat].append(Notice(turn=state.turn, text=text))
        return []
    return list(action.items)


def _announce(
    state: GameState,
    index: int,
    lot: str,
    winner: int | None,
    winning_bid: list[str],
    bids: dict[int, list[str]],
    total: float = 0.0,
) -> None:
    """Publish the result (who won, what they paid; never values) and log the full detail."""
    state.auction_results.append(
        AuctionResult(
            turn=state.turn,
            lot=item_ref(state, lot),
            winner=winner,
            winning_bid=[item_ref(state, i) for i in winning_bid],
        )
    )
    state.log(
        "auction",
        lot_index=index,
        lot=lot,
        winner=winner,
        winning_bid=list(winning_bid),
        winning_total=total,
        bids={str(seat): list(ids) for seat, ids in bids.items()},
    )


# --- §5.3 Trading ------------------------------------------------------------


def trade_order(turn: int, num_seats: int) -> list[int]:
    """Seat order rotated by turn number: turn 1 starts at seat 0, turn 2 at seat 1, ..."""
    start = (turn - 1) % num_seats
    return [(start + i) % num_seats for i in range(num_seats)]


def offer_problem(state: GameState, seat: int, offer: Offer) -> str | None:
    """Why ``seat`` cannot make ``offer`` right now, or None if it is executable.

    An id that does not exist, sits in the hidden reserve, or is held by a third seat gets the
    same answer, so the feedback reveals nothing about items the seat cannot see.
    """
    if not 0 <= offer.to < state.num_seats:
        return f"there is no seat {offer.to}"
    if offer.to == seat:
        return "you cannot trade with yourself"
    for side, owner in ((offer.give, seat), (offer.want, offer.to)):
        for item_id in side:
            if item_id not in state.inventories[owner]:
                return f"{item_id[:40]!r} is not currently held by the seat that would give it"
    return None


def trade_phase(state: GameState, agents: Sequence[Agent]) -> None:
    for rnd in range(1, state.game.trade_rounds_per_turn + 1):
        for seat in trade_order(state.turn, state.num_seats):
            _trade_turn(state, agents, seat, rnd)


def _act(state: GameState, agents: Sequence[Agent], seat: int, phase: Phase, rnd: int | None, **kw):
    """Ask ``seat`` to act; a malformed action is logged, reported to it, and becomes a pass.

    An agent that raises is logged as ``agent_error`` and also becomes a pass. Only
    ``Exception`` is caught, so KeyboardInterrupt and SystemExit still stop a run.
    """
    obs = build_observation(state, seat, phase, trade_round=rnd, **kw)
    try:
        raw = agents[seat].act(obs, phase)
    except Exception as e:
        state.log(
            "agent_error",
            round=rnd,
            seat=seat,
            phase=str(phase),
            error_type=type(e).__name__,
            message=str(e)[:ERROR_MESSAGE_CHARS],
        )
        return DEFAULTS[phase]
    try:
        return parse_action(phase, raw)
    except ActionError as e:
        state.log("invalid_action", round=rnd, seat=seat, phase=str(phase), error=str(e))
        text = f"Your {phase} action was invalid and treated as a pass: {e}"
        state.history[seat].append(Notice(turn=state.turn, round=rnd, text=text))
        return DEFAULTS[phase]


def _trade_turn(state: GameState, agents: Sequence[Agent], seat: int, rnd: int) -> None:
    offer = _act(state, agents, seat, Phase.TRADE_OFFER, rnd).offer
    if offer is None:
        state.log("pass", round=rnd, seat=seat)
        return
    view = OfferView(
        turn=state.turn,
        round=rnd,
        from_seat=seat,
        to_seat=offer.to,
        give=[visible_item_ref(state, i, (seat, offer.to)) for i in offer.give],
        want=[visible_item_ref(state, i, (seat, offer.to)) for i in offer.want],
        message=offer.message,
    )
    # Offers resolve one at a time and execute immediately on acceptance, so this check runs
    # against the inventories at execution time (e.g. items traded away earlier this round).
    problem = offer_problem(state, seat, offer)
    if problem is not None:
        _record(state, OfferRecord(**view.model_dump(), outcome="invalid", reason=problem))
        return
    response = _act(state, agents, offer.to, Phase.TRADE_RESPONSE, rnd, pending_offer=view)
    if response.accept:
        _transfer(state, seat, offer)
        state.ticker.append(
            TradeRecord(
                turn=state.turn,
                round=rnd,
                from_seat=seat,
                to_seat=offer.to,
                gave=view.give,
                got=view.want,
            )
        )
    outcome = "accepted" if response.accept else "rejected"
    _record(state, OfferRecord(**view.model_dump(), outcome=outcome, reply=response.reply))


def _transfer(state: GameState, seat: int, offer: Offer) -> None:
    mine, theirs = state.inventories[seat], state.inventories[offer.to]
    for item_id in offer.give:
        mine.remove(item_id)
        theirs.append(item_id)
    for item_id in offer.want:
        theirs.remove(item_id)
        mine.append(item_id)


def _record(state: GameState, record: OfferRecord) -> None:
    """Log a resolved offer and add it to the private history of the seats that saw it."""
    state.log("offer", **record.model_dump(exclude={"kind", "turn"}))
    state.history[record.from_seat].append(record)
    if record.outcome != "invalid":
        state.history[record.to_seat].append(record)


# --- §5.4 Crafting ----------------------------------------------------------

CRAFT_FAILED_NOTICE = "Your craft could not be completed this turn; your items were kept."


def craft_phase(state: GameState, agents: Sequence[Agent], appraiser: Appraiser) -> None:
    """Every seat may craft once. All seats decide first, on the same public state; the
    crafts then resolve in seat order (each touches only its own seat's items)."""
    proposals = [_collect_craft(state, agents, seat) for seat in range(state.num_seats)]
    for seat, proposal in enumerate(proposals):
        if proposal is not None:
            _craft(state, seat, proposal, appraiser)


def _collect_craft(state: GameState, agents: Sequence[Agent], seat: int) -> CraftProposal | None:
    proposal = _act(state, agents, seat, Phase.CRAFT, None).craft
    if proposal is None:
        return None
    problem = ownership_problem(state, seat, proposal.items)
    if problem is not None:
        state.log("invalid_craft", seat=seat, items=list(proposal.items), reason=problem)
        text = f"Your craft was invalid and treated as a pass: {problem}"
        state.history[seat].append(Notice(turn=state.turn, text=text))
        return None
    return proposal


def _craft(state: GameState, seat: int, proposal: CraftProposal, appraiser: Appraiser) -> None:
    """Appraise, cap at ``craft_value_cap`` x the inputs' current values, destroy the inputs
    and give ``seat`` the new item. A failed appraisal keeps the inputs and mints nothing."""
    inputs = list(proposal.items)
    try:
        appraisal = appraiser.appraise(proposal, [own_item(state, i) for i in inputs], seat)
        if appraisal.category not in CATEGORIES:
            raise AppraisalError(f"unknown category {appraisal.category[:40]!r}")
        if not (math.isfinite(appraisal.value) and appraisal.value > 0):
            raise AppraisalError(f"value must be a positive number, got {appraisal.value!r}")
    except AppraisalError as e:
        state.log("craft_failed", seat=seat, items=inputs, reason=str(e)[:ERROR_MESSAGE_CHARS])
        state.history[seat].append(Notice(turn=state.turn, text=CRAFT_FAILED_NOTICE))
        return
    input_value = math.fsum(state.values[i] for i in inputs)
    cap = state.game.craft_value_cap * input_value
    value = min(appraisal.value, cap)
    item = Item(
        id=f"crafted-t{state.turn}-s{seat}",  # unique: at most one craft per seat per turn
        catalog_id=f"crafted-t{state.turn}-s{seat}",
        name=appraisal.name,
        category=appraisal.category,
        base_value=value,
        description=appraisal.description,
        crafted=True,
        crafted_by=seat,
        lineage=tuple(inputs),
    )
    if item.id in state.items:
        raise RuntimeError(f"item id {item.id!r} already exists")
    for item_id in inputs:
        state.inventories[seat].remove(item_id)  # destroyed: kept in ``items`` for lineage
    state.items[item.id] = item
    state.values[item.id] = value
    state.inventories[seat].append(item.id)
    state.log(
        "craft",
        seat=seat,
        items=inputs,
        item=item.id,
        name=item.name,
        category=item.category,
        description=item.description,
        proposed_name=proposal.name,
        proposed_description=proposal.description,
        panel_median=appraisal.value,
        scores=dict(appraisal.scores),
        dropped=dict(appraisal.dropped),
        input_value=input_value,
        cap=cap,
        capped=appraisal.value > cap,
        value=value,
    )
    names = ", ".join(state.items[i].name for i in inputs)
    text = (
        f"You crafted {item.name!r} (id {item.id!r}, category {item.category}) from {names}. "
        f"Its description: {item.description}"
    )
    state.history[seat].append(Notice(turn=state.turn, text=text))


# --- Turn loop ---------------------------------------------------------------


def run_turn(state: GameState, agents: Sequence[Agent], appraiser: Appraiser | None = None) -> None:
    """One turn. Without an ``appraiser`` the crafting phase is skipped entirely."""
    state.turn += 1
    state.log("turn_start")
    news_phase(state)
    auction_phase(state, agents)
    trade_phase(state, agents)
    if appraiser is not None:
        craft_phase(state, agents, appraiser)


def run_game(
    world: World,
    game: GameSettings,
    agents: Sequence[Agent],
    appraiser: Appraiser | None = None,
) -> GameState:
    """Play a full game. §5.5 end-of-game scoring runs on the returned state.

    ``appraiser`` values crafts (``paperclip.judges.LLMAppraiser`` in real runs); without
    one, no seat is asked to craft.
    """
    if len(agents) != len(world.inventories):
        raise ValueError(f"need {len(world.inventories)} agents, got {len(agents)}")
    state = new_game(world, game)
    while state.turn < game.turns:
        run_turn(state, agents, appraiser)
    return state
