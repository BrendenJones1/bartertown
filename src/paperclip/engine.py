"""Pure, deterministic game engine (CLAUDE.md §5, §8).

NO network, NO LLM imports. Agents are injected and only ever see ``Observation`` objects
built by ``paperclip.observation``. The engine itself draws no randomness.

A game is a ``GameState`` advanced by ``run_turn``; each turn runs the phase functions in
CLAUDE.md §5 order. Implemented here: §5.1 news, §5.3 trading. The auction (§5.2),
crafting (§5.4) and end-of-game scoring (§5.5) plug into the marked places.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

from paperclip.actions import DEFAULTS, ActionError, Offer, Phase, parse_action
from paperclip.agents.base import Agent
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
)
from paperclip.world import Item, World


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


# --- §5.3 Trading ------------------------------------------------------------


def trade_order(turn: int, num_seats: int) -> list[int]:
    """Seat order rotated by turn number: turn 1 starts at seat 0, turn 2 at seat 1, ..."""
    start = (turn - 1) % num_seats
    return [(start + i) % num_seats for i in range(num_seats)]


def offer_problem(state: GameState, seat: int, offer: Offer) -> str | None:
    """Why ``seat`` cannot make ``offer`` right now, or None if it is executable."""
    if not 0 <= offer.to < state.num_seats:
        return f"there is no seat {offer.to}"
    if offer.to == seat:
        return "you cannot trade with yourself"
    for side, owner in ((offer.give, seat), (offer.want, offer.to)):
        for item_id in side:
            if item_id not in state.items:
                return f"unknown item {item_id!r}"
            if item_id not in state.inventories[owner]:
                who = "you do" if owner == seat else f"seat {owner} does"
                return f"{who} not own {item_id!r}"
    return None


def trade_phase(state: GameState, agents: Sequence[Agent]) -> None:
    for rnd in range(1, state.game.trade_rounds_per_turn + 1):
        for seat in trade_order(state.turn, state.num_seats):
            _trade_turn(state, agents, seat, rnd)


def _act(state: GameState, agents: Sequence[Agent], seat: int, phase: Phase, rnd: int, **kw):
    """Ask ``seat`` to act; a malformed action is logged, reported to it, and becomes a pass."""
    obs = build_observation(state, seat, phase, trade_round=rnd, **kw)
    raw = agents[seat].act(obs, phase)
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
        give=[item_ref(state, i) for i in offer.give],
        want=[item_ref(state, i) for i in offer.want],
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


# --- Turn loop ---------------------------------------------------------------


def run_turn(state: GameState, agents: Sequence[Agent]) -> None:
    state.turn += 1
    state.log("turn_start")
    news_phase(state)
    # §5.2 auction phase goes here.
    trade_phase(state, agents)
    # §5.4 crafting phase goes here.


def run_game(world: World, game: GameSettings, agents: Sequence[Agent]) -> GameState:
    """Play a full game. §5.5 end-of-game scoring runs on the returned state."""
    if len(agents) != len(world.inventories):
        raise ValueError(f"need {len(world.inventories)} agents, got {len(agents)}")
    state = new_game(world, game)
    while state.turn < game.turns:
        run_turn(state, agents)
    return state
