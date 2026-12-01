"""End-of-game scoring (CLAUDE.md §1, §5.5, §7). Pure: no LLM, no network, no randomness.

- ``satisfaction``: the numeric leaderboard. Sum over a seat's final inventory of
  ``current base value x that seat's own preference multiplier for the item's category``.
- ``win_rates`` and ``bradley_terry``: the impressiveness leaderboard, from plain pairwise
  outcomes (``Outcome``). Both take any hashable player key (a seat position, a model id), so
  the tournament can pool outcomes across games before calling them.
- ``GameScores``: everything one game produces, JSON-serialisable via ``to_dict``.
"""

import math
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import NamedTuple

from paperclip.engine import GameState

BT_PRIOR = 0.5  # pseudo-games (one half-win each way) against a strength-1 phantom opponent
BT_TOLERANCE = 1e-12
BT_MAX_ITERATIONS = 10_000


# --- satisfaction ---------------------------------------------------------------


def satisfaction(state: GameState) -> list[float]:
    """Per seat: sum of current base value x the seat's own category preference (§1, §5.5).

    Values are the post-trend ``state.values``; crafted items count at their capped value.
    An empty inventory scores 0.
    """
    return [
        math.fsum(
            state.values[i] * state.world.preferences[seat][state.items[i].category] for i in inv
        )
        for seat, inv in enumerate(state.inventories)
    ]


# --- pairwise outcomes: win rate and Bradley-Terry --------------------------------


class Outcome(NamedTuple):
    """One pairwise comparison. ``score`` is ``a``'s share: 1 win, 0.5 tie, 0 loss."""

    a: Hashable
    b: Hashable
    score: float


def win_rates(
    outcomes: Iterable[Outcome], players: Iterable[Hashable] | None = None
) -> dict[Hashable, float]:
    """(wins + 0.5 x ties) / comparisons played, per player.

    In one game every seat meets each of its 7 opponents once, so the denominator is the
    number of opponents; pooled outcomes divide by comparisons played. A player with no
    comparisons gets 0.5.
    """
    points: dict[Hashable, float] = {p: 0.0 for p in players or ()}
    played: dict[Hashable, int] = dict.fromkeys(points, 0)
    for a, b, score in outcomes:
        for player, share in ((a, score), (b, 1 - score)):
            points[player] = points.get(player, 0.0) + share
            played[player] = played.get(player, 0) + 1
    return {p: (points[p] / played[p] if played[p] else 0.5) for p in points}


def bradley_terry(
    outcomes: Iterable[Outcome], players: Iterable[Hashable] | None = None
) -> dict[Hashable, float]:
    """Bradley-Terry strengths by the standard MM iteration, normalised to geometric mean 1
    (mean log-strength 0). A tie counts as half a win each way.

    Every player also plays ``BT_PRIOR`` pseudo-games, half won and half lost, against a
    phantom opponent of strength 1. That keeps undefeated, winless and disconnected players
    finite and makes the fit unique. Deterministic: players are processed in first-seen order.
    """
    wins: dict[Hashable, float] = {p: BT_PRIOR / 2 for p in players or ()}
    games: dict[tuple[Hashable, Hashable], float] = {}
    for a, b, score in outcomes:
        for player, share in ((a, score), (b, 1 - score)):
            wins[player] = wins.get(player, BT_PRIOR / 2) + share
        games[(a, b)] = games.get((a, b), 0.0) + 1
    names = list(wins)
    strength = dict.fromkeys(names, 1.0)
    for _ in range(BT_MAX_ITERATIONS):
        denom = {p: BT_PRIOR / (strength[p] + 1.0) for p in names}
        for (a, b), n in games.items():
            share = n / (strength[a] + strength[b])
            denom[a] += share
            denom[b] += share
        updated = {p: wins[p] / denom[p] for p in names}
        change = max((abs(math.log(updated[p] / strength[p])) for p in names), default=0.0)
        strength = updated
        if change < BT_TOLERANCE:
            break
    if not names:
        return {}
    center = math.fsum(math.log(s) for s in strength.values()) / len(names)
    return {p: math.exp(math.log(s) - center) for p, s in strength.items()}


# --- one game's scores -----------------------------------------------------------


@dataclass
class PairResult:
    """The panel's verdict on seats ``a`` < ``b`` and the raw votes behind it (hidden log).

    ``score`` is seat ``a``'s share (1 / 0.5 / 0). ``votes`` maps judge family to +1 (voted
    for ``a``), -1 (for ``b``) or 0 (tie or dropped). ``answers`` maps family to the raw
    ``winner`` letters for [order 1 (``a`` shown as "A"), order 2 (``b`` shown as "A")];
    ``None`` where that call was dropped. ``dropped`` maps family to why. ``note`` is set when
    the pair was not judged at all.
    """

    a: int
    b: int
    score: float
    votes: dict[str, int] = field(default_factory=dict)
    answers: dict[str, list[str | None]] = field(default_factory=dict)
    dropped: dict[str, str] = field(default_factory=dict)
    note: str = ""


@dataclass
class GameScores:
    """Per seat position: satisfaction, impressiveness win rate, Bradley-Terry strength."""

    satisfaction: list[float]
    win_rate: list[float]
    bradley_terry: list[float]
    pairs: list[PairResult]

    @property
    def outcomes(self) -> list[Outcome]:
        """The pairwise outcomes, ready to pool across games."""
        return [Outcome(p.a, p.b, p.score) for p in self.pairs]

    def to_dict(self) -> dict:
        return asdict(self)


def game_scores(state: GameState, pairs: Sequence[PairResult]) -> GameScores:
    """Combine the numeric satisfaction with the panel's pair results."""
    outcomes = [Outcome(p.a, p.b, p.score) for p in pairs]
    seats = range(state.num_seats)
    rates = win_rates(outcomes, seats)
    strengths = bradley_terry(outcomes, seats)
    return GameScores(
        satisfaction=satisfaction(state),
        win_rate=[rates[s] for s in seats],
        bradley_terry=[strengths[s] for s in seats],
        pairs=list(pairs),
    )
