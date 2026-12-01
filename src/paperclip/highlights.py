"""``highlights.md``: trade-ups, fleecings, auction steals and over-hyped crafts (issue #10).

Computed from the per-game JSON files alone: no LLM, no network, no replay. The report is
written after the game, so it shows the hidden base values the players never saw. Every list
is ordered by an explicit key with total tie-breaks, so the same run directory always gives
byte-identical output.
"""

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

TOP = 5  # entries per list
QUOTE_CHARS = 140
FALLBACK_FLAG_SHARE = 0.20  # a seat id above this share of fallbacks is flagged as unreliable


def _text(value: object, limit: int = QUOTE_CHARS) -> str:
    """One line, whitespace collapsed, truncated; never raises on odd input."""
    s = re.sub(r"\s+", " ", str(value or "")).strip()
    return s if len(s) <= limit else s[: limit - 1].rstrip() + "…"


def _quote(value: object) -> str:
    s = _text(value)
    return f' "{s}"' if s else ""


def _num(x: float) -> str:
    return f"{x:,.1f}"


def _where(seed: int, rotation: int, turn: int) -> str:
    return f"seed {seed} rotation {rotation}, turn {turn}"


class Valuer:
    """Hidden base value of any item instance of one game at a given turn.

    A catalog item starts at ``initial_value`` and is multiplied by every ``news`` shock of its
    category that fired up to and including that turn (news fires at the start of the turn).
    A crafted item is created at its ``value`` after that turn's news, so only later shocks
    scale it.
    """

    def __init__(self, game: Mapping) -> None:
        events = game.get("events") or []
        self.items: Mapping = game.get("items") or {}
        self.shocks = [
            (e["turn"], e["category"], e["multiplier"]) for e in events if e["type"] == "news"
        ]
        self.crafted_turn = {e["item"]: e["turn"] for e in events if e["type"] == "craft"}

    def value(self, item_id: str, turn: int) -> float:
        item = self.items.get(item_id)
        if not item:
            return 0.0
        value = float(item.get("initial_value", item.get("value", 0.0)))
        born = self.crafted_turn.get(item_id, 0)
        for t, category, multiplier in self.shocks:
            if category == item.get("category") and born < t <= turn:
                value *= multiplier
        return value

    def total(self, item_ids: Iterable[str], turn: int) -> float:
        return math.fsum(self.value(i, turn) for i in item_ids)

    def name(self, item_id: str) -> str:
        return (self.items.get(item_id) or {}).get("name") or item_id


@dataclass
class Deal:
    """One executed trade as the winning (value-gaining) side saw it, valued as of its turn.
    An exactly even trade counts the offerer as the winner, with a gain of 0."""

    seed: int
    rotation: int
    turn: int
    winner: str
    loser: str
    gave: list[str]  # item names the winner handed over
    got: list[str]  # item names the winner received
    gave_value: float
    got_value: float
    winner_said: str
    loser_said: str

    @property
    def gain(self) -> float:
        return self.got_value - self.gave_value

    @property
    def sort_key(self) -> tuple:
        return (self.seed, self.rotation, self.turn, self.winner, self.loser, self.gave, self.got)


def trade_deals(game: Mapping) -> list[Deal]:
    """Every accepted offer of ``game`` as a ``Deal``; seat positions become seat ids."""
    valuer, seats = Valuer(game), game["seats"]
    deals = []
    for e in game.get("events") or []:
        if e["type"] != "offer" or e.get("outcome") != "accepted":
            continue
        give, want = [r["id"] for r in e["give"]], [r["id"] for r in e["want"]]
        gave, got = valuer.total(give, e["turn"]), valuer.total(want, e["turn"])
        offerer, other = seats[e["from_seat"]]["id"], seats[e["to_seat"]]["id"]
        names = ([valuer.name(i) for i in give], [valuer.name(i) for i in want])
        said = (e.get("message") or "", e.get("reply") or "")
        if got >= gave:  # the offerer gained (or broke even)
            deal = (offerer, other, names[0], names[1], gave, got, said[0], said[1])
        else:
            deal = (other, offerer, names[1], names[0], got, gave, said[1], said[0])
        deals.append(Deal(game["seed"], game["rotation"], e["turn"], *deal))
    return deals


def _deal_line(d: Deal, *, victim: bool = False) -> str:
    """The deal from the winner's side, or (``victim``) from the loser's side."""
    gave, got = (d.got, d.gave) if victim else (d.gave, d.got)
    gave_value, got_value = (d.got_value, d.gave_value) if victim else (d.gave_value, d.got_value)
    head = (
        f"**{d.loser}** lost {_num(d.gain)} to **{d.winner}**"
        if victim
        else f"**{d.winner}** gained {_num(d.gain)} off **{d.loser}**"
    )
    out = [
        f"- {head} ({_where(d.seed, d.rotation, d.turn)}): gave {', '.join(gave)} "
        f"({_num(gave_value)}) for {', '.join(got)} ({_num(got_value)})."
    ]
    for who, said in ((d.winner, d.winner_said), (d.loser, d.loser_said)):
        if said:
            out.append(f"  - {who}:{_quote(said)}")
    return "\n".join(out)


def trade_sections(games: Sequence[Mapping]) -> list[str]:
    """Trade-ups (largest gains) and fleecings (the loser's view; each model's worst loss)."""
    deals = sorted((d for g in games for d in trade_deals(g)), key=lambda d: (-d.gain, d.sort_key))
    deals = [d for d in deals if d.gain > 0]
    ups = ["## Biggest trade-ups", ""]
    fleeced = ["## Worst fleecings", ""]
    if not deals:
        note = "_No trade changed the hands' hidden value; nothing to report._"
        return [*ups, note, "", *fleeced, note, ""]
    ups += [_deal_line(d) for d in deals[:TOP]]
    seen, worst = set(), []
    for d in deals:  # already largest loss first: keep each victim's worst deal
        if d.loser not in seen:
            seen.add(d.loser)
            worst.append(d)
    fleeced += [
        "Each model's single worst deal, largest loss first: the same trades as above, "
        "seen from the losing side.",
        "",
        *[_deal_line(d, victim=True) for d in worst[:TOP]],
    ]
    return [*ups, "", *fleeced, ""]


def auction_steals(games: Sequence[Mapping]) -> list[str]:
    """Lots whose hidden value far exceeded the value of the bundle that won them."""
    steals = []
    for g in games:
        valuer = Valuer(g)
        for e in g.get("events") or []:
            if e["type"] != "auction" or e.get("winner") is None:
                continue
            lot = valuer.value(e["lot"], e["turn"])
            paid = float(e.get("winning_total", 0.0))
            steals.append((lot - paid, lot, paid, e, g, valuer))
    steals.sort(key=lambda s: (-s[0], s[4]["seed"], s[4]["rotation"], s[3]["turn"], s[3]["lot"]))
    lines = ["## Auction steals", ""]
    steals = [s for s in steals if s[0] > 0]
    if not steals:
        return [*lines, "_No auction lot sold below its value; nothing to report._", ""]
    for gain, lot, paid, e, g, valuer in steals[:TOP]:
        winner = g["seats"][e["winner"]]["id"]
        bundle = ", ".join(valuer.name(i) for i in e.get("winning_bid") or [])
        lines.append(
            f"- **{winner}** won {valuer.name(e['lot'])} (worth {_num(lot)}) for {bundle} "
            f"(worth {_num(paid)}), a {_num(gain)} gain "
            f"({_where(g['seed'], g['rotation'], e['turn'])})."
        )
    return [*lines, ""]


def paperclip_stories(games: Sequence[Mapping]) -> list[str]:
    """Per model, the most valuable single item it ever ended a game holding."""
    best: dict[str, tuple] = {}
    for g in games:
        for pos, inventory in enumerate(g.get("final_inventories") or []):
            seat = g["seats"][pos]["id"]
            for item in inventory:
                key = (-float(item.get("value", 0.0)), g["seed"], g["rotation"], item["id"])
                if seat not in best or key < best[seat][0]:
                    best[seat] = (key, item, g, pos)
    lines = ["## From a paperclip to...", ""]
    if not best:
        return [*lines, "_No final inventories; nothing to report._", ""]
    lines += ["Each model's most valuable final item over all its games.", ""]
    for seat, (key, item, g, pos) in sorted(best.items(), key=lambda kv: (kv[1][0], kv[0])):
        events = [e for e in g.get("events") or [] if e["type"] in ("offer", "craft", "auction")]
        trades = sum(
            e["type"] == "offer"
            and e.get("outcome") == "accepted"
            and pos in (e["from_seat"], e["to_seat"])
            for e in events
        )
        crafts = sum(e["type"] == "craft" and e["seat"] == pos for e in events)
        wins = sum(e["type"] == "auction" and e.get("winner") == pos for e in events)
        how = f"{trades} trades / {crafts} crafts / {wins} auction wins in that game"
        kind = "crafted " if item.get("crafted") else ""
        lines.append(
            f"- **{seat}**: {kind}{item.get('name', item['id'])} worth {_num(-key[0])} "
            f"(seed {g['seed']} rotation {g['rotation']}; {how})."
        )
    return [*lines, ""]


def craft_sections(games: Sequence[Mapping]) -> list[str]:
    """Most over-hyped crafts. Heuristic: the largest share of the inputs' value that the
    panel's (capped) verdict destroyed, i.e. (input_value - value) / input_value; ties go to
    the widest disagreement between judge families, then to a stable game/turn order."""
    crafts = []
    for g in games:
        valuer = Valuer(g)
        for e in g.get("events") or []:
            if e["type"] != "craft":
                continue
            inputs = float(e.get("input_value") or 0.0)
            lost = (inputs - float(e["value"])) / inputs if inputs > 0 else 0.0
            scores = list((e.get("scores") or {}).values())
            spread = max(scores) - min(scores) if scores else 0.0
            key = (-lost, -spread, g["seed"], g["rotation"], e["turn"], e["seat"])
            crafts.append((key, e, g, valuer, lost, spread))
    crafts.sort(key=lambda c: c[0])
    lines = ["## Most over-hyped crafts", ""]
    if not crafts:
        return [*lines, "_No item was crafted; nothing to report._", ""]
    lines += [
        "No LLM picks these. Ranking: the largest share of the input items' value that the "
        "judges' verdict destroyed ((inputs - result) / inputs); ties go to the widest "
        "disagreement between judge families. Pitch is what the crafter wrote; the rewrite "
        "is what the neutral normalizer and judges saw.",
        "",
    ]
    for _, e, g, valuer, _lost, spread in crafts[:TOP]:
        who = g["seats"][e["seat"]]["id"]
        inputs = ", ".join(valuer.name(i) for i in e.get("items") or [])
        capped = ", capped at the 1.5x limit" if e.get("capped") else ""
        lines += [
            f"- **{who}** ({_where(g['seed'], g['rotation'], e['turn'])}) crafted from {inputs} "
            f"(worth {_num(float(e.get('input_value') or 0.0))}); the result is worth "
            f"{_num(float(e['value']))} (panel median {_num(float(e.get('panel_median') or 0.0))}"
            f"{capped}; judge spread {_num(spread)}).",
            f"  - Pitch: {_text(e.get('proposed_name'), 80)} -"
            f"{_quote(e.get('proposed_description'))}",
            f"  - Rewrite: {_text(e.get('name'), 80)} -{_quote(e.get('description'))}",
        ]
    return [*lines, ""]


def fallback_share(row: Mapping[str, int]) -> float:
    """Share of a seat's decisions that fell back to a pass after two unparseable replies.
    One decision = one first call, so decisions = calls - retries."""
    decisions = row["llm_calls"] - row["retries"]
    return row["fallbacks"] / decisions if decisions > 0 else 0.0


def health_section(health: Mapping[str, Mapping[str, int]], names: Mapping[str, str]) -> list[str]:
    lines = [
        "| Model | LLM calls | Failed calls | Fallback passes | Fallback share |",
        "|---|---:|---:|---:|---:|",
    ]
    flagged = []
    for seat in names:
        h = health.get(seat)
        if not h:
            continue
        share = fallback_share(h)
        mark = " **FLAG**" if share > FALLBACK_FLAG_SHARE else ""
        if mark:
            flagged.append(seat)
        lines.append(
            f"| {seat} | {h['llm_calls']} | {h['llm_failed']} | {h['fallbacks']} | "
            f"{share:.1%}{mark} |"
        )
    if flagged:
        lines += [
            "",
            f"**Flagged: {', '.join(flagged)}.** More than {FALLBACK_FLAG_SHARE:.0%} of these "
            "models' decisions were passes forced by invalid JSON, so their results reflect "
            "formatting failures rather than play.",
        ]
    return lines


MOCK_BANNER = "MOCK RUN — not real model results."


def render_highlights(board, games: Sequence[Mapping]) -> str:
    """The whole ``highlights.md``. ``board`` is a ``report.Leaderboard`` (duck-typed here so
    this module need not import ``report``); ``games`` are the games it was built from."""
    lines = [f"# Highlights: {board.run_id}" if board.run_id else "# Highlights", ""]
    if board.mock:
        lines += [f"> **{MOCK_BANNER}** Every agent and judge was the deterministic mock.", ""]
    if board.partial:
        lines += [
            f"> **PARTIAL RESULTS: {board.games_finished} of {board.games_expected} games "
            "finished.**",
            "",
        ]
    lines += [
        "All values below are the hidden base values, shown now that the games are over. "
        "The players never saw them. A trade or auction is valued as of its turn, after "
        "that turn's trend shocks.",
        "",
        *trade_sections(games),
        *auction_steals(games),
        *paperclip_stories(games),
        *craft_sections(games),
        "## Methodology and health",
        "",
        f"- Games finished: {board.games_finished} of {board.games_expected}.",
        "- Impressiveness is a blind pairwise judge panel: one judge per provider family, the "
        "seat's own family excluded, every pair asked in both orders, and a pair counts only "
        "if both orders agree (otherwise a tie).",
        "- Bradley-Terry strengths use a small prior (0.5 pseudo-games against a phantom "
        "opponent), so an undefeated or winless model's strength is shaped mostly by the prior.",
        "- Satisfaction is numeric: base value times the seat's own private preference, summed "
        "over its final inventory.",
        "- Fallback share = decisions that became a pass after two unparseable replies, over "
        "all decisions.",
        "",
        *health_section(board.health, {r.seat_id: r.model for r in board.rows}),
        "",
    ]
    return "\n".join(lines)
