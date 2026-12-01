"""Leaderboards from finished game files (CLAUDE.md §1, §2).

Everything here reads ``<run_dir>/games/*.json`` (and the optional ``manifest.json`` for the
expected game count and seat order), never the live run, so ``paperclip report`` can rebuild
the outputs without replaying anything. Both boards aggregate per seat id (the model entry in
the config's ``seats:``), not per seat position, since models rotate through positions.
"""

import csv
import io
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from paperclip.highlights import FALLBACK_FLAG_SHARE, fallback_share, render_highlights
from paperclip.scoring import Outcome, bradley_terry, win_rates

GAMES_DIR = "games"
MANIFEST = "manifest.json"
LEADERBOARD_MD = "leaderboard.md"
LEADERBOARD_CSV = "leaderboard.csv"
HIGHLIGHTS_MD = "highlights.md"
RANK_CHART = "leaderboard_ranks.png"
MOCK_BANNER = "MOCK RUN — not real model results."


class ReportError(Exception):
    """The run directory cannot be reported on (shown without a traceback)."""


@dataclass
class SeatRow:
    """One seat id's aggregate over every finished game it played. ``None`` = no games."""

    seat_id: str
    family: str
    model: str
    games: int
    mean_satisfaction: float | None
    mean_satisfaction_rank: float | None
    win_rate: float | None
    bradley_terry: float | None
    mean_impressiveness_rank: float | None
    llm_errors: int
    agent_errors: int
    fallbacks: int


@dataclass
class Leaderboard:
    run_id: str
    rows: list[SeatRow]  # in config seat order
    games_finished: int
    games_expected: int
    agent_errors: int
    llm_errors: int
    dropped_judge_votes: int
    seats_with_failures: list[str]
    warnings: list[str] = field(default_factory=list)  # files skipped or ignored
    mock: bool = False  # played on the mock provider, not real models
    # Per seat id: llm_calls, llm_failed, retries, fallbacks, llm_errors, agent_errors.
    health: dict[str, dict[str, int]] = field(default_factory=dict)
    # {"satisfaction" | "impressiveness": {seat id: per-game ranks}}, for the rank chart.
    rank_samples: dict[str, dict[str, list[float]]] = field(default_factory=dict)

    @property
    def partial(self) -> bool:
        return self.games_finished < self.games_expected

    @property
    def unreliable(self) -> list[str]:
        """Seat ids whose fallback share is above ``FALLBACK_FLAG_SHARE``, in seat order."""
        return [i for i, h in self.health.items() if fallback_share(h) > FALLBACK_FLAG_SHARE]


GAME_KEYS = ("seed", "rotation", "seats", "scores", "health")


def game_key(game: Mapping) -> str:
    return f"{game['seed']}_{game['rotation']}"


def load_games(run_dir: Path) -> tuple[list[dict], list[str]]:
    """Every game record in ``run_dir/games`` ordered by (seed, rotation), and one warning
    per ``*.json`` file skipped because it is unreadable or not a game record."""
    games, warnings = [], []
    for path in sorted((Path(run_dir) / GAMES_DIR).glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            warnings.append(f"skipped unreadable file {path}: {type(e).__name__}")
            continue
        if not (isinstance(data, dict) and all(k in data for k in GAME_KEYS)):
            warnings.append(f"skipped {path}: not a game record")
            continue
        if path.name != f"{game_key(data)}.json":  # e.g. a copy saved under another name
            warnings.append(f"skipped {path}: file name does not match its seed/rotation")
            continue
        games.append(data)
    return sorted(games, key=lambda g: (g["seed"], g["rotation"])), warnings


def load_manifest(run_dir: Path) -> dict | None:
    path = Path(run_dir) / MANIFEST
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def ranks(values: Sequence[float]) -> list[float]:
    """Rank 1 = highest value; tied values share the mean of the places they span."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    out = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for k in range(start, end + 1):
            out[order[k]] = (start + end) / 2 + 1
        start = end + 1
    return out


def _mean(xs: Sequence[float]) -> float | None:
    return math.fsum(xs) / len(xs) if xs else None


def expected_games(
    games: Sequence[Mapping], manifest: Mapping | None
) -> tuple[list[Mapping], list[str]]:
    """The games a manifest expects (all of them without one), and a warning for any ignored."""
    if not (manifest and "games" in manifest):
        return list(games), []
    expected_keys = set(manifest["games"])
    ignored = [game_key(g) for g in games if game_key(g) not in expected_keys]
    warnings = []
    if ignored:
        shown = ", ".join(ignored[:8]) + (", ..." if len(ignored) > 8 else "")
        warnings.append(
            f"ignored {len(ignored)} game file(s) not in this run's current config: {shown}"
        )
    return [g for g in games if game_key(g) in expected_keys], warnings


def aggregate(games: Sequence[Mapping], manifest: Mapping | None = None) -> Leaderboard:
    """Per seat id: mean satisfaction and mean per-game satisfaction rank; impressiveness win
    rate and Bradley-Terry strength fitted on pairwise outcomes pooled over all games, plus
    the mean per-game impressiveness (win-rate) rank.

    With a manifest, only the games it expects count: files left from seeds or rotations the
    current config no longer has are ignored, with a warning."""
    games, warnings = expected_games(games, manifest)
    seats: dict[str, dict] = {}  # seat id -> {family, model}, config order first
    for s in (manifest or {}).get("seats", []):
        seats[s["id"]] = s
    for g in games:
        for s in g["seats"]:
            seats.setdefault(s["id"], s)
    sat: dict[str, list[float]] = {i: [] for i in seats}
    sat_rank: dict[str, list[float]] = {i: [] for i in seats}
    imp_rank: dict[str, list[float]] = {i: [] for i in seats}
    health = {
        i: dict.fromkeys(
            ("llm_calls", "llm_failed", "retries", "fallbacks", "llm_errors", "agent_errors"), 0
        )
        for i in seats
    }
    outcomes: list[Outcome] = []
    dropped = 0
    for g in games:
        ids = [s["id"] for s in g["seats"]]
        scores = g["scores"]
        satisfaction = scores["satisfaction"]
        for seat_id, s, r in zip(ids, satisfaction, ranks(satisfaction), strict=True):
            sat[seat_id].append(s)
            sat_rank[seat_id].append(r)
        for seat_id, r in zip(ids, ranks(scores["win_rate"]), strict=True):
            imp_rank[seat_id].append(r)
        outcomes += [Outcome(ids[p["a"]], ids[p["b"]], p["score"]) for p in scores["pairs"]]
        for h in g["health"]["seats"]:
            row = health[h["id"]]
            for k in row:
                row[k] += h.get("agent_error" if k == "agent_errors" else k, 0)
        dropped += g["health"]["dropped_judge_votes"]
    played = [i for i in seats if sat[i]]
    rates = win_rates(outcomes, played)
    strengths = bradley_terry(outcomes, played)
    rows = [
        SeatRow(
            seat_id=i,
            family=info["family"],
            model=info["model"],
            games=len(sat[i]),
            mean_satisfaction=_mean(sat[i]),
            mean_satisfaction_rank=_mean(sat_rank[i]),
            win_rate=rates.get(i),
            bradley_terry=strengths.get(i),
            mean_impressiveness_rank=_mean(imp_rank[i]),
            llm_errors=health[i]["llm_errors"],
            agent_errors=health[i]["agent_errors"],
            fallbacks=health[i]["fallbacks"],
        )
        for i, info in seats.items()
    ]
    expected = len((manifest or {}).get("games", [])) or len(games)
    return Leaderboard(
        run_id=(manifest or {}).get("run_id", ""),
        mock=bool((manifest or {}).get("mock")) or any(g.get("mock") for g in games),
        rows=rows,
        games_finished=len(games),
        games_expected=max(expected, len(games)),
        agent_errors=sum(h["agent_errors"] for h in health.values()),
        llm_errors=sum(h["llm_errors"] for h in health.values()),
        dropped_judge_votes=dropped,
        seats_with_failures=[
            i for i, h in health.items() if h["agent_errors"] or h["llm_errors"] or h["llm_failed"]
        ],
        warnings=warnings,
        health=health,
        rank_samples={"satisfaction": sat_rank, "impressiveness": imp_rank},
    )


def _sorted(rows: Sequence[SeatRow], *keys: str) -> list[SeatRow]:
    """Best first by ``keys`` (higher is better); seats without games last, then by id."""

    def key(r: SeatRow):
        vals = [getattr(r, k) for k in keys]
        return (any(v is None for v in vals), [-(v or 0.0) for v in vals], r.seat_id)

    return sorted(rows, key=key)


def _fmt(value: float | None, spec: str) -> str:
    return "–" if value is None else format(value, spec)


def render_markdown(board: Leaderboard) -> str:
    title = f"# Leaderboard: {board.run_id}" if board.run_id else "# Leaderboard"
    lines = [title, ""]
    if board.mock:
        lines += [
            f"> **{MOCK_BANNER}** Every agent and judge was the deterministic mock provider; "
            "these numbers say nothing about the models named below.",
            "",
        ]
    if board.partial:
        lines += [
            f"> **PARTIAL RESULTS: {board.games_finished} of {board.games_expected} games "
            "finished.** Seat rotations are incomplete, so starting-hand luck has not cancelled "
            "out.",
            "",
        ]
    lines += [
        "## Satisfaction",
        "",
        "Value of the final inventory by the seat's own private preferences, averaged over "
        "games. Rank 1 = best in a game.",
        "",
        "| # | Seat | Model | Games | Mean satisfaction | Mean rank |",
        "|---:|---|---|---:|---:|---:|",
    ]
    for n, r in enumerate(_sorted(board.rows, "mean_satisfaction"), 1):
        lines.append(
            f"| {n} | {r.seat_id} | `{r.model}` | {r.games} | "
            f"{_fmt(r.mean_satisfaction, '.2f')} | {_fmt(r.mean_satisfaction_rank, '.2f')} |"
        )
    lines += [
        "",
        "## Impressiveness",
        "",
        "Blind pairwise judge panel (leave-one-out). Win rate and Bradley–Terry strength are "
        "fitted on outcomes pooled over all games; mean rank is the per-game win-rate rank.",
        "",
        "| # | Seat | Model | Games | Win rate | Bradley–Terry | Mean rank |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for n, r in enumerate(_sorted(board.rows, "win_rate", "bradley_terry"), 1):
        lines.append(
            f"| {n} | {r.seat_id} | `{r.model}` | {r.games} | {_fmt(r.win_rate, '.3f')} | "
            f"{_fmt(r.bradley_terry, '.3f')} | {_fmt(r.mean_impressiveness_rank, '.2f')} |"
        )
    status = " (partial)" if board.partial else ""
    failing = ", ".join(board.seats_with_failures) or "none"
    lines += [
        "",
        "---",
        "",
        f"Games finished: {board.games_finished} / {board.games_expected}{status}.  ",
        f"Health: {board.agent_errors} agent errors, {board.llm_errors} LLM errors, "
        f"{board.dropped_judge_votes} dropped judge votes; seats with failures: {failing}.",
    ]
    if board.unreliable:
        shares = ", ".join(f"{i} {fallback_share(board.health[i]):.0%}" for i in board.unreliable)
        lines += [
            "",
            f"**Unreliable: {shares} of decisions fell back to a pass on invalid JSON "
            f"(flagged above {FALLBACK_FLAG_SHARE:.0%}); those results reflect formatting "
            "failures rather than play.**",
        ]
    lines.append("")
    return "\n".join(lines)


def _cell(value: object) -> object:
    if value is None:
        return ""
    return round(value, 6) if isinstance(value, float) else value


def render_csv(board: Leaderboard) -> str:
    buf = io.StringIO()
    names = list(SeatRow.__dataclass_fields__)
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(names)
    for row in board.rows:
        d = asdict(row)
        writer.writerow([_cell(d[k]) for k in names])
    return buf.getvalue()


def write_leaderboards(run_dir: str | Path) -> Leaderboard:
    """(Re)write ``leaderboard.md`` and ``leaderboard.csv`` in ``run_dir``."""
    run_dir = Path(run_dir)
    games, warnings = load_games(run_dir)
    board = aggregate(games, load_manifest(run_dir))
    board.warnings = warnings + board.warnings
    if not board.run_id:
        board.run_id = run_dir.name
    (run_dir / LEADERBOARD_MD).write_text(render_markdown(board), encoding="utf-8")
    (run_dir / LEADERBOARD_CSV).write_text(render_csv(board), encoding="utf-8")
    return board


def build_report(run_dir: str | Path) -> Leaderboard:
    """Entry point for ``paperclip report``: everything derived from the game files.

    Writes the two leaderboards, the rank chart PNG and ``highlights.md``.
    """
    run_dir = Path(run_dir)
    if not (run_dir / GAMES_DIR).is_dir():
        raise ReportError(f"{run_dir} has no {GAMES_DIR}/ directory; is it a run directory?")
    games, warnings = load_games(run_dir)
    if not games:
        raise ReportError("; ".join([f"no finished games in {run_dir / GAMES_DIR}", *warnings]))
    board = write_leaderboards(run_dir)
    write_rank_chart(board, run_dir / RANK_CHART)
    counted, _ = expected_games(games, load_manifest(run_dir))
    (run_dir / HIGHLIGHTS_MD).write_text(render_highlights(board, counted), encoding="utf-8")
    return board


def write_rank_chart(board: Leaderboard, path: Path) -> None:
    """The two-panel mean-rank chart (imports matplotlib only here)."""
    from paperclip.charts import draw_rank_chart, rank_stats

    families = {r.seat_id: r.family for r in board.rows}
    panels = [
        (title, rank_stats(board.rank_samples[key], families))
        for title, key in (("Satisfaction", "satisfaction"), ("Impressiveness", "impressiveness"))
    ]
    draw_rank_chart(
        panels,
        path,
        games_finished=board.games_finished,
        games_expected=board.games_expected,
        mock=board.mock,
        run_id=board.run_id,
    )
