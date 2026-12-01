"""The leaderboard chart: mean per-game rank with a 95% confidence interval per model.

Pure statistics plus one drawing function. ``matplotlib`` is imported inside ``draw_rank_chart``
only, so importing this module (or ``paperclip.report``) never loads it.
"""

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

# Two-sided 95% Student-t critical values, df = 1..30.
T95 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)  # fmt: skip
Z95 = 1.959964

# Okabe-Ito (colour-blind safe); one fixed colour per provider family across both panels.
FAMILY_COLORS = {
    "anthropic": "#D55E00",
    "openai": "#009E73",
    "google": "#0072B2",
    "xai": "#CC79A7",
    "deepseek": "#E69F00",
}
OTHER_COLORS = ("#56B4E9", "#F0E442", "#999999")
DPI, SIZE = 150, (12.0, 6.0)


def t_critical(df: int) -> float:
    """Two-sided 95% t value: exact table to df 30, then the Cornish-Fisher expansion."""
    if df <= len(T95):
        return T95[df - 1]
    z = Z95
    return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)


@dataclass(frozen=True)
class RankStat:
    seat_id: str
    family: str
    mean: float
    half_width: float | None  # 95% CI half-width; None with fewer than two games
    games: int


def rank_stat(seat_id: str, family: str, ranks: Sequence[float]) -> RankStat:
    """Mean of per-game ranks and the t-interval half-width over games."""
    n = len(ranks)
    half = t_critical(n - 1) * statistics.stdev(ranks) / math.sqrt(n) if n > 1 else None
    return RankStat(seat_id, family, math.fsum(ranks) / n, half, n)


def rank_stats(
    samples: Mapping[str, Sequence[float]], families: Mapping[str, str]
) -> list[RankStat]:
    """Best (lowest mean rank) first; seat ids without games are left out."""
    stats = [rank_stat(i, families.get(i, ""), r) for i, r in samples.items() if r]
    return sorted(stats, key=lambda s: (s.mean, s.seat_id))


def family_colors(families: Sequence[str]) -> dict[str, str]:
    colors, extra = {}, iter(OTHER_COLORS * 4)
    for f in sorted(set(families)):
        colors[f] = FAMILY_COLORS.get(f) or next(extra)
    return colors


def draw_rank_chart(
    panels: Sequence[tuple[str, Sequence[RankStat]]],
    path: Path,
    *,
    games_finished: int,
    games_expected: int,
    mock: bool = False,
    run_id: str = "",
) -> None:
    """Write a PNG with one panel per ``(title, stats)``: models best first, rank 1 at the
    right-hand edge, dots with 95% CI whiskers, coloured by provider family."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    colors = family_colors([s.family for _, stats in panels for s in stats])
    fig = Figure(figsize=SIZE, dpi=DPI)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.76, bottom=0.2, wspace=0.7)
    axes = fig.subplots(1, max(len(panels), 1), squeeze=False)[0]
    top = max([len(stats) for _, stats in panels] + [1])
    for ax, (title, stats) in zip(axes, panels, strict=False):
        for y, s in enumerate(stats):
            c = colors[s.family]
            ax.errorbar(
                s.mean, y, xerr=s.half_width, fmt="o", color=c, ecolor=c, markersize=8,
                elinewidth=2, capsize=4,
            )  # fmt: skip
        ax.set_yticks(range(len(stats)), [s.seat_id for s in stats], fontsize=11)
        ax.set_ylim(len(stats) - 0.5 if stats else 0.5, -0.5)  # best at the top
        ax.set_xlim(top + 0.5, 0.5)  # rank 1 on the right: further right = better
        ax.set_xticks(range(1, top + 1))
        ax.set_xlabel("Mean rank per game (1 = best)   <- worse | better ->", fontsize=11)
        ax.set_title(title, fontsize=14, fontweight="bold", loc="left")
        ax.grid(axis="x", color="#DDDDDD", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    partial = games_finished < games_expected
    games = f"{games_finished} of {games_expected} games (PARTIAL)" if partial else (
        f"{games_finished} games"
    )  # fmt: skip
    head = "Barter tournament: mean rank per game"
    fig.text(0.01, 0.95, head, fontsize=18, fontweight="bold", va="top")
    fig.text(
        0.01, 0.875, f"{run_id + ': ' if run_id else ''}{games}; whiskers = 95% CI over games",
        fontsize=11, color="#444444",
    )  # fmt: skip
    fig.legend(
        handles=[Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in colors.items()],
        loc="lower center", ncols=len(colors) or 1, frameon=False, fontsize=11, handletextpad=0.2,
        bbox_to_anchor=(0.5, 0.0),
    )  # fmt: skip
    if mock:
        fig.text(
            0.5, 0.5, "MOCK RUN\nnot real model results", fontsize=48, color="#B00020",
            alpha=0.12, ha="center", va="center", rotation=25, fontweight="bold",
        )  # fmt: skip
        fig.text(
            0.99, 0.97, "MOCK RUN - not real model results", fontsize=11, color="#B00020",
            ha="right", va="top", fontweight="bold",
        )  # fmt: skip
    fig.savefig(path, format="png", metadata={"Software": None})
