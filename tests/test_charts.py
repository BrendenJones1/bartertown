"""Rank statistics and the chart file (no network; matplotlib only inside the chart call)."""

import math
import subprocess
import sys

import pytest

from paperclip.charts import (
    FAMILY_COLORS,
    draw_rank_chart,
    family_colors,
    rank_stat,
    rank_stats,
    t_critical,
)


def test_rank_stat_matches_a_hand_calculation():
    s = rank_stat("x", "fx", [1.0, 2.0, 3.0, 4.0])
    # mean 2.5; sample sd = sqrt(5/3); half-width = t(0.975, 3) * sd / sqrt(4)
    assert s.mean == 2.5 and s.games == 4
    assert s.half_width == pytest.approx(3.182 * math.sqrt(5 / 3) / 2)
    assert s.half_width == pytest.approx(2.0540, abs=1e-3)


def test_one_game_has_a_mean_and_no_interval():
    s = rank_stat("x", "fx", [3.0])
    assert s.mean == 3.0 and s.half_width is None and s.games == 1


def test_t_critical_table_and_large_df_expansion():
    assert t_critical(1) == 12.706 and t_critical(23) == 2.069 and t_critical(30) == 2.042
    assert t_critical(60) == pytest.approx(2.000, abs=0.002)
    assert t_critical(120) == pytest.approx(1.980, abs=0.002)


def test_rank_stats_best_first_and_skips_seats_without_games():
    samples = {"a": [3.0, 3.0], "b": [1.0, 2.0], "c": [], "d": [1.5, 1.5]}
    stats = rank_stats(samples, {"a": "fa", "b": "fb"})
    assert [s.seat_id for s in stats] == ["b", "d", "a"] and stats[2].family == "fa"


def test_family_colors_are_fixed_per_family():
    colors = family_colors(["openai", "anthropic", "zzz", "openai"])
    assert colors["openai"] == FAMILY_COLORS["openai"]
    assert colors["anthropic"] == FAMILY_COLORS["anthropic"] and colors["zzz"]


@pytest.mark.parametrize("n_models", [0, 1, 8])
def test_chart_writes_a_png_for_any_number_of_models(tmp_path, n_models):
    stats = rank_stats({f"m{i}": [float(i + 1), 2.0] for i in range(n_models)}, {})
    path = tmp_path / "c.png"
    draw_rank_chart(
        [("Satisfaction", stats), ("Impressiveness", stats)],
        path,
        games_finished=2,
        games_expected=4,
        mock=True,
    )
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    assert (width, height) == (1800, 900)  # fixed size and dpi
    assert b"Software" not in data and b"Creation Time" not in data


def test_importing_report_does_not_import_matplotlib():
    code = "import sys, paperclip.report, paperclip.cli; assert 'matplotlib' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
