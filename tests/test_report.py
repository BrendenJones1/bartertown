"""Leaderboard aggregation from per-game JSON (CLAUDE.md §1, §2), on hand-built records."""

import csv
import io
import json

import pytest

from paperclip.report import (
    HIGHLIGHTS_MD,
    LEADERBOARD_CSV,
    LEADERBOARD_MD,
    RANK_CHART,
    ReportError,
    aggregate,
    build_report,
    game_key,
    load_games,
    ranks,
    render_csv,
    render_markdown,
    write_rank_chart,
)
from paperclip.scoring import Outcome, bradley_terry

INFO = {"x": ("fx", "p/x"), "y": ("fy", "p/y"), "z": ("fz", "p/z")}


def _game(seed, rotation, ids, satisfaction, win_rate, pairs, *, llm_errors=0, agent_errors=0):
    """A minimal game record: ``ids[pos]`` played seat position ``pos``; pairs are
    (a_pos, b_pos, a_score)."""
    return {
        "schema_version": 1,
        "seed": seed,
        "rotation": rotation,
        "seats": [
            {"seat": p, "id": i, "family": INFO[i][0], "model": INFO[i][1]}
            for p, i in enumerate(ids)
        ],
        "scores": {
            "satisfaction": satisfaction,
            "win_rate": win_rate,
            "bradley_terry": [1.0] * len(ids),
            "pairs": [{"a": a, "b": b, "score": s, "dropped": {}} for a, b, s in pairs],
        },
        "health": {
            "seats": [
                {
                    "seat": p,
                    "id": i,
                    "llm_errors": llm_errors if p == 0 else 0,
                    "agent_error": agent_errors if p == 0 else 0,
                    "fallbacks": 0,
                    "llm_failed": 0,
                }
                for p, i in enumerate(ids)
            ],
            "dropped_judge_votes": 1,
        },
    }


# Game 1: x, y, z at positions 0, 1, 2. x beats y, x beats z, y ties z.
G1 = _game(1, 0, ["x", "y", "z"], [10.0, 30.0, 30.0], [1.0, 0.25, 0.25],
           [(0, 1, 1.0), (0, 2, 1.0), (1, 2, 0.5)])  # fmt: skip
# Game 2: rotated, z, x, y at positions 0, 1, 2. z beats x, y beats x, z beats y.
G2 = _game(1, 1, ["z", "x", "y"], [5.0, 20.0, 50.0], [1.0, 0.0, 0.5],
           [(0, 1, 1.0), (1, 2, 0.0), (0, 2, 1.0)], llm_errors=2, agent_errors=1)  # fmt: skip
MANIFEST = {
    "run_id": "t",
    "seats": [{"id": i, "family": f, "model": m} for i, (f, m) in INFO.items()],
    "games": ["1_0", "1_1", "2_0", "2_1"],
}


def _row(board, seat_id):
    return next(r for r in board.rows if r.seat_id == seat_id)


def test_ranks_highest_first_and_ties_share_the_mean_place():
    assert ranks([10.0, 30.0, 30.0]) == [3.0, 1.5, 1.5]
    assert ranks([5.0, 20.0, 50.0]) == [3.0, 2.0, 1.0]
    assert ranks([1.0, 1.0, 1.0, 0.0]) == [2.0, 2.0, 2.0, 4.0]
    assert ranks([]) == []


def test_aggregate_means_ranks_and_pooled_impressiveness_per_seat_id():
    board = aggregate([G1, G2], MANIFEST)
    x, y, z = (_row(board, i) for i in "xyz")
    assert (x.games, y.games, z.games) == (2, 2, 2)
    # Satisfaction: x 10 then 20; y 30 then 50; z 30 then 5.
    assert (x.mean_satisfaction, y.mean_satisfaction, z.mean_satisfaction) == (15.0, 40.0, 17.5)
    assert x.mean_satisfaction_rank == (3 + 2) / 2
    assert y.mean_satisfaction_rank == (1.5 + 1) / 2
    assert z.mean_satisfaction_rank == (1.5 + 3) / 2
    # Pooled outcomes. x: beat y, beat z, lost to z, lost to y -> 2/4.
    # y: lost to x, tied z, beat x, lost to z -> 1.5/4. z: lost, tied, won, won -> 2.5/4.
    assert x.win_rate == 0.5 and y.win_rate == 0.375 and z.win_rate == 0.625
    pooled = [
        Outcome("x", "y", 1.0),
        Outcome("x", "z", 1.0),
        Outcome("y", "z", 0.5),
        Outcome("z", "x", 1.0),
        Outcome("x", "y", 0.0),
        Outcome("z", "y", 1.0),
    ]
    expected_bt = bradley_terry(pooled, ["x", "y", "z"])
    for r in (x, y, z):
        assert r.bradley_terry == pytest.approx(expected_bt[r.seat_id])
    # Per-game impressiveness (win-rate) rank: G1 x1, y2.5, z2.5; G2 z1, x3, y2.
    assert (x.mean_impressiveness_rank, y.mean_impressiveness_rank) == (2.0, 2.25)
    assert z.mean_impressiveness_rank == 1.75
    # Health is summed per seat id across games.
    assert (x.llm_errors, x.agent_errors, z.llm_errors, z.agent_errors) == (0, 0, 2, 1)
    assert board.agent_errors == 1 and board.llm_errors == 2 and board.dropped_judge_votes == 2
    assert board.seats_with_failures == ["z"]


def test_partial_run_is_labelled_and_boards_are_sorted_by_primary_metric():
    board = aggregate([G1, G2], MANIFEST)
    assert board.partial and (board.games_finished, board.games_expected) == (2, 4)
    md = render_markdown(board)
    assert md.startswith("# Leaderboard: t")
    assert "PARTIAL RESULTS: 2 of 4 games finished" in md
    assert "Games finished: 2 / 4 (partial)." in md
    assert "seats with failures: z." in md
    sat_section, imp_section = md.split("## Impressiveness")
    sat_order = [line.split("|")[2].strip() for line in sat_section.splitlines() if "`p/" in line]
    imp_order = [line.split("|")[2].strip() for line in imp_section.splitlines() if "`p/" in line]
    assert sat_order == ["y", "z", "x"] and imp_order == ["z", "x", "y"]

    complete = aggregate([G1, G2], {**MANIFEST, "games": ["1_0", "1_1"]})
    assert not complete.partial and "PARTIAL" not in render_markdown(complete)
    assert aggregate([G1, G2]).games_expected == 2  # no manifest: what is on disk


def test_mock_runs_carry_a_banner_at_the_top():
    assert "MOCK RUN" not in render_markdown(aggregate([G1, G2], MANIFEST))
    for board in (
        aggregate([G1, G2], {**MANIFEST, "mock": True}),
        aggregate([G1, {**G2, "mock": True}], {k: v for k, v in MANIFEST.items() if k != "seats"}),
    ):
        head = render_markdown(board).splitlines()[:3]
        assert head[2].startswith("> **MOCK RUN — not real model results.**")


def test_seat_without_games_is_listed_last_with_empty_metrics():
    manifest = {
        **MANIFEST,
        "seats": [*MANIFEST["seats"], {"id": "w", "family": "fw", "model": "p/w"}],
    }
    board = aggregate([G1], manifest)
    w = _row(board, "w")
    assert w.games == 0 and w.mean_satisfaction is None and w.win_rate is None
    md = render_markdown(board)
    rows = [line for line in md.splitlines() if "`p/" in line]
    assert rows[3].split("|")[2].strip() == "w" and "–" in rows[3]
    table = list(csv.DictReader(io.StringIO(render_csv(board))))
    assert [r["seat_id"] for r in table] == ["x", "y", "z", "w"]  # config order
    assert table[3]["mean_satisfaction"] == "" and table[3]["games"] == "0"
    assert float(table[0]["mean_satisfaction"]) == 10.0


def test_build_report_regenerates_identical_files(tmp_path):
    games = tmp_path / "run" / "games"
    games.mkdir(parents=True)
    for g in (G2, G1):
        (games / f"{g['seed']}_{g['rotation']}.json").write_text(json.dumps(g))
    (tmp_path / "run" / "manifest.json").write_text(json.dumps(MANIFEST))
    board = build_report(tmp_path / "run")
    assert board.games_finished == 2
    files = [(tmp_path / "run" / f).read_text() for f in (LEADERBOARD_MD, LEADERBOARD_CSV)]
    build_report(tmp_path / "run")
    assert [(tmp_path / "run" / f).read_text() for f in (LEADERBOARD_MD, LEADERBOARD_CSV)] == files
    assert files[0] == render_markdown(aggregate([G1, G2], MANIFEST))


def test_build_report_rejects_a_directory_without_games(tmp_path):
    with pytest.raises(ReportError, match="no games/ directory"):
        build_report(tmp_path)
    (tmp_path / "games").mkdir()
    with pytest.raises(ReportError, match="no finished games"):
        build_report(tmp_path)
    (tmp_path / "games" / "1_0.json").write_text("{not json")
    with pytest.raises(ReportError, match="no finished games.*skipped unreadable file"):
        build_report(tmp_path)


def test_unreadable_and_non_game_files_are_skipped_with_a_warning(tmp_path):
    games = tmp_path / "games"
    games.mkdir()
    for g in (G1, G2):
        (games / f"{game_key(g)}.json").write_text(json.dumps(g))
    (games / "notes.json").write_text('{"note": "not a game"}')
    (games / "list.json").write_text("[1, 2]")
    (games / "2_0.json").write_text('{"seed": 2, "rot')  # truncated
    board = build_report(tmp_path)
    assert board.games_finished == 2
    assert len(board.warnings) == 3
    assert any("notes.json: not a game record" in w for w in board.warnings)
    assert any("skipped unreadable file" in w and "2_0.json" in w for w in board.warnings)


def test_only_the_games_the_manifest_expects_are_aggregated():
    stale = _game(9, 0, ["x", "y", "z"], [999.0, 0.0, 0.0], [1.0, 0.0, 0.5],
                  [(0, 1, 1.0), (0, 2, 1.0), (1, 2, 1.0)])  # fmt: skip
    manifest = {**MANIFEST, "games": ["1_0", "1_1"]}
    board = aggregate([G1, G2, stale], manifest)
    assert board.games_finished == 2 and not board.partial
    assert board.rows == aggregate([G1, G2], manifest).rows  # the stale game changes nothing
    (warning,) = board.warnings
    assert warning == "ignored 1 game file(s) not in this run's current config: 9_0"
    assert len(aggregate([G1, G2, stale]).warnings) == 0  # no manifest: everything counts


def _write_run(tmp_path, games, manifest=MANIFEST):
    run = tmp_path / "run"
    (run / "games").mkdir(parents=True)
    for g in games:
        (run / "games" / f"{game_key(g)}.json").write_text(json.dumps(g))
    if manifest:
        (run / "manifest.json").write_text(json.dumps(manifest))
    return run


def test_a_copy_of_a_game_file_under_another_name_is_not_counted_twice(tmp_path):
    run = _write_run(tmp_path, [G1, G2])
    (run / "games" / "1_0 copy.json").write_text(json.dumps(G1))
    (run / "games" / "9_9.json").write_text(json.dumps(G1))  # name disagrees with the content
    games, warnings = load_games(run)
    assert [game_key(g) for g in games] == ["1_0", "1_1"]
    assert len(warnings) == 2 and all("does not match its seed/rotation" in w for w in warnings)
    assert any("9_9.json" in w for w in warnings)
    assert build_report(run).games_finished == 2


def _with_fallbacks(game, seat_pos, fallbacks, calls=100):
    game = json.loads(json.dumps(game))
    game["health"]["seats"][seat_pos].update(llm_calls=calls, retries=0, fallbacks=fallbacks)
    return game


def test_leaderboard_footer_flags_models_whose_fallback_share_exceeds_20_percent():
    ok = aggregate([_with_fallbacks(G1, 0, 20), G2], MANIFEST)  # exactly 20%: not flagged
    assert ok.unreliable == [] and "Unreliable" not in render_markdown(ok)
    bad = aggregate([_with_fallbacks(G1, 0, 21), G2], MANIFEST)
    assert bad.unreliable == ["x"]
    footer = render_markdown(bad).split("---")[-1]
    assert "**Unreliable: x 21%" in footer and "formatting failures rather than play" in footer


def test_report_writes_chart_and_highlights_for_a_single_partial_game(tmp_path):
    run = _write_run(tmp_path, [G1])  # no events or items at all: every section is empty
    board = build_report(run)
    assert board.partial
    png = (run / RANK_CHART).read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 5000
    text = (run / HIGHLIGHTS_MD).read_text()
    for heading in (
        "## Biggest trade-ups",
        "## Worst fleecings",
        "## Auction steals",
        "## From a paperclip to...",
        "## Most over-hyped crafts",
        "## Methodology and health",
    ):
        assert heading in text
    assert "PARTIAL RESULTS: 1 of 4 games" in text and "Games finished: 1 of 4." in text
    assert "0.5 pseudo-games" in text and "hidden base values" in text


def test_rank_chart_gets_both_scores_best_first_and_the_mock_flag(tmp_path, monkeypatch):
    seen = {}

    def fake_draw(panels, path, **kw):
        seen.update(panels=panels, kw=kw)

    monkeypatch.setattr("paperclip.charts.draw_rank_chart", fake_draw)
    board = aggregate([G1, G2], {**MANIFEST, "mock": True})
    write_rank_chart(board, tmp_path / "c.png")
    (sat, sat_stats), (imp, imp_stats) = seen["panels"]
    assert (sat, imp) == ("Satisfaction", "Impressiveness")
    assert [s.seat_id for s in sat_stats] == ["y", "z", "x"]  # mean ranks 1.25, 2.25, 2.5
    assert sat_stats[0].mean == 1.25 and sat_stats[0].half_width is not None
    assert [s.seat_id for s in imp_stats] == ["z", "x", "y"]
    assert seen["kw"]["mock"] is True and seen["kw"]["games_finished"] == 2
