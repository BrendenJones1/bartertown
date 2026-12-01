"""``paperclip`` CLI via ``main([...])``: no subprocesses, no network, no API keys."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from paperclip import cli
from paperclip.agents.llm import AGENT_ROLE, mock_agent_responder
from paperclip.llm.client import API_KEY_ENV_VARS, LLMError
from paperclip.tournament import RunSummary, mock_backend_for

ROOT = Path(__file__).resolve().parents[1]
DEV = str(ROOT / "config" / "dev.yaml")


def _game_files(run_dir: Path) -> dict[str, dict]:
    return {p.name: json.loads(p.read_text()) for p in sorted((run_dir / "games").glob("*"))}


def _without_volatile(games: dict[str, dict]) -> dict[str, dict]:
    return {k: {f: v for f, v in g.items() if f != "volatile"} for k, g in games.items()}


def test_smoke_passes_and_is_deterministic(tmp_path, capsys):
    assert cli.main(["smoke", "--out", str(tmp_path / "a")]) == 0
    out = capsys.readouterr().out
    assert "Smoke run OK." in out and "## Satisfaction" in out and "## Impressiveness" in out
    assert "agent_error=0" in out and "est. cost $0.00" in out
    assert cli.main(["smoke", "--out", str(tmp_path / "b")]) == 0
    a, b = (_game_files(tmp_path / d / "smoke") for d in "ab")
    assert list(a) == ["1_0.json"]
    assert _without_volatile(a) == _without_volatile(b)
    leaderboards = [(tmp_path / d / "smoke" / "leaderboard.md").read_text() for d in "ab"]
    assert leaderboards[0] == leaderboards[1]


def test_smoke_defaults_to_a_temp_dir(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.tempfile, "mkdtemp", lambda prefix: str(tmp_path / "t"))
    assert cli.main(["smoke"]) == 0
    assert (tmp_path / "t" / "smoke" / "games" / "1_0.json").exists()
    assert str(tmp_path / "t" / "smoke") in capsys.readouterr().out


def test_smoke_fails_when_the_game_has_agent_errors(tmp_path, monkeypatch, capsys):
    def flaky(spec):
        def sometimes_broken(request, rng):
            # The call succeeds but the agent crashes on a reply that is not text: the engine
            # logs an agent_error and no LLM call counts as failed.
            return ["not", "text"] if rng.random() < 0.2 else mock_agent_responder(request, rng)

        backend = mock_backend_for(spec)
        backend.register(AGENT_ROLE, sometimes_broken)
        return backend

    monkeypatch.setattr(cli, "mock_backend_for", flaky)
    assert cli.main(["smoke", "--out", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "smoke run failed" in err and "agent_error event(s)" in err
    assert "Traceback" not in err


def test_run_without_keys_names_the_env_var_and_plays_nothing(tmp_path, monkeypatch, capsys):
    for var in API_KEY_ENV_VARS.values():
        monkeypatch.delenv(var, raising=False)
    assert cli.main(["run", "--config", DEV, "--out", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "ANTHROPIC_API_KEY" in err and "no games were played" in err
    assert "Traceback" not in err and not any(tmp_path.iterdir())


def test_run_with_a_missing_or_invalid_config_is_a_clean_error(tmp_path, capsys):
    assert cli.main(["run", "--config", str(tmp_path / "nope.yaml")]) == 1
    err = capsys.readouterr().err
    assert err.startswith("paperclip: error: cannot read config") and "Traceback" not in err
    bad = tmp_path / "bad.yaml"
    bad.write_text("tournament: {run_id: x, seeds: []}\n")
    assert cli.main(["run", "--config", str(bad)]) == 1
    assert "invalid config" in capsys.readouterr().err


def test_mock_run_resumes_and_report_rebuilds_identically(tmp_path, capsys):
    args = ["run", "--config", DEV, "--out", str(tmp_path), "--mock", "--jobs", "2"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    run_dir = tmp_path / "dev-mock"  # mock runs never share a directory with real runs
    assert "[seed 1 rot 0] finished" in out and f"Results: {run_dir}" in out
    assert not (tmp_path / "dev").exists()
    games = _game_files(run_dir)
    assert list(games) == ["1_0.json"]

    with (run_dir / "calls.jsonl").open("a") as fh:
        fh.write('{"ok": true, "cost')  # a previous run killed mid-append
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "1 skipped as already finished" in out and "started" not in out
    assert "1 unreadable lines skipped" in out
    assert _game_files(run_dir) == games

    files = [(run_dir / f).read_text() for f in ("leaderboard.md", "leaderboard.csv")]
    assert "> **MOCK RUN — not real model results.**" in files[0].splitlines()[2]
    assert json.loads((run_dir / "manifest.json").read_text())["mock"] is True
    assert games["1_0.json"]["mock"] is True
    (run_dir / "leaderboard.md").unlink()
    assert cli.main(["report", str(run_dir)]) == 0
    assert "from 1/1 games" in capsys.readouterr().out
    assert [(run_dir / f).read_text() for f in ("leaderboard.md", "leaderboard.csv")] == files


def test_failed_run_exits_non_zero_with_message(tmp_path, monkeypatch, capsys):
    def all_fail(request, rng):  # e.g. a wrong model id: every agent call fails
        raise LLMError("404 model not found")

    def dead_factory(spec):
        backend = mock_backend_for(spec)
        backend.register(AGENT_ROLE, all_fail)
        return backend

    monkeypatch.setattr(cli, "mock_backend_for", dead_factory)
    assert cli.main(["run", "--config", DEV, "--out", str(tmp_path), "--mock"]) == 1
    captured = capsys.readouterr()
    assert "seat h1 (model anthropic/claude-haiku-5-5)" in captured.err
    assert "LLM calls failed" in captured.err
    assert "re-run resumes" in captured.err
    assert (tmp_path / "dev-mock" / "leaderboard.md").exists()
    assert not list((tmp_path / "dev-mock" / "games").glob("*.json"))


def test_ctrl_c_exits_130_without_a_traceback(tmp_path, monkeypatch, capsys):
    def interrupted_run(config, out, **kw):
        summary = RunSummary(run_dir=Path(out) / config.tournament.run_id, expected=8)
        summary.skipped, summary.interrupted = ["1_0"], True
        return summary

    monkeypatch.setattr(cli, "run_tournament", interrupted_run)
    assert cli.main(["run", "--config", DEV, "--out", str(tmp_path), "--mock"]) == 130
    captured = capsys.readouterr()
    assert "Games: 1/8 finished" in captured.out
    assert "interrupted; finished games are saved" in captured.err
    assert "Re-run the same command to resume" in captured.err

    def ctrl_c_before_games(config, out, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_tournament", ctrl_c_before_games)
    assert cli.main(["run", "--config", DEV, "--out", str(tmp_path), "--mock"]) == 130
    err = capsys.readouterr().err
    assert "interrupted" in err and "Traceback" not in err


def test_report_on_a_directory_without_games_fails_cleanly(tmp_path, capsys):
    assert cli.main(["report", str(tmp_path)]) == 1
    assert "no games/ directory" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["run"],
        ["run", "--config", DEV, "--jobs", "0"],
        ["run", "--config", DEV, "--max-failure-rate", "1.5"],
        ["dance"],
    ],
)
def test_bad_arguments_exit_with_usage_error(argv, capsys):
    with pytest.raises(SystemExit) as info:
        cli.main(argv)
    assert info.value.code == 2
    assert "usage: paperclip" in capsys.readouterr().err


def test_help_lists_the_three_commands(capsys):
    with pytest.raises(SystemExit) as info:
        cli.main(["--help"])
    assert info.value.code == 0
    out = capsys.readouterr().out
    assert all(cmd in out for cmd in ("run", "smoke", "report"))


def test_report_on_a_mock_run_writes_chart_and_highlights_deterministically(tmp_path, capsys):
    args = ["run", "--config", DEV, "--out", str(tmp_path), "--mock", "--jobs", "2"]
    assert cli.main(args) == 0
    run_dir = tmp_path / "dev-mock"
    assert not (run_dir / "highlights.md").exists()  # only `paperclip report` writes these
    assert cli.main(["report", str(run_dir)]) == 0
    out = capsys.readouterr().out
    assert "leaderboard_ranks.png and highlights.md" in out
    names = ("leaderboard.md", "leaderboard.csv", "highlights.md", "leaderboard_ranks.png")
    first = {n: (run_dir / n).read_bytes() for n in names}
    png = first["leaderboard_ranks.png"]
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert (int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")) == (1800, 900)
    text = first["highlights.md"].decode()
    for heading in (
        "Biggest trade-ups",
        "Worst fleecings",
        "Auction steals",
        "Most over-hyped crafts",
    ):
        assert f"## {heading}" in text
    assert text.splitlines()[2].startswith("> **MOCK RUN — not real model results.**")
    assert cli.main(["report", str(run_dir)]) == 0
    assert {n: (run_dir / n).read_bytes() for n in names} == first  # byte-identical


def test_smoke_does_not_import_matplotlib(tmp_path):
    code = (
        "import sys; from paperclip import cli; "
        f"assert cli.main(['smoke', '--out', {str(tmp_path)!r}]) == 0; "
        "assert 'matplotlib' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)
