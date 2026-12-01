"""Command-line entry point: ``paperclip run``, ``paperclip smoke``, ``paperclip report``.

Expected failures (bad config, missing keys, a dead model, a failed game) print a short
message to stderr and exit non-zero, without a traceback.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from paperclip.config import Config, ConfigError, load_config
from paperclip.report import HIGHLIGHTS_MD, LEADERBOARD_MD, RANK_CHART, ReportError, build_report
from paperclip.tournament import (
    CALLS_LOG,
    GAMES_DIR,
    MAX_FAILURE_RATE,
    MIN_CALLS_FOR_RATE,
    RunSummary,
    TournamentError,
    calls_summary,
    mock_backend_for,
    run_tournament,
    smoke_config,
)

# Event types that must never appear in a smoke game: each means the mock agents or judges
# no longer fit the prompts, schemas or engine.
SMOKE_FATAL_EVENTS = ("agent_error", "invalid_action", "craft_failed")
INTERRUPTED_EXIT = 130  # the shell convention for a process stopped by Ctrl-C (SIGINT)
INTERRUPTED = (
    "paperclip: interrupted; finished games are saved, in-flight games were abandoned. "
    "Re-run the same command to resume."
)


def _err(msg: str) -> int:
    print(f"paperclip: error: {msg}", file=sys.stderr)
    return 1


def _progress(msg: str) -> None:
    print(msg, flush=True)


def _jobs(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def _finish(summary: RunSummary) -> int:
    """Print the end-of-run summary; non-zero exit if any game failed."""
    calls = calls_summary(summary.run_dir / CALLS_LOG)
    cost = f"${calls['cost_usd']:.2f}"
    if calls["unpriced"]:
        cost += f" (+{calls['unpriced']} calls with no known price)"
    done = len(summary.played) + len(summary.skipped)
    print(
        f"\nGames: {done}/{summary.expected} finished ({len(summary.played)} played now, "
        f"{len(summary.skipped)} skipped as already finished)."
    )
    skipped = f", {calls['unreadable']} unreadable lines skipped" if calls["unreadable"] else ""
    print(
        f"LLM calls logged: {calls['calls']} ({calls['failed']} failed{skipped}); est. cost {cost}."
    )
    print(f"Results: {summary.run_dir}  (leaderboard: {summary.run_dir / LEADERBOARD_MD})")
    if summary.failures:
        for failure in summary.failures:
            print(f"paperclip: game failed: {failure}", file=sys.stderr)
        return _err("run stopped early; finished games are saved and a re-run resumes from them")
    return 0


def _rate(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def _run(
    config: Config, out: str, jobs: int, mock: bool, max_failure_rate: float = MAX_FAILURE_RATE
) -> int:
    try:
        summary = run_tournament(
            config,
            out,
            jobs=jobs,
            backend_factory=mock_backend_for if mock else None,
            progress=_progress,
            max_failure_rate=max_failure_rate,
        )
    except (TournamentError, ReportError) as e:
        return _err(str(e))
    except KeyboardInterrupt:  # before any game started (e.g. during the model check)
        print(f"\n{INTERRUPTED}", file=sys.stderr)
        return INTERRUPTED_EXIT
    code = _finish(summary)
    if summary.interrupted:
        print(INTERRUPTED, file=sys.stderr)
        return INTERRUPTED_EXIT
    return code


def cmd_run(args: argparse.Namespace) -> int:
    try:
        config = load_config(args.config)
    except ConfigError as e:
        return _err(str(e))
    if args.mock:  # never let mock games count as finished games of the real run
        run_id = f"{config.tournament.run_id}-mock"
        tournament = config.tournament.model_copy(update={"run_id": run_id})
        config = config.model_copy(update={"tournament": tournament})
    return _run(config, args.out, args.jobs, args.mock, args.max_failure_rate)


def cmd_smoke(args: argparse.Namespace) -> int:
    out = args.out or tempfile.mkdtemp(prefix="paperclip-smoke-")
    code = _run(smoke_config(), out, jobs=1, mock=True)
    if code:
        return code
    run_dir = Path(out) / smoke_config().tournament.run_id
    games = [json.loads(p.read_text()) for p in sorted((run_dir / GAMES_DIR).glob("*.json"))]
    problems = []
    for game in games:
        counts = {t: sum(s[t] for s in game["health"]["seats"]) for t in SMOKE_FATAL_EVENTS}
        problems += [f"{n} {t} event(s)" for t, n in counts.items() if n]
        if len(game["scores"]["pairs"]) != 28 or len(game["scores"]["satisfaction"]) != 8:
            problems.append("final scoring is incomplete")
        c = game["counts"]
        print(
            f"Smoke game {game['seed']}_{game['rotation']}: {game['turns']} turns, "
            f"{c['auctions_won']}/{c['auctions']} auctions won, {c['trades']} trades "
            f"of {c['offers']} offers, {c['crafts']} crafts; "
            + ", ".join(f"{t}={n}" for t, n in counts.items())
        )
    if not games:
        problems.append("no game file was written")
    print()
    print((run_dir / LEADERBOARD_MD).read_text())
    if problems:
        return _err("smoke run failed: " + "; ".join(problems))
    print("Smoke run OK.")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    try:
        board = build_report(args.run_dir)
    except ReportError as e:
        return _err(str(e))
    run_dir = Path(args.run_dir)
    for warning in board.warnings:
        print(f"paperclip: warning: {warning}", file=sys.stderr)
    partial = " (partial)" if board.partial else ""
    print(
        f"Wrote {run_dir / LEADERBOARD_MD}, leaderboard.csv, {RANK_CHART} and {HIGHLIGHTS_MD} "
        f"from {board.games_finished}/{board.games_expected} games{partial}."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paperclip",
        description="Multi-agent LLM barter tournament (see CLAUDE.md).",
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    run = sub.add_parser(
        "run",
        help="run (or resume) a tournament from a config file",
        description="Play every game of the tournament in --config, skipping games already "
        "finished in OUT/<run_id>/games/, then write leaderboard.md and leaderboard.csv. "
        "Real runs need the provider API keys in the environment and cost money.",
    )
    run.add_argument("--config", required=True, help="tournament config YAML")
    run.add_argument("--out", default="results", help="results directory (default: results)")
    run.add_argument(
        "--jobs",
        type=_jobs,
        default=8,
        help="games played concurrently (default: 8; 1 = sequential)",
    )
    run.add_argument(
        "--max-failure-rate",
        type=_rate,
        default=MAX_FAILURE_RATE,
        metavar="RATE",
        help="stop the run, without saving the game, when a seat or judge model fails more "
        f"than this share of its calls in a game (default: {MAX_FAILURE_RATE}; judged from "
        f"{MIN_CALLS_FOR_RATE} calls up; a model whose every call failed always stops it)",
    )
    run.add_argument(
        "--mock",
        action="store_true",
        help="use the mock provider instead of real models (no network, no keys, no cost)",
    )
    run.set_defaults(func=cmd_run)

    smoke = sub.add_parser(
        "smoke",
        help="play one short game with mock agents and judges (no network, no keys)",
        description="Play one short built-in game with mock agents and mock judges, score it, "
        "and print a summary. Exits non-zero if anything went wrong.",
    )
    smoke.add_argument("--out", help="results directory (default: a new temp directory)")
    smoke.set_defaults(func=cmd_smoke)

    rep = sub.add_parser(
        "report",
        help="rebuild leaderboards, rank chart and highlights from a run directory",
        description="Regenerate leaderboard.md, leaderboard.csv, leaderboard_ranks.png and "
        "highlights.md from RUN_DIR/games/*.json (no LLM calls, no network).",
    )
    rep.add_argument("run_dir", metavar="RUN_DIR", help="e.g. results/main-v1")
    rep.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\npaperclip: interrupted", file=sys.stderr)
        return INTERRUPTED_EXIT


if __name__ == "__main__":
    raise SystemExit(main())
