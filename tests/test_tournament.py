"""Tournament runner (CLAUDE.md §2): rotations, resume, outputs, fail-fast, concurrency.

Every game here runs on the mock provider: no network, no API keys.
"""

import itertools
import json
import math
import threading
from collections import Counter
from pathlib import Path

import pytest

from paperclip import tournament
from paperclip.config import load_config
from paperclip.llm.client import BackendResponse, LLMError
from paperclip.report import LEADERBOARD_CSV, LEADERBOARD_MD, build_report
from paperclip.tournament import (
    CALLS_LOG,
    GAMES_DIR,
    MANIFEST,
    SCHEMA_VERSION,
    GameSpec,
    TournamentError,
    game_specs,
    mock_backend_for,
    preflight_keys,
    run_tournament,
    smoke_config,
    write_json_atomic,
)
from paperclip.world import rotate_seats

ROOT = Path(__file__).resolve().parents[1]
FULL = load_config(ROOT / "config" / "tournament.yaml")


def _config(*, seeds=(1,), rotate=False, turns=2):
    base = smoke_config()
    return base.model_copy(
        update={
            "tournament": base.tournament.model_copy(
                update={"seeds": list(seeds), "rotate_seats": rotate}
            ),
            "game": base.game.model_copy(update={"turns": turns}),
        }
    )


def _run(config, out, *, factory=mock_backend_for, jobs=1, **kw):
    lines: list[str] = []
    summary = run_tournament(
        config, out, jobs=jobs, backend_factory=factory, progress=lines.append, **kw
    )
    return summary, lines


def _games(run_dir: Path) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text()) for p in sorted((run_dir / GAMES_DIR).glob("*"))}


def _stable(game: dict) -> dict:
    return {k: v for k, v in game.items() if k != "volatile"}


class Counting:
    """Wraps a backend and counts requests (shared by every game it is handed to)."""

    def __init__(self):
        self.requests = []

    def factory(self, spec):
        inner = mock_backend_for(spec)
        counting = self

        class _Backend:
            def complete(self, request):
                counting.requests.append(request)
                return inner.complete(request)

        return _Backend()


def _failing(model):
    """A factory whose backend fails every call to ``model`` (non-transient: no retries)."""

    def factory(spec):
        inner = mock_backend_for(spec)

        class _Backend:
            def complete(self, request):
                if request.model == model:
                    raise LLMError("401 unknown model")
                return inner.complete(request)

        return _Backend()

    return factory


# --- rotations -------------------------------------------------------------------


def test_full_config_has_24_games_and_every_model_plays_every_seat_once_per_seed():
    specs = game_specs(FULL)
    assert len(specs) == 24 and len({s.key for s in specs}) == 24
    for seed in FULL.tournament.seeds:
        rotations = [s.rotation for s in specs if s.seed == seed]
        assert rotations == list(range(8))
        positions = {s.id: set() for s in FULL.seats}
        for k in rotations:
            for pos, seat in enumerate(rotate_seats(FULL.seats, k)):
                positions[seat.id].add(pos)
        assert all(p == set(range(8)) for p in positions.values())


def test_rotate_seats_false_plays_each_seed_once():
    assert game_specs(_config(seeds=(5, 6, 7))) == [GameSpec(5, 0), GameSpec(6, 0), GameSpec(7, 0)]
    assert GameSpec(101, 3).key == "101_3"


# --- outputs ---------------------------------------------------------------------


def test_run_writes_games_calls_log_manifest_and_leaderboards(tmp_path):
    config = _config(seeds=(1, 2))
    summary, lines = _run(config, tmp_path, jobs=2)
    run_dir = tmp_path / "smoke"
    assert summary.ok and summary.run_dir == run_dir
    assert sorted(summary.played) == ["1_0", "2_0"] and summary.skipped == []
    assert any("finished in" in line for line in lines)

    games = _games(run_dir)
    assert sorted(games) == ["1_0", "2_0"]  # nothing else (no temp files) in games/
    for key, game in games.items():
        assert f"{game['seed']}_{game['rotation']}" == key
        assert game["schema_version"] == SCHEMA_VERSION and game["turns"] == 2
        assert [s["id"] for s in game["seats"]] == [s.id for s in config.seats]
        assert set(game["volatile"]) == {"finished_at", "elapsed_s"}
        assert len(game["scores"]["pairs"]) == 28 and game["events"]

    calls = [json.loads(line) for line in (run_dir / CALLS_LOG).read_text().splitlines()]
    assert calls and all(c["ok"] for c in calls)
    per_game = sum(s["llm_calls"] for g in games.values() for s in g["health"]["seats"]) + sum(
        h["calls"] for g in games.values() for h in g["health"]["judges"].values()
    )
    assert len(calls) == per_game  # every call of every game is logged exactly once

    manifest = json.loads((run_dir / MANIFEST).read_text())
    assert manifest["games"] == ["1_0", "2_0"] and manifest["run_id"] == "smoke"
    assert (run_dir / LEADERBOARD_MD).read_text().startswith("# Leaderboard: smoke")
    csv_rows = (run_dir / LEADERBOARD_CSV).read_text().splitlines()
    assert len(csv_rows) == 9 and csv_rows[0].startswith("seat_id,")


def test_game_record_is_self_consistent(tmp_path):
    _run(_config(turns=4), tmp_path)
    (game,) = _games(tmp_path / "smoke").values()
    items, prefs = game["items"], game["preferences"]
    for seat, inventory in enumerate(game["final_inventories"]):
        assert all(items[i["id"]]["holder"] == seat for i in inventory)
        assert all(i["value"] == items[i["id"]]["value"] for i in inventory)
        expected = math.fsum(i["value"] * prefs[seat][i["category"]] for i in inventory)
        assert game["scores"]["satisfaction"][seat] == pytest.approx(expected)
    crafts = [e for e in game["events"] if e["type"] == "craft"]
    assert crafts and game["counts"]["crafts"] == len(crafts)
    for craft in crafts:
        item = items[craft["item"]]
        assert item["crafted"] and item["crafted_by"] == craft["seat"]
        assert item["lineage"] == craft["items"]
        assert all(items[i]["holder"] is None for i in craft["items"])  # destroyed
    assert game["counts"]["trades"] == sum(
        e["type"] == "offer" and e["outcome"] == "accepted" for e in game["events"]
    )
    for h in game["health"]["seats"]:
        assert h["llm_calls"] > 0 and h["llm_failed"] == 0 and h["agent_error"] == 0


def test_jobs_do_not_change_results(tmp_path):
    config = _config(seeds=(3,), rotate=True)
    _run(config, tmp_path / "seq", jobs=1)
    _run(config, tmp_path / "par", jobs=4)
    seq, par = _games(tmp_path / "seq" / "smoke"), _games(tmp_path / "par" / "smoke")
    assert len(seq) == 8 and seq.keys() == par.keys()
    assert all(_stable(seq[k]) == _stable(par[k]) for k in seq)
    logs = [(tmp_path / d / "smoke" / CALLS_LOG).read_text().splitlines() for d in ("seq", "par")]
    assert len(logs[0]) == len(logs[1])
    assert Counter(json.loads(x)["model"] for x in logs[0]) == Counter(
        json.loads(x)["model"] for x in logs[1]
    )
    # The leaderboard a run writes is exactly what `report` rebuilds from the game files.
    run_dir = tmp_path / "par" / "smoke"
    before = [(run_dir / f).read_text() for f in (LEADERBOARD_MD, LEADERBOARD_CSV)]
    build_report(run_dir)
    assert [(run_dir / f).read_text() for f in (LEADERBOARD_MD, LEADERBOARD_CSV)] == before
    assert before[0] == (tmp_path / "seq" / "smoke" / LEADERBOARD_MD).read_text()


# --- resume ----------------------------------------------------------------------


def test_rerun_skips_finished_games_without_any_llm_call(tmp_path):
    config = _config(seeds=(1, 2))
    _run(config, tmp_path)
    run_dir = tmp_path / "smoke"
    first = _games(run_dir)
    log_lines = len((run_dir / CALLS_LOG).read_text().splitlines())

    counting = Counting()
    summary, lines = _run(config, tmp_path, factory=counting.factory)
    assert summary.ok and summary.played == [] and summary.skipped == ["1_0", "2_0"]
    assert counting.requests == []
    assert not any("started" in line for line in lines)
    assert _games(run_dir) == first  # untouched, volatile fields included
    assert len((run_dir / CALLS_LOG).read_text().splitlines()) == log_lines


def test_leftover_temp_and_unreadable_files_are_not_finished_games(tmp_path):
    config = _config(seeds=(1, 2, 3))
    _run(config, tmp_path)
    games_dir = tmp_path / "smoke" / GAMES_DIR
    original = _games(tmp_path / "smoke")
    # An interrupted write leaves only a hidden temp file; a truncated file is unreadable.
    (games_dir / "1_0.json").rename(games_dir / ".1_0.json.abc123.tmp")
    (games_dir / "2_0.json").write_text('{"schema_version": 1, "seed": 2, "rot')

    counting = Counting()
    summary, lines = _run(config, tmp_path, factory=counting.factory)
    assert sorted(summary.played) == ["1_0", "2_0"] and summary.skipped == ["3_0"]
    assert any("2_0.json is not a readable game file" in line for line in lines)
    assert counting.requests
    replayed = _games(tmp_path / "smoke")
    assert _stable(replayed["1_0"]) == _stable(original["1_0"])
    assert _stable(replayed["2_0"]) == _stable(original["2_0"])


def test_game_files_from_another_config_are_never_mixed_in(tmp_path):
    _run(_config(turns=2), tmp_path)
    counting = Counting()
    with pytest.raises(TournamentError, match="different config"):
        _run(_config(turns=3), tmp_path, factory=counting.factory)
    assert counting.requests == []


def test_games_from_seeds_no_longer_in_the_config_are_not_aggregated(tmp_path):
    _run(_config(seeds=(1, 2)), tmp_path)
    summary, lines = _run(_config(seeds=(3,)), tmp_path)  # same run_id, seeds changed
    assert summary.played == ["3_0"]
    assert any(
        "warning: ignored 2 game file(s) not in this run's current config: 1_0, 2_0" in line
        for line in lines
    )
    board = (tmp_path / "smoke" / LEADERBOARD_MD).read_text()
    assert "Games finished: 1 / 1." in board and "| 1 |" in board.split("## Impress")[0]


def test_calls_summary_skips_unreadable_lines(tmp_path):
    log = tmp_path / CALLS_LOG
    assert tournament.calls_summary(log)["calls"] == 0  # no log yet
    good = [
        {"ok": True, "cost_usd": 0.25},
        {"ok": True, "cost_usd": None},
        {"ok": False, "cost_usd": None},
    ]
    lines = [json.dumps(r) for r in good] + ["[1]", '{"ok": true, "cost_usd": "x"}']
    log.write_text("\n".join(lines) + '\n{"ok": true, "cost_u')  # killed mid-append
    assert tournament.calls_summary(log) == {
        "calls": 3,
        "failed": 1,
        "cost_usd": 0.25,
        "unpriced": 1,
        "unreadable": 3,
    }


def test_write_json_atomic_leaves_no_temp_file_on_failure(tmp_path):
    path = tmp_path / "games" / "1_0.json"
    with pytest.raises(TypeError):
        write_json_atomic(path, {"bad": object()})
    assert list(path.parent.iterdir()) == []
    write_json_atomic(path, {"ok": 1})
    assert json.loads(path.read_text()) == {"ok": 1}
    assert path.stat().st_mode & 0o777 == 0o644
    assert [p.name for p in path.parent.iterdir()] == ["1_0.json"]


# --- fail fast ---------------------------------------------------------------------


def test_preflight_names_every_missing_key_var_and_plays_nothing(tmp_path):
    env = {"OPENAI_API_KEY": "sk-present-value", "XAI_API_KEY": "xai-present-value"}
    with pytest.raises(TournamentError) as info:
        run_tournament(FULL, tmp_path, environ=env, progress=lambda m: None)
    msg = str(info.value)
    for var in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "DEEPSEEK_API_KEY"):
        assert var in msg
    assert "OPENAI_API_KEY" not in msg and "present-value" not in msg
    assert "anthropic/claude-opus-5-5" in msg
    assert not any(tmp_path.iterdir())  # no run directory, no games, no calls
    full_env = {var: "k" for var in tournament.API_KEY_ENV_VARS.values()}
    preflight_keys(FULL, full_env)  # all present: no error


def test_seat_whose_every_call_fails_stops_the_run_and_saves_nothing(tmp_path):
    config = _config(seeds=(1,), rotate=True)
    summary, lines = _run(config, tmp_path, factory=_failing("mock/agent-3"))
    assert not summary.ok and summary.played == []
    (failure,) = summary.failures
    assert "seat mock-3 (model mock/agent-3): " in failure
    calls = failure.split("): ")[1].split(" LLM calls failed")[0]
    assert calls.split("/")[0] == calls.split("/")[1]  # n/n
    assert sum("started" in line for line in lines) == 1  # no further game was started
    assert _games(tmp_path / "smoke") == {}
    board = (tmp_path / "smoke" / LEADERBOARD_MD).read_text()
    assert "PARTIAL RESULTS: 0 of 8 games" in board


def test_judge_model_whose_every_call_fails_stops_the_run(tmp_path):
    summary, _ = _run(_config(), tmp_path, factory=_failing("mock/judge-fam-b"))
    (failure,) = summary.failures
    assert "judge model mock/judge-fam-b (judge family fam-b)" in failure


def _partly_failing(model, should_fail):
    """A factory whose backend fails the n-th call (per game, from 0) to ``model`` when
    ``should_fail(n)``, as when a quota runs out or rate limits outlast the retries."""

    def factory(spec):
        inner, counter = mock_backend_for(spec), itertools.count()

        class _Backend:
            def complete(self, request):
                if request.model == model and should_fail(next(counter)):
                    raise LLMError("RateLimitError: quota exceeded")
                return inner.complete(request)

        return _Backend()

    return factory


@pytest.mark.parametrize(
    ("calls", "failed", "rate", "bad"),
    [
        (0, 0, 0.05, False),
        (100, 5, 0.05, False),  # exactly at the limit is tolerated
        (100, 6, 0.05, True),
        (4, 1, 0.05, False),  # too few calls to judge a share ...
        (4, 4, 0.05, True),  # ... but every call failing always counts
        (1, 1, 0.5, True),
        (5, 1, 0.05, True),
        (5, 1, 0.2, False),
    ],
)
def test_too_many_failures(calls, failed, rate, bad):
    assert tournament.too_many_failures(calls, failed, rate) is bad


def test_seat_failing_most_calls_is_not_saved_and_a_rerun_replays_the_game(tmp_path):
    config = _config(turns=4)
    summary, _ = _run(config, tmp_path, factory=_partly_failing("mock/agent-3", lambda n: n % 5))
    assert not summary.ok and summary.played == [] and _games(tmp_path / "smoke") == {}
    (failure,) = summary.failures
    assert "seat mock-3 (model mock/agent-3): " in failure and "(limit 5% of calls" in failure
    failed, calls = map(int, failure.split("): ")[1].split(" ")[0].split("/"))
    assert calls >= 5 and 0.7 < failed / calls < 1  # most, but not all, calls failed
    assert "re-run the same command" in failure

    summary, _ = _run(config, tmp_path)  # the cause is fixed: the game is replayed
    assert summary.ok and summary.played == ["1_0"]


def test_failures_within_the_limit_are_saved_and_counted_in_health(tmp_path):
    config = _config(turns=4)
    one_failure = _partly_failing("mock/agent-3", lambda n: n == 0)
    summary, _ = _run(config, tmp_path / "strict", factory=one_failure)
    assert not summary.ok  # 1 of ~12 calls is over the default 5%

    summary, _ = _run(config, tmp_path / "lenient", factory=one_failure, max_failure_rate=0.2)
    assert summary.ok and summary.played == ["1_0"]
    (game,) = _games(tmp_path / "lenient" / "smoke").values()
    seat = next(s for s in game["health"]["seats"] if s["id"] == "mock-3")
    assert seat["llm_failed"] == 1 and seat["llm_errors"] == 1 and seat["llm_calls"] >= 5
    board = (tmp_path / "lenient" / "smoke" / LEADERBOARD_MD).read_text()
    assert "1 LLM errors" in board and "seats with failures: mock-3." in board


def test_judge_model_over_the_limit_is_not_saved(tmp_path):
    factory = _partly_failing("mock/judge-fam-b", lambda n: n % 2 == 0)
    summary, _ = _run(_config(), tmp_path, factory=factory)
    (failure,) = summary.failures
    assert "judge model mock/judge-fam-b (judge family fam-b): " in failure
    assert _games(tmp_path / "smoke") == {}


def test_max_failure_rate_must_be_a_share(tmp_path):
    with pytest.raises(ValueError, match="max_failure_rate"):
        _run(_config(), tmp_path, max_failure_rate=1.5)
    assert _games(tmp_path / "smoke") == {}


def test_crash_inside_a_game_stops_scheduling_and_keeps_finished_games(tmp_path, monkeypatch):
    real = tournament.run_game

    def run_game(world, *args, **kw):
        if world.seed == 2:
            raise ValueError("engine bug")
        return real(world, *args, **kw)

    monkeypatch.setattr(tournament, "run_game", run_game)
    summary, lines = _run(_config(seeds=(1, 2, 3)), tmp_path)
    assert summary.played == ["1_0"]
    (failure,) = summary.failures
    assert failure.startswith("game 2_0 crashed: ValueError: engine bug")
    assert sorted(_games(tmp_path / "smoke")) == ["1_0"]
    assert not any("seed 3" in line for line in lines)
    assert "1 of 3 games" in (tmp_path / "smoke" / LEADERBOARD_MD).read_text()

    monkeypatch.setattr(tournament, "run_game", real)
    summary, _ = _run(_config(seeds=(1, 2, 3)), tmp_path)  # resume after the fix
    assert summary.ok and summary.skipped == ["1_0"] and summary.played == ["2_0", "3_0"]


def test_ctrl_c_abandons_in_flight_games_quickly_and_keeps_finished_ones(tmp_path, monkeypatch):
    config = _config(seeds=(1, 2, 3, 4))
    _run(_config(seeds=(1,)), tmp_path)  # 1_0 is already finished
    started, gate, calls = threading.Event(), threading.Event(), []

    def factory(spec):
        inner = mock_backend_for(spec)

        class _Backend:
            def complete(self, request):
                calls.append(spec.key)
                if len(calls) >= 2:
                    started.set()  # both in-flight games are now mid-call
                gate.wait(5)  # ... and stay there until after Ctrl-C
                return inner.complete(request)

        return _Backend()

    real_wait, interrupted = tournament.wait, []

    def wait(fs, **kw):
        if not interrupted:
            interrupted.append(True)
            started.wait(5)
            threading.Timer(0.05, gate.set).start()  # the in-flight calls then return
            raise KeyboardInterrupt
        return real_wait(fs, **kw)

    monkeypatch.setattr(tournament, "wait", wait)
    summary, lines = _run(config, tmp_path, factory=factory, jobs=2)
    assert summary.interrupted and not summary.ok and summary.played == []
    assert summary.skipped == ["1_0"]
    assert any(line.startswith("interrupted: abandoning 2 in-flight game(s)") for line in lines)
    assert sorted(set(calls)) == ["2_0", "3_0"] and len(calls) == 2  # no call after Ctrl-C
    assert not any("seed 4" in line for line in lines)  # never started
    assert sorted(_games(tmp_path / "smoke")) == ["1_0"]
    assert "1 of 4 games" in (tmp_path / "smoke" / LEADERBOARD_MD).read_text()


def test_jobs_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="jobs"):
        _run(_config(), tmp_path, jobs=0)


# --- live model preflight (real runs only) ------------------------------------------


class FakeProvider:
    """Stands in for ``LiteLLMBackend``: mock replies, except that ``dead`` models fail."""

    dead: set[str] = set()
    requests: list = []

    def __init__(self, environ=None):
        self._inner = mock_backend_for(GameSpec(0, 0))

    def complete(self, request):
        FakeProvider.requests.append(request)
        if request.model in FakeProvider.dead:
            raise LLMError("NotFoundError: 404 model not found")
        if request.role == tournament.PREFLIGHT_ROLE:
            return BackendResponse("")  # empty text still passes
        return self._inner.complete(request)


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setattr(tournament, "LiteLLMBackend", FakeProvider)
    monkeypatch.setattr(FakeProvider, "dead", set())
    monkeypatch.setattr(FakeProvider, "requests", [])
    return FakeProvider


def _real_run(config, out):
    lines: list[str] = []
    summary = run_tournament(config, out, jobs=2, environ={}, progress=lines.append)
    return summary, lines


@pytest.mark.parametrize(
    ("dead", "who"), [("mock/agent-3", "seat mock-3"), ("mock/judge-fam-b", "judge family fam-b")]
)
def test_a_dead_model_fails_the_preflight_before_any_game(tmp_path, provider, dead, who):
    provider.dead = {dead}
    with pytest.raises(TournamentError) as info:
        _real_run(_config(seeds=(1,), rotate=True), tmp_path)
    msg = str(info.value)
    assert "no games were played" in msg and f"{dead} (used by {who})" in msg
    assert "404 model not found" in msg
    assert {r.role for r in provider.requests} == {tournament.PREFLIGHT_ROLE}
    assert len(provider.requests) == 13  # 8 seats + normalizer + 4 judges, once each
    assert _games(tmp_path / "smoke") == {}
    log = [json.loads(x) for x in (tmp_path / "smoke" / CALLS_LOG).read_text().splitlines()]
    assert {c["role"] for c in log} == {"preflight"} and len(log) == 13


def test_preflight_pings_each_distinct_model_once_then_the_run_proceeds(tmp_path, provider):
    config = _config(seeds=(1, 2))
    summary, lines = _real_run(config, tmp_path)
    assert summary.ok and sorted(summary.played) == ["1_0", "2_0"]
    pings = [r for r in provider.requests if r.role == tournament.PREFLIGHT_ROLE]
    assert provider.requests[: len(pings)] == pings  # before any game call
    assert sorted(r.model for r in pings) == sorted(tournament.model_users(config))
    assert all(r.max_tokens is None for r in pings)
    seat_ping = next(r for r in pings if r.model == "mock/agent-1")
    assert seat_ping.temperature == config.game.agent_temperature
    assert any("checking 13 models" in line for line in lines)
    run_dir = tmp_path / "smoke"  # real provider path: not labelled as a mock run
    assert json.loads((run_dir / MANIFEST).read_text())["mock"] is False
    assert all(g["mock"] is False for g in _games(run_dir).values())
    assert "MOCK RUN" not in (run_dir / LEADERBOARD_MD).read_text()

    provider.requests = []
    summary, _ = _real_run(config, tmp_path)  # nothing left to play: no ping, no cost
    assert summary.skipped == ["1_0", "2_0"] and provider.requests == []


def test_model_users_groups_every_use_of_a_shared_model():
    users = tournament.model_users(load_config(ROOT / "config" / "dev.yaml"))
    assert list(users) == ["anthropic/claude-haiku-5-5"]
    (who,) = users.values()
    assert who[:2] == ["seat h1", "seat h2"] and "normalizer" in who
    assert "judge family f4" in who and len(who) == 8 + 1 + 4
