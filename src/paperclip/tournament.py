"""Tournament runner (CLAUDE.md §2): seeds x seat rotations, resumable, games run concurrently.

Each finished game is written atomically to ``<out>/<run_id>/games/<seed>_<rot>.json`` (see
``game_record`` for the schema); a re-run skips those games. Every LLM call is appended to
``<out>/<run_id>/calls.jsonl``. Leaderboards are rebuilt from the game files by
``paperclip.report`` after every run, including a failed or partial one.

Fail fast: missing API keys (``preflight_keys``) or a model that cannot answer one call
(``preflight_models``) stop a real run before any game starts; a seat or judge model that
failed too many of its calls in a game stops the run without writing that game
(``unhealthy_models``), as does any unexpected exception inside a game.
"""

import hashlib
import json
import os
import tempfile
import threading
import time
import traceback
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from paperclip import report
from paperclip.agents.llm import LLMAgent, mock_agent_backend
from paperclip.config import Config, GameSettings, JudgeSettings, PanelJudge, Seat
from paperclip.config import TournamentSettings as _Tournament
from paperclip.engine import GameState, run_game
from paperclip.judges import LLMAppraiser, register_mock_judges, score_game
from paperclip.llm.client import (
    API_KEY_ENV_VARS,
    Backend,
    Completion,
    LiteLLMBackend,
    LLMClient,
    LLMError,
    MissingAPIKeyError,
    _redact,
    require_api_key,
)
from paperclip.llm.mock import MockBackend
from paperclip.rng import derive_seed
from paperclip.scoring import GameScores
from paperclip.world import Anchor, CatalogItem, generate_world, load_anchors, load_catalog
from paperclip.world import rotate_seats as _rotate

SCHEMA_VERSION = 1
GAMES_DIR = "games"
CALLS_LOG = "calls.jsonl"
MANIFEST = "manifest.json"
# A game is not saved when a seat or judge model failed more than this share of its calls in
# it (``--max-failure-rate``); the share is only judged from MIN_CALLS_FOR_RATE calls up.
MAX_FAILURE_RATE = 0.05
MIN_CALLS_FOR_RATE = 5
# Per-seat event types counted into the game's health block.
COUNTED_EVENTS = ("agent_error", "invalid_action", "invalid_bid", "invalid_craft", "craft_failed")

Progress = Callable[[str], None]
BackendFactory = Callable[["GameSpec"], Backend]


class TournamentError(Exception):
    """An expected failure that stops a run; its message is shown without a traceback."""


@dataclass(frozen=True, order=True)
class GameSpec:
    seed: int
    rotation: int

    @property
    def key(self) -> str:
        return f"{self.seed}_{self.rotation}"


def game_specs(config: Config) -> list[GameSpec]:
    """Every game of the tournament: each seed once per rotation (8 with ``rotate_seats``)."""
    rotations = range(len(config.seats)) if config.tournament.rotate_seats else range(1)
    return [GameSpec(seed, k) for seed in config.tournament.seeds for k in rotations]


def preflight_keys(config: Config, environ: Mapping[str, str] | None = None) -> None:
    """Raise ``TournamentError`` naming every unset provider key a seat or judge model needs."""
    models = [s.model for s in config.seats] + [config.judges.normalizer]
    models += [j.model for j in config.judges.panel]
    missing: dict[str, list[str]] = {}
    for model in dict.fromkeys(models):
        try:
            require_api_key(model, environ)
        except MissingAPIKeyError:
            var = API_KEY_ENV_VARS[model.split("/", 1)[0]]
            missing.setdefault(var, []).append(model)
    if missing:
        lines = [f"  {var} (needed by {', '.join(ms)})" for var, ms in sorted(missing.items())]
        raise TournamentError(
            "missing API keys; no games were played. Set these environment variables:\n"
            + "\n".join(lines)
        )


PREFLIGHT_ROLE = "preflight"
PREFLIGHT_MESSAGES = ({"role": "user", "content": "Reply with the single word: OK"},)


def judge_users(judges: JudgeSettings) -> dict[str, list[str]]:
    """Each distinct judge model string -> its roles (normalizer, judge families)."""
    users: dict[str, list[str]] = {judges.normalizer: ["normalizer"]}
    for j in judges.panel:
        users.setdefault(j.model, []).append(f"judge family {j.family}")
    return users


def model_users(config: Config) -> dict[str, list[str]]:
    """Each distinct model string -> who uses it (seat ids, normalizer, judge families)."""
    users: dict[str, list[str]] = {}
    for s in config.seats:
        users.setdefault(s.model, []).append(f"seat {s.id}")
    for model, roles in judge_users(config.judges).items():
        users.setdefault(model, []).extend(roles)
    return users


def preflight_models(config: Config, client: LLMClient, progress: Progress) -> None:
    """One tiny real call per distinct model before any game, so a wrong model id, a revoked
    or unfunded key or a retired model costs ~one call per model, not whole games.

    Output is not capped (reasoning models return empty text under small caps); any reply
    that is not an error passes, even an empty one. The temperature is the one the model is
    first used with, so a model that rejects it fails here too.
    """
    seat_models = {s.model for s in config.seats}
    failed = []
    users = model_users(config)
    progress(f"checking {len(users)} models with one call each")
    for model, who in users.items():
        temperature = (
            config.game.agent_temperature if model in seat_models else config.judges.temperature
        )
        try:
            client.complete(model, PREFLIGHT_MESSAGES, temperature=temperature, role=PREFLIGHT_ROLE)
        except Exception as e:  # LLMError text is already redacted; redact again to be sure
            error = _redact(f"{type(e).__name__}: {e}")[:300]
            failed.append(f"  {model} (used by {', '.join(who)}): {error}")
    if failed:
        raise TournamentError(
            "model check failed; no games were played. These models did not answer:\n"
            + "\n".join(failed)
        )


def mock_backend_for(spec: GameSpec) -> MockBackend:
    """A fresh mock backend (agents and judges) seeded from the game, so mock results do not
    depend on which thread or in what order games run."""
    seed = derive_seed(spec.seed, f"mock-backend:{spec.rotation}")
    return register_mock_judges(mock_agent_backend(seed=seed))


def smoke_config() -> Config:
    """Built-in settings for ``paperclip smoke``: one short game, 8 mock seats in 4 families."""
    families = ["fam-a", "fam-b", "fam-c", "fam-d"]
    return Config(
        tournament=_Tournament(run_id="smoke", seeds=[1], rotate_seats=False),
        game=GameSettings(
            turns=4,
            starting_items_per_agent=4,
            starting_value_ceiling=15,
            auction_items_per_turn=1,
            trade_rounds_per_turn=1,
            trend_shock_every=2,
            craft_value_cap=1.5,
            history_window=20,
            agent_temperature=0.7,
        ),
        seats=[
            Seat(id=f"mock-{i + 1}", family=families[i // 2], model=f"mock/agent-{i + 1}")
            for i in range(8)
        ],
        judges=JudgeSettings(
            normalizer="mock/normalizer",
            panel=[PanelJudge(family=f, model=f"mock/judge-{f}") for f in families],
        ),
    )


def config_fingerprint(
    config: Config, catalog: Sequence[CatalogItem], anchors: Sequence[Anchor]
) -> str:
    """Hash of everything that shapes a game except its seed: game settings, seats, judges,
    item catalog and anchors. Games played under another fingerprint are never mixed in."""
    payload = {
        "game": config.game.model_dump(mode="json"),
        "seats": [s.model_dump(mode="json") for s in config.seats],
        "judges": config.judges.model_dump(mode="json"),
        "catalog": [c.model_dump(mode="json") for c in catalog],
        "anchors": [a.model_dump(mode="json") for a in anchors],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


class RunAborted(LLMError):
    """An LLM call skipped because the run was interrupted (agents pass, judges drop)."""


class CallTally:
    """Wraps an ``LLMClient`` (same ``complete`` signature) and counts calls per model.

    Once ``abort`` is set (the run was interrupted) every call fails at once with
    ``RunAborted`` without reaching the provider, so an abandoned game runs out in moments.
    """

    FIELDS = ("calls", "failed", "prompt_tokens", "completion_tokens", "cost_usd")

    def __init__(self, client: LLMClient, abort: threading.Event | None = None) -> None:
        self._client = client
        self._abort = abort
        self.by_model: dict[str, Counter] = {}

    def complete(self, model: str, messages, **kw) -> Completion:
        if self._abort is not None and self._abort.is_set():
            raise RunAborted("the run was interrupted")
        tally = self.by_model.setdefault(model, Counter())
        tally["calls"] += 1
        try:
            out = self._client.complete(model, messages, **kw)
        except Exception:
            tally["failed"] += 1
            raise
        tally["prompt_tokens"] += out.prompt_tokens
        tally["completion_tokens"] += out.completion_tokens
        tally["cost_usd"] += out.cost_usd or 0.0
        return out

    def summary(self, model: str | None = None) -> dict:
        """Totals for ``model``, or summed over every model."""
        counters = [self.by_model.get(model, Counter())] if model else self.by_model.values()
        total = sum(counters, Counter())
        return {
            k: round(float(total[k]), 6) if k == "cost_usd" else int(total[k]) for k in self.FIELDS
        }


# --- one game -----------------------------------------------------------------------


def _item_json(state: GameState, item_id: str) -> dict:
    it = state.items[item_id]
    return {
        "id": it.id,
        "name": it.name,
        "category": it.category,
        "description": it.description,
        "value": state.values[item_id],
        "crafted": it.crafted,
    }


def _holders(state: GameState) -> dict[str, int | str]:
    held: dict[str, int | str] = {i: "reserve" for i in state.reserve}
    for seat, inv in enumerate(state.inventories):
        held.update(dict.fromkeys(inv, seat))
    return held


def game_record(
    spec: GameSpec,
    seats: Sequence[Seat],
    state: GameState,
    scores: GameScores,
    agents: Sequence[LLMAgent],
    seat_tallies: Sequence[CallTally],
    judge_tally: CallTally,
    fingerprint: str,
    judges: JudgeSettings,
) -> dict:
    """The per-game JSON: everything needed to rebuild leaderboards and write highlights.

    Seat-indexed lists (``seats``, ``preferences``, ``final_inventories``, ``scores``,
    ``health.seats``) are by seat position; ``seats[i].id`` says which model played it.
    ``items`` covers every item instance ever in the game (dealt, reserve, crafted, destroyed)
    with its catalog value, final value and final holder (seat, "reserve", or null if crafted
    away). ``events`` is the full hidden engine log. Only ``volatile`` varies between runs.
    The runner adds ``mock`` (true when played on the mock provider) before saving.
    """
    events = state.events
    per_seat = [Counter() for _ in seats]
    for e in events:
        if e["type"] in COUNTED_EVENTS:
            per_seat[e["seat"]][e["type"]] += 1
        elif e["type"] == "offer" and e["outcome"] == "invalid":
            per_seat[e["from_seat"]]["invalid_offer"] += 1
    health_seats = []
    for pos, (seat, agent, tally) in enumerate(zip(seats, agents, seat_tallies, strict=True)):
        usage = tally.summary()
        health_seats.append(
            {
                "seat": pos,
                "id": seat.id,
                "model": seat.model,
                "llm_calls": usage["calls"],
                "llm_failed": usage["failed"],
                "retries": agent.stats["retries"],
                "fallbacks": agent.stats["fallbacks"],
                "llm_errors": agent.stats["llm_errors"],
                **{k: per_seat[pos][k] for k in (*COUNTED_EVENTS, "invalid_offer")},
                "prompt_tokens": usage["prompt_tokens"],
                "completion_tokens": usage["completion_tokens"],
                "cost_usd": usage["cost_usd"],
            }
        )
    crafts = [e for e in events if e["type"] == "craft"]
    auctions = [e for e in events if e["type"] == "auction"]
    holders = _holders(state)
    return {
        "schema_version": SCHEMA_VERSION,
        "seed": spec.seed,
        "rotation": spec.rotation,
        "config_fingerprint": fingerprint,
        "turns": state.turn,
        "seats": [{"seat": i, **s.model_dump(mode="json")} for i, s in enumerate(seats)],
        "preferences": [dict(p) for p in state.world.preferences],
        "final_inventories": [[_item_json(state, i) for i in inv] for inv in state.inventories],
        "items": {
            i: {
                **_item_json(state, i),
                "catalog_id": it.catalog_id,
                "initial_value": it.base_value,
                "crafted_by": it.crafted_by,
                "lineage": list(it.lineage),
                "holder": holders.get(i),
            }
            for i, it in state.items.items()
        },
        "scores": scores.to_dict(),
        "counts": {
            "trades": len(state.ticker),
            "offers": sum(e["type"] == "offer" for e in events),
            "auctions": len(auctions),
            "auctions_won": sum(e["winner"] is not None for e in auctions),
            "crafts": len(crafts),
        },
        "health": {
            "seats": health_seats,
            "judges": {
                m: {**judge_tally.summary(m), "used_by": judge_users(judges).get(m, [])}
                for m in judge_tally.by_model
            },
            "dropped_judge_votes": sum(len(e["dropped"]) for e in crafts)
            + sum(len(p.dropped) for p in scores.pairs),
            "unjudged_pairs": sum(bool(p.note) for p in scores.pairs),
        },
        "events": events,
        "volatile": {},  # filled by the runner: wall-clock fields that differ between runs
    }


def too_many_failures(calls: int, failed: int, max_failure_rate: float) -> bool:
    """Every call failed, or (with at least ``MIN_CALLS_FOR_RATE`` calls) the failed share
    is above ``max_failure_rate``. Fewer calls than that only fail the all-failed rule, so a
    model asked twice is not condemned by one unlucky error."""
    if not failed:
        return False
    return failed == calls or (calls >= MIN_CALLS_FOR_RATE and failed / calls > max_failure_rate)


def unhealthy_models(record: Mapping, max_failure_rate: float = MAX_FAILURE_RATE) -> list[str]:
    """Seats and judge models whose LLM calls failed too often in this game for its results
    to stand (see ``too_many_failures``)."""
    bad = [
        f"seat {s['id']} (model {s['model']}): {s['llm_failed']}/{s['llm_calls']} LLM calls failed"
        for s in record["health"]["seats"]
        if too_many_failures(s["llm_calls"], s["llm_failed"], max_failure_rate)
    ]
    bad += [
        f"judge model {model} ({', '.join(h['used_by'])}): {h['failed']}/{h['calls']} LLM calls "
        "failed"
        for model, h in record["health"]["judges"].items()
        if too_many_failures(h["calls"], h["failed"], max_failure_rate)
    ]
    return bad


def play_game(
    config: Config,
    spec: GameSpec,
    backend: Backend,
    *,
    calls_log: Path | None,
    catalog: Sequence[CatalogItem],
    anchors: Sequence[Anchor],
    fingerprint: str,
    abort: threading.Event | None = None,
) -> dict:
    """Play and score one game with fresh agents and judges; return its record. Once
    ``abort`` is set, the game's remaining LLM calls are skipped (its record is garbage)."""
    seats = _rotate(config.seats, spec.rotation)
    world = generate_world(spec.seed, config.game, len(seats), list(catalog))
    client = LLMClient(backend, calls_log)
    seat_tallies = [CallTally(client, abort) for _ in seats]
    temperature = config.game.agent_temperature
    agents = [LLMAgent(t, s.model, temperature) for t, s in zip(seat_tallies, seats, strict=True)]
    judge_tally = CallTally(client, abort)
    appraiser = LLMAppraiser.for_seats(judge_tally, config.judges, seats, anchors=anchors)
    state = run_game(world, config.game, agents, appraiser)
    scores = score_game(state, seats, judge_tally, config.judges, anchors)
    return game_record(
        spec, seats, state, scores, agents, seat_tallies, judge_tally, fingerprint, config.judges
    )


# --- files --------------------------------------------------------------------------


def write_json_atomic(path: Path, data: object) -> None:
    """Write via a hidden temp file in the same directory, then rename: a reader (or a
    resumed run) sees either no file or the complete file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)  # mkstemp creates 0600; results are meant to be shared
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def finished_games(games_dir: Path, fingerprint: str, progress: Progress) -> set[str]:
    """Keys of the complete game files in ``games_dir``. An unreadable file is replayed; a
    game from another config or schema stops the run rather than being mixed in."""
    done = set()
    for path in sorted(games_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            version, fp = data["schema_version"], data["config_fingerprint"]
        except (OSError, ValueError, TypeError, KeyError):
            progress(f"warning: {path} is not a readable game file; ignored (replayed if due)")
            continue
        if version != SCHEMA_VERSION or fp != fingerprint:
            raise TournamentError(
                f"{path} was played with a different config or schema "
                f"(fingerprint {fp}, schema {version}; this run: {fingerprint}, "
                f"schema {SCHEMA_VERSION}). Use a new tournament.run_id or another --out."
            )
        done.add(path.stem)
    return done


# --- the run ------------------------------------------------------------------------


@dataclass
class RunSummary:
    run_dir: Path
    expected: int
    skipped: list[str] = field(default_factory=list)
    played: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    interrupted: bool = False  # Ctrl-C: in-flight games were abandoned

    @property
    def ok(self) -> bool:
        return not self.failures and not self.interrupted


def run_tournament(
    config: Config,
    out: str | Path,
    *,
    jobs: int = 8,
    backend_factory: BackendFactory | None = None,
    environ: Mapping[str, str] | None = None,
    progress: Progress = print,
    max_failure_rate: float = MAX_FAILURE_RATE,
) -> RunSummary:
    """Play every unfinished game of the tournament, then rebuild the leaderboards.

    ``backend_factory`` gives each game its backend; ``None`` means real providers, after a
    preflight API-key check and, if any game is left to play, one live call per distinct
    model (``TournamentError`` if either fails). Up to ``jobs`` games run at once. A game in
    which a seat or judge model failed too many calls (``unhealthy_models``) is not saved and
    counts as failed. After the first failed game no new game starts; the in-flight ones
    finish.
    """
    if jobs < 1:
        raise ValueError("jobs must be >= 1")
    if not 0 <= max_failure_rate <= 1:
        raise ValueError("max_failure_rate must be between 0 and 1")
    real: Backend | None = None
    if backend_factory is None:
        preflight_keys(config, environ)
        real = LiteLLMBackend(environ)
        backend_factory = lambda spec: real  # noqa: E731 - stateless, safe to share

    catalog, anchors = load_catalog(), load_anchors()
    fingerprint = config_fingerprint(config, catalog, anchors)
    run_dir = Path(out) / config.tournament.run_id
    games_dir = run_dir / GAMES_DIR
    games_dir.mkdir(parents=True, exist_ok=True)
    specs = game_specs(config)
    done = finished_games(games_dir, fingerprint, progress)
    write_json_atomic(
        run_dir / MANIFEST,
        {
            "schema_version": SCHEMA_VERSION,
            "run_id": config.tournament.run_id,
            "config_fingerprint": fingerprint,
            "seats": [s.model_dump(mode="json") for s in config.seats],
            "games": [s.key for s in specs],
            "mock": real is None,  # not real model results: the report says so on top
        },
    )

    summary = RunSummary(run_dir=run_dir, expected=len(specs))
    summary.skipped = [s.key for s in specs if s.key in done]
    todo = [s for s in specs if s.key not in done]
    progress(
        f"run {config.tournament.run_id}: {len(specs)} games, {len(summary.skipped)} already "
        f"finished, {len(todo)} to play, {min(jobs, max(len(todo), 1))} at a time"
    )
    if real is not None and todo:
        preflight_models(config, LLMClient(real, run_dir / CALLS_LOG), progress)
    lock = threading.Lock()
    abort = threading.Event()

    def say(msg: str) -> None:
        with lock:
            progress(msg)

    def play(spec: GameSpec) -> None:
        label = f"[seed {spec.seed} rot {spec.rotation}]"
        say(f"{label} started")
        start = time.perf_counter()
        record = play_game(
            config,
            spec,
            backend_factory(spec),
            calls_log=run_dir / CALLS_LOG,
            catalog=catalog,
            anchors=anchors,
            fingerprint=fingerprint,
            abort=abort,
        )
        elapsed = time.perf_counter() - start
        if abort.is_set():
            return  # abandoned mid-game: its remaining calls were skipped, never save it
        if bad := unhealthy_models(record, max_failure_rate):
            raise TournamentError(
                "; ".join(bad) + f" (limit {max_failure_rate:.0%} of calls per game). "
                "Game not saved: fix the cause (model id, key, quota, rate limit) and re-run "
                "the same command; finished games are kept and this game is replayed."
            )
        record["mock"] = real is None
        record["volatile"] = {
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "elapsed_s": round(elapsed, 3),
        }
        write_json_atomic(games_dir / f"{spec.key}.json", record)
        with lock:
            summary.played.append(spec.key)
            finished = len(summary.played) + len(summary.skipped)
            progress(f"{label} finished in {elapsed:.1f}s ({finished}/{len(specs)} games done)")

    try:
        summary.failures = _run_all(todo, play, jobs, say, abort)
    except KeyboardInterrupt:
        summary.interrupted = True
    for warning in report.write_leaderboards(run_dir).warnings:
        progress(f"warning: {warning}")
    return summary


def _run_all(
    todo: Sequence[GameSpec],
    play: Callable[[GameSpec], None],
    jobs: int,
    say: Progress,
    abort: threading.Event,
) -> list[str]:
    """Run ``play`` over ``todo`` with at most ``jobs`` in flight; stop scheduling at the first
    failure. Returns one message per failed game.

    On Ctrl-C: set ``abort`` (each in-flight game finishes its current LLM call, then skips
    the rest and is not saved), wait the moments that takes, and re-raise.
    """
    failures: list[str] = []
    queue = iter(todo)
    pool = ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="game")
    running = {}

    def submit_next() -> None:
        spec = next(queue, None)
        if spec is not None:
            running[pool.submit(play, spec)] = spec

    try:
        for _ in range(jobs):
            submit_next()
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                spec = running.pop(future)
                label = f"[seed {spec.seed} rot {spec.rotation}]"
                try:
                    future.result()
                except TournamentError as e:
                    failures.append(f"game {spec.key}: {e}")
                    say(f"{label} FAILED; no new games will start")
                except Exception as e:
                    trace = "".join(traceback.format_exception(e)).rstrip()
                    failures.append(f"game {spec.key} crashed: {type(e).__name__}: {e}\n{trace}")
                    say(f"{label} CRASHED; no new games will start")
                if not failures:
                    submit_next()
    except KeyboardInterrupt:
        abort.set()
        say(
            f"interrupted: abandoning {len(running)} in-flight game(s), which will not be saved; "
            "finished games are saved. Re-run the same command to resume."
        )
        wait(running)  # quick: every remaining LLM call of those games is skipped
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return failures


def calls_summary(calls_log: Path) -> dict:
    """Totals over ``calls.jsonl``: calls, failed calls, estimated cost, unpriced calls, and
    unreadable lines (e.g. one cut short when the process was killed mid-append), which are
    skipped."""
    totals = {"calls": 0, "failed": 0, "cost_usd": 0.0, "unpriced": 0, "unreadable": 0}
    if not calls_log.exists():
        return totals
    for line in calls_log.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise ValueError("not an object")
            cost = rec.get("cost_usd")
            if cost is not None:
                cost = float(cost)
        except (ValueError, TypeError):
            totals["unreadable"] += 1
            continue
        totals["calls"] += 1
        if not rec.get("ok", False):
            totals["failed"] += 1
        elif cost is None:
            totals["unpriced"] += 1
        else:
            totals["cost_usd"] += cost
    return totals
