# bartertown

LLM agents start with a paperclip and a bag of junk,
then barter, bid, craft, and chase viral trends to trade up. A blind, multi-family judge
panel decides who won.

**Seats:** 8 agents from Claude, OpenAI, Gemini, Grok, and DeepSeek.
**Format:** duplicate tournament: each world seed is replayed 8 times with seats rotated,
so every model plays every starting hand and luck cancels out.
**Scores:** *Satisfaction* (value of your stuff by your own private preferences) and
*Impressiveness* (pairwise, leave-one-out judge panel).

See [`CLAUDE.md`](CLAUDE.md) for the full game spec and [`SETUP.md`](SETUP.md) for the
agent-driven development workflow.

## Quick start

```bash
uv sync
uv run pytest -q
uv run paperclip smoke                               # mock agents, no API keys
uv run paperclip run --config config/dev.yaml        # all-Haiku table, cheap
uv run paperclip run --config config/tournament.yaml # full 24-game tournament
uv run paperclip report results/main-v1              # rebuild leaderboards from game files
```

`run` writes `results/<run_id>/` (`games/<seed>_<rot>.json`, `calls.jsonl`, `leaderboard.md`,
`leaderboard.csv`) and resumes: re-running skips finished games. Before playing it checks
the API keys and makes one call to each distinct model. It plays `--jobs` games at once
(default 8) and stops, without saving the game, if a model fails more than
`--max-failure-rate` (default 5%) of its calls in a game. Ctrl-C abandons in-flight games
and exits 130; re-run to resume. `--mock` tries a config end to end on the mock provider (no
keys, no cost; results go to `results/<run_id>-mock/`, labelled as a mock run).
