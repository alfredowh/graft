# GRAFT: instructions for coding agents

This file is the single source of truth for any AI coding agent in this repo (Claude Code, Codex,
Copilot, Cursor, ...). `CLAUDE.md` only points here.

## Project

GRAFT (Generative Recovery And Fallback Trees): agents build robot behavior trees, monitor them,
and graft tested recovery branches onto them. Read [README.md](README.md) and
[docs/architecture.md](docs/architecture.md) first.

Rules that follow from the design:

- Never let a generated program move the robot before it passed a twin rehearsal.
- Trees decide from perception; simulator truth is for evaluation only.
- No training code for the code model; recoveries improve through context, not weights.
- Every model call goes through a cache, a ledger (tokens, cost) and a hard budget.
- Numbers in docs come from logged runs under `data/`, with the run path.
- Robot-specific code goes behind `graft.robot.RobotCell`; do not add new G1 assumptions to the
  tree runtime.

## Environment

- Python via [uv](https://docs.astral.sh/uv/) only: `uv sync`, `uv run ...`, `uv add <pkg>`.
  Never pip, venv or conda; never edit `uv.lock` by hand.
- `uv run python -m graft.assets fetch` once for the object meshes; `git submodule update --init`
  for `third_party/unitree_rl_gym`.
- Rendering needs `MUJOCO_GL=egl` (or `osmesa` without a GPU).
- Optional: `uv sync --group vla` for SmolVLA and the walking-policy check.

## Commands

| Task | Command |
|---|---|
| Tests | `uv run pytest` |
| Lint / format | `uv run ruff check .` / `uv run ruff format .` |
| Studio | `MUJOCO_GL=egl uv run python -m graft.cell_studio --port 8800` |
| One job | `MUJOCO_GL=egl uv run python -m graft.bt_spec --template job_bowl_pack --seed 1000` |

Run lint and tests before every commit and report the real result.

## Layout

- `src/graft/` package; `src/graft/studio_web/` studio pages; `src/skillwatch/` runtime monitor
  (numpy only, usable on its own, CLI `uv run skillwatch`)
- `tests/` pytest; `scripts/` standalone checks; `dev/` experiment scripts (not part of the API)
- `docs/` final docs; `docs/images/` figures; `docs/dev/` local notes (gitignored, never linked)
- `data/` runs and models (gitignored); `third_party/` submodules and fetched assets

## Conventions

- `pathlib.Path`, `encoding="utf-8"`, type hints on public functions, ruff formatting.
- Small focused commits with a message that says what and why; never commit `.env`, data, meshes
  or videos; never force-push.
