"""Backend adapters: each turns one run folder into a `skillwatch.trace.Episode`.

`find_runs(root)` finds run folders of every known kind below `root`; `load(run)` picks the adapter.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from skillwatch.adapters.aspire import load_run as load_aspire
from skillwatch.adapters.humanoid_replay import is_humanoid_replay, load_humanoid_replay
from skillwatch.adapters.native import is_native, load_native
from skillwatch.trace import Episode


def is_aspire(run: Path) -> bool:
    return (run / "outcome.json").exists() and (run / "episode" / "steps.jsonl").exists()


def kind(run: Path) -> str | None:
    if is_native(run):
        return "native"
    if is_aspire(run):
        return "aspire"
    if is_humanoid_replay(run):
        return "humanoid_replay"
    return None


def load(run: Path) -> Episode:
    k = kind(Path(run))
    if k == "native":
        return load_native(run)
    if k == "aspire":
        return load_aspire(run)
    if k == "humanoid_replay":
        return load_humanoid_replay(run)
    raise ValueError(f"{run}: no adapter recognises this folder")


def find_runs(root: Path) -> Iterator[Path]:
    """Every run folder below `root` that some adapter can read (sorted, no nesting)."""
    seen: set[Path] = set()
    markers = ("outcome.json", "episode.json", "summary.json")
    for marker in markers:
        for f in Path(root).rglob(marker):
            run = f.parent
            if run not in seen and kind(run) is not None:
                seen.add(run)
    yield from sorted(seen)
