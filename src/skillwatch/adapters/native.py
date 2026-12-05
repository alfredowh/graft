"""skillwatch's own episode format (`schema: skillwatch.episode/v1`, one `episode.json` per run).

Any backend can write it directly; see `scripts/humanoid_cansort.py` for an example.
"""

from __future__ import annotations

import json
from pathlib import Path

from skillwatch.trace import Call, Episode, Label, Step

SCHEMA = "skillwatch.episode/v1"


def is_native(run: Path) -> bool:
    return (run / "episode.json").exists()


def load_native(run: Path) -> Episode:
    d = json.loads((Path(run) / "episode.json").read_text(encoding="utf-8"))
    if d.get("schema") != SCHEMA:
        raise ValueError(f"{run}: not a {SCHEMA} file")
    steps = [
        Step(
            t=float(s["t"]),
            ee_pos=tuple(s.get("ee_pos", ())),
            ee_quat=tuple(s.get("ee_quat", ())),
            gripper=s.get("gripper"),
            q=tuple(s.get("q", ())),
            qd=tuple(s.get("qd", ())),
            ok=bool(s.get("ok", True)),
        )
        for s in d["steps"]
    ]
    calls = [
        Call(
            index=int(c["index"]),
            tool=c["tool"],
            t_start=c.get("t_start"),
            t_end=c.get("t_end"),
            ok=bool(c.get("ok", True)),
            failure_code=c.get("failure_code"),
            error=c.get("error"),
        )
        for c in d["calls"]
    ]
    lab = d.get("label")
    return Episode(
        id=d["id"],
        steps=steps,
        calls=calls,
        task=d.get("task"),
        program_sha=d.get("program_sha"),
        seed=d.get("seed"),
        result=dict(d.get("result") or {}),
        keyframes=[Path(p) for p in d.get("keyframes", [])],
        path=Path(run),
        label=Label(bool(lab["success"]), bool(lab.get("program_error", False))) if lab else None,
    )
