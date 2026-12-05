"""Read an ASPIRE `cap_harness` run folder into an `Episode`.

Uses `episode/steps.jsonl` (robot state per step), `trace/events.jsonl` (program spans with
simulator times), `source/program-result.json` (per-call ok / failure code, program result),
`media/keyframes/*/agentview.png`, and `outcome.json` + `run.json` for the label and seed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from skillwatch.trace import Call, Episode, Label, Step


def _arr(v: Any) -> tuple[float, ...]:
    if isinstance(v, dict) and "$array_inline" in v:
        v = v["$array_inline"]
    return tuple(float(x) for x in (v or ()))


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _steps(path: Path, arm: str) -> list[Step]:
    steps = []
    if not path.exists():
        return steps
    with path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            rs = d.get("robot_state") or {}
            pose = (rs.get("end_effector_poses") or {}).get(arm) or {}
            steps.append(
                Step(
                    t=float(d.get("simulator_time_s", rs.get("timestamp_s", 0.0))),
                    ee_pos=_arr(pose.get("position")),
                    ee_quat=_arr(pose.get("quaternion_wxyz")),
                    gripper=(rs.get("gripper_positions") or {}).get(arm),
                    q=_arr((rs.get("joint_positions") or {}).get(arm)),
                    qd=_arr((rs.get("joint_velocities") or {}).get(arm)),
                    ok=bool(d.get("ok", True)),
                )
            )
    return steps


def _calls(run: Path) -> list[Call]:
    spans: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    events = run / "trace" / "events.jsonl"
    if events.exists():
        with events.open(encoding="utf-8") as f:
            for line in f:
                e = json.loads(line)
                if e.get("category") != "program":
                    continue
                sid = e["span_id"]
                if e["event"] == "span_start":
                    spans[sid] = {"tool": e["name"], "t_start": e.get("simulator_time_s")}
                    order.append(sid)
                elif e["event"] == "span_end" and sid in spans:
                    spans[sid]["t_end"] = e.get("simulator_time_s")
                    spans[sid]["ok"] = bool(e.get("ok", True))
    traces = _read_json(run / "source" / "program-result.json").get("calls", [])
    calls = []
    for i, sid in enumerate(order):
        s = spans[sid]
        tr = traces[i] if i < len(traces) and traces[i].get("tool") == s["tool"] else {}
        calls.append(
            Call(
                index=i,
                tool=s["tool"],
                t_start=s.get("t_start"),
                t_end=s.get("t_end"),
                ok=bool(tr.get("ok", s.get("ok", True))),
                failure_code=tr.get("failure_code"),
                error=tr.get("error_message"),
            )
        )
    return calls


def _vision(run: Path) -> list[dict]:
    """Monitor-camera features cached next to the run (collector layout: <out>/monitor/)."""
    from skillwatch.vision import load_vision

    for parent in [run, *list(run.parents)[:6]]:
        if (parent / "monitor" / "vision.jsonl").exists():
            return load_vision(parent)
    return []


def load_run(run: Path, arm: str = "primary") -> Episode:
    run = Path(run)
    outcome = _read_json(run / "outcome.json")
    meta = _read_json(run / "run.json")
    pres = _read_json(run / "source" / "program-result.json")
    program = run / "source" / "program.py"
    sha = hashlib.sha256(program.read_bytes()).hexdigest()[:12] if program.exists() else None
    result = dict(pres.get("result") or {}) if isinstance(pres.get("result"), dict) else {}
    result["_ok"] = pres.get("ok", outcome.get("program_ok", True))
    result["_error"] = pres.get("error") or outcome.get("error")
    kf_dir = run / "media" / "keyframes"
    keyframes = sorted(kf_dir.glob("*/agentview.png")) if kf_dir.exists() else []
    label = None
    if "task_success" in outcome:
        label = Label(
            success=bool(outcome["task_success"]),
            program_error=outcome.get("termination_reason") == "program_error"
            or not outcome.get("program_ok", True),
        )
    task = None
    stdout = pres.get("stdout") or ""
    for line in stdout.splitlines():
        if line.startswith("task language:"):
            task = line.split(":", 1)[1].strip()
            break
    return Episode(
        id=meta.get("run_id", run.name),
        steps=_steps(run / "episode" / "steps.jsonl", arm),
        calls=_calls(run),
        task=task or meta.get("task_name"),
        program_sha=sha,
        seed=meta.get("seed"),
        result=result,
        keyframes=keyframes,
        path=run,
        label=label,
        vision=_vision(run),
    )


def find_runs(root: Path) -> Iterator[Path]:
    """Every ASPIRE run folder below `root` that has an outcome and a step log."""
    for outcome in sorted(Path(root).rglob("outcome.json")):
        run = outcome.parent
        if (run / "episode" / "steps.jsonl").exists() and (run / "trace" / "events.jsonl").exists():
            yield run
