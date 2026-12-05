"""GR1 humanoid replay runs (ANTS `tools/hurobo_to_gr1.py`: `steps.jsonl` + `summary.json`).

Mapping, and what is left out on purpose:
- Each `phase` segment (reach, approach, move_in, close, carry, open, retreat) becomes one call.
  `close` and `open` map to close_gripper / open_gripper so call keys anchor on them like on the
  Franka; the other phases keep their names.
- `ee_pos` is the reached right grip-site position (world frame); no orientation is logged.
- `gripper` is the hand-object touch flag (1.0 while the hand touches the bowl): a tactile signal a
  real hand could sense. The commanded hand targets are deterministic and carry no information.
- Joint positions and velocities are not logged, so L0 joint checks and the peak-speed feature
  have nothing to read.
- Object poses (`bowl_pos`, tilt, pad contact) are simulator ground truth and are NOT given to the
  monitor; only the label uses them (summary.json `success`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from skillwatch.trace import Call, Episode, Label, Step

DT = 0.05  # 20 Hz control
PHASE_TOOL = {"close": "close_gripper", "open": "open_gripper"}


def is_humanoid_replay(run: Path) -> bool:
    return (run / "summary.json").exists() and (run / "steps.jsonl").exists()


def load_humanoid_replay(run: Path) -> Episode:
    run = Path(run)
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (run / "steps.jsonl").read_text("utf-8").splitlines() if x]
    steps: list[Step] = []
    calls: list[Call] = []
    cur, start = None, 0.0
    for r in rows:
        t = round(float(r["step"]) * DT, 4)
        steps.append(
            Step(
                t=t,
                ee_pos=tuple(r.get("site_reached") or ()),
                ee_quat=(),
                gripper=1.0 if r.get("hand_bowl_contact") else 0.0,
                q=(),
                qd=(),
            )
        )
        if r["phase"] != cur:
            if cur is not None:
                calls.append(Call(len(calls), PHASE_TOOL.get(cur, cur), start, t, True))
            cur, start = r["phase"], t
    if cur is not None:
        calls.append(Call(len(calls), PHASE_TOOL.get(cur, cur), start, steps[-1].t, True))
    variant = {k: summary.get(k) for k in ("demo", "slow", "grasp_depth_m", "grasp_side",
                                            "carry_tilt_deg")}  # fmt: skip
    variant["reobserve"] = bool(summary.get("reobserve_after_grasp"))
    sha = hashlib.sha256(json.dumps(variant, sort_keys=True).encode()).hexdigest()[:12]
    return Episode(
        id=f"{run.parent.name}-{run.name}",
        steps=steps,
        calls=calls,
        task="Put the bowl on the pad (GR1, TwoArmPouring scene)",
        program_sha=sha,
        seed=summary.get("seed"),
        result={"_ok": True, "_error": None},
        keyframes=[],
        path=run,
        label=Label(success=bool(summary.get("success")), program_error=False),
    )
