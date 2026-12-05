# ruff: noqa: E501, B023
"""Print a run trace (run_case.py *_trace.npy): pinch xyz, finger direction, bowl xyz and tilt,
and, given a plan, the wrist's angle to the plan's R1 / R2.

    uv run python dev/upside_down/trace.py RUN_DIR [PLAN.json] [run|rehearsal] [every]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np


def ang(Ra, Rb) -> float:
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def main() -> None:
    run = Path(sys.argv[1])
    plan = (
        json.loads(Path(sys.argv[2]).read_text())
        if len(sys.argv) > 2 and sys.argv[2] != "-"
        else None
    )
    which = sys.argv[3] if len(sys.argv) > 3 else "run"
    every = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    t = np.load(run / f"{which}_trace.npy")
    R1 = R2 = None
    if plan:
        R1, R2 = np.array(plan["poses"]["b"]["R"]), np.array(plan["poses"]["c"]["R"])
    for i in range(0, len(t), every):
        r = t[i]
        R, Rb = r[3:12].reshape(3, 3), r[15:24].reshape(3, 3)
        tilt = math.degrees(math.acos(np.clip(Rb[2, 2], -1, 1)))
        extra = f" toR1 {ang(R, R1):4.0f} toR2 {ang(R, R2):4.0f}" if plan else ""
        print(
            f"{i:3d} tcp {np.round(r[:3], 3)} fing {np.round(R[:, 0], 2)} bowl {np.round(r[12:15], 3)}"
            f" tilt {tilt:4.0f} c {r[24]:.1f}{extra}"
        )


if __name__ == "__main__":
    main()
