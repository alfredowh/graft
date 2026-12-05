# ruff: noqa: E501, B023
"""Turn probe through the real program driver (src/graft/recovery_api.drive): command the hand to a
low grasp pose with tilt s about a base axis, then to a pose in the air with tilt e, and measure
the wrist rotation actually reached. A welded bowl turns by R_end @ R_start.T, so the printed
'bowl tilt' is how far from upright an upside-down bowl would end (0 = perfect flip).

    MUJOCO_GL=egl nice -n 19 taskset -c 20-23 uv run python -u \
        -m dev.upside_down.turn_probe > data/g1_upside_down/turn_probe.log
"""

from __future__ import annotations

import math
import sys

import numpy as np
from graft import recovery_api as RA
from graft import sim as S


def drive(st, code):
    run = RA.ProgramRun(code)
    for _ in RA.drive(run, st, lambda s: {}):
        pass
    return run.error


def main() -> None:
    S.GRIP = "wall_normal"
    st = S.Station(S.Layout(bowl_xy=(0.40, -0.30), plate_xy=(0.40, 0.05)), render=False)
    tz = S.TABLE_H - S.STAND_Z
    low = [0.33, -0.20, tz + 0.03]
    air = [0.32, -0.15, tz + 0.16]
    vals = [-1.6, -1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6]
    axes = sys.argv[1:] or ["x", "y"]
    for ax in axes:
        for s in vals:
            for e in vals:
                if abs(s - e) < 1.99:
                    continue
                t = lambda a: (a, 0, 0) if ax == "x" else (0, a, 0)  # noqa: E731
                err = drive(
                    st,
                    f"move({[low[0], low[1], low[2] + 0.1]}, tilt={t(s)}, steps=20)\n"
                    f"move({low}, tilt={t(s)}, steps=10)\nhold(5)\n",
                )
                p1, R1 = st.tcp_pose()
                err2 = drive(st, f"move({air}, tilt={t(e)}, steps=40)\nhold(5)\n")
                p2, R2 = st.tcp_pose()
                Rrel = R2 @ R1.T
                axis_end = Rrel @ np.array([0, 0, -1.0])  # upside-down bowl's axis after the turn
                tilt = math.degrees(math.acos(np.clip(axis_end[2], -1, 1)))
                f1, f2 = R1[:, 0], R2[:, 0]  # finger directions
                print(
                    f"{ax} s={s:+.1f} e={e:+.1f} bowl_tilt={tilt:5.1f} "
                    f"p1err={np.linalg.norm(p1 - low) * 100:4.1f}cm "
                    f"p2err={np.linalg.norm(p2 - air) * 100:4.1f}cm "
                    f"fing1={np.round(f1, 2).tolist()} fing2={np.round(f2, 2).tolist()} "
                    f"{err or ''}{err2 or ''}",
                    flush=True,
                )
                drive(st, f"move({list(RA.CLEAR_TCP)}, steps=30)\nhold(5)\n")


if __name__ == "__main__":
    main()
