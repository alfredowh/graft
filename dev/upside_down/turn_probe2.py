# ruff: noqa: E501, B023
"""Can the program driver reach the flip orientations found by flip_kinematics.py? Commands
move(p, R=R1) at the grasp point, then move(air, R=R2) and move(p2, R=R2) through
src/graft/recovery_api.drive (no bowl grasped) and prints reached orientation errors and the
resulting bowl tilt (0 = an upside-down bowl would end upright).

    MUJOCO_GL=egl nice -n 19 taskset -c 20-23 uv run python -u \
        -m dev.upside_down.turn_probe2
"""

from __future__ import annotations

import json
import math

import numpy as np
from scipy.spatial.transform import Rotation
from graft import recovery_api as RA
from graft import sim as S


def drive(st, code):
    run = RA.ProgramRun(code)
    for _ in RA.drive(run, st, lambda s: {}):
        pass
    return run.error


def ang(Ra, Rb):
    return math.degrees(np.linalg.norm(Rotation.from_matrix(Ra.T @ Rb).as_rotvec()))


def main() -> None:
    S.GRIP = "wall_normal"
    kin = json.load(open("data/g1_upside_down/flip_kinematics.json", encoding="utf-8"))
    tz = S.TABLE_H - S.STAND_Z
    p1 = [0.34, -0.25, tz + 0.025]
    air1 = [0.34, -0.25, tz + 0.12]
    air2 = [0.33, -0.12, tz + 0.15]
    p2 = [0.33, -0.10, tz + 0.09]
    for key in ("0.0", "0.2", "0.3"):
        st = S.Station(S.Layout(bowl_xy=(0.40, -0.33), plate_xy=(0.42, 0.08)), render=False)
        R1, R2 = np.array(kin[key]["R1"]), np.array(kin[key]["R2"])
        drive(
            st,
            f"move({air1}, R={R1.tolist()}, steps=25)\nmove({p1}, R={R1.tolist()}, steps=10)\nhold(5)\n",
        )
        q1p, q1R = st.tcp_pose()
        drive(
            st,
            f"move({air1}, R={R1.tolist()}, steps=10)\nmove({air2}, R={R2.tolist()}, steps=30)\nhold(5)\n",
        )
        a2p, a2R = st.tcp_pose()
        drive(st, f"move({p2}, R={R2.tolist()}, steps=12)\nhold(5)\n")
        q2p, q2R = st.tcp_pose()
        up = (q2R @ q1R.T @ np.array([0, 0, -1.0]))[2]
        print(
            key,
            f"grasp: pos {np.linalg.norm(q1p - p1) * 100:.1f}cm rot {ang(q1R, R1):.0f}deg |",
            f"air: rot {ang(a2R, R2):.0f}deg |",
            f"place: pos {np.linalg.norm(q2p - p2) * 100:.1f}cm rot {ang(q2R, R2):.0f}deg |",
            f"bowl tilt {math.degrees(math.acos(np.clip(up, -1, 1))):.0f}deg",
            flush=True,
        )


if __name__ == "__main__":
    main()
