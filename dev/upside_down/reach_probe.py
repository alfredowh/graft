"""Reach probe: which wrist rotations can the G1 right arm hold at a given pinch point?

For a flip with a welded grasp, the bowl turns by R_end @ R_start.T. This probe solves the arm
offline (robot not moved) for fingers-down rotated about a base axis by an angle, at several
pinch points, and prints position and orientation error. Read-only on src/graft.

    MUJOCO_GL=egl nice -n 19 taskset -c 20-23 uv run python \
        -m dev.upside_down.reach_probe
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from graft import sim as S


def solve(st: S.Station, p, R, seed_q=None):
    """IK continuation from the home arm to (p, R); returns (q, pos err m, ang err deg)."""
    keep, keep_ref = st.q_target.copy(), st.q_ref
    q0 = st.home_q() if seed_q is None else np.asarray(seed_q, float)
    st.q_target[st.arm_q] = q0
    st.q_ref = q0.copy()
    p0, R0 = st.fk(q0)
    sl = Slerp([0, 1], Rotation.from_matrix([R0, R]))
    for i in range(1, 41):
        st.q_target[st.arm_q], _ = st.ik(
            p0 + (np.asarray(p) - p0) * i / 40, sl([i / 40]).as_matrix()[0], 40
        )
    for _ in range(5):
        st.q_target[st.arm_q], _ = st.ik(np.asarray(p), R, 60)
    q = st.q_target[st.arm_q].copy()
    st.q_target[:], st.q_ref = keep, keep_ref
    p1, R1 = st.fk(q)
    ang = math.degrees(np.linalg.norm(Rotation.from_matrix(R1.T @ R).as_rotvec()))
    return q, float(np.linalg.norm(p1 - p)), ang


def main() -> None:
    S.GRIP = "wall_normal"
    st = S.Station(S.Layout(bowl_pose="upside_down"), render=False)
    tz = S.TABLE_H - S.STAND_Z
    Rfd = st.grasp_rot
    pts = {"near_low": [0.30, -0.20, tz + 0.03], "mid_low": [0.34, -0.20, tz + 0.03],
           "mid_air": [0.32, -0.20, tz + 0.15], "edge_low": [0.24, -0.20, tz + 0.03]}  # fmt: skip
    for axis_name, axis in (("x", [1, 0, 0]), ("y", [0, 1, 0]), ("z", [0, 0, 1])):
        for name, p in pts.items():
            row = []
            for deg in range(-150, 151, 30):
                R = Rotation.from_rotvec(np.radians(deg) * np.array(axis, float)).as_matrix() @ Rfd
                _, ep, ea = solve(st, p, R)
                row.append(f"{deg:+4d}:{ep * 100:4.1f}cm/{ea:3.0f}d")
            print(axis_name, name, " ".join(row), flush=True)


if __name__ == "__main__":
    main()
