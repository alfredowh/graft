# ruff: noqa: E501, B023
"""Offline: would the driver's big-turn path (Station.turn_first -> solve_turn) execute the
plan's flip R1 -> R2 as one move? Prints success and the reached orientation error."""

import json
import math
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from graft import sim as S

S.GRIP = "wall_normal"
plan = json.load(open(sys.argv[1]))
st = S.Station(S.Layout(bowl_xy=(0.40, -0.33), plate_xy=(0.42, 0.08)), render=False)
P = plan["poses"]
for src, dst in (("b", "c"), ("b", "d"), ("a", "c")):
    st.q_target[st.arm_q] = np.array(P[src]["q"])
    st.q_ref = np.array(P[src]["q"])
    R2, p2 = np.array(P[dst]["R"]), np.array(P[dst]["p"])
    for seed_name, seed in (("current", None), ("home", st.home_q())):
        q1 = st.solve_turn(R2, p2, seed=seed)
        if q1 is None:
            print(src, "->", dst, seed_name, "FAILED")
            continue
        p, R = st.fk(q1)
        ang = math.degrees(np.linalg.norm(Rotation.from_matrix(R.T @ R2).as_rotvec()))
        up = (R @ np.array(P[src]["R"]).T @ np.array([0, 0, -1.0]))[2]
        q0 = np.array(P[src]["q"])
        zs = [st.fk(q0 + (q1 - q0) * (u * u * (3 - 2 * u)))[0][2] for u in np.linspace(0, 1, 41)]
        tz = S.TABLE_H - S.STAND_Z
        print(
            src,
            "->",
            dst,
            seed_name,
            f"ok: rot err {ang:.0f} deg, pos err {np.linalg.norm(p - p2):.3f}, bowl tilt {math.degrees(math.acos(np.clip(up, -1, 1))):.0f}, "
            f"min pinch z along the joint path {min(zs) - tz:.3f} above the table",
        )
