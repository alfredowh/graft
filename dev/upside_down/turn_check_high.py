# ruff: noqa: E501, B023
"""Offline: raise the plan's AIR1 / AIR2 by dz (and shift them) and check that the driver's
big turn still succeeds, the bowl tilt after it and the lowest pinch point along the joint path."""

import json
import math
import sys

import numpy as np
from graft import sim as S

S.GRIP = "wall_normal"
plan = json.load(open(sys.argv[1]))
st = S.Station(S.Layout(bowl_xy=(0.40, -0.33), plate_xy=(0.42, 0.08)), render=False)
P = plan["poses"]
tz = S.TABLE_H - S.STAND_Z
R1, R2 = np.array(P["b"]["R"]), np.array(P["c"]["R"])
for dz in (0.0, 0.03, 0.06, 0.09):
    for dy2 in (0.0, -0.04):
        pb = np.array(P["b"]["p"]) + [0, 0, dz]
        pc = np.array(P["c"]["p"]) + [0, dy2, dz]
        st.q_target[st.arm_q] = np.array(P["b"]["q"])
        st.q_ref = np.array(P["b"]["q"])
        for k in range(1, 11):
            q, _ = st.ik(np.array(P["b"]["p"]) + [0, 0, dz * k / 10], R1, iters=40)
            st.q_target[st.arm_q] = q
        qb = st.q_target[st.arm_q].copy()
        pr, Rr = st.fk(qb)
        q1 = st.solve_turn(R2, pc)
        if q1 is None:
            print(f"dz {dz} dy2 {dy2}: FAILED")
            continue
        p1, Rq = st.fk(q1)
        up = (Rq @ Rr.T @ np.array([0, 0, -1.0]))[2]
        zs = [st.fk(qb + (q1 - qb) * (u * u * (3 - 2 * u)))[0][2] for u in np.linspace(0, 1, 41)]
        print(
            f"dz {dz} dy2 {dy2}: ok, R1 held {math.degrees(np.arccos(np.clip((np.trace(Rr.T @ R1) - 1) / 2, -1, 1))):.0f} deg, "
            f"bowl tilt {math.degrees(math.acos(np.clip(up, -1, 1))):.0f}, min pinch z {min(zs) - tz:.3f}, start z {pr[2] - tz:.3f}"
        )
