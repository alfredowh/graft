"""Debug: where does the station's own IK end for the plan's grasp pose, from the arm branch the
driver uses (continuation from the clear pose) vs seeded at the plan's joints."""

import json
import sys

import numpy as np
from graft import bt_spec as BS
from graft import failure_cases as FC
from graft import sim as S

S.GRIP = "wall_normal"
plan = json.load(open(sys.argv[1]))
g = np.array([float(v) for v in sys.argv[2].split(",")])
case = next(c for c in FC.CASES if c["id"] == "F25")
lay, _ = BS.scene_layout(1000, case["scene"])
st = S.Station(lay, render=False)
R1 = np.array(plan["poses"]["b"]["R"])
for name, seed in (("home", st.home_q()), ("plan_a", np.array(plan["poses"]["a"]["q"]))):
    st.q_target[st.arm_q] = seed
    st.q_ref = seed.copy()
    for z in (0.10, 0.05, 0.02, 0.0, -0.01):
        q, err = st.ik(np.array([g[0], g[1], g[2] + z]), R1, iters=60)
        st.q_target[st.arm_q] = q
    p, R = st.fk(q)
    at = [
        (i, round(float(q[i]), 3))
        for i in range(7)
        if q[i] - st.ik_lo[i] < 0.02 or st.ik_hi[i] - q[i] < 0.02
    ]
    print(
        name,
        "pinch",
        p.round(3),
        "err",
        round(float(np.linalg.norm(p - g)), 4),
        "at limit",
        at,
        "q",
        q.round(3),
    )
