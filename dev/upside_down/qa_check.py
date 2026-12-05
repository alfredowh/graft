"""Check a plan's arm configurations for contacts in the F25 scene (debug helper)."""

import json
import sys

import mujoco
import numpy as np
from graft import bt_spec as BS
from graft import failure_cases as FC
from graft import sim as S

S.GRIP = "wall_normal"
plan = json.load(open(sys.argv[1]))
case = next(c for c in FC.CASES if c["id"] == "F25")
lay, extra = BS.scene_layout(1000, case["scene"])
st = S.Station(lay, render=False)
m, d = st.model, st.data
for k in "abcd":
    q = np.array(plan["poses"][k]["q"])
    d.qpos[st.arm_q] = q
    mujoco.mj_forward(m, d)
    cons = []
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
        if c.dist < 0.002 and "right" in b1 + b2:
            cons.append((b1, b2, round(float(c.dist), 4)))
    print(k, st.tcp_pose()[0].round(3), cons)
