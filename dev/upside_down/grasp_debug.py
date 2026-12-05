"""Debug: drive the program's approach to its grasp target on the F25 scene, then print the
commanded vs actual arm joints, the IK error and every contact of the arm."""

import json
import sys

import numpy as np
from graft import bt_spec as BS
from graft import failure_cases as FC
from graft import recovery_api as RA
from graft import sim as S

S.GRIP = "wall_normal"
plan = json.load(open(sys.argv[1]))
g = [float(v) for v in sys.argv[2].split(",")]
case = next(c for c in FC.CASES if c["id"] == "F25")
lay, _ = BS.scene_layout(1000, case["scene"])
st = S.Station(lay, render=False)
R1 = plan["poses"]["b"]["R"]
code = (
    f"move({[g[0], g[1], g[2] + 0.1]}, R={R1}, steps=25)\n"
    f"move({[g[0], g[1], g[2] + 0.03]}, R={R1}, steps=10)\n"
    + "".join(f"move({g}, R={R1}, steps={k})\n" for k in (8, 6, 5, 4))
)
run = RA.ProgramRun(code)
for _ in RA.drive(run, st, lambda s: {}):
    pass
m, d = st.model, st.data
print("err", run.error, "tcp", st.tcp_pose()[0].round(4), "target", g)
print("q_target", st.q_target[st.arm_q].round(3))
print("qpos    ", d.qpos[st.arm_q].round(3))
print("lo", st.ik_lo.round(2), "hi", st.ik_hi.round(2))
q, err = st.ik(np.array(g), np.array(R1))
print("ik from here: err", round(err, 4), "q", q.round(3))
for i in range(d.ncon):
    c = d.contact[i]
    b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
    if "right" in b1 + b2:
        print("contact", b1, b2, round(float(c.dist), 4))
print("ncon", d.ncon)
for i in range(d.ncon):
    c = d.contact[i]
    print(
        "any contact",
        m.body(m.geom_bodyid[c.geom1]).name,
        m.body(m.geom_bodyid[c.geom2]).name,
        round(float(c.dist), 4),
    )
print("qfrc_constraint arm", d.qfrc_constraint[st.arm_v].round(3))
print("q_target - qpos", (st.q_target[st.arm_q] - d.qpos[st.arm_q]).round(4))
print("ctrl arm", [round(float(d.qfrc_actuator[v]), 2) for v in st.arm_v])
print("jnt_range", [m.jnt_range[m.joint(n).id].round(2).tolist() for n in S.RIGHT_ARM])
for a in st.acts:
    n = m.joint(m.actuator_trnid[a, 0]).name
    if n in S.RIGHT_ARM:
        print(
            n,
            "ctrlrange",
            m.actuator_ctrlrange[a].round(1),
            "limited",
            m.actuator_ctrllimited[a],
            "ctrl",
            round(float(d.ctrl[a]), 2),
            "bias",
            round(float(d.qfrc_bias[m.jnt_dofadr[m.actuator_trnid[a, 0]]]), 2),
        )
for dz in (-0.01, -0.02, -0.03, -0.05):
    gg = [g[0], g[1], g[2] + dz]
    run = RA.ProgramRun(f"move({gg}, R={R1}, steps=6)\nmove({gg}, R={R1}, steps=6)\n")
    for _ in RA.drive(run, st, lambda s: {}):
        pass
    q, err = st.ik(np.array(gg), np.array(R1))
    print(
        "cmd z",
        round(gg[2], 3),
        "tcp",
        st.tcp_pose()[0].round(4),
        "fk(q_target)",
        st.fk(st.q_target[st.arm_q])[0].round(4),
        "ik err",
        round(err, 4),
    )
print("q_target - qpos", (st.q_target[st.arm_q] - d.qpos[st.arm_q]).round(4))
for a in st.acts:
    n = m.joint(m.actuator_trnid[a, 0]).name
    if n in S.RIGHT_ARM:
        print(
            n,
            "gear",
            m.actuator_gear[a, 0],
            "forcerange",
            m.actuator_forcerange[a],
            m.actuator_forcelimited[a],
            "ctrl",
            round(float(d.ctrl[a]), 2),
            "frc",
            round(float(d.actuator_force[a]), 2),
        )
print(
    "ncon",
    d.ncon,
    [
        (
            m.body(m.geom_bodyid[d.contact[i].geom1]).name,
            m.body(m.geom_bodyid[d.contact[i].geom2]).name,
        )
        for i in range(d.ncon)
    ],
)
