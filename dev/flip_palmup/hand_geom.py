# ruff: noqa: E501
"""Where are the hand's parts relative to the pinch point for a given orientation (open hand)?"""

import math

import mujoco
import numpy as np
from graft import recovery_api as RA
from graft import sim as S

S.GRIP = "wall_normal"
st = S.Station(S.Layout(bowl_pose="upside_down"), render=False)
m = st.model
tz = S.TABLE_H - S.STAND_Z
for name, tilt in (("palm to robot (yaw pi)", (0, 0, math.pi)), ("palm forward (tilt 0)", (0, 0, 1e-6))):
    R = RA._tilt_rot(st.grasp_rot, tilt)
    p = np.array([0.40, -0.19, tz + 0.03])
    q = st.solve_turn(R, p, seed=st.home_q())
    if q is None:
        print(name, "no IK")
        continue
    d = st.ik_data
    d.qpos[:] = st.data.qpos
    d.qpos[st.arm_q] = q
    mujoco.mj_kinematics(m, d)
    pp = st.to_base(d.site_xpos[st.pinch_sid])
    Rr = d.xmat[st.wrist_id].reshape(3, 3)
    print(name, "pinch", pp.round(3), "rot err deg", round(math.degrees(np.linalg.norm(__import__('scipy.spatial.transform', fromlist=['Rotation']).Rotation.from_matrix(Rr.T @ R).as_rotvec())), 1), "palm", Rr[:, 1].round(2))
    for g in range(m.ngeom):
        b = m.body(m.geom_bodyid[g]).name
        if m.geom_contype[g] and (b.startswith("right_hand") or b.startswith("right_wrist")):
            c = st.to_base(d.geom_xpos[g]) - pp
            print(f"   {b:32s} centre rel pinch {c.round(3)}  r {m.geom_rbound[g]:.3f}")
