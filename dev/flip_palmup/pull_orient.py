# ruff: noqa: E501
"""Pick a pull orientation (fingers down, tilted by pitch/roll) reachable along the whole drag path;
print the finger extents relative to the pinch point for it."""

import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from graft import recovery_api as RA
from graft import sim as S

S.GRIP = "wall_normal"
st = S.Station(S.Layout(bowl_xy=(0.342, -0.204), bowl_pose="upside_down"), render=False)
m, d = st.model, st.data
tz = S.TABLE_H - S.STAND_Z
corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
fg = [g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith(("right_hand_index", "right_hand_middle"))]
res = []
for pitch in (-40, -25, -10, 0, 15):
    for roll in (-20, 0, 20):
        tilt = (math.radians(roll), math.radians(pitch), 1e-3)
        R = RA._tilt_rot(st.grasp_rot, tilt)
        q, errs, ext = st.home_q(), [], None
        for x in (0.46, 0.43, 0.40, 0.37, 0.34, 0.31):
            q1 = st.solve_turn(R, np.array([x, -0.204, tz + 0.07]), seed=q)
            if q1 is None:
                errs.append(99); continue
            q = q1
            p, Rr = st.fk(q)
            errs.append(math.degrees(np.linalg.norm(Rotation.from_matrix(Rr.T @ R).as_rotvec())) + 100 * np.linalg.norm(p - [x, -0.204, tz + 0.07]))
            if x == 0.40:
                d.qpos[st.arm_q] = q; mujoco.mj_kinematics(m, d)
                pp = st.to_base(d.site_xpos[st.pinch_sid])
                P = np.vstack([st.to_base(d.geom_xpos[g] + (m.geom_aabb[g, :3] + corners * m.geom_aabb[g, 3:]) @ d.geom_xmat[g].reshape(3, 3).T) for g in fg]) - pp
                ext = (P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max(), P[:, 2].min())
        res.append((max(errs), pitch, roll, [round(e) for e in errs], ext))
for r in sorted(res)[:8]:
    print(f"max err {r[0]:5.1f}  pitch {r[1]:4d} roll {r[2]:4d}  errs {r[3]}  fingers rel pinch x {r[4][0]:.3f}..{r[4][1]:.3f} y {r[4][2]:.3f}..{r[4][3]:.3f} zmin {r[4][4]:.3f}" if r[4] else r)
