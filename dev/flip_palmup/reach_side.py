# ruff: noqa: E501, B023
"""Palm-up rim pinch at the table's RIGHT edge (y = -0.40): reachable? Offline IK only."""

import math

import mujoco
import numpy as np
from scipy.optimize import minimize
from graft import sim as S

S.GRIP = "wall_normal"
st = S.Station(S.Layout(bowl_xy=(0.30, -0.30), plate_xy=(0.338, -0.06), bowl_pose="upside_down"), render=False)
tz = S.TABLE_H - S.STAND_Z
rim_z = st.objects()["bowl"][2] - 0.038
lo, hi = st.ik_lo, st.ik_hi
m = st.model
hg = [g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith(("right_hand", "right_wrist"))]
corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
n_w = np.asarray(S.pinch_geometry(st, 0.9)["n"])


def pts(q):
    d = st.ik_data
    d.qpos[:] = st.data.qpos
    d.qpos[st.arm_q] = q
    mujoco.mj_kinematics(m, d)
    return np.vstack([d.geom_xpos[g] + (m.geom_aabb[g, :3] + corners * m.geom_aabb[g, 3:]) @ d.geom_xmat[g].reshape(3, 3).T for g in hg]) - st.base


rng = np.random.default_rng(0)
for bx in (0.26, 0.30, 0.34):
    c = np.array([bx, -0.40 + 0.047 - 0.035, rim_z])
    for w in (2, 6):
        def cost(q):
            p, R = st.fk(q)
            cl = R @ n_w
            h = np.array([cl[0], cl[1], 0.0]); h /= np.linalg.norm(h) + 1e-9
            g = c - 0.043 * h
            e = 30000 * np.sum((p - g) ** 2) + w * (1 - R[2, 1])
            e += 2000 * max(0.0, g[1] - (-0.40 - 0.02)) ** 2 * -1 if False else 0.0
            e += 2000 * max(0.0, (-0.40 + 0.02) - (-g[1]) * -1) ** 2 if False else 0.0
            e += 2000 * max(0.0, g[1] + 0.42) ** 2  # pinch point overhangs the right edge (y < -0.42)
            P = pts(q); over = P[P[:, 1] > -0.40]
            if len(over):
                e += 50000 * max(0.0, tz + 0.003 - over[:, 2].min()) ** 2
            e += 20 * np.sum(np.maximum(0.0, 0.05 - (q - lo)) ** 2 + np.maximum(0.0, 0.05 - (hi - q)) ** 2)
            return e
        best = None
        for _ in range(12):
            r = minimize(cost, rng.uniform(lo, hi), method="L-BFGS-B", bounds=list(zip(lo, hi)), options={"maxiter": 2000})
            if best is None or r.fun < best.fun:
                best = r
        p, R = st.fk(best.x)
        cl = R @ n_w; h = np.array([cl[0], cl[1], 0.0]); h /= np.linalg.norm(h)
        g = c - 0.043 * h
        print(f"bowl x {bx} w {w}: pos err {np.linalg.norm(p - g) * 100:.2f} cm, pinch y {g[1]:.3f}, palm z {R[2, 1]:.2f}, fingers {R[:, 0].round(2)}, cost {best.fun:.3f}")
