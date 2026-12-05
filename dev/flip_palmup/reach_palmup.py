# ruff: noqa: E501, B023
"""Can the right hand reach a palm-up pinch on the overhanging rim of an upside-down bowl at the
table's near edge? Sweep the fingers' horizontal direction phi (0 = straight forward, + = to the
left); the pinch goes on the rim point facing the hand. Offline IK only (robot not moved).

    MUJOCO_GL=egl nice -n 19 uv run python -u -m dev.flip_palmup.reach_palmup
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
from scipy.optimize import minimize
from graft import sim as S

EDGE_X, RIM_R = 0.22, 0.047


def main() -> None:
    S.GRIP = "wall_normal"
    st = S.Station(S.Layout(bowl_xy=(0.227, -0.204), plate_xy=(0.338, -0.06), bowl_pose="upside_down"), render=False)
    tz = S.TABLE_H - S.STAND_Z
    o = st.objects()["bowl"]
    rim_z = o[2] - 0.038
    lo, hi = st.ik_lo, st.ik_hi
    m = st.model
    hand_geoms = [g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith(("right_hand", "right_wrist"))]
    corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)

    def hand_pts(q):
        d = st.ik_data
        d.qpos[:] = st.data.qpos
        d.qpos[st.arm_q] = q
        mujoco.mj_kinematics(m, d)
        out = []
        for g in hand_geoms:
            c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            R = d.geom_xmat[g].reshape(3, 3)
            out.append(d.geom_xpos[g] + (c + corners * h) @ R.T)
        return np.vstack(out) - st.base

    rng = np.random.default_rng(0)
    print("phi  overhang_of_point  pos_err_cm  palm_z  fingers_dir_err_deg  over_table_clear_cm  joint_margin")
    for xc in (0.222, 0.235):
        for phi in (0, 20, 35, 50, 65, 80, 95):
            f = np.array([math.cos(math.radians(phi)), math.sin(math.radians(phi)), 0.0])
            p = np.array([xc, -0.204, rim_z]) - (RIM_R - 0.004) * f
            p[2] = rim_z

            def cost(q):
                pp, R = st.fk(q)
                e = 3000 * np.sum((pp - p) ** 2)
                e += 2 * (1 - R[2, 1])  # palm (wrist +y) up
                e += 1 * (1 - R[:, 0] @ f)  # fingers along f
                pts = hand_pts(q)
                over = pts[pts[:, 0] > EDGE_X]
                if len(over):
                    e += 5000 * max(0.0, tz + 0.003 - over[:, 2].min()) ** 2
                e += 20 * np.sum(np.maximum(0.0, 0.05 - (q - lo)) ** 2 + np.maximum(0.0, 0.05 - (hi - q)) ** 2)
                return e

            best = None
            for _ in range(10):
                r = minimize(cost, rng.uniform(lo, hi), method="L-BFGS-B", bounds=list(zip(lo, hi, strict=False)), options={"maxiter": 2000})
                if best is None or r.fun < best.fun:
                    best = r
            q = best.x
            pp, R = st.fk(q)
            pts = hand_pts(q)
            over = pts[pts[:, 0] > EDGE_X]
            clear = (over[:, 2].min() - tz) * 100 if len(over) else float("nan")
            fe = math.degrees(math.acos(np.clip(R[:, 0] @ f, -1, 1)))
            marg = min(min(q - lo), min(hi - q))
            print(f"xc {xc} phi {phi:3d}  {EDGE_X - p[0]:.3f}  {np.linalg.norm(pp - p) * 100:5.2f}  {R[2, 1]:.2f}  {fe:5.1f}  {clear:5.1f}  {marg:.2f}  fingers {R[:, 0].round(2)}  q {q.round(2).tolist()}")


if __name__ == "__main__":
    main()
