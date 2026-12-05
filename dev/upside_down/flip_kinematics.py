# ruff: noqa: E501, B023
"""Can the G1 right arm flip a welded bowl at all? Pure kinematics, own solver (src/graft unchanged).

Searches two arm configurations, q1 (pinch at the grasp point next to the upside-down bowl) and
q2 (pinch above the plate), within the station's joint limits (shoulder roll capped as in
sim.Station), so that the bowl turns from upside down to upright: R2 @ R1.T maps -z to +z.
The fingers (wrist +x) must point at least `--min-down` below horizontal at both ends, so the
hand stays above the table. Prints the best residual bowl tilt per finger constraint.

    MUJOCO_GL=egl nice -n 19 taskset -c 20-23 uv run python -u \
        -m dev.upside_down.flip_kinematics
"""

from __future__ import annotations

import json
import math

import numpy as np
from scipy.optimize import minimize
from graft import sim as S


def main() -> None:
    S.GRIP = "wall_normal"
    st = S.Station(S.Layout(bowl_pose="upside_down"), render=False)
    tz = S.TABLE_H - S.STAND_Z
    lo, hi = st.ik_lo, st.ik_hi
    p1 = np.array([0.34, -0.25, tz + 0.025])  # near the -y rim of a bowl at (0.34, -0.20)
    p2 = np.array([0.33, -0.10, tz + 0.09])  # above the plate
    rng = np.random.default_rng(0)
    out = {}
    for min_down in (0.0, 0.2, 0.3, 0.5):

        def cost(x):
            q1, q2 = x[:7], x[7:]
            a1, R1 = st.fk(q1)
            a2, R2 = st.fk(q2)
            up = (R2 @ R1.T @ np.array([0, 0, -1.0]))[2]  # +1 = upright
            c = 20 * np.sum((a1 - p1) ** 2) * 100 + 20 * np.sum((a2 - p2) ** 2) * 100
            c += 1 - up
            for R in (R1, R2):
                c += 50 * max(0.0, R[2, 0] + min_down) ** 2  # fingers z must be <= -min_down
            return c

        best = None
        for _ in range(40):
            x0 = np.concatenate([rng.uniform(lo, hi), rng.uniform(lo, hi)])
            r = minimize(cost, x0, method="L-BFGS-B", bounds=list(zip(lo, hi, strict=False)) * 2)
            if best is None or r.fun < best.fun:
                best = r
        q1, q2 = best.x[:7], best.x[7:]
        a1, R1 = st.fk(q1)
        a2, R2 = st.fk(q2)
        up = (R2 @ R1.T @ np.array([0, 0, -1.0]))[2]
        row = {
            "residual_tilt_deg": round(math.degrees(math.acos(np.clip(up, -1, 1))), 1),
            "pos_err_cm": [
                round(float(np.linalg.norm(a1 - p1)) * 100, 2),
                round(float(np.linalg.norm(a2 - p2)) * 100, 2),
            ],  # fmt: skip
            "fingers1": np.round(R1[:, 0], 2).tolist(),
            "fingers2": np.round(R2[:, 0], 2).tolist(),
            "q1": np.round(q1, 3).tolist(),
            "q2": np.round(q2, 3).tolist(),
            "R1": np.round(R1, 4).tolist(),
            "R2": np.round(R2, 4).tolist(),
        }
        out[min_down] = row
        print(min_down, json.dumps({k: v for k, v in row.items() if k[0] != "R"}), flush=True)
    with open("data/g1_upside_down/flip_kinematics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
