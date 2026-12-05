# ruff: noqa: E501, B023
"""Plan a one-hand flip offline (own solver, src/graft unchanged): four arm configurations
qa (grasp, low), qb (lifted, same rotation), qc (turned, in the air), qd (place, low, same rotation
as qc), with R(qc) @ R(qb).T turning an upside-down bowl upright (residual tilt <= --tilt).
Fingers point at least --down1 below horizontal at the grasp and at most --up2 above horizontal at
the place (hand above the table). Writes the poses and a dense waypoint list along the joint
interpolation qb -> qc, which a program can replay with move(p, R=R) calls.

    MUJOCO_GL=egl nice -n 19 taskset -c 20-23 uv run python -u \
        -m dev.upside_down.flip_plan --out data/g1_upside_down/plan_a.json
"""

from __future__ import annotations

import argparse
import json
import math

import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from graft import sim as S


def rotdiff(Ra, Rb) -> float:
    return float(np.linalg.norm(Rotation.from_matrix(Ra.T @ Rb).as_rotvec()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grasp", default="0.34,-0.25,0.03", help="pinch xyz, z above the table")
    ap.add_argument("--air1", default="0.32,-0.22,0.17")
    ap.add_argument("--air2", default="0.32,-0.14,0.17")
    ap.add_argument("--place", default="0.33,-0.10,0.07")
    ap.add_argument("--down1", type=float, default=0.35, help="-finger z at the grasp, min")
    ap.add_argument("--up2", type=float, default=0.25, help="finger z at the place, max")
    ap.add_argument(
        "--hand-clear1",
        type=float,
        default=None,
        help="lowest hand point above the table at the grasp, m (replaces --down1)",
    )
    ap.add_argument(
        "--hand-clear2",
        type=float,
        default=None,
        help="lowest hand point above the table at the place, m (replaces --up2)",
    )
    ap.add_argument(
        "--edge-x",
        type=float,
        default=None,
        help="table near edge (base x): at the grasp only hand points over the table "
        "(x > edge) must clear it, the rest may hang below the table top",
    )
    ap.add_argument(
        "--margin",
        type=float,
        default=0.0,
        help="keep every joint this far (rad) inside its limits (soft)",
    )
    ap.add_argument("--tries", type=int, default=60)
    ap.add_argument("--waypoints", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    S.GRIP = "wall_normal"
    st = S.Station(S.Layout(bowl_xy=(0.40, -0.33), plate_xy=(0.42, 0.08)), render=False)
    tz = S.TABLE_H - S.STAND_Z

    def pt(s):
        v = np.array([float(x) for x in s.split(",")])
        v[2] += tz
        return v

    pa, pb, pc, pd = pt(args.grasp), pt(args.air1), pt(args.air2), pt(args.place)
    lo, hi = st.ik_lo, st.ik_hi
    home = st.home_q()
    m = st.model
    hand_geoms = [
        g for g in range(m.ngeom)
        if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith(("right_hand", "right_wrist"))
    ]  # fmt: skip
    corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)

    def hand_min_z(q, edge=None):
        d = st.ik_data
        d.qpos[:] = st.data.qpos
        d.qpos[st.arm_q] = q
        mujoco.mj_kinematics(m, d)
        zmin = np.inf
        for g in hand_geoms:
            c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
            R = d.geom_xmat[g].reshape(3, 3)
            pts = d.geom_xpos[g] + (c + corners * h) @ R.T
            if edge is not None:
                pts = pts[pts[:, 0] - st.base[0] > edge]
                if not len(pts):
                    continue
            zmin = min(zmin, pts[:, 2].min())
        return zmin - st.base[2]

    def unpack(x):
        return x[:7], x[7:14], x[14:21], x[21:]

    def cost(x):
        qa, qb, qc, qd = unpack(x)
        (a, Ra), (b, Rb), (c, Rc), (d, Rd) = (st.fk(q) for q in (qa, qb, qc, qd))
        e = 0.0
        for p, t in ((a, pa), (b, pb), (c, pc), (d, pd)):
            e += 2000 * np.sum((p - t) ** 2)
        e += 2 * (rotdiff(Ra, Rb) ** 2 + rotdiff(Rc, Rd) ** 2)
        up = (Rc @ Rb.T @ np.array([0, 0, -1.0]))[2]
        e += 1 - up
        if args.hand_clear1 is None:
            e += 50 * max(0.0, Ra[2, 0] + args.down1) ** 2
        else:
            e += 5000 * max(0.0, tz + args.hand_clear1 - hand_min_z(qa, args.edge_x)) ** 2
        if args.hand_clear2 is None:
            e += 50 * max(0.0, Rd[2, 0] - args.up2) ** 2
        else:
            e += 5000 * max(0.0, tz + args.hand_clear2 - hand_min_z(qd)) ** 2
        if args.margin > 0:
            for q in (qa, qb, qc, qd):
                e += 20 * np.sum(np.maximum(0.0, args.margin - (q - lo)) ** 2)
                e += 20 * np.sum(np.maximum(0.0, args.margin - (hi - q)) ** 2)
        e += 0.02 * (np.sum((qa - qb) ** 2) + np.sum((qc - qd) ** 2) + 0.3 * np.sum((qb - qc) ** 2))
        return e

    rng = np.random.default_rng(1)
    best = None
    for _ in range(args.tries):
        q0 = rng.uniform(lo, hi)
        q1 = rng.uniform(lo, hi)
        x0 = np.concatenate([q0, q0, q1, q1])
        r = minimize(cost, x0, method="L-BFGS-B", bounds=list(zip(lo, hi, strict=False)) * 4,
                     options={"maxiter": 3000})  # fmt: skip
        if best is None or r.fun < best.fun:
            best = r
    qa, qb, qc, qd = unpack(best.x)
    poses = {}
    for k, q in zip("abcd", (qa, qb, qc, qd), strict=False):
        p, R = st.fk(q)
        poses[k] = {"q": q.round(4).tolist(), "p": p.round(4).tolist(), "R": R.round(5).tolist(),
                    "fingers": R[:, 0].round(3).tolist()}  # fmt: skip
    Rb, Rc = np.array(poses["b"]["R"]), np.array(poses["c"]["R"])
    up = (Rc @ Rb.T @ np.array([0, 0, -1.0]))[2]
    wps = []
    for i in range(1, args.waypoints + 1):
        u = i / args.waypoints
        p, R = st.fk(qb + (qc - qb) * u)
        wps.append({"p": p.round(4).tolist(), "R": R.round(5).tolist()})
    res = {
        "args": vars(args),
        "cost": float(best.fun),
        "residual_tilt_deg": round(math.degrees(math.acos(np.clip(up, -1, 1))), 1),
        "pos_err_cm": [
            round(float(np.linalg.norm(np.array(poses[k]["p"]) - t)) * 100, 2)
            for k, t in zip("abcd", (pa, pb, pc, pd), strict=False)
        ],  # fmt: skip
        "rot_ab_deg": round(math.degrees(rotdiff(np.array(poses["a"]["R"]), Rb)), 1),
        "rot_cd_deg": round(math.degrees(rotdiff(Rc, np.array(poses["d"]["R"]))), 1),
        "R_rel": (Rc @ Rb.T).round(5).tolist(),
        "poses": poses,
        "waypoints": wps,
        "home_q": home.round(4).tolist(),
        "min_joint_margin_rad": round(float(min(min(q - lo) for q in (qa, qb, qc, qd))), 3),
        "min_joint_margin_hi_rad": round(float(min(min(hi - q) for q in (qa, qb, qc, qd))), 3),
        "hand_min_z_above_table": [round(float(hand_min_z(q) - tz), 4) for q in (qa, qb, qc, qd)],
        "hand_min_z_over_table_at_grasp": round(float(hand_min_z(qa, args.edge_x) - tz), 4)
        if args.edge_x is not None
        else None,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(
        json.dumps(
            {
                k: res[k]
                for k in (
                    "cost",
                    "residual_tilt_deg",
                    "pos_err_cm",
                    "rot_ab_deg",
                    "rot_cd_deg",
                    "hand_min_z_above_table",
                    "min_joint_margin_rad",
                    "min_joint_margin_hi_rad",
                )
            }
        ),  # fmt: skip
        {k: v["fingers"] for k, v in poses.items()},
        {k: v["q"] for k, v in poses.items()},
    )


if __name__ == "__main__":
    main()
