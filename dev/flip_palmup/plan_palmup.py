# ruff: noqa: E501, B023
"""Plan the palm-up edge flip offline (own solver, src/graft unchanged).

The upside-down bowl has been pulled to the table's near edge so its near rim overhangs. Four arm
configurations:
  qa  grasp: palm up below the overhanging rim, closing axis (thumb -> fingers) pointing down, so
      the thumb rests on the bowl's outer wall and the fingers close under the rim;
  qb  lifted, same rotation (clear of the table edge);
  qc  turned in the air: R(qc) @ R(qb).T turns the bowl axis from down to up;
  qd  place: same rotation as qc, the bowl's base centre on the plate (derived from the grasp).
Hand points over the table must stay above the table top at qa; at qd above the plate.

    MUJOCO_GL=egl nice -n 19 uv run python -u -m dev.flip_palmup.plan_palmup \
        --out data/g1_upside_down/palmup/plan.json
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

BOWL_RIM_R, BOWL_RIM_DZ = 0.047, 0.038


def rotdiff(Ra, Rb) -> float:
    return float(np.linalg.norm(Rotation.from_matrix(Ra.T @ Rb).as_rotvec()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge-x", type=float, default=0.22)
    ap.add_argument("--overhang", type=float, default=0.040)
    ap.add_argument("--bowl-y", type=float, default=-0.204)
    ap.add_argument("--plate", default="0.338,-0.06")
    ap.add_argument("--lift", default="-0.03,0.0,0.07", help="qb pinch = qa pinch + this")
    ap.add_argument("--air", default="0.27,-0.15,0.17", help="qc pinch (z above the table)")
    ap.add_argument("--drop", type=float, default=0.008)
    ap.add_argument("--pinch-in", type=float, default=0.004, help="pinch this far inside the rim (towards the bowl axis)")
    ap.add_argument("--tries", type=int, default=40)
    ap.add_argument("--w-palm", type=float, default=2.0)
    ap.add_argument("--min-overhang", type=float, default=0.02)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S.GRIP = "wall_normal"
    xc = a.edge_x + BOWL_RIM_R - a.overhang
    st = S.Station(
        S.Layout(bowl_xy=(xc, a.bowl_y), plate_xy=tuple(float(v) for v in a.plate.split(",")), bowl_pose="upside_down"),
        render=False,
    )
    tz = S.TABLE_H - S.STAND_Z
    obj = st.objects()
    o = obj["bowl"].copy()  # base centre (the foot, on top while upside down)
    plate = obj["plate"].copy()
    Rb_bowl = st.data.xmat[st.bowl_id].reshape(3, 3)
    axis = Rb_bowl[:, 2]  # bowl opening direction (down while upside down)
    rim_c = o + axis * BOWL_RIM_DZ
    r = rim_c + np.array([-(BOWL_RIM_R - a.pinch_in), 0.0, 0.0])  # near rim point, over the edge
    print("bowl origin", o.round(4), "axis", axis.round(3), "rim point", r.round(4), "plate", plate.round(4), "table z", round(tz, 4))
    geo = S.pinch_geometry(st, S.GRIP_D["closure_ref"])
    n_w = np.asarray(geo["n"])  # closing axis in the wrist frame
    pa = r
    lift = np.array([float(v) for v in a.lift.split(",")])
    pb = pa + lift
    pc = np.array([float(v) for v in a.air.split(",")])
    pc[2] += tz
    o_place = np.array([plate[0], plate[1], plate[2] + 0.012 + a.drop])
    rel = o - pa  # bowl origin from the pinch at the grasp
    lo, hi = st.ik_lo, st.ik_hi
    m = st.model
    hand_geoms = [
        g for g in range(m.ngeom)
        if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith(("right_hand", "right_wrist"))
    ]  # fmt: skip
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

    def over_table_min_z(q, edge):
        p = hand_pts(q)
        p = p[p[:, 0] > edge]
        return np.inf if not len(p) else p[:, 2].min()

    def unpack(x):
        return x[:7], x[7:14], x[14:21], x[21:]

    def place_target(Rb, Rc):
        return o_place - (Rc @ Rb.T) @ rel

    def grasp_point(Ra):
        """Rim point the closing axis crosses from outside (thumb) to inside (fingers)."""
        c = Ra @ n_w
        h = np.array([c[0], c[1], 0.0])
        h /= np.linalg.norm(h) + 1e-9
        return rim_c - (BOWL_RIM_R - a.pinch_in) * h, c, h

    def cost(x):
        qa, qb, qc, qd = unpack(x)
        (pa_, Ra), (pb_, Rb), (pc_, Rc), (pd_, Rd) = (st.fk(q) for q in (qa, qb, qc, qd))
        g, c, h = grasp_point(Ra)
        rel_ = o - g
        e = 30000 * np.sum((pa_ - g) ** 2) + 1000 * np.sum((pb_ - (g + lift)) ** 2) + 300 * np.sum((pc_ - pc) ** 2)
        e += 3000 * np.sum((pd_ - (o_place - (Rc @ Rb.T) @ rel_)) ** 2)
        e += 2000 * max(0.0, g[0] - (a.edge_x - a.min_overhang)) ** 2  # pinch on an overhanging rim point
        e += 2 * max(0.0, abs(c[2]) - 0.5) ** 2  # closing axis across the wall, not vertical
        e += 10 * (rotdiff(Ra, Rb) ** 2 + rotdiff(Rc, Rd) ** 2)
        e += a.w_palm * (1 - Ra[2, 1])  # palm (wrist +y) as far up as the arm allows
        up = (Rc @ Rb.T @ axis)[2]
        e += 10 * (1 - up)
        e += 50000 * max(0.0, tz + 0.003 - over_table_min_z(qa, a.edge_x)) ** 2
        e += 5000 * max(0.0, plate[2] + 0.02 - hand_pts(qd)[:, 2].min()) ** 2
        for q in (qa, qb, qc, qd):
            e += 20 * np.sum(np.maximum(0.0, 0.05 - (q - lo)) ** 2 + np.maximum(0.0, 0.05 - (hi - q)) ** 2)
        e += 0.02 * (np.sum((qa - qb) ** 2) + np.sum((qc - qd) ** 2) + 0.3 * np.sum((qb - qc) ** 2))
        return e

    rng = np.random.default_rng(3)
    best = None
    for _ in range(a.tries):
        q0, q1 = rng.uniform(lo, hi), rng.uniform(lo, hi)
        r_ = minimize(cost, np.concatenate([q0, q0, q1, q1]), method="L-BFGS-B",
                      bounds=list(zip(lo, hi, strict=False)) * 4, options={"maxiter": 3000})  # fmt: skip
        if best is None or r_.fun < best.fun:
            best = r_
    qa, qb, qc, qd = unpack(best.x)
    P = {k: st.fk(q) for k, q in zip("abcd", (qa, qb, qc, qd), strict=False)}
    Rb, Rc = P["b"][1], P["c"][1]
    pa, _, _ = grasp_point(P["a"][1])
    pb = pa + lift
    rel = o - pa
    pd = o_place - (Rc @ Rb.T) @ rel
    up = (Rc @ Rb.T @ axis)[2]
    res = {
        "args": vars(a),
        "cost": float(best.fun),
        "bowl_origin": o.round(4).tolist(),
        "bowl_axis": axis.round(4).tolist(),
        "rim_point": pa.round(4).tolist(),
        "rim_point_overhang": round(float(a.edge_x - pa[0]), 4),
        "plate": plate.round(4).tolist(),
        "rel": rel.round(4).tolist(),
        "residual_tilt_deg": round(math.degrees(math.acos(np.clip(up, -1, 1))), 1),
        "closing_axis_z_at_grasp": round(float((P["a"][1] @ n_w)[2]), 3),
        "palm_z_at_grasp": round(float(P["a"][1][2, 1]), 3),
        "pos_err_cm": {
            "a": round(float(np.linalg.norm(P["a"][0] - pa)) * 100, 2),
            "b": round(float(np.linalg.norm(P["b"][0] - pb)) * 100, 2),
            "c": round(float(np.linalg.norm(P["c"][0] - pc)) * 100, 2),
            "d": round(float(np.linalg.norm(P["d"][0] - pd)) * 100, 2),
        },
        "rot_ab_deg": round(math.degrees(rotdiff(P["a"][1], Rb)), 1),
        "rot_cd_deg": round(math.degrees(rotdiff(Rc, P["d"][1])), 1),
        "over_table_min_z_at_grasp": round(float(over_table_min_z(qa, a.edge_x) - tz), 4),
        "hand_min_z_at_place_above_plate": round(float(hand_pts(qd)[:, 2].min() - plate[2]), 4),
        "poses": {
            k: {"q": q.round(4).tolist(), "p": P[k][0].round(4).tolist(), "R": P[k][1].round(5).tolist(),
                "fingers": P[k][1][:, 0].round(3).tolist(), "palm": P[k][1][:, 1].round(3).tolist(),
                "closing": (P[k][1] @ n_w).round(3).tolist()}
            for k, q in zip("abcd", (qa, qb, qc, qd), strict=False)
        },  # fmt: skip
        "place_target": pd.round(4).tolist(),
        "R_rel": (Rc @ Rb.T).round(5).tolist(),
        "min_joint_margin_rad": round(float(min(min(min(q - lo), min(hi - q)) for q in (qa, qb, qc, qd))), 3),
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("cost", "residual_tilt_deg", "palm_z_at_grasp", "closing_axis_z_at_grasp", "pos_err_cm",
                                          "rot_ab_deg", "rot_cd_deg", "over_table_min_z_at_grasp",
                                          "hand_min_z_at_place_above_plate", "min_joint_margin_rad")}))
    print({k: (v["fingers"], v["palm"], v["closing"]) for k, v in res["poses"].items()})


if __name__ == "__main__":
    main()
