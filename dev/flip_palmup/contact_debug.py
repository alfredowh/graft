# ruff: noqa: E501
"""Run a recovery program on the F25 scene (robot only, no video) and log hand-bowl contacts per step."""

import sys

import numpy as np
from graft import failure_cases as FC
from graft import recovery_api as RA
from graft import sim as S
from graft import twin as T

S.GRIP = "wall_normal"
case = next(c for c in FC.CASES if c["id"] == "F25")
sc = case["scene"]
lay = S.Layout(bowl_xy=tuple(sc["bowl_xy"]), plate_xy=tuple(sc["plate_xy"]), bowl_yaw=np.radians(sc.get("bowl_yaw_deg", 0)), bowl_pose="upside_down")
np.random.seed(1000)
st = S.Station(lay, render=True)
m, d = st.model, st.data
run = RA.ProgramRun(open(sys.argv[1], encoding="utf-8").read())


def perceive(station):
    state, _ = T.estimate(station, noise=True)
    return RA.look_result(state, station)


k = 0
for _ in RA.drive(run, st, perceive):
    k += 1
    hits = []
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
        if ("right" in b1 + b2) and not (b1.startswith("right") and b2.startswith("right")):
            hits.append((b1 if b1 != "bowl" else b2, round(float(c.dist), 4)))
    if st.bowl_contact or hits or k % 20 == 0:
        import mujoco
        fr = np.zeros(6)
        hg = [g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith("right_hand")]
        md = min(mujoco.mj_geomDistance(m, d, a, b, 0.1, fr) for a in hg for b in st.bowl_geoms)
        V = []
        for g in hg:
            mid = m.geom_dataid[g]
            if mid < 0:
                continue
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            V.append(d.geom_xpos[g] + m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T)
        V = np.vstack(V) - st.base
        pp = st.tcp_pose()[0]
        lowx = V[V[:, 2] < V[:, 2].min() + 0.01]
        print("   hand verts: z min %.3f above table, x min %.3f (rel pinch %+.3f), lowest band x %.3f..%.3f" % (V[:, 2].min() - (S.TABLE_H - S.STAND_Z), V[:, 0].min(), V[:, 0].min() - pp[0], lowx[:, 0].min(), lowx[:, 0].max()))
        print(k, "contact" if st.bowl_contact else "-", st.tcp_pose()[0].round(3), "bowl", st.objects()["bowl"].round(3), "min dist %+.4f" % md, hits[:3])
print("notes", run.notes, "err", run.error)
