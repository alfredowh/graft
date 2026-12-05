# ruff: noqa: E501, B023
"""Write a recovery program (src/graft/recovery_api format) from a flip plan (flip_plan.py).

The plan's rotations and turn waypoints become constants in the program, so the program needs
no model call and no new primitive: it only uses look, move(xyz, R=...), close_hand, open_hand,
hold, tcp, holding and note.

    uv run python dev/upside_down/make_program.py data/g1_upside_down/plan_a.json \
        dev/upside_down/flip_planned_a.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TEMPLATE = '''\
# Upside-down bowl -> upright on the plate with one hand (hand-written, no model call).
# The grasp assist welds the bowl to the hand, so the bowl turns exactly as the wrist turns.
# Plan {plan_name}: grasp the rim with rotation R1 (fingers {f1}), lift to AIR1, replay a
# precomputed joint-space turn (waypoints) to R2 (fingers {f2}): the bowl turns by
# R_REL = R2 @ R1.T, which maps the bowl's axis from down to up (planned residual tilt
# {tilt} deg). Then carry with R2 held, set the bowl down on the plate and let go.
R1 = {R1}
R2 = {R2}
R_REL = {RREL}
AIR1 = {AIR1}
WAYPOINTS = {WPS}
FINGERS2 = {F2}
PINCH_DZ = {PINCH_DZ}   # pinch this far above the rim point (grasp tolerance is 2.5 cm)
DROP = {DROP}           # bowl base this far above the plate when the hand opens


def mv(M, v):
    return [sum(M[i][j] * v[j] for j in range(3)) for i in range(3)]


def mvT(M, v):
    return [sum(M[j][i] * v[j] for j in range(3)) for i in range(3)]


def add(a, b, k=1.0):
    return [a[i] + k * b[i] for i in range(3)]


def trim(target, R, rounds=3):
    """The arm settles 1-2 cm off a commanded pose (tracking offset): command target + error."""
    cmd = list(target)
    for _ in range(rounds):
        t = tcp()
        e = [target[i] - t[i] for i in range(3)]
        if math.sqrt(sum(v * v for v in e)) < 0.003:
            return
        cmd = [cmd[i] + e[i] for i in range(3)]
        move(cmd, R=R, steps=5)


s = look()
b = s["bowl"]
if not b["upside_down"] or b["origin"] is None or s["plate"]["xy"] is None:
    note("not an upside-down bowl with a visible plate; nothing done")
else:
    o, ax, pxy, pz = b["origin"], b["axis"], s["plate"]["xy"], s["plate"]["z"]
    c = add(o, ax, BOWL_RIM_DZ)  # rim centre (the rim rests on the table)
    # pick the rim point that ends on the wrist side of the upright bowl (hand outside it)
    n = math.hypot(FINGERS2[0], FINGERS2[1]) or 1.0
    u = [-FINGERS2[0] / n, -FINGERS2[1] / n, 0.0]
    r = add(c, mvT(R_REL, [BOWL_RIM_R * u[0], BOWL_RIM_R * u[1], 0.0]))
    g = [r[0], r[1], max(r[2] + PINCH_DZ, TABLE_Z + 0.012)]
    note("grasp target %s (rim point %s)" % ([round(v, 3) for v in g], [round(v, 3) for v in r]))
    move([g[0], g[1], g[2] + 0.10], R=R1, steps=25)
    move([g[0], g[1], g[2] + 0.03], R=R1, steps=10)
    move(g, R=R1, steps=8)
    trim(g, R1)
    close_hand(6)
    t0 = tcp()
    note("closed at %s holding=%s" % (t0, holding()))
    if holding() != "bowl":
        open_hand(4)
        move([t0[0], t0[1], t0[2] + 0.08], R=R1, steps=10)
        note("grasp missed")
    else:
        rel = [o[i] - t0[i] for i in range(3)]  # bowl origin from the pinch, at the grasp
        move([t0[0], t0[1], t0[2] + 0.06], R=R1, steps=10)
        move(AIR1, R=R1, steps=15)
        for w in WAYPOINTS:
            move(w[0], R=w[1], steps=3)
        hold(4)
        off = mv(R_REL, rel)  # bowl origin from the pinch, after the turn
        tgt = [pxy[0] - off[0], pxy[1] - off[1], pz + 0.012 + DROP - off[2]]
        note("turned: tcp %s, place pinch at %s" % (tcp(), [round(v, 3) for v in tgt]))
        move([tgt[0], tgt[1], tgt[2] + 0.08], R=R2, steps=20)
        move(tgt, R=R2, steps=12)
        trim(tgt, R2)
        open_hand(5)
        hold(5)
        t = tcp()  # back the hand out along its fingers (it straddles the rim), then up
        move([t[0] + 0.05 * u[0], t[1] + 0.05 * u[1], t[2] + 0.01], R=R2, steps=10)  # u: toward the wrist
        t = tcp()
        move([t[0], t[1], t[2] + 0.08], R=R2, steps=10)
s2 = look()
note("after: upright=%s upside_down=%s tipped=%s bowl=%s plate=%s" % (
    s2["bowl"]["upright"], s2["bowl"]["upside_down"], s2["bowl"]["tipped"],
    s2["bowl"]["xy"], s2["plate"]["xy"]))
'''


def r5(M):
    return [[round(v, 4) for v in row] for row in M]


def main() -> None:
    plan_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    pinch_dz = float(sys.argv[3]) if len(sys.argv) > 3 else 0.012
    drop = float(sys.argv[4]) if len(sys.argv) > 4 else 0.015
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    P = plan["poses"]
    wps = [[[round(v, 4) for v in w["p"]], r5(w["R"])] for w in plan["waypoints"]]
    code = TEMPLATE.format(
        plan_name=plan_path.name,
        f1=P["a"]["fingers"],
        f2=P["d"]["fingers"],
        tilt=plan["residual_tilt_deg"],
        R1=r5(P["b"]["R"]),
        R2=r5(P["c"]["R"]),
        RREL=r5(plan["R_rel"]),
        AIR1=[round(v, 4) for v in P["b"]["p"]],
        WPS=wps,
        F2=[round(v, 3) for v in P["c"]["fingers"]],
        PINCH_DZ=pinch_dz,
        DROP=drop,
    )
    out.write_text(code, encoding="utf-8")
    print("wrote", out, len(code), "chars")


if __name__ == "__main__":
    main()
