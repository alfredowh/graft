# ruff: noqa: E501, B023
"""Write the table-edge recovery program (src/graft/recovery_api format) from an edge flip plan
(flip_plan.py --edge-x ...).

Stage 1: pinch the upside-down bowl's foot (fingers down), slide it to the table's near edge so
its rim overhangs. Stage 2: grasp the overhanging rim from below the table top with the plan's
R1, lift, replay the planned joint-space turn to R2 (the welded bowl turns upright), carry it to
the plate, set it down and let go. No model call, no new primitive.

    uv run python dev/upside_down/make_edge_program.py data/g1_upside_down/plan_edge.json \
        dev/upside_down/flip_edge.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TEMPLATE = '''\
# ruff: noqa  (a recovery program: the robot API names are injected by src/graft/recovery_api)
# fmt: off
# Upside-down bowl -> upright on the plate, one hand, using the table's near edge
# (hand-written, no model call; plan {plan_name}).
# The grasp assist welds the bowl to the hand, so the bowl turns exactly as the wrist turns.
# 1. Pinch the foot (the top of the upside-down bowl), slide the bowl to the near table edge
#    so its rim overhangs by OVERHANG.
# 2. Grasp the overhanging rim from below the table top with rotation R1 (fingers {f1}),
#    lift, replay a precomputed joint-space turn to R2 (fingers {f2}): the bowl turns by
#    R_REL = R2 @ R1.T, axis down -> up (planned residual tilt {tilt} deg).
# 3. Carry with R2 held, set the bowl on the plate, let go, back the hand out.
R1 = {R1}
R2 = {R2}
R_REL = {RREL}
AIR1 = {AIR1}
AIR2 = {AIR2}
WAYPOINTS = {WPS}  # empty: one move AIR1 -> AIR2, which the driver runs as a planned joint-space turn
EDGE_X = {EDGE_X}       # table near edge, robot base frame
OVERHANG = {OVERHANG}   # rim beyond the edge after the slide
PINCH_DZ = {PINCH_DZ}   # pinch relative to the rim height at the stage-2 grasp
DROP = {DROP}           # bowl base this far above the surface when the hand opens
FREE_XY = {FREE_XY}     # where the flipped bowl is set down (None: onto the plate)
FD = (0.0, 0.0, 0.0)    # fingers down


def mv(M, v):
    return [sum(M[i][j] * v[j] for j in range(3)) for i in range(3)]


def add(a, b, k=1.0):
    return [a[i] + k * b[i] for i in range(3)]


def trim(target, R=None, rounds=3):
    """The arm settles 1-2 cm off a commanded pose (tracking offset): command target + error."""
    cmd = list(target)
    for _ in range(rounds):
        t = tcp()
        e = [target[i] - t[i] for i in range(3)]
        if math.sqrt(sum(v * v for v in e)) < 0.003:
            return
        cmd = [cmd[i] + e[i] for i in range(3)]
        if R is None:
            move(cmd, steps=5)
        else:
            move(cmd, R=R, steps=5)


def slide_to_edge(b):
    # pinch the foot (the top of the upside-down bowl) with the hand already in R1: the hand
    # reaches much nearer the body that way than fingers down (x 0.16 vs 0.26 at this height)
    o = b["origin"]
    g = [o[0], o[1], o[2] + 0.004]
    move([g[0] - 0.04, g[1], g[2] + 0.08], R=R1, steps=25)
    move(g, R=R1, steps=12)
    trim(g, R1)
    close_hand(5)
    if holding() != "bowl":
        open_hand(4)
        move([g[0], g[1], g[2] + 0.08], R=R1, steps=10)
        return False
    t = tcp()
    xc = EDGE_X + BOWL_RIM_R - OVERHANG
    lift = 0.012
    move([t[0], t[1], t[2] + lift], R=R1, steps=6)
    dst = [xc + (t[0] - o[0]), t[1], t[2] + lift]
    move(dst, R=R1, steps=20)
    trim(dst, R1)
    note("slide: pinch %s for bowl centre x %.3f" % (tcp(), xc))
    move([tcp()[0], tcp()[1], t[2] + 0.002], R=R1, steps=6)
    open_hand(4)
    t = tcp()
    move([t[0] - 0.03, t[1], t[2] + 0.06], R=R1, steps=10)
    return True


def flip_from_edge(b, plate):
    o, ax = b["origin"], b["axis"]
    c = add(o, ax, BOWL_RIM_DZ)  # rim centre (resting on the table)
    r = [c[0] - BOWL_RIM_R, c[1], c[2]]  # rim point nearest the robot (over the edge)
    g = [r[0], r[1], r[2] + PINCH_DZ]
    note("edge grasp target %s, bowl centre x %.3f" % ([round(v, 3) for v in g], c[0]))
    out = [g[0] - 0.07, g[1], g[2]]  # in front of the edge, rim height
    move([out[0], out[1], g[2] + 0.10], R=R1, steps=25)
    move(out, R=R1, steps=12)
    move(g, R=R1, steps=10)
    trim(g, R1)
    close_hand(6)
    t0 = tcp()
    note("closed at %s holding=%s" % (t0, holding()))
    if holding() != "bowl":
        open_hand(4)
        move(out, R=R1, steps=10)
        return False
    rel = [o[i] - t0[i] for i in range(3)]  # bowl origin from the pinch, at the grasp
    move([t0[0], t0[1], t0[2] + 0.05], R=R1, steps=10)
    move(AIR1, R=R1, steps=15)
    if WAYPOINTS:
        for w in WAYPOINTS:
            move(w[0], R=w[1], steps=3)
    else:
        move(AIR2, R=R2, steps=30)
    hold(4)
    off = mv(R_REL, rel)  # bowl origin from the pinch, after the turn (from the grasp)
    seen = look()  # the held bowl is in view: measure where it really hangs
    sb, tn = seen["bowl"], tcp()
    if sb["origin"] is not None and sb["upright"]:
        off_seen = [sb["origin"][i] - tn[i] for i in range(3)]
        d = math.sqrt(sum((off_seen[i] - off[i]) ** 2 for i in range(3)))
        note("held bowl seen: offset %s vs predicted %s (%.3f m apart)" % (
            [round(v, 3) for v in off_seen], [round(v, 3) for v in off], d))
        if d < 0.04:
            off = off_seen
    else:
        note("held bowl not upright in view (upright=%s tipped=%s)" % (sb["upright"], sb["tipped"]))
    if FREE_XY:  # set it down upright on free table space; the normal task then moves it
        tgt = [FREE_XY[0] - off[0], FREE_XY[1] - off[1], TABLE_Z + DROP - off[2]]
    else:  # straight onto the plate
        tgt = [plate["xy"][0] - off[0], plate["xy"][1] - off[1], plate["z"] + 0.012 + DROP - off[2]]
    note("turned: tcp %s, place pinch at %s" % (tcp(), [round(v, 3) for v in tgt]))
    move([tgt[0], tgt[1], tgt[2] + 0.08], R=R2, steps=20)
    move(tgt, R=R2, steps=12)
    trim(tgt, R2)
    open_hand(5)
    hold(5)
    t = tcp()
    back = [-R2[0][0], -R2[1][0]]  # back the hand out along its fingers, then up
    n = math.hypot(back[0], back[1]) or 1.0
    move([t[0] + 0.05 * back[0] / n, t[1] + 0.05 * back[1] / n, t[2] + 0.01], R=R2, steps=10)
    t = tcp()
    move([t[0], t[1], t[2] + 0.08], R=R2, steps=10)
    return True


s = look()
b = s["bowl"]
PLATE0 = s["plate"]["xy"]  # plate seen before anything touched it (the bowl may hide it later)
if not b["upside_down"] or b["origin"] is None or s["plate"]["xy"] is None:
    note("not an upside-down bowl with a visible plate; nothing done")
else:
    if b["origin"][0] - BOWL_RIM_R > EDGE_X - OVERHANG + 0.008:
        ok = slide_to_edge(b)
        note("slide to edge: %s" % ok)
        s = look()
        b = s["bowl"]
    if b["upside_down"] and b["origin"] is not None:
        flip_from_edge(b, s["plate"])
def bowl_to_plate(s):
    """The normal task on an upright bowl: grip D (grip_pose) pick, place on the plate centre."""
    b, p = s["bowl"]["origin"], s["plate"]["xy"]
    if PLATE0 is not None and math.hypot(p[0] - PLATE0[0], p[1] - PLATE0[1]) < 0.04:
        if math.hypot(s["bowl"]["xy"][0] - p[0], s["bowl"]["xy"][1] - p[1]) < 0.09:
            p = PLATE0  # bowl next to / on the plate hides part of it: trust the first look
    g = grip_pose(b)
    move([g["xyz"][0], g["xyz"][1], g["xyz"][2] + 0.10], R=g["R"], steps=20)
    move(g["xyz"], R=g["R"], steps=8)
    close_hand(6)
    if holding() != "bowl":
        open_hand(4)
        move([g["xyz"][0], g["xyz"][1], g["xyz"][2] + 0.10], R=g["R"], steps=10)
        note("grip D missed the upright bowl")
        return
    move([g["xyz"][0], g["xyz"][1], g["xyz"][2] + 0.10], R=g["R"], steps=12)
    h = grip_pose([p[0], p[1], TABLE_Z + 0.012])
    move([h["xyz"][0], h["xyz"][1], h["xyz"][2] + 0.10], R=h["R"], steps=20)
    move(h["xyz"], R=h["R"], steps=8)
    open_hand(5)
    move([h["xyz"][0], h["xyz"][1], h["xyz"][2] + 0.10], R=h["R"], steps=10)


s2 = look()
if s2["bowl"]["upright"] and s2["bowl"]["origin"] is not None and s2["plate"]["xy"] is not None:
    bx, px = s2["bowl"]["xy"], s2["plate"]["xy"]
    d = math.hypot(bx[0] - px[0], bx[1] - px[1])
    if d > 0.015:
        note("upright, %.3f m from the plate centre: normal bowl-to-plate" % d)
        bowl_to_plate(s2)
        s2 = look()
note("after: upright=%s upside_down=%s tipped=%s bowl=%s plate=%s" % (
    s2["bowl"]["upright"], s2["bowl"]["upside_down"], s2["bowl"]["tipped"],
    s2["bowl"]["xy"], s2["plate"]["xy"]))
'''


def r4(M):
    return [[round(v, 4) for v in row] for row in M]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--edge-x", type=float, default=0.22)
    ap.add_argument("--overhang", type=float, default=0.025)
    ap.add_argument("--pinch-dz", type=float, default=0.0)
    ap.add_argument("--drop", type=float, default=0.01)
    ap.add_argument("--free-xy", default="", help="set the flipped bowl down here, e.g. 0.33,-0.20")
    ap.add_argument(
        "--air-dz",
        type=float,
        default=0.0,
        help="raise the turn (AIR1, AIR2) by this much: the joint-space turn dips",
    )
    ap.add_argument(
        "--single-turn",
        action="store_true",
        help="turn with one move (the driver's planned joint-space turn), no waypoints",
    )
    a = ap.parse_args()
    plan = json.loads(a.plan.read_text(encoding="utf-8"))
    P = plan["poses"]
    code = TEMPLATE.format(
        plan_name=a.plan.name,
        f1=P["a"]["fingers"],
        f2=P["d"]["fingers"],
        tilt=plan["residual_tilt_deg"],
        R1=r4(P["b"]["R"]),
        R2=r4(P["c"]["R"]),
        RREL=r4(plan["R_rel"]),
        AIR1=[round(v, 4) for v in P["b"]["p"][:2]] + [round(P["b"]["p"][2] + a.air_dz, 4)],
        AIR2=[round(v, 4) for v in P["c"]["p"][:2]] + [round(P["c"]["p"][2] + a.air_dz, 4)],
        WPS=[]
        if a.single_turn
        else [[[round(v, 4) for v in w["p"]], r4(w["R"])] for w in plan["waypoints"]],
        EDGE_X=a.edge_x,
        OVERHANG=a.overhang,
        PINCH_DZ=a.pinch_dz,
        DROP=a.drop,
        FREE_XY=None if not a.free_xy else [float(v) for v in a.free_xy.split(",")],
    )
    a.out.write_text(code, encoding="utf-8")
    print("wrote", a.out, len(code), "chars")


if __name__ == "__main__":
    main()
