# ruff: noqa  (a recovery program: the robot API names are injected by src/graft/recovery_api)
# fmt: off
# Probe: pull an upside-down bowl to the table's near edge WITHOUT grasping. Fingers down, palm
# forward: the index and middle fingers hang 7-8.5 cm below the pinch point and their backs face
# the robot (7.2 cm behind the pinch point, hand_geom.py). Put the finger backs just behind the
# bowl's far rim, low, then push() toward the robot: the fingers drag the bowl like a hook.
EDGE_X = 0.22
OVERHANG = 0.035            # target: near rim this far beyond the edge
FD = (math.radians(-20), math.radians(-25), 0.001)  # fingers down, palm forward, tilted back 25 deg, rolled 20 (reachable on the drag path, pull_orient.py)
FINGER_BACK = 0.042         # lowest finger band's robot side this far behind the pinch point (mesh vertices, live)
FINGER_LOW = 0.050          # lowest finger point this far below the pinch point (mesh vertices, live)
GAP = 0.020                 # finger backs behind the far rim before the pull (look() is ~1 cm off)
LOW = 0.004                 # lowest finger point above the table before the pull
PRESS = 0.025               # during the pull, command the hand this far lower (keeps the fingers on the lip)


def trim(target, rounds=3):
    """The arm settles 1-2 cm off a commanded pose: command target + error (contact off)."""
    cmd = list(target)
    for _ in range(rounds):
        t = tcp()
        e = [target[i] - t[i] for i in range(3)]
        if math.sqrt(sum(v * v for v in e)) < 0.003:
            return
        cmd = [cmd[i] + e[i] for i in range(3)]
        move(cmd, tilt=FD, steps=5)


def drag(target, n_seg, steps=6):
    """push() toward target in n_seg segments, each one corrected by the arm's tracking offset."""
    t0 = tcp()
    cmd = list(t0)
    for k in range(1, n_seg + 1):
        want = [t0[i] + (target[i] - t0[i]) * k / n_seg for i in range(3)]
        t = tcp()
        cmd = [want[i] + (cmd[i] - t[i]) * 0.0 + (want[i] - t[i]) for i in range(3)]
        push(cmd, tilt=FD, steps=steps)


s = look()
b = s["bowl"]
note("start: bowl origin %s upside_down=%s" % (b["origin"], b["upside_down"]))
if b["upside_down"] and b["origin"] is not None:
    c = b["origin"]
    start = [c[0] + BOWL_RIM_R + GAP + FINGER_BACK, c[1], TABLE_Z + FINGER_LOW + LOW]
    move([start[0], start[1], start[2] + 0.08], tilt=FD, steps=25)
    move(start, tilt=FD, steps=12)
    trim(start)
    note("fingers behind the far rim: tcp %s (target %s)" % ([round(v, 3) for v in tcp()], [round(v, 3) for v in start]))
    xc = EDGE_X + BOWL_RIM_R - OVERHANG
    dx = c[0] - xc
    t = tcp()
    tgt = [t[0] - dx, t[1], t[2] - PRESS]  # pressed down: the sloped wall would lift the hand
    drag(tgt, n_seg=max(1, int(dx / 0.02)))  # 2 cm segments, ~3 mm per step
    hold(4)
    note("pulled: tcp %s (target %s)" % ([round(v, 3) for v in tcp()], [round(v, 3) for v in tgt]))
    t = tcp()
    move([t[0] + 0.03, t[1], t[2] + 0.08], tilt=FD, steps=10)
s = look()
b = s["bowl"]
note("after: bowl origin %s upside_down=%s near rim overhang %.3f" % (
    b["origin"], b["upside_down"], (EDGE_X - (b["origin"][0] - BOWL_RIM_R)) if b["origin"] else float("nan")))
