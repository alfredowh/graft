"""Workstation tasks of the G1 cell, beyond bowl-to-plate.

A *cell* is a list of workstations, each with one task (the studio's scene selector writes it):

    [{"id": "workstation", "task": "bowl_to_plate"},
     {"id": "workstation_2", "task": "pack_order", "order": ["butter", "chocolate_pudding"]}]

Tasks (industrial names in brackets):
- bowl_to_plate: the original task (tools/g1/sim.py, experts.py, SmolVLA).
- pack_order [order picking / kitting]: pick the ordered grocery boxes from the pick area and put
  them into a kitting tray; the other boxes stay. Done = every ordered item inside the tray, no
  other item in it, hand empty.
- load_drawer [machine tending]: open the drawer of a parts cabinet, put the part (cookies box)
  in, close the drawer. Done = drawer closed (< 1 cm), part inside the drawer, hand empty.

Every task is laid out in its workstation's base frame (x forward, y left, metres from the pelvis
standing at that station), inside the measured reach map of the right arm (x 0.29-0.41,
y -0.30 to -0.05). Objects come from LIBERO's HOPE set; the tray and the drawer cabinet are built
from boxes (LIBERO's cabinets are 27-35 cm tall: on the table their drawers are out of reach).
The grasp is the cell's weld assist (sim.py): it locks an object when the closed hand's pinch
point is within 2.5 cm of the object's grasp feature (`gp_<name>` site: top centre of a box, the
middle of the drawer handle).

Perception is the camera twin's method (twin.py): head-camera depth + instance masks (simulator
segmentation as the SAM 3 stand-in), back-projected to points; each object is its point cloud's
centre and top. Programs read only that estimate, never the simulator state; `truth()` reads the
simulator and is for evaluation only.
"""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HOPE = ROOT / "ASPIRE/third_party/LIBERO-PRO/libero/libero/assets/stable_hope_objects"
# layouts, cell checks and perceived-state checks live in the stdlib module (re-exported here)
from tools.g1.task_specs import (  # noqa: F401, E402
    CAB,
    CONTAINERS,
    DEFAULT_ORDER,
    DRAWER,
    DRAWER_CLOSED_M,
    DRAWER_CLOSED_SEEN_M,
    DRAWER_OPEN_M,
    DRAWER_PART,
    ITEMS,
    MAX_ORDER,
    MAX_STATIONS,
    PACK_ITEMS,
    PART,
    STAND_Z,
    STATION_IDS,
    TABLE_H,
    TABLE_X,
    TABLE_Z,
    TASK_IDS,
    TASK_NAMES,
    TASK_OBJECTS,
    TRAY,
    TRAY_SLOTS,
    check_cell,
    in_container,
    normalize_cell,
    task_at,
)

# ---- scene building ------------------------------------------------------------------------------


@cache
def _hope_bottom(name: str) -> tuple[float, float]:
    """(lowest, highest) mesh z of a HOPE object in its body frame."""
    m = mujoco.MjSpec.from_file(str(HOPE / name / f"{name}.xml")).compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    lo, hi = 9.0, -9.0
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            a, k = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            z = (m.mesh_vert[a : a + k] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2]
            lo, hi = min(lo, float(z.min())), max(hi, float(z.max()))
    return lo, hi


def _add_hope(spec, name: str, xy, yaw: float) -> None:
    child = mujoco.MjSpec.from_file(str(HOPE / name / f"{name}.xml"))
    for el in [*child.meshes, *child.textures]:
        if el.file:
            el.file = str(HOPE / name / el.file)
    lo, hi = _hope_bottom(name)
    frame = spec.worldbody.add_frame(
        pos=[xy[0], xy[1], TABLE_H - lo + 0.002], quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    )
    body = frame.attach_body(child.worldbody.first_body().bodies[0], f"{name}_", "")
    body.pos = [0, 0, 0]
    body.add_freejoint()
    body.name = name
    body.add_site(name=f"gp_{name}", pos=[0, 0, hi], size=[0.004] * 3, rgba=[0, 1, 0, 0])


def _box(body, pos, half, rgba, name=None, **kw):
    body.add_geom(
        name=name or "",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=list(pos),
        size=list(half),
        rgba=list(rgba),
        **kw,
    )


def _add_tray(spec, xy) -> None:
    """Kitting tray (KLT-like): open box, free body so a push fault can move it."""
    (ix, iy), h, t, f = TRAY["inner"], TRAY["wall_h"], TRAY["t"], TRAY["floor"]
    b = spec.worldbody.add_body(name="tray", pos=[xy[0], xy[1], TABLE_H + 0.001])
    b.add_freejoint()
    blue = [0.16, 0.38, 0.66, 1]
    _box(b, (0, 0, f / 2), (ix / 2 + t, iy / 2 + t, f / 2), blue, mass=0.15)
    for sx in (-1, 1):
        _box(b, (sx * (ix / 2 + t / 2), 0, h / 2), (t / 2, iy / 2 + t, h / 2), blue, mass=0.06)
    for sy in (-1, 1):
        _box(b, (0, sy * (iy / 2 + t / 2), h / 2), (ix / 2, t / 2, h / 2), blue, mass=0.06)


def _add_drawer_unit(spec, ox: float, oy: float) -> None:
    """Parts cabinet with one drawer that opens towards the robot (slide joint along x)."""
    fx, depth, (y0, y1), h, t = CAB["front_x"], CAB["depth"], CAB["y"], CAB["h"], CAB["t"]
    cy, wy = (y0 + y1) / 2, (y1 - y0) / 2
    grey, front, metal = [0.62, 0.64, 0.66, 1], [0.86, 0.47, 0.16, 1], [0.25, 0.25, 0.27, 1]
    cab = spec.worldbody.add_body(name="cabinet", pos=[ox + fx, oy + cy, TABLE_H])
    _box(cab, (depth / 2, 0, h - t / 2), (depth / 2, wy, t / 2), grey)  # top
    _box(cab, (depth / 2, 0, t / 2), (depth / 2, wy, t / 2), grey)  # bottom
    _box(cab, (depth - t / 2, 0, h / 2), (t / 2, wy, h / 2), grey)  # back
    for sy in (-1, 1):
        _box(cab, (depth / 2, sy * (wy - t / 2), h / 2), (depth / 2, t / 2, h / 2), grey)
    # drawer: front panel at x = 0 of its body, box behind it
    dw, dd, fz, wh = wy - t - 0.003, depth - 2 * t - 0.004, DRAWER["floor_z"], DRAWER["wall_h"]
    dr = cab.add_body(name="drawer", pos=[0, 0, 0])
    dr.add_joint(
        name="drawer_slide",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[1, 0, 0],
        range=[-DRAWER["travel"] - 0.01, 0.0],
        damping=4.0,
        frictionloss=0.3,
        armature=0.05,
    )
    _box(dr, (0.006, 0, h / 2), (0.006, wy - 0.002, h / 2 - 0.004), front, mass=0.15)
    _box(dr, (dd / 2 + 0.012, 0, fz), (dd / 2, dw, 0.003), grey, mass=0.08)  # floor
    _box(dr, (dd + 0.012, 0, fz + wh / 2), (0.003, dw, wh / 2), grey, mass=0.03)  # back
    for sy in (-1, 1):
        _box(dr, (dd / 2 + 0.012, sy * dw, fz + wh / 2), (dd / 2, 0.003, wh / 2), grey, mass=0.03)
    hx, hz = -DRAWER["handle_dx"], DRAWER["handle_z"]
    dr.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[hx, -0.04, hz, hx, 0.04, hz],
        size=[0.006, 0, 0],
        rgba=metal,
        mass=0.02,
    )
    for sy in (-1, 1):
        _box(dr, (hx / 2, sy * 0.035, hz), (-hx / 2, 0.004, 0.004), metal, mass=0.005)
    dr.add_site(name="gp_drawer", pos=[hx, 0, hz], size=[0.004] * 3, rgba=[0, 1, 0, 0])
    # the slide joint and its range carry the drawer; cabinet-drawer contacts would only jam it
    # (the cabinet is static, so MuJoCo's parent filter does not apply)
    spec.add_exclude(bodyname1="cabinet", bodyname2="drawer")


def jitter(seed: int, name: str) -> tuple[float, float, float]:
    """Small seeded placement noise per object (dx, dy, dyaw): 1.2 cm and 8 deg."""
    rng = np.random.default_rng([seed, sum(map(ord, name))])
    return (*rng.uniform(-0.012, 0.012, 2), float(rng.uniform(-0.14, 0.14)))


def add_task_objects(spec, ws: dict, origin) -> list[str]:
    """Add one workstation's task objects (placement noise from ws["seed"]); returns the
    graspable body names."""
    ox, oy, _ = origin
    seed = int(ws.get("seed", 0))
    task = ws["task"]
    if task == "pack_order":
        for name, p in PACK_ITEMS.items():
            dx, dy, dyaw = jitter(seed, name)
            _add_hope(spec, name, (ox + p["xy"][0] + dx, oy + p["xy"][1] + dy), p["yaw"] + dyaw)
        _add_tray(spec, (ox + TRAY["xy"][0], oy + TRAY["xy"][1]))
        return list(PACK_ITEMS)
    if task == "load_drawer":
        dx, dy, dyaw = jitter(seed, DRAWER_PART)
        _add_hope(
            spec,
            DRAWER_PART,
            (ox + PART["xy"][0] + dx, oy + PART["xy"][1] + dy),
            PART["yaw"] + dyaw,
        )
        _add_drawer_unit(spec, ox, oy)
        return [DRAWER_PART, "drawer"]
    return []


# ---- perception (camera twin, generic objects) ---------------------------------------------------


def perceive(station, names: list[str], noise: bool = False) -> dict:
    """Head-camera estimate of each named body: centre (x, y), top z, visible points; for the
    drawer also the front face x, the opening and the handle point. Base frame."""
    from tools.g1 import twin as T

    cap = T.capture(station, noise)
    m = station.model
    out = {}
    for name in names:
        mask = cap["body"] == m.body(name).id
        pts = T.backproject(station, cap["depth"], mask) if mask.any() else np.zeros((0, 3))
        if len(pts) < 30:
            out[name] = {"xy": None, "top_z": None, "points": int(len(pts))}
            continue
        est = {
            "xy": [round(float(v), 4) for v in pts[:, :2].mean(0)],
            "top_z": round(float(np.percentile(pts[:, 2], 98)), 4),
            "points": int(len(pts)),
        }
        if name == "drawer":
            front = pts[pts[:, 2] > TABLE_Z + 0.02]  # the front panel and handle face the camera
            fx = float(np.percentile(front[:, 0], 3)) + DRAWER["handle_dx"]  # handle -> panel
            panel = front[front[:, 0] > fx - 0.002]
            est["front_x"] = round(fx, 4)
            est["opening_m"] = round(CAB["front_x"] - fx, 4)
            hy = float(np.median(panel[:, 1])) if len(panel) else float(np.mean(CAB["y"]))
            est["handle"] = [
                round(fx - DRAWER["handle_dx"], 4),
                round(hy, 4),
                round(TABLE_Z + DRAWER["handle_z"], 4),
            ]
        out[name] = est
    return out


# ---- code programs (10-D TCP actions, fingers down) ----------------------------------------------


def _smooth(x: float) -> float:
    return x * x * (3 - 2 * x)


def _line(station, a, b, closure: float, steps: int):
    from tools.g1 import sim as S

    a, b = np.asarray(a, float), np.asarray(b, float)
    for p, R in station.turn_first(station.rest_rot, b):  # from grip D: joint-space turn
        a = p
        yield np.concatenate([p, S.rot6d(R), [closure]])
    for k in range(1, steps + 1):  # the station's resting orientation (Station.set_rest), held
        p = a + (b - a) * _smooth(k / steps)
        yield np.concatenate([p, S.rot6d(station.rest_rot), [closure]])


def _hold(station, p, closure: float, steps: int):
    from tools.g1 import sim as S

    for _ in range(steps):
        yield np.concatenate([np.asarray(p, float), S.rot6d(station.rest_rot), [closure]])


PACK_GRIP_DZ = -0.005  # pack: pinch 5 mm below the box top, fingers on the long sides (carry tilt
# 30 -> 13 deg for the pudding vs +6 mm; -10 mm brings the fingertips to the table)


def pick_place_actions(
    station, top: np.ndarray, place: np.ndarray, item_h: float, low: bool = False
):
    """Top pinch of a box at `top` (its top centre), carry, set it down with its bottom at
    `place` (x, y, floor z). low: shorter vertical moves (the tray: its 3.5 cm wall), so the
    pack station's held wrist orientation stays in reach; the drawer keeps the higher ones."""
    h = (0.06, 0.07, 0.07, 0.06) if low else (0.08, 0.10, 0.09, 0.08)
    start = station.tcp_pose()[0]
    grip = top + np.array([0, 0, PACK_GRIP_DZ if low else 0.006])
    above = top + np.array([0, 0, h[0]])
    yield from _line(station, start, above, 0.0, 10)
    yield from _line(station, above, grip, 0.0, 6)
    yield from _hold(station, grip, 1.0, 4)
    lift = grip + np.array([0, 0, h[1]])
    yield from _line(station, grip, lift, 1.0, 6)
    down = np.array([place[0], place[1], place[2] + item_h + 0.006 + 0.008])
    over = down + np.array([0, 0, h[2]])
    yield from _line(station, lift, over, 1.0, 10)
    yield from _line(station, over, down, 1.0, 6)
    yield from _hold(station, down, 0.0, 3)
    yield from _line(station, down, down + np.array([0, 0, h[3]]), 0.0, 5)


def drawer_actions(station, handle: np.ndarray, open_: bool):
    """Hook the handle from above, pull it out (open) or push it in (close), let go."""
    start = station.tcp_pose()[0]
    above = handle + np.array([0, 0, 0.06])
    yield from _line(station, start, above, 0.0, 10)
    yield from _line(station, above, handle, 0.0, 6)
    yield from _hold(station, handle, 1.0, 4)
    # pushing in overshoots by 2.5 cm: the arm lags its target by ~1.5 cm under load, the
    # cabinet's end stop takes the rest
    dx = -DRAWER["travel"] if open_ else DRAWER["travel"] + 0.025
    end = handle + np.array([dx, 0, 0])
    yield from _line(station, handle, end, 1.0, 14)
    yield from _hold(station, end, 1.0, 4)
    yield from _hold(station, end, 0.0, 3)
    yield from _line(station, end, end + np.array([0, 0, 0.07]), 0.0, 5)


def place_target(container: str, est: dict, slot: int = 0) -> np.ndarray | None:
    """(x, y, floor z) where an item should land, from the perceived container."""
    if container == "tray":
        if est.get("xy") is None:
            return None
        sx, sy = TRAY_SLOTS[min(slot, len(TRAY_SLOTS) - 1)]
        return np.array([est["xy"][0] + sx, est["xy"][1] + sy, TABLE_Z + TRAY["floor"] + 0.001])
    if container == "drawer":
        if est.get("front_x") is None:
            return None
        cy = est["handle"][1]
        x = est["front_x"] + 0.012 + 0.5 * max(est["opening_m"] - 0.012, 0.03)
        return np.array([x, cy, TABLE_Z + DRAWER["floor_z"] + 0.003])
    raise KeyError(container)


# ---- checks on the perceived state ---------------------------------------------------------------


# ---- simulator truth (evaluation only) ----------------------------------------------------------


def _local(station, name: str) -> np.ndarray:
    return station.body_xyz(name)


def truth(station, cell: list[dict]) -> dict:
    """Per-workstation truth from the simulator plus an overall `success` (every task done).
    Base-frame positions are relative to the robot's current stand point, so they are measured
    against each workstation's own origin here."""
    from tools.g1 import sim as S

    d, m = station.data, station.model
    per = {}
    for ws in cell:
        o = np.array(S.WORKSTATIONS[ws["id"]][:2])
        world = lambda n: d.xpos[m.body(n).id]  # noqa: E731
        if ws["task"] == "bowl_to_plate":
            r = station.success()
        elif ws["task"] == "pack_order":
            tray = world("tray")
            ix, iy = TRAY["inner"]
            inside = {}
            for n in PACK_ITEMS:
                rel = world(n)[:2] - tray[:2]
                inside[n] = bool(
                    abs(rel[0]) < ix / 2 and abs(rel[1]) < iy / 2 and world(n)[2] < tray[2] + 0.06
                )
            order = ws["order"]
            ok = all(inside[n] for n in order) and not any(
                inside[n] for n in PACK_ITEMS if n not in order
            )
            r = {
                "in_tray": inside,
                "order": order,
                "released": station.held is None,
                "success": bool(ok and station.held is None),
            }
        else:  # load_drawer
            q = float(d.qpos[m.jnt_qposadr[m.joint("drawer_slide").id]])
            dr = world("drawer")
            rel = world(DRAWER_PART) - dr
            y0, y1 = CAB["y"]
            inside = bool(
                0.012 < rel[0] < CAB["depth"]
                and abs(rel[1]) < (y1 - y0) / 2 - CAB["t"]
                and rel[2] < DRAWER["floor_z"] + 0.05
            )
            closed = q > -DRAWER_CLOSED_M
            r = {
                "drawer_opening_m": round(-q, 4),
                "closed": bool(closed),
                "part_in_drawer": inside,
                "released": station.held is None,
                "success": bool(closed and inside and station.held is None),
            }
        r["origin_xy"] = [float(v) for v in o]
        per[ws["id"]] = r
    out = {"success": all(r.get("success", False) for r in per.values()), "stations": per}
    bowl = next((r for r in per.values() if "bowl_to_plate_xy_m" in r), None)
    if bowl:  # the bowl metrics stay at the top level (catalog, reports)
        out.update({k: v for k, v in bowl.items() if k != "success"})
    return out


def fix_by_hand(station, ws: dict) -> str:
    """Simulated human intervention for a task (logged by the caller): finish what is missing."""
    from tools.g1 import sim as S

    m, d = station.model, station.data
    station.release()
    station.grasp_blocked = False
    o = np.array(S.WORKSTATIONS[ws["id"]][:2])

    def put(name, world_xyz):
        jid = m.body(name).jntadr[0]
        qa, va = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
        d.qpos[qa : qa + 3] = world_xyz
        d.qvel[va : va + 6] = 0

    if ws["task"] == "pack_order":
        tray = d.xpos[m.body("tray").id].copy()
        for k, n in enumerate(ws["order"]):
            sx, sy = TRAY_SLOTS[k]
            put(n, [tray[0] + sx, tray[1] + sy, tray[2] + 0.04])
        for n in PACK_ITEMS:
            if n not in ws["order"]:
                p = PACK_ITEMS[n]["xy"]
                put(n, [o[0] + p[0], o[1] + p[1], TABLE_H + 0.03])
        action = "ordered items put into the tray by hand"
    else:
        jq = m.jnt_qposadr[m.joint("drawer_slide").id]
        d.qpos[jq] = -DRAWER["travel"]
        mujoco.mj_forward(m, d)
        dr = d.xpos[m.body("drawer").id]
        put(DRAWER_PART, [dr[0] + 0.06, dr[1], dr[2] + DRAWER["floor_z"] + 0.03])
        mujoco.mj_forward(m, d)
        station._physics(station.q_target, 100)
        d.qpos[jq] = 0.0
        d.qvel[m.jnt_dofadr[m.joint("drawer_slide").id]] = 0
        action = "part put into the drawer and drawer closed by hand"
    mujoco.mj_forward(m, d)
    station._physics(station.q_target, 150)
    return action
