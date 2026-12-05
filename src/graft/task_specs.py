"""Workstation task specs of the G1 cell: layouts, cell validation, checks on the perceived state.

Standard library only (the studio, the catalog and the tests import it); the simulator side
(scene objects, perception, code programs, truth) is src/graft/tasks.py, which re-exports all of
this. Base frame of the workstation: x forward, y left, metres from the standing pelvis.
"""

from __future__ import annotations

import math

TABLE_H, TABLE_X, STAND_Z = 0.72, 0.42, 0.76  # same as sim.py (no import: sim imports this)
TABLE_Z = TABLE_H - STAND_Z  # table top in the base frame

TASK_IDS = ["bowl_to_plate", "pack_order", "load_drawer"]
TASK_NAMES = {
    "bowl_to_plate": "Bowl to plate",
    "pack_order": "Pack an order (kitting)",
    "load_drawer": "Load a drawer (machine tending)",
}
STATION_IDS = ["workstation", "workstation_2"]
MAX_STATIONS = 2

# ---- pack_order layout (base frame) --------------------------------------------------------------
# boxes lie flat, long side along y (yaw 90 deg for the HOPE meshes whose long side is x)
PACK_ITEMS = {
    "butter": {"xy": (0.31, -0.285), "yaw": math.pi / 2},
    "cream_cheese": {"xy": (0.38, -0.285), "yaw": math.pi / 2},
    "chocolate_pudding": {"xy": (0.345, -0.185), "yaw": math.pi / 2},
}
DEFAULT_ORDER = ["butter", "chocolate_pudding"]
MAX_ORDER = 2  # two slots in the tray
TRAY = {"xy": (0.35, -0.07), "inner": (0.13, 0.10), "wall_h": 0.035, "t": 0.006, "floor": 0.004}
TRAY_SLOTS = [(-0.032, 0.0), (0.032, 0.0)]  # slot centres relative to the tray centre

# ---- load_drawer layout (base frame) -------------------------------------------------------------
DRAWER_PART = "cookies"
PART = {"xy": (0.33, -0.28), "yaw": 0.0}
CAB = {"front_x": 0.40, "depth": 0.16, "y": (-0.22, -0.06), "h": 0.11, "t": 0.008}
DRAWER = {"floor_z": 0.012, "wall_h": 0.06, "travel": 0.08, "handle_dx": 0.025, "handle_z": 0.07}
DRAWER_OPEN_M = 0.06  # perceived opening that counts as open
DRAWER_CLOSED_M = 0.01  # truth
DRAWER_CLOSED_SEEN_M = 0.016  # perceived (the front-face estimate reads ~0.6 cm open)

ITEMS = [*PACK_ITEMS, DRAWER_PART]
CONTAINERS = ["tray", "drawer"]
TASK_OBJECTS = {
    "pack_order": [*PACK_ITEMS, "tray"],
    "load_drawer": [DRAWER_PART, "drawer"],
    "bowl_to_plate": ["bowl", "plate"],
}


def normalize_cell(cell) -> list[dict]:
    """A list of workstation dicts with defaults; None = the original bowl-to-plate cell."""
    if not cell:
        return [{"id": "workstation", "task": "bowl_to_plate"}]
    if isinstance(cell, dict):
        cell = cell.get("workstations") or []
    out = []
    for i, ws in enumerate(cell):
        w = {"id": ws.get("id") or STATION_IDS[min(i, 1)], "task": ws.get("task", "bowl_to_plate")}
        if "seed" in ws:
            w["seed"] = int(ws["seed"])
        if w["task"] == "pack_order":
            w["order"] = list(ws.get("order") or DEFAULT_ORDER)
        out.append(w)
    return out or [{"id": "workstation", "task": "bowl_to_plate"}]


def check_cell(cell) -> list[str]:
    """Errors that stop a run."""
    if not cell:
        return []
    errs = []
    raw = cell.get("workstations") if isinstance(cell, dict) else cell
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_STATIONS:
        return [f"cell: 1-{MAX_STATIONS} workstations"]
    ids, tasks = [], []
    for i, ws in enumerate(raw):
        where = f"workstation {i + 1}"
        if not isinstance(ws, dict):
            errs.append(f"{where}: not an object")
            continue
        sid, task = ws.get("id") or STATION_IDS[min(i, 1)], ws.get("task")
        if sid not in STATION_IDS:
            errs.append(f"{where}: id must be one of {STATION_IDS}")
        if task not in TASK_IDS:
            errs.append(f"{where}: task must be one of {TASK_IDS}")
        if task == "pack_order":
            order = ws.get("order") or DEFAULT_ORDER
            bad = [o for o in order if o not in PACK_ITEMS]
            if bad:
                errs.append(f"{where}: order items must be from {list(PACK_ITEMS)}")
            if not 1 <= len(order) <= MAX_ORDER or len(set(order)) != len(order):
                errs.append(f"{where}: order 1-{MAX_ORDER} different items")
        ids.append(sid)
        tasks.append(task)
    if len(set(ids)) != len(ids):
        errs.append("cell: each workstation once")
    if len(set(tasks)) != len(tasks):
        errs.append("cell: each task at most once (object names are unique in the scene)")
    return errs


def task_at(cell: list[dict], station: str) -> dict | None:
    return next((w for w in cell if w["id"] == station), None)


def in_container(obj: dict, cont: dict, container: str) -> tuple[bool, dict]:
    if obj.get("xy") is None or cont.get("xy") is None:
        return False, {"reason": "not visible"}
    o = [float(v) for v in obj["xy"]]
    if container == "tray":
        off = [o[0] - float(cont["xy"][0]), o[1] - float(cont["xy"][1])]
        ix, iy = TRAY["inner"]
        ok = abs(off[0]) < ix / 2 + 0.01 and abs(off[1]) < iy / 2 + 0.01
        return bool(ok), {"offset_m": [round(v, 4) for v in off]}
    if container == "drawer":
        if cont.get("front_x") is None:
            return False, {"reason": "drawer not visible"}
        y0, y1 = CAB["y"]
        ok = (
            cont["front_x"] + 0.008 < o[0] < CAB["front_x"] + CAB["depth"]
            and y0 + 0.01 < o[1] < y1 - 0.01
            and obj["top_z"] < TABLE_Z + DRAWER["floor_z"] + 0.06
        )
        return bool(ok), {"xy": [round(v, 4) for v in o]}
    raise KeyError(container)
