"""Runtime for generated recovery programs: the robot API they may call, a static check, and a
driver that runs one program on a station step by step (the robot, or a twin for rehearsal).

A program is plain Python with the API functions in scope (no imports; `math` is provided). It
runs in its own thread and talks to the driver through a request queue, so the behavior tree
keeps ticking (one robot step per tick, live video) and only the driver touches MuJoCo. The
whitelist is a guard against mistakes, not a security boundary (same stance as the adversary's
sandbox, docs/adversary/spec.md rule 4).
"""

from __future__ import annotations

import ast
import builtins
import math
import queue
import threading
import traceback

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from tools.g1 import sim as S

MAX_STEPS = 600  # 60 s of robot time per program
IDLE_S = 20.0  # wall-clock seconds a program may compute without calling the API
CLEAR_TCP = np.array([0.16, -0.36, 0.10])  # bt.CLEAR_TCP: arm out of the head camera's view
# where the default level top pinch holds its orientation (within 5 deg) both 3.5 cm and 14 cm
# above the table (IK map, seed 1000, 2026-11-25); the old box (x to 0.46, y to -0.34) was measured
# for fingers down and sent a carried box to (0.44, -0.32), 38-42 deg out of reach for a level hand
REACH = {"x": [0.24, 0.36], "y": [-0.26, -0.02], "z_min_above_table": 0.004}

API_DOC = """\
Robot API (all positions in metres, robot base frame: x forward, y left, z up):

look() -> dict
    Fresh head-camera estimate. If the hand is empty the arm first moves out of the camera's
    view. Keys: "bowl" {xy, top_z, upright, upside_down, tipped, axis (opening direction, unit
    vector), origin (centre of the bowl's base), visible}, "plate" {xy, z, visible},
    "others" [list of unknown objects: {id, xy, top_z, size_m [long, short, height], yaw}],
    "holding" (None, "bowl", "plate" or "object"), "tcp" [x, y, z].
move(xyz, tilt=(0.0, 0.0, 0.0), steps=12)
    Straight-line move of the pinch point (between thumb and fingers) to xyz; the orientation is
    interpolated over the move. 10 steps = 1 s. Default orientation (no tilt, no R): a clean top
    pinch, palm down, thumb toward the robot, closing axis (thumb to fingers) level and pointing
    forward; when xyz is within 3 cm of an object from the last look(), the closing axis turns
    across that object's long sides (as far as the wrist reaches); while the hand holds something
    it keeps its orientation, so a carried object stays level. With a non-zero tilt = (roll about
    base x, pitch about base y, yaw about base z, radians) the hand instead points its fingers
    straight down (palm forward), then rotated by tilt. Large tilts may not be reachable: the arm
    then lags its target (check tcp()).
grip_pose(bowl_origin, at=None) -> {"xyz", "R"}
    The cell's best bowl grasp for an upright bowl whose base centre is bowl_origin: pinch
    target and wrist rotation (a top pinch across the wall at the rim point facing the right
    shoulder, closing axis normal to the wall). Pass it on: move(g["xyz"], R=g["R"]). When you
    carry the bowl to another place, ask grip_pose(<new bowl origin>) for the rotation there and
    turn the hand on the way (the bowl only turns about its own vertical axis).
move(xyz, tilt=..., steps=..., R=None)
    R (3x3 list, optional) replaces fingers-down + tilt with an explicit wrist rotation.
push(xyz, tilt=..., steps=12, R=None)
    Like move(), but the open hand touches the bowl during the move, so it can slide or drag the
    bowl without grasping it (e.g. fingertips down behind its far side, then move toward the
    robot). Go slowly (about 5 mm per step). While the hand holds something it is a plain move.
close_hand(steps=4), open_hand(steps=4)
    Close or open the hand (pinch). Closing grasps an object if the pinch point is within 2.5 cm
    of one of its grasp features (see below); opening releases it.
hold(steps=4)   keep the current pose.
tcp() -> [x, y, z]   current pinch point.
holding() -> None | "bowl" | "plate" | "object"
note(text)      write a line to the run log.
Constants: TABLE_Z (table top height), BOWL_RIM_R = 0.047 (rim radius), BOWL_RIM_DZ = 0.038 (rim
height above the bowl's base centre, along its axis), CLEAR_TCP, REACH (box where the default
level top pinch is in reach from 3.5 cm to 14 cm above the table: x 0.24-0.36, y -0.26 to -0.02;
outside it the hand tilts and a carried object tilts with it. The bowl, the plate and objects on
them can be grasped where they stand; carry and set down removed objects inside REACH. Keep the
pinch point at least 4 mm above the table).

Grasp features (a grasp assist locks the object to the hand when the closed pinch is near one):
- bowl: any point of its rim circle (radius 0.047 around the axis, 0.038 from the base along the
  axis), or the centre of its base (the foot) - useful when the bowl is upside down;
- plate: any point of its edge ring (radius 0.063 around its centre, 0.014 above its base,
  in the plate's own frame, so also when it is tilted); the hand does collide with the plate;
- box-like objects: the centre of the top face.
The hand passes through the bowl (except during push()) and through graspable boxes; it does
collide with the plate, the table and everything else.
"""

ALLOWED_BUILTINS = {
    k: getattr(builtins, k)
    for k in (
        "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance", "len",
        "list", "max", "min", "range", "reversed", "round", "sorted", "str", "sum", "tuple",
        "zip", "ValueError", "RuntimeError", "Exception",
    )
}  # fmt: skip
FORBIDDEN_NAMES = {
    "eval", "exec", "open", "compile", "__import__", "globals", "locals", "vars", "getattr",
    "setattr", "delattr", "input", "exit", "quit", "breakpoint", "help", "type", "object",
}  # fmt: skip


def check_program(code: str) -> list[str]:
    """Static check: syntax, no imports, no dunder access, no forbidden builtins."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]
    errs = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            errs.append(f"line {n.lineno}: no imports (math is already in scope)")
        elif isinstance(n, ast.Attribute) and n.attr.startswith("_"):
            errs.append(f"line {n.lineno}: no private attributes ({n.attr})")
        elif isinstance(n, ast.Name) and (n.id in FORBIDDEN_NAMES or n.id.startswith("__")):
            errs.append(f"line {n.lineno}: '{n.id}' is not allowed")
        elif isinstance(n, (ast.Global, ast.Nonlocal, ast.With, ast.AsyncFunctionDef, ast.Await)):
            errs.append(f"line {n.lineno}: {type(n).__name__} is not allowed")
    return errs


class Abort(Exception):
    """The driver stopped the program (step budget, or the run is stopping)."""


def _tilt_rot(base: np.ndarray, tilt) -> np.ndarray:
    roll, pitch, yaw = (float(v) for v in tilt)
    return Rotation.from_euler("xyz", [roll, pitch, yaw]).as_matrix() @ base


SNAP_M = 0.03  # a default-orientation move this close (xy) to a looked-at object aligns to it


def default_rot(station: S.Station, target: np.ndarray, held_R, others: list[dict]) -> np.ndarray:
    """The hand orientation of a move without tilt or R: keep held_R while holding, else the
    palm-down top pinch, its closing axis across the long sides of an object near the target."""
    if held_R is not None:
        return held_R
    near = [o for o in others if math.dist(o["xy"], target[:2]) < SNAP_M and "yaw" in o]
    if not near:
        return S.top_pinch_rot(station)
    across = math.degrees(float(near[0]["yaw"])) + 90.0  # short axis: either sign works
    across = (across + 90.0) % 180.0 - 90.0  # the one pointing forward, in [-90, 90)
    return S.top_pinch_rot(station, across)


class ProgramRun:
    """One program in a worker thread; `requests()` yields what it asks for, `reply()` answers."""

    def __init__(self, code: str):
        self.code = code
        self.req: queue.Queue = queue.Queue(maxsize=1)
        self.resp: queue.Queue = queue.Queue(maxsize=1)
        self.notes: list[str] = []
        self.error: str | None = None
        self.steps = 0  # robot steps it caused (0: it only looked or explained why not)
        self.thread = threading.Thread(target=self._main, daemon=True)

    def _call(self, kind: str, *args):
        self.req.put((kind, args))
        r = self.resp.get()
        if isinstance(r, Abort):
            raise r
        return r

    def _main(self) -> None:
        api = {
            "look": lambda: self._call("look"),
            "move": lambda xyz, tilt=(0.0, 0.0, 0.0), steps=12, R=None: self._call(
                "move",
                [float(v) for v in xyz],
                [float(v) for v in tilt],
                int(steps),
                None if R is None else [[float(v) for v in row] for row in R],
            ),
            "push": lambda xyz, tilt=(0.0, 0.0, 0.0), steps=12, R=None: self._call(
                "push",
                [float(v) for v in xyz],
                [float(v) for v in tilt],
                int(steps),
                None if R is None else [[float(v) for v in row] for row in R],
            ),
            "grip_pose": lambda bowl_origin, at=None: self._call(
                "grip", [float(v) for v in bowl_origin]
            ),
            "close_hand": lambda steps=4: self._call("hand", 1.0, int(steps)),
            "open_hand": lambda steps=4: self._call("hand", 0.0, int(steps)),
            "hold": lambda steps=4: self._call("hold", int(steps)),
            "tcp": lambda: self._call("tcp"),
            "holding": lambda: self._call("holding"),
            "note": lambda text: self.notes.append(str(text)[:300]),
            "math": math,
            "TABLE_Z": S.TABLE_H - S.STAND_Z,
            "BOWL_RIM_R": S.BOWL_RIM_R,
            "BOWL_RIM_DZ": S.BOWL_RIM_DZ,
            "CLEAR_TCP": [float(v) for v in CLEAR_TCP],
            "REACH": REACH,
        }
        g = {"__builtins__": ALLOWED_BUILTINS, **api}
        try:
            exec(compile(self.code, "<recovery>", "exec"), g)  # noqa: S102 (checked, sandboxed)
        except Abort as exc:
            self.error = f"stopped: {exc}"
        except Exception:  # the program's own bug: reported back to the writer
            tb = traceback.format_exc(limit=3).splitlines()
            self.error = "\n".join(line for line in tb if "<recovery>" in line or "Error" in line)
        self.req.put(("done", ()))

    def start(self) -> None:
        self.thread.start()

    def next_request(self):
        try:
            return self.req.get(timeout=IDLE_S)
        except queue.Empty:
            self.error = f"no robot call for {IDLE_S:.0f} s (endless loop?)"
            return ("done", ())

    def reply(self, value) -> None:
        self.resp.put(value)


def drive(run: ProgramRun, station: S.Station, perceive, on_step=None, max_steps: int = MAX_STEPS):
    """Generator: serve the program's requests on `station`, yielding once per robot step.
    perceive(station) -> dict (the look() result). on_step(info) is called after each step."""
    steps = 0
    closure = 0.0
    cmd_R = station.tcp_pose()[1]  # last commanded orientation (kept while holding)
    others: list[dict] = []  # objects of the last look()
    run.start()

    def step(p, R, c):
        nonlocal steps, cmd_R
        cmd_R = R
        info = station.step(np.concatenate([p, S.rot6d(R), [c]]))
        steps += 1
        run.steps = steps
        if on_step:
            on_step(info)

    while True:
        kind, args = run.next_request()
        if kind == "done":
            return
        if steps >= max_steps:
            run.reply(Abort(f"step budget of {max_steps} used"))
            continue
        p0, R0 = station.tcp_pose()
        if kind in ("move", "push"):
            xyz, tilt, n, Rx = args
            station.set_bowl_contact(kind == "push")
            target = np.array(xyz)
            if Rx is not None:
                Rt = np.array(Rx)
            elif any(abs(v) > 1e-9 for v in tilt):
                Rt = _tilt_rot(station.grasp_rot, tilt)
            else:
                Rt = default_rot(station, target, cmd_R if station.held else None, others)
            u_, _, vt = np.linalg.svd(Rt)  # nearest rotation (rounded input)
            Rt = u_ @ vt
            for p, R in station.turn_first(Rt, target):  # a large turn: joint space, no spin
                step(p, R, closure)
                yield
                p0, R0 = station.tcp_pose()
            slerp = Slerp([0, 1], Rotation.from_matrix([R0, Rt]))
            n = max(1, min(n, 80))
            for k in range(1, n + 1):
                u = k / n
                s = u * u * (3 - 2 * u)
                step(p0 + (target - p0) * s, slerp([s]).as_matrix()[0], closure)
                yield
            station.set_bowl_contact(False)
            run.reply(None)
        elif kind == "grip":
            pinch, R = S.wall_normal_grip(station, np.array(args[0]))
            run.reply({"xyz": [round(float(v), 4) for v in pinch], "R": np.round(R, 4).tolist()})
        elif kind in ("hand", "hold"):
            if kind == "hand":
                closure, n = args
            else:
                (n,) = args
            for _ in range(max(1, min(n, 40))):
                step(p0, cmd_R, closure)  # hold the commanded orientation (no drift)
                yield
            run.reply(None)
        elif kind == "look":
            if station.held is None:  # move out of the camera's view first (empty hand)
                for p, R in station.turn_first(station.rest_rot, CLEAR_TCP):
                    step(p, R, closure)
                    yield
                    p0 = station.tcp_pose()[0]
                for k in range(1, 11):
                    u = k / 10
                    step(p0 + (CLEAR_TCP - p0) * u * u * (3 - 2 * u), station.rest_rot, closure)
                    yield
            seen = perceive(station)
            others = [o for o in seen.get("others", []) if o.get("xy") is not None]
            run.reply(seen)
        elif kind == "tcp":
            run.reply([round(float(v), 4) for v in station.tcp_pose()[0]])
        elif kind == "holding":
            h = station.held
            run.reply(None if h is None else h if h in ("bowl", "plate") else "object")
        else:
            run.reply(Abort(f"unknown request {kind}"))


def look_result(state, station: S.Station) -> dict:
    """A twin estimate as the program sees it (no simulator truth)."""
    o = state.objects
    b, p = o["bowl"], o["plate"]
    vis_b, vis_p = b.points >= 30, p.points >= 30
    h = station.held
    return {
        "bowl": {
            "xy": [round(v, 4) for v in b.xy] if (vis_b or getattr(b, "inferred", False)) else None,
            "top_z": round(b.z, 4) if vis_b else None,
            "upright": bool(vis_b and not b.tipped and not b.upside_down),
            "upside_down": bool(b.upside_down),
            "tipped": bool(b.tipped),
            "axis": list(b.axis) if b.axis else None,
            "origin": list(b.origin) if b.origin else None,
            "visible": bool(vis_b),
            "inferred_under_plate": bool(getattr(b, "inferred", False)),
        },
        "plate": {
            "xy": [round(v, 4) for v in p.xy] if vis_p else None,
            "z": round(p.z, 4) if vis_p else None,
            "visible": bool(vis_p),
            "lifted": bool(vis_p and p.lifted),
        },
        "others": [
            {k: v for k, v in x.items() if k in ("id", "xy", "top_z", "size_m", "yaw")}
            for x in state.others
        ],
        "holding": None if h is None else h if h in ("bowl", "plate") else "object",
        "tcp": [round(float(v), 4) for v in station.tcp_pose()[0]],
    }
