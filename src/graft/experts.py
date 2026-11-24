"""Expert action sources for the G1 bowl-to-plate station, all in the 10-D Cartesian action space.

- `human_demo_plan`: retarget one hurobo human-video demonstration (the bowl-on-plate clips used
  for the LIBERO experiments) onto the station. Object-relative: the hand path is expressed
  relative to the bowl until the lift and relative to the plate from the place onward, blended in
  between, as in tools/hurobo_to_gr1.py. Timing, approach shape, lift height profile and carry
  path come from the person; the grasp point is the bowl's near rim (reachable for the G1 arm).
- `HumanDemoPolicy`: plays that plan with one closed-loop correction after the grasp (the bowl's
  actual offset in the hand, read from the simulator: perfect perception, logged).
- `CodePolicy`: the scripted program (waypoints from object poses), the "code as policy" leaf.

Demo frame: table frame (x right, y away from the person, z up) maps to the robot base frame as
(x, y, z) -> (y, -x, z); the person stood where the robot stands.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from tools.g1 import sim as S

RIM_R, RIM_DZ = 0.047, 0.038  # LIBERO akita bowl rim radius and height above its origin
PLACE_CLEAR = 0.012  # bowl origin above the plate origin when set down
MAX_PINCH_Z = 0.12  # cap the lift (pinch point above table) to the G1 arm's reach
PATH_SCALE = 0.6  # human hand path scaled around grasp / place anchors for the shorter G1 arm
REACH_X, REACH_Y = (0.20, 0.40), (-0.33, -0.02)  # pinch-point box inside the measured reach map


class UnusableDemo(ValueError):
    """The extracted demo has no usable grasp / lift / place structure."""


def demo_to_base(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return np.stack([v[..., 1], -v[..., 0], v[..., 2]], axis=-1)


def smooth(x: np.ndarray, k: int = 7) -> np.ndarray:
    pad = np.pad(x, ((k // 2, k // 2), (0, 0)), mode="edge")
    return np.stack(
        [np.convolve(pad[:, j], np.ones(k) / k, mode="valid") for j in range(x.shape[1])], 1
    )


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def load_demo(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def human_demo_plan(demo: dict, station: S.Station) -> tuple[list[dict], dict]:
    """Per-step targets for the pinch point (base frame) and closure, plus a mapping record."""
    tcp = smooth(demo_to_base(demo["tcp_pos_table"]))
    bowl_d = demo_to_base(demo["t_table_bowl"][:3, 3])
    plate_d = demo_to_base(demo["t_table_plate"][:3, 3])
    g, r, n = int(demo["grasp_frame_idx"]), int(demo["release_frame_idx"]), len(tcp)
    lift = next((i for i in range(g, n) if tcp[i, 2] > tcp[g, 2] + 0.03), g + 1)
    low = tcp[r:, 2].min()
    place = min(r + int(np.argmax(tcp[r:, 2] < low + 0.01)), n - 2)
    if g < 0 or r < 0:
        raise UnusableDemo(f"hurobo detected no grasp/release (grasp {g}, release {r})")
    if lift >= place:
        raise UnusableDemo(f"no lift of 3 cm before the place (lift {lift}, place {place})")

    o = station.objects()
    table_z = S.TABLE_H - station.base[2]  # table top in the base frame
    u = np.array([-1.0, 0.0, 0.0])  # grasp point on the near rim (toward the robot)
    grasp = o["bowl"] + u * RIM_R + np.array([0, 0, RIM_DZ])
    bowl_place = o["plate"] + np.array([0, 0, PLACE_CLEAR])
    place_p = bowl_place + (grasp - o["bowl"])

    # demo heights are above the real table; re-express above the sim table
    tcp = tcp.copy()
    tcp[:, 2] = tcp[:, 2] - 0.0 + table_z
    # embodiment scaling: the person's hand path is shrunk around its grasp and place anchors
    # (G1 arm reach is about 0.6 of a human's), then blended between the two anchors
    pre = grasp + PATH_SCALE * (tcp - tcp[g])
    post = place_p + PATH_SCALE * (tcp - tcp[place])
    w = smoothstep((np.arange(n) - lift) / max(place - lift, 1))
    target = (1 - w)[:, None] * pre + w[:, None] * post
    # pre-grasp: the last 10 cm above the rim come straight down onto it
    for i in range(g + 1):
        b = float(smoothstep((0.12 - (target[i, 2] - grasp[2])) / 0.05))
        target[i, :2] = (1 - b) * target[i, :2] + b * grasp[:2]
    target[:, 2] = np.minimum(target[:, 2], table_z + MAX_PINCH_Z)
    target[: g + 1, 2] = np.maximum(target[: g + 1, 2], grasp[2])
    target[:, 0] = np.clip(target[:, 0], *REACH_X)  # measured reach box for the pinch point
    target[:, 1] = np.clip(target[:, 1], *REACH_Y)
    target[g], target[place] = grasp, place_p

    steps: list[dict] = []
    home_pinch = S.HOME_TCP
    for k in range(20):  # reach from home to the first demo point
        a = float(smoothstep((k + 1) / 20))
        steps.append(
            {
                "phase": "reach",
                "frame": 0,
                "pinch": (1 - a) * home_pinch + a * target[0],
                "c": 0.0,
                "w": 0.0,
            }
        )
    for i in range(n):
        if i == g:
            for _ in range(6):
                steps.append({"phase": "close", "frame": g, "pinch": grasp, "c": 1.0, "w": 0.0})
            target[g] = grasp
        if i == place:
            for _ in range(5):  # settle at the place pose before letting go
                steps.append(
                    {"phase": "settle", "frame": place, "pinch": target[place], "c": 1.0, "w": 1.0}
                )
            for _ in range(6):
                steps.append(
                    {"phase": "open", "frame": place, "pinch": target[place], "c": 0.0, "w": 1.0}
                )
        phase = "approach" if i < g else "carry" if i < place else "retreat"
        steps.append(
            {
                "phase": phase,
                "frame": i,
                "pinch": target[i],
                "c": 1.0 if g <= i < place else 0.0,
                "w": float(w[i]) if i >= g else 0.0,
            }
        )
    last = steps[-1]["pinch"]
    for k in range(10):
        steps.append(
            {
                "phase": "retreat",
                "frame": n - 1,
                "pinch": last + np.array([0, 0, 0.1 * (k + 1) / 10]),
                "c": 0.0,
                "w": 1.0,
            }
        )
    record = {
        "frame_map": "demo (x, y, z) -> base (y, -x, z)",
        "grasp_frame": g,
        "lift_frame": lift,
        "hurobo_release_frame": r,
        "place_frame": place,
        "demo_frames": n,
        "demo_bowl_to_plate_m": float(np.linalg.norm((plate_d - bowl_d)[:2])),
        "sim_bowl_to_plate_m": float(np.linalg.norm((o["plate"] - o["bowl"])[:2])),
        "grasp_side": "near rim",
        "source_video": str(demo.get("source_video", "")),
    }
    return steps, record


class HumanDemoPolicy:
    """Plays a retargeted human demo; after the grasp, corrects the carry for the bowl's actual
    offset in the hand (sim state, i.e. perfect perception)."""

    name = "human_demo"

    def __init__(self, demo: dict, station: S.Station):
        self.steps, self.record = human_demo_plan(demo, station)
        self.station = station
        self.k = 0
        self.correction = np.zeros(3)
        self.corrected = False
        self.nominal_offset = station.objects()["bowl"] - self.steps[0]["pinch"]  # set at grasp

    def done(self) -> bool:
        return self.k >= len(self.steps)

    def act(self) -> tuple[np.ndarray, str]:
        s = self.steps[self.k]
        st = self.station
        if s["phase"] == "carry" and not self.corrected and st.grasped:
            pinch_now = st.to_base(st.data.site_xpos[st.pinch_sid])
            bowl_now = st.objects()["bowl"]
            nominal = st.objects()["bowl"] * 0 + (self._grasp_bowl_offset())
            self.correction = (bowl_now - pinch_now) - nominal
            self.corrected = True
        pinch = s["pinch"] - s["w"] * self.correction
        self.k += 1
        return np.concatenate([pinch, S.rot6d(st.grasp_rot), [s["c"]]]), s["phase"]

    def _grasp_bowl_offset(self) -> np.ndarray:
        # nominal bowl-minus-pinch at the grasp: centre is RIM_R inward and RIM_DZ down
        return np.array([RIM_R, 0.0, -(RIM_DZ)])


class CodePolicy:
    """Scripted bowl-to-plate program from object poses (re-read at each phase start)."""

    name = "code"

    def __init__(
        self,
        station: S.Station,
        speed: float = 0.12,
        objects: dict | None = None,
        start: np.ndarray | None = None,
    ):
        """objects: perceived bowl / plate centres (base frame); default simulator truth.
        start: the TCP position the program starts from (default the home pose)."""
        self.st, self.speed, self.given, self.start = station, speed, objects, start
        self.plan = self._waypoints()
        self.k = 0

    def _waypoints(self) -> list[tuple[str, np.ndarray, float, int]]:
        st = self.st
        o = self.given or st.objects()
        self.R_grip = st.grasp_rot
        if getattr(st, "grip", "production") == "wall_normal":  # grip D (sim.wall_normal_grip)
            grasp, self.R_grip = S.wall_normal_grip(st, np.asarray(o["bowl"], float))
        else:
            grasp = o["bowl"] + np.array([-RIM_R, 0, RIM_DZ])
        place = o["plate"] + np.array([0, 0, PLACE_CLEAR]) + (grasp - o["bowl"])
        up = np.array([0, 0, 0.10])
        home = S.HOME_TCP
        return [
            ("above_bowl", grasp + up, 0.0, 0),
            ("descend", grasp, 0.0, 0),
            ("close", grasp, 1.0, 6),
            ("lift", grasp + up, 1.0, 0),
            ("above_plate", place + up, 1.0, 0),
            ("lower", place, 1.0, 0),
            ("open", place, 0.0, 5),
            ("retreat", place + up, 0.0, 0),
            ("home", home, 0.0, 0),
        ]

    def _rot(self, phase: str):
        """(start, end) wrist rotation of a phase: grip D turns from the resting orientation
        (already grip D's for the bowl as it stood, see Station.set_rest) into the grip on the way
        to the bowl, keeps it until the bowl is released, then turns back for the way home."""
        down, grip = self.st.rest_rot, self.R_grip
        if grip is down:
            return down, down
        place = getattr(self, "R_place", grip)
        if phase == "above_bowl":
            return down, grip
        if phase in ("descend", "close", "lift"):
            return grip, grip
        if phase == "above_plate":
            return grip, place
        if phase == "home":
            return place, down
        return place, place

    def actions(self):
        st = self.st
        pinch = S.HOME_TCP.copy() if self.start is None else np.asarray(self.start, float).copy()
        if self.R_grip is not st.grasp_rot:  # grip D starts from home in the resting
            for p, R in st.turn_first(st.rest_rot, pinch):  # orientation (a look leaves the arm
                yield np.concatenate([p, S.rot6d(R), [0.0]]), "above_bowl"  # out of view)
            now = st.tcp_pose()[0]
            n = int(np.ceil(np.linalg.norm(pinch - now) / (self.speed / S.CTRL_HZ)))
            for i in range(1, n + 1):
                p = now + (pinch - now) * float(smoothstep(i / n))
                yield np.concatenate([p, S.rot6d(st.rest_rot), [0.0]]), "above_bowl"
        for phase, target, c, hold in self.plan:
            if (
                phase == "above_plate" and st.grasped
            ):  # re-plan the place from the bowl actually held
                o = dict(self.given or st.objects())
                o["bowl"] = st.objects()[
                    "bowl"
                ]  # in-hand offset: known from the grasp (proprioception)
                held = o["bowl"] - st.to_base(st.data.site_xpos[st.pinch_sid])
                if self.R_grip is not st.grasp_rot:  # grip D: turn into D's pose at the plate
                    _, self.R_place = S.wall_normal_grip(st, np.asarray(o["plate"], float))
                    held = self.R_place @ self.R_grip.T @ held  # a turn about vertical
                target = o["plate"] + np.array([0, 0, PLACE_CLEAR + 0.10]) - held
                self.plan[5] = ("lower", target - np.array([0, 0, 0.10]), 1.0, 0)
                self.plan[6] = ("open", target - np.array([0, 0, 0.10]), 0.0, 5)
            travel = max(1, int(np.ceil(np.linalg.norm(target - pinch) / (self.speed / S.CTRL_HZ))))
            n = travel
            start = pinch.copy()
            R0, R1 = self._rot(phase)
            slerp = None
            ang = 0.0 if R0 is R1 else np.linalg.norm(Rotation.from_matrix(R0.T @ R1).as_rotvec())
            if ang > S.BIG_TURN_RAD:  # grip D vs fingers down: never spin the hand while travelling
                m = max(1, int(np.ceil(ang / S.TURN_RAD_S * S.CTRL_HZ)))
                if phase == "home":  # back to the known resting arm, in joint space
                    q1, n = st.rest_arm(), 0
                    m = max(m, travel)
                else:  # orient first, in place, then travel with the orientation fixed
                    q1 = st.solve_turn(R1)
                    if q1 is None:  # else turn and travel together, in joint space
                        q1, n = st.solve_turn(R1, target), 0
                        m = max(m, travel)
                if q1 is not None:
                    for p, R in st.joint_path(q1, m):
                        yield np.concatenate([p, S.rot6d(R), [c]]), phase
                else:  # no clean turn found: the Cartesian slerp along the way
                    n = max(travel, m)
                    slerp = Slerp([0, 1], Rotation.from_matrix([R0, R1]))
            elif ang > 0:  # a small turn (the carry's yaw toward the plate): along the way
                n = max(n, int(np.ceil(ang / S.TURN_RAD_S * S.CTRL_HZ)))
                slerp = Slerp([0, 1], Rotation.from_matrix([R0, R1]))
            for i in range(1, n + 1):
                u = float(smoothstep(i / n))
                p = start + (target - start) * u
                R = R1 if slerp is None else slerp([u]).as_matrix()[0]
                yield np.concatenate([p, S.rot6d(R), [c]]), phase
            pinch = target
            cmd = pinch
            for k in range(hold):
                if phase == "close" and k == 0 and self.R_grip is not st.grasp_rot:
                    # trim: command past the target by the measured tracking offset (joint
                    # encoders), so the pads close at the wall (grip D was measured with it)
                    cmd = pinch + (pinch - st.tcp_pose()[0])
                yield np.concatenate([cmd, S.rot6d(R1), [c]]), phase
