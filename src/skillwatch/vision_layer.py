"""V: object-state checks from the monitor cameras (pick-and-place postconditions).

The other layers watch the robot; this one watches the object. It reads fused 3D estimates of the
manipulated object and its target (`skillwatch.vision.fuse` over a chosen camera set) and checks
what each phase of a pick-and-place must achieve:

- `bowl_not_lifted`: a held object follows the hand. Once the hand has risen `lift_min_m` since
  the grasp (robot state, differences only), the object must have risen at least `follow_frac` of
  the hand's rise above where it rested before the grasp.
- `bowl_dropped`: while held, the object must not fall relative to the hand: (object z - hand z)
  may not stay more than `drop_min_m` below its median over the previous frames for two frames in
  a row (one bad frame is not a drop). Differences cancel the robot-base
  offset, so no hand-eye calibration is needed.
- `not_on_plate`: `settle_s` after the release, and again when the episode ends, the object must
  rest on the target: horizontal distance at most `place_frac` x the target's measured radius and
  height within `rest_band_m` of the target.

Each check fires once. Frames arrive with the perception latency the replay adds, so a flag is
never earlier than a live monitor could raise it. When no listed camera sees an object the check
waits for the next frame; nothing is inferred from a missing detection.
"""

from __future__ import annotations

import bisect
from typing import Any

from skillwatch.monitor import Alarm, Layer, State
from skillwatch.trace import Call, Step
from skillwatch.vision import fuse

SKIP = frozenset(
    {"get_robot_state", "get_task_context", "localize_object", "generate_grasps", "select_grasp"}
)


class VisionLayer(Layer):
    name = "V"

    def __init__(
        self,
        cameras: tuple[str, ...],
        obj: str = "bowl",
        target: str = "plate",
        lift_min_m: float = 0.05,
        follow_frac: float = 0.5,
        drop_min_m: float = 0.04,
        place_frac: float = 1.0,
        rest_band_m: tuple[float, float] = (-0.03, 0.12),
        settle_s: float = 0.5,
    ):
        self.cameras = tuple(cameras)
        self.obj, self.target = obj, target
        self.lift_min, self.drop_min, self.follow = lift_min_m, drop_min_m, follow_frac
        self.place_frac, self.band, self.settle = place_frac, rest_band_m, settle_s
        self.reset(State())

    def reset(self, state: State) -> None:
        self._rest_z: float | None = None  # object height before the first grasp
        self._target: dict[str, Any] | None = None  # target pose and radius before the grasp
        self._holding = False
        self._grasped = False
        self._grasp_ee: float | None = None  # hand height at the grasp
        self._lift_ok = False
        self._place_after: float | None = None
        self._rel: list[float] = []  # object z - hand z per frame while held
        self._last: dict[str, Any] | None = None
        self._fired: set[str] = set()
        self._ee_t: list[float] = []
        self._ee_z: list[float] = []

    # robot stream -------------------------------------------------------------------------
    def on_step(self, step: Step, state: State) -> list[Alarm]:
        if len(step.ee_pos) == 3:
            self._ee_t.append(step.t)
            self._ee_z.append(step.ee_pos[2])
        return []

    def _ee_at(self, t: float) -> float | None:
        i = bisect.bisect_right(self._ee_t, t) - 1
        return self._ee_z[i] if i >= 0 else None

    def on_call_end(self, call: Call, key: str, state: State) -> list[Alarm]:
        if not call.ok:
            return []
        if call.tool == "close_gripper":
            self._holding, self._lift_ok, self._grasped = True, False, True
            self._rel = []
            self._grasp_ee = self._ee_at(call.t_end or state.t)
        elif call.tool == "open_gripper" and self._holding:
            self._holding = False
            self._place_after = (call.t_end or state.t) + self.settle
        return []

    # camera stream ------------------------------------------------------------------------
    def _alarm(self, check: str, t: float, msg: str, detail: dict) -> list[Alarm]:
        if check in self._fired:
            return []
        self._fired.add(check)
        return [Alarm(self.name, check, "warn", t, msg, detail={**detail, "cameras": self.cameras})]

    def _on_target(self, o: dict, tg: dict) -> tuple[bool, dict]:
        dx = ((o["xyz"][0] - tg["xyz"][0]) ** 2 + (o["xyz"][1] - tg["xyz"][1]) ** 2) ** 0.5
        dz = o["xyz"][2] - tg["xyz"][2]
        ok = dx <= self.place_frac * tg["radius_xy"] and self.band[0] <= dz <= self.band[1]
        return ok, {"dist_xy_m": round(dx, 3), "dz_m": round(dz, 3), "radius_m": tg["radius_xy"]}

    def on_vision(self, frame: dict[str, Any], state: State) -> list[Alarm]:
        o = fuse(frame, self.obj, self.cameras)
        tg = fuse(frame, self.target, self.cameras)
        t_frame, t_now = float(frame["t"]), state.t
        out: list[Alarm] = []
        if o is not None:
            self._last = {"obj": o, "target": tg or self._target, "t": t_frame}
        if not self._grasped:
            # before the first grasp: remember where things rest
            if o is not None:
                self._rest_z = o["xyz"][2]
            if tg is not None:
                self._target = tg
            return out
        ee_now = self._ee_at(t_frame)
        if (
            self._holding
            and not self._lift_ok
            and o is not None
            and self._rest_z is not None
            and self._grasp_ee is not None
            and ee_now is not None
            and ee_now - self._grasp_ee >= self.lift_min
        ):
            hand, lift = ee_now - self._grasp_ee, o["xyz"][2] - self._rest_z
            if lift < self.follow * hand:
                out += self._alarm(
                    "bowl_not_lifted", t_now,
                    f"hand rose {hand * 100:.0f} cm but the {self.obj} only {lift * 100:.0f} cm",
                    {"hand_rise_m": round(hand, 3), "lift_m": round(lift, 3),
                     "seen_by": o["cameras"]},
                )  # fmt: skip
            self._lift_ok = True  # judged once per grasp
        if self._holding and self._lift_ok and o is not None:
            if ee_now is not None:
                self._rel.append(o["xyz"][2] - ee_now)
                r = self._rel
                if len(r) >= 5:
                    ref = sorted(r[:-2])[len(r[:-2]) // 2]
                    fall = ref - max(r[-2:])
                    if fall > self.drop_min:
                        out += self._alarm(
                            "bowl_dropped", t_now,
                            f"{self.obj} fell {100 * fall:.1f} cm relative to the hand",
                            {"fall_m": round(fall, 3), "seen_by": o["cameras"]},
                        )  # fmt: skip
        if self._place_after is not None and t_frame >= self._place_after and o is not None:
            target = tg or self._target
            if target is not None:
                self._place_after = None
                ok, d = self._on_target(o, target)
                if not ok:
                    out += self._alarm(
                        "not_on_plate", t_now, f"{self.obj} is not resting on the {self.target}",
                        {**d, "seen_by": o["cameras"]},
                    )  # fmt: skip
        return out

    def on_end(self, state: State) -> list[Alarm]:
        if self._last is None or self._last["target"] is None:
            return [Alarm(self.name, "vision_unavailable", "info", state.t,
                          "no camera in the set saw the objects")]  # fmt: skip
        ok, d = self._on_target(self._last["obj"], self._last["target"])
        if ok:
            return []
        return self._alarm(
            "not_on_plate_at_end", state.t,
            f"at the end the {self.obj} is not resting on the {self.target}", d,
        )  # fmt: skip
