"""L0: hard limits on the robot state. A software stand-in for the robot's safety layer.

NOT a certified safety function. On a real cell, joint, speed, force and separation limits belong
to the robot controller and a safety PLC (ISO 10218-1/-2:2025, ISO/TS 15066); this layer only
mirrors the idea in simulation and offers the interface a real safety signal would plug into.
Limits are fixed configuration, never fitted from data.
"""

from __future__ import annotations

from dataclasses import dataclass

from skillwatch.monitor import Alarm, Layer, State
from skillwatch.trace import Step

# Franka Emika Panda datasheet limits
PANDA_Q_MIN = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973)
PANDA_Q_MAX = (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973)
PANDA_QD_MAX = (2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100)


@dataclass(frozen=True)
class SafetyLimits:
    q_min: tuple[float, ...] = PANDA_Q_MIN
    q_max: tuple[float, ...] = PANDA_Q_MAX
    qd_max: tuple[float, ...] = PANDA_QD_MAX
    q_margin: float = 0.02  # rad kept away from the joint stop
    qd_fraction: float = 0.9  # alarm above this fraction of the velocity limit
    workspace_min: tuple[float, float, float] = (0.0, -0.7, -0.05)  # base frame, metres
    workspace_max: tuple[float, float, float] = (1.0, 0.7, 1.0)
    max_step_gap_s: float = 0.5  # heartbeat: largest allowed gap between robot states


class SafetyLayer(Layer):
    name = "L0"

    def __init__(self, limits: SafetyLimits | None = None):
        self.limits = limits or SafetyLimits()
        self._fired: set[str] = set()
        self._prev_t: float | None = None

    def reset(self, state: State) -> None:
        self._fired = set()
        self._prev_t = None

    def _once(self, check: str, step: Step, msg: str, **detail) -> list[Alarm]:
        if check in self._fired:
            return []
        self._fired.add(check)
        return [Alarm(self.name, check, "stop", step.t, msg, detail=detail)]

    def on_step(self, step: Step, state: State) -> list[Alarm]:
        lim, out = self.limits, []
        if not step.ok:
            out += self._once("step_fault", step, "low-level step reported a fault")
        for j, q in enumerate(step.q[: len(lim.q_min)]):
            if q < lim.q_min[j] + lim.q_margin or q > lim.q_max[j] - lim.q_margin:
                out += self._once("joint_limit", step, f"joint {j + 1} at {q:.3f} rad", joint=j)
                break
        for j, qd in enumerate(step.qd[: len(lim.qd_max)]):
            if abs(qd) > lim.qd_fraction * lim.qd_max[j]:
                out += self._once(
                    "joint_speed", step, f"joint {j + 1} at {qd:.2f} rad/s", joint=j, qd=qd
                )
                break
        if len(step.ee_pos) == 3:
            for a, (v, lo, hi) in enumerate(zip(step.ee_pos, lim.workspace_min, lim.workspace_max)):
                if v < lo or v > hi:
                    out += self._once(
                        "workspace", step, f"end effector {'xyz'[a]}={v:.3f} m outside cell", axis=a
                    )
                    break
        if self._prev_t is not None and step.t - self._prev_t > lim.max_step_gap_s:
            out += self._once(
                "heartbeat", step, f"no robot state for {step.t - self._prev_t:.2f} s"
            )
        self._prev_t = step.t
        return out
