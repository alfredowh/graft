"""The robot interface GRAFT's behavior-tree runtime needs, and the robots that implement it.

GRAFT is meant for any robot. A robot plugs in by giving the tree a `RobotCell`: a few motion,
perception and evaluation calls in the robot's base frame. Everything above it (behavior trees,
monitor, escalation, the recovery writer, twin rehearsal, the tree library, the studio) talks to
the robot only through these calls.

Status: the Unitree G1 MuJoCo cell (`graft.sim.Station`) is the only implementation, and parts of
the runtime (bt_spec, recovery_api, twin) still call G1-specific helpers directly (walking, grip
geometry). Moving those behind this interface is the next step; tests/test_robot.py keeps the G1
station in line with it.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class RobotCell(Protocol):
    """One robot in one cell, stepped at the tree's control rate."""

    def step(self, action: np.ndarray) -> Any:
        """Apply one action (the robot's own action space, e.g. a TCP target) and advance."""

    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Tool centre point (position, rotation matrix) in the robot base frame."""

    def to_base(self, p_world: np.ndarray) -> np.ndarray:
        """World point -> robot base frame."""

    def to_world(self, p_base: np.ndarray) -> np.ndarray:
        """Robot base frame point -> world."""

    def objects(self) -> dict[str, np.ndarray]:
        """Object positions the robot can use, in the base frame."""

    def release(self) -> None:
        """Open the gripper and let go of whatever it holds."""

    def success(self) -> dict:
        """Task outcome from simulator truth. Evaluation only: trees decide from perception."""


# name -> "module:attribute" of the RobotCell implementation (imported on demand)
ROBOTS = {
    "g1_mujoco": "graft.sim:Station",
}


def robot_class(name: str) -> type:
    """The RobotCell class registered under `name`."""
    module, attr = ROBOTS[name].split(":")
    return getattr(import_module(module), attr)
