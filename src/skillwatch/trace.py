"""The trace schema skillwatch monitors. Backend-neutral; adapters convert backend logs into it.

An `Episode` is what a deployed robot produces: a stream of robot states (`Step`) and the
primitive calls of the skill program (`Call`), plus the program's own result and camera keyframes.
The ground-truth `label` is kept for evaluation only; monitors never read it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Step:
    t: float  # seconds since episode start (simulator or robot clock)
    ee_pos: tuple[float, ...]  # end-effector position in the robot base frame, metres
    ee_quat: tuple[float, ...]  # wxyz
    gripper: float | None  # gripper opening, backend units (LIBERO: about 0 closed .. 1 open)
    q: tuple[float, ...]  # joint positions, rad
    qd: tuple[float, ...]  # joint velocities, rad/s
    ok: bool = True  # the low-level step reported no fault


@dataclass(frozen=True)
class Call:
    index: int
    tool: str  # primitive name, e.g. move_to_pose
    t_start: float | None
    t_end: float | None
    ok: bool
    failure_code: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class Label:
    """Ground truth from the simulator. Evaluation only; never shown to a monitor."""

    success: bool
    program_error: bool = False


@dataclass
class Episode:
    id: str
    steps: list[Step]
    calls: list[Call]
    task: str | None = None
    program_sha: str | None = None
    seed: int | None = None
    result: dict[str, Any] = field(default_factory=dict)  # program's `result` + ok/error
    keyframes: list[Path] = field(default_factory=list)
    path: Path | None = None
    label: Label | None = None
    # monitor-camera frames (skillwatch.vision): {"t", "cams": {camera: {object: features}}}
    vision: list[dict[str, Any]] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.steps[-1].t if self.steps else 0.0


ANCHOR_TOOLS = frozenset({"open_gripper", "close_gripper"})


def call_keys(calls: list[Call], skip_failed: bool = False) -> list[str]:
    """Segment key per call, anchored on the last gripper action.

    Gripper actions are keyed `<tool>#<n>` (n-th call of that tool). Every other call is keyed
    `<tool>#<k>@<anchor>`: the k-th call of that tool since the last gripper action, e.g.
    `move_to_pose#2@close_gripper#0`. A retry before the grasp then only shifts keys inside its
    own phase instead of renumbering the rest of the program.

    With `skip_failed`, a call that returned not-ok does not advance its counter, so the retry
    after a refused plan gets the key the call has in successful runs. The rule is causal: a
    call's key depends only on whether the calls before it succeeded, so a live monitor can key a
    call when it starts.
    """
    anchors: Counter[str] = Counter()
    within: Counter[str] = Counter()
    anchor = "start"
    keys = []
    for c in calls:
        if c.tool in ANCHOR_TOOLS:
            key = f"{c.tool}#{anchors[c.tool]}"
            if not (skip_failed and c.ok is False):
                anchors[c.tool] += 1
                anchor, within = key, Counter()
        else:
            key = f"{c.tool}#{within[c.tool]}@{anchor}"
            if not (skip_failed and c.ok is False):
                within[c.tool] += 1
        keys.append(key)
    return keys
