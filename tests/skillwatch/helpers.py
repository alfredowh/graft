"""Synthetic episodes for tests: open, move, close, move, open, with optional faults."""

from __future__ import annotations

from skillwatch.trace import Call, Episode, Label, Step

DT = 0.05


def make_episode(
    eid: str = "ep",
    grip_after_close: float = 0.3,
    carry_z: float = 0.2,
    slow_factor: float = 1.0,
    success: bool = True,
    jitter: float = 0.0,
    qd: float = 0.1,
) -> Episode:
    """Calls: open_gripper, move (2 s), close (0.5 s), move to carry_z (2 s * slow), open."""
    steps: list[Step] = []
    calls: list[Call] = []
    t = 0.0

    def add_steps(seconds: float, z0: float, z1: float, grip: float) -> None:
        nonlocal t
        n = max(1, round(seconds / DT))
        for i in range(n):
            t = round(t + DT, 6)
            z = z0 + (z1 - z0) * (i + 1) / n
            steps.append(
                Step(
                    t,
                    (0.5 + jitter, 0.0, z),
                    (0, 1, 0, 0),
                    grip,
                    (0.0, 0.0, 0.0, -2.0, 0.0, 2.0, 0.8),
                    (qd,) * 7,
                )
            )

    def call(tool: str, seconds: float, z0: float, z1: float, grip: float, ok: bool = True):
        start = t
        if seconds > 0:
            add_steps(seconds, z0, z1, grip)
        calls.append(Call(len(calls), tool, start, t, ok))

    call("open_gripper", 0.0, 0.3, 0.3, 1.0)
    call("move_to_pose", 2.0, 0.3, 0.05, 1.0)
    call("close_gripper", 0.5, 0.05, 0.05, grip_after_close)
    call("move_to_pose", 2.0 * slow_factor, 0.05, carry_z, grip_after_close)
    call("open_gripper", 0.5, carry_z, carry_z, 1.0)
    return Episode(
        eid,
        steps,
        calls,
        task="put the bowl on the plate",
        program_sha="abc",
        seed=51,
        result={"_ok": True, "_error": None},
        label=Label(success=success),
    )
