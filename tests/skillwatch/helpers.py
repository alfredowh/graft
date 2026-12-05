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
    refuse_before_carry: bool = False,
    drop_at: float | None = None,
) -> Episode:
    """Calls: open_gripper, move (2 s), close (0.5 s), move to carry_z (2 s * slow), open.

    refuse_before_carry inserts a refused move (ok=False, no motion) that the program retries;
    drop_at closes the gripper fully at that fraction of the carry (object dropped mid-motion)."""
    steps: list[Step] = []
    calls: list[Call] = []
    t = 0.0

    def add_steps(seconds: float, z0: float, z1: float, grip: float, drop: float | None) -> None:
        nonlocal t
        n = max(1, round(seconds / DT))
        for i in range(n):
            t = round(t + DT, 6)
            z = z0 + (z1 - z0) * (i + 1) / n
            g = 0.0 if drop is not None and (i + 1) / n > drop else grip
            steps.append(
                Step(
                    t,
                    (0.5 + jitter, 0.0, z),
                    (0, 1, 0, 0),
                    g,
                    (0.0, 0.0, 0.0, -2.0, 0.0, 2.0, 0.8),
                    (qd,) * 7,
                )
            )

    def call(tool, seconds, z0, z1, grip, ok=True, drop=None):
        start = t
        if seconds > 0:
            add_steps(seconds, z0, z1, grip, drop)
        calls.append(Call(len(calls), tool, start, t, ok))

    call("open_gripper", 0.0, 0.3, 0.3, 1.0)
    call("move_to_pose", 2.0, 0.3, 0.05, 1.0)
    call("close_gripper", 0.5, 0.05, 0.05, grip_after_close)
    if refuse_before_carry:
        call("move_to_pose", 0.05, 0.05, 0.05, grip_after_close, ok=False)
    call("move_to_pose", 2.0 * slow_factor, 0.05, carry_z, grip_after_close, drop=drop_at)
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
