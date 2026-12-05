"""V layer on synthetic episodes: the bowl follows (or fails to follow) the hand."""

import dataclasses

from skillwatch.monitor import Monitor
from skillwatch.vision import fuse
from skillwatch.vision_layer import VisionLayer

from .helpers import make_episode

PLATE = {"xyz": [0.5, 0.0, 0.17], "radius_xy": 0.1, "n": 500, "top": 0.18}


def with_vision(ep, bowl_at, dt=0.5, cams=("cam",)):
    """Attach frames every `dt` s; `bowl_at(t, ee_z)` gives the bowl position (or None)."""
    frames, i, t = [], 0, 0.0
    while t <= ep.steps[-1].t + 1.5:  # cameras keep watching after the program returns
        while i + 1 < len(ep.steps) and ep.steps[i + 1].t <= t:
            i += 1
        xyz = bowl_at(t, ep.steps[i].ee_pos[2])
        obj = {"n": 0} if xyz is None else {"xyz": xyz, "n": 300, "top": xyz[2], "radius_xy": 0.05}
        frames.append({"t": round(t, 3), "cams": {c: {"bowl": obj, "plate": PLATE} for c in cams}})
        t += dt
    return dataclasses.replace(ep, vision=frames)


def phase_times(ep):
    close = next(c for c in ep.calls if c.tool == "close_gripper")
    release = [c for c in ep.calls if c.tool == "open_gripper"][-1]
    return close.t_end, release.t_start


def good(ep):
    grasp, release = phase_times(ep)

    def at(t, ee_z):
        if t < grasp:
            return [0.5, 0.0, 0.05]
        if t < release:
            return [0.5, 0.0, ee_z]
        return [0.5, 0.0, 0.19]

    return at


def run(ep, **kw):
    return Monitor([VisionLayer(("cam",), **kw)]).replay(ep, vision_latency_s=0.5)


def test_success_raises_nothing():
    ep = make_episode(carry_z=0.25)
    assert run(with_vision(ep, good(ep))) == []


def test_missed_grasp_is_flagged_during_the_lift():
    ep = make_episode(carry_z=0.25)
    grasp, release = phase_times(ep)
    alarms = run(with_vision(ep, lambda t, z: [0.5, 0.0, 0.05]))
    first = alarms[0]
    assert first.check == "bowl_not_lifted" and grasp < first.t < release


def test_drop_mid_carry_is_flagged_before_release():
    ep = make_episode(carry_z=0.25, slow_factor=2.0)
    grasp, release = phase_times(ep)
    base = good(ep)
    drop_t = grasp + 0.5 * (release - grasp)

    def at(t, z):
        return [0.5, 0.0, 0.05] if grasp < drop_t <= t < release else base(t, z)

    checks = [(a.check, a.t) for a in run(with_vision(ep, at))]
    assert ("bowl_dropped", next(t for c, t in checks if c == "bowl_dropped")) in checks
    assert next(t for c, t in checks if c == "bowl_dropped") < release


def test_bowl_beside_the_plate_is_flagged_after_release():
    ep = make_episode(carry_z=0.25)
    grasp, release = phase_times(ep)
    base = good(ep)
    alarms = run(with_vision(ep, lambda t, z: [0.75, 0.0, 0.05] if t >= release else base(t, z)))
    assert {a.check for a in alarms} >= {"not_on_plate"}


def test_alarm_never_earlier_than_frame_plus_latency():
    ep = make_episode(carry_z=0.25)
    alarms = Monitor([VisionLayer(("cam",))]).replay(
        with_vision(ep, lambda t, z: [0.5, 0.0, 0.05]), vision_latency_s=1.0
    )
    frames = {f["t"] for f in with_vision(ep, lambda t, z: [0.5, 0.0, 0.05]).vision}
    assert all(round(a.t - 1.0, 3) in frames for a in alarms if a.check == "bowl_not_lifted")


def test_fuse_drops_a_disagreeing_camera():
    bowl = lambda x: {"xyz": [x, 0.0, 0.1], "top": 0.1, "radius_xy": 0.05}  # noqa: E731
    frame = {
        "cams": {"a": {"bowl": bowl(0.5)}, "b": {"bowl": bowl(0.51)}, "c": {"bowl": bowl(0.9)}}
    }
    f = fuse(frame, "bowl", ("a", "b", "c"))
    assert f["cameras"] == ["a", "b"] and abs(f["xyz"][0] - 0.505) < 1e-9
