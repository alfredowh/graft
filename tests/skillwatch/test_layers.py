import dataclasses
import math

import pytest

from skillwatch.envelope import EnvelopeLayer, NominalModel
from skillwatch.evaluate import build_layers
from skillwatch.monitor import Monitor
from skillwatch.program import Assertion, ProgramLayer
from skillwatch.safety import SafetyLayer
from skillwatch.trace import Call, Label, Step, call_keys

from .helpers import make_episode


def successes(n: int = 60):
    return [
        make_episode(
            f"s{i}",
            grip_after_close=0.3 + 0.01 * (i % 5),
            carry_z=0.2 + 0.005 * (i % 7),
            jitter=0.002 * (i % 3),
        )
        for i in range(n)
    ]


def test_call_keys_anchor_on_gripper_actions():
    calls = [
        Call(i, t, None, None, True)
        for i, t in enumerate(
            ["open_gripper", "move_to_pose", "move_to_pose", "close_gripper", "move_to_pose"]
        )
    ]
    assert call_keys(calls) == [
        "open_gripper#0",
        "move_to_pose#0@open_gripper#0",
        "move_to_pose#1@open_gripper#0",
        "close_gripper#0",
        "move_to_pose#0@close_gripper#0",
    ]


def test_monitor_ignores_label():
    model = NominalModel.fit(successes())
    ep = make_episode("x", grip_after_close=0.0)
    flipped = dataclasses.replace(ep, label=Label(success=not ep.label.success))
    a = Monitor(build_layers("L0+L1+L2", model)).replay(ep)
    b = Monitor(build_layers("L0+L1+L2", model)).replay(flipped)
    assert [x.to_dict() for x in a] == [x.to_dict() for x in b]


def test_safety_fires_once_per_check():
    ep = make_episode(qd=3.0)
    alarms = Monitor([SafetyLayer()]).replay(ep)
    assert [a.check for a in alarms] == ["joint_speed"]
    assert alarms[0].severity == "stop"


def test_safety_heartbeat_and_workspace():
    ep = make_episode()
    gap = Step(
        ep.steps[-1].t + 2.0, (0.5, 0.0, 1.5), (0, 1, 0, 0), 1.0, ep.steps[-1].q, ep.steps[-1].qd
    )
    ep.steps.append(gap)
    checks = {a.check for a in Monitor([SafetyLayer()]).replay(ep)}
    assert {"heartbeat", "workspace"} <= checks


def test_envelope_flags_missed_grasp_not_nominal():
    model = NominalModel.fit(successes(120), alpha=0.1)  # alpha/3 per check
    assert math.isfinite(model.threshold)
    ok = Monitor([EnvelopeLayer(model)]).replay(make_episode("n", grip_after_close=0.32))
    bad = Monitor([EnvelopeLayer(model)]).replay(make_episode("b", grip_after_close=0.0))
    assert ok == []
    assert bad and bad[0].key == "close_gripper#0"
    assert "gripper" in bad[0].message


def test_envelope_threshold_inf_when_calibration_too_small():
    model = NominalModel.fit(successes(12), alpha=0.01, min_samples=2)
    assert math.isinf(model.threshold)


def test_model_roundtrip(tmp_path):
    model = NominalModel.fit(successes())
    model.save(tmp_path / "m.json")
    back = NominalModel.load(tmp_path / "m.json")
    ep = make_episode("q", grip_after_close=0.05)
    assert back.episode_score(ep) == pytest.approx(model.episode_score(ep))


def test_program_timeout_and_unexpected_call():
    model = NominalModel.fit(successes())
    slow = make_episode("slow", slow_factor=4.0)
    checks = [a.check for a in Monitor([ProgramLayer(model)]).replay(slow)]
    assert "call_timeout" in checks
    extra = make_episode("extra")
    last = extra.calls[-1]
    extra.calls.append(Call(len(extra.calls), "move_to_pose", last.t_end, last.t_end, True))
    checks = [a.check for a in Monitor([ProgramLayer(model)]).replay(extra)]
    assert "unexpected_call" in checks


def test_program_failed_call_and_error():
    ep = make_episode()
    ep.calls[1] = dataclasses.replace(ep.calls[1], ok=False, failure_code="timeout")
    ep.result = {"_ok": False, "_error": "boom"}
    alarms = Monitor([ProgramLayer()]).replay(ep)
    assert [a.check for a in alarms] == ["call_failed", "program_error"]


def test_assertions():
    held = Assertion(
        "held", "step['gripper'] > 0.1", tool="close_gripper", message="grasp closed on nothing"
    )
    broken = Assertion("broken", "undefined_name > 1", when="end")
    alarms = Monitor([ProgramLayer(assertions=[held, broken])]).replay(
        make_episode(grip_after_close=0.0)
    )
    assert [a.check for a in alarms] == ["assert:held", "assertion_error"]
    assert alarms[0].message == "grasp closed on nothing"
    assert Monitor([ProgramLayer(assertions=[held])]).replay(make_episode()) == []


def test_ants_constraint_conversion():
    a = Assertion.from_ants_constraint(
        {
            "signature": "physics:close_gripper:slip",
            "text": "check the grasp",
            "check_code": "1 < 2",
        }
    )
    assert a is not None and a.name == "physics:close_gripper:slip"
    assert Assertion.from_ants_constraint({"check_code": "x = 1\nreturn x"}) is None
    with pytest.raises(SyntaxError):
        Assertion("bad", "x =")


def test_skip_failed_keys_line_up_the_retry():
    calls = [Call(0, "close_gripper", None, None, True), Call(1, "move_to_pose", None, None, False),
             Call(2, "move_to_pose", None, None, True)]  # fmt: skip
    assert call_keys(calls)[2] == "move_to_pose#1@close_gripper#0"
    assert call_keys(calls, skip_failed=True)[1:] == ["move_to_pose#0@close_gripper#0"] * 2


def test_v2_holds_l2_on_a_refused_plan_the_program_recovers_from():
    ep = make_episode("r", refuse_before_carry=True)
    v1 = NominalModel.fit(successes(), skip_failed=False, in_call=False)
    v2 = NominalModel.fit(successes())
    a1 = Monitor(build_layers("L2", v1), v1.skip_failed).replay(ep)
    a2 = Monitor(build_layers("L2", v2), v2.skip_failed).replay(ep)
    assert any(a.check == "envelope" for a in a1)  # v1: the refused call looks anomalous
    assert a2 == []


def test_in_call_check_flags_a_drop_before_the_call_ends():
    model = NominalModel.fit(successes(200))  # alpha/3 per check needs >= 59 calibration runs
    assert math.isfinite(model.step_threshold)
    ep = make_episode("d", drop_at=0.3)
    alarms = Monitor(build_layers("L2", model), model.skip_failed).replay(ep)
    first = alarms[0]
    carry = ep.calls[3]
    assert first.check == "in_call" and carry.t_start < first.t < carry.t_end


def test_v1_model_file_loads_with_v1_behaviour(tmp_path):
    m = NominalModel.fit(successes())
    d = m.to_dict()
    for k in ("skip_failed", "grip", "step_threshold"):
        d.pop(k)
    old = NominalModel.from_dict(d)
    assert old.skip_failed is False and old.grip == {} and math.isinf(old.step_threshold)


def test_retry_budget_flags_a_retry_loop():
    model = NominalModel.fit(successes(200))
    assert model.retry_threshold == 0  # no successful run ever refused a plan
    ep = make_episode("loop", refuse_before_carry=True)
    alarms = Monitor(build_layers("L1", model), model.skip_failed).replay(ep)
    assert [a.check for a in alarms if a.check != "call_failed"] == ["retry_budget"]
