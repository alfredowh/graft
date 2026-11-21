import json
from pathlib import Path

from skillwatch.adapters.aspire import find_runs, load_run
from skillwatch.judge import MockJudge, MuseJudge, pick_keyframes
from skillwatch.monitor import Alarm
from skillwatch.policy import AlarmPolicy, decide, failure_record, needs_triage

from .helpers import make_episode


def al(layer, check, sev, t):
    return Alarm(layer, check, sev, t, "m")


def test_default_policy_actions():
    p = AlarmPolicy()
    assert p.action(al("L0", "joint_limit", "stop", 0)) == "stop"
    assert p.action(al("L1", "call_failed", "warn", 0)) == "log"
    assert p.action(al("L2", "envelope", "warn", 0)) == "ask_human"
    assert p.action(al("L1", "assertion_error", "info", 0)) == "log"


def test_recover_escalates_to_stop():
    p = AlarmPolicy(max_recover=1)
    assert p.action(al("L1", "assert:a", "warn", 0)) == "recover"
    assert p.action(al("L1", "assert:b", "warn", 1)) == "stop"


def test_decide_stops_at_first_stop():
    d = decide(
        [
            al("L1", "call_failed", "warn", 1),
            al("L0", "workspace", "stop", 2),
            al("L2", "envelope", "warn", 3),
        ]
    )
    assert d["strongest"] == "stop"
    assert d["first_intervention"]["t"] == 2
    assert len(d["trail"]) == 2


def test_failure_record_has_no_label():
    ep = make_episode()
    alarms = [al("L2", "envelope", "warn", 1)]
    d = decide(alarms)
    v = MockJudge().judge(ep, alarms)
    rec = failure_record(ep, alarms, d, v)
    assert needs_triage(d, v)
    assert "label" not in json.dumps(rec)
    assert rec["schema"] == "skillwatch.failure_record/v1"


def test_muse_judge_falls_back_without_key(tmp_path, monkeypatch):
    monkeypatch.delenv("META_API_KEY", raising=False)
    j = MuseJudge(cache_dir=tmp_path / "c", ledger=tmp_path / "l.jsonl")
    v = j.judge(make_episode(), [])
    assert v.source == "fallback" and v.success is None


def test_muse_judge_uses_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("META_API_KEY", raising=False)
    j = MuseJudge(cache_dir=tmp_path / "c", ledger=tmp_path / "l.jsonl")
    ep = make_episode()
    import hashlib

    body = j._body(ep, [])
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    (tmp_path / "c").mkdir()
    reply = {
        "choices": [
            {
                "message": {
                    "content": '{"success": false, "confidence": 0.7, '
                    '"explanation": "bowl dropped"}'
                }
            }
        ]
    }
    (tmp_path / "c" / f"{digest}.json").write_text(json.dumps(reply), encoding="utf-8")
    v = j.judge(ep, [])
    assert v.success is False and v.source.endswith(":cached")


def test_pick_keyframes():
    names = [
        "000001-before-open-gripper",
        "000012-after-close-gripper",
        "000020-after-move-to-pose",
        "000034-after-open-gripper",
        "000040-end",
    ]
    paths = [Path(n) / "agentview.png" for n in names]
    picked = [p.parent.name for p in pick_keyframes(paths, 4)]
    assert picked == [
        "000001-before-open-gripper",
        "000012-after-close-gripper",
        "000034-after-open-gripper",
        "000040-end",
    ]


def _write_run(root: Path) -> Path:
    run = root / "run-1"
    for d in ("episode", "trace", "source", "media/keyframes/000001-before-open-gripper"):
        (run / d).mkdir(parents=True)
    arr = lambda v: {"$array_inline": v}  # noqa: E731
    steps = []
    for i in range(1, 5):
        steps.append(
            {
                "ok": True,
                "simulator_time_s": 0.05 * i,
                "robot_state": {
                    "end_effector_poses": {
                        "primary": {
                            "position": arr([0.5, 0, 0.2]),
                            "quaternion_wxyz": arr([0, 1, 0, 0]),
                        }
                    },
                    "gripper_positions": {"primary": 0.9},
                    "joint_positions": {"primary": arr([0] * 7)},
                    "joint_velocities": {"primary": arr([0] * 7)},
                },
            }
        )
    (run / "episode/steps.jsonl").write_text("\n".join(json.dumps(s) for s in steps), "utf-8")
    ev = [
        {
            "category": "program",
            "event": "span_start",
            "span_id": "a",
            "name": "move_to_pose",
            "simulator_time_s": 0.0,
        },
        {
            "category": "api",
            "event": "span_start",
            "span_id": "b",
            "name": "plan_motion",
            "simulator_time_s": 0.0,
        },
        {
            "category": "program",
            "event": "span_end",
            "span_id": "a",
            "name": "move_to_pose",
            "simulator_time_s": 0.2,
            "ok": False,
        },
    ]
    (run / "trace/events.jsonl").write_text("\n".join(json.dumps(e) for e in ev), "utf-8")
    (run / "source/program.py").write_text("result = 1\n", "utf-8")
    (run / "source/program-result.json").write_text(
        json.dumps(
            {
                "ok": True,
                "error": None,
                "result": {"failed": False},
                "stdout": "task language: Put the bowl on the plate\n",
                "calls": [{"tool": "move_to_pose", "ok": False, "failure_code": "timeout"}],
            }
        ),
        "utf-8",
    )
    (run / "outcome.json").write_text(
        json.dumps(
            {"task_success": False, "program_ok": True, "termination_reason": "program_completed"}
        ),
        "utf-8",
    )
    (run / "run.json").write_text(json.dumps({"run_id": "run-1", "seed": 52}), "utf-8")
    (run / "media/keyframes/000001-before-open-gripper/agentview.png").write_bytes(b"png")
    return run


def test_aspire_adapter(tmp_path):
    run = _write_run(tmp_path)
    assert list(find_runs(tmp_path)) == [run]
    ep = load_run(run)
    assert ep.id == "run-1" and ep.seed == 52 and ep.task == "Put the bowl on the plate"
    assert len(ep.steps) == 4 and ep.steps[0].gripper == 0.9
    assert len(ep.calls) == 1
    c = ep.calls[0]
    assert (c.tool, c.ok, c.failure_code, c.t_end) == ("move_to_pose", False, "timeout", 0.2)
    assert ep.label.success is False and not ep.label.program_error
    assert ep.result["failed"] is False and ep.result["_ok"] is True
    assert len(ep.keyframes) == 1


def test_hold_l2_on_failed_call_logs_only_that_alarm():
    from skillwatch.monitor import Alarm
    from skillwatch.policy import AlarmPolicy, decide

    on_failed = Alarm("L2", "envelope", "warn", 1.0, "x", key="k", detail={"call_ok": False})
    on_ok = Alarm("L2", "envelope", "warn", 2.0, "y", key="j", detail={"call_ok": True})
    assert decide([on_failed])["strongest"] == "ask_human"
    held = AlarmPolicy(hold_l2_on_failed_call=True)
    assert decide([on_failed], held)["strongest"] == "log"
    assert decide([on_failed, on_ok], held)["first_intervention"]["t"] == 2.0


def test_wilson_interval():
    from skillwatch.evaluate import wilson

    lo, hi = wilson(22, 22)
    assert hi == 1.0 and 0.84 < lo < 0.86
    lo, hi = wilson(9, 13)
    assert 0.41 < lo < 0.43 and 0.86 < hi < 0.88
    assert wilson(0, 0) is None
