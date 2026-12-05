import json

from skillwatch.adapters import find_runs, kind, load
from skillwatch.trace import call_keys


def _humanoid(root, name="s3", success=True):
    run = root / "reobserve" / name
    run.mkdir(parents=True)
    phases = ["reach"] * 3 + ["close"] * 2 + ["carry"] * 3 + ["open"] * 2
    rows = [
        {"step": i, "phase": p, "site_reached": [0.1 * i, 0.0, 1.0],
         "hand_bowl_contact": p in ("close", "carry"), "bowl_pos": [9, 9, 9]}
        for i, p in enumerate(phases)
    ]  # fmt: skip
    (run / "steps.jsonl").write_text("\n".join(json.dumps(r) for r in rows), "utf-8")
    (run / "summary.json").write_text(
        json.dumps({"seed": 3, "success": success, "slow": 3, "grasp_side": "right",
                    "reobserve_after_grasp": {"step": 4}}), "utf-8")  # fmt: skip
    return run


def test_humanoid_replay_adapter(tmp_path):
    run = _humanoid(tmp_path)
    assert kind(run) == "humanoid_replay"
    ep = load(run)
    assert [c.tool for c in ep.calls] == ["reach", "close_gripper", "carry", "open_gripper"]
    assert call_keys(ep.calls)[2] == "carry#0@close_gripper#0"
    assert ep.steps[3].gripper == 1.0 and ep.steps[0].gripper == 0.0
    assert ep.steps[1].ee_pos == (0.1, 0.0, 1.0)
    assert ep.label.success and ep.seed == 3
    assert "bowl" not in json.dumps([s.__dict__ for s in ep.steps])  # no privileged object state


def test_native_adapter_and_find(tmp_path):
    run = tmp_path / "nominal" / "s0"
    run.mkdir(parents=True)
    doc = {
        "schema": "skillwatch.episode/v1", "id": "e0", "task": "t", "program_sha": "abc", "seed": 0,
        "steps": [{"t": 0.05, "ee_pos": [0, 0, 1], "ee_quat": [1, 0, 0, 0], "gripper": 0.1,
                   "q": [0.0], "qd": [0.0], "ok": True}],
        "calls": [{"index": 0, "tool": "open_gripper", "t_start": 0.0, "t_end": 0.05, "ok": True}],
        "result": {"_ok": True}, "label": {"success": False, "program_error": False},
    }  # fmt: skip
    (run / "episode.json").write_text(json.dumps(doc), "utf-8")
    _humanoid(tmp_path, "s4")
    runs = list(find_runs(tmp_path))
    assert len(runs) == 2
    ep = load(run)
    assert kind(run) == "native" and ep.id == "e0" and ep.label.success is False
    assert ep.calls[0].tool == "open_gripper" and ep.steps[0].gripper == 0.1


def test_score_seed_filter_and_leak_guard(tmp_path):
    import pytest

    from skillwatch.cli import _ints
    from skillwatch.envelope import NominalModel
    from skillwatch.evaluate import score

    assert _ints("1,3-5") == (1, 3, 4, 5)
    for s in range(8):
        run = _humanoid(tmp_path, f"s{s}")
        doc = json.loads((run / "summary.json").read_text("utf-8"))
        (run / "summary.json").write_text(json.dumps({**doc, "seed": s}), "utf-8")
    eps = [load(r) for r in find_runs(tmp_path)]
    model = NominalModel.fit([e for e in eps if e.seed < 6], alpha=0.5, min_samples=2)
    with pytest.raises(ValueError, match="used to fit"):
        score(tmp_path, model, tmp_path / "out")
    rep = score(tmp_path, model, tmp_path / "out", seeds=(6, 7))
    assert {r["seed"] for r in rep["episodes"]} == {6, 7}
