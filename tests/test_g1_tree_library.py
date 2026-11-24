"""Behavior tree library: versions by structure, diffs, runs per version, and the tree update an
escalation makes (saved recovery inserted before 'escalate')."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo-level tools/ (not in src/)

from tools.g1 import bt_catalog as C  # noqa: E402
from tools.g1 import failure_cases as F  # noqa: E402
from tools.g1 import tree_library as TL  # noqa: E402


def test_versions_follow_structure_not_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(TL, "LIB", tmp_path)
    spec = C.deliver_tree("code", ["twin_code", "reset_code"])
    v1 = TL.add_version("cell", spec, "start", "user")
    with_ids = C.deliver_tree("code", ["twin_code", "reset_code"])
    for i, n in enumerate(C.walk(with_ids)):
        n["id"] = f"n{i}"
    assert TL.ensure("cell", with_ids) == v1 == 1  # same structure: same version
    spec2 = C.deliver_tree("code", ["twin_code", "saved:clear_plate", "reset_code"])
    v2 = TL.add_version("cell", spec2, "escalation generated clear_plate", "auto (escalation)")
    rec = TL.load("cell")
    assert v2 == 2 and rec["version"] == 2 and rec["parent"] == 1
    assert any(d.startswith("+") and "clear_plate" in d for d in rec["diff"])
    TL.add_run("cell", 1, {"run": "r1", "scene": "F26", "status": "FAILURE", "truth": False})
    TL.add_run("cell", 2, {"run": "r2", "scene": "F26", "status": "SUCCESS", "truth": True})
    [t] = TL.listing()
    assert [(v["version"], v["runs"], v["done"]) for v in t["versions"]] == [(1, 1, 0), (2, 1, 1)]
    assert TL.load("cell", 1)["spec"] == TL.clean(spec)


def test_escalation_update_inserts_before_escalate():
    spec = TL.clean(F.TREES["code_v2"]["spec"])
    for n in C.walk(spec):
        kids = n.get("children") or []
        for i, c in enumerate(kids):
            if c.get("type") == "skill" and c.get("skill") == "escalate":
                kids.insert(i, C.saved_skill_node("clear_plate"))
                break
    order = [n["skill"] for n in C.walk(spec) if n.get("type") == "skill"]
    assert order.index("recover_saved_clear_plate") == order.index("escalate") - 1
    assert C.validate(spec) == []


def test_new_cases_are_valid_scenes():
    for cid in ("F27", "F28"):
        assert C.check_scene(F.CASE_BY_ID[cid]["scene"])[0] == [], cid
    assert C.check_scene({"bowl_xy": [0.34, -0.2], "plate_xy": [0.34, -0.06], "stack": "x"})[0]
