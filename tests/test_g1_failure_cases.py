"""G1 failure-case catalog: every case is a valid scene + faults, verdicts rank as in an FMEA."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo-level tools/ (not in src/)

from tools.g1 import bt_catalog as C  # noqa: E402
from tools.g1 import failure_cases as F  # noqa: E402


def test_cases_are_valid_and_unique():
    assert F.check_cases() == []
    ids = [c["id"] for c in F.CASES]
    assert len(ids) == len(set(ids))
    for c in F.CASES:
        for key in ("mode", "cause", "effect", "detect", "react", "origin"):
            assert c[key], (c["id"], key)


def test_plate_faults_stay_before_the_release():
    # a plate push after the code program's release teleports the plate from under the bowl
    for c in F.CASES:
        for f in c["faults"]:
            if f.get("object") == "plate":
                assert f["at"] < 50, c["id"]


def test_env_is_headless_and_seeded():
    case = F.CASE_BY_ID["F06"]
    env = F.env_for(case, 1001)
    assert env["seed"] == 1001 and env["render"] is False and env["start"] == "workstation"
    assert env["faults"] == case["faults"] and env["faults"] is not case["faults"]
    assert F.seeds_for(F.CASE_BY_ID["F10"]) == [F.SEEDS[0]]  # scene cases fix the layout


def test_tree_versions_differ_only_in_the_plate_memory_rule():
    def looks(spec):
        return [n["params"]["plate_memory"] for n in C.walk(spec) if n.get("tool") == "look"]

    assert set(looks(F.TREES["code_v1"]["spec"])) == {"always"}
    assert F.TREES["code_v1"]["task"] == F.TREES["code_v2"]["task"] == "bowl_to_plate"
    assert set(looks(F.TREES["code_v2"]["spec"])) == {"footprint"}
    for t in F.TREES.values():
        assert C.validate(t["spec"]) == []


def test_verdicts():
    assert F.verdict("SUCCESS", True, 1) == "main"
    assert F.verdict("SUCCESS", True, 2) == "recovered"
    assert F.verdict("SUCCESS", False, 1) == "false_done"
    assert F.verdict("FAILURE", False, 3) == "escalated"
    assert F.verdict("FAILURE", True, 3) == "false_reject"
    assert F.verdict("TIMEOUT", False, 1) == "error"
    assert list(F.VERDICTS)[0] == "false_done"  # worst first


def test_task_cases_run_only_on_their_task_trees():
    for c in F.CASES:
        trees = [t for t in F.TREES if F.applies(c, t)]
        assert trees, c["id"]
        assert all(F.TREES[t]["task"] == F.case_task(c) for t in trees)
    env = F.env_for(F.CASE_BY_ID["F17"], 1000)
    assert env["cell"] == [{"id": "workstation", "task": "pack_order", "order": F.ORDER}]
    assert "cell" not in F.env_for(F.CASE_BY_ID["F01"], 1000)  # bowl cases keep the legacy cell


def test_drawer_faults_and_during_are_checked():
    ok = [
        {"type": "jam", "object": "drawer", "at": 0, "max_open_m": 0.03, "during": "drawer:open"},
        {"type": "shut", "object": "drawer", "at": 0, "during": "pick_place:cookies"},
    ]
    assert C.check_faults(ok) == []
    assert C.check_faults([{"type": "jam", "object": "drawer", "at": 0, "max_open_m": 0.5}])
    assert C.check_faults([{"type": "shut", "object": "bowl", "at": 0}])
    assert C.check_faults([{"type": "slip", "object": "butter", "at": 0, "during": "walk_to"}])


def test_hardened_trees_add_the_catalog_checks():
    def tools(spec):
        return [n.get("tool") for n in C.walk(spec) if n.get("type") == "tool"]

    def inverted(spec):
        return [
            k["params"]["object"]
            for n in C.walk(spec)
            if n.get("type") == "inverter"
            for k in n["children"]
        ]

    assert inverted(F.TREES["pack_v1"]["spec"]) == []
    assert inverted(F.TREES["pack_v2"]["spec"]) == ["cream_cheese"]  # not in the order
    v1, v2 = tools(F.TREES["drawer_v1"]["spec"]), tools(F.TREES["drawer_v2"]["spec"])
    assert v1.count("drawer") == 2 and v2.count("drawer") == 3  # v2 can re-open before loading
