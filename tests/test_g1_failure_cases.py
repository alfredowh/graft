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
            if f["object"] == "plate":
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
