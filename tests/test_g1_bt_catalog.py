"""G1 cell studio catalog: templates run, unbuilt blocks are rejected, the XML exports."""

import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "tools" / "g1" / "bt_catalog.py"
_spec = importlib.util.spec_from_file_location("bt_catalog", _PATH)
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)


def test_templates_validate():
    for name, t in C.TEMPLATES.items():
        assert C.validate(t["spec"]) == [], name


def test_deliver_tree_matches_the_evaluated_tree():
    spec = C.deliver_tree("smolvla", ["twin_code", "vla_recovery"], monitor=True)
    walk_in, task, walk_out = spec["children"]
    assert walk_in["skill"] == "go_to_workstation" and walk_out["skill"] == "go_to_dock"
    assert task["type"] == "fallback"
    assert [c["skill"] for c in task["children"]] == [
        "bowl_to_plate_smolvla",
        "recover_twin_code",
        "recover_smolvla",
        "escalate",
    ]
    main_policy = task["children"][0]["children"][0]
    assert main_policy["params"]["impl"] == "smolvla" and main_policy["params"]["monitor"] is True
    # the catalog skill itself is not mutated by the monitor flag
    assert C.SKILL_BY_ID["bowl_to_plate_smolvla"]["children"][0]["params"]["monitor"] is False


def test_unbuilt_blocks_are_rejected():
    spec = C.deliver_tree("code", [])
    spec["children"][1]["children"].insert(1, C.skill_node("recover_muse_code"))
    errs = C.validate(spec)
    assert any("not built" in e for e in errs)
    for t in C.TOOLS:
        if not t["enabled"]:
            assert C.validate({"type": "tool", "tool": t["id"], "params": {}}) != []


def test_bad_params_and_shapes():
    assert C.validate(None)
    assert C.validate({"type": "sequence", "children": []})
    bad = C.tool("on_top_of")
    bad["params"]["max_dist_m"] = 5
    assert any("outside" in e for e in C.validate(bad))
    bad = C.tool("is_visible")
    bad["params"]["object"] = "cup"
    assert any("not in" in e for e in C.validate(bad))
    two = {"type": "inverter", "children": [C.tool("look"), C.tool("look")]}
    assert any("one child" in e for e in C.validate(two))


def test_tool_helper_rejects_unknown_params():
    try:
        C.tool("look", colour="red")
    except KeyError:
        return
    raise AssertionError("unknown param accepted")


def test_btcpp_xml_has_subtrees_and_models():
    xml = C.to_btcpp_xml(C.TEMPLATES["deliver_code"]["spec"])
    root = ET.fromstring(xml)
    assert root.get("BTCPP_format") == "4"
    trees = {t.get("ID") for t in root.findall("BehaviorTree")}
    assert {"Main", "go_to_workstation", "bowl_to_plate_code", "recover_twin_code"} <= trees
    models = root.find("TreeNodesModel")
    assert models.find("Condition[@ID='on_top_of']") is not None
    assert models.find("Action[@ID='policy']") is not None
    # repeated skills get unique subtree ids
    spec = {
        "type": "sequence",
        "children": [C.skill_node("go_to_dock"), C.skill_node("go_to_dock")],
    }
    ids = [t.get("ID") for t in ET.fromstring(C.to_btcpp_xml(spec)).findall("BehaviorTree")]
    assert len(ids) == len(set(ids)) == 3


def test_legacy_disturb_maps_onto_faults():
    assert C.faults_from_env({"disturb": {"type": "slip", "at": 30}}) == [
        {"type": "slip", "object": "bowl", "at": 30}
    ]
    bump = C.faults_from_env({"disturb": {"type": "bump", "at": 6, "dx": 0.045, "dy": 0.0}})
    assert bump == [{"type": "push", "object": "bowl", "at": 6, "dx": 0.045, "dy": 0.0}]
    assert C.faults_from_env({"disturb": {"type": "none"}}) == []


def test_faults_are_checked():
    ok = [
        {"type": "slip", "object": "bowl", "at": 30},
        {"type": "push", "object": "plate", "at": 40, "dx": 0.06, "dy": 0.0},
        {"type": "move", "object": "bowl", "at": 6, "x": 0.36, "y": -0.1},
    ]
    assert C.check_faults(ok) == []
    assert C.check_faults([{"type": "slip", "object": "plate", "at": 3}])  # only the bowl slips
    assert C.check_faults([{"type": "push", "object": "bowl", "at": 3, "dx": 0.5, "dy": 0}])
    assert C.check_faults([{"type": "move", "object": "bowl", "at": 3, "x": 2.0, "y": 0}])
    assert C.check_faults([{"type": "teleport", "at": 3}])
    assert C.check_faults([{"type": "slip", "object": "bowl", "at": -1}])


def test_scene_errors_and_warnings():
    good = {"bowl_xy": [0.34, -0.22], "plate_xy": [0.34, -0.05], "obstacles": []}
    assert C.check_scene(good) == ([], [])
    assert C.check_scene(None) == ([], [])
    errs, _ = C.check_scene({**good, "plate_xy": [0.34, -0.18]})
    assert any("overlap" in e for e in errs)
    errs, _ = C.check_scene({**good, "bowl_xy": [0.9, 0.0]})
    assert any("table" in e for e in errs)
    errs, warns = C.check_scene({**good, "bowl_xy": [0.44, -0.33]})
    assert errs == [] and any("reach map" in w for w in warns)
    errs, warns = C.check_scene({**good, "obstacles": [{"xy": [0.44, -0.14], "size_m": 0.05}]})
    assert errs == [] and any("twin" in w for w in warns)
    errs, _ = C.check_scene({**good, "obstacles": [{"xy": [0.35, -0.22], "size_m": 0.05}]})
    assert any("overlaps the bowl" in e for e in errs)
    errs, _ = C.check_scene({**good, "obstacles": [{"xy": [0.44, -0.14], "size_m": 0.2}]})
    assert any("size" in e for e in errs)
