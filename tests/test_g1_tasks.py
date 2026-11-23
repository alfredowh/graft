"""G1 workstation tasks: cell validation, job trees, layouts inside the reach map, perceived checks.

The simulator parts (tools/g1/tasks.py: scene, programs, truth) need MuJoCo and the LIBERO assets;
they are checked by running the job templates (`bt_spec --template job_*`), not here.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo-level tools/ (not in src/)

from tools.g1 import bt_catalog as C  # noqa: E402
from tools.g1 import task_specs as K  # noqa: E402


def test_default_cell_is_the_original_bowl_cell():
    assert K.normalize_cell(None) == [{"id": "workstation", "task": "bowl_to_plate"}]
    assert K.check_cell(None) == []


def test_cell_checks():
    ok = [
        {"id": "workstation", "task": "pack_order", "order": ["butter"]},
        {"id": "workstation_2", "task": "load_drawer"},
    ]
    assert K.check_cell(ok) == []
    assert K.check_cell({"workstations": ok}) == []
    same_task = [
        {"id": "workstation", "task": "load_drawer"},
        {"id": "workstation_2", "task": "load_drawer"},
    ]
    assert any("each task" in e for e in K.check_cell(same_task))
    three = ok + [{"id": "workstation", "task": "bowl_to_plate"}]
    assert K.check_cell(three)
    bad_order = [{"id": "workstation", "task": "pack_order", "order": ["butter", "cookies"]}]
    assert K.check_cell(bad_order)
    too_many = [{"id": "workstation", "task": "pack_order", "order": list(K.PACK_ITEMS)}]
    assert K.check_cell(too_many)


def test_catalog_lists_match_the_task_module():
    assert C.PACK_ITEMS == list(K.PACK_ITEMS)
    assert C.DRAWER_PART == K.DRAWER_PART
    assert C.TASK_IDS == K.TASK_IDS
    assert C.CONTAINERS == K.CONTAINERS
    assert set(K.STATION_IDS) <= set(C.LOCATIONS)


def test_task_objects_inside_the_reach_map():
    box = C.REGIONS["reach_map"]
    pts = [p["xy"] for p in K.PACK_ITEMS.values()] + [K.PART["xy"]]
    for x, y in pts:
        assert box["x"][0] <= x <= box["x"][1] and box["y"][0] - 0.0 <= y <= box["y"][1]
    tx, ty = K.TRAY["xy"]
    assert box["x"][0] <= tx <= box["x"][1]
    # the drawer handle stays reachable open and closed
    closed = K.CAB["front_x"] - K.DRAWER["handle_dx"]
    assert box["x"][0] <= closed - K.DRAWER["travel"] and closed <= box["x"][1]


def test_job_trees_validate_and_follow_the_cell():
    for name, cell in C.JOB_CELLS.items():
        spec = C.TEMPLATES[name]["spec"]
        assert C.validate(spec) == [], name
        walks = [n["params"]["target"] for n in C.walk(spec) if n.get("tool") == "walk_to"]
        assert walks == [w["id"] for w in cell] + ["dock"]
    spec = C.job_tree(
        K.normalize_cell([{"id": "workstation", "task": "pack_order", "order": ["cream_cheese"]}])
    )
    picks = [n["params"]["object"] for n in C.walk(spec) if n.get("tool") == "pick_place"]
    checks = [n["params"]["object"] for n in C.walk(spec) if n.get("tool") == "in_container"]
    assert picks == checks == ["cream_cheese"]
    assert "Retry" in C.to_btcpp_xml(spec) or "RetryUntilSuccessful" in C.to_btcpp_xml(spec)


def test_perceived_checks():
    tray = {"xy": [0.35, -0.07]}
    assert K.in_container({"xy": [0.32, -0.07], "top_z": 0.0}, tray, "tray")[0]
    assert not K.in_container({"xy": [0.31, -0.20], "top_z": 0.0}, tray, "tray")[0]
    assert not K.in_container({"xy": None}, tray, "tray")[0]
    drawer = {"xy": [0.36, -0.14], "front_x": 0.317}
    inside = {"xy": [0.38, -0.135], "top_z": K.TABLE_Z + 0.03}
    assert K.in_container(inside, drawer, "drawer")[0]
    assert not K.in_container({"xy": [0.30, -0.28], "top_z": K.TABLE_Z + 0.02}, drawer, "drawer")[0]
