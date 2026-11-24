"""Saved recovery programs: library round trip, the saved-recovery skill, and trees that use it.
The program runtime and the Claude writer need MuJoCo / the API and are exercised by runs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo-level tools/ (not in src/)

from tools.g1 import bt_catalog as C  # noqa: E402
from tools.g1 import recoveries as L  # noqa: E402


def test_save_load_list_and_skill(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "LIB", tmp_path)
    rid = L.save("look()\n", {"source_run": "r1", "plan": "clear the plate"}, name="Clear plate!")
    assert rid == "clear_plate"
    assert L.save("look()\n", {}, name="clear plate") == rid  # same program: no duplicate
    assert L.save("move(CLEAR_TCP)\n", {}, name="clear plate") == "clear_plate_2"
    code, meta = L.load(rid)
    assert code == "look()\n" and meta["status"] == "candidate" and meta["source_run"] == "r1"
    sk = {s["saved"]: s for s in L.skills()}
    assert set(sk) == {"clear_plate", "clear_plate_2"}
    tools = [c["tool"] for c in sk[rid]["children"]]
    assert tools == ["look", "saved_recovery", "look", "on_top_of"]
    assert L.admit(rid, "data/g1_studio/catalog/x")["status"] == "admitted"


def test_trees_with_a_saved_recovery_validate():
    spec = C.deliver_tree("code", ["twin_code", "saved:clear_plate", "reset_code"])
    assert C.validate(spec) == []
    names = [n.get("name") for n in C.walk(spec) if n.get("type") == "skill"]
    assert "recover · saved: clear_plate" in names
    xml = C.to_btcpp_xml(spec)
    assert "saved_recovery" in xml or "clear_plate" in xml


def test_claude_tree_runs_claude_before_the_blind_reset():
    spec = C.TEMPLATES["deliver_code_gen"]["spec"]
    rec = [n["skill"] for n in C.walk(spec) if n.get("type") == "skill"]
    assert rec.index("recover_generated_code") < rec.index("recover_reset_code")
