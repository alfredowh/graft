"""Run the real studio behavior tree (src/graft/bt_spec.run_spec) on F25 with the hand-written
upside-down recovery inserted as a saved recovery ("recover · saved: <id>"), WITHOUT touching
the shared libraries: the saved-recovery library and the tree library are redirected to
data/g1_upside_down/ for this process only (module attributes patched at runtime; no file under
src/graft is edited). Escalation is "ask" (no model call); nobody answers, so a failure ends
in "asked a person".

The tree is bowl_cell_twin v2 (from the logged F25 run) with the saved skill before escalate.

    MUJOCO_GL=egl nice -n 19 taskset -c 20-23 uv run python -u \
        -m dev.upside_down.tree_run --program dev/upside_down/flip_edge2_free.py --seed 1000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from graft import recoveries as REC
from graft import tree_library as TL

DEV = Path("data/g1_upside_down")
REC.LIB = DEV / "recoveries"  # this process only
TL.LIB = DEV / "tree_library"
SPEC_FROM = Path("data/g1_studio/runs/20261124-110056_bowl_cell_twin_v2_F25_s1000/spec.json")


def main() -> None:
    from graft import bt_catalog as C
    from graft import bt_spec as BS
    from graft import failure_cases as FC

    ap = argparse.ArgumentParser()
    ap.add_argument("--program", type=Path, required=True)
    ap.add_argument("--name", default="flip_upside_down")
    ap.add_argument("--case", default="F25")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--bowl-xy", default="")
    ap.add_argument("--plate-xy", default="")
    ap.add_argument("--yaw", type=float, default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    REC.LIB.mkdir(parents=True, exist_ok=True)
    rid = REC.save(
        a.program.read_text(encoding="utf-8"),
        {"source_file": str(a.program), "model": None, "plan": "hand-written: table-edge flip"},
        a.name,
    )
    spec = json.loads(SPEC_FROM.read_text(encoding="utf-8"))
    for n in C.walk(spec):
        n.pop("id", None)
    fb = next(n for n in C.walk(spec) if n.get("name") == "bowl on plate")
    esc = next(i for i, k in enumerate(fb["children"]) if "escalate" in k.get("name", ""))
    fb["children"].insert(esc, C.saved_skill_node(rid))
    case = next(c for c in FC.CASES if c["id"] == a.case)
    scene = dict(case["scene"])
    if a.bowl_xy:
        scene["bowl_xy"] = [float(v) for v in a.bowl_xy.split(",")]
    if a.plate_xy:
        scene["plate_xy"] = [float(v) for v in a.plate_xy.split(",")]
    if a.yaw is not None:
        scene["bowl_yaw_deg"] = a.yaw
    env = {
        "seed": a.seed,
        "start": "workstation",
        "scene": scene,
        "faults": [],
        "monitors": {},
        "render": True,
        "record": True,
        "case": a.case,
        "tree_name": "bowl_cell_twin_upside_down_dev",
        "grip": "wall_normal",
        "escalation": "ask",
        "max_robot_s": 400,
    }
    out = DEV / "tree_runs" / f"{time.strftime('%Y%m%d-%H%M%S')}_{rid}{a.tag}_{a.case}_s{a.seed}"
    res = BS.run_spec(spec, env, out)
    print("TREE", json.dumps(res))
    print("OUT", out)


if __name__ == "__main__":
    main()
