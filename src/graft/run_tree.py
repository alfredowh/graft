"""Run a tree from the library (tools/g1/tree_library.py) on failure cases, one after another,
always with the tree's latest version: when an escalation writes a new recovery, the next case
already runs the updated tree. Each run is a studio run folder (replay it in the studio).

    MUJOCO_GL=egl sims/.venv-lerobot/bin/python -m tools.g1.run_tree --tree bowl_cell \
        --init-from code_v2 --cases F26 F25 F27 F28 --grip wall_normal --escalation generate

--escalation generate asks Claude (paid, Anthropic API) when every recovery failed; budget in
tools/g1/recovery_writer.py (G1_CLAUDE_MAX_USD, G1_CLAUDE_MAX_TOKENS).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from tools.g1 import failure_cases as F
from tools.g1 import tree_library as TL

RUNS = Path("data/g1_studio/runs")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tree", required=True, help="library tree name")
    ap.add_argument("--version", type=int, help="pin a version (default: latest at each case)")
    ap.add_argument(
        "--init-from",
        choices=list(F.TREES),
        help="create the tree (version 1) from a catalog tree if the library has none",
    )
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=None, help="layout seed (default: case's first)")
    ap.add_argument("--grip", default="production", choices=["production", "wall_normal"])
    ap.add_argument("--escalation", default="ask", choices=["ask", "generate", "ask_or_generate"])
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    from tools.g1 import bt_spec as R

    try:
        TL.load(a.tree)
    except KeyError:
        if not a.init_from:
            raise SystemExit(f"no tree '{a.tree}' in the library; pass --init-from") from None
        TL.add_version(
            a.tree,
            F.TREES[a.init_from]["spec"],
            reason=f"created from catalog tree {a.init_from}: {F.TREES[a.init_from]['label']}",
            author="user",
        )
    for cid in a.cases:
        case = F.CASE_BY_ID[cid]
        seed = a.seed if a.seed is not None else F.seeds_for(case)[0]
        rec = TL.load(a.tree, a.version)
        env = F.env_for(case, seed)
        env.update(
            tree_name=a.tree,
            grip=a.grip,
            escalation=a.escalation,
            render=not a.no_video,
            record=not a.no_video,
        )
        name = f"{time.strftime('%Y%m%d-%H%M%S')}_{a.tree}_v{rec['version']}_{cid}_s{seed}"
        out = RUNS / name
        print(f"{cid}: tree {a.tree} v{rec['version']} -> {out}", flush=True)
        res = R.run_spec(rec["spec"], env, out)
        print(
            "RESULT",
            cid,
            json.dumps(
                {
                    "status": res["status"],
                    "done": bool(res["truth_final"].get("success")),
                    "tree": res["tree"],
                    "robot_s": res["robot_seconds"],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
