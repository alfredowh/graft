"""Snapshot a running residual training (and its held-out evaluation) for the live page.

    uv run python -m dev.rl.live_export --run data/g1_rl/gripd/td3_s1 \
        --compare data/g1_rl/gripd/td3_s0 --base data/g1_rl/gripd/base_eval \
        --out data/g1_rl/gripd/artifact/live.json

One JSON file {"rows": [...], "meta": [...]}; every row has a `kind`: one "status" row, "train"
rows (one per training episode, this run and the comparison run) and "eval" rows (one per held-out
layout seed, base policy against this run's residual). Reads only logged files.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from dev.rl.results_export import read


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--run", type=Path, required=True, help="training run folder (episodes.jsonl, eval/)"
    )
    ap.add_argument("--compare", type=Path, default=None, help="finished run drawn for comparison")
    ap.add_argument("--base", type=Path, required=True, help="base-policy evaluation folder")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    rows, total = [], int(cfg["steps"])
    for label, run in (
        (f"seed {cfg['seed']} (running)", args.run),
        ("seed 0 (finished)", args.compare),
    ):
        eps = read(run / "episodes.jsonl") if run else []
        for i, e in enumerate(eps):
            w = eps[max(0, i - 29) : i + 1]
            rows.append(
                {
                    "kind": "train",
                    "run": label,
                    "episode": e["episode"],
                    "step": e["step"],
                    "success": int(e["success"]),
                    "ret": e["return"],
                    "ep_steps": e["steps"],
                    "success_last30_pct": round(100 * sum(x["success"] for x in w) / len(w), 1),
                }
            )
    mine = read(args.run / "episodes.jsonl")
    base = {e["seed"]: e for e in read(args.base / "episodes.jsonl")}
    res = {e["seed"]: e for e in read(args.run / "eval" / "episodes.jsonl")}
    names = {
        (1, 1): "both succeed",
        (0, 1): "fixed by residual",
        (1, 0): "broken by residual",
        (0, 0): "both fail",
    }
    for seed, b in sorted(base.items()):
        r = res.get(seed)
        rows.append(
            {
                "kind": "eval",
                "seed": seed,
                "base": int(b["success"]),
                "residual": int(r["success"]) if r else None,
                "outcome": names[(int(b["success"]), int(r["success"]))] if r else "not run yet",
            }
        )
    done = (args.run / "eval" / "summary.json").exists()
    step = mine[-1]["step"] if mine else 0
    last = mine[-30:]
    status = {
        "kind": "status",
        "phase": "finished"
        if done
        else "evaluating"
        if (args.run / "actor.pt").exists()
        else "training",
        "step": min(step, total),
        "steps_total": total,
        "episodes": len(mine),
        "progress_pct": round(100 * min(step, total) / total, 1),
        "success_last30_pct": round(100 * sum(e["success"] for e in last) / len(last), 1)
        if last
        else None,
        "elapsed_min": round(mine[-1]["elapsed_s"] / 60, 1) if mine else 0,
        "eval_done": len(res),
        "eval_total": len(base),
        "eval_success": sum(e["success"] for e in res.values()),
        "base_success_same_seeds": sum(base[s]["success"] for s in res),
        "snapshot": time.strftime("%H:%M:%S"),
    }
    meta = [
        {
            "label": "live_export.py",
            "value": Path(__file__).read_text(encoding="utf-8"),
            "type": "code",
            "lang": "python",
        },
        {
            "label": "Input",
            "value": f"{args.run}/episodes.jsonl, {args.run}/eval/episodes.jsonl, "
            f"{args.base}/episodes.jsonl",
        },
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rows": [status, *rows], "meta": meta}), encoding="utf-8")
    print(json.dumps(status))


if __name__ == "__main__":
    main()
