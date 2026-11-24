"""Run the G1 failure-case catalog (tools/g1/failure_cases.py) against tree versions and log a
case x tree table: how each failure mode ends (main skill, recovered, escalated, false done).

Each run is the studio runtime (`bt_spec.run_spec`) headless, logged like a studio run, so any
cell can be opened and replayed. No model tokens are spent (code program, local SmolVLA).

    MUJOCO_GL=egl sims/.venv-lerobot/bin/python -m tools.g1.failure_catalog \
        --trees code_v1 code_v2 smolvla_v2 --out data/g1_studio/catalog/v1_v2

Re-running with the same --out skips cells that already have a result (resume).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

from tools.g1 import failure_cases as F


def one(job: dict) -> dict:
    from tools.g1 import bt_spec as R

    out = Path(job["dir"])
    base = {"case": job["case"], "tree": job["tree"], "seed": job["seed"], "dir": job["dir"]}
    tree = job.get("tree_def") or F.TREES[job["tree"]]
    try:
        R.run_spec(tree["spec"], job["env"], out)
    except Exception as exc:  # one broken cell must not stop the catalog: record it
        return {**base, "verdict": "error", "status": "ERROR", "error": f"{exc!r}"[:400]}
    return score(out, tree, base)


def score(out: Path, tree: dict, base: dict) -> dict:
    """One row from a logged run folder (also used by --rescore)."""
    log = json.loads((out / "bt_log.json").read_text(encoding="utf-8"))
    ev = log["events"]
    end = next((e for e in reversed(ev) if e["kind"] == "run_end"), {})
    res = {
        "status": log.get("status", end.get("status")),
        "truth_final": log.get("truth_final", end.get("truth_final")) or {"success": False},
        "escalated": any(e["kind"] == "escalate" for e in ev),
        "robot_seconds": log.get("robot_seconds", end.get("robot_seconds")),
        "wall_seconds": log.get("wall_seconds", end.get("wall_seconds")),
    }
    if tree["task"] == "bowl_to_plate":
        ok_check = next(
            (
                i
                for i, e in enumerate(ev)
                if e["kind"] == "end" and "on_top_of" in e["node"] and e["ok"]
            ),
            len(ev),
        )
        starts = sum(  # main skill + every recovery program that ran (built-in, saved, written)
            1
            for e in ev[:ok_check]
            if e["kind"] == "start"
            and e["node"].startswith(("policy(", "saved_recovery(", "generated_recovery("))
        )
    else:  # pick / drawer blocks beyond the nominal count are retries or recoveries
        acts = sum(
            1
            for e in ev
            if e["kind"] == "start" and e["node"].startswith(("pick_place(", "drawer("))
        )
        starts = 1 + max(0, acts - tree["acts"])
    truth = res["truth_final"]
    applied = [
        {k: e.get(k) for k in ("type", "object", "step")} for e in ev if e["kind"] == "disturbance"
    ]
    return {
        **base,
        "verdict": F.verdict(res["status"], bool(truth["success"]), starts),
        "status": res["status"],
        "truth_success": bool(truth["success"]),
        "truth_xy_m": truth.get("bowl_to_plate_xy_m"),
        "truth_stations": truth.get("stations"),
        "policy_runs": starts,
        "escalated": res["escalated"],
        "plate_moved_seen": any(e["kind"] == "plate_moved" for e in ev),
        "faults_applied": applied,
        "robot_seconds": res["robot_seconds"],
        "wall_seconds": res["wall_seconds"],
    }


def summarise(rows: list[dict], trees: list[str]) -> dict:
    cells = {}
    for c in F.CASES:
        for t in trees:
            if not F.applies(c, t):
                continue
            rs = [r for r in rows if r["case"] == c["id"] and r["tree"] == t]
            if not rs:
                continue
            counts = {v: sum(r["verdict"] == v for r in rs) for v in F.VERDICTS}
            worst = next(v for v in F.VERDICTS if counts[v])
            cells[f"{c['id']}|{t}"] = {
                "runs": len(rs),
                "counts": {k: n for k, n in counts.items() if n},
                "worst": worst,
                "handled": counts["main"] + counts["recovered"],
            }
    return cells


def markdown(cells: dict, trees: list[str]) -> str:
    head = "| Case | Failure mode | Origin | " + " | ".join(trees) + " |"
    lines = [head, "|" + "---|" * (3 + len(trees))]
    for c in F.CASES:
        if not any(F.applies(c, t) for t in trees):
            continue
        vals = []
        for t in trees:
            x = cells.get(f"{c['id']}|{t}")
            if x is None:
                vals.append("n/a" if not F.applies(c, t) else "-")
                continue
            parts = ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in x["counts"].items())
            vals.append(f"{x['handled']}/{x['runs']} ({parts})")
        lines.append(f"| {c['id']} | {c['mode']} | {c['origin']} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--trees",
        nargs="*",
        default=None,
        help=f"built-in tree versions: {list(F.TREES)} (default: all unpaid ones)",
    )
    ap.add_argument(
        "--add-saved",
        nargs="*",
        default=[],
        metavar="ID",
        help="also run code v2 with this saved recovery inserted after the twin recovery "
        "(tree name saved_<ID>); no model calls",
    )
    ap.add_argument(
        "--tree-file",
        nargs="*",
        default=[],
        type=Path,
        help="also run trees saved from the studio (data/g1_studio/trees/<name>.json); "
        "tree name = file stem, task bowl_to_plate",
    )
    ap.add_argument("--cases", nargs="*", default=[c["id"] for c in F.CASES])
    ap.add_argument("--workers", type=int, default=4, help="parallel code-tree runs")
    ap.add_argument(
        "--rescore",
        action="store_true",
        help="recompute every logged row's verdict from its run folder (no new runs)",
    )
    ap.add_argument(
        "--video",
        action="store_true",
        help="record run.mp4 / head.mp4 and twin rehearsal videos per cell (slower)",
    )
    ap.add_argument("--out", type=Path, default=Path("data/g1_studio/catalog/run"))
    args = ap.parse_args()
    errs = F.check_cases()
    if errs:
        raise SystemExit("; ".join(errs))
    if args.trees is None:
        args.trees = [t for t, d in F.TREES.items() if not d.get("paid")]
    bad = [t for t in args.trees if t not in F.TREES]
    if bad:
        raise SystemExit(f"unknown trees {bad}; built-in: {list(F.TREES)}")
    from tools.g1 import bt_catalog as C

    for rid in args.add_saved:  # edited trees: registered here and passed to every worker
        spec = C.deliver_tree("code", ["twin_code", f"saved:{rid}", "reset_code"])
        F.TREES[f"saved_{rid}"] = {
            "label": f"code v2 + saved recovery '{rid}' after the twin recovery",
            "spec": F._with_look(spec, "footprint"),
            "vla": False,
            "task": "bowl_to_plate",
        }
        args.trees.append(f"saved_{rid}")
    for tf in args.tree_file:
        raw = json.loads(tf.read_text(encoding="utf-8"))
        spec = raw.get("spec", raw)
        verr = C.validate(spec)
        if verr:
            raise SystemExit(f"{tf}: {verr}")
        F.TREES[tf.stem] = {
            "label": f"tree file {tf}",
            "spec": spec,
            "vla": False,
            "task": "bowl_to_plate",
        }
        args.trees.append(tf.stem)
    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.out / "rows.jsonl"
    rows = (
        [json.loads(x) for x in rows_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        if rows_path.exists()
        else []
    )
    if args.rescore:
        for i, r in enumerate(rows):
            if r["verdict"] != "error" and r["tree"] in F.TREES and Path(r["dir"]).exists():
                base = {k: r[k] for k in ("case", "tree", "seed", "dir")}
                rows[i] = score(Path(r["dir"]), F.TREES[r["tree"]], base)
    done = {(r["case"], r["tree"], r["seed"]) for r in rows if r["verdict"] != "error"}
    rows = [r for r in rows if (r["case"], r["tree"], r["seed"]) in done]
    jobs = [
        {
            "case": cid,
            "tree": t,
            "seed": s,
            "env": {
                **F.env_for(F.CASE_BY_ID[cid], s),
                **({"render": True, "record": True} if args.video else {}),
            },
            "dir": str(args.out / t / f"{cid}_s{s}"),
            "tree_def": F.TREES[t],
        }
        for t in args.trees
        for cid in args.cases
        for s in F.seeds_for(F.CASE_BY_ID[cid])
        if F.applies(F.CASE_BY_ID[cid], t) and (cid, t, s) not in done
    ]
    t0 = time.time()
    print(f"{len(jobs)} runs to do, {len(done)} logged already", flush=True)
    with rows_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        for vla in (False, True):  # code trees in parallel, then one GPU policy at a time
            batch = [j for j in jobs if F.TREES[j["tree"]]["vla"] == vla]
            if not batch:
                continue
            workers = 1 if vla else args.workers
            with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
                for row in pool.imap_unordered(one, batch):
                    rows.append(row)
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(row["tree"], row["case"], row["seed"], row["verdict"], flush=True)
    cells = summarise(rows, args.trees)
    result = {
        "trees": {t: F.TREES[t]["label"] for t in args.trees},
        "cases": F.CASES,
        "verdicts": F.VERDICTS,
        "cells": cells,
        "runs": len(rows),
        "wall_seconds_this_call": round(time.time() - t0, 1),
    }
    (args.out / "results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (args.out / "catalog.md").write_text(markdown(cells, args.trees), encoding="utf-8")
    print(markdown(cells, args.trees))


if __name__ == "__main__":
    main()
