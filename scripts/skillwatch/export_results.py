"""Export logged skillwatch results as JSON tables for the results dashboard.

Reads only logged files (score.json, report.json, model json, run folders) and writes one
`{rows, meta}` JSON file per table into `--out`. Each file carries this script's text and its
inputs, so a reader can check how the rows were made. Run from the skillwatch folder:

    uv run python scripts/export_results.py --data ../data/skillwatch --out ../data/skillwatch/ui
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from skillwatch.adapters import find_runs, load
from skillwatch.envelope import NominalModel
from skillwatch.evaluate import wilson

# study id -> (label, robot, split, score dir or report)
STUDIES = {
    "franka_dev": ("Franka, development (acceptance seeds)", "Franka Panda", "acceptance"),
    "franka_heldout": ("Franka, held-out seeds 1-5", "Franka Panda", "held-out"),
    "gr1_test": ("GR1 replay, unseen seeds 30-59", "GR1 humanoid", "unseen seeds"),
    "gr1_openloop": ("GR1 open-loop variant", "GR1 humanoid", "other program"),
    "gr1_test_big": ("GR1 unseen seeds, 35 calibration runs", "GR1 humanoid", "unseen seeds"),
    "gr1_openloop_big": ("GR1 open-loop, 35 calibration runs", "GR1 humanoid", "other program"),
}
CONFIG_LABEL = {"L0": "L0 safety", "L1": "L1 program", "L2": "L2 envelope"}


def ci(name: str, rate: float | None, n: int) -> dict:
    """95% Wilson interval columns for a rate measured on n runs."""
    w = wilson(round(rate * n), n) if rate is not None and n else None
    lo, hi = (round(w[0], 4), round(w[1], 4)) if w else (None, None)
    return {f"{name}_lo": lo, f"{name}_hi": hi}


def metric_row(study: str, config: str, m: dict, extra: dict | None = None) -> dict:
    nf, ns = m["n_failure"], m["n_success"]
    tpr, fpr = m.get("tpr"), m.get("fpr")
    return {
        "study": study,
        "study_label": STUDIES[study][0],
        "robot": STUDIES[study][1],
        "split": STUDIES[study][2],
        "config": config,
        "config_label": CONFIG_LABEL.get(config, "all layers" if "+" in config else config),
        "failures": nf,
        "successes": ns,
        "caught": round(tpr * nf) if tpr is not None else None,
        "false_alarms": round(fpr * ns) if fpr is not None else None,
        "tpr": None if tpr is None else round(tpr, 4),
        "fpr": None if fpr is None else round(fpr, 4),
        **ci("tpr", tpr, nf),
        **ci("fpr", fpr, ns),
        "flag_fraction": None
        if m.get("median_flag_time_fraction") is None
        else round(m["median_flag_time_fraction"], 3),
        "lead_time_s": None
        if m.get("median_lead_time_s") is None
        else round(m["median_lead_time_s"], 1),
        **(extra or {}),
    }


def write(out: Path, name: str, rows: list[dict], inputs: list[str], code: str) -> None:
    doc = {
        "rows": rows,
        "meta": [
            {"label": "export_results.py", "value": code, "type": "code", "lang": "python"},
            {"label": "Input", "value": ", ".join(inputs)},
        ],
    }
    (out / f"{name}.json").write_text(json.dumps(doc, indent=None), encoding="utf-8")
    print(f"{name}: {len(rows)} rows")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("../data/skillwatch"))
    ap.add_argument("--runs", type=Path, default=Path("../data/runs"))
    ap.add_argument("--out", type=Path, default=Path("../data/skillwatch/ui"))
    a = ap.parse_args()
    code = Path(__file__).read_text(encoding="utf-8")
    d = a.data
    a.out.mkdir(parents=True, exist_ok=True)

    # 1. layer metrics per study
    rows: list[dict] = []
    ev = json.loads((d / "eval02/report.json").read_text("utf-8"))["programs"]["6092a216e652"]
    for cfg, m in ev["configs"].items():
        rows.append(metric_row("franka_dev", cfg, m))
    scores = {
        "franka_heldout": d / "score_libero_heldout/score.json",
        "gr1_test": d / "score_humanoid_test/score.json",
        "gr1_openloop": d / "score_humanoid_openloop/score.json",
        "gr1_test_big": d / "score_humanoid_test_v2/score.json",
        "gr1_openloop_big": d / "score_humanoid_openloop_v2/score.json",
    }
    scores = {k: v for k, v in scores.items() if v.exists()}
    reports = {k: json.loads(p.read_text("utf-8")) for k, p in scores.items()}
    for study, r in reports.items():
        for cfg, m in r["configs"].items():
            rows.append(metric_row(study, cfg, m, {"alpha": r["model_alpha"]}))
    for r in rows:
        r.setdefault(
            "alpha", ev["model"].get("alpha", 0.05) if isinstance(ev.get("model"), dict) else 0.05
        )
    inputs = ["eval02/report.json"] + [str(p.relative_to(d)) for p in scores.values()]
    write(a.out, "layers", rows, inputs, code)

    # 2. held-out Franka by condition (all layers)
    r = reports["franka_heldout"]
    cond_rows = []
    order = ["nominal", "pose", "pose_far", "slip", "slip_hard", "big", "small"]
    for g in order:
        m = r["by_group"].get(g)
        if m:
            cond_rows.append(
                {**metric_row("franka_heldout", "L0+L1+L2", m), "condition": g,
                 "order": order.index(g)}
            )  # fmt: skip
    write(a.out, "conditions", cond_rows, [str(scores["franka_heldout"].relative_to(d))], code)

    # 3. per-run peak envelope score vs threshold (why alarms fire)
    models = {
        "franka_heldout": (d / "models/6092a216e652_acc.json", d / "libero_heldout", None),
        "gr1_test": (
            d / "models/humanoid_d87d04f46039_s0-29_a0.1.json",
            d / "humanoid_replay/reobserve",
            set(range(30, 60)),
        ),
        "gr1_openloop": (
            d / "models/humanoid_d87d04f46039_s0-29_a0.1.json",
            d / "humanoid_replay/openloop",
            None,
        ),
        "gr1_test_big": (
            d / "models/humanoid_d87d04f46039_s0-29_60-119_a0.05_v1.json",
            d / "humanoid_replay/reobserve",
            set(range(30, 60)),
        ),
    }
    models = {k: v for k, v in models.items() if v[0].exists() and k in reports}
    flagged = {study: {e["episode"]: e for e in rep["episodes"]} for study, rep in reports.items()}
    score_rows = []
    for study, (mpath, root, seeds) in models.items():
        model = NominalModel.load(mpath)
        for run in find_runs(root):
            ep = load(run)
            if ep.label is None or (seeds is not None and ep.seed not in seeds):
                continue
            rec = flagged[study].get(ep.id, {})
            rel = run.relative_to(root).parts
            score_rows.append(
                {
                    "study": study,
                    "study_label": STUDIES[study][0],
                    "run": ep.id,
                    "condition": rel[0] if len(rel) > 1 else STUDIES[study][2],
                    "seed": ep.seed,
                    "outcome": "success" if ep.label.success else "failure",
                    "peak_score": round(model.episode_score(ep), 2),
                    "threshold": round(model.threshold, 2),
                    "flagged": bool(rec.get("flagged")),
                    "first_check": rec.get("check"),
                    "flag_fraction": None
                    if rec.get("t_flag") is None or not rec.get("duration")
                    else round(rec["t_flag"] / rec["duration"], 3),
                }
            )
    write(
        a.out,
        "run_scores",
        score_rows,
        [str(p.relative_to(d)) for p, _, _ in models.values()] + ["run folders"],
        code,
    )

    # 4. why false alarms happen: first alarm on held-out successes
    fa = []
    for e in reports["franka_heldout"]["episodes"]:
        if e["success"]:
            env = next((x for x in e["alarms"] if x["check"] == "envelope"), None)
            failed_same = env is not None and any(
                x["check"] == "call_failed"
                and x.get("key") == env.get("key")
                and x["t"] == env["t"]
                for x in e["alarms"]
            )
            fa.append(
                {
                    "run": e["episode"],
                    "condition": e["group"],
                    "seed": e["seed"],
                    "flagged": e["flagged"],
                    "first_check": e["check"],
                    "flag_key": env.get("key") if env else None,
                    "on_failed_call": failed_same,
                }
            )
    write(a.out, "heldout_successes", fa, [str(scores["franka_heldout"].relative_to(d))], code)

    # 5. model v2 development comparison (acceptance seeds, alpha 0.15)
    v2 = []
    for variant, folder in (("v1", "eval03_a0.15_v1"), ("v2", "eval03_a0.15_v2"),
                            ("v2 without in-call", "eval03_a0.15_v2-noincall")):  # fmt: skip
        p = d / folder / "report.json"
        if not p.exists():
            continue
        rep = json.loads(p.read_text("utf-8"))["programs"]
        for prog, pr in rep.items():
            m = pr["configs"]["L0+L1+L2"]
            v2.append(
                {
                    **metric_row("franka_dev", "L0+L1+L2", m),
                    "variant": variant,
                    "program": prog,
                    "alpha": 0.15,
                }
            )
    write(a.out, "v2_dev", v2, ["eval03_a0.15_*/report.json"], code)

    # 6. protocol status, read from what exists on disk (never typed by hand)
    def count(root: Path, seeds: set[int] | None = None) -> int:
        if not root.exists():
            return 0
        n = 0
        for run in find_runs(root):
            if seeds is None or load(run).seed in seeds:
                n += 1
        return n

    acc = count(d / "libero_acc")
    gr1_new = count(d / "humanoid_replay/reobserve", set(range(60, 120)))
    steps = [
        ("collect", "Collect acceptance runs (seeds 57-65)", acc, 33, "libero_acc"),
        ("validate", "Compare variants on validation runs", None, None, "acc_validation"),
        ("refit", "Refit on all acceptance runs", None, None, "models/v2_final.json"),
        ("heldout", "Score held-out runs once", None, None, "score_libero_heldout_v2"),
        ("gr1_seeds", "GR1 extra calibration seeds 60-119", gr1_new, 60, "humanoid_replay"),
        ("gr1_rescore", "GR1 refit and rescore", None, None, "score_humanoid_test_v2"),
    ]
    status = []
    for i, (sid, label, have, need, path) in enumerate(steps):
        if need is not None:
            state = "done" if have >= need else ("running" if have else "waiting")
        else:
            state = "done" if (d / path).exists() else "waiting"
        status.append(
            {"step": sid, "order": i, "label": label, "state": state,
             "have": have, "need": need}
        )  # fmt: skip
    write(a.out, "status", status, ["libero_acc/", "humanoid_replay/", "score dirs"], code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
