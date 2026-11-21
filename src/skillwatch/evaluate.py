"""Evaluate the monitor on labelled runs: fit on development seeds, measure on test seeds.

Per released program: fit `NominalModel` on successful development runs, then replay every test
run through each layer configuration and through the alarm policy. A run counts as flagged when
the policy would intervene (ask_human or stop). Reports per configuration: true-positive rate on
failed runs, false-alarm rate on successful runs, balanced accuracy, how early failures are
flagged, and which checks caused the false alarms. Labels are read only here, after the replay.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skillwatch.adapters import find_runs, kind
from skillwatch.adapters import load as load_run
from skillwatch.envelope import EnvelopeLayer, NominalModel
from skillwatch.judge import Judge, MockJudge
from skillwatch.monitor import Layer, Monitor
from skillwatch.policy import AlarmPolicy, decide
from skillwatch.program import Assertion, ProgramLayer
from skillwatch.safety import SafetyLayer
from skillwatch.trace import Episode


def program_sha(run: Path) -> str | None:
    """Program id of a run: hash of source/program.py for ASPIRE, else what the adapter reports."""
    p = run / "source" / "program.py"
    if kind(run) == "aspire":
        return hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.exists() else None
    sha = load_run(run).program_sha
    return sha[:12] if sha else None


def index_runs(root: Path) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = defaultdict(list)
    for run in find_runs(root):
        sha = program_sha(run)
        if sha:
            groups[sha].append(run)
    return dict(groups)


def build_layers(
    config: str,
    model: NominalModel | None,
    assertions: list[Assertion] | None = None,
    cameras: tuple[str, ...] = (),
) -> list[Layer]:
    """config: '+'-joined subset of L0, L1, L2, V, e.g. 'L0+L1+L2+V' (V uses `cameras`)."""
    parts = set(config.split("+"))
    layers: list[Layer] = []
    if "L0" in parts:
        layers.append(SafetyLayer())
    if "L1" in parts:
        layers.append(ProgramLayer(model, assertions))
    if "L2" in parts and model is not None:
        layers.append(EnvelopeLayer(model))
    if "V" in parts and cameras:
        from skillwatch.vision_layer import VisionLayer

        layers.append(VisionLayer(cameras))
    return layers


@dataclass
class EvalConfig:
    test_seeds: tuple[int, ...] = (52, 54, 56, 58)
    alpha: float = 0.05
    min_successes: int = 20  # development successes needed to fit a program
    min_failures: int = 3  # test failures needed to report a detection rate
    configs: tuple[str, ...] = ("L0", "L1", "L2", "L0+L1+L2")
    skip_failed: bool = True  # model v2 options (see envelope.py); False, False = v1 (eval02)
    in_call: bool = True
    hold_l2_on_failed_call: bool = False  # alarm-policy variant (v1+hold)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score interval for k of n (None when n == 0)."""
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fails = [r for r in rows if not r["success"]]
    succ = [r for r in rows if r["success"]]
    tp = sum(r["flagged"] for r in fails)
    fp = sum(r["flagged"] for r in succ)
    tpr = tp / len(fails) if fails else None
    fpr = fp / len(succ) if succ else None
    bacc = (tpr + (1 - fpr)) / 2 if tpr is not None and fpr is not None else None
    early = [r for r in fails if r["flagged"] and r["duration"] > 0]
    frac = [r["t_flag"] / r["duration"] for r in early]
    lead = [r["duration"] - r["t_flag"] for r in early]
    fa = Counter(r["check"] for r in succ if r["flagged"])
    caught = Counter(r["check"] for r in fails if r["flagged"])
    return {
        "n_success": len(succ),
        "n_failure": len(fails),
        "caught": tp,
        "false_alarms": fp,
        "tpr": tpr,
        "fpr": fpr,
        "tpr_ci95": wilson(tp, len(fails)),
        "fpr_ci95": wilson(fp, len(succ)),
        "balanced_accuracy": bacc,
        "median_flag_time_fraction": statistics.median(frac) if frac else None,
        "median_lead_time_s": statistics.median(lead) if lead else None,
        "false_alarm_checks": dict(fa.most_common()),
        "detecting_checks": dict(caught.most_common()),
    }


def evaluate_program(
    runs: list[Path], cfg: EvalConfig, judge: Judge | None = None
) -> dict[str, Any]:
    eps = [load_run(r) for r in runs]
    eps = [e for e in eps if e.label is not None and e.steps]
    dev = [e for e in eps if e.seed not in cfg.test_seeds]
    test = [e for e in eps if e.seed in cfg.test_seeds]
    dev_succ = [e for e in dev if e.label.success and not e.label.program_error]
    out: dict[str, Any] = {
        "program_sha": eps[0].program_sha if eps else None,
        "dev_seeds": sorted({e.seed for e in dev}),
        "test_seeds": sorted({e.seed for e in test}),
        "n_dev": len(dev),
        "n_dev_success": len(dev_succ),
        "n_test": len(test),
    }
    if len(dev_succ) < cfg.min_successes or not test:
        out["skipped"] = "too few development successes or no test runs"
        return out
    model = NominalModel.fit(
        dev_succ, alpha=cfg.alpha, skip_failed=cfg.skip_failed, in_call=cfg.in_call
    )
    out["model"] = {
        "keys": len(model.keys),
        "threshold": model.threshold,
        "fit_runs": len(model.meta["fit_runs"]),
        "cal_runs": len(model.meta["cal_runs"]),
    }
    per_config: dict[str, Any] = {}
    episodes: list[dict[str, Any]] = []
    for config in cfg.configs:
        rows = []
        for ep in test:
            alarms = Monitor(build_layers(config, model), model.skip_failed).replay(ep)
            d = decide(alarms, AlarmPolicy(hold_l2_on_failed_call=cfg.hold_l2_on_failed_call))
            first = d["first_intervention"]
            flagged = d["strongest"] in ("ask_human", "stop")
            row = {
                "episode": ep.id,
                "seed": ep.seed,
                "success": ep.label.success,
                "program_error": ep.label.program_error,
                "flagged": flagged,
                "t_flag": first["t"] if first else None,
                "check": f"{first['alarm']['layer']}:{first['alarm']['check']}" if first else None,
                "duration": ep.duration,
            }
            rows.append(row)
            if config == cfg.configs[-1]:
                episodes.append({**row, "alarms": [a.to_dict() for a in alarms]})
        m = _metrics(rows)
        if m["n_failure"] < cfg.min_failures:
            m["note"] = f"fewer than {cfg.min_failures} test failures; TPR not meaningful"
        per_config[config] = m
    out["configs"] = per_config
    if judge is not None and not isinstance(judge, MockJudge):
        verdicts = []
        for ep, row in zip(test, episodes):
            v = judge.judge(ep, [])
            row["verdict"] = v.to_dict()
            verdicts.append((v, ep.label.success))
        known = [(v, y) for v, y in verdicts if v.success is not None]
        out["judge"] = {
            "answered": len(known),
            "abstained": len(verdicts) - len(known),
            "accuracy": sum(v.success == y for v, y in known) / len(known) if known else None,
            "tokens": sum(v.usage.get("total_tokens", 0) for v, _ in verdicts),
        }
    out["episodes"] = episodes
    out["_model"] = model
    return out


def evaluate(
    root: Path,
    out_dir: Path,
    cfg: EvalConfig,
    programs: list[str] | None = None,
    judge: Judge | None = None,
) -> dict[str, Any]:
    groups = index_runs(root)
    selected = programs or sorted(groups, key=lambda s: -len(groups[s]))
    report: dict[str, Any] = {
        "schema": "skillwatch.eval/v1",
        "runs_root": str(root),
        "config": {**cfg.__dict__},
        "note": "Dev and test seeds are both ASPIRE acceptance seeds (51-65): a development "
        "estimate, not a held-out result.",
        "programs": {},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for sha in selected:
        if sha not in groups:
            continue
        res = evaluate_program(groups[sha], cfg, judge)
        model = res.pop("_model", None)
        if model is not None:
            model.save(out_dir / "models" / f"{sha}.json")
        if "skipped" in res and not programs:
            continue
        report["programs"][sha] = res
    (out_dir / "report.json").write_text(json.dumps(report, indent=1, default=str), "utf-8")
    (out_dir / "summary.md").write_text(summary_markdown(report), "utf-8")
    return report


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _rate(m: dict[str, Any], which: str) -> str:
    """`9/13 (69%, 42-87%)`: count, rate and 95% Wilson interval."""
    k = m.get("caught" if which == "tpr" else "false_alarms")
    n = m["n_failure" if which == "tpr" else "n_success"]
    ci = m.get(f"{which}_ci95")
    if m.get(which) is None:
        return "n/a"
    if k is None or ci is None:
        return _pct(m[which])
    return f"{k}/{n} ({_pct(m[which])}, {100 * ci[0]:.0f}-{100 * ci[1]:.0f}%)"


def summary_markdown(report: dict[str, Any]) -> str:
    lines = ["# skillwatch evaluation", "", report["note"], ""]
    for sha, res in report["programs"].items():
        lines += [f"## program {sha}", ""]
        if "skipped" in res:
            lines += [f"skipped: {res['skipped']}", ""]
            continue
        lines += [
            f"dev seeds {res['dev_seeds']} ({res['n_dev_success']} successes fitted/calibrated), "
            f"test seeds {res['test_seeds']} ({res['n_test']} runs); "
            f"L2 threshold {res['model']['threshold']:.1f} over {res['model']['keys']} call keys",
            "",
            "| layers | test fail / ok | caught (95% CI) | false alarms (95% CI) | bal. acc "
            "| flag at (median, fraction of run) | lead time (s) |",
            "|---|---|---|---|---|---|---|",
        ]
        for config, m in res["configs"].items():
            frac = m["median_flag_time_fraction"]
            lead = m["median_lead_time_s"]
            lines.append(
                f"| {config} | {m['n_failure']} / {m['n_success']} | {_rate(m, 'tpr')} | "
                f"{_rate(m, 'fpr')} | {_pct(m['balanced_accuracy'])} | "
                f"{'n/a' if frac is None else f'{frac:.2f}'} | "
                f"{'n/a' if lead is None else f'{lead:.1f}'} |"
            )
        last = list(res["configs"].values())[-1]
        lines += [
            "",
            f"false alarms by check: {last['false_alarm_checks'] or 'none'}",
            f"failures caught by check: {last['detecting_checks'] or 'none'}",
            "",
        ]
        if "judge" in res:
            lines += [f"L3 judge: {res['judge']}", ""]
    return "\n".join(lines)


def score(
    root: Path,
    model: NominalModel,
    out_dir: Path,
    configs: tuple[str, ...] = EvalConfig.configs,
    judge: Judge | None = None,
    allow_other_program: bool = False,
    seeds: tuple[int, ...] | None = None,
    hold_l2_on_failed_call: bool = False,
    cameras: tuple[str, ...] = (),
    l2_action: str | None = None,
    vision_latency_s: float = 1.0,
) -> dict[str, Any]:
    """Apply one fixed model to every labelled run under `root` (no fitting on these runs).

    Runs are grouped by the folder two levels above `run/` (the collect script's condition)."""
    eps = [load_run(r) for r in find_runs(root)]
    eps = [e for e in eps if e.label is not None and e.steps]
    if seeds is not None:
        eps = [e for e in eps if e.seed in set(seeds)]
    used = set(model.meta.get("fit_runs", [])) | set(model.meta.get("cal_runs", []))
    leaked = sorted(e.id for e in eps if e.id in used)
    if leaked:
        raise ValueError(f"{len(leaked)} runs were used to fit this model: {leaked[:5]}")
    if model.program_sha and not allow_other_program:
        other = [
            e.id for e in eps if e.program_sha and e.program_sha[:12] != model.program_sha[:12]
        ]
        if other:
            raise ValueError(
                f"{len(other)} runs are from another program than the model "
                "(pass allow_other_program to score them anyway)"
            )
    per_config: dict[str, Any] = {}
    episodes: list[dict[str, Any]] = []
    for config in configs:
        rows = []
        for ep in eps:
            layers = build_layers(config, model, cameras=cameras)
            alarms = Monitor(layers, model.skip_failed).replay(ep, vision_latency_s)
            d = decide(
                alarms,
                AlarmPolicy(hold_l2_on_failed_call=hold_l2_on_failed_call, l2_action=l2_action),
            )
            first = d["first_intervention"]
            rel = ep.path.relative_to(root).parts if ep.path else ()
            row = {
                "episode": ep.id,
                "group": rel[0] if len(rel) > 1 else None,
                "seed": ep.seed,
                "success": ep.label.success,
                "program_error": ep.label.program_error,
                "flagged": d["strongest"] in ("ask_human", "stop"),
                "t_flag": first["t"] if first else None,
                "check": f"{first['alarm']['layer']}:{first['alarm']['check']}" if first else None,
                "duration": ep.duration,
            }
            rows.append(row)
            if config == configs[-1]:
                episodes.append({**row, "alarms": [a.to_dict() for a in alarms]})
        per_config[config] = _metrics(rows)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in episodes:
        groups[str(row["group"])].append(row)
    report: dict[str, Any] = {
        "schema": "skillwatch.score/v1",
        "runs_root": str(root),
        "model_program": model.program_sha,
        "run_programs": sorted({str(e.program_sha) for e in eps}),
        "model_alpha": model.alpha,
        "model_threshold": model.threshold,
        "hold_l2_on_failed_call": hold_l2_on_failed_call,
        "cameras": list(cameras),
        "l2_action": l2_action,
        "vision_latency_s": vision_latency_s,
        "n_with_vision": sum(1 for e in eps if e.vision),
        "n_runs": len(eps),
        "seeds": sorted({e.seed for e in eps if e.seed is not None}),
        "configs": per_config,
        # per-condition rows only when the root holds condition folders (not one run per group)
        "by_group": {g: _metrics(rs) for g, rs in sorted(groups.items())}
        if len(groups) > 1 and any(len(rs) > 1 for rs in groups.values())
        else {},
        "episodes": episodes,
    }
    if judge is not None and not isinstance(judge, MockJudge):
        known = []
        for ep, row in zip(eps, episodes):
            v = judge.judge(ep, [])
            row["verdict"] = v.to_dict()
            if v.success is not None:
                known.append(v.success == ep.label.success)
        report["judge"] = {
            "answered": len(known),
            "abstained": len(eps) - len(known),
            "accuracy": sum(known) / len(known) if known else None,
            "tokens": sum(r["verdict"]["usage"].get("total_tokens", 0) for r in episodes),
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "score.json").write_text(json.dumps(report, indent=1, default=str), "utf-8")
    lines = [
        "# skillwatch score",
        "",
        f"{len(eps)} runs under {root}, seeds {report['seeds']}; model {model.program_sha} "
        f"(alpha {model.alpha}, L2 threshold {model.threshold:.1f}); no fitting on these runs.",
        "",
        "| layers | fail / ok | caught (95% CI) | false alarms (95% CI) | bal. acc "
        "| flag at (median fraction) | lead time (s) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in [
        *per_config.items(),
        *((f"group {g}", m) for g, m in report["by_group"].items()),
    ]:
        frac, lead = m["median_flag_time_fraction"], m["median_lead_time_s"]
        lines.append(
            f"| {name} | {m['n_failure']} / {m['n_success']} | {_rate(m, 'tpr')} "
            f"| {_rate(m, 'fpr')} | {_pct(m['balanced_accuracy'])} "
            f"| {'n/a' if frac is None else f'{frac:.2f}'} | "
            f"{'n/a' if lead is None else f'{lead:.1f}'} |"
        )
    last = list(per_config.values())[-1]
    lines += [
        "",
        f"false alarms by check: {last['false_alarm_checks'] or 'none'}",
        f"failures caught by check: {last['detecting_checks'] or 'none'}",
    ]
    if "judge" in report:
        lines += [f"L3 judge: {report['judge']}"]
    (out_dir / "score.md").write_text("\n".join(lines) + "\n", "utf-8")
    return report


def load_episodes(runs: list[Path]) -> list[Episode]:
    return [load_run(r) for r in runs]
