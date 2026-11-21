"""skillwatch command line: runs, fit, monitor, evaluate."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from skillwatch.adapters import load as load_run
from skillwatch.envelope import NominalModel
from skillwatch.evaluate import EvalConfig, build_layers, evaluate, index_runs
from skillwatch.judge import get_judge
from skillwatch.monitor import Monitor
from skillwatch.policy import decide, failure_record, needs_triage, write_record
from skillwatch.program import load_assertions


def _ints(s: str) -> tuple[int, ...]:
    """Comma list of seeds with optional ranges: "1,3,10-12" -> (1, 3, 10, 11, 12)."""
    out: list[int] = []
    for part in (x.strip() for x in s.split(",")):
        if "-" in part[1:]:
            a, b = part.split("-", 1)
            out += range(int(a), int(b) + 1)
        elif part:
            out.append(int(part))
    return tuple(out)


def cmd_runs(a: argparse.Namespace) -> None:
    groups = index_runs(Path(a.runs))
    print(f"{'program':14} {'runs':>5}  success/fail per seed")
    for sha, runs in sorted(groups.items(), key=lambda kv: -len(kv[1]))[: a.top]:
        c: Counter = Counter()
        for r in runs:
            ep = load_run(r)
            ok = ep.label.success if ep.label else None
            c[(ep.seed, "ok" if ok else "fail")] += 1
        seeds = sorted({s for s, _ in c}, key=lambda x: (x is None, x))
        per = " ".join(f"{s}:{c[(s, 'ok')]}/{c[(s, 'fail')]}" for s in seeds)
        print(f"{sha:14} {len(runs):5}  {per}")


def cmd_fit(a: argparse.Namespace) -> None:
    runs: list[Path] = []
    for root in (x for x in a.runs.split(",") if x):
        runs += index_runs(Path(root)).get(a.program, [])
    if not runs:
        raise SystemExit(f"program {a.program} not found under {a.runs}")
    seeds = set(_ints(a.seeds)) if a.seeds else None
    eps = [load_run(r) for r in runs]
    succ = [
        e
        for e in eps
        if e.label
        and e.label.success
        and not e.label.program_error
        and (seeds is None or e.seed in seeds)
    ]
    model = NominalModel.fit(
        succ, alpha=a.alpha, skip_failed=not a.no_skip_failed, in_call=not a.no_in_call
    )
    model.save(Path(a.out))
    print(
        f"fitted {len(model.keys)} call keys on {len(model.meta['fit_runs'])} runs, "
        f"threshold {model.threshold:.2f}, in-call threshold {model.step_threshold:.2f} from "
        f"{len(model.meta['cal_runs'])} calibration runs (alpha {a.alpha}) -> {a.out}"
    )


def cmd_monitor(a: argparse.Namespace) -> None:
    model = NominalModel.load(Path(a.model)) if a.model else None
    assertions = load_assertions(Path(a.assertions)) if a.assertions else None
    judge = (
        get_judge(a.judge, token_budget=a.token_budget, dotenv=Path(a.dotenv) if a.dotenv else None)
        if a.judge != "mock"
        else (get_judge("mock"))
    )
    for run in a.run_dirs:
        ep = load_run(Path(run))
        alarms = Monitor(
            build_layers(a.layers, model, assertions), model.skip_failed if model else False
        ).replay(ep)
        d = decide(alarms)
        verdict = judge.judge(ep, alarms)
        print(f"\n== {ep.id} (seed {ep.seed}, program {ep.program_sha})")
        for al in alarms:
            print(f"  t={al.t:7.2f}  [{al.layer} {al.severity:4}] {al.check}: {al.message}")
        fi = d["first_intervention"]
        print(
            f"  decision: {d['strongest']}"
            + (f", first at t={fi['t']} ({fi['action']})" if fi else "")
        )
        print(f"  judge ({verdict.source}): success={verdict.success} {verdict.explanation}")
        if a.records_out and needs_triage(d, verdict):
            p = write_record(failure_record(ep, alarms, d, verdict), Path(a.records_out))
            print(f"  failure record -> {p}")


def cmd_evaluate(a: argparse.Namespace) -> None:
    cfg = EvalConfig(
        test_seeds=_ints(a.test_seeds),
        alpha=a.alpha,
        min_successes=a.min_successes,
        skip_failed=not a.no_skip_failed,
        in_call=not a.no_in_call,
        hold_l2_on_failed_call=a.hold_l2_on_failed_call,
    )
    judge = (
        get_judge(a.judge, token_budget=a.token_budget, dotenv=Path(a.dotenv) if a.dotenv else None)
        if a.judge != "mock"
        else None
    )
    programs = [p for p in a.programs.split(",") if p] if a.programs else None
    report = evaluate(Path(a.runs), Path(a.out), cfg, programs, judge)
    print((Path(a.out) / "summary.md").read_text(encoding="utf-8"))
    print(f"report -> {Path(a.out) / 'report.json'} ({len(report['programs'])} programs)")


def cmd_score(a: argparse.Namespace) -> None:
    from skillwatch.evaluate import score

    judge = (
        get_judge(a.judge, token_budget=a.token_budget, dotenv=Path(a.dotenv) if a.dotenv else None)
        if a.judge != "mock"
        else None
    )
    model = NominalModel.load(Path(a.model))
    score(
        Path(a.runs),
        model,
        Path(a.out),
        judge=judge,
        allow_other_program=a.allow_other_program,
        seeds=_ints(a.seeds) or None,
        configs=tuple(c for c in a.configs.split(",") if c),
        hold_l2_on_failed_call=a.hold_l2_on_failed_call,
        cameras=tuple(c for c in a.cameras.split(",") if c),
        l2_action=a.l2_action or None,
        vision_latency_s=a.vision_latency_s,
    )
    print((Path(a.out) / "score.md").read_text(encoding="utf-8"))


def cmd_vision_extract(a: argparse.Namespace) -> None:
    import time

    from skillwatch.adapters import find_runs as find
    from skillwatch.vision import Sam3Client, extract_run

    client = Sam3Client(a.url)
    cams = [c for c in a.cameras.split(",") if c] or None
    roots = {Path(r).resolve() for r in find(Path(a.runs))}
    # collector layout: the monitor folder sits a few levels above the ASPIRE run folder
    mons = sorted({p for r in roots for p in [r, *list(r.parents)[:6]] if (p / "monitor").is_dir()})
    for m in mons:
        t0 = time.time()
        out = extract_run(m, client, cams, force=a.force, stride=a.stride)
        print(f"{m}: {out} ({time.time() - t0:.0f} s)", flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="skillwatch", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("runs", help="list programs found under a runs folder")
    r.add_argument("--runs", required=True)
    r.add_argument("--top", type=int, default=15)
    r.set_defaults(fn=cmd_runs)

    f = sub.add_parser("fit", help="fit the nominal envelope (L1 timeouts + L2) for one program")
    f.add_argument("--runs", required=True, help="run root(s), comma-separated")
    f.add_argument("--program", required=True, help="program sha (see `runs`)")
    f.add_argument("--seeds", default="", help="seeds to fit on, e.g. 0-29 or 51,53 (default all)")
    f.add_argument("--alpha", type=float, default=0.05, help="target false-alarm rate")
    f.add_argument(
        "--no-skip-failed",
        action="store_true",
        help="v1 behaviour: score failed calls and let them advance the call counter",
    )
    f.add_argument("--no-in-call", action="store_true", help="no per-step gripper check")
    f.add_argument("--out", required=True)
    f.set_defaults(fn=cmd_fit)

    m = sub.add_parser("monitor", help="replay run folders through the monitor")
    m.add_argument("run_dirs", nargs="+")
    m.add_argument("--model", help="nominal model json from `fit`")
    m.add_argument("--layers", default="L0+L1+L2")
    m.add_argument("--assertions", help="json list of assertions or ANTS constraints")
    m.add_argument("--judge", default="mock", help="mock | muse-spark")
    m.add_argument("--token-budget", type=int, default=20_000)
    m.add_argument("--dotenv", help="file with META_API_KEY=..., e.g. ../.env")
    m.add_argument("--records-out", help="write failure records here")
    m.set_defaults(fn=cmd_monitor)

    e = sub.add_parser("evaluate", help="fit on dev seeds, measure on test seeds")
    e.add_argument("--runs", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--programs", default="", help="comma list of program shas (default: all)")
    e.add_argument("--test-seeds", default="52,54,56,58")
    e.add_argument("--alpha", type=float, default=0.05)
    e.add_argument("--min-successes", type=int, default=20)
    e.add_argument("--no-skip-failed", action="store_true", help="v1 key and scoring rule")
    e.add_argument("--no-in-call", action="store_true", help="no per-step gripper check")
    e.add_argument(
        "--hold-l2-on-failed-call",
        action="store_true",
        help="alarm policy: log an L2 alarm on a call that itself failed (v1+hold variant)",
    )
    e.add_argument("--judge", default="mock", help="mock | muse-spark (spends tokens)")
    e.add_argument("--token-budget", type=int, default=20_000)
    e.add_argument("--dotenv")
    e.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("score", help="apply one fitted model to labelled runs (no fitting)")
    s.add_argument("--runs", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--seeds", default="", help="only score these seeds, e.g. 30-59 (default all)")
    s.add_argument(
        "--configs",
        default="L0,L1,L2,L0+L1+L2",
        help="layer sets to score; drop L0 for a robot without configured safety limits",
    )
    s.add_argument(
        "--hold-l2-on-failed-call",
        action="store_true",
        help="alarm policy: log an L2 alarm on a call that itself failed (v1+hold variant)",
    )
    s.add_argument("--judge", default="mock", help="mock | muse-spark (spends tokens)")
    s.add_argument("--token-budget", type=int, default=20_000)
    s.add_argument("--dotenv")
    s.add_argument(
        "--allow-other-program",
        action="store_true",
        help="score runs of another program version with this model (a deployment-shift test)",
    )
    s.add_argument("--cameras", default="", help="monitor cameras for the V layer, comma list")
    s.add_argument("--l2-action", default="", help="override the action of L2 alarms, e.g. log")
    s.add_argument("--vision-latency-s", type=float, default=1.0, help="perception delay")
    s.set_defaults(fn=cmd_score)

    v = sub.add_parser("vision-extract", help="segment monitor-camera frames (needs SAM 3)")
    v.add_argument("--runs", required=True)
    v.add_argument(
        "--cameras", default="agentview,robot0_eye_in_hand,robot0_robotview,sideview,overhead"
    )
    v.add_argument("--stride", type=int, default=2, help="use every n-th recorded frame")
    v.add_argument("--url", default="http://127.0.0.1:8124", help="the monitor's SAM 3 service")
    v.add_argument("--force", action="store_true")
    v.set_defaults(fn=cmd_vision_extract)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
