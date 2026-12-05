"""skillwatch runtime monitor for G1 skills (code program or SmolVLA), fit and live use.

A G1 skill run becomes a skillwatch episode: steps at 10 Hz with the TCP position, right-arm
joint positions and velocities, and a tactile-style gripper channel (1.0 while the hand holds the
bowl, i.e. the grasp-assist state); calls are cut at the hand's close / open commands
(move_to_pose -> close_gripper -> move_to_pose -> open_gripper -> move_to_pose), so code and VLA
runs share one call structure. skillwatch (sibling package, numpy only) is imported read-only.

    # fit an envelope on nominal successful runs of one policy (calibration seeds 2000+)
    MUJOCO_GL=egl uv run python -m graft.monitor fit --policy code \
        --seeds 2000-2039 --alpha 0.1 --out data/g1_monitor/code
    # score it on held-out nominal runs and injected failures
    MUJOCO_GL=egl uv run python -m graft.monitor score --policy code \
        --model data/g1_monitor/code/model.json --seeds 3000-3029 --out data/g1_monitor/code_score
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from graft import experts as E
from graft import sim as S
from graft.paths import SKILLWATCH

if SKILLWATCH:  # optional package, not on PyPI: point GRAFT_SKILLWATCH at its src folder
    sys.path.insert(0, SKILLWATCH)
try:
    from skillwatch.envelope import EnvelopeLayer, NominalModel
    from skillwatch.monitor import Monitor
    from skillwatch.trace import Call, Episode, Label, Step, call_keys
except ImportError as exc:  # trees without a monitor never import this module
    raise ImportError(
        "the runtime monitor needs the skillwatch package: set GRAFT_SKILLWATCH to its src "
        "folder, or run trees without a monitor model"
    ) from exc

DT = 1.0 / S.CTRL_HZ
ANCHOR_STEPS = 5


class Segmenter:
    """Cuts a stream of (closure command) into skillwatch calls, live."""

    def __init__(self):
        self.calls: list[Call] = []
        self.cur: tuple[str, float] | None = None
        self.closed = False
        self.anchor_left = 0

    def update(self, t: float, closure_cmd: float) -> tuple[Call | None, tuple[str, float] | None]:
        """Returns (call that just ended or None, call that just started (tool, t) or None).
        Boundaries sit halfway between steps (t - DT/2), so the step where the hand command changes
        always belongs to the new call (grasp step -> close_gripper, release step -> open_gripper)
        and never depends on float rounding."""
        t = round(t - DT / 2, 4)
        ended, started = None, None
        want_closed = closure_cmd >= 0.5
        if self.cur is None:
            self.cur = ("move_to_pose", t)
            started = self.cur
        elif want_closed != self.closed:
            ended = self._end(t)
            self.closed = want_closed
            self.cur = ("close_gripper" if want_closed else "open_gripper", t)
            self.anchor_left = ANCHOR_STEPS
            started = self.cur
        elif self.cur[0] != "move_to_pose":
            self.anchor_left -= 1
            if self.anchor_left <= 0:
                ended = self._end(t)
                self.cur = ("move_to_pose", t)
                started = self.cur
        return ended, started

    def _end(self, t: float) -> Call:
        tool, t0 = self.cur
        c = Call(len(self.calls), tool, t0, t, True)
        self.calls.append(c)
        return c

    def finish(self, t: float) -> Call | None:
        return self._end(t) if self.cur is not None else None


def make_step(station: S.Station, t: float) -> Step:
    d = station.data
    return Step(
        t=round(t, 4),
        ee_pos=tuple(float(v) for v in station.tcp_pose()[0]),
        ee_quat=(),
        gripper=1.0 if station.grasped else 0.0,
        q=tuple(float(v) for v in d.qpos[station.arm_q]),
        qd=tuple(float(v) for v in d.qvel[station.arm_v]),
    )


class LiveMonitor:
    """Live skillwatch L2 envelope on a running G1 skill; step() returns the first alarm."""

    def __init__(self, model_path: str | Path):
        self.model = NominalModel.load(Path(model_path))
        self.mon = Monitor([EnvelopeLayer(self.model)], skip_failed=self.model.skip_failed)
        self.seg, self.t = Segmenter(), 0.0

    def start(self, task: str) -> None:
        self.mon.start(task)
        self.seg, self.t = Segmenter(), 0.0

    def _key(self) -> str:
        pending = self.seg.calls + [
            Call(len(self.seg.calls), self.seg.cur[0], self.seg.cur[1], None, True)
        ]
        return call_keys(pending, self.model.skip_failed)[-1]

    def step(self, station: S.Station, info) -> dict | None:
        """Boundaries come before the step (they sit at t - DT/2), matching skillwatch's replay."""
        self.t += DT
        alarms = []
        ended, started = self.seg.update(self.t, station.closure)
        if ended is not None:  # boundary at t - DT/2: before this step, as in replay
            key = call_keys(self.seg.calls, self.model.skip_failed)[-1]
            alarms += self.mon.call_end(ended, key)
        if started is not None:
            alarms += self.mon.call_start(
                Call(len(self.seg.calls), started[0], started[1], None, True), self._key()
            )
        alarms += self.mon.step(make_step(station, self.t))
        if alarms:
            a = alarms[0].to_dict()
            return {
                "layer": a["layer"],
                "check": a["check"],
                "message": a["message"],
                "key": a["key"],
                "t_skill_s": round(self.t, 1),
            }
        return None


def record_episode(
    policy: str, seed: int, disturb: dict | None = None, vla=None
) -> tuple[Episode, dict]:
    """Run one skill execution and return it as a skillwatch Episode (+ the result)."""
    st = S.Station(S.Layout.sample(np.random.default_rng(seed)), render=policy == "vla")
    seg, steps, t = Segmenter(), [], 0.0
    gen = E.CodePolicy(st).actions() if policy == "code" else None
    if vla is not None:
        vla.reset()
    events = []
    for k in range(300):
        if policy == "code":
            try:
                a, _ = next(gen)
            except StopIteration:
                break
        else:
            a = vla.act(st)
        if disturb and k == disturb["at"]:
            if disturb["type"] == "slip" and st.grasped:
                st.release()
                st.grasp_blocked = True
                events.append((k, "slip"))
            elif disturb["type"] == "bump":
                adr = st.model.jnt_qposadr[st.model.body("bowl").jntadr[0]]
                st.data.qpos[adr : adr + 2] += np.array(disturb.get("dxy", [0.05, 0.04]))
                events.append((k, "bump"))
        info = st.step(a)
        t += DT
        seg.update(t, st.closure)
        steps.append(make_step(st, t))
        events += [(k, e) for e in info.events]
        if policy == "vla" and st.success()["success"] and k > 40:
            break
    seg.finish(t)
    if st.renderer is not None:  # free the GPU render context (VLA runs loop in one process)
        st.renderer.close()
    res = st.success()
    ep = Episode(
        id=f"g1_{policy}_{seed}_{disturb['type'] if disturb else 'nominal'}",
        steps=steps,
        calls=seg.calls,
        task="bowl to plate",
        program_sha=f"g1_{policy}",
        seed=seed,
        result=res,
        label=Label(bool(res["success"])),
    )
    return ep, {"events": events, **res}


def write_native(ep: Episode, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    d = {
        "schema": "skillwatch.episode/v1",
        "id": ep.id,
        "task": ep.task,
        "program_sha": ep.program_sha,
        "seed": ep.seed,
        "result": ep.result,
        "label": {"success": ep.label.success},
        "steps": [
            {
                "t": s.t,
                "ee_pos": list(s.ee_pos),
                "gripper": s.gripper,
                "q": list(s.q),
                "qd": list(s.qd),
            }
            for s in ep.steps
        ],
        "calls": [
            {"index": c.index, "tool": c.tool, "t_start": c.t_start, "t_end": c.t_end, "ok": c.ok}
            for c in ep.calls
        ],
    }
    (folder / "episode.json").write_text(json.dumps(d), encoding="utf-8")


def read_native(folder: Path) -> Episode:
    """Inverse of write_native: load a recorded run (lets a refit reuse earlier recordings)."""
    d = json.loads((Path(folder) / "episode.json").read_text(encoding="utf-8"))
    return Episode(
        id=d["id"],
        steps=[
            Step(
                t=s["t"],
                ee_pos=tuple(s["ee_pos"]),
                ee_quat=(),
                gripper=s["gripper"],
                q=tuple(s["q"]),
                qd=tuple(s["qd"]),
            )
            for s in d["steps"]
        ],
        calls=[Call(c["index"], c["tool"], c["t_start"], c["t_end"], c["ok"]) for c in d["calls"]],
        task=d.get("task"),
        program_sha=d.get("program_sha"),
        seed=d.get("seed"),
        result=d.get("result") or {},
        label=Label(bool(d["label"]["success"])),
    )


def score_jobs(seeds: list[int]) -> list[tuple]:
    """(seed, kind, slip step, bump step, bump dxy) for every scored run; fixed rng, so the report
    can recompute where each bump moved the bowl."""
    rng = np.random.default_rng(7)
    jobs = []
    for s in seeds:
        for kind in ("nominal", "slip", "bump"):
            jobs.append(
                (
                    s,
                    kind,
                    int(rng.integers(24, 36)),
                    int(rng.integers(3, 10)),
                    [float(rng.uniform(0.03, 0.06)), float(rng.uniform(-0.05, 0.05))],
                )
            )
    return jobs


def score_one(job: tuple, model_path: str, policy: str, vla=None) -> dict:
    s, kind, slip_at, bump_at, dxy = job
    dis = None
    if kind == "slip":
        dis = {"type": "slip", "at": slip_at}
    elif kind == "bump":
        dis = {"type": "bump", "at": bump_at, "dxy": dxy}
    ep, res = record_episode(policy, s, dis, vla=vla)
    mon = LiveMonitor(model_path)
    alarms = mon.mon.replay(ep)
    first = min((a.t for a in alarms), default=None)
    return {
        "seed": s,
        "kind": kind,
        "success": res["success"],
        "alarm": bool(alarms),
        "first_alarm_s": first,
        "disturb_s": None if dis is None else (dis["at"] + 1) * DT,
        "checks": sorted({a.check for a in alarms}),
        "events": res["events"],
    }


def main() -> None:
    from graft.collect import parse_range

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["fit", "score"])
    ap.add_argument("--policy", choices=["code", "vla"], default="code")
    ap.add_argument("--vla", default=None)
    ap.add_argument("--seeds", default="2000-2039")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("data/g1_monitor/code"))
    ap.add_argument(
        "--min-samples", type=int, default=5, help="fit: drop call keys seen in fewer runs"
    )
    ap.add_argument(
        "--reuse", type=Path, nargs="*", default=[], help="fit: also use runs/ of earlier fits"
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    vla = None
    if args.policy == "vla":
        from graft.vla import VLAPolicy

        vla = VLAPolicy(args.vla)
    seeds = parse_range(args.seeds)
    if args.cmd == "fit":
        eps = []
        if vla is None:  # code policy: record in parallel
            import multiprocessing as mp

            with mp.get_context("spawn").Pool(args.workers) as pool:
                results = pool.starmap(record_episode, [("code", s) for s in seeds])
        else:
            results = [record_episode(args.policy, s, vla=vla) for s in seeds]
        for ep, res in results:
            write_native(ep, args.out / "runs" / ep.id)
            eps.append(ep)
            print(ep.id, res["success"], flush=True)
        for prev in args.reuse:
            for run in sorted((prev / "runs").glob("*/episode.json")):
                eps.append(read_native(run.parent))
        ok = [e for e in eps if e.label.success]
        model = NominalModel.fit(ok, alpha=args.alpha, min_samples=args.min_samples)
        model.save(args.out / "model.json")
        info = {
            "policy": args.policy,
            "seeds": args.seeds,
            "runs": len(eps),
            "successes": len(ok),
            "alpha": args.alpha,
            "min_samples": args.min_samples,
            "reused": [str(r) for r in args.reuse],
            "threshold": model.threshold,
            "step_threshold": model.step_threshold,
            "keys": sorted(model.keys),
        }
        (args.out / "fit.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        print(json.dumps(info))
        return
    jobs = score_jobs(seeds)
    if vla is None:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(args.workers) as pool:
            rows = pool.starmap(score_one, [(j, str(args.model), "code") for j in jobs])
    else:
        rows = [score_one(j, str(args.model), "vla", vla) for j in jobs]
    for r in rows:
        print(
            r["seed"],
            r["kind"],
            "success",
            r["success"],
            "alarm",
            r["alarm"],
            "at",
            r["first_alarm_s"],
            "dist",
            r["disturb_s"],
            flush=True,
        )
    (args.out / "score.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    fails = [r for r in rows if not r["success"]]
    oks = [r for r in rows if r["success"]]
    summary = {
        "policy": args.policy,
        "model": str(args.model),
        "runs": len(rows),
        "failures": len(fails),
        "caught": sum(r["alarm"] for r in fails),
        "successes": len(oks),
        "false_alarms": sum(r["alarm"] for r in oks),
        "by_kind": {
            k: {
                "runs": sum(r["kind"] == k for r in rows),
                "failures": sum(r["kind"] == k and not r["success"] for r in rows),
                "alarms": sum(r["kind"] == k and r["alarm"] for r in rows),
            }
            for k in ("nominal", "slip", "bump")
        },
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
