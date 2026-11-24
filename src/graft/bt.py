"""Behavior tree for the G1 humanoid cell: policies as skill blocks, recovery, escalation.

Runtime: py_trees (pure Python, deterministic ticks). One BT tick = 0.1 s of robot time. Every
leaf is a skill block with the same contract (start, tick until SUCCESS / FAILURE), whatever is
inside: the deterministic walker, the code policy, a SmolVLA policy, the twin, a recovery.

    Sequence "deliver"
    ├─ WalkTo station
    ├─ Fallback "bowl on plate"
    │   ├─ Sequence "main"      : Skill(main policy, monitored) -> Check(bowl on plate)
    │   ├─ Sequence "recover N" : BuildTwin -> Recovery(strategy N) -> Check  (one per strategy)
    │   └─ AskHuman (escalate, FAILURE)
    └─ WalkTo dock

Check uses the camera twin (perceived state), not simulator truth; truth is only logged for
evaluation. The tree exports to BehaviorTree.CPP v4 XML (opens in Groot2) and logs every tick
(node statuses, active leaf, events) for the run viewer.

    MUJOCO_GL=egl sims/.venv-lerobot/bin/python -m tools.g1.bt --main code --recovery twin_code \
        --disturb slip@30 --seed 1003 --out data/g1_bt/code_slip
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import imageio
import mujoco
import numpy as np
import py_trees
from py_trees.common import Status
from tools.g1 import experts as E
from tools.g1 import sim as S
from tools.g1 import twin as T

CHECK_MAX_M = 0.03  # perceived distance accepted as done (twin bias up to ~1 cm at the plate edge)
CLEAR_TCP = np.array([0.16, -0.36, 0.10])  # arm out of the head camera's view of the table


@dataclass
class Ctx:
    station: S.Station
    out: Path
    vla_path: str | None = None
    vla: object | None = None
    vla_recovery_path: str | None = None  # a SmolVLA fine-tuned on recovery episodes
    vlas: dict = field(default_factory=dict)
    monitor: object | None = None
    disturb: dict | None = None
    render: bool = True
    frames: list = field(default_factory=list)
    head_frames: list = field(default_factory=list)
    events: list = field(default_factory=list)
    twin: T.TwinState | None = None
    twin_count: int = 0
    memory: dict = field(default_factory=dict)  # static objects from the survey (twin memory)
    step: int = 0
    renderer: mujoco.Renderer | None = None
    size: tuple[int, int] = (480, 640)  # overview video (height, width)

    def get_vla(self, which: str = "main"):
        path = self.vla_path if which == "main" else self.vla_recovery_path
        if path not in self.vlas:
            from tools.g1.vla import VLAPolicy

            self.vlas[path] = VLAPolicy(path)
        return self.vlas[path]

    def log(self, kind: str, **kw) -> None:
        self.events.append({"t": round(self.step / S.CTRL_HZ, 1), "kind": kind, **kw})

    def frame(self) -> None:
        self.step += 1
        if not self.render:
            return
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.station.model, *self.size)
        st = self.station
        cam = mujoco.MjvCamera()
        p = st.data.body("pelvis").xpos
        cam.lookat[:] = [0.6 * p[0] + 0.15, 0.6 * p[1] - 0.05, 0.78]
        cam.distance, cam.azimuth, cam.elevation = (
            2.0 + 0.5 * min(1.0, abs(p[0]) + abs(p[1])),
            215,
            -24,
        )
        self.renderer.update_scene(st.data, camera=cam, scene_option=S.SHOW_VIEW)
        self.frames.append(self.renderer.render().copy())
        if st.renderer is not None and self.step % 2 == 0:
            self.head_frames.append(st.images()["head"])


class GenLeaf(py_trees.behaviour.Behaviour):
    """A skill block driven by a generator: each tick advances it by one 0.1 s step."""

    kind = "skill"

    def __init__(self, name: str, ctx: Ctx):
        super().__init__(name)
        self.ctx, self.gen, self.result = ctx, None, None

    def run(self):  # override: yield per step, set self.result = True / False
        raise NotImplementedError

    def initialise(self) -> None:
        self.result = None
        self.gen = self.run()
        self.ctx.log("start", node=self.name)

    def update(self) -> Status:
        try:
            next(self.gen)
            self.ctx.frame()
            return Status.RUNNING
        except StopIteration:
            ok = bool(self.result)
            self.ctx.log("end", node=self.name, ok=ok)
            return Status.SUCCESS if ok else Status.FAILURE


class WalkTo(GenLeaf):
    kind = "walk"

    def __init__(self, name, ctx, start, goal):
        super().__init__(name, ctx)
        self.start, self.goal = start, goal

    def run(self):
        for _ in S.walk(self.ctx.station, self.start, self.goal):
            yield
        p = self.ctx.station.data.body("pelvis").xpos
        self.result = math.dist(p[:2], self.goal[:2]) < 0.05
        if (
            self.goal == (0.0, 0.0, 0.0) and self.result
        ):  # arrived: survey the cell for the twin memory
            st = self.ctx.station
            q_arm = st.q_target[st.arm_q].copy()
            for _ in arm_to(st, CLEAR_TCP, 0.0, steps=10):
                self.ctx.frame()
            state = perceive(self.ctx, "survey")
            self.ctx.memory = {"plate": state.objects["plate"], "bowl_start": state.objects["bowl"]}
            for _ in arm_to(st, S.HOME_TCP, 0.0, steps=10):
                self.ctx.frame()
            del q_arm


def arm_to(station: S.Station, tcp: np.ndarray, closure: float, steps: int = 12):
    """Move the TCP in a straight line to `tcp` in the resting orientation (fingers down, or grip
    D's at the bowl workstation with grip D), yielding per step; a large turn is planned in joint
    space."""
    for p, R in station.turn_first(station.rest_rot, tcp):
        station.step(np.concatenate([p, S.rot6d(R), [closure]]))
        yield
    start = station.tcp_pose()[0]
    for k in range(1, steps + 1):
        p = start + (tcp - start) * float(E.smoothstep(k / steps))
        station.step(np.concatenate([p, S.rot6d(station.rest_rot), [closure]]))
        yield


def perceive(ctx: Ctx, tag: str) -> T.TwinState:
    state, extra = T.estimate(ctx.station, noise=True)
    mem = ctx.memory.get("plate")
    plate = state.objects["plate"]
    if mem is not None and plate.points >= 0.8 * mem.points:  # seen unoccluded: refresh the memory
        moved = math.dist(plate.xy, mem.xy)
        ctx.memory["plate"] = plate
        if moved > 0.02:
            ctx.log("twin_memory_update", object="plate", moved_m=round(moved, 3))
    ctx.twin_count += 1
    snap = ctx.out / f"twin_{ctx.twin_count:02d}_{tag}"
    snap.mkdir(parents=True, exist_ok=True)
    cap = extra["capture"]
    imageio.imwrite(snap / "rgb.png", cap["rgb"])
    dep = (np.clip((cap["depth"] - 0.3) / 0.9, 0, 1) * 255).astype(np.uint8)
    imageio.imwrite(snap / "depth.png", dep)
    clouds = {k: np.round(v, 4).tolist() for k, v in extra["clouds"].items()}
    truth = {k: np.round(v, 4).tolist() for k, v in ctx.station.objects().items()}
    (snap / "twin.json").write_text(
        json.dumps({"state": state.to_json(), "truth_eval_only": truth, "clouds": clouds}),
        encoding="utf-8",
    )
    ctx.log(
        "twin",
        tag=tag,
        snapshot=snap.name,
        objects={
            k: {
                "xy": [round(x, 3) for x in v.xy],
                "err_m": v.error_m,
                "lifted": v.lifted,
                "tipped": v.tipped,
            }
            for k, v in state.objects.items()
        },
    )
    return state


class Check(GenLeaf):
    """Bowl on plate? Arm out of view, camera twin, compare estimated centres."""

    kind = "condition"

    def run(self):
        st = self.ctx.station
        yield from arm_to(st, CLEAR_TCP, 0.0, steps=10)
        state = perceive(self.ctx, "check")
        self.ctx.twin = state
        b, p = state.objects["bowl"], state.objects["plate"]
        mem = self.ctx.memory.get("plate")
        if (
            mem is not None and p.points < 0.8 * mem.points
        ):  # plate partly hidden: use the twin memory
            self.ctx.log(
                "twin_memory", object="plate", visible_points=p.points, survey_points=mem.points
            )
            p = mem
        d = math.dist(b.xy, p.xy) if b.points >= 30 and p.points >= 30 else float("inf")
        # conservative: margin for the twin's ~1-2 cm error (truth threshold is 4.5 cm), and a bowl
        # resting on the plate rim reads as lifted; a false 'done' is worse than a retry
        self.result = d < CHECK_MAX_M and not b.tipped and not b.lifted
        self.ctx.log("check", perceived_dist_m=round(d, 4), truth=st.success())


class RunPolicy(GenLeaf):
    """A manipulation policy as a skill block: code program or SmolVLA, optional monitor."""

    def __init__(self, name, ctx, policy: str, max_steps: int = 260, from_twin: bool = False):
        super().__init__(name, ctx)
        self.policy, self.max_steps, self.from_twin = policy, max_steps, from_twin
        self.kind = policy

    def inject(self, t: int) -> None:
        dis = self.ctx.disturb
        if not dis or dis.get("done") or self.name != dis.get("node", self.name):
            return
        st = self.ctx.station
        if dis["type"] == "slip" and st.grasped and t >= dis["at"]:
            st.release()  # grasp lost mid-carry: the bowl drops
            st.grasp_blocked = True
            dis["done"] = True
            self.ctx.log("disturbance", type="slip", step=t)
        elif dis["type"] == "bump" and t == dis["at"]:
            jid = st.model.body("bowl").jntadr[0]
            adr = st.model.jnt_qposadr[jid]
            st.data.qpos[adr : adr + 2] += np.array(dis.get("dxy", [0.05, 0.04]))
            dis["done"] = True
            self.ctx.log("disturbance", type="bump", step=t, dxy=dis.get("dxy", [0.05, 0.04]))

    def actions(self):
        st = self.ctx.station
        if self.policy == "code":
            # programs use camera estimates, never simulator truth: the latest twin (recoveries),
            # the arrival survey for the main skill; heights come from the known table height
            table_z = S.TABLE_H - st.base[2]
            src = self.ctx.twin.objects if self.from_twin and self.ctx.twin is not None else None
            if src is None and self.ctx.memory:
                src = {"bowl": self.ctx.memory["bowl_start"], "plate": self.ctx.memory["plate"]}
            objects = None
            if src is not None:
                objects = {
                    "bowl": np.array([*src["bowl"].xy, table_z - 0.002]),
                    "plate": np.array([*src["plate"].xy, table_z + 0.002]),
                }
            self.ctx.log(
                "perception",
                node=self.name,
                source="twin"
                if self.from_twin
                else "survey"
                if objects is not None
                else "sim truth",
            )
            if objects is not None and not all(np.isfinite(v).all() for v in objects.values()):
                self.ctx.log(
                    "perception_failed",
                    node=self.name,
                    reason="object not visible to the head camera",
                )
                self.perception_failed = True
                return
            pol = E.CodePolicy(st, objects=objects)
            for a, _ in pol.actions():
                yield a
        else:
            vla = self.ctx.get_vla("recovery" if self.policy == "vla_recovery" else "main")
            vla.reset()
            # the VLA has no "done" signal: stop 2 s after it lets go of the bowl, unless it grasps
            # again in that time (it may retry after a slip), or at max_steps
            released_at, was_holding = None, False
            for t in range(self.max_steps):
                yield vla.act(st)
                if was_holding and not st.grasped:
                    released_at = t
                elif st.grasped:
                    released_at = None
                was_holding = st.grasped
                if released_at is not None and t - released_at > 20:
                    return

    def run(self):
        st = self.ctx.station
        # the monitor is fitted on the main skill's nominal runs (start at home): watch that node
        mon = self.ctx.monitor if self.name in ("code policy", "vla policy") else None
        if mon is not None:
            mon.start(self.name)
        for t, a in enumerate(self.actions()):
            self.inject(t)
            info = st.step(a)
            for e in info.events:
                self.ctx.log(e, node=self.name)
            if mon is not None:
                alarm = mon.step(st, info)
                if alarm:
                    self.ctx.log("monitor_alarm", node=self.name, **alarm)
                    self.result = False
                    return
            yield
        # finished; the Check node decides if the task is done (unless nothing could be planned)
        self.result = not getattr(self, "perception_failed", False)


class BuildTwin(GenLeaf):
    kind = "twin"

    def run(self):
        st = self.ctx.station
        yield from arm_to(
            st, st.tcp_pose()[0] + np.array([0, 0, 0.06]), 0.0, steps=5
        )  # open, lift away
        yield from arm_to(st, CLEAR_TCP, 0.0, steps=10)
        self.ctx.twin = perceive(self.ctx, "recover")
        mem = self.ctx.memory.get("plate")
        if mem is not None and self.ctx.twin.objects["plate"].points < 0.8 * mem.points:
            self.ctx.twin.objects["plate"] = mem
            self.ctx.log("twin_memory", object="plate")
        b = self.ctx.twin.objects["bowl"]
        self.result = b.points >= 30 and not math.isnan(b.xy[0])


class TwinCodeRecovery(GenLeaf):
    """New code from the twin: plan the code program on the twin's object poses, check it in a
    twin simulation first, then run it on the robot."""

    kind = "recovery_code"

    def run(self):
        tw = self.ctx.twin
        if tw is None or tw.objects["bowl"].tipped:
            self.ctx.log("recovery_skip", node=self.name, reason="no twin or bowl tipped")
            self.result = False
            return
        sim_twin = T.build_twin(tw)
        for a, _ in E.CodePolicy(sim_twin).actions():
            sim_twin.step(a)
        verdict = sim_twin.success()
        self.ctx.log("twin_rehearsal", node=self.name, **verdict)
        if not verdict["success"]:
            self.result = False
            return
        inner = RunPolicy("recovery program", self.ctx, "code", from_twin=True)
        gen = inner.run()
        for _ in gen:
            yield
        self.result = inner.result


class ResetRetry(GenLeaf):
    """Move the arm to the canonical start pose (where the skill's training episodes began) and
    roll the skill out again from there."""

    kind = "recovery_reset"

    def __init__(self, name, ctx, policy):
        super().__init__(name, ctx)
        self.policy = policy

    def run(self):
        st = self.ctx.station
        if (
            self.policy == "code"
        ):  # a program needs fresh object poses: look first (arm out of view)
            yield from arm_to(st, st.tcp_pose()[0] + np.array([0, 0, 0.06]), 0.0, steps=5)
            yield from arm_to(st, CLEAR_TCP, 0.0, steps=10)
            self.ctx.twin = perceive(self.ctx, "reset")
        yield from arm_to(st, S.HOME_TCP, 0.0, steps=12)
        inner = RunPolicy(
            f"{self.policy} from home", self.ctx, self.policy, from_twin=self.policy == "code"
        )
        for _ in inner.run():
            yield
        self.result = inner.result


class AskHuman(GenLeaf):
    kind = "escalate"

    def run(self):
        self.ctx.log(
            "escalate", reason="all recoveries failed; a person is asked (typed answer or one demo)"
        )
        yield
        self.result = False


def build_tree(ctx: Ctx, main: str, recoveries: list[str]) -> py_trees.composites.Sequence:
    deliver = py_trees.composites.Sequence("deliver", memory=True)
    task = py_trees.composites.Selector("bowl on plate", memory=True)
    main_seq = py_trees.composites.Sequence("main", memory=True)
    main_seq.add_children([RunPolicy(f"{main} policy", ctx, main), Check("check", ctx)])
    task.add_child(main_seq)
    for i, rec in enumerate(recoveries, 1):
        seq = py_trees.composites.Sequence(f"recover {i}: {rec}", memory=True)
        if rec == "twin_code":
            seq.add_children(
                [
                    BuildTwin(f"build twin {i}", ctx),
                    TwinCodeRecovery("program from twin", ctx),
                    Check(f"check {i}", ctx),
                ]
            )
        elif rec == "vla_recovery":  # a VLA trained on post-failure episodes, run from where it is
            seq.add_children(
                [RunPolicy("recovery VLA", ctx, "vla_recovery"), Check(f"check {i}", ctx)]
            )
        elif rec.startswith("reset_"):
            seq.add_children(
                [ResetRetry(f"reset + {rec[6:]}", ctx, rec[6:]), Check(f"check {i}", ctx)]
            )
        seq_name = seq.name
        del seq_name
        task.add_child(seq)
    task.add_child(AskHuman("ask a person", ctx))
    deliver.add_children(
        [
            WalkTo("walk to station", ctx, S.DOCK, (0.0, 0.0, 0.0)),
            task,
            WalkTo("walk to dock", ctx, (0.0, 0.0, 0.0), S.DOCK),
        ]
    )
    return deliver


def tree_json(node) -> dict:
    return {
        "name": node.name,
        "type": type(node).__name__,
        "kind": getattr(node, "kind", ""),
        "children": [tree_json(c) for c in node.children],
    }


def to_btcpp_xml(root) -> str:
    """BehaviorTree.CPP v4 XML (Groot2 opens it); leaves become Action/Condition nodes."""
    models = {}

    def emit(n, ind):
        pad = "  " * ind
        if isinstance(n, py_trees.composites.Sequence):
            inner = "".join(emit(c, ind + 1) for c in n.children)
            return f'{pad}<Sequence name="{n.name}">\n{inner}{pad}</Sequence>\n'
        if isinstance(n, py_trees.composites.Selector):
            inner = "".join(emit(c, ind + 1) for c in n.children)
            return f'{pad}<Fallback name="{n.name}">\n{inner}{pad}</Fallback>\n'
        tag = "Condition" if getattr(n, "kind", "") == "condition" else "Action"
        nid = type(n).__name__
        attrs = ""
        if isinstance(n, RunPolicy):
            attrs = f' policy="{n.policy}"'
        if isinstance(n, ResetRetry):
            attrs = f' policy="{n.policy}"'
        models[nid] = (tag, [k for k in ("policy",) if k in attrs])
        return f'{pad}<{nid} name="{n.name}"{attrs}/>\n'

    body = emit(root, 2)
    tn = "".join(
        f'    <{tag} ID="{nid}">'
        + "".join(f'<input_port name="{p}"/>' for p in ports)
        + f"</{tag}>\n"
        for nid, (tag, ports) in models.items()
    )
    return (
        f'<?xml version="1.0"?>\n<root BTCPP_format="4" main_tree_to_execute="Deliver">\n'
        f'  <BehaviorTree ID="Deliver">\n{body}  </BehaviorTree>\n  <TreeNodesModel>\n{tn}'
        f"  </TreeNodesModel>\n</root>\n"
    )


def run(ctx: Ctx, root, max_ticks: int = 2500) -> dict:
    tree = py_trees.trees.BehaviourTree(root)
    nodes = list(root.iterate())
    timeline, last = [], {}
    t0 = time.time()
    for k in range(max_ticks):
        tree.tick()
        cur = {n.name: n.status.value for n in nodes}
        changed = {n: s for n, s in cur.items() if last.get(n) != s}
        tip = tree.tip()
        if changed:
            timeline.append(
                {
                    "tick": k,
                    "t": round(ctx.step / S.CTRL_HZ, 1),
                    "changed": changed,
                    "tip": tip.name if tip else None,
                }
            )
        last = cur
        if root.status in (Status.SUCCESS, Status.FAILURE):
            break
    return {
        "status": root.status.value,
        "ticks": k + 1,
        "robot_seconds": round(ctx.step / S.CTRL_HZ, 1),
        "wall_seconds": round(time.time() - t0, 1),
        "timeline": timeline,
        "truth_final": ctx.station.success(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--main", choices=["code", "vla"], default="code")
    ap.add_argument(
        "--recovery",
        default="twin_code,reset_code",
        help="comma list of twin_code | reset_code | reset_vla, tried in order",
    )
    ap.add_argument("--vla", default=None, help="SmolVLA checkpoint (pretrained_model dir)")
    ap.add_argument("--vla-recovery", default=None, help="recovery SmolVLA checkpoint")
    ap.add_argument(
        "--disturb", default="", help="slip@STEP (grasp lost) or bump@STEP (bowl pushed)"
    )
    ap.add_argument("--seed", type=int, default=1003, help="layout seed (held-out range 1000+)")
    ap.add_argument(
        "--monitor", default="", help="skillwatch model json for the monitored main skill"
    )
    ap.add_argument("--out", type=Path, default=Path("data/g1_bt/run"))
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--hd", action="store_true", help="1280 x 720 overview video")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    st = S.Station(S.Layout.sample(np.random.default_rng(args.seed)))
    disturb = None
    if args.disturb:
        kind, _, at = args.disturb.partition("@")
        disturb = {"type": kind, "at": int(at), "node": f"{args.main} policy"}
    ctx = Ctx(
        st,
        args.out,
        vla_path=args.vla,
        disturb=disturb,
        render=not args.no_video,
        size=(720, 1280) if args.hd else (480, 640),
        vla_recovery_path=args.vla_recovery,
    )
    if args.monitor:
        from tools.g1.monitor import LiveMonitor

        ctx.monitor = LiveMonitor(args.monitor)
    root = build_tree(ctx, args.main, [r for r in args.recovery.split(",") if r])
    (args.out / "tree.xml").write_text(to_btcpp_xml(root), encoding="utf-8")
    (args.out / "tree.json").write_text(json.dumps(tree_json(root), indent=1), encoding="utf-8")
    res = run(ctx, root)
    res.update(
        {
            "main": args.main,
            "recovery": args.recovery,
            "disturb": args.disturb,
            "seed": args.seed,
            "vla": args.vla,
            "monitor": args.monitor or None,
            "events": ctx.events,
            "simplifications": {
                "legs": "kinematic",
                "grasp": "assist (weld)",
                "perception": "twin from rendered RGB-D + sim masks (SAM 3 stand-in), D435 noise",
            },
        }
    )
    (args.out / "bt_log.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if ctx.frames:
        imageio.mimwrite(args.out / "run.mp4", ctx.frames, fps=S.CTRL_HZ * 2, macro_block_size=8)
    if ctx.head_frames:
        imageio.mimwrite(args.out / "head.mp4", ctx.head_frames, fps=S.CTRL_HZ, macro_block_size=8)
    print(
        json.dumps(
            {k: res[k] for k in ("status", "ticks", "robot_seconds", "wall_seconds", "truth_final")}
        )
    )
    for e in ctx.events:
        if e["kind"] not in ("start",):
            print(e)


if __name__ == "__main__":
    main()
