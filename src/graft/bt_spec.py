"""Build and run a G1 behavior tree from a studio JSON spec (format in src/graft/bt_catalog.py).

The leaves reuse the evaluated tree's pieces (src/graft/bt.py: RunPolicy, perceive, arm_to, the
twin rehearsal), so the catalog's deliver templates behave like the trees in the deployment
matrix. The studio server (src/graft/cell_studio.py) runs trees through `run_spec` with live hooks;
this CLI runs one headless:

    MUJOCO_GL=egl uv run python -m graft.bt_spec --template deliver_code \
        --disturb slip@30 --seed 1000 --out data/g1_studio/cli_code_slip

Replay a studio run headless (same tree, scene and faults):

    ... -m graft.bt_spec --spec RUN/spec.json --env RUN/env.json --out data/g1_studio/replay
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import imageio
import mujoco
import numpy as np
import py_trees
from py_trees.common import Status

from graft import bt as B
from graft import bt_catalog as C
from graft import experts as E
from graft import sim as S
from graft import tasks as K
from graft import twin as T

LOC_POSE = {**S.WORKSTATIONS, "dock": S.DOCK}
IMPL_TO_POLICY = {"code": "code", "smolvla": "vla", "smolvla_recovery": "vla_recovery"}
VLA_MAIN = "data/g1_vla/train/smolvla_human/checkpoints/010000/pretrained_model"
VLA_RECOVERY = "data/g1_vla/train/smolvla_recovery/checkpoints/last/pretrained_model"
# plate memory: a partly hidden plate (bowl on it, arm in the way) reads 3-4 cm off, so the stored
# pose is used instead, unless the plate was moved: then many of its visible points lie outside the
# remembered footprint (radius 7.3 cm + 1.5 cm margin). On 47 logged looks: moved > 3 cm -> >= 26 %
# outside (6 looks), not moved -> <= 9.4 % (38 looks)
PLATE_FOOTPRINT_M = 0.088
PLATE_MOVED_OUTSIDE = 0.18
MONITORS = {
    "code": "data/g1_monitor/code/model.json",
    "smolvla": "data/g1_monitor/vla_v2/model.json",
}


class Hooks:
    """Live callbacks; the defaults run headless."""

    interactive = False

    def event(self, e: dict) -> None: ...

    def frame(self, overview: np.ndarray | None, head: np.ndarray | None) -> None: ...

    def status(self, row: dict) -> None: ...

    def ask(self, question: str, timeout_s: float) -> None: ...

    def answer(self) -> str | None:
        return None

    def objects(self, msg: dict) -> None:
        """Object positions for the live map (simulator truth, display only; not logged)."""

    def live_fault(self) -> dict | None:
        """A fault requested during the run (the studio's live controls), applied at once."""
        return None

    def stop(self) -> bool:
        return False


class SpecCtx(B.Ctx):
    """bt.Ctx that streams events and frames instead of keeping every frame in memory."""

    def __init__(self, *a, hooks: Hooks, record: bool = True, **kw):
        super().__init__(*a, **kw)
        self.hooks, self.location, self.monitors = hooks, "workstation", {}
        self.faults: list[dict] = []  # scheduled; claimed by the first policy block that runs
        self.obstacles: list[dict] = []  # scene obstacles (for the live map)
        st = self.station
        self.cell = st.cell
        self.task_twin: dict | None = None  # latest 'look at the task objects' (station, objects)
        # every movable object -> the origin of its workstation (faults give table coordinates)
        self.obj_origin = {}
        for ws in self.cell:
            for n in K.TASK_OBJECTS[ws["task"]]:
                if n != "drawer":
                    self.obj_origin[n] = np.array(S.WORKSTATIONS[ws["id"]][:2])
        self.home = {  # resting height and orientation of each object (for 'move')
            n: st.data.qpos[st.model.jnt_qposadr[st.model.body(n).jntadr[0]] :][:7].copy()
            for n in self.obj_origin
        }
        self.writers = {}
        if record and self.render:
            self.writers["run"] = imageio.get_writer(
                self.out / "run.mp4", fps=S.CTRL_HZ * 2, macro_block_size=8
            )
            self.writers["head"] = imageio.get_writer(
                self.out / "head.mp4", fps=S.CTRL_HZ, macro_block_size=8
            )

    def log(self, kind: str, **kw) -> None:
        if kind == "twin":  # for the live map; never read by the tree
            kw["truth_eval_only"] = {
                k: [round(float(v[0]), 4), round(float(v[1]), 4)]
                for k, v in self.station.objects().items()
            }
        super().log(kind, **kw)
        self.hooks.event(self.events[-1])

    def frame(self) -> None:
        live = self.hooks.live_fault()
        if live is not None:
            apply_fault(self, {**live, "live": True}, None)
        if self.hooks.interactive and self.step % 5 == 0 and "bowl" in self.obj_origin:
            msg = {"t": round(self.step / S.CTRL_HZ, 1), "obstacles": self.obstacles}
            for n in ("bowl", "plate"):  # table coordinates of the bowl station (live map)
                msg[n] = [round(float(v), 4) for v in self.table_xy(n)]
            self.hooks.objects(msg)
        n_f, n_h = len(self.frames), len(self.head_frames)
        super().frame()
        over = self.frames.pop() if len(self.frames) > n_f else None
        head = self.head_frames.pop() if len(self.head_frames) > n_h else None
        if over is not None and "run" in self.writers:
            self.writers["run"].append_data(over)
        if head is not None and "head" in self.writers:
            self.writers["head"].append_data(head)
        if over is not None or head is not None:
            self.hooks.frame(over, head)

    def table_xy(self, name: str) -> np.ndarray:
        """Object position in its own workstation's table frame (independent of where the robot
        stands)."""
        st = self.station
        return st.data.xpos[st.model.body(name).id][:2] - self.obj_origin[name]

    def ws_here(self) -> dict | None:
        return K.task_at(self.cell, self.location)

    def close(self) -> None:
        for w in self.writers.values():
            w.close()
        self.writers = {}


def apply_fault(ctx: SpecCtx, f: dict, t: int | None) -> bool:
    """Apply one fault now; False if it cannot apply yet (a slip needs the bowl in the hand)."""
    st = ctx.station
    obj = f.get("object", "bowl")
    if f["type"] in ("jam", "shut"):
        return drawer_fault(ctx, f, t)
    if obj not in ctx.obj_origin:
        return False  # the object is not in this cell
    if f["type"] == "slip" or (f["type"] in ("push", "move") and st.held == obj):
        if st.held != obj:
            return False
        st.release()  # grasp lost: the object drops
        st.grasp_blocked = True
    if f["type"] in ("push", "move"):
        adr = st.model.jnt_qposadr[st.model.body(obj).jntadr[0]]
        dof = st.model.jnt_dofadr[st.model.body(obj).jntadr[0]]
        if f["type"] == "push":
            st.data.qpos[adr : adr + 2] += np.array([f["dx"], f["dy"]])
        else:
            st.data.qpos[adr : adr + 7] = ctx.home[obj]
            st.data.qpos[adr : adr + 2] = np.array([f["x"], f["y"]]) + ctx.obj_origin[obj]
            st.data.qvel[dof : dof + 6] = 0.0
        mujoco.mj_forward(st.model, st.data)
    extra = {k: f[k] for k in ("dx", "dy", "x", "y") if k in f}
    if f["type"] == "push":  # the legacy name keeps old logs and the parity check readable
        extra["dxy"] = [f["dx"], f["dy"]]
    kind = "bump" if f["type"] == "push" and obj == "bowl" and not f.get("live") else f["type"]
    ctx.log("disturbance", type=kind, object=obj, step=t, live=bool(f.get("live")), **extra)
    return True


def drawer_fault(ctx: SpecCtx, f: dict, t: int | None) -> bool:
    """jam: the slide's opening limit drops to max_open_m (a drawer open further is pushed back to
    it); shut: the drawer is closed now. False if there is no drawer in this cell."""
    st = ctx.station
    m, d = st.model, st.data
    try:
        j = m.joint("drawer_slide").id
    except KeyError:
        return False
    adr = m.jnt_qposadr[j]
    if f["type"] == "jam":
        lim = float(f["max_open_m"])
        m.jnt_range[j, 0] = -lim
        d.qpos[adr] = max(float(d.qpos[adr]), -lim)
        extra = {"max_open_m": lim}
    else:
        if st.held == "drawer":
            st.release()
        d.qpos[adr] = 0.0
        extra = {}
    d.qvel[m.jnt_dofadr[j]] = 0.0
    mujoco.mj_forward(m, d)
    ctx.log(
        "disturbance", type=f["type"], object="drawer", step=t, live=bool(f.get("live")), **extra
    )
    return True


def place_at_dock(st: S.Station) -> None:
    """Start the run at the dock: the walker teleports onto the route's first footstep."""
    g = S.walk(st, S.DOCK, LOC_POSE["workstation"])
    next(g)
    g.close()


def short_name(node: dict) -> str:
    t = C.TOOL_BY_ID[node["tool"]]
    vals = [
        str(v)
        for q, v in zip(t["params"], C._params(node).values(), strict=True)
        if q["type"] in ("enum", "number") and q["name"] not in ("pick", "place_on", "plate_memory")
    ]
    return f"{node['tool']}({', '.join(vals)})"


class Leaf(B.GenLeaf):
    def __init__(self, node: dict, ctx: SpecCtx):
        super().__init__(node.get("name") or short_name(node), ctx)
        self.node, self.p = node, C._params(node)
        self.kind = C.TOOL_BY_ID[node["tool"]]["kind"]

    def at_station(self, task: str | None = None) -> bool:
        """At a workstation (and, if given, at the one whose task this is)."""
        ws = self.ctx.ws_here()
        if ws is not None and (task is None or ws["task"] == task):
            return True
        where = f"the {task.replace('_', ' ')} workstation" if task else "a workstation"
        self.ctx.log("precondition_failed", node=self.name, reason=f"the robot is not at {where}")
        return False


class WalkLeaf(Leaf):
    def run(self):
        goal = self.p["target"]
        if self.ctx.location == goal:
            self.result = True
            return
        target = LOC_POSE[goal]
        for _ in S.walk(self.ctx.station, LOC_POSE[self.ctx.location], target):
            yield
        p = self.ctx.station.data.body("pelvis").xpos
        self.result = math.dist(p[:2], target[:2]) < 0.05
        if self.result:
            self.ctx.location = goal


class SurveyLeaf(Leaf):
    def run(self):
        if not self.at_station("bowl_to_plate"):
            self.result = False
            return
        st = self.ctx.station
        yield from B.arm_to(st, B.CLEAR_TCP, 0.0, steps=10)
        state = B.perceive(self.ctx, "survey")
        self.ctx.memory = {"plate": state.objects["plate"], "bowl_start": state.objects["bowl"]}
        self.ctx.twin = state
        yield from B.arm_to(st, S.HOME_TCP, 0.0, steps=10)
        self.result = True


def plate_outside_fraction(ctx: SpecCtx, mem_xy) -> float:
    """Share of the latest look's plate points outside the remembered plate footprint (the points
    come from the twin snapshot that bt.perceive just wrote)."""
    snap = next((e["snapshot"] for e in reversed(ctx.events) if e["kind"] == "twin"), None)
    try:
        d = json.loads((ctx.out / snap / "twin.json").read_text(encoding="utf-8"))
        pts = np.asarray(d["clouds"]["plate"], dtype=float)
    except (OSError, KeyError, TypeError, ValueError):
        return 0.0
    if len(pts) < 30:
        return 0.0
    r = np.linalg.norm(pts[:, :2] - np.asarray(mem_xy), axis=1)
    return float((r > PLATE_FOOTPRINT_M).mean())


class LookLeaf(Leaf):
    def run(self):
        if not self.at_station("bowl_to_plate"):
            self.result = False
            return
        st = self.ctx.station
        if self.p["release_first"]:
            yield from B.arm_to(st, st.tcp_pose()[0] + np.array([0, 0, 0.06]), 0.0, steps=5)
        yield from B.arm_to(st, B.CLEAR_TCP, 0.0, steps=10)
        state = B.perceive(self.ctx, "look")
        mem = self.ctx.memory.get("plate")
        seen = state.objects["plate"]
        if mem is not None and seen.points < 0.8 * mem.points:
            footprint = self.p["plate_memory"] == "footprint"
            outside = plate_outside_fraction(self.ctx, mem.xy) if footprint else 0.0
            if outside > PLATE_MOVED_OUTSIDE:  # seen outside its old footprint: it was moved
                shift = float(np.linalg.norm(np.asarray(seen.xy) - np.asarray(mem.xy)))
                self.ctx.log(
                    "plate_moved",
                    shift_m=round(shift, 4),
                    outside_fraction=round(outside, 3),
                    visible_points=seen.points,
                )
                self.ctx.memory["plate"] = seen
            else:
                self.ctx.log(
                    "twin_memory",
                    object="plate",
                    visible_points=seen.points,
                    survey_points=mem.points,
                )
                state.objects["plate"] = mem  # plate hidden by the bowl or the arm: use the survey
        self.ctx.twin = state
        self.result = True


class MoveArmLeaf(Leaf):
    def run(self):
        if not self.at_station():
            self.result = False
            return
        st = self.ctx.station
        pose = self.p["pose"]
        if pose == "home":
            yield from B.arm_to(st, S.HOME_TCP, 0.0, steps=12)
        elif pose == "clear_view":
            yield from B.arm_to(st, B.CLEAR_TCP, 0.0, steps=10)
        else:
            yield from B.arm_to(st, st.tcp_pose()[0] + np.array([0, 0, 0.06]), st.closure, steps=5)
        self.result = True


class OpenHandLeaf(Leaf):
    def run(self):
        if not self.at_station():
            self.result = False
            return
        st = self.ctx.station
        yield from B.arm_to(st, st.tcp_pose()[0], 0.0, steps=3)
        self.result = True


class PolicyLeaf(B.RunPolicy):
    """bt.RunPolicy with the studio's options: per-block monitor, disturbance claimed by the first
    policy block that runs (the main skill in the deliver templates)."""

    def __init__(self, node: dict, ctx: SpecCtx):
        p = C._params(node)
        super().__init__(
            node.get("name") or short_name(node),
            ctx,
            IMPL_TO_POLICY[p["impl"]],
            from_twin=p["objects_from"] == "twin",
        )
        self.node, self.p = node, p
        self.spec_id = node.get("id")

    def inject(self, t: int) -> None:
        """Scheduled faults at policy step t (same effects as bt.RunPolicy.inject for slip/bump)."""
        for f in self.ctx.faults:
            if f.get("done") or f.get("node") != self.spec_id:
                continue
            due = t >= f["at"] if f["type"] == "slip" else t == f["at"]
            if due and apply_fault(self.ctx, f, t):
                f["done"] = True

    def run(self):
        ctx, st = self.ctx, self.ctx.station
        ws = ctx.ws_here()
        if ws is None or ws["task"] != "bowl_to_plate":
            ctx.log(
                "precondition_failed",
                node=self.name,
                reason="the robot is not at the bowl to plate workstation",
            )
            self.result = False
            return
        claim_faults(ctx, self.spec_id, K.TASK_OBJECTS["bowl_to_plate"], ("policy", ""))
        if self.policy != "code":
            path = ctx.vla_path if self.policy == "vla" else ctx.vla_recovery_path
            if path not in ctx.vlas:
                ctx.log("policy_loading", node=self.name, path=path)
            ctx.get_vla("recovery" if self.policy == "vla_recovery" else "main")
        mon = ctx.monitors.get(self.p["impl"]) if self.p["monitor"] else None
        if self.p["monitor"] and mon is None:
            ctx.log("monitor_missing", node=self.name, impl=self.p["impl"])
        if mon is not None:
            mon.start(self.name)
        for t, a in enumerate(self.actions()):
            self.inject(t)
            info = st.step(a)
            for e in info.events:
                ctx.log(e, node=self.name)
            if mon is not None:
                alarm = mon.step(st, info)
                if alarm:
                    ctx.log("monitor_alarm", node=self.name, **alarm)
                    self.result = False
                    return
            yield
        self.result = not getattr(self, "perception_failed", False)


def claim_faults(ctx: SpecCtx, node_id, objects: list[str], during: tuple[str, str]) -> None:
    """Scheduled faults on these objects count their steps from this block: the first block that
    runs, or the first matching the fault's `during` ("tool" or "tool:<first parameter>")."""
    for f in ctx.faults:
        if f.get("node") is not None or f.get("object", "bowl") not in objects:
            continue
        want = f.get("during")
        if want is None or want in (during[0], f"{during[0]}:{during[1]}"):
            f["node"] = node_id


class TaskLookLeaf(Leaf):
    """Camera estimate of this workstation's task objects (tasks.perceive)."""

    def run(self):
        ws = self.ctx.ws_here()
        if ws is None or ws["task"] == "bowl_to_plate":
            self.ctx.log(
                "precondition_failed",
                node=self.name,
                reason="no pack or drawer task here (use 'look at the table' for the bowl)",
            )
            self.result = False
            return
        st = self.ctx.station
        if st.held is None:  # holding something: keep it where it is
            look = B.CLEAR_TCP if st.look_tcp is None else st.look_tcp  # pack: low, in front
            yield from B.arm_to(st, look, 0.0, steps=10)
        names = K.TASK_OBJECTS[ws["task"]]
        est = K.perceive(st, names)
        self.ctx.task_twin = {"station": ws["id"], "task": ws["task"], "objects": est}
        self.ctx.log(
            "task_look",
            node=self.name,
            station=ws["id"],
            objects=est,
            truth_eval_only={n: [round(float(v), 4) for v in st.body_xyz(n)] for n in names},
        )
        self.result = True


class TaskActLeaf(Leaf):
    """A code program step of a pack / drawer task: needs a fresh task look at this station."""

    task = ""

    def twin(self) -> dict | None:
        ws = self.ctx.ws_here()
        tw = self.ctx.task_twin
        if ws is None or ws["task"] != self.task:
            self.ctx.log(
                "precondition_failed",
                node=self.name,
                reason=f"the robot is not at the {self.task.replace('_', ' ')} workstation",
            )
            return None
        if tw is None or tw["station"] != ws["id"]:
            self.ctx.log(
                "precondition_failed", node=self.name, reason="no task look here yet: add one"
            )
            return None
        return tw["objects"]

    def execute(self, actions):
        ctx, st = self.ctx, self.ctx.station
        arg = self.p.get("object") or self.p.get("action") or ""
        claim_faults(ctx, self.spec_id, K.TASK_OBJECTS[self.task], (self.node["tool"], arg))
        for t, a in enumerate(actions):
            for f in ctx.faults:
                if f.get("done") or f.get("node") != self.spec_id:
                    continue
                due = t >= f["at"] if f["type"] == "slip" else t == f["at"]
                if due and apply_fault(ctx, f, t):
                    f["done"] = True
            info = st.step(a)
            for e in info.events:
                ctx.log(e, node=self.name)
            yield


class PickPlaceLeaf(TaskActLeaf):
    def run(self):
        obj, cont = self.p["object"], self.p["into"]
        self.task = "pack_order" if cont == "tray" else "load_drawer"
        objs = self.twin()
        if objs is None or obj not in objs:
            if objs is not None:
                self.ctx.log("precondition_failed", node=self.name, reason=f"no {obj} here")
            self.result = False
            return
        e, c = objs[obj], objs[cont]
        if e["xy"] is None:
            self.ctx.log("perception_failed", node=self.name, object=obj, points=e["points"])
            self.result = False
            return
        if cont == "drawer" and (c.get("opening_m") or 0.0) < K.DRAWER_OPEN_M:
            self.ctx.log("precondition_failed", node=self.name, reason="the drawer is not open")
            self.result = False
            return
        slot = 0
        if cont == "tray":  # next free slot: items the look already sees inside the tray
            slot = sum(
                1 for n in K.PACK_ITEMS if n != obj and K.in_container(objs[n], c, "tray")[0]
            )
        place = K.place_target(cont, c, slot)
        if place is None:
            self.ctx.log("perception_failed", node=self.name, object=cont)
            self.result = False
            return
        top = np.array([*e["xy"], e["top_z"]])
        self.ctx.log(
            "plan", node=self.name, pick=top.round(4).tolist(), place=place.round(4).tolist()
        )
        yield from self.execute(
            K.pick_place_actions(
                self.ctx.station, top, place, e["top_z"] - K.TABLE_Z, low=cont == "tray"
            )
        )
        self.result = True


class DrawerLeaf(TaskActLeaf):
    task = "load_drawer"

    def run(self):
        objs = self.twin()
        if objs is None or objs["drawer"].get("handle") is None:
            if objs is not None:
                self.ctx.log("perception_failed", node=self.name, object="drawer")
            self.result = False
            return
        handle = np.array(objs["drawer"]["handle"])
        yield from self.execute(
            K.drawer_actions(self.ctx.station, handle, self.p["action"] == "open")
        )
        self.result = True


class RehearseLeaf(Leaf):
    def run(self):
        tw = self.ctx.twin
        if tw is None:
            self.ctx.log("recovery_skip", node=self.name, reason="no twin: add 'look' first")
            self.result = False
            return
        ctx = self.ctx
        video = ctx.render  # studio runs: show the rehearsal; headless catalog runs: skip
        sim_twin = T.build_twin(tw, render=False)
        rend = mujoco.Renderer(sim_twin.model, *REHEARSAL_SIZE) if video else None
        frames = []
        for a, _ in E.CodePolicy(sim_twin).actions():
            sim_twin.step(a)
            if rend is not None:
                frames.append(twin_frame(sim_twin, rend))
        verdict = sim_twin.success()
        extra = {}
        if frames:
            ctx.rehearsals = getattr(ctx, "rehearsals", 0) + 1
            name = f"rehearsal_{ctx.rehearsals:02d}.mp4"
            imageio.mimwrite(ctx.out / name, frames, fps=S.CTRL_HZ * 2, macro_block_size=8)
            extra = {"video": name, "frames": len(frames)}
        if rend is not None:
            rend.close()
        ctx.log("twin_rehearsal", node=self.name, **verdict, **extra)
        self.result = verdict["success"]
        return
        yield


class GeneratedRecoveryLeaf(Leaf):
    """Claude writes a recovery program from the twin (src/graft/recovery_writer.py); it is
    rehearsed in a twin built from the same estimate and runs on the robot only if the rehearsal
    finishes the task. A failed rehearsal goes back to the writer once more (attempts)."""

    def run(self):
        from graft import recovery_api as RA
        from graft import recovery_writer as W

        ctx, st = self.ctx, self.ctx.station
        tw = ctx.twin
        if tw is None:
            ctx.log("recovery_skip", node=self.name, reason="no twin: add 'look' first")
            self.result = False
            return
        bowl = tw.objects["bowl"]
        if bowl.points < 30 and not bowl.inferred:  # nothing to plan on, no twin to build
            ctx.log("recovery_skip", node=self.name, reason="the bowl is not visible")
            self.result = False
            return
        situation = {"estimate": RA.look_result(tw, st), "tried_so_far": tried_summary(ctx)}
        snap = next((e["snapshot"] for e in reversed(ctx.events) if e["kind"] == "twin"), None)
        img = ctx.out / snap / "rgb.png" if snap else None
        image = img.read_bytes() if img is not None and img.exists() else None
        retry, code, ok = None, None, False
        for k in range(1, int(self.p["attempts"]) + 1):
            ctx.log("recovery_writing", node=self.name, attempt=k, model=W.MODEL)
            yield
            r = W.write(situation, image, retry, run_dir=ctx.out)
            ctx.generated = getattr(ctx, "generated", 0) + 1
            stem = f"recovery_{ctx.generated:02d}"
            (ctx.out / f"{stem}.json").write_text(
                json.dumps({"situation": situation, "retry": retry, "answer": r}, indent=1),
                encoding="utf-8",
            )
            code = r.get("code")
            if code:
                (ctx.out / f"{stem}.py").write_text(code + "\n", encoding="utf-8")
            usage = r.get("usage") or {}
            ctx.log(
                "generated_code",
                node=self.name,
                attempt=k,
                file=f"{stem}.py" if code else None,
                model=r.get("model", W.MODEL),
                cached=r.get("cached", False),
                usd=r.get("usd", 0.0),
                tokens=usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
                plan=r.get("plan"),
                error=r.get("error"),
            )
            if not code:
                if r.get("error", "").startswith(("budget", "refused", "API", "network")):
                    break
                retry = {"code": "", "result": {"error": r.get("error")}}
                continue
            errs = RA.check_program(code)
            if errs:
                ctx.log("program_rejected", node=self.name, attempt=k, errors=errs)
                retry = {"code": code, "result": {"static_check_errors": errs}}
                continue
            try:
                verdict, run, after = rehearse_program(ctx, RA, code)
            except Exception as exc:  # a twin that cannot be built or simulated: not on the robot
                ctx.log("twin_rehearsal_error", node=self.name, attempt=k, error=repr(exc)[:300])
                break
            ctx.log(
                "twin_rehearsal",
                node=self.name,
                generated=True,
                attempt=k,
                program_error=run.error,
                notes=run.notes,
                **verdict,
            )
            if verdict["success"]:
                ok = True
                break
            if run.steps == 0 and run.error is None:  # the writer declined: no retry
                ctx.log("recovery_declined", node=self.name, attempt=k, notes=run.notes)
                break
            res = {k2: v for k2, v in verdict.items() if k2 not in ("video", "frames")}
            retry = {
                "code": code,
                "result": {
                    **res,
                    "program_error": run.error,
                    "notes": run.notes,
                    "twin_after": after,
                },
            }
        if not ok:
            self.result = False
            return

        def perceive(station):
            state = B.perceive(ctx, "generated")
            ctx.twin = state
            return RA.look_result(state, station)

        def on_step(info):
            for e in info.events:
                ctx.log(e, node=self.name)

        run = RA.ProgramRun(code)
        yield from RA.drive(run, st, perceive, on_step)
        ctx.log("generated_run", node=self.name, program_error=run.error, notes=run.notes)
        self.result = run.error is None
        if self.result:  # keep it: any tree can reuse it as a saved recovery (candidate)
            from graft import recoveries

            rid = recoveries.save(
                code,
                {
                    "source_run": str(ctx.out),
                    "source_file": f"recovery_{ctx.generated:02d}.py",
                    "model": r.get("model"),
                    "plan": r.get("plan"),
                    "usd": r.get("usd"),
                    "key": r.get("key"),
                    "situation": situation["estimate"],
                },
                name=f"gen_{r.get('key', 'x')[:8]}",
            )
            ctx.log("recovery_saved", node=self.name, recovery=rid, status="candidate")
            ctx.last_saved_recovery = rid


class SavedRecoveryLeaf(Leaf):
    """A saved recovery program (src/graft/recoveries.py): rehearse in the twin, then run."""

    def run(self):
        from graft import recoveries
        from graft import recovery_api as RA

        ctx, rid = self.ctx, self.p["recovery"]
        try:
            code, meta = recoveries.load(rid)
        except KeyError as exc:
            ctx.log("recovery_skip", node=self.name, reason=str(exc))
            self.result = False
            return
        b = ctx.twin.objects["bowl"] if ctx.twin is not None else None
        if b is None or (b.points < 30 and not b.inferred):
            ctx.log("recovery_skip", node=self.name, reason="no twin with a visible bowl")
            self.result = False
            return
        if self.p["rehearse_first"]:
            try:
                verdict, run, _ = rehearse_program(ctx, RA, code)
            except Exception as exc:
                ctx.log("twin_rehearsal_error", node=self.name, error=repr(exc)[:300])
                self.result = False
                return
            ctx.log(
                "twin_rehearsal",
                node=self.name,
                saved=rid,
                program_error=run.error,
                notes=run.notes,
                **verdict,
            )
            if not verdict["success"]:
                self.result = False
                return
            yield

        def perceive(station):
            state = B.perceive(ctx, "saved")
            ctx.twin = state
            return RA.look_result(state, station)

        def on_step(info):
            for e in info.events:
                ctx.log(e, node=self.name)

        run = RA.ProgramRun(code)
        yield from RA.drive(run, ctx.station, perceive, on_step)
        ctx.log("saved_run", node=self.name, recovery=rid, program_error=run.error, notes=run.notes)
        self.result = run.error is None


def rehearse_program(ctx, RA, code: str):
    """Run a recovery program in a twin built from the latest estimate (rendered in studio runs).
    Returns (verdict, run, look result of the twin afterwards)."""
    sim_twin = T.build_twin(ctx.twin, render=False)
    rend = mujoco.Renderer(sim_twin.model, *REHEARSAL_SIZE) if ctx.render else None
    frames = []

    def tperceive(station):
        state, _ = T.estimate(station, noise=True)
        return RA.look_result(state, station)

    run = RA.ProgramRun(code)
    for _ in RA.drive(run, sim_twin, tperceive):
        if rend is not None:
            frames.append(twin_frame(sim_twin, rend))
    verdict = sim_twin.success()
    verdict["success"] = bool(verdict["success"] and run.error is None)
    if frames:
        ctx.rehearsals = getattr(ctx, "rehearsals", 0) + 1
        name = f"rehearsal_{ctx.rehearsals:02d}.mp4"
        imageio.mimwrite(ctx.out / name, frames, fps=S.CTRL_HZ * 2, macro_block_size=8)
        verdict.update(video=name, frames=len(frames))
    if rend is not None:
        rend.close()
    state, _ = T.estimate(sim_twin, noise=True)
    return verdict, run, RA.look_result(state, sim_twin)


def tried_summary(ctx) -> list[dict]:
    """What the tree already tried, from the event log (blocks and checks, no truth)."""
    out = []
    for e in ctx.events:
        if e["kind"] == "end" and not e["node"].startswith(("walk", "look", "survey", "move_arm")):
            out.append({"block": e["node"], "ok": e["ok"], "t": e["t"]})
        elif e["kind"] == "condition":
            d = {k: v for k, v in e.items() if k not in ("t", "kind", "node", "tool")}
            out.append({"check": e["node"], **d})
        elif e["kind"] == "disturbance":
            out.append({"event": "disturbance", "type": e.get("type"), "object": e.get("object")})
    return out[-20:]


REHEARSAL_SIZE = (360, 480)  # height, width
ESCALATION_MODES = ("ask", "generate", "ask_or_generate")
TWIN_TINT = np.array([0.45, 0.85, 1.0], np.float32)  # cyan: the digital twin, not the robot


def twin_frame(st: S.Station, rend: mujoco.Renderer) -> np.ndarray:
    """One frame of a twin rehearsal: the same view as the live overview, without the decor (the
    twin only holds what the camera measured), tinted cyan with scan lines so it never reads as
    the robot's own camera."""
    cam = mujoco.MjvCamera()
    p = st.data.body("pelvis").xpos
    cam.lookat[:] = [0.6 * p[0] + 0.15, 0.6 * p[1] - 0.05, 0.78]
    cam.distance, cam.azimuth, cam.elevation = 1.6, 215, -30
    rend.update_scene(st.data, camera=cam, scene_option=S.POLICY_VIEW)
    img = rend.render().astype(np.float32)
    gray = img.mean(axis=2, keepdims=True)
    out = 0.2 * img + 0.8 * gray * TWIN_TINT + np.array([0, 10, 25], np.float32)
    out[::4] *= 0.82  # scan lines
    return np.clip(out, 0, 255).astype(np.uint8)


class AskHumanLeaf(Leaf):
    def run(self):
        ctx, hooks = self.ctx, self.ctx.hooks
        ctx.log("escalate", node=self.name, reason=self.p["question"], mode=ctx.escalation)
        answer = None
        if ctx.escalation == "generate":  # no person: write a recovery straight away
            answer = "generate"
        elif hooks.interactive:
            hooks.ask(self.p["question"], float(self.p["timeout_s"]))
            t0 = time.time()
            while time.time() - t0 < float(self.p["timeout_s"]) and not hooks.stop():
                answer = hooks.answer()
                if answer:
                    break
                time.sleep(0.1)
                yield
        else:
            yield
        if answer is None and ctx.escalation == "ask_or_generate":
            answer = "generate"  # nobody answered in time
        ctx.log("human_answer", node=self.name, answer=answer or "no answer")
        if answer == "generate":
            ok = yield from self.generate()
            self.result = ok
            return
        if answer == "placed":
            ws = ctx.ws_here()
            if ws is not None and ws["task"] != "bowl_to_plate":
                action = K.fix_by_hand(ctx.station, ws)
                ctx.log("human_intervention", node=self.name, action=action)
            else:
                self.place_by_hand()
        self.result = answer == "placed"

    def generate(self):
        """Escalation answered with 'generate': look, let Claude write a recovery (rehearsed in
        the twin first), run it, check. On success the running tree gets the new saved
        recovery before 'escalate' and the library records it as a new version."""
        ctx, st = self.ctx, self.ctx.station
        yield from B.arm_to(st, st.tcp_pose()[0] + np.array([0, 0, 0.06]), 0.0, steps=5)
        yield from B.arm_to(st, B.CLEAR_TCP, 0.0, steps=10)
        ctx.twin = B.perceive(ctx, "look")
        ctx.last_saved_recovery = None
        node = {
            "type": "tool",
            "tool": "generated_recovery",
            "params": {"model": "claude", "attempts": 2},
            "name": "escalation: write a recovery",
        }
        gen = GeneratedRecoveryLeaf(node, ctx)
        yield from gen.run()
        if not gen.result:
            ctx.log("escalation_generate", node=self.name, ok=False)
            return False
        # the check uses the tree's own look (plate memory with the footprint test: a plate
        # half hidden by the bowl is otherwise estimated 3-4 cm off)
        look = LookLeaf(
            {"type": "tool", "tool": "look", "params": {"plate_memory": "footprint"}}, ctx
        )
        yield from look.run()
        chk = CondLeaf({"type": "tool", "tool": "on_top_of", "params": {}}, ctx)
        ok, detail = chk.check()
        ctx.log("condition", node="on_top_of(bowl, plate, 0.03)", tool="on_top_of", ok=ok, **detail)
        rid = getattr(ctx, "last_saved_recovery", None)
        ctx.log("escalation_generate", node=self.name, ok=bool(ok), recovery=rid)
        if ok and rid:
            self.update_tree(rid)
        return bool(ok)

    def update_tree(self, rid: str) -> None:
        """Insert the saved recovery before the escalation skill; record a new tree version."""
        from graft import tree_library as TL

        ctx = self.ctx
        spec = TL.clean(ctx.spec)
        added = False
        for n in C.walk(spec):
            kids = n.get("children") or []
            for i, c in enumerate(kids):
                if c.get("type") == "skill" and c.get("skill") == "escalate":
                    if not any(k.get("skill") == f"recover_saved_{rid}" for k in kids):
                        kids.insert(i, C.saved_skill_node(rid))
                        added = True
                    break
            if added:
                break
        if not added:
            return
        ver = TL.add_version(
            ctx.tree_name,
            spec,
            reason=f"escalation generated recovery '{rid}' (Claude, rehearsed in the twin, "
            "checked by the camera); inserted before 'escalate'",
            author="auto (escalation)",
            parent=ctx.tree_version,
            source_run=str(ctx.out),
            extra={"recovery": rid},
        )
        ctx.updated_version = ver
        ctx.log("tree_updated", node=self.name, tree=ctx.tree_name, version=ver, recovery=rid)

    def place_by_hand(self) -> None:
        """Simulated human intervention: the bowl is set onto the plate (logged as such)."""
        st = self.ctx.station
        m, d = st.model, st.data
        st.release()
        st.grasp_blocked = False
        jid = m.body("bowl").jntadr[0]
        qa, va = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
        plate = st.to_world(st.objects()["plate"])
        d.qpos[qa : qa + 3] = [plate[0], plate[1], plate[2] + 0.03]
        d.qpos[qa + 3 : qa + 7] = [1, 0, 0, 0]
        d.qvel[va : va + 6] = 0
        mujoco.mj_forward(m, d)
        st._physics(st.q_target, 150)
        self.ctx.log(
            "human_intervention", node=self.name, action="bowl placed on the plate by hand"
        )


class WaitLeaf(Leaf):
    def run(self):
        st = self.ctx.station
        for _ in range(max(1, round(float(self.p["seconds"]) * S.CTRL_HZ))):
            if self.ctx.ws_here() is not None:
                p, R = st.tcp_pose()
                st.step(np.concatenate([p, S.rot6d(R), [st.closure]]))
            yield
        self.result = True


class CondLeaf(Leaf):
    """Instant check (one tick): reads the latest twin or the robot state."""

    def twin_obj(self, name: str):
        tw = self.ctx.twin
        if tw is None:
            return None, {"reason": "no twin yet: add 'look' or 'survey' before this condition"}
        return tw.objects[name], {}

    def check(self) -> tuple[bool, dict]:
        tid, p, ctx = self.node["tool"], self.p, self.ctx
        if tid == "robot_at":
            return ctx.location == p["location"], {"location": ctx.location}
        if tid == "is_holding":
            return ctx.station.held == p["object"], {"held": ctx.station.held}
        if tid in ("in_container", "drawer_is"):
            return self.task_check()
        if tid == "scene_nominal":
            tw = ctx.twin
            if tw is None:
                return False, {"reason": "no twin yet: survey or look first"}
            b, pl = tw.objects["bowl"], tw.objects["plate"]
            why = []
            if b.points < 30:
                why.append("bowl not seen")
            elif b.tipped or b.upside_down:
                why.append("bowl upside down" if b.upside_down else "bowl tipped")
            if pl.points < 30:
                why.append("plate not seen")
            elif pl.tipped or pl.lifted:
                why.append("plate not lying flat on the table")
            elif any(math.dist(x["xy"], pl.xy) < 0.08 for x in tw.others):
                why.append("something on the plate")
            return not why, {"reason": "; ".join(why) or "as expected"}
        o, why = self.twin_obj(p["object"])
        if o is None:
            return False, why
        seen = o.points >= 30 and np.isfinite(o.xy).all()
        if tid == "is_visible":
            return bool(o.points >= p["min_points"] and np.isfinite(o.xy).all()), {
                "points": o.points
            }
        if tid == "is_upright":
            ok = seen and not o.tipped and not o.upside_down
            return bool(ok), {"tipped": o.tipped, "upside_down": o.upside_down}
        if tid == "in_region":
            box = C.REGIONS[p["region"]]
            ok = (
                seen
                and box["x"][0] <= o.xy[0] <= box["x"][1]
                and box["y"][0] <= o.xy[1] <= box["y"][1]
            )
            return bool(ok), {"xy": [round(float(v), 3) for v in o.xy]}
        if tid == "on_top_of":
            t = ctx.twin.objects[p["target"]]
            d = math.dist(o.xy, t.xy) if o.points >= 30 and t.points >= 30 else float("inf")
            clear = all(math.dist(x["xy"], t.xy) > 0.08 for x in ctx.twin.others)
            ok = d < float(p["max_dist_m"]) and not (o.tipped or o.upside_down or o.lifted)
            ok = ok and clear
            ctx.log(
                "check", node=self.name, perceived_dist_m=round(d, 4), truth=ctx.station.success()
            )
            dist = round(d, 4) if math.isfinite(d) else None
            return bool(ok), {"perceived_dist_m": dist, "plate_clear": clear}
        raise KeyError(tid)

    def task_check(self) -> tuple[bool, dict]:
        ctx, p = self.ctx, self.p
        ws, tw = ctx.ws_here(), ctx.task_twin
        if ws is None or tw is None or tw["station"] != ws["id"]:
            return False, {"reason": "no task look at this workstation yet"}
        objs = tw["objects"]
        truth = K.truth(ctx.station, [ws])["stations"][ws["id"]]
        if self.node["tool"] == "drawer_is":
            if "drawer" not in objs or objs["drawer"].get("opening_m") is None:
                return False, {"reason": "no drawer seen"}
            o = objs["drawer"]["opening_m"]
            ok = o >= K.DRAWER_OPEN_M if p["state"] == "open" else o < K.DRAWER_CLOSED_SEEN_M
            ctx.log("check", node=self.name, perceived_opening_m=o, truth=truth)
            return bool(ok), {"perceived_opening_m": o}
        obj, cont = p["object"], p["container"]
        if obj not in objs or cont not in objs:
            return False, {"reason": f"no {obj} or {cont} here"}
        ok, detail = K.in_container(objs[obj], objs[cont], cont)
        ctx.log("check", node=self.name, **detail, truth=truth)
        return ok, detail

    def run(self):
        ok, detail = self.check()
        self.ctx.log("condition", node=self.name, tool=self.node["tool"], ok=ok, **detail)
        self.result = ok
        return
        yield


LEAVES = {
    "walk_to": WalkLeaf,
    "survey": SurveyLeaf,
    "look": LookLeaf,
    "move_arm": MoveArmLeaf,
    "open_hand": OpenHandLeaf,
    "policy": PolicyLeaf,
    "rehearse_in_twin": RehearseLeaf,
    "generated_recovery": GeneratedRecoveryLeaf,
    "saved_recovery": SavedRecoveryLeaf,
    "task_look": TaskLookLeaf,
    "pick_place": PickPlaceLeaf,
    "drawer": DrawerLeaf,
    "ask_human": AskHumanLeaf,
    "wait": WaitLeaf,
}


def build(node: dict, ctx: SpecCtx) -> py_trees.behaviour.Behaviour:
    t = node["type"]
    if t == "tool":
        tid = node["tool"]
        cls = LEAVES.get(tid) or (CondLeaf if C.TOOL_BY_ID[tid]["kind"] == "condition" else None)
        b = cls(node, ctx)
        b.kind = C.TOOL_BY_ID[tid]["kind"] if tid != "policy" else "policy"
    else:
        kids = [build(c, ctx) for c in node.get("children", [])]
        name = node.get("name") or t
        if t in ("retry", "inverter"):
            child = kids[0] if len(kids) == 1 else _seq(f"{name} body", kids)
            b = (
                py_trees.decorators.Retry(name, child, int(node.get("n", 3)))
                if t == "retry"
                else py_trees.decorators.Inverter(name, child)
            )
        elif t == "fallback":
            b = py_trees.composites.Selector(name, memory=True)
            b.add_children(kids)
        else:  # sequence, skill
            b = _seq(name, kids)
        b.kind = t
    b.spec_id = node.get("id")
    return b


def _seq(name, kids):
    s = py_trees.composites.Sequence(name, memory=True)
    s.add_children(kids)
    return s


def tree_json(b) -> dict:
    return {
        "name": b.name,
        "id": getattr(b, "spec_id", None),
        "kind": getattr(b, "kind", ""),
        "children": [tree_json(c) for c in b.children],
    }


def scene_layout(seed: int, scene: dict | None) -> tuple[S.Layout, list[dict]]:
    """The seed's sampled layout, overridden by an edited scene (positions, bowl yaw, obstacles)."""
    layout = S.Layout.sample(np.random.default_rng(seed))
    if not scene:
        return layout, []
    yaw = scene.get("bowl_yaw_deg")
    bowl_xy, plate_xy = tuple(map(float, scene["bowl_xy"])), tuple(map(float, scene["plate_xy"]))
    stack = scene.get("stack")
    bowl_dz = plate_dz = 0.0
    plate_quat = None
    if stack == "plate_on_bowl":  # the plate leans on the bowl: one edge on its rim, one on the
        # table (a plate centred on this bowl slides off its sloped underside: not a resting state)
        # start pose from two sweeps: the plate beyond the bowl (+x, away from the robot, so the
        # arm does not knock it), near edge raised onto the rim; the only pose of 36 that settled
        # into a lean (~26 deg) with the bowl in place and survived the arm's move to its look
        # pose. The state is fragile, like a real leaning plate.
        a = math.radians(35)
        plate_xy, plate_dz = (bowl_xy[0] + 0.06, bowl_xy[1]), 0.04
        plate_quat = (math.cos(a / 2), 0.0, -math.sin(a / 2), 0.0)
    elif stack == "bowl_on_plate":  # the bowl stands (or lies upside down) on the plate
        bowl_xy, bowl_dz = plate_xy, 0.016
    layout = S.Layout(
        bowl_xy,
        plate_xy,
        layout.bowl_yaw if yaw is None else math.radians(float(yaw)),
        bowl_dz=bowl_dz,
        bowl_pose=scene.get("bowl_pose", "upright"),
        plate_dz=plate_dz,
        plate_quat=plate_quat,
    )
    extra = []
    for i, it in enumerate(scene.get("plate_items") or []):  # something left lying on the plate
        sx, sy, sz = (float(v) / 2 for v in it["size_m"])
        px, py = layout.plate_xy
        extra.append(
            {
                "name": f"plate_item{i}",
                "pos": [px + 0.012 * i, py - 0.01 * i, S.TABLE_H + 0.012 + sz + 0.04 * i],
                "size": [sx, sy, sz],
                "rgba": [0.75, 0.15, 0.15, 1.0],
                "mass": 0.12,
                "graspable": True,
                "yaw": float(it.get("yaw", 0.3)),
            }
        )
    for i, ob in enumerate(scene.get("obstacles") or []):
        h = float(ob.get("size_m", 0.05)) / 2
        extra.append(
            {
                "name": f"obstacle{i}",
                "pos": [float(ob["xy"][0]), float(ob["xy"][1]), S.TABLE_H + h + 0.001],
                "size": [h, h, h],
                "rgba": [0.85, 0.55, 0.15, 1.0],
                "mass": 0.3,
            }
        )
    return layout, extra


def run_spec(
    spec: dict, env: dict, out: Path, hooks: Hooks | None = None, vlas: dict | None = None
) -> dict:
    """Run one tree on one layout; logs to `out` (spec, env, tree.xml, bt_log.json, videos)."""
    hooks = hooks or Hooks()
    spec = copy.deepcopy(spec)
    for i, n in enumerate(C.walk(spec)):  # node ids key the live status (the editor sends its own)
        n.setdefault("id", f"n{i}")
    errs = C.validate(spec)
    if errs:
        raise ValueError("; ".join(errs))
    out.mkdir(parents=True, exist_ok=True)
    (out / "spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    (out / "env.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    (out / "tree.xml").write_text(C.to_btcpp_xml(spec), encoding="utf-8")
    grip = env.get("grip", "production")
    if grip not in S.GRIPS:
        raise ValueError(f"grip must be one of {S.GRIPS}")
    S.GRIP = grip  # every station built for this run (robot, twins) uses this bowl grasp
    escalation = env.get("escalation", "ask")
    if escalation not in ESCALATION_MODES:
        raise ValueError(f"escalation must be one of {ESCALATION_MODES}")
    from graft import tree_library as TL

    tree_name = env.get("tree_name") or "unnamed"
    tree_version = TL.ensure(tree_name, spec, source_run=str(out))
    seed = int(env.get("seed", 1000))
    scene = env.get("scene") or None
    faults = C.faults_from_env(env)
    scene_errs, scene_warns = C.check_scene(scene)
    errs = scene_errs + C.check_faults(faults) + K.check_cell(env.get("cell"))
    if errs:
        raise ValueError("; ".join(errs))
    layout, extra = scene_layout(seed, scene)
    render = bool(env.get("render", True))
    cell = None
    if env.get("cell"):  # task objects get the layout seed's placement noise
        cell = [{**w, "seed": seed} for w in K.normalize_cell(env["cell"])]
    st = S.Station(layout, render=True, extra_objects=extra, cell=cell)
    ctx = SpecCtx(
        st,
        out,
        vla_path=env.get("vla_path") or VLA_MAIN,
        vla_recovery_path=env.get("vla_recovery_path") or VLA_RECOVERY,
        render=render,
        size=(720, 1280) if env.get("hd") else (480, 640),
        hooks=hooks,
        record=bool(env.get("record", True)),
        vlas=vlas if vlas is not None else {},
    )
    ctx.faults = [{**f, "node": None} for f in faults]
    ctx.obstacles = list((scene or {}).get("obstacles") or [])
    ctx.spec, ctx.escalation = spec, escalation
    ctx.tree_name, ctx.tree_version, ctx.updated_version = tree_name, tree_version, None
    for impl, path in (env.get("monitors") or {}).items():
        if path:  # the runtime monitor is optional (skillwatch), loaded only when one is set
            from graft.monitor import LiveMonitor

            ctx.monitors[impl] = LiveMonitor(path)
    if env.get("start", "dock") == "dock":
        place_at_dock(st)
        ctx.location = "dock"
    root = build(spec, ctx)
    (out / "tree.json").write_text(json.dumps(tree_json(root), indent=1), encoding="utf-8")
    ctx.log(
        "run_start",
        cell=st.cell,
        seed=seed,
        layout={"bowl_xy": list(layout.bowl_xy), "plate_xy": list(layout.plate_xy)},
        scene="edited" if scene else "seed",
        obstacles=len(extra),
        warnings=scene_warns,
        start=ctx.location,
        faults=faults,
        grip=grip,
        escalation=escalation,
        tree={"name": tree_name, "version": tree_version},
        case=env.get("case"),
    )
    tree = py_trees.trees.BehaviourTree(root)
    nodes = [n for n in root.iterate() if getattr(n, "spec_id", None)]
    timeline, last, status = [], {}, None
    realtime = env.get("pace") == "realtime"
    max_s = float(env.get("max_robot_s", 400))
    t0 = time.time()
    k = 0
    try:
        while True:
            if hooks.stop():
                root.stop(Status.INVALID)
                status = "STOPPED"
                break
            tree.tick()
            cur = {n.spec_id: n.status.value for n in nodes}
            changed = {i: s for i, s in cur.items() if last.get(i) != s}
            last = cur
            t_robot = ctx.step / S.CTRL_HZ
            if changed:
                tip = tree.tip()
                row = {
                    "tick": k,
                    "t": round(t_robot, 1),
                    "changed": changed,
                    "tip": getattr(tip, "spec_id", None),
                    "tip_name": tip.name if tip else None,
                }
                timeline.append(row)
                hooks.status(row)
            if root.status in (Status.SUCCESS, Status.FAILURE):
                status = root.status.value
                break
            if t_robot > max_s:
                root.stop(Status.INVALID)
                status = "TIMEOUT"
                break
            if realtime:
                lag = t_robot - (time.time() - t0)
                if lag > 0:
                    time.sleep(lag)
            k += 1
    finally:
        ctx.close()
        for r in (ctx.renderer, st.renderer):  # free GL contexts on the thread that made them
            if r is not None:
                r.close()
        ctx.renderer = st.renderer = None
    res = {
        "status": status,
        "ticks": k + 1,
        "robot_seconds": round(ctx.step / S.CTRL_HZ, 1),
        "wall_seconds": round(time.time() - t0, 1),
        "truth_final": K.truth(st, st.cell) if cell else st.success(),
        "location": ctx.location,
        "escalated": any(e["kind"] == "escalate" for e in ctx.events),
        "monitor_alarm": next((e for e in ctx.events if e["kind"] == "monitor_alarm"), None),
    }
    res["tree"] = {"name": tree_name, "version": tree_version, "updated_to": ctx.updated_version}
    ctx.log("run_end", **res)
    TL.add_run(
        tree_name,
        tree_version,
        {
            "run": str(out),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "scene": env.get("case") or ("edited scene" if scene else f"seed {seed}"),
            "seed": seed,
            "faults": len(faults),
            "grip": grip,
            "escalation": escalation,
            "status": status,
            "truth": bool((res["truth_final"] or {}).get("success")),
            "escalated": res["escalated"],
            "updated_to": ctx.updated_version,
        },
    )
    (out / "bt_log.json").write_text(
        json.dumps({**res, "seed": seed, "env": env, "timeline": timeline, "events": ctx.events}),
        encoding="utf-8",
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", type=Path, help="tree spec JSON (as exported by the studio)")
    ap.add_argument("--template", default="deliver_code", choices=list(C.TEMPLATES))
    ap.add_argument("--seed", type=int, default=1000, help="layout seed (held-out range 1000+)")
    ap.add_argument("--disturb", default="", help="slip@STEP or bump@STEP")
    ap.add_argument("--start", choices=["dock", "workstation"], default="dock")
    ap.add_argument(
        "--cell",
        default="",
        help="workstation tasks in order, e.g. bowl_to_plate,pack_order (with --template job_*: "
        "taken from the template)",
    )
    ap.add_argument("--monitor-code", default="", help="monitor model for code policy blocks")
    ap.add_argument("--monitor-smolvla", default="", help="monitor model for SmolVLA blocks")
    ap.add_argument("--vla", default=VLA_MAIN)
    ap.add_argument("--vla-recovery", default=VLA_RECOVERY)
    ap.add_argument(
        "--env",
        type=Path,
        help="env JSON (a studio run's env.json: scene, faults, seed); replaces the flags above",
    )
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("data/g1_studio/cli"))
    args = ap.parse_args()
    spec = (
        json.loads(args.spec.read_text(encoding="utf-8"))
        if args.spec
        else C.TEMPLATES[args.template]["spec"]
    )
    kind, _, at = args.disturb.partition("@")
    cell = C.TEMPLATES.get(args.template, {}).get("cell") if not args.spec else None
    if args.cell:
        cell = [
            {"id": sid, "task": t}
            for sid, t in zip(K.STATION_IDS, args.cell.split(","), strict=False)
        ]
        if not args.spec:
            spec = C.job_tree(K.normalize_cell(cell))
    env = {
        "cell": cell,
        "seed": args.seed,
        "start": args.start,
        "disturb": {"type": kind or "none", "at": int(at or 0)},
        "monitors": {"code": args.monitor_code, "smolvla": args.monitor_smolvla},
        "vla_path": args.vla,
        "vla_recovery_path": args.vla_recovery,
        "render": not args.no_video,
        "record": not args.no_video,
    }
    if args.env:
        env = {**json.loads(args.env.read_text(encoding="utf-8")), "render": not args.no_video}
        env["record"] = not args.no_video
    res = run_spec(spec, env, args.out)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
