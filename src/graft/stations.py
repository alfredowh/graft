"""G1 humanoid walks from station A to station B with a deterministic gait (no learning).

Visual-first prototype for the ANTS humanoid showcase. One MuJoCo scene: a room with two work
stations (table A with a box, table B with a bin). The walk is fully deterministic:

1. route: step back from table A, turn toward B, walk, turn to face table B, step in;
2. footsteps along the route, then pelvis and swing-foot trajectories (smooth interpolation, small
   lateral sway, foot lift);
3. whole-body IK (mink) for pelvis, both feet and a relaxed arm/torso posture.

Hybrid simulation: the base and legs are kinematic (written from the IK every physics step, so the
robot cannot fall and balance is not simulated); arms, waist and hands are PD-controlled in MuJoCo
physics with gravity compensation, so contact with the tables and objects stays physical. This
trades balance physics for visuals and determinism on purpose; summary.json says so.

    MUJOCO_GL=egl uv run python -m graft.stations --out data/g1_stations/walk02

Writes walk.mp4 (tracking view), overview.png, steps.jsonl and summary.json. Run from the ANTS root.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import imageio
import mink
import mujoco
import numpy as np

from graft.paths import UNITREE_RL_GYM

ROBOT_XML = UNITREE_RL_GYM / "resources/robots/g1_description/g1_29dof_with_hand_rev_1_0.xml"
DT, CTRL_DT = 0.002, 0.02  # physics 500 Hz, gait/IK 50 Hz
ANKLE_Z = 0.036  # ankle-roll origin height with the sole on the floor (measured standing)
FOOT_Y = 0.11  # half the foot separation while walking
PELVIS_Z = 0.74  # walking pelvis height (knees slightly bent)
TABLE_H = 0.72
TABLE_GAP = 0.45  # robot standing point to table centre-line front edge
RETREAT = 0.5  # how far to step back from a table before turning
STATIONS = {"A": (0.0, 0.0, 0.0), "B": (2.4, 2.2, math.pi / 2)}  # standing pose x, y, yaw
ARM_POSE = {"shoulder_pitch": 0.25, "shoulder_roll": 0.18, "elbow": 0.95}  # roll mirrored L/R
LEG_POSE = {"hip_pitch": -0.3, "knee": 0.6, "ankle_pitch": -0.3}


@dataclass
class Gait:
    step_advance: float = 0.12  # body advance per footstep (each foot moves twice this)
    turn_per_step: float = 0.3  # rad
    step_time: float = 0.7  # s per footstep
    double_support: float = 0.25  # fraction of step_time with both feet down
    lift: float = 0.05  # swing-foot apex height
    sway: float = 0.03  # lateral pelvis sway toward the stance foot
    arm_swing: float = 0.18  # shoulder-pitch swing opposite to the legs, rad


def se2(x: float, y: float, yaw: float, dx: float, dy: float) -> tuple[float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * dx - s * dy, y + s * dx + c * dy


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def smooth(s: float) -> float:
    s = min(1.0, max(0.0, s))
    return s * s * (3 - 2 * s)


ROBOT_RADIUS = 0.42  # pelvis centre to swinging hand, plus margin


def table_rects() -> list[tuple[float, float, float, float, float]]:
    """Table footprints as (cx, cy, yaw, half depth, half width)."""
    out = []
    for sx, sy, syaw in STATIONS.values():
        cx, cy = se2(sx, sy, syaw, TABLE_GAP + 0.22, 0.0)
        out.append((cx, cy, syaw, 0.22, 0.45))
    return out


def blocked(p: tuple, q: tuple, rects: list) -> bool:
    """Does the straight segment p -> q pass within ROBOT_RADIUS of a table footprint?"""
    n = max(2, int(math.dist(p[:2], q[:2]) / 0.02))
    for i in range(n + 1):
        x, y = p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n
        for cx, cy, yaw, hx, hy in rects:
            c, s = math.cos(yaw), math.sin(yaw)
            lx, ly = c * (x - cx) + s * (y - cy), -s * (x - cx) + c * (y - cy)
            if abs(lx) < hx + ROBOT_RADIUS and abs(ly) < hy + ROBOT_RADIUS:
                return True
    return False


def detour(p: tuple, q: tuple, rects: list) -> list[tuple[float, float]]:
    """Shortest via-point list (0, 1 or 2 inflated table corners) that keeps p -> q clear."""
    if not blocked(p, q, rects):
        return []
    corners = []
    for cx, cy, yaw, hx, hy in rects:
        for sx in (-1, 1):
            for sy in (-1, 1):
                corners.append(
                    se2(
                        cx,
                        cy,
                        yaw,
                        sx * (hx + ROBOT_RADIUS + 0.05),
                        sy * (hy + ROBOT_RADIUS + 0.05),
                    )
                )
    best, best_len = None, math.inf
    for c in corners:
        if not blocked(p, c, rects) and not blocked(c, q, rects):
            length = math.dist(p[:2], c) + math.dist(c, q[:2])
            if length < best_len:
                best, best_len = [c], length
    for c1 in corners:
        for c2 in corners:
            if c1 is c2 or blocked(p, c1, rects) or blocked(c1, c2, rects) or blocked(c2, q, rects):
                continue
            length = math.dist(p[:2], c1) + math.dist(c1, c2) + math.dist(c2, q[:2])
            if length < best_len:
                best, best_len = [c1, c2], length
    if best is None:
        raise RuntimeError(f"no clear route from {p} to {q}")
    return best


def route(a: tuple, b: tuple) -> list[tuple[str, tuple]]:
    """Station-to-station route as moves: back off, go (around tables) to the approach point,
    face B, step in. Deterministic: same stations, same route."""
    back = (*se2(*a, -RETREAT, 0.0), a[2])
    approach = (*se2(*b, -RETREAT, 0.0), b[2])
    vias = detour(back, approach, table_rects())
    return (
        [("line", back)]
        + [("goto", (*v, 0.0)) for v in vias]
        + [("goto", approach), ("face", b[2]), ("line", b)]
    )


def body_waypoints(start: tuple, moves: list, g: Gait) -> list[tuple[float, float, float]]:
    """Body poses, one per footstep. 'line' keeps the heading (forward or backward), 'goto' turns
    toward the target and walks, 'face' turns in place."""
    x, y, yaw = start
    pts = [(x, y, yaw)]

    def turn_to(target: float) -> None:
        nonlocal yaw
        while abs(wrap(target - yaw)) > 1e-6:
            yaw += max(-g.turn_per_step, min(g.turn_per_step, wrap(target - yaw)))
            pts.append((x, y, yaw))

    def walk_to(tx: float, ty: float) -> None:
        nonlocal x, y
        n = max(1, math.ceil(math.hypot(tx - x, ty - y) / g.step_advance))
        x0, y0 = x, y
        for i in range(1, n + 1):
            x, y = x0 + (tx - x0) * i / n, y0 + (ty - y0) * i / n
            pts.append((x, y, yaw))

    for kind, arg in moves:
        if kind == "line":
            walk_to(arg[0], arg[1])
        elif kind == "goto":
            turn_to(math.atan2(arg[1] - y, arg[0] - x))
            walk_to(arg[0], arg[1])
        elif kind == "face":
            turn_to(arg)
    pts.append(pts[-1])  # final step brings the trailing foot alongside
    return pts


def footstep_plan(start: tuple, moves: list, g: Gait) -> list[tuple]:
    """Steps: (swing side, foot start, foot end, body start, body end); feet are (x, y, yaw)."""
    wps = body_waypoints(start, moves, g)
    feet = {
        s: (*se2(*wps[0], 0.0, sg * FOOT_Y), wps[0][2]) for s, sg in (("left", 1), ("right", -1))
    }
    steps, side = [], "left"
    for k in range(1, len(wps)):
        # lead with the foot on the side the body is turning or moving toward
        dyaw = wrap(wps[k][2] - wps[k - 1][2])
        if k == 1 or abs(dyaw) > 1e-6:
            side = "left" if dyaw >= 0 else "right"
            if k > 1 and steps and steps[-1][0] == side:
                side = "right" if side == "left" else "left"
        sg = 1 if side == "left" else -1
        end = (*se2(*wps[k], 0.0, sg * FOOT_Y), wps[k][2])
        steps.append((side, feet[side], end, wps[k - 1], wps[k]))
        feet[side] = end
        side = "right" if side == "left" else "left"
    # close: make sure both feet end beside the final body pose
    for s, sg in (("left", 1), ("right", -1)):
        end = (*se2(*wps[-1], 0.0, sg * FOOT_Y), wps[-1][2])
        if math.dist(feet[s][:2], end[:2]) > 1e-4 or abs(wrap(feet[s][2] - end[2])) > 1e-4:
            steps.append((s, feet[s], end, wps[-1], wps[-1]))
            feet[s] = end
    return steps


def trajectory(steps: list, g: Gait) -> list[tuple]:
    """Per control tick: pelvis (x, y, z, yaw), left foot, right foot (x, y, z, yaw), phase, step,
    arm-swing value in [-1, 1] (+ = left arm forward)."""
    feet = {}
    for side, start, *_ in steps:
        feet.setdefault(side, start)
    ticks, n_tick = [], round(g.step_time / CTRL_DT)
    for i, (side, f0, f1, b0, b1) in enumerate(steps):
        stance = "right" if side == "left" else "left"
        sg_st = 1 if stance == "left" else -1
        moving = math.dist(f0[:2], f1[:2]) > 1e-4 or abs(wrap(f1[2] - f0[2])) > 1e-4
        for j in range(n_tick):
            s = j / n_tick
            ss = smooth((s - g.double_support) / (1 - g.double_support))
            bs = smooth(s)
            byaw = b0[2] + wrap(b1[2] - b0[2]) * bs
            px, py = se2(
                b0[0] + (b1[0] - b0[0]) * bs,
                b0[1] + (b1[1] - b0[1]) * bs,
                byaw,
                0.0,
                g.sway * math.sin(math.pi * s) * sg_st * moving,
            )
            lift = g.lift * math.sin(math.pi * ss) * (s > g.double_support) * moving
            sw = (
                f0[0] + (f1[0] - f0[0]) * ss,
                f0[1] + (f1[1] - f0[1]) * ss,
                ANKLE_Z + lift,
                f0[2] + wrap(f1[2] - f0[2]) * ss,
            )
            cur = {side: sw, stance: (*feet[stance][:2], ANKLE_Z, feet[stance][2])}
            swing = math.sin(math.pi * s) * (1 if side == "right" else -1) * moving
            phase = "double_support" if s <= g.double_support else f"swing_{side}"
            ticks.append(((px, py, PELVIS_Z, byaw), cur["left"], cur["right"], phase, i, swing))
        feet[side] = f1
    return ticks


def build_scene() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    # the robot file carries its own demo scene (black sky, checker floor, one light): replace it
    for el in [spec.geom("floor"), *spec.lights, *spec.textures, *spec.materials]:
        el.delete()
    spec.option.timestep = DT
    # base and legs are kinematic (IK puts the soles exactly on the floor), so their geoms do not
    # collide: contact forces on overwritten DOFs only destabilise the physical upper body
    for geom in spec.geoms:
        body = geom.parent.name
        if body == "pelvis" or any(k in body for k in ("hip", "knee", "ankle")):
            geom.contype, geom.conaffinity = 0, 0
    # light finger and wrist links are unstable under explicit PD at 2 ms: add motor-like armature
    for joint in spec.joints:
        if "hand" in joint.name:
            joint.armature, joint.damping = 0.005, 0.05
        elif any(k in joint.name for k in ("wrist", "elbow", "shoulder", "waist")):
            joint.armature = max(joint.armature, 0.02)
    q = spec.visual.quality
    q.shadowsize, q.offsamples = 4096, 8
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    hl = spec.visual.headlight
    hl.ambient, hl.diffuse, hl.specular = [0.32] * 3, [0.35] * 3, [0.05] * 3
    T, B = mujoco.mjtTexture, mujoco.mjtBuiltin
    spec.add_texture(
        name="sky",
        type=T.mjTEXTURE_SKYBOX,
        builtin=B.mjBUILTIN_GRADIENT,
        rgb1=[0.92, 0.93, 0.95],
        rgb2=[0.62, 0.66, 0.72],
        width=512,
        height=3072,
    )
    spec.add_texture(
        name="floor",
        type=T.mjTEXTURE_2D,
        builtin=B.mjBUILTIN_CHECKER,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=[0.78, 0.78, 0.76],
        rgb2=[0.74, 0.74, 0.72],
        markrgb=[0.6, 0.6, 0.6],
        width=512,
        height=512,
    )
    mat = spec.add_material(name="floor", texrepeat=[10, 10], texuniform=True, reflectance=0.12)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor"
    spec.add_material(name="wood", rgba=[0.55, 0.38, 0.24, 1], reflectance=0.05, shininess=0.3)
    spec.add_material(name="steel", rgba=[0.55, 0.57, 0.6, 1], reflectance=0.3, shininess=0.8)
    spec.add_material(name="wall", rgba=[0.88, 0.88, 0.86, 1])
    G = mujoco.mjtGeom
    wb = spec.worldbody
    wb.add_geom(name="floor", type=G.mjGEOM_PLANE, size=[0, 0, 0.05], material="floor")
    for name, pos, size in (
        ("wall_n", [1.2, 4.2, 1.5], [3.6, 0.05, 1.5]),
        ("wall_e", [4.8, 1.0, 1.5], [0.05, 3.2, 1.5]),
    ):
        wb.add_geom(name=name, type=G.mjGEOM_BOX, pos=pos, size=size, material="wall")
    wb.add_light(
        name="sun",
        pos=[2.0, -1.0, 5.0],
        dir=[-0.2, 0.35, -1.0],
        directional=True,
        castshadow=True,
        diffuse=[0.55] * 3,
        specular=[0.15] * 3,
    )
    wb.add_light(
        name="fill",
        pos=[0.5, 2.0, 3.0],
        dir=[0.3, -0.2, -1.0],
        castshadow=False,
        diffuse=[0.25] * 3,
        specular=[0.0] * 3,
    )
    for st, (sx, sy, syaw) in STATIONS.items():
        tx, ty = se2(sx, sy, syaw, TABLE_GAP + 0.22, 0.0)
        t = wb.add_body(
            name=f"table_{st}", pos=[tx, ty, 0], quat=[math.cos(syaw / 2), 0, 0, math.sin(syaw / 2)]
        )
        t.add_geom(
            type=G.mjGEOM_BOX, pos=[0, 0, TABLE_H - 0.02], size=[0.22, 0.45, 0.02], material="wood"
        )
        for lx in (-0.18, 0.18):
            for ly in (-0.4, 0.4):
                t.add_geom(
                    type=G.mjGEOM_BOX,
                    pos=[lx, ly, (TABLE_H - 0.04) / 2],
                    size=[0.02, 0.02, (TABLE_H - 0.04) / 2],
                    material="steel",
                )
    ax, ay = se2(*STATIONS["A"], TABLE_GAP + 0.12, -0.12)
    box = wb.add_body(name="box", pos=[ax, ay, TABLE_H + 0.03])
    box.add_freejoint()
    box.add_geom(type=G.mjGEOM_BOX, size=[0.03, 0.03, 0.03], rgba=[0.8, 0.2, 0.15, 1], mass=0.1)
    bx, by = se2(*STATIONS["B"], TABLE_GAP + 0.12, 0.0)
    b = wb.add_body(
        name="bin",
        pos=[bx, by, TABLE_H],
        quat=[math.cos(STATIONS["B"][2] / 2), 0, 0, math.sin(STATIONS["B"][2] / 2)],
    )
    for pos, size in (
        ([0, 0, 0.005], [0.09, 0.12, 0.005]),
        ([0.09, 0, 0.04], [0.005, 0.12, 0.04]),
        ([-0.09, 0, 0.04], [0.005, 0.12, 0.04]),
        ([0, 0.12, 0.04], [0.09, 0.005, 0.04]),
        ([0, -0.12, 0.04], [0.09, 0.005, 0.04]),
    ):
        b.add_geom(type=G.mjGEOM_BOX, pos=pos, size=size, rgba=[0.15, 0.35, 0.75, 1])
    return spec


def joint_qadr(model: mujoco.MjModel, name: str) -> int:
    return int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])


def posture_targets(model: mujoco.MjModel, swing: float = 0.0, g: Gait | None = None) -> np.ndarray:
    q = model.qpos0.copy()
    amp = g.arm_swing if g else 0.0
    for side, sg in (("left", 1), ("right", -1)):
        for j, v in ARM_POSE.items():
            q[joint_qadr(model, f"{side}_{j}_joint")] = v * (sg if "roll" in j else 1)
        q[joint_qadr(model, f"{side}_shoulder_pitch_joint")] -= amp * swing * sg
        for j, v in LEG_POSE.items():
            q[joint_qadr(model, f"{side}_{j}_joint")] = v
    return q


def frame_target(x: float, y: float, z: float, yaw: float) -> mink.SE3:
    return mink.SE3.from_rotation_and_translation(mink.SO3.from_z_radians(yaw), np.array([x, y, z]))


class Walker:
    """Whole-body IK for the gait: pelvis, feet and torso frames plus a posture task."""

    def __init__(self, model: mujoco.MjModel, g: Gait):
        self.model, self.g = model, g
        self.cfg = mink.Configuration(model)
        self.posture = mink.PostureTask(model, cost=np.full(model.nv, 0.05))
        q = posture_targets(model)
        q[2] = PELVIS_Z
        self.cfg.update(q)
        self.tasks = {
            "pelvis": mink.FrameTask("pelvis", "body", position_cost=50.0, orientation_cost=20.0),
            "left": mink.FrameTask(
                "left_ankle_roll_link", "body", position_cost=50.0, orientation_cost=10.0
            ),
            "right": mink.FrameTask(
                "right_ankle_roll_link", "body", position_cost=50.0, orientation_cost=10.0
            ),
            "torso": mink.FrameTask("torso_link", "body", position_cost=0.0, orientation_cost=5.0),
        }
        self.limits = [mink.ConfigurationLimit(model)]

    def solve(self, pel, lf, rf, swing: float, iters: int = 4) -> tuple[np.ndarray, dict]:
        self.tasks["pelvis"].set_target(frame_target(*pel))
        self.tasks["left"].set_target(frame_target(*lf))
        self.tasks["right"].set_target(frame_target(*rf))
        self.tasks["torso"].set_target(frame_target(pel[0], pel[1], 1.0, pel[3]))
        self.posture.set_target(posture_targets(self.model, swing, self.g))
        for _ in range(iters):
            v = mink.solve_ik(
                self.cfg,
                [*self.tasks.values(), self.posture],
                CTRL_DT,
                "daqp",
                1e-3,
                limits=self.limits,
            )
            self.cfg.integrate_inplace(v, CTRL_DT)
        err = {
            k: float(np.linalg.norm(self.tasks[k].compute_error(self.cfg)[:3]))
            for k in ("pelvis", "left", "right")
        }
        return self.cfg.q.copy(), err


def split_dofs(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Kinematic part (free base + legs) and physical part (waist, arms, hands) of the robot,
    as qpos and qvel index arrays."""
    kin_q, kin_v, phys = list(range(7)), list(range(6)), []
    for i in range(model.nu):
        j = model.actuator_trnid[i, 0]
        name = model.joint(j).name
        if any(k in name for k in ("hip", "knee", "ankle")):
            kin_q.append(model.jnt_qposadr[j])
            kin_v.append(model.jnt_dofadr[j])
        else:
            phys.append(i)
    return np.array(kin_q), np.array(kin_v), np.array(phys), np.array(phys)


def pd_gains(model: mujoco.MjModel, acts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    kp, kd = np.zeros(len(acts)), np.zeros(len(acts))
    for n, i in enumerate(acts):
        name = model.joint(model.actuator_trnid[i, 0]).name
        kp[n], kd[n] = (
            (3, 0.05)
            if "hand" in name
            else (20, 0.5)
            if "wrist" in name
            else (300, 8)
            if "waist" in name
            else (80, 3)
        )
    return kp, kd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("data/g1_stations/walk02"))
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = build_scene().compile()
    data = mujoco.MjData(model)
    g = Gait()
    steps = footstep_plan(STATIONS["A"], route(STATIONS["A"], STATIONS["B"]), g)
    ticks = trajectory(steps, g)
    hold_end = [(ticks[-1][0], ticks[-1][1], ticks[-1][2], "arrived", len(steps), 0.0)] * 50
    hold_start = [(ticks[0][0], ticks[0][1], ticks[0][2], "ready", -1, 0.0)] * 25
    ticks = hold_start + ticks + hold_end

    walker = Walker(model, g)
    for _ in range(15):  # converge on the first pose before anything moves
        q_prev, _ = walker.solve(*ticks[0][:3], 0.0)
    kin_q, kin_v, acts, _ = split_dofs(model)
    act_q = model.jnt_qposadr[model.actuator_trnid[acts, 0]]
    act_v = model.jnt_dofadr[model.actuator_trnid[acts, 0]]
    kp, kd = pd_gains(model, acts)
    data.qpos[: len(q_prev)] = q_prev
    mujoco.mj_forward(model, data)
    pelvis_id = model.body("pelvis").id
    foot_ids = {s: model.body(f"{s}_ankle_roll_link").id for s in ("left", "right")}
    box_id = model.body("box").id
    box0 = data.xpos[box_id].copy()

    renderer = None if args.no_video else mujoco.Renderer(model, 720, 1280)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 3.4, -18, 225.0
    frames, log = [], (args.out / "steps.jsonl").open("w", encoding="utf-8")
    sub = round(CTRL_DT / DT)
    max_ik = {"pelvis": 0.0, "left": 0.0, "right": 0.0}
    max_track = 0.0
    contacts_table = 0
    qv = np.zeros(model.nv)
    for k, (pel, lf, rf, phase, step_i, swing) in enumerate(ticks):
        q_next, ik_err = walker.solve(pel, lf, rf, swing)
        for key in max_ik:
            max_ik[key] = max(max_ik[key], ik_err[key])
        mujoco.mj_differentiatePos(model, qv, CTRL_DT, q_prev, q_next)
        for s in range(1, sub + 1):
            a = s / sub
            q_int = q_prev.copy()
            mujoco.mj_integratePos(model, q_int, qv, CTRL_DT * a)
            data.qpos[kin_q] = q_int[kin_q]  # kinematic base and legs
            data.qvel[kin_v] = qv[kin_v]
            tau = kp * (q_next[act_q] - data.qpos[act_q]) - kd * data.qvel[act_v]
            data.ctrl[:] = 0
            data.ctrl[acts] = tau + data.qfrc_bias[act_v]
            mujoco.mj_step(model, data)
        q_prev = q_next
        track = float(np.max(np.abs(data.qpos[act_q] - q_next[act_q])))
        max_track = max(max_track, track)
        for c in data.contact[: data.ncon]:
            b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
            names = {model.body(b1).name, model.body(b2).name}
            if any(n.startswith("table") for n in names) and not names & {"box", "bin", "world"}:
                contacts_table += 1
        log.write(
            json.dumps(
                {
                    "t": round(k * CTRL_DT, 2),
                    "phase": phase,
                    "step": step_i,
                    "pelvis_target": np.round(pel, 3).tolist(),
                    "pelvis": np.round(data.xpos[pelvis_id], 3).tolist(),
                    "feet": {s: np.round(data.xpos[foot_ids[s]], 3).tolist() for s in foot_ids},
                    "ik_err_m": {s: round(v, 4) for s, v in ik_err.items()},
                    "upper_body_track_rad": round(track, 4),
                }
            )
            + "\n"
        )
        if renderer is not None and k % 2 == 0:  # 25 fps
            p = data.xpos[pelvis_id]
            cam.lookat[:] = [p[0], p[1], 0.75]
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render())
    log.close()

    end = data.xpos[pelvis_id]
    gx, gy, gyaw = STATIONS["B"]
    summary = {
        "robot": ROBOT_XML.name,
        "route": "A -> back off -> approach B -> face -> step in",
        "gait": asdict(g),
        "footsteps": len(steps),
        "duration_s": round(len(ticks) * CTRL_DT, 2),
        "arrival_error_m": round(float(math.hypot(end[0] - gx, end[1] - gy)), 4),
        "max_ik_error_m": {k: round(v, 4) for k, v in max_ik.items()},
        "max_upper_body_tracking_rad": round(max_track, 4),
        "robot_table_contact_ticks": contacts_table,
        "box_moved_m": round(float(np.linalg.norm(data.xpos[box_id] - box0)), 4),
        "balance": "not simulated: base and legs kinematic from IK; "
        "waist, arms, hands and objects physical",
        "learned_components": "none",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))
    if renderer is not None:
        imageio.mimwrite(args.out / "walk.mp4", frames, fps=25, macro_block_size=8)
        ov = mujoco.MjvCamera()
        ov.lookat[:], ov.distance, ov.azimuth, ov.elevation = [1.4, 1.2, 0.5], 6.0, 225, -35
        renderer.update_scene(data, camera=ov)
        imageio.imwrite(args.out / "overview.png", renderer.render())


if __name__ == "__main__":
    main()
