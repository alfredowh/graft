"""G1 humanoid manipulation station in MuJoCo: scene, Cartesian wrist control, Dex3 hand, cameras.

One work cell for the bowl-to-plate task (LIBERO's akita black bowl and plate on a table in front
of a standing Unitree G1 29-DoF with Dex3 hands), shared by the code policy, the human-demo
retargeting, data collection, SmolVLA evaluation, the behavior tree and the twin.

Control interface (embodiment-neutral, Cartesian): an action is the right-hand TCP target pose
(the pinch point between thumb and fingers) in the robot base frame (pelvis at standing height)
as position (3) + rotation 6D (first two columns of the rotation matrix, 6) + hand closure in
[0, 1] (1) = 10 numbers. The state uses the same layout for the measured TCP pose and closure.
A damped-least-squares IK on the right arm (TCP position weighted above orientation) maps the
target to joint targets; joint PD with gravity compensation runs in physics.

Simplifications (logged in every episode's metadata):
- legs and base are kinematic (standing pose from IK), balance is not simulated;
- grasp assist: when the hand closes (closure > 0.5) with its pinch point within
  GRASP_CAPTURE_M of the bowl rim, a weld locks the bowl to the wrist; opening releases it.
  The fingers still close visibly and placement must be accurate, but slip is not simulated.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import g1_stations as st  # noqa: E402

LIBERO_ASSETS = ROOT / "ASPIRE/third_party/LIBERO-PRO/libero/libero/assets/stable_scanned_objects"
TABLE_H = 0.72
TABLE_X = 0.42  # table centre, metres in front of the pelvis
STAND_Z = 0.76  # pelvis height while manipulating
CTRL_HZ = 10  # policy / action rate
DT = 0.002
GRASP_CAPTURE_M = 0.025
PINCH_IN_WRIST = np.array(
    [0.145, 0.05, 0.0]
)  # closed thumb tip / finger pads gap, wrist frame (measured)
RIGHT_ARM = [
    f"right_{j}_joint"
    for j in (
        "shoulder_pitch",
        "shoulder_roll",
        "shoulder_yaw",
        "elbow",
        "wrist_roll",
        "wrist_pitch",
        "wrist_yaw",
    )
]
HAND_OPEN = {
    "thumb_0": 0.0,
    "thumb_1": 0.3,
    "thumb_2": 0.0,
    "middle_0": 0.75,
    "middle_1": 0.75,
    "index_0": 0.75,
    "index_1": 0.75,
}  # fingers pre-curled: tips clear the table at the rim
HAND_CLOSED = {
    "thumb_0": 0.0,
    "thumb_1": -0.2,
    "thumb_2": -1.1,
    "middle_0": 1.1,
    "middle_1": 1.1,
    "index_0": 1.1,
    "index_1": 1.1,
}
HOME_TCP = np.array(
    [0.33, -0.15, 0.07]
)  # base frame, fingers down, above the bowl area (reachable)
_HOME_Q: dict[str, np.ndarray] = {}
ROT_W = 0.03  # orientation weight in the IK (metres per radian)
SHOULDER_ROLL_MAX = 0.0  # right shoulder roll toward the body, measured contact at 0.10 rad
CAMERAS = ("head", "wrist")
# stand poses (x, y, yaw) in the world frame. Every table sits TABLE_X in front of its stand pose
# and all face +x, so the base frame at each station is a pure translation of the first one: a
# program written for one workstation's base frame runs unchanged at the other.
WORKSTATIONS = {"workstation": (0.0, 0.0, 0.0), "workstation_2": (0.0, 1.6, 0.0)}
IMG = 256


def rot6d(R: np.ndarray) -> np.ndarray:
    return np.concatenate([R[:, 0], R[:, 1]])


def from_rot6d(v: np.ndarray) -> np.ndarray:
    a, b = np.asarray(v[:3], float), np.asarray(v[3:6], float)
    x = a / (np.linalg.norm(a) + 1e-9)
    b = b - x * (x @ b)
    y = b / (np.linalg.norm(b) + 1e-9)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def grasp_rotation(inward: np.ndarray) -> np.ndarray:
    """Wrist rotation for a rim pinch: fingers (wrist +x) point down, the palm side (wrist +y)
    faces the bowl centre, so the thumb goes inside the rim and the fingers outside."""
    x = np.array([0.0, 0.0, -1.0])
    y = np.array([inward[0], inward[1], 0.0])
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], axis=1)


@dataclass
class Layout:
    """Object placement on the table, in the base frame (x forward, y left)."""

    bowl_xy: tuple[float, float] = (0.34, -0.22)
    plate_xy: tuple[float, float] = (0.34, -0.05)
    bowl_yaw: float = 0.0
    bowl_dz: float = 0.0  # extra height (e.g. resting on the plate in a twin)
    # upright | upside_down | on_side (opening towards bowl_side_dir, a base-frame yaw in rad)
    bowl_pose: str = "upright"
    bowl_side_dir: float = math.pi  # on its side: opening faces the robot by default
    plate_dz: float = 0.0  # extra height (e.g. the plate leaning on the bowl)
    plate_quat: tuple | None = None  # world orientation (w, x, y, z), None = flat

    @staticmethod
    def sample(rng: np.random.Generator) -> Layout:
        """Bowl and plate centres inside the measured reach map (IK error about 1.5 cm or less for
        a near-side rim pinch with fingers down and shoulder roll capped: x 0.29-0.41,
        y -0.30 to -0.05 m)."""
        while True:
            b = (rng.uniform(0.30, 0.38), rng.uniform(-0.27, -0.16))
            p = (rng.uniform(0.30, 0.38), rng.uniform(-0.07, -0.02))
            if math.dist(b, p) > 0.12:
                return Layout(b, p, float(rng.uniform(-math.pi, math.pi)))


def sample_recovery_layout(rng: np.random.Generator) -> Layout:
    """Post-failure layouts: the bowl anywhere reachable on the table but not on the plate (where a
    slip or a push leaves it), including the gap between the usual start area and the plate."""
    p = (rng.uniform(0.30, 0.38), rng.uniform(-0.07, -0.02))
    while True:
        b = (rng.uniform(0.29, 0.40), rng.uniform(-0.28, 0.0))
        if math.dist(b, p) > 0.11:
            return Layout(b, p, float(rng.uniform(-math.pi, math.pi)))


def build_scene(
    layout: Layout, extra_objects: list[dict] | None = None, cell: list[dict] | None = None
) -> mujoco.MjSpec:
    """The cell. `cell` lists the workstations and their tasks (tools/g1/tasks.py); None is the
    original one-table bowl-to-plate cell (unchanged, so the SmolVLA cameras see the training
    scene)."""
    from tools.g1 import tasks as K  # tasks builds on this module

    cell = K.normalize_cell(cell)
    bowl_ws = next((w for w in cell if w["task"] == "bowl_to_plate"), None)
    spec = mujoco.MjSpec.from_file(str(st.ROBOT_XML))
    for el in [spec.geom("floor"), *spec.lights, *spec.textures, *spec.materials]:
        el.delete()
    spec.option.timestep = DT
    for geom in spec.geoms:
        body = geom.parent.name
        if body == "pelvis" or any(k in body for k in ("hip", "knee", "ankle")):
            geom.contype, geom.conaffinity = 0, 0
    for joint in spec.joints:
        if "hand" in joint.name:
            joint.armature, joint.damping = 0.005, 0.05
        elif any(k in joint.name for k in ("wrist", "elbow", "shoulder", "waist")):
            joint.armature = max(joint.armature, 0.02)
    q = spec.visual.quality
    q.shadowsize, q.offsamples = 4096, 8
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
    spec.visual.headlight.ambient = [0.32] * 3
    spec.visual.headlight.diffuse = [0.35] * 3
    spec.visual.headlight.specular = [0.05] * 3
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
    G = mujoco.mjtGeom
    wb = spec.worldbody
    wb.add_geom(name="floor", type=G.mjGEOM_PLANE, size=[0, 0, 0.05], material="floor")
    wb.add_light(
        name="sun",
        pos=[1.0, -1.0, 4.0],
        dir=[-0.2, 0.3, -1.0],
        directional=True,
        castshadow=True,
        diffuse=[0.55] * 3,
        specular=[0.15] * 3,
    )
    wb.add_light(
        name="fill",
        pos=[0.5, 1.0, 2.5],
        dir=[0.0, -0.3, -1.0],
        castshadow=False,
        diffuse=[0.25] * 3,
        specular=[0.0] * 3,
    )
    for k, ws in enumerate(cell):
        ox, oy, _ = WORKSTATIONS[ws["id"]]
        t = wb.add_body(name="table" if k == 0 else f"table_{k + 1}", pos=[ox + TABLE_X, oy, 0])
        t.add_geom(
            name="table_top" if k == 0 else f"table_top_{k + 1}",
            type=G.mjGEOM_BOX,
            pos=[0, 0, TABLE_H - 0.02],
            size=[0.2, 0.4, 0.02],
            material="wood",
        )
        for lx in (-0.16, 0.16):
            for ly in (-0.36, 0.36):
                t.add_geom(
                    type=G.mjGEOM_BOX,
                    pos=[lx, ly, (TABLE_H - 0.04) / 2],
                    size=[0.02, 0.02, (TABLE_H - 0.04) / 2],
                    material="steel",
                )
    bowl_o = WORKSTATIONS[bowl_ws["id"]] if bowl_ws else (0.0, 0.0, 0.0)
    for name, xy, yaw in (
        (("bowl", layout.bowl_xy, layout.bowl_yaw), ("plate", layout.plate_xy, 0.0))
        if bowl_ws
        else ()
    ):
        asset = "akita_black_bowl" if name == "bowl" else "plate"
        child = mujoco.MjSpec.from_file(str(LIBERO_ASSETS / asset / f"{asset}.xml"))
        for el in [
            *child.meshes,
            *child.textures,
        ]:  # paths would resolve against the robot's meshdir
            if el.file:
                el.file = str(LIBERO_ASSETS / asset / el.file)
        pose = layout.bowl_pose if name == "bowl" else "upright"
        quat, dz = bowl_pose_quat(pose, yaw, layout.bowl_side_dir)
        if name == "plate" and layout.plate_quat is not None:
            quat = list(layout.plate_quat)
        frame = wb.add_frame(
            pos=[
                bowl_o[0] + xy[0],
                bowl_o[1] + xy[1],
                TABLE_H + 0.003 + dz + (layout.bowl_dz if name == "bowl" else layout.plate_dz),
            ],
            quat=quat,
        )
        body = frame.attach_body(child.worldbody.first_body().bodies[0], f"{name}_", "")
        body.pos = [0, 0, 0]  # LIBERO keeps a -0.1 m y offset on the inner body
        body.add_freejoint()
        body.name = name
    graspable = ["bowl"] if bowl_ws else []
    for ws in cell:
        graspable += K.add_task_objects(spec, ws, WORKSTATIONS[ws["id"]])
    for obj in extra_objects or []:
        pos = list(obj["pos"])
        pos[0], pos[1] = pos[0] + bowl_o[0], pos[1] + bowl_o[1]  # obstacles: the bowl station
        yaw = float(obj.get("yaw", 0.0))
        quat = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        b = wb.add_body(name=obj["name"], pos=pos, quat=quat)
        b.add_freejoint()
        size = obj.get("size", [0.025] * 3)
        b.add_geom(
            type=G.mjGEOM_BOX,
            size=size,
            rgba=obj.get("rgba", [0.9, 0.7, 0.1, 1]),
            mass=obj.get("mass", 0.05),
        )
        if obj.get("graspable"):  # grasp feature: the top-face centre (like the task boxes)
            b.add_site(name=f"gp_{obj['name']}", pos=[0, 0, size[2]], size=[0.004] * 3)
            graspable.append(obj["name"])
    torso = spec.body("torso_link")
    p = math.radians(62)
    torso.add_camera(
        name="head", pos=[0.12, 0.0, 0.43], fovy=70, xyaxes=[0, -1, 0, math.sin(p), 0, math.cos(p)]
    )
    wrist = spec.body("right_wrist_yaw_link")
    wrist.add_camera(name="wrist", pos=[0.02, -0.05, 0.0], fovy=90, xyaxes=[0, 0, 1, 0.35, 1, 0])
    wrist.add_site(
        name="pinch", pos=PINCH_IN_WRIST.tolist(), size=[0.006, 0.006, 0.006], rgba=[0, 1, 0, 0]
    )
    # grasp assist holds the object, so the right hand does not collide with it (finger contact
    # only pushed and tilted the bowl and fought the weld); the fingers still close visibly
    hand = [
        b.name
        for b in spec.bodies
        if b.name.startswith("right_hand")
        or b.name in ("right_wrist_yaw_link", "right_wrist_pitch_link")
    ]
    # the plate can be grasped at its rim (for clearing a stack), but the hand keeps colliding
    # with it, so runs that never grasp it are unchanged
    welds = graspable + (["plate"] if bowl_ws else [])
    for obj in welds:
        if obj not in ("plate", "bowl"):  # the bowl: collision bits below
            for body in hand:
                spec.add_exclude(bodyname1=body, bodyname2=obj)
        spec.add_equality(
            type=mujoco.mjtEq.mjEQ_WELD,
            name="grasp" if obj == "bowl" else f"grasp_{obj}",
            name1="right_wrist_yaw_link",
            name2=obj,
            objtype=mujoco.mjtObj.mjOBJ_BODY,
            active=False,
            solref=[0.01, 1.0],
        )
    if bowl_ws:
        # hand vs bowl: collision bits instead of a body exclude (which cannot be switched at run
        # time). Hand geoms bit 2 only, the bowl bit 1 only, every other colliding geom bits 1+2:
        # the hand passes through the bowl unless Station.set_bowl_contact(True) adds bit 2 to it
        # (push moves of recovery programs); every other contact pair is unchanged
        for geom in spec.geoms:
            if geom.contype == 0 and geom.conaffinity == 0:
                continue
            body = geom.parent.name
            if body in hand:
                geom.contype = geom.conaffinity = HAND_BIT
            elif body != "bowl":
                geom.contype |= HAND_BIT
                geom.conaffinity |= HAND_BIT
    # pin the scene statistics (extent sets shadow-map scale and clip planes) to the no-decor scene,
    # so the policy cameras render byte-identically with or without the decor
    stat = spec.compile().stat
    spec.stat.extent, spec.stat.center = float(stat.extent), list(stat.center)
    add_decor(spec, [w["id"] for w in cell])
    return spec


HAND_BIT = 2  # collision bit of the right hand; the bowl gets it only while pushed (build_scene)
BOWL_RIM_R, BOWL_RIM_DZ = 0.047, 0.038  # rim circle radius and height above the bowl origin
PLATE_RIM_R, PLATE_RIM_DZ = 0.063, 0.014  # plate edge ring (mesh radius 0.069, height 0.017)
BOWL_LIP_DZ = 0.053  # top of the bowl mesh above its origin
GRIPS = ("production", "wall_normal")
GRIP = "production"  # bowl grasp of the code programs; set per run (bt_spec.run_spec)
BOWL_POSES = ("upright", "upside_down", "on_side")
BOWL_ON_PLATE_MAX_DZ = 0.03  # bowl origin above the plate origin when it rests on the plate


def bowl_pose_quat(pose: str, yaw: float, side_dir: float) -> tuple[list[float], float]:
    """World quaternion (w, x, y, z) and lift above the table for a bowl pose. upside_down: turned
    over about x (rests on its rim); on_side: its opening points along `side_dir`."""
    qz = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    if pose == "upright":
        return qz.tolist(), 0.0
    out = np.zeros(4)
    if pose == "upside_down":
        mujoco.mju_mulQuat(out, np.array([0.0, 1.0, 0.0, 0.0]), qz)
        return out.tolist(), BOWL_RIM_DZ + 0.006
    if pose == "on_side":
        # local +z (the opening) -> world (cos d, sin d, 0): tip about the axis normal to it
        axis = np.array([-math.sin(side_dir), math.cos(side_dir), 0.0])
        q_tip = np.array([math.cos(math.pi / 4), *(math.sin(math.pi / 4) * axis)])
        mujoco.mju_mulQuat(out, q_tip, qz)
        return out.tolist(), BOWL_RIM_R + 0.008
    raise ValueError(f"bowl pose must be one of {BOWL_POSES}")


# ---- grip D ("wall normal"), the best bowl grasp of the orientation study ------------------------
# data/g1_grasp_orient (2026-11-22): a top pinch across the bowl wall at the rim point facing the
# right shoulder, thumb outside, closing axis tilted -20 deg so it is normal to the flared wall,
# pad midpoint 0.044 m above the bowl origin. Captured on 3/3 seeds, about 0.5 mm interpenetration
# (production grip: 8-9 mm), bowl tilt 0.5 deg when lifted (production: 22 deg), no joint near a
# limit. With a one-shot correction of the arm's tracking offset before closing ("trim").
SHOULDER_XY = np.array([0.0, -0.141])  # right shoulder roll link, base frame (measured)
GRIP_D = {"dz": 0.044, "tilt_deg": -20.0, "closure_ref": 0.9}


def _frame(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b - a * (a @ b)
    b /= np.linalg.norm(b)
    return np.stack([a, b, np.cross(a, b)], 1)


def _axis_rot(axis: np.ndarray, deg: float) -> np.ndarray:
    R = np.zeros(9)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), math.radians(deg))
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def pinch_geometry(st: Station, c: float) -> dict:
    """Thumb pad, finger pad, their midpoint and the closing axis (thumb -> fingers) in the wrist
    frame at hand closure c (closest points between the distal thumb and index / middle)."""
    m = st.model
    d = mujoco.MjData(m)
    d.qpos[:] = st.data.qpos
    for k, j in st.hand_j.items():
        d.qpos[m.jnt_qposadr[j]] = HAND_OPEN[k] + c * (HAND_CLOSED[k] - HAND_OPEN[k])
    mujoco.mj_kinematics(m, d)
    Rw, pw = d.xmat[st.wrist_id].reshape(3, 3), d.xpos[st.wrist_id]

    def coll(body: str) -> int:
        bid = m.body(body).id
        return next(g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and m.geom_contype[g])

    th = coll("right_hand_thumb_2_link")
    tp, fp, ft = [], [], np.zeros(6)
    for f in ("right_hand_index_1_link", "right_hand_middle_1_link"):
        mujoco.mj_geomDistance(m, d, th, coll(f), 0.3, ft)
        tp.append(Rw.T @ (ft[:3] - pw))
        fp.append(Rw.T @ (ft[3:] - pw))
    tp, fp = np.mean(tp, 0), np.mean(fp, 0)
    n = fp - tp
    return {"mid": (tp + fp) / 2, "n": n / np.linalg.norm(n)}


def wall_normal_grip(st: Station, bowl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Grip D for an upright bowl whose origin is `bowl` (base frame): the pinch-site target to
    command and the wrist rotation."""
    if not hasattr(st, "_grip_geo"):
        st._grip_geo = pinch_geometry(st, GRIP_D["closure_ref"])
    geo = st._grip_geo
    u = SHOULDER_XY - bowl[:2]
    u /= np.linalg.norm(u)
    pad = np.array(
        [bowl[0] + BOWL_RIM_R * u[0], bowl[1] + BOWL_RIM_R * u[1], bowl[2] + GRIP_D["dz"]]
    )
    R = pinch_rot(st, np.r_[-u, 0.0], GRIP_D["tilt_deg"])
    return pad + R @ (PINCH_IN_WRIST - geo["mid"]), R


def pinch_rot(st: Station, close_dir: np.ndarray, tilt_deg: float = 0.0) -> np.ndarray:
    """Wrist rotation of a palm-down top pinch (grip D's hand shape): the closing axis (thumb to
    finger pads) along the horizontal direction close_dir, tilted by tilt_deg about the
    horizontal axis across it (grip D: -20, normal to the bowl's flared wall)."""
    if not hasattr(st, "_grip_geo"):
        st._grip_geo = pinch_geometry(st, GRIP_D["closure_ref"])
    inward = np.array([close_dir[0], close_dir[1], 0.0])
    inward /= np.linalg.norm(inward)
    tangent = np.cross([0.0, 0.0, 1.0], inward)
    T = _axis_rot(tangent, tilt_deg)
    world = _frame(T @ inward, T @ tangent)
    wrist = _frame(np.asarray(st._grip_geo["n"]), np.array([0.0, 0.0, 1.0]))
    return world @ wrist.T


# top pinch for boxes and generic moves: closing axis straight forward (base +x), level. Measured
# on the pack path (rest, both boxes, lifts, both tray slots, seed 1000): within 1 deg of the
# command everywhere; closing axes 15-30 deg further left are out of reach at the rest pose
TOP_PINCH_DIR_DEG = 0.0
TOP_PINCH_DIR_RANGE_DEG = (-45.0, 10.0)  # reachable closing-axis directions (box alignment)


def top_pinch_rot(st: Station, dir_deg: float = TOP_PINCH_DIR_DEG) -> np.ndarray:
    a = math.radians(float(np.clip(dir_deg, *TOP_PINCH_DIR_RANGE_DEG)))
    return pinch_rot(st, np.array([math.cos(a), math.sin(a)]))


# pack station: one wrist orientation from approach to retreat, the palm-down top pinch (closing
# axis forward, across the boxes' long sides; fingers-down was out of reach above the boxes and a
# tilted fingers-down bent the wrist up and forward); the hand rests low in front of the boxes
PACK_REST_TCP = np.array([0.26, -0.30, 0.04])
TURN_RAD_S = 0.8  # wrist turn rate for a large orientation change
BIG_TURN_RAD = math.radians(90)  # larger turns: in place first, planned in joint space


def _hint_key(pose9: np.ndarray) -> bytes:
    return np.round(np.asarray(pose9, float), 6).tobytes()


@dataclass
class StepInfo:
    grasped: bool
    bowl_pos: np.ndarray
    plate_pos: np.ndarray
    wrist_err_m: float
    events: list[str] = field(default_factory=list)


class Station:
    """The bowl-to-plate cell with a standing G1; step() takes a 10-D Cartesian action."""

    def __init__(
        self,
        layout: Layout,
        render: bool = True,
        extra_objects: list[dict] | None = None,
        cell: list[dict] | None = None,
    ):
        from tools.g1 import tasks as K

        self.layout = layout
        self.cell = K.normalize_cell(cell)
        self.model = build_scene(layout, extra_objects, self.cell).compile()
        self.extra_names = [o["name"] for o in extra_objects or []]
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.arm_q = np.array([m.jnt_qposadr[m.joint(n).id] for n in RIGHT_ARM])
        self.arm_v = np.array([m.jnt_dofadr[m.joint(n).id] for n in RIGHT_ARM])
        self.hand_j = {k: m.joint(f"right_hand_{k}_joint").id for k in HAND_OPEN}
        self.wrist_id = m.body("right_wrist_yaw_link").id
        has_bowl = any(w["task"] == "bowl_to_plate" for w in self.cell)
        self.bowl_id = m.body("bowl").id if has_bowl else None
        self.plate_id = m.body("plate").id if has_bowl else None
        self.pinch_sid = m.site("pinch").id
        # graspable body -> weld id; "grasp" is the bowl's (faults and the human gate use eq_id)
        self.grasp_eq = {
            m.body(m.eq_obj2id[e]).name: e
            for e in range(m.neq)
            if m.equality(e).name.startswith("grasp")
        }
        self.eq_id = self.grasp_eq.get("bowl", -1)
        self.bowl_geoms = (
            [g for g in range(m.ngeom) if m.geom_bodyid[g] == self.bowl_id and m.geom_contype[g]]
            if has_bowl
            else []
        )
        self.bowl_contact = False  # the open hand pushes the bowl (push moves only)
        self.held: str | None = None  # name of the held object
        self.grasped = False
        self.grasp_blocked = False
        self.closure = 0.0
        # standing pose: IK on legs (base fixed at STAND_Z), then kinematic forever
        walker = st.Walker(m, st.Gait())
        for _ in range(20):
            q0, _ = walker.solve(
                (0, 0, STAND_Z, 0),
                (0, st.FOOT_Y, st.ANKLE_Z, 0),
                (0, -st.FOOT_Y, st.ANKLE_Z, 0),
                0.0,
            )
        self.q_stand = q0
        nq_robot = len(q0)
        self.data.qpos[:nq_robot] = q0
        self.kin_q, self.kin_v, self.acts, _ = st.split_dofs(m)
        self.act_q = m.jnt_qposadr[m.actuator_trnid[self.acts, 0]]
        self.act_v = m.jnt_dofadr[m.actuator_trnid[self.acts, 0]]
        self.kp, self.kd = st.pd_gains(m, self.acts)
        for n, i in enumerate(self.acts):  # stiffer right arm so the wrist tracks the IK target
            name = m.joint(m.actuator_trnid[i, 0]).name
            if name in RIGHT_ARM:
                self.kp[n], self.kd[n] = (60.0, 2.0) if "wrist" in name else (250.0, 8.0)
        self.q_target = q0.copy()
        mujoco.mj_forward(m, self.data)
        self.base = self.data.body("pelvis").xpos.copy()  # base frame origin (no rotation)
        self.ik_data = mujoco.MjData(m)
        self.q_ref = None
        self.ik_lo = m.jnt_range[[m.joint(n).id for n in RIGHT_ARM], 0].copy()
        self.ik_hi = m.jnt_range[[m.joint(n).id for n in RIGHT_ARM], 1].copy()
        self.ik_hi[1] = (
            SHOULDER_ROLL_MAX  # beyond this the upper arm hits the torso (self-collision)
        )
        self.grasp_rot = grasp_rotation(np.array([1.0, 0.0]))  # near-side rim pinch, fingers down
        self.grip = GRIP
        self.q_target[self.arm_q] = self.home_q()
        ws0 = next((w for w in self.cell if w["id"] == "workstation"), None)
        self.set_rest(ws0["task"] if ws0 else None)
        self.q_target[self.arm_q] = self.rest_arm()
        self.q_ref = self.q_target[self.arm_q].copy()
        self.data.qpos[self.arm_q] = self.q_target[self.arm_q]
        mujoco.mj_forward(m, self.data)
        self.renderer = mujoco.Renderer(m, IMG, IMG) if render else None
        for _ in range(100):  # settle objects
            self._physics(self.q_target)

    # ---- frames ----
    def to_base(self, p_world: np.ndarray) -> np.ndarray:
        return np.asarray(p_world) - self.base

    def to_world(self, p_base: np.ndarray) -> np.ndarray:
        return np.asarray(p_base) + self.base

    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        d = self.data
        return self.to_base(d.site_xpos[self.pinch_sid]), d.xmat[self.wrist_id].reshape(3, 3).copy()

    def state(self) -> np.ndarray:
        p, R = self.tcp_pose()
        return np.concatenate([p, rot6d(R), [self.closure]]).astype(np.float32)

    def objects(self) -> dict[str, np.ndarray]:
        """Bowl and plate in the base frame (empty when no workstation has the bowl task)."""
        d = self.data
        if self.bowl_id is None:
            return {}
        return {
            "bowl": self.to_base(d.xpos[self.bowl_id]),
            "plate": self.to_base(d.xpos[self.plate_id]),
        }

    def body_xyz(self, name: str) -> np.ndarray:
        return self.to_base(self.data.xpos[self.model.body(name).id])

    # ---- control ----
    def ik(self, p_base: np.ndarray, R: np.ndarray, iters: int = 30) -> tuple[np.ndarray, float]:
        """Damped least squares on the 7 right-arm joints for the TCP (pinch site) pose."""
        m, d = self.model, self.ik_data
        d.qpos[:] = self.data.qpos
        d.qpos[self.arm_q] = self.q_target[self.arm_q]
        target = self.to_world(p_base)
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        err_n = 1.0
        for it in range(iters + 15):
            w_rot = (
                ROT_W if it < iters else 0.0
            )  # last 15: position only (joint limits stall the mix)
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            cur_p = d.site_xpos[self.pinch_sid]
            cur_R = d.xmat[self.wrist_id].reshape(3, 3)
            e_p = target - cur_p
            e_R = 0.5 * (
                np.cross(cur_R[:, 0], R[:, 0])
                + np.cross(cur_R[:, 1], R[:, 1])
                + np.cross(cur_R[:, 2], R[:, 2])
            )
            err_n = float(np.linalg.norm(e_p))
            if err_n < 1e-4 and (w_rot == 0 or np.linalg.norm(e_R) < 1e-3):
                break
            # weighted DLS with a small orientation weight: the TCP position dominates; where the
            # fingers-down orientation is infeasible (hand high above the table) the hand tilts
            mujoco.mj_jacSite(m, d, jacp, jacr, self.pinch_sid)
            J = np.vstack([jacp[:, self.arm_v], w_rot * jacr[:, self.arm_v]])
            Jpinv = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Jpinv @ np.concatenate([e_p, w_rot * e_R])
            if self.q_ref is not None:  # weak pull keeps one arm configuration branch
                dq += (np.eye(len(dq)) - Jpinv @ J) @ (0.05 * (self.q_ref - d.qpos[self.arm_q]))
            dq *= min(
                1.0, 0.2 / (np.abs(dq).max() + 1e-9)
            )  # uniform scale keeps the step's direction
            q = d.qpos[self.arm_q] + dq
            d.qpos[self.arm_q] = np.clip(q, self.ik_lo, self.ik_hi)
        return d.qpos[self.arm_q].copy(), err_n

    def home_q(self) -> np.ndarray:
        """Arm joints for HOME_TCP with fingers down, reached by IK continuation from the
        relaxed standing arm (a direct solve gets stuck in local minima)."""
        if "q" not in _HOME_Q:
            d = self.ik_data
            d.qpos[:] = self.data.qpos
            mujoco.mj_kinematics(self.model, d)
            start = self.to_base(d.site_xpos[self.pinch_sid]).copy()
            for k in range(1, 31):
                q, _ = self.ik(start + k / 30 * (HOME_TCP - start), self.grasp_rot, iters=40)
                self.q_target[self.arm_q] = q
            _HOME_Q["q"] = self.q_target[self.arm_q].copy()
        return _HOME_Q["q"].copy()

    def home_action(self) -> np.ndarray:
        return np.concatenate([HOME_TCP, rot6d(self.rest_rot), [0.0]])

    def set_rest(self, task: str | None) -> None:
        """The arm's resting wrist orientation at the home pose for a workstation's task: with
        grip D at the bowl workstation, grip D's orientation for the bowl where it stands now (the
        hand is already turned for the grasp and never turns in view); at the pack station a fixed
        palm-down top pinch held through every pick (top_pinch_rot) and a low resting
        pose in front of the boxes that also serves the task look; else fingers down at home."""
        self.rest_rot, self.rest_q = self.grasp_rot, None
        self.rest_tcp, self.look_tcp = HOME_TCP, None
        if task == "pack_order":
            R = top_pinch_rot(self)
            q = self.solve_turn(R, PACK_REST_TCP, seed=self.home_q())
            if q is not None:
                self.rest_rot, self.rest_q = R, q
                self.rest_tcp = self.look_tcp = PACK_REST_TCP
        if task == "bowl_to_plate" and self.grip == "wall_normal" and self.bowl_id is not None:
            grasp, R = wall_normal_grip(self, self.objects()["bowl"])
            q = self.solve_turn(R, HOME_TCP, seed=self.home_q())
            if q is None:  # stuck turning at home: turn above the bowl, carry it back to home
                q = self.solve_turn(R, grasp + np.array([0, 0, 0.10]), seed=self.home_q())
                q = None if q is None else self.solve_turn(R, HOME_TCP, seed=q)
            if q is not None:
                self.rest_rot, self.rest_q = R, q

    def rest_arm(self) -> np.ndarray:
        """Arm joints of the resting pose (the fingers-down home unless set_rest chose grip D)."""
        return self.home_q() if self.rest_q is None else self.rest_q.copy()

    def set_bowl_contact(self, on: bool) -> None:
        """Let the right hand touch the bowl (on: it can push or drag it) or pass through it
        (off, the default; the grasp assist then holds it without finger contact)."""
        on = bool(on) and self.held != "bowl"
        m, bits = self.model, 1 | (HAND_BIT * on)
        for g in self.bowl_geoms:
            m.geom_contype[g] = m.geom_conaffinity[g] = bits
        # MuJoCo also prefilters body pairs by the OR of their geoms' bits (compiled)
        m.body_contype[self.bowl_id] = m.body_conaffinity[self.bowl_id] = bits
        self.bowl_contact = on

    def fk(self, q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """TCP position (base frame) and wrist rotation for right-arm joints (robot not moved)."""
        d = self.ik_data
        d.qpos[:] = self.data.qpos
        d.qpos[self.arm_q] = q_arm
        mujoco.mj_kinematics(self.model, d)
        return self.to_base(d.site_xpos[self.pinch_sid]), d.xmat[self.wrist_id].reshape(3, 3).copy()

    def turn_first(
        self, R: np.ndarray, p_to: np.ndarray | None = None
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Poses for a large wrist turn to R (e.g. between grip D and fingers down) along a
        joint-space path: to R at p_to together with the travel when p_to is given (a turn in
        place near the body can leave the arm unable to stretch out), else in place. [] for a
        small turn or when no clean solution is found; the caller then moves as before."""
        from scipy.spatial.transform import Rotation

        p0, R0 = self.fk(self.q_target[self.arm_q])
        ang = float(np.linalg.norm(Rotation.from_matrix(R0.T @ R).as_rotvec()))
        if ang <= BIG_TURN_RAD:
            return []
        steps = ang / TURN_RAD_S * CTRL_HZ
        q1 = None
        if p_to is not None:
            q1 = self.solve_turn(R, p_to)
            if q1 is None:  # from the home arm instead (e.g. back to fingers down)
                q1 = self.solve_turn(R, p_to, seed=self.home_q())
            steps = max(steps, np.linalg.norm(np.asarray(p_to) - p0) / 0.12 * CTRL_HZ)
        if q1 is None:
            q1 = self.solve_turn(R)
        return [] if q1 is None else self.joint_path(q1, int(np.ceil(steps)))

    def solve_turn(
        self, R: np.ndarray, p_to: np.ndarray | None = None, seed: np.ndarray | None = None
    ) -> np.ndarray | None:
        """Right-arm joints for the hand at rotation R and TCP position p_to (default: where it
        is now), or None when no clean solution is found.

        Solved offline (robot not moved) by IK continuation along the slerp (and the straight
        line to p_to) from the current arm target (or from `seed` joints), the null-space pull
        anchored to the start arm, then checked."""
        from scipy.spatial.transform import Rotation, Slerp

        keep, keep_ref = self.q_target.copy(), self.q_ref
        q0 = keep[self.arm_q].copy() if seed is None else np.asarray(seed, float).copy()
        self.q_target[self.arm_q] = q0
        self.q_ref = q0  # null-space pull: stay near the start arm, not the home one
        p0, R0 = self.fk(q0)
        p = self.fk(keep[self.arm_q])[0] if p_to is None else np.asarray(p_to, float)
        slerp = Slerp([0, 1], Rotation.from_matrix([R0, R]))
        for i in range(1, 41):
            pi = p0 + (p - p0) * (i / 40)
            self.q_target[self.arm_q], _ = self.ik(pi, slerp([i / 40]).as_matrix()[0], iters=40)
        for _ in range(5):
            self.q_target[self.arm_q], _ = self.ik(p, R, iters=60)
        q1 = self.q_target[self.arm_q].copy()
        self.q_target[:], self.q_ref = keep, keep_ref
        p1, R1 = self.fk(q1)
        ang = np.linalg.norm(Rotation.from_matrix(R1.T @ R).as_rotvec())
        # orientation tolerance: some poses are not exactly reachable (fingers down near the body
        # tilts ~35 deg); the IK's compromise is still the arm to travel to
        return q1 if np.linalg.norm(p1 - p) < 0.01 and ang < np.radians(45) else None

    def joint_path(self, q1: np.ndarray, steps: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """TCP poses along a smooth joint-space move from the current arm target to q1.

        Used for large wrist turns: a Cartesian slerp of ~170 deg (grip D vs fingers down) passes
        through orientations the arm cannot reach, so the per-step IK lags and then snaps the
        wrist round. Each returned pose's joints are registered as an IK hint, so step() replays
        the planned joints instead of re-solving (the action log stays Cartesian)."""
        q0 = self.q_target[self.arm_q].copy()
        self._ik_hints = {}
        out = []
        for i in range(1, steps + 1):
            u = i / steps
            q = q0 + (q1 - q0) * (u * u * (3 - 2 * u))
            p, R = self.fk(q)
            self._ik_hints[_hint_key(np.concatenate([p, rot6d(R)]))] = q
            out.append((p, R))
        # the online IK's null-space pull keeps the arm where this move leaves it (pulling it back
        # to the home arm would jump the shoulder on the next Cartesian step)
        self.q_ref = np.asarray(q1, float).copy()
        return out

    def _hand_targets(self, closure: float) -> None:
        for k, jid in self.hand_j.items():
            self.q_target[self.model.jnt_qposadr[jid]] = HAND_OPEN[k] + closure * (
                HAND_CLOSED[k] - HAND_OPEN[k]
            )

    def _physics(self, q_target: np.ndarray, n: int = 1) -> None:
        d = self.data
        for _ in range(n):
            d.qpos[self.kin_q] = self.q_stand[self.kin_q]
            d.qvel[self.kin_v] = 0.0
            tau = (
                self.kp * (q_target[self.act_q] - d.qpos[self.act_q]) - self.kd * d.qvel[self.act_v]
            )
            d.ctrl[:] = 0
            d.ctrl[self.acts] = tau + d.qfrc_bias[self.act_v]
            mujoco.mj_step(self.model, d)

    def capture_points(self) -> list[np.ndarray]:
        """Where the grasp assist measures (world): the pinch site; with grip D also the pad
        midpoint at closure 0.9 (where thumb and fingers meet in that grip, as in the
        orientation study). Either one near a grasp feature counts."""
        d = self.data
        pts = [d.site_xpos[self.pinch_sid]]
        if self.grip == "wall_normal":
            if not hasattr(self, "_grip_geo"):
                self._grip_geo = pinch_geometry(self, GRIP_D["closure_ref"])
            Rw = d.xmat[self.wrist_id].reshape(3, 3)
            pts.append(d.xpos[self.wrist_id] + Rw @ self._grip_geo["mid"])
        return pts

    def rim_distance(self) -> float:
        """Pinch point to the bowl rim circle: the nearer of (a) the rim height taken along world
        z, the original assist rule, which the code program assumes and which still catches a
        bowl the arm has tilted on the plate edge (F06 / F08 depend on it), and (b) the rim
        circle in the bowl's own frame, for a bowl that is tipped or upside down."""
        d = self.data
        R = d.xmat[self.bowl_id].reshape(3, 3)
        best = np.inf
        for cp in self.capture_points():
            rel = cp - d.xpos[self.bowl_id]
            world = math.hypot(math.hypot(rel[0], rel[1]) - BOWL_RIM_R, rel[2] - BOWL_RIM_DZ)
            local = R.T @ rel
            own = math.hypot(math.hypot(local[0], local[1]) - BOWL_RIM_R, local[2] - BOWL_RIM_DZ)
            best = min(best, world, own)
        return float(best)

    def foot_distance(self) -> float:
        """Pinch point to the centre of the bowl's foot (its base): a grasp feature when the bowl
        lies upside down (the base is then on top)."""
        d = self.data
        return float(min(np.linalg.norm(cp - d.xpos[self.bowl_id]) for cp in self.capture_points()))

    def plate_rim_distance(self) -> float:
        """Pinch point to the plate's edge ring (plate frame)."""
        d = self.data
        R = d.xmat[self.plate_id].reshape(3, 3)
        best = np.inf
        for cp in self.capture_points():
            local = R.T @ (cp - d.xpos[self.plate_id])
            r = math.hypot(math.hypot(local[0], local[1]) - PLATE_RIM_R, local[2] - PLATE_RIM_DZ)
            best = min(best, r)
        return float(best)

    def grasp_distance(self, name: str) -> float:
        """Pinch point to the object's grasp feature: the bowl rim or foot, the plate's edge,
        else `gp_<name>`."""
        if name == "bowl":
            return min(self.rim_distance(), self.foot_distance())
        if name == "plate":
            return self.plate_rim_distance()
        d = self.data
        gp = d.site_xpos[self.model.site(f"gp_{name}").id]
        return float(min(np.linalg.norm(cp - gp) for cp in self.capture_points()))

    def release(self) -> None:
        """Drop whatever the hand holds (weld off)."""
        if self.held is not None:
            self.data.eq_active[self.grasp_eq[self.held]] = 0
        self.held, self.grasped = None, False

    def _update_grasp(self, events: list[str]) -> None:
        m, d = self.model, self.data
        if (
            self.grasp_blocked and self.closure < 0.5
        ):  # a slip blocks re-grasping until the hand opens
            self.grasp_blocked = False
        if not self.grasped and not self.grasp_blocked and self.closure > 0.5:
            near = min(self.grasp_eq, key=self.grasp_distance, default=None)
            if near is None or self.grasp_distance(near) >= GRASP_CAPTURE_M:
                return
            eq, bid = self.grasp_eq[near], m.body(near).id
            # weld relative pose = object in the wrist frame (MuJoCo weld: body2 relative to body1)
            Rw = d.xmat[self.wrist_id].reshape(3, 3)
            rel_p = Rw.T @ (d.xpos[bid] - d.xpos[self.wrist_id])
            qw, qb, rel_q = np.zeros(4), np.zeros(4), np.zeros(4)
            mujoco.mju_mat2Quat(qw, d.xmat[self.wrist_id])
            mujoco.mju_mat2Quat(qb, d.xmat[bid])
            mujoco.mju_negQuat(qw, qw)
            mujoco.mju_mulQuat(rel_q, qw, qb)
            m.eq_data[eq, 0:3] = 0.0
            m.eq_data[eq, 3:6] = rel_p
            m.eq_data[eq, 6:10] = rel_q
            m.eq_data[eq, 10] = 1.0
            d.eq_active[eq] = 1
            self.grasped, self.held = True, near
            events.append("grasp" if near == "bowl" else f"grasp:{near}")
        elif self.grasped and self.closure < 0.5:
            held = self.held
            self.release()
            events.append("release" if held == "bowl" else f"release:{held}")

    def step(self, action: np.ndarray) -> StepInfo:
        """Apply one 10-D Cartesian TCP action for 1 / CTRL_HZ seconds."""
        action = np.asarray(action, float)
        p, R = action[:3], from_rot6d(action[3:9])
        self.closure = float(np.clip(action[9], 0.0, 1.0))
        hint = getattr(self, "_ik_hints", {}).pop(_hint_key(action[:9]), None)
        if hint is not None:  # a planned joint-space move (joint_path)
            q_arm, err = hint, float(np.linalg.norm(self.fk(hint)[0] - p))
        else:
            q_arm, err = self.ik(p, R)
        self.q_target[self.arm_q] = q_arm
        self._hand_targets(self.closure)
        events: list[str] = []
        sub = round(1 / CTRL_HZ / DT)
        for i in range(sub):
            self._physics(self.q_target)
            if i % 10 == 0:
                self._update_grasp(events)
        o = self.objects()
        z = np.zeros(3)
        return StepInfo(self.grasped, o.get("bowl", z), o.get("plate", z), err, events)

    def success(self) -> dict:
        """Bowl-to-plate truth (empty without the bowl task; tasks.truth covers every task)."""
        if self.bowl_id is None:
            return {}
        o = self.objects()
        R = self.data.xmat[self.bowl_id].reshape(3, 3)
        xy = float(np.linalg.norm(o["bowl"][:2] - o["plate"][:2]))
        dz = float(o["bowl"][2] - o["plate"][2])
        # resting on the plate: not beside it, and not on something lying on the plate
        on = xy < 0.045 and -0.01 < dz < BOWL_ON_PLATE_MAX_DZ
        upright = bool(R[2, 2] > 0.9)
        plate_up = bool(self.data.xmat[self.plate_id].reshape(3, 3)[2, 2] > 0.9)
        on_plate_items = [  # anything else resting on the plate (extra objects only)
            n
            for n in self.extra_names
            if np.linalg.norm(self.body_xyz(n)[:2] - o["plate"][:2]) < 0.08
            and o["plate"][2] - 0.02 < self.body_xyz(n)[2] < o["plate"][2] + 0.12
        ]
        return {
            "bowl_to_plate_xy_m": round(xy, 4),
            "bowl_above_plate_m": round(dz, 4),
            "on_plate": bool(on),
            "upright": upright,
            "released": not self.grasped,
            "plate_clear": not on_plate_items,
            "plate_upright": plate_up,
            "success": bool(
                on and upright and plate_up and not self.grasped and not on_plate_items
            ),
        }

    def images(self) -> dict[str, np.ndarray]:
        out = {}
        for cam in CAMERAS:
            self.renderer.update_scene(self.data, camera=cam, scene_option=POLICY_VIEW)
            out[cam] = self.renderer.render().copy()
        return out


DECOR_GROUP = 4  # decorative geoms: overview renders only, hidden from policy and twin cameras
POLICY_VIEW = mujoco.MjvOption()
POLICY_VIEW.geomgroup[DECOR_GROUP] = 0
SHOW_VIEW = mujoco.MjvOption()  # overview shots: decor visible
SHOW_VIEW.geomgroup[DECOR_GROUP] = 1


def add_decor(spec: mujoco.MjSpec, stations: list[str] | None = None) -> None:
    """A work-cell look for overview shots: back and side walls, floor safety lines around the cell,
    the dock pad, a parts shelf with crates. Visual only (no contacts) and in DECOR_GROUP, so the
    head and wrist cameras (VLA inputs, twin) see exactly the scene the training data saw."""
    G = mujoco.mjtGeom
    wb = spec.worldbody
    spec.add_material(name="wall_panel", rgba=[0.80, 0.82, 0.84, 1], reflectance=0.02)
    spec.add_material(name="wall_band", rgba=[0.22, 0.42, 0.55, 1])
    spec.add_material(name="safety", rgba=[0.95, 0.75, 0.10, 1], emission=0.15)
    spec.add_material(name="crate", rgba=[0.20, 0.45, 0.70, 1], reflectance=0.1)
    spec.add_material(name="crate_red", rgba=[0.78, 0.28, 0.20, 1], reflectance=0.1)
    spec.add_material(name="shelf", rgba=[0.35, 0.37, 0.40, 1], reflectance=0.2, shininess=0.6)

    def box(pos, size, mat, quat=(1, 0, 0, 0)):
        wb.add_geom(
            type=G.mjGEOM_BOX,
            pos=list(pos),
            size=list(size),
            quat=list(quat),
            material=mat,
            contype=0,
            conaffinity=0,
            group=DECOR_GROUP,
        )

    box((-2.0, 0.3, 1.4), (0.04, 2.6, 1.4), "wall_panel")  # wall behind the dock (camera faces it)
    box((-1.952, 0.3, 0.45), (0.006, 2.6, 0.06), "wall_band")  # proud of the wall face (-1.96)
    box((-0.2, -2.0, 1.4), (1.8, 0.04, 1.4), "wall_panel")  # wall on the robot's right
    box((-0.2, -1.952, 0.45), (1.8, 0.006, 0.06), "wall_band")
    lines = []
    for sid in stations or ["workstation"]:  # one safety boundary per workstation
        ox, oy, _ = WORKSTATIONS[sid]
        lines += [
            (ox - 0.35, oy - 0.75, ox + 0.95, oy - 0.75),
            (ox - 0.35, oy + 0.75, ox + 0.95, oy + 0.75),
            (ox - 0.35, oy - 0.75, ox - 0.35, oy + 0.75),
            (ox + 0.95, oy - 0.75, ox + 0.95, oy + 0.75),
        ]
    for x0, y0, x1, y1 in lines:
        cx, cy, hx, hy = (
            (x0 + x1) / 2,
            (y0 + y1) / 2,
            max(abs(x1 - x0) / 2, 0.025),
            max(abs(y1 - y0) / 2, 0.025),
        )
        box((cx, cy, 0.001), (hx, hy, 0.001), "safety")
    dx, dy, _ = DOCK
    for sx in (-1, 1):  # dock pad corners
        for sy in (-1, 1):
            box((dx + sx * 0.25, dy + sy * 0.25, 0.001), (0.08, 0.02, 0.001), "safety")
            box((dx + sx * 0.31, dy + sy * 0.19, 0.001), (0.02, 0.08, 0.001), "safety")
    for k, y in enumerate((-1.7, -1.7)):  # parts shelves with crates along the right wall
        for z in (0.02, 0.55, 1.05):
            box((0.2 - 0.9 * k, y, z), (0.35, 0.22, 0.015), "shelf")
        for sx in (-1, 1):
            for sy in (-1, 1):
                box((0.2 - 0.9 * k + sx * 0.33, y + sy * 0.2, 0.55), (0.02, 0.02, 0.55), "shelf")
        for j, z in enumerate((0.13, 0.66)):
            box(
                (0.12 - 0.9 * k, y - 0.05, z),
                (0.12, 0.1, 0.1),
                "crate" if (j + k) % 2 else "crate_red",
            )
            box(
                (0.32 - 0.9 * k, y + 0.05, z),
                (0.12, 0.1, 0.1),
                "crate_red" if (j + k) % 2 else "crate",
            )


DOCK = (-1.1, -0.7, 0.0)  # where the robot waits between jobs (x, y, yaw), world frame


def walk_moves(start: tuple, goal: tuple) -> list:
    """Route between the dock and the workstations; approach and leave each table straight
    (back off 0.45 m, walk, face the table, step in)."""
    stations = list(WORKSTATIONS.values())
    moves = [("line", (start[0] - 0.45, start[1], 0.0))] if tuple(start) in stations else []
    if tuple(goal) in stations:
        return moves + [("goto", (goal[0] - 0.45, goal[1], 0.0)), ("face", 0.0), ("line", goal)]
    return moves + [("goto", goal), ("face", goal[2])]


def walk(
    station: Station,
    start: tuple,
    goal: tuple,
    frames: list | None = None,
    cam_fn=None,
    renderer: mujoco.Renderer | None = None,
):
    """Deterministic walk (footsteps + whole-body IK, legs kinematic) between two base poses.
    A generator: yields once per 0.1 s so a behavior tree can tick it. Arms follow the walking
    posture; afterwards the arm returns to its home pose in joint space."""
    m, d = station.model, station.data
    st.PELVIS_Z = STAND_Z
    g = st.Gait()
    ticks = st.trajectory(st.footstep_plan(start, walk_moves(start, goal), g), g)
    walker = st.Walker(m, g)
    for _ in range(20):
        q_prev, _ = walker.solve(*ticks[0][:3], 0.0)
    if math.dist(d.qpos[:2], ticks[0][0][:2]) > 0.05:  # teleport onto the start pose
        d.qpos[station.kin_q] = q_prev[station.kin_q]
        d.qvel[station.kin_v] = 0.0
        mujoco.mj_forward(m, d)
    hand_q = station.q_target[[m.jnt_qposadr[j] for j in station.hand_j.values()]].copy()
    qv = np.zeros(m.nv)
    sub = round(st.CTRL_DT / DT)
    for k, (pel, lf, rf, _phase, _i, swing) in enumerate(ticks):
        q_next, _ = walker.solve(pel, lf, rf, swing)
        q_next[[m.jnt_qposadr[j] for j in station.hand_j.values()]] = hand_q
        mujoco.mj_differentiatePos(m, qv, st.CTRL_DT, q_prev, q_next)
        for s in range(1, sub + 1):
            q_int = q_prev.copy()
            mujoco.mj_integratePos(m, q_int, qv, st.CTRL_DT * s / sub)
            d.qpos[station.kin_q] = q_int[station.kin_q]
            d.qvel[station.kin_v] = qv[station.kin_v]
            tau = (
                station.kp * (q_next[station.act_q] - d.qpos[station.act_q])
                - station.kd * d.qvel[station.act_v]
            )
            d.ctrl[:] = 0
            d.ctrl[station.acts] = tau + d.qfrc_bias[station.act_v]
            mujoco.mj_step(m, d)
        q_prev = q_next
        if k % 5 == 4:  # 50 Hz gait ticks -> 10 Hz yields
            if frames is not None and renderer is not None:
                renderer.update_scene(d, camera=cam_fn(station), scene_option=SHOW_VIEW)
                frames.append(renderer.render().copy())
            yield "walking"
    station.q_stand = q_prev.copy()
    station.q_target = q_prev.copy()
    station.base = d.body("pelvis").xpos.copy()
    station.base[2] = d.body("pelvis").xpos[2]
    if tuple(goal) in WORKSTATIONS.values():  # to this workstation's resting pose (joint space)
        ws = next(k for k, v in WORKSTATIONS.items() if v == tuple(goal))
        task = next((w["task"] for w in station.cell if w["id"] == ws), None)
        station.set_rest(task)
        q0, q1 = station.q_target[station.arm_q].copy(), station.rest_arm()
        station.q_ref = q1.copy()
        for k in range(1, 16):
            station.q_target[station.arm_q] = q0 + (q1 - q0) * k / 15
            station._physics(station.q_target, round(1 / CTRL_HZ / DT))
            if frames is not None and renderer is not None:
                renderer.update_scene(d, camera=cam_fn(station), scene_option=SHOW_VIEW)
                frames.append(renderer.render().copy())
            yield "arm_home"
