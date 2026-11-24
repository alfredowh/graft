"""scene2twin: rebuild the work cell's current state from the robot's head camera, as a sim twin.

Pipeline (object-level, online, after a failure or on demand):
1. head camera RGB-D + instance masks;
2. back-project the masked depth into a point cloud in the robot base frame;
3. fit each known object: bowl centre by a least-squares circle on its rim points (top of the
   visible cloud), height from the cloud, lifted / tipped flags; plate centre from its points;
4. a twin `Station` built from the estimates (same scene, estimated poses) in which a recovery
   program can be planned and checked before it runs on the robot.

Stand-ins (logged in every twin record): instance masks come from the simulator's segmentation
render (in place of SAM 3), depth is the rendered depth with optional D435-like noise
(axial sigma = z^2 * 0.08 px / (f * baseline)), the camera pose is known from kinematics.
NVIDIA's comparable parts: FoundationPose (6D pose of known meshes from RGB-D), FoundationStereo
(depth), nvblox (TSDF), NuRec/3DGUT (photoreal scene reconstruction for appearance).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np
from tools.g1 import sim as S

W, H = 640, 480
D435_BASELINE, D435_SUBPIX = 0.050, 0.08


@dataclass
class ObjectEstimate:
    name: str
    xy: tuple[float, float]
    z: float  # top of the visible points (bowl) or mean height (plate), base frame
    points: int
    lifted: bool = False  # well above the table: in the hand or resting on something
    tipped: bool = False
    error_m: float | None = None  # vs simulator truth, evaluation only
    # bowl only: its symmetry axis (opening direction) and origin from a model fit to the cloud
    axis: tuple[float, float, float] | None = None
    origin: tuple[float, float, float] | None = None
    upside_down: bool = False
    inferred: bool = False  # not seen: assumed under the lifted plate (one bowl in the cell)


@dataclass
class TwinState:
    objects: dict[str, ObjectEstimate]
    table_z: float
    tcp: tuple[float, float, float]
    hand_closed: bool
    grasped: bool
    # objects the cell does not know (class-agnostic masks): id, centre xy, top z, size, yaw
    others: list = field(default_factory=list)
    stand_ins: str = (
        "masks: simulator segmentation (SAM 3 stand-in); depth: rendered (+ optional D435 "
        "noise); camera pose: kinematics"
    )

    def to_json(self) -> dict:
        d = asdict(self)
        d["objects"] = {k: asdict(v) for k, v in self.objects.items()}
        return d


def capture(
    station: S.Station, noise: bool = False, rng: np.random.Generator | None = None
) -> dict:
    """Head camera RGB, depth (m) and per-pixel body name ids at 640 x 480."""
    m, d = station.model, station.data
    r = mujoco.Renderer(m, H, W)
    r.update_scene(d, camera="head", scene_option=S.POLICY_VIEW)
    rgb = r.render().copy()
    r.enable_depth_rendering()
    r.update_scene(d, camera="head", scene_option=S.POLICY_VIEW)
    depth = r.render().copy()
    r.disable_depth_rendering()
    r.enable_segmentation_rendering()
    r.update_scene(d, camera="head", scene_option=S.POLICY_VIEW)
    seg = r.render().copy()
    r.close()
    if noise:
        rng = rng or np.random.default_rng(0)
        f = 0.5 * H / math.tan(math.radians(m.cam_fovy[m.camera("head").id]) / 2)
        depth = depth + rng.normal(0, 1, depth.shape) * depth**2 * D435_SUBPIX / (f * D435_BASELINE)
    body = np.full(seg.shape[:2], -1, int)
    geom = seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM
    body[geom] = m.geom_bodyid[seg[..., 0][geom]]
    return {"rgb": rgb, "depth": depth, "body": body}


def backproject(station: S.Station, depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Masked depth pixels -> points in the robot base frame."""
    m, d = station.model, station.data
    cid = m.camera("head").id
    f = 0.5 * H / math.tan(math.radians(m.cam_fovy[cid]) / 2)
    v, u = np.nonzero(mask)
    z = depth[v, u]
    x = (u - W / 2 + 0.5) * z / f
    y = -(v - H / 2 + 0.5) * z / f
    pc = np.stack([x, y, -z], 1)  # MuJoCo camera looks along -z, y up
    R = d.cam_xmat[cid].reshape(3, 3)
    return station.to_base(pc @ R.T + d.cam_xpos[cid])


def fit_circle(xy: np.ndarray) -> tuple[np.ndarray, float]:
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy**2).sum(1)
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    centre = c[:2]
    return centre, float(math.sqrt(max(c[2] + centre @ centre, 0.0)))


BOWL_RIM_R = 0.047


def fit_circle_fixed(xy: np.ndarray, r: float, c0: np.ndarray, iters: int = 50) -> np.ndarray:
    """Least-squares circle centre for points on a circle of known radius r."""
    c = np.asarray(c0, float).copy()
    for _ in range(iters):
        d = xy - c
        n = np.linalg.norm(d, axis=1) + 1e-9
        c = c + ((n - r)[:, None] * d / n[:, None]).mean(0)
    return c


def estimate(
    station: S.Station, noise: bool = False, keep_points: int = 3000
) -> tuple[TwinState, dict]:
    m = station.model
    cap = capture(station, noise)
    table_z = S.TABLE_H - station.base[2]
    objs, clouds = {}, {}
    truth = station.objects()
    for name in ("bowl", "plate"):
        mask = cap["body"] == m.body(name).id
        pts = backproject(station, cap["depth"], mask) if mask.any() else np.zeros((0, 3))
        if len(pts) < 30:
            objs[name] = ObjectEstimate(name, (float("nan"), float("nan")), float("nan"), len(pts))
            continue
        if name == "bowl":
            axis, origin = fit_bowl_pose(station, pts)
            top = pts[pts[:, 2] > np.percentile(pts[:, 2], 80)]
            # rim circle with the known radius: ~40 % less error than a free-radius fit when the
            # bowl rests on the plate edge and tilts (data/g1_report/twin_bias.json)
            centre = fit_circle_fixed(top[:, :2], BOWL_RIM_R, pts[:, :2].mean(0))
            z_top = float(np.percentile(pts[:, 2], 98))
            # robust to edge pixels
            spread = float(np.percentile(pts[:, 2], 98) - np.percentile(pts[:, 2], 2))
            est = ObjectEstimate(
                name,
                (float(centre[0]), float(centre[1])),
                z_top,
                len(pts),
                lifted=bool(z_top - table_z > 0.08),
                # upright ~0.045 m + noise; on its side ~0.10 m; or the fitted axis leans > 25 deg
                tipped=bool(spread > 0.07 or -0.7 < axis[2] < 0.9),
                axis=tuple(round(float(v), 3) for v in axis),
                origin=tuple(round(float(v), 4) for v in origin),
                upside_down=bool(axis[2] < -0.7),
            )
            if axis[2] < -0.7:  # upside down: no rim on top to fit, use the model fit's centre
                est.xy = (float(origin[0]), float(origin[1]))
        else:
            c = pts[:, :2].mean(0)
            pz = float(pts[:, 2].mean())
            # plane fit: the plate's normal (a plate leaning on something is tilted)
            _, _, vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
            nrm = vt[2] if vt[2][2] > 0 else -vt[2]
            est = ObjectEstimate(
                name,
                (float(c[0]), float(c[1])),
                pz,
                len(pts),
                lifted=bool(pz - table_z > 0.03),
                tipped=bool(nrm[2] < 0.97),  # a flat plate fits within ~5 deg
                axis=tuple(round(float(v), 3) for v in nrm),
                origin=tuple(round(float(v), 4) for v in pts.mean(0)),
            )
        est.error_m = round(float(np.linalg.norm(np.array(est.xy) - truth[name][:2])), 4)
        objs[name] = est
        idx = np.linspace(0, len(pts) - 1, min(keep_points, len(pts))).astype(int)
        clouds[name] = pts[idx]
    b, p = objs.get("bowl"), objs.get("plate")
    if b is not None and p is not None and b.points < 30 and p.points >= 30 and p.lifted:
        # the plate rests on something and the bowl is not seen: assume it is under the plate
        b.xy, b.inferred = p.xy, True
    tcp = tuple(float(v) for v in station.tcp_pose()[0])
    state = TwinState(objs, float(table_z), tcp, bool(station.closure > 0.5), bool(station.grasped))
    state.others = unknown_objects(station, cap, table_z)
    # background cloud (table + robot) for the visual, subsampled
    other = (cap["body"] >= 0) & ~np.isin(cap["body"], [m.body("bowl").id, m.body("plate").id])
    other[::2, :] = False
    other[:, ::2] = False
    bg = backproject(station, cap["depth"], other)
    clouds["scene"] = bg[np.linspace(0, len(bg) - 1, min(4000, len(bg))).astype(int)]
    rgb_bg = cap["rgb"][other]
    clouds["scene_rgb"] = rgb_bg[
        np.linspace(0, len(rgb_bg) - 1, min(4000, len(rgb_bg))).astype(int)
    ]
    return state, {"capture": cap, "clouds": clouds}


# ---- bowl pose from the cloud (model fit) and unknown objects ------------------------------------

_BOWL_MODEL: dict = {}


def bowl_model_points(station: S.Station, n: int = 1500) -> np.ndarray:
    """Surface points of the bowl's collision meshes in the bowl body frame (cached)."""
    if "pts" not in _BOWL_MODEL:
        m = station.model
        bid = m.body("bowl").id
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != bid or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            pts.append(v @ R.reshape(3, 3).T + m.geom_pos[g])
        allp = np.concatenate(pts)
        idx = np.linspace(0, len(allp) - 1, min(n, len(allp))).astype(int)
        _BOWL_MODEL["pts"] = allp[idx]
    return _BOWL_MODEL["pts"]


def _rot_z_to(a: np.ndarray) -> np.ndarray:
    """A rotation taking local +z to the unit vector a."""
    z = np.array([0.0, 0.0, 1.0])
    v, c = np.cross(z, a), float(z @ a)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def fit_bowl_pose(station: S.Station, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bowl axis (opening direction) and origin, base frame: search axis directions over the
    sphere, fit the translation by nearest-point iterations (observed -> model), keep the best.
    The bowl is symmetric about its axis, so yaw is not estimated. A small FoundationPose
    stand-in for one known mesh."""
    from scipy.spatial import cKDTree

    model = bowl_model_points(station)
    sub = obs[np.linspace(0, len(obs) - 1, min(600, len(obs))).astype(int)]
    best = (np.inf, np.array([0.0, 0.0, 1.0]), sub.mean(0))
    k = np.arange(160) + 0.5  # Fibonacci sphere of candidate axes
    phi, th = np.arccos(1 - 2 * k / len(k)), math.pi * (1 + 5**0.5) * k
    axes = np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]
    for a in axes:
        R = _rot_z_to(a)
        mp = model @ R.T
        tree = cKDTree(mp)
        t = sub.mean(0) - mp.mean(0)
        for _ in range(6):
            d, i = tree.query(sub - t)
            t = (sub - mp[i]).mean(0)
        d, _ = tree.query(sub - t)
        err = float(np.mean(np.minimum(d, 0.02) ** 2))
        if err < best[0]:
            best = (err, a, t)
    return best[1], best[2]


def unknown_objects(station: S.Station, cap: dict, table_z: float) -> list[dict]:
    """Movable things on the table that are not the bowl or the plate (class-agnostic masks, as
    SAM 3 would give them): centre, top, size along the main axes, yaw."""
    m = station.model
    known = {"bowl", "plate"}
    out = []
    for b in range(1, m.nbody):
        name = m.body(b).name
        if name in known or m.body_jntnum[b] == 0 or name == "pelvis":
            continue
        if m.jnt_type[m.body_jntadr[b]] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        mask = cap["body"] == b
        if mask.sum() < 30:
            continue
        pts = backproject(station, cap["depth"], mask)
        if len(pts) < 30 or np.percentile(pts[:, 2], 98) < table_z - 0.01:
            continue
        xy = pts[:, :2] - pts[:, :2].mean(0)
        w, v = np.linalg.eigh(np.cov(xy.T))
        main = v[:, 1]
        proj = xy @ v
        size = [
            float(np.percentile(proj[:, 1], 98) - np.percentile(proj[:, 1], 2)),
            float(np.percentile(proj[:, 0], 98) - np.percentile(proj[:, 0], 2)),
        ]
        top = float(np.percentile(pts[:, 2], 98))
        lo = float(np.percentile(pts[:, 2], 2))
        out.append(
            {
                "id": f"object_{len(out) + 1}",
                "xy": [round(float(c), 4) for c in pts[:, :2].mean(0)],
                "top_z": round(top, 4),
                "size_m": [round(size[0], 3), round(size[1], 3), round(max(top - lo, 0.01), 3)],
                "yaw": round(float(math.atan2(main[1], main[0])), 3),
                "points": int(len(pts)),
                "truth_body_eval_only": name,
            }
        )
    return out


def build_twin(state: TwinState, render: bool = False) -> S.Station:
    """A sim copy of the cell from the estimate: bowl and plate at the estimated poses (the bowl's
    fitted axis when it is not upright), unknown objects as graspable boxes of the measured
    size."""
    bowl, plate = state.objects["bowl"], state.objects["plate"]
    b, p = bowl.xy, plate.xy
    upright = bowl.axis is None or bowl.axis[2] >= 0.9
    on_plate = math.dist(b, p) < 0.07  # bowl resting on the plate: put it on top, not inside
    if plate.tipped:  # build it out of the way, set the measured pose after the bowl settled
        lay = S.Layout(bowl_xy=b, plate_xy=(p[0], p[1] + 0.35))
    elif plate.lifted and on_plate:  # flat plate lying on the bowl
        lay = S.Layout(bowl_xy=b, plate_xy=b, plate_dz=S.BOWL_LIP_DZ + 0.004)
    else:
        lay = S.Layout(bowl_xy=b, plate_xy=p, bowl_dz=0.012 if on_plate and upright else 0.0)
    extra = []
    for o in state.others:
        sx, sy, sz = (max(v, 0.02) / 2 for v in o["size_m"])
        z = o["top_z"] - sz + 0.002
        extra.append(
            {
                "name": o["id"],
                "pos": [o["xy"][0], o["xy"][1], S.STAND_Z + z],  # base frame xy, world z
                "size": [sx, sy, sz],
                "rgba": [0.6, 0.6, 0.65, 1.0],
                "mass": 0.1,
                "graspable": True,
                "yaw": o.get("yaw", 0.0),
            }
        )
    st = S.Station(lay, render=render, extra_objects=extra)
    if plate.tipped and plate.origin is not None:  # a tilted plate: measured centre and normal
        m, d = st.model, st.data
        adr = m.jnt_qposadr[m.body("plate").jntadr[0]]
        q = np.zeros(4)
        n = np.array(plate.axis)
        mujoco.mju_mat2Quat(q, _rot_z_to(n).ravel())
        d.qpos[adr : adr + 3] = st.to_world(np.array(plate.origin) - 0.008 * n)
        d.qpos[adr + 3 : adr + 7] = q
        mujoco.mj_forward(m, d)
        pid, bid = m.body("plate").id, m.body("bowl").id
        for _ in range(20):  # the estimate can put the plate into the bowl: lift it clear first
            hit = any(
                {m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]} == {pid, bid}
                and d.contact[i].dist < -0.001
                for i in range(d.ncon)
            )
            if not hit:
                break
            d.qpos[adr + 2] += 0.002
            mujoco.mj_forward(m, d)
        for _ in range(100):
            st._physics(st.q_target)
    if not upright and bowl.origin is not None:  # set the fitted orientation, let it settle
        m, d = st.model, st.data
        adr = m.jnt_qposadr[m.body("bowl").jntadr[0]]
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, _rot_z_to(np.array(bowl.axis)).ravel())
        d.qpos[adr : adr + 3] = st.to_world(np.array(bowl.origin)) + np.array([0, 0, 0.004])
        d.qpos[adr + 3 : adr + 7] = q
        mujoco.mj_forward(m, d)
        for _ in range(100):
            st._physics(st.q_target)
    return st
