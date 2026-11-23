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
from dataclasses import asdict, dataclass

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


@dataclass
class TwinState:
    objects: dict[str, ObjectEstimate]
    table_z: float
    tcp: tuple[float, float, float]
    hand_closed: bool
    grasped: bool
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
                tipped=bool(spread > 0.07),  # upright ~0.045 m + noise; on its side ~0.10 m
            )
        else:
            c = pts[:, :2].mean(0)
            est = ObjectEstimate(
                name, (float(c[0]), float(c[1])), float(pts[:, 2].mean()), len(pts)
            )
        est.error_m = round(float(np.linalg.norm(np.array(est.xy) - truth[name][:2])), 4)
        objs[name] = est
        idx = np.linspace(0, len(pts) - 1, min(keep_points, len(pts))).astype(int)
        clouds[name] = pts[idx]
    tcp = tuple(float(v) for v in station.tcp_pose()[0])
    state = TwinState(objs, float(table_z), tcp, bool(station.closure > 0.5), bool(station.grasped))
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


def build_twin(state: TwinState, render: bool = False) -> S.Station:
    """A sim copy of the cell with the estimated object poses (bowl upright on the table)."""
    b, p = state.objects["bowl"].xy, state.objects["plate"].xy
    on_plate = math.dist(b, p) < 0.07  # bowl resting on the plate: put it on top, not inside
    lay = S.Layout(bowl_xy=b, plate_xy=p, bowl_dz=0.012 if on_plate else 0.0)
    return S.Station(lay, render=render)
