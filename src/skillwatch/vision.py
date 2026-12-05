"""Monitor cameras: object state from RGB-D frames, independent of the program's own perception.

`extract_run(run)` reads `<run>/monitor/` (frames.jsonl, cameras.json, JPEG + depth PNG per camera,
written by the ANTS launcher's `monitor_cameras`), segments each target object with a SAM 3 text
prompt on the monitor's own SAM 3 service, back-projects the mask through the metric depth into the
world frame and caches one line per frame in `<run>/monitor/vision.jsonl`:

    {"t": 12.5, "cams": {"overhead": {"bowl": {"score", "area", "xyz", "n"}, "plate": {...}}}}

Only sensor data is used: images, depth and the cameras' calibration. Simulator object poses are
never read here (they exist in the run folder for evaluation only).

`fuse(frame, cameras)` combines the cameras that see an object (median of their 3D estimates), so
the camera set is a parameter of the monitor and can be ablated.
"""

from __future__ import annotations

import base64
import json
import struct
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

TARGETS = ("bowl", "plate")
MIN_SCORE = 0.4  # SAM 3 mask confidence below which an object counts as not seen
MIN_PIXELS = 20
OUTLIER_M = 0.05  # a camera's estimate this far from the others' median is dropped


def _png_rgb(rgb: np.ndarray) -> str:
    """Minimal RGB PNG encoder (no Pillow dependency in the core)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = struct.pack(">I", zlib.crc32(kind + data))
        return struct.pack(">I", len(data)) + kind + data + crc

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode()


@dataclass
class Sam3Client:
    url: str = "http://127.0.0.1:8124"
    timeout_s: float = 60.0

    def segment(self, rgb: np.ndarray, prompt: str) -> tuple[np.ndarray, float] | None:
        """Best mask for `prompt` and its score, or None when nothing is found."""
        body = json.dumps({"image_base64": _png_rgb(rgb), "text_prompt": prompt}).encode()
        req = urllib.request.Request(
            self.url + "/segment", data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310 (local)
            results = json.loads(resp.read()).get("results") or []
        if not results:
            return None
        best = max(results, key=lambda r: r.get("score", 0.0))
        shape = tuple(best["shape"])
        mask = np.frombuffer(base64.b64decode(best["mask_base64"]), dtype=np.uint8).reshape(shape)
        return mask.astype(bool), float(best["score"])


def back_project(mask: np.ndarray, depth_m: np.ndarray, cam: dict[str, Any]) -> np.ndarray:
    """World points of the masked pixels (robosuite calibration: OpenCV axes, camera-to-world)."""
    v, u = np.nonzero(mask & (depth_m > 0.05) & (depth_m < 5.0))
    if len(u) == 0:
        return np.zeros((0, 3))
    k = np.asarray(cam["intrinsics"], float)
    ext = np.asarray(cam["extrinsics"], float)
    z = depth_m[v, u]
    x = (u + 0.5 - k[0, 2]) * z / k[0, 0]
    y = (v + 0.5 - k[1, 2]) * z / k[1, 1]
    pts = np.stack([x, y, z, np.ones_like(z)], axis=1)
    return (ext @ pts.T).T[:, :3]


def object_features(mask: np.ndarray, score: float, depth_m: np.ndarray, cam: dict) -> dict:
    pts = back_project(mask, depth_m, cam)
    if len(pts) < MIN_PIXELS:
        return {"score": round(score, 3), "area": round(float(mask.mean()), 4), "n": len(pts)}
    return {
        "score": round(score, 3),
        "area": round(float(mask.mean()), 4),
        "n": int(len(pts)),
        "xyz": [round(float(v), 4) for v in np.median(pts, axis=0)],
        "top": round(float(np.percentile(pts[:, 2], 95)), 4),
        "radius_xy": round(
            float(np.percentile(np.linalg.norm(pts[:, :2] - np.median(pts[:, :2], 0), axis=1), 90)),
            4,
        ),
    }


def _load_rgb_depth(mon: Path, stem: str) -> tuple[np.ndarray, np.ndarray]:
    from PIL import Image  # the extractor needs Pillow; the monitor itself does not

    rgb = np.asarray(Image.open(mon / f"{stem}.jpg").convert("RGB"))
    depth = np.asarray(Image.open(mon / f"{stem}_depth.png"), dtype=np.float64) / 1000.0
    return rgb, depth


def extract_run(
    run: Path,
    client: Sam3Client,
    cameras: list[str] | None = None,
    targets: tuple[str, ...] = TARGETS,
    force: bool = False,
    stride: int = 1,
) -> Path | None:
    """Segment every monitor frame and cache `vision.jsonl`; returns its path (None: no cameras)."""
    mon = Path(run) / "monitor"
    if not (mon / "frames.jsonl").exists():
        return None
    out = mon / "vision.jsonl"
    if out.exists() and not force:
        return out
    calib = json.loads((mon / "cameras.json").read_text(encoding="utf-8"))
    lines = []
    rows = [json.loads(x) for x in (mon / "frames.jsonl").read_text("utf-8").splitlines() if x]
    for fr in rows[::stride]:
        cams: dict[str, Any] = {}
        for name, stem in fr["files"].items():
            if cameras is not None and name not in cameras:
                continue
            rgb, depth = _load_rgb_depth(mon, stem)
            cams[name] = {}
            for target in targets:
                seg = client.segment(rgb, target)
                if seg is None or seg[1] < MIN_SCORE:
                    cams[name][target] = {"score": round(seg[1], 3) if seg else 0.0, "n": 0}
                else:
                    cams[name][target] = object_features(seg[0], seg[1], depth, calib[name])
        lines.append(json.dumps({"step": fr["step"], "t": fr["t"], "cams": cams}))
    tmp = out.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(out)
    return out


def load_vision(run: Path) -> list[dict[str, Any]]:
    p = Path(run) / "monitor" / "vision.jsonl"
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()]


def fuse(frame: dict[str, Any], target: str, cameras: tuple[str, ...]) -> dict[str, Any] | None:
    """Median 3D estimate of `target` over the listed cameras that see it (None: nobody does)."""
    xs, tops, radii, seen = [], [], [], []
    for name in cameras:
        obj = (frame.get("cams", {}).get(name) or {}).get(target) or {}
        if obj.get("xyz") is not None:
            xs.append(obj["xyz"])
            tops.append(obj.get("top", obj["xyz"][2]))
            radii.append(obj.get("radius_xy", 0.0))
            seen.append(name)
    if not xs:
        return None
    pts = np.asarray(xs)
    if len(pts) >= 3:  # drop cameras that disagree with the others (a mask on the wrong thing)
        med = np.median(pts, axis=0)
        keep = np.linalg.norm(pts - med, axis=1) <= OUTLIER_M
        if keep.sum() >= 2:
            pts = pts[keep]
            tops = [v for v, k in zip(tops, keep) if k]
            radii = [v for v, k in zip(radii, keep) if k]
            seen = [v for v, k in zip(seen, keep) if k]
    return {
        "xyz": np.median(pts, axis=0).tolist(),
        "top": float(np.median(tops)),
        "radius_xy": float(np.median(radii)),
        "cameras": seen,
    }
