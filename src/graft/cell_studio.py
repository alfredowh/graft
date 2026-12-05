"""GRAFT Studio server: the studio shell at / and the Cell Studio at /cell/ (define the task,
environment and monitor, design the behavior tree by drag and drop, run it live on the MuJoCo G1
cell). The shell drives the Cell Studio in a same-origin iframe.

    MUJOCO_GL=egl uv run python -m graft.cell_studio --port 8800
    # then open http://localhost:8800 (studio) or http://localhost:8800/cell/ (full Cell Studio)

A stdlib HTTP server. One worker thread owns MuJoCo, the GL contexts and the SmolVLA models (cached
across runs); it runs one tree at a time through src/graft/bt_spec.run_spec. The browser gets node
statuses and log events over Server-Sent Events (/api/events) and the overview and head cameras as
MJPEG (/video/overview.mjpg, /video/head.mjpg). Every run is logged under data/g1_studio/runs/.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import queue
import re
import threading
import time
import traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from graft import bt_catalog as C  # noqa: E402
from graft import bt_spec as R  # noqa: E402
from graft import failure_cases as F  # noqa: E402
from graft import sim as S  # noqa: E402
from graft import tasks as K  # noqa: E402

WEB = Path(__file__).parent / "studio_web"
STATIC = {
    "studio.js": "text/javascript",
    "studio.css": "text/css",
    "shell.js": "text/javascript",
    "shell.css": "text/css",
}
# GRAFT Studio embeds the Cell Studio with <html data-focus="bt|live|rehearse">: one part shown
_FOCUS = (
    "<script>(function(){var f=new URLSearchParams(location.search).get('focus');"
    "if(f)document.documentElement.dataset.focus=f;})();</script>"
)


def cell_page() -> bytes:
    """The Cell Studio page with the embed stylesheet (inactive unless ?focus= is set)."""
    html = (WEB / "index.html").read_text(encoding="utf-8")
    css = (WEB / "embed.css").read_text(encoding="utf-8")
    return html.replace("</head>", f"<style id='embed'>{css}</style>{_FOCUS}\n</head>", 1).encode()


DATA = Path("data")
RUNS = DATA / "g1_studio" / "runs"
TREES = DATA / "g1_studio" / "trees"
CATALOG_RUNS = DATA / "g1_studio" / "catalog"


# ---- shared state --------------------------------------------------------------------------------


class Bus:
    """Fan-out of JSON events to every open SSE connection."""

    def __init__(self) -> None:
        self.subs: list[queue.Queue] = []
        self.lock = threading.Lock()

    def publish(self, msg: dict) -> None:
        with self.lock:
            for q in self.subs:
                q.put(msg)

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self.lock:
            self.subs.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.lock:
            if q in self.subs:
                self.subs.remove(q)


class Frames:
    """Latest JPEG per camera stream."""

    def __init__(self) -> None:
        self.jpg: dict[str, bytes] = {}
        self.seq: dict[str, int] = {"overview": 0, "head": 0}
        self.cond = threading.Condition()

    def put(self, name: str, img: np.ndarray) -> None:
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "JPEG", quality=82)
        with self.cond:
            self.jpg[name] = buf.getvalue()
            self.seq[name] += 1
            self.cond.notify_all()

    def wait(self, name: str, last: int, timeout: float = 10.0) -> tuple[bytes | None, int]:
        with self.cond:
            self.cond.wait_for(lambda: self.seq[name] != last, timeout=timeout)
            return self.jpg.get(name), self.seq[name]


class State:
    def __init__(self) -> None:
        self.bus, self.frames = Bus(), Frames()
        self.jobs: queue.Queue = queue.Queue()
        self.running: dict | None = None
        self.stop = False
        self.answer: str | None = None
        self.pending_ask: dict | None = None
        self.last: list[dict] = []  # events of the current run, replayed to late subscribers
        self.vlas: dict = {}
        self.live_faults: queue.Queue = queue.Queue()  # faults requested during a run


class LiveHooks(R.Hooks):
    interactive = True

    def __init__(self, state: State) -> None:
        self.s = state
        self.n_frames = 0

    def _pub(self, msg: dict) -> None:
        self.s.last.append(msg)
        self.s.bus.publish(msg)

    def event(self, e: dict) -> None:
        e = json.loads(json.dumps(e, default=float))
        # the event's own "type" (e.g. a fault's slip / push / move) must not hide the message type
        if "type" in e:
            e["etype"] = e.pop("type")
        self._pub({"type": "event", **e})

    def status(self, row: dict) -> None:
        self._pub({"type": "status", **row})

    def frame(self, overview, head) -> None:
        if overview is not None:
            self.s.frames.put("overview", overview)
        if head is not None:
            self.s.frames.put("head", head)

    def ask(self, question: str, timeout_s: float) -> None:
        self.s.answer = None
        self.s.pending_ask = {"question": question, "timeout_s": timeout_s, "since": time.time()}
        self._pub({"type": "ask", **self.s.pending_ask})

    def answer(self) -> str | None:
        a, self.s.answer = self.s.answer, None
        if a:
            self.s.pending_ask = None
            self._pub({"type": "answered", "answer": a})
        return a

    def objects(self, msg: dict) -> None:
        self.s.bus.publish({"type": "objects", **msg})  # not kept for late subscribers

    def live_fault(self) -> dict | None:
        try:
            return self.s.live_faults.get_nowait()
        except queue.Empty:
            return None

    def stop(self) -> bool:
        return self.s.stop


def preview(
    state: State, seed: int, start: str, scene: dict | None = None, cell: list | None = None
) -> None:
    """Render the layout before a run (worker thread: it owns the GL contexts)."""
    layout, extra = R.scene_layout(seed, scene)
    if cell:
        cell = [{**w, "seed": seed} for w in K.normalize_cell(cell)]
    st = S.Station(layout, render=True, extra_objects=extra, cell=cell)
    tmp = RUNS.parent / "_preview"
    tmp.mkdir(parents=True, exist_ok=True)
    ctx = R.SpecCtx(st, tmp, render=True, hooks=LiveHooks(state), record=False)
    if start == "dock":
        R.place_at_dock(st)
    ctx.frame()
    if st.renderer is not None:
        state.frames.put("head", st.images()["head"])
    for r in (ctx.renderer, st.renderer):
        if r is not None:
            r.close()


def worker(state: State) -> None:
    while True:
        job = state.jobs.get()
        if job["kind"] == "preview":
            if state.jobs.qsize() == 0:  # skip stale previews when the user types fast
                try:
                    preview(state, job["seed"], job["start"], job.get("scene"), job.get("cell"))
                except Exception:  # a preview must never kill the worker
                    traceback.print_exc()
            continue
        state.stop, state.answer, state.pending_ask, state.last = False, None, None, []
        while not state.live_faults.empty():  # a fault sent between runs must not leak in
            state.live_faults.get_nowait()
        state.running = {"run": job["run"], "since": time.time()}
        hooks = LiveHooks(state)
        hooks._pub({"type": "run_start", "run": job["run"], "spec": job["spec"], "env": job["env"]})
        try:
            res = R.run_spec(job["spec"], job["env"], RUNS / job["run"], hooks, vlas=state.vlas)
            hooks._pub({"type": "run_end", "run": job["run"], **res})
        except Exception as exc:
            traceback.print_exc()
            hooks._pub(
                {"type": "run_error", "run": job["run"], "error": f"{type(exc).__name__}: {exc}"}
            )
        state.running, state.pending_ask = None, None


# ---- catalog with logged evidence ----------------------------------------------------------------


def jload(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def catalog_with_evidence() -> dict:
    cat = C.catalog()
    cells = []
    for p in sorted((DATA / "g1_deploy").glob("*/summary.json")):
        if p.parent.name.startswith("vla5k"):  # preliminary 5k-step cells (mixed check versions)
            continue
        d = jload(p) or {}
        cells.append(
            {
                "cell": p.parent.name,
                "main": "smolvla" if d.get("main") == "vla" else d.get("main"),
                "recoveries": d.get("recoveries", []),
                "disturb": d.get("disturb"),
                "runs": d.get("runs"),
                "success": d.get("task_success_truth"),
                "false_done": d.get("check_false_positive"),
                "escalated": d.get("escalated"),
                "robot_s": d.get("mean_robot_seconds"),
                "monitored": "monitored" in p.parent.name,
            }
        )
    cat["evidence"] = cells
    monitors = []
    for impl, name, path in (
        ("code", "code envelope", R.MONITORS["code"]),
        ("smolvla", "SmolVLA envelope v2", "data/g1_monitor/vla_v2/model.json"),
        ("smolvla", "SmolVLA envelope v1", "data/g1_monitor/vla/model.json"),
    ):
        score = jload(
            Path(path).parent.with_name(Path(path).parent.name + "_score") / "summary.json"
        )
        meta = (jload(Path(path)) or {}).get("meta", {})
        monitors.append(
            {
                "impl": impl,
                "name": name,
                "path": path,
                "exists": Path(path).exists(),
                "cal_runs": len(meta.get("cal_runs", [])) or None,
                "score": score
                and {
                    k: score.get(k)
                    for k in ("runs", "failures", "caught", "successes", "false_alarms")
                },
            }
        )
    cat["monitors"] = monitors
    cat["checkpoints"] = {
        "smolvla": {"path": R.VLA_MAIN, "exists": Path(R.VLA_MAIN).exists()},
        "smolvla_recovery": {"path": R.VLA_RECOVERY, "exists": Path(R.VLA_RECOVERY).exists()},
    }
    return cat


def failure_cases() -> dict:
    """The failure-case catalog and the logged catalog runs (results come only from logs): every
    run's cells, a newer run overriding an older one per (case, tree)."""
    runs = sorted(CATALOG_RUNS.glob("*/results.json"), key=lambda q: q.stat().st_mtime)
    cells, trees, dirs = {}, {}, []
    for q in runs:
        r = json.loads(q.read_text(encoding="utf-8"))
        known = {f"{c['id']}|{t}" for c in F.CASES for t in F.TREES}
        new = {k: v for k, v in r["cells"].items() if k in known}
        if not new:
            continue
        cells.update(new)
        trees.update({t: lab for t, lab in r["trees"].items() if t in F.TREES})
        dirs.append(str(q.parent))
    cases = []
    for c in F.CASES:
        c = dict(c)
        if "task" in c:
            c["cell"] = F.task_cell(c["task"])
        cases.append(c)
    order = [t for t in F.TREES if t in trees]
    return {
        "cases": cases,
        "trees": F.TREES,
        "verdicts": F.VERDICTS,
        "seeds": F.SEEDS,
        "results": {"cells": cells, "trees": {t: trees[t] for t in order}} if cells else None,
        "results_dir": ", ".join(dirs) if dirs else None,
    }


def list_runs(limit: int = 30) -> list[dict]:
    out = []
    for d in sorted(RUNS.glob("*"), reverse=True)[:limit]:
        log = jload(d / "bt_log.json") or {}
        out.append(
            {
                "run": d.name,
                "status": log.get("status", "running" if not log else None),
                "truth": (log.get("truth_final") or {}).get("success"),
                "robot_seconds": log.get("robot_seconds"),
                "video": (d / "run.mp4").exists(),
            }
        )
    return out


def run_name(spec: dict, env: dict) -> str:
    impls = [n["params"].get("impl") for n in C.walk(spec) if n.get("tool") == "policy"]
    main = impls[0] if impls else "nopolicy"
    faults = C.faults_from_env(env)
    dis = ".".join(f"{f['type']}-{f.get('object', 'bowl')}" for f in faults) or "none"
    if env.get("scene"):
        dis += "_scene"
    return f"{datetime.now():%Y%m%d-%H%M%S}_{main}_{dis[:40]}_s{env.get('seed', 0)}"


# ---- HTTP ----------------------------------------------------------------------------------------


def make_handler(state: State):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args) -> None:  # quiet
            pass

        def _json(self, obj, status: int = 200) -> None:
            body = json.dumps(obj, default=float).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _file(self, path: Path, ctype: str) -> None:
            if not path.is_file():
                self._json({"error": "not found"}, 404)
                return
            self._bytes(path.read_bytes(), ctype)

        def _bytes(self, body: bytes, ctype: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path in ("/", "/index.html"):
                return self._file(WEB / "shell.html", "text/html; charset=utf-8")
            if u.path in ("/cell", "/cell/"):
                return self._bytes(cell_page(), "text/html; charset=utf-8")
            if u.path == "/api/usage":
                from graft.recovery_writer import spent

                usd, tokens = spent()
                return self._json({"usd": usd, "tokens": tokens})
            if u.path.startswith("/static/") and u.path[8:] in STATIC:
                return self._file(WEB / u.path[8:], STATIC[u.path[8:]] + "; charset=utf-8")
            if u.path == "/api/catalog":
                return self._json(catalog_with_evidence())
            if u.path == "/api/failure_cases":
                return self._json(failure_cases())
            if u.path == "/api/layout":
                seed = int(q.get("seed", ["1000"])[0])
                lay = S.Layout.sample(np.random.default_rng(seed))
                if q.get("render", ["0"])[0] == "1" and state.running is None:
                    try:
                        cell = json.loads(q.get("cell", ["null"])[0])
                    except json.JSONDecodeError:
                        cell = None
                    state.jobs.put(
                        {
                            "kind": "preview",
                            "seed": seed,
                            "start": q.get("start", ["dock"])[0],
                            "cell": cell if not K.check_cell(cell) else None,
                        }
                    )
                return self._json(
                    {
                        "seed": seed,
                        "bowl_xy": list(lay.bowl_xy),
                        "plate_xy": list(lay.plate_xy),
                        "regions": C.REGIONS,
                    }
                )
            if u.path == "/api/state":
                return self._json(
                    {"running": state.running, "ask": state.pending_ask, "runs": list_runs()}
                )
            if u.path == "/api/tree_library":
                from graft import tree_library as TL

                q = parse_qs(u.query)
                if "name" in q:
                    try:
                        ver = int(q["version"][0]) if "version" in q else None
                        rec = TL.load(q["name"][0], ver)
                    except (KeyError, ValueError) as exc:
                        return self._json({"error": str(exc)}, 404)
                    return self._json({**rec, "runs": TL.runs(q["name"][0])})
                return self._json({"trees": TL.listing()})
            if u.path == "/api/trees":
                TREES.mkdir(parents=True, exist_ok=True)
                return self._json({"trees": sorted(p.stem for p in TREES.glob("*.json"))})
            if u.path.startswith("/api/trees/"):
                return self._file(TREES / (Path(u.path[11:]).name + ".json"), "application/json")
            if u.path.startswith("/runs/"):
                parts = Path(u.path[6:]).parts
                name = parts[1] if len(parts) == 2 else ""
                rehearsal = re.fullmatch(r"(rehearsal_\d{2}\.mp4|recovery_\d{2}\.(py|json))", name)
                if len(parts) == 2 and (
                    rehearsal
                    or name
                    in ("run.mp4", "head.mp4", "bt_log.json", "tree.xml", "spec.json", "env.json")
                ):
                    ctype = {
                        "mp4": "video/mp4",
                        "json": "application/json",
                        "xml": "application/xml",
                        "py": "text/plain; charset=utf-8",
                    }
                    return self._file(RUNS / parts[0] / parts[1], ctype[parts[1].rsplit(".", 1)[1]])
            if u.path in ("/video/overview.mjpg", "/video/head.mjpg"):
                return self._mjpeg(u.path.split("/")[-1].split(".")[0])
            if u.path == "/api/events":
                return self._sse()
            self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            body = self._body()
            if u.path == "/api/validate":
                spec = body.get("spec")
                errs = C.validate(spec)
                return self._json({"errors": errs, "xml": None if errs else C.to_btcpp_xml(spec)})
            if u.path == "/api/run":
                if state.running is not None:
                    return self._json({"error": "a run is in progress"}, 409)
                spec, env = body.get("spec"), body.get("env") or {}
                errs = C.validate(spec)
                errs += C.check_scene(env.get("scene"))[0] + C.check_faults(C.faults_from_env(env))
                errs += K.check_cell(env.get("cell"))
                if errs:
                    return self._json({"errors": errs}, 400)
                name = run_name(spec, env)
                state.running = {"run": name, "since": time.time(), "queued": True}
                state.jobs.put({"kind": "run", "run": name, "spec": spec, "env": env})
                return self._json({"run": name})
            if u.path == "/api/scene":  # check a scene and faults; optionally render the preview
                env = body.get("env") or {}
                errs, warns = C.check_scene(env.get("scene"))
                errs += C.check_faults(C.faults_from_env(env)) + K.check_cell(env.get("cell"))
                if body.get("render") and not errs and state.running is None:
                    state.jobs.put(
                        {
                            "kind": "preview",
                            "seed": int(env.get("seed", 1000)),
                            "start": env.get("start", "dock"),
                            "scene": env.get("scene"),
                            "cell": env.get("cell"),
                        }
                    )
                return self._json({"errors": errs, "warnings": warns})
            if u.path == "/api/fault":  # live fault during a run, applied at the next step
                if state.running is None:
                    return self._json({"error": "no run in progress"}, 409)
                f = {k: body[k] for k in ("type", "object", "dx", "dy", "x", "y") if k in body}
                errs = C.check_faults([{**f, "at": 0}])
                if errs:
                    return self._json({"errors": errs}, 400)
                state.live_faults.put(f)
                return self._json({"ok": True})
            if u.path == "/api/stop":
                state.stop = True
                return self._json({"ok": True})
            if u.path == "/api/job_tree":  # default tree for a cell (workstations + tasks)
                cell = body.get("cell")
                errs = K.check_cell(cell)
                if errs:
                    return self._json({"errors": errs}, 400)
                return self._json({"spec": C.job_tree(K.normalize_cell(cell))})
            if u.path == "/api/answer":
                state.answer = body.get("answer")
                return self._json({"ok": True})
            if u.path == "/api/tree_library":
                from graft import tree_library as TL

                q = parse_qs(u.query)
                if "name" in q:
                    try:
                        ver = int(q["version"][0]) if "version" in q else None
                        rec = TL.load(q["name"][0], ver)
                    except (KeyError, ValueError) as exc:
                        return self._json({"error": str(exc)}, 404)
                    return self._json({**rec, "runs": TL.runs(q["name"][0])})
                return self._json({"trees": TL.listing()})
            if u.path == "/api/trees":
                name = "".join(ch for ch in body.get("name", "") if ch.isalnum() or ch in "-_")
                if not name:
                    return self._json({"error": "name needed"}, 400)
                TREES.mkdir(parents=True, exist_ok=True)
                (TREES / f"{name}.json").write_text(json.dumps(body, indent=1), encoding="utf-8")
                return self._json({"ok": True, "name": name})
            self._json({"error": "not found"}, 404)

        def _mjpeg(self, name: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            last = -1
            try:
                while True:
                    jpg, last = state.frames.wait(name, last)
                    if jpg is None:
                        continue
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpg)).encode()
                        + b"\r\n\r\n"
                        + jpg
                        + b"\r\n"
                    )
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.close_connection = True

        def _sse(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            q = state.bus.subscribe()
            try:
                for msg in list(state.last):  # a reloaded page catches up with the current run
                    self.wfile.write(f"data: {json.dumps(msg, default=float)}\n\n".encode())
                self.wfile.flush()
                while True:
                    try:
                        msg = q.get(timeout=15)
                        self.wfile.write(f"data: {json.dumps(msg, default=float)}\n\n".encode())
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                state.bus.unsubscribe(q)
            self.close_connection = True

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8800)
    args = ap.parse_args()
    state = State()
    threading.Thread(target=worker, args=(state,), daemon=True).start()
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    httpd.daemon_threads = True
    print(f"G1 Cell Studio on http://{args.host}:{args.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
