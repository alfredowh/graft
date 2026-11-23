"""Failure-case catalog for the G1 cell: an FMEA-style list of failure modes, each one a fault
injection (scene + faults, the studio's env format) that any tree version can be run against.

Columns follow a process FMEA (IEC 60812, AIAG-VDA): failure mode, cause (how it is injected),
effect if nothing reacts, how the tree should detect it, how it should react. The reaction
classes are the ones industrial cells use: continue, retry or alternative branch (ABB RAPID
RETRY / TRYNEXT, BT fallback), hold and ask the operator (PackML Held, S7-GRAPH supervision
error + acknowledge). The *results* are never written here: `tools/g1/failure_catalog.py` runs
the cases and logs them under data/.

Stdlib only (the studio and the tests import it).
"""

from __future__ import annotations

import copy

from tools.g1 import bt_catalog as C

SEEDS = [1000, 1001, 1002]  # held-out layouts; scene cases fix the layout and run once
# fault steps count from the start of the first policy block; the code program grasps at about
# step 15 and releases at about step 53 (robot starts at the workstation). A plate push after the
# release would teleport the plate from under the bowl, so plate faults stay before step 50.

# seed 1000's layout, the base of the scene cases (bowl 0.342,-0.204; plate 0.338,-0.060)
_BASE = {"bowl_xy": [0.342, -0.204], "plate_xy": [0.338, -0.06], "bowl_yaw_deg": 10}

CASES: list[dict] = [
    {
        "id": "F01",
        "mode": "none (nominal)",
        "cause": "no fault",
        "effect": "-",
        "detect": "-",
        "react": "-",
        "origin": "baseline",
        "faults": [],
    },
    {
        "id": "F02",
        "mode": "bowl slips out of the hand during the carry",
        "cause": "slip at the first held step after step 30",
        "effect": "bowl dropped on the table, task not done",
        "detect": "look + on_top_of (camera twin)",
        "react": "recovery branch (re-grasp from the twin)",
        "origin": "designed (deployment matrix)",
        "faults": [{"type": "slip", "object": "bowl", "at": 30}],
    },
    {
        "id": "F03",
        "mode": "bowl shifted a little before the grasp",
        "cause": "push bowl 4 cm at step 5",
        "effect": "grasp misses or catches the rim off-centre",
        "detect": "look + on_top_of",
        "react": "recovery branch",
        "origin": "designed (deployment matrix 'bump')",
        "faults": [{"type": "push", "object": "bowl", "at": 5, "dx": 0.03, "dy": 0.03}],
    },
    {
        "id": "F04",
        "mode": "bowl shifted out of the VLA training area",
        "cause": "push bowl 10 cm (+x) at step 5",
        "effect": "SmolVLA reaches into its training area, misses",
        "detect": "look + on_top_of; in_region warns",
        "react": "recovery branch from the twin",
        "origin": "designed (deployment matrix finding: 13/13 bumps outside the area failed)",
        "faults": [{"type": "push", "object": "bowl", "at": 5, "dx": 0.10, "dy": 0.0}],
    },
    {
        "id": "F05",
        "mode": "bowl shoved towards the plate after the survey",
        "cause": "push bowl (3 cm, 8.5 cm) towards the plate at step 4",
        "effect": "the hand plans from the stale survey and knocks the plate",
        "detect": "look sees the plate moved; on_top_of",
        "react": "recovery branch; else ask a person",
        "origin": "found in the studio (live drag of the bowl, 2026-11-22)",
        "faults": [{"type": "push", "object": "bowl", "at": 4, "dx": 0.03, "dy": 0.085}],
    },
    {
        "id": "F06",
        "mode": "plate pushed a little during the carry",
        "cause": "push plate 4 cm (+x) at step 30",
        "effect": "bowl placed beside the plate",
        "detect": "look must not trust the stale plate memory",
        "react": "recovery branch to the new plate pose",
        "origin": "found in the studio (scheduled plate move, false 'done')",
        "faults": [{"type": "push", "object": "plate", "at": 30, "dx": 0.04, "dy": 0.0}],
    },
    {
        "id": "F07",
        "mode": "plate moved far during the carry",
        "cause": "push plate (-6 cm, +5 cm) at step 30",
        "effect": "bowl placed where the plate was",
        "detect": "look must not trust the stale plate memory",
        "react": "recovery branch to the new plate pose",
        "origin": "found in the studio (scheduled plate move, false 'done')",
        "faults": [{"type": "push", "object": "plate", "at": 30, "dx": -0.06, "dy": 0.05}],
    },
    {
        "id": "F08",
        "mode": "plate moved before the grasp",
        "cause": "push plate 5 cm (+x) at step 5",
        "effect": "bowl placed at the surveyed plate pose",
        "detect": "look + on_top_of",
        "react": "recovery branch",
        "origin": "designed (stale survey)",
        "faults": [{"type": "push", "object": "plate", "at": 5, "dx": 0.05, "dy": 0.0}],
    },
    {
        "id": "F09",
        "mode": "two faults: slip, then the plate is pushed",
        "cause": "slip after step 25 + push plate 4 cm at step 40",
        "effect": "bowl dropped and the plate memory is stale",
        "detect": "look + on_top_of",
        "react": "recovery branch",
        "origin": "designed (combination)",
        "faults": [
            {"type": "slip", "object": "bowl", "at": 25},
            {"type": "push", "object": "plate", "at": 40, "dx": 0.04, "dy": 0.0},
        ],
    },
    {
        "id": "F10",
        "mode": "obstacle on the carry path",
        "cause": "4 cm box between bowl and plate (scene)",
        "effect": "collision with an object the camera twin does not model",
        "detect": "on_top_of only (obstacles are not in the twin)",
        "react": "recovery branch; else ask a person",
        "origin": "designed (scene builder)",
        "scene": {**_BASE, "obstacles": [{"xy": [0.34, -0.132], "size_m": 0.04}]},
        "faults": [],
    },
    {
        "id": "F11",
        "mode": "bowl at the edge of the reach map",
        "cause": "bowl at (0.45, -0.30) (scene)",
        "effect": "grasp out of reach or awkward",
        "detect": "look + on_top_of",
        "react": "recovery branch; else ask a person",
        "origin": "designed (scene builder)",
        "scene": {**_BASE, "bowl_xy": [0.45, -0.30]},
        "faults": [],
    },
    {
        "id": "F12",
        "mode": "bowl close to the plate, outside the VLA training area",
        "cause": "bowl at (0.27, -0.17) (scene)",
        "effect": "SmolVLA reaches into its training area",
        "detect": "look + on_top_of",
        "react": "recovery branch from the twin",
        "origin": "designed (scene builder)",
        "scene": {**_BASE, "bowl_xy": [0.27, -0.17]},
        "faults": [],
    },
]
CASE_BY_ID = {c["id"]: c for c in CASES}


def _with_look(spec: dict, plate_memory: str) -> dict:
    spec = copy.deepcopy(spec)
    for n in C.walk(spec):
        if n.get("tool") == "look":
            n.setdefault("params", {})["plate_memory"] = plate_memory
    return spec


# tree versions: v1 is the tree before the plate-memory fix, v2 the current one
TREES: dict[str, dict] = {
    "code_v1": {
        "label": "code + twin + reset (v1: look trusts the plate memory)",
        "spec": _with_look(C.TEMPLATES["deliver_code"]["spec"], "always"),
        "vla": False,
    },
    "code_v2": {
        "label": "code + twin + reset (v2: plate footprint test)",
        "spec": _with_look(C.TEMPLATES["deliver_code"]["spec"], "footprint"),
        "vla": False,
    },
    "smolvla_v2": {
        "label": "SmolVLA + twin recovery (v2)",
        "spec": _with_look(C.TEMPLATES["deliver_smolvla"]["spec"], "footprint"),
        "vla": True,
    },
}

# verdicts, worst first (an undetected failure is worse than an escalation: FMEA detection)
VERDICTS = {
    "false_done": "tree said done, simulator says not done (undetected)",
    "error": "the run crashed or timed out",
    "escalated": "detected, no recovery worked, a person was asked",
    "false_reject": "task done by truth, the tree did not accept it",
    "recovered": "detected and fixed by a recovery branch",
    "main": "done by the main skill",
}


def env_for(case: dict, seed: int) -> dict:
    """The studio env for one case on one layout seed (no video, robot starts at the workstation:
    the walk is not under test)."""
    return {
        "seed": seed,
        "start": "workstation",
        "scene": copy.deepcopy(case.get("scene")),
        "faults": copy.deepcopy(case["faults"]),
        "monitors": {},
        "render": False,
        "record": False,
    }


def seeds_for(case: dict) -> list[int]:
    return [SEEDS[0]] if case.get("scene") else list(SEEDS)


def verdict(status: str | None, truth: bool, policy_starts: int) -> str:
    if status not in ("SUCCESS", "FAILURE"):
        return "error"
    if status == "SUCCESS":
        if not truth:
            return "false_done"
        return "main" if policy_starts <= 1 else "recovered"
    return "false_reject" if truth else "escalated"


def check_cases() -> list[str]:
    errs = []
    for c in CASES:
        scene_errs, _ = C.check_scene(c.get("scene"))
        errs += [f"{c['id']}: {e}" for e in scene_errs + C.check_faults(c["faults"])]
    return errs
