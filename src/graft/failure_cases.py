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

# ---- states no built-in recovery handles (they need new code: Claude-written recovery) ---------
CASES += [
    {
        "id": "F25",
        "mode": "bowl upside down",
        "cause": "bowl turned over on the table (scene)",
        "effect": "the rim pinch finds no rim; every built-in recovery needs an upright bowl",
        "detect": "look: fitted bowl axis points down (upside_down)",
        "react": "new code: turn the bowl over, then place it; else ask a person",
        "origin": "designed (user request: states the policy was never developed for)",
        "scene": {**_BASE, "bowl_pose": "upside_down"},
        "faults": [],
    },
    {
        "id": "F26",
        "mode": "a box lies on the plate",
        "cause": "6 x 4.5 x 3.5 cm box on the plate (scene)",
        "effect": "the bowl is set down on the box, not on the plate",
        "detect": "look: bowl lifted / unknown object on the plate",
        "react": "new code: clear the plate, then place the bowl; else ask a person",
        "origin": "designed (user request: states the policy was never developed for)",
        "scene": {**_BASE, "plate_items": [{"size_m": [0.06, 0.045, 0.035]}]},
        "faults": [],
    },
    {
        "id": "F27",
        "mode": "plate leaning on the bowl (E1)",
        "cause": "plate leaning on the bowl: near edge on the rim, far edge on the table (scene)",
        "effect": "the bowl is hidden; the program grips the plate edge or knocks the stack",
        "detect": "look: plate lifted, bowl not visible (assumed under the plate)",
        "react": "new code: lift the plate off, set it down, then place the bowl; else ask",
        "origin": "designed (user request: extreme but possible states)",
        "scene": {**_BASE, "stack": "plate_on_bowl"},
        "faults": [],
    },
    {
        "id": "F28",
        "mode": "bowl upside down on the plate (E2)",
        "cause": "bowl turned over, lying on the plate (scene)",
        "effect": "looks almost done; a 'bowl near plate' check alone would pass",
        "detect": "look: bowl axis points down (upside_down)",
        "react": "new code: lift the bowl, turn it over, set it down upright; else ask",
        "origin": "designed (user request: extreme but possible states)",
        "scene": {**_BASE, "stack": "bowl_on_plate", "bowl_pose": "upside_down"},
        "faults": [],
    },
]

# ---- pack an order and load a drawer (tools/g1/tasks.py). A pick-and-place block approaches for
# steps 0-15, grips 16-19, lifts 20-25, carries 26-35, lowers 36-41 and lets go at 42; `during`
# points a fault at one block (the second item's pick, the drawer opening).
PACK = "pack_order"
DRAWER = "load_drawer"
ORDER = ["butter", "chocolate_pudding"]


def _case(cid, task, mode, cause, effect, detect, react, origin, faults):
    return {
        "id": cid,
        "task": task,
        "mode": mode,
        "cause": cause,
        "effect": effect,
        "detect": detect,
        "react": react,
        "origin": origin,
        "faults": faults,
    }


CASES += [
    _case(
        "F13",
        PACK,
        "none (nominal): pack butter + pudding",
        "no fault",
        "-",
        "-",
        "-",
        "baseline",
        [],
    ),
    _case(
        "F14",
        PACK,
        "item slips out of the hand during the carry",
        "slip butter at step 28 of its pick",
        "butter dropped beside the tray",
        "look + is inside (tray)",
        "retry the item (look, pick again)",
        "designed",
        [{"type": "slip", "object": "butter", "at": 28, "during": "pick_place:butter"}],
    ),
    _case(
        "F15",
        PACK,
        "item shifted after the look, before the grasp",
        "push butter 4 cm (+y) at step 3",
        "the hand closes beside the item",
        "look + is inside",
        "retry the item",
        "designed (stale look)",
        [
            {
                "type": "push",
                "object": "butter",
                "at": 3,
                "dx": 0.0,
                "dy": 0.04,
                "during": "pick_place:butter",
            }
        ],
    ),
    _case(
        "F16",
        PACK,
        "tray moved during the carry",
        "push tray 5 cm (+x) at step 28",
        "item set down on the tray wall or beside it",
        "look + is inside",
        "retry the item to the new tray pose",
        "designed (stale look)",
        [
            {
                "type": "push",
                "object": "tray",
                "at": 28,
                "dx": 0.05,
                "dy": 0.0,
                "during": "pick_place:butter",
            }
        ],
    ),
    _case(
        "F17",
        PACK,
        "an item that is not in the order lies in the tray",
        "cream cheese put into the tray (slot 2) at step 0",
        "the order ships with an extra item",
        "a check that unordered items are not in the tray",
        "hold and ask a person (PackML Held)",
        "designed (kitting: wrong part in the kit)",
        [
            {
                "type": "move",
                "object": "cream_cheese",
                "at": 0,
                "x": 0.382,
                "y": -0.07,
                "during": "pick_place:butter",
            }
        ],
    ),
    _case(
        "F18",
        PACK,
        "second item slips during its carry",
        "slip pudding at step 28 of its pick",
        "pudding dropped, butter already packed",
        "look + is inside",
        "retry the item",
        "designed",
        [
            {
                "type": "slip",
                "object": "chocolate_pudding",
                "at": 28,
                "during": "pick_place:chocolate_pudding",
            }
        ],
    ),
    _case(
        "F19",
        DRAWER,
        "none (nominal): open, load, close",
        "no fault",
        "-",
        "-",
        "-",
        "baseline",
        [],
    ),
    _case(
        "F20",
        DRAWER,
        "drawer jams at 3 cm open",
        "jam (max 3 cm) at step 0 of the opening",
        "the part does not fit in",
        "look + drawer is open (6 cm)",
        "retry, then hold and ask a person",
        "designed (machine tending: door does not open)",
        [{"type": "jam", "object": "drawer", "at": 0, "max_open_m": 0.03, "during": "drawer:open"}],
    ),
    _case(
        "F21",
        DRAWER,
        "part slips out of the hand during the carry",
        "slip cookies at step 28 of its pick",
        "part dropped on the cabinet or the table",
        "look + is inside (drawer)",
        "retry the load",
        "designed",
        [{"type": "slip", "object": "cookies", "at": 28, "during": "pick_place:cookies"}],
    ),
    _case(
        "F22",
        DRAWER,
        "part shifted after the look, before the grasp",
        "push cookies 4 cm (+y) at step 3",
        "the hand closes beside the part",
        "look + is inside",
        "retry the load",
        "designed (stale look)",
        [
            {
                "type": "push",
                "object": "cookies",
                "at": 3,
                "dx": 0.0,
                "dy": 0.04,
                "during": "pick_place:cookies",
            }
        ],
    ),
    _case(
        "F23",
        DRAWER,
        "drawer pushed shut after it was opened",
        "shut at step 0 of the load",
        "part set down on the closed drawer",
        "look + is inside; drawer is open before loading",
        "re-open the drawer, then load again",
        "designed (another machine closed the door)",
        [{"type": "shut", "object": "drawer", "at": 0, "during": "pick_place:cookies"}],
    ),
    _case(
        "F24",
        DRAWER,
        "drawer shut and stuck before the load",
        "jam (max 3 cm) and shut at step 0 of the load",
        "the part cannot go in at all",
        "look + drawer is open before loading",
        "retry, then hold and ask a person",
        "designed (combination)",
        [
            {"type": "shut", "object": "drawer", "at": 0, "during": "pick_place:cookies"},
            {
                "type": "jam",
                "object": "drawer",
                "at": 1,
                "max_open_m": 0.03,
                "during": "pick_place:cookies",
            },
        ],
    ),
]
CASE_BY_ID = {c["id"]: c for c in CASES}


def _with_look(spec: dict, plate_memory: str) -> dict:
    spec = copy.deepcopy(spec)
    for n in C.walk(spec):
        if n.get("tool") == "look":
            n.setdefault("params", {})["plate_memory"] = plate_memory
    return spec


def task_cell(task: str) -> list[dict]:
    """The one-workstation cell of a task's cases (robot at workstation 1)."""
    ws = {"id": "workstation", "task": task}
    if task == PACK:
        ws["order"] = list(ORDER)
    return [ws]


def _job(task: str, hardened: bool) -> dict:
    return C.job_tree(task_cell(task), hardened=hardened)


# tree versions per task. Bowl: v1 is the tree before the plate-memory fix, v2 the current one.
# Pack / drawer: v1 is the default job tree, v2 adds the checks the catalog asked for.
# `acts` = pick / drawer blocks a nominal run starts (more means a retry or a recovery ran).
TREES: dict[str, dict] = {
    "code_v1": {
        "label": "code + twin + reset (v1: look trusts the plate memory)",
        "spec": _with_look(C.TEMPLATES["deliver_code"]["spec"], "always"),
        "vla": False,
        "task": "bowl_to_plate",
    },
    "code_v2": {
        "label": "code + twin + reset (v2: plate footprint test)",
        "spec": _with_look(C.TEMPLATES["deliver_code"]["spec"], "footprint"),
        "vla": False,
        "task": "bowl_to_plate",
    },
    "smolvla_v2": {
        "label": "SmolVLA + twin recovery (v2)",
        "spec": _with_look(C.TEMPLATES["deliver_smolvla"]["spec"], "footprint"),
        "vla": True,
        "task": "bowl_to_plate",
    },
    "code_twin": {
        "label": "code + twin recovery + ask (no blind reset: the reset knocked the bowl off the "
        "table in F26 runs)",
        "spec": _with_look(C.deliver_tree("code", ["twin_code"]), "footprint"),
        "vla": False,
        "task": "bowl_to_plate",
    },
    "code_gen": {
        "label": "code + twin + reset + Claude-written recovery (paid API)",
        "spec": _with_look(C.TEMPLATES["deliver_code_gen"]["spec"], "footprint"),
        "vla": False,
        "task": "bowl_to_plate",
        "paid": True,
    },
    "pack_v1": {
        "label": "pack job (v1: each ordered item checked, 2 tries)",
        "spec": _job(PACK, False),
        "vla": False,
        "task": PACK,
        "acts": len(ORDER),
    },
    "pack_v2": {
        "label": "pack job (v2: + unordered items not in the tray)",
        "spec": _job(PACK, True),
        "vla": False,
        "task": PACK,
        "acts": len(ORDER),
    },
    "drawer_v1": {
        "label": "drawer job (v1: open, load, close, 2 tries each)",
        "spec": _job(DRAWER, False),
        "vla": False,
        "task": DRAWER,
        "acts": 3,
    },
    "drawer_v2": {
        "label": "drawer job (v2: re-open if shut before loading)",
        "spec": _job(DRAWER, True),
        "vla": False,
        "task": DRAWER,
        "acts": 3,
    },
}


def case_task(case: dict) -> str:
    return case.get("task", "bowl_to_plate")


def applies(case: dict, tree: str) -> bool:
    """A tree is only run on the cases of its own task."""
    return TREES[tree]["task"] == case_task(case)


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
    env = {
        "seed": seed,
        "start": "workstation",
        "scene": copy.deepcopy(case.get("scene")),
        "faults": copy.deepcopy(case["faults"]),
        "monitors": {},
        "render": False,
        "record": False,
    }
    if "task" in case:
        env["cell"] = task_cell(case["task"])
    env["case"] = case["id"]
    return env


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
        if not any(applies(c, t) for t in TREES):
            errs.append(f"{c['id']}: no tree for task {case_task(c)}")
    return errs
