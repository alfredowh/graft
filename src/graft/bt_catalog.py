"""Block catalog for the G1 cell studio: tools, skills, task templates, environment options.

Standard library only (the studio server, the tree builder and the tests all read it). A behavior
tree is described as a JSON spec, the same thing the graphical editor produces:

    {"type": "sequence" | "fallback" | "retry" | "inverter", "id": ..., "name": ...,
     "n": 3 (retry only), "children": [...]}
    {"type": "skill", "id": ..., "name": "bowl to plate", "skill": "bowl_to_plate_code",
     "children": [...]}                         a skill is a named group of tools (runs in order)
    {"type": "tool", "id": ..., "tool": "is_visible", "params": {"object": "bowl"}}

Tools are actions (they move the robot or think) or conditions (instant checks on the latest camera
twin or the robot state). Items marked `enabled: False` are planned but not built; the editor shows
them greyed out and `validate()` rejects them.
"""

from __future__ import annotations

import copy
import json
import math
from xml.sax.saxutils import quoteattr

OBJECTS = ["bowl", "plate"]
LOCATIONS = ["workstation", "workstation_2", "dock"]
# task objects of the other workstation tasks (src/graft/tasks.py; kept here as plain lists so this
# module stays standard library)
PACK_ITEMS = ["butter", "cream_cheese", "chocolate_pudding"]
DRAWER_PART = "cookies"
ITEMS = [*PACK_ITEMS, DRAWER_PART]
CONTAINERS = ["tray", "drawer"]
TASK_IDS = ["bowl_to_plate", "pack_order", "load_drawer"]
DRAWER_TRAVEL_M = 0.08  # task_specs.DRAWER["travel"]
BOWL_POSES = ["upright", "upside_down", "on_side"]  # sim.BOWL_POSES
# base-frame boxes (x, y metres): the measured reach map and the bowl area of the training layouts
REGIONS = {
    "reach_map": {"x": [0.29, 0.41], "y": [-0.30, -0.05]},
    "vla_training_area": {"x": [0.30, 0.38], "y": [-0.27, -0.16]},
}
POLICY_IMPLS = {
    "code": "code program (expert, planned on perceived poses)",
    "smolvla": "SmolVLA fine-tuned on retargeted human clips (10k steps)",
    "smolvla_recovery": "SmolVLA fine-tuned on recovery episodes",
}


def _enum(name, options, default=None, label=None):
    return {
        "name": name,
        "label": name.replace("_", " ") if label is None else label,
        "type": "enum",
        "options": options,
        "default": default or options[0],
    }


def _num(name, default, lo, hi, label=None, step=None):
    return {
        "name": name,
        "label": name.replace("_", " ") if label is None else label,
        "type": "number",
        "default": default,
        "min": lo,
        "max": hi,
        "step": step,
    }


def _bool(name, default, label=None):
    return {
        "name": name,
        "label": name.replace("_", " ") if label is None else label,
        "type": "bool",
        "default": default,
    }


def _text(name, default, label=None):
    return {
        "name": name,
        "label": name.replace("_", " ") if label is None else label,
        "type": "text",
        "default": default,
    }


TOOLS: list[dict] = [
    # ---- actions -------------------------------------------------------------------------------
    {
        "id": "walk_to",
        "kind": "action",
        "label": "walk to",
        "params": [_enum("target", LOCATIONS, label="")],
        "doc": "Deterministic footstep walk (legs kinematic). No-op if already there.",
    },
    {
        "id": "survey",
        "kind": "action",
        "label": "survey the cell",
        "params": [],
        "doc": "Arm out of view, camera twin, remember the static objects (plate) and the start "
        "poses. Code policies read their object poses from this survey.",
    },
    {
        "id": "look",
        "kind": "action",
        "label": "look at the table",
        "params": [
            _bool("release_first", False, label="open hand + lift first"),
            _enum("plate_memory", ["footprint", "always"], label="plate memory"),
        ],
        "doc": "Arm out of the head camera's view, then build the camera twin (RGB-D, object "
        "fits). Conditions read the latest twin. A plate hidden by the bowl falls back to the "
        "survey: 'footprint' keeps the fresh estimate when the plate was moved (v2), 'always' "
        "trusts the survey (v1, reports done when the plate moved mid-carry).",
    },
    {
        "id": "move_arm",
        "kind": "action",
        "label": "move arm to",
        "params": [_enum("pose", ["home", "clear_view", "lift"], label="")],
        "doc": "home = the start pose the skills were trained from; clear_view = out of the camera "
        "view; lift = 6 cm straight up.",
    },
    {
        "id": "open_hand",
        "kind": "action",
        "label": "open hand",
        "params": [],
        "doc": "Open the Dex3 hand (releases a held object).",
    },
    {
        "id": "policy",
        "kind": "action",
        "label": "policy",
        "params": [
            _enum("impl", list(POLICY_IMPLS), label=""),
            _enum("pick", ["bowl"], label="pick"),
            _enum("place_on", ["plate"], label="place on"),
            _enum("objects_from", ["survey", "twin"], label="poses from"),
            _bool("monitor", False, label="monitored"),
        ],
        "doc": "A manipulation policy as one block, 10-D TCP actions at 10 Hz. Code reads object "
        "poses from the survey or the latest twin; SmolVLA reads the cameras. 'monitored' "
        "attaches the trajectory monitor: an alarm stops the policy (FAILURE).",
    },
    {
        "id": "rehearse_in_twin",
        "kind": "action",
        "label": "rehearse in twin",
        "params": [_enum("impl", ["code"], label="")],
        "doc": "Build a simulation from the latest twin and run the program there first. SUCCESS "
        "only if the bowl ends on the plate in the twin.",
    },
    {
        "id": "generated_recovery",
        "kind": "action",
        "label": "Claude writes recovery code",
        "params": [_enum("model", ["claude"], label=""), _num("attempts", 2, 1, 3, step=1)],
        "doc": "Claude (claude-opus-5-5) writes a new recovery program from the latest twin, what "
        "was tried and the head-camera image. It is rehearsed in a twin first and runs on the "
        "robot only if the rehearsal finishes the task; a failed rehearsal goes back to Claude. "
        "Paid API: budget in src/graft/recovery_writer.py.",
    },
    {
        "id": "saved_recovery",
        "kind": "action",
        "label": "run saved recovery",
        "params": [_text("recovery", "", label=""), _bool("rehearse_first", True)],
        "doc": "Run a saved recovery program (data/g1_studio/recoveries/<id>, e.g. one Claude "
        "wrote earlier) on the latest twin: rehearsed in the twin first (default), then on the "
        "robot. No model call.",
    },
    {
        "id": "ask_human",
        "kind": "action",
        "label": "ask a person",
        "params": [
            _text("question", "The bowl is not on the plate. Can you help?", label=""),
            _num("timeout_s", 60, 1, 600, label="timeout s"),
        ],
        "doc": "Escalation. The question appears in the studio; 'placed by hand' moves the bowl in "
        "the simulation (logged as a human intervention) and returns SUCCESS.",
    },
    {
        "id": "task_look",
        "kind": "action",
        "label": "look at the task objects",
        "params": [],
        "doc": "Arm out of view, head-camera depth + masks, each object of this workstation's task "
        "as its point cloud's centre and top (the drawer also as front face and opening). "
        "pick_place, drawer and the task conditions read this estimate.",
    },
    {
        "id": "pick_place",
        "kind": "action",
        "label": "pick and place",
        "params": [
            _enum("object", ITEMS, label=""),
            _enum("into", CONTAINERS, label="into"),
        ],
        "doc": "Code program: top pinch of the box at its perceived pose, carry, set it down in "
        "the perceived container (tray: next free slot; drawer: the open part). Reads the latest "
        "'look at the task objects'; the check after it decides success.",
    },
    {
        "id": "drawer",
        "kind": "action",
        "label": "drawer",
        "params": [_enum("action", ["open", "close"], label="")],
        "doc": "Code program: hook the perceived handle from above, pull 8 cm (open) or push "
        "until the end stop (close), let go.",
    },
    {
        "id": "wait",
        "kind": "action",
        "label": "wait",
        "params": [_num("seconds", 1.0, 0.1, 30, label="s", step=0.1)],
        "doc": "Hold the arm still (physics keeps running).",
    },
    # ---- conditions ----------------------------------------------------------------------------
    {
        "id": "is_visible",
        "kind": "condition",
        "label": "is visible",
        "params": [
            _enum("object", OBJECTS, label=""),
            _num("min_points", 30, 1, 5000, label="min points"),
        ],
        "doc": "The object has enough depth points in the latest twin (plate: or remembered).",
    },
    {
        "id": "on_top_of",
        "kind": "condition",
        "label": "is on top of",
        "params": [
            _enum("object", ["bowl"], label=""),
            _enum("target", ["plate"], label=""),
            _num("max_dist_m", 0.03, 0.005, 0.1, label="within m", step=0.005),
        ],
        "doc": "Perceived centres closer than max_dist_m, upright, resting (not lifted). 0.03 m "
        "keeps a margin for the twin's 1-2 cm error at the plate rim (truth threshold 4.5 cm).",
    },
    {
        "id": "is_upright",
        "kind": "condition",
        "label": "is upright",
        "params": [_enum("object", ["bowl"], label="")],
        "doc": "Not tipped over (twin point spread).",
    },
    {
        "id": "scene_nominal",
        "kind": "condition",
        "label": "scene as expected",
        "params": [],
        "doc": "Precondition from the latest twin: bowl seen and upright, plate seen, flat and not "
        "lifted, nothing else on the plate. A main program run on another state can make it "
        "worse (F28: the bowl knocked off the plate), so the tree goes to recoveries instead.",
    },
    {
        "id": "in_region",
        "kind": "condition",
        "label": "is inside",
        "params": [_enum("object", OBJECTS, label=""), _enum("region", list(REGIONS), label="")],
        "doc": "Perceived centre inside a region: reach_map (measured IK reach) or "
        "vla_training_area (where the SmolVLA's training bowls started; it failed all 13 bumps "
        "that pushed the bowl outside).",
    },
    {
        "id": "is_holding",
        "kind": "condition",
        "label": "is holding",
        "params": [_enum("object", ["bowl", *ITEMS], label="")],
        "doc": "Hand state: the grasp is active on this object.",
    },
    {
        "id": "in_container",
        "kind": "condition",
        "label": "is inside",
        "params": [_enum("object", ITEMS, label=""), _enum("container", CONTAINERS, label="")],
        "doc": "From the latest task look: the item's perceived centre inside the tray footprint "
        "(1 cm margin) or inside the open drawer, low (resting, not held).",
    },
    {
        "id": "drawer_is",
        "kind": "condition",
        "label": "drawer is",
        "params": [_enum("state", ["open", "closed"], label="")],
        "doc": "From the latest task look: perceived opening at least 6 cm (open) or under 1.6 cm "
        "(closed; the front-face estimate reads ~0.6 cm open when shut).",
    },
    {
        "id": "robot_at",
        "kind": "condition",
        "label": "robot is at",
        "params": [_enum("location", LOCATIONS, label="")],
        "doc": "Where the robot stands.",
    },
    # ---- planned, not built --------------------------------------------------------------------
    {
        "id": "request_demo",
        "kind": "action",
        "label": "request one demonstration",
        "params": [],
        "enabled": False,
        "doc": "Not built: a targeted human demonstration of the failed situation.",
    },
    {
        "id": "sam3_segment",
        "kind": "action",
        "label": "segment with SAM 3",
        "params": [],
        "enabled": False,
        "doc": "Not built: the twin uses the simulator's masks as a SAM 3 stand-in.",
    },
    {
        "id": "object_monitor",
        "kind": "condition",
        "label": "object state as expected",
        "params": [],
        "enabled": False,
        "doc": "Not built: a monitor on object poses and grasp state. The trajectory monitor "
        "catches code failures (58/58) but few SmolVLA failures, which move smoothly to the "
        "wrong place.",
    },
]
TOOL_BY_ID = {t["id"]: t for t in TOOLS}
for _t in TOOLS:
    _t.setdefault("enabled", True)


def tool(tid: str, **params) -> dict:
    """A tool node with defaults filled in (params override)."""
    p = {q["name"]: q["default"] for q in TOOL_BY_ID[tid]["params"]}
    unknown = set(params) - set(p)
    if unknown:
        raise KeyError(f"{tid}: unknown params {sorted(unknown)}")
    p.update(params)
    return {"type": "tool", "tool": tid, "params": p}


def _check():
    return [tool("look"), tool("on_top_of")]


SKILLS: list[dict] = [
    {
        "id": "go_to_workstation",
        "name": "go to workstation",
        "role": "navigation",
        "children": [tool("walk_to", target="workstation"), tool("survey")],
        "doc": "Walk from the dock to the table and survey the cell.",
    },
    {
        "id": "go_to_dock",
        "name": "go to dock",
        "role": "navigation",
        "children": [tool("walk_to", target="dock")],
        "doc": "Walk back to the dock.",
    },
    {
        "id": "bowl_to_plate_code",
        "name": "bowl to plate · code",
        "role": "main",
        "children": [tool("policy", impl="code"), *_check()],
        "doc": "Code program on the surveyed poses, then look and check.",
    },
    {
        "id": "bowl_to_plate_smolvla",
        "name": "bowl to plate · SmolVLA",
        "role": "main",
        "children": [tool("policy", impl="smolvla"), *_check()],
        "doc": "SmolVLA from the home pose (16/20 held-out layouts alone), then look and check.",
    },
    {
        "id": "recover_twin_code",
        "name": "recover · program from twin",
        "role": "recovery",
        "recovery": "twin_code",
        "children": [
            tool("look", release_first=True),
            tool("is_visible", object="bowl"),
            tool("is_upright", object="bowl"),
            tool("rehearse_in_twin"),
            tool("policy", impl="code", objects_from="twin"),
            *_check(),
        ],
        "doc": "Twin from the camera, rehearse the program on the twin's poses, then run it.",
    },
    {
        "id": "recover_reset_code",
        "name": "recover · reset + code",
        "role": "recovery",
        "recovery": "reset_code",
        "children": [
            tool("look", release_first=True),
            tool("move_arm", pose="home"),
            tool("policy", impl="code", objects_from="twin"),
            *_check(),
        ],
        "doc": "Look, arm to the start pose, run the program again on fresh poses.",
    },
    {
        "id": "recover_reset_smolvla",
        "name": "recover · reset + SmolVLA",
        "role": "recovery",
        "recovery": "reset_vla",
        "children": [tool("move_arm", pose="home"), tool("policy", impl="smolvla"), *_check()],
        "doc": "Arm to the start pose the SmolVLA was trained from, roll it out again.",
    },
    {
        "id": "recover_smolvla",
        "name": "recover · recovery SmolVLA",
        "role": "recovery",
        "recovery": "vla_recovery",
        "children": [tool("policy", impl="smolvla_recovery"), *_check()],
        "doc": "A SmolVLA fine-tuned on 200 post-failure episodes, run from where the arm is.",
    },
    {
        "id": "escalate",
        "name": "escalate · ask a person",
        "role": "escalation",
        "children": [tool("ask_human")],
        "doc": "All recoveries failed: ask a person.",
    },
    {
        "id": "recover_generated_code",
        "name": "recover · Claude-written code",
        "role": "recovery",
        "recovery": "generated_code",
        "children": [
            tool("look", release_first=True),
            tool("generated_recovery"),
            *_check(),
        ],
        "doc": "Look, let Claude write a recovery program for this situation, rehearse it in "
        "the twin, run it, check. For states no built-in recovery handles (bowl upside down, "
        "something on the plate).",
    },
    {
        "id": "recover_demo",
        "name": "recover · one targeted demonstration",
        "role": "recovery",
        "recovery": "demo",
        "enabled": False,
        "children": [{"type": "tool", "tool": "request_demo", "params": {}}],
        "doc": "Not built: one human demonstration of this failure, then retrain or re-synthesize.",
    },
]
SKILLS += [
    {
        "id": "go_to_workstation_2",
        "name": "go to workstation 2",
        "role": "navigation",
        "children": [tool("walk_to", target="workstation_2")],
        "doc": "Walk to the second workstation (1.6 m to the left of the first).",
    },
    {
        "id": "pack_item",
        "name": "pack one item",
        "role": "main",
        "children": [
            tool("task_look"),
            tool("pick_place", object="butter", into="tray"),
            tool("task_look"),
            tool("in_container", object="butter", container="tray"),
        ],
        "doc": "Look, pick the item into the kitting tray, look again, check it is inside. Set "
        "the item in both the pick and the check block.",
    },
    {
        "id": "open_drawer",
        "name": "open the drawer",
        "role": "main",
        "children": [
            tool("task_look"),
            tool("drawer", action="open"),
            tool("task_look"),
            tool("drawer_is", state="open"),
        ],
        "doc": "Look, pull the drawer open, look, check it is open.",
    },
    {
        "id": "load_part",
        "name": "put the part in the drawer",
        "role": "main",
        "children": [
            tool("task_look"),
            tool("pick_place", object=DRAWER_PART, into="drawer"),
            tool("task_look"),
            tool("in_container", object=DRAWER_PART, container="drawer"),
        ],
        "doc": "Look, put the part into the open drawer, look, check it is inside.",
    },
    {
        "id": "close_drawer",
        "name": "close the drawer",
        "role": "main",
        "children": [
            tool("task_look"),
            tool("drawer", action="close"),
            tool("task_look"),
            tool("drawer_is", state="closed"),
        ],
        "doc": "Look, push the drawer shut, look, check it is closed.",
    },
]
SKILL_BY_ID = {s["id"]: s for s in SKILLS}
for _s in SKILLS:
    _s.setdefault("enabled", True)

TASKS = [
    {
        "id": "bowl_to_plate",
        "name": "Bowl to plate",
        "instruction": "put the bowl on the plate",
        "success": "bowl centre within 4.5 cm of the plate centre, upright, released "
        "(simulator truth, evaluation only; the tree itself decides from the camera twin)",
        "enabled": True,
    },
    {
        "id": "go_to_workstation",
        "name": "Go to workstation",
        "instruction": "walk from the dock to the workstation",
        "success": "pelvis within 5 cm of the stand point",
        "enabled": True,
    },
    {
        "id": "pack_order",
        "name": "Pack an order (kitting)",
        "instruction": "put the ordered boxes into the tray",
        "success": "every ordered box inside the tray, no other box in it, hand empty "
        "(simulator truth, evaluation only)",
        "enabled": True,
    },
    {
        "id": "load_drawer",
        "name": "Load a drawer (machine tending)",
        "instruction": "open the drawer, put the part in, close the drawer",
        "success": "drawer closed (under 1 cm), part inside it, hand empty (simulator truth)",
        "enabled": True,
    },
    {
        "id": "new_task",
        "name": "New task from a demo video",
        "instruction": "",
        "success": "",
        "enabled": False,
        "doc": "Needs a demonstration, retargeting and a policy per task (the bowl-to-plate path).",
    },
]

ENVIRONMENTS = [
    {
        "id": "g1_cell",
        "name": "Unitree G1 + Dex3 cell (MuJoCo)",
        "enabled": True,
        "doc": "29-DoF G1, right arm + Dex3 hand, table with bowl and plate, dock 1.3 m away. "
        "Legs kinematic, grasp held by a weld assist, twin masks from the simulator.",
    },
    {
        "id": "libero_franka",
        "name": "Franka Panda, LIBERO bowl on plate",
        "enabled": False,
        "doc": "A LIBERO arm scene; needs a robot adapter, not wired into GRAFT yet.",
    },
    {"id": "real_g1", "name": "Real G1", "enabled": False, "doc": "No hardware in this project."},
]

DISTURBANCES = {
    "none": "no injected failure",
    "slip": "grasp lost mid-carry at policy step N (the bowl drops)",
    "bump": "bowl pushed by (dx, dy) at policy step N",
}

# ---- scene building and fault injection ----------------------------------------------------------
# Scene = initial placement (overrides the seed's sampled layout); faults = trigger + atomic action,
# the pattern of CARLA ScenarioRunner (trigger conditions + atomic behaviours). Base frame, metres.
TABLE_AREA = {"x": [0.24, 0.48], "y": [-0.36, 0.04]}  # editable part of the table (map bounds)
OBSTACLE_SIZES_M = [0.03, 0.08]  # box edge length range
FAULTS = {
    "slip": {
        "doc": "grasp lost: the object drops (only while holding it)",
        "objects": ["bowl", *ITEMS],
        "params": [],
    },
    "push": {
        "doc": "object pushed by (dx, dy) on the table",
        "objects": [*OBJECTS, *ITEMS, "tray"],
        "params": ["dx", "dy"],
    },
    "move": {
        "doc": "object moved to (x, y) on its table (a person or another machine moved it)",
        "objects": [*OBJECTS, *ITEMS, "tray"],
        "params": ["x", "y"],
    },
    "jam": {
        "doc": "the drawer sticks: it cannot open further than max_open_m (worn rail, part caught)",
        "objects": ["drawer"],
        "params": ["max_open_m"],
    },
    "shut": {
        "doc": "the drawer is pushed shut (a person or another machine closed it)",
        "objects": ["drawer"],
        "params": [],
    },
}
FAULT_MAX_PUSH_M = 0.25
FAULT_MAX_STEP = 400
# a fault's steps count from the first block that runs on its object, or from the first block of
# the tool named in `during` ("pick_place", or "pick_place:<object>", "drawer:<action>", "policy")
FAULT_DURING = ["policy", "pick_place", "drawer"]


def _in(box: dict, xy) -> bool:
    return box["x"][0] <= xy[0] <= box["x"][1] and box["y"][0] <= xy[1] <= box["y"][1]


def _xy(v) -> tuple[float, float] | None:
    try:
        x, y = float(v[0]), float(v[1])
    except (TypeError, ValueError, IndexError):
        return None
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


def check_scene(scene: dict | None) -> tuple[list[str], list[str]]:
    """(errors, warnings) for a scene override. Errors stop a run; warnings say where a policy is
    outside what it was built or trained for (that is often the point of the test)."""
    errs: list[str] = []
    warns: list[str] = []
    if not scene:
        return errs, warns
    pos = {}
    for name in OBJECTS:
        key = f"{name}_xy"
        if key not in scene:
            errs.append(f"scene: {key} missing")
            continue
        xy = _xy(scene[key])
        if xy is None or not _in(TABLE_AREA, xy):
            errs.append(f"scene: {name} must be on the table area {TABLE_AREA}")
            continue
        pos[name] = xy
    stack = scene.get("stack")
    if stack not in (None, "plate_on_bowl", "bowl_on_plate"):
        errs.append("scene: stack must be plate_on_bowl or bowl_on_plate")
    if len(pos) == 2:
        if math.dist(pos["bowl"], pos["plate"]) < 0.10 and not stack:
            errs.append("scene: bowl and plate overlap (centres < 10 cm apart)")
        for name, xy in pos.items():
            if not _in(REGIONS["reach_map"], xy):
                warns.append(f"{name} is outside the measured reach map")
        if not _in(REGIONS["vla_training_area"], pos["bowl"]):
            warns.append("bowl is outside the SmolVLA training area")
    for i, ob in enumerate(scene.get("obstacles") or []):
        xy = _xy(ob.get("xy"))
        size = ob.get("size_m", 0.05)
        if xy is None or not _in(TABLE_AREA, xy):
            errs.append(f"obstacle {i + 1}: must be on the table area")
            continue
        if not isinstance(size, (int, float)) or not (
            OBSTACLE_SIZES_M[0] <= size <= OBSTACLE_SIZES_M[1]
        ):
            errs.append(f"obstacle {i + 1}: size outside {OBSTACLE_SIZES_M} m")
        for name, p in pos.items():
            if math.dist(xy, p) < 0.065:
                errs.append(f"obstacle {i + 1}: overlaps the {name}")
    if len(scene.get("obstacles") or []) > 4:
        errs.append("scene: at most 4 obstacles")
    if scene.get("bowl_pose", "upright") not in BOWL_POSES:
        errs.append(f"scene: bowl_pose must be one of {BOWL_POSES}")
    items = scene.get("plate_items") or []
    if len(items) > 2:
        errs.append("scene: at most 2 items on the plate")
    for i, it in enumerate(items):
        sz = it.get("size_m")
        if not (isinstance(sz, list) and len(sz) == 3 and all(0.02 <= v <= 0.08 for v in sz)):
            errs.append(f"plate item {i + 1}: size_m must be 3 values of 0.02-0.08 m")
    if scene.get("bowl_pose", "upright") != "upright" or items or stack:
        warns.append("the main program assumes an upright bowl and an empty plate")
    if scene.get("obstacles"):
        warns.append("obstacles are not in the camera twin: a twin rehearsal ignores them")
    return errs, warns


def faults_from_env(env: dict) -> list[dict]:
    """Normalised fault list. The legacy single `disturb` (slip / bump) maps onto it."""
    out = [dict(f) for f in env.get("faults") or []]
    dis = env.get("disturb") or {}
    if dis.get("type") == "slip":
        out.insert(0, {"type": "slip", "object": "bowl", "at": int(dis.get("at", 30))})
    elif dis.get("type") == "bump":
        out.insert(
            0,
            {
                "type": "push",
                "object": "bowl",
                "at": int(dis.get("at", 6)),
                "dx": float(dis.get("dx", 0.045)),
                "dy": float(dis.get("dy", 0.0)),
            },
        )
    return out


def check_faults(faults: list[dict]) -> list[str]:
    errs = []
    for i, f in enumerate(faults):
        where = f"fault {i + 1}"
        spec = FAULTS.get(f.get("type"))
        if spec is None:
            errs.append(f"{where}: type must be one of {list(FAULTS)}")
            continue
        if f.get("object", "bowl") not in spec["objects"]:
            errs.append(f"{where}: {f['type']} applies to {spec['objects']}")
        at = f.get("at")
        if not isinstance(at, int) or not 0 <= at <= FAULT_MAX_STEP:
            errs.append(f"{where}: step must be 0-{FAULT_MAX_STEP}")
        if f["type"] == "push":
            d = _xy([f.get("dx"), f.get("dy")])
            if d is None or math.hypot(*d) > FAULT_MAX_PUSH_M:
                errs.append(f"{where}: push must be at most {FAULT_MAX_PUSH_M} m")
        if f["type"] == "move":
            xy = _xy([f.get("x"), f.get("y")])
            if xy is None or not _in(TABLE_AREA, xy):
                errs.append(f"{where}: target must be on the table area")
        if f["type"] == "jam":
            m = f.get("max_open_m")
            if not isinstance(m, (int, float)) or not 0.0 <= m <= DRAWER_TRAVEL_M:
                errs.append(f"{where}: max_open_m must be 0-{DRAWER_TRAVEL_M}")
        during = f.get("during")
        if during is not None and (
            not isinstance(during, str) or during.split(":")[0] not in FAULT_DURING
        ):
            errs.append(f"{where}: during must start with one of {FAULT_DURING}")
    if len(faults) > 6:
        errs.append("at most 6 faults")
    return errs


def skill_node(sid: str, **overrides) -> dict:
    s = SKILL_BY_ID[sid]
    return {
        "type": "skill",
        "skill": sid,
        "name": s["name"],
        "children": copy.deepcopy(s["children"]),
        **overrides,
    }


def saved_skill_node(rid: str) -> dict:
    """The recovery skill of a saved program (look, run it, look, check)."""
    return {
        "type": "skill",
        "skill": f"recover_saved_{rid}",
        "name": f"recover · saved: {rid}",
        "children": [
            tool("look", release_first=True),
            tool("saved_recovery", recovery=rid),
            *_check(),
        ],
    }


def deliver_tree(
    main: str = "code", recoveries: list[str] | None = None, monitor: bool = False
) -> dict:
    """The evaluated deployment tree: walk in, main skill + check, recoveries, ask, walk back.
    main: code | smolvla; recoveries: recovery ids (twin_code, reset_code, reset_vla,
    vla_recovery) in order."""
    rec_skill = {s["recovery"]: s["id"] for s in SKILLS if "recovery" in s}
    main_skill = skill_node(f"bowl_to_plate_{main}")
    main_skill["children"][0]["params"]["monitor"] = monitor
    kids = [main_skill]
    for r in recoveries if recoveries is not None else ["twin_code"]:
        if r.startswith("saved:"):  # a saved recovery program (src/graft/recoveries.py)
            kids.append(saved_skill_node(r.split(":", 1)[1]))
        else:
            kids.append(skill_node(rec_skill[r]))
    kids.append(skill_node("escalate"))
    return {
        "type": "sequence",
        "name": "deliver",
        "children": [
            skill_node("go_to_workstation"),
            {"type": "fallback", "name": "bowl on plate", "children": kids},
            skill_node("go_to_dock"),
        ],
    }


TEMPLATES = {
    "deliver_code": {
        "name": "Deliver · code + twin + reset",
        "task": "bowl_to_plate",
        "spec": deliver_tree("code", ["twin_code", "reset_code"]),
    },
    "deliver_smolvla": {
        "name": "Deliver · SmolVLA + twin recovery",
        "task": "bowl_to_plate",
        "spec": deliver_tree("smolvla", ["twin_code"]),
    },
    "deliver_code_gen": {
        "name": "Deliver · code + twin + reset + Claude recovery",
        "task": "bowl_to_plate",
        # Claude before the blind reset: a reset on a state it was not made for can knock the
        # bowl off the table (F26, first run: data/g1_studio/claude_runs/F26_s1000)
        "spec": deliver_tree("code", ["twin_code", "generated_code", "reset_code"]),
    },
    "go_to_workstation": {
        "name": "Go to workstation",
        "task": "go_to_workstation",
        "spec": {"type": "sequence", "name": "go", "children": [skill_node("go_to_workstation")]},
    },
}


def task_block(ws: dict, hardened: bool = False) -> dict:
    """The default tree for one workstation's task (main skill with retries, then a person).

    The bowl task runs its main program, and the unrehearsed re-run recovery, only when the
    scene is as expected (scene_nominal); otherwise twin_code, then a person.
    hardened (v2, from the failure catalog): the pack task also checks that no unordered item is
    in the tray; the drawer task re-opens the drawer before loading if a look finds it shut."""
    task, sid = ws["task"], ws["id"]
    if task == "bowl_to_plate":
        rec_skill = {s["recovery"]: s["id"] for s in SKILLS if "recovery" in s}
        main = {
            "type": "sequence",
            "name": "survey + bowl on plate",
            "children": [
                tool("survey"),
                {
                    "type": "fallback",
                    "name": "bowl on plate",
                    "children": [
                        {  # as in bowl_cell_twin v2: an unexpected scene (F26 box on the plate,
                            # F28) skips the main program, which would make it worse
                            "type": "sequence",
                            "name": "main program if the scene is as expected",
                            "children": [tool("scene_nominal"), skill_node("bowl_to_plate_code")],
                        },
                        skill_node(rec_skill["twin_code"]),
                        {  # reset_code re-runs the main program unrehearsed: same guard, on a
                            # fresh look (a slip can leave an expected scene; a box on the plate
                            # cannot, and the re-run set the bowl on the box)
                            "type": "sequence",
                            "name": "re-run if the scene is as expected",
                            "children": [
                                tool("look", release_first=True),
                                tool("scene_nominal"),
                                skill_node(rec_skill["reset_code"]),
                            ],
                        },
                        skill_node("escalate"),
                    ],
                },
            ],
        }
        return main
    if task == "pack_order":
        steps = []
        for item in ws.get("order") or ["butter", "chocolate_pudding"]:
            sk = skill_node("pack_item", name=f"pack {item.replace('_', ' ')}")
            for n in sk["children"]:
                if n["tool"] == "pick_place":
                    n["params"]["object"] = item
                if n["tool"] == "in_container":
                    n["params"]["object"] = item
            steps.append(
                {
                    "type": "retry",
                    "name": f"{item.replace('_', ' ')} (2 tries)",
                    "n": 2,
                    "children": [sk],
                }
            )
        if hardened:
            order = ws.get("order") or ["butter", "chocolate_pudding"]
            extra = [n for n in PACK_ITEMS if n not in order]
            steps.append(
                {
                    "type": "sequence",
                    "name": "nothing else in the tray",
                    "children": [tool("task_look")]
                    + [
                        {
                            "type": "inverter",
                            "name": f"{n.replace('_', ' ')} not in the tray",
                            "children": [tool("in_container", object=n, container="tray")],
                        }
                        for n in extra
                    ],
                }
            )
        body = {"type": "sequence", "name": "pack the order", "children": steps}
    else:
        body = {
            "type": "sequence",
            "name": "load the drawer",
            "children": [
                {
                    "type": "retry",
                    "name": f"{s.replace('_', ' ')} (2 tries)",
                    "n": 2,
                    "children": [skill_node(s)],
                }
                for s in ("open_drawer", "load_part", "close_drawer")
            ],
        }
        if hardened:  # load: make sure the drawer is (still) open first
            load = body["children"][1]
            load["children"] = [
                {
                    "type": "sequence",
                    "name": "open, then load",
                    "children": [
                        {
                            "type": "fallback",
                            "name": "drawer still open?",
                            "children": [
                                {
                                    "type": "sequence",
                                    "name": "look: open",
                                    "children": [
                                        tool("task_look"),
                                        tool("drawer_is", state="open"),
                                    ],
                                },
                                skill_node("open_drawer", name="re-open the drawer"),
                            ],
                        },
                        *load["children"],
                    ],
                }
            ]
    esc = skill_node("escalate")
    esc["children"][0]["params"]["question"] = (
        f"The {task.replace('_', ' ')} task at {sid.replace('_', ' ')} is not done. Can you help?"
    )
    return {"type": "fallback", "name": f"{task.replace('_', ' ')} or ask", "children": [body, esc]}


def job_tree(cell: list[dict], hardened: bool = False) -> dict:
    """One shift over the cell: walk to each workstation in order, do its task, walk to the dock."""
    kids = []
    for ws in cell:
        kids.append(tool("walk_to", target=ws["id"]))
        kids.append(task_block(ws, hardened))
    kids.append(skill_node("go_to_dock"))
    return {"type": "sequence", "name": "job", "children": kids}


JOB_CELLS = {
    "job_bowl_pack": [
        {"id": "workstation", "task": "bowl_to_plate"},
        {"id": "workstation_2", "task": "pack_order", "order": ["butter", "chocolate_pudding"]},
    ],
    "job_bowl_drawer": [
        {"id": "workstation", "task": "bowl_to_plate"},
        {"id": "workstation_2", "task": "load_drawer"},
    ],
    "job_pack_drawer": [
        {"id": "workstation", "task": "pack_order", "order": ["butter", "chocolate_pudding"]},
        {"id": "workstation_2", "task": "load_drawer"},
    ],
}
for _k, _cell in JOB_CELLS.items():
    TEMPLATES[_k] = {
        "name": "Job · " + " → ".join(w["task"].replace("_", " ") for w in _cell),
        "task": _cell[-1]["task"],
        "cell": _cell,
        "spec": job_tree(_cell),
    }

COMPOSITES = {
    "sequence": "run children in order; fails at the first failure",
    "fallback": "try children in order; succeeds at the first success",
    "retry": "re-run the child until it succeeds, at most n times",
    "inverter": "swap SUCCESS and FAILURE",
}


# ---- validation and export -----------------------------------------------------------------------


def walk(node: dict):
    yield node
    for c in node.get("children", []):
        yield from walk(c)


def validate(spec: dict) -> list[str]:
    """Problems that stop a run (empty list = runnable)."""
    errs: list[str] = []
    if not isinstance(spec, dict) or "type" not in spec:
        return ["empty tree: drag a skill or a sequence onto the canvas"]
    for n in walk(spec):
        t = n.get("type")
        where = n.get("name") or n.get("tool") or t
        if t in COMPOSITES or t == "skill":
            kids = n.get("children", [])
            if not kids:
                errs.append(f"'{where}' has no children")
            if t in ("retry", "inverter") and len(kids) > 1:
                errs.append(f"'{where}' takes one child (wrap several in a sequence)")
            if t == "retry" and not (1 <= int(n.get("n", 0)) <= 10):
                errs.append(f"'{where}': n must be 1-10")
            if (
                t == "skill"
                and n.get("skill") in SKILL_BY_ID
                and not SKILL_BY_ID[n["skill"]]["enabled"]
            ):
                errs.append(f"skill '{where}' is not built yet")
        elif t == "tool":
            spec_t = TOOL_BY_ID.get(n.get("tool"))
            if spec_t is None:
                errs.append(f"unknown tool '{n.get('tool')}'")
                continue
            if not spec_t["enabled"]:
                errs.append(f"'{spec_t['label']}' is not built yet")
            for q in spec_t["params"]:
                v = n.get("params", {}).get(q["name"], q["default"])
                if q["type"] == "enum" and v not in q["options"]:
                    errs.append(f"{n['tool']}.{q['name']}: '{v}' not in {q['options']}")
                if q["type"] == "number":
                    try:
                        f = float(v)
                    except (TypeError, ValueError):
                        errs.append(f"{n['tool']}.{q['name']}: not a number")
                        continue
                    if not q["min"] <= f <= q["max"]:
                        errs.append(
                            f"{n['tool']}.{q['name']}: {f} outside [{q['min']}, {q['max']}]"
                        )
        else:
            errs.append(f"unknown node type '{t}'")
    return errs


def _params(n: dict) -> dict:
    spec_t = TOOL_BY_ID[n["tool"]]
    return {q["name"]: n.get("params", {}).get(q["name"], q["default"]) for q in spec_t["params"]}


def to_btcpp_xml(spec: dict, tree_id: str = "Main") -> str:
    """BehaviorTree.CPP v4 XML (Groot2 opens it). Each skill becomes a SubTree."""
    subtrees: list[str] = []
    used: dict[str, str] = {}
    counts: dict[str, int] = {}

    def attr(v) -> str:
        return quoteattr(str(v).lower() if isinstance(v, bool) else str(v))

    def emit(n: dict, ind: int) -> str:
        pad = "  " * ind
        t = n["type"]
        name = f" name={quoteattr(n['name'])}" if n.get("name") else ""
        if t in ("sequence", "fallback", "inverter", "retry"):
            tag = {
                "sequence": "Sequence",
                "fallback": "Fallback",
                "inverter": "Inverter",
                "retry": "RetryUntilSuccessful",
            }[t]
            extra = f' num_attempts="{int(n.get("n", 3))}"' if t == "retry" else ""
            inner = "".join(emit(c, ind + 1) for c in n.get("children", []))
            return f"{pad}<{tag}{name}{extra}>\n{inner}{pad}</{tag}>\n"
        if t == "skill":
            base = "".join(
                ch if ch.isalnum() else "_" for ch in n.get("skill") or n.get("name", "skill")
            )
            counts[base] = counts.get(base, 0) + 1
            sid = base if counts[base] == 1 else f"{base}_{counts[base]}"
            body = "".join(emit(c, 2) for c in n.get("children", []))
            subtrees.append(
                f"  <BehaviorTree ID={quoteattr(sid)}>\n    <Sequence{name}>\n"
                + "".join("  " + line + "\n" for line in body.splitlines())
                + "    </Sequence>\n  </BehaviorTree>\n"
            )
            return f"{pad}<SubTree ID={quoteattr(sid)}{name}/>\n"
        tid = n["tool"]
        used[tid] = "Condition" if TOOL_BY_ID[tid]["kind"] == "condition" else "Action"
        ports = "".join(f" {k}={attr(v)}" for k, v in _params(n).items())
        return f"{pad}<{tid}{ports}/>\n"

    main = emit(spec, 2)
    models = "".join(
        f"    <{kind} ID={quoteattr(tid)}>"
        + "".join(f"<input_port name={quoteattr(q['name'])}/>" for q in TOOL_BY_ID[tid]["params"])
        + f"</{kind}>\n"
        for tid, kind in sorted(used.items())
    )
    return (
        '<?xml version="1.0"?>\n'
        f'<root BTCPP_format="4" main_tree_to_execute={quoteattr(tree_id)}>\n'
        f"  <BehaviorTree ID={quoteattr(tree_id)}>\n{main}  </BehaviorTree>\n"
        + "".join(subtrees)
        + f"  <TreeNodesModel>\n{models}  </TreeNodesModel>\n</root>\n"
    )


def catalog() -> dict:
    from graft import recoveries  # saved programs appear as recovery skills (read each call)

    return {
        "tools": TOOLS,
        "skills": SKILLS + recoveries.skills(),
        "tasks": TASKS,
        "environments": ENVIRONMENTS,
        "templates": TEMPLATES,
        "composites": COMPOSITES,
        "regions": REGIONS,
        "objects": OBJECTS,
        "policy_impls": POLICY_IMPLS,
        "disturbances": DISTURBANCES,
        "faults": FAULTS,
        "table_area": TABLE_AREA,
        "locations": LOCATIONS,
        "task_ids": TASK_IDS,
        "items": ITEMS,
        "pack_items": PACK_ITEMS,
        "containers": CONTAINERS,
        "obstacle_sizes_m": OBSTACLE_SIZES_M,
    }


if __name__ == "__main__":
    print(json.dumps({"tools": len(TOOLS), "skills": len(SKILLS), "templates": list(TEMPLATES)}))
    print(to_btcpp_xml(TEMPLATES["deliver_smolvla"]["spec"]))
