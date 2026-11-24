# G1 humanoid cell (prototype)

A second embodiment for ANTS: a Unitree G1 humanoid (29 DoF, Dex3 hands) in one MuJoCo scene walks
from a dock to a work station, puts a bowl on a plate, and walks back. Skills are blocks in a
behavior tree (code program or SmolVLA), failures are caught by the skillwatch monitor, and the
robot recovers through a camera twin of the cell. All tools live in `tools/g1/` and run in the
separate venv `sims/.venv-lerobot` (run book: experiment `g1_showcase`, commands `g1.*`).

**Prototype, not a released skill.** See Simplifications; every number below comes from logged runs
under `data/` (paths given).

## Pieces

| Piece | File | What it does |
|---|---|---|
| Station | `tools/g1/sim.py` | LIBERO bowl and plate on a table, standing G1 (legs kinematic), right-arm PD, head and wrist cameras, grasp assist, walk dock to station and back (deterministic gait reused from `tools/g1_stations.py`) |
| Action space | `tools/g1/sim.py` | 10 numbers at 10 Hz: right-hand TCP (pinch point) position + 6D rotation + closure, robot base frame; IK on the arm |
| Experts | `tools/g1/experts.py` | human-demo retargeting (hurobo clips, object-relative, path scaled 0.6), scripted code program, recovery program |
| Data | `tools/g1/collect.py`, `to_lerobot.py` | episodes with video, LeRobot dataset (sharded H.264, merged) |
| VLA | `tools/g1/vla.py` | SmolVLA wrapper (inference, held-out evaluation) |
| Behavior tree | `tools/g1/bt.py` | py_trees runtime, policies as skill blocks, recoveries, escalation, BehaviorTree.CPP v4 XML export (Groot2) |
| scene2twin | `tools/g1/twin.py` | head-camera RGB-D -> point cloud -> bowl / plate poses -> sim twin to rehearse a recovery |
| Monitor | `tools/g1/monitor.py` | skillwatch L2 envelope fitted on successful runs; live in the tree |
| Evaluation | `tools/g1/deploy_eval.py` | full tree x recovery strategy x injected failure on held-out layouts |
| Report | `tools/g1/report.py` | collects the logged results for the report page |
| Studio | `tools/g1/cell_studio.py`, `bt_catalog.py`, `bt_spec.py`, `studio_web/` | web app: define task, environment and monitor, design the tree by drag and drop, run it live |

## Decisions

- **MuJoCo, not Isaac Sim:** Isaac Sim needs about 25-30 GB disk (49 GB were free) and a 16 GB GPU
  already shared with SAM 3 and cuRobo; MuJoCo runs physics on the CPU and matches the rest of ANTS.
- **Deterministic locomotion:** footsteps + detour + whole-body IK (mink); no learned walking.
- **TCP action space:** controlling the TCP (pinch point) instead of the wrist origin removed 4-5 cm
  placement errors when the wrist hit joint limits, and a TCP pose is embodiment-neutral.
- **py_trees + BT.CPP XML:** Groot2's free live monitor is limited to 20 nodes; BT.CPP's Python
  bindings are open pull requests. The tree exports to BT.CPP v4 XML so Groot2 can open it.
- **Object-level twin:** NVIDIA's parts (FoundationPose, FoundationStereo, nvblox, NuRec/3DGUT) cover
  pose, depth, maps and appearance; the failure-state twin and rehearsal are ours.

## Simplifications

- Legs and base are kinematic: balance is not simulated, the robot cannot fall.
- Grasp assist: a weld holds the bowl when the hand closes within 2.5 cm of the rim; slip is not
  simulated (slips are injected as failures). Hand-bowl contacts are excluded.
- Twin masks come from the simulator's segmentation (SAM 3 stand-in); depth has D435-like noise;
  the camera pose comes from kinematics. The bowl's offset in the hand during the carry comes from
  the grasp (proprioception stand-in).
- Overview decor is hidden from the policy cameras (verified pixel-identical).

## Results

All numbers are from logged runs (overnight run, 2026-11-22). Held-out layouts are seeds 1000-1019
(the VLA never trained on them); monitor calibration uses seeds 2000+, monitor scoring 3000+.

**Data and skill**

| What | Result | Log |
|---|---|---|
| Human clips usable for retargeting | 15 of 25 (others: no grasp found, or lift after place) | `data/g1_vla/train_human/summary.json` |
| Retargeted episodes (15 clips x 20 layouts) | 292/300 successful, 56,392 frames at 10 Hz | same, `data/g1_vla/lerobot_human/meta/info.json` |
| Scripted code program | 24/24 test layouts | `data/g1_vla/test_code/summary.json` |
| SmolVLA (TCP space), held-out layouts | 5k steps: 15/20; 10k steps: 16/20 (the 4 failures are missed grasps) | `data/g1_vla/eval/*/summary.json` |
| Recovery dataset (code expert) | 200/200 episodes; recovery SmolVLA trained 3k steps | `data/g1_vla/train_recovery/summary.json` |

**Full behavior tree on 20 held-out layouts** (walk in, skill, camera check, recovery, ask a
person, walk back; `data/g1_deploy/<cell>/summary.json`). The check uses the camera twin only.

| Main skill | Injected failure | Recovery | Task done (truth) | Asked a person | Check said done, was not |
|---|---|---|---|---|---|
| code | none | twin code, reset | 20/20 | 0 | 0 |
| code | slip | twin code | 20/20 | 0 | 0 |
| code | slip | reset + retry | 20/20 | 0 | 0 |
| code | bump | twin code | 19/20 | 1 | 0 |
| code | bump | reset + retry | 19/20 | 1 | 0 |
| code + monitor | slip | twin code | 20/20 (50.9 s vs 57.1 s robot time) | 0 | 0 |
| SmolVLA | none | twin code | 19/20 | 1 | 0 |
| SmolVLA | slip | twin code | 20/20 | 0 | 0 |
| SmolVLA | slip | recovery VLA | 18/20 (4 done but rejected by the 3 cm check) | 6 | 0 |
| SmolVLA | slip | reset + retry (VLA) | 15/20 | 5 | 0 |
| SmolVLA + monitor | slip | twin code | 20/20 | 0 | 0 |

- The twin-code recovery is the strongest: it starts from measured object poses and is rehearsed
  in the twin first. Both VLA recoveries are a second attempt by a learned policy and inherit its
  grasp misses (rejected hypothesis: the dropped bowl was inside the training area in every failure).
- The camera check had 7 false "done" verdicts with a 4 cm threshold, caused by a bias of 1.3-1.8 cm
  when the bowl rests on the plate edge. Fitting the rim with the known bowl radius and a 3 cm
  threshold removed them; the cost is 4 extra escalations where the bowl was 3.0-3.9 cm away.

**Monitor** (skillwatch L2 envelope, fit on successful runs only; `data/g1_monitor/*/summary.json`)

| Skill | Failures caught | False alarms | Note |
|---|---|---|---|
| code | 58/58 | 1/32 | slip caught at once, bump median 1.65 s after the push |
| SmolVLA (v1) | 4/21 | 0/39 | too few calibration runs; the VLA opens and closes its hand 1-3 times, so its segments do not line up |
| SmolVLA (v2) | 7/21 | 3/39 | 120 runs (50 for calibration), only segments seen in at least 20 successful runs |

- A trajectory envelope suits a program (fixed call structure) far better than a VLA: a failing
  VLA usually still moves smoothly, just to the wrong place. Watching task state (object pose from
  the twin, grasp state) is the next step for VLA monitoring. The SmolVLA is also not deterministic
  run to run, so v1 and v2 scores are on the same seeds but not the same rollouts.
- A bump of 3-6 cm early in the skill breaks both skills for opposite reasons: the code program
  plans once and reaches for the old position (the tree's check and twin recovery fix it, 19/20);
  the SmolVLA follows the bowl but fails all 13 bumps that push it outside the training area (4 of
  7 inside succeed).

**Showcase run** (`data/g1_bt/showcase_vla_hd`): SmolVLA grasps, an injected slip drops the bowl,
the check sees it 20.6 cm from the plate, the twin rehearses a recovery program, the robot runs it
(2.4 cm by truth), and walks back to the dock: 58.2 s of robot time.

## G1 Cell Studio

`MUJOCO_GL=egl sims/.venv-lerobot/bin/python -m tools.g1.cell_studio --port 8800`, then open
http://localhost:8800 (run book: experiment `g1_studio`, commands `g1.studio`, `g1.bt_spec`).

- **Left, define:** task (bowl to plate, go to workstation), environment (layout seed, robot starts at
  the dock or the workstation, real-time or fast), a quick builder for main
  policy (code program or SmolVLA) x recoveries in order (each with its logged deploy results), and
  the monitor model per policy with its logged catch and false-alarm rates.
- **Scene building and faults:** with "edit scene" on, drag the bowl, the plate and up to four box
  obstacles on the top-down map and set the bowl yaw; the scene overrides the seed's layout. Errors
  (off the table, bowl and plate overlapping) block a run; warnings say when an object is outside
  the reach map or the SmolVLA training area, and that obstacles are not in the camera twin (a
  twin rehearsal ignores them). Faults follow CARLA ScenarioRunner's trigger + action pattern:
  `slip` (the hand loses the bowl), `push` (bowl or plate by dx, dy), `move` (bowl or plate to a
  point dragged on the map), each at a step of the first policy block that runs. During a run, live
  faults apply at the next step: buttons (slip now, push bowl, push plate) or dragging the bowl or
  plate on the map, which then shows simulator truth at 2 Hz (display only).
- **Centre, design:** a Blockly editor. A *tool* is one block: an action (`walk_to`, `survey`,
  `look`, `move_arm`, `open_hand`, `policy`, `rehearse_in_twin`, `ask_human`, `wait`) or a
  condition with parameters (`is_visible(bowl)`, `on_top_of(bowl, plate, 0.03)`, `is_upright`,
  `in_region(bowl, vla_training_area)`, `is_holding`, `robot_at`). Conditions read the latest camera
  twin or the robot state, so a `look` comes first. A *skill* is a grouped block of tools that runs
  in order (`bowl to plate · code` = policy, look, on_top_of). Composites: sequence, fallback,
  retry, invert. Items that are planned but not built (Muse-written recovery code, a targeted
  demonstration, SAM 3 masks, an object-state monitor, other environments and tasks) are shown greyed out
  and cannot be dragged into the tree. Blocks not attached under the root are inactive.
- **Right, live:** overview and head camera (MJPEG), node colours and the active node in the
  editor, a timeline in robot time, the camera-twin map (estimate vs truth, truth for evaluation
  only), the result (tree verdict vs simulator truth), the monitor state and the event log. An
  `ask_human` block opens a dialog; "placed by hand" moves the bowl onto the plate in the
  simulation and is logged as a human intervention.
- **Logged:** every run writes `data/g1_studio/runs/<time>_<policy>_<faults>_s<seed>/` (spec, env
  with scene and faults, BT.CPP XML, `bt_log.json`, videos, twin snapshots). `python -m
  tools.g1.bt_spec --spec RUN/spec.json --env RUN/env.json` replays a run headless; live faults are
  logged but not replayed.
- **Moved plate:** the `look` leaf replaces a partly hidden plate (bowl on it, arm in the way) by
  its remembered pose, because occlusion shifts the estimate by 3-4 cm. That rule assumed the
  plate never moves: with the plate moved mid-carry the tree reported done while the bowl was
  10 cm off (`data/g1_studio/scene_plate_move_code`). The leaf now keeps the fresh estimate when
  more than 18 % of the plate's visible points lie outside its remembered footprint (on 47 logged
  looks: moved more than 3 cm, at least 26 %; not moved, at most 9.4 %). The same run then
  recovers (2.0 cm, `scene_plate_move_code_v3`); the parity case is unchanged. The deployment
  matrix (`tools/g1/bt.py`) keeps the old rule; none of its cells moves the plate.
- **Failure-case catalog (FMEA-style):** `tools/g1/failure_cases.py` lists 24 failure modes (bowl F01-F12, below; pack and drawer F13-F24 under Workstations and tasks), each
  with cause (the injected scene + faults), effect, expected detection, reaction and origin
  (designed, or found in the studio). `tools.g1.failure_catalog` runs every case against tree
  versions (held-out seeds 1000-1002; scene cases once) and logs a verdict per run, worst first:
  *false done* (tree said done, truth not), escalated, *false reject* (truth done within 4.5 cm,
  the 3 cm camera check refused it), recovered, main. The studio's card 5 merges every logged run (columns v1 / v2 /
  VLA v2, each row with its own task's tree) and loads a case + tree into the editor. Tree versions: `code_v1` = look trusts the plate memory
  (before the fix), `code_v2` = footprint test, `smolvla_v2`. Run `data/g1_studio/catalog/v1_v2`
  (90 runs), handled / runs:

  | Case | Failure mode | code v1 | code v2 | SmolVLA v2 |
  |---|---|---|---|---|
  | F01 | none | 3/3 | 3/3 | 3/3 |
  | F02 | slip during the carry | 3/3 | 3/3 | 3/3 |
  | F03 | bowl shifted 4 cm before the grasp | 3/3 | 3/3 | 3/3 |
  | F04 | bowl shifted 10 cm, out of the VLA area | 3/3 | 3/3 | 3/3 |
  | F05 | bowl shoved towards the plate after the survey | 2/3 (1 escalated) | 2/3 (1 escalated) | 2/3 (1 escalated) |
  | F06 | plate pushed 4 cm during the carry | **0/3 (3 false done)** | 3/3 | 1/3 (2 false reject) |
  | F07 | plate pushed 7.8 cm during the carry | 3/3 | 3/3 | 2/3 (1 false reject) |
  | F08 | plate pushed 5 cm before the grasp | **0/3 (2 false done, 1 escalated)** | 1/3 (2 false reject) | 1/3 (1 escalated, 1 false reject) |
  | F09 | slip, then plate pushed | 3/3 | 3/3 | 3/3 |
  | F10 | obstacle on the carry path (scene) | 1/1 | 1/1 | 1/1 |
  | F11 | bowl at the edge of the reach map (scene) | 1/1 | 1/1 | 1/1 |
  | F12 | bowl near the plate, outside the VLA area (scene) | 1/1 | 1/1 | 0/1 (tipped over, escalated) |

  - The footprint fix removed all 5 false "done" verdicts of v1 (F06, F08); v2 has none in 60 runs.
    A far move (F07) never fooled v1: the plate is then fully visible, so memory is not used.
  - The 5 false rejects are placements 2.8-4.4 cm from the plate centre (truth accepts < 4.5 cm,
    the camera check 3 cm): the safe direction, the tree asks a person.
  - F05 seed 1000 escalates in every tree (bowl 7.5-7.9 cm off): the hand plans from the stale
    survey, knocks the plate, and both recoveries fail. Open; reproduces the live-drag run.
  - F12: SmolVLA tipped the bowl; no recovery handles a tipped bowl (is_upright fails), so the tree
    asks a person, as designed.
  - Small samples (3 seeds per cell, one run each): these show which modes break, not rates.
  - Industrial framing: the catalog is a process FMEA (IEC 60812 / AIAG-VDA): a false done is an
    undetected failure (worst detection rating), an escalation is PackML "Held" waiting for the
    operator. New rows come from the studio or the adversary, each with a reproduction.
- **Workstations and tasks:** card 2 picks one or two workstations and a task for each; the robot
  visits them in order, and "Build job tree" loads the default tree (walk, task, ask a person,
  back to the dock). The second table stands 1.6 m to the robot's left and faces the same way, so
  each station's base frame is a pure translation of the first and every program runs unchanged
  at either station (`sim.WORKSTATIONS`). Tasks (`tools/g1/tasks.py`, layouts and checks in the
  standard-library `task_specs.py`):
  - **Bowl to plate:** as above (code program or SmolVLA, camera twin, recoveries).
  - **Pack an order** (order picking / kitting): three LIBERO grocery boxes (butter, cream cheese,
    chocolate pudding) in the pick area. One or two of them (the order) go into a blue kitting
    tray; the others must stay out. Tree per item: look, pick and place into the next free slot,
    look, check "is inside tray". Each item gets 2 tries, then a person is asked.
  - **Load a drawer** (machine tending): a parts cabinet built from boxes with one drawer on a
    slide joint (LIBERO's cabinets are 27-35 cm tall: on the table their drawers are out of the
    right arm's reach). Steps: open (hook the handle from above, pull 8 cm), put the cookies box
    into the open part, close (push to the end stop). Each step is checked from the camera
    ("drawer is open / closed" from the front-face depth, "is inside drawer") and gets 2 tries.
  - The pack and drawer steps are code programs on the head-camera estimate: depth plus instance
    masks give each object's point-cloud centre and top, and the drawer's front face gives its
    opening. They never read the simulator state. Object placement gets small seeded noise
    (±1.2 cm, ±8°). The grasp is the cell's weld assist; for these tasks it locks at a box's top
    centre or the drawer handle.
  - Smoke runs (one run each, robot from the dock, held-out seeds 1000-1004; not statistics): all
    seven cells ended SUCCESS and done by truth. These were pack + drawer, bowl + pack,
    drawer + bowl, pack + bowl, bowl + drawer, pack alone and drawer alone. Pack + drawer, also
    run live in the studio, took 102.3 s of robot time. Rerunning F01/F06/F08 after the simulator
    change gave the logged verdicts for the code trees.
  - **Failure cases F13-F24** (pack F13-F18, drawer F19-F24) run on a one-workstation cell of
    their task. New fault types: `jam` (the drawer cannot open past `max_open_m`) and `shut` (the
    drawer is closed by someone); any fault can name the block it hits (`during`, e.g.
    `pick_place:chocolate_pudding`, `drawer:open`). A pack or drawer run counts as *recovered*
    when it ran more pick or drawer blocks than a nominal run. Tree versions: v1 = the default job
    tree; v2 = `job_tree(cell, hardened=True)`, which also checks that unordered items are not in
    the tray and re-opens the drawer if a look before loading finds it shut. Run
    `data/g1_studio/catalog/tasks_v1_v2` (72 runs, seeds 1000-1002), handled / runs:

    | Case | Failure mode | v1 | v2 |
    |---|---|---|---|
    | F13 | none (pack) | 3/3 | 3/3 |
    | F14 | item slips during the carry | 2/3 (1 escalated) | 2/3 (1 escalated) |
    | F15 | item pushed 4 cm after the look | 2/3 (1 escalated) | 2/3 (1 escalated) |
    | F16 | tray pushed 5 cm during the carry | 0/3 (3 escalated) | 0/3 (3 escalated) |
    | F17 | an unordered item lies in the tray | **0/3 (3 false done)** | 0/3 (3 escalated) |
    | F18 | second item slips during its carry | 3/3 | 3/3 |
    | F19 | none (drawer) | 3/3 | 3/3 |
    | F20 | drawer jams at 3 cm while opening | 0/3 (3 escalated) | 0/3 (3 escalated) |
    | F21 | part slips during the carry | 3/3 | 3/3 |
    | F22 | part pushed 4 cm after the look | 3/3 | 3/3 |
    | F23 | drawer pushed shut before the load | 0/3 (3 escalated) | 0/3 (3 escalated) |
    | F24 | drawer shut and stuck at 3 cm | 0/3 (3 escalated) | 0/3 (3 escalated) |

    - v1 shipped the wrong kit in all three F17 runs (only ordered items were checked); v2 detects
      it and asks a person, so no false "done" remains in the 72 runs.
    - F14 / F15 / F16 escalations: the dropped or misplaced box ends tilted (on its side, or
      leaning on the tray wall). The top pinch cannot grasp a tilted box, because the grasp assist
      locks only at the box's top centre, so the retry fails and a person is asked. A side grasp
      or a "push it flat" recovery is not built.
    - F23 v2 does re-open the drawer, but the part was set down on the closed drawer's front. The
      opening drawer pushes the part under its handle, and the re-grasp then closes on the handle
      (the nearest grasp point) and pulls the drawer shut. A tree that first moves the part away
      from the drawer front would be the next version (not built).
    - F20 / F24: no tree can open a jammed drawer, so asking a person is the right reaction.
  - Not yet: faults scheduled from the studio's map for task objects (the fault list accepts them),
    starting at workstation 2, carrying an object between workstations.
- **Twin rehearsal video:** in studio runs, every rehearsal in the twin is rendered to
  `rehearsal_NN.mp4` and played under the live view in a cyan "DIGITAL TWIN" panel: decor
  hidden, because the twin only holds what the camera measured, with a cyan tint and scan
  lines. The live view is framed orange as the simulated robot standing in for the real cell.
- **Claude-written recovery (states the policy was never developed for):**
  `generated_recovery` asks Claude (`claude-opus-5-5`, Anthropic API) for a short program on a
  small robot API (`tools/g1/recovery_api.py`: look, move with a wrist tilt, open/close, hold).
  The input is the twin estimate, what the tree already tried and the head-camera image. The
  program is checked statically and rehearsed in a twin built from the same estimate. It runs
  on the robot only if the rehearsal finishes the task; a failed rehearsal goes back to Claude
  once with the result. Requests are cached by content and logged with tokens and dollars
  (`data/g1_studio/claude/ledger.jsonl`), under a hard budget (`G1_CLAUDE_MAX_USD`,
  `G1_CLAUDE_MAX_TOKENS`). Tree `deliver_code_gen` runs it after the twin recovery and before
  the blind reset.
  - New states: bowl upside down (F25) and a box on the plate (F26). The twin now fits the bowl's
    axis to its point cloud with the bowl mesh (a small FoundationPose stand-in), finds unknown
    objects on the table (class-agnostic masks), and rebuilds both in the twin. Success now
    needs the bowl resting on a clear plate.
  - F26, seed-1000 layout (one run, `data/g1_studio/claude_runs/F26_s1000`): the main program
    set the bowl on the box; Claude's first program passed the rehearsal, then on the robot lifted
    the bowl off, removed the box and placed the bowl. Simulator: success, plate clear. $0.078.
    In a first attempt (`F26_s1000_first`) the blind reset recovery had knocked bowl and box off
    the table before Claude was asked; hence the new order.
  - F25 (`F25_s1000`): both of Claude's flips (grasp the base, roll the wrist) failed in the
    rehearsal, so nothing ran on the robot and the tree asked a person. A reach probe shows the
    arm misses large wrist tilts by 23-140°: the flip is limited by the arm and hand, not by the
    plan. $0.52 for the two programs.
  - A bowl on its side is not a resting state for this bowl: in 9 tries it rolled back upright or
    off the table, so that case was dropped.
- **Saved recoveries:** a written program that passed its rehearsal and ran on the robot is
  saved (`data/g1_studio/recoveries/<id>`, `tools.g1.recoveries list | show | save | admit`).
  It appears in the studio palette as "recover · saved: <id>" (rehearsed in the twin, then run;
  no model call) and can be inserted into any tree (`deliver_tree(..., ["saved:<id>"])`,
  `failure_catalog --add-saved <id>` or `--tree-file <studio tree>`). Gate run
  `data/g1_studio/catalog/saved_clear_plate` (48 runs, no tokens), code v2 vs code v2 + the
  saved F26 program `clear_plate`: identical on F01-F03, F05, F06, F08-F11, and F26 goes from
  "asked a person" to recovered, so `clear_plate` is marked admitted. F26 is the layout the
  program was written on, so this shows reuse without a model call, not generalisation to other
  layouts.
  - The run also checks the simulator changes for this feature: code v2 matches the earlier
    logged catalog case for case. Two first versions changed old results and were fixed. The rim
    grasp in the bowl's own frame missed a bowl tilted on the plate edge; the assist now takes
    the nearer of the old and the new rim measure. The fitted base centre replaced the rim centre
    for tipped bowls; it is now used only for an upside-down bowl.
- **Grip D ("wall normal"), from the grip study** (`data/g1_grasp_orient`, 2026-11-22): a top
  pinch across the bowl wall at the rim point facing the right shoulder, thumb outside, closing
  axis tilted −20° to be normal to the flared wall. It is selectable per run (`grip`:
  production | wall_normal; studio card 2). Over the plate the hand turns about vertical into
  D's pose for the plate position (the arm cannot hold the bowl-side pose near the body midline).
  Before closing, a one-shot trim corrects the tracking offset. With grip D the grasp assist
  measures at the pad midpoint as well as at the pinch site. Scripted check, nominal
  bowl-to-plate on layouts 1000-1002:

  | | captured at | max bowl tilt while carried | bowl lands from plate centre |
  |---|---|---|---|
  | production grip | 14-15 mm | 25-30° | 1.7-3.0 cm |
  | grip D | 19-21 mm | < 1° | 0.6-0.8 cm |

  Grip D is not run on the catalog yet, so the catalog results above are all production grip.

  **Arm motion with grip D (2026-11-24).** Grip D is about 172° from the fingers-down home
  orientation. A Cartesian slerp over that angle passes through wrist orientations the arm cannot
  reach. The per-step IK fell up to 70° behind and then snapped the wrist round by about 80° in
  one step, so the hand spun while the arm travelled. Now:
  - The hand first goes home, then turns to grip D in place along a joint-space path, then
    travels with the orientation fixed. The end configuration is solved offline, and the
    interpolated joints are replayed as IK hints.
  - The way home is a joint-space move to the known home arm.
  - Other large turns plan the turn and the travel together in joint space. These are the reset
    and task moves, and recovery-program moves (a turn in place close to the body leaves the arm
    unable to stretch out).
  - The carry's small yaw toward the plate stays a slerp along the way.

  `tools.g1.motion_check` measures this. On seeds 1000-1005 the hand turn equals the needed
  turn, the lag is at most 4°, and every run still succeeds (bowl 0.7-0.8 cm from the plate
  centre). The production grip makes no large turn, so its motion is unchanged.

  **Start pose already turned for grip D (2026-11-24, later).** With grip D, the arm's resting
  orientation at the bowl workstation is grip D's orientation for the bowl where it stands
  (`Station.set_rest`). The arm starts there, and the walk ends there. The survey, the looks and
  the way home keep that orientation (`bt.arm_to` and the recovery look use `rest_rot`). So the
  hand never turns in view before the grasp. If the turn at home sticks in a local minimum
  (seeds 1001 and 1004, stuck at 82°), the turn is solved above the bowl and carried back to
  home. Other workstations (pack, drawer) keep fingers down. On seeds 1000-1004 the
  approach turn is at most 6° and every run succeeds (bowl 0.7-0.8 cm from the plate centre).

  **Pack station hand pose (2026-11-24).** Before, between items the task look raised the open
  hand to `CLEAR_TCP`. Fingers-down is out of reach there and above the boxes, so the IK tilted
  the hand 3-35° and back on every pick, and the box tilted with the wrist during the carry.
  Now:
  - The pack station holds one orientation from approach to retreat. Since 2026-11-25 it is
    the palm-down top pinch (`top_pinch_rot`): grip D's hand shape with the closing axis level
    and pointing forward, across the boxes' long sides. The earlier fingers-20°-from-down pose
    bent the wrist up and forward over the boxes. The IK reaches the top pinch within 1° at the
    rest pose, both boxes, the lifts and both tray slots (seed 1000); closing axes 15-30° further
    left are out of reach at the rest pose.
  - The hand rests low in front of the boxes (`PACK_REST_TCP`, also the look pose). From there
    the head camera still sees 97 % of the task points.
  - Tray moves are shorter (lift 7 cm, which clears the 3.5 cm wall); the drawer keeps the
    higher moves.
  - The pinch closes 5 mm below the box top, across the long sides (`PACK_GRIP_DZ`).
  Job run with grip D, bowl then pack, seed 1000: the fingers stayed 16-31° from down against the
  constant 20° command, and the worst carry tilt fell from 30° to 13°. With the top pinch
  (run `20261125-002722_cli_job_bowl_pack_toppinch`): SUCCESS in 93 s, both items in the tray.

  **Recovery API default orientation (2026-11-25).** `move(xyz)` without `tilt` or `R` used
  fingers straight down (palm forward), which the arm reaches only with a strongly bent wrist,
  so generated programs picked boxes palm-up and twisted. Now:
  - The default is the same palm-down top pinch.
  - Within 3 cm of an object from the last `look()`, the closing axis turns across that
    object's long sides, clamped to the reachable -45..10°.
  - While holding, the hand keeps its commanded orientation, and `hold` / `close_hand` hold the
    commanded orientation rather than the measured one.
  - A non-zero `tilt` keeps the old meaning (fingers down, then tilted), so saved programs that
    tilt still run as written.
  F26 rerun with the saved recovery `gen_0438c3b4` (tree v4, no new Claude call,
  `20261125-002723_bowl_cell_twin_v4_F26_s1000`): SUCCESS, a palm-down pinch on the box. Its
  carry still tilts. The program drops the box at (0.44, -0.32), where a level hand is 38-42°
  out of reach at carry height and 4 cm short at drop height; (0.38, -0.28) is in reach within
  2°. The `REACH` box in the API doc was measured for fingers down and overstated the reach of a
  level hand. It is now x 0.24-0.36, y -0.26 to -0.02: the area where an IK map (seed 1000)
  holds the top pinch within 5° both 3.5 cm and 14 cm above the table. The doc says the bowl,
  the plate and objects on them may be grasped where they stand, and that removed objects go
  inside REACH. The map was solved from one arm seed, so the box is conservative.
- **Escalation can write a recovery:** `ask_human` has three modes (env `escalation`; studio
  card 2): `ask`; `generate`, where Claude writes a recovery without a person; and
  `ask_or_generate`, where the dialog has "Generate a recovery" and generation also starts
  when nobody answers. The written program is rehearsed in the twin and, if it succeeds there,
  run on the robot, then checked with the tree's own look. On success it is saved, and the
  running tree gets "recover · saved: <id>" before `escalate`. The library records this as a
  new tree version (author `auto (escalation)`).
- **Behavior tree library with versions** (`tools/g1/tree_library.py`,
  `data/g1_studio/tree_library/<name>/`). Every run logs its tree by name (env `tree_name`;
  studio "Tree name"). A new structure becomes a new version with parent, author, reason,
  diff and source run, and every run is logged against its version. `tools.g1.run_tree` runs a
  library tree on cases, always on the latest version. Studio card 6 lists versions and loads
  one into the editor. Logged runs have a **replay** (tree states, log, timeline and twin
  rehearsals in sync with the run video). Card 2's "Unexpected state" sets the new scenes.
- **New scenes:** E1, a plate leaning on the bowl (F27). A plate centred on this bowl slides off
  its sloped underside, so the leaning pose comes from two sweeps; only 1 of 36 start poses
  settles and survives the arm's move. E2, the bowl upside down on the plate (F28). The twin
  fits a plate plane (tilt) and builds a tilted plate, lifted clear of the bowl. The plate's
  edge can be grasped (the hand keeps colliding with it, so other runs are unchanged).
- **Run `bowl_cell_twin`** (grip D, escalation `generate`, one run per case, seed-1000 scenes;
  `uv run python -m tools.g1.tree_library history bowl_cell_twin`):

  | Tree | F26 box on plate | F25 bowl upside down | E1 plate leaning | E2 bowl upside down on plate |
  |---|---|---|---|---|
  | v1: code + twin recovery + ask | written programs failed in the twin | flips failed in the twin | declined: plate pushed out of reach | main program knocked the bowl to the floor; nothing to write for |
  | v2: + "scene as expected" before the main program | **done**: written program rehearsed, run, checked → v3 | flips failed in the twin (bowl left alone) | twin recovery passed in the twin, pushed the plate on the robot | flips failed in the twin (bowl left on the plate) |
  | v3: + saved recovery from the F26 escalation | **done** with escalation `ask`, no model call (`20261124-043248_bowl_cell_twin_v3_F26_s1000`) | – | – | – |

  - v2 was a developer edit after the v1 runs. In F28, F26 and F27 a program run on a state it
    was not made for (the main program, earlier also the blind reset) made the scene worse
    before anything could help. The precondition sends such scenes straight to the rehearsed
    recoveries and the escalation.
  - F26 on v2: the first run was done by truth (0.5 cm) but rejected by the escalation's own
    check (3.5 cm, a raw camera estimate of the half-hidden plate). With the tree's look (plate
    memory, footprint test) the rerun passed at 0.4 cm. The library added v3 with
    "recover · saved: gen_56fe37c1" (the program came from the cache, $0).
  - E1 on v2 shows the twin-reality gap: the twin's leaning plate was close enough for the
    rehearsal to pass, but on the robot the same program pushed and tipped the plate.
  - Upside-down bowls (F25, E2): every flip Claude wrote failed in the twin, so the robot never
    ran one. The limit is the arm's wrist reach; the plan was not the problem.
  - Claude cost for this whole session: $3.21 in data/g1_studio/claude/ledger.jsonl (all
    G1 runs: F25/F26 tests, both tree rounds). Each written program cost $0.03-0.30.
- **Same runtime as the evaluation:** the leaves reuse `tools/g1/bt.py`; the default trees from the
  quick builder are the deployment-matrix trees. Parity check: `deliver_code` with slip@30 on
  seed 1000 gives the same outcome as `tools.g1.bt` (SUCCESS, 56.2 s robot time, bowl 1.74 cm
  from the plate centre; `data/g1_studio/parity_*`).
- **Limits:** one run at a time, local use only (the page starts robot runs; bind stays
  127.0.0.1); scheduled faults apply to the first policy block that runs; the scene editor is 2D
  (top-down positions and yaw); obstacles are boxes and are not in the camera twin; Blockly loads
  from jsdelivr (needs internet in the browser).
