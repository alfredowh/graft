# GRAFT architecture

## The idea in detail

A deployed robot program works until the world changes: a box on the plate, a bowl upside down.
GRAFT keeps the main policy as it is and grows the behavior tree around it:

1. **Tree.** A job becomes a behavior tree of skills: walk to a station, run the main policy (a
   program or a VLA), check the result through the camera, recover, escalate.
2. **Monitor.** Conditions after every step and a layered runtime monitor
   ([skillwatch](skillwatch.md): limits, program checks, a fitted envelope, a VLM judge) catch
   failures.
3. **Escalate.** When the tree's own recoveries fail, the robot stops and asks a person: fix it by
   hand, or let GRAFT recover on its own.
4. **Autonomous recovery.** An LLM agent reads the camera twin of the scene and writes a recovery
   program against a small robot API: first a short plan, then the code.
5. **Rehearse.** The recovery runs in the digital twin first; the robot moves only if the
   rehearsal works.
6. **Graft.** The recovery is saved and inserted into the tree as a new version, with who wrote it,
   why, and the run that proved it.

## GRAFT Studio

One page to describe a job, set up the cell, build and run the tree, answer escalations, and watch
the recovery being written, rehearsed and grafted. Tabs: process flow, behavior tree, live view,
rehearsal. The full Cell Studio (scene builder, faults, failure catalog, tree library) is one click
away at `/cell/`.

## Components

| Piece | Files | Role |
|---|---|---|
| Robot interface | `robot.py` | `RobotCell`: the calls the runtime needs from a robot; `ROBOTS` registry |
| G1 cell (first robot) | `sim.py`, `stations.py`, `tasks.py`, `task_specs.py` | MuJoCo G1 with Dex3 hand, two workstations, walking by footsteps and whole-body IK |
| Behavior trees | `bt_spec.py`, `bt_catalog.py`, `bt.py` | trees from JSON specs (py_trees); block catalog for the studio; job templates |
| Main policies | `experts.py`, `vla.py` | code programs over perception and motion primitives; SmolVLA (optional) |
| Monitor | `monitor.py`, `src/skillwatch/` | layered runtime monitor ([skillwatch](skillwatch.md)): safety limits, program checks, a fitted envelope with conformal thresholds, a VLM judge; live alarms during a skill |
| Failure cases | `failure_cases.py`, `failure_catalog.py` | scripted unexpected states (box on plate, bowl upside down, ...) and a catalog runner |
| Twin | `twin.py` | a scene built only from the head camera's estimate; rehearsal runs here |
| Recovery writer | `recovery_writer.py`, `recovery_api.py` | an LLM agent writes a recovery program against a small robot API; cached, budgeted, logged |
| Recoveries and trees | `recoveries.py`, `tree_library.py` | saved recoveries; versioned trees with who, why and the proving run |
| Studio | `cell_studio.py`, `studio_web/` | GRAFT Studio shell at `/`, full Cell Studio at `/cell/`, SSE events, MJPEG cameras |
| Reports | `report.py`, `deploy_eval.py`, `run_tree.py` | evaluation matrices and figures from logged runs |

## The recovery loop

```
job prompt -> cell settings -> job tree -> run -> check (camera) --pass--> done
                                              \-fail-> recoveries in the tree --ok--> continue
                                                        \-all failed-> ask a person
                                                                       |-> fixed by hand (logged)
                                                                       \-> autonomous recovery:
            look (head camera) -> twin -> write recovery (LLM agent) -> rehearse in twin
                -> failed: retry once with the rehearsal result
                -> works: run on the robot -> tree check -> graft into the tree (new version)
```

Rules the code enforces:

- The robot never runs a generated program that failed its twin rehearsal.
- Trees decide from perception (the camera twin); simulator truth is used for evaluation only.
- Every model call is cached by content and logged with tokens and cost under a hard budget.
- Every run writes its tree, timeline, events and video under `data/`.

## Robot interface

`RobotCell` (in `robot.py`) is what a robot must provide: `step(action)`, `tcp_pose()`,
`to_base()` / `to_world()`, `objects()`, `release()`, and `success()` for evaluation. The G1 cell
implements it; `tests/test_robot.py` checks every registered robot. Some runtime parts (walking,
grip geometry in `recovery_api.py` and `twin.py`) still call G1 helpers directly; moving them
behind the interface is on the [roadmap](roadmap.md).

## Paths

Outside files are found through `paths.py` (`GRAFT_DATA`, `GRAFT_UNITREE_RL_GYM`,
`GRAFT_LIBERO_ASSETS`). Data, meshes and videos are never committed.
