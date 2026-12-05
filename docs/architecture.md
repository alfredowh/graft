# GRAFT architecture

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
| Recovery writer | `recovery_writer.py`, `recovery_api.py` | a code model writes a recovery program against a small robot API; cached, budgeted, logged |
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
            look (head camera) -> twin -> write recovery (code model) -> rehearse in twin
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
