# Upside-down bowl (F25) on the G1 + Dex3 cell: table-edge flip

Hand-written recovery, no model call, no change to `src/graft` (only its existing recovery API).
Runs: `data/g1_upside_down/` (git-ignored). Numbers: see `data/g1_upside_down/*/result.json`.

## Why the earlier flips failed

- The grasp assist welds the bowl to the hand, so the bowl turns exactly as the wrist turns: a
  flip needs two wrist rotations about 180 deg apart about a horizontal axis.
- Kinematically the arm can do it (`flip_kinematics.py`: residual 0 deg with horizontal fingers).
  The driver cannot follow it with small moves: the per-step IK (orientation weight 0.03,
  null-space pull to the last joint-space plan) only reaches about 50 deg of a commanded
  roll/pitch (`turn_probe.py`, `data/g1_upside_down/turn_probe.log`).
- A move whose rotation differs by more than 90 deg goes through `Station.turn_first`
  (offline joint-space plan, replayed exactly). That works for a flip only from the right arm
  branch and pose, which `flip_plan.py` searches offline and `turn_check.py` verifies.
- Grasping the rim of a bowl that lies upside down on the table: the hand cannot get the pinch
  within 2.5 cm of the rim (rim 1.4 cm above the table, pinch stops 4.4 cm above it). Rim grasped
  higher (plan_a run) -> the flipped bowl sits above the hand and cannot be set down.

## The strategy that works (user's idea, edge used for the grasp)

1. Pinch the foot (top of the upside-down bowl) with the hand already in R1, slide the bowl to
   the near table edge (x = 0.22) so the rim overhangs ~4.5 cm (tracking offset trimmed).
2. Grasp the overhanging rim with R1, the hand below the table top in front of the edge.
3. Lift, one move AIR1 -> AIR2 with R2: the driver runs it as a planned joint-space turn; the
   bowl turns ~170 deg (planned residual tilt 11 deg). Raised by 6 cm (`--air-dz 0.06`): the
   joint-space path dips and at the planned height swept the bowl through the plate (var2).
4. Set the bowl down upright on free table space (0.33, -0.20), back the hand out.
5. Normal task: grip D (`grip_pose`) pick and place onto the plate (plate from the first look
   when the bowl hides part of it).

## Results (final program `flip_edge_high.py`, one run each; studio order: twin rehearsal, then robot)

| Scene (F25 unless noted) | twin | robot (simulated) | bowl to plate centre | tilt | plate moved | run |
|---|---|---|---|---|---|---|
| F25, bowl (0.342,-0.204) yaw 10 | success | success | 0.42 cm | 1.5 deg | 0 | `20261125-004250_flip_edge_high_F25_s1000` |
| var1 bowl (0.36,-0.25) yaw 70 | success | success | 0.41 cm | 1.5 | 0 | `..._var1_...` |
| var2 bowl (0.31,-0.20), plate (0.35,-0.04), yaw -40 | success | success | 0.41 cm | 1.5 | 0 | `20261125-003829_..._var2_...` |
| var3 bowl (0.38,-0.17), plate (0.32,-0.03), yaw 150 | success | success | 0.46 cm | 1.5 | 0 | `..._var3_...` |
| var4 bowl (0.37,-0.27), plate (0.33,-0.05), yaw 0 | success | success | 0.36 cm | 1.5 | 0 | `..._var4_...` |
| var5 bowl (0.33,-0.17), plate (0.36,-0.02), yaw 100 | success | success | 0.45 cm | 1.5 | 0 | `..._var5_...` |
| F25 in the real tree (bowl_cell_twin v2 + saved recovery, escalation ask) | success | SUCCESS, not escalated, back at dock | 0.42 cm (camera check 0.4 cm) | | | `tree_runs/20261125-010321_flip_upside_down_F25_s1000` |

Seeds 1001/1002 give the same twin estimate as 1000 on this scene (tested with the previous version).

## Files

| File | What |
|---|---|
| `flip_edge_high.py` | best recovery program (generated, constants from `plan_edge2.json`) |
| `make_edge_program.py` | writes the program from a plan |
| `flip_plan.py` | offline planner: grasp / lift / turn / place arm configurations |
| `turn_check.py`, `turn_check_high.py` | does the driver's big turn execute the plan; dip height |
| `run_case.py` | studio-style run: look, twin rehearsal, robot only if the rehearsal succeeds |
| `tree_run.py` | the real behavior tree (bt_spec.run_spec) with the program as a saved recovery, libraries redirected to `data/g1_upside_down/` |
| `trace.py`, `summarize.py` | trace and log readers |
| `reach_probe.py`, `turn_probe*.py`, `flip_kinematics.py`, `qa_check.py`, `ik_check.py`, `grasp_debug.py` | diagnosis |

## Commands

    MUJOCO_GL=egl nice -n 19 taskset -c 20-23 uv run python -u -m dev.upside_down.run_case \
        --program dev/upside_down/flip_edge_high.py --mode studio [--bowl-xy X,Y --plate-xy X,Y --yaw DEG --tag _x]
    MUJOCO_GL=egl nice -n 19 taskset -c 20-23 uv run python -u -m dev.upside_down.tree_run \
        --program dev/upside_down/flip_edge_high.py --seed 1000
    # regenerate the program
    uv run python dev/upside_down/make_edge_program.py data/g1_upside_down/plan_edge2.json \
        dev/upside_down/flip_edge_high.py --overhang 0.045 --single-turn --free-xy 0.33,-0.20 --air-dz 0.06

## Add it as a saved recovery (shared library; not done here)

    cp dev/upside_down/flip_edge_high.py <RUN>/recovery_flip.py   # any folder, e.g. a run folder
    uv run python -m graft.recoveries save --run <RUN> --file recovery_flip.py --name flip_upside_down
    # then in the studio palette: "recover · saved: flip_upside_down" (before escalate), or
    # failure_catalog --add-saved flip_upside_down, then recoveries admit after a gate run

## Limits

- The plan's constants are for this arm and table (edge at x = 0.22, free spot 0.33, -0.20);
  tested on the F25 scene and moved bowl / plate / yaw variants, one run each (deterministic sim).
- Bowl near the far side or out of the slide's reach is untested; the free spot must be clear.
- The camera's raw bowl-plate distance after success is 3.6-3.8 cm (bowl hides the plate); the
  tree's look with plate memory is what decides (see tree_run).
