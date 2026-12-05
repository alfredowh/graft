# GRAFT

**Generative Recovery And Fallback Trees.** Agents build a robot's behavior tree, watch it run, and
when the robot hits a situation the tree cannot handle, write a recovery, rehearse it in a digital
twin, and graft it onto the tree as a new, tested branch.

> Status: research prototype. The first robot is a simulated Unitree G1 humanoid (MuJoCo) with two
> workstations: bowl to plate, and packing an order. Built for any robot; the robot interface is
> in [`src/graft/robot.py`](src/graft/robot.py).

## The idea

A deployed robot program works until the world changes: a box on the plate, a bowl upside down.
GRAFT keeps the main policy as it is and grows the behavior tree around it:

1. **Tree.** A job becomes a behavior tree of skills: walk to a station, run the main policy (a
   program or a VLA), check the result through the camera, recover, escalate.
2. **Monitor.** Conditions after every step and a layered runtime monitor
   ([skillwatch](docs/skillwatch.md): limits, program checks, a fitted envelope, a VLM judge) catch
   failures.
3. **Escalate.** When the tree's own recoveries fail, the robot stops and asks a person: fix it by
   hand, or let GRAFT recover on its own.
4. **Autonomous recovery.** A code model reads the camera twin of the scene and writes a recovery
   program against a small robot API.
5. **Rehearse.** The recovery runs in the digital twin first; the robot moves only if the
   rehearsal works.
6. **Graft.** The recovery is saved and inserted into the tree as a new version, with who wrote it,
   why, and the run that proved it.

Nothing is trained. Every recovery is readable code with a trace back to the failure that caused it.

## GRAFT Studio

![GRAFT Studio, process flow](docs/images/studio_flow.png)

One page to describe a job, set up the cell, build and run the tree, answer escalations, and watch
the recovery being written, rehearsed and grafted. The full Cell Studio (scene builder, faults,
failure catalog, tree library) is one click away.

## Quick start

```bash
git clone --recursive https://github.com/alfredowh/graft && cd graft
uv sync                                   # Python 3.10, MuJoCo, py_trees, mink
uv run python -m graft.assets fetch       # 5 object meshes from upstream LIBERO
MUJOCO_GL=egl uv run python -m graft.cell_studio --port 8800   # open http://localhost:8800
```

Run a job from the command line (bowl to plate, then pack an order):

```bash
MUJOCO_GL=egl uv run python -m graft.bt_spec --template job_bowl_pack --seed 1000 \
    --monitor-code "" --monitor-smolvla "" --out data/runs/job_bowl_pack
```

Autonomous recovery calls the Anthropic API (`ANTHROPIC_API_KEY`), cached and under a hard budget
(`G1_CLAUDE_MAX_USD`, `G1_CLAUDE_MAX_TOKENS`).

## Docs

- [Architecture](docs/architecture.md): components, the recovery loop, the robot interface
- [G1 cell](docs/g1-cell.md): the first robot, decisions, simplifications and logged results
- [skillwatch](docs/skillwatch.md): the runtime monitor, its layers and logged results
- [Roadmap](docs/roadmap.md): robot adapters, the stress-test suite, what is not built

## License

Apache-2.0. Object meshes come from [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
(MIT) and the G1 model from [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)
(BSD-3), fetched, not redistributed.
