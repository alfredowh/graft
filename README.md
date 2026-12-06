# GRAFT

**Generative Recovery And Fallback Trees.** When a robot fails in production, GRAFT lets it
**write a recovery, test it in a digital twin, and keep it** in its behavior tree.

> Research prototype, simulation only: a Unitree G1 humanoid in MuJoCo with two workstations
> (bowl to plate, pack an order). Built for any robot through one interface,
> [`src/graft/robot.py`](src/graft/robot.py).

<p align="center">
  <img src="docs/images/graft_loop.gif" width="400" alt="The GRAFT loop: the robot fails on an unexpected obstacle, an LLM agent writes a recovery, it is rehearsed in a twin and saved into the behavior tree">
  &nbsp;
  <img src="docs/images/demo.gif" width="400" alt="Demo, 49 s: the G1 fails on a box on the plate, asks, an LLM agent writes a recovery, it is rehearsed in the twin, run on the robot and saved into the tree">
</p>
<p align="center"><sub>Left: the loop (step 2 shows what failed, step 6 how the twin is rebuilt from the camera, step 7 how the recovery joins the tree).
Right: the demo (49 s, silent; the version with voice is on the <a href="https://alfredowh.github.io/projects/graft.html">project page</a>).</sub></p>

## How it works

1. **Run.** The job runs as a behavior tree. The main policy is one node in it: code as policy, or a
   robot foundation model such as a VLA.
2. **Detect.** Camera checks after each step and a runtime monitor ([skillwatch](docs/skillwatch.md))
   catch the failure.
3. **Ask or recover.** When the tree's own recoveries fail, the robot asks a person: fix it by hand,
   or recover alone. For autonomous recovery, an LLM agent writes a short recovery program.
4. **Rehearse and keep.** The program runs first in a digital twin, rebuilt from the robot's camera. Only if it works
   does the robot run it, and the tree gets a new version.

Nothing is trained. Every recovery is readable code with a trace back to the failure that caused it.
Details: [architecture](docs/architecture.md).

## GRAFT Studio

![GRAFT Studio: process flow of the deployment phase](docs/images/studio_flow.png)

The process flow: plan and run the job, recover in the tree or ask a person, and the autonomous
recovery path (twin, write, rehearse, run, save a new tree version).

<p align="center"><img src="docs/images/behavior_tree.jpg" width="720" alt="Behavior tree after a recovery: the saved skill sits before the escalation"></p>

The behavior tree after one recovery (box on the plate): the saved skill (yellow outline) now runs
before `escalate · ask a person`, so next time the robot recovers without asking.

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

## Builds on

GRAFT combines existing ideas; these are the works it depends on most.

| Work | What GRAFT takes from it |
|---|---|
| M. Colledanchise, P. Ögren. *Behavior Trees in Robotics and AI: An Introduction.* CRC Press, 2018. [arXiv:1709.00084](https://arxiv.org/abs/1709.00084) | Behavior trees as the job structure: fallbacks, sequences, conditions, recoveries |
| J. Styrud, M. Iovino, M. Norrlöf, M. Björkman, C. Smith. *Automatic Behavior Tree Expansion with LLMs for Robotic Manipulation* (BETR-XP-LLM). [arXiv:2409.13356](https://arxiv.org/abs/2409.13356), 2024 | The closest work: an LLM expands the tree after a failure and the fix is kept for next time |
| J. Liang et al. *Code as Policies: Language Model Programs for Embodied Control.* ICRA 2023. [arXiv:2209.07753](https://arxiv.org/abs/2209.07753) | Recoveries as programs an LLM writes against a small robot API |
| M. Shukor et al. *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics.* [arXiv:2506.01844](https://arxiv.org/abs/2506.01844), 2025 | The VLA main policy tested in the tree |
| E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IROS 2012 | Simulator for the cell and the digital twin |

**What GRAFT adds:** a digital-twin rehearsal before the robot runs any generated recovery, an
operator who decides when the robot may recover alone, and a versioned tree library that records who
wrote each recovery, why, and the run that proved it.

## License

Apache-2.0. Object meshes come from [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
(MIT) and the G1 model from [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)
(BSD-3), fetched, not redistributed.
