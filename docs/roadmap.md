# Roadmap

## Built

- Behavior trees for a two-station G1 job (bowl to plate, pack an order), code or VLA main policies
- Camera checks after every step, optional trajectory monitor, scripted failure cases
- Escalation to a person, autonomous recovery written by an LLM agent, twin rehearsal, versioned
  tree library
- GRAFT Studio and the Cell Studio

## Next

1. **Robot adapters.** Move walking and grip geometry behind `RobotCell`, then add a second robot
   (a fixed arm, e.g. a LIBERO Franka scene) to prove the interface.
2. **Stress-test suite (planned, not built).** Stress-test a main policy or a new recovery before
   it is trusted:
   - generate scene variants around a case (positions, physics, lighting, camera, clutter) within
     an explicit severity bound;
   - spend the test budget on the variant families most likely to fail, not uniformly;
   - run the tree on every variant and keep a recovery only if no case that passed before now
     fails (a regression gate), and log every decision;
   - report robustness per family, so a cell can be signed off with known failure modes.
   The studio already shows it as a planned step after a successful recovery.
3. **Recovery types.** VLA recoveries and retraining from new data (one demonstration or
   simulation), next to code recoveries.
4. **Real robot.** A hardware `RobotCell`, with twin rehearsal kept as the safety step.

## Not built

Real hardware, deployment to a fleet, clutter and occlusion variants, the stress-test suite.
