# autobot — kickoff brief

**autobot** is task-specific robot **configuration search**: given a goal, software picks/arranges
building blocks from the robot-* spokes and tunes their geometry, simulates the candidate machine
doing the task, and iterates the *configuration* for fitness. It generalizes `software-mfg`'s
Design-as-Search from one part's parameters to the whole machine's configuration space.

- **Problem:** Task-specific machines are hand-authored one archetype at a time (omni base → legs →
  arm…). The itch: given a *goal*, have software **configure the machine** — pick/arrange blocks
  from the spokes and tune their geometry — then sim it doing the task and iterate the *config* for
  fitness.
- **Done looks like:** For **one** concrete task, autobot enumerates a handful of candidate configs
  from a curated block menu (drawn from `robot-locomotion` + `robot-actuators`/`robot-effectors`),
  tunes each candidate's params, evaluates each in a MuJoCo task episode using the blocks' **own
  analytic controllers**, scores fitness, and returns a **ranked feasible set + the recommended
  machine**. Evaluation sits behind a pluggable interface.
- **Not now:** Open-ended morphology/topology evolution (that's `universal-form`, deferred).
  Learned/RL control (staged behind the evaluator interface). Manufacturing + reality-calibration of
  the winner (`software-mfg` owns that; autobot *hands off* a design). Multi-task / general-purpose
  robots.
- **First slice:** Nail three contracts + one task. **(1) Task spec** — goal + reward/gates.
  **(2) Config representation** — a candidate = {selected blocks, mate poses, params}, composable
  into an MJCF *and* a composed controller. **(3) Evaluator** — run candidate in MuJoCo, return a
  score (analytic control now, pluggable). Then a trivial search driver (enumerate / random /
  CMA-ES over a small space) that returns a ranked result for that one task. Compose the robot-*
  spokes **by reference** (peer to `software-mfg`, same cells.yaml discipline) — don't fork.
- **Open question (riskiest):** The **block-composition contract** — can arbitrary combinations of
  spoke blocks be auto-assembled into a *valid, controllable* MuJoCo model + a *composed* controller
  without bespoke glue per pairing? If every block-pairing needs hand-authoring, "config select"
  search doesn't scale. featuretree's mate-frame work + `omni_drive`'s controller are the seeds.

## Decisions (kickoff)

- **Search scope:** *Config select + tune* — pick/arrange blocks from a menu AND tune geometry.
- **Controller:** *Staged* — per-block analytic control now (omni kinematics, arm IK/Placo), behind
  a pluggable evaluator so trajectory-opt / RL can slot in later without rearchitecting.
- **Placement:** peer to `software-mfg`; composes robot-* spokes by reference (compose-don't-fork).
- **Relationship to `universal-form`:** distinct & deferred (open-ended morphogenesis); may fold in
  later.

## Status (2026-07-14)

- Kickoff done; brief agreed. Next: pick the concrete v1 proving-ground task, then build the three
  contracts around it.
