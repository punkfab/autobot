# autobot

**Task-specific robot configuration search.** Give it a *goal*; it configures a
machine to do the job — picks and arranges building blocks from the `robot-*`
spokes, tunes their geometry, simulates the candidate doing the task in MuJoCo,
scores it, and iterates the *configuration* for fitness. It returns a **ranked
feasible set + the recommended machine**, not a single asserted design.

This is the generalization of `software-mfg`'s *Design as Search* — from sweeping
**one part's parameters** to searching over the **whole machine's configuration**.
Not general-purpose humanoids: a *specialized* machine, fit to *one* task.

> Open-ended morphology (evolving the link/joint graph from scratch) is a separate,
> deferred project — `universal-form`. autobot searches a **curated block menu**.

## The loop

```
task spec ─▶ search ─▶ candidate config ─▶ compose ─▶ MuJoCo evaluate ─▶ fitness ─┐
   ▲            │        {blocks+params}      (attach)     (gates+score)          │
   └────────────┴──────────────────────  iterate the config  ◀────────────────────┘
```

Three contracts make the loop real (see `BRIEF.md`):

1. **Task spec** (`autobot/spec.py`, `tasks/`) — the goal + the gates it must pass +
   the scalar fitness to rank survivors.
2. **Config representation** (`autobot/spec.py`, `autobot/registry.py`) — a candidate
   is `{selected blocks, mate poses, params}`, drawn from a block menu. Each block
   knows how to emit its MuJoCo sub-model *and* its analytic controller.
3. **Evaluator** (`autobot/evaluate.py`) — compose the candidate, run the task in
   MuJoCo, return gates + fitness. Pluggable: analytic control now; trajectory-opt /
   RL slot in later without rearchitecting.

### v1 decisions

- **Search scope:** *config select + tune* — choose/arrange blocks AND tune geometry.
- **Control:** *staged* — per-block **analytic** controllers now (holonomic base
  kinematics, MuJoCo-Jacobian arm IK), behind a pluggable evaluator.
- **Fidelity boundary (honest v1):** the holonomic base moves **kinematically** in
  sim (a planar joint driven by the composed twist controller); **tip-stability** is
  an **analytic** static gate (loaded CoM vs the 3-wheel support triangle), not yet
  contact-dynamics. Upgrading the base to rolling-contact dynamics is future work.

## Composition — the crux

A candidate machine is assembled by **attaching block sub-models at named mate
sites** — MuJoCo's `frame.attach_body(child, prefix=…)`, the simulator analogue of
featuretree's `attach()`. Every block exposes the same interface (a mount site, a
tip site, a controller, mass/cost/limits), so **any block stacks on any other**
without per-pairing glue. That interface is the bet the whole search rests on.

Stack convention (serial): `world → base → [lift] → arm → effector`.

## Composed by reference (see `cells.yaml`)

autobot owns no hardware design. It imports each spoke's own source so upstream
changes flow through:

| Slot      | Block          | Spoke (source of truth)                      |
|-----------|----------------|----------------------------------------------|
| base      | `omni3`        | `../robot-locomotion` (`omni_kinematics.py`) |
| base      | `fixed`        | — (static pedestal, for non-mobile configs)  |
| lift      | `linear`       | `../../dnewcome/robot-actuators/linear`      |
| arm       | `so101`        | `../../dnewcome/so101-lab` (SO-101 MJCF)     |
| effector  | `gripper`      | `../../dnewcome/robot-effectors`             |

## Setup

MuJoCo (≥3.9) and numpy are the only hard deps. With `uv`:

```bash
uv venv && uv pip install mujoco numpy
```

The sibling spokes must be cloned next to this repo (see `cells.yaml`; override
paths with `AUTOBOT_<SPOKE>` env vars).

## Run

```bash
make check     # gate: a known-good machine composes + evaluates feasible
make search    # search the place-at-height space; print ranked machines + winner
```

## Status (2026-07-14)

v1 vertical slice **works** (`make check` green). The search picks the right archetype
per task, and explains why:

| Preset       | Shelves                     | Winner        | Why the others lose            |
|--------------|-----------------------------|---------------|--------------------------------|
| `bench`      | one close, low              | **fixed**     | mobility is dead weight here   |
| `depot`      | two, 1 m apart              | **omni3**     | a bolted arm can't reach both (reach) |
| `reach_high` | one tall                    | **fixed** (tall pedestal); mobile needs **+lift** | a low mobile base can't reach up (reach) |

Next: richer block menu (legs, more effectors, arm link-scaling), contact-dynamics
tip sim (retire the analytic stability gate), and the trajectory-opt / RL evaluator
behind the same seam.
