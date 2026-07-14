"""spec.py — the two data contracts of the search: the CONFIG and the TASK,
plus the RESULT a candidate earns when evaluated.

A candidate machine is a genome: which block fills each slot, and each block's
tuned parameters. The slots define a serial kinematic stack, bottom to top:

    base ─▶ [lift] ─▶ arm ─▶ effector

The task is the goal + the gates the machine must pass + the scalar fitness used
to rank the survivors. Nothing here knows about MuJoCo — these are plain values
the composer (autobot/compose.py) and evaluator (autobot/evaluate.py) consume.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

# ----------------------------------------------------------------------------- config

# The serial stack, bottom (world) to top (tool). "lift" is optional.
SLOT_ORDER = ("base", "lift", "arm", "effector")


@dataclass(frozen=True)
class BlockChoice:
    """One slot filled: a block KIND plus the tuned params the search chose."""
    kind: str
    params: dict = field(default_factory=dict)

    def get(self, name: str, default=None):
        return self.params.get(name, default)

    def __str__(self) -> str:
        if not self.params:
            return self.kind
        ps = ",".join(f"{k}={_fmt(v)}" for k, v in sorted(self.params.items()))
        return f"{self.kind}({ps})"


@dataclass(frozen=True)
class Candidate:
    """A machine configuration. `lift` is optional (None => arm sits on the base)."""
    base: BlockChoice
    arm: BlockChoice
    effector: BlockChoice
    lift: Optional[BlockChoice] = None

    def slots(self) -> list[tuple[str, BlockChoice]]:
        """Ordered (slot, choice) pairs present in this candidate (skips absent lift)."""
        pairs = [("base", self.base)]
        if self.lift is not None:
            pairs.append(("lift", self.lift))
        pairs += [("arm", self.arm), ("effector", self.effector)]
        return pairs

    def describe(self) -> str:
        return "  ".join(f"{slot}:{choice}" for slot, choice in self.slots())


# ------------------------------------------------------------------------------- task


@dataclass(frozen=True)
class Task:
    """A place-at-height goal + the gates + the fitness weights.

    The world holds a shelf at `shelf_xy` whose surface is at height `shelf_h`.
    The machine must bring its end-effector (holding `payload_mass`) to a point
    just above that surface, within `place_tol_mm`, without tipping or colliding,
    inside `time_budget_s`. The machine chooses where to park; the task only says
    where the shelf is.
    """
    name: str
    shelf_xy: tuple = (0.6, 0.0)      # (x, y) of the (first) shelf column, world frame (m)
    shelf_h: float = 0.45             # target height H (m) of the (first) shelf
    targets: tuple = ()               # extra shelves: tuple of (x, y, h); empty => just the one
    payload_mass: float = 0.5         # kg held at each target
    place_tol_mm: float = 8.0         # EE position tolerance at the target
    time_budget_s: float = 30.0       # wall-clock budget for the whole placement plan
    clearance_z: float = 0.03         # place this far ABOVE the shelf surface (m)

    # fitness weights (cost terms are minimized; margin is rewarded)
    w_mass: float = 1.0               # per kg of machine
    w_time: float = 0.15              # per second of plan
    w_cost: float = 0.4               # per unit actuator-cost proxy
    w_margin: float = 2.0             # per metre of tip-stability margin (reward)

    def shelves(self) -> list[tuple[float, float, float]]:
        """Every shelf as (x, y, h) — the first plus any extras."""
        return [(self.shelf_xy[0], self.shelf_xy[1], self.shelf_h), *self.targets]

    def target_list(self) -> list[tuple[float, float, float]]:
        """World points the EE must reach: each shelf surface + clearance."""
        return [(x, y, h + self.clearance_z) for (x, y, h) in self.shelves()]

    def target_xyz(self) -> tuple[float, float, float]:
        """The first target (convenience for single-shelf tasks)."""
        return self.target_list()[0]

    def shelf_reach(self) -> float:
        """Horizontal distance from world origin to the farthest shelf (m)."""
        return max(math.hypot(x, y) for (x, y, _) in self.shelves())


# ------------------------------------------------------------------------------ result


@dataclass
class GateResult:
    """One pass/fail feasibility check, with the value it turned on."""
    name: str
    passed: bool
    value: float = 0.0
    detail: str = ""

    def __str__(self) -> str:
        mark = "ok " if self.passed else "FAIL"
        return f"[{mark}] {self.name}={_fmt(self.value)} {self.detail}".rstrip()


@dataclass
class Result:
    """What a candidate earns when evaluated against a task."""
    candidate: Candidate
    feasible: bool
    gates: list[GateResult] = field(default_factory=list)
    fitness: float = float("-inf")     # higher is better; -inf if infeasible/errored
    penalty: float = 0.0               # 0 if feasible; how far from feasible otherwise (for search)
    cost: dict = field(default_factory=dict)   # {mass, time, actuator_cost, margin}
    trace: dict = field(default_factory=dict)  # small diagnostics (park pose, reach err…)
    error: Optional[str] = None        # set if evaluation raised

    def rank_key(self):
        """Sort key (higher = better): feasible beats infeasible; then fitness / -penalty."""
        return (1, self.fitness) if self.feasible else (0, -self.penalty)

    def failed_gates(self) -> list[GateResult]:
        return [g for g in self.gates if not g.passed]

    def summary(self) -> str:
        if self.error:
            return f"ERROR: {self.error}"
        if not self.feasible:
            why = ", ".join(g.name for g in self.failed_gates()) or "?"
            return f"infeasible ({why})"
        return f"feasible  fitness={self.fitness:+.3f}  " + \
            " ".join(f"{k}={_fmt(v)}" for k, v in self.cost.items())


# ------------------------------------------------------------------------------- utils


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (tuple, list)):
        return "(" + ",".join(_fmt(x) for x in v) + ")"
    return str(v)
