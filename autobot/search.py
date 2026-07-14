"""search.py — the outer loop: search the configuration space for a task.

v1 strategy = *config select + tune* (the kickoff decision). The discrete axis is the
ARCHETYPE (which base, lift-or-not); the continuous axis is each block's parameters.
For each archetype we random-sample the parameter space, then hill-climb the best
point (Gaussian perturbation with a shrinking step) — a dependency-free stand-in for
CMA-ES that reliably converges the fixed-base placement and the base_r/stroke tuning.
Infeasible points are ranked by `penalty` (distance-to-feasible), so the climb walks
toward feasibility before it starts optimising fitness.

    from autobot.search import search
    report = search(task)          # -> SearchReport; report.winner is the recommended machine
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .evaluate import AnalyticEvaluator
from .registry import Registry, default_registry
from .spec import BlockChoice, Candidate, Result, Task

# (base_kind, lift_kind|None) — arm + effector have one option each in v1
ARCHETYPES = [
    ("fixed", None),
    ("fixed", "linear"),
    ("omni3", None),
    ("omni3", "linear"),
]


@dataclass
class SearchReport:
    task: Task
    per_archetype: list = field(default_factory=list)   # best Result of each archetype
    ranked: list = field(default_factory=list)          # all bests, sorted best-first
    n_evals: int = 0

    @property
    def winner(self):
        return self.ranked[0] if self.ranked else None


def _sample(space: dict, rng: random.Random) -> dict:
    return {k: rng.uniform(lo, hi) for k, (lo, hi) in space.items()}


def _perturb(params: dict, space: dict, rng: random.Random, sigma: float) -> dict:
    out = {}
    for k, (lo, hi) in space.items():
        v = params[k] + rng.gauss(0.0, sigma * (hi - lo))
        out[k] = min(hi, max(lo, v))
    return out


def _candidate(base_kind, lift_kind, base_p, lift_p) -> Candidate:
    return Candidate(
        base=BlockChoice(base_kind, base_p),
        arm=BlockChoice("so101"),
        effector=BlockChoice("gripper"),
        lift=BlockChoice(lift_kind, lift_p) if lift_kind else None,
    )


def search_archetype(base_kind, lift_kind, task, ev, reg, rng,
                     n_random=50, n_refine=40) -> tuple[Result, int]:
    base_space = reg.get("base", base_kind).PARAM_SPACE
    lift_space = reg.get("lift", lift_kind).PARAM_SPACE if lift_kind else {}
    best_res = None
    best_p = None
    n = 0

    def try_point(bp, lp):
        nonlocal best_res, best_p, n
        res = ev.evaluate(_candidate(base_kind, lift_kind, bp, lp), task)
        n += 1
        if best_res is None or res.rank_key() > best_res.rank_key():
            best_res, best_p = res, (bp, lp)

    for _ in range(n_random):
        try_point(_sample(base_space, rng), _sample(lift_space, rng))

    sigma = 0.25
    for i in range(n_refine):
        bp = _perturb(best_p[0], base_space, rng, sigma)
        lp = _perturb(best_p[1], lift_space, rng, sigma) if lift_space else {}
        try_point(bp, lp)
        if (i + 1) % 10 == 0:
            sigma *= 0.6
    return best_res, n


def search(task: Task, ev: AnalyticEvaluator = None, reg: Registry = None,
           seed: int = 0, **kw) -> SearchReport:
    reg = reg or default_registry()
    ev = ev or AnalyticEvaluator(reg)
    rng = random.Random(seed)
    per, total = [], 0
    for base_kind, lift_kind in ARCHETYPES:
        res, n = search_archetype(base_kind, lift_kind, task, ev, reg, rng, **kw)
        per.append(res)
        total += n
    ranked = sorted(per, key=lambda r: r.rank_key(), reverse=True)
    return SearchReport(task=task, per_archetype=per, ranked=ranked, n_evals=total)
