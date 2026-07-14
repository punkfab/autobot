"""evaluate.py — score a candidate machine against a task in MuJoCo.

The Evaluator is the pluggable seam of the whole search (BRIEF: "staged control").
v1 ships AnalyticEvaluator: it drives each block's OWN analytic controller through
the place-at-height plan and reads feasibility straight off the composed model —
MuJoCo as the FK + collision engine, not (yet) a dynamics rollout. A trajectory-opt
or RL evaluator can implement the same `.evaluate(candidate, task) -> Result` seam
later without touching the search or the blocks.

Gates (all must pass for feasible):
  reach          — the arm IK reaches every shelf within tolerance
  collision      — no self-collision at any placement pose
  tip_stability  — loaded CoM stays inside the base support polygon (skipped if the
                   base is bolted/anchored); THIS is where base_r vs a forward reach
                   under payload actually bites
  time           — the whole multi-shelf plan fits the time budget

Fitness (higher = better, only if feasible):
  -(w_mass·mass + w_time·time + w_cost·actuators) + w_margin·stability_margin
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .compose import ComposedMachine, compose
from .registry import Registry
from .spec import Candidate, GateResult, Result, Task

LIFT_SPEED = 0.08      # m/s carriage speed (proxy)
ARM_SETTLE_S = 2.0     # s per placement for the arm to move + settle (proxy)
PEN_TOL = 0.003        # m penetration beyond which a contact counts as a real collision


class AnalyticEvaluator:
    """v1 evaluator: analytic per-block control, kinematic MuJoCo feasibility."""
    name = "analytic"

    def __init__(self, reg: Registry = None):
        self.reg = reg

    def evaluate(self, candidate: Candidate, task: Task) -> Result:
        try:
            cm = compose(candidate, task, self.reg)
        except Exception as e:  # a malformed config shouldn't kill the search
            return Result(candidate, feasible=False, penalty=float("inf"),
                          error=f"compose: {type(e).__name__}: {e}")
        try:
            return self._run(cm, task)
        except Exception as e:
            return Result(candidate, feasible=False, penalty=float("inf"),
                          error=f"evaluate: {type(e).__name__}: {e}")

    # ---- the rollout: visit every shelf, gather per-target feasibility ----------

    def _run(self, cm: ComposedMachine, task: Task) -> Result:
        mac = cm.machine
        anchored = getattr(mac.base, "anchored", False)
        from_xy = (0.0, 0.0)
        reach_errs, margins, parks = [], [], []
        n_collisions = 0
        total_time = 0.0

        for tgt in task.target_list():
            plan = mac.plan_for(tgt, from_xy=from_xy)
            err_mm, _ = mac.apply(plan, ik_tol_mm=task.place_tol_mm)
            reach_errs.append(err_mm)
            n_collisions += self._self_collisions(cm)
            margins.append(1.0 if anchored else self._tip_margin(cm, task, plan))
            total_time += self._segment_time(cm, plan)
            parks.append(plan.park)
            from_xy = (plan.park[0], plan.park[1])

        worst_reach = max(reach_errs)
        min_margin = min(margins)
        gates = [
            GateResult("reach", worst_reach <= task.place_tol_mm, worst_reach,
                       f"worst EE err vs {task.place_tol_mm:.0f}mm tol"),
            GateResult("collision", n_collisions == 0, n_collisions,
                       "self-collisions across placements"),
            GateResult("tip_stability", anchored or min_margin > 0.0, min_margin,
                       "bolted (n/a)" if anchored else "min CoM->support margin (m)"),
            GateResult("time", total_time <= task.time_budget_s, total_time,
                       f"plan s vs {task.time_budget_s:.0f}s budget"),
        ]
        feasible = all(g.passed for g in gates)

        # penalty: 0 when feasible, else a smooth "distance to feasible" the search climbs
        penalty = (max(0.0, worst_reach - task.place_tol_mm)                      # mm
                   + (0.0 if anchored else max(0.0, -min_margin) * 1000.0)        # mm-equiv tip
                   + n_collisions * 50.0
                   + max(0.0, total_time - task.time_budget_s) * 10.0)

        mass, cost = cm.total_mass, cm.total_cost
        margin_reward = 0.5 if anchored else max(min_margin, 0.0)
        fitness = float("-inf")
        if feasible:
            fitness = -(task.w_mass * mass + task.w_time * total_time + task.w_cost * cost) \
                + task.w_margin * margin_reward

        return Result(
            candidate=cm.candidate, feasible=feasible, gates=gates, fitness=fitness,
            penalty=penalty,
            cost={"mass": mass, "time": total_time, "actuator_cost": cost,
                  "margin": (float("inf") if anchored else min_margin)},
            trace={"parks": [tuple(round(v, 3) for v in p) for p in parks],
                   "reach_mm": [round(e, 2) for e in reach_errs],
                   "n_targets": len(reach_errs), "anchored": anchored},
        )

    # ---- gate helpers ----------------------------------------------------------

    def _self_collisions(self, cm: ComposedMachine) -> int:
        """Count penetrating contacts that are neither floor/shelf nor adjacent links."""
        m, d = cm.model, cm.data
        skip = {cm.floor_gid, *cm.shelf_gids}
        n = 0
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 in skip or c.geom2 in skip:
                continue
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 == b2 or m.body_parentid[b1] == b2 or m.body_parentid[b2] == b1:
                continue                              # same or directly-jointed bodies
            if c.dist < -PEN_TOL:
                n += 1
        return n

    def _tip_margin(self, cm: ComposedMachine, task: Task, plan) -> float:
        """Signed distance (m) from the loaded CoM to the base support polygon.

        Uses the composed model's ACTUAL mass distribution (real SO-101 link masses +
        proxy base/lift masses) plus the payload at the grasp site — positive means
        inside the support triangle with that much margin, negative means it tips.
        """
        m, d = cm.model, cm.data
        bm = m.body_mass
        tot = float(bm.sum())
        com = (bm[:, None] * d.xipos).sum(axis=0) / tot        # world CoM (3,)
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "eff_grasp")
        gpos = d.site_xpos[gid]
        pm = task.payload_mass
        cx = (com[0] * tot + gpos[0] * pm) / (tot + pm)
        cy = (com[1] * tot + gpos[1] * pm) / (tot + pm)
        poly = cm.machine.base.support_points(*plan.park)
        return _signed_dist_convex((cx, cy), poly)

    def _segment_time(self, cm: ComposedMachine, plan) -> float:
        base = cm.machine.base
        v = base.max_traverse_speed() if getattr(base, "can_move", False) else 0.0
        t_base = plan.base_travel / v if v > 1e-6 else 0.0
        t_lift = plan.lift_disp / LIFT_SPEED if cm.machine.lift is not None else 0.0
        return t_base + t_lift + ARM_SETTLE_S


def _signed_dist_convex(p, poly) -> float:
    """Min signed distance from point p to the edges of a convex polygon (world xy).
    Positive inside, negative outside. Orientation-agnostic."""
    px, py = p
    n = len(poly)
    area = sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1]
               for i in range(n))
    ccw = area > 0
    best = math.inf
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        ex, ey = x2 - x1, y2 - y1
        L = math.hypot(ex, ey)
        if L < 1e-9:
            continue
        nx, ny = (-ey / L, ex / L) if ccw else (ey / L, -ex / L)   # inward normal
        best = min(best, (px - x1) * nx + (py - y1) * ny)
    return best
