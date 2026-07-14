#!/usr/bin/env python3
"""check_compose.py — the `make check` gate (Test-Driven Fabrication).

Write the constraints first; the design must go green. This gate proves the whole
v1 substrate holds: the spokes resolve, every block compiles, an arbitrary stack
COMPOSES into one MuJoCo machine, and the feasibility gates actually bite (a narrow
base under load is rejected for tipping; an out-of-range base is rejected for reach).
No search here — just that the machinery the search stands on is sound.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from autobot import cells                                       # noqa: E402
from autobot.evaluate import AnalyticEvaluator                  # noqa: E402
from autobot.registry import default_registry                  # noqa: E402
from autobot.spec import BlockChoice, Candidate, Task           # noqa: E402
from tasks import place_at_height as T                          # noqa: E402

_checks = []


def check(name, cond, detail=""):
    _checks.append(bool(cond))
    print(f"  [{'ok ' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


print("autobot check — compose-by-reference + composition contract + gates\n")

print("spokes (composed by reference):")
for k, v in cells.status().items():
    check(f"spoke present: {k}", not v.startswith("MISSING"), v)

reg = default_registry()
print("\nblocks build + compile standalone:")
for slot, kinds in reg.menu().items():
    for kind in kinds:
        mod = reg.get(slot, kind)
        try:
            mod.build(dict(mod.DEFAULTS)).spec.compile()
            check(f"block builds: {slot}/{kind}", True)
        except Exception as e:
            check(f"block builds: {slot}/{kind}", False, f"{type(e).__name__}: {e}")

ev = AnalyticEvaluator(reg)
print("\ncomposition + feasibility gates:")

good = Candidate(BlockChoice("omni3", {"base_r": 0.20}), BlockChoice("so101"),
                 BlockChoice("gripper"), BlockChoice("linear", {"stroke": 0.20}))
r = ev.evaluate(good, T.bench())
check("a known-good stack composes + evaluates feasible", r.feasible, r.summary())

bad = Candidate(BlockChoice("omni3", {"base_r": 0.073}), BlockChoice("so101"),
                BlockChoice("gripper"), BlockChoice("linear", {"stroke": 0.25}))
r2 = ev.evaluate(bad, Task(name="heavy", shelf_xy=(0.6, 0.0), shelf_h=0.45, payload_mass=1.5))
tip_bit = not r2.feasible and any(g.name == "tip_stability" and not g.passed for g in r2.gates)
check("tip-stability gate rejects a narrow base under load", tip_bit, r2.summary())

far = Candidate(BlockChoice("fixed", {"px": 0.0, "py": 0.0, "height": 0.2}),
                BlockChoice("so101"), BlockChoice("gripper"), None)
r3 = ev.evaluate(far, Task(name="far", shelf_xy=(0.9, 0.0), shelf_h=0.45))
reach_bit = not r3.feasible and any(g.name == "reach" and not g.passed for g in r3.gates)
check("reach gate rejects an out-of-range fixed base", reach_bit, r3.summary())

npass = sum(_checks)
print(f"\n{npass}/{len(_checks)} checks green")
sys.exit(0 if npass == len(_checks) else 1)
