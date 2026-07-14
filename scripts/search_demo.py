#!/usr/bin/env python3
"""search_demo.py — run the place-at-height configuration search; show the ranking.

    python3 scripts/search_demo.py                 # all three presets
    python3 scripts/search_demo.py depot           # one preset
    python3 scripts/search_demo.py bench --export   # + write the winner's MJCF to exports/

For each preset it searches the four archetypes (fixed / fixed+lift / omni3 / omni3+lift),
prints the ranked machines, and names the recommended configuration + where each of its
blocks is composed from (the spoke that owns that design).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from autobot.compose import compose                            # noqa: E402
from autobot.registry import default_registry                 # noqa: E402
from autobot.search import search                              # noqa: E402
from tasks import place_at_height as T                         # noqa: E402

PRESETS = ["bench", "depot", "reach_high"]


def arch_name(cand):
    return f"{cand.base.kind}{'+lift' if cand.lift else ''}"


def show(rep):
    task = rep.task
    shelves = ", ".join(f"({x:.2f},{y:.2f},h{h:.2f})" for x, y, h in task.shelves())
    print(f"\n===== {task.name}  —  {len(task.shelves())} shelf/shelves at {shelves}"
          f"  payload {task.payload_mass}kg  ({rep.n_evals} evals) =====")
    print(f"  {'rank':4s} {'archetype':12s} {'verdict':10s} {'fitness':>8s}  "
          f"{'mass':>5s} {'time':>5s} {'cost':>4s}  detail")
    for i, r in enumerate(rep.ranked):
        v = "feasible" if r.feasible else "infeas."
        fit = f"{r.fitness:+.2f}" if r.feasible else "  —  "
        m = r.cost.get("mass", 0)
        t = r.cost.get("time", 0)
        c = r.cost.get("actuator_cost", 0)
        star = "*" if r is rep.winner else " "
        why = "" if r.feasible else "(" + ",".join(g.name for g in r.failed_gates()) + ")"
        print(f"  {star}{i+1:2d}  {arch_name(r.candidate):12s} {v:10s} {fit:>8s}  "
              f"{m:5.2f} {t:5.1f} {c:4.0f}  {why}")

    w = rep.winner
    if not (w and w.feasible):
        print("  -> no feasible configuration found")
        return
    print(f"\n  RECOMMENDED: {w.candidate.describe()}")
    reg = default_registry()
    for slot, choice in w.candidate.slots():
        pv = reg.get(slot, choice.kind).build(choice.params).provenance
        src = f"{pv.spoke}:{pv.source}" if pv and pv.spoke != "(none)" else "(built-in)"
        print(f"      {slot:9s} {choice.kind:8s} <- {src}")
    print(f"      parks: {w.trace.get('parks')}   reach: {w.trace.get('reach_mm')} mm")


def export_winner(rep):
    w = rep.winner
    if not (w and w.feasible):
        print("  (nothing to export — no feasible winner)")
        return
    cm = compose(w.candidate, rep.task)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "exports", f"{rep.task.name}_winner.xml")
    try:
        xml = cm.spec.to_xml()
    except Exception as e:
        print(f"  (MJCF export unavailable: {e})")
        return
    with open(out, "w") as f:
        f.write(xml)
    print(f"  exported winner MJCF -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preset", nargs="?", default="all", choices=["all", *PRESETS])
    ap.add_argument("--export", action="store_true", help="write the winner's MJCF to exports/")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-random", type=int, default=40)
    ap.add_argument("--n-refine", type=int, default=30)
    args = ap.parse_args()

    names = PRESETS if args.preset == "all" else [args.preset]
    for name in names:
        rep = search(T.get(name), seed=args.seed,
                     n_random=args.n_random, n_refine=args.n_refine)
        show(rep)
        if args.export:
            export_winner(rep)


if __name__ == "__main__":
    main()
