"""place_at_height — the v1 task family: bring a payload to a shelf (or shelves).

Three presets, each designed so a DIFFERENT configuration decision wins — which is
the whole point of the search:

  bench       one close, low shelf. A bolted pedestal placed right reaches it with no
              mass/servos to haul. Expected winner: FIXED base (don't build mobility).
  depot       two shelves 1 m apart. No single bolted arm reaches both; a holonomic
              base drives between them. Expected winner: OMNI3 base.
  reach_high  one tall shelf, above a short arm's straight-up reach from a low base.
              Expected winner: a config WITH a lift (vertical reach lives in the body).
"""
from __future__ import annotations

from autobot.spec import Task


def bench() -> Task:
    return Task(name="bench", shelf_xy=(0.35, 0.0), shelf_h=0.28, payload_mass=0.5)


def depot() -> Task:
    # target0 + one extra, a metre apart in y
    return Task(name="depot", shelf_xy=(0.5, 0.5), shelf_h=0.40,
                targets=((0.5, -0.5, 0.40),), payload_mass=0.5)


def reach_high() -> Task:
    return Task(name="reach_high", shelf_xy=(0.5, 0.0), shelf_h=0.62, payload_mass=0.4)


PRESETS = {"bench": bench, "depot": depot, "reach_high": reach_high}


def get(name: str) -> Task:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; have {sorted(PRESETS)}")
    return PRESETS[name]()
