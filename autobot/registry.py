"""registry.py — the BLOCK MENU and the block-composition contract.

The bet autobot rests on: *any block stacks on any other without per-pairing glue.*
That works only if every block exposes the SAME interface. This file defines that
interface (`BlockBuild` + the `MateFrame` datum + the controller protocol) and the
`Registry` that lists which block KINDs can fill each SLOT.

A block is a small module under autobot/blocks/ that exposes:

    SLOT           : str            # "base" | "lift" | "arm" | "effector"
    KIND           : str            # unique id, e.g. "omni3"
    PARAM_SPACE    : dict           # name -> (lo, hi) continuous  |  [a, b, …] discrete
    DEFAULTS       : dict           # a valid point in that space
    build(params)  -> BlockBuild    # emit the sub-model + controller for these params

MATING CONVENTION (keeps composition glue-free):
  * a block's MOUNT is its root body ORIGIN — the point that lands on the parent's tip.
  * a block's TIP is a `MateFrame` (a body + local pose) where the NEXT block mounts.
  * the composer places each block's root at the parent's tip frame via
    `frame.attach_body(root, prefix=…)` and reads the new tip to continue the stack.

CONTROLLER PROTOCOL (analytic, v1 — bound to the compiled model by `prefix`):
  base     : .drive_to(data, x, y, yaw); .wheel_speeds(vx,vy,wz)->(w0,w1,w2); .geometry
  lift     : .set_height(data, z)->achieved_z; .stroke
  arm      : .solve_ik(model, data, xyz, ...)->(err_mm, reached); .home(data)
  effector : .grasp(); .mass
Each block's `make_controller(model, data, prefix)` returns such an object.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .spec import SLOT_ORDER


@dataclass(frozen=True)
class Provenance:
    """Where this block's design authority lives — the spoke it's composed from."""
    spoke: str                 # e.g. "robot-locomotion"
    source: str = ""           # file/dir within the spoke
    note: str = ""


@dataclass(frozen=True)
class MateFrame:
    """A datum for stacking: a body in a block's local frame + a pose on it.

    The next block up the stack mounts its root origin onto this pose. Positions in
    metres, quats (w,x,y,z). `body` is the LOCAL (un-prefixed) body name; the
    composer applies the block's namespace prefix when it resolves it.
    """
    body: str
    pos: tuple = (0.0, 0.0, 0.0)
    quat: tuple = (1.0, 0.0, 0.0, 0.0)


# A controller factory: bind to the compiled model, namespaced by `prefix`.
MakeController = Callable[["object", "object", str], object]


@dataclass
class BlockBuild:
    """Everything the composer + evaluator need from a block at chosen params."""
    kind: str
    slot: str
    spec: "object"                 # mujoco.MjSpec: the block's sub-model
    root_body: str                 # local name of the body to attach (mount = its origin)
    tip: MateFrame                 # where the next block mounts (None-ish for effector)
    make_controller: MakeController
    mass: float                    # kg — for fitness + tip-stability CoM
    cost: float = 0.0              # actuator/complexity $ proxy — for fitness
    limits: dict = field(default_factory=dict)  # e.g. wheel_max_rad_s, stroke, reach
    provenance: Provenance = None
    com_local: tuple = (0.0, 0.0, 0.0)  # block CoM in its own frame (for stability)


# ----------------------------------------------------------------------------- registry


class Registry:
    """The menu: which block KINDs can fill each SLOT. Blocks self-describe."""

    def __init__(self):
        # slot -> {kind -> block module}
        self._blocks: dict[str, dict[str, object]] = {s: {} for s in SLOT_ORDER}

    def register(self, module) -> None:
        slot = getattr(module, "SLOT")
        kind = getattr(module, "KIND")
        if slot not in self._blocks:
            raise ValueError(f"block {kind!r} has unknown slot {slot!r}")
        for req in ("PARAM_SPACE", "DEFAULTS", "build"):
            if not hasattr(module, req):
                raise ValueError(f"block {kind!r} missing required {req}")
        self._blocks[slot][kind] = module

    def kinds(self, slot: str) -> list[str]:
        return sorted(self._blocks[slot])

    def get(self, slot: str, kind: str):
        try:
            return self._blocks[slot][kind]
        except KeyError:
            raise KeyError(
                f"no block {kind!r} in slot {slot!r}; have {self.kinds(slot)}"
            )

    def menu(self) -> dict[str, list[str]]:
        return {slot: self.kinds(slot) for slot in SLOT_ORDER}


def default_registry() -> Registry:
    """Import the built-in blocks and register them. Lazy import avoids a cycle."""
    from .blocks import omni3_base, fixed_base, linear_lift, so101_arm, gripper
    reg = Registry()
    for mod in (omni3_base, fixed_base, linear_lift, so101_arm, gripper):
        reg.register(mod)
    return reg
