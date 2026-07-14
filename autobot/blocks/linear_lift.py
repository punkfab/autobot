"""linear_lift — a vertical prismatic stage: the body stack's z-reach axis.

Design authority: ../../dnewcome/robot-actuators/linear. Horizontal reach can borrow
from the mobile base, but vertical reach has no base solution — it must live in the
body. This block gives the stack an optional lift so a short arm can still place at a
tall shelf. v1 is a prismatic proxy parameterised by `stroke`; the real leadscrew/
rail geometry lands when the proxy is swapped for the spoke's model.
"""
from __future__ import annotations

import mujoco

from ..mjutil import joint_qadr
from ..registry import BlockBuild, MateFrame, Provenance
from . import _build as B

SLOT = "lift"
KIND = "linear"
PARAM_SPACE = {"stroke": (0.05, 0.5)}
DEFAULTS = {"stroke": 0.2}

_PLATE = 0.02  # carriage plate thickness


class LiftController:
    slot = "lift"

    def __init__(self, model, prefix, stroke):
        self.stroke = stroke
        self._q = joint_qadr(model, prefix + "lift")

    def set_height(self, data, disp):
        """Raise the carriage by `disp` metres, clamped to the stroke. Returns achieved."""
        disp = max(0.0, min(self.stroke, float(disp)))
        data.qpos[self._q] = disp
        return disp


def build(params: dict) -> BlockBuild:
    stroke = float(params.get("stroke", DEFAULTS["stroke"]))
    mass = 0.3 + 1.2 * stroke
    rail_h = stroke + 0.06

    spec = mujoco.MjSpec()
    rail = spec.worldbody.add_body()
    rail.name = "rail"
    # two guide rails — v1 PROXY: non-colliding scaffolding (mass + stroke are real, but
    # the exact rail-vs-arm interference is below proxy fidelity; real rails clear the
    # arm swing). Swap for the robot-actuators/linear geometry to model it for real.
    for sx in (-0.03, 0.03):
        B.box(rail, half=(0.008, 0.02, rail_h / 2), pos=(sx, 0, rail_h / 2),
              rgba=(0.45, 0.45, 0.5, 1), mass=(mass * 0.6) / 2, name=None, collide=False)
    carriage = rail.add_body()
    carriage.name = "carriage"
    B.slide(carriage, "lift", [0, 0, 1], rng=(0.0, stroke))
    B.box(carriage, half=(0.045, 0.03, _PLATE / 2), pos=(0, 0, _PLATE / 2 + 0.02),
          rgba=(0.6, 0.55, 0.3, 1), mass=mass * 0.4, name="plate", collide=False)
    B.site(carriage, "mount", pos=(0, 0, _PLATE + 0.02))

    def make_controller(model, data, prefix):
        return LiftController(model, prefix, stroke)

    return BlockBuild(
        kind=KIND, slot=SLOT, spec=spec, root_body="rail",
        tip=MateFrame(body="carriage", pos=(0.0, 0.0, _PLATE + 0.02)),
        make_controller=make_controller, mass=mass, cost=1.0,  # 1 actuator
        limits={"stroke": stroke},
        provenance=Provenance("robot-actuators", "linear/actuator.py", "vertical prismatic lift"),
    )
