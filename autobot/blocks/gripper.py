"""gripper — the end effector (composed by reference from robot-effectors).

Design authority: ../../dnewcome/robot-effectors. The SO-101 already carries a jaw,
so v1 models the effector as a light adapter + a `grasp` site: the point the payload
hangs from (used by the tip-stability gate) and the tool tip. Real effector geometry
(rack-pinion / spirobs cable jaws) swaps in later; grasp force is a future upgrade to
the pluggable evaluator (the contact-regulation regime), not part of the v1 kinematic
gate.
"""
from __future__ import annotations

import mujoco

from ..registry import BlockBuild, MateFrame, Provenance
from . import _build as B

SLOT = "effector"
KIND = "gripper"
PARAM_SPACE: dict = {}
DEFAULTS: dict = {}

GRASP_OFFSET = 0.02   # metres past the mount along the tool axis
GRASP_SITE = "grasp"  # the payload attach point (resolve as <eff-prefix>grasp)


class GripperController:
    slot = "effector"

    def __init__(self, mass):
        self.mass = mass
        self.grasp_site = GRASP_SITE

    def grasp(self):
        pass  # v1: grasp is assumed successful (kinematic); force regulation is future work


def build(params: dict) -> BlockBuild:
    mass = 0.15

    spec = mujoco.MjSpec()
    adapter = spec.worldbody.add_body()
    adapter.name = "adapter"
    B.box(adapter, half=(0.012, 0.012, GRASP_OFFSET / 2), pos=(0, 0, GRASP_OFFSET / 2),
          rgba=(0.2, 0.6, 0.3, 1), mass=mass, name="pad")
    B.site(adapter, GRASP_SITE, pos=(0, 0, GRASP_OFFSET), rgba=(0.1, 1.0, 0.2, 1))

    def make_controller(model, data, prefix):
        return GripperController(mass)

    return BlockBuild(
        kind=KIND, slot=SLOT, spec=spec, root_body="adapter",
        tip=MateFrame(body="adapter", pos=(0.0, 0.0, GRASP_OFFSET)),
        make_controller=make_controller, mass=mass, cost=1.0,
        limits={"grasp_site": GRASP_SITE},
        provenance=Provenance("robot-effectors", "effectors/", "end-effector / grasp point"),
    )
