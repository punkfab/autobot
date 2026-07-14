"""fixed_base — a static bolted-down pedestal (the no-locomotion base option).

Not composed from a locomotion spoke: this is the null base. It cannot drive, but
it also cannot tip (it's anchored), and it carries no wheel servos — so it's lighter
and cheaper. For a task always at the SAME spot, the search may legitimately decide
"bolt the arm down here" beats hauling a mobile base around. Its placement (px, py)
is tunable, so the search positions the pedestal to put the shelf in reach.
"""
from __future__ import annotations

import mujoco

from ..registry import BlockBuild, MateFrame, Provenance
from . import _build as B

SLOT = "base"
KIND = "fixed"
PARAM_SPACE = {"height": (0.05, 0.6), "footprint": (0.12, 0.4),
               "px": (-0.2, 0.9), "py": (-0.5, 0.5)}
DEFAULTS = {"height": 0.3, "footprint": 0.2, "px": 0.2, "py": 0.0}


class FixedBaseController:
    slot = "base"
    can_move = False
    anchored = True     # bolted to the floor -> the tip-stability gate doesn't apply

    def __init__(self, px, py, footprint):
        self.px, self.py, self.fp = px, py, footprint

    def drive_to(self, data, x, y, yaw):
        pass  # immovable; the arm base is fixed at (px, py, height)

    def wheel_speeds(self, vx, vy, wz):
        return None

    def max_traverse_speed(self):
        return 0.0

    @property
    def park_pose(self):
        return (self.px, self.py, 0.0)

    def support_points(self, x, y, yaw):
        h = self.fp / 2
        return [(self.px - h, self.py - h), (self.px + h, self.py - h),
                (self.px + h, self.py + h), (self.px - h, self.py + h)]


def build(params: dict) -> BlockBuild:
    height = float(params.get("height", DEFAULTS["height"]))
    footprint = float(params.get("footprint", DEFAULTS["footprint"]))
    px = float(params.get("px", DEFAULTS["px"]))
    py = float(params.get("py", DEFAULTS["py"]))
    mass = 0.3 + 1.5 * height

    spec = mujoco.MjSpec()
    ped = spec.worldbody.add_body()
    ped.name = "pedestal"
    # foot + post, offset to (px, py); no joints -> fixed to whatever it attaches to
    B.box(ped, half=(footprint / 2, footprint / 2, 0.01), pos=(px, py, 0.01),
          rgba=(0.4, 0.4, 0.45, 1), mass=mass * 0.4, name="foot")
    B.box(ped, half=(0.03, 0.03, height / 2), pos=(px, py, height / 2),
          rgba=(0.5, 0.5, 0.55, 1), mass=mass * 0.6, name="post")
    B.site(ped, "mount", pos=(px, py, height))

    def make_controller(model, data, prefix):
        return FixedBaseController(px, py, footprint)

    return BlockBuild(
        kind=KIND, slot=SLOT, spec=spec, root_body="pedestal",
        tip=MateFrame(body="pedestal", pos=(px, py, height)),
        make_controller=make_controller, mass=mass, cost=0.0,
        limits={"height": height, "footprint": footprint},
        provenance=Provenance("(none)", "", "null base: static bolted pedestal"),
    )
