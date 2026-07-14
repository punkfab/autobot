"""omni3_base — the 3-omni-wheel holonomic tripod base (composed by reference).

Design authority: ../robot-locomotion (omni_kinematics.py). This block imports the
spoke's OmniGeometry + body_to_wheels so the base autobot sizes and the robot Dan
drives can't drift. v1 fidelity: the base moves KINEMATICALLY (a slide-x/slide-y/
hinge-z joint triple driven by the composed twist controller); wheel-ground rolling
contact is not simulated (tip-stability is an analytic gate in evaluate.py). The
wheel-speed feasibility of a commanded traverse still goes through the spoke's real
inverse kinematics.

Tunable: base_r (wheel-contact radius = the yaw moment arm AND the support-triangle
radius) and deck_h. Bigger base_r buys tip stability under a forward reach, at the
cost of mass — exactly the tradeoff the search should chew on.
"""
from __future__ import annotations

import math

import mujoco

from .. import cells
from ..mjutil import joint_qadr, mid
from ..registry import BlockBuild, MateFrame, Provenance
from . import _build as B

SLOT = "base"
KIND = "omni3"
PARAM_SPACE = {"base_r": (0.073, 0.30), "deck_h": (0.03, 0.06)}
DEFAULTS = {"base_r": 0.12, "deck_h": 0.04}

WHEEL_R = 0.035  # Ø70 omni wheel effective radius (robot-locomotion parts/_omni.py R_EFF)
_AZ = (0.0, 120.0, 240.0)


class OmniBaseController:
    """Analytic holonomic base: kinematic drive_to + the spoke's twist->wheel IK."""
    slot = "base"
    can_move = True
    anchored = False

    def __init__(self, model, prefix, ok_mod, base_r):
        self.ok = ok_mod
        self.base_r = base_r
        self.geo = ok_mod.OmniGeometry(base_r_mm=base_r * 1000.0, wheel_r_mm=WHEEL_R * 1000.0)
        self.max_wheel_rad_s = 4000.0 * 2 * math.pi / ok_mod.RESOLUTION  # STS3215 @ max_raw
        self._qx = joint_qadr(model, prefix + "jx")
        self._qy = joint_qadr(model, prefix + "jy")
        self._qyaw = joint_qadr(model, prefix + "jyaw")

    def drive_to(self, data, x, y, yaw):
        data.qpos[self._qx] = x
        data.qpos[self._qy] = y
        data.qpos[self._qyaw] = yaw

    def wheel_speeds(self, vx, vy, wz):
        """Body twist -> (w0,w1,w2) wheel angular speeds (rad/s), via the spoke's IK."""
        return self.ok.body_to_wheels(self.geo, vx, vy, wz)

    def max_traverse_speed(self):
        """Fastest straight-line body speed before any wheel saturates (m/s)."""
        # translation: rim speed magnitude <= base_r-free; wheel rim speed = |v| for the
        # driven wheel, so v_max = max_wheel_rad_s * wheel_r.
        return self.max_wheel_rad_s * self.geo.wheel_r

    def support_points(self, x, y, yaw):
        """The 3 wheel-contact points on the ground (world xy) at a park pose."""
        return [(x + self.base_r * math.cos(math.radians(a) + yaw),
                 y + self.base_r * math.sin(math.radians(a) + yaw)) for a in _AZ]


def build(params: dict) -> BlockBuild:
    base_r = float(params.get("base_r", DEFAULTS["base_r"]))
    deck_h = float(params.get("deck_h", DEFAULTS["deck_h"]))
    ok = cells.import_omni_kinematics()

    mass = 0.6 + 4.0 * base_r          # kg — heavier plate for a wider base
    deck_top = WHEEL_R + deck_h

    spec = mujoco.MjSpec()
    chassis = spec.worldbody.add_body()
    chassis.name = "chassis"
    # kinematic holonomic DOFs (world-plane): x, y, yaw
    B.slide(chassis, "jx", [1, 0, 0])
    B.slide(chassis, "jy", [0, 1, 0])
    B.hinge(chassis, "jyaw", [0, 0, 1])
    # deck (most of the mass) + 3 wheels at 120deg (wheel 0 forward, +x)
    B.cyl(chassis, r=base_r + 0.02, halfh=deck_h / 2, pos=(0, 0, WHEEL_R + deck_h / 2),
          rgba=(0.30, 0.45, 0.70, 1), mass=mass - 0.09, name="deck")
    for i, a in enumerate(_AZ):
        px, py = base_r * math.cos(math.radians(a)), base_r * math.sin(math.radians(a))
        B.sphere(chassis, r=WHEEL_R, pos=(px, py, WHEEL_R), rgba=(0.1, 0.1, 0.1, 1),
                 mass=0.03, name=f"wheel{i}")
    B.site(chassis, "mount", pos=(0, 0, deck_top))

    def make_controller(model, data, prefix):
        return OmniBaseController(model, prefix, ok, base_r)

    return BlockBuild(
        kind=KIND, slot=SLOT, spec=spec, root_body="chassis",
        tip=MateFrame(body="chassis", pos=(0.0, 0.0, deck_top)),
        make_controller=make_controller, mass=mass, cost=3.0,  # 3 wheel servos
        limits={"base_r": base_r, "max_wheel_rad_s": 4000.0 * 2 * math.pi / ok.RESOLUTION},
        provenance=Provenance("robot-locomotion", "bridge/omni_kinematics.py",
                              "OmniGeometry + body_to_wheels (holonomic tripod)"),
    )
