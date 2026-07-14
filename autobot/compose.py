"""compose.py — assemble a Candidate into ONE MuJoCo machine + its controller.

This is the block-composition contract made concrete. Each block is a sub-model with
a mount (its root origin) and a tip (a MateFrame). The composer stacks them with
`frame.attach_body(root, prefix=…)` — MuJoCo's analogue of featuretree's attach() —
so ANY block sits on ANY other without per-pairing glue. Then it binds each block's
analytic controller to the compiled model and wraps them in a MachineController that
knows the place-at-height plan: park the base → raise the lift → IK the arm → place.

Stack order (bottom → top): world → base → [lift] → arm → effector.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco

from .registry import Registry, default_registry
from .spec import Candidate, Task

PREFIX = {"base": "base_", "lift": "lift_", "arm": "arm_", "effector": "eff_"}


# ----------------------------------------------------------------------------- results


@dataclass
class Plan:
    """The place-at-height motion plan the MachineController computed for a task."""
    park: tuple            # (x, y, yaw) the base parks at
    lift_disp: float       # metres the lift raises
    target: tuple          # world EE goal
    base_travel: float     # metres the base drives from home to park
    arm_base_z: float      # world height of the arm mount after lift


@dataclass
class ComposedMachine:
    candidate: Candidate
    model: object                      # mujoco.MjModel
    data: object                       # mujoco.MjData
    builds: dict                       # slot -> BlockBuild
    controllers: dict                  # slot -> bound controller
    machine: "MachineController"
    floor_gid: int
    shelf_gids: tuple = ()
    total_mass: float = 0.0
    total_cost: float = 0.0
    spec: object = None                # the assembled mujoco.MjSpec (for MJCF export)


# -------------------------------------------------------------------------- controller


class MachineController:
    """Chains the per-block analytic controllers into one place-at-height plan."""

    def __init__(self, model, data, controllers: dict, builds: dict):
        self.model = model
        self.data = data
        self.base = controllers["base"]
        self.lift = controllers.get("lift")
        self.arm = controllers["arm"]
        self.eff = controllers["effector"]
        self.builds = builds

    def base_tip_z(self) -> float:
        """World height of the base's mounting surface (its tip z; base doesn't move in z)."""
        return float(self.builds["base"].tip.pos[2])

    def plan_for(self, target, from_xy=(0.0, 0.0)) -> Plan:
        """Plan the base park + lift for one world EE `target`, coming from `from_xy`
        (the previous park, so multi-shelf base travel is the sum of hops)."""
        base_z = self.base_tip_z()
        stroke = self.lift.stroke if self.lift is not None else 0.0
        R = float(self.builds["arm"].limits.get("reach", 0.42))

        # use the lift to put the arm mount ~0.10 m below the target, so the arm reaches
        # mostly horizontally (its strongest direction) rather than straight up.
        ideal_arm_base_z = target[2] - 0.10
        lift_disp = max(0.0, min(stroke, ideal_arm_base_z - base_z)) if self.lift else 0.0
        arm_base_z = base_z + lift_disp
        dz = target[2] - arm_base_z
        dxy_budget = math.sqrt(max(R * R - dz * dz, 1e-4))   # horizontal reach left after dz

        if getattr(self.base, "can_move", False):
            sx, sy = target[0], target[1]
            # approach the shelf along the ray from the previous park toward it
            dx, dy = sx - from_xy[0], sy - from_xy[1]
            dist0 = math.hypot(dx, dy)
            hx, hy = (dx / dist0, dy / dist0) if dist0 > 1e-6 else (1.0, 0.0)
            standoff = max(0.0, min(0.75 * dxy_budget, math.hypot(sx, sy)))
            park_x, park_y = sx - standoff * hx, sy - standoff * hy
            yaw = math.atan2(sy - park_y, sx - park_x)     # face the shelf
            park = (park_x, park_y, yaw)
            base_travel = math.hypot(park_x - from_xy[0], park_y - from_xy[1])
        else:
            px, py, _ = self.base.park_pose            # fixed pedestal: park is forced
            park = (px, py, 0.0)
            base_travel = 0.0

        return Plan(park=park, lift_disp=lift_disp, target=target,
                    base_travel=base_travel, arm_base_z=arm_base_z)

    def apply(self, plan: Plan, ik_tol_mm: float = 5.0):
        """Drive base, raise lift, IK the arm to the target. Returns (err_mm, reached)."""
        self.base.drive_to(self.data, *plan.park)
        if self.lift is not None:
            self.lift.set_height(self.data, plan.lift_disp)
        self.arm.home(self.data)
        return self.arm.solve_ik(self.model, self.data, plan.target, tol_mm=ik_tol_mm)


# ------------------------------------------------------------------------------ world


def _add_floor(world) -> int:
    g = world.worldbody.add_geom()
    g.type = mujoco.mjtGeom.mjGEOM_PLANE
    g.size = [0, 0, 0.05]
    g.rgba = [0.3, 0.3, 0.32, 1]
    g.name = "floor"
    return 0  # resolved to id after compile


def _add_shelves(world, task: Task) -> list[str]:
    """One post+plate per shelf; returns the geom names (for collision exclusion)."""
    names = []
    for i, (x, y, h) in enumerate(task.shelves()):
        body = world.worldbody.add_body()
        body.name = f"shelf{i}"
        post = body.add_geom()
        post.type = mujoco.mjtGeom.mjGEOM_BOX
        post.size = [0.03, 0.03, h / 2]
        post.pos = [x, y, h / 2]
        post.rgba = [0.6, 0.4, 0.2, 1]
        post.name = f"shelf{i}_post"
        plate = body.add_geom()
        plate.type = mujoco.mjtGeom.mjGEOM_BOX
        plate.size = [0.08, 0.12, 0.008]
        plate.pos = [x, y, h - 0.008]
        plate.rgba = [0.7, 0.5, 0.25, 1]
        plate.name = f"shelf{i}_plate"
        names += [f"shelf{i}_post", f"shelf{i}_plate"]
    return names


# ---------------------------------------------------------------------------- compose


def compose(candidate: Candidate, task: Task, reg: Registry = None) -> ComposedMachine:
    reg = reg or default_registry()
    world = mujoco.MjSpec()
    world.option.gravity = [0, 0, -9.81]
    _add_floor(world)
    shelf_names = _add_shelves(world, task)

    builds: dict = {}
    parent = world.worldbody
    tip_pos, tip_quat = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)

    for slot, choice in candidate.slots():
        mod = reg.get(slot, choice.kind)
        bb = mod.build(choice.params)
        prefix = PREFIX[slot]
        frame = parent.add_frame()
        frame.pos = list(tip_pos)
        frame.quat = list(tip_quat)
        frame.attach_body(bb.spec.body(bb.root_body), prefix, "")
        builds[slot] = bb
        parent = world.body(prefix + bb.tip.body)
        tip_pos, tip_quat = bb.tip.pos, bb.tip.quat

    model = world.compile()
    data = mujoco.MjData(model)

    controllers = {slot: builds[slot].make_controller(model, data, PREFIX[slot])
                   for slot in builds}
    machine = MachineController(model, data, controllers, builds)

    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    shelf_gids = tuple(
        gid for gid in (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
                        for n in shelf_names)
        if gid >= 0)

    return ComposedMachine(
        candidate=candidate, model=model, data=data, builds=builds,
        controllers=controllers, machine=machine, floor_gid=floor_gid,
        shelf_gids=shelf_gids,
        total_mass=sum(b.mass for b in builds.values()),
        total_cost=sum(b.cost for b in builds.values()),
        spec=world,
    )
