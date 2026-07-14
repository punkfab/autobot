"""so101_arm — the SO-101 5-DOF arm (composed by reference from so101-lab).

Design authority: ../../dnewcome/so101-lab (urdf/so101_new_calib.xml). The arm ships
its own MuJoCo model with named mate sites (baseframe at the root origin = the mount;
gripperframe on the wrist = the tip/EE), so autobot attaches it directly and does IK
with MuJoCo's Jacobian — no placo / lerobot dependency for the search.

Control: position-only damped-least-squares IK on the 5 arm hinges (the gripper joint
is not an IK DOF). Position-only mirrors the spoke's own ik.py default: a 5-DOF arm
can't hold full tool orientation across a workspace, so position wins and the tool
tilts.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .. import cells
from ..mjutil import mid
from ..registry import BlockBuild, MateFrame, Provenance

SLOT = "arm"
KIND = "so101"
PARAM_SPACE: dict = {}      # v1: fixed geometry (link-length scaling is future work)
DEFAULTS: dict = {}

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
# a non-singular IK seed (radians), well inside the joint ranges
SEED = {"shoulder_pan": 0.0, "shoulder_lift": -0.6, "elbow_flex": 1.0,
        "wrist_flex": 0.6, "wrist_roll": 0.0}


class ArmIKController:
    slot = "arm"

    def __init__(self, model, prefix):
        self.model = model
        self.prefix = prefix
        self.site = mid(model, "site", prefix + "gripperframe")
        self.jids = [mid(model, "joint", prefix + j) for j in ARM_JOINTS]
        self.qadr = [model.jnt_qposadr[j] for j in self.jids]
        self.dofadr = [model.jnt_dofadr[j] for j in self.jids]
        self.ranges = [model.jnt_range[j].copy() for j in self.jids]

    def home(self, data):
        for j, a in zip(ARM_JOINTS, self.qadr):
            data.qpos[a] = SEED[j]

    def _clamp(self, data):
        for a, (lo, hi) in zip(self.qadr, self.ranges):
            data.qpos[a] = min(hi, max(lo, data.qpos[a]))

    def solve_ik(self, model, data, target, iters=140, tol_mm=5.0, step=0.6, damping=0.06):
        """Damped-least-squares IK toward world point `target` (3,). Writes the arm
        qpos in place. Returns (pos_err_mm, reached: bool). Non-arm qpos untouched.

        The inner loop runs only kinematics + comPos (what mj_jacSite needs) — NOT full
        mj_forward — so collision detection is paid once, at the end, by the caller/gate."""
        target = np.asarray(target, dtype=float)
        jacp = np.zeros((3, model.nv))
        err_mm = float("inf")
        for _ in range(iters):
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            cur = data.site_xpos[self.site]
            e = target - cur
            err_mm = float(np.linalg.norm(e) * 1000.0)
            if err_mm < tol_mm:
                break
            mujoco.mj_jacSite(model, data, jacp, None, self.site)
            J = jacp[:, self.dofadr]                      # 3 x 5
            dq = J.T @ np.linalg.solve(J @ J.T + (damping ** 2) * np.eye(3), e * step)
            for k, a in enumerate(self.qadr):
                data.qpos[a] += dq[k]
            self._clamp(data)
        mujoco.mj_forward(model, data)                    # final: refresh contacts for the gate
        cur = data.site_xpos[self.site]
        err_mm = float(np.linalg.norm(target - cur) * 1000.0)
        return err_mm, err_mm < tol_mm


def build(params: dict) -> BlockBuild:
    path = cells.so101_mjcf_path()
    probe = mujoco.MjModel.from_xml_path(str(path))
    sid = mid(probe, "site", "gripperframe")
    tip_body = mujoco.mj_id2name(probe, mujoco.mjtObj.mjOBJ_BODY, probe.site_bodyid[sid])
    tip_pos = tuple(float(x) for x in probe.site_pos[sid])
    tip_quat = tuple(float(x) for x in probe.site_quat[sid])
    arm_mass = float(np.sum(probe.body_mass))     # real link masses from the URDF

    spec = mujoco.MjSpec.from_file(str(path))

    def make_controller(model, data, prefix):
        return ArmIKController(model, prefix)

    return BlockBuild(
        kind=KIND, slot=SLOT, spec=spec, root_body="base",
        tip=MateFrame(body=tip_body, pos=tip_pos, quat=tip_quat),
        make_controller=make_controller, mass=arm_mass, cost=6.0,  # 5 arm + 1 gripper servo
        limits={"reach": 0.44, "n_dof": 5},
        provenance=Provenance("so101-lab", "urdf/so101_new_calib.xml",
                              "SO-101 5-DOF arm MJCF; baseframe mount, gripperframe tip"),
    )
