"""mjutil.py — small MuJoCo name/id helpers shared by controllers, compose, evaluate.

After a block is attached with a namespace `prefix` (e.g. "base_"), its elements are
renamed `prefix + local`. Controllers bind to the compiled model by resolving those
qualified names. These helpers keep that resolution in one place.
"""
from __future__ import annotations

import mujoco
import numpy as np

_OBJ = {
    "body": mujoco.mjtObj.mjOBJ_BODY,
    "joint": mujoco.mjtObj.mjOBJ_JOINT,
    "site": mujoco.mjtObj.mjOBJ_SITE,
    "geom": mujoco.mjtObj.mjOBJ_GEOM,
    "actuator": mujoco.mjtObj.mjOBJ_ACTUATOR,
}


def mid(model, objkind: str, name: str) -> int:
    """id of a named object, or a clear error naming what was missing."""
    i = mujoco.mj_name2id(model, _OBJ[objkind], name)
    if i < 0:
        raise KeyError(f"no {objkind} named {name!r} in composed model")
    return i


def joint_qadr(model, jname: str) -> int:
    """qpos address of a scalar (hinge/slide) joint."""
    return model.jnt_qposadr[mid(model, "joint", jname)]


def set_joint(model, data, jname: str, value: float) -> None:
    data.qpos[joint_qadr(model, jname)] = value


def site_world(model, data, sname: str) -> np.ndarray:
    """World position (3,) of a site (requires a prior mj_forward/mj_kinematics)."""
    return data.site_xpos[mid(model, "site", sname)].copy()


def body_world(model, data, bname: str) -> np.ndarray:
    return data.xpos[mid(model, "body", bname)].copy()
