"""_build.py — thin helpers over the MjSpec authoring API used by the proxy blocks.

v1 blocks are PROXY geometry (boxes/cylinders/spheres parameterised by real numbers
pulled from the spokes), not the vendor meshes — enough to compose, collide, and
check reach/stability. Swapping a proxy for the spoke's real STL is future work.
"""
from __future__ import annotations

import mujoco

GEOM = mujoco.mjtGeom
JNT = mujoco.mjtJoint


def _set(obj, **kw):
    for k, v in kw.items():
        setattr(obj, k, list(v) if isinstance(v, (tuple, list)) else v)


def box(body, half, pos=(0, 0, 0), rgba=(0.55, 0.57, 0.62, 1), mass=None,
        quat=(1, 0, 0, 0), name=None, collide=True):
    g = body.add_geom()
    _set(g, type=GEOM.mjGEOM_BOX, size=list(half), pos=list(pos), quat=list(quat), rgba=list(rgba))
    if name is not None:
        g.name = name
    if mass is not None:
        g.mass = float(mass)
    if not collide:                       # visual/mass-only scaffolding (no contacts)
        g.contype = 0
        g.conaffinity = 0
    return g


def cyl(body, r, halfh, pos=(0, 0, 0), rgba=(0.55, 0.57, 0.62, 1), mass=None,
        quat=(1, 0, 0, 0), name=None):
    g = body.add_geom()
    _set(g, type=GEOM.mjGEOM_CYLINDER, size=[r, halfh, 0], pos=list(pos), quat=list(quat), rgba=list(rgba))
    if name is not None:
        g.name = name
    if mass is not None:
        g.mass = float(mass)
    return g


def sphere(body, r, pos=(0, 0, 0), rgba=(0.2, 0.2, 0.2, 1), mass=None, name=None):
    g = body.add_geom()
    _set(g, type=GEOM.mjGEOM_SPHERE, size=[r, 0, 0], pos=list(pos), rgba=list(rgba))
    if name is not None:
        g.name = name
    if mass is not None:
        g.mass = float(mass)
    return g


def site(body, name, pos=(0, 0, 0), size=0.008, rgba=(1.0, 0.85, 0.1, 1)):
    s = body.add_site()
    _set(s, name=name, pos=list(pos), size=[size, size, size], rgba=list(rgba))
    return s


def slide(body, name, axis, rng=None):
    j = body.add_joint()
    _set(j, name=name, type=JNT.mjJNT_SLIDE, axis=list(axis))
    if rng is not None:
        j.range = list(rng)
        j.limited = 1
    return j


def hinge(body, name, axis, rng=None):
    j = body.add_joint()
    _set(j, name=name, type=JNT.mjJNT_HINGE, axis=list(axis))
    if rng is not None:
        j.range = list(rng)
        j.limited = 1
    return j
