"""cells.py — resolve the sibling spokes composed BY REFERENCE (see cells.yaml).

autobot imports each spoke's OWN source (the spoke stays the single source of
truth) rather than vendoring copies. This module locates those siblings, checks
they're actually cloned, and hands back the pieces autobot needs:

    - the holonomic-base kinematics module (robot-locomotion/bridge/omni_kinematics.py)
    - the SO-101 arm MJCF path (so101-lab/urdf/so101_new_calib.xml)

Default locations are relative to this repo; override any with an env var, e.g.
    AUTOBOT_ROBOT_LOCOMOTION=/abs/path/to/robot-locomotion
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType

# repo root = .../autobot  (this file is autobot/autobot/cells.py)
REPO_ROOT = Path(__file__).resolve().parents[1]

# spoke -> (env override var, default path relative to REPO_ROOT)
_SPOKES = {
    "robot-locomotion": ("AUTOBOT_ROBOT_LOCOMOTION", "../robot-locomotion"),
    "robot-actuators": ("AUTOBOT_ROBOT_ACTUATORS", "../../dnewcome/robot-actuators"),
    "robot-effectors": ("AUTOBOT_ROBOT_EFFECTORS", "../../dnewcome/robot-effectors"),
    "so101-lab": ("AUTOBOT_SO101_LAB", "../../dnewcome/so101-lab"),
}


class CellMissing(RuntimeError):
    """A composed-by-reference spoke isn't where we expected it."""


def spoke_path(name: str, *, required: bool = True) -> Path:
    """Absolute path to a sibling spoke. Env var wins; else the cells.yaml default."""
    if name not in _SPOKES:
        raise KeyError(f"unknown spoke {name!r}; known: {sorted(_SPOKES)}")
    env_var, default = _SPOKES[name]
    raw = os.environ.get(env_var) or str(REPO_ROOT / default)
    path = Path(raw).resolve()
    if required and not path.is_dir():
        raise CellMissing(
            f"spoke {name!r} not found at {path}. Clone it beside autobot (see "
            f"cells.yaml) or set {env_var}=/abs/path."
        )
    return path


def import_omni_kinematics() -> ModuleType:
    """The holonomic-base kinematics from robot-locomotion (numpy-only, no hardware).

    Imported by reference so the base autobot sizes and the robot Dan drives can
    never drift — the same OmniGeometry / body_to_wheels the spoke ships.
    """
    bridge = spoke_path("robot-locomotion") / "bridge"
    if not (bridge / "omni_kinematics.py").exists():
        raise CellMissing(f"omni_kinematics.py not found under {bridge}")
    if str(bridge) not in sys.path:
        sys.path.insert(0, str(bridge))
    return importlib.import_module("omni_kinematics")


def so101_mjcf_path() -> Path:
    """Path to the SO-101 arm MuJoCo model (ships named mate sites baseframe/gripperframe)."""
    mjcf = spoke_path("so101-lab") / "urdf" / "so101_new_calib.xml"
    if not mjcf.exists():
        raise CellMissing(
            f"SO-101 MJCF not found at {mjcf}. In the so101-lab spoke run ./fetch_urdf.sh."
        )
    return mjcf


def status() -> dict[str, str]:
    """Quick which-spokes-are-present report (used by the check gate's preamble)."""
    out = {}
    for name in _SPOKES:
        try:
            out[name] = str(spoke_path(name))
        except CellMissing as e:
            out[name] = f"MISSING ({e})"
    return out
