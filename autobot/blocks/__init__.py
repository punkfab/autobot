"""Built-in blocks — the menu autobot searches over.

Each module is a block: it declares SLOT/KIND/PARAM_SPACE/DEFAULTS and a build()
that emits a MuJoCo sub-model (MjSpec) plus an analytic controller, following the
contract in autobot/registry.py. Every block is composed BY REFERENCE from a spoke
(see cells.yaml); the block here is a thin adapter, not a fork of the design.
"""
