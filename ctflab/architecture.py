"""Machine-readable architecture rules.

Single source of truth for the layering table in docs/architecture/dependency-rules.md.
Read by tests/compliance and scripts/build_submission.py; never imported by game code.
Packages listed here may not exist yet: they are created only when a phase needs them.
"""

from __future__ import annotations

from typing import Dict, FrozenSet

# package -> ctflab packages it may import (besides itself)
ALLOWED_IMPORTS: Dict[str, FrozenSet[str]] = {
    "core": frozenset(),
    "maps": frozenset({"core"}),
    "perception": frozenset({"core", "maps"}),
    "tactics": frozenset({"core", "maps", "perception"}),
    "sim": frozenset({"core", "maps"}),
    "search": frozenset({"core", "maps", "sim"}),
    "learning": frozenset({"core", "maps", "perception", "tactics"}),
    "agents": frozenset({"core", "maps", "perception", "tactics", "sim", "search", "learning"}),
    "engine": frozenset({"core", "agents"}),
    "evaluation": frozenset({"core", "maps", "perception", "tactics", "engine", "agents"}),
    "training": frozenset({"core", "maps", "perception", "learning", "evaluation", "engine", "agents"}),
}

# Shipped in the public submission bundle: stdlib-only, Python 3.8 compatible.
COMPETITION_BOUND: FrozenSet[str] = frozenset(
    {"core", "maps", "perception", "tactics", "sim", "search", "learning", "agents", "engine"}
)

# The only packages allowed to import the official `contest` engine. `training` drives the engine's rule
# code step by step (ADR-0018, amended 2026-11-12); it is not competition-bound.
CONTEST_IMPORT_ALLOWED: FrozenSet[str] = frozenset({"engine", "evaluation", "training"})

# Top-level modules of ctflab that are not packages but belong to no layer.
UNLAYERED_MODULES: FrozenSet[str] = frozenset({"__init__", "architecture"})
