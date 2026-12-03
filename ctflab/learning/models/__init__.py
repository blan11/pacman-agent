"""Exported models: generated Python modules of literal weights (`scripts/imitation.py export`).

A model becomes loadable by name when its module is listed in `MODELS` (one line, added by hand: nothing
in contest code imports by a computed name).
"""

from __future__ import annotations

from types import ModuleType
from typing import Dict

from ctflab.learning.models import t1_dagger_v1, t1_imitation_v1

MODELS: Dict[str, ModuleType] = {"t1_imitation_v1": t1_imitation_v1, "t1_dagger_v1": t1_dagger_v1}
