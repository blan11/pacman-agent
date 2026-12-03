"""The strategist's input and output: a fixed feature schema, its normalisation, the role assignments.

Input. The source is `TeamView.features()` (40 numbers, `ctflab.agents.skills.coordination`); `SOURCE` names
them in order. A model never reads the source directly: it reads the columns of a `Schema`, each a source
number clipped to `[-cap, cap]` and divided by a constant `scale`. The constants are part of the schema, not
fitted to data, so a model trained on one data set reads another the same way. A source number may feed
several columns (the moves left appear at two resolutions).

Output. One of four assignments of the two teammates (ordered by agent index) to RAID or DEFEND. Which of
them a model may choose is a mask; the masked choice is made by `ctflab.learning.mlp.masked_argmax`.

A schema is identified by its `digest`. Exported weights carry the digest they were trained with and are
refused under any other.
"""

from __future__ import annotations

import hashlib
import json
from typing import List, NamedTuple, Optional, Sequence, Tuple

SOURCE: Tuple[str, ...] = (
    "score",
    "moves_left",
    "food_to_eat",
    "food_to_defend",
    "win_threshold",
    "emergency",
    "profile_invaded",
    "profile_double",
    "profile_raid_depth",
    "profile_deposit",
    "profile_trusted",
    "held",
    *(
        f"mate{k}_{name}"
        for k in (0, 1)
        for name in (
            "at_home",
            "carrying",
            "scared",
            "home_moves",
            "returned",
            "moves_to_enemy0",
            "moves_to_enemy1",
            "defending",
        )
    ),
    *(
        f"enemy{k}_{name}"
        for k in (0, 1)
        for name in ("invading", "carrying", "returned", "seen", "depth", "scared")
    ),
)

# --- output: role assignments ---------------------------------------------------------------------

BOTH_RAID = 0
FIRST_DEFENDS = 1
SECOND_DEFENDS = 2
BOTH_DEFEND = 3
ASSIGNMENTS: Tuple[Tuple[bool, bool], ...] = (  # (first mate defends, second mate defends)
    (False, False),
    (True, False),
    (False, True),
    (True, True),
)
ASSIGNMENT_NAMES: Tuple[str, ...] = ("both_raid", "first_defends", "second_defends", "both_defend")
Mask = Tuple[bool, ...]
ALL_LEGAL: Mask = (True, True, True, True)
ONE_DEFENDER: Mask = (True, True, True, False)  # at most one defender (what T1 ever does)


def assignment_index(first_defends: bool, second_defends: bool) -> int:
    return int(first_defends) + 2 * int(second_defends)


def current_assignment(source: Sequence[float]) -> int:
    """The assignment in force, read from the source features."""
    return assignment_index(source[_MATE0_DEFENDING] > 0.5, source[_MATE1_DEFENDING] > 0.5)


# --- input: columns -------------------------------------------------------------------------------


class Column(NamedTuple):
    name: str
    source: int  # index into the source features
    scale: float
    cap: Optional[float] = None  # clip to [-cap, cap] before scaling


class Schema(NamedTuple):
    name: str
    columns: Tuple[Column, ...]

    @property
    def size(self) -> int:
        return len(self.columns)

    def normalise(self, source: Sequence[float]) -> List[float]:
        if len(source) != len(SOURCE):
            raise ValueError(f"expected {len(SOURCE)} source features, got {len(source)}")
        out = []
        for _, index, scale, cap in self.columns:
            value = source[index]
            if cap is not None:
                value = cap if value > cap else -cap if value < -cap else value
            out.append(value / scale)
        return out

    def digest(self) -> str:
        """Fingerprint of everything that changes what a model sees."""
        text = json.dumps([list(SOURCE), self.name, [list(c) for c in self.columns]], separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


_MATE0_DEFENDING = SOURCE.index("mate0_defending")
_MATE1_DEFENDING = SOURCE.index("mate1_defending")

_SCALES = {  # per source-name suffix: (scale, cap)
    "score": (5.0, 20.0),
    "moves_left": (300.0, None),
    "food_to_eat": (20.0, None),
    "food_to_defend": (20.0, None),
    "win_threshold": (20.0, None),
    "profile_raid_depth": (20.0, 60.0),
    "profile_deposit": (5.0, 20.0),
    "held": (25.0, 50.0),
    "carrying": (5.0, 20.0),
    "scared": (10.0, 40.0),
    "home_moves": (20.0, 80.0),
    "returned": (10.0, None),
    "moves_to_enemy0": (20.0, 80.0),
    "moves_to_enemy1": (20.0, 80.0),
    "depth": (20.0, 80.0),
}


def _column(index: int, name: str) -> Column:
    for suffix, (scale, cap) in _SCALES.items():
        if name == suffix or name.endswith("_" + suffix):
            return Column(name, index, scale, cap)
    return Column(name, index, 1.0)  # flags and shares are already in [0, 1]


STRATEGIST_V1 = Schema(
    "strategist-v1",
    (
        *(_column(index, name) for index, name in enumerate(SOURCE)),
        # the last moves of the game at a finer resolution (a lead is protected in the closing moves)
        Column("moves_left_closing", SOURCE.index("moves_left"), 40.0, 80.0),
    ),
)

SCHEMAS = {schema.name: schema for schema in (STRATEGIST_V1,)}


def get_schema(name: str) -> Schema:
    try:
        return SCHEMAS[name]
    except KeyError:
        raise ValueError(f"unknown feature schema {name!r}; available: {sorted(SCHEMAS)}") from None
