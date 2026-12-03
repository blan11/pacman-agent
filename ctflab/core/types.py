"""Basic game vocabulary.

Action strings are identical to the engine's `contest.game.Directions` values, so
policies can return them without importing the engine.
"""

from __future__ import annotations

from typing import Tuple

Position = Tuple[int, int]
Action = str

NORTH: Action = "North"
SOUTH: Action = "South"
EAST: Action = "East"
WEST: Action = "West"
STOP: Action = "Stop"

ALL_ACTIONS: Tuple[Action, ...] = (NORTH, SOUTH, EAST, WEST, STOP)


def manhattan(a: Position, b: Position) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])
