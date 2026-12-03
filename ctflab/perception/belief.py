"""Tracker-independent view of where one opponent might be, with decision helpers."""

from __future__ import annotations

import math
from typing import Dict, Protocol

from ctflab.core.observation import Observation
from ctflab.core.types import Position
from ctflab.maps.graph import UNREACHABLE, MazeGraph

# Intercept point search is limited to the most likely cells: bounds the cost to 24 x support distance
# lookups (beliefs measured up to 83 cells, B-25); the medoid is almost always among them.
_MEDOID_CANDIDATES = 24


class EnemyBelief:
    """Probability distribution over cells for one opponent (immutable after construction)."""

    __slots__ = ("_probs", "index", "observed", "resets")

    def __init__(self, index: int, probs: Dict[Position, float], observed: bool, resets: int = 0) -> None:
        if not probs:
            raise ValueError("a belief needs at least one possible cell")
        self.index = index
        self._probs = probs
        self.observed = observed  # exact position seen this turn
        self.resets = resets  # times the tracker fell back after contradictory evidence

    @property
    def probabilities(self) -> Dict[Position, float]:
        return dict(self._probs)

    def probability(self, cell: Position) -> float:
        return self._probs.get(cell, 0.0)

    @property
    def support_size(self) -> int:
        return len(self._probs)

    def mode(self) -> Position:
        """Most likely cell (ties broken by position for determinism)."""
        return max(self._probs.items(), key=lambda item: (item[1], item[0]))[0]

    def entropy(self) -> float:
        return -sum(p * math.log(p) for p in self._probs.values() if p > 0)

    def is_uncertain(self, max_support: int = 40) -> bool:
        """Heuristic flag for policies: fall back to worst-case reasoning when True.

        Default 40 cells: about half the largest support seen in the benchmark (B-25); tune per policy.
        """
        return not self.observed and self.support_size > max_support

    def danger_probability(self, graph: MazeGraph, cell: Position, radius: int) -> float:
        """P(opponent within `radius` maze moves of `cell`)."""
        row = graph.distances_from(cell)
        index = graph.index
        return min(1.0, sum(p for c, p in self._probs.items() if row[index[c]] <= radius))

    def nearest_possible_distance(self, graph: MazeGraph, cell: Position) -> int:
        """Worst case (closest) distance over every possible cell: the conservative fallback."""
        row = graph.distances_from(cell)
        index = graph.index
        return min((row[index[c]] for c in self._probs), default=UNREACHABLE)

    def expected_distance(self, graph: MazeGraph, cell: Position) -> float:
        row = graph.distances_from(cell)
        index = graph.index
        return sum(p * row[index[c]] for c, p in self._probs.items())

    def intercept_point(self, graph: MazeGraph) -> Position:
        """Cell minimising the expected maze distance to the opponent (belief medoid)."""
        likely = sorted(self._probs.items(), key=lambda item: (-item[1], item[0]))[:_MEDOID_CANDIDATES]
        return min((c for c, _ in likely), key=lambda c: (self.expected_distance(graph, c), c))


class OpponentTracker(Protocol):
    def update(self, observation: Observation) -> None:
        """Fold in one observation; call once per own turn, in game order."""

    def belief(self, enemy_index: int) -> EnemyBelief:
        """Current belief about one opponent."""
