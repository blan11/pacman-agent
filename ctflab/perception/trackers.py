"""Two opponent trackers built on the same legitimate evidence.

Turn order (verified, docs/game/mechanics.md): plies advance one agent at a time in cyclic index order,
and `plies_left` decrements by one per ply. Between two observations we therefore know exactly which
agents moved, and how often, without assuming one move per opponent.

Evidence used by both: visible positions, our food/capsules eaten (pins the eater when unambiguous)
and certain deaths (an invader's carried food vanishes without a deposit; a scared timer resets early).
Use one tracker per team, updated on every own turn: between two team observations exactly one
opponent moves once, and our agents' current cells are where they were during that move, which makes
the collision rule (an opponent cannot share a cell with our agent: it died and respawned) exact.
Per-agent trackers also work (several moves are folded in) but treat our cells as fixed meanwhile.

`ExactTracker` additionally applies team vision (hidden => more than 5 Manhattan from both teammates),
the territory side (`is_pacman`) and the ±6 sonar reading, as a Bayes filter over cells.
"""

from __future__ import annotations

from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from ctflab.core.observation import Observation
from ctflab.core.types import Position, manhattan
from ctflab.maps import MapData
from ctflab.perception.belief import EnemyBelief

SIGHT_RANGE = 5  # engine: opponents within this Manhattan distance of either teammate are visible
SONAR_NOISE = 6  # engine: noisy distance = Manhattan distance + uniform integer noise in [-6, 6]


def _within_sight(cell: Position, ours: Set[Optional[Position]]) -> bool:
    return any(o is not None and manhattan(cell, o) <= SIGHT_RANGE for o in ours)


def agents_moved_between(previous_plies_left: int, index: int, plies_left: int, num_agents: int) -> List[int]:
    """Agents that moved after an observation at `previous_plies_left`, up to agent `index` now.

    They are the `previous_plies_left - plies_left` agents preceding `index` in cyclic order.
    """
    count = previous_plies_left - plies_left
    return [(index - k) % num_agents for k in range(count, 0, -1)]


class _Evidence:
    """Events between two consecutive observations of one team (computed once, used by both trackers)."""

    def __init__(self, previous: Observation, current: Observation) -> None:
        movers = agents_moved_between(
            previous.plies_left, current.index, current.plies_left, len(current.agents)
        )
        enemies = set(current.opponents)
        self.moves: Dict[int, int] = {e: movers.count(e) for e in enemies}
        self.eaten: FrozenSet[Position] = (previous.food_to_defend - current.food_to_defend) | (
            previous.capsules_to_defend - current.capsules_to_defend
        )
        self.respawned: Set[int] = set()
        for e in enemies:
            before, now = previous.agents[e], current.agents[e]
            died_carrying = (
                before.num_carrying > 0
                and now.num_carrying == 0
                and (now.num_returned == before.num_returned)
            )
            eaten_while_scared = before.scared_timer > self.moves[e] and now.scared_timer == 0
            if died_carrying or eaten_while_scared:
                self.respawned.add(e)

    def eater(self) -> Tuple[int, Position]:
        """(enemy, cell) when exactly one enemy moved exactly once and one cell was eaten, else (-1, ...)."""
        moved = [e for e, n in self.moves.items() if n > 0]
        if len(self.eaten) == 1 and len(moved) == 1 and self.moves[moved[0]] == 1:
            return moved[0], next(iter(self.eaten))
        return -1, (0, 0)


class ExactTracker:
    """Bayes filter: uniform random-move prediction (incl. Stop), then exact evidence filtering."""

    def __init__(self, data: MapData, setup: Observation) -> None:
        graph = data.graph
        self._width = graph.width
        self._cells: Tuple[Position, ...] = graph.cells
        self._moves: Dict[Position, Tuple[Position, ...]] = {
            cell: (*graph.neighbors_of(cell), cell) for cell in graph.cells
        }
        self._enemies = setup.opponents
        self._starts = {e: setup.agents[e].start_position for e in self._enemies}
        self._probs: Dict[int, Dict[Position, float]] = {e: {self._starts[e]: 1.0} for e in self._enemies}
        self._observed = {e: True for e in self._enemies}
        self._resets = {e: 0 for e in self._enemies}
        self._previous = setup
        self._last_update: Tuple[int, int] = (-1, -1)

    def belief(self, enemy_index: int) -> EnemyBelief:
        return EnemyBelief(
            enemy_index, self._probs[enemy_index], self._observed[enemy_index], self._resets[enemy_index]
        )

    def update(self, observation: Observation) -> None:
        key = (observation.index, observation.plies_left)
        if key == self._last_update:
            return  # the same turn passed in twice: nothing new to fold in
        self._last_update = key
        evidence = _Evidence(self._previous, observation)
        eater, eaten_cell = evidence.eater()
        ours = {observation.agents[i].position for i in observation.team}
        for e in self._enemies:
            # Agents never share a cell: an opponent "at" one of our agents was killed by the meeting
            # (before or after its own moves) and respawned at its start.
            probs = self._respawn_collisions(self._probs[e], ours, e)
            for _ in range(evidence.moves[e]):
                probs = self._respawn_collisions(self._predict(probs), ours, e)
            if e in evidence.respawned:
                probs = self._since_respawn(e, evidence.moves[e])
            elif e == eater and not _within_sight(eaten_cell, ours):
                probs = {eaten_cell: 1.0}  # an eater within our sight would be visible: it died there
            self._probs[e] = self._observe(e, probs, observation)
        self._previous = observation

    def _since_respawn(self, e: int, moves: int) -> Dict[Position, float]:
        """The death happened before 0..moves of the opponent's moves: mix all of those cases."""
        current = {self._starts[e]: 1.0}
        mixture = dict(current)
        for _ in range(moves):
            current = self._predict(current)
            for cell, p in current.items():
                mixture[cell] = mixture.get(cell, 0.0) + p
        return mixture

    def _respawn_collisions(
        self, probs: Dict[Position, float], ours: Set[Optional[Position]], e: int
    ) -> Dict[Position, float]:
        dead = sum(probs.get(cell, 0.0) for cell in ours if cell is not None)
        if dead == 0.0:
            return probs
        alive = {cell: p for cell, p in probs.items() if cell not in ours}
        start = self._starts[e]
        alive[start] = alive.get(start, 0.0) + dead
        return alive

    def _predict(self, probs: Dict[Position, float]) -> Dict[Position, float]:
        new: Dict[Position, float] = {}
        moves = self._moves
        for cell, p in probs.items():
            targets = moves[cell]
            share = p / len(targets)
            for target in targets:
                new[target] = new.get(target, 0.0) + share
        return new

    def _observe(
        self, e: int, probs: Dict[Position, float], observation: Observation
    ) -> Dict[Position, float]:
        view = observation.agents[e]
        if view.position is not None:
            self._observed[e] = True
            return {view.position: 1.0}
        self._observed[e] = False
        filtered = self._filter(probs, e, observation)
        if not filtered:  # contradictory evidence (unmodelled event, e.g. an undetected death)
            self._resets[e] += 1
            filtered = self._filter(dict.fromkeys(self._cells, 1.0), e, observation)
        if not filtered:  # cannot happen with consistent engine data; keep the prediction
            filtered = probs
        total = sum(filtered.values())
        return {cell: p / total for cell, p in filtered.items()}

    def _filter(
        self, probs: Dict[Position, float], e: int, observation: Observation
    ) -> Dict[Position, float]:
        view = observation.agents[e]
        teammates = [observation.agents[i].position for i in observation.team]
        me = observation.position
        noisy = view.noisy_distance
        half = self._width // 2
        on_our_side = view.is_pacman  # an enemy Pac-Man stands in our territory
        ours_is_left = observation.is_red
        kept = {}
        for cell, p in probs.items():
            if ((cell[0] < half) == ours_is_left) != on_our_side:
                continue
            if any(t is not None and manhattan(cell, t) <= SIGHT_RANGE for t in teammates):
                continue
            if noisy is not None and abs(manhattan(me, cell) - noisy) > SONAR_NOISE:
                continue
            kept[cell] = p
        return kept


class LastSeenTracker:
    """Baseline: last known cell plus every cell reachable with the moves made since (uniform)."""

    def __init__(self, data: MapData, setup: Observation) -> None:
        self._graph = data.graph
        self._enemies = setup.opponents
        self._starts = {e: setup.agents[e].start_position for e in self._enemies}
        self._last: Dict[int, Position] = dict(self._starts)
        self._age = {e: 0 for e in self._enemies}
        self._observed = {e: True for e in self._enemies}
        self._previous = setup
        self._cache: Dict[int, EnemyBelief] = {}

    def update(self, observation: Observation) -> None:
        evidence = _Evidence(self._previous, observation)
        eater, eaten_cell = evidence.eater()
        for e in self._enemies:
            self._age[e] += evidence.moves[e]
            view = observation.agents[e]
            self._observed[e] = view.position is not None
            if view.position is not None:
                self._last[e], self._age[e] = view.position, 0
            elif e in evidence.respawned:
                self._last[e], self._age[e] = self._starts[e], 0
            elif e == eater:
                self._last[e], self._age[e] = eaten_cell, 0
        self._previous = observation
        self._cache.clear()

    def belief(self, enemy_index: int) -> EnemyBelief:
        cached = self._cache.get(enemy_index)
        if cached is None:
            graph = self._graph
            row = graph.distances_from(self._last[enemy_index])
            age = self._age[enemy_index]
            cells = [c for i, c in enumerate(graph.cells) if row[i] <= age]
            probs = dict.fromkeys(cells, 1.0 / len(cells))
            cached = EnemyBelief(enemy_index, probs, self._observed[enemy_index])
            self._cache[enemy_index] = cached
        return cached
