"""Food routing primitives: maze-distance clusters and short raiding trips (orienteering with return).

- `food_clusters`: k-medoids of pellets under maze distance (deterministic farthest-first seeding),
  so a raider can commit to a region instead of a cell.
- `plan_trip`: an ordered pellet subset for one trip that maximises pellets per move, where the trip
  ends by banking (`home_cost` of the last pellet). Each pellet must be reached by its deadline (the
  latest move at which standing there still leaves an escape; ctflab.tactics.safety.escape_deadlines),
  the whole trip must fit `budget` moves, and at most `max_pellets` are taken (only the
  MAX_CANDIDATES pellets nearest to the start are considered). Greedy cheapest
  insertion builds the order, 2-opt shortens it; the best prefix by pellets per move is returned.

All functions are pure and take explicit cells; strategy (values, risk, commitment) stays in policies.
"""

from __future__ import annotations

from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from ctflab.core.types import Position
from ctflab.maps import UNREACHABLE, MazeGraph

_MEDOID_ROUNDS = 6  # k-medoids alternations; assignments settle in 2-3 on contest mazes
MAX_CANDIDATES = 24  # plan_trip cost grows ~ n * k^3: 14 pellets 1 ms, 30 pellets 23 ms, 60 pellets 321 ms

LengthFn = Callable[[List[Position]], Optional[int]]


class Cluster(NamedTuple):
    medoid: Position
    members: Tuple[Position, ...]


class Trip(NamedTuple):
    pellets: Tuple[Position, ...]  # in visiting order
    moves: int  # moves from the start to the last pellet plus its home cost

    @property
    def rate(self) -> float:
        return len(self.pellets) / max(1, self.moves)


def food_clusters(graph: MazeGraph, food: Sequence[Position], size: int = 5) -> Tuple[Cluster, ...]:
    """Partition `food` into about len(food)/size clusters of maze-close pellets (k-medoids)."""
    pellets = sorted(food)
    if not pellets:
        return ()
    k = max(1, round(len(pellets) / max(1, size)))
    rows = {p: graph.distances_from(p) for p in pellets}
    index = graph.index

    def dist(a: Position, b: Position) -> int:
        return rows[a][index[b]]

    def assign(medoids: List[Position]) -> Dict[Position, List[Position]]:
        groups: Dict[Position, List[Position]] = {m: [] for m in medoids}
        for p in pellets:
            groups[min(medoids, key=lambda m: (dist(m, p), m))].append(p)
        return groups

    medoids = [pellets[0]]
    while len(medoids) < k:  # farthest-first seeding spreads the medoids over the food
        far = max(pellets, key=lambda p: (min(dist(m, p) for m in medoids), p))
        if far in medoids:
            break
        medoids.append(far)
    for _ in range(_MEDOID_ROUNDS):
        groups = assign(medoids)
        updated = [
            min(members, key=lambda c: (sum(dist(c, q) for q in members), c))
            for members in groups.values()
            if members
        ]
        if updated == medoids:
            break
        medoids = updated
    return tuple(Cluster(m, tuple(members)) for m, members in sorted(assign(medoids).items()) if members)


def plan_trip(
    graph: MazeGraph,
    start: Position,
    pellets: Sequence[Position],
    home_cost: Dict[Position, int],
    deadlines: Optional[Dict[Position, int]] = None,
    max_pellets: int = 99,
    budget: int = UNREACHABLE,
    min_pellets: int = 1,
) -> Optional[Trip]:
    """Best trip from `start` over a subset of `pellets` (see module doc); None if no pellet fits."""
    reachable = [p for p in set(pellets) if graph.distance(start, p) < UNREACHABLE]
    candidates = sorted(sorted(reachable, key=lambda p: (graph.distance(start, p), p))[:MAX_CANDIDATES])
    if not candidates:
        return None
    rows = {c: graph.distances_from(c) for c in (start, *candidates)}
    index = graph.index

    def length_of(order: List[Position]) -> Optional[int]:
        """Trip length incl. banking, or None if a deadline or the budget is broken."""
        moves = 0
        here = start
        for p in order:
            moves += rows[here][index[p]]
            if deadlines is not None and moves > deadlines.get(p, UNREACHABLE):
                return None
            here = p
        total = moves + home_cost.get(here, UNREACHABLE)
        return total if total <= budget else None

    order: List[Position] = []
    best: Optional[Trip] = None
    remaining = list(candidates)
    while remaining and len(order) < max_pellets:
        choice: Optional[Tuple[int, int, Position]] = None
        for p in remaining:
            for slot in range(len(order) + 1):
                length = length_of([*order[:slot], p, *order[slot:]])
                # ties: insert late, so pellets are collected on the way out rather than back
                if length is not None and (choice is None or (length, -slot, p) < choice):
                    choice = (length, -slot, p)
        if choice is None:
            break
        order.insert(-choice[1], choice[2])
        remaining.remove(choice[2])
        order = two_opt(order, length_of)
        length = length_of(order)
        assert length is not None  # 2-opt only accepts feasible orders
        trip = Trip(tuple(order), length)
        if len(order) >= min_pellets and (best is None or trip.rate >= best.rate):
            best = trip  # ties favour the longer trip: more food per bank at the same rate
    return best


def two_opt(order: List[Position], length_of: LengthFn) -> List[Position]:
    """Reverse segments while that shortens the trip and keeps it feasible."""
    current = length_of(order)
    if current is None or len(order) < 2:
        return order
    improved = True
    while improved:
        improved = False
        for i in range(len(order) - 1):
            for j in range(i + 1, len(order)):
                trial = order[:i] + order[i : j + 1][::-1] + order[j + 1 :]
                length = length_of(trial)
                if length is not None and length < current:
                    order, current, improved = trial, length, True
    return order
