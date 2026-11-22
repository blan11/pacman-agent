"""Movement primitives on a MazeGraph. Deterministic: ties break by the graph's neighbour order."""

from __future__ import annotations

from typing import Callable, Collection, Dict, Iterable, List, Optional, Tuple

from ctflab.core.types import EAST, NORTH, SOUTH, STOP, WEST, Action, Position
from ctflab.maps.graph import UNREACHABLE, MazeGraph

_ACTION_BY_DELTA: Dict[Tuple[int, int], Action] = {
    (0, 1): NORTH,
    (0, -1): SOUTH,
    (1, 0): EAST,
    (-1, 0): WEST,
    (0, 0): STOP,
}


def action_between(a: Position, b: Position) -> Action:
    """The action that moves from `a` to the adjacent (or same) cell `b`."""
    try:
        return _ACTION_BY_DELTA[(b[0] - a[0], b[1] - a[1])]
    except KeyError:
        raise ValueError(f"{b} is not adjacent to {a}") from None


def next_step(graph: MazeGraph, start: Position, target: Position) -> Position:
    """First cell after `start` on a shortest path to `target` (`start` itself if already there)."""
    if start == target:
        return start
    row = graph.distances_from(target)
    remaining = row[graph.index[start]]
    if remaining >= UNREACHABLE:
        raise ValueError(f"{target} is unreachable from {start}")
    for n in graph.neighbors[graph.index[start]]:
        if row[n] == remaining - 1:
            return graph.cells[n]
    raise AssertionError("inconsistent distance table")  # pragma: no cover


def action_toward(graph: MazeGraph, start: Position, target: Position) -> Action:
    return action_between(start, next_step(graph, start, target))


def shortest_path(graph: MazeGraph, start: Position, target: Position) -> List[Position]:
    """Cells after `start` up to and including `target`."""
    path: List[Position] = []
    current = start
    while current != target:
        current = next_step(graph, current, target)
        path.append(current)
    return path


def nearest(graph: MazeGraph, start: Position, targets: Iterable[Position]) -> Optional[Tuple[Position, int]]:
    """Closest reachable target and its distance; ties broken by position for determinism."""
    row = graph.distances_from(start)
    index = graph.index
    best = min(((row[index[t]], t) for t in targets), default=None)
    if best is None or best[0] >= UNREACHABLE:
        return None
    return best[1], best[0]


def path_avoiding(
    graph: MazeGraph, start: Position, goals: Collection[Position], blocked: Collection[Position]
) -> Optional[List[Position]]:
    """Shortest path (cells after `start`) to any goal that never enters a blocked cell.

    Returns [] when `start` is a goal and None when every goal is cut off.
    """
    blocked_ids = {graph.index[b] for b in blocked}
    return bfs_path(graph, start, goals, lambda cell, _step: cell not in blocked_ids)


def bfs_path(
    graph: MazeGraph,
    start: Position,
    goals: Collection[Position],
    may_enter: Callable[[int, int], bool],
) -> Optional[List[Position]]:
    """Shortest path to any goal through cells where `may_enter(cell_index, step)` holds.

    `step` is the number of moves needed to enter the cell (1 for neighbours of `start`).
    Returns the cells after `start` ([] if `start` is a goal), or None if no goal is reachable.
    """
    if start in goals:
        return []
    index = graph.index
    goal_ids = {index[g] for g in goals}
    origin = index[start]
    parent = {origin: origin}
    frontier = [origin]
    step = 0
    while frontier:
        step += 1
        next_frontier = []
        for u in frontier:
            for v in graph.neighbors[u]:
                if v in parent or not may_enter(v, step):
                    continue
                parent[v] = u
                if v in goal_ids:
                    return _reconstruct_path(graph, parent, origin, v)
                next_frontier.append(v)
        frontier = next_frontier
    return None


def _reconstruct_path(graph: MazeGraph, parent: Dict[int, int], origin: int, end: int) -> List[Position]:
    path = []
    node = end
    while node != origin:
        path.append(graph.cells[node])
        node = parent[node]
    path.reverse()
    return path
