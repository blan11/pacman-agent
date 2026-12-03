"""Strategy-independent structural analysis of a maze: territory, pockets and chokepoints.

- Territory: which cells belong to each side, the home-border cells and, for every cell, the
  number of moves needed to stand on a given side (the deposit distance for a Pac-Man).
- Pockets: dead-end trees found by repeatedly peeling degree-1 cells. A cell in a pocket can only
  be left through its pocket exit (the first cell that survives peeling); `pocket_depth` is the
  distance to that exit. Getting cut off at the exit means being trapped.
- Chokepoints: articulation points; removing one disconnects the maze.

General corridor segmentation is deliberately not built until a consumer needs it (ADR-0008).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, List, Optional, Tuple

from ctflab.core.types import Position
from ctflab.maps.graph import MazeGraph


@dataclass(frozen=True)
class Topology:
    red_cells: FrozenSet[Position]
    blue_cells: FrozenSet[Position]
    red_home_border: Tuple[Position, ...]  # red cells adjacent to blue territory
    blue_home_border: Tuple[Position, ...]
    red_home_distance: Tuple[int, ...]  # per cell index: moves to reach any red cell (0 if on it)
    blue_home_distance: Tuple[int, ...]
    pocket_depth: Tuple[int, ...]  # per cell index: 0 outside pockets
    pocket_exit: Tuple[int, ...]  # per cell index: exit cell index (the cell itself outside pockets)
    articulation_points: FrozenSet[Position]

    def home_border(self, is_red: bool) -> Tuple[Position, ...]:
        return self.red_home_border if is_red else self.blue_home_border

    def home_distance(self, is_red: bool) -> Tuple[int, ...]:
        return self.red_home_distance if is_red else self.blue_home_distance


def analyze(graph: MazeGraph) -> Topology:
    half = graph.width // 2
    red = frozenset(c for c in graph.cells if c[0] < half)
    blue = frozenset(c for c in graph.cells if c[0] >= half)
    depth, exit_ = _pockets(graph)
    return Topology(
        red_cells=red,
        blue_cells=blue,
        red_home_border=_border(graph, red),
        blue_home_border=_border(graph, blue),
        red_home_distance=_multi_source_distance(graph, red),
        blue_home_distance=_multi_source_distance(graph, blue),
        pocket_depth=depth,
        pocket_exit=exit_,
        articulation_points=_articulation_points(graph),
    )


def _border(graph: MazeGraph, side: FrozenSet[Position]) -> Tuple[Position, ...]:
    return tuple(
        cell for cell in graph.cells if cell in side and any(n not in side for n in graph.neighbors_of(cell))
    )


def _multi_source_distance(graph: MazeGraph, sources: FrozenSet[Position]) -> Tuple[int, ...]:
    return tuple(graph.bfs_distances(graph.index[c] for c in sources))


def _pockets(graph: MazeGraph) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    n = len(graph)
    degree = [len(nb) for nb in graph.neighbors]
    removed = [False] * n
    parent: List[Optional[int]] = [None] * n  # the neighbour leading out of the pocket
    order: List[int] = []
    stack = [i for i in range(n) if degree[i] == 1]
    while stack:
        u = stack.pop()
        if removed[u] or degree[u] != 1:
            continue
        removed[u] = True
        order.append(u)
        for v in graph.neighbors[u]:
            if not removed[v]:
                parent[u] = v
                degree[v] -= 1
                if degree[v] == 1:
                    stack.append(v)
    depth = [0] * n
    exit_ = list(range(n))
    for u in reversed(order):  # parents are peeled later, so they are resolved first here
        p = parent[u]
        if p is None:  # the last cell of a fully peeled (loop-free) component
            continue
        depth[u] = depth[p] + 1
        exit_[u] = exit_[p]
    return tuple(depth), tuple(exit_)


def _articulation_points(graph: MazeGraph) -> FrozenSet[Position]:
    """Iterative Tarjan (no recursion limits on large mazes)."""
    n = len(graph)
    disc = [-1] * n
    low = [0] * n
    points = set()
    timer = 0
    for root in range(n):
        if disc[root] != -1:
            continue
        disc[root] = low[root] = timer
        timer += 1
        root_children = 0
        stack = [(root, -1, iter(graph.neighbors[root]))]
        while stack:
            u, parent, it = stack[-1]
            advanced = False
            for v in it:
                if disc[v] == -1:
                    disc[v] = low[v] = timer
                    timer += 1
                    if u == root:
                        root_children += 1
                    stack.append((v, u, iter(graph.neighbors[v])))
                    advanced = True
                    break
                if v != parent:
                    low[u] = min(low[u], disc[v])
            if advanced:
                continue
            stack.pop()
            if parent != -1:
                low[parent] = min(low[parent], low[u])
                if parent != root and low[u] >= disc[parent]:
                    points.add(graph.cells[parent])
        if root_children > 1:
            points.add(graph.cells[root])
    return frozenset(points)
