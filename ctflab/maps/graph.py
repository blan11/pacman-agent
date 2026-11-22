"""Static maze graph with all-pairs shortest-path (maze) distances.

Cells are indexed 0..n-1; distances are stored as one list per source cell so a lookup is two
list indexings. Built once per layout (see ctflab.maps.map_data_for); treat as read-only.
"""

from __future__ import annotations

from typing import Dict, FrozenSet, Iterable, List, Sequence, Tuple

from ctflab.core.types import Position

UNREACHABLE = 1_000_000  # distance between cells in disconnected components


class MazeGraph:
    __slots__ = ("_dist", "cells", "height", "index", "neighbors", "width")

    def __init__(self, width: int, height: int, walls: FrozenSet[Position]) -> None:
        self.width = width
        self.height = height
        self.cells: Tuple[Position, ...] = tuple(
            (x, y) for x in range(width) for y in range(height) if (x, y) not in walls
        )
        self.index: Dict[Position, int] = {cell: i for i, cell in enumerate(self.cells)}
        self.neighbors: Tuple[Tuple[int, ...], ...] = tuple(
            tuple(
                self.index[n]
                for n in ((x, y + 1), (x, y - 1), (x + 1, y), (x - 1, y))  # N, S, E, W (engine order)
                if n in self.index
            )
            for x, y in self.cells
        )
        self._dist: List[List[int]] = [self.bfs_distances([source]) for source in range(len(self.cells))]

    def bfs_distances(self, sources: Iterable[int]) -> List[int]:
        """Distance from the nearest of `sources` (cell indices) to every cell."""
        dist = [UNREACHABLE] * len(self.cells)
        frontier = list(sources)
        for source in frontier:
            dist[source] = 0
        depth = 0
        neighbors = self.neighbors
        while frontier:
            depth += 1
            next_frontier = []
            for u in frontier:
                for v in neighbors[u]:
                    if dist[v] == UNREACHABLE:
                        dist[v] = depth
                        next_frontier.append(v)
            frontier = next_frontier
        return dist

    def __len__(self) -> int:
        return len(self.cells)

    def is_open(self, position: Position) -> bool:
        return position in self.index

    def distance(self, a: Position, b: Position) -> int:
        """Maze distance in moves; UNREACHABLE if disconnected. Raises KeyError for walls."""
        return self._dist[self.index[a]][self.index[b]]

    def distances_from(self, position: Position) -> Sequence[int]:
        """Distance row indexed by cell index: fastest way to scan many targets from one cell."""
        return self._dist[self.index[position]]

    def neighbors_of(self, position: Position) -> Tuple[Position, ...]:
        cells = self.cells
        return tuple(cells[i] for i in self.neighbors[self.index[position]])
