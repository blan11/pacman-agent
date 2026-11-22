"""Doors of one side: cells that every invader path from the home border to some cells must pass.

An invader enters my side through my home-border cells and moves only on my side while it raids. A cell
d *dominates* a cell c when every path from the border to c (within my side) passes d. Holding d cuts
the region behind it (d's dominator subtree) off from the border: an invader cannot reach it without
passing d, and an invader inside cannot get home without passing d. Doors generalise pockets (dead-end
trees) to whole rooms entered through one cell.

Computed once per side with the iterative dominator algorithm of Cooper, Harvey and Kennedy (2001) on
my side's graph with a virtual root joined to every home-border cell. Static per layout (cached).
"""

from __future__ import annotations

from typing import Dict, FrozenSet, List, Sequence, Tuple

from ctflab.core.types import Position
from ctflab.maps.graph import MazeGraph

_ROOT = -1


class Doors:
    """Dominator tree of one side's graph rooted at its home border (indices of `graph`)."""

    def __init__(self, graph: MazeGraph, border: Sequence[Position]) -> None:
        self.graph = graph
        self.idom: Tuple[int, ...] = _dominators(graph, [graph.index[b] for b in border])
        children: List[List[int]] = [[] for _ in graph.cells]
        for v, d in enumerate(self.idom):
            if d >= 0:
                children[d].append(v)
        self.children = tuple(tuple(c) for c in children)
        self.size = _subtree_sizes(self.idom, self.children)

    def door_of(self, cell: Position) -> int:
        """Immediate dominator of `cell` (-1: entered from the border directly or unreachable)."""
        return self.idom[self.graph.index[cell]]

    def ancestors(self, cell: Position) -> List[int]:
        """Doors on every way from the border to `cell`, nearest first, including the cell itself."""
        chain = []
        v = self.graph.index[cell]
        while v >= 0:
            chain.append(v)
            v = self.idom[v]
        return chain

    def values(self, weights: Dict[Position, float]) -> Dict[int, float]:
        """Total weight behind each door (in its subtree, itself included), for weighted cells."""
        totals: Dict[int, float] = {}
        for cell, weight in sorted(weights.items()):
            for v in self.ancestors(cell):
                totals[v] = totals.get(v, 0.0) + weight
        return totals

    def behind(self, door: int) -> List[int]:
        """Cells of the region behind `door` (its subtree), the door first."""
        out, stack = [], [door]
        while stack:
            v = stack.pop()
            out.append(v)
            stack.extend(self.children[v])
        return out


def _dominators(graph: MazeGraph, roots: List[int]) -> Tuple[int, ...]:
    n = len(graph.cells)
    neighbors = graph.neighbors
    is_root_child = [False] * n
    for r in roots:
        is_root_child[r] = True
    # Postorder of a DFS from the virtual root (iterative).
    order: List[int] = []
    seen = [False] * n
    for r in roots:
        if seen[r]:
            continue
        seen[r] = True
        stack: List[Tuple[int, int]] = [(r, 0)]
        while stack:
            v, k = stack[-1]
            if k < len(neighbors[v]):
                stack[-1] = (v, k + 1)
                w = neighbors[v][k]
                if not seen[w]:
                    seen[w] = True
                    stack.append((w, 0))
            else:
                stack.pop()
                order.append(v)
    post = [-1] * n
    for i, v in enumerate(order):
        post[v] = i
    root_post = len(order)
    idom = [-2] * n  # -2: undefined, -1: the virtual root

    def number(v: int) -> int:
        return root_post if v == _ROOT else post[v]

    def intersect(a: int, b: int) -> int:
        while a != b:
            while number(a) < number(b):
                a = idom[a]
            while number(b) < number(a):
                b = idom[b]
        return a

    changed = True
    while changed:
        changed = False
        for v in reversed(order):
            preds = [w for w in neighbors[v] if post[w] >= 0 and idom[w] != -2]
            if is_root_child[v]:
                preds.append(_ROOT)
            new = preds[0]
            for p in preds[1:]:
                new = intersect(p, new)
            if idom[v] != new:
                idom[v] = new
                changed = True
    return tuple(-1 if d in (-1, -2) else d for d in idom)


def _subtree_sizes(idom: Sequence[int], children: Sequence[Sequence[int]]) -> Tuple[int, ...]:
    size = [1] * len(idom)
    order: List[int] = []
    stack = [v for v, d in enumerate(idom) if d < 0]
    while stack:
        v = stack.pop()
        order.append(v)
        stack.extend(children[v])
    for v in reversed(order):
        d = idom[v]
        if d >= 0:
            size[d] += size[v]
    return tuple(size)


class Flows:
    """How a Pac-Man on my side gets home: shares of shortest paths to the home border through each cell.

    `share(start)[g]` is the fraction of the shortest paths from `start` to the nearest home-border cells
    (within my side) that pass `g` (1 for `start` itself and for every door on the way). A carrier must
    take one of these paths to bank fast; a cell with a large share is where it can be cut off.
    Cached per start cell (static per layout).
    """

    def __init__(self, graph: MazeGraph, border: Sequence[Position]) -> None:
        self.graph = graph
        self.dist = graph.bfs_distances(graph.index[b] for b in border)
        order = sorted(range(len(graph.cells)), key=lambda v: self.dist[v])
        count = [0] * len(graph.cells)
        for v in order:  # number of shortest paths from v down to the border
            if self.dist[v] == 0:
                count[v] = 1
            else:
                count[v] = sum(count[u] for u in graph.neighbors[v] if self.dist[u] == self.dist[v] - 1)
        self.count = count
        self._cache: Dict[int, Dict[int, float]] = {}
        self._protectors: Dict[Tuple[int, float], FrozenSet[int]] = {}

    def protectors(self, cell: Position, min_share: float) -> FrozenSet[int]:
        """Cells from which a guard protects `cell`: it reaches a cell c carrying at least `min_share` of
        `cell`'s ways home no later than an invader that enters at the border, eats `cell` and walks back
        to c (dist[cell] + dist[cell] - dist[c] moves). Cached per (cell, min_share); static per layout."""
        if min_share <= 0:  # every cell (also unreachable ones) would become a source with a huge budget
            raise ValueError("min_share must be positive")
        f = self.graph.index[cell]
        key = (f, min_share)
        cached = self._protectors.get(key)
        if cached is None:
            ways = self.share(cell)
            budgets = {c: 2 * self.dist[f] - self.dist[c] for c, s in ways.items() if s >= min_share}
            cached = frozenset(within_budget(self.graph, budgets))
            self._protectors[key] = cached
        return cached

    def share(self, start: Position) -> Dict[int, float]:
        s = self.graph.index[start]
        cached = self._cache.get(s)
        if cached is not None:
            return cached
        dist, count, neighbors = self.dist, self.count, self.graph.neighbors
        paths: Dict[int, int] = {s: 1}  # shortest descending paths from start to v
        frontier = [s]
        while frontier:
            nxt: Dict[int, None] = {}
            for v in frontier:
                for u in neighbors[v]:
                    if dist[u] == dist[v] - 1:
                        paths[u] = paths.get(u, 0) + paths[v]
                        nxt[u] = None
            frontier = sorted(nxt)
        total = count[s] or 1
        result = {v: p * count[v] / total for v, p in paths.items()}
        self._cache[s] = result
        return result


def within_budget(graph: MazeGraph, budgets: Dict[int, int]) -> Dict[int, int]:
    """Cells within `budgets[source]` moves of some source (multi-source BFS with per-source budgets),
    mapped to the moves to spare."""
    best = {v: b for v, b in budgets.items() if b >= 0}
    if not best:
        return {}
    buckets: List[List[int]] = [[] for _ in range(max(best.values()) + 1)]
    for v, b in best.items():
        buckets[b].append(v)
    neighbors = graph.neighbors
    for b in range(len(buckets) - 1, 0, -1):
        for u in buckets[b]:
            if best[u] != b:
                continue
            for w in neighbors[u]:
                if best.get(w, -1) < b - 1:
                    best[w] = b - 1
                    buckets[b - 1].append(w)
    return best


_CACHE_LIMIT = 8
_cache: Dict[int, Tuple[MazeGraph, Doors, Flows]] = {}


def side_analysis(home: MazeGraph, border: Sequence[Position]) -> Tuple[Doors, Flows]:
    """Doors and return flows of one side (`MapData.home_graph(is_red)` and its home border), cached per
    graph object: static layout data only, so sharing it between agents and teams is allowed."""
    entry = _cache.get(id(home))
    if entry is None or entry[0] is not home:  # the entry pins its graph; the check is belt and braces
        entry = (home, Doors(home, border), Flows(home, border))
        if len(_cache) >= _CACHE_LIMIT:
            _cache.pop(next(iter(_cache)))
        _cache[id(home)] = entry
    return entry[1], entry[2]
