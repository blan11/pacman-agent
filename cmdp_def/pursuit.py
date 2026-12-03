"""Exact alternating pursuit on one half of a layout."""
from __future__ import annotations

from array import array
from collections import deque
from dataclasses import dataclass
from itertools import combinations
from types import MappingProxyType

from ctflab.tactics.interception import escape_lead

CACHE_KEY = "cmdp_ai.pursuit"
H, W, L = 0, 1, 2


@dataclass(frozen=True)
class Geometry:
    cells: tuple
    moves: tuple
    border: tuple
    index: MappingProxyType

    @classmethod
    def from_adjacency(cls, neighbors, border):
        cells = tuple(sorted(neighbors))
        index = {cell: i for i, cell in enumerate(cells)}
        moves = tuple(tuple(sorted(index[v] for v in set(neighbors[c]) | {c})) for c in cells)
        return cls(cells, moves, tuple(sorted(border)), MappingProxyType(index))

    @classmethod
    def from_layout(cls, layout, is_red):
        opens = {(x, y) for x in range(layout.width) for y in range(layout.height)
                 if (x, y) not in layout.walls}
        cells = {c for c in opens if (2 * c[0] < layout.width) == is_red}
        neighbors, border = {}, []
        for x, y in sorted(cells):
            adjacent = ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
            neighbors[x, y] = tuple(p for p in adjacent if p in cells)
            if any(p in opens and p not in cells for p in adjacent):
                border.append((x, y))
        return cls.from_adjacency(neighbors, border)


@dataclass(frozen=True)
class Table:
    geometry: Geometry
    capsules: frozenset
    defender: tuple
    invader: tuple
    dtc: tuple
    dtci: tuple

    def policy(self, graph, defender, invader, mode):
        index = self.geometry.index
        n = len(index)
        d, i = index[defender], index[invader]
        state = d * n + i
        status = self.defender[state]
        if status == W:
            remaining = self.dtc[state] - 1
            candidates = (cell for cell in (*graph.neighbors_of(defender), defender)
                          if ((cell == invader and remaining == 0) or
                              (cell != invader and self.invader[index[cell] * n + i] == W
                               and self.dtci[index[cell] * n + i] == remaining)))
            return min(candidates, key=lambda cell: (graph.distance(cell, invader), cell))
        if status == H and mode == "wh":
            exits = (*self.geometry.border, *sorted(self.capsules))
            candidates = (cell for cell in (*graph.neighbors_of(defender), defender)
                          if self.invader[index[cell] * n + i] != L)
            return min(candidates, key=lambda cell: (
                graph.distance(cell, invader),
                escape_lead(graph, cell, invader, exits) if exits else 0,
                cell,
            ))
        return None


def solve(geometry, capsules):
    """Propagate the two least attractors. Capture ranks use a FIFO ordered by rank."""
    capsules = frozenset(capsules)
    moves = geometry.moves
    n = len(moves)
    size = n * n
    cap = {geometry.index[c] for c in capsules}
    exits = {geometry.index[c] for c in geometry.border}
    valid = tuple(i for i in range(n) if i not in cap)
    invader_steps = [tuple(j for j in options if j not in cap) for options in moves]

    defender, invader = bytearray(size), bytearray(size)
    width = "I" if size < (1 << (8 * array("I").itemsize)) else "Q"
    dtc, dtci = array(width, [0]) * size, array(width, [0]) * size
    waiting = bytearray(size)
    queue, immediate = deque(), []
    for i in valid:
        options = moves[i]
        cap_moves = tuple(j for j in options if j in cap)
        can_exit = i in exits
        pending = len(options) + can_exit
        for d in range(n):
            s = d * n + i
            waiting[s] = pending
            if can_exit or (cap_moves and (len(cap_moves) > 1 or cap_moves[0] != d)):
                invader[s] = L
        for d in options:
            s = d * n + i
            waiting[s] -= 1
            if not waiting[s]:
                invader[s] = W
                queue.append(size + s)
            defender[s] = W
            dtc[s] = 1
            immediate.append(s)
    queue.extend(immediate)
    while queue:
        entry = queue.popleft()
        if entry < size:
            d, i = divmod(entry, n)
            rank = dtc[entry]
            if d == i:
                continue  # entering the defender cell is terminal
            base = d * n
            for j in invader_steps[i]:
                s = base + j
                if not invader[s]:
                    waiting[s] -= 1
                    if not waiting[s]:
                        invader[s] = W
                        dtci[s] = rank
                        queue.append(size + s)
        else:
            s = entry - size
            d, i = divmod(s, n)
            if d == i:
                continue
            rank = dtci[s] + 1
            for j in moves[d]:
                previous = j * n + i
                if not defender[previous]:
                    defender[previous] = W
                    dtc[previous] = rank
                    queue.append(previous)

    # In the escape attractor, an immediate capture keeps a defender state
    # outside L. Those states are already W and never enter this queue.
    queue.extend(size + s for s, value in enumerate(invader) if value == L)
    for d, options in enumerate(moves):
        waiting[d * n:(d + 1) * n] = bytes((len(options),)) * n
    while queue:
        entry = queue.popleft()
        if entry < size:
            d, i = divmod(entry, n)
            base = d * n
            for j in invader_steps[i]:
                s = base + j
                if not invader[s]:
                    invader[s] = L
                    queue.append(size + s)
        else:
            d, i = divmod(entry - size, n)
            if d == i:
                continue
            for j in moves[d]:
                s = j * n + i
                if not defender[s]:
                    waiting[s] -= 1
                    if not waiting[s]:
                        defender[s] = L
                        queue.append(s)
    return Table(geometry, capsules, tuple(defender), tuple(invader),
                 tuple(dtc), tuple(dtci))


def capsule_subsets(capsules):
    cells = sorted(capsules)
    for count in range(len(cells) + 1):
        yield from map(frozenset, combinations(cells, count))


def build_cache(layout, is_red, capsules):
    geometry = Geometry.from_layout(layout, is_red)
    return MappingProxyType({c: solve(geometry, c) for c in capsule_subsets(capsules)})
