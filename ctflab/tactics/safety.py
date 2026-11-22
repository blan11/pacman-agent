"""Survival floor for a Pac-Man in enemy territory, shared by every offensive policy.

Timing model (verified engine facts, docs/game/mechanics.md; re-verified in code review): agents
move in turn, so between two of my moves each opponent moves exactly once. Reaching a cell at my
k-th move is safe from a ghost that needs d moves to get there iff k < d (I arrive strictly first).
Tested against an adversarial ghost on the real engine (tests/integration/test_tactics_on_engine.py).

`margin` everywhere means *extra* moves of slack on top of that exact rule; every default is 0
(exact). Policies choose their own slack: that is a strategy decision, not a shared one.

Per-cell fields (one pass each over the maze, used by Phase 3 policies):
- `danger_times`:     the first of my move counts at which a ghost could catch me on each cell;
- `safe_arrivals`:    the fewest moves to each cell along routes that respect those danger times;
- `escape_deadlines`: the latest move count at which I may stand on each cell and still get home.
A cell c is a safe round trip iff arrivals[c] <= deadlines[c]. Threat sources may be belief supports
(every cell an unseen ghost could occupy), which makes the guarantee worst-case (ADR-0010).
"""

from __future__ import annotations

import heapq
from typing import Collection, List, Optional, Sequence, Tuple

from ctflab.core.observation import Observation
from ctflab.core.types import Position
from ctflab.maps import UNREACHABLE, MapData
from ctflab.maps.graph import MazeGraph
from ctflab.tactics.navigation import bfs_path

NO_ESCAPE = -1  # escape_deadlines value of a cell from which home cannot be reached safely


def own_moves_left(plies_left: int) -> int:
    """Moves this agent still gets, counting the one it is about to make (4 agents alternate)."""
    return (plies_left + 3) // 4


def dangerous_ghosts(observation: Observation, graph: MazeGraph, margin: int = 0) -> Tuple[Position, ...]:
    """Visible opponent ghosts that could eat me.

    The engine checks collisions before decrementing the scared timer, so a ghost with timer T is
    still scared on its next T moves. It can reach me unscared iff T < d (d = its distance to me),
    i.e. it is a threat iff T <= d - 1 + margin.
    """
    me = observation.position
    threats = []
    for index in observation.opponents:
        view = observation.agents[index]
        if view.position is None or view.is_pacman:
            continue
        if view.scared_timer <= graph.distance(view.position, me) - 1 + margin:
            threats.append(view.position)
    return tuple(threats)


def arrival_margin(graph: MazeGraph, me: Position, cell: Position, ghosts: Collection[Position]) -> int:
    """Ghost moves to `cell` minus my moves to `cell` (> 0: I get there first)."""
    if not ghosts:
        return UNREACHABLE
    return min(graph.distance(g, cell) for g in ghosts) - graph.distance(me, cell)


def safe_route(
    graph: MazeGraph,
    me: Position,
    goals: Collection[Position],
    ghosts: Collection[Position],
    margin: int = 0,
) -> Optional[List[Position]]:
    """Shortest path to any goal on which I reach every cell before any ghost could.

    A cell entered at my k-th move is allowed only if k + margin < (fewest ghost moves to it).
    Returns [] if `me` is a goal, None if no such route exists.
    """
    ghost_rows: Sequence[Sequence[int]] = [graph.distances_from(g) for g in ghosts]
    return bfs_path(graph, me, goals, lambda cell, step: all(row[cell] > step + margin for row in ghost_rows))


def escape_route(
    data: MapData,
    me: Position,
    is_red: bool,
    ghosts: Collection[Position],
    extra_goals: Collection[Position] = (),
    margin: int = 0,
) -> Optional[List[Position]]:
    """Safe route back into own territory (or to an extra goal such as a capsule)."""
    if data.topology.home_distance(is_red)[data.graph.index[me]] == 0:
        return []
    goals = set(data.topology.home_border(is_red)) | set(extra_goals)
    return safe_route(data.graph, me, goals, ghosts, margin)


def pocket_entry_safe(
    data: MapData, me: Position, cell: Position, ghosts: Collection[Position], margin: int = 0
) -> bool:
    """Can I go to `cell` and walk back out of its dead-end pocket before a ghost seals the exit?

    Walking `cell` -> exit takes d(me, cell) + depth(cell) moves; the exit must be reached strictly
    before any ghost could stand on it. A ghost able to intercept on the way in would also reach the
    exit in time, so the inbound leg is covered too. Limitation: pockets are tree-shaped dead ends
    only; a closed room containing a loop has depth 0 here (see Topology.articulation_points).
    """
    graph, topology = data.graph, data.topology
    i = graph.index[cell]
    depth = topology.pocket_depth[i]
    if depth == 0 or not ghosts:
        return True
    pocket_exit = graph.cells[topology.pocket_exit[i]]
    steps_out = graph.distance(me, cell) + depth
    return steps_out + margin < min(graph.distance(g, pocket_exit) for g in ghosts)


def deposit_distance(data: MapData, position: Position, is_red: bool) -> int:
    """Moves until `position`'s agent stands on its own side (0 if already there)."""
    return data.topology.home_distance(is_red)[data.graph.index[position]]


def must_return_home(data: MapData, observation: Observation, buffer: int = 2) -> bool:
    """Time trigger only: carried food is lost unless I start heading home now."""
    if observation.me.num_carrying == 0:
        return False
    needed = deposit_distance(data, observation.position, observation.is_red) + buffer
    return needed >= own_moves_left(observation.plies_left)


def danger_times(
    data: MapData,
    is_red: bool,
    sources: Sequence[Collection[Position]],
    scared_timers: Sequence[int],
) -> List[int]:
    """Per cell index: my first move count k at which an opponent could catch me on that cell.

    `sources[i]` holds every cell opponent i might occupy (one cell when seen, the belief support
    when hidden); `scared_timers[i]` is its timer. It needs d moves to a cell and is harmless during
    its next T moves (collisions are checked before its timer ticks), so standing there at my k-th
    move is safe iff k < max(d, T + 1). My own side is never dangerous (assumes I am not scared
    there): UNREACHABLE.
    """
    if len(sources) != len(scared_timers):
        raise ValueError("one scared timer per threat source is required")
    graph = data.graph
    danger = [UNREACHABLE] * len(graph)
    for cells, timer in zip(sources, scared_timers):
        row = graph.bfs_distances(graph.index[c] for c in cells)
        earliest = timer + 1
        for i, d in enumerate(row):
            value = d if d > earliest else earliest
            if value < danger[i]:
                danger[i] = value
    home = data.topology.home_distance(is_red)
    for i, distance_home in enumerate(home):
        if distance_home == 0:
            danger[i] = UNREACHABLE
    return danger


def safe_arrivals(graph: MazeGraph, me: Position, danger: Sequence[int], margin: int = 0) -> List[int]:
    """Fewest moves to every cell over routes entering each cell at move k only if k + margin < danger.

    Danger only grows with time (a ghost may wait), so the earliest arrival is also the safest one.
    UNREACHABLE where no such route exists; my own cell is 0.
    """
    arrival = [UNREACHABLE] * len(graph)
    origin = graph.index[me]
    arrival[origin] = 0
    frontier = [origin]
    step = 0
    neighbors = graph.neighbors
    while frontier:
        step += 1
        limit = step + margin
        next_frontier = []
        for u in frontier:
            for v in neighbors[u]:
                if arrival[v] == UNREACHABLE and limit < danger[v]:
                    arrival[v] = step
                    next_frontier.append(v)
        frontier = next_frontier
    return arrival


def escape_deadlines(
    data: MapData,
    is_red: bool,
    danger: Sequence[int],
    horizon: int,
    extra_goals: Collection[Position] = (),
    margin: int = 0,
) -> List[int]:
    """Per cell: the latest move count at which I may stand there and still reach safety in time.

    Safety is my own side, reached by move `horizon` (pass `own_moves_left` so food is banked before
    the game ends), or an extra goal such as a capsule. Recurrence, solved best-first:
        L(home) = horizon;  L(goal) = min(danger - 1 - margin, horizon);
        L(c) = min(danger[c] - 1 - margin, max over neighbours n of L(n) - 1).
    NO_ESCAPE where even standing there now leaves no safe way out.
    """
    graph = data.graph
    home = data.topology.home_distance(is_red)
    deadline = [NO_ESCAPE] * len(graph)
    heap: List[Tuple[int, int]] = []
    for i, distance_home in enumerate(home):
        if distance_home == 0 and horizon >= 0:
            deadline[i] = horizon
            heap.append((-horizon, i))
    for cell in extra_goals:
        i = graph.index[cell]
        value = min(danger[i] - 1 - margin, horizon)  # a capsule buys time, not the end of the game
        if value > deadline[i]:
            deadline[i] = value
            heap.append((-value, i))
    heapq.heapify(heap)
    neighbors = graph.neighbors
    while heap:
        negative, u = heapq.heappop(heap)
        value = -negative
        if value != deadline[u]:
            continue  # stale entry
        for v in neighbors[u]:
            if home[v] == 0:
                continue
            candidate = min(danger[v] - 1 - margin, value - 1)
            if candidate > deadline[v]:
                deadline[v] = candidate
                heapq.heappush(heap, (-candidate, v))
    return deadline
