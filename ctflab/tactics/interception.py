"""Defensive primitives: racing an invading Pac-Man to its exits.

An invader escapes by stepping from one of my home-border cells onto its own side. Between two of my
moves it moves exactly once (docs/game/mechanics.md), so after I move to cell x it reaches exit b
first iff d(invader, b) < d(x, b); with d(x, b) <= d(invader, b) I stand on b no later than it does
and it dies there (or must turn back). `escape_lead` is the invader's best such margin.

Chasing at equal speed never closes the gap on a loop. `ambush_point` anticipates instead: it predicts
an invader that keeps eating (nearest pellet, then the next nearest, ...) and returns the first cell
on that route the defender reaches no later than the invader.
"""

from __future__ import annotations

from typing import AbstractSet, Collection, Optional, Sequence

from ctflab.core.types import Position
from ctflab.maps.graph import MazeGraph
from ctflab.tactics.navigation import nearest, shortest_path


def escape_lead(graph: MazeGraph, defender: Position, invader: Position, exits: Sequence[Position]) -> int:
    """max over exits of d(defender, exit) - d(invader, exit); > 0 means the invader can get out first."""
    mine = graph.distances_from(defender)
    theirs = graph.distances_from(invader)
    index = graph.index
    return max(mine[index[b]] - theirs[index[b]] for b in exits)


def interception_step(
    graph: MazeGraph,
    me: Position,
    invader: Position,
    exits: Sequence[Position],
    scared: bool,
    territory: Optional[AbstractSet[Position]] = None,
    chase_target: Optional[Position] = None,
) -> Position:
    """Next cell for a defender chasing one invader: keep a trap closed while closing in, else chase.

    Unscared: capture when adjacent. If some move keeps every exit covered (escape lead <= 0), take
    the one closest to the invader: it is trapped and the defender tightens the net. Otherwise the
    invader can get out anyway, and guarding one exit would let it eat freely: chase (closest cell,
    then lowest lead). Scared (it would eat me): never end a move on or next to it.
    `territory` (my side) keeps the defender from crossing the border. `chase_target` (e.g. an
    `ambush_point`) replaces the invader as the cell to close in on when no move traps it.
    """
    options = tuple(c for c in (*graph.neighbors_of(me), me) if territory is None or c in territory)
    if not scared and invader in options:
        return invader
    candidates = [c for c in options if not scared or graph.distance(c, invader) >= 2] or [me]
    leads = {c: escape_lead(graph, c, invader, exits) for c in candidates}
    trapping = [c for c in candidates if leads[c] <= 0]
    if trapping:
        return min(trapping, key=lambda c: (graph.distance(c, invader), c))
    goal = chase_target if chase_target is not None else invader
    return min(candidates, key=lambda c: (graph.distance(c, goal), leads[c], c))


def ambush_point(
    graph: MazeGraph,
    me: Position,
    invader: Position,
    food: Collection[Position],
    max_pellets: int = 3,
) -> Optional[Position]:
    """First cell on a greedy invader's predicted route that I reach no later than it does.

    The route visits the nearest remaining pellet, then the next nearest from there, up to
    `max_pellets` pellets (ties broken by position, as in `nearest`). None when no such cell exists.
    """
    mine = graph.distances_from(me)
    index = graph.index
    remaining = set(food)
    position = invader
    elapsed = 0
    for _ in range(max_pellets):
        found = nearest(graph, position, remaining)
        if found is None:
            return None
        pellet, distance = found
        for step, cell in enumerate(shortest_path(graph, position, pellet), start=elapsed + 1):
            if mine[index[cell]] <= step:
                return cell
        elapsed += distance
        position = pellet
        remaining.discard(pellet)
    return None
