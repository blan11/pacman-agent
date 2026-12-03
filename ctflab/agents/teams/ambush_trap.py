"""P13 Ambush Trapper: let them in, close the door.

- The trap: the most valuable return-flow chokepoint of my side (the same food-weighted flow value as P11)
  is its *door*; the food behind it is every pellet with at least half of its ways home through the door.
- Without a committed invader it hides just outside the sight of the opponents still on their side
  (more than 5 Manhattan from their estimated cells where possible), on the cell that protects the most
  food from there (the same protection as P11: it can cut a pellet's way home before an invader entering
  at the border could eat it and walk back), ties broken towards the door. Uncommitted invaders are let in.
- An invader is committed when it carries food or stands behind the door (most of its ways home pass the
  door). Then the trapper seals: the door if it gets there first, else the tightest cut on the invader's
  way home it reaches first, else the cell on its ways home where it comes closest to that (pressure);
  standing there it closes in once the invader is trapped (every exit covered).
Identity invariant: the trapper never engages an invader that carries nothing and is not behind its door
(apart from the shared rule that a ghost eats an adjacent invader).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.guarding import (
    Order,
    SpecialistDefender,
    flow_weights,
    food_weights,
    pressure_cut,
    protected_value,
    return_cut,
)
from ctflab.agents.skills.situation import Situation
from ctflab.agents.skills.teamwork import guard_formation
from ctflab.core.types import Position
from ctflab.tactics.interception import escape_lead

SIGHT = 5  # Manhattan sight range of an invader
COMMIT_SHARE = 0.8  # an invader is behind the door when this share of its ways home pass it
CUT_SHARE = 0.5
STRIKE = 2  # an invader this close is engaged directly once committed
MIN_DEPTH = 2
RETRAP_GAIN = 1.2
PROTECT_SHARE = 0.5


class AmbushTrapper(SpecialistDefender):
    def __init__(self) -> None:
        super().__init__()
        self._door: Optional[Position] = None
        self._value_key: Tuple[object, ...] = ()
        self._values: List[float] = []
        self._hide_key: Tuple[object, ...] = ()
        self._hide: Optional[Position] = None
        self._protected_key: Tuple[object, ...] = ()
        self._protected: List[float] = []

    def decide(self, sit: Situation) -> Order:
        door = self.door(sit)
        committed = [e for e in sit.invaders() if self.committed(sit, e, door)]
        if committed:
            row = sit.graph.distances_from(sit.me)
            index = sit.graph.index
            invader = min(
                committed,
                key=lambda e: (-sit.obs.agents[e].num_carrying, row[index[self.estimate(sit, e)]], e),
            )
            return self.seal(sit, invader, door)
        return Order(self.hide(sit, door))

    def committed(self, sit: Situation, invader: int, door: Position) -> bool:
        if sit.obs.agents[invader].num_carrying > 0:
            return True
        cell = self.estimate(sit, invader)
        home = self.home(sit)
        if cell not in home.index:
            return False
        _, flows = self.side(sit)
        return flows.share(cell).get(home.index[door], 0.0) >= COMMIT_SHARE

    def seal(self, sit: Situation, invader: int, door: Position) -> Order:
        cell = self.estimate(sit, invader)
        home = self.home(sit)
        _, flows = self.side(sit)
        target: Optional[Position] = None
        if cell in home.index:
            share = flows.share(cell).get(home.index[door], 0.0)
            theirs = flows.dist[home.index[cell]] - flows.dist[home.index[door]]
            if share >= CUT_SHARE and self.graph_for(sit, door).distance(sit.me, door) <= theirs:
                target = door
        if target is None:
            target = return_cut(sit, self, cell, CUT_SHARE) or pressure_cut(sit, self, cell, CUT_SHARE)
        if target is None:
            if sit.graph.distance(sit.me, cell) <= STRIKE:
                return Order(cell, invader, close_in=True)
            return Order(self.hide(sit, door), invader)
        if sit.me == target or sit.graph.distance(sit.me, cell) <= 1:
            graph = self.graph_for(sit, cell)
            if escape_lead(graph, sit.me, cell, self.exits(sit)) <= 0:
                return Order(cell, invader, close_in=True)
        return Order(target, invader)

    def door(self, sit: Situation) -> Position:
        home = self.home(sit)
        _, flows = self.side(sit)
        key = (sit.obs.food_to_defend, sit.obs.capsules_to_defend)  # the sets: a moved pellet counts
        if key != self._value_key:
            self._values = flow_weights(flows, food_weights(sit), home)
            self._value_key = key
        values = self._values
        inside = [v for v in range(len(home.cells)) if MIN_DEPTH <= flows.dist[v] < len(home.cells)]
        if not inside:
            inside = list(range(len(home.cells)))
        best = max(inside, key=lambda v: (values[v], home.cells[v]))
        current = self._door
        if (
            current is None
            or current not in home.index
            or values[best] > RETRAP_GAIN * values[home.index[current]]
        ):
            self._door = home.cells[best]
        return self._door if self._door is not None else home.cells[best]

    def watchers(self, sit: Situation) -> List[int]:
        """Opponents whose sight the trapper avoids: those still on their side (an invader already in is
        not hidden from; hiding from it too cost 21 points per 100 games vs R3, NOTES §6)."""
        return [e for e in sit.obs.opponents if not sit.obs.agents[e].is_pacman]

    def hide(self, sit: Situation, door: Position) -> Position:
        """Out of the opponents' sight, protecting the most food; ties towards the door."""
        threats = tuple(sorted(self.estimate(sit, e) for e in self.watchers(sit)))
        key = (door, sit.obs.food_to_defend, sit.obs.capsules_to_defend, threats)
        if key == self._hide_key and self._hide is not None:
            return self._hide
        home = self.home(sit)
        food_key = key[1:3]
        if food_key != self._protected_key:
            _, flows = self.side(sit)
            self._protected = protected_value(flows, food_weights(sit), home, PROTECT_SHARE)
            self._protected_key = food_key
        protected = self._protected
        gap = [
            min((abs(c[0] - t[0]) + abs(c[1] - t[1]) for t in threats), default=SIGHT + 1) for c in home.cells
        ]
        hidden = [v for v in range(len(home.cells)) if gap[v] > SIGHT] or [
            v for v in range(len(home.cells)) if gap[v] == max(gap)
        ]
        row = home.distances_from(door)
        best = max(hidden, key=lambda v: (protected[v], -row[v], home.cells[v]))
        self._hide = home.cells[best]
        self._hide_key = key
        return self._hide


SPECS = (
    TeamSpec(
        "p13_ambush",
        "P13 ambush trapper (hides near the richest door, seals committed invaders inside) + raider.",
        guard_formation(AmbushTrapper),
    ),
)
