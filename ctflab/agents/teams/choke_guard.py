"""P11 Chokepoint Guard: guard the paths, not the food.

- Post (without invaders): the cell at least 2 moves inside my side (the border line is P10's) from which
  the guard protects the most food — a pellet is protected when the guard can reach a cell on at least half
  of its ways home before an invader entering at the border could eat it and walk back there
  (`Flows.protectors`; capsules count 3). Ties go to the cell most food flows through (a door counts in
  full). The post changes only for a 20 % gain. Against invaders that never take a worst-case risk this is
  denial: those pellets are not safe for them (Phase 6 NOTES §3).
- With an invader it cuts the invader's way home instead of chasing it: it goes to the cell on the
  invader's return paths with the largest share that it reaches no later than the invader (the tightest
  such cut). Standing on it, it closes in only when the invader is trapped (every exit covered); otherwise
  it holds. If it cannot get ahead of the invader, it takes the cell on the invader's ways home where it
  comes closest to doing so (pressure from the border side: a worst-case-safe invader then leaves or is
  pushed deeper, away from its exits — NOTES §4).
Identity invariant: the guard's target is a post or a cut on an invader's way home, never the invader itself,
unless the invader is trapped.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.guarding import (
    Order,
    SpecialistDefender,
    flow_weights,
    food_weights,
    pick_invader,
    pressure_cut,
    protected_value,
    return_cut,
)
from ctflab.agents.skills.situation import Situation
from ctflab.agents.skills.teamwork import guard_formation
from ctflab.core.types import Position
from ctflab.tactics.interception import escape_lead

CUT_SHARE = 0.5  # a cut must lie on at least half of the invader's shortest ways home
MIN_DEPTH = 2  # posts at least this many moves inside my side
REPOST_GAIN = 1.2  # a new post must be this much more valuable than the current one
PROTECT_SHARE = 0.5  # a cut protecting a pellet must lie on at least half of its ways home


class ChokepointGuard(SpecialistDefender):
    def __init__(self) -> None:
        super().__init__()
        self._post: Optional[Position] = None
        self._value_key: Tuple[object, ...] = ()
        self._values: List[float] = []
        self._protected: List[float] = []

    def decide(self, sit: Situation) -> Order:
        invader = pick_invader(sit, self)
        if invader is not None:
            order = self.cut(sit, invader)
            if order is not None:
                return order
        return Order(self.post(sit), invader)

    def cut(self, sit: Situation, invader: int) -> Optional[Order]:
        cell = self.estimate(sit, invader)
        target = return_cut(sit, self, cell, CUT_SHARE) or pressure_cut(sit, self, cell, CUT_SHARE)
        if target is None:
            return None
        if sit.me == target or sit.graph.distance(sit.me, cell) <= 1:
            graph = self.graph_for(sit, cell)
            if escape_lead(graph, sit.me, cell, self.exits(sit)) <= 0:
                return Order(cell, invader, close_in=True)  # trapped behind me: tighten the net
        return Order(target, invader)

    def values(self, sit: Situation) -> List[float]:
        """Flow value per cell of my side (recomputed when the defended food changes)."""
        key = (sit.obs.food_to_defend, sit.obs.capsules_to_defend)  # the sets: a moved pellet counts
        if key != self._value_key:
            _, flows = self.side(sit)
            weights = food_weights(sit)
            self._values = flow_weights(flows, weights, self.home(sit))
            self._protected = protected_value(flows, weights, self.home(sit), PROTECT_SHARE)
            self._value_key = key
        return self._values

    def post(self, sit: Situation) -> Position:
        home = self.home(sit)
        _, flows = self.side(sit)
        values = self.values(sit)
        protected = self._protected
        inside = [v for v in range(len(home.cells)) if MIN_DEPTH <= flows.dist[v] < len(home.cells)]
        if not inside:
            inside = list(range(len(home.cells)))
        best = max(inside, key=lambda v: (protected[v], values[v], home.cells[v]))
        current = self._post
        if (
            current is None
            or current not in home.index
            or protected[best] > REPOST_GAIN * protected[home.index[current]]
        ):
            self._post = home.cells[best]
        return self._post if self._post is not None else home.cells[best]


SPECS = (
    TeamSpec(
        "p11_choke",
        "P11 chokepoint guard (holds the return-flow chokepoint, cuts invaders' way home) + raider.",
        guard_formation(ChokepointGuard),
    ),
)
