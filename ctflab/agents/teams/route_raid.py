"""P3 Route planner: plans a whole raiding trip, including where it ends, and follows it.

- A trip is an ordered set of safely reachable pellets (the nearest 14 candidates) that maximises
  pellets per move including the walk home after the last one (orienteering with return:
  greedy insertion + 2-opt, ctflab.tactics.routing.plan_trip). Every pellet must be reached before
  its escape deadline; at most 8 pellets are carried per trip.
- The plan is kept while it stays feasible; a new plan replaces it only when it is clearly better
  (15 % more pellets per move) or a planned pellet is no longer safely reachable (a threat changed).
- The bank point is part of the plan: when the last planned pellet is eaten, the raider banks.
- Waiting at home (nothing safely reachable): at the border entry from which the best trip would
  start (trip planned from the entry), weighted by the defenders' distance.
- Duo: each raider reserves its planned pellets; the teammate plans around them.
Identity invariant: the raider only eats pellets of its current plan and banks when the plan is done.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.raiding import SpecialistRaider
from ctflab.agents.skills.situation import Fields, Situation
from ctflab.agents.skills.teamwork import anchor_formation, duo_formation
from ctflab.core.types import Position
from ctflab.maps import UNREACHABLE
from ctflab.tactics.routing import plan_trip

CANDIDATES = 14
MAX_TRIP = 8
WAIT_CANDIDATES = 6  # pellets nearest to an entry considered when planning a trip from it
REPLAN_GAIN = 1.15
RESERVATIONS = "route_raid.reserved"


class RoutePlanner(SpecialistRaider):
    def __init__(self) -> None:
        super().__init__()
        self.route: List[Position] = []
        self._planned = False  # a trip was planned and not yet banked

    def should_bank(self, sit: Situation, fields: Fields) -> bool:
        food = sit.obs.food_to_eat
        self.route = [p for p in self.route if p in food]
        return self._planned and not self.route

    def on_banked(self, sit: Situation) -> None:
        self.route = []
        self._planned = False

    def choose_goal(self, sit: Situation, fields: Fields) -> Optional[Position]:
        safe = self.safe_food(sit, fields)
        reservations = self.team_notes(sit, RESERVATIONS)
        taken = reservations.get(sit.mate) if sit.mate != sit.obs.index else None
        if isinstance(taken, frozenset):
            safe = {f: a for f, a in safe.items() if f not in taken}
        food = sit.obs.food_to_eat
        self.route = [p for p in self.route if p in food]
        room = MAX_TRIP - sit.obs.me.num_carrying
        if room <= 0:
            return None  # full: the frame banks
        current = self._length(sit, fields, self.route) if self.route else None
        fresh = self._plan(sit, fields, safe, room)
        if fresh is not None and (
            current is None or len(fresh) / max(1, trip_moves(sit, fresh)) > REPLAN_GAIN * current
        ):
            self.route = fresh
        elif current is None:
            self.route = []
        if not self.route:
            reservations.pop(sit.obs.index, None)
            return self.reachable_capsule(sit, fields)
        self._planned = True
        reservations[sit.obs.index] = frozenset(self.route)
        return self.route[0]

    def _plan(
        self, sit: Situation, fields: Fields, safe: Dict[Position, int], room: int
    ) -> Optional[List[Position]]:
        nearest = sorted(safe, key=lambda f: (safe[f], f))[:CANDIDATES]
        if not nearest:
            return None
        index = sit.graph.index
        trip = plan_trip(
            sit.graph,
            sit.me,
            nearest,
            {f: sit.home_distance[index[f]] for f in nearest},
            {f: fields.deadlines[index[f]] for f in nearest},
            max_pellets=room,
        )
        return list(trip.pellets) if trip is not None else None

    def entry_value(self, sit: Situation, entry: Position) -> Optional[float]:
        """Wait where the best trip would start: pellets per move of a trip planned from this entry."""
        graph = sit.graph
        row = graph.distances_from(entry)
        index = graph.index
        nearest = sorted(sit.obs.food_to_eat, key=lambda f: (row[index[f]], f))[:WAIT_CANDIDATES]
        home = {f: sit.home_distance[index[f]] for f in nearest}
        trip = plan_trip(graph, entry, nearest, home, max_pellets=MAX_TRIP)
        return trip.rate if trip is not None else 0.0

    def _length(self, sit: Situation, fields: Fields, route: List[Position]) -> Optional[float]:
        """Pellets per move of the remaining plan, or None if it broke: a pellet is no longer safely
        reachable or, walking the plan in order, would be reached after its escape deadline."""
        index = sit.graph.index
        moves = 0
        here = sit.me
        for p in route:
            moves += sit.graph.distance(here, p)
            if fields.arrivals[index[p]] >= UNREACHABLE or moves > fields.deadlines[index[p]]:
                return None
            here = p
        return len(route) / max(1, moves + sit.home_distance[index[here]])


def trip_moves(sit: Situation, route: List[Position]) -> int:
    """Moves to walk `route` from my cell and bank after its last pellet."""
    moves = 0
    here = sit.me
    for p in route:
        moves += sit.graph.distance(here, p)
        here = p
    return moves + sit.home_distance[sit.graph.index[here]]


SPECS = (
    TeamSpec(
        "p3_route",
        "P3 route planner (orienteering trip with planned bank point, replans on threats) + interceptor.",
        anchor_formation(RoutePlanner),
    ),
    TeamSpec(
        "p3_route_duo",
        "P3 route planners x2 (disjoint planned trips) with one situational defender.",
        duo_formation(RoutePlanner),
    ),
)
