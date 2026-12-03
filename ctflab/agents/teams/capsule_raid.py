"""P6 Capsule opportunist: the raid timeline is anchored on the capsule's scared window.

- Before a capsule: head for the nearest safely reachable capsule, taking only pellets that cost at
  most 2 extra moves and lie closer to the capsule than I am (no drifting detours), carrying at
  most 3 (a capsule run is not a harvest).
- Inside the scared window (every opponent ghost scared): plan a trip (orienteering with return,
  ctflab.tactics.routing.plan_trip) that collects the most pellets per move and banks before the
  window ends (budget = shortest remaining scared timer - 2). Eat a visible scared ghost within 4
  moves when its respawn trip is long (>= 8 moves from its start): that defender is gone for a while.
- No capsule left (or none reachable): greedy fallback, nearest safe pellet, banks at 5.
- Waiting at home: at the entry nearest to a capsule (nearest to food once none is left).
- Duo: the teammate never heads for the capsule I claimed; it harvests instead.
Identity invariant: with a safely reachable capsule and no scared opponent, the goal is the capsule
or a pellet on the way to it.
"""

from __future__ import annotations

from typing import List, Optional

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.raiding import SpecialistRaider
from ctflab.agents.skills.situation import Fields, Situation
from ctflab.agents.skills.teamwork import anchor_formation, duo_formation
from ctflab.core.types import Position
from ctflab.maps import UNREACHABLE
from ctflab.tactics.routing import plan_trip

DETOUR = 2
PRE_CAP = 3
GREEDY_CAP = 5
WINDOW_MIN = 4  # scared moves left below which the window is over
WINDOW_SLACK = 2
CANDIDATES = 16
HUNT_RANGE = 4
RESPAWN_MIN = 8


class CapsuleRaider(SpecialistRaider):
    def __init__(self) -> None:
        super().__init__()
        self.route: List[Position] = []

    def window(self, sit: Situation) -> int:
        """Scared moves left for every opponent ghost (0 = no window)."""
        ghosts = [e for e in sit.obs.opponents if not sit.obs.agents[e].is_pacman]
        if not ghosts:
            return 0
        shortest = min(sit.obs.agents[e].scared_timer for e in ghosts)
        return shortest if shortest >= WINDOW_MIN else 0

    def capsule_target(self, sit: Situation, fields: Fields) -> Optional[Position]:
        capsule = self.reachable_capsule(sit, fields)
        return None if capsule is None or capsule == self.mate_claim(sit) else capsule

    def should_bank(self, sit: Situation, fields: Fields) -> bool:
        carrying = sit.obs.me.num_carrying
        window = self.window(sit)
        if window:
            home = sit.home_distance[sit.my_index]
            self.route = [p for p in self.route if p in sit.obs.food_to_eat]
            return window <= home + WINDOW_SLACK
        if self.capsule_target(sit, fields) is not None:
            return carrying >= PRE_CAP
        return carrying >= GREEDY_CAP

    def choose_goal(self, sit: Situation, fields: Fields) -> Optional[Position]:
        window = self.window(sit)
        if window:
            return self._hunt(sit, fields, window) or self._harvest(sit, fields, window)
        self.route = []
        safe = self.safe_food(sit, fields)
        mate = self.mate_claim(sit)
        capsule = self.capsule_target(sit, fields)
        if capsule is not None and sit.obs.me.num_carrying < PRE_CAP:
            row = sit.graph.distances_from(capsule)
            index = sit.graph.index
            direct = fields.arrivals[index[capsule]]
            on_way = [
                (arrival, f)
                for f, arrival in safe.items()
                if f != mate and arrival + row[index[f]] <= direct + DETOUR and row[index[f]] < direct
            ]
            return min(on_way)[1] if on_way else capsule
        if capsule is not None:
            return None  # loaded before the capsule run: bank first (the frame commits)
        options = [(arrival, f) for f, arrival in safe.items() if f != mate]
        return min(options)[1] if options else None

    def _harvest(self, sit: Situation, fields: Fields, window: int) -> Optional[Position]:
        """Follow (or re-plan) the best trip that banks before the scared window closes."""
        safe = self.safe_food(sit, fields)
        mate = self.mate_claim(sit)
        nearest = sorted((f for f in safe if f != mate), key=lambda f: (safe[f], f))[:CANDIDATES]
        index = sit.graph.index
        trip = plan_trip(
            sit.graph,
            sit.me,
            nearest,
            {f: sit.home_distance[index[f]] for f in nearest},
            {f: fields.deadlines[index[f]] for f in nearest},
            budget=window - WINDOW_SLACK,
        )
        self.route = list(trip.pellets) if trip is not None else []
        return self.route[0] if self.route else None

    def _hunt(self, sit: Situation, fields: Fields, window: int) -> Optional[Position]:
        best = None
        for e in sit.obs.opponents:
            view = sit.obs.agents[e]
            if view.position is None or view.is_pacman or view.scared_timer == 0:
                continue
            distance = fields.arrivals[sit.graph.index[view.position]]
            if distance >= UNREACHABLE or distance > HUNT_RANGE or view.scared_timer <= distance + 1:
                continue
            if sit.graph.distance(view.position, view.start_position) < RESPAWN_MIN:
                continue  # it would be back almost at once
            if best is None or (distance, view.position) < best:
                best = (distance, view.position)
        return best[1] if best is not None else None

    def entry_value(self, sit: Situation, entry: Position) -> Optional[float]:
        """Wait in the capsule's lane (or nearest to the food once no capsule is left)."""
        row = sit.graph.distances_from(entry)
        index = sit.graph.index
        targets = sit.obs.capsules_to_eat or sit.obs.food_to_eat
        nearest = min((row[index[c]] for c in targets), default=UNREACHABLE)
        return 1.0 / (1.0 + nearest)


SPECS = (
    TeamSpec(
        "p6_capsule",
        "P6 capsule opportunist (capsule-first, scared-window trips, worthwhile ghost kills) + interceptor.",
        anchor_formation(CapsuleRaider),
    ),
    TeamSpec(
        "p6_capsule_duo",
        "P6 capsule opportunists x2 (one takes the capsule, the other harvests) + situational defender.",
        duo_formation(CapsuleRaider),
    ),
)
