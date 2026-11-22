"""P4 Safe banker: the lowest-variance raider; small loads scaled by threat, banks on any threat signal.

- Targets: safely reachable pellets with the cheapest round trip (arrival + walk home); a pellet in a
  dead-end pocket only with 3 spare moves on its escape deadline.
- Carry cap scaled by the nearest possible unscared ghost (worst case over the belief support):
  4 when it is more than 10 moves away, 3 beyond 6, else 2.
- Banks on any threat signal: an unscared ghost seen within 7 moves, any possible ghost within 5, or
  an escape deadline within 3 moves (on top of the frame's hard triggers).
- Waiting at home: at the entry with the cheapest round trip to a pellet (defenders' distance
  weighted in).
Identity invariant: never carries more than 4 pellets by choice; never targets a pocket pellet
without an escape margin.
"""

from __future__ import annotations

from typing import Optional

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.raiding import SpecialistRaider
from ctflab.agents.skills.situation import Fields, Situation
from ctflab.agents.skills.teamwork import anchor_formation, duo_formation
from ctflab.core.types import Position
from ctflab.maps import UNREACHABLE

POCKET_MARGIN = 3
SEEN_ALERT = 7
POSSIBLE_ALERT = 5
DEADLINE_ALERT = 3
CAPS = ((10, 4), (6, 3))  # (nearest possible ghost beyond, carry cap); otherwise 2
MIN_CAP = 2


class SafeBanker(SpecialistRaider):
    hard_slack = 2

    def nearest_threat(self, sit: Situation) -> int:
        """Moves to the nearest cell an unscared opponent ghost could occupy (worst case)."""
        graph = sit.graph
        distances = [
            sit.beliefs[e].nearest_possible_distance(graph, sit.me)
            if sit.enemy_position(e) is None
            else graph.distance(sit.me, sit.enemy_position(e))  # type: ignore[arg-type]
            for e in self.unscared_ghosts(sit)
        ]
        return min(distances, default=UNREACHABLE)

    def carry_cap(self, sit: Situation) -> int:
        threat = self.nearest_threat(sit)
        for beyond, cap in CAPS:
            if threat > beyond:
                return cap
        return MIN_CAP

    def should_bank(self, sit: Situation, fields: Fields) -> bool:
        if sit.obs.me.num_carrying >= self.carry_cap(sit):
            return True
        if fields.deadlines[sit.my_index] <= DEADLINE_ALERT:
            return True
        for e in self.unscared_ghosts(sit):
            seen = sit.enemy_position(e)
            if seen is not None and sit.graph.distance(sit.me, seen) <= SEEN_ALERT:
                return True
        return self.nearest_threat(sit) <= POSSIBLE_ALERT

    def choose_goal(self, sit: Situation, fields: Fields) -> Optional[Position]:
        safe = self.safe_food(sit, fields)
        index = sit.graph.index
        pockets = sit.data.topology.pocket_depth
        mate = self.mate_claim(sit)
        options = []
        for f, arrival in safe.items():
            i = index[f]
            if f == mate:
                continue
            if pockets[i] > 0 and fields.deadlines[i] - arrival < POCKET_MARGIN:
                continue
            options.append((arrival + sit.home_distance[i], arrival, f))
        if not options:
            return self.reachable_capsule(sit, fields)
        return min(options)[2]

    def entry_value(self, sit: Situation, entry: Position) -> Optional[float]:
        """Wait at the cheapest round trip: the entry nearest to any pellet."""
        row = sit.graph.distances_from(entry)
        index = sit.graph.index
        nearest = min((row[index[f]] for f in sit.obs.food_to_eat), default=UNREACHABLE)
        return 1.0 / (1.0 + 2.0 * nearest)


SPECS = (
    TeamSpec(
        "p4_safebank",
        "P4 safe banker (threat-scaled loads of 2-4, banks on any threat) + standard interceptor.",
        anchor_formation(SafeBanker),
    ),
    TeamSpec(
        "p4_safebank_duo",
        "P4 safe bankers x2 (never the same pellet) with one situational defender.",
        duo_formation(SafeBanker),
    ),
)
