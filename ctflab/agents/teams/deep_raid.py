"""P5 Deep raider: the highest-variance raider; deepest food first, big loads, banks only when forced.

- Targets: the safely reachable pellet deepest in enemy land (distance home), traded off against
  half its arrival time, so it dives first and collects the shallower food on the way back.
- No carry cap. It banks only on hard triggers: the way home is about to close (escape deadline
  within 1 move, which includes the end of the game), banking wins, or nothing is safely reachable.
- Uses a capsule when nothing else is safe, which opens the deep food again. (Pressing contested
  pellets instead cost 6-13 points per 100 games in paired A/B games: stand-offs without food.)
- Waiting at home: at the entry leading toward the deepest food (defenders' distance weighted in).
Identity invariant: never banks by choice while a pellet is safely reachable and no hard trigger fired.
"""

from __future__ import annotations

from typing import Optional

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.raiding import SpecialistRaider
from ctflab.agents.skills.situation import Fields, Situation
from ctflab.agents.skills.teamwork import anchor_formation, duo_formation
from ctflab.core.types import Position

ARRIVAL_WEIGHT = 0.5


class DeepRaider(SpecialistRaider):
    hard_slack = 1

    def should_bank(self, sit: Situation, fields: Fields) -> bool:
        return False  # only the frame's hard triggers (or nothing reachable) end a raid

    def choose_goal(self, sit: Situation, fields: Fields) -> Optional[Position]:
        safe = self.safe_food(sit, fields)
        mate = self.mate_claim(sit)
        index = sit.graph.index

        options = [
            (sit.home_distance[index[f]] - ARRIVAL_WEIGHT * arrival, -arrival, f)
            for f, arrival in safe.items()
            if f != mate
        ]
        if not options:
            return self.reachable_capsule(sit, fields)
        return max(options)[2]

    def entry_value(self, sit: Situation, entry: Position) -> Optional[float]:
        """Wait in the lane toward the deepest food."""
        row = sit.graph.distances_from(entry)
        index = sit.graph.index
        values = [sit.home_distance[index[f]] - ARRIVAL_WEIGHT * row[index[f]] for f in sit.obs.food_to_eat]
        return max(0.1, max(values, default=0.0))


SPECS = (
    TeamSpec(
        "p5_deep",
        "P5 deep raider (deepest food first, no carry cap, banks only when forced) + interceptor.",
        anchor_formation(DeepRaider),
    ),
    TeamSpec(
        "p5_deep_duo",
        "P5 deep raiders x2 (never the same pellet) with one situational defender.",
        duo_formation(DeepRaider),
    ),
)
