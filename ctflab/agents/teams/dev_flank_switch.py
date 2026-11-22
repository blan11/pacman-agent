"""dev-v1 #7 Flank switch (evaluation only; TS3 R2-D1 PLAN §3): spread offence.

Each agent raids one flank at a time: the lower or the upper half of the maze (split at the middle of our
border). It waits at that flank's outermost border entry and targets only pellets on that flank. After every
raid (back home, or eaten) it switches to the other flank, so it never raids through the same side twice in a
row. The two agents start on opposite flanks. The lower-indexed agent defends while it is home, empty-handed
and an invader is on our side.

Identity invariant: an agent's goal pellets are always on its current flank, and its flank alternates per
raid.
"""

from __future__ import annotations

from typing import Optional

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.postures import DevRaider, PostureAgent
from ctflab.agents.skills.situation import Situation
from ctflab.core.types import Position

LOW, HIGH = 0, 1
OUTER_VALUE, INNER_VALUE = 10.0, 0.1


def middle(sit: Situation) -> float:
    ys = [y for _x, y in sit.data.topology.home_border(sit.is_red)]
    return (min(ys) + max(ys)) / 2


def on_flank(flank: int, mid: float, cell: Position) -> bool:
    return cell[1] < mid if flank == LOW else cell[1] >= mid


class FlankAgent(PostureAgent):
    def __init__(self) -> None:
        super().__init__(DevRaider(goal_filter=self._goal, entry=self._entry))
        self.flank = LOW
        self.was_away = False
        self.raids = 0

    def prepare(self, sit: Situation) -> None:
        self.flank = LOW if self.is_first(sit) else HIGH

    def _goal(self, sit: Situation, food: Position) -> bool:
        return on_flank(self.flank, middle(sit), food)

    def _entry(self, sit: Situation, entry: Position) -> Optional[float]:
        border = sit.data.topology.home_border(sit.is_red)
        pick = min if self.flank == LOW else max
        outer = pick(border, key=lambda b: (b[1], b[0]))
        return OUTER_VALUE if entry == outer else INNER_VALUE

    def decide(self, sit: Situation) -> Position:
        if self.was_away and sit.at_home:  # a raid ended (banked or eaten): switch flanks
            self.flank = HIGH if self.flank == LOW else LOW
            self.raids += 1
            self.raider.release(sit)
        self.was_away = not sit.at_home
        if self.is_first(sit) and sit.at_home and sit.invaders() and sit.obs.me.num_carrying == 0:
            return self.defend(sit)
        return self.raid(sit)


SPECS = (
    TeamSpec(
        "dev_flank_switch",
        "dev-v1 flank switch: raids alternate between the outermost entries, upper and lower flank.",
        (FlankAgent, FlankAgent),
    ),
)
