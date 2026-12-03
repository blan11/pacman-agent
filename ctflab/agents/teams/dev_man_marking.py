"""dev-v1 #6 Man marking (evaluation only; TS3 R2-D1 PLAN §3).

Each agent marks one opponent (my k-th agent the k-th opponent, by index). When its opponent is a Pac-Man on
our side it intercepts it; when its opponent is a ghost within `MARK_RANGE` moves of our side it shadows it at
the mirrored position (our border cell nearest to its estimate); when its opponent is farther away, it raids.
A marker that is raiding goes home to mark once its opponent comes within range (hysteresis: it starts raiding
again only beyond `MARK_RANGE + RELEASE`).

Identity invariant: an agent whose marked opponent is a Pac-Man on our side never steps into enemy land.
"""

from __future__ import annotations

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.postures import PostureAgent, border_cell_near
from ctflab.agents.skills.situation import Situation
from ctflab.core.types import Position

MARK_RANGE = 6
RELEASE = 3


def marked(sit: Situation) -> int:
    k = sorted(sit.obs.team).index(sit.obs.index)
    return sorted(sit.obs.opponents)[k]


class Marker(PostureAgent):
    def __init__(self) -> None:
        super().__init__()
        self.marking = True

    def decide(self, sit: Situation) -> Position:
        enemy = marked(sit)
        if sit.obs.agents[enemy].is_pacman:
            self.marking = True
            return self.intercept(sit, enemy)
        estimate = sit.estimate(enemy)
        to_us = sit.home_distance[sit.graph.index[estimate]]  # its moves to reach our side
        self.marking = to_us <= MARK_RANGE + (RELEASE if self.marking else 0)
        if self.marking:
            return self.hold(sit, border_cell_near(sit, estimate))
        return self.raid(sit)


SPECS = (
    TeamSpec(
        "dev_man_marking",
        "dev-v1 man marking: each agent shadows one opponent, raids while it is far.",
        (Marker, Marker),
    ),
)
