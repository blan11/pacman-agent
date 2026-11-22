"""dev-v1 reserve R1 Mixed seeded (evaluation only; TS3 R2-D1 PLAN §3): randomised but reproducible.

Every `PHASE` own moves each agent draws one of three fixed behaviours from its own seeded generator
(`TeamContext.rng_for`): raid, guard (the standard interceptor) or roam (walk to a cell of our side drawn for
the phase and wait there, intercepting invaders that come close). The two agents draw independently.

Identity invariant: the behaviour changes only at phase boundaries, and the same seed gives the same sequence.
"""

from __future__ import annotations

from typing import Optional

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.postures import PostureAgent
from ctflab.agents.skills.situation import Situation
from ctflab.core.types import Position

PHASE = 25  # own moves
RAID, GUARD, ROAM = "raid", "guard", "roam"
BEHAVIOURS = (RAID, GUARD, ROAM)


class MixedAgent(PostureAgent):
    def __init__(self) -> None:
        super().__init__()
        self.phase = -1
        self.behaviour = RAID
        self.roam: Optional[Position] = None

    def decide(self, sit: Situation) -> Position:
        phase = self.own_moves_played(sit) // PHASE
        if phase != self.phase:
            self.phase = phase
            rng = self.raider.rng  # the agent's private, seeded generator
            self.behaviour = rng.choice(BEHAVIOURS)
            home = sit.data.home_graph(sit.is_red)
            self.roam = home.cells[rng.randrange(len(home.cells))]
        if self.behaviour == RAID:
            return self.raid(sit)
        if self.behaviour == GUARD or self.roam is None:
            return self.defend(sit)
        return self.hold(sit, self.roam)


SPECS = (
    TeamSpec(
        "dev_mixed_seeded",
        "dev-v1 reserve mixed seeded: each agent draws raid, guard or roam every 25 moves (seeded).",
        (MixedAgent, MixedAgent),
    ),
)
