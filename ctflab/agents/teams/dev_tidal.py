"""dev-v1 #1 Tidal (evaluation only; TS3 R2-D1 PLAN §3): a time-sliced team posture.

Both agents attack for `TIDE` own moves, then both defend for `TIDE` own moves, alternating all game (the
phase is the number of own moves played so far, so both agents always share it). Entering a defend phase, a
raider banks on its way home (the defender retreats home first). Shared floor: race emergency, opportunistic
kills.

Identity invariant: in a defend phase no agent steps into enemy land; in an attack phase no agent stays home
while it has a safe pellet to go for.
"""

from __future__ import annotations

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.postures import PostureAgent
from ctflab.agents.skills.situation import Situation
from ctflab.core.types import Position

TIDE = 40  # own moves per phase (1,200-move game: 300 own moves = 7.5 phases; 400: 2.5)


def attacking(moves_played: int) -> bool:
    return (moves_played // TIDE) % 2 == 0


class TidalAgent(PostureAgent):
    def decide(self, sit: Situation) -> Position:
        if attacking(self.own_moves_played(sit)):
            return self.raid(sit)
        return self.defend(sit)


SPECS = (
    TeamSpec(
        "dev_tidal",
        "dev-v1 tidal: both attack, then both defend, alternating every 40 moves.",
        (TidalAgent, TidalAgent),
    ),
)
