"""R1 Balanced: an intelligently greedy raider and an active interceptor.

- Raider: nearest food with a cluster bonus and some preference for escape slack, worst-case
  survival floor (full belief support), banks at 5 or when cheap; uses a capsule when nothing is safe,
  eats scared ghosts that are close. With nothing to raid from home it helps defend when an invader
  is present, otherwise probes along the border.
- Interceptor: chases every invader (seen or believed) with the trap-or-chase rule (racing it to the
  border and to our capsules) and, without invaders, mirrors the likeliest attacker's border entry.
  (A variant that raided after a quiet spell lost 8-14 points against R2/R3 in paired A/B games.)
Race emergency (all teams): when the opponents' banked + carried food reaches the win threshold
minus 2, every agent defends.
Identity invariant: the interceptor never leaves its own side (except on mazes whose own half is
split, where reaching an invader requires a crossing).
"""

from __future__ import annotations

from typing import Optional

from ctflab.agents.base import TeamContext
from ctflab.agents.skills.defense import BORDER, Defender, DefenseParams, opportunistic_kill, race_emergency
from ctflab.agents.skills.offense import Attacker, OffenseParams
from ctflab.agents.skills.situation import Situation, TeamMemory, team_memory
from ctflab.core.observation import LayoutInfo, Observation
from ctflab.core.types import Action
from ctflab.maps import MapData, map_data_for

RAIDER = OffenseParams(
    carry_limit=5,
    cluster_weight=0.5,
    slack_weight=0.3,
    hunt_range=3,
)
INTERCEPTOR = DefenseParams(patrol=BORDER, chase_uncertain=True)


class BalancedRaider:
    def __init__(self) -> None:
        self.attacker = Attacker(RAIDER)
        self.helper = Defender(INTERCEPTOR)
        self._data: Optional[MapData] = None
        self._memory: Optional[TeamMemory] = None

    def setup(self, layout: LayoutInfo, observation: Observation, context: TeamContext) -> None:
        self._data = map_data_for(layout)
        self._memory = team_memory(context, self._data, observation)
        self.attacker.setup(context.rng_for(observation.index))

    def act(self, observation: Observation) -> Action:
        assert self._data is not None and self._memory is not None, "setup() must run first"
        sit = Situation(self._data, observation, self._memory)
        if race_emergency(sit):  # their invaders' load would end the game: everyone defends
            self._memory.claims.pop(observation.index, None)
            return sit.action_to(self.helper.step(sit))
        step = opportunistic_kill(sit) or self.attacker.step(sit)
        if step is None:
            step = (
                self.helper.step(sit)
                if sit.invaders() or self.attacker.finished(sit)
                else self.attacker.probe(sit)
            )
        return sit.action_to(step)


class BalancedInterceptor:
    def __init__(self) -> None:
        self.defender = Defender(INTERCEPTOR)
        self._data: Optional[MapData] = None
        self._memory: Optional[TeamMemory] = None

    def setup(self, layout: LayoutInfo, observation: Observation, context: TeamContext) -> None:
        self._data = map_data_for(layout)
        self._memory = team_memory(context, self._data, observation)

    def act(self, observation: Observation) -> Action:
        assert self._data is not None and self._memory is not None, "setup() must run first"
        sit = Situation(self._data, observation, self._memory)
        return sit.action_to(self.defender.step(sit))
