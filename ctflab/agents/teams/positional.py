"""R3 Positional defensive: a safe banker and a coverage-post (chokepoint) guard.

- Banker: prefers pellets with an escapable route under the worst case (no extra margin: +1 cost
  19-25 points in paired A/B games),
  contests only pellets within 6 moves of home, prefers shallow food, banks at 3 or when danger gets
  within 4 moves. With nothing to raid it guards when an invader is present, otherwise probes the border.
- Guard: holds the cell of our side that reaches the most of our food before the predicted attackers
  (belief medoids) can; intercepts seen invaders and confidently tracked unseen ones, and returns to
  its post when an unseen invader's belief is too wide to chase.
- Lead protection: in the closing moves with a lead, both agents defend.
Race emergency (all teams): when the opponents' banked + carried food reaches the win threshold
minus 2, every agent defends.
Identity invariant: the banker never carries more than 3 pellets by choice; the guard never crosses (same
split-half exception as R1).
"""

from __future__ import annotations

from typing import Optional

from ctflab.agents.base import TeamContext
from ctflab.agents.skills.defense import POST, Defender, DefenseParams, opportunistic_kill, race_emergency
from ctflab.agents.skills.offense import Attacker, OffenseParams
from ctflab.agents.skills.situation import Situation, TeamMemory, team_memory
from ctflab.core.observation import LayoutInfo, Observation
from ctflab.core.types import Action
from ctflab.maps import MapData, map_data_for

BANKER = OffenseParams(
    carry_limit=3,
    contested_depth=8,
    contest_penalty=3.0,
    risk_weight=8.0,
    retreat_slack=3,
    depth_weight=0.5,
    slack_weight=0.5,
)
GUARD = DefenseParams(patrol=POST, chase_uncertain=False)
PROTECT_MOVES = 60  # own moves left in which a lead makes the banker defend too


class PositionalBanker:
    def __init__(self) -> None:
        self.attacker = Attacker(BANKER)
        self.guard = Defender(GUARD)
        self._data: Optional[MapData] = None
        self._memory: Optional[TeamMemory] = None

    def setup(self, layout: LayoutInfo, observation: Observation, context: TeamContext) -> None:
        self._data = map_data_for(layout)
        self._memory = team_memory(context, self._data, observation)
        self.attacker.setup(context.rng_for(observation.index))

    def act(self, observation: Observation) -> Action:
        assert self._data is not None and self._memory is not None, "setup() must run first"
        sit = Situation(self._data, observation, self._memory)
        protecting = observation.score > 0 and sit.moves_left <= PROTECT_MOVES
        if (protecting and observation.me.num_carrying == 0) or race_emergency(sit):
            return sit.action_to(self.guard.step(sit))
        step = opportunistic_kill(sit) or self.attacker.step(sit)
        if step is None:
            step = (
                self.guard.step(sit)
                if sit.invaders() or self.attacker.finished(sit)
                else self.attacker.probe(sit)
            )
        return sit.action_to(step)


class PositionalGuard:
    def __init__(self) -> None:
        self.guard = Defender(GUARD)
        self._data: Optional[MapData] = None
        self._memory: Optional[TeamMemory] = None

    def setup(self, layout: LayoutInfo, observation: Observation, context: TeamContext) -> None:
        self._data = map_data_for(layout)
        self._memory = team_memory(context, self._data, observation)

    def act(self, observation: Observation) -> Action:
        assert self._data is not None and self._memory is not None, "setup() must run first"
        sit = Situation(self._data, observation, self._memory)
        return sit.action_to(self.guard.step(sit))
