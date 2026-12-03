"""R2 Aggressive: two coordinated raiders with situational defense.

- Both agents raid. They split the food (a penalty on pellets the teammate is closer to, and never
  the teammate's claimed pellet), carry up to 8, go for a reachable capsule early, hunt scared ghosts,
  and treat only the most likely 90 % of an unseen ghost's belief as dangerous (bolder than R1/R3;
  seen ghosts are always exact).
- Situational defense: when an invader carries food or is seen on our side, or we lead in the
  closing moves, exactly one agent (the cheapest to send: near the invader, little food on it, at
  home) defends until the danger is gone. The choice is kept on the team blackboard.
Race emergency (all teams): when the opponents' banked + carried food reaches the win threshold
minus 2, every agent defends.
Identity invariant: both agents attack whenever no invader is present and the game is not closing.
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
    carry_limit=8,
    hidden_mass=1.0,  # worst case (A/B vs 0.9: deaths halved, no offense lost)
    retreat_slack=1,
    contest_penalty=1.5,
    risk_weight=4.0,
    cluster_weight=0.8,
    split_weight=6.0,
    eager_capsule=True,
    hunt_range=6,
)
DEFENSE = DefenseParams(patrol=BORDER, chase_uncertain=True)
INVADER_CARRY_ALERT = 2  # an unseen invader carrying this much makes one raider turn back
CLOSING_MOVES = 40  # own moves left in which a lead is protected by one defender
CARRY_COST = 6  # moves a carried pellet is worth when choosing who defends
AWAY_COST = 4  # extra cost of sending an agent that is still on the enemy side


def needs_defense(sit: Situation) -> bool:
    invaders = sit.invaders()
    if invaders and any(
        sit.enemy_position(e) is not None or sit.obs.agents[e].num_carrying >= INVADER_CARRY_ALERT
        for e in invaders
    ):
        return True
    return sit.obs.score > 0 and sit.moves_left <= CLOSING_MOVES


def choose_defender(sit: Situation) -> int:
    """Teammate that is cheapest to send back: near the threat, little food on it, already home."""
    invaders = sit.invaders()
    graph = sit.graph
    target = sit.estimate(invaders[0]) if invaders else None

    def cost(i: int) -> float:
        view = sit.obs.agents[i]
        position = view.position
        assert position is not None  # teammates are always visible
        distance = (
            graph.distance(position, target)
            if target is not None
            else sit.home_distance[graph.index[position]]
        )
        return distance + CARRY_COST * view.num_carrying + AWAY_COST * int(view.is_pacman)

    return min(sit.obs.team, key=lambda i: (cost(i), i))


class AggressiveRaider:
    def __init__(self) -> None:
        self.attacker = Attacker(RAIDER)
        self.defender = Defender(DEFENSE)
        self._data: Optional[MapData] = None
        self._memory: Optional[TeamMemory] = None

    def setup(self, layout: LayoutInfo, observation: Observation, context: TeamContext) -> None:
        self._data = map_data_for(layout)
        self._memory = team_memory(context, self._data, observation)
        self.attacker.setup(context.rng_for(observation.index))

    def act(self, observation: Observation) -> Action:
        assert self._data is not None and self._memory is not None, "setup() must run first"
        sit = Situation(self._data, observation, self._memory)
        memory = self._memory
        if not needs_defense(sit):
            memory.defender = None
        elif memory.defender is None:
            memory.defender = choose_defender(sit)
        if memory.defender == observation.index or race_emergency(sit):
            memory.claims.pop(observation.index, None)
            return sit.action_to(self.defender.step(sit))
        step = opportunistic_kill(sit) or self.attacker.step(sit)
        if step is None:
            step = (
                self.defender.step(sit)
                if sit.invaders() or self.attacker.finished(sit)
                else self.attacker.probe(sit)
            )
        return sit.action_to(step)
