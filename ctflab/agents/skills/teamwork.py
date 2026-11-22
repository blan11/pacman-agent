"""Team formations for the offensive specialists (Phase 5): who attacks, who defends, when roles change.

- anchor: the specialist raids; its partner is the standard interceptor (trap-or-chase, border mirror
  of the likeliest attacker), the same defense for every specialist, so results isolate the offense.
- guard (Phase 6): the standard raider (R1's raider: same parameters and help rule) attacks; its partner is
  a defensive specialist. With the standard interceptor as partner it is R1 itself, so every defensive
  specialist is "R1 with a different defender" and results isolate the defense.
- duo: two copies of the specialist raid and split the work (each specialist avoids its teammate's
  claims); one of them defends while an invader carries food or is seen, or while a lead is protected
  late in the game (the cheapest agent to send: near the threat, little food on it, already home).

Both: one team-shared tracker and blackboard (TeamMemory), race emergency (everyone defends), an
adjacent visible invader is always eaten, and a raider with nothing to do helps defend.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

from ctflab.agents.base import PolicyFactory, TeamContext
from ctflab.agents.skills.defense import BORDER, Defender, DefenseParams, opportunistic_kill, race_emergency
from ctflab.agents.skills.guarding import SpecialistDefender, contained_invaders
from ctflab.agents.skills.offense import Attacker, OffenseParams
from ctflab.agents.skills.raiding import SpecialistRaider
from ctflab.agents.skills.situation import Situation, TeamMemory, team_memory
from ctflab.core.observation import LayoutInfo, Observation
from ctflab.core.types import Action, Position
from ctflab.maps import MapData, map_data_for

INTERCEPTOR = DefenseParams(patrol=BORDER, chase_uncertain=True)
STANDARD_RAIDER = OffenseParams(carry_limit=5, cluster_weight=0.5, slack_weight=0.3, hunt_range=3)  # = R1's
INVADER_CARRY_ALERT = 2  # duo: an unseen invader carrying this much sends one raider back
CLOSING_MOVES = 40  # duo: own moves left in which a lead is protected by one defender
CARRY_COST = 6  # moves a carried pellet is worth when choosing who defends
AWAY_COST = 4  # extra cost of sending an agent that is still on the enemy side

RaiderFactory = Callable[[], SpecialistRaider]
DefenderFactory = Callable[[], SpecialistDefender]


class _Member:
    """Common wiring: map data, the team memory and a per-turn Situation."""

    def __init__(self) -> None:
        self.defender = Defender(INTERCEPTOR)
        self._data: Optional[MapData] = None
        self._memory: Optional[TeamMemory] = None

    def setup(self, layout: LayoutInfo, observation: Observation, context: TeamContext) -> None:
        self._data = map_data_for(layout)
        self._memory = team_memory(context, self._data, observation)

    def situation(self, observation: Observation) -> Situation:
        assert self._data is not None and self._memory is not None, "setup() must run first"
        return Situation(self._data, observation, self._memory)


class _Raiding(_Member):
    def __init__(self, raider: SpecialistRaider) -> None:
        super().__init__()
        self.raider = raider

    def setup(self, layout: LayoutInfo, observation: Observation, context: TeamContext) -> None:
        super().setup(layout, observation, context)
        self.raider.setup(context.rng_for(observation.index))

    def defend(self, sit: Situation) -> Action:
        self.raider.release(sit)  # a defending raider must not keep its teammate off food or clusters
        return sit.action_to(self.defender.step(sit))

    def raid(self, sit: Situation) -> Action:
        step: Optional[Position] = opportunistic_kill(sit) or self.raider.step(sit)
        if step is None:
            busy = sit.invaders() or self.raider.finished(sit)
            step = self.defender.step(sit) if busy else self.raider.probe(sit)
        return sit.action_to(step)


class AnchorRaider(_Raiding):
    """The specialist in the anchor formation.

    (Turning the empty-handed specialist back against two invaders or a loaded one cost 13-26 points
    per 100 games against R2 in paired A/B games: it halves our offense and stops none of theirs.)
    """

    def act(self, observation: Observation) -> Action:
        sit = self.situation(observation)
        if race_emergency(sit):
            return self.defend(sit)
        return self.raid(sit)


class AnchorInterceptor(_Member):
    """The standard partner: intercepts every invader, mirrors the likeliest attacker's entry."""

    def act(self, observation: Observation) -> Action:
        sit = self.situation(observation)
        return sit.action_to(self.defender.step(sit))


class DuoRaider(_Raiding):
    """One of two specialists; the team keeps at most one situational defender (TeamMemory.defender)."""

    def act(self, observation: Observation) -> Action:
        sit = self.situation(observation)
        memory = sit.memory
        if not needs_defense(sit):
            memory.defender = None
        elif memory.defender is None:
            memory.defender = choose_defender(sit)
        if memory.defender == observation.index or race_emergency(sit):
            return self.defend(sit)
        return self.raid(sit)


def needs_defense(sit: Situation) -> bool:
    invaders = sit.invaders()
    if any(
        sit.enemy_position(e) is not None or sit.obs.agents[e].num_carrying >= INVADER_CARRY_ALERT
        for e in invaders
    ):
        return True
    return sit.obs.score > 0 and sit.moves_left <= CLOSING_MOVES


def choose_defender(sit: Situation) -> int:
    """Teammate that is cheapest to send back: near the threat, little food on it, already home."""
    invaders = sit.invaders()
    target = sit.estimate(invaders[0]) if invaders else None

    def cost(i: int) -> float:
        view = sit.obs.agents[i]
        position = view.position
        assert position is not None  # teammates are always visible
        distance = (
            sit.graph.distance(position, target)
            if target is not None
            else sit.home_distance[sit.graph.index[position]]
        )
        return distance + CARRY_COST * view.num_carrying + AWAY_COST * int(view.is_pacman)

    return min(sit.obs.team, key=lambda i: (cost(i), i))


class GuardRaider(_Member):
    """The standard raider of the guard formation: R1's raider (raids; with nothing to raid from home it
    helps the defense with the standard interceptor while an invader is in, else probes the border)."""

    def __init__(self) -> None:
        super().__init__()
        self.attacker = Attacker(STANDARD_RAIDER)

    def setup(self, layout: LayoutInfo, observation: Observation, context: TeamContext) -> None:
        super().setup(layout, observation, context)
        self.attacker.setup(context.rng_for(observation.index))

    def act(self, observation: Observation) -> Action:
        sit = self.situation(observation)
        if race_emergency(sit):  # their invaders' load would end the game: everyone defends
            sit.memory.claims.pop(observation.index, None)
            return sit.action_to(self.defender.step(sit))
        step = opportunistic_kill(sit) or self.attacker.step(sit)
        if step is None:
            contained = contained_invaders(sit)  # empty unless a specialist partner contains one
            loose = [e for e in sit.invaders() if e not in contained]
            busy = loose or self.attacker.finished(sit)
            step = self.defender.step(sit) if busy else self.attacker.probe(sit)
        return sit.action_to(step)


class GuardDefender(_Member):
    """A defensive specialist in the guard formation (it always defends)."""

    def __init__(self, specialist: SpecialistDefender) -> None:
        super().__init__()
        self.specialist = specialist

    def setup(self, layout: LayoutInfo, observation: Observation, context: TeamContext) -> None:
        super().setup(layout, observation, context)
        self.specialist.setup(context.rng_for(observation.index))

    def act(self, observation: Observation) -> Action:
        sit = self.situation(observation)
        return sit.action_to(self.specialist.step(sit))


def guard_formation(defender: DefenderFactory) -> Tuple[PolicyFactory, PolicyFactory]:
    return (GuardRaider, lambda: GuardDefender(defender()))


def anchor_formation(raider: RaiderFactory) -> Tuple[PolicyFactory, PolicyFactory]:
    return (lambda: AnchorRaider(raider()), AnchorInterceptor)


def duo_formation(raider: RaiderFactory) -> Tuple[PolicyFactory, PolicyFactory]:
    return (lambda: DuoRaider(raider()), lambda: DuoRaider(raider()))
