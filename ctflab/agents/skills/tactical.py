"""Legal team-level tactical primitives for TA3; no evaluation feedback reaches policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.defense import race_emergency
from ctflab.agents.skills.guarding import Order, SpecialistDefender
from ctflab.agents.skills.offense import retreat_step
from ctflab.agents.skills.raiding import SpecialistRaider
from ctflab.agents.skills.situation import Fields, Situation
from ctflab.agents.skills.teamwork import _Raiding
from ctflab.core.observation import Observation
from ctflab.core.types import Action, Position
from ctflab.maps import UNREACHABLE
from ctflab.tactics.navigation import bfs_path
from ctflab.tactics.routing import plan_trip


@dataclass(frozen=True)
class Parameters:
    wait: int = 0
    margin: int = 2
    cap: int = 4
    split: str = "rows"
    slack: int = 3
    incoming: float = 0.15
    sync: int = 1
    bank_k: int = 3
    pair: str = "farthest"
    screen: str = "respawn_exit"
    posture: str = "guard"
    cover: int = 2
    retreat: str = "distance"


@dataclass(frozen=True)
class Intent:
    role: str
    goal: Optional[Position] = None
    entry: Optional[Position] = None
    region: Tuple[Position, ...] = ()
    enemy: Optional[int] = None
    screen_food: Optional[Position] = None
    bank: bool = False


def slot(sit: Situation) -> int:
    return sorted(sit.obs.team).index(sit.obs.index)


def window(sit: Situation) -> int:
    return min(
        (
            sit.obs.agents[e].scared_timer
            for e in sit.obs.opponents
            if not sit.obs.agents[e].is_pacman and sit.obs.agents[e].scared_timer > 0
        ),
        default=0,
    )


def nearest(
    sit: Situation, cells: Sequence[Position], source: Optional[Position] = None
) -> Optional[Position]:
    return min(cells, key=lambda c: (sit.graph.distance(source or sit.me, c), c), default=None)


def crossing(sit: Situation, entry: Position) -> Position:
    return min(
        (c for c in sit.graph.neighbors_of(entry) if sit.home_distance[sit.graph.index[c]] > 0),
        default=entry,
    )


def entry_pair(
    sit: Situation, capsule: Optional[Position] = None, food_weighted: bool = False
) -> Tuple[Position, Position]:
    entries = sorted(sit.data.topology.home_border(sit.is_red))
    if not entries:
        return sit.me, sit.me
    if capsule is not None:
        first = min(entries, key=lambda c: (sit.graph.distance(c, capsule), c))
        second = max(entries, key=lambda c: (sit.graph.distance(c, capsule), c))
        if first == second and len(entries) > 1:
            second = next(c for c in reversed(entries) if c != first)
        return first, second
    pairs = [(a, b) for a in entries for b in entries if a < b]
    if not pairs:
        return entries[0], entries[0]
    if food_weighted:

        def value(pair: Tuple[Position, Position]) -> Tuple[float, int, Tuple[Position, Position]]:
            a, b = pair
            density = sum(
                1.0 / (1 + min(sit.graph.distance(a, f), sit.graph.distance(b, f)))
                for f in sorted(sit.obs.food_to_eat)
            )
            return density, sit.graph.distance(a, b), pair

        return max(pairs, key=value)
    return max(pairs, key=lambda pair: (sit.graph.distance(*pair), pair))


def partition(sit: Situation, rule: str) -> Tuple[Tuple[Position, ...], Tuple[Position, ...]]:
    food = sorted(sit.obs.food_to_eat)
    if rule == "rows":
        food.sort(key=lambda f: (f[1], f))
    else:
        food.sort(key=lambda f: (sit.home_distance[sit.graph.index[f]], f))
    split = (len(food) + 1) // 2
    return tuple(food[:split]), tuple(food[split:])


def incoming_mass(sit: Situation) -> float:
    border = sit.data.topology.home_border(sit.is_red)
    # Distance to border is cached in the topology for the enemy half; own-side cells
    # are only relevant when the public invader flag is true (handled separately).
    return sum(
        probability
        for enemy in sit.obs.opponents
        for cell, probability in sorted(sit.beliefs[enemy].probabilities.items())
        if min((sit.graph.distance(cell, b) for b in border), default=UNREACHABLE) <= 4
    )


def screen_target(sit: Situation, rule: str) -> Intent:
    food = sorted(sit.obs.food_to_eat)
    if not food:
        return Intent("screen", sit.me)
    target: Optional[Position]
    if rule == "richest_food_door":
        target = max(food, key=lambda c: (sum(sit.graph.distance(c, f) <= 3 for f in food), c))
    else:
        target = nearest(sit, food)
        assert target is not None
    assert target is not None
    enemy = min(
        sit.obs.opponents, key=lambda e: (sit.graph.distance(sit.obs.agents[e].start_position, target), e)
    )
    start = sit.obs.agents[enemy].start_position
    path = bfs_path(sit.graph, start, [target], lambda _cell, _step: True)
    goal = (path[0] if rule == "respawn_exit" else path[-2] if len(path) > 1 else target) if path else target
    fields = sit.fields()
    deadline = window(sit)
    feasible = [
        cell
        for cell in (path or [])
        if fields.arrivals[sit.graph.index[cell]] + sit.home_distance[sit.graph.index[cell]] < deadline
    ]
    if goal not in feasible:
        goal = min(feasible, key=lambda cell: (sit.graph.distance(cell, goal), cell), default=goal)
    return Intent("screen", goal, enemy=enemy, screen_food=target)


class TacticalRaid(SpecialistRaider):
    """Keeps the unchanged specialist survival/banking frame around team intentions."""

    def __init__(self, member: TacticalMember) -> None:
        super().__init__()
        self.member = member

    def choose_goal(self, sit: Situation, fields: Fields) -> Optional[Position]:
        return self.member.intent.goal

    def should_bank(self, sit: Situation, fields: Fields) -> bool:
        params = self.member.params
        remaining = window(sit)
        return (
            self.member.intent.bank
            or sit.obs.me.num_carrying >= params.cap
            or (remaining > 0 and remaining <= sit.home_distance[sit.my_index] + params.slack)
        )

    def entry_value(self, sit: Situation, entry: Position) -> Optional[float]:
        target = self.member.intent.entry
        return 1.0 / (1 + sit.graph.distance(entry, target)) if target is not None else 1.0


class TacticalCover(SpecialistDefender):
    def __init__(self, member: TacticalMember) -> None:
        super().__init__()
        self.member = member

    def decide(self, sit: Situation) -> Order:
        intent = self.member.intent
        return Order(intent.goal or sit.me, intent.enemy)


class TacticalMember(_Raiding):
    """Shared wiring, safety, moderate fallback and bounded window routing."""

    def __init__(self, params: Parameters) -> None:
        self.params = params
        self.intent = Intent("initial")
        self.clear_moves = 0
        self.last_clear_ply: Optional[int] = None
        self.executed: Optional[Position] = None
        self.safety_override = False
        super().__init__(TacticalRaid(self))
        self.cover = TacticalCover(self)

    def decide(self, sit: Situation) -> Intent:
        raise NotImplementedError

    def food_goal(self, sit: Situation, region: Optional[Sequence[Position]] = None) -> Optional[Position]:
        safe = self.raider.safe_food(sit, sit.fields())
        candidates = [
            c for c in sorted(safe) if c != self.raider.mate_claim(sit) and (region is None or c in region)
        ]
        return nearest(sit, candidates)

    def raid_intent(self, sit: Situation, role: str = "raid", capsule: bool = True) -> Intent:
        target = self.raider.reachable_capsule(sit, sit.fields()) if capsule else None
        if target == self.raider.mate_claim(sit):
            target = None
        return Intent(role, target or self.food_goal(sit))

    def harvest(self, sit: Situation, split: bool = False) -> Intent:
        region = partition(sit, self.params.split)[slot(sit)] if split else tuple(sorted(sit.obs.food_to_eat))
        fields = sit.fields()
        safe = self.raider.safe_food(sit, fields)
        candidates = sorted((c for c in region if c in safe), key=lambda c: (safe[c], c))[:12]
        index = sit.graph.index
        trip = plan_trip(
            sit.graph,
            sit.me,
            candidates,
            {c: sit.home_distance[index[c]] for c in candidates},
            {c: fields.deadlines[index[c]] for c in candidates},
            budget=max(0, window(sit) - self.params.slack),
        )
        return Intent("harvest", trip.pellets[0] if trip else None, region=region, bank=trip is None)

    def survive(self, sit: Situation) -> Position:
        options = [
            c for c in (*sit.graph.neighbors_of(sit.me), sit.me) if sit.home_distance[sit.graph.index[c]] == 0
        ]
        if not options:
            return retreat_step(sit, sit.fields())
        threats = [sit.estimate(e) for e in sit.invaders()]

        def gap(c: Position) -> int:
            return min((sit.graph.distance(c, p) for p in threats), default=UNREACHABLE)

        safe = [c for c in options if gap(c) >= 2]
        start = sit.obs.me.start_position
        if self.params.retreat == "spawn_side":
            return (
                min(safe, key=lambda c: (sit.graph.distance(c, start), -gap(c), c))
                if safe
                else max(options, key=lambda c: (gap(c), c))
            )
        return max(safe or options, key=lambda c: (gap(c), -sit.graph.distance(c, start), c))

    def act(self, observation: Observation) -> Action:
        sit = self.situation(observation)
        step: Optional[Position]
        self.intent = self.decide(sit)
        self.safety_override = False
        if sit.at_home and observation.me.scared_timer > 0:
            self.raider.release(sit)
            step = self.survive(sit)
            self.intent = Intent("survive", step)
        elif race_emergency(sit):
            self.raider.release(sit)
            step = self.defender.step(sit)
            self.safety_override = True
        elif self.intent.role in ("defend", "cover"):
            self.raider.release(sit)
            step = self.cover.step(sit) if self.intent.role == "cover" else self.defender.step(sit)
        elif self.intent.role in ("runner", "overload") and self.intent.goal == sit.me and sit.at_home:
            # An intentional synchronized wait must not become the raider frame's border probe.
            self.raider.release(sit)
            step = sit.me
        else:
            step = self.raider.step(sit)
            if step is None:
                step = self.raider.probe(sit) if sit.at_home else retreat_step(sit, sit.fields())
        assert step is not None
        self.executed = step
        sit.memory.notes.setdefault("ta3.intent", {})[observation.index] = (
            observation.plies_left,
            self.intent,
        )
        return sit.action_to(step)


def specs(name: str, policy: type, parameters: Tuple[Parameters, Parameters]) -> Tuple[TeamSpec, TeamSpec]:
    def build(variant: str, params: Parameters) -> TeamSpec:
        return TeamSpec(
            name + "_" + variant,
            "TA3 " + name + " variant " + variant,
            (lambda: policy(params), lambda: policy(params)),
        )

    return build("a", parameters[0]), build("b", parameters[1])
