"""Posture frame of the `dev-v1` evaluation-only teams (TS3 R2-D1; never pool members, never training
opponents).

A dev-v1 agent decides every move which *posture* to take and the frame carries it out with the shared skills:
- raid: a `DevRaider` (the specialist frame of `raiding.py`) whose goal filter, banking load and preferred
  entries are the team's identity; with nothing to raid from home it waits at its preferred entry, or defends
  when an invader is present;
- defend: the standard interceptor (`defense.Defender`): chase invaders, mirror the likeliest attacker;
- hold a cell: walk on my own side to it and wait there; an invader that comes within `HOLD_ENGAGE` moves is
  intercepted;
- intercept a given invader.

Shared floor (every dev-v1 agent): the race emergency (their invaders' load would end the game) makes everyone
defend, and an unscared ghost next to a visible invader eats it. Team state lives in `TeamMemory.notes` under
`dev.`-prefixed keys. Only the agent's own legal observation is used (ADR-0011 skills, observation contract).
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

from ctflab.agents.base import TeamContext
from ctflab.agents.skills.defense import BORDER, Defender, DefenseParams, opportunistic_kill, race_emergency
from ctflab.agents.skills.raiding import SpecialistRaider
from ctflab.agents.skills.situation import Fields, Situation, TeamMemory, team_memory
from ctflab.core.observation import LayoutInfo, Observation
from ctflab.core.types import Action, Position
from ctflab.maps import MapData, map_data_for
from ctflab.tactics.navigation import bfs_path

HOLD_ENGAGE = 4  # moves: a holding agent intercepts an invader this close
TOTAL_PLIES = "dev.total_plies"  # note: plies left at the first setup observation (the game length)

GoalFilter = Callable[[Situation, Position], bool]
EntryValue = Callable[[Situation, Position], Optional[float]]


class DevRaider(SpecialistRaider):
    """Nearest safe pellet passing the team's filter (never the teammate's claim); banks at `carry_limit`."""

    def __init__(
        self,
        carry_limit: int = 5,
        goal_filter: Optional[GoalFilter] = None,
        entry: Optional[EntryValue] = None,
    ) -> None:
        super().__init__()
        self.carry_limit = carry_limit
        self.goal_filter = goal_filter
        self.entry = entry

    contest_depth = 99  # empty-handed with nothing safe: press contested pellets (R1-style pressure)

    def allowed(self, sit: Situation, food: Position) -> bool:
        return self.goal_filter is None or self.goal_filter(sit, food)

    def choose_goal(self, sit: Situation, fields: Fields) -> Optional[Position]:
        mate = self.mate_claim(sit)
        options = [
            (arrival, f)
            for f, arrival in self.safe_food(sit, fields).items()
            if f != mate and self.allowed(sit, f)
        ]
        if not options:
            return self.reachable_capsule(sit, fields)  # a capsule reopens the guarded food
        return min(options)[1]

    def contested_food(self, sit: Situation, fields: Fields, radius: int = 4) -> Dict[Position, float]:
        found = super().contested_food(sit, fields, radius)
        return {f: risk for f, risk in found.items() if self.allowed(sit, f)}

    def should_bank(self, sit: Situation, fields: Fields) -> bool:
        return sit.obs.me.num_carrying >= self.carry_limit

    def entry_value(self, sit: Situation, entry: Position) -> Optional[float]:
        return None if self.entry is None else self.entry(sit, entry)


class PostureAgent:
    """Wiring and posture execution; a team subclasses it and implements `decide`."""

    defense = DefenseParams(patrol=BORDER, chase_uncertain=True)

    def __init__(self, raider: Optional[DevRaider] = None) -> None:
        self.raider = raider if raider is not None else DevRaider()
        self.defender = Defender(self.defense)
        self._data: Optional[MapData] = None
        self._memory: Optional[TeamMemory] = None

    # --- wiring --------------------------------------------------------------------------------

    def setup(self, layout: LayoutInfo, observation: Observation, context: TeamContext) -> None:
        self._data = map_data_for(layout)
        self._memory = team_memory(context, self._data, observation)
        notes = self._memory.notes
        notes[TOTAL_PLIES] = max(int(notes.get(TOTAL_PLIES, 0)), observation.plies_left)
        self.raider.setup(context.rng_for(observation.index))
        self.prepare(Situation(self._data, observation, self._memory))

    def prepare(self, sit: Situation) -> None:
        """Team hook at setup (precomputations on the maze)."""

    def act(self, observation: Observation) -> Action:
        assert self._data is not None and self._memory is not None, "setup() must run first"
        sit = Situation(self._data, observation, self._memory)
        if race_emergency(sit):
            return sit.action_to(self.defend(sit))
        kill = opportunistic_kill(sit)
        if kill is not None:
            return sit.action_to(kill)
        return sit.action_to(self.decide(sit))

    def decide(self, sit: Situation) -> Position:
        raise NotImplementedError

    # --- postures ------------------------------------------------------------------------------

    def raid(self, sit: Situation) -> Position:
        step = self.raider.step(sit)
        if step is not None:
            return step
        if sit.invaders() or self.raider.finished(sit):
            return self.defender.step(sit)
        return self.raider.probe(sit)

    def defend(self, sit: Situation) -> Position:
        self.raider.release(sit)  # a defender must not keep its teammate off food
        return self.defender.step(sit)

    def intercept(self, sit: Situation, invader: int) -> Position:
        self.raider.release(sit)
        if not sit.at_home:
            return self.defender.step(sit)  # retreats home first
        sit.memory.defending[sit.obs.index] = invader
        return self.defender.intercept(sit, invader)

    def hold(self, sit: Situation, cell: Position, engage: int = HOLD_ENGAGE) -> Position:
        """Walk on my side to `cell` and wait; intercept an invader within `engage` moves."""
        self.raider.release(sit)
        if not sit.at_home:
            return self.defender.step(sit)
        row = sit.graph.distances_from(sit.me)
        index = sit.graph.index
        near = [e for e in sit.invaders() if row[index[sit.estimate(e)]] <= engage]
        if near:
            return self.intercept(sit, min(near, key=lambda e: (row[index[sit.estimate(e)]], e)))
        sit.memory.defending.pop(sit.obs.index, None)
        return walk_home(sit, cell)

    # --- helpers -------------------------------------------------------------------------------

    def total_plies(self, sit: Situation) -> int:
        return max(1, int(sit.memory.notes.get(TOTAL_PLIES, sit.obs.plies_left)))

    def own_moves_played(self, sit: Situation) -> int:
        """Own moves made so far in this game (4 agents alternate)."""
        return max(0, (self.total_plies(sit) - sit.obs.plies_left) // 4)

    def is_first(self, sit: Situation) -> bool:
        """The lower-indexed agent of the team (fixed roles)."""
        return sit.obs.index == min(sit.obs.team)


def walk_home(sit: Situation, target: Position) -> Position:
    """Shortest walk to `target` that never leaves my side (stay when it cannot be reached that way)."""
    home = sit.home_distance
    path = bfs_path(sit.graph, sit.me, [target], lambda cell, _step: home[cell] == 0)
    return path[0] if path else sit.me


def border_cell_near(sit: Situation, cell: Position) -> Position:
    """My home-border cell closest to `cell` (ties: the cell itself)."""
    row = sit.graph.distances_from(cell)
    index = sit.graph.index
    return min(sit.data.topology.home_border(sit.is_red), key=lambda b: (row[index[b]], b))
