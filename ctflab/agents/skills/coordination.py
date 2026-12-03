"""Team coordination layer (Phase 7, ADR-0015): team-level observation, roles, coordinators.

Three separate things:
- `TeamView`: what the team knows at one of its turns, built only from the acting agent's Observation and
  the team-shared tracker (no engine state, no opponent identity). `features()` is a fixed-length numeric
  vector of it (the interface a learned role selector would consume).
- `Coordinator`: decides roles, never moves. A coordinator implements the pure `propose(view) -> roles`; the
  base class owns commitment (an assignment is kept for `hold` team turns unless `urgent`) and bookkeeping.
- `CoordinatedAgent`: one agent executing its role with its own, unchanged individual skills (a raider, one
  or more guards chosen by `Role.style`, the standard interceptor as helper).

A *team turn* is one move of one of our agents (two per round of the game).

With `StaticRoles` and the guard formation's skills a coordinated team plays the guard formation's games
exactly (integration test), so coordinated-vs-independent is a paired A/B of the coordinator alone.
"""

from __future__ import annotations

import random
from typing import Callable, Dict, FrozenSet, List, Mapping, NamedTuple, Optional, Protocol, Tuple

from ctflab.agents.base import TeamContext
from ctflab.agents.skills.defense import BORDER, Defender, DefenseParams, opportunistic_kill, race_emergency
from ctflab.agents.skills.guarding import CONTAINED, contained_invaders
from ctflab.agents.skills.offense import Attacker
from ctflab.agents.skills.situation import Situation, TeamMemory, team_memory
from ctflab.core.observation import LayoutInfo, Observation
from ctflab.core.types import Action, Position
from ctflab.maps import MapData, map_data_for

RAID = "raid"
DEFEND = "defend"
COORDINATOR_KEY = "ctflab.coordinator"
_PROFILE_KEY = "coordination.profile"
INTERCEPTOR = DefenseParams(patrol=BORDER, chase_uncertain=True)
PROFILE_HALF_LIFE = 60.0  # team turns after which an old observation of the opponents counts half
PROFILE_WARMUP = 40  # team turns before the profile is trusted


class Role(NamedTuple):
    kind: str  # RAID or DEFEND
    style: str = ""  # which of the agent's guard skills to use ("" = its default)


Roles = Dict[int, Role]


class MateView(NamedTuple):
    agent: int
    position: Position
    at_home: bool
    carrying: int
    scared: int
    home_moves: int  # moves to our side (0 at home)
    returned: int
    enemy_moves: Tuple[int, ...]  # maze distance to each opponent's (estimated) cell, as in `enemies`


class EnemyView(NamedTuple):
    agent: int
    invading: bool
    carrying: int
    returned: int
    seen: bool
    cell: Position  # exact when seen, else the belief medoid
    scared: int
    depth: int  # moves between `cell` and its own side (0 on its side): how deep it is in our half


class ProfileView(NamedTuple):
    """Recency-weighted statistics of the opponents' public behaviour (all in [0, 1] except the sizes)."""

    turns: int  # team turns observed (not decayed)
    invaded: float  # share of turns with at least one invader
    double: float  # share of turns with two invaders
    raid_depth: float  # mean depth of the pellets they ate, in moves from their side (0: none eaten yet)
    deposit: float  # mean pellets per deposit (0: no deposit yet)
    trusted: bool  # enough turns observed


class TeamView(NamedTuple):
    actor: int
    mates: Tuple[MateView, ...]
    enemies: Tuple[EnemyView, ...]
    score: int  # from our perspective
    moves_left: int  # own moves of the acting agent
    food_to_eat: int
    food_to_defend: int
    win_threshold: int
    emergency: bool
    profile: ProfileView
    roles: Tuple[Tuple[int, str], ...]  # the assignment in force (index, kind)
    held: int  # team turns since it last changed

    def invaders(self) -> Tuple[EnemyView, ...]:
        return tuple(e for e in self.enemies if e.invading)

    def features(self) -> Tuple[float, ...]:
        """Fixed-length numeric encoding (2 mates, 2 enemies): for analysis and future learned selectors."""
        out: List[float] = [
            float(self.score),
            float(self.moves_left),
            float(self.food_to_eat),
            float(self.food_to_defend),
            float(self.win_threshold),
            float(self.emergency),
            self.profile.invaded,
            self.profile.double,
            self.profile.raid_depth,
            self.profile.deposit,
            float(self.profile.trusted),
            float(self.held),
        ]
        kinds = dict(self.roles)
        for m in self.mates:
            out += [float(m.at_home), float(m.carrying), float(m.scared), float(m.home_moves)]
            out += [float(m.returned), *(float(d) for d in m.enemy_moves)]
            out.append(float(kinds.get(m.agent) == DEFEND))
        for e in self.enemies:
            out += [float(e.invading), float(e.carrying), float(e.returned), float(e.seen), float(e.depth)]
            out.append(float(e.scared))
        return tuple(out)


class OpponentProfile:
    """Running statistics of what the opponents visibly do (team-shared, legal information only: the
    Pac-Man flags, carried and returned counts are public; eaten pellets are our own missing food)."""

    def __init__(self) -> None:
        self.turns = 0
        self.weight = 0.0
        self.invaded = 0.0
        self.double = 0.0
        self.depth_sum = 0.0
        self.depth_n = 0.0
        self.deposit_sum = 0.0
        self.deposit_n = 0.0
        self._food: Optional[FrozenSet[Position]] = None
        self._returned: Dict[int, int] = {}

    def update(self, sit: Situation) -> None:
        keep = 0.5 ** (1.0 / PROFILE_HALF_LIFE)
        obs = sit.obs
        invaders = len(sit.invaders())
        self.turns += 1
        self.weight = self.weight * keep + 1.0
        self.invaded = self.invaded * keep + float(invaders >= 1)
        self.double = self.double * keep + float(invaders >= 2)
        self.depth_sum *= keep
        self.depth_n *= keep
        self.deposit_sum *= keep
        self.deposit_n *= keep
        if self._food is not None:
            their_side = sit.data.topology.home_distance(not sit.is_red)
            for pellet in sorted(self._food - obs.food_to_defend):
                self.depth_sum += their_side[sit.graph.index[pellet]]
                self.depth_n += 1.0
        self._food = obs.food_to_defend
        for e in obs.opponents:
            returned = obs.agents[e].num_returned
            gained = returned - self._returned.get(e, 0)
            if gained > 0:
                self.deposit_sum += gained
                self.deposit_n += 1.0
            self._returned[e] = returned

    def view(self) -> ProfileView:
        w = max(self.weight, 1e-9)
        return ProfileView(
            turns=self.turns,
            invaded=self.invaded / w,
            double=self.double / w,
            raid_depth=self.depth_sum / self.depth_n if self.depth_n > 1e-9 else 0.0,
            deposit=self.deposit_sum / self.deposit_n if self.deposit_n > 1e-9 else 0.0,
            trusted=self.turns >= PROFILE_WARMUP,
        )


def opponent_profile(memory: TeamMemory) -> OpponentProfile:
    profile = memory.notes.get(_PROFILE_KEY)
    if profile is None:
        profile = OpponentProfile()
        memory.notes[_PROFILE_KEY] = profile
    assert isinstance(profile, OpponentProfile)
    return profile


def team_view(sit: Situation, roles: Roles, held: int) -> TeamView:
    obs = sit.obs
    graph = sit.graph
    their_side = sit.data.topology.home_distance(not sit.is_red)
    enemies = []
    for e in sorted(obs.opponents):
        a = obs.agents[e]
        cell = sit.estimate(e)
        enemies.append(
            EnemyView(
                e,
                a.is_pacman,
                a.num_carrying,
                a.num_returned,
                a.position is not None,
                cell,
                a.scared_timer,
                their_side[graph.index[cell]],
            )
        )
    mates = []
    for i in sorted(obs.team):
        a = obs.agents[i]
        assert a.position is not None  # teammates are always visible
        home = sit.home_distance[graph.index[a.position]]
        row = graph.distances_from(a.position)
        moves = tuple(row[graph.index[e.cell]] for e in enemies)
        mates.append(
            MateView(i, a.position, home == 0, a.num_carrying, a.scared_timer, home, a.num_returned, moves)
        )
    return TeamView(
        actor=obs.index,
        mates=tuple(mates),
        enemies=tuple(enemies),
        score=obs.score,
        moves_left=sit.moves_left,
        food_to_eat=len(obs.food_to_eat),
        food_to_defend=len(obs.food_to_defend),
        win_threshold=sit.memory.win_threshold,
        emergency=race_emergency(sit),
        profile=opponent_profile(sit.memory).view(),
        roles=tuple(sorted((i, r.kind) for i, r in roles.items())),
        held=held,
    )


class Coordinator:
    """Team-level decision: who raids, who defends. One instance per team and game (on the blackboard)."""

    hold = 12  # team turns an assignment is kept after a change (two agents: 6 moves each)

    def __init__(self) -> None:
        self.roles: Roles = {}
        self.turn = 0
        self.changed_at = 0
        self.switches = 0  # single agents entering or leaving DEFEND (diagnostics; style changes not counted)
        self.defend_turns = 0  # agent turns in the DEFEND role (diagnostics; emergency help not counted)
        self.last_view: Optional[TeamView] = None

    # --- identity hooks ---------------------------------------------------------------------------

    def initial(self, indices: Tuple[int, ...]) -> Roles:
        """Roles at the start: the first agent raids, the second defends."""
        return {indices[0]: Role(RAID), indices[1]: Role(DEFEND)}

    def propose(self, view: TeamView) -> Roles:
        raise NotImplementedError

    def urgent(self, view: TeamView, proposal: Roles) -> bool:
        """A change that must not wait for the commitment to expire."""
        return False

    # --- frame ------------------------------------------------------------------------------------

    def assign(self, sit: Situation) -> Role:
        me = sit.obs.index
        if not self.roles:
            self.roles = self.initial(tuple(sorted(sit.obs.team)))
            self.changed_at = -self.hold
        self.turn += 1
        opponent_profile(sit.memory).update(sit)
        view = team_view(sit, self.roles, self.turn - self.changed_at)
        self.last_view = view
        proposal = self.propose(view)
        if proposal != self.roles and (view.held >= self.hold or self.urgent(view, proposal)):
            self.switches += sum(
                1 for i, r in proposal.items() if (self.roles[i].kind == DEFEND) != (r.kind == DEFEND)
            )
            self.roles = dict(proposal)
            self.changed_at = self.turn
        role = self.roles[me]
        self.defend_turns += role.kind == DEFEND
        return role


class StaticRoles(Coordinator):
    """No coordination: the first agent always raids, the second always defends (independent agents)."""

    def propose(self, view: TeamView) -> Roles:
        return self.roles


class StandardRaid(Attacker):
    """The shared `Attacker` with the raid-skill interface of the specialists (adds `release`)."""

    def release(self, sit: Situation) -> None:
        sit.memory.claims.pop(sit.obs.index, None)


class StandardGuard(Defender):
    """The shared `Defender` with the guard-skill interface of the specialists (adds `setup`)."""

    def __init__(self, params: DefenseParams = INTERCEPTOR) -> None:
        super().__init__(params)

    def setup(self, rng: random.Random) -> None:
        """Nothing to seed: the standard defender is deterministic."""

    def observe(self, sit: Situation) -> None:
        """Nothing to learn: the standard defender keeps no history."""


class RaidSkill(Protocol):
    """A raiding skill (`StandardRaid`, any `SpecialistRaider`)."""

    def setup(self, rng: random.Random) -> None:
        """Seed the skill."""

    def step(self, sit: Situation) -> Optional[Position]:
        """Next cell of the raid, or None when there is nothing to raid from here."""

    def probe(self, sit: Situation) -> Position:
        """Next cell while waiting at the border."""

    def finished(self, sit: Situation) -> bool:
        """No food left worth raiding."""

    def release(self, sit: Situation) -> None:
        """Give up claims and reservations (the agent stops raiding)."""


class GuardSkill(Protocol):
    """A defending skill (`StandardGuard`, any `SpecialistDefender`)."""

    def setup(self, rng: random.Random) -> None:
        """Seed the skill."""

    def observe(self, sit: Situation) -> None:
        """Called instead of `step` on the turns the agent is not defending with this skill, so that a
        skill that learns from what it sees (P12) has no gap in its history. `step` observes by itself."""

    def step(self, sit: Situation) -> Position:
        """Next cell of the defence."""


CoordinatorFactory = Callable[[], Coordinator]


class CoordinatedAgent:
    """One agent of a coordinated team: asks the team's coordinator for its role and executes it."""

    def __init__(
        self,
        coordinator: CoordinatorFactory,
        raider: Callable[[], RaidSkill],
        guards: Mapping[str, Callable[[], GuardSkill]],
    ) -> None:
        self._coordinator_factory = coordinator
        self.raider = raider()
        self.guards = {style: make() for style, make in guards.items()}
        assert "" in self.guards, "a default guard skill (style '') is required"
        self.helper = Defender(INTERCEPTOR)
        self.coordinator: Optional[Coordinator] = None
        self._kind = ""
        self._data: Optional[MapData] = None
        self._memory: Optional[TeamMemory] = None

    def setup(self, layout: LayoutInfo, observation: Observation, context: TeamContext) -> None:
        self._data = map_data_for(layout)
        self._memory = team_memory(context, self._data, observation)
        coordinator = context.blackboard.get(COORDINATOR_KEY)
        if coordinator is None:
            coordinator = self._coordinator_factory()
            context.blackboard[COORDINATOR_KEY] = coordinator
        assert isinstance(coordinator, Coordinator)
        self.coordinator = coordinator
        self.raider.setup(context.rng_for(observation.index))
        for guard in self.guards.values():
            guard.setup(context.rng_for(observation.index))

    def act(self, observation: Observation) -> Action:
        assert self._data is not None and self._memory is not None and self.coordinator is not None
        sit = Situation(self._data, observation, self._memory)
        role = self.coordinator.assign(sit)
        if role.kind != self._kind:
            self._switch(sit, role.kind)
        active = self.guards.get(role.style, self.guards[""]) if role.kind == DEFEND else None
        for guard in self.guards.values():
            if guard is not active:  # a part-time guard keeps watching while its agent does something else
                guard.observe(sit)
        if active is not None:
            return sit.action_to(self._defend(sit, active))
        return sit.action_to(self._raid(sit))

    def _defend(self, sit: Situation, guard: GuardSkill) -> Position:
        return guard.step(sit)

    def _switch(self, sit: Situation, kind: str) -> None:
        """Leave no stale team state behind when the role changes."""
        me = sit.obs.index
        if self._kind == DEFEND:
            sit.memory.defending.pop(me, None)
            notes = sit.memory.notes.get(CONTAINED)
            if isinstance(notes, dict):
                notes.pop(me, None)
        if kind == DEFEND:
            self.raider.release(sit)
        self._kind = kind

    def _raid(self, sit: Situation) -> Position:
        raider = self.raider
        if race_emergency(sit):  # their invaders' load would end the game: everyone defends
            raider.release(sit)
            return self.helper.step(sit)
        step: Optional[Position] = opportunistic_kill(sit) or raider.step(sit)
        if step is None:
            contained = contained_invaders(sit)
            loose = [e for e in sit.invaders() if e not in contained]
            busy = loose or raider.finished(sit)
            step = self.helper.step(sit) if busy else raider.probe(sit)
        return step
