"""Target selection (TS1): the executing agent, its scorers and the per-decision record (ADR-0023 §13/§14).

Each own move: (1) generate the candidates (`targeting.generate`); (2) a scorer proposes one (shared weights:
both agents use the same scorer object); (3) classical execution (`execute`) reaches it under the strict
survival floor; (4) hard overrides that stay classical: the race emergency (their invaders' load would end
the game: defend, as every T1 agent does), the survival floor (never step where no escape exists) and the
emergency shield (never step next to a visible unscared ghost on enemy land when another safe move avoids
it); (5) the executed target is written to the blackboard for the teammate (`targeting.Intention`).

Every decision leaves a `DecisionRecord`: candidates per kind, what was not generated and why, what was
masked and why, the proposed and the executed target, any override and any fallback. Records separate the
three possible limits: candidate generation (a teacher target that is not a candidate: coverage), selection
(the scorer's proposal) and execution (proposal vs executed target, overrides, fallbacks).
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Mapping, NamedTuple, Optional, Protocol, Sequence, Tuple

from ctflab.agents.base import TeamContext
from ctflab.agents.skills.coordination import INTERCEPTOR
from ctflab.agents.skills.defense import Defender, opportunistic_kill, race_emergency
from ctflab.agents.skills.guarding import CapsuleGuard, SpecialistDefender
from ctflab.agents.skills.offense import retreat_step, safe_moves, toward
from ctflab.agents.skills.situation import Fields, Situation, TeamMemory, team_memory
from ctflab.agents.skills.targeting import (
    UNSCARED,
    GenerationLog,
    Intention,
    TargetMemory,
    generate,
    intentions,
)
from ctflab.core.observation import LayoutInfo, Observation
from ctflab.core.types import Action, Position
from ctflab.learning import targets as T  # noqa: N812  (T.FOOD, T.KINDS, ...)
from ctflab.learning.target_commitment import BIT, STRUCTURAL, Behaviour, DecisionState, decision_events
from ctflab.learning.target_net import TargetNet
from ctflab.learning.targets import CandidateSet, Key
from ctflab.maps import UNREACHABLE, MapData, map_data_for
from ctflab.tactics.navigation import next_step

WAIT_SLACK = 1  # entry slack of `entry_wait` and of reaching enemy-side targets (T1's)
PRESS_SLACK = 0  # entry slack of `entry_press`
FLOOR_SLACK = 1  # carrying and my strict escape deadline <= this: bank whatever was proposed (as P2's frame)

# overrides (classical, hard) and fallbacks (execution could not follow the proposal)
RACE = "race_emergency"
FLOOR = "floor"
SHIELD = "shield"
NO_CANDIDATE = "no_candidate"
NO_SCORE = "no_score"  # the scorer gave no usable score: first legal candidate (canonical order)
NO_SAFE_MOVE = "no_safe_move"
INVADER_GONE = "invader_gone"
GUARD_MISSING = "guard_missing"


class TargetScorer(Protocol):
    name: str

    def scores(self, cset: CandidateSet) -> List[float]:
        """One score per candidate of the (canonical) set; higher is better."""


class NetScorer:
    """An exported or untrained network (`ctflab.learning.target_net`)."""

    def __init__(self, net: TargetNet) -> None:
        self.net = net
        self.name = net.name
        self.behaviour = Behaviour(net.config.hold, net.config.events)
        self.agents: Dict[int, DecisionState] = {}
        self.seat = 0

    def scores(self, cset: CandidateSet) -> List[float]:
        if self.net.config.schema_version == 1 or getattr(self, "mask_v2", False):
            return self.net.scores(cset)
        state = self.agents.setdefault(self.seat, DecisionState())
        current = next(
            (
                i
                for i, c in enumerate(cset.candidates)
                if c.features[T.CANDIDATE_INDEX["is_current"]] > 0.5 and cset.mask[i]
            ),
            None,
        )
        events = decision_events(state.prev, cset.context, cset.teammate)
        state.prev = (cset.context, cset.teammate)
        if getattr(self, "role_changed", False):
            self.role_changed = False
            events |= BIT["mate"]
        if current is None:
            events |= BIT["no_current"]
        if state.held + 1 >= self.behaviour.hold:
            events |= BIT["expired"]
        if (
            current is not None
            and not (events & STRUCTURAL)
            and not (self.behaviour.events and events & ~STRUCTURAL)
        ):
            state.held += 1
            return [1.0 if i == current else -1.0 for i in range(len(cset.candidates))]
        state.held = 0
        return self.net.scores(cset)


def _raw(values: Sequence[float], columns: Sequence[T.Column], index: Mapping[str, int], name: str) -> float:
    return values[index[name]] * columns[index[name]].scale


class RuleScorer:
    """Hand-set scores reproducing a simple classical rule through the whole pipeline (TS1 test):
    a seen invader at home -> intercept it; carrying `bank_at` or more on enemy land -> bank; else the
    nearest safe pellet; else wait at the nearest entry. Reads only the normalised features."""

    name = "rule"

    def __init__(self, bank_at: int = 3) -> None:
        self.bank_at = bank_at

    def scores(self, cset: CandidateSet) -> List[float]:
        ctx = cset.context
        carrying = _raw(ctx, T.CONTEXT, T.CONTEXT_INDEX, "my_carrying")
        at_home = ctx[T.CONTEXT_INDEX["at_home"]] > 0.5
        out: List[float] = []
        for cand in cset.candidates:
            f = cand.features
            dist = _raw(f, T.CANDIDATE, T.CANDIDATE_INDEX, "dist_me")
            kind = cand.key.kind
            if kind == T.INTERCEPT and at_home and f[T.CANDIDATE_INDEX["invader_seen"]] > 0.5:
                score = 400.0 - dist
            elif kind == T.BANK and carrying >= self.bank_at:
                score = 300.0 - dist
            elif kind == T.FOOD and f[T.CANDIDATE_INDEX["safe"]] > 0.5:
                score = 200.0 - dist
            elif kind == T.ENTRY_WAIT:
                score = 100.0 - dist
            else:
                score = -1000.0
            out.append(score)
        return out


class DecisionRecord(NamedTuple):
    moves_left: int
    counts: Dict[str, int]
    rejected: Dict[str, int]
    masked: Tuple[Tuple[Key, str], ...]
    proposed: Optional[Key]
    executed: Optional[Key]
    override: str  # "" | race_emergency | floor | shield
    fallback: str  # "" | no_candidate | no_safe_move | invader_gone | guard_missing
    cell: Position


class Executed(NamedTuple):
    cell: Position
    key: Optional[Key]  # the target actually pursued (None: no target)
    override: str = ""
    fallback: str = ""


def _walk_home_side(sit: Situation, fields: Fields, target: Position, slack: int) -> Position:
    home = sit.data.home_graph(sit.is_red)
    if sit.at_home and target in home.index and home.distance(sit.me, target) < UNREACHABLE:
        return next_step(home, sit.me, target)
    moves = safe_moves(sit, fields, slack)
    return toward(sit, fields, moves, target) if moves else retreat_step(sit, fields)


def _toward(sit: Situation, fields: Fields, goal: Position, slack: int) -> Executed:
    moves = safe_moves(sit, fields, slack)
    if not moves:
        return Executed(retreat_step(sit, fields), None, fallback=NO_SAFE_MOVE)
    return Executed(toward(sit, fields, moves, goal), None)


def _cluster_goal(sit: Situation, fields: Fields, medoid: Position, memory: TargetMemory) -> Position:
    """The member of the cluster with the earliest strict safe arrival, else the nearest member."""
    index = sit.graph.index
    for med, members in memory.food_clusters(sit):
        if med == medoid:
            safe = [
                (fields.arrivals[index[f]], f) for f in members if fields.arrivals[index[f]] < UNREACHABLE
            ]
            if safe:
                return min(safe)[1]
            row = sit.graph.distances_from(sit.me)
            return min(members, key=lambda f: (row[index[f]], f))
    return medoid


class Executor:
    """Classical execution of a chosen candidate (risk setting fixed to strict in TS1)."""

    def __init__(self, guards: Mapping[int, SpecialistDefender]) -> None:
        self.guards = dict(guards)
        self.helper = Defender(INTERCEPTOR)

    def run(self, sit: Situation, key: Key, memory: TargetMemory, risk: str = T.STRICT) -> Executed:
        if risk != T.STRICT:
            raise ValueError(f"risk setting {risk!r} is not available in TS1")
        fields = sit.fields(1.0, 0)
        kind, cell = key.kind, key.cell
        if kind in (T.FOOD, T.CAPSULE, T.HUNT):
            return _toward(sit, fields, cell, WAIT_SLACK)._replace(key=key)
        if kind == T.CLUSTER:
            goal = _cluster_goal(sit, fields, cell, memory)
            return _toward(sit, fields, goal, WAIT_SLACK)._replace(key=key)
        if kind == T.BANK:
            return Executed(retreat_step(sit, fields), key)
        if kind in T.ENTRIES:
            return self._entry(sit, fields, key)
        if kind == T.INTERCEPT:
            if key.ref not in sit.invaders():
                guard = self.guards.get(0)
                if guard is None:
                    return Executed(self.helper.step(sit), None, fallback=INVADER_GONE)
                return Executed(guard.step(sit), None, fallback=INVADER_GONE)
            if not sit.at_home:  # come home first; not engaged yet
                sit.memory.defending.pop(sit.obs.index, None)
                return Executed(retreat_step(sit, fields), key)
            sit.memory.defending[sit.obs.index] = key.ref
            return Executed(opportunistic_kill(sit) or self.helper.intercept(sit, key.ref), key)
        if kind == T.CAPSULE_GUARD:
            return Executed(CapsuleGuard(cell).step(sit), key)
        guard = self.guards.get(key.ref)
        if guard is None:
            return Executed(self.helper.step(sit), None, fallback=GUARD_MISSING)
        return Executed(guard.step(sit), key)

    def _entry(self, sit: Situation, fields: Fields, key: Key) -> Executed:
        cell = key.cell
        if sit.me != cell:
            slack = PRESS_SLACK if key.kind == T.ENTRY_PRESS else WAIT_SLACK
            return Executed(_walk_home_side(sit, fields, cell, slack), key)
        if key.kind == T.ENTRY_WAIT:
            return Executed(cell, key)  # hold the entry
        index = sit.graph.index
        inside = [c for c in safe_moves(sit, fields, PRESS_SLACK) if sit.home_distance[index[c]] > 0]
        if not inside:
            return Executed(cell, key)  # the floor forbids the step in: hold
        return Executed(max(inside, key=lambda c: (fields.deadlines[index[c]], c)), key)


def shield(sit: Situation, fields: Fields, cell: Position) -> Optional[Position]:
    """A replacement for `cell` when it is on enemy land next to (or on) a visible unscared ghost and some
    other safe move avoids that; None when `cell` needs no replacement or nothing better exists."""
    index = sit.graph.index

    def threatened(c: Position) -> bool:
        if sit.home_distance[index[c]] == 0:
            return False
        for e in sit.obs.opponents:
            view = sit.obs.agents[e]
            ghost = view.position is not None and not view.is_pacman and view.scared_timer <= UNSCARED
            if ghost and view.position is not None and sit.graph.distance(c, view.position) <= 1:
                return True
        return False

    if not threatened(cell):
        return None
    options = [c for c in safe_moves(sit, fields, 0) if not threatened(c)]
    if not options:
        return None
    return max(options, key=lambda c: (fields.deadlines[index[c]], -sit.home_distance[index[c]], c))


class TargetAgent:
    """A policy choosing targets with a scorer and executing them classically."""

    def __init__(
        self,
        scorer: Callable[[], TargetScorer],
        guards: Mapping[int, Callable[[], SpecialistDefender]],
        record: bool = False,
    ) -> None:
        self._scorer_factory = scorer
        self._guard_factories = dict(guards)
        self.record = record  # keep every DecisionRecord (diagnostics); otherwise only counts
        self.records: List[DecisionRecord] = []
        self.last: Optional[Tuple[CandidateSet, DecisionRecord]] = None
        self.stats: Dict[str, int] = {}
        # (generation, scoring, total) seconds per move when a list is assigned (benchmarks only)
        self.timings: Optional[List[Tuple[float, float, float]]] = None
        self.memory = TargetMemory()
        self.scorer: Optional[TargetScorer] = None
        self.executor: Optional[Executor] = None
        self._data: Optional[MapData] = None
        self._team: Optional[TeamMemory] = None

    def setup(self, layout: LayoutInfo, observation: Observation, context: TeamContext) -> None:
        self._data = map_data_for(layout)
        self._team = team_memory(context, self._data, observation)
        key = "targeting.scorer"  # shared weights: one scorer object per team
        scorer = context.blackboard.get(key)
        if scorer is None:
            scorer = self._scorer_factory()
            context.blackboard[key] = scorer
        self.scorer = scorer
        guards = {style: make() for style, make in self._guard_factories.items()}
        for guard in guards.values():
            guard.setup(context.rng_for(observation.index))
        self.executor = Executor(guards)

    def act(self, observation: Observation) -> Action:
        assert self._data is not None and self._team is not None and self.scorer is not None
        assert self.executor is not None
        start = time.perf_counter()
        sit = Situation(self._data, observation, self._team)
        self.memory.observe(sit)
        for guard in self.executor.guards.values():
            guard.observe(sit)
        guards = sorted(self.executor.guards.items())
        guard_cells = [(style, guard.decide(sit).target) for style, guard in guards]
        config = getattr(getattr(self.scorer, "net", None), "config", None)
        if config is not None and config.schema_version == 2 and not getattr(self.scorer, "mask_v2", False):
            from ctflab.agents.skills.targeting_v2 import generate_v2

            cset, log = generate_v2(sit, self.memory, guard_cells)
        else:
            cset, log = generate(sit, self.memory, guard_cells)
            if config is not None and config.schema_version == 2:
                cset = T.expand_set(cset)
        cset = self.selection_set(sit, T.canonical(cset))
        generated = time.perf_counter()
        proposed: Optional[Key] = None
        unusable = False
        if any(cset.mask):
            if isinstance(self.scorer, NetScorer):
                self.scorer.seat = observation.index
            scores = self.scorer.scores(cset)
            choice = T.select(scores, cset.mask, cset.keys()) if len(scores) == len(cset.candidates) else None
            if choice is None:  # wrong length or no finite score: first legal candidate by semantic key
                unusable = True
                choice = cset.mask.index(True)
            proposed = cset.candidates[choice].key
        scored = time.perf_counter()
        done = self._execute(sit, proposed)
        if unusable and not done.fallback:
            done = done._replace(fallback=NO_SCORE)
        self._finish(sit, cset, log, proposed, done)
        if self.timings is not None:
            end = time.perf_counter()
            self.timings.append((generated - start, scored - generated, end - start))
        return sit.action_to(done.cell)

    def selection_set(self, sit: Situation, cset: CandidateSet) -> CandidateSet:
        return cset

    def _execute(self, sit: Situation, proposed: Optional[Key]) -> Executed:
        assert self.executor is not None
        fields = sit.fields(1.0, 0)
        if race_emergency(sit):
            return Executed(self.executor.helper.step(sit), None, override=RACE)
        if proposed is None:
            cell = sit.me if sit.at_home else retreat_step(sit, fields)
            return Executed(cell, None, fallback=NO_CANDIDATE)
        carrying = sit.obs.me.num_carrying
        if (
            carrying
            and not sit.at_home
            and fields.deadlines[sit.my_index] <= FLOOR_SLACK
            and proposed.kind != T.BANK
        ):
            return Executed(retreat_step(sit, fields), None, override=FLOOR)
        done = self.executor.run(sit, proposed, self.memory)
        index = sit.graph.index
        if sit.home_distance[index[done.cell]] > 0 and fields.deadlines[index[done.cell]] < 1:
            return Executed(retreat_step(sit, fields), None, override=FLOOR)
        replacement = shield(sit, fields, done.cell)
        if replacement is not None:
            return done._replace(cell=replacement, override=SHIELD)
        return done

    def _finish(
        self, sit: Situation, cset: CandidateSet, log: GenerationLog, proposed: Optional[Key], done: Executed
    ) -> None:
        me = sit.obs.index
        executed = done.key
        self.memory.commit(sit, executed)
        notes = intentions(sit)
        if executed is not None:
            notes[me] = Intention(
                executed,
                sit.obs.plies_left,
                self.memory.blocked,
                sit.me,
                max(
                    1,
                    getattr(getattr(self.scorer, "behaviour", None), "hold", 1)
                    - getattr(getattr(self.scorer, "agents", {}).get(me), "held", 0),
                ),
            )
        else:
            notes.pop(me, None)
        if executed is not None and executed.kind in (T.FOOD, T.CLUSTER, T.CAPSULE):
            sit.memory.claims[me] = executed.cell
        else:
            sit.memory.claims.pop(me, None)
        # `defending` (which invader I chase) is kept by the defensive skills themselves (guard skills, the
        # interceptor, the race-emergency defender); only a move without any defence clears it
        defensive = done.override == RACE or (
            executed is not None and executed.kind in (*T.DEFENSIVE, T.CAPSULE_GUARD)
        )
        if not defensive and done.fallback not in (INVADER_GONE, GUARD_MISSING):
            sit.memory.defending.pop(me, None)
        record = DecisionRecord(
            sit.moves_left,
            log.counts,
            log.rejected,
            log.masked,
            proposed,
            executed,
            done.override,
            done.fallback,
            done.cell,
        )
        self.last = (cset, record)
        if self.record:
            self.records.append(record)
        self._count(record, len(cset.candidates))

    def _count(self, record: DecisionRecord, n: int) -> None:
        stats = self.stats

        def add(name: str, value: int = 1) -> None:
            stats[name] = stats.get(name, 0) + value

        add("decisions")
        add("candidates", n)
        stats["max_candidates"] = max(stats.get("max_candidates", 0), n)
        for kind, count in record.counts.items():
            add("generated:" + kind, count)
        for reason, count in record.rejected.items():
            add("rejected:" + reason, count)
        add("masked", len(record.masked))
        add("proposed:" + (record.proposed.kind if record.proposed else "none"))
        add("executed:" + (record.executed.kind if record.executed else "none"))
        if record.proposed != record.executed:
            add("changed")
        if record.override:
            add("override:" + record.override)
        if record.fallback:
            add("fallback:" + record.fallback)
