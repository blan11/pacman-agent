"""Observation-only defense options for the frozen CMDP policy."""
from ctflab.agents.skills.defense import AMBUSH_PELLETS, Defender, race_emergency
from ctflab.agents.skills.guarding import SpecialistDefender, return_cut
from ctflab.agents.skills.target_agent import Executor as FrozenExecutor, INTERCEPTOR, TargetAgent
from ctflab.learning.targets import INTERCEPT, Key
from ctflab.maps import UNREACHABLE
from ctflab.tactics.interception import ambush_point, escape_lead, interception_step

from .pursuit import CACHE_KEY, build_cache

CUT_SHARE = 0.5
GRACE = 2
NO_PROGRESS = 12
CAP = 30
COOLDOWN = 8
FRESH_PLIES = 4
CLAIMS = "cmdp_def.capture"


def interception_geometry(sit, target):
    home = sit.data.home_graph(sit.is_red)
    graph = home
    if target not in home.index or home.distance(sit.me, target) >= UNREACHABLE:
        graph = sit.graph
    border = sit.data.topology.home_border(sit.is_red)
    capsules = tuple(sorted(sit.obs.capsules_to_defend))
    return graph, border, capsules


def trap_move(graph, me, target, exits, scared):
    options = (*graph.neighbors_of(me), me)
    if not scared and target in options:
        return target
    candidates = [c for c in options if not scared or graph.distance(c, target) >= 2] or [me]
    margin = {c: -escape_lead(graph, c, target, exits) for c in candidates}
    trapping = [c for c in candidates if margin[c] >= 0]
    return min(trapping, default=None, key=lambda c: (-margin[c], graph.distance(c, target), c))


def capsule_cut(graph, me, invader, border, capsules):
    distance_to_border = min(graph.distance(invader, b) for b in border)
    eligible = []
    for capsule in capsules:
        theirs = graph.distance(invader, capsule)
        margin = theirs - graph.distance(me, capsule)
        if theirs < distance_to_border and margin >= 0:
            eligible.append((theirs, -margin, capsule))
    return min(eligible)[2] if eligible else None


class ExitHoldingDefender(Defender):
    def __init__(self, mode="off", tables=None):
        super().__init__(INTERCEPTOR)
        self.mode = mode
        self.tables = tables
        self.cut_walker = SpecialistDefender()

    def intercept(self, sit, invader):
        if self.mode != "off":
            pos = sit.enemy_position(invader)
            if pos is not None and sit.obs.me.scared_timer == 0:
                home = sit.data.home_graph(sit.is_red)
                if sit.me in home.index and pos in home.index and home.distance(sit.me, pos) < UNREACHABLE:
                    capsules = frozenset(sit.obs.capsules_to_defend)
                    table = self.tables.get(capsules)
                    if table is not None and pos not in capsules:
                        move = table.policy(home, sit.me, pos, self.mode)
                        if move is not None:
                            return move
        target = sit.estimate(invader)
        graph, border, capsules = interception_geometry(sit, target)
        exits = (*border, *capsules)
        scared = sit.obs.me.scared_timer > 0
        hold = trap_move(graph, sit.me, target, exits, scared)
        if hold is not None:
            return hold
        ambush = ambush_point(graph, sit.me, target, sit.obs.food_to_defend, AMBUSH_PELLETS)
        if ambush is not None and graph.distance(sit.me, ambush) < graph.distance(sit.me, target):
            return interception_step(graph, sit.me, target, exits, scared, chase_target=ambush)
        cut = capsule_cut(graph, sit.me, target, border, capsules)
        if cut is None:
            cut = return_cut(sit, self.cut_walker, target, CUT_SHARE)
        if cut is not None:
            return self.cut_walker.walk(sit, cut)
        return interception_step(graph, sit.me, target, exits, scared, chase_target=None)


class Executor(FrozenExecutor):
    def __init__(self, guards, mode="off", tables=None):
        super().__init__(guards)
        self.helper = ExitHoldingDefender(mode, tables)


class DefensiveTargetAgent(TargetAgent):
    def __init__(self, scorer, guards, *, exit_hold, capture_commit, active_intercept="off"):
        super().__init__(scorer, guards)
        self.exit_hold = exit_hold
        self.capture_commit = capture_commit
        self.active_intercept = active_intercept
        self.claims = None
        self.invader = None
        self.age = 0
        self.turn = 0
        self.trap_failures = 0
        self.stalled = 0
        self.best = None
        self.cooldown = {}
        self.commitment_record = {"invader": None, "age": 0, "release_reason": None}

    def setup(self, layout, observation, context):
        super().setup(layout, observation, context)
        if self.exit_hold:
            tables = None
            if self.active_intercept != "off":
                tables = context.blackboard.get(CACHE_KEY)
                if tables is None:
                    tables = build_cache(layout, context.is_red, observation.capsules_to_defend)
                    context.blackboard[CACHE_KEY] = tables
            self.executor = Executor(self.executor.guards, self.active_intercept, tables)
        if self.capture_commit:
            self.claims = context.blackboard.setdefault(CLAIMS, {})

    def _release(self, sit, reason):
        self.commitment_record = {"invader": self.invader, "age": self.age, "release_reason": reason}
        self.cooldown[self.invader] = self.turn + COOLDOWN
        self.claims.pop(sit.obs.index, None)
        self.invader = None
        self.age = self.trap_failures = self.stalled = 0
        self.best = None

    def _quality(self, sit, target):
        graph, border, capsules = interception_geometry(sit, target)
        return -escape_lead(graph, sit.me, target, (*border, *capsules)), -graph.distance(sit.me, target)

    def _fresh_mate(self, sit, invader):
        claim = self.claims.get(sit.mate)
        return claim is not None and claim[0] == invader and 0 <= claim[1] - sit.obs.plies_left <= FRESH_PLIES

    def _maintain(self, sit, race):
        invader = self.invader
        if race:
            return "race"
        if sit.obs.me.scared_timer > 0:
            return "scared"
        if not sit.obs.agents[invader].is_pacman:
            return "left_or_died"
        if self._fresh_mate(sit, invader) and sit.mate < sit.obs.index:
            return "teammate"
        if self.age >= CAP:
            return "cap"
        quality = self._quality(sit, sit.estimate(invader))
        self.trap_failures = self.trap_failures + 1 if quality[0] < 0 else 0
        if self.trap_failures >= GRACE:
            return "trap_lost"
        if quality > self.best:
            self.best = quality
            self.stalled = 0
        else:
            self.stalled += 1
        if self.stalled >= NO_PROGRESS:
            return "no_progress"
        return None

    def _start(self, sit):
        me = sit.obs.me
        if not sit.at_home or me.scared_timer or me.num_carrying:
            return
        options = []
        for invader in sit.invaders():
            target = sit.enemy_position(invader)
            if target is None or self.turn <= self.cooldown.get(invader, 0) or self._fresh_mate(sit, invader):
                continue
            quality = self._quality(sit, target)
            if quality[0] >= 0:
                options.append((invader, quality))
        if options:
            # Use the frozen defender's invader ordering on the eligible subset.
            eligible = {invader: quality for invader, quality in options}
            mate_target = sit.memory.defending.get(sit.mate)
            chosen = min(eligible, key=lambda invader: (
                invader == mate_target and len(eligible) > 1,
                -sit.obs.agents[invader].num_carrying,
                sit.graph.distance(sit.me, sit.estimate(invader)),
                invader,
            ))
            self.invader, self.best = chosen, eligible[chosen]

    def _execute(self, sit, proposed):
        if not self.capture_commit:
            return super()._execute(sit, proposed)
        self.turn += 1
        self.commitment_record = {"invader": None, "age": 0, "release_reason": None}
        race = race_emergency(sit)
        if self.invader is not None:
            reason = self._maintain(sit, race)
            if reason is not None:
                self._release(sit, reason)
        if race:
            return super()._execute(sit, proposed)
        if self.invader is None:
            self._start(sit)
        if self.invader is None:
            return super()._execute(sit, proposed)
        self.age += 1
        self.claims[sit.obs.index] = (self.invader, sit.obs.plies_left)
        self.commitment_record.update(invader=self.invader, age=self.age)
        key = Key(INTERCEPT, sit.estimate(self.invader), self.invader)
        return self.executor.run(sit, key, self.memory)._replace(override="capture")
