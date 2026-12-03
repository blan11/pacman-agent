"""Defense skill: intercept invaders using the team's beliefs, patrol where attacks will come from.

- Invaders are known exactly by their public `is_pacman` flag; their position is exact when seen and
  the belief medoid otherwise (the tracker pins them on every eaten pellet).
- Interception races the invader to its exits and to our capsules (ctflab.tactics.interception):
  keep a trap closed while closing in; otherwise head for an ambush on its predicted greedy route
  (nearest pellets), else chase.
- Without invaders the defender patrols: `border` mirrors the likeliest attacker's entry point (belief
  medoid of each opponent ghost), `post` holds the coverage post that reaches the most of our food
  before the predicted attackers can (positional/chokepoint defense).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from ctflab.agents.skills.offense import retreat_step
from ctflab.agents.skills.situation import Situation
from ctflab.core.types import Position
from ctflab.maps import UNREACHABLE
from ctflab.tactics.interception import ambush_point, interception_step
from ctflab.tactics.navigation import bfs_path

BORDER = "border"
POST = "post"
CAPSULE_WEIGHT = 3  # a capsule counts as this many pellets when choosing a coverage post
AMBUSH_PELLETS = 3  # pellets of an invader's predicted greedy route considered for an ambush
RACE_MARGIN = 2  # pellets short of the win threshold at which an invader's load becomes an emergency


@dataclass(frozen=True)
class DefenseParams:
    patrol: str = BORDER  # BORDER or POST
    chase_uncertain: bool = True  # chase the medoid of a wide (uncertain) invader belief
    uncertain_support: int = 40  # belief support size above which an unseen invader counts as uncertain
    post_interval: int = 6  # own moves between coverage-post recomputations


def race_emergency(sit: Situation) -> bool:
    """The opponents win by banking what their invaders carry now (within RACE_MARGIN pellets).

    Returned and carried counts are public, even for unseen opponents. Every agent should defend.
    """
    obs = sit.obs
    returned = sum(obs.agents[e].num_returned for e in obs.opponents)
    carried = sum(obs.agents[e].num_carrying for e in sit.invaders())
    return carried > 0 and returned + carried >= sit.memory.win_threshold - RACE_MARGIN


def opportunistic_kill(sit: Situation) -> Optional[Position]:
    """An unscared ghost next to a visible invader eats it (every role does this)."""
    if not sit.at_home or sit.obs.me.scared_timer > 0:
        return None
    for e in sit.invaders():
        seen = sit.enemy_position(e)
        if seen is not None and sit.graph.distance(sit.me, seen) == 1:
            return seen
    return None


def coverage_post(sit: Situation, threats: Sequence[Position]) -> Position:
    """Cell of my side that reaches the most of our food before any threat can (fewest uncovered
    pellets, then smallest worst lateness). Chokepoints guarding many pellets win naturally."""
    graph = sit.graph
    home = sit.data.home_graph(sit.is_red)
    targets = list(sit.obs.food_to_defend) or list(sit.data.topology.home_border(sit.is_red))
    targets += sorted(sit.obs.capsules_to_defend) * CAPSULE_WEIGHT  # losing one scares both defenders
    if not threats:
        threats = [sit.obs.agents[e].start_position for e in sit.obs.opponents]
    rows = [graph.distances_from(t) for t in threats]
    threat_time = [min(row[graph.index[f]] for row in rows) for f in targets]
    food = [home.index[f] for f in targets]
    best: Optional[Tuple[int, int, Position]] = None
    for cell in home.cells:
        row = home.distances_from(cell)
        uncovered = 0
        worst = -(10**9)
        for f, t in zip(food, threat_time):
            lateness = row[f] - t
            uncovered += lateness > 0
            if lateness > worst:
                worst = lateness
        key = (uncovered, worst, cell)
        if best is None or key < best:
            best = key
    assert best is not None
    return best[2]


class Defender:
    """Stateful defending behaviour of one agent."""

    def __init__(self, params: DefenseParams) -> None:
        self.params = params
        self._post: Optional[Position] = None
        self._post_age = 0
        self._post_key: Tuple[int, ...] = ()

    def step(self, sit: Situation) -> Position:
        if not sit.at_home:  # e.g. a raider switching to defense: come home safely first
            return retreat_step(sit, sit.fields())
        kill = opportunistic_kill(sit)
        if kill is not None:
            return kill
        invader = self.choose_invader(sit)
        if invader is not None and self._engage(sit, invader):
            sit.memory.defending[sit.obs.index] = invader
            return self.intercept(sit, invader)
        sit.memory.defending.pop(sit.obs.index, None)
        return self._walk(sit, self.patrol_target(sit))

    def choose_invader(self, sit: Situation) -> Optional[int]:
        invaders = sit.invaders()
        if not invaders:
            return None
        mate_target = sit.memory.defending.get(sit.mate) if sit.mate != sit.obs.index else None
        row = sit.graph.distances_from(sit.me)
        index = sit.graph.index

        def priority(e: int) -> Tuple[int, int, int, int]:
            shared = int(e == mate_target and len(invaders) > 1)
            hidden = int(sit.enemy_position(e) is None)
            return (shared, hidden, -sit.obs.agents[e].num_carrying, row[index[sit.estimate(e)]])

        return min(invaders, key=lambda e: (priority(e), e))

    def intercept(self, sit: Situation, invader: int) -> Position:
        """Race the invader using distances within my own side (a defender must not cross)."""
        home = sit.data.home_graph(sit.is_red)
        target = sit.estimate(invader)
        graph = home
        if target not in home.index or home.distance(sit.me, target) >= UNREACHABLE:
            graph = sit.graph  # my side is split here: cutting through enemy land is the only way
            # (the one documented exception to 'defenders never cross')
        # Reaching one of our capsules is as decisive for the invader as escaping: race it there too.
        exits = (*sit.data.topology.home_border(sit.is_red), *sorted(sit.obs.capsules_to_defend))
        # Without a trap, meet it where its next pellets are instead of following it around a loop.
        ambush = ambush_point(graph, sit.me, target, sit.obs.food_to_defend, AMBUSH_PELLETS)
        if ambush is not None and graph.distance(sit.me, ambush) >= graph.distance(sit.me, target):
            ambush = None  # the invader itself is no farther: go for it
        return interception_step(
            graph, sit.me, target, exits, scared=sit.obs.me.scared_timer > 0, chase_target=ambush
        )

    def patrol_target(self, sit: Situation) -> Position:
        if self.params.patrol == POST:
            return self.post(sit)
        return self.border_watch(sit)

    def border_watch(self, sit: Situation) -> Position:
        """Home-border cell nearest to the likeliest attacker (the opponent ghost closest to our side)."""
        graph = sit.graph
        index = graph.index
        border = sit.data.topology.home_border(sit.is_red)
        candidates = [e for e in sit.obs.opponents if not sit.obs.agents[e].is_pacman] or list(
            sit.obs.opponents
        )
        best: Optional[Tuple[int, Position]] = None
        for e in candidates:
            row = graph.distances_from(sit.estimate(e))
            entry = min(border, key=lambda b: (row[index[b]], b))
            key = (row[index[entry]], entry)
            if best is None or key < best:
                best = key
        assert best is not None
        return best[1]

    def post(self, sit: Situation) -> Position:
        """Coverage post against the predicted attackers, refreshed every few moves or on food loss."""
        key = (len(sit.obs.food_to_defend), *sorted(sit.invaders()))
        self._post_age += 1
        if self._post is None or key != self._post_key or self._post_age >= self.params.post_interval:
            threats = [sit.estimate(e) for e in sit.obs.opponents]
            self._post = coverage_post(sit, threats)
            self._post_key = key
            self._post_age = 0
        return self._post

    def _engage(self, sit: Situation, invader: int) -> bool:
        if sit.enemy_position(invader) is not None or self.params.chase_uncertain:
            return True
        return not sit.beliefs[invader].is_uncertain(self.params.uncertain_support)

    def _walk(self, sit: Situation, target: Position) -> Position:
        """Shortest walk to `target` that never leaves my side."""
        home = sit.home_distance
        path = bfs_path(sit.graph, sit.me, [target], lambda cell, _step: home[cell] == 0)
        return path[0] if path else sit.me
