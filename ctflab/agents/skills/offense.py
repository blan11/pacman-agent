"""Offense skill: raid food behind a worst-case survival floor, bank, use capsules, avoid loops.

Survival floor (every attacker, ADR-0011): each move goes to a cell from which home (or a capsule)
can still be reached safely, deadlines[next] >= 1 (the deadlines include the team's margin), with
danger computed from every cell an
opponent could occupy (belief support, ADR-0010). By induction an escape route exists on every turn
as long as the support contains the truth: the route kept open by this move is still open next turn.

Targets are preferences on top of that floor. A pellet with an escapable route (arrivals finite) is
`safe`; any other pellet is `contested`: allowed up to `contested_depth`, at a penalty that grows with
the belief probability of an unscared ghost near it. Re-planning every turn lets an attacker press a
contested pellet and back off the moment a ghost closes in. Strategy lives in `OffenseParams`.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

from ctflab.agents.skills.situation import Fields, Situation
from ctflab.core.types import Position
from ctflab.maps import UNREACHABLE
from ctflab.tactics.navigation import bfs_path, next_step

_HISTORY = 20  # own moves remembered for loop detection
_STUCK_VISITS = 4  # visits of one cell within the history without progress = a loop
_BAN_MOVES = 30  # own moves a target stays excluded after a loop on it
_SLACK_CAP = 10  # slack beyond this many moves adds no preference
_PROBE_COMMIT = 12  # own moves a probe entry is kept before it is reconsidered
_PROBE_CAP = 30  # danger beyond this many moves adds no probe preference


@dataclass(frozen=True)
class OffenseParams:
    carry_limit: int = 5  # bank once carrying this much
    margin: int = 0  # extra moves of slack on every escape check
    entry_slack: int = 1  # extra slack demanded to step from home into enemy land (damps in-out dances)
    hidden_mass: float = 1.0  # belief mass of unseen opponents treated as dangerous (1.0 = worst case)
    retreat_slack: int = 2  # carrying and my escape deadline <= this: bank now
    contested_depth: int = 99  # contested pellets allowed up to this many moves from home (-1: none)
    contest_penalty: float = 4.0  # penalty of a contested pellet ...
    risk_weight: float = 6.0  # ... plus this times P(an unscared ghost within risk_radius of it)
    risk_radius: int = 4
    cluster_weight: float = 0.0  # bonus per food within cluster_radius of a target
    cluster_radius: int = 3
    depth_weight: float = 0.0  # penalty per move between the target and home
    slack_weight: float = 0.0  # bonus per move of escape slack at a safe target (capped)
    split_weight: float = (
        0.0  # penalty for food the attacking teammate is closer to or crowds (< 0: converge)
    )
    split_radius: int = 3  # pellets this close to the teammate's target count as crowded
    eager_capsule: bool = False  # take a reachable capsule early to open up deep food
    eager_capsule_range: int = 12
    hunt_range: int = 0  # chase visible scared ghosts this close (0 = never)
    cheap_bank: bool = True  # drop food off when home is right next to me and food is not
    hysteresis: float = 2.0  # keep the current target unless another scores this much better
    jitter: float = 1.0  # seeded random preference noise (< hysteresis): varied but stable choices


def safe_moves(sit: Situation, fields: Fields, entry_slack: int = 0) -> List[Position]:
    """Neighbouring cells (and staying) from which an escape still exists after this move.

    The safety margin is already part of `fields` (Situation.fields). Stepping from my side into
    enemy land additionally needs `entry_slack` spare moves.
    """
    index = sit.graph.index
    home = sit.home_distance
    options = (*sit.graph.neighbors_of(sit.me), sit.me)
    extra = entry_slack if sit.at_home else 0
    return [c for c in options if fields.deadlines[index[c]] >= 1 + (extra if home[index[c]] > 0 else 0)]


def toward(sit: Situation, fields: Fields, moves: List[Position], goal: Position) -> Position:
    """The safe move closest to `goal` (ties: more escape slack, then position)."""
    row = sit.graph.distances_from(goal)
    index = sit.graph.index
    return min(moves, key=lambda c: (row[index[c]], -fields.deadlines[index[c]], c))


def retreat_step(sit: Situation, fields: Fields) -> Position:
    """Head home (or to a capsule) on an escapable route; with none, delay capture as long as possible."""
    if sit.at_home:
        return sit.me
    deadlines = fields.deadlines
    goals = list(sit.data.topology.home_border(sit.is_red))
    for targets in (goals, list(sit.obs.capsules_to_eat)):
        if not targets:
            continue
        path = bfs_path(sit.graph, sit.me, targets, lambda cell, step: step <= deadlines[cell])
        if path:
            return path[0]
    index = sit.graph.index
    options = (*sit.graph.neighbors_of(sit.me), sit.me)
    return max(
        options,
        key=lambda c: (deadlines[index[c]], fields.danger[index[c]], -sit.home_distance[index[c]], c),
    )


class Attacker:
    """Stateful raiding behaviour of one agent (target commitment, loop memory)."""

    def __init__(self, params: OffenseParams) -> None:
        self.params = params
        self.target: Optional[Position] = None
        self._history: Deque[Position] = deque(maxlen=_HISTORY)
        self._progress: Tuple[int, int, int] = (-1, -1, -1)
        self._banned: Dict[Position, int] = {}
        self._moves = 0
        self._jitter: Dict[Position, float] = {}
        self._probe: Optional[Position] = None
        self._probe_until = 0
        self._banking = False  # committed to bank the current load (cleared once home)
        self._rng = random.Random(0)

    def setup(self, rng: random.Random) -> None:
        self._rng = rng

    def probe(self, sit: Situation) -> Position:
        """On my side with nothing to raid: go to the border entry where I beat the defenders by the
        most moves, keep it for a while, then shuttle to another one. A mirroring defender must follow,
        which opens entries elsewhere (for me or my teammate) instead of letting it camp."""
        p = self.params
        fields = sit.fields(p.hidden_mass, p.margin)
        graph = sit.graph
        index = graph.index
        if self._probing(sit):
            assert self._probe is not None
            return self._walk_home_side(sit, fields, self._probe)
        border = sit.data.topology.home_border(sit.is_red)
        if sit.me in border and self._exposure(sit, fields, sit.me) >= _PROBE_CAP:
            return sit.me  # nothing guards this entry: shuttling elsewhere would only waste moves
        row = graph.distances_from(sit.me)
        best: Tuple[float, Position] = (float("-inf"), sit.me)
        for b in border:
            if b == self._probe:
                continue
            score = self._exposure(sit, fields, b) - row[index[b]] + self._rng.random() * p.jitter
            if (score, b) > best:
                best = (score, b)
        self._probe = best[1]
        self._probe_until = self._moves + _PROBE_COMMIT
        sit.memory.claims.pop(sit.obs.index, None)
        return self._walk_home_side(sit, fields, best[1])

    def _walk_home_side(self, sit: Situation, fields: Fields, target: Position) -> Position:
        """Walk along my own side to a border cell (the full-maze shortest path may cut through enemy
        land); fall back to the safe move closest to it if my side does not connect the two."""
        home = sit.data.home_graph(sit.is_red)
        if sit.me in home.index and home.distance(sit.me, target) < UNREACHABLE:
            return next_step(home, sit.me, target)
        moves = safe_moves(sit, fields, self.params.entry_slack)
        return toward(sit, fields, moves, target) if moves else sit.me

    @staticmethod
    def _exposure(sit: Situation, fields: Fields, border_cell: Position) -> int:
        """Moves before an opponent could stand on the enemy cells next to `border_cell` (capped)."""
        index = sit.graph.index
        entries = [n for n in sit.graph.neighbors_of(border_cell) if sit.home_distance[index[n]] > 0]
        return min(max((fields.danger[index[n]] for n in entries), default=0), _PROBE_CAP)

    def _probing(self, sit: Situation) -> bool:
        """A committed probe toward another border entry is still under way."""
        active = self._probe is not None and self._probe != sit.me and self._moves < self._probe_until
        return sit.at_home and active

    def finished(self, sit: Situation) -> bool:
        """Nothing left worth raiding: the last two pellets can never be needed to win."""
        return len(sit.obs.food_to_eat) <= 2

    def step(self, sit: Situation) -> Optional[Position]:
        """Next cell, or None when offense has nothing useful to do from my own side."""
        p = self.params
        fields = sit.fields(p.hidden_mass, p.margin)
        sit.memory.defending.pop(sit.obs.index, None)  # attacking: no longer covering an invader
        self._track(sit)
        moves = safe_moves(sit, fields, p.entry_slack)
        if not moves:  # caught in the open (an unmodelled event): run for it
            return self._drop_target(sit, retreat_step(sit, fields))
        if self.finished(sit):
            return self._drop_target(sit, None if sit.at_home else retreat_step(sit, fields))
        if sit.at_home or sit.obs.me.num_carrying == 0:
            self._banking = False
        targets = self._food_targets(sit, fields)
        if not self._banking and sit.obs.me.num_carrying > 0 and not sit.at_home:
            self._banking = self._should_bank(sit, fields, targets)
        if self._banking:  # committed until home: re-deciding every move makes agents dither
            return self._drop_target(sit, retreat_step(sit, fields))
        if self._probing(sit) and not any(fields.arrivals[sit.graph.index[f]] < UNREACHABLE for f in targets):
            return self.probe(sit)  # finish the committed probe: alternating with targeting makes loops
        goal = self._hunt(sit, fields) or self._capsule(sit, fields, targets) or self._choose(targets)
        if goal is None:
            return self._drop_target(sit, None if sit.at_home else retreat_step(sit, fields))
        self.target = goal
        sit.memory.claims[sit.obs.index] = goal
        step = toward(sit, fields, moves, goal)
        if step == sit.me and sit.at_home:  # blocked at the border: shift entries instead of camping
            return self.probe(sit)
        return step

    # --- decisions ---------------------------------------------------------------------------

    def _should_bank(self, sit: Situation, fields: Fields, targets: Dict[Position, float]) -> bool:
        p = self.params
        carrying = sit.obs.me.num_carrying
        if carrying >= p.carry_limit or not targets:
            return True
        returned = sum(sit.obs.agents[i].num_returned for i in sit.obs.team)
        if returned + carrying >= sit.memory.win_threshold:  # banking this load wins the game
            return True
        if fields.deadlines[sit.my_index] <= p.retreat_slack:
            return True
        if p.cheap_bank and carrying >= 2:
            home = sit.home_distance[sit.my_index]
            row = sit.graph.distances_from(sit.me)
            nearest = min(row[sit.graph.index[f]] for f in targets)
            return home <= 2 and nearest >= 2 * home + 3
        return False

    def _food_targets(self, sit: Situation, fields: Fields) -> Dict[Position, float]:
        p = self.params
        graph = sit.graph
        index = graph.index
        my_row = graph.distances_from(sit.me)
        mate_position = sit.obs.agents[sit.mate].position or sit.me
        mate_row = graph.distances_from(mate_position)
        mate_attacking = sit.mate != sit.obs.index and sit.mate in sit.memory.claims
        mate_target = sit.memory.claims.get(sit.mate) if mate_attacking else None
        crowd_row = graph.distances_from(mate_target) if mate_target is not None and p.split_weight else None
        hunters = [
            e
            for e in sit.obs.opponents
            if not sit.obs.agents[e].is_pacman and sit.obs.agents[e].scared_timer <= p.risk_radius
        ]
        food = sit.obs.food_to_eat
        scores: Dict[Position, float] = {}
        for f in food:
            i = index[f]
            if my_row[i] >= UNREACHABLE or self._banned.get(f, -1) > self._moves:
                continue
            if mate_attacking and p.split_weight and f == mate_target:
                continue
            score = -float(my_row[i]) - p.depth_weight * sit.home_distance[i]
            arrival = fields.arrivals[i]
            if arrival < UNREACHABLE:
                score += p.slack_weight * min(fields.deadlines[i] - arrival, _SLACK_CAP)
            elif sit.home_distance[i] > p.contested_depth:
                continue
            else:
                risk = sum(sit.beliefs[e].danger_probability(graph, f, p.risk_radius) for e in hunters)
                score -= p.contest_penalty + p.risk_weight * min(1.0, risk)
            if p.cluster_weight:
                row = graph.distances_from(f)
                nearby = sum(1 for g in food if g != f and row[index[g]] <= p.cluster_radius)
                score += p.cluster_weight * nearby
            if mate_attacking and p.split_weight:
                closer = mate_row[i] < my_row[i]
                crowded = crowd_row is not None and crowd_row[i] <= p.split_radius
                score -= p.split_weight * (closer or crowded)
            if p.jitter:
                score += self._jitter.setdefault(f, self._rng.random() * p.jitter)
            scores[f] = score
        return scores

    def _choose(self, targets: Dict[Position, float]) -> Optional[Position]:
        if not targets:
            return None
        best = max(targets, key=lambda f: (targets[f], f))
        current = self.target
        if current in targets and targets[current] + self.params.hysteresis >= targets[best]:
            return current
        return best

    def _hunt(self, sit: Situation, fields: Fields) -> Optional[Position]:
        """A visible scared ghost I can reach while it is still scared (eating it sends it home)."""
        p = self.params
        if p.hunt_range <= 0:
            return None
        best: Optional[Tuple[int, Position]] = None
        for e in sit.obs.opponents:
            view = sit.obs.agents[e]
            if view.position is None or view.is_pacman or view.scared_timer == 0:
                continue
            distance = fields.arrivals[sit.graph.index[view.position]]
            reachable = distance <= p.hunt_range and view.scared_timer > distance + 1
            if reachable and (best is None or (distance, view.position) < best):
                best = (distance, view.position)
        return best[1] if best is not None else None

    def _capsule(self, sit: Situation, fields: Fields, targets: Dict[Position, float]) -> Optional[Position]:
        """A safely reachable capsule when no pellet is safe (or early, for eager attackers)."""
        p = self.params
        if any(sit.obs.agents[e].scared_timer > 0 for e in sit.obs.opponents):
            return None  # the opponents are already scared: save the capsule
        index = sit.graph.index
        reachable = [
            (fields.arrivals[index[c]], c)
            for c in sit.obs.capsules_to_eat
            if fields.arrivals[index[c]] < UNREACHABLE
        ]
        if not reachable:
            return None
        arrival, capsule = min(reachable)
        has_safe_food = any(fields.arrivals[index[f]] < UNREACHABLE for f in targets)
        if not has_safe_food or (p.eager_capsule and arrival <= p.eager_capsule_range):
            return capsule
        return None

    # --- bookkeeping -------------------------------------------------------------------------

    def _track(self, sit: Situation) -> None:
        """Detect loops: the same cell visited repeatedly while nothing is eaten or banked."""
        self._moves += 1
        obs = sit.obs
        progress = (obs.me.num_carrying, obs.me.num_returned, len(obs.food_to_eat))
        if progress != self._progress:
            self._progress = progress
            self._history.clear()
            self._jitter.clear()
        self._history.append(sit.me)
        if self._history.count(sit.me) >= _STUCK_VISITS:
            if self.target is not None:
                self._banned[self.target] = self._moves + _BAN_MOVES
                self.target = None
            self._history.clear()

    def _drop_target(self, sit: Situation, step: Optional[Position]) -> Optional[Position]:
        self.target = None
        sit.memory.claims.pop(sit.obs.index, None)
        return step


class SpreadAttacker(Attacker):
    """`Attacker` whose border probe avoids entries near the teammate while both wait at home (coordinated
    entries, TS0 arm `spread`): the frozen probe score minus `spread` for border cells within `radius` moves
    of a teammate standing on our side. Used by T5 (`t5_combined`); the body repeats `Attacker.probe` on
    purpose so that the frozen `Attacker` path stays byte-for-byte unchanged."""

    spread = 12.0
    radius = 5

    def probe(self, sit: Situation) -> Position:
        p = self.params
        fields = sit.fields(p.hidden_mass, p.margin)
        graph = sit.graph
        index = graph.index
        if self._probing(sit):
            assert self._probe is not None
            return self._walk_home_side(sit, fields, self._probe)
        border = sit.data.topology.home_border(sit.is_red)
        if sit.me in border and self._exposure(sit, fields, sit.me) >= _PROBE_CAP:
            return sit.me
        mate = sit.obs.agents[sit.mate].position if sit.mate != sit.obs.index else None
        mate_home = mate is not None and sit.home_distance[index[mate]] == 0
        mate_row = graph.distances_from(mate) if mate_home and mate is not None else None
        row = graph.distances_from(sit.me)
        best: Tuple[float, Position] = (float("-inf"), sit.me)
        for b in border:
            if b == self._probe:
                continue
            score = self._exposure(sit, fields, b) - row[index[b]] + self._rng.random() * p.jitter
            if mate_row is not None and mate_row[index[b]] <= self.radius:
                score -= self.spread
            if (score, b) > best:
                best = (score, b)
        self._probe = best[1]
        self._probe_until = self._moves + _PROBE_COMMIT
        sit.memory.claims.pop(sit.obs.index, None)
        return self._walk_home_side(sit, fields, best[1])
