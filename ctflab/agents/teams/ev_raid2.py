"""P8 v2 Win-probability attacker: takes calculated risks where the worst case and the belief disagree.

P8 v1 (ev_raid, frozen) scored only pellets the worst-case survival floor had already made certain, so
its capture probabilities were 0 and it acted like P3 (experiments/2026-11-09_p8-ev-followup NOTES §1).
v2 decides with the belief itself:

- Risk levels: a pellet is a candidate at credible mass m (1.0 = worst case; 0.95; 0.85) when it is
  escapable from the m most likely cells of every unseen ghost (seen ghosts always count in full). The
  survival floor of the move then runs at the level of the chosen option, so the accepted risk is bounded.
- Capture probability of a plan: belief mass of the cells from which an unscared ghost reaches some cell
  of my route (to the pellet and on to the safer of the two nearest exits) no later than I do;
  independent across opponents.
- Utility = expected win probability: success adds the carried food (+1) to the score, failure loses it
  and the respawn walk; W(score difference) is logistic with a spread shrinking with the time left, so the
  attacker is risk-averse when ahead and risk-seeking when behind late. A success that reaches the
  winning total is worth a win. Opponents' carried food counts half against our score.
- Options each turn: bank (or keep waiting at home) vs continuing to the best candidates of each level;
  each candidate is labelled with the most cautious level at which it is safe. Reaching the winning total
  ends the game, so that success is valued by the final score. Probability sums use math.fsum (identical on
  every Python version, ISSUES I-25).
- Empty-handed with no pellet worth the risk: the nearest worst-case-safe capsule (as P8 v1), else wait.
- Waiting at home: at the entry with the most belief-discounted food nearby, weighted by the defenders'
  distance.
Identity invariant: the chosen option maximises that expected win probability (no fixed carry cap, no
fixed risk level); with an unseen defender improbably close it raids where the worst case would wait.
"""

from __future__ import annotations

import math
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.raiding import SpecialistRaider
from ctflab.agents.skills.situation import Fields, Situation
from ctflab.agents.skills.teamwork import anchor_formation
from ctflab.core.types import Position
from ctflab.maps import UNREACHABLE, MazeGraph
from ctflab.tactics.navigation import shortest_path

MASSES = (1.0, 0.95, 0.85)  # credible masses of an unseen ghost's belief treated as danger
PER_LEVEL = 4  # cheapest new candidates evaluated per risk level
EXITS = 2  # nearest home-border exits considered for the way back
RATE = 0.02  # points per own move: the value of time
DEATH_BASE = 1.0  # points lost on capture besides the respawn walk (tempo, the defender's free turns)
SPREAD = 4.0  # spread of the final score difference over a full game (points)
FULL_GAME = 300  # own moves in a game
MIN_SPREAD = 0.5
OPP_BANK = 0.5  # share of the opponents' carried food expected to be banked
RISK_RADIUS = 4

Route = List[Tuple[int, int]]  # (cell index, my move count when I stand there), enemy side only


class Decision(NamedTuple):
    utility: float
    goal: Optional[Position]  # None: bank (or keep waiting at home)
    mass: float


def threatened(graph: MazeGraph, route: Route, timer: int) -> Dict[int, int]:
    """Cells from which a ghost scared for `timer` more moves reaches some route cell no later than I do
    (mapped to the spare moves). Multi-source BFS where each route cell starts with my arrival time."""
    budgets: Dict[int, int] = {}
    for i, k in route:
        if k > timer and k > budgets.get(i, -1):
            budgets[i] = k
    if not budgets:
        return {}
    best = dict(budgets)
    buckets: List[List[int]] = [[] for _ in range(max(budgets.values()) + 1)]
    for i, k in budgets.items():
        buckets[k].append(i)
    neighbors = graph.neighbors
    for b in range(len(buckets) - 1, 0, -1):
        for u in buckets[b]:
            if best[u] != b:
                continue
            for v in neighbors[u]:
                if best.get(v, -1) < b - 1:
                    best[v] = b - 1
                    buckets[b - 1].append(v)
    return best


def win_probability(difference: float, moves_left: int) -> float:
    """Logistic chance of winning with this score difference and time left (a tie is worth 0.5)."""
    spread = SPREAD * math.sqrt(max(moves_left, 0) / FULL_GAME) + MIN_SPREAD
    z = difference / spread
    if z < -40:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


class WinEVRaider(SpecialistRaider):
    masses: Tuple[float, ...] = MASSES
    rate = RATE
    death_base = DEATH_BASE

    def __init__(self) -> None:
        super().__init__()
        self._key: Tuple[int, Position] = (-1, (-1, -1))
        self._decision = Decision(0.0, None, 1.0)
        self._risk_turn = -1
        self._risk: Dict[Position, float] = {}

    # --- identity hooks ------------------------------------------------------------------------

    def hidden_mass(self, sit: Situation) -> float:
        return self.decide(sit).mass

    def should_bank(self, sit: Situation, fields: Fields) -> bool:
        return self.decide(sit).goal is None

    def choose_goal(self, sit: Situation, fields: Fields) -> Optional[Position]:
        goal = self.decide(sit).goal
        if goal is None and sit.obs.me.num_carrying == 0:
            return self.reachable_capsule(sit, fields)
        return goal

    # --- the decision --------------------------------------------------------------------------

    def decide(self, sit: Situation) -> Decision:
        """Best option this turn by expected win probability (computed once per turn)."""
        key = (sit.obs.plies_left, sit.me)
        if self._key == key:
            return self._decision
        self._key = key
        options = self.options(sit)
        best = options[0]
        for option in options[1:]:
            if option.utility > best.utility:  # ties keep the safer, earlier option
                best = option
        self._decision = best
        return best

    def options(self, sit: Situation) -> List[Decision]:
        """Banking (or waiting at home) first, then the candidates of each risk level."""
        obs = sit.obs
        carrying = obs.me.num_carrying
        difference = obs.score - OPP_BANK * sum(obs.agents[e].num_carrying for e in obs.opponents)
        returned = sum(obs.agents[i].num_returned for i in obs.team)
        left = sit.moves_left
        respawn = sit.graph.distance(obs.me.start_position, sit.me)
        fail = win_probability(difference - self.rate * respawn - self.death_base, left)

        def success(food: int, moves: int) -> float:
            if returned + food >= sit.memory.win_threshold:  # the game ends; the score decides
                final = obs.score + food
                return 1.0 if final > 0 else (0.5 if final == 0 else 0.0)
            return win_probability(difference + food - self.rate * moves, left - moves)

        if sit.at_home:
            options = [Decision(win_probability(difference, left), None, 1.0)]
        else:
            p = self._route_risk(sit, [])
            home = sit.home_distance[sit.my_index]
            options = [Decision((1 - p) * success(carrying, home) + p * fail, None, self._bank_mass(sit))]
        index = sit.graph.index
        mate = self.mate_claim(sit)
        seen = set()
        strictest: Dict[Position, float] = {}  # the most cautious level at which a pellet is safe
        regions: object = None
        for mass in self.masses:
            level = tuple(frozenset(sit.possible_cells(e, mass)) for e in obs.opponents)
            if level == regions:  # same cells as the previous level (e.g. ghosts seen): same candidates
                continue
            regions = level
            fields = sit.fields(mass, self.margin)
            safe = self.safe_food(sit, fields)
            for f in safe:
                strictest.setdefault(f, mass)
            fresh = sorted(
                (f for f in safe if f not in seen and f != mate),
                key=lambda f: (safe[f] + sit.home_distance[index[f]], f),
            )[:PER_LEVEL]
            for f in fresh:
                seen.add(f)
                p = self._route_risk(sit, [f])
                moves = safe[f] + sit.home_distance[index[f]]
                options.append(Decision((1 - p) * success(carrying + 1, moves) + p * fail, f, strictest[f]))
        return options

    def _bank_mass(self, sit: Situation) -> float:
        """The most cautious level under which my position is still escapable (else the boldest)."""
        for mass in self.masses:
            if sit.fields(mass, self.margin).deadlines[sit.my_index] >= 0:
                return mass
        return self.masses[-1]

    def _route_risk(self, sit: Situation, waypoints: Sequence[Position]) -> float:
        """Capture probability of walking through `waypoints` and on to the safer of the nearest exits."""
        graph = sit.graph
        cells: List[Position] = []
        here = sit.me
        for target in waypoints:
            cells += shortest_path(graph, here, target)
            here = target
        row = graph.distances_from(here)
        border = sit.data.topology.home_border(sit.is_red)
        exits = sorted(border, key=lambda b: (row[graph.index[b]], b))[:EXITS]
        return min(self.capture_probability(sit, cells + shortest_path(graph, here, e)) for e in exits)

    def capture_probability(self, sit: Situation, cells: List[Position]) -> float:
        graph = sit.graph
        home = sit.home_distance
        route = [(graph.index[c], k) for k, c in enumerate(cells, 1) if home[graph.index[c]] > 0]
        if not route:
            return 0.0
        survive = 1.0
        for e in self.unscared_ghosts(sit, within=route[-1][1]):
            seen = sit.enemy_position(e)
            cells_p: Dict[Position, float] = {seen: 1.0} if seen is not None else sit.beliefs[e].probabilities
            threat = threatened(graph, route, sit.obs.agents[e].scared_timer)
            caught = math.fsum(p for cell, p in cells_p.items() if graph.index[cell] in threat)
            survive *= 1.0 - min(1.0, caught)
        return 1.0 - survive

    # --- waiting -------------------------------------------------------------------------------

    def entry_value(self, sit: Situation, entry: Position) -> Optional[float]:
        """Wait where the belief-discounted food value is highest: sum of (1 - risk) / distance."""
        risk = self._pellet_risk(sit)
        row = sit.graph.distances_from(entry)
        index = sit.graph.index
        return math.fsum(
            (1.0 - r) / (1.0 + row[index[f]]) for f, r in risk.items() if row[index[f]] < UNREACHABLE
        )

    def _pellet_risk(self, sit: Situation) -> Dict[Position, float]:
        """P(an unscared ghost within 4 moves) per pellet, computed once per turn."""
        if self._risk_turn != self.moves:
            ghosts = self.unscared_ghosts(sit, RISK_RADIUS)
            self._risk = {
                f: min(
                    1.0,
                    math.fsum(sit.beliefs[e].danger_probability(sit.graph, f, RISK_RADIUS) for e in ghosts),
                )
                for f in sit.obs.food_to_eat
            }
            self._risk_turn = self.moves
        return self._risk


SPECS = (
    TeamSpec(
        "p8_ev2",
        "P8 v2 win-probability attacker (belief-level risk choice, expected win utility) + interceptor.",
        anchor_formation(WinEVRaider),
    ),
)
