"""P8 Expected-value attacker: decides continue-or-bank by an explicit capture-probability utility.

- P(capture) of a route (my path to a pellet and on to the nearest home-border cell) comes from the
  team's beliefs: the probability mass of cells from which an unscared ghost reaches some route cell
  no later than I do (seen ghosts count with certainty); independent across opponents.
- Utility of a plan carrying c pellets: (1 - p)·value - p·(λ·c + death cost) - τ·moves. Each turn the
  raider compares banking now with continuing to each of its 6 cheapest safe pellets and does the best.
- Risk tolerance λ follows score and time: high when ahead (protect the lead), low when behind late
  (gamble); behind in the last 100 moves it also treats only 80 % of an unseen ghost's belief as danger.
- Waiting at home: at the entry with the most belief-discounted food nearby (sum of
  (1 - P(ghost near)) / distance), weighted by the defenders' distance.
Identity invariant: every continue/bank decision is the argmax of that utility (no fixed carry cap).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.raiding import SpecialistRaider
from ctflab.agents.skills.situation import Fields, Situation
from ctflab.agents.skills.teamwork import anchor_formation, duo_formation
from ctflab.core.types import Position
from ctflab.tactics.navigation import shortest_path

CANDIDATES = 6
DEATH_COST = 2.0  # pellets-equivalent of the respawn walk
TIME_COST = 0.05  # pellets-equivalent of one move
LATE_MOVES = 100
RISK_RADIUS = 4
GAMBLE_MASS = 0.8

Route = List[Tuple[int, int]]  # (cell index, my move count when I stand there), enemy side only


class EVRaider(SpecialistRaider):
    def __init__(self) -> None:
        super().__init__()
        self._turn = -1
        self._best: Optional[Tuple[float, Position]] = None
        self._bank = 0.0
        self._risk_turn = -1
        self._risk: Dict[Position, float] = {}

    def risk_aversion(self, sit: Situation) -> float:
        late = sit.moves_left <= LATE_MOVES
        if sit.obs.score > 0:
            return 2.0 if late else 1.5
        if sit.obs.score < 0:
            return 0.3 if late else 0.8
        return 1.0

    def hidden_mass(self, sit: Situation) -> float:
        behind_late = sit.obs.score < 0 and sit.moves_left <= LATE_MOVES
        return GAMBLE_MASS if behind_late else 1.0

    def should_bank(self, sit: Situation, fields: Fields) -> bool:
        self._evaluate(sit, fields)
        return self._best is None or self._bank >= self._best[0]

    def choose_goal(self, sit: Situation, fields: Fields) -> Optional[Position]:
        self._evaluate(sit, fields)
        if self._best is None:
            return self.reachable_capsule(sit, fields)
        return self._best[1]

    # --- utility -------------------------------------------------------------------------------

    def _evaluate(self, sit: Situation, fields: Fields) -> None:
        if self._turn == self.moves:
            return
        self._turn = self.moves
        carrying = sit.obs.me.num_carrying
        aversion = self.risk_aversion(sit)
        index = sit.graph.index
        safe = self.safe_food(sit, fields)
        mate = self.mate_claim(sit)
        reach = safe  # contested pellets as candidates: +8 vs R2 but -7 vs R1 in paired A/B (rejected)
        ranked = sorted(
            (f for f in reach if f != mate), key=lambda f: (reach[f] + sit.home_distance[index[f]], f)
        )[:CANDIDATES]
        bank_route = self._route(sit, [sit.me])
        p_bank = self.capture_probability(sit, bank_route)
        home = sit.home_distance[sit.my_index]
        self._bank = (1 - p_bank) * carrying - p_bank * (aversion * carrying + DEATH_COST) - TIME_COST * home
        self._best = None
        for f in ranked:
            route = self._route(sit, [sit.me, f])
            p = self.capture_probability(sit, route)
            moves = reach[f] + sit.home_distance[index[f]]
            value = (1 - p) * (carrying + 1) - p * (aversion * carrying + DEATH_COST) - TIME_COST * moves
            if self._best is None or (value, f) > self._best:
                self._best = (value, f)

    def _route(self, sit: Situation, waypoints: Sequence[Position]) -> Route:
        """Enemy-side cells of the walk through `waypoints` and on to the nearest home-border cell."""
        graph = sit.graph
        last = waypoints[-1]
        border = sit.data.topology.home_border(sit.is_red)
        row = graph.distances_from(last)
        exit_cell = min(border, key=lambda b: (row[graph.index[b]], b))
        cells: List[Position] = []
        here = waypoints[0]
        for target in (*waypoints[1:], exit_cell):
            cells += shortest_path(graph, here, target)
            here = target
        home = sit.home_distance
        return [(graph.index[c], k) for k, c in enumerate(cells, 1) if home[graph.index[c]] > 0]

    def capture_probability(self, sit: Situation, route: Route) -> float:
        if not route:
            return 0.0
        graph = sit.graph
        survive = 1.0
        for e in self.unscared_ghosts(sit, within=max(k for _, k in route)):
            timer = sit.obs.agents[e].scared_timer
            seen = sit.enemy_position(e)
            cells: Dict[Position, float] = {seen: 1.0} if seen is not None else sit.beliefs[e].probabilities
            caught = 0.0
            for cell, probability in cells.items():
                row = graph.distances_from(cell)
                if any(k > timer and row[i] <= k for i, k in route):
                    caught += probability
            survive *= 1.0 - min(1.0, caught)
        return 1.0 - survive

    def entry_value(self, sit: Situation, entry: Position) -> Optional[float]:
        """Wait where the belief-discounted food value is highest: sum of (1 - risk) / distance."""
        risk = self._pellet_risk(sit)
        row = sit.graph.distances_from(entry)
        index = sit.graph.index
        return sum((1.0 - r) / (1.0 + row[index[f]]) for f, r in risk.items())

    def _pellet_risk(self, sit: Situation) -> Dict[Position, float]:
        """P(an unscared ghost within 4 moves) per pellet, computed once per turn."""
        if self._risk_turn != self.moves:
            ghosts = self.unscared_ghosts(sit, RISK_RADIUS)
            self._risk = {
                f: min(1.0, sum(sit.beliefs[e].danger_probability(sit.graph, f, RISK_RADIUS) for e in ghosts))
                for f in sit.obs.food_to_eat
            }
            self._risk_turn = self.moves
        return self._risk


SPECS = (
    TeamSpec(
        "p8_ev",
        "P8 expected-value attacker (continue vs bank by belief capture probability) + interceptor.",
        anchor_formation(EVRaider),
    ),
    TeamSpec(
        "p8_ev_duo",
        "P8 expected-value attackers x2 (never the same pellet) with one situational defender.",
        duo_formation(EVRaider),
    ),
)
