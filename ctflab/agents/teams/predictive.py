"""P12 Predictive Interceptor: be where they will be.

- Intent model per invader: a mixture of collectors — greedy (nearest pellet), cluster (pellets with many
  neighbours), deep (pellets far from the border) and shallow (pellets near the border: cautious bankers and
  nibblers) — whose weights are learned from the pellets the
  invader is seen to eat (Bayes update with a softmax choice model), plus a homeward model (its shortest
  way to the border) whose weight grows with the food it carries.
- Each model predicts a route (its next two targets, or the way home) with the invader's arrival time at
  every cell. The interceptor goes to the cell it reaches no later than the invader under the largest
  share of the mixture (earliest meeting first); it closes in only when the invader is within 4 moves.
  Without a cell it can reach first it waits on the invader's likely exit (never trails it).
- Without invaders it pre-positions on the predicted first route of the likeliest attacker: entry (the
  border cell nearest to its belief medoid), then the pellet a greedy collector takes first from there.
Identity invariant: while an invader is not within 4 moves, the target is a predicted meeting cell or exit,
never the invader's current cell.
"""

from __future__ import annotations

import math
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.guarding import Order, SpecialistDefender, pick_invader
from ctflab.agents.skills.situation import Situation
from ctflab.agents.skills.teamwork import guard_formation
from ctflab.core.types import Position
from ctflab.maps import UNREACHABLE
from ctflab.tactics.navigation import shortest_path

MODELS = ("greedy", "cluster", "deep", "shallow")
TEMPERATURE = 1.5  # softmax temperature of the choice model (moves)
CLUSTER_RADIUS = 3
CLUSTER_WEIGHT = 1.5  # moves a neighbouring pellet is worth to the cluster collector
DEPTH_WEIGHT = 0.7  # moves one step of depth is worth to the deep collector
HOME_CARRY = 4  # carrying this much: certainly heading home
STRIKE = 4  # an invader this close is pressed directly (2: -8 vs R3, -3 vs P2; NOTES §6)
FLOOR = 0.05  # likelihood floor in the Bayes update (a model is never ruled out)

Route = List[Tuple[Position, int]]  # (cell, invader's arrival time)


class PredictiveInterceptor(SpecialistDefender):
    strike = STRIKE

    def __init__(self) -> None:
        super().__init__()
        self.weights: Dict[int, Dict[str, float]] = {}
        self._last_food: FrozenSet[Position] = frozenset()
        self._last_cell: Dict[int, Position] = {}
        self._post: Optional[Position] = None
        self._density_key: FrozenSet[Position] = frozenset()
        self._density: Dict[Position, int] = {}

    def observe(self, sit: Situation) -> None:
        self.learn(sit)  # every turn, also when the frame retreats or eats (review finding)

    def decide(self, sit: Situation) -> Order:
        invader = pick_invader(sit, self)
        if invader is None:
            return Order(self.preposition(sit))
        cell = self.estimate(sit, invader)
        if sit.graph.distance(sit.me, cell) <= self.strike:
            return Order(cell, invader, close_in=True)
        return Order(self.meeting_cell(sit, invader, cell), invader)

    # --- learning ------------------------------------------------------------------------------

    def learn(self, sit: Situation) -> None:
        """Bayes update of each invader's collector weights from the pellets that disappeared."""
        food = frozenset(sit.obs.food_to_defend)
        eaten = sorted(self._last_food - food)
        previous = self._last_food
        for pellet in eaten:
            eater = min(
                (e for e in self._last_cell),
                key=lambda e: (sit.graph.distance(self._last_cell[e], pellet), e),
                default=None,
            )
            if eater is None:
                continue
            start = self._last_cell[eater]
            weights = self.weights.setdefault(eater, dict.fromkeys(MODELS, 1.0 / len(MODELS)))
            for model in MODELS:
                weights[model] *= FLOOR + self.choice_probability(sit, model, start, previous, pellet)
            total = math.fsum(weights.values())
            for model in MODELS:
                weights[model] /= total
            previous = previous - {pellet}
        self._last_food = food
        self._last_cell = {e: self.estimate(sit, e) for e in sit.invaders()}

    def scores(self, sit: Situation, model: str, start: Position, food: Sequence[Position]) -> List[float]:
        """Utility (in moves) of each pellet for one collector standing at `start`."""
        row = sit.graph.distances_from(start)
        index = sit.graph.index
        if model == "greedy":
            return [-float(row[index[f]]) for f in food]
        if model == "cluster":
            density = self.density(sit)
            return [-row[index[f]] + CLUSTER_WEIGHT * density.get(f, 0) for f in food]
        _, flows = self.side(sit)
        home = self.home(sit)
        sign = 1.0 if model == "deep" else -1.0  # shallow: the mirror image of deep
        return [-row[index[f]] + sign * DEPTH_WEIGHT * flows.dist[home.index[f]] for f in food]

    def density(self, sit: Situation) -> Dict[Position, int]:
        """Other defended pellets within CLUSTER_RADIUS moves of each pellet (once per food change)."""
        food = frozenset(sit.obs.food_to_defend) | self._last_food
        if food != self._density_key:
            home = self.home(sit)
            cells = sorted(food)
            self._density = {
                f: sum(1 for g in cells if g != f and home.distance(f, g) <= CLUSTER_RADIUS) for f in cells
            }
            self._density_key = food
        return self._density

    def choice_probability(
        self, sit: Situation, model: str, start: Position, food: FrozenSet[Position], pellet: Position
    ) -> float:
        options = sorted(food)
        if pellet not in food or not options:
            return 0.0
        values = self.scores(sit, model, start, options)
        top = max(values)
        exps = [math.exp((v - top) / TEMPERATURE) for v in values]
        return exps[options.index(pellet)] / math.fsum(exps)

    # --- prediction ----------------------------------------------------------------------------

    def routes(self, sit: Situation, invader: int, cell: Position) -> List[Tuple[float, Route]]:
        """(weight, route) of each model: next two targets, or the way home."""
        carrying = sit.obs.agents[invader].num_carrying
        homeward = min(1.0, carrying / HOME_CARRY)
        weights = self.weights.get(invader, dict.fromkeys(MODELS, 1.0 / len(MODELS)))
        routes: List[Tuple[float, Route]] = []
        food = sorted(sit.obs.food_to_defend)
        for model in MODELS:
            route: Route = []
            here, elapsed, left = cell, 0, list(food)
            for _ in range(2):
                if not left:
                    break
                values = self.scores(sit, model, here, left)
                target = left[max(range(len(left)), key=lambda i: (values[i], left[i]))]
                for k, step in enumerate(shortest_path(sit.graph, here, target), start=elapsed + 1):
                    route.append((step, k))
                elapsed += sit.graph.distance(here, target)
                here = target
                left.remove(target)
            routes.append(((1.0 - homeward) * weights[model], route))
        routes.append((homeward, self.way_home(sit, cell)))
        return routes

    def way_home(self, sit: Situation, cell: Position) -> Route:
        home = self.home(sit)
        if cell not in home.index:
            return []
        border = sit.data.topology.home_border(sit.is_red)
        row = home.distances_from(cell)
        exit_cell = min(border, key=lambda b: (row[home.index[b]], b))
        if row[home.index[exit_cell]] >= UNREACHABLE:
            return []
        return [(step, k) for k, step in enumerate(shortest_path(home, cell, exit_cell), start=1)]

    def meeting_cell(self, sit: Situation, invader: int, cell: Position) -> Position:
        """Cell I reach no later than the invader under the largest share of its predicted routes."""
        support: Dict[Position, float] = {}
        first: Dict[Position, int] = {}
        for weight, route in self.routes(sit, invader, cell):
            for step, arrival in route:
                if self.reach(sit, step) <= arrival:
                    support[step] = support.get(step, 0.0) + weight
                    first[step] = min(first.get(step, arrival), arrival)
        if support:
            return max(support, key=lambda c: (round(support[c], 9), -first[c], c))
        route = self.way_home(sit, cell)
        return route[-1][0] if route else cell

    def reach(self, sit: Situation, cell: Position) -> int:
        return self.graph_for(sit, cell).distance(sit.me, cell)

    # --- without invaders ----------------------------------------------------------------------

    def preposition(self, sit: Situation) -> Position:
        """Meet the likeliest attacker on its predicted first route: entry, then its greedy first pellet."""
        graph = sit.graph
        border = sit.data.topology.home_border(sit.is_red)
        food = sorted(sit.obs.food_to_defend)
        ghosts = [e for e in sit.obs.opponents if not sit.obs.agents[e].is_pacman] or list(sit.obs.opponents)
        best: Optional[Tuple[int, Position, Position]] = None
        for e in ghosts:
            start = self.estimate(sit, e)
            row = graph.distances_from(start)
            entry = min(border, key=lambda b: (row[graph.index[b]], b))
            key = (row[graph.index[entry]], entry, start)
            if best is None or key < best:
                best = key
        if best is None or not food:
            return self._post or sit.me
        lead, entry, _ = best
        home = self.home(sit)
        target = min(food, key=lambda f: (home.distance(entry, f), f))
        post = entry
        for k, step in enumerate(shortest_path(home, entry, target), start=1):
            if self.reach(sit, step) <= lead + k:
                post = step
                break
        self._post = post
        return post


SPECS = (
    TeamSpec(
        "p12_predict",
        "P12 predictive interceptor (learned intent mixture, meets invaders on predicted routes) + raider.",
        guard_formation(PredictiveInterceptor),
    ),
)
