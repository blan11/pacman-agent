"""dev-v1 #3 Sentinel-forager (evaluation only; TS3 R2-D1 PLAN §3): layered defence.

Reserve since calibration round 1 (T1 scored 2.90 >= 2.9 against it); replaced by `dev_deep_cluster`.

- Sentinel (the lower-indexed agent): patrols a fixed cycle of waypoints through our food clusters. The
  waypoints are the densest pellets of our side (food within `CLUSTER_RADIUS`), at least `SEPARATION` moves
  apart, at most `WAYPOINTS`, recomputed whenever our food count changes. It visits them in a fixed cyclic
  order and intercepts any invader within `ENGAGE` moves.
- Forager: eats only pellets at most `SHALLOW` moves from home and banks every pellet at once; while home and
  empty-handed it defends against any invader (the second layer); with no shallow pellet it waits at the
  border.

Identity invariant: the forager never targets a pellet deeper than `SHALLOW`, and never carries more than one.
"""

from __future__ import annotations

from typing import List, Tuple

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.postures import DevRaider, PostureAgent
from ctflab.agents.skills.situation import Situation
from ctflab.core.types import Position

SHALLOW = 4
CLUSTER_RADIUS = 3
SEPARATION = 5
WAYPOINTS = 3
ENGAGE = 8  # moves: the sentinel leaves its route for an invader this close
SENTINEL_ROUTE = "dev.sentinel.route"


def shallow(sit: Situation, food: Position) -> bool:
    return sit.home_distance[sit.graph.index[food]] <= SHALLOW


def waypoints(sit: Situation) -> Tuple[Position, ...]:
    food = sorted(sit.obs.food_to_defend)
    if not food:
        return tuple(sit.data.topology.home_border(sit.is_red)[:1])
    home = sit.data.home_graph(sit.is_red)
    rows = {f: home.distances_from(f) for f in food if f in home.index}
    density = {
        f: sum(1 for g in food if g in home.index and row[home.index[g]] <= CLUSTER_RADIUS)
        for f, row in rows.items()
    }
    chosen: List[Position] = []
    for f in sorted(density, key=lambda c: (-density[c], c)):
        if all(rows[f][home.index[c]] >= SEPARATION for c in chosen):
            chosen.append(f)
        if len(chosen) == WAYPOINTS:
            break
    return tuple(sorted(chosen))


class Sentinel(PostureAgent):
    def __init__(self) -> None:
        super().__init__()
        self.food_count = -1
        self.route: Tuple[Position, ...] = ()
        self.leg = 0

    def decide(self, sit: Situation) -> Position:
        if len(sit.obs.food_to_defend) != self.food_count or not self.route:
            self.food_count = len(sit.obs.food_to_defend)
            self.route = waypoints(sit)
            self.leg %= max(1, len(self.route))
        sit.memory.notes[SENTINEL_ROUTE] = self.route
        if self.route and sit.me == self.route[self.leg]:
            self.leg = (self.leg + 1) % len(self.route)
        return self.hold(sit, self.route[self.leg], ENGAGE) if self.route else self.defend(sit)


class Forager(PostureAgent):
    def __init__(self) -> None:
        super().__init__(DevRaider(carry_limit=1, goal_filter=shallow))

    def decide(self, sit: Situation) -> Position:
        if sit.at_home and sit.obs.me.num_carrying == 0 and sit.invaders():
            return self.defend(sit)  # the second layer: an empty-handed forager at home helps defend
        return self.raid(sit)


SPECS = (
    TeamSpec(
        "dev_sentinel_forager",
        "dev-v1 sentinel-forager: food-cluster patrol + a shallow forager that banks each pellet.",
        (Sentinel, Forager),
    ),
)
