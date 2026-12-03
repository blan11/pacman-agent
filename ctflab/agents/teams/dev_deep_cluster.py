"""dev-v1 reserve R2 Deep cluster (evaluation only; TS3 R2-D1 PLAN §3). In the panel since
calibration round 1, replacing `dev_sentinel_forager` (T1 scored 2.90 >= 2.9 against it).

- Raider (the lower-indexed agent): raids only the pellet cluster farthest from the border (clusters: pellets
  linked within `LINK` moves; the cluster with the largest mean distance home), with no carry limit below
  `CARRY`.
- Guard: holds the pellet of our side nearest to the opponents' side (ties: the denser one), intercepting
  invaders that come close.

Identity invariant: the raider's goal is always in the current deepest cluster.
"""

from __future__ import annotations

from typing import FrozenSet, List, Set

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.postures import DevRaider, PostureAgent
from ctflab.agents.skills.situation import Situation
from ctflab.core.types import Position

LINK = 2
CARRY = 8


def deepest_cluster(sit: Situation) -> FrozenSet[Position]:
    food = sorted(sit.obs.food_to_eat)
    seen: Set[Position] = set()
    best: FrozenSet[Position] = frozenset()
    best_depth = -1.0
    for f in food:
        if f in seen:
            continue
        cluster: List[Position] = [f]
        seen.add(f)
        i = 0
        while i < len(cluster):
            row = sit.graph.distances_from(cluster[i])
            for g in food:
                if g not in seen and row[sit.graph.index[g]] <= LINK:
                    seen.add(g)
                    cluster.append(g)
            i += 1
        depth = sum(sit.home_distance[sit.graph.index[c]] for c in cluster) / len(cluster)
        if depth > best_depth:
            best, best_depth = frozenset(cluster), depth
    return best


class DeepRaider(PostureAgent):
    def __init__(self) -> None:
        super().__init__(DevRaider(carry_limit=CARRY, goal_filter=self._goal))
        self.cluster: FrozenSet[Position] = frozenset()
        self.food_count = -1

    def _goal(self, sit: Situation, food: Position) -> bool:
        return food in self.cluster

    def decide(self, sit: Situation) -> Position:
        if len(sit.obs.food_to_eat) != self.food_count or not self.cluster & sit.obs.food_to_eat:
            self.food_count = len(sit.obs.food_to_eat)
            self.cluster = deepest_cluster(sit)
        return self.raid(sit)


class FrontGuard(PostureAgent):
    def decide(self, sit: Situation) -> Position:
        food = sorted(sit.obs.food_to_defend)
        if not food:
            return self.defend(sit)
        theirs = sit.data.topology.home_distance(not sit.is_red)
        index = sit.graph.index

        def density(f: Position) -> int:
            row = sit.graph.distances_from(f)
            return sum(1 for g in food if row[index[g]] <= LINK + 1)

        post = min(food, key=lambda f: (theirs[index[f]], -density(f), f))
        return self.hold(sit, post)


SPECS = (
    TeamSpec(
        "dev_deep_cluster",
        "dev-v1 reserve deep cluster: a raider on the deepest pellet cluster + a guard on the front pellets.",
        (DeepRaider, FrontGuard),
    ),
)
