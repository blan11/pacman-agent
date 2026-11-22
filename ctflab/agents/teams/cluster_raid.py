"""P2 Cluster raider: commits to a rich food region, clears it, then banks.

- Food is grouped into maze-distance clusters (k-medoids, about 5 pellets each). A cluster is worth
  its pellets divided by the effort to clear it (safe arrival + span + way home), discounted by the
  risk near it (mean belief probability of an unscared ghost within 4 moves of its pellets).
- The raider commits to one cluster and eats its safely reachable pellets nearest-first; it never
  swaps it for a fuller one, but drops it when its risk rises or no pellet of it is safely
  reachable. It banks once the cluster is cleared or dropped (hard triggers: the way home closing,
  banking wins).
- Empty-handed with no cluster to work on, it presses the nearest contested pellet (R1-style penalty)
  under the survival floor: +17 vs R2 and +15 vs R3 points per 100 games in paired A/B games (vs R1
  -3, n.s.); the same rule was mixed for P3/P6/P7 and is not used there.
- Waiting at home: the shared border probes (waiting in front of the richest cluster cost 14 points
  vs R2 in paired A/B games, n.s. elsewhere).
- Duo: each raider reserves its cluster on the team blackboard and never picks the teammate's.
Identity invariant: every pellet eaten by choice belongs to the committed cluster (or is the contested
pellet it presses while empty-handed).
"""

from __future__ import annotations

from typing import Dict, FrozenSet, Optional, Tuple

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.raiding import SpecialistRaider
from ctflab.agents.skills.situation import Fields, Situation
from ctflab.agents.skills.teamwork import anchor_formation, duo_formation
from ctflab.core.types import Position
from ctflab.tactics.routing import Cluster, food_clusters

CLUSTER_SIZE = 5
RISK_RADIUS = 4
RISK_WEIGHT = 3.0
DROP_RISK = 0.6  # mean risk at which a cluster is not chosen, or a committed one abandoned
RESERVATIONS = "cluster_raid.reserved"


class ClusterRaider(SpecialistRaider):
    contest_depth = 99  # empty-handed and nothing safe: press contested pellets

    def __init__(self) -> None:
        super().__init__()
        self.cluster: Optional[FrozenSet[Position]] = None
        self._dropped = False
        self._risk_turn = -1
        self._pellet_risk: Dict[Position, float] = {}
        self._cache: Tuple[FrozenSet[Position], Tuple[Cluster, ...]] = (frozenset(), ())

    def clusters(self, sit: Situation) -> Tuple[Cluster, ...]:
        food = sit.obs.food_to_eat
        if self._cache[0] != food:
            self._cache = (food, food_clusters(sit.graph, sorted(food), CLUSTER_SIZE))
        return self._cache[1]

    def should_bank(self, sit: Situation, fields: Fields) -> bool:
        if self._dropped:
            return True
        return self.cluster is not None and not (self.cluster & sit.obs.food_to_eat)

    def on_banked(self, sit: Situation) -> None:
        self.cluster = None
        self._dropped = False

    def choose_goal(self, sit: Situation, fields: Fields) -> Optional[Position]:
        safe = self.safe_food(sit, fields)
        reservations = self.team_notes(sit, RESERVATIONS)
        taken = reservations.get(sit.mate) if sit.mate != sit.obs.index else None
        food = sit.obs.food_to_eat
        current = self.cluster & food if self.cluster is not None else frozenset()
        scores: Dict[FrozenSet[Position], float] = {}
        for cluster in self.clusters(sit):
            members = frozenset(cluster.members)
            if isinstance(taken, frozenset) and members & taken and not members & current:
                continue  # the teammate is clearing it
            scores[members] = self._score(sit, fields, members, safe)
        current_score = self._score(sit, fields, current, safe) if current else float("-inf")
        if current and current_score == float("-inf"):  # too risky now, or nothing safely reachable
            self._dropped = sit.obs.me.num_carrying > 0
            current = frozenset()
            if self._dropped:
                return None  # bank what I carry before committing elsewhere
        if not current:  # committed clusters are cleared, never swapped for a fuller one
            best = max(scores, key=lambda m: (scores[m], sorted(m)), default=frozenset())
            if scores.get(best, float("-inf")) > float("-inf"):
                current = best
        if not current:
            self.cluster = None
            reservations.pop(sit.obs.index, None)
            return self.reachable_capsule(sit, fields)
        self.cluster = current
        reservations[sit.obs.index] = current
        targets = [f for f in current if f in safe]
        if not targets:
            return None
        return min(targets, key=lambda f: (safe[f], f))

    def _score(
        self, sit: Situation, fields: Fields, members: FrozenSet[Position], safe: Dict[Position, int]
    ) -> float:
        reachable = [f for f in members if f in safe]
        risk = self._risk(sit, members)
        if not reachable or risk >= DROP_RISK:
            return float("-inf")
        index = sit.graph.index
        arrival = min(safe[f] for f in reachable)
        span = max(sit.graph.distance(a, b) for a in members for b in members)
        home = min(sit.home_distance[index[f]] for f in members)
        effort = arrival + span + home + 1
        return len(members) / (effort * (1.0 + RISK_WEIGHT * risk))

    def _risk(self, sit: Situation, members: FrozenSet[Position]) -> float:
        """Mean over the members of P(an unscared ghost within RISK_RADIUS) (per-pellet values cached
        for the turn: every cluster is scored from the same table)."""
        if self._risk_turn != self.moves:
            ghosts = self.unscared_ghosts(sit, RISK_RADIUS)
            graph = sit.graph
            self._pellet_risk = {
                f: min(1.0, sum(sit.beliefs[e].danger_probability(graph, f, RISK_RADIUS) for e in ghosts))
                for f in sit.obs.food_to_eat
            }
            self._risk_turn = self.moves
        return sum(self._pellet_risk.get(f, 0.0) for f in members) / len(members)


SPECS = (
    TeamSpec(
        "p2_cluster",
        "P2 cluster raider (commits to a food region, clears it, banks) + standard interceptor.",
        anchor_formation(ClusterRaider),
    ),
    TeamSpec(
        "p2_cluster_duo",
        "P2 cluster raiders x2 (each reserves its own cluster) with one situational defender.",
        duo_formation(ClusterRaider),
    ),
)
