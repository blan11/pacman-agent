"""Coordinated team compositions (Phase 7, ADR-0015): existing specialists wired under a team coordinator.

A composition adds no individual behaviour: every skill is a frozen specialist or reference skill, and the
team rule is a `Situational` coordinator. This is the only module that combines skills of several team
modules (team modules never import each other).

- T1 Hunters: P2's cluster raider + R2's opportunist raider. Hypothesis: two different raiding identities
  force the defender to choose (one commits to a region, one takes what is open); part-time P12 guard.
- T2 Adaptive hunters: T1, but the part-time defender guards the paths inside (P11) against opponents that
  are observed to raid singly and rarely, and intercepts (P12) against everyone else.
- T3 Deep pair: P5's deep raider + R2's opportunist. Hypothesis: one raider takes the deep food nobody
  else reaches while the other keeps scoring near the border.
- T4 Twins: two R2 raiders with the Phase 7 team rules (R2's skills, better team decisions).
- T5 Combined (TS0b, promoted 2026-11-15, frozen): T1 with four classical changes together: no extra
  border-crossing slack (`entry_slack=0`), coordinated border probes (`SpreadAttacker`), fewer defenders
  (`RELAXED_RULES`) and a bolder cluster choice (`BoldClusterRaider`). Evidence:
  `experiments/2026-11-15_phase10-ts0b-combination/NOTES.md` (B-117, B-118). T1 stays the primary reference.
Shared rules (NOTES §2, §4, §6): a defender only for a seen invader or one carrying 4 or more, one defender
while leading by 4 or more, any lead protected in the last 40 moves, and no defender at all while the whole
team is scared (it cannot stop anyone: both race).
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Dict, FrozenSet, Tuple

from ctflab.agents.base import PolicyFactory, TeamSpec
from ctflab.agents.skills.coordination import (
    CoordinatedAgent,
    Coordinator,
    GuardSkill,
    RaidSkill,
    StandardRaid,
)
from ctflab.agents.skills.doctrines import INSIDE, situational
from ctflab.agents.skills.guarding import SpecialistDefender
from ctflab.agents.skills.offense import SpreadAttacker
from ctflab.agents.skills.raiding import PROBE_PARAMS
from ctflab.agents.skills.situation import Fields, Situation
from ctflab.agents.teams.aggressive import RAIDER as OPPORTUNIST
from ctflab.agents.teams.choke_guard import ChokepointGuard
from ctflab.agents.teams.cluster_raid import ClusterRaider
from ctflab.agents.teams.deep_raid import DeepRaider
from ctflab.agents.teams.predictive import PredictiveInterceptor
from ctflab.core.types import Position

ALERT = 4  # a defender only for a seen invader or one carrying this much
LEAD = 4  # one defender while leading by this much
SCARED = 6  # no defender while the whole team is scared for at least this many more moves
RARE_DOUBLE = 0.05  # "raids singly": two invaders at once in less than this share of the turns
RARE_INVADED = 0.3  # "raids rarely": on our side less than this share of the turns

GUARDS: Dict[str, Callable[[], GuardSkill]] = {"": PredictiveInterceptor, INSIDE: ChokepointGuard}
# Target selection (TS1): the `guard` candidates' skills by guard ref (`learning.targets.GUARD_STYLES`)
TARGET_GUARDS: Dict[int, Callable[[], SpecialistDefender]] = {0: PredictiveInterceptor, 1: ChokepointGuard}
RULES = situational(alert=ALERT, lead=LEAD, scared_off=SCARED)
ADAPTIVE_RULES = situational(
    alert=ALERT, lead=LEAD, scared_off=SCARED, inside_below=RARE_DOUBLE, inside_invaded=RARE_INVADED
)


# T5 (TS0b `combo`): fewer defenders = a defender for a seen invader or one carrying 8, one while leading
# by 8, the lead protected only in the last 20 moves.
RELAXED_RULES = situational(alert=8, lead=8, closing=20, scared_off=SCARED)
BOLD_DROP_RISK = 0.9  # P2: 0.6
BOLD_RISK_WEIGHT = 1.0  # P2: 3.0
SPREAD_OPPORTUNIST = dataclasses.replace(OPPORTUNIST, entry_slack=0)


def opportunist() -> RaidSkill:
    return StandardRaid(OPPORTUNIST)


class SpreadRaid(SpreadAttacker):
    """T5's second raider: R2's opportunist with `entry_slack=0` and coordinated border probes."""

    def __init__(self) -> None:
        super().__init__(SPREAD_OPPORTUNIST)

    def release(self, sit: Situation) -> None:
        sit.memory.claims.pop(sit.obs.index, None)


class BoldClusterRaider(ClusterRaider):
    """T5's first raider: P2's cluster raider with `entry_slack=0`, coordinated border probes, and a bolder
    cluster choice (a cluster is dropped only at mean risk 0.9; risk discount weight 1.0)."""

    entry_slack = 0

    def __init__(self) -> None:
        super().__init__()
        self.helper = SpreadAttacker(PROBE_PARAMS)

    def _score(
        self, sit: Situation, fields: Fields, members: FrozenSet[Position], safe: Dict[Position, int]
    ) -> float:
        reachable = [f for f in members if f in safe]
        risk = self._risk(sit, members)
        if not reachable or risk >= BOLD_DROP_RISK:
            return float("-inf")
        index = sit.graph.index
        arrival = min(safe[f] for f in reachable)
        span = max(sit.graph.distance(a, b) for a in members for b in members)
        home = min(sit.home_distance[index[f]] for f in members)
        effort = arrival + span + home + 1
        return len(members) / (effort * (1.0 + BOLD_RISK_WEIGHT * risk))


def composition(
    coordinator: Callable[[], Coordinator], first: Callable[[], RaidSkill], second: Callable[[], RaidSkill]
) -> Tuple[PolicyFactory, PolicyFactory]:
    """Two raiders under one coordinator; the part-time defender is P12 (P11 for the INSIDE style)."""
    return (
        lambda: CoordinatedAgent(coordinator, first, GUARDS),
        lambda: CoordinatedAgent(coordinator, second, GUARDS),
    )


SPECS = (
    TeamSpec(
        "t1_hunters",
        "T1 hunters: P2 cluster raider + R2 opportunist under one coordinator, part-time P12 guard.",
        composition(RULES, ClusterRaider, opportunist),
    ),
    TeamSpec(
        "t2_adaptive",
        "T2 adaptive hunters: T1 with the guard chosen from the opponents' observed raiding (P11 or P12).",
        composition(ADAPTIVE_RULES, ClusterRaider, opportunist),
    ),
    TeamSpec(
        "t3_deep",
        "T3 deep pair: P5 deep raider + R2 opportunist under one coordinator, part-time P12 guard.",
        composition(RULES, DeepRaider, opportunist),
    ),
    TeamSpec(
        "t4_twins",
        "T4 twins: two R2 raiders with the Phase 7 team rules, part-time P12 guard.",
        composition(RULES, opportunist, opportunist),
    ),
    TeamSpec(
        "t5_combined",
        "T5 combined (frozen TS0b reference): T1 + entry_slack 0, coordinated probes, fewer defenders, "
        "bolder clusters.",
        composition(RELAXED_RULES, BoldClusterRaider, SpreadRaid),
    ),
)
