"""dev-v1 #4 Score-adaptive (evaluation only; TS3 R2-D1 PLAN §3): posture follows score and time.

The lead threshold shrinks as the game runs out: `threshold = max(1, ceil(MAX_THRESHOLD * share of moves
left))`.
- behind by at least the threshold: both raid;
- ahead by at least the threshold: both defend;
- otherwise one each (the lower-indexed agent raids).

Identity invariant: ahead by the threshold, no agent steps into enemy land; behind by it, both raid.
"""

from __future__ import annotations

import math

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.postures import PostureAgent
from ctflab.agents.skills.situation import Situation
from ctflab.core.types import Position

MAX_THRESHOLD = 5
BOTH_RAID, SPLIT, BOTH_DEFEND = "both_raid", "split", "both_defend"


def stance(score: int, plies_left: int, total_plies: int) -> str:
    share = max(0.0, min(1.0, plies_left / max(1, total_plies)))
    threshold = max(1, math.ceil(MAX_THRESHOLD * share))
    if score <= -threshold:
        return BOTH_RAID
    if score >= threshold:
        return BOTH_DEFEND
    return SPLIT


class AdaptiveAgent(PostureAgent):
    def decide(self, sit: Situation) -> Position:
        mode = stance(sit.obs.score, sit.obs.plies_left, self.total_plies(sit))
        if mode == BOTH_RAID or (mode == SPLIT and self.is_first(sit)):
            return self.raid(sit)
        return self.defend(sit)


SPECS = (
    TeamSpec(
        "dev_score_adaptive",
        "dev-v1 score-adaptive: behind -> two raiders, level -> one each, ahead -> two defenders.",
        (AdaptiveAgent, AdaptiveAgent),
    ),
)
