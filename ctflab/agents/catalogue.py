"""Registry of named teams. Add a TeamSpec here to make a team selectable via `team=<name>`."""

from __future__ import annotations

from typing import Dict, Tuple

from ctflab.agents import compositions, learned
from ctflab.agents.base import TeamSpec
from ctflab.agents.controls import RandomPolicy, StopPolicy
from ctflab.agents.teams import (
    ambush_trap,
    border_mirror,
    capsule_raid,
    choke_guard,
    cluster_raid,
    deep_raid,
    dev_deep_cluster,
    dev_escort,
    dev_flank_switch,
    dev_lead_lock,
    dev_man_marking,
    dev_mixed_seeded,
    dev_return_trap,
    dev_score_adaptive,
    dev_sentinel_forager,
    dev_tidal,
    ev_raid,
    ev_raid2,
    predictive,
    route_raid,
    safe_bank,
    skirmish,
    x1_pincer,
    x2_overload,
    x3_hunter,
    x4_keeper,
)
from ctflab.agents.teams.aggressive import AggressiveRaider
from ctflab.agents.teams.balanced import BalancedInterceptor, BalancedRaider
from ctflab.agents.teams.positional import PositionalBanker, PositionalGuard

# dev-v1 (TS3 R2-D1): evaluation-only development panel. Never pool members or training opponents
# (enforced by tests/compliance/test_dev_panel_independence.py); frozen by configs/eval/dev_v1.json.
DEV_V1 = (
    *dev_tidal.SPECS,
    *dev_escort.SPECS,
    *dev_deep_cluster.SPECS,  # replaced dev_sentinel_forager after calibration round 1 (not trivial failed)
    *dev_score_adaptive.SPECS,
    *dev_man_marking.SPECS,
    *dev_flank_switch.SPECS,
    *dev_lead_lock.SPECS,
)
# dev_return_trap left the active panel (user decision 2026-11-18, D1 PLAN §8): it failed "not trivial".
DEV_V1_RESERVES = (*dev_return_trap.SPECS, *dev_sentinel_forager.SPECS, *dev_mixed_seeded.SPECS)
TA3_TRAIN = (x1_pincer.SPECS[0], x2_overload.SPECS[0], x3_hunter.SPECS[0], x4_keeper.SPECS[0])
TA3_EVAL = (x1_pincer.SPECS[1], x2_overload.SPECS[1], x3_hunter.SPECS[1], x4_keeper.SPECS[1])
EVALUATION_ONLY = frozenset(spec.name for spec in (*DEV_V1, *DEV_V1_RESERVES, *TA3_EVAL))

# Used when the engine loads ctf_team.py without options. Phase 1 has no pool teams yet.
DEFAULT_TEAM = "random"

_SPECS: Tuple[TeamSpec, ...] = (
    TeamSpec("random", "Control: random legal moves (seeded, private RNG).", (RandomPolicy, RandomPolicy)),
    TeamSpec("stop", "Control: never moves.", (StopPolicy, StopPolicy)),
    TeamSpec(
        "balanced",
        "R1: intelligently greedy raider + active interceptor (border mirror of the likeliest attacker).",
        (BalancedRaider, BalancedInterceptor),
    ),
    TeamSpec(
        "aggressive",
        "R2: two coordinated raiders splitting the food, bolder risk, situational defense.",
        (AggressiveRaider, AggressiveRaider),
    ),
    TeamSpec(
        "positional",
        "R3: safe banker (small loads, early banking) + coverage-post (chokepoint) guard.",
        (PositionalBanker, PositionalGuard),
    ),
    # Phase 5 offensive specialists P2-P8 (anchor = + standard interceptor; duo = two specialists)
    *cluster_raid.SPECS,
    *route_raid.SPECS,
    *safe_bank.SPECS,
    *deep_raid.SPECS,
    *capsule_raid.SPECS,
    *skirmish.SPECS,
    *ev_raid.SPECS,
    *ev_raid2.SPECS,
    *border_mirror.SPECS,
    *choke_guard.SPECS,
    *predictive.SPECS,
    *ambush_trap.SPECS,
    # Phase 7 coordinated compositions T1-T4 (existing skills under a team coordinator)
    *compositions.SPECS,
    # Phase 10: teams with a learned part (not pool members)
    *learned.SPECS,
    # TS3 R2-D1: dev-v1 evaluation-only teams
    *DEV_V1,
    *DEV_V1_RESERVES,
    *TA3_TRAIN,
    *TA3_EVAL,
)

TEAMS: Dict[str, TeamSpec] = {spec.name: spec for spec in _SPECS}


def get_team(name: str) -> TeamSpec:
    try:
        return TEAMS[name]
    except KeyError:
        raise ValueError(f"unknown team {name!r}; available: {', '.join(sorted(TEAMS))}") from None
