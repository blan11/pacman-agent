"""Teams with a learned part (Phase 10): T1's skills under a learned strategist.

`t1_learned` is T1 (`compositions`) with the hand-written team rule replaced by an exported network that
was trained to imitate it on T1's own games (M2). `t1_dagger` is the same team under the network after
four DAgger rounds on the learned strategist's own games (M3a). `t1_dagger_c10` is that same network asked
only every 10 moves of the team (or at an urgent event), both teammates keeping the assignment in between
(M3c): the starting point of PPO on committed decisions, kept as a comparison team. Raiders, guards,
navigation and safety are T1's, unchanged, in all of them.

Target selection (TS1, ADR-0023): `ts_rule` runs the target-selection pipeline (candidates, scorer,
classical executor, overrides) with a hand-set scorer reproducing a simple classical rule (a pipeline test,
not a strong team); `ts_untrained_attention` / `ts_untrained_mlp` use seeded untrained networks (smoke and
latency only). None of them is a pool member.
"""

from __future__ import annotations

from typing import Callable, Tuple

from ctflab.agents import compositions
from ctflab.agents.base import PolicyFactory, TeamSpec
from ctflab.agents.skills.learned import Decision, learned
from ctflab.agents.skills.target_agent import NetScorer, RuleScorer, TargetAgent, TargetScorer
from ctflab.agents.teams.cluster_raid import ClusterRaider
from ctflab.learning.target_net import ATTENTION, MLP, Config, untrained

T1_IMITATION = "t1_imitation_v1"  # exported models in ctflab.learning.models
T1_DAGGER = "t1_dagger_v1"
UNTRAINED_SEED = 0


def target_pair(scorer: Callable[[], TargetScorer]) -> Tuple[PolicyFactory, PolicyFactory]:
    """Two target-selection agents sharing one scorer (shared weights) and the P12 / P11 guard skills."""

    def member() -> TargetAgent:
        return TargetAgent(scorer, compositions.TARGET_GUARDS)

    return (member, member)


def untrained_scorer(config: Config) -> Callable[[], TargetScorer]:
    return lambda: NetScorer(untrained(config, UNTRAINED_SEED))


COMMITTED = Decision(commit=10, limit=10, events=False, urgent=True)  # the structure chosen in M3c

SPECS = (
    TeamSpec(
        "t1_learned",
        "T1 hunters with the team rule replaced by a network imitating it (M2); skills unchanged.",
        compositions.composition(learned(T1_IMITATION), ClusterRaider, compositions.opportunist),
    ),
    TeamSpec(
        "t1_dagger",
        "T1 hunters under the imitating network after DAgger on its own games (M3a); skills unchanged.",
        compositions.composition(learned(T1_DAGGER), ClusterRaider, compositions.opportunist),
    ),
    TeamSpec(
        "t1_dagger_c10",
        "The t1_dagger network deciding every 10 team moves or at an urgent event (M3c); skills unchanged.",
        compositions.composition(learned(T1_DAGGER, COMMITTED), ClusterRaider, compositions.opportunist),
    ),
    TeamSpec(
        "ts_rule",
        "TS1 pipeline test: target selection with a hand-set scorer (nearest safe pellet, bank at 3, wait).",
        target_pair(RuleScorer),
    ),
    TeamSpec(
        "ts_untrained_attention",
        "TS1 smoke / latency only: target selection with an untrained set-attention network.",
        target_pair(untrained_scorer(ATTENTION)),
    ),
    TeamSpec(
        "ts_untrained_mlp",
        "TS1 smoke / latency only: target selection with an untrained independent-scoring MLP.",
        target_pair(untrained_scorer(MLP)),
    ),
)
