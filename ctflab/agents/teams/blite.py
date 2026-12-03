"""Opt-in classical and learned B-lite compositions."""

from __future__ import annotations

from ctflab.agents.base import TeamSpec
from ctflab.agents.compositions import GUARDS, TARGET_GUARDS, opportunist
from ctflab.agents.skills.coordination import CoordinatedAgent, GuardSkill
from ctflab.agents.skills.defense import race_emergency
from ctflab.agents.skills.guarding import CapsuleGuard
from ctflab.agents.skills.role_capsule import CAPSULE, SituationalCapsule
from ctflab.agents.skills.role_target import RoleTargetAgent
from ctflab.agents.skills.situation import Situation
from ctflab.agents.skills.target_agent import NetScorer
from ctflab.agents.teams.cluster_raid import ClusterRaider
from ctflab.agents.teams.predictive import PredictiveInterceptor
from ctflab.core.types import Position
from ctflab.learning.target_net import TargetNet


class AssignedCapsuleGuard(PredictiveInterceptor):
    def step(self, sit: Situation) -> Position:
        capsule = sit.memory.notes.get(CAPSULE)
        if capsule not in sit.obs.capsules_to_defend:
            return super().step(sit)
        return CapsuleGuard(capsule).step(sit)


class RoleCoordinatedAgent(CoordinatedAgent):
    def _defend(self, sit: Situation, guard: GuardSkill) -> Position:
        if race_emergency(sit):
            return self.helper.step(sit)
        return super()._defend(sit, guard)


T1_RC = TeamSpec(
    "t1_rc",
    "T1 with shared capsule-aware defensive roles",
    (
        lambda: RoleCoordinatedAgent(
            SituationalCapsule, ClusterRaider, {**GUARDS, CAPSULE: AssignedCapsuleGuard}
        ),
        lambda: RoleCoordinatedAgent(
            SituationalCapsule, opportunist, {**GUARDS, CAPSULE: AssignedCapsuleGuard}
        ),
    ),
)


def rc0(net: TargetNet) -> TeamSpec:
    if net.config.schema_version != 2:
        raise ValueError("RC0 requires a schema v2 export")

    def member() -> RoleTargetAgent:
        return RoleTargetAgent(lambda: NetScorer(net), TARGET_GUARDS)

    return TeamSpec("cmdp_rc0", "Frozen CMDP export with a shared defensive mask", (member, member))
