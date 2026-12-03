"""Shared selection-mask integration for the RC actor and evaluator."""

from __future__ import annotations

from typing import Callable, Mapping

from ctflab.agents.base import TeamContext
from ctflab.agents.skills.coordination import COORDINATOR_KEY, DEFEND, RAID, Role
from ctflab.agents.skills.guarding import SpecialistDefender
from ctflab.agents.skills.role_capsule import CAPSULE, SituationalCapsule
from ctflab.agents.skills.situation import Situation
from ctflab.agents.skills.target_agent import TargetAgent, TargetScorer
from ctflab.core.observation import LayoutInfo, Observation
from ctflab.learning import targets

DEFENSIVE = frozenset((targets.INTERCEPT, targets.GUARD, targets.CAPSULE_GUARD))
CAPSULE_DEFENSIVE = frozenset((targets.CAPSULE_GUARD, targets.INTERCEPT))


def restrict(cset: targets.CandidateSet, role: Role, coordinator: SituationalCapsule) -> targets.CandidateSet:
    if role.kind != DEFEND:
        return cset
    for kinds in (CAPSULE_DEFENSIVE, DEFENSIVE) if role.style == CAPSULE else (DEFENSIVE,):
        mask = tuple(ok and c.key.kind in kinds for c, ok in zip(cset.candidates, cset.mask))
        if any(mask):
            return cset._replace(mask=mask)
    coordinator.role_mask_fallback += 1
    return cset


class RoleTargetAgent(TargetAgent):
    def __init__(
        self, scorer: Callable[[], TargetScorer], guards: Mapping[int, Callable[[], SpecialistDefender]]
    ) -> None:
        super().__init__(scorer, guards)
        self.role = Role(RAID)

    def setup(self, layout: LayoutInfo, observation: Observation, context: TeamContext) -> None:
        super().setup(layout, observation, context)
        shared = context.blackboard.get(COORDINATOR_KEY)
        if shared is None:
            shared = SituationalCapsule()
            context.blackboard[COORDINATOR_KEY] = shared
        assert isinstance(shared, SituationalCapsule)
        self.coordinator = shared

    def selection_set(self, sit: Situation, cset: targets.CandidateSet) -> targets.CandidateSet:
        role = self.coordinator.assign(sit)
        assert self.scorer is not None
        previous = self.role
        self.role = role
        self.scorer.role_changed = previous != role  # type: ignore[attr-defined]
        return restrict(cset, role, self.coordinator)
