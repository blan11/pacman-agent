"""X4: a capsule cover guard plus a moderate raider; both preserve scared ghosts."""

from __future__ import annotations

from ctflab.agents.skills.situation import Situation
from ctflab.agents.skills.tactical import Intent, Parameters, TacticalMember, nearest, slot, specs
from ctflab.tactics.navigation import bfs_path

PARAMETERS = (
    Parameters(cover=2, retreat="distance", cap=4),
    Parameters(cover=4, retreat="spawn_side", cap=6),
)


class Keeper(TacticalMember):
    def decide(self, sit: Situation) -> Intent:
        if slot(sit) == 0:
            return self.raid_intent(sit)
        capsule = nearest(sit, sorted(sit.obs.capsules_to_defend))
        if capsule is None:
            target = sit.estimate(sit.invaders()[0]) if sit.invaders() else sit.me
            return Intent("defend", target)
        invaders = sit.invaders()
        if invaders:
            enemy = min(invaders, key=lambda e: (sit.graph.distance(sit.estimate(e), capsule), e))
            source = sit.estimate(enemy)
            if sit.graph.distance(source, capsule) < sit.graph.distance(sit.me, capsule) + self.params.cover:
                path = bfs_path(sit.graph, source, [capsule], lambda _cell, _step: True)
                choices = [c for c in (path or []) if sit.home_distance[sit.graph.index[c]] == 0]
                goal = min(choices, key=lambda c: (sit.graph.distance(sit.me, c), c), default=capsule)
                return Intent("cover", goal, enemy=enemy)
        return Intent("cover", capsule)


SPECS = specs("x4_keeper", Keeper, PARAMETERS)
