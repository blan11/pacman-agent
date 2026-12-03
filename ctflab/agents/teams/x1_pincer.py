"""X1: distinct decoy/runner entries followed by disjoint window harvests."""

from __future__ import annotations

from ctflab.agents.skills.situation import Situation
from ctflab.agents.skills.tactical import (
    Intent,
    Parameters,
    TacticalMember,
    crossing,
    entry_pair,
    nearest,
    slot,
    specs,
    window,
)

PARAMETERS = (
    Parameters(margin=2, cap=4, split="rows", slack=3, wait=2),
    Parameters(margin=4, cap=6, split="home_distance", slack=5, wait=5),
)


class Pincer(TacticalMember):
    waiting = 0

    def decide(self, sit: Situation) -> Intent:
        if window(sit):
            return self.harvest(sit, split=True)
        capsule = nearest(sit, sorted(sit.obs.capsules_to_eat), sit.obs.agents[min(sit.obs.team)].position)
        if capsule is None:
            return self.raid_intent(sit, capsule=False)
        entries = entry_pair(sit, capsule)
        entry = entries[slot(sit)]
        if slot(sit) == 0:
            distance = sit.graph.distance(sit.me, capsule)
            committed = (
                min(
                    (
                        sit.graph.distance(sit.estimate(e), capsule)
                        for e in sit.obs.opponents
                        if not sit.obs.agents[e].is_pacman
                    ),
                    default=9999,
                )
                > distance + self.params.margin
            )
            ready = sit.me == entry
            safe = self.raider.reachable_capsule(sit, sit.fields()) == capsule
            launch = committed or safe or self.waiting >= self.params.wait or not sit.at_home
            self.waiting = self.waiting + 1 if ready and not launch else 0
            return Intent("runner", capsule if launch else entry, entry)
        if sit.at_home:
            return Intent("decoy", crossing(sit, entry) if sit.me == entry else entry, entry)
        region = [
            f
            for f in sorted(sit.obs.food_to_eat)
            if sit.graph.distance(f, entry) <= sit.graph.distance(f, entries[0])
        ]
        return Intent("decoy", self.food_goal(sit, region), entry)


SPECS = specs("x1_pincer", Pincer, PARAMETERS)
