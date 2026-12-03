"""X3: full-window ghost hunting with a teammate screening the respawn route."""

from __future__ import annotations

from ctflab.agents.skills.situation import Situation
from ctflab.agents.skills.tactical import (
    Intent,
    Parameters,
    TacticalMember,
    screen_target,
    slot,
    specs,
    window,
)
from ctflab.maps import UNREACHABLE

PARAMETERS = (
    Parameters(slack=3, screen="respawn_exit", posture="guard"),
    Parameters(slack=5, screen="richest_food_door", posture="second_raider"),
)


class Hunter(TacticalMember):
    def decide(self, sit: Situation) -> Intent:
        remaining = window(sit)
        if remaining:
            if slot(sit) == 1:
                return screen_target(sit, self.params.screen)
            arrivals = sit.fields().arrivals
            ghosts = [
                (arrivals[sit.graph.index[v.position]], v.position, e)
                for e in sit.obs.opponents
                for v in (sit.obs.agents[e],)
                if v.position is not None
                and not v.is_pacman
                and arrivals[sit.graph.index[v.position]]
                < min(UNREACHABLE, v.scared_timer - self.params.slack)
            ]
            if ghosts:
                _, goal, enemy = min(ghosts)
                return Intent("hunt", goal, enemy=enemy)
            return self.harvest(sit)
        if slot(sit) == 1 and self.params.posture == "guard":
            target = (
                sit.estimate(sit.invaders()[0])
                if sit.invaders()
                else sit.data.topology.home_border(sit.is_red)[0]
            )
            return Intent("defend", target)
        return self.raid_intent(sit)


SPECS = specs("x3_hunter", Hunter, PARAMETERS)
