"""AI-3 capsule-aware assignment, using only observations and shared beliefs."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from ctflab.agents.skills.coordination import DEFEND, MateView, Role, Roles, TeamView
from ctflab.agents.skills.doctrines import Situational
from ctflab.agents.skills.situation import Situation
from ctflab.core.types import Position

CAPSULE = "capsule"
RADIUS = 12
MARGIN = 2
PROFILE_THRESHOLD = 0.6
CARRY_EXCLUSION = 4


class SituationalCapsule(Situational):
    alert = 4
    lead = 4
    scared_off = 6
    linger = 8

    def __init__(self) -> None:
        super().__init__()
        self.triggers = dict.fromkeys(("seen", "alert", "lead", CAPSULE, "profile"), 0)
        self.swaps = 0
        self.role_mask_fallback = 0
        self.capsule: Optional[Position] = None
        self.frame: Optional[Situation] = None

    def assign(self, sit: Situation) -> Role:
        self.frame = sit
        try:
            role = super().assign(sit)
        finally:
            self.frame = None
        sit.memory.notes[CAPSULE] = self.capsule
        return role

    def propose(self, view: TeamView) -> Roles:
        sit = self.frame
        assert sit is not None
        raid = self.initial(tuple(m.agent for m in view.mates))
        old = next((i for i, r in self.roles.items() if r.kind == DEFEND), None)
        able = [m for m in view.mates if m.scared < self.scared_off]
        invaders = view.invaders()
        caps = sorted(sit.obs.capsules_to_defend)
        seen = any(e.seen for e in invaders)
        alert = any(e.carrying >= self.alert for e in invaders)
        lead = (self.lead is not None and view.score >= self.lead) or (
            view.score > 0 and view.moves_left <= self.closing
        )
        profile = bool(
            caps and view.score >= 0 and view.profile.trusted and view.profile.invaded >= PROFILE_THRESHOLD
        )
        races: Dict[int, Tuple[int, Position]] = {}
        for cap in caps:
            for enemy in invaders:
                eta = (
                    sit.graph.distance(enemy.cell, cap)
                    if enemy.seen
                    else (sit.beliefs[enemy.agent].expected_distance(sit.graph, cap))
                )
                if eta > RADIUS:
                    continue
                for mate in able:
                    distance = sit.graph.distance(mate.position, cap)
                    candidate = (distance, cap)
                    if distance <= eta + MARGIN and (
                        mate.agent not in races or candidate < races[mate.agent]
                    ):
                        races[mate.agent] = candidate
        triggers = dict(seen=seen, alert=alert, lead=lead, capsule=bool(races), profile=profile)
        for name, active in triggers.items():
            self.triggers[name] += active
        if not able:
            self.capsule = None
            return raid
        if not any(triggers.values()):
            if old in {m.agent for m in able} and self.turn - self.needed_at < self.linger:
                return self.roles
            self.capsule = None
            return raid

        self.needed_at = self.turn
        candidates = [m for m in able if m.agent in races] if races else able
        if races or seen or alert or profile:
            candidates = [m for m in candidates if m.carrying < CARRY_EXCLUSION] or candidates

        def cost(mate: MateView) -> Tuple[int, int]:
            if races:
                return races[mate.agent][0], mate.agent
            target = next((i for i, enemy in enumerate(view.enemies) if enemy.invading), None)
            distance = mate.enemy_moves[target] if target is not None else mate.home_moves
            return distance + self.carry_cost * mate.carrying + self.away_cost * int(
                not mate.at_home
            ), mate.agent

        by_agent = {m.agent: m for m in candidates}
        chosen = by_agent[old] if old is not None and old in by_agent else min(candidates, key=cost)
        if old is not None and old != chosen.agent:
            self.swaps += 1
        self.capsule = races[chosen.agent][1] if races else None
        raid[chosen.agent] = Role(DEFEND, CAPSULE if races else self.style(view))
        return raid

    def diagnostics(self) -> Dict[str, float]:
        return {
            "defender_duty_share": self.defend_turns / max(self.turn, 1),
            "swaps": float(self.swaps),
            "role_mask_fallback": float(self.role_mask_fallback),
            **{f"trigger_{name}": float(count) for name, count in self.triggers.items()},
        }
