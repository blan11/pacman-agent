"""Team doctrines (Phase 7, ADR-0015): concrete coordinators for the coordination layer.

`Situational` is R2's team rule expressed on the `TeamView`: both agents raid; while the team needs a
defender, exactly one agent (the cheapest to send) defends, and it is released when the need is gone.
With R2's raiders, the standard guard and the default parameters it plays R2's games exactly
(`tests/integration/test_coordination_identity.py`). The parameters are the team-level decisions measured in
Phase 7 (`experiments/2026-11-10_phase7-coordination/NOTES.md`).
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

from ctflab.agents.skills.coordination import DEFEND, RAID, Coordinator, MateView, Role, Roles, TeamView

INSIDE = "inside"  # Role.style of the guard used against patient single raiders
_NEVER = -(10**9)


PARAMETERS = (
    "alert",
    "closing",
    "lead",
    "linger",
    "scared_off",
    "inside_below",
    "inside_invaded",
    "carry_cost",
    "away_cost",
)


class Situational(Coordinator):
    """Both raid; one defender while an invader is seen or loaded, or while a lead is protected."""

    hold = 0  # the rule keeps its own defender: no extra commitment window
    alert = 2  # an unseen invader carrying this much needs a defender
    closing = 40  # own moves left in which any lead is protected by one defender
    lead: Optional[int] = None  # one defender while we lead by at least this much
    linger = 0  # team turns the defender is kept after the need has gone
    scared_off = 0  # no defender while every teammate is scared for at least this many more moves
    inside_below = 0.0  # opponent-adaptive guard: the INSIDE style while they double-raid less than this
    inside_invaded = 2.0  # ... and are on our side less than this share of the time
    carry_cost = 6  # moves a carried pellet is worth when choosing who defends
    away_cost = 4  # extra cost of sending an agent that is still on the enemy side

    def __init__(self) -> None:
        super().__init__()
        self.needed_at = _NEVER

    def initial(self, indices: Tuple[int, ...]) -> Roles:
        return {i: Role(RAID) for i in indices}

    def needs(self, view: TeamView) -> bool:
        if self.scared_off and min(m.scared for m in view.mates) >= self.scared_off:
            return False  # a scared team cannot stop anyone: race instead
        if any(e.seen or e.carrying >= self.alert for e in view.invaders()):
            return True
        if self.lead is not None and view.score >= self.lead:
            return True
        return view.score > 0 and view.moves_left <= self.closing

    def propose(self, view: TeamView) -> Roles:
        roles = {m.agent: Role(RAID) for m in view.mates}
        current = [i for i, kind in view.roles if kind == DEFEND]
        needed = self.needs(view)
        if needed:
            self.needed_at = view.profile.turns
        elif current and view.profile.turns - self.needed_at < self.linger:
            needed = True  # keep the defender a little longer: fewer back-and-forth switches
        if needed:
            if len(current) == 1:
                roles[current[0]] = self.roles[current[0]]  # keep the defender and its style
            else:
                roles[self.cheapest(view)] = Role(DEFEND, self.style(view))
        return roles

    def style(self, view: TeamView) -> str:
        """Which guard the new defender uses, from the opponents' observed behaviour only."""
        profile = view.profile
        if not (self.inside_below and profile.trusted and profile.raid_depth > 0):
            return ""  # no evidence yet: they must have raided (eaten) at least once
        if profile.double < self.inside_below and profile.invaded < self.inside_invaded:
            return INSIDE
        return ""

    def cheapest(self, view: TeamView) -> int:
        target = next((k for k, e in enumerate(view.enemies) if e.invading), None)

        def cost(m: MateView) -> Tuple[float, int]:
            distance = m.enemy_moves[target] if target is not None else m.home_moves
            return (distance + self.carry_cost * m.carrying + self.away_cost * int(not m.at_home), m.agent)

        return min(view.mates, key=cost).agent


class AllRaid(Coordinator):
    """No role assignment: both agents always raid (the 'independent roles' comparison arm)."""

    hold = 0

    def initial(self, indices: Tuple[int, ...]) -> Roles:
        return {i: Role(RAID) for i in indices}

    def propose(self, view: TeamView) -> Roles:
        return self.roles


def situational(**rules: object) -> Callable[[], Coordinator]:
    """A `Situational` coordinator class with the given parameters (a factory for `CoordinatedAgent`)."""
    unknown = [name for name in rules if name not in PARAMETERS]
    if unknown:
        raise ValueError(f"unknown Situational parameters: {unknown}")
    return type("Situational_" + "_".join(sorted(rules)), (Situational,), dict(rules))
