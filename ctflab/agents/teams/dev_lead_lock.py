"""dev-v1 #8 Lead lock (evaluation only; TS3 R2-D1 PLAN §3): lead protection.

Both agents raid until the team leads by `LOCK_LEAD`; then each holds one of the two most-used chokepoints of
our side for the rest of the game, intercepting invaders that come close. If the lead is lost (score <= 0) the
lock is released and both raid again. The chokepoints are fixed at setup: the cells of our side that the most
shortest paths from our border entries to our pellets pass through (the second at least `SPREAD` moves from
the first).

Identity invariant: while locked, no agent steps into enemy land.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.postures import PostureAgent
from ctflab.agents.skills.situation import Situation
from ctflab.core.types import Position
from ctflab.maps import UNREACHABLE
from ctflab.tactics.navigation import next_step

LOCK_LEAD = 3
SPREAD = 4
LOCKED = "dev.lead_lock.locked"
CHOKES = "dev.lead_lock.chokepoints"


def chokepoints(sit: Situation) -> Tuple[Position, ...]:
    home = sit.data.home_graph(sit.is_red)
    entries = [b for b in sit.data.topology.home_border(sit.is_red) if b in home.index]
    food = [f for f in sorted(sit.obs.food_to_defend) if f in home.index]
    use: Dict[Position, int] = {}
    for f in food:
        row = home.distances_from(f)
        for e in entries:
            if row[home.index[e]] >= UNREACHABLE:
                continue
            cell = e
            while cell != f:
                use[cell] = use.get(cell, 0) + 1
                cell = next_step(home, cell, f)
    ranked = sorted(use, key=lambda c: (-use[c], c))
    chosen: List[Position] = []
    for c in ranked:
        if not chosen or home.distance(chosen[0], c) >= SPREAD:
            chosen.append(c)
        if len(chosen) == 2:
            break
    while len(chosen) < 2:
        chosen.append(chosen[0] if chosen else entries[0])
    return tuple(chosen)


def locked(score: int, was_locked: bool) -> bool:
    return score > 0 if was_locked else score >= LOCK_LEAD


class LockAgent(PostureAgent):
    def prepare(self, sit: Situation) -> None:
        if CHOKES not in sit.memory.notes:
            sit.memory.notes[CHOKES] = chokepoints(sit)

    def decide(self, sit: Situation) -> Position:
        notes = sit.memory.notes
        notes[LOCKED] = locked(sit.obs.score, bool(notes.get(LOCKED, False)))
        if notes[LOCKED]:
            chokes = notes[CHOKES]
            return self.hold(sit, chokes[0] if self.is_first(sit) else chokes[1])
        return self.raid(sit)


SPECS = (
    TeamSpec(
        "dev_lead_lock",
        "dev-v1 lead lock: both raid until 3 ahead, then both hold the two most-used chokepoints.",
        (LockAgent, LockAgent),
    ),
)
