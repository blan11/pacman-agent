"""X2: quiet-state double entry, with immediate defensive recall."""

from __future__ import annotations

from ctflab.agents.skills.situation import Situation
from ctflab.agents.skills.tactical import (
    Intent,
    Parameters,
    TacticalMember,
    crossing,
    entry_pair,
    incoming_mass,
    slot,
    specs,
)

PARAMETERS = (
    Parameters(incoming=0.15, sync=1, bank_k=3, pair="farthest"),
    Parameters(incoming=0.30, sync=0, bank_k=5, pair="food_weighted"),
)


class Overload(TacticalMember):
    conversion_delay = ""

    def decide(self, sit: Situation) -> Intent:
        self.conversion_delay = ""
        clear = not sit.invaders() and incoming_mass(sit) < self.params.incoming
        if not clear:
            self.conversion_delay = "invader" if sit.invaders() else "mass"
        if self.last_clear_ply != sit.obs.plies_left:
            self.clear_moves = self.clear_moves + 1 if clear else 0
            self.last_clear_ply = sit.obs.plies_left
        if not clear and slot(sit) == 1:
            target = (
                sit.estimate(sit.invaders()[0])
                if sit.invaders()
                else sit.data.topology.home_border(sit.is_red)[0]
            )
            bank = sit.obs.me.num_carrying >= self.params.bank_k and sit.home_distance[
                sit.my_index
            ] < sit.graph.distance(sit.me, target)
            return Intent("bank" if bank else "defend", target, bank=bank)
        if self.clear_moves < 3:
            if clear:
                self.conversion_delay = "persistence"
            if slot(sit) == 1:
                return Intent("defend", sit.data.topology.home_border(sit.is_red)[0])
            return self.raid_intent(sit)
        plans = sit.memory.notes.setdefault("ta3.overload_entries", {})
        if not plans or all(stamp - sit.obs.plies_left > 4 for stamp, _ in plans.values()):
            plans.clear()
        entries = (
            next(iter(plans.values()))[1]
            if plans
            else entry_pair(sit, food_weighted=self.params.pair == "food_weighted")
        )
        plans[sit.obs.index] = (sit.obs.plies_left, entries)
        entry = entries[slot(sit)]
        # The early agent waits; the second observation sees the first agent ready.
        # Global crossings necessarily differ by >=2 plies (one teammate turn).
        if sit.at_home:
            mate = sit.obs.agents[sit.mate]
            ready = mate.is_pacman or (
                mate.position is not None and sit.graph.distance(mate.position, entries[1 - slot(sit)]) == 0
            )
            goal = crossing(sit, entry) if sit.me == entry and ready else entry
            if goal == entry:
                self.conversion_delay = "staging"
            return Intent("overload", goal, entry)
        intent = self.raid_intent(sit, "overload")
        return Intent(intent.role, intent.goal, entry)


SPECS = specs("x2_overload", Overload, PARAMETERS)
