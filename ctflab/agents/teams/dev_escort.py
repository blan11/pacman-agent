"""dev-v1 #2 Escort (evaluation only; TS3 R2-D1 PLAN §3): cooperative offence.

- Carrier (the lower-indexed agent): raids the nearest safe pellets and banks at `CARRY` pellets.
- Escort: while the carrier is in enemy land it follows it, staying within `ESCORT_RANGE` moves, on the cell
  next to the carrier toward the nearest visible unscared enemy ghost (body-blocking the pursuer), always on a
  move from which it can still escape; when no pursuer is seen it trails the carrier. While the carrier is
  home the escort waits at the border cell nearest to it. When the carrier banks, the escort goes home too.
  While the carrier is home and an invader is on our side, or whenever an invader carries `ALERT`
  pellets, the escort defends.

Identity invariant: the escort never eats into enemy land alone: it is in enemy land only while the carrier
is.
"""

from __future__ import annotations

from typing import Optional

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.offense import retreat_step, safe_moves
from ctflab.agents.skills.postures import DevRaider, PostureAgent, border_cell_near, walk_home
from ctflab.agents.skills.situation import Situation
from ctflab.core.types import Position

CARRY = 6  # the carrier banks at this load
ESCORT_RANGE = 3
ALERT = 2  # an invader carrying this much calls the escort home to defend


class Carrier(PostureAgent):
    def __init__(self) -> None:
        super().__init__(DevRaider(carry_limit=CARRY))

    def decide(self, sit: Situation) -> Position:
        return self.raid(sit)


class Escort(PostureAgent):
    def decide(self, sit: Situation) -> Position:
        carrier = sit.obs.agents[sit.mate]
        cell = carrier.position  # teammates are always visible
        assert cell is not None
        if not carrier.is_pacman:  # carrier home: wait at its entry, or defend
            if sit.invaders():
                return self.defend(sit)
            if not sit.at_home:
                return retreat_step(sit, sit.fields())
            return walk_home(sit, border_cell_near(sit, cell))
        if any(sit.obs.agents[e].num_carrying >= ALERT for e in sit.invaders()):
            return self.defend(sit)  # a loaded invader outranks the escort duty
        if carrier.num_carrying >= CARRY:  # the carrier banks: so do I
            return (
                retreat_step(sit, sit.fields())
                if not sit.at_home
                else walk_home(sit, border_cell_near(sit, cell))
            )
        return self.escort(sit, cell)

    def escort(self, sit: Situation, carrier: Position) -> Position:
        fields = sit.fields()
        moves = safe_moves(sit, fields, entry_slack=0)
        if not moves:
            return retreat_step(sit, fields)
        goal = self.block_cell(sit, carrier) or carrier
        if sit.graph.distance(sit.me, carrier) > ESCORT_RANGE:
            goal = carrier
        to_goal = sit.graph.distances_from(goal)
        to_carrier = sit.graph.distances_from(carrier)
        index = sit.graph.index
        # safety is already in `moves`; ties go toward the carrier (never back to the safer home cell)
        return min(moves, key=lambda c: (to_goal[index[c]], to_carrier[index[c]], c))

    @staticmethod
    def block_cell(sit: Situation, carrier: Position) -> Optional[Position]:
        """The carrier's neighbour on its shortest way to the nearest visible unscared enemy ghost."""
        ghosts = []
        for e in sit.obs.opponents:
            view = sit.obs.agents[e]
            if view.position is not None and not view.is_pacman and view.scared_timer == 0:
                ghosts.append(view.position)
        if not ghosts:
            return None
        row = sit.graph.distances_from(carrier)
        index = sit.graph.index
        pursuer = min(ghosts, key=lambda g: (row[index[g]], g))
        to_pursuer = sit.graph.distances_from(pursuer)
        return min(sit.graph.neighbors_of(carrier), key=lambda c: (to_pursuer[index[c]], c))


SPECS = (
    TeamSpec(
        "dev_escort",
        "dev-v1 escort: a carrier raids, its partner shadows it and blocks the pursuer.",
        (Carrier, Escort),
    ),
)
