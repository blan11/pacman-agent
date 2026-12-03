"""P10 Border Mirror: stop entry, don't chase.

- Without invaders it holds the border line opposite the attackers' likely entries. Every cell of each
  opponent ghost's belief has an entry (the home-border cell it reaches first); the mirror stands on the
  border cell that minimises the belief-weighted lateness max(0, my moves to that entry - its moves to it),
  then the belief-weighted distance to the entries (the standard defender instead mirrors one medoid).
  It moves only when another cell is clearly better (no jitter).
- With an invader it never chases deep: it engages only an invader within 5 moves of the border (or
  within 2 of itself) and otherwise waits on the border cell that covers the invader's exits best (the
  smallest escape lead over every exit, then nearest to the invader), to meet it on its way out.
Identity invariant: the mirror never goes deeper than 5 moves into my side while it is not closing in on an
invader within that depth.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.guarding import Order, SpecialistDefender, pick_invader
from ctflab.agents.skills.situation import Situation
from ctflab.agents.skills.teamwork import guard_formation
from ctflab.core.types import Position
from ctflab.tactics.interception import escape_lead

NEAR_BORDER = 5  # an invader this close to the border is engaged (3: -5 vs baseline, NOTES §6)
STRIKE = 2  # an invader this close to me is engaged
HYSTERESIS = 0.5  # expected lateness (moves) a new mirror cell must save to replace the current one


class BorderMirror(SpecialistDefender):
    near_border = NEAR_BORDER

    def __init__(self) -> None:
        super().__init__()
        self._mirror: Optional[Position] = None

    def decide(self, sit: Situation) -> Order:
        invader = pick_invader(sit, self)
        if invader is not None:
            return self.respond(sit, invader)
        return Order(self.mirror(sit))

    def respond(self, sit: Situation, invader: int) -> Order:
        cell = self.estimate(sit, invader)
        _, flows = self.side(sit)
        home = self.home(sit)
        depth = flows.dist[home.index[cell]] if cell in home.index else 0
        if depth <= self.near_border or sit.graph.distance(sit.me, cell) <= STRIKE:
            return Order(cell, invader, close_in=True)
        border = sit.data.topology.home_border(sit.is_red)
        row = home.distances_from(cell)
        exits = self.exits(sit)
        exit_cell = min(border, key=lambda b: (escape_lead(home, b, cell, exits), row[home.index[b]], b))
        return Order(exit_cell, invader)

    def mirror(self, sit: Situation) -> Position:
        """Border cell with the least belief-weighted lateness to the attackers' entries."""
        arrivals = self.entry_arrivals(sit)
        home = self.home(sit)
        border = sit.data.topology.home_border(sit.is_red)
        scores: Dict[Position, Tuple[float, float]] = {}
        for m in border:
            row = home.distances_from(m)
            late = 0.0
            spread = 0.0
            for b, groups in arrivals.items():
                mine = row[home.index[b]]
                for arrival, p in groups:
                    late += p * max(0, mine - arrival)
                    spread += p * mine
            scores[m] = (late, spread)
        best = min(border, key=lambda m: (scores[m], m))
        current = self._mirror
        if current is None or current not in scores or scores[best][0] + HYSTERESIS < scores[current][0]:
            self._mirror = best
        return self._mirror if self._mirror is not None else best

    def entry_arrivals(self, sit: Situation) -> Dict[Position, List[Tuple[int, float]]]:
        """Per home-border entry: (moves to reach it, probability) over the opponent ghosts' beliefs."""
        graph = sit.graph
        index = graph.index
        border = sit.data.topology.home_border(sit.is_red)
        rows = {b: graph.distances_from(b) for b in border}
        ghosts = [e for e in sit.obs.opponents if not sit.obs.agents[e].is_pacman] or list(sit.obs.opponents)
        grouped: Dict[Tuple[Position, int], float] = {}
        for e in ghosts:
            seen = sit.enemy_position(e)
            probs = {seen: 1.0} if seen is not None else sit.beliefs[e].probabilities
            for cell, p in probs.items():
                i = index[cell]
                entry = min(border, key=lambda b: (rows[b][i], b))
                key = (entry, rows[entry][i])
                grouped[key] = grouped.get(key, 0.0) + p
        arrivals: Dict[Position, List[Tuple[int, float]]] = {}
        for (entry, arrival), p in sorted(grouped.items()):
            arrivals.setdefault(entry, []).append((arrival, p))
        return arrivals


SPECS = (
    TeamSpec(
        "p10_mirror",
        "P10 border mirror (entry-belief mirror on the border, meets invaders on their way out) + raider.",
        guard_formation(BorderMirror),
    ),
)
