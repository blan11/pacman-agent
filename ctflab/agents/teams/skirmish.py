"""P7 Border skirmisher: nibbles shallow food, retreats constantly, feints to pull the defender.

- Targets: only pellets within 4 moves of home, with at least 2 spare moves on their escape deadline;
  one extra move of safety margin on every escape check.
- Constant retreat: banks after 2 pellets, as soon as an unscared ghost is seen within 6 moves, or when
  its escape deadline is within 3 moves.
- Feints (from home, nothing shallow to take): show itself at the border entry nearest the likeliest
  defender for a few moves, then dash to the entry farthest from it and strike there; repeat.
Identity invariant: never targets a pellet deeper than 4 moves into enemy land.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from ctflab.agents.base import TeamSpec
from ctflab.agents.skills.offense import safe_moves, toward
from ctflab.agents.skills.raiding import SpecialistRaider
from ctflab.agents.skills.situation import Fields, Situation
from ctflab.agents.skills.teamwork import anchor_formation, duo_formation
from ctflab.core.types import Position
from ctflab.maps import UNREACHABLE
from ctflab.tactics.navigation import next_step

DEPTH = 4
SPARE = 2
CARRY = 2
SEEN_ALERT = 6
DEADLINE_ALERT = 3
SHOW_MOVES = 5  # moves spent visible at the decoy entry
SHOW, STRIKE = "show", "strike"


class Skirmisher(SpecialistRaider):
    margin = 1
    hard_slack = 2

    def __init__(self) -> None:
        super().__init__()
        self.phase = SHOW
        self.entry: Optional[Position] = None
        self._shown = 0

    def should_bank(self, sit: Situation, fields: Fields) -> bool:
        if sit.obs.me.num_carrying >= CARRY or fields.deadlines[sit.my_index] <= DEADLINE_ALERT:
            return True
        for e in self.unscared_ghosts(sit):
            seen = sit.enemy_position(e)
            if seen is not None and sit.graph.distance(sit.me, seen) <= SEEN_ALERT:
                return True
        return False

    def choose_goal(self, sit: Situation, fields: Fields) -> Optional[Position]:
        safe = self.safe_food(sit, fields)
        index = sit.graph.index
        mate = self.mate_claim(sit)
        options = [
            (arrival, f)
            for f, arrival in safe.items()
            if f != mate
            and sit.home_distance[index[f]] <= DEPTH
            and fields.deadlines[index[f]] - arrival >= SPARE
        ]
        if not options:
            return None
        if self.phase == SHOW and sit.at_home:
            self._set_phase(STRIKE)  # food is open: the feint worked (or was not needed)
        return min(options)[1]

    def probe(self, sit: Situation) -> Position:
        """Alternate between showing at the defender's entry and striking at the far one."""
        border = sit.data.topology.home_border(sit.is_red)
        defenders = self._defenders(sit)
        if self.phase == SHOW:
            decoy = min(border, key=lambda b: (min(sit.graph.distance(d, b) for d in defenders), b))
            if sit.me == decoy:
                self._shown += 1
                if self._shown >= SHOW_MOVES:
                    self._set_phase(STRIKE)
                return sit.me
            return self._walk(sit, decoy)

        def strike_value(b: Position) -> Tuple[int, Position]:
            away = min(sit.graph.distance(d, b) for d in defenders)
            return away - sit.graph.distance(sit.me, b) // 2, b

        far = max(border, key=strike_value)
        if sit.me == far or self.entry == sit.me:
            self._set_phase(SHOW)
            return sit.me
        self.entry = far
        return self._walk(sit, far)

    def _set_phase(self, phase: str) -> None:
        self.phase, self._shown, self.entry = phase, 0, None

    def _defenders(self, sit: Situation) -> List[Position]:
        ghosts = self.unscared_ghosts(sit)
        cells = [sit.estimate(e) for e in ghosts]
        return cells or [sit.obs.agents[e].start_position for e in sit.obs.opponents]

    def _walk(self, sit: Situation, target: Position) -> Position:
        """Along my own side when it connects; otherwise the safe move closest to the target."""
        home = sit.data.home_graph(sit.is_red)
        if sit.me in home.index and target in home.index and home.distance(sit.me, target) < UNREACHABLE:
            return next_step(home, sit.me, target)
        fields = self.fields(sit)
        moves = safe_moves(sit, fields, self.entry_slack)
        return toward(sit, fields, moves, target) if moves else sit.me


SPECS = (
    TeamSpec(
        "p7_skirmish",
        "P7 border skirmisher (shallow nibbles, constant retreat, decoy-and-strike feints) + interceptor.",
        anchor_formation(Skirmisher),
    ),
    TeamSpec(
        "p7_skirmish_duo",
        "P7 border skirmishers x2 (never the same pellet) with one situational defender.",
        duo_formation(Skirmisher),
    ),
)
