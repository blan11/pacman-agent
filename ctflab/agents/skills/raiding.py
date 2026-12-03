"""Frame shared by the offensive specialists (Phase 5): the specialist decides, the frame keeps it alive.

The frame owns what every raider must do the same way (ADR-0011 survival floor, banking commitment
until home, loop bans, target claims on the team blackboard, border probes when nothing is
reachable). A specialist subclass supplies only its identity:

- `choose_goal(sit, fields)`: the cell to head for (a pellet, a capsule, a scared ghost), or None.
- `should_bank(sit, fields)`: its own banking rule (hard triggers are checked by the frame first).
- `hidden_mass(sit)` / `margin`: how much of an unseen ghost's belief counts as danger.
- `entry_value(sit, entry)`: where to wait when nothing is raidable (a border cell its identity
  prefers); without it the shared border probes are used, which made specialists act alike.

Specialists never change the shared offense skill used by the frozen reference teams.
"""

from __future__ import annotations

import random
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

from ctflab.agents.skills.offense import Attacker, OffenseParams, retreat_step, safe_moves, toward
from ctflab.agents.skills.situation import Fields, Situation
from ctflab.core.types import Position
from ctflab.maps import UNREACHABLE
from ctflab.tactics.navigation import next_step

_HISTORY = 20  # own moves remembered for loop detection
_STUCK_VISITS = 4  # visits of one cell within the history without progress = a loop
_BAN_MOVES = 30  # own moves a goal stays excluded after a loop on it
PROBE_PARAMS = OffenseParams()  # border probes only (the helper never raids)
WAIT_COMMIT = 8  # own moves a chosen waiting entry is kept
EXPOSURE_CAP = 30  # moves of defender distance beyond which an entry counts as fully open
EXPOSURE_FLOOR = 0.25  # weight of an entry a defender stands right next to
CONTEST_PENALTY = 4.0  # moves; R1's contest penalty
CONTEST_RISK = 6.0  # moves at full risk; R1's risk weight


class SpecialistRaider:
    """Survival floor, banking commitment and bookkeeping around a specialist's decisions."""

    margin = 0  # extra moves of slack on every escape check
    entry_slack = 1  # extra slack to step from home into enemy land
    hard_slack = 1  # carrying and my escape deadline <= this: bank whatever the specialist thinks
    contest_depth = -1  # empty-handed, nothing to do: press contested pellets this deep (-1: never)

    def __init__(self) -> None:
        self.goal: Optional[Position] = None
        self.rng = random.Random(0)
        self.helper = Attacker(PROBE_PARAMS)
        self._history: Deque[Position] = deque(maxlen=_HISTORY)
        self._progress: Tuple[int, int, int] = (-1, -1, -1)
        self._banned: Dict[Position, int] = {}
        self._banking = False
        self._entry: Optional[Position] = None
        self._last_cell: Optional[Position] = None
        self._entry_until = 0
        self.moves = 0

    def setup(self, rng: random.Random) -> None:
        self.rng = rng
        self.helper.setup(rng)

    # --- identity hooks ------------------------------------------------------------------------

    def hidden_mass(self, sit: Situation) -> float:
        return 1.0

    def choose_goal(self, sit: Situation, fields: Fields) -> Optional[Position]:
        raise NotImplementedError

    def should_bank(self, sit: Situation, fields: Fields) -> bool:
        raise NotImplementedError

    def on_banked(self, sit: Situation) -> None:
        """Called on the first move home after a raid (plans may be reset here)."""

    # --- frame ---------------------------------------------------------------------------------

    def fields(self, sit: Situation) -> Fields:
        return sit.fields(self.hidden_mass(sit), self.margin)

    def finished(self, sit: Situation) -> bool:
        """Nothing left worth raiding: the last two pellets can never be needed to win."""
        return len(sit.obs.food_to_eat) <= 2

    def entry_value(self, sit: Situation, entry: Position) -> Optional[float]:
        """Identity hook: how attractive waiting at this home-border cell is (None: shared probes)."""
        return None

    def probe(self, sit: Situation) -> Position:
        """Nothing to raid from home: wait at the entry my identity prefers, weighted by how far the
        defenders are from it; re-chosen every WAIT_COMMIT moves. Without an identity: shared probes."""
        if self._entry is None or self.moves >= self._entry_until:
            self._entry = self._choose_entry(sit)
            self._entry_until = self.moves + WAIT_COMMIT
        if self._entry is None:
            return self.helper.probe(sit)
        return sit.me if sit.me == self._entry else self.walk_home_side(sit, self._entry)

    def _choose_entry(self, sit: Situation) -> Optional[Position]:
        fields = self.fields(sit)
        best: Optional[Tuple[float, Position]] = None
        for entry in sit.data.topology.home_border(sit.is_red):
            value = self.entry_value(sit, entry)
            if value is None:
                return None
            score = value * (EXPOSURE_FLOOR + exposure(sit, fields, entry) / EXPOSURE_CAP)
            if best is None or (score, entry) > best:
                best = (score, entry)
        return best[1] if best is not None else None

    def walk_home_side(self, sit: Situation, target: Position) -> Position:
        """Along my own side when it connects me to `target`; else the safe move closest to it."""
        home = sit.data.home_graph(sit.is_red)
        if sit.me in home.index and target in home.index and home.distance(sit.me, target) < UNREACHABLE:
            return next_step(home, sit.me, target)
        fields = self.fields(sit)
        moves = safe_moves(sit, fields, self.entry_slack)
        return toward(sit, fields, moves, target) if moves else sit.me

    def step(self, sit: Situation) -> Optional[Position]:
        """Next cell, or None when offense has nothing useful to do from my own side."""
        fields = self.fields(sit)
        sit.memory.defending.pop(sit.obs.index, None)
        if self._respawned(sit):  # plans and commitments of the lost raid are void
            self._banking = False
            self.release(sit)
            self.on_banked(sit)
        self._last_cell = sit.me
        self._track(sit)
        moves = safe_moves(sit, fields, self.entry_slack)
        if not moves:  # caught in the open (an unmodelled event): run for it
            return self._drop(sit, retreat_step(sit, fields))
        if self.finished(sit):
            self.release(sit)
            return None if sit.at_home else retreat_step(sit, fields)
        carrying = sit.obs.me.num_carrying
        if sit.at_home and self._banking:
            self.release(sit)
            self.on_banked(sit)
        if sit.at_home or carrying == 0:
            self._banking = False
        if not self._banking and carrying > 0 and not sit.at_home:
            self._banking = self.must_bank(sit, fields) or self.should_bank(sit, fields)
        if self._banking:  # committed until home: re-deciding every move makes agents dither
            return self._drop(sit, retreat_step(sit, fields))
        goal = self.choose_goal(sit, fields)
        if goal is None and carrying == 0:
            goal = self.press_contested(sit, fields)
        if goal is None:
            if carrying > 0 and not sit.at_home:
                self._banking = True
            return self._drop(sit, None if sit.at_home else retreat_step(sit, fields))
        self.goal = goal
        sit.memory.claims[sit.obs.index] = goal
        step = toward(sit, fields, moves, goal)
        if step == sit.me and sit.at_home:  # blocked at the border: shift entries instead of camping
            return self.probe(sit)
        return step

    def must_bank(self, sit: Situation, fields: Fields) -> bool:
        """Hard triggers shared by all specialists: banking wins, or the way home is closing."""
        returned = sum(sit.obs.agents[i].num_returned for i in sit.obs.team)
        if returned + sit.obs.me.num_carrying >= sit.memory.win_threshold:
            return True
        return fields.deadlines[sit.my_index] <= self.hard_slack

    # --- helpers for specialists ---------------------------------------------------------------

    def banned(self, cell: Position) -> bool:
        return self._banned.get(cell, -1) > self.moves

    def safe_food(self, sit: Situation, fields: Fields) -> Dict[Position, int]:
        """Pellets with an escapable route (ADR-0011 arrivals), not banned, mapped to the arrival."""
        index = sit.graph.index
        arrivals = fields.arrivals
        return {
            f: arrivals[index[f]]
            for f in sit.obs.food_to_eat
            if arrivals[index[f]] < UNREACHABLE and not self.banned(f)
        }

    def contested_food(self, sit: Situation, fields: Fields, radius: int = 4) -> Dict[Position, float]:
        """Reachable pellets without an escapable route yet, mapped to their risk: the belief probability
        of an unscared ghost within `radius` (capped at 1). Heading for one under the survival floor makes
        the raider press forward and back off as the ghosts move (as the reference raiders do)."""
        index = sit.graph.index
        row = sit.graph.distances_from(sit.me)
        ghosts = self.unscared_ghosts(sit, radius)
        contested: Dict[Position, float] = {}
        for f in sit.obs.food_to_eat:
            i = index[f]
            if fields.arrivals[i] < UNREACHABLE or row[i] >= UNREACHABLE or self.banned(f):
                continue
            risk = sum(sit.beliefs[e].danger_probability(sit.graph, f, radius) for e in ghosts)
            contested[f] = min(1.0, risk)
        return contested

    def press_contested(self, sit: Situation, fields: Fields) -> Optional[Position]:
        """Nearest contested pellet within `contest_depth`, penalised by its risk (R1-style pressing)."""
        if self.contest_depth < 0:
            return None
        index = sit.graph.index
        row = sit.graph.distances_from(sit.me)
        mate = self.mate_claim(sit)
        options = [
            (row[index[f]] + CONTEST_PENALTY + CONTEST_RISK * risk, f)
            for f, risk in self.contested_food(sit, fields).items()
            if f != mate and sit.home_distance[index[f]] <= self.contest_depth
        ]
        return min(options)[1] if options else None

    def reachable_capsule(self, sit: Situation, fields: Fields) -> Optional[Position]:
        """Nearest capsule with an escapable route while no opponent is scared (else save it)."""
        if any(sit.obs.agents[e].scared_timer > 0 for e in sit.obs.opponents):
            return None
        index = sit.graph.index
        options = [
            (fields.arrivals[index[c]], c)
            for c in sit.obs.capsules_to_eat
            if fields.arrivals[index[c]] < UNREACHABLE and not self.banned(c)
        ]
        return min(options)[1] if options else None

    def team_notes(self, sit: Situation, key: str) -> Dict[int, object]:
        """Per-agent entries of a coordination record on the team blackboard (reservations)."""
        notes = sit.memory.notes.setdefault(key, {})
        assert isinstance(notes, dict)
        return notes

    def mate_claim(self, sit: Situation) -> Optional[Position]:
        """The pellet/cell my teammate is heading for when it attacks too (duo formations)."""
        if sit.mate == sit.obs.index:
            return None
        return sit.memory.claims.get(sit.mate)

    def unscared_ghosts(self, sit: Situation, within: int = 0) -> List[int]:
        """Opponents that are ghosts and not scared for more than `within` of my moves."""
        return [
            e
            for e in sit.obs.opponents
            if not sit.obs.agents[e].is_pacman and sit.obs.agents[e].scared_timer <= within
        ]

    # --- bookkeeping ---------------------------------------------------------------------------

    def _track(self, sit: Situation) -> None:
        """Detect loops: the same cell visited repeatedly while nothing is eaten or banked."""
        self.moves += 1
        obs = sit.obs
        progress = (obs.me.num_carrying, obs.me.num_returned, len(obs.food_to_eat))
        if progress != self._progress:
            self._progress = progress
            self._history.clear()
        self._history.append(sit.me)
        if self._history.count(sit.me) >= _STUCK_VISITS:
            if self.goal is not None:
                self._banned[self.goal] = self.moves + _BAN_MOVES
                self.goal = None
            self._history.clear()

    def release(self, sit: Situation) -> None:
        """Give up my claim and every reservation I hold on the team blackboard (I stop raiding)."""
        self.goal = None
        sit.memory.claims.pop(sit.obs.index, None)
        for note in sit.memory.notes.values():
            if isinstance(note, dict):
                note.pop(sit.obs.index, None)

    def _respawned(self, sit: Situation) -> bool:
        """Eaten since my last move: I jumped from a far cell onto my start cell."""
        last = self._last_cell
        start = sit.obs.me.start_position
        return last is not None and sit.me == start and sit.graph.distance(last, start) > 1

    def _drop(self, sit: Situation, step: Optional[Position]) -> Optional[Position]:
        self.goal = None
        sit.memory.claims.pop(sit.obs.index, None)
        return step


def exposure(sit: Situation, fields: Fields, border_cell: Position) -> int:
    """Moves before an opponent could stand on the enemy cells next to `border_cell` (capped)."""
    index = sit.graph.index
    entries = [n for n in sit.graph.neighbors_of(border_cell) if sit.home_distance[index[n]] > 0]
    return min(max((fields.danger[index[n]] for n in entries), default=0), EXPOSURE_CAP)
